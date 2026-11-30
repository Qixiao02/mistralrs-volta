//! DeepSeek-V4.1 dense decode projections on SM70 (kernels/v100/v100_gguf_dsv41_dense.cu): Q5_K and Q8_0 tensor-core GEMV for up
//! to 8 tokens, the grouped output projection, the shared expert's clamped gate/up GLU, and the fixed-shape F16/BF16 row GEMV of
//! the router, compressors and indexer. Each token's f32 sum is a function of the shape alone, so M = 1..8 agree bit for bit.

use std::{ffi::c_void, sync::Arc};

use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};
use half::{bf16, f16};

use super::{
    iq::{PackedGpu, TiledPlane},
    runtime,
};
use crate::{v100::device_ptr, QuantMethod};

const TYPE_Q8: i32 = 8;
const TYPE_Q5K: i32 = 13;
/// Q5_K as lane-contiguous 16-byte chunks (`chunk_planes`), the layout the dense kernels read.
const TYPE_Q5K_CHUNKED: i32 = 113;
/// `cudaErrorInvalidValue`, what the kernels return for a shape they do not take.
const CUDA_INVALID_VALUE: i32 = 1;
/// The kernels read activation vectors 8 bytes (Q5_K, Q8_0) or 16 bytes (row GEMV) at a time.
const VECTOR_ALIGN: u64 = 16;
/// Rows of the 32-row tiles of the byte planes.
const TILE_ROWS: usize = crate::gguf::packed::TILE_ROWS;

/// `Dsv41DenseArgs` in v100_gguf_dsv41_dense.cu; a `parts`, `warps` or `slices` of 0 takes the plan.
#[repr(C)]
struct DenseArgs {
    weight: *const u8,
    aux: *const u8,
    input: *const c_void,
    output: *mut c_void,
    split: *mut u32,
    row_bytes: u64,
    group_bytes: u64,
    dtype: i32,
    n: i32,
    k: i32,
    groups: i32,
    tokens: i32,
    f32_output: i32,
    parts: i32,
    warps: i32,
    slices: i32,
}

/// `Dsv41GluArgs` in v100_gguf_dsv41_dense.cu.
#[repr(C)]
struct GluArgs {
    weight: [*const u8; 2],
    input: *const c_void,
    output: *mut c_void,
    split: *mut u32,
    row_bytes: u64,
    limit: f32,
    dtype: i32,
    n: i32,
    k: i32,
    tokens: i32,
    parts: i32,
    warps: i32,
    slices: i32,
}

/// `Dsv41GemvArgs` in v100_gguf_dsv41_dense.cu.
#[repr(C)]
struct GemvArgs {
    weight: *const c_void,
    input: *const c_void,
    output: *mut c_void,
    n: i32,
    k: i32,
    tokens: i32,
    bf16: i32,
    f32_output: i32,
    warps: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DensePlan {
    parts: i32,
    warps: i32,
    slices: i32,
}

extern "C" {
    fn mistralrs_v100_dsv41_dense_split_words() -> i32;
    fn mistralrs_v100_dsv41_dense_supported(
        dtype: i32,
        n: i32,
        k: i32,
        groups: i32,
        tokens: i32,
    ) -> bool;
    fn mistralrs_v100_dsv41_dense(args: *const DenseArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_dsv41_dense_plan(dtype: i32, n: i32, k: i32, groups: i32) -> DensePlan;
    fn mistralrs_v100_dsv41_q5k_chunk_pack(
        planes: *const u8,
        chunks: *mut u8,
        row_bytes: u64,
        n: i32,
        k: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_q5k_chunk_unpack(
        chunks: *const u8,
        planes: *mut u8,
        row_bytes: u64,
        n: i32,
        k: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_glu(args: *const GluArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_dsv41_gemv_supported(n: i32, k: i32, tokens: i32) -> bool;
    fn mistralrs_v100_dsv41_gemv(args: *const GemvArgs, stream: CUstream) -> i32;
}

fn supported(dtype: i32, n: usize, k: usize, groups: usize, tokens: usize) -> bool {
    [n, k, groups, tokens]
        .iter()
        .all(|&dim| dim <= i32::MAX as usize)
        && unsafe {
            mistralrs_v100_dsv41_dense_supported(
                dtype,
                n as i32,
                k as i32,
                groups as i32,
                tokens as i32,
            )
        }
}

/// Words of the split workspace these kernels use; the lane's workspace of the generic dense kernels must hold them.
pub(super) fn split_words() -> usize {
    unsafe { mistralrs_v100_dsv41_dense_split_words() as usize }
}

/// The bytes of a row-tiled Q5_K plane (`[n, k]`, or `[groups, n, k]` with `n` a multiple of 32) in the lane-contiguous chunks
/// the dense kernels read, or `None` for planes they do not take. Same size as the planes; built once at load, outside capture.
pub(super) fn chunk_planes(
    raw: &Tensor,
    device: &Device,
    dtype: i32,
    shape: &[usize],
    row_bytes: usize,
) -> Result<Option<Tensor>> {
    let (groups, n, k) = match *shape {
        [n, k] => (1, n, k),
        [groups, n, k] if n.is_multiple_of(TILE_ROWS) => (groups, n, k),
        _ => return Ok(None),
    };
    let Device::Cuda(dev) = device else {
        return Ok(None);
    };
    if dtype != TYPE_Q5K || !supported(TYPE_Q5K_CHUNKED, n, k, groups, 1) {
        return Ok(None);
    }
    let tile_rows = n.div_ceil(TILE_ROWS) * TILE_ROWS;
    let group_bytes = (tile_rows * row_bytes) as u64;
    // Safety: the pack kernel writes every byte.
    let chunks = unsafe { Tensor::empty(raw.elem_count(), DType::U8, device)? };
    let (planes, packed) = (device_ptr::<u8>(raw)?, device_ptr::<u8>(&chunks)?);
    let stream = dev.cuda_stream();
    for group in 0..groups as u64 {
        let status = unsafe {
            mistralrs_v100_dsv41_q5k_chunk_pack(
                (planes + group * group_bytes) as *const u8,
                (packed + group * group_bytes) as *mut u8,
                row_bytes as u64,
                tile_rows as i32,
                k as i32,
                stream.cu_stream(),
            )
        };
        if status != 0 {
            candle_core::bail!(
                "v100 DeepSeek-V4.1 Q5_K chunk pack failed with CUDA status {status}"
            );
        }
    }
    stream.synchronize().map_err(candle_core::Error::wrap)?;
    Ok(Some(chunks))
}

pub(super) fn restore_planes(
    chunks: &Tensor,
    planes: u64,
    row_bytes: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let stream = chunks.device().as_cuda_device()?.cuda_stream();
    let status = unsafe {
        mistralrs_v100_dsv41_q5k_chunk_unpack(
            device_ptr::<u8>(chunks)? as *const u8,
            planes as *mut u8,
            row_bytes as u64,
            (n.div_ceil(TILE_ROWS) * TILE_ROWS) as i32,
            k as i32,
            stream.cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 Q5_K chunk unpack failed with CUDA status {status}");
    }
    Ok(())
}

/// A Q5_K dense call of the generic launch: the chunk copy of the planes, `[tokens, k]` f16 input and `[tokens, n]` output.
pub(super) struct DenseCall {
    pub(super) weight: *const u8,
    pub(super) input: *const c_void,
    pub(super) output: *mut c_void,
    pub(super) split: *mut u32,
    pub(super) row_bytes: u64,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) tokens: usize,
    pub(super) f32_output: bool,
}

pub(super) fn q5k_dense_covers(n: usize, k: usize, tokens: usize) -> bool {
    supported(TYPE_Q5K_CHUNKED, n, k, 1, tokens)
}

pub(super) fn q5k_dense(call: &DenseCall, stream: CUstream) -> i32 {
    let args = DenseArgs {
        weight: call.weight,
        aux: std::ptr::null(),
        input: call.input,
        output: call.output,
        split: call.split,
        row_bytes: call.row_bytes,
        group_bytes: 0,
        dtype: TYPE_Q5K_CHUNKED,
        n: call.n as i32,
        k: call.k as i32,
        groups: 1,
        tokens: call.tokens as i32,
        f32_output: i32::from(call.f32_output),
        parts: 0,
        warps: 0,
        slices: 0,
    };
    unsafe { mistralrs_v100_dsv41_dense(&args, stream) }
}

/// A Q8_0 call of the executor: the `Q8Planes` codes and scales, `[tokens, k]` f16 input and `[tokens, n]` output.
pub(super) struct Q8Call {
    pub(super) codes: *const u32,
    pub(super) scales: *const u32,
    pub(super) split: *mut u32,
    pub(super) input: *const c_void,
    pub(super) output: *mut c_void,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) tokens: usize,
    pub(super) f32_output: bool,
}

pub(super) fn q8_dense(call: &Q8Call, stream: CUstream) -> i32 {
    if !supported(TYPE_Q8, call.n, call.k, 1, call.tokens) {
        return CUDA_INVALID_VALUE;
    }
    let args = DenseArgs {
        weight: call.codes as *const u8,
        aux: call.scales as *const u8,
        input: call.input,
        output: call.output,
        split: call.split,
        row_bytes: 0,
        group_bytes: 0,
        dtype: TYPE_Q8,
        n: call.n as i32,
        k: call.k as i32,
        groups: 1,
        tokens: call.tokens as i32,
        f32_output: i32::from(call.f32_output),
        parts: 0,
        warps: 0,
        slices: 0,
    };
    unsafe { mistralrs_v100_dsv41_dense(&args, stream) }
}

impl super::moe::V100GgufPlane<'_> {
    /// Whether the dense GEMV calls of this plane run the DeepSeek-V4.1 kernels (where they cover the shape).
    pub fn uses_dsv41_dense(&self) -> bool {
        self.gpu.uses_dsv41_dense()
    }
}

fn tiled_q5k<'a>(plane: &TiledPlane<'a>) -> Option<(&'a Tensor, usize, usize, usize)> {
    let (groups, n, k) = match plane.shape {
        &[n, k] => (1, n, k),
        &[groups, n, k] => (groups, n, k),
        _ => return None,
    };
    (plane.dtype == TYPE_Q5K
        && plane.column_offset == 0
        && (groups == 1 || n.is_multiple_of(TILE_ROWS)))
    .then_some(())?;
    Some((plane.chunks?, groups, n, k))
}

pub struct GroupedDense {
    chunks: Tensor,
    owner: Arc<PackedGpu>,
    n: usize,
    k: usize,
    groups: usize,
    row_bytes: usize,
    plan: DensePlan,
}

impl GroupedDense {
    pub fn prepare(weights: &[Arc<dyn QuantMethod>]) -> Result<Option<Self>> {
        if weights.len() < 2 {
            return Ok(None);
        }
        let mut pieces = Vec::with_capacity(weights.len());
        let mut shape = None;
        let mut owner = None;
        for weight in weights {
            let Some(plane) = weight.v100_gguf_plane() else {
                return Ok(None);
            };
            let Some(tiled) = plane.gpu.tiled_plane() else {
                return Ok(None);
            };
            let Some((chunks, groups, n, k)) = tiled_q5k(&tiled) else {
                return Ok(None);
            };
            if groups != 1 || !n.is_multiple_of(TILE_ROWS) {
                return Ok(None);
            }
            let geometry = (n, k, tiled.row_bytes);
            if shape.is_some_and(|old| old != geometry) {
                return Ok(None);
            }
            shape = Some(geometry);
            owner.get_or_insert_with(|| plane.gpu.clone());
            pieces.push(chunks.flatten_all()?);
        }
        let (n, k, row_bytes) = shape.expect("two or more weights");
        if !supported(TYPE_Q5K_CHUNKED, n, k, weights.len(), 1) {
            return Ok(None);
        }
        // Matching the separate calls' plan preserves each group's summation order.
        let plan =
            unsafe { mistralrs_v100_dsv41_dense_plan(TYPE_Q5K_CHUNKED, n as i32, k as i32, 1) };
        Ok(Some(Self {
            chunks: Tensor::cat(&pieces, 0)?,
            owner: owner.expect("a weight"),
            n,
            k,
            groups: weights.len(),
            row_bytes,
            plan,
        }))
    }

    pub fn forward(&self, input: &Tensor) -> Result<Option<Tensor>> {
        let &[tokens, groups, k] = input.dims() else {
            return Ok(None);
        };
        if groups != self.groups
            || k != self.k
            || input.dtype() != DType::F16
            || !supported(TYPE_Q5K_CHUNKED, self.n, k, groups, tokens)
        {
            return Ok(None);
        }
        let input = input.contiguous()?;
        let input = if device_ptr::<f16>(&input)?.is_multiple_of(VECTOR_ALIGN) {
            input
        } else {
            input.force_contiguous()?
        };
        let stream = input.device().as_cuda_device()?.cuda_stream();
        let capturing = runtime::retain_iq(&self.owner, &stream)?;
        // Safety: the grouped projection writes every output element.
        let output =
            unsafe { Tensor::empty((tokens, groups, self.n), DType::F16, input.device())? };
        self.owner.with_split_workspace(&stream, |split| {
            let args = DenseArgs {
                weight: device_ptr::<u8>(&self.chunks)? as *const u8,
                aux: std::ptr::null(),
                input: device_ptr::<f16>(&input)? as *const c_void,
                output: device_ptr::<f16>(&output)? as *mut c_void,
                split,
                row_bytes: self.row_bytes as u64,
                group_bytes: (self.n * self.row_bytes) as u64,
                dtype: TYPE_Q5K_CHUNKED,
                n: self.n as i32,
                k: self.k as i32,
                groups: self.groups as i32,
                tokens: tokens as i32,
                f32_output: 0,
                parts: self.plan.parts,
                warps: self.plan.warps,
                slices: self.plan.slices,
            };
            let status = unsafe { mistralrs_v100_dsv41_dense(&args, stream.cu_stream()) };
            if status != 0 {
                candle_core::bail!("prepared grouped GEMV failed with CUDA status {status}");
            }
            Ok(())
        })?;
        if capturing {
            for tensor in [&self.chunks, &input, &output] {
                runtime::retain_iq_tensor(tensor)?;
            }
        }
        Ok(Some(output))
    }
}

/// `[tokens, groups, k]` f16 activations against grouped Q5_K weights `[groups, n, k]` (the block-diagonal `attn_output_a`: group
/// g of every token meets group g's weights), in one launch that reads each group's weights once for all tokens. Returns
/// `[tokens, groups, n]` f16 (f32 when `f32_output`), or `None` when the weight is not a Q5_K plane the kernel takes or `xs`
/// has more than 8 tokens.
pub fn grouped_gemv(
    xs: &Tensor,
    weight: &dyn QuantMethod,
    f32_output: bool,
) -> Result<Option<Tensor>> {
    let Some(plane) = weight.v100_gguf_plane() else {
        return Ok(None);
    };
    let Some(tiled) = plane.gpu.tiled_plane() else {
        return Ok(None);
    };
    let Some((chunks, groups, n, k)) = tiled_q5k(&tiled) else {
        return Ok(None);
    };
    let &[tokens, x_groups, x_k] = xs.dims() else {
        return Ok(None);
    };
    if x_groups != groups
        || x_k != k
        || xs.dtype() != DType::F16
        || !supported(TYPE_Q5K_CHUNKED, n, k, groups, tokens)
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = xs.device() else {
        return Ok(None);
    };
    let x = xs.contiguous()?;
    let x = if device_ptr::<f16>(&x)?.is_multiple_of(VECTOR_ALIGN) {
        x
    } else {
        x.force_contiguous()?
    };
    let stream = dev.cuda_stream();
    let capturing = runtime::retain_iq(plane.gpu, &stream)?;
    let dtype = if f32_output { DType::F32 } else { DType::F16 };
    // Safety: the kernel writes every output element.
    let out = unsafe { Tensor::empty((tokens, groups, n), dtype, xs.device())? };
    let group_bytes = (n.div_ceil(TILE_ROWS) * tiled.row_bytes * TILE_ROWS) as u64;
    let output_ptr = if f32_output {
        device_ptr::<f32>(&out)?
    } else {
        device_ptr::<f16>(&out)?
    };
    plane.gpu.with_split_workspace(&stream, |split| {
        let args = DenseArgs {
            weight: device_ptr::<u8>(chunks)? as *const u8,
            aux: std::ptr::null(),
            input: device_ptr::<f16>(&x)? as *const c_void,
            output: output_ptr as *mut c_void,
            split,
            row_bytes: tiled.row_bytes as u64,
            group_bytes,
            dtype: TYPE_Q5K_CHUNKED,
            n: n as i32,
            k: k as i32,
            groups: groups as i32,
            tokens: tokens as i32,
            f32_output: i32::from(f32_output),
            parts: 0,
            warps: 0,
            slices: 0,
        };
        let status = unsafe { mistralrs_v100_dsv41_dense(&args, stream.cu_stream()) };
        if status != 0 {
            candle_core::bail!("v100 DeepSeek-V4.1 grouped GEMV failed with CUDA status {status}");
        }
        Ok(())
    })?;
    if capturing {
        runtime::retain_iq_tensor(&x)?;
        runtime::retain_iq_tensor(&out)?;
    }
    Ok(Some(out))
}

/// `silu(min(gate(x), limit)) * clamp(up(x), -limit, limit)` of Q5_K gate and up projections over one input `xs: [.., k]` f16
/// in one launch (the shared expert of DeepSeek-V4.1; `limit <= 0` skips the clamps): both projections sum in f32 as
/// [`grouped_gemv`] does and the epilogue rounds once to f16. Returns `[.., n]`, or `None` when the layers are not Q5_K planes
/// of one shape the kernel takes.
pub fn gate_up_clamped_silu(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    limit: f32,
) -> Result<Option<Tensor>> {
    let (Some(gate), Some(up)) = (gate.v100_gguf_plane(), up.v100_gguf_plane()) else {
        return Ok(None);
    };
    let (Some(gate_plane), Some(up_plane)) = (gate.gpu.tiled_plane(), up.gpu.tiled_plane()) else {
        return Ok(None);
    };
    let (Some((gate_chunks, 1, n, k)), Some((up_chunks, 1, up_n, up_k))) =
        (tiled_q5k(&gate_plane), tiled_q5k(&up_plane))
    else {
        return Ok(None);
    };
    let Some((&x_k, batch)) = xs.dims().split_last() else {
        return Ok(None);
    };
    let tokens = batch.iter().product::<usize>();
    if (up_n, up_k) != (n, k)
        || x_k != k
        || up_plane.row_bytes != gate_plane.row_bytes
        || xs.dtype() != DType::F16
        || !supported(TYPE_Q5K_CHUNKED, n, k, 1, tokens)
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = xs.device() else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    let capturing = [gate.gpu, up.gpu]
        .into_iter()
        .map(|gpu| runtime::retain_iq(gpu, &stream))
        .collect::<Result<Vec<_>>>()?
        .contains(&true);
    let x = xs.reshape((tokens, k))?.contiguous()?;
    let x = if device_ptr::<f16>(&x)?.is_multiple_of(VECTOR_ALIGN) {
        x
    } else {
        x.force_contiguous()?
    };
    let mut shape = batch.to_vec();
    shape.push(n);
    // Safety: the kernel writes every row of every token.
    let out = unsafe { Tensor::empty(shape, DType::F16, xs.device())? };
    gate.gpu.with_split_workspace(&stream, |split| {
        let args = GluArgs {
            weight: [
                device_ptr::<u8>(gate_chunks)? as *const u8,
                device_ptr::<u8>(up_chunks)? as *const u8,
            ],
            input: device_ptr::<f16>(&x)? as *const c_void,
            output: device_ptr::<f16>(&out)? as *mut c_void,
            split,
            row_bytes: gate_plane.row_bytes as u64,
            limit,
            dtype: TYPE_Q5K_CHUNKED,
            n: n as i32,
            k: k as i32,
            tokens: tokens as i32,
            parts: 0,
            warps: 0,
            slices: 0,
        };
        let status = unsafe { mistralrs_v100_dsv41_glu(&args, stream.cu_stream()) };
        if status != 0 {
            candle_core::bail!("v100 DeepSeek-V4.1 gate/up GLU failed with CUDA status {status}");
        }
        Ok(())
    })?;
    if capturing {
        runtime::retain_iq_tensor(&x)?;
        runtime::retain_iq_tensor(&out)?;
    }
    Ok(Some(out))
}

/// `xs @ weight.T` for `xs: [.., k]` f16 with at most 8 rows and a contiguous `[n, k]` F16 or BF16 weight (a BF16 weight is exact
/// in the f32 accumulation, so no range check is needed): products accumulate in f32 in an order fixed by the shape. Returns
/// `[.., n]` f16 (f32 when `f32_output`, which keeps router logits unrounded), or `None` when the kernel does not take the
/// shapes or types.
pub fn gemv(xs: &Tensor, weight: &Tensor, f32_output: bool) -> Result<Option<Tensor>> {
    let is_bf16 = match weight.dtype() {
        DType::F16 => false,
        DType::BF16 => true,
        _ => return Ok(None),
    };
    let Ok((n, k)) = weight.dims2() else {
        return Ok(None);
    };
    let Some((&x_k, batch)) = xs.dims().split_last() else {
        return Ok(None);
    };
    let tokens = batch.iter().product::<usize>();
    if x_k != k
        || xs.dtype() != DType::F16
        || !weight.is_contiguous()
        || !crate::v100::sm70(xs.device())
        || [n, k, tokens].iter().any(|&dim| dim > i32::MAX as usize)
        || !unsafe { mistralrs_v100_dsv41_gemv_supported(n as i32, k as i32, tokens as i32) }
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = xs.device() else {
        return Ok(None);
    };
    let x = xs.reshape((tokens, k))?.contiguous()?;
    let weight_ptr = if is_bf16 {
        device_ptr::<bf16>(weight)?
    } else {
        device_ptr::<f16>(weight)?
    };
    if !device_ptr::<f16>(&x)?.is_multiple_of(VECTOR_ALIGN)
        || !weight_ptr.is_multiple_of(VECTOR_ALIGN)
    {
        return Ok(None);
    }
    let mut shape = batch.to_vec();
    shape.push(n);
    let dtype = if f32_output { DType::F32 } else { DType::F16 };
    // Safety: the kernel writes every output element.
    let out = unsafe { Tensor::empty(shape, dtype, xs.device())? };
    let output_ptr = if f32_output {
        device_ptr::<f32>(&out)?
    } else {
        device_ptr::<f16>(&out)?
    };
    runtime::retain_graph_tensors([&x, weight, &out])?;
    let args = GemvArgs {
        weight: weight_ptr as *const c_void,
        input: device_ptr::<f16>(&x)? as *const c_void,
        output: output_ptr as *mut c_void,
        n: n as i32,
        k: k as i32,
        tokens: tokens as i32,
        bf16: i32::from(is_bf16),
        f32_output: i32::from(f32_output),
        warps: 0,
    };
    let status = unsafe { mistralrs_v100_dsv41_gemv(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 row GEMV failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q5K_BLOCK: usize = 256;
    const Q5K_BLOCK_BYTES: usize = 176;
    const CASES: [(usize, usize); 3] = [(TILE_ROWS, Q5K_BLOCK), (65, 1280), (128, 6144)];

    #[test]
    fn chunk_planes_restore_every_padded_byte() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for (n, k) in CASES {
            let padded = n.div_ceil(TILE_ROWS) * TILE_ROWS;
            let row_bytes = k / Q5K_BLOCK * Q5K_BLOCK_BYTES;
            let bytes: Vec<u8> = (0..padded * row_bytes)
                .map(|i| (i.wrapping_mul(29) ^ (i >> 8).wrapping_mul(13)) as u8)
                .collect();
            let planes = Tensor::from_slice(&bytes, bytes.len(), &device)?;
            let chunks = chunk_planes(&planes, &device, TYPE_Q5K, &[n, k], row_bytes)?.unwrap();
            let restored = Tensor::zeros(bytes.len(), DType::U8, &device)?;
            restore_planes(&chunks, device_ptr::<u8>(&restored)?, row_bytes, n, k)?;
            assert_eq!(restored.to_vec1::<u8>()?, bytes, "n={n}, k={k}");
        }
        Ok(())
    }
}
