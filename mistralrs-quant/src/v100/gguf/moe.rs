//! Fused decode kernels over the row-tiled GGUF planes on SM70 (kernels/v100/v100_gguf_iq.cu): the routed experts'
//! gate and up of every route with silu(gate) * up in one launch, then down with the weighted route sum and the gated
//! shared expert (`mistralrs_v100_gguf_moe_decode`), and a dense GLU's gate and up with the same epilogue
//! (`mistralrs_v100_gguf_glu`). Each projection sums exactly as its unfused GEMV does; the epilogues round like the
//! unfused ops, as the NVFP4 decode does.

use std::{ffi::c_void, sync::Arc};

use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};
use half::f16;

use super::host_experts::Plane;
use super::iq::{PackedGpu, TiledPlane};
use super::runtime;
use crate::v100::{device_ptr, nvfp4::SharedExpert};
use crate::QuantMethod;

// The kernels read activation rows and the shared gate weight as 16-byte vectors.
const VECTOR_BYTES: u64 = 16;

/// A GGUF weight whose row-tiled plane the fused kernels read in place.
pub struct V100GgufPlane<'a> {
    pub(crate) gpu: &'a Arc<PackedGpu>,
}

#[derive(Clone, Copy, Debug)]
pub struct PlaneMemory {
    pub device_plane_bytes: usize,
    pub host_plane_bytes: usize,
    pub decode_copy_bytes: usize,
    pub prefill_workspace_bytes: usize,
}

impl V100GgufPlane<'_> {
    pub fn memory(&self) -> PlaneMemory {
        self.gpu.memory()
    }

    /// Logical bytes of one host expert in the device cache.
    pub fn host_expert_bytes(&self, experts: usize) -> Option<usize> {
        let plane = self.gpu.tiled_plane()?;
        let &[count, rows, _] = plane.shape else {
            return None;
        };
        if count != experts || !matches!(plane.raw, Plane::Host(_) | Plane::MappedRows(..)) {
            return None;
        }
        rows.checked_mul(plane.row_bytes)
            .filter(|&bytes| bytes != 0)
    }
}

/// `GgufGluArgs` in v100_gguf_iq.cu.
#[repr(C)]
struct GluArgs {
    weight: [*const u8; 2],
    input: *const c_void,
    output: *mut c_void,
    split: *mut u32,
    row_bytes: [u64; 2],
    dtype: [i32; 2],
    n: i32,
    k: i32,
    tokens: i32,
}

/// `GgufMoeArgs` in v100_gguf_iq.cu.
#[repr(C)]
struct MoeDecodeArgs {
    x: *const c_void,
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    ids: *const u32,
    topk_weights: *const f32,
    shared_out: *const c_void,
    shared_gate_weight: *const c_void,
    shared_gate: *mut f32,
    act: *mut c_void,
    out: *mut c_void,
    gate_row_bytes: u64,
    down_row_bytes: u64,
    gate_type: i32,
    down_type: i32,
    down_column_offset: i32,
    tokens: i32,
    topk: i32,
    hidden: i32,
    inter: i32,
}

extern "C" {
    fn mistralrs_v100_gguf_moe_decode_supported(
        gate_type: i32,
        down_type: i32,
        down_column_offset: i32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        inter: i32,
    ) -> bool;
    fn mistralrs_v100_gguf_moe_decode(args: *const MoeDecodeArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_glu_supported(
        gate_type: i32,
        up_type: i32,
        n: i32,
        k: i32,
        tokens: i32,
    ) -> bool;
    fn mistralrs_v100_gguf_glu(args: *const GluArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_glu_q4_chunks_supported(
        gate_type: i32,
        up_type: i32,
        n: i32,
        k: i32,
        tokens: i32,
    ) -> bool;
    fn mistralrs_v100_gguf_glu_q4_chunks(
        args: *const GluArgs,
        chunk_mask: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_silu_mul(
        gate: *const c_void,
        up: *const c_void,
        out: *mut c_void,
        values: u64,
        stream: CUstream,
    ) -> i32;
}

// The kernel reads both inputs as half2.
const HALF2_BYTES: u64 = 4;

/// `up * silu(gate)` of two f16 tensors of one shape in one pass, bit for bit candle's `up * gate.silu()`; `None` off
/// SM70, for other dtypes or shapes, or an odd element count.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if gate.dtype() != DType::F16
        || up.dtype() != DType::F16
        || gate.dims() != up.dims()
        || !gate.elem_count().is_multiple_of(2)
        || !crate::v100::sm70(gate.device())
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = gate.device() else {
        return Ok(None);
    };
    let half2 = |t: &Tensor| -> Result<Tensor> {
        let t = t.contiguous()?;
        if device_ptr::<f16>(&t)?.is_multiple_of(HALF2_BYTES) {
            Ok(t)
        } else {
            t.force_contiguous()
        }
    };
    let (gate, up) = (half2(gate)?, half2(up)?);
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty(gate.shape(), DType::F16, gate.device())? };
    let status = unsafe {
        mistralrs_v100_silu_mul(
            device_ptr::<f16>(&gate)? as *const c_void,
            device_ptr::<f16>(&up)? as *const c_void,
            device_ptr::<f16>(&out)? as *mut c_void,
            gate.elem_count() as u64,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 silu mul failed with CUDA status {status}");
    }
    Ok(Some(out))
}

/// `f16(f16(up(x)) * f16(silu(f16(gate(x)))))` for tiled dense GGUF gate and up over one input `x: [.., k]` f16, in one
/// launch; `None` when the kernel doesn't take the pair.
pub fn gate_up_silu(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
) -> Result<Option<Tensor>> {
    let (Some(gate), Some(up)) = (gate.v100_gguf_plane(), up.v100_gguf_plane()) else {
        return Ok(None);
    };
    let (Some(gate_plane), Some(up_plane)) = (gate.gpu.tiled_plane(), up.gpu.tiled_plane()) else {
        return Ok(None);
    };
    let (&[n, k], &[up_n, up_k]) = (gate_plane.shape, up_plane.shape) else {
        return Ok(None);
    };
    let Some((&x_k, batch)) = xs.dims().split_last() else {
        return Ok(None);
    };
    let tokens = batch.iter().product::<usize>();
    if (up_n, up_k) != (n, k)
        || x_k != k
        || xs.dtype() != DType::F16
        || gate_plane.column_offset != 0
        || up_plane.column_offset != 0
        || !unsafe {
            mistralrs_v100_gguf_glu_supported(
                gate_plane.dtype,
                up_plane.dtype,
                n as i32,
                k as i32,
                tokens as i32,
            )
        }
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = xs.device() else {
        return Ok(None);
    };
    let candidates =
        i32::from(gate_plane.q4_chunks.is_some()) | (i32::from(up_plane.q4_chunks.is_some()) << 1);
    let chunk_mask = if candidates != 0
        && unsafe {
            mistralrs_v100_gguf_glu_q4_chunks_supported(
                gate_plane.dtype,
                up_plane.dtype,
                n as i32,
                k as i32,
                tokens as i32,
            )
        } {
        candidates
    } else {
        0
    };
    let weight_pointer = |plane: &TiledPlane<'_>, projection: i32| -> Result<*const u8> {
        if chunk_mask & (1 << projection) != 0 {
            Ok(device_ptr::<u8>(plane.q4_chunks.unwrap())? as *const u8)
        } else {
            Ok(plane.raw.ptr()? as *const u8)
        }
    };
    let stream = dev.cuda_stream();
    let capturing = [gate.gpu, up.gpu]
        .into_iter()
        .map(|gpu| runtime::retain_iq(gpu, &stream))
        .collect::<Result<Vec<_>>>()?
        .contains(&true);
    let x = xs.reshape((tokens, k))?.contiguous()?;
    let mut shape = batch.to_vec();
    shape.push(n);
    // Safety: the kernel writes every row of every token.
    let out = unsafe { Tensor::empty(shape, DType::F16, xs.device())? };
    gate.gpu.with_split_workspace(&stream, |split| {
        let args = GluArgs {
            weight: [
                weight_pointer(&gate_plane, 0)?,
                weight_pointer(&up_plane, 1)?,
            ],
            input: device_ptr::<f16>(&x)? as *const c_void,
            output: device_ptr::<f16>(&out)? as *mut c_void,
            split,
            row_bytes: [gate_plane.row_bytes as u64, up_plane.row_bytes as u64],
            dtype: [gate_plane.dtype, up_plane.dtype],
            n: n as i32,
            k: k as i32,
            tokens: tokens as i32,
        };
        let status = unsafe {
            if chunk_mask == 0 {
                mistralrs_v100_gguf_glu(&args, stream.cu_stream())
            } else {
                mistralrs_v100_gguf_glu_q4_chunks(&args, chunk_mask, stream.cu_stream())
            }
        };
        if status != 0 {
            candle_core::bail!("v100 GGUF gate/up GLU failed with CUDA status {status}");
        }
        Ok(())
    })?;
    if capturing {
        runtime::retain_iq_tensor(&x)?;
        runtime::retain_iq_tensor(&out)?;
    }
    Ok(Some(out))
}

/// `up * silu(gate)` of routed GGUF expert stacks in one call through their F16 prefill copies, for
/// `xs: [tokens, 1, hidden]` f16 and u32 `ids: [tokens, topk]`; bit for bit the two gather calls and `silu_mul`. Returns
/// `[tokens, topk, inter]` f16, or `None` when the prefill route doesn't take the call.
pub fn expert_glu(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    xs: &Tensor,
    ids: &Tensor,
) -> Result<Option<Tensor>> {
    let (Some(gate), Some(up)) = (gate.v100_gguf_plane(), up.v100_gguf_plane()) else {
        return Ok(None);
    };
    gate.gpu.expert_glu(up.gpu, xs, ids)
}

/// `down(up * silu(gate))` of routed GGUF expert stacks in one call through their prefill copies under one expert
/// sort, for `xs: [tokens, 1, hidden]` f16 and u32 `ids: [tokens, topk]`; bit for bit `expert_glu` followed by down's
/// gather call. Returns `[tokens, topk, hidden]` f16, or `None` when the prefill route doesn't take the call.
pub fn expert_moe(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    xs: &Tensor,
    ids: &Tensor,
) -> Result<Option<Tensor>> {
    let (Some(gate), Some(up), Some(down)) = (
        gate.v100_gguf_plane(),
        up.v100_gguf_plane(),
        down.v100_gguf_plane(),
    ) else {
        return Ok(None);
    };
    gate.gpu.expert_moe(up.gpu, down.gpu, xs, ids)
}

/// The expert stacks' geometry: `[experts, inter, hidden]` gate and up of one format, `[experts, hidden, inter]` down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    hidden: usize,
    inter: usize,
}

impl Geometry {
    fn of(gate: &TiledPlane, up: &TiledPlane, down: &TiledPlane) -> Option<Self> {
        let (&[experts, inter, hidden], &[down_experts, down_n, down_k]) = (gate.shape, down.shape)
        else {
            return None;
        };
        (up.shape == gate.shape
            && up.dtype == gate.dtype
            && up.row_bytes == gate.row_bytes
            && gate.column_offset == 0
            && up.column_offset == 0
            && down_experts == experts
            && down_n == hidden
            && down_k == inter)
            .then_some(Self { hidden, inter })
    }
}

/// `sum_k topk_weights[t, k] * down(silu(gate(x_t)) * up(x_t))` over each token's routed experts, plus the gated shared
/// expert when given, for `x: [tokens, hidden]` f16 and `indices` u32 / `topk_weights` `[tokens, topk]`. Returns
/// `[tokens, hidden]` f16, or `None` when the layers are not tiled GGUF stacks the kernels take.
pub fn moe_decode_layers(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    shared: Option<&SharedExpert>,
) -> Result<Option<Tensor>> {
    let layers = (gate, up, down);
    let (Some(gate), Some(up), Some(down)) = (
        gate.v100_gguf_plane(),
        up.v100_gguf_plane(),
        down.v100_gguf_plane(),
    ) else {
        return Ok(None);
    };
    let (Some(gate_plane), Some(up_plane), Some(down_plane)) = (
        gate.gpu.tiled_plane(),
        up.gpu.tiled_plane(),
        down.gpu.tiled_plane(),
    ) else {
        return Ok(None);
    };
    let Some(geometry) = Geometry::of(&gate_plane, &up_plane, &down_plane) else {
        return Ok(None);
    };
    let (tokens, hidden) = x.dims2()?;
    let (index_tokens, topk) = indices.dims2()?;
    if hidden != geometry.hidden
        || index_tokens != tokens
        || topk_weights.dims() != indices.dims()
        || indices.dtype() != DType::U32
        || x.dtype() != DType::F16
    {
        return Ok(None);
    }
    let supported = |rows: usize| unsafe {
        mistralrs_v100_gguf_moe_decode_supported(
            gate_plane.dtype,
            down_plane.dtype,
            down_plane.column_offset as i32,
            rows as i32,
            topk as i32,
            hidden as i32,
            geometry.inter as i32,
        )
    };
    let Some(chunk) = crate::v100::decode_chunk_tokens(tokens, supported) else {
        return Ok(None);
    };
    if chunk < tokens {
        // Routes of different tokens rarely share an expert, so launching per chunk streams about the same weights.
        let mut outs = Vec::with_capacity(tokens.div_ceil(chunk));
        for start in (0..tokens).step_by(chunk) {
            let rows = chunk.min(tokens - start);
            let shared_out = shared.map(|s| s.out.narrow(0, start, rows)).transpose()?;
            let shared_gate = shared
                .and_then(|s| s.precomputed_gate)
                .map(|g| g.narrow(0, start, rows))
                .transpose()?;
            let shared_chunk = shared_out
                .as_ref()
                .zip(shared)
                .map(|(out, s)| SharedExpert {
                    out,
                    gate_weight: s.gate_weight,
                    precomputed_gate: shared_gate.as_ref(),
                });
            let part = moe_decode_layers(
                layers.0,
                layers.1,
                layers.2,
                &x.narrow(0, start, rows)?,
                &indices.narrow(0, start, rows)?,
                &topk_weights.narrow(0, start, rows)?,
                shared_chunk.as_ref(),
            )?;
            let Some(part) = part else {
                return Ok(None);
            };
            outs.push(part);
        }
        return Ok(Some(Tensor::cat(&outs, 0)?));
    }
    let shared = match shared {
        Some(s)
            if s.out.dims() == [tokens, hidden]
                && s.gate_weight.elem_count() == hidden
                && s.out.dtype() == DType::F16
                && s.gate_weight.dtype() == DType::F16 =>
        {
            Some((
                s.out.contiguous()?,
                aligned(&s.gate_weight.reshape(hidden)?)?,
            ))
        }
        Some(_) => return Ok(None),
        None => None,
    };
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    let capturing = [gate.gpu, up.gpu, down.gpu]
        .into_iter()
        .map(|gpu| runtime::retain_iq(gpu, &stream))
        .collect::<Result<Vec<_>>>()?
        .contains(&true);
    let x = aligned(x)?;
    let indices = indices.contiguous()?;
    let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
    // Safety: the first kernel writes every route row of `act` and every token's `shared_gate` (with a shared expert),
    // the second every row of `out`.
    let (act, out, shared_gate) = unsafe {
        (
            Tensor::empty((tokens * topk, geometry.inter), DType::F16, x.device())?,
            Tensor::empty((tokens, hidden), DType::F16, x.device())?,
            shared
                .as_ref()
                .map(|_| Tensor::empty(tokens, DType::F32, x.device()))
                .transpose()?,
        )
    };
    let args = MoeDecodeArgs {
        x: device_ptr::<f16>(&x)? as *const c_void,
        gate: gate_plane.raw.ptr()? as *const u8,
        up: up_plane.raw.ptr()? as *const u8,
        down: down_plane.raw.ptr()? as *const u8,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
        shared_out: shared
            .as_ref()
            .map_or(Ok(0), |(out, _)| device_ptr::<f16>(out))? as *const c_void,
        shared_gate_weight: shared
            .as_ref()
            .map_or(Ok(0), |(_, weight)| device_ptr::<f16>(weight))?
            as *const c_void,
        shared_gate: shared_gate.as_ref().map_or(Ok(0), device_ptr::<f32>)? as *mut f32,
        act: device_ptr::<f16>(&act)? as *mut c_void,
        out: device_ptr::<f16>(&out)? as *mut c_void,
        gate_row_bytes: gate_plane.row_bytes as u64,
        down_row_bytes: down_plane.row_bytes as u64,
        gate_type: gate_plane.dtype,
        down_type: down_plane.dtype,
        down_column_offset: down_plane.column_offset as i32,
        tokens: tokens as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: geometry.inter as i32,
    };
    let status = unsafe { mistralrs_v100_gguf_moe_decode(&args, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 GGUF MoE decode failed with CUDA status {status}");
    }
    if capturing {
        let shared_tensors = shared.iter().flat_map(|(out, weight)| [out, weight]);
        for tensor in [&x, &indices, &topk_weights, &act, &out]
            .into_iter()
            .chain(shared_tensors)
            .chain(shared_gate.as_ref())
        {
            runtime::retain_iq_tensor(tensor)?;
        }
    }
    Ok(Some(out))
}

/// `t` contiguous with its first element on a 16-byte boundary, copied when the view is not.
fn aligned(t: &Tensor) -> Result<Tensor> {
    let t = t.contiguous()?;
    if device_ptr::<f16>(&t)?.is_multiple_of(VECTOR_BYTES) {
        Ok(t)
    } else {
        t.copy()
    }
}
