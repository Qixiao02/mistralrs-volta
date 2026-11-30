mod staged;
pub use staged::{ExpertCacheStats, Glm5ExpertCacheStats, Glm5StagedExperts, StagedExperts};

use std::ffi::c_void;

use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};
use half::f16;

use super::iq::TiledPlane;
use super::runtime;
use crate::{
    v100::{decode_chunk_tokens, device_ptr},
    QuantMethod,
};

const VECTOR_BYTES: u64 = 16;
const HALF2_BYTES: u64 = 4;
pub const PREFILL_CHUNK_TOKENS: usize = 8192;
pub const DEFAULT_SWIGLU_LIMIT: f32 = 10.0;

#[repr(C)]
pub(crate) struct MoeArgs {
    pub(crate) x: *const c_void,
    pub(crate) gate: *const u8,
    pub(crate) up: *const u8,
    pub(crate) down: *const u8,
    pub(crate) ids: *const u32,
    pub(crate) route_weights: *const f32,
    pub(crate) shared_out: *const c_void,
    pub(crate) act: *mut c_void,
    pub(crate) out: *mut f32,
    pub(crate) gate_row_bytes: u64,
    pub(crate) up_row_bytes: u64,
    pub(crate) down_row_bytes: u64,
    pub(crate) gate_type: i32,
    pub(crate) up_type: i32,
    pub(crate) down_type: i32,
    pub(crate) tokens: i32,
    pub(crate) topk: i32,
    pub(crate) hidden: i32,
    pub(crate) inter: i32,
    pub(crate) swiglu_limit: f32,
}

#[repr(C)]
struct RouteScatterArgs {
    input: *const c_void,
    routes: *const u32,
    output: *mut c_void,
    rows: u64,
    hidden: u64,
}

extern "C" {
    pub(crate) fn mistralrs_v100_glm5_moe_decode_supported(
        gate_type: i32,
        up_type: i32,
        down_type: i32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        inter: i32,
    ) -> bool;
    pub(crate) fn mistralrs_v100_glm5_moe_decode(args: *const MoeArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_glm5_moe_swiglu_tail(
        gate: *const c_void,
        up: *const c_void,
        weights: *const f32,
        act: *mut c_void,
        rows: u64,
        inter: i32,
        swiglu_limit: f32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_glm5_moe_route_sum(
        down: *const c_void,
        shared_out: *const c_void,
        out: *mut f32,
        tokens: u64,
        topk: i32,
        hidden: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_glm5_moe_route_scatter(
        args: *const RouteScatterArgs,
        stream: CUstream,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
}

impl Geometry {
    pub(crate) fn of(gate: &TiledPlane, up: &TiledPlane, down: &TiledPlane) -> Option<Self> {
        let (&[experts, inter, hidden], &[down_experts, down_n, down_k]) = (gate.shape, down.shape)
        else {
            return None;
        };
        (up.shape == gate.shape
            && gate.column_offset == 0
            && up.column_offset == 0
            && down.column_offset == 0
            && down_experts == experts
            && down_n == hidden
            && down_k == inter)
            .then_some(Self { hidden, inter })
    }
}

pub(crate) fn aligned(t: &Tensor, alignment: u64) -> Result<Tensor> {
    let t = t.contiguous()?;
    if device_ptr::<f16>(&t)?.is_multiple_of(alignment) {
        Ok(t)
    } else {
        t.force_contiguous()
    }
}

#[derive(Clone, Copy)]
pub struct Glm5MoeOrder<'a> {
    pub gate: &'a dyn QuantMethod,
    pub up: &'a dyn QuantMethod,
    pub down: &'a dyn QuantMethod,
    pub swiglu_limit: f32,
}

impl<'a> Glm5MoeOrder<'a> {
    pub fn new(
        gate: &'a dyn QuantMethod,
        up: &'a dyn QuantMethod,
        down: &'a dyn QuantMethod,
        swiglu_limit: f32,
    ) -> Self {
        Self {
            gate,
            up,
            down,
            swiglu_limit,
        }
    }

    pub fn decode(
        &self,
        x: &Tensor,
        indices: &Tensor,
        route_weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        decode(self, x, indices, route_weights, shared)
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        ids: &Tensor,
        route_weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        moe_forward_order(self, xs, ids, route_weights, shared)
    }
}

pub fn decode(
    order: &Glm5MoeOrder<'_>,
    x: &Tensor,
    indices: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let (Some(gate), Some(up), Some(down)) = (
        order.gate.v100_gguf_plane(),
        order.up.v100_gguf_plane(),
        order.down.v100_gguf_plane(),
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
        || route_weights.dims() != indices.dims()
        || indices.dtype() != DType::U32
        || x.dtype() != DType::F16
        || shared.is_some_and(|s| s.dims() != [tokens, hidden] || s.dtype() != DType::F16)
    {
        return Ok(None);
    }
    let supported = |rows: usize| unsafe {
        mistralrs_v100_glm5_moe_decode_supported(
            gate_plane.dtype,
            up_plane.dtype,
            down_plane.dtype,
            rows as i32,
            topk as i32,
            hidden as i32,
            geometry.inter as i32,
        )
    };
    let Some(chunk) = decode_chunk_tokens(tokens, supported) else {
        return Ok(None);
    };
    if chunk < tokens {
        let mut outs = Vec::with_capacity(tokens.div_ceil(chunk));
        for start in (0..tokens).step_by(chunk) {
            let rows = chunk.min(tokens - start);
            let shared_rows = shared.map(|s| s.narrow(0, start, rows)).transpose()?;
            let part = decode(
                order,
                &x.narrow(0, start, rows)?,
                &indices.narrow(0, start, rows)?,
                &route_weights.narrow(0, start, rows)?,
                shared_rows.as_ref(),
            )?;
            let Some(part) = part else {
                return Ok(None);
            };
            outs.push(part);
        }
        return Ok(Some(Tensor::cat(&outs, 0)?));
    }
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let capturing = [gate.gpu, up.gpu, down.gpu]
        .into_iter()
        .map(|gpu| runtime::retain_iq(gpu, &stream))
        .collect::<Result<Vec<_>>>()?
        .contains(&true);
    let x = aligned(x, VECTOR_BYTES)?;
    let indices = indices.contiguous()?;
    let route_weights = route_weights.to_dtype(DType::F32)?.contiguous()?;
    let shared = shared.map(Tensor::contiguous).transpose()?;
    let (act, out) = unsafe {
        (
            Tensor::empty((tokens * topk, geometry.inter), DType::F16, x.device())?,
            Tensor::empty((tokens, hidden), DType::F32, x.device())?,
        )
    };
    let args = MoeArgs {
        x: device_ptr::<f16>(&x)? as *const c_void,
        gate: gate_plane.raw.ptr()? as *const u8,
        up: up_plane.raw.ptr()? as *const u8,
        down: down_plane.raw.ptr()? as *const u8,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        route_weights: device_ptr::<f32>(&route_weights)? as *const f32,
        shared_out: shared.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const c_void,
        act: device_ptr::<f16>(&act)? as *mut c_void,
        out: device_ptr::<f32>(&out)? as *mut f32,
        gate_row_bytes: gate_plane.row_bytes as u64,
        up_row_bytes: up_plane.row_bytes as u64,
        down_row_bytes: down_plane.row_bytes as u64,
        gate_type: gate_plane.dtype,
        up_type: up_plane.dtype,
        down_type: down_plane.dtype,
        tokens: tokens as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: geometry.inter as i32,
        swiglu_limit: order.swiglu_limit,
    };
    let status = unsafe { mistralrs_v100_glm5_moe_decode(&args, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3-Flash MoE decode failed with CUDA status {status}");
    }
    if capturing {
        for tensor in [&x, &indices, &route_weights, &act, &out]
            .into_iter()
            .chain(shared.iter())
        {
            runtime::retain_iq_tensor(tensor)?;
        }
    }
    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
pub fn moe_decode_layers(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    x: &Tensor,
    indices: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
    swiglu_limit: f32,
) -> Result<Option<Tensor>> {
    decode(
        &Glm5MoeOrder::new(gate, up, down, swiglu_limit),
        x,
        indices,
        route_weights,
        shared,
    )
}

pub fn swiglu_tail(
    gate: &Tensor,
    up: &Tensor,
    route_weights: &Tensor,
    swiglu_limit: f32,
) -> Result<Option<Tensor>> {
    let Ok((tokens, topk, inter)) = gate.dims3() else {
        return Ok(None);
    };
    if gate.dtype() != DType::F16
        || up.dtype() != DType::F16
        || up.dims() != gate.dims()
        || route_weights.dims() != [tokens, topk]
        || !inter.is_multiple_of(2)
        || !crate::v100::sm70(gate.device())
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = gate.device() else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let (gate, up) = (aligned(gate, HALF2_BYTES)?, aligned(up, HALF2_BYTES)?);
    let route_weights = route_weights.to_dtype(DType::F32)?.contiguous()?;
    let act = unsafe { Tensor::empty(gate.shape(), DType::F16, gate.device())? };
    let status = unsafe {
        mistralrs_v100_glm5_moe_swiglu_tail(
            device_ptr::<f16>(&gate)? as *const c_void,
            device_ptr::<f16>(&up)? as *const c_void,
            device_ptr::<f32>(&route_weights)? as *const f32,
            device_ptr::<f16>(&act)? as *mut c_void,
            (tokens * topk) as u64,
            inter as i32,
            swiglu_limit,
            stream.cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3-Flash SwiGLU tail failed with CUDA status {status}");
    }
    Ok(Some(act))
}

pub fn route_sum(down: &Tensor, shared: Option<&Tensor>) -> Result<Option<Tensor>> {
    let Ok((tokens, topk, hidden)) = down.dims3() else {
        return Ok(None);
    };
    if down.dtype() != DType::F16
        || shared.is_some_and(|s| s.dims() != [tokens, hidden] || s.dtype() != DType::F16)
        || !crate::v100::sm70(down.device())
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = down.device() else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let down = down.contiguous()?;
    let shared = shared.map(Tensor::contiguous).transpose()?;
    let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, down.device())? };
    let status = unsafe {
        mistralrs_v100_glm5_moe_route_sum(
            device_ptr::<f16>(&down)? as *const c_void,
            shared.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const c_void,
            device_ptr::<f32>(&out)? as *mut f32,
            tokens as u64,
            topk as i32,
            hidden as i32,
            stream.cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3-Flash route sum failed with CUDA status {status}");
    }
    Ok(Some(out))
}

pub(super) fn scatter_grouped_routes(dst: &Tensor, input: &Tensor, routes: &Tensor) -> Result<()> {
    let (_, hidden) = dst.dims2()?;
    let (rows, input_hidden) = input.dims2()?;
    if dst.dtype() != DType::F16
        || input.dtype() != DType::F16
        || routes.dtype() != DType::U32
        || input_hidden != hidden
        || routes.dims() != [rows]
        || ![dst, input, routes].into_iter().all(Tensor::is_contiguous)
        || !input.device().same_device(dst.device())
        || !routes.device().same_device(dst.device())
    {
        candle_core::bail!(
            "grouped route scatter expects contiguous f16 rows and matching u32 indices"
        );
    }
    let Device::Cuda(dev) = dst.device() else {
        candle_core::bail!("grouped route scatter expects CUDA tensors");
    };
    let stream = dev.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    super::uncaptured(&stream)?;
    runtime::retain_graph_tensors([dst, input, routes])?;
    let args = RouteScatterArgs {
        input: device_ptr::<f16>(input)? as *const c_void,
        routes: device_ptr::<u32>(routes)? as *const u32,
        output: device_ptr::<f16>(dst)? as *mut c_void,
        rows: rows as u64,
        hidden: hidden as u64,
    };
    let status = unsafe { mistralrs_v100_glm5_moe_route_scatter(&args, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3-Flash route scatter failed with CUDA status {status}");
    }
    Ok(())
}

pub fn moe_forward_order(
    order: &Glm5MoeOrder<'_>,
    xs: &Tensor,
    ids: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    if let Some(out) = decode(order, xs, ids, route_weights, shared)? {
        return Ok(Some(out));
    }
    let (tokens, hidden) = xs.dims2()?;
    if xs.dtype() != DType::F16 || ids.dims2()?.0 != tokens || !crate::v100::sm70(xs.device()) {
        return Ok(None);
    }
    let mut outs = Vec::with_capacity(tokens.div_ceil(PREFILL_CHUNK_TOKENS));
    for start in (0..tokens).step_by(PREFILL_CHUNK_TOKENS) {
        let rows = PREFILL_CHUNK_TOKENS.min(tokens - start);
        let x = xs.narrow(0, start, rows)?.reshape((rows, 1, hidden))?;
        let ids = ids.narrow(0, start, rows)?.contiguous()?;
        let weights = route_weights.narrow(0, start, rows)?;
        let gate_out = order.gate.gather_forward(&x, &ids)?;
        let up_out = order.up.gather_forward(&x, &ids)?;
        let Some(act) = swiglu_tail(&gate_out, &up_out, &weights, order.swiglu_limit)? else {
            return Ok(None);
        };
        drop((gate_out, up_out));
        let down_out = order.down.gather_forward(&act, &ids)?;
        drop(act);
        let shared_rows = shared.map(|s| s.narrow(0, start, rows)).transpose()?;
        let Some(out) = route_sum(&down_out, shared_rows.as_ref())? else {
            return Ok(None);
        };
        outs.push(out);
    }
    Ok(Some(Tensor::cat(&outs, 0)?))
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    xs: &Tensor,
    ids: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
    swiglu_limit: f32,
) -> Result<Option<Tensor>> {
    moe_forward_order(
        &Glm5MoeOrder::new(gate, up, down, swiglu_limit),
        xs,
        ids,
        route_weights,
        shared,
    )
}
