//! Routed experts of DeepSeek-V4.1 on SM70 over the row-tiled GGUF planes (kernels/v100/v100_gguf_dsv41_moe.cu): IQ2_XXS, IQ2_XS
//! and IQ1_M gate, up and down over hidden 5120, with the clamped SwiGLU (gate max 10, up in [-10, 10]) and the route weight
//! multiplied into the activation before down. A decode call is two fused launches; every other call goes through the stacks'
//! own gathers, the same tail kernel and the route sum, and each projection sums exactly as the per-route expert GEMV does, so
//! the fused result is bit for bit the unfused one. The shared expert (no gate) is not part of the kernels; its f16 partial can be
//! handed in and is added after the routed sum, as the reference adds it to the f32 accumulator.

mod staged;
pub use staged::{
    BalancedGateUp, BalancedStagedExperts, ColdLayer, ColdRing, ColdRingStats, ExpertCacheStats,
    StagedExperts,
};

use std::ffi::c_void;

use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};
use half::f16;

use super::iq::{PackedGpu, TiledPlane};
use super::runtime;
use crate::{
    v100::{decode_chunk_tokens, device_ptr},
    QuantMethod,
};

// The kernels read activation rows as 16-byte vectors and the tail's f16 pairs as 32-bit words.
const VECTOR_BYTES: u64 = 16;
const HALF2_BYTES: u64 = 4;
/// Tokens per call of the unfused composition; one call decodes the F16 copy of every expert of each stack, so a prompt chunk
/// should be as wide as the activations (about 90 MB of gate, up and act and 0.5 GB of down per 8192 tokens) allow.
pub const PREFILL_CHUNK_TOKENS: usize = 8192;

/// `Dsv41MoeArgs` in v100_gguf_dsv41_moe.cu.
#[repr(C)]
struct MoeArgs {
    x: *const c_void,
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    ids: *const u32,
    route_weights: *const f32,
    shared_out: *const c_void,
    act: *mut c_void,
    out: *mut f32,
    gate_row_bytes: u64,
    down_row_bytes: u64,
    gate_type: i32,
    down_type: i32,
    tokens: i32,
    topk: i32,
    hidden: i32,
    inter: i32,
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
    fn mistralrs_v100_dsv41_moe_decode_supported(
        gate_type: i32,
        down_type: i32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        inter: i32,
    ) -> bool;
    fn mistralrs_v100_dsv41_moe_decode(args: *const MoeArgs, stream: CUstream) -> i32;
    fn mistralrs_v100_dsv41_swiglu_tail(
        gate: *const c_void,
        up: *const c_void,
        weights: *const f32,
        act: *mut c_void,
        rows: u64,
        inter: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_route_sum(
        down: *const c_void,
        shared_out: *const c_void,
        out: *mut f32,
        tokens: u64,
        topk: i32,
        hidden: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_route_scatter(args: *const RouteScatterArgs, stream: CUstream) -> i32;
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
            && down.column_offset == 0
            && down_experts == experts
            && down_n == hidden
            && down_k == inter)
            .then_some(Self { hidden, inter })
    }
}

/// `t` contiguous with its first element on a boundary of `alignment` bytes, copied when the view is not.
fn aligned(t: &Tensor, alignment: u64) -> Result<Tensor> {
    let t = t.contiguous()?;
    if device_ptr::<f16>(&t)?.is_multiple_of(alignment) {
        Ok(t)
    } else {
        t.force_contiguous()
    }
}

/// `sum_k down_k(silu(min(gate_k(x), 10)) * clamp(up_k(x), -10, 10) * w_k)` over each token's routed experts, plus the shared
/// expert's partial when given, for `x: [tokens, hidden]` f16, u32 `indices` and f32 `route_weights` of `[tokens, topk]`
/// (already normalized and scaled), `shared: [tokens, hidden]` f16. Returns `[tokens, hidden]` f32, or `None` when the layers are
/// not tiled IQ2_XXS / IQ2_XS / IQ1_M stacks of a width the fused kernels take.
pub fn moe_decode_layers(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    x: &Tensor,
    indices: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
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
        || route_weights.dims() != indices.dims()
        || indices.dtype() != DType::U32
        || x.dtype() != DType::F16
        || shared.is_some_and(|s| s.dims() != [tokens, hidden] || s.dtype() != DType::F16)
    {
        return Ok(None);
    }
    let supported = |rows: usize| unsafe {
        mistralrs_v100_dsv41_moe_decode_supported(
            gate_plane.dtype,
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
            let part = moe_decode_layers(
                layers.0,
                layers.1,
                layers.2,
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
    let capturing = [gate.gpu, up.gpu, down.gpu]
        .into_iter()
        .map(|gpu| runtime::retain_iq(gpu, &stream))
        .collect::<Result<Vec<_>>>()?
        .contains(&true);
    let x = aligned(x, VECTOR_BYTES)?;
    let indices = indices.contiguous()?;
    let route_weights = route_weights.to_dtype(DType::F32)?.contiguous()?;
    let shared = shared.map(Tensor::contiguous).transpose()?;
    // Safety: the first kernel writes every route row of `act`, the second every row of `out`.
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
        down_row_bytes: down_plane.row_bytes as u64,
        gate_type: gate_plane.dtype,
        down_type: down_plane.dtype,
        tokens: tokens as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: geometry.inter as i32,
    };
    let status = unsafe { mistralrs_v100_dsv41_moe_decode(&args, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 MoE decode failed with CUDA status {status}");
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

/// The clamped SwiGLU of `gate` and `up` (`[tokens, topk, inter]` f16, as the experts' gathers return them) times `route_weights`
/// (`[tokens, topk]`): `f16(silu(min(gate, 10)) * clamp(up, -10, 10) * w)`. `None` off SM70 or for other dtypes or shapes.
pub fn swiglu_tail(gate: &Tensor, up: &Tensor, route_weights: &Tensor) -> Result<Option<Tensor>> {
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
    let (gate, up) = (aligned(gate, HALF2_BYTES)?, aligned(up, HALF2_BYTES)?);
    let route_weights = route_weights.to_dtype(DType::F32)?.contiguous()?;
    // Safety: the kernel writes every element.
    let act = unsafe { Tensor::empty(gate.shape(), DType::F16, gate.device())? };
    let status = unsafe {
        mistralrs_v100_dsv41_swiglu_tail(
            device_ptr::<f16>(&gate)? as *const c_void,
            device_ptr::<f16>(&up)? as *const c_void,
            device_ptr::<f32>(&route_weights)? as *const f32,
            device_ptr::<f16>(&act)? as *mut c_void,
            (tokens * topk) as u64,
            inter as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 SwiGLU tail failed with CUDA status {status}");
    }
    Ok(Some(act))
}

/// The f32 sum over each token's topk rows of `down` (`[tokens, topk, hidden]` f16) in slot order, plus `shared`
/// (`[tokens, hidden]` f16) when given. `None` off SM70 or for other dtypes or shapes.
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
    let down = down.contiguous()?;
    let shared = shared.map(Tensor::contiguous).transpose()?;
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, down.device())? };
    let status = unsafe {
        mistralrs_v100_dsv41_route_sum(
            device_ptr::<f16>(&down)? as *const c_void,
            shared.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const c_void,
            device_ptr::<f32>(&out)? as *mut f32,
            tokens as u64,
            topk as i32,
            hidden as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 route sum failed with CUDA status {status}");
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
    // Safety: the planner supplies unique in-range routes and an output disjoint from every input group.
    let status = unsafe { mistralrs_v100_dsv41_route_scatter(&args, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 route scatter failed with CUDA status {status}");
    }
    Ok(())
}

/// The routed experts of one layer for `xs: [tokens, hidden]` f16: the fused decode when it takes the call, else the stacks'
/// gathers (the per-route expert GEMV, or the F16 copies and wide GEMMs of a prompt) in chunks of `PREFILL_CHUNK_TOKENS`,
/// the tail kernel and the route sum. Returns `[tokens, hidden]` f32, or `None` off SM70 or for dtypes the kernels don't take.
pub fn moe_forward(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    xs: &Tensor,
    ids: &Tensor,
    route_weights: &Tensor,
    shared: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    if let Some(out) = moe_decode_layers(gate, up, down, xs, ids, route_weights, shared)? {
        return Ok(Some(out));
    }
    let (tokens, hidden) = xs.dims2()?;
    if xs.dtype() != DType::F16 || ids.dims2()?.0 != tokens || !crate::v100::sm70(xs.device()) {
        return Ok(None);
    }
    let planes = match (
        gate.v100_gguf_plane(),
        up.v100_gguf_plane(),
        down.v100_gguf_plane(),
    ) {
        (Some(g), Some(u), Some(d))
            if g.gpu.device_prefill_supported()
                && u.gpu.device_prefill_supported()
                && d.gpu.device_prefill_supported() =>
        {
            Some((g.gpu, u.gpu, d.gpu))
        }
        _ => None,
    };
    let mut outs = Vec::with_capacity(tokens.div_ceil(PREFILL_CHUNK_TOKENS));
    for start in (0..tokens).step_by(PREFILL_CHUNK_TOKENS) {
        let rows = PREFILL_CHUNK_TOKENS.min(tokens - start);
        let x = xs.narrow(0, start, rows)?.reshape((rows, 1, hidden))?;
        let ids = ids.narrow(0, start, rows)?.contiguous()?;
        let weights = route_weights.narrow(0, start, rows)?;
        let down_out = match planes {
            Some((g, u, d)) => {
                let (act, scratch) =
                    match PackedGpu::forward_resident_glu_with_scratch(g, u, &x, &ids, &weights)? {
                        Some((act, scratch)) => (act, scratch),
                        None => {
                            let (gate_out, up_out, scratch) =
                                PackedGpu::forward_resident_pair_with_scratch(g, u, &x, &ids)?;
                            let Some(act) = swiglu_tail(&gate_out, &up_out, &weights)? else {
                                return Ok(None);
                            };
                            (act, scratch)
                        }
                    };
                let scratch = scratch.filter(|_| g.same_resident_tables(d));
                d.forward_resident_with_scratch(&act, &ids, scratch)?
            }
            None => {
                let gate_out = gate.gather_forward(&x, &ids)?;
                let up_out = up.gather_forward(&x, &ids)?;
                let Some(act) = swiglu_tail(&gate_out, &up_out, &weights)? else {
                    return Ok(None);
                };
                drop((gate_out, up_out));
                down.gather_forward(&act, &ids)?
            }
        };
        let shared_rows = shared.map(|s| s.narrow(0, start, rows)).transpose()?;
        let Some(out) = route_sum(&down_out, shared_rows.as_ref())? else {
            return Ok(None);
        };
        outs.push(out);
    }
    Ok(Some(Tensor::cat(&outs, 0)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCATTER_TOKENS: [usize; 3] = [65, 513, 2048];
    const SCATTER_TOPK: usize = 6;
    const SCATTER_HIDDEN: usize = 5120;
    const SCATTER_GROUP_ROWS: [usize; 4] = [1, 17, 113, 512];
    const SCATTER_ROUTE_STRIDE: usize = 37;
    const SCATTER_ROW_MIX: usize = 65537;
    const SCATTER_COLUMN_MIX: usize = 257;
    const SCATTER_GUARD_ROWS: usize = 2;
    const SCATTER_INPUT_OFFSET: usize = 1;
    const SCATTER_CANARY: u16 = 0x55aa;
    const SCATTER_SPECIAL_BITS: [u16; 16] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x7c00,
        0xfc00, 0x7e00, 0x7d01, 0xfe01, 0xffff,
    ];

    fn scatter_payload(route: usize, column: usize) -> u16 {
        if column < SCATTER_SPECIAL_BITS.len() {
            SCATTER_SPECIAL_BITS[(route + column) % SCATTER_SPECIAL_BITS.len()]
        } else {
            (route.wrapping_mul(SCATTER_ROW_MIX) ^ column.wrapping_mul(SCATTER_COLUMN_MIX)) as u16
        }
    }

    #[test]
    fn grouped_route_scatter_preserves_half_bits_and_canonical_order() -> Result<()> {
        let device = Device::new_cuda_with_stream(0)?;
        for tokens in SCATTER_TOKENS {
            let rows = tokens * SCATTER_TOPK;
            let allocation = Tensor::from_vec(
                vec![f16::from_bits(SCATTER_CANARY); (rows + SCATTER_GUARD_ROWS) * SCATTER_HIDDEN],
                (rows + SCATTER_GUARD_ROWS, SCATTER_HIDDEN),
                &device,
            )?;
            let dst = allocation.narrow(0, 1, rows)?;
            let order: Vec<u32> = (0..rows)
                .map(|i| ((i * SCATTER_ROUTE_STRIDE + tokens) % rows) as u32)
                .collect();
            let mut seen = vec![false; rows];
            for &route in &order {
                assert!(!seen[route as usize]);
                seen[route as usize] = true;
            }
            let mut start = 0;
            let mut group = 0;
            while start < rows {
                let count = SCATTER_GROUP_ROWS[group % SCATTER_GROUP_ROWS.len()].min(rows - start);
                let ids = &order[start..start + count];
                let mut values = vec![f16::from_bits(SCATTER_CANARY); SCATTER_INPUT_OFFSET];
                values.extend(ids.iter().flat_map(|&route| {
                    (0..SCATTER_HIDDEN)
                        .map(move |column| f16::from_bits(scatter_payload(route as usize, column)))
                }));
                let input = Tensor::from_vec(
                    values,
                    SCATTER_INPUT_OFFSET + count * SCATTER_HIDDEN,
                    &device,
                )?
                .narrow(0, SCATTER_INPUT_OFFSET, count * SCATTER_HIDDEN)?
                .reshape((count, SCATTER_HIDDEN))?;
                let routes = Tensor::from_slice(ids, count, &device)?;
                scatter_grouped_routes(&dst, &input, &routes)?;
                start += count;
                group += 1;
            }
            let actual = allocation.flatten_all()?.to_vec1::<f16>()?;
            for (row, values) in actual.chunks_exact(SCATTER_HIDDEN).enumerate() {
                for (column, value) in values.iter().enumerate() {
                    let expected = if row == 0 || row == rows + 1 {
                        SCATTER_CANARY
                    } else {
                        scatter_payload(row - 1, column)
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected,
                        "T={tokens}, row={row}, column={column}"
                    );
                }
            }
        }
        Ok(())
    }
}
