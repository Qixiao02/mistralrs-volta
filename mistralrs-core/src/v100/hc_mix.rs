//! Hyper-connection mixer for decode-sized batches: two kernels in place of the down GEMV, scale, SiLU,
//! up GEMV, stream mix and injection GEMV.

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{QuantMethod, V100GatherPeers};

use crate::cuda::qwen4_exp::dev_ptr;

const VEC_ALIGN_BYTES: u64 = 16;
const U2_ALIGN_BYTES: u64 = 8;
const MAX_GATHER_RANKS: usize = 8;
const HC_UP_PREFILL_ENV: &str = "MISTRALRS_V100_HC_UP_PREFILL";

#[repr(C)]
#[derive(Default)]
struct GatherLayout {
    counters: i64,
    globals: i64,
    packets: i64,
    wide: i64,
    slot_elems: i32,
    wide_elems: i32,
    max_ctas: i32,
    max_globals: i32,
}

mod ffi {
    use core::ffi::c_void;

    use mistralrs_quant::V100GatherPeers;

    extern "C" {
        pub(super) fn mistralrs_v100_push_gather_layout(
            world: i32,
            layout: *mut super::GatherLayout,
        );
        pub(super) fn mistralrs_v100_hc_mix_supported(
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_hc_mix_scratch_floats(
            tokens: i32,
            rank: i32,
            hc: i32,
            world: i32,
        ) -> i64;
        pub(super) fn mistralrs_v100_hc_mix_push_supported(
            tokens: i32,
            hidden: i32,
            n_rows: i32,
            peers: *const V100GatherPeers,
        ) -> bool;
        pub(super) fn mistralrs_v100_hc_mix(
            xn: *const c_void,
            w_down: *const c_void,
            w_inject: *const c_void,
            w_up: *const c_void,
            lo: *mut f32,
            inject: *mut c_void,
            out: *mut c_void,
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
            peers: *const V100GatherPeers,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_hc_combine_supported(hidden: i32) -> bool;
        pub(super) fn mistralrs_v100_hc_combine(
            res: *const c_void,
            block_out: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_hc_allreduce_combine_supported(
            tokens: i32,
            hc: i32,
            hidden: i32,
            world: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_hc_allreduce_combine(
            res: *const c_void,
            partial_out: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            tokens: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            bases: *const u64,
            rank: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_ple_push_gather_add_supported(
            n_tokens: i32,
            hc: i32,
            hidden_local: i32,
            world: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_ple_push_gather_add(
            residual: *const c_void,
            local_out: *const c_void,
            out: *mut c_void,
            n_tokens: i32,
            hc: i32,
            hidden_local: i32,
            bases: *const u64,
            rank: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_hc_up_prefill_supported(
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
            lo_stride: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_hc_up_prefill(
            xn: *const c_void,
            lo_inject: *const c_void,
            w_up: *const c_void,
            out: *mut c_void,
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
            lo_stride: i32,
            stream: i64,
        ) -> i32;
    }
}

fn peer_bases(peers: &V100GatherPeers) -> [u64; MAX_GATHER_RANKS] {
    let mut layout = GatherLayout::default();
    unsafe { ffi::mistralrs_v100_push_gather_layout(peers.world, &mut layout) };
    let mut bases = [0u64; MAX_GATHER_RANKS];
    let world = (peers.world as usize).min(MAX_GATHER_RANKS);
    for (r, slot) in bases.iter_mut().enumerate().take(world) {
        *slot = peers.packets[r] - layout.packets as u64;
    }
    bases
}

/// The mixer's projections; the injection is left out for the final mixer.
pub(crate) struct HcMixLayers<'a> {
    pub(crate) down: &'a dyn QuantMethod,
    pub(crate) up: &'a dyn QuantMethod,
    pub(crate) inject: Option<&'a dyn QuantMethod>,
}

fn plain_f16_weight(layer: &dyn QuantMethod) -> Option<Tensor> {
    let (weight, bias) = layer.unquant_weight_bias()?;
    (bias.is_none() && weight.dtype() == DType::F16 && weight.is_contiguous()).then_some(weight)
}

fn vec_aligned(t: &Tensor) -> Result<bool> {
    Ok(dev_ptr(t)? % VEC_ALIGN_BYTES == 0)
}

fn mix_fallback(reason: &'static str, tokens: usize) {
    mistralrs_quant::v100_warn_fallback_once("hc mix_inject", tokens, || reason.to_string());
}

/// Fused prefill `silu(lo / hc) -> up -> sigmoid -> xn * gate -> stream mean` without materializing `[rows, hc * hidden]`.
pub(crate) fn mix_lo_prefill(
    xn: &Tensor,
    lo_inject: &Tensor,
    rank: usize,
    up_layer: &dyn QuantMethod,
    hc: usize,
) -> Result<Option<Tensor>> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var(HC_UP_PREFILL_ENV).is_ok_and(|v| v == "1")) {
        return Ok(None);
    }
    if xn.dtype() != DType::F16 || lo_inject.dtype() != DType::F16 || !xn.device().is_cuda() {
        return Ok(None);
    }
    let Some(w_up) = plain_f16_weight(up_layer) else {
        return Ok(None);
    };
    let width = xn.dim(D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    let lo_stride = lo_inject.dim(D::Minus1)?;
    if w_up.dims() != [width, rank]
        || lo_inject.elem_count() != tokens * lo_stride
        || !unsafe {
            ffi::mistralrs_v100_hc_up_prefill_supported(
                tokens as i32,
                hidden as i32,
                rank as i32,
                hc as i32,
                lo_stride as i32,
            )
        }
    {
        return Ok(None);
    }
    let mut xn = xn.contiguous()?;
    if !dev_ptr(&xn)?.is_multiple_of(U2_ALIGN_BYTES) {
        xn = xn.copy()?;
    }
    let mut lo_inject = lo_inject.contiguous()?;
    if !dev_ptr(&lo_inject)?.is_multiple_of(U2_ALIGN_BYTES) {
        lo_inject = lo_inject.copy()?;
    }
    if !dev_ptr(&w_up)?.is_multiple_of(U2_ALIGN_BYTES) {
        return Ok(None);
    }
    let mut out_shape = xn.dims().to_vec();
    *out_shape.last_mut().expect("rank >= 1") = hidden;
    let out = unsafe { Tensor::empty(out_shape, DType::F16, xn.device())? };
    mistralrs_quant::v100_retain_capture_tensors([&xn, &lo_inject, &w_up, &out])?;
    let status = unsafe {
        ffi::mistralrs_v100_hc_up_prefill(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&lo_inject)? as *const _,
            dev_ptr(&w_up)? as *const _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            hidden as i32,
            rank as i32,
            hc as i32,
            lo_stride as i32,
            xn.device().as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 hyper-connection prefill up-mix failed with CUDA status {status}");
    }
    Ok(Some(out))
}

/// `(mix(xn), inject(xn))` for `xn: [.., hc * hidden]`, or `None` when the dtype or weights (e.g. after ISQ) don't
/// fit the fused kernels. A batch past the kernels' row cap runs as several launches. With `gather`, both
/// projections run sharded over the tensor-parallel ranks and gather their results in-kernel; whether they do
/// depends only on shapes, so all ranks agree.
pub(crate) fn mix_inject(
    xn: &Tensor,
    layers: &HcMixLayers<'_>,
    hc: usize,
    gather: Option<&V100GatherPeers>,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = xn.dim(D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    let Some(rank) = plain_f16_weight(layers.down).and_then(|w| w.dim(0).ok()) else {
        return mix_inject_rows(xn, layers, hc, gather);
    };
    let supported = |rows: usize| unsafe {
        ffi::mistralrs_v100_hc_mix_supported(rows as i32, hidden as i32, rank as i32, hc as i32)
    };
    let chunk = match mistralrs_quant::v100_decode_chunk_tokens(tokens, supported) {
        Some(chunk) if chunk < tokens => chunk,
        _ => return mix_inject_rows(xn, layers, hc, gather),
    };
    let flat = xn.reshape((tokens, width))?;
    let (mut mixed, mut injected) = (Vec::new(), Vec::new());
    for start in (0..tokens).step_by(chunk) {
        let rows = chunk.min(tokens - start);
        let Some((h, inject)) = mix_inject_rows(&flat.narrow(0, start, rows)?, layers, hc, gather)?
        else {
            return Ok(None);
        };
        mixed.push(h);
        injected.extend(inject);
    }
    let mut shape = xn.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = hidden;
    let mixed = Tensor::cat(&mixed, 0)?.reshape(shape.clone())?;
    *shape.last_mut().expect("rank >= 1") = hc;
    let injected = (!injected.is_empty())
        .then(|| Tensor::cat(&injected, 0)?.reshape(shape))
        .transpose()?;
    Ok(Some((mixed, injected)))
}

fn mix_inject_rows(
    xn: &Tensor,
    layers: &HcMixLayers<'_>,
    hc: usize,
    gather: Option<&V100GatherPeers>,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = xn.dim(D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    if xn.dtype() != DType::F16 || !xn.device().is_cuda() {
        mix_fallback("dtype_or_device", tokens);
        return Ok(None);
    }
    let (Some(down), Some(up)) = (plain_f16_weight(layers.down), plain_f16_weight(layers.up))
    else {
        mix_fallback("weights", tokens);
        return Ok(None);
    };
    let inject_w = match layers.inject {
        Some(layer) => match plain_f16_weight(layer) {
            Some(w) => Some(w),
            None => {
                mix_fallback("inject_weights", tokens);
                return Ok(None);
            }
        },
        None => None,
    };
    let rank = down.dim(0)?;
    let supported = unsafe {
        ffi::mistralrs_v100_hc_mix_supported(tokens as i32, hidden as i32, rank as i32, hc as i32)
    };
    if !supported
        || down.dims() != [rank, width]
        || up.dims() != [width, rank]
        || inject_w.as_ref().is_some_and(|w| w.dims() != [hc, width])
    {
        mix_fallback("unsupported_or_shape", tokens);
        return Ok(None);
    }
    let mut xn = xn.contiguous()?;
    // Ranks must not diverge on alignment while gathering, so an unaligned view is copied.
    if !vec_aligned(&xn)? {
        xn = xn.copy()?;
    }
    for t in [&down, &up].into_iter().chain(inject_w.as_ref()) {
        if !vec_aligned(t)? {
            mix_fallback("unaligned_weight", tokens);
            return Ok(None);
        }
    }
    let gather = gather.filter(|peers| unsafe {
        let n_rows = rank + inject_w.as_ref().map_or(0, |_| hc);
        ffi::mistralrs_v100_hc_mix_push_supported(
            tokens as i32,
            hidden as i32,
            n_rows as i32,
            *peers,
        )
    });

    let device = xn.device();
    let mut out_shape = xn.dims().to_vec();
    *out_shape.last_mut().expect("rank >= 1") = hidden;
    let mut inject_shape = out_shape.clone();
    *inject_shape.last_mut().expect("rank >= 1") = hc;
    let world = gather.map_or(1, |peers| peers.world);
    let scratch_floats = unsafe {
        ffi::mistralrs_v100_hc_mix_scratch_floats(tokens as i32, rank as i32, hc as i32, world)
    } as usize;
    // Safety: the kernels write every output element before anything reads them.
    let (lo, out, inject) = unsafe {
        (
            Tensor::empty(scratch_floats, DType::F32, device)?,
            Tensor::empty(out_shape, DType::F16, device)?,
            inject_w
                .as_ref()
                .map(|_| Tensor::empty(inject_shape, DType::F16, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([&xn, &down, &up, &lo, &out])?;
    if let Some(w) = &inject_w {
        mistralrs_quant::v100_retain_capture_tensors([w])?;
    }
    if let Some(inj) = &inject {
        mistralrs_quant::v100_retain_capture_tensors([inj])?;
    }
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_hc_mix(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&down)? as *const _,
            opt_ptr(inject_w.as_ref())? as *const _,
            dev_ptr(&up)? as *const _,
            dev_ptr(&lo)? as *mut f32,
            opt_ptr(inject.as_ref())? as *mut _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            hidden as i32,
            rank as i32,
            hc as i32,
            gather.map_or(std::ptr::null(), |peers| peers as *const V100GatherPeers),
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 hyper-connection mix failed with CUDA status {status}");
    }
    Ok(Some((out, inject)))
}

/// `res + block_out * 2 * sigmoid(inject / hc)` per stream and, with `next_norm` (f32 `[hc * hidden]`), the next
/// mixer's grouped norm of it, each row held in registers between the two; `None` off f16 or for widths the
/// kernel doesn't tile.
pub(crate) fn combine(
    res: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = res.dim(D::Minus1)?;
    let hidden = width / hc;
    if [res, block_out, inject]
        .iter()
        .any(|t| t.dtype() != DType::F16)
        || next_norm.is_some_and(|w| w.dtype() != DType::F32)
        || !res.device().is_cuda()
        || !unsafe { ffi::mistralrs_v100_hc_combine_supported(hidden as i32) }
    {
        return Ok(None);
    }
    let res = res.contiguous()?;
    let block_out = block_out.contiguous()?;
    let inject = inject.contiguous()?;
    let next_norm = next_norm.map(Tensor::contiguous).transpose()?;
    for t in [&res, &block_out].into_iter().chain(next_norm.as_ref()) {
        if !vec_aligned(t)? {
            return Ok(None);
        }
    }
    let rows = res.elem_count() / hidden;
    let device = res.device();
    // Safety: the kernel writes every element of `out`, and of `xn` when it is allocated.
    let (out, xn) = unsafe {
        (
            Tensor::empty(res.dims(), DType::F16, device)?,
            next_norm
                .as_ref()
                .map(|_| Tensor::empty(res.dims(), DType::F16, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([&res, &block_out, &inject, &out])?;
    if let Some(w) = &next_norm {
        mistralrs_quant::v100_retain_capture_tensors([w])?;
    }
    if let Some(x) = &xn {
        mistralrs_quant::v100_retain_capture_tensors([x])?;
    }
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_hc_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(&block_out)? as *const _,
            dev_ptr(&inject)? as *const _,
            dev_ptr(&out)? as *mut _,
            opt_ptr(next_norm.as_ref())? as *const f32,
            opt_ptr(xn.as_ref())? as *mut _,
            rows as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 hyper-connection combine failed with CUDA status {status}");
    }
    Ok(Some((out, xn)))
}

pub(crate) fn can_allreduce_combine(
    tokens: usize,
    hc: usize,
    hidden: usize,
    peers: Option<&V100GatherPeers>,
) -> bool {
    let Some(peers) = peers else {
        return false;
    };
    unsafe {
        ffi::mistralrs_v100_hc_allreduce_combine_supported(
            tokens as i32,
            hc as i32,
            hidden as i32,
            peers.world,
        )
    }
}

/// Fused NVLink P2P FP32 sum of `partial_out`, per-stream HC combine with `res`, and optional `next_norm`.
pub(crate) fn allreduce_combine(
    res: &Tensor,
    partial_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
    peers: &V100GatherPeers,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = res.dim(D::Minus1)?;
    let hidden = width / hc;
    let tokens = res.elem_count() / width;
    if res.dtype() != DType::F16
        || inject.dtype() != DType::F16
        || !matches!(partial_out.dtype(), DType::F16 | DType::F32)
        || next_norm.is_some_and(|w| w.dtype() != DType::F32)
        || !res.device().is_cuda()
        || partial_out.elem_count() != tokens * hidden
        || inject.elem_count() != tokens * hc
        || !can_allreduce_combine(tokens, hc, hidden, Some(peers))
    {
        return Ok(None);
    }
    let mut res = res.contiguous()?;
    // Ranks must not diverge on alignment during an NVLink P2P collective, so unaligned views are copied.
    if !vec_aligned(&res)? {
        res = res.copy()?;
    }
    let mut partial_out = if partial_out.dtype() == DType::F16 {
        partial_out.contiguous()?
    } else {
        partial_out.to_dtype(DType::F16)?.contiguous()?
    };
    if !vec_aligned(&partial_out)? {
        partial_out = partial_out.copy()?;
    }
    let inject = inject.contiguous()?;
    let mut next_norm = next_norm.map(Tensor::contiguous).transpose()?;
    if let Some(w) = &next_norm {
        if !vec_aligned(w)? {
            next_norm = Some(w.copy()?);
        }
    }
    let bases = peer_bases(peers);
    let device = res.device();
    // Safety: the kernel writes every element of `out`, and of `xn` when allocated.
    let (out, xn) = unsafe {
        (
            Tensor::empty(res.dims(), DType::F16, device)?,
            next_norm
                .as_ref()
                .map(|_| Tensor::empty(res.dims(), DType::F16, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([&res, &partial_out, &inject, &out])?;
    if let Some(w) = &next_norm {
        mistralrs_quant::v100_retain_capture_tensors([w])?;
    }
    if let Some(x) = &xn {
        mistralrs_quant::v100_retain_capture_tensors([x])?;
    }
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_hc_allreduce_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(&partial_out)? as *const _,
            dev_ptr(&inject)? as *const _,
            dev_ptr(&out)? as *mut _,
            opt_ptr(next_norm.as_ref())? as *const f32,
            opt_ptr(xn.as_ref())? as *mut _,
            tokens as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            bases.as_ptr(),
            peers.rank,
            peers.world,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!(
            "v100 hyper-connection allreduce combine failed with CUDA status {status}"
        );
    }
    Ok(Some((out, xn)))
}

pub(crate) fn ple_push_gather_add_residual(
    residual: &Tensor,
    local_out: &Tensor,
    hc: usize,
    hidden_local: usize,
    peers: &V100GatherPeers,
) -> Result<Option<Tensor>> {
    let world = peers.world as usize;
    let row_width = hc * world * hidden_local;
    if row_width == 0
        || residual.dtype() != DType::F16
        || local_out.dtype() != DType::F16
        || !residual.device().is_cuda()
        || !local_out.device().same_device(residual.device())
        || !residual.elem_count().is_multiple_of(row_width)
    {
        return Ok(None);
    }
    let n_tokens = residual.elem_count() / row_width;
    if local_out.elem_count() != n_tokens * hc * hidden_local
        || !unsafe {
            ffi::mistralrs_v100_ple_push_gather_add_supported(
                n_tokens as i32,
                hc as i32,
                hidden_local as i32,
                peers.world,
            )
        }
    {
        return Ok(None);
    }
    // Ranks must not diverge on alignment during an NVLink P2P collective, so unaligned views are copied.
    let mut residual = residual.contiguous()?;
    if !vec_aligned(&residual)? {
        residual = residual.copy()?;
    }
    let mut local_out = local_out.contiguous()?;
    if !vec_aligned(&local_out)? {
        local_out = local_out.copy()?;
    }
    let bases = peer_bases(peers);
    let device = residual.device();
    // Safety: the kernel writes every element of `out`.
    let out = unsafe { Tensor::empty(residual.dims(), DType::F16, device)? };
    mistralrs_quant::v100_retain_capture_tensors([&residual, &local_out, &out])?;
    let status = unsafe {
        ffi::mistralrs_v100_ple_push_gather_add(
            dev_ptr(&residual)? as *const _,
            dev_ptr(&local_out)? as *const _,
            dev_ptr(&out)? as *mut _,
            n_tokens as i32,
            hc as i32,
            hidden_local as i32,
            bases.as_ptr(),
            peers.rank,
            peers.world,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 PLE push gather add failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_core::{DType, Device, Result, Tensor, D};
    use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

    use super::{combine, mix_inject, HcMixLayers};

    const HC: usize = 4;
    const HIDDEN: usize = 256;
    const RANK: usize = 40;

    fn linear(
        out_dim: usize,
        in_dim: usize,
        scale: f64,
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        let w =
            (Tensor::randn(0f32, 1.0, (out_dim, in_dim), device)? * scale)?.to_dtype(DType::F16)?;
        Ok(Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(candle_nn::Linear::new(w, None)),
        )?))
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    }

    #[test]
    fn fused_mix_matches_unfused_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let width = HC * HIDDEN;
        let down = linear(RANK, width, 0.05, &device)?;
        let up = linear(width, RANK, 0.2, &device)?;
        let inject = linear(HC, width, 0.05, &device)?;
        for tokens in [1, 3, 8, 9, 32, 37, 40, 64] {
            let xn = Tensor::randn(0f32, 1.0, (1, tokens, width), &device)?.to_dtype(DType::F16)?;
            let layers = HcMixLayers {
                down: &*down,
                up: &*up,
                inject: Some(&*inject),
            };
            let (mixed, injected) =
                mix_inject(&xn, &layers, HC, None)?.expect("shape is supported");

            let lo = down.forward(&xn)?.to_dtype(DType::F32)?;
            let lo = candle_nn::ops::silu(&(lo / HC as f64)?)?;
            let gate = up
                .forward(&lo.to_dtype(DType::F16)?)?
                .to_dtype(DType::F32)?;
            let reference = (xn.to_dtype(DType::F32)? * candle_nn::ops::sigmoid(&gate)?)?
                .reshape((1, tokens, HC, HIDDEN))?
                .mean(D::Minus2)?;
            assert_eq!(mixed.dims(), [1, tokens, HIDDEN]);
            assert!(max_diff(&mixed, &reference)? < 0.02, "mix, {tokens} tokens");
            let injected = injected.expect("injection requested");
            assert_eq!(injected.dims(), [1, tokens, HC]);
            assert!(
                max_diff(&injected, &inject.forward(&xn)?)? < 0.02,
                "inject, {tokens} tokens"
            );
        }
        let xn = Tensor::randn(0f32, 1.0, (65, width), &device)?.to_dtype(DType::F16)?;
        let layers = HcMixLayers {
            down: &*down,
            up: &*up,
            inject: None,
        };
        assert!(
            mix_inject(&xn, &layers, HC, None)?.is_none(),
            "prompt-sized batches past DECODE_CHUNK_MAX_ROWS decline fused decode"
        );
        Ok(())
    }

    // The sharded call in one process: `world` ranks spread over up to four devices (two ranks per device at eight),
    // each with its own stream and push buffer, reading each other's packets through peer access.
    mod sharded {
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        use candle_core::cuda::cudarc::driver::{sys, CudaContext, CudaEvent};
        use candle_core::{DType, Device, Result, Tensor};
        use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear, V100GatherPeers};

        use super::super::{ffi, mix_inject, HcMixLayers};

        const HIDDEN: usize = 2560;
        const LOWRANK: usize = 320;
        const MAX_RANKS: usize = 8;
        const WATCHDOG: Duration = Duration::from_secs(120);
        const MODULE_LOADING_ENV: &str = "CUDA_MODULE_LOADING";

        // The gather region of a push buffer, as mistralrs-quant lays it out.
        #[repr(C)]
        #[derive(Default)]
        struct GatherLayout {
            counters: i64,
            globals: i64,
            packets: i64,
            wide: i64,
            slot_elems: i32,
            wide_elems: i32,
            max_ctas: i32,
            max_globals: i32,
        }

        extern "C" {
            fn mistralrs_v100_push_ar_alloc(
                world: i32,
                buffer: *mut *mut c_void,
                handle: *mut c_void,
            ) -> i32;
            fn mistralrs_v100_push_ar_free(buffer: *mut c_void) -> i32;
            fn mistralrs_v100_push_gather_layout(world: i32, layout: *mut GatherLayout);
        }

        fn context(device: &Device) -> Result<Arc<CudaContext>> {
            let Device::Cuda(cuda) = device else {
                candle_core::bail!("a CUDA device is needed");
            };
            Ok(cuda.cuda_stream().context().clone())
        }

        fn bind(device: &Device) -> Result<()> {
            context(device)?
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)
        }

        /// A pinned word the ranks' streams wait on, so every call is queued before any kernel starts: kernels
        /// spinning on their peers would otherwise fill the SMs a co-located rank's first kernel needs. The driver
        /// blocks a lazy kernel load while a stream waits, so the tests need `CUDA_MODULE_LOADING=EAGER`.
        struct Gate(*mut u32);

        impl Gate {
            fn new() -> Result<Self> {
                let mut word = std::ptr::null_mut();
                let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
                let status = unsafe { sys::cuMemHostAlloc(&mut word, size_of::<u32>(), flags) };
                if status != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("gate allocation failed: {status:?}");
                }
                let word = word.cast::<u32>();
                unsafe { word.write_volatile(0) };
                Ok(Self(word))
            }

            /// Makes `device`'s stream wait until the gate opens.
            fn hold(&self, device: &Device) -> Result<()> {
                let Device::Cuda(cuda) = device else {
                    candle_core::bail!("a CUDA device is needed");
                };
                bind(device)?;
                // With unified addressing the pinned word's host address is also its device address.
                let status = unsafe {
                    sys::cuStreamWaitValue32_v2(
                        cuda.cuda_stream().cu_stream(),
                        self.0 as usize as sys::CUdeviceptr,
                        1,
                        sys::CUstreamWaitValue_flags_enum::CU_STREAM_WAIT_VALUE_GEQ as u32,
                    )
                };
                if status != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("stream wait on the gate failed: {status:?}");
                }
                Ok(())
            }

            fn open(&self) {
                std::sync::atomic::fence(Ordering::SeqCst);
                unsafe { self.0.write_volatile(1) };
            }
        }

        impl Drop for Gate {
            fn drop(&mut self) {
                self.open();
                unsafe { sys::cuMemFreeHost(self.0.cast()) };
            }
        }

        struct Host {
            down: Tensor,
            inject: Tensor,
            up: Tensor,
        }

        fn host_weights(hc: usize) -> Result<Host> {
            let width = hc * HIDDEN;
            let rand = |rows: usize, cols: usize, scale: f64| -> Result<Tensor> {
                (Tensor::randn(0f32, 1.0, (rows, cols), &Device::Cpu)? * scale)?
                    .to_dtype(DType::F16)
            };
            Ok(Host {
                down: rand(LOWRANK, width, 0.02)?,
                inject: rand(hc, width, 0.02)?,
                up: rand(width, LOWRANK, 0.2)?,
            })
        }

        fn linear(weight: &Tensor, device: &Device) -> Result<Arc<dyn QuantMethod>> {
            Ok(Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                    weight.to_device(device)?,
                    None,
                )),
            )?))
        }

        /// Push buffers of every rank, freed on the rank's own device.
        struct Buffers {
            devices: Vec<Device>,
            bases: Vec<*mut c_void>,
        }

        impl Drop for Buffers {
            fn drop(&mut self) {
                for (device, &base) in self.devices.iter().zip(&self.bases) {
                    if bind(device).is_ok() {
                        unsafe { mistralrs_v100_push_ar_free(base) };
                    }
                }
            }
        }

        fn buffers(devices: Vec<Device>, ordinals: usize) -> Result<Buffers> {
            let world = devices.len();
            for (a, from) in devices.iter().enumerate() {
                for (b, to) in devices.iter().enumerate() {
                    if a % ordinals == b % ordinals {
                        continue;
                    }
                    bind(from)?;
                    let status = unsafe { sys::cuCtxEnablePeerAccess(context(to)?.cu_ctx(), 0) };
                    if status != sys::CUresult::CUDA_SUCCESS
                        && status != sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
                    {
                        candle_core::bail!("peer access from device {a} to {b}: {status:?}");
                    }
                }
            }
            let mut result = Buffers {
                devices: Vec::new(),
                bases: Vec::new(),
            };
            for device in &devices {
                bind(device)?;
                let mut base = std::ptr::null_mut();
                let mut handle = [0u8; 64];
                let status = unsafe {
                    mistralrs_v100_push_ar_alloc(
                        world as i32,
                        &mut base,
                        handle.as_mut_ptr().cast(),
                    )
                };
                if status != 0 {
                    candle_core::bail!("push buffer allocation failed with CUDA status {status}");
                }
                result.devices.push(device.clone());
                result.bases.push(base);
            }
            Ok(result)
        }

        fn peers_of(rank: usize, bases: &[*mut c_void]) -> V100GatherPeers {
            let mut layout = GatherLayout::default();
            unsafe { mistralrs_v100_push_gather_layout(bases.len() as i32, &mut layout) };
            let own = bases[rank] as u64;
            let mut peers = V100GatherPeers {
                packets: [0; MAX_RANKS],
                wide: [0; MAX_RANKS],
                counters: own + layout.counters as u64,
                globals: own + layout.globals as u64,
                rank: rank as i32,
                world: bases.len() as i32,
                slot_elems: layout.slot_elems,
                wide_elems: layout.wide_elems,
                max_ctas: layout.max_ctas,
                max_globals: layout.max_globals,
            };
            for (r, &base) in bases.iter().enumerate() {
                peers.packets[r] = base as u64 + layout.packets as u64;
                peers.wide[r] = base as u64 + layout.wide as u64;
            }
            peers
        }

        fn values(t: &Tensor) -> Result<Vec<f32>> {
            t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        }

        /// Whether the sharded call matched the unsharded one and produced bit-identical ranks.
        fn check(
            world: usize,
            gpus: usize,
            tokens: usize,
            hc: usize,
            with_inject: bool,
            host: &Host,
        ) -> Result<bool> {
            let devices = (0..world)
                .map(|r| Device::new_cuda_with_stream(r % gpus))
                .collect::<Result<Vec<_>>>()?;
            let buffers = buffers(devices, gpus)?;
            let xn = Tensor::randn(0f32, 1.0, (1, tokens, hc * HIDDEN), &Device::Cpu)?
                .to_dtype(DType::F16)?;
            let n_rows = LOWRANK + if with_inject { hc } else { 0 };
            let first = peers_of(0, &buffers.bases);
            assert!(
                unsafe {
                    ffi::mistralrs_v100_hc_mix_push_supported(
                        tokens as i32,
                        HIDDEN as i32,
                        n_rows as i32,
                        &first,
                    )
                },
                "world={world} tokens={tokens}: sharded hc mix must support 1..64 tokens"
            );

            // The unsharded call on the first rank's device is the reference.
            bind(&buffers.devices[0])?;
            let (down, up) = (
                linear(&host.down, &buffers.devices[0])?,
                linear(&host.up, &buffers.devices[0])?,
            );
            let inject = linear(&host.inject, &buffers.devices[0])?;
            let layers = HcMixLayers {
                down: &*down,
                up: &*up,
                inject: with_inject.then_some(&*inject),
            };
            let want = mix_inject(&xn.to_device(&buffers.devices[0])?, &layers, hc, None)?
                .expect("the unsharded call takes these shapes");
            let (want_mixed, want_inject) =
                (values(&want.0)?, want.1.as_ref().map(values).transpose()?);

            let done = Arc::new(AtomicBool::new(false));
            let launched = Arc::new(Mutex::new(Vec::<CudaEvent>::new()));
            let (flag, events) = (done.clone(), launched.clone());
            std::thread::spawn(move || {
                std::thread::sleep(WATCHDOG);
                if !flag.load(Ordering::SeqCst) {
                    let finished = events.lock().map(|events| {
                        events
                            .iter()
                            .map(CudaEvent::is_complete)
                            .collect::<Vec<_>>()
                    });
                    eprintln!(
                        "sharded hc mix hung: world={world} tokens={tokens}, ranks finished: {finished:?}"
                    );
                    std::process::abort();
                }
            });
            let mut outputs = Vec::new();
            let mut layer_sets = Vec::new();
            for (rank, device) in buffers.devices.iter().enumerate() {
                bind(device)?;
                layer_sets.push((
                    linear(&host.down, device)?,
                    linear(&host.up, device)?,
                    linear(&host.inject, device)?,
                    xn.to_device(device)?,
                    peers_of(rank, &buffers.bases),
                ));
            }
            let gate = Gate::new()?;
            for (rank, (down, up, inject, xn, peers)) in layer_sets.iter().enumerate() {
                gate.hold(&buffers.devices[rank])?;
                assert!(
                    unsafe {
                        ffi::mistralrs_v100_hc_mix_push_supported(
                            tokens as i32,
                            HIDDEN as i32,
                            n_rows as i32,
                            peers,
                        )
                    },
                    "world={world} tokens={tokens}: the sharded kernels do not take the shapes"
                );
                let layers = HcMixLayers {
                    down: &**down,
                    up: &**up,
                    inject: with_inject.then_some(&**inject),
                };
                outputs.push(
                    mix_inject(xn, &layers, hc, Some(peers))?
                        .expect("the sharded call takes these shapes"),
                );
                let event = buffers.devices[rank]
                    .as_cuda_device()?
                    .cuda_stream()
                    .record_event(None)
                    .map_err(candle_core::Error::wrap)?;
                launched.lock().expect("watchdog").push(event);
            }
            gate.open();
            for device in &buffers.devices {
                bind(device)?;
                device.synchronize()?;
            }
            done.store(true, Ordering::SeqCst);
            let small_exact = tokens <= 8
                && tokens * (HIDDEN / world) <= first.slot_elems as usize
                && tokens * n_rows.div_ceil(world) <= first.wide_elems as usize;
            let rank0_mixed = values(&outputs[0].0)?;
            let rank0_inject = outputs[0].1.as_ref().map(values).transpose()?;
            for (rank, (mixed, injected)) in outputs.iter().enumerate() {
                let what =
                    format!("world={world} tokens={tokens} inject={with_inject} rank={rank}");
                let got_mixed = values(mixed)?;
                let got_inject = injected.as_ref().map(values).transpose()?;
                assert_eq!(got_mixed, rank0_mixed, "cross-rank mix bit-exact, {what}");
                assert_eq!(
                    got_inject, rank0_inject,
                    "cross-rank inject bit-exact, {what}"
                );
                if small_exact {
                    assert_eq!(got_mixed, want_mixed, "mix, {what}");
                    assert_eq!(got_inject, want_inject, "inject, {what}");
                } else {
                    let mixed_ref_dev = mixed.to_device(want.0.device())?;
                    assert!(
                        super::max_diff(&mixed_ref_dev, &want.0)? < 0.02,
                        "mix tol, {what}"
                    );
                    if let (Some(g), Some(w)) = (injected.as_ref(), want.1.as_ref()) {
                        let g_ref_dev = g.to_device(w.device())?;
                        assert!(super::max_diff(&g_ref_dev, w)? < 0.02, "inject tol, {what}");
                    }
                }
            }
            Ok(true)
        }

        // Both projections with and without the injection rows. With 4 streams, 324 rows split evenly over 2 and 4
        // ranks and as 41 + ... + 37 over 8, 320 rows evenly over all; 3 streams leave 323, uneven over 2 and 4 too.
        fn run(world: usize, gpus: usize, tokens: usize, hc: usize) -> Result<()> {
            let Ok(count) = CudaContext::device_count() else {
                return Ok(());
            };
            if (count as usize) < gpus {
                eprintln!(
                    "[v100] sharded hc mix test needs {gpus} devices, found {count}; skipping"
                );
                return Ok(());
            }
            assert_eq!(
                std::env::var(MODULE_LOADING_ENV).as_deref(),
                Ok("EAGER"),
                "set {MODULE_LOADING_ENV}=EAGER: lazy kernel loading blocks while the streams wait on the gate"
            );
            let host = host_weights(hc)?;
            for with_inject in [true, false] {
                let case = format!(
                    "world={world} gpus={gpus} tokens={tokens} hc={hc} inject={with_inject}"
                );
                eprintln!("[v100] sharded hc mix {case}: start");
                let ran = check(world, gpus, tokens, hc, with_inject, &host)?;
                assert!(ran, "must run sharded");
                eprintln!("[v100] sharded hc mix {case}: ok");
            }
            Ok(())
        }

        #[test]
        fn fused_allreduce_combine_matches_reference() -> Result<()> {
            const EPS: f64 = 1e-6;
            const WORLD: usize = 4;
            const GPUS: usize = 4;
            const HC_STREAMS: usize = 4;
            let Ok(count) = CudaContext::device_count() else {
                return Ok(());
            };
            if (count as usize) < GPUS {
                return Ok(());
            }
            assert_eq!(std::env::var(MODULE_LOADING_ENV).as_deref(), Ok("EAGER"));
            let devices = (0..WORLD)
                .map(|r| Device::new_cuda_with_stream(r % GPUS))
                .collect::<Result<Vec<_>>>()?;
            let buffers = buffers(devices, GPUS)?;
            let weight = Tensor::randn(1f32, 0.1, HC_STREAMS * HIDDEN, &Device::Cpu)?;
            for tokens in [1, 5, 40, 64] {
                let res_cpu =
                    Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS * HIDDEN), &Device::Cpu)?
                        .to_dtype(DType::F16)?;
                let inject_cpu = Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS), &Device::Cpu)?
                    .to_dtype(DType::F16)?;
                let partials_cpu = (0..WORLD)
                    .map(|_| {
                        Tensor::randn(0f32, 0.5, (1, tokens, HIDDEN), &Device::Cpu)?
                            .to_dtype(DType::F16)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut sum_f32 = Tensor::zeros((1, tokens, HIDDEN), DType::F32, &Device::Cpu)?;
                for p in &partials_cpu {
                    sum_f32 = (sum_f32 + p.to_dtype(DType::F32)?)?;
                }
                bind(&buffers.devices[0])?;
                let reduced_f16 = sum_f32
                    .to_dtype(DType::F16)?
                    .to_device(&buffers.devices[0])?;
                let res_d0 = res_cpu.to_device(&buffers.devices[0])?;
                let inj_d0 = inject_cpu.to_device(&buffers.devices[0])?;
                let w_d0 = weight.to_device(&buffers.devices[0])?;
                for with_norm in [true, false] {
                    let (want_res, want_xn) = super::super::combine(
                        &res_d0,
                        &reduced_f16,
                        &inj_d0,
                        with_norm.then_some(&w_d0),
                        HC_STREAMS,
                        EPS,
                    )?
                    .expect("reference combine supported");
                    let want_res_v = values(&want_res)?;
                    let want_xn_v = want_xn.as_ref().map(values).transpose()?;
                    let mut inputs = Vec::new();
                    for (rank, device) in buffers.devices.iter().enumerate() {
                        bind(device)?;
                        inputs.push((
                            res_cpu.to_device(device)?,
                            partials_cpu[rank].to_device(device)?,
                            inject_cpu.to_device(device)?,
                            weight.to_device(device)?,
                            peers_of(rank, &buffers.bases),
                        ));
                    }
                    let mut outputs = Vec::new();
                    let gate = Gate::new()?;
                    for (rank, (res_r, part_r, inj_r, w_r, peers)) in inputs.iter().enumerate() {
                        gate.hold(&buffers.devices[rank])?;
                        outputs.push(
                            super::super::allreduce_combine(
                                res_r,
                                part_r,
                                inj_r,
                                with_norm.then_some(w_r),
                                HC_STREAMS,
                                EPS,
                                peers,
                            )?
                            .expect("allreduce_combine supported"),
                        );
                    }
                    gate.open();
                    for device in &buffers.devices {
                        bind(device)?;
                        device.synchronize()?;
                    }
                    for (rank, (got_res, got_xn)) in outputs.iter().enumerate() {
                        assert_eq!(
                            values(got_res)?,
                            want_res_v,
                            "ar_combine res tokens={tokens} norm={with_norm} rank={rank}"
                        );
                        assert_eq!(
                            got_xn.as_ref().map(values).transpose()?,
                            want_xn_v,
                            "ar_combine xn tokens={tokens} norm={with_norm} rank={rank}"
                        );
                    }
                }
            }
            Ok(())
        }

        #[test]
        fn ple_push_gather_add_matches_scatter_reference() -> Result<()> {
            const WORLD: usize = 4;
            const GPUS: usize = 4;
            const HC_STREAMS: usize = 4;
            const HIDDEN_LOCAL: usize = HIDDEN / WORLD;
            let Ok(count) = CudaContext::device_count() else {
                return Ok(());
            };
            if (count as usize) < GPUS {
                return Ok(());
            }
            assert_eq!(std::env::var(MODULE_LOADING_ENV).as_deref(), Ok("EAGER"));
            let devices = (0..WORLD)
                .map(|r| Device::new_cuda_with_stream(r % GPUS))
                .collect::<Result<Vec<_>>>()?;
            let buffers = buffers(devices, GPUS)?;
            for tokens in [1, 5, 37, 40, 64] {
                let res_cpu =
                    Tensor::randn(0f32, 1.0, (tokens, HC_STREAMS * HIDDEN), &Device::Cpu)?
                        .to_dtype(DType::F16)?;
                let locals_cpu = (0..WORLD)
                    .map(|_| {
                        Tensor::randn(0f32, 0.5, (tokens, HC_STREAMS * HIDDEN_LOCAL), &Device::Cpu)?
                            .to_dtype(DType::F16)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let gathered_cpu = Tensor::cat(&locals_cpu, 0)?;
                bind(&buffers.devices[0])?;
                let res_d0 = res_cpu.to_device(&buffers.devices[0])?;
                let gathered_d0 = gathered_cpu.to_device(&buffers.devices[0])?;
                let want = crate::v100::qwen4_spec::ple_scatter_add_residual(
                    crate::v100::qwen4_spec::PleScatterAddArgs {
                        residual: &res_d0,
                        gathered_deltas: &gathered_d0,
                        world_size: WORLD,
                        hc: HC_STREAMS,
                        hidden_local: HIDDEN_LOCAL,
                    },
                )?;
                let want_v = values(&want)?;
                let mut inputs = Vec::new();
                for (rank, device) in buffers.devices.iter().enumerate() {
                    bind(device)?;
                    inputs.push((
                        res_cpu.to_device(device)?,
                        locals_cpu[rank].to_device(device)?,
                        peers_of(rank, &buffers.bases),
                    ));
                }
                let mut outputs = Vec::new();
                let gate = Gate::new()?;
                for (rank, (res_r, local_r, peers)) in inputs.iter().enumerate() {
                    gate.hold(&buffers.devices[rank])?;
                    outputs.push(
                        super::super::ple_push_gather_add_residual(
                            res_r,
                            local_r,
                            HC_STREAMS,
                            HIDDEN_LOCAL,
                            peers,
                        )?
                        .expect("ple_push_gather_add_residual supported"),
                    );
                }
                gate.open();
                for device in &buffers.devices {
                    bind(device)?;
                    device.synchronize()?;
                }
                for (rank, got) in outputs.iter().enumerate() {
                    assert_eq!(
                        values(got)?,
                        want_v,
                        "ple_push_gather_add tokens={tokens} rank={rank}"
                    );
                }
            }
            Ok(())
        }

        // `gpus` below `world` puts several ranks on one device.
        macro_rules! sharded_cases {
            ($($name:ident: $world:literal ranks on $gpus:literal gpus,
               $tokens:literal tokens, $hc:literal streams;)*) => {
                $(
                    #[test]
                    fn $name() -> Result<()> {
                        run($world, $gpus, $tokens, $hc)
                    }
                )*
            };
        }

        sharded_cases! {
            two_ranks_one_token: 2 ranks on 2 gpus, 1 tokens, 4 streams;
            two_ranks_five_tokens: 2 ranks on 2 gpus, 5 tokens, 4 streams;
            two_ranks_eight_tokens: 2 ranks on 2 gpus, 8 tokens, 4 streams;
            two_ranks_thirty_seven_tokens: 2 ranks on 2 gpus, 37 tokens, 4 streams;
            two_ranks_forty_tokens: 2 ranks on 2 gpus, 40 tokens, 4 streams;
            four_ranks_one_token: 4 ranks on 4 gpus, 1 tokens, 4 streams;
            four_ranks_two_tokens: 4 ranks on 4 gpus, 2 tokens, 4 streams;
            four_ranks_five_tokens: 4 ranks on 4 gpus, 5 tokens, 4 streams;
            four_ranks_eight_tokens: 4 ranks on 4 gpus, 8 tokens, 4 streams;
            four_ranks_thirty_seven_tokens: 4 ranks on 4 gpus, 37 tokens, 4 streams;
            four_ranks_forty_tokens: 4 ranks on 4 gpus, 40 tokens, 4 streams;
            four_ranks_sixty_four_tokens: 4 ranks on 4 gpus, 64 tokens, 4 streams;
            four_ranks_on_two_gpus_one_token: 4 ranks on 2 gpus, 1 tokens, 4 streams;
            four_ranks_on_two_gpus_two_tokens: 4 ranks on 2 gpus, 2 tokens, 4 streams;
            eight_ranks_one_token: 8 ranks on 4 gpus, 1 tokens, 4 streams;
            eight_ranks_two_tokens: 8 ranks on 4 gpus, 2 tokens, 4 streams;
            eight_ranks_three_tokens: 8 ranks on 4 gpus, 3 tokens, 4 streams;
            eight_ranks_five_tokens: 8 ranks on 4 gpus, 5 tokens, 4 streams;
            eight_ranks_eight_tokens: 8 ranks on 4 gpus, 8 tokens, 4 streams;
            uneven_two_ranks_one_token: 2 ranks on 2 gpus, 1 tokens, 3 streams;
            uneven_two_ranks_five_tokens: 2 ranks on 2 gpus, 5 tokens, 3 streams;
            uneven_four_ranks_one_token: 4 ranks on 4 gpus, 1 tokens, 3 streams;
            uneven_four_ranks_two_tokens: 4 ranks on 4 gpus, 2 tokens, 3 streams;
            uneven_four_ranks_five_tokens: 4 ranks on 4 gpus, 5 tokens, 3 streams;
            uneven_four_ranks_eight_tokens: 4 ranks on 4 gpus, 8 tokens, 3 streams;
            uneven_four_ranks_thirty_seven_tokens: 4 ranks on 4 gpus, 37 tokens, 3 streams;
        }
    }

    #[test]
    fn register_combine_matches_generic_kernel() -> Result<()> {
        const EPS: f64 = 1e-6;
        // f16 rounding of the combined residual may flip one ulp, which the norm then scales.
        const TOLERANCE: f32 = 1e-2;
        let device = Device::new_cuda(0)?;
        let weight = Tensor::randn(1f32, 0.1, HC * HIDDEN, &device)?;
        for tokens in [1, 5, 40, 64] {
            let res =
                Tensor::randn(0f32, 1.0, (tokens, HC * HIDDEN), &device)?.to_dtype(DType::F16)?;
            let out = Tensor::randn(0f32, 1.0, (tokens, HIDDEN), &device)?.to_dtype(DType::F16)?;
            let inject = Tensor::randn(0f32, 1.0, (tokens, HC), &device)?.to_dtype(DType::F16)?;
            for next in [Some(&weight), None] {
                let (got, got_xn) =
                    combine(&res, &out, &inject, next, HC, EPS)?.expect("shape is supported");
                let (want, want_xn) =
                    crate::cuda::qwen4_exp::hc_combine(&res, &out, &inject, next, HC, EPS)?;
                assert!(
                    max_diff(&got, &want)? < TOLERANCE,
                    "combine, {tokens} tokens"
                );
                match (got_xn, want_xn) {
                    (Some(g), Some(w)) => {
                        assert!(max_diff(&g, &w)? < TOLERANCE, "norm, {tokens} tokens")
                    }
                    (None, None) => {}
                    _ => panic!("norm presence differs"),
                }
            }
        }
        Ok(())
    }
}
