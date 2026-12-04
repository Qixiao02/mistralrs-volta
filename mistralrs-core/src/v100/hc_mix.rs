//! Hyper-connection mixer for decode-sized batches: two kernels in place of the down GEMV, scale, SiLU,
//! up GEMV, stream mix and injection GEMV.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device, DeviceLocation, Result, Tensor, D};
use mistralrs_quant::{QuantMethod, V100GatherPeers};

use crate::cuda::qwen4_exp::dev_ptr;

const VEC_ALIGN_BYTES: u64 = 16;
const U2_ALIGN_BYTES: u64 = 8;
const MAX_GATHER_RANKS: usize = 8;
const HC_UP_PREFILL_ENV: &str = "MISTRALRS_V100_HC_UP_PREFILL";

type StreamSyncMap = Mutex<HashMap<(DeviceLocation, usize), Tensor>>;

static W8_ARRIVAL_BUFS: OnceLock<StreamSyncMap> = OnceLock::new();
static FUSED_AR_SYNC_BUFS: OnceLock<StreamSyncMap> = OnceLock::new();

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
        pub(super) fn mistralrs_v100_hc_mix_w8_scratch_floats(
            tokens: i32,
            rank: i32,
            hc: i32,
        ) -> i64;
        pub(super) fn mistralrs_v100_hc_mix_w8_arrival_words() -> i32;
        pub(super) fn mistralrs_v100_fused_ar_sync_words() -> i32;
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
        pub(super) fn mistralrs_v100_hc_mix_w8_supported(
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_hc_mix_w8(
            xn: *const c_void,
            w_down: *const i8,
            s_down: *const f32,
            w_inject: *const i8,
            s_inject: *const f32,
            w_up: *const i8,
            s_up: *const f32,
            lo: *mut f32,
            arrivals: *mut u32,
            inject: *mut c_void,
            out: *mut c_void,
            tokens: i32,
            hidden: i32,
            rank: i32,
            hc: i32,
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
        pub(super) fn mistralrs_v100_out_proj_ar_combine_w8_supported(
            tokens: i32,
            hc: i32,
            hidden: i32,
            k: i32,
            world: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_out_proj_ar_combine_w8(
            res: *const c_void,
            x: *const c_void,
            w_i8: *const i8,
            scales: *const f32,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            sync_buf: *mut u32,
            tokens: i32,
            hc: i32,
            hidden: i32,
            k: i32,
            eps: f32,
            bases: *const u64,
            rank: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_moe_finalize_ar_combine_supported(
            tokens: i32,
            hc: i32,
            hidden: i32,
            world: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_moe_finalize_ar_combine(
            res: *const c_void,
            acc_buf: *mut f32,
            shared_out: *const c_void,
            shared_gate: *const f32,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            sync_buf: *mut u32,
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

fn is_capturing(device: &Device) -> bool {
    let Ok(cuda) = device.as_cuda_device() else {
        return false;
    };
    !matches!(
        cuda.cuda_stream().capture_status(),
        Ok(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

fn stream_zeroed_u32_buf(
    cache: &OnceLock<StreamSyncMap>,
    device: &Device,
    words: usize,
) -> Result<Tensor> {
    let cuda = device.as_cuda_device()?;
    let key = (device.location(), cuda.cuda_stream().cu_stream() as usize);
    let map = cache.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(buf) = map.lock().expect("v100 hc_mix sync lock").get(&key) {
        if buf.elem_count() >= words {
            return Ok(buf.clone());
        }
    }
    if is_capturing(device) {
        // Never cache a capture-only zeroed tensor: its memset only runs when this graph replays.
        return Tensor::zeros(words, DType::U32, device);
    }
    let buf = Tensor::zeros(words, DType::U32, device)?;
    map.lock()
        .expect("v100 hc_mix sync lock")
        .insert(key, buf.clone());
    Ok(buf)
}

fn w8_arrival_buf(device: &Device) -> Result<Tensor> {
    let words = unsafe { ffi::mistralrs_v100_hc_mix_w8_arrival_words() } as usize;
    stream_zeroed_u32_buf(&W8_ARRIVAL_BUFS, device, words)
}

fn fused_ar_sync_buf(device: &Device) -> Result<Tensor> {
    let words = unsafe { ffi::mistralrs_v100_fused_ar_sync_words() } as usize;
    stream_zeroed_u32_buf(&FUSED_AR_SYNC_BUFS, device, words)
}

/// Pre-allocates and zeroes persistent L2 sync buffers on `device`'s stream outside CUDA graph capture.
pub(crate) fn prewarm_sync_buffers(device: &Device) -> Result<()> {
    if !device.is_cuda() || is_capturing(device) {
        return Ok(());
    }
    let _ = w8_arrival_buf(device)?;
    let _ = fused_ar_sync_buf(device)?;
    Ok(())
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

fn plain_w8_weight(layer: &dyn QuantMethod) -> Option<(Tensor, Tensor)> {
    let w8 = layer.v100_w8_linear()?;
    (w8.bias().is_none()
        && w8.weight_i8().dtype() == DType::U8
        && w8.scales().dtype() == DType::F32
        && w8.weight_i8().is_contiguous()
        && w8.scales().is_contiguous())
    .then(|| (w8.weight_i8().clone(), w8.scales().clone()))
}

fn vec_aligned(t: &Tensor) -> Result<bool> {
    Ok(dev_ptr(t)? % VEC_ALIGN_BYTES == 0)
}

fn u2_aligned(t: &Tensor) -> Result<bool> {
    Ok(dev_ptr(t)?.is_multiple_of(U2_ALIGN_BYTES))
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
    let (rank, is_w8) = if let Some(w) = plain_f16_weight(layers.down) {
        let Ok(rank) = w.dim(0) else {
            return mix_inject_rows(xn, layers, hc, gather);
        };
        (rank, false)
    } else if let Some((w, _)) = plain_w8_weight(layers.down) {
        let Ok(rank) = w.dim(0) else {
            return mix_inject_rows(xn, layers, hc, gather);
        };
        (rank, true)
    } else {
        return mix_inject_rows(xn, layers, hc, gather);
    };
    let supported = |rows: usize| unsafe {
        if is_w8 {
            ffi::mistralrs_v100_hc_mix_w8_supported(
                rows as i32,
                hidden as i32,
                rank as i32,
                hc as i32,
            )
        } else {
            ffi::mistralrs_v100_hc_mix_supported(rows as i32, hidden as i32, rank as i32, hc as i32)
        }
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

struct HcW8Weights {
    down_w: Tensor,
    down_s: Tensor,
    up_w: Tensor,
    up_s: Tensor,
}

fn mix_inject_w8_rows(
    xn: &Tensor,
    w8: &HcW8Weights,
    inject_layer: Option<&dyn QuantMethod>,
    hc: usize,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = xn.dim(D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    let inject_w8 = match inject_layer {
        Some(layer) => match plain_w8_weight(layer) {
            Some(pair) => Some(pair),
            None => {
                mix_fallback("w8_inject_weights", tokens);
                return Ok(None);
            }
        },
        None => None,
    };
    let rank = w8.down_w.dim(0)?;
    let supported = unsafe {
        ffi::mistralrs_v100_hc_mix_w8_supported(
            tokens as i32,
            hidden as i32,
            rank as i32,
            hc as i32,
        )
    };
    if !supported
        || w8.down_w.dims() != [rank, width]
        || w8.down_s.dims() != [rank]
        || w8.up_w.dims() != [width, rank]
        || w8.up_s.dims() != [width]
        || inject_w8
            .as_ref()
            .is_some_and(|(w, s)| w.dims() != [hc, width] || s.dims() != [hc])
    {
        mix_fallback("w8_unsupported_or_shape", tokens);
        return Ok(None);
    }
    let mut xn = xn.contiguous()?;
    if !vec_aligned(&xn)? {
        xn = xn.copy()?;
    }
    for t in [&w8.down_w, &w8.up_w]
        .into_iter()
        .chain(inject_w8.as_ref().map(|(w, _)| w))
    {
        if !u2_aligned(t)? {
            mix_fallback("w8_unaligned_weight", tokens);
            return Ok(None);
        }
    }
    let device = xn.device();
    let mut out_shape = xn.dims().to_vec();
    *out_shape.last_mut().expect("rank >= 1") = hidden;
    let mut inject_shape = out_shape.clone();
    *inject_shape.last_mut().expect("rank >= 1") = hc;
    let scratch_floats = unsafe {
        ffi::mistralrs_v100_hc_mix_w8_scratch_floats(tokens as i32, rank as i32, hc as i32)
    } as usize;
    let arrivals = (tokens > 1).then(|| w8_arrival_buf(device)).transpose()?;
    // Safety: the W8 kernels write every output element before anything reads them.
    let (lo, out, inject) = unsafe {
        (
            Tensor::empty(scratch_floats, DType::F32, device)?,
            Tensor::empty(out_shape, DType::F16, device)?,
            inject_w8
                .as_ref()
                .map(|_| Tensor::empty(inject_shape, DType::F16, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([
        &xn, &w8.down_w, &w8.down_s, &w8.up_w, &w8.up_s, &lo, &out,
    ])?;
    if let Some(arr) = &arrivals {
        mistralrs_quant::v100_retain_capture_tensors([arr])?;
    }
    if let Some((w, s)) = &inject_w8 {
        mistralrs_quant::v100_retain_capture_tensors([w, s])?;
    }
    if let Some(inj) = &inject {
        mistralrs_quant::v100_retain_capture_tensors([inj])?;
    }
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_hc_mix_w8(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&w8.down_w)? as *const i8,
            dev_ptr(&w8.down_s)? as *const f32,
            opt_ptr(inject_w8.as_ref().map(|(w, _)| w))? as *const i8,
            opt_ptr(inject_w8.as_ref().map(|(_, s)| s))? as *const f32,
            dev_ptr(&w8.up_w)? as *const i8,
            dev_ptr(&w8.up_s)? as *const f32,
            dev_ptr(&lo)? as *mut f32,
            opt_ptr(arrivals.as_ref())? as *mut u32,
            opt_ptr(inject.as_ref())? as *mut _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            hidden as i32,
            rank as i32,
            hc as i32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 W8 hyper-connection mix failed with CUDA status {status}");
    }
    Ok(Some((out, inject)))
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
    if let (Some((down_w, down_s)), Some((up_w, up_s))) =
        (plain_w8_weight(layers.down), plain_w8_weight(layers.up))
    {
        let w8 = HcW8Weights {
            down_w,
            down_s,
            up_w,
            up_s,
        };
        return mix_inject_w8_rows(xn, &w8, layers.inject, hc);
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

pub(crate) struct OutProjArCombineW8Args<'a> {
    pub(crate) res: &'a Tensor,
    pub(crate) x: &'a Tensor,
    pub(crate) weight_i8: &'a Tensor,
    pub(crate) scales: &'a Tensor,
    pub(crate) inject: &'a Tensor,
    pub(crate) next_norm: Option<&'a Tensor>,
    pub(crate) hc: usize,
    pub(crate) eps: f64,
    pub(crate) peers: Option<&'a V100GatherPeers>,
}

pub(crate) struct MoeFinalizeArCombineArgs<'a> {
    pub(crate) res: &'a Tensor,
    pub(crate) acc_buf: &'a Tensor,
    pub(crate) shared_out: Option<&'a Tensor>,
    pub(crate) shared_gate: Option<&'a Tensor>,
    pub(crate) inject: &'a Tensor,
    pub(crate) next_norm: Option<&'a Tensor>,
    pub(crate) hc: usize,
    pub(crate) eps: f64,
    pub(crate) peers: Option<&'a V100GatherPeers>,
}

pub(crate) fn can_out_proj_ar_combine_w8(
    tokens: usize,
    hc: usize,
    hidden: usize,
    k: usize,
    world: usize,
) -> bool {
    unsafe {
        ffi::mistralrs_v100_out_proj_ar_combine_w8_supported(
            tokens as i32,
            hc as i32,
            hidden as i32,
            k as i32,
            world as i32,
        )
    }
}

/// Fused 64/80-CTA W8 `out_proj` + NVLink P2P AR (or local `world == 1`) + HC combine + optional `next_norm`.
pub(crate) fn out_proj_ar_combine_w8(
    args: OutProjArCombineW8Args<'_>,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = args.res.dim(D::Minus1)?;
    let hidden = width / args.hc;
    let tokens = args.res.elem_count() / width;
    let k = args.x.dim(D::Minus1)?;
    let world = args.peers.map_or(1, |p| p.world as usize);
    if args.res.dtype() != DType::F16
        || args.x.dtype() != DType::F16
        || args.weight_i8.dtype() != DType::U8
        || args.scales.dtype() != DType::F32
        || args.inject.dtype() != DType::F16
        || args.next_norm.is_some_and(|w| w.dtype() != DType::F32)
        || !args.res.device().is_cuda()
        || !args.x.device().same_device(args.res.device())
        || !args.weight_i8.device().same_device(args.res.device())
        || !args.scales.device().same_device(args.res.device())
        || !args.inject.device().same_device(args.res.device())
        || args.x.elem_count() != tokens * k
        || args.weight_i8.dims() != [hidden, k]
        || !args.weight_i8.is_contiguous()
        || args.scales.dims() != [hidden]
        || !args.scales.is_contiguous()
        || args.inject.elem_count() != tokens * args.hc
        || !can_out_proj_ar_combine_w8(tokens, args.hc, hidden, k, world)
        || !vec_aligned(args.weight_i8)?
    {
        return Ok(None);
    }
    let mut res = args.res.contiguous()?;
    // Ranks must not diverge on alignment during an NVLink P2P collective, so unaligned views are copied.
    if !vec_aligned(&res)? {
        res = res.copy()?;
    }
    let mut x = args.x.contiguous()?;
    if !vec_aligned(&x)? {
        x = x.copy()?;
    }
    let inject = args.inject.contiguous()?;
    let mut next_norm = args.next_norm.map(Tensor::contiguous).transpose()?;
    if let Some(w) = &next_norm {
        if !vec_aligned(w)? {
            next_norm = Some(w.copy()?);
        }
    }
    let device = res.device();
    let sync_buf = next_norm
        .as_ref()
        .map(|_| fused_ar_sync_buf(device))
        .transpose()?;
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
    mistralrs_quant::v100_retain_capture_tensors([
        &res,
        &x,
        args.weight_i8,
        args.scales,
        &inject,
        &out,
    ])?;
    if let Some(w) = &next_norm {
        mistralrs_quant::v100_retain_capture_tensors([w])?;
    }
    if let Some(x_out) = &xn {
        mistralrs_quant::v100_retain_capture_tensors([x_out])?;
    }
    if let Some(sb) = &sync_buf {
        mistralrs_quant::v100_retain_capture_tensors([sb])?;
    }
    let bases = args.peers.map(peer_bases);
    let (bases_ptr, rank) = match (args.peers, bases.as_ref()) {
        (Some(p), Some(b)) => (b.as_ptr(), p.rank),
        _ => (std::ptr::null(), 0),
    };
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_out_proj_ar_combine_w8(
            dev_ptr(&res)? as *const _,
            dev_ptr(&x)? as *const _,
            dev_ptr(args.weight_i8)? as *const i8,
            dev_ptr(args.scales)? as *const f32,
            dev_ptr(&inject)? as *const _,
            dev_ptr(&out)? as *mut _,
            opt_ptr(next_norm.as_ref())? as *const f32,
            opt_ptr(xn.as_ref())? as *mut _,
            opt_ptr(sync_buf.as_ref())? as *mut u32,
            tokens as i32,
            args.hc as i32,
            hidden as i32,
            k as i32,
            args.eps as f32,
            bases_ptr,
            rank,
            world as i32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!(
            "v100 fused W8 out_proj allreduce combine failed with CUDA status {status}"
        );
    }
    Ok(Some((out, xn)))
}

pub(crate) fn can_moe_finalize_ar_combine(
    tokens: usize,
    hc: usize,
    hidden: usize,
    world: usize,
) -> bool {
    unsafe {
        ffi::mistralrs_v100_moe_finalize_ar_combine_supported(
            tokens as i32,
            hc as i32,
            hidden as i32,
            world as i32,
        )
    }
}

/// Fused 64/80-CTA MoE finalize (reads & self-zeroes `acc_buf` in-place + gated `shared_out`) + NVLink P2P AR
/// (or local `world == 1`) + HC combine + optional `next_norm`.
pub(crate) fn moe_finalize_ar_combine(
    args: MoeFinalizeArCombineArgs<'_>,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let width = args.res.dim(D::Minus1)?;
    let hidden = width / args.hc;
    let tokens = args.res.elem_count() / width;
    let world = args.peers.map_or(1, |p| p.world as usize);
    let shared_ok = match (args.shared_out, args.shared_gate) {
        (Some(so), Some(sg)) => {
            so.dtype() == DType::F16
                && so.elem_count() == tokens * hidden
                && so.device().same_device(args.res.device())
                && sg.dtype() == DType::F32
                && sg.elem_count() == tokens
                && sg.device().same_device(args.res.device())
        }
        (None, _) => true,
        (Some(_), None) => false,
    };
    if args.res.dtype() != DType::F16
        || args.acc_buf.dtype() != DType::F32
        || !args.acc_buf.is_contiguous()
        || args.acc_buf.elem_count() < tokens * hidden
        || args.inject.dtype() != DType::F16
        || !shared_ok
        || args.next_norm.is_some_and(|w| w.dtype() != DType::F32)
        || !args.res.device().is_cuda()
        || !args.acc_buf.device().same_device(args.res.device())
        || !args.inject.device().same_device(args.res.device())
        || args.inject.elem_count() != tokens * args.hc
        || !can_moe_finalize_ar_combine(tokens, args.hc, hidden, world)
        || !vec_aligned(args.acc_buf)?
    {
        return Ok(None);
    }
    let mut res = args.res.contiguous()?;
    // Ranks must not diverge on alignment during an NVLink P2P collective, so unaligned views are copied.
    if !vec_aligned(&res)? {
        res = res.copy()?;
    }
    let mut shared_out = args.shared_out.map(Tensor::contiguous).transpose()?;
    if let Some(so) = &shared_out {
        if !vec_aligned(so)? {
            shared_out = Some(so.copy()?);
        }
    }
    let shared_gate = shared_out
        .as_ref()
        .and(args.shared_gate)
        .map(Tensor::contiguous)
        .transpose()?;
    let inject = args.inject.contiguous()?;
    let mut next_norm = args.next_norm.map(Tensor::contiguous).transpose()?;
    if let Some(w) = &next_norm {
        if !vec_aligned(w)? {
            next_norm = Some(w.copy()?);
        }
    }
    let device = res.device();
    let sync_buf = next_norm
        .as_ref()
        .map(|_| fused_ar_sync_buf(device))
        .transpose()?;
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
    mistralrs_quant::v100_retain_capture_tensors([&res, args.acc_buf, &inject, &out])?;
    if let Some(so) = &shared_out {
        mistralrs_quant::v100_retain_capture_tensors([so])?;
    }
    if let Some(sg) = &shared_gate {
        mistralrs_quant::v100_retain_capture_tensors([sg])?;
    }
    if let Some(w) = &next_norm {
        mistralrs_quant::v100_retain_capture_tensors([w])?;
    }
    if let Some(x_out) = &xn {
        mistralrs_quant::v100_retain_capture_tensors([x_out])?;
    }
    if let Some(sb) = &sync_buf {
        mistralrs_quant::v100_retain_capture_tensors([sb])?;
    }
    let bases = args.peers.map(peer_bases);
    let (bases_ptr, rank) = match (args.peers, bases.as_ref()) {
        (Some(p), Some(b)) => (b.as_ptr(), p.rank),
        _ => (std::ptr::null(), 0),
    };
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_moe_finalize_ar_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(args.acc_buf)? as *mut f32,
            opt_ptr(shared_out.as_ref())? as *const _,
            opt_ptr(shared_gate.as_ref())? as *const f32,
            dev_ptr(&inject)? as *const _,
            dev_ptr(&out)? as *mut _,
            opt_ptr(next_norm.as_ref())? as *const f32,
            opt_ptr(xn.as_ref())? as *mut _,
            opt_ptr(sync_buf.as_ref())? as *mut u32,
            tokens as i32,
            args.hc as i32,
            hidden as i32,
            args.eps as f32,
            bases_ptr,
            rank,
            world as i32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!(
            "v100 fused MoE finalize allreduce combine failed with CUDA status {status}"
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

    use super::{
        combine, mix_inject, moe_finalize_ar_combine, out_proj_ar_combine_w8, prewarm_sync_buffers,
        HcMixLayers, MoeFinalizeArCombineArgs, OutProjArCombineW8Args,
    };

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

    fn rel_l2_err(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&x, &y) in av.iter().zip(&bv) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        Ok((num.sqrt() / den.sqrt().max(1e-12)) as f32)
    }

    #[test]
    fn fused_mix_w8_matches_fp16_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::enabled() {
            return Ok(());
        }
        for &(hidden, rank) in &[(2048usize, 256usize), (HIDDEN, RANK)] {
            let width = HC * hidden;
            let down_w =
                (Tensor::randn(0f32, 1.0, (rank, width), &device)? * 0.02)?.to_dtype(DType::F16)?;
            let inject_w =
                (Tensor::randn(0f32, 1.0, (HC, width), &device)? * 0.02)?.to_dtype(DType::F16)?;
            let up_w =
                (Tensor::randn(0f32, 1.0, (width, rank), &device)? * 0.15)?.to_dtype(DType::F16)?;

            let pad = (rank + HC).next_multiple_of(8) - (rank + HC);
            let merged_f16 = Tensor::cat(
                &[
                    &down_w,
                    &inject_w,
                    &Tensor::zeros((pad, width), DType::F16, &device)?,
                ],
                0,
            )?;
            let w8_merged = mistralrs_quant::V100W8Linear::from_weight(&merged_f16, None)?;
            let w8_down: Arc<dyn QuantMethod> = Arc::new(w8_merged.narrow_rows(0, rank)?);
            let w8_inject: Arc<dyn QuantMethod> = Arc::new(w8_merged.narrow_rows(rank, HC)?);
            let w8_up: Arc<dyn QuantMethod> =
                Arc::new(mistralrs_quant::V100W8Linear::from_weight(&up_w, None)?);

            let dq_down: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                    w8_down.dequantize_w()?,
                    None,
                )),
            )?);
            let dq_inject: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                    w8_inject.dequantize_w()?,
                    None,
                )),
            )?);
            let dq_up: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(w8_up.dequantize_w()?, None)),
            )?);

            let ref_down: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(down_w, None)),
            )?);
            let ref_inject: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(inject_w, None)),
            )?);
            let ref_up: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(up_w, None)),
            )?);

            let eval_mix = |xn: &Tensor,
                            down_l: &dyn QuantMethod,
                            up_l: &dyn QuantMethod,
                            tokens: usize|
             -> Result<Tensor> {
                let lo = down_l.forward(xn)?.to_dtype(DType::F32)?;
                let lo = candle_nn::ops::silu(&(lo / HC as f64)?)?;
                let gate = up_l
                    .forward(&lo.to_dtype(DType::F16)?)?
                    .to_dtype(DType::F32)?;
                (xn.to_dtype(DType::F32)? * candle_nn::ops::sigmoid(&gate)?)?
                    .reshape((1, tokens, HC, hidden))?
                    .mean(D::Minus2)
            };

            for tokens in [1, 2, 3, 5, 8, 9, 16, 32, 37, 40, 48, 64] {
                let xn =
                    Tensor::randn(0f32, 1.0, (1, tokens, width), &device)?.to_dtype(DType::F16)?;
                for with_inject in [true, false] {
                    let w8_layers = HcMixLayers {
                        down: &*w8_down,
                        up: &*w8_up,
                        inject: with_inject.then_some(&*w8_inject),
                    };
                    let dq_mix = eval_mix(&xn, &*dq_down, &*dq_up, tokens)?;
                    let ref_mix = eval_mix(&xn, &*ref_down, &*ref_up, tokens)?;
                    let dq_inj = with_inject.then(|| dq_inject.forward(&xn)).transpose()?;
                    let ref_inj = with_inject.then(|| ref_inject.forward(&xn)).transpose()?;
                    // Two consecutive passes verify split-K arrival counters reset cleanly across calls.
                    for pass in 0..2 {
                        let (got_mix, got_inj) =
                            mix_inject(&xn, &w8_layers, HC, None)?.expect("w8 hc_mix supported");
                        let dq_mix_err = rel_l2_err(&got_mix, &dq_mix)?;
                        assert!(
                            dq_mix_err < 2e-3,
                            "w8 mix kernel vs dequant rel_err={dq_mix_err} hidden={hidden} rank={rank} tokens={tokens} inj={with_inject} pass={pass}"
                        );
                        let mix_err = rel_l2_err(&got_mix, &ref_mix)?;
                        assert!(
                            mix_err < 1e-2,
                            "w8 mix vs fp16 rel_err={mix_err} hidden={hidden} rank={rank} tokens={tokens} inj={with_inject} pass={pass}"
                        );
                        if with_inject {
                            let got_inj = got_inj.expect("injection requested");
                            let dq_inj = dq_inj.as_ref().expect("dequant inject");
                            let ref_inj = ref_inj.as_ref().expect("ref inject");
                            let dq_inj_err = rel_l2_err(&got_inj, dq_inj)?;
                            assert!(
                                dq_inj_err < 2e-3,
                                "w8 inject kernel vs dequant rel_err={dq_inj_err} hidden={hidden} rank={rank} tokens={tokens} pass={pass}"
                            );
                            let got_gate = (candle_nn::ops::sigmoid(
                                &(got_inj.to_dtype(DType::F32)? / HC as f64)?,
                            )? * 2.0)?;
                            let ref_gate = (candle_nn::ops::sigmoid(
                                &(ref_inj.to_dtype(DType::F32)? / HC as f64)?,
                            )? * 2.0)?;
                            let gate_err = rel_l2_err(&got_gate, &ref_gate)?;
                            assert!(
                                gate_err < 1e-2,
                                "w8 inject gate vs fp16 rel_err={gate_err} hidden={hidden} rank={rank} tokens={tokens} pass={pass}"
                            );
                            // Per-row INT8 over K=8192 Gaussian weights has ~0.96% RMS floor; 4..8-elem L2 has small-sample variance.
                            let inj_err = rel_l2_err(&got_inj, ref_inj)?;
                            assert!(
                                inj_err < 3e-2,
                                "w8 inject vs fp16 rel_err={inj_err} hidden={hidden} rank={rank} tokens={tokens} pass={pass}"
                            );
                        } else {
                            assert!(got_inj.is_none());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fused_out_proj_ar_combine_w8_single_rank_parity() -> Result<()> {
        const EPS: f64 = 1e-6;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::enabled() {
            return Ok(());
        }
        prewarm_sync_buffers(&device)?;
        for &(hidden, k) in &[(2048usize, 1024usize), (2560, 1024), (2048, 16)] {
            let w_f16 =
                (Tensor::randn(0f32, 1.0, (hidden, k), &device)? * 0.04)?.to_dtype(DType::F16)?;
            let w8 = mistralrs_quant::V100W8Linear::from_weight(&w_f16, None)?;
            let dq_layer: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(w8.dequantize_w()?, None)),
            )?);
            let next_w = Tensor::randn(1f32, 0.1, HC * hidden, &device)?;
            for tokens in [1, 2, 5, 8] {
                let res = Tensor::randn(0f32, 1.0, (1, tokens, HC * hidden), &device)?
                    .to_dtype(DType::F16)?;
                let x = Tensor::randn(0f32, 1.0, (1, tokens, k), &device)?.to_dtype(DType::F16)?;
                let inject =
                    Tensor::randn(0f32, 1.0, (1, tokens, HC), &device)?.to_dtype(DType::F16)?;
                let part_ref = dq_layer.forward(&x)?;
                for with_norm in [true, false] {
                    let (want_res, want_xn) = combine(
                        &res,
                        &part_ref,
                        &inject,
                        with_norm.then_some(&next_w),
                        HC,
                        EPS,
                    )?
                    .expect("reference combine supported");
                    let passes = if with_norm { 3 } else { 1 };
                    for pass in 0..passes {
                        let (got_res, got_xn) = out_proj_ar_combine_w8(OutProjArCombineW8Args {
                            res: &res,
                            x: &x,
                            weight_i8: w8.weight_i8(),
                            scales: w8.scales(),
                            inject: &inject,
                            next_norm: with_norm.then_some(&next_w),
                            hc: HC,
                            eps: EPS,
                            peers: None,
                        })?
                        .expect("fused out_proj_ar_combine_w8 supported");
                        let res_err = rel_l2_err(&got_res, &want_res)?;
                        assert!(
                            res_err < 2e-3,
                            "single-rank out_proj_ar_combine res rel_err={res_err} hidden={hidden} k={k} tokens={tokens} norm={with_norm} pass={pass}"
                        );
                        match (got_xn, want_xn.as_ref()) {
                            (Some(g), Some(w)) => {
                                let xn_err = rel_l2_err(&g, w)?;
                                assert!(
                                    xn_err < 2e-3,
                                    "single-rank out_proj_ar_combine xn rel_err={xn_err} hidden={hidden} k={k} tokens={tokens} pass={pass}"
                                );
                            }
                            (None, None) => {}
                            _ => panic!("norm output presence mismatch"),
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fused_moe_finalize_ar_combine_single_rank_parity() -> Result<()> {
        const EPS: f64 = 1e-6;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::enabled() {
            return Ok(());
        }
        prewarm_sync_buffers(&device)?;
        for &hidden in &[2048usize, 2560usize] {
            let next_w = Tensor::randn(1f32, 0.1, HC * hidden, &device)?;
            for tokens in [1, 2, 5, 8] {
                let res = Tensor::randn(0f32, 1.0, (1, tokens, HC * hidden), &device)?
                    .to_dtype(DType::F16)?;
                let acc_src = Tensor::randn(0f32, 0.5, (tokens, hidden), &device)?;
                let shared_out =
                    Tensor::randn(0f32, 0.5, (tokens, hidden), &device)?.to_dtype(DType::F16)?;
                let shared_gate =
                    candle_nn::ops::sigmoid(&Tensor::randn(0f32, 1.0, tokens, &device)?)?;
                let inject =
                    Tensor::randn(0f32, 1.0, (1, tokens, HC), &device)?.to_dtype(DType::F16)?;
                for with_shared in [true, false] {
                    let part_f32 = if with_shared {
                        let gated = shared_out
                            .to_dtype(DType::F32)?
                            .broadcast_mul(&shared_gate.reshape((tokens, 1))?)?;
                        (&acc_src + &gated)?
                    } else {
                        acc_src.clone()
                    };
                    let part_ref = part_f32
                        .to_dtype(DType::F16)?
                        .reshape((1, tokens, hidden))?;
                    for with_norm in [true, false] {
                        let (want_res, want_xn) = combine(
                            &res,
                            &part_ref,
                            &inject,
                            with_norm.then_some(&next_w),
                            HC,
                            EPS,
                        )?
                        .expect("reference combine supported");
                        let passes = if with_norm { 3 } else { 1 };
                        for pass in 0..passes {
                            let acc_buf = acc_src.copy()?;
                            let (got_res, got_xn) =
                                moe_finalize_ar_combine(MoeFinalizeArCombineArgs {
                                    res: &res,
                                    acc_buf: &acc_buf,
                                    shared_out: with_shared.then_some(&shared_out),
                                    shared_gate: with_shared.then_some(&shared_gate),
                                    inject: &inject,
                                    next_norm: with_norm.then_some(&next_w),
                                    hc: HC,
                                    eps: EPS,
                                    peers: None,
                                })?
                                .expect("fused moe_finalize_ar_combine supported");
                            let residual_acc =
                                acc_buf.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                            assert_eq!(
                                residual_acc, 0.0,
                                "acc_buf must be self-zeroed hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass}"
                            );
                            let res_err = rel_l2_err(&got_res, &want_res)?;
                            assert!(
                                res_err < 1e-3,
                                "single-rank moe_finalize res rel_err={res_err} hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass}"
                            );
                            match (got_xn, want_xn.as_ref()) {
                                (Some(g), Some(w)) => {
                                    let xn_err = rel_l2_err(&g, w)?;
                                    assert!(
                                        xn_err < 2e-3,
                                        "single-rank moe_finalize xn rel_err={xn_err} hidden={hidden} tokens={tokens} shared={with_shared} pass={pass}"
                                    );
                                }
                                (None, None) => {}
                                _ => panic!("norm output presence mismatch"),
                            }
                        }
                    }
                }
            }
        }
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
            for &hidden in &[2048usize, HIDDEN] {
                let weight = Tensor::randn(1f32, 0.1, HC_STREAMS * hidden, &Device::Cpu)?;
                for tokens in [1, 5, 8, 40, 64] {
                    let res_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS * hidden), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let inject_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let partials_cpu = (0..WORLD)
                        .map(|_| {
                            Tensor::randn(0f32, 0.5, (1, tokens, hidden), &Device::Cpu)?
                                .to_dtype(DType::F16)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut sum_f32 = Tensor::zeros((1, tokens, hidden), DType::F32, &Device::Cpu)?;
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
                        for (rank, (res_r, part_r, inj_r, w_r, peers)) in inputs.iter().enumerate()
                        {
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
                                "ar_combine res hidden={hidden} tokens={tokens} norm={with_norm} rank={rank}"
                            );
                            assert_eq!(
                                got_xn.as_ref().map(values).transpose()?,
                                want_xn_v,
                                "ar_combine xn hidden={hidden} tokens={tokens} norm={with_norm} rank={rank}"
                            );
                        }
                    }
                }
            }
            Ok(())
        }

        fn rel_l2_slice(a: &[f32], b: &[f32]) -> f32 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num.sqrt() / den.sqrt().max(1e-12)) as f32
        }

        #[test]
        fn fused_out_proj_ar_combine_w8_matches_reference() -> Result<()> {
            const EPS: f64 = 1e-6;
            const WORLD: usize = 4;
            const GPUS: usize = 4;
            const HC_STREAMS: usize = 4;
            const K_LOCAL: usize = 1024;
            let Ok(count) = CudaContext::device_count() else {
                return Ok(());
            };
            if (count as usize) < GPUS || !crate::v100::enabled() {
                return Ok(());
            }
            assert_eq!(std::env::var(MODULE_LOADING_ENV).as_deref(), Ok("EAGER"));
            let devices = (0..WORLD)
                .map(|r| Device::new_cuda_with_stream(r % GPUS))
                .collect::<Result<Vec<_>>>()?;
            let buffers = buffers(devices, GPUS)?;
            for device in &buffers.devices {
                bind(device)?;
                super::super::prewarm_sync_buffers(device)?;
            }
            let done = Arc::new(AtomicBool::new(false));
            let active_case = Arc::new(Mutex::new(String::new()));
            let (flag, case_ref) = (done.clone(), active_case.clone());
            std::thread::spawn(move || {
                std::thread::sleep(WATCHDOG);
                if !flag.load(Ordering::SeqCst) {
                    let cur = case_ref.lock().map(|s| s.clone()).unwrap_or_default();
                    eprintln!("fused_out_proj_ar_combine_w8 hung: {cur}");
                    std::process::abort();
                }
            });
            for &hidden in &[2048usize, HIDDEN] {
                let weight_cpu = Tensor::randn(1f32, 0.1, HC_STREAMS * hidden, &Device::Cpu)?;
                let mut w8_ranks = Vec::with_capacity(WORLD);
                let mut dq_ranks = Vec::with_capacity(WORLD);
                for device in &buffers.devices {
                    bind(device)?;
                    let w_f16 = (Tensor::randn(0f32, 1.0, (hidden, K_LOCAL), &Device::Cpu)?
                        * 0.04)?
                        .to_dtype(DType::F16)?
                        .to_device(device)?;
                    let w8 = mistralrs_quant::V100W8Linear::from_weight(&w_f16, None)?;
                    let dq_cpu = w8
                        .dequantize_w()?
                        .to_dtype(DType::F32)?
                        .to_device(&Device::Cpu)?;
                    w8_ranks.push(w8);
                    dq_ranks.push(dq_cpu);
                }
                for tokens in [1, 2, 5, 8] {
                    let res_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS * hidden), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let inject_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let xs_cpu = (0..WORLD)
                        .map(|_| {
                            Tensor::randn(0f32, 0.5, (1, tokens, K_LOCAL), &Device::Cpu)?
                                .to_dtype(DType::F16)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut sum_f32 = Tensor::zeros((tokens, hidden), DType::F32, &Device::Cpu)?;
                    for r in 0..WORLD {
                        let part_f32 = xs_cpu[r]
                            .reshape((tokens, K_LOCAL))?
                            .to_dtype(DType::F32)?
                            .matmul(&dq_ranks[r].t()?.contiguous()?)?;
                        sum_f32 =
                            (sum_f32 + part_f32.to_dtype(DType::F16)?.to_dtype(DType::F32)?)?;
                    }
                    bind(&buffers.devices[0])?;
                    let reduced_f16 = sum_f32
                        .to_dtype(DType::F16)?
                        .reshape((1, tokens, hidden))?
                        .to_device(&buffers.devices[0])?;
                    let res_d0 = res_cpu.to_device(&buffers.devices[0])?;
                    let inj_d0 = inject_cpu.to_device(&buffers.devices[0])?;
                    let w_d0 = weight_cpu.to_device(&buffers.devices[0])?;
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
                        let mut inputs = Vec::with_capacity(WORLD);
                        for (rank, device) in buffers.devices.iter().enumerate() {
                            bind(device)?;
                            inputs.push((
                                res_cpu.to_device(device)?,
                                xs_cpu[rank].to_device(device)?,
                                inject_cpu.to_device(device)?,
                                weight_cpu.to_device(device)?,
                                peers_of(rank, &buffers.bases),
                            ));
                        }
                        // Two consecutive passes prove both NVLink stripe epochs and dual-epoch L2 sync reset cleanly.
                        for pass in 0..2 {
                            if let Ok(mut cur) = active_case.lock() {
                                *cur = format!(
                                    "hidden={hidden} tokens={tokens} norm={with_norm} pass={pass}"
                                );
                            }
                            let mut outputs = Vec::with_capacity(WORLD);
                            let gate = Gate::new()?;
                            for (rank, (res_r, x_r, inj_r, w_r, peers)) in inputs.iter().enumerate()
                            {
                                gate.hold(&buffers.devices[rank])?;
                                outputs.push(
                                    super::super::out_proj_ar_combine_w8(
                                        super::super::OutProjArCombineW8Args {
                                            res: res_r,
                                            x: x_r,
                                            weight_i8: w8_ranks[rank].weight_i8(),
                                            scales: w8_ranks[rank].scales(),
                                            inject: inj_r,
                                            next_norm: with_norm.then_some(w_r),
                                            hc: HC_STREAMS,
                                            eps: EPS,
                                            peers: Some(peers),
                                        },
                                    )?
                                    .expect("out_proj_ar_combine_w8 supported"),
                                );
                            }
                            gate.open();
                            for device in &buffers.devices {
                                bind(device)?;
                                device.synchronize()?;
                            }
                            let rank0_res = values(&outputs[0].0)?;
                            let rank0_xn = outputs[0].1.as_ref().map(values).transpose()?;
                            for (rank, (got_res, got_xn)) in outputs.iter().enumerate() {
                                let got_res_v = values(got_res)?;
                                assert_eq!(
                                    got_res_v, rank0_res,
                                    "fused out_proj cross-rank bit-exact hidden={hidden} tokens={tokens} norm={with_norm} pass={pass} rank={rank}"
                                );
                                let res_err = rel_l2_slice(&got_res_v, &want_res_v);
                                assert!(
                                    res_err < 2e-3,
                                    "fused out_proj res rel_err={res_err} hidden={hidden} tokens={tokens} norm={with_norm} pass={pass} rank={rank}"
                                );
                                match (got_xn.as_ref(), want_xn_v.as_ref(), rank0_xn.as_ref()) {
                                    (Some(g), Some(w), Some(r0)) => {
                                        let got_xn_v = values(g)?;
                                        assert_eq!(
                                            &got_xn_v, r0,
                                            "fused out_proj xn cross-rank bit-exact hidden={hidden} tokens={tokens} pass={pass} rank={rank}"
                                        );
                                        let xn_err = rel_l2_slice(&got_xn_v, w);
                                        assert!(
                                            xn_err < 2e-3,
                                            "fused out_proj xn rel_err={xn_err} hidden={hidden} tokens={tokens} pass={pass} rank={rank}"
                                        );
                                    }
                                    (None, None, None) => {}
                                    _ => panic!("norm output presence mismatch"),
                                }
                            }
                        }
                    }
                }
            }
            done.store(true, Ordering::SeqCst);
            Ok(())
        }

        #[test]
        fn fused_moe_finalize_ar_combine_matches_reference() -> Result<()> {
            const EPS: f64 = 1e-6;
            const WORLD: usize = 4;
            const GPUS: usize = 4;
            const HC_STREAMS: usize = 4;
            let Ok(count) = CudaContext::device_count() else {
                return Ok(());
            };
            if (count as usize) < GPUS || !crate::v100::enabled() {
                return Ok(());
            }
            assert_eq!(std::env::var(MODULE_LOADING_ENV).as_deref(), Ok("EAGER"));
            let devices = (0..WORLD)
                .map(|r| Device::new_cuda_with_stream(r % GPUS))
                .collect::<Result<Vec<_>>>()?;
            let buffers = buffers(devices, GPUS)?;
            for device in &buffers.devices {
                bind(device)?;
                super::super::prewarm_sync_buffers(device)?;
            }
            let done = Arc::new(AtomicBool::new(false));
            let active_case = Arc::new(Mutex::new(String::new()));
            let (flag, case_ref) = (done.clone(), active_case.clone());
            std::thread::spawn(move || {
                std::thread::sleep(WATCHDOG);
                if !flag.load(Ordering::SeqCst) {
                    let cur = case_ref.lock().map(|s| s.clone()).unwrap_or_default();
                    eprintln!("fused_moe_finalize_ar_combine hung: {cur}");
                    std::process::abort();
                }
            });
            for &hidden in &[2048usize, HIDDEN] {
                let weight_cpu = Tensor::randn(1f32, 0.1, HC_STREAMS * hidden, &Device::Cpu)?;
                for tokens in [1, 2, 5, 8] {
                    let res_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS * hidden), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let inject_cpu =
                        Tensor::randn(0f32, 1.0, (1, tokens, HC_STREAMS), &Device::Cpu)?
                            .to_dtype(DType::F16)?;
                    let accs_cpu = (0..WORLD)
                        .map(|_| Tensor::randn(0f32, 0.4, (tokens, hidden), &Device::Cpu))
                        .collect::<Result<Vec<_>>>()?;
                    let shared_outs_cpu = (0..WORLD)
                        .map(|_| {
                            Tensor::randn(0f32, 0.4, (tokens, hidden), &Device::Cpu)?
                                .to_dtype(DType::F16)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let shared_gates_cpu = (0..WORLD)
                        .map(|_| {
                            candle_nn::ops::sigmoid(&Tensor::randn(
                                0f32,
                                1.0,
                                tokens,
                                &Device::Cpu,
                            )?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    for with_shared in [true, false] {
                        let mut sum_f32 =
                            Tensor::zeros((tokens, hidden), DType::F32, &Device::Cpu)?;
                        for r in 0..WORLD {
                            let part_r = if with_shared {
                                let gated = shared_outs_cpu[r]
                                    .to_dtype(DType::F32)?
                                    .broadcast_mul(&shared_gates_cpu[r].reshape((tokens, 1))?)?;
                                (&accs_cpu[r] + &gated)?
                            } else {
                                accs_cpu[r].clone()
                            };
                            sum_f32 =
                                (sum_f32 + part_r.to_dtype(DType::F16)?.to_dtype(DType::F32)?)?;
                        }
                        bind(&buffers.devices[0])?;
                        let reduced_f16 = sum_f32
                            .to_dtype(DType::F16)?
                            .reshape((1, tokens, hidden))?
                            .to_device(&buffers.devices[0])?;
                        let res_d0 = res_cpu.to_device(&buffers.devices[0])?;
                        let inj_d0 = inject_cpu.to_device(&buffers.devices[0])?;
                        let w_d0 = weight_cpu.to_device(&buffers.devices[0])?;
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
                            for pass in 0..2 {
                                if let Ok(mut cur) = active_case.lock() {
                                    *cur = format!(
                                        "hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass}"
                                    );
                                }
                                let mut inputs = Vec::with_capacity(WORLD);
                                for (rank, device) in buffers.devices.iter().enumerate() {
                                    bind(device)?;
                                    inputs.push((
                                        res_cpu.to_device(device)?,
                                        accs_cpu[rank].to_device(device)?,
                                        shared_outs_cpu[rank].to_device(device)?,
                                        shared_gates_cpu[rank].to_device(device)?,
                                        inject_cpu.to_device(device)?,
                                        weight_cpu.to_device(device)?,
                                        peers_of(rank, &buffers.bases),
                                    ));
                                }
                                let mut outputs = Vec::with_capacity(WORLD);
                                let gate = Gate::new()?;
                                for (rank, (res_r, acc_r, so_r, sg_r, inj_r, w_r, peers)) in
                                    inputs.iter().enumerate()
                                {
                                    gate.hold(&buffers.devices[rank])?;
                                    outputs.push(
                                        super::super::moe_finalize_ar_combine(
                                            super::super::MoeFinalizeArCombineArgs {
                                                res: res_r,
                                                acc_buf: acc_r,
                                                shared_out: with_shared.then_some(so_r),
                                                shared_gate: with_shared.then_some(sg_r),
                                                inject: inj_r,
                                                next_norm: with_norm.then_some(w_r),
                                                hc: HC_STREAMS,
                                                eps: EPS,
                                                peers: Some(peers),
                                            },
                                        )?
                                        .expect("moe_finalize_ar_combine supported"),
                                    );
                                }
                                gate.open();
                                for device in &buffers.devices {
                                    bind(device)?;
                                    device.synchronize()?;
                                }
                                let rank0_res = values(&outputs[0].0)?;
                                let rank0_xn = outputs[0].1.as_ref().map(values).transpose()?;
                                for (rank, ((got_res, got_xn), (_, acc_r, ..))) in
                                    outputs.iter().zip(&inputs).enumerate()
                                {
                                    bind(&buffers.devices[rank])?;
                                    let residual_acc =
                                        acc_r.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                                    assert_eq!(
                                        residual_acc, 0.0,
                                        "acc_buf must be self-zeroed hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass} rank={rank}"
                                    );
                                    let got_res_v = values(got_res)?;
                                    assert_eq!(
                                        got_res_v, rank0_res,
                                        "fused moe_finalize cross-rank bit-exact hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass} rank={rank}"
                                    );
                                    let res_err = rel_l2_slice(&got_res_v, &want_res_v);
                                    assert!(
                                        res_err < 1e-3,
                                        "fused moe_finalize res rel_err={res_err} hidden={hidden} tokens={tokens} shared={with_shared} norm={with_norm} pass={pass} rank={rank}"
                                    );
                                    match (got_xn.as_ref(), want_xn_v.as_ref(), rank0_xn.as_ref()) {
                                        (Some(g), Some(w), Some(r0)) => {
                                            let got_xn_v = values(g)?;
                                            assert_eq!(
                                                &got_xn_v, r0,
                                                "fused moe_finalize xn cross-rank bit-exact hidden={hidden} tokens={tokens} shared={with_shared} pass={pass} rank={rank}"
                                            );
                                            let xn_err = rel_l2_slice(&got_xn_v, w);
                                            assert!(
                                                xn_err < 2e-3,
                                                "fused moe_finalize xn rel_err={xn_err} hidden={hidden} tokens={tokens} shared={with_shared} pass={pass} rank={rank}"
                                            );
                                        }
                                        (None, None, None) => {}
                                        _ => panic!("norm output presence mismatch"),
                                    }
                                }
                            }
                        }
                    }
                }
            }
            done.store(true, Ordering::SeqCst);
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
