//! Softmax top-k MoE routing on SM70, alone and fused with shared-expert GLU down and route binning.

use candle_core::{DType, Device, Result, Tensor, D};
use half::f16;

use super::device_ptr;
use super::gemv::{glu_shape, GluShape, V100W8Linear};
use super::gguf::runtime::retain_graph_tensors;

const DECODE_TILE_BYTES: usize = 32;
const VEC_HALVES: usize = 8;
const VEC_ALIGN_BYTES: u64 = 16;
const W8_ALIGN_BYTES: u64 = 8;
const PROJ_MIXED_MAX_TOKENS: usize = 8;

mod ffi {
    use core::ffi::c_void;

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    /// `MoeFrontProjMixedArgs` in v100_moe_front.cu.
    #[repr(C)]
    pub(super) struct MoeFrontProjMixedArgs {
        pub(super) x: *const c_void,
        pub(super) router_w: *const c_void,
        pub(super) shared_gate_w: *const c_void,
        pub(super) gu_w_i8: *const c_void,
        pub(super) gu_scales: *const f32,
        pub(super) router_out: *mut c_void,
        pub(super) shared_gate_out: *mut c_void,
        pub(super) gu_out: *mut c_void,
        pub(super) tokens: i32,
        pub(super) n_experts: i32,
        pub(super) n_gu: i32,
        pub(super) k: i32,
    }

    /// `MoeFrontArgs` in v100_moe_front.cu.
    #[repr(C)]
    pub(super) struct MoeFrontArgs {
        pub(super) logits: *const c_void,
        pub(super) weights: *mut f32,
        pub(super) ids: *mut u32,
        pub(super) gate_up: *const c_void,
        pub(super) w: *const c_void,
        pub(super) w_scales: *const f32,
        pub(super) y: *mut c_void,
        pub(super) shared_gate_logits: *const c_void,
        pub(super) shared_gate_sigmoid: *mut f32,
        pub(super) tiles: *mut c_void,
        pub(super) num_tiles: *mut i32,
        pub(super) tokens: i32,
        pub(super) n_experts: i32,
        pub(super) top_k: i32,
        pub(super) ld: i32,
        pub(super) n: i32,
        pub(super) k: i32,
        pub(super) shared_gate_ld: i32,
        pub(super) output_scale: f32,
        pub(super) renormalize: bool,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_router_topk_supported(n_experts: i32, top_k: i32) -> bool;
        pub(super) fn mistralrs_v100_router_topk_softmax(
            logits: *const c_void,
            weights: *mut f32,
            ids: *mut u32,
            n_rows: i32,
            n_experts: i32,
            top_k: i32,
            renormalize: bool,
            output_scale: f32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_router_topk_softmax_with_gate(
            logits: *const c_void,
            weights: *mut f32,
            ids: *mut u32,
            shared_gate_logits: *const c_void,
            shared_gate_ld: i32,
            shared_gate_sigmoid: *mut f32,
            n_rows: i32,
            n_experts: i32,
            top_k: i32,
            renormalize: bool,
            output_scale: f32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_moe_front_supported(
            tokens: i32,
            n_experts: i32,
            top_k: i32,
            k: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_moe_front_proj_mixed(
            args: *const MoeFrontProjMixedArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_moe_front(args: *const MoeFrontArgs, stream: CUstream) -> i32;
    }
}

/// Top-k experts by softmax score of f16 `logits: [.., n_experts]`, as `(weights f32, ids u32)` of shape `[.., top_k]`;
/// the weights are `renormalize`d over the selection and scaled by `output_scale`. `None` when the logits are not f16
/// on an SM70 device or the shape is out of the kernel's range.
pub fn router_topk_softmax(
    logits: &Tensor,
    top_k: usize,
    renormalize: bool,
    output_scale: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    let Device::Cuda(dev) = logits.device() else {
        return Ok(None);
    };
    if logits.dtype() != DType::F16 || !super::sm70(logits.device()) {
        return Ok(None);
    }
    let n_experts = logits.dim(D::Minus1)?;
    if !unsafe { ffi::mistralrs_v100_router_topk_supported(n_experts as i32, top_k as i32) } {
        return Ok(None);
    }
    let logits = logits.contiguous()?;
    let n_rows = logits.elem_count() / n_experts;
    let mut out_dims = logits.dims().to_vec();
    *out_dims.last_mut().expect("rank >= 1") = top_k;
    let (weights, ids) = unsafe {
        (
            Tensor::empty(out_dims.as_slice(), DType::F32, logits.device())?,
            Tensor::empty(out_dims.as_slice(), DType::U32, logits.device())?,
        )
    };
    let status = unsafe {
        ffi::mistralrs_v100_router_topk_softmax(
            device_ptr::<f16>(&logits)? as *const core::ffi::c_void,
            device_ptr::<f32>(&weights)? as *mut f32,
            device_ptr::<u32>(&ids)? as *mut u32,
            n_rows as i32,
            n_experts as i32,
            top_k as i32,
            renormalize,
            output_scale,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 router top-k failed with CUDA status {status}");
    }
    Ok(Some((weights, ids)))
}

/// [`router_topk_softmax`] fused with `sigmoid(shared_gate_logits[:, 0])` when provided.
pub(crate) fn router_topk_softmax_with_gate(
    logits: &Tensor,
    shared_gate_logits: Option<&Tensor>,
    top_k: usize,
    renormalize: bool,
    output_scale: f32,
) -> Result<Option<(Tensor, Tensor, Option<Tensor>)>> {
    let Some(sg_logits) = shared_gate_logits else {
        return Ok(
            router_topk_softmax(logits, top_k, renormalize, output_scale)?
                .map(|(w, i)| (w, i, None)),
        );
    };
    let Device::Cuda(dev) = logits.device() else {
        return Ok(None);
    };
    if logits.dtype() != DType::F16
        || sg_logits.dtype() != DType::F16
        || !super::sm70(logits.device())
    {
        return Ok(None);
    }
    let Ok((n_rows, n_experts)) = logits.dims2() else {
        return Ok(None);
    };
    let Ok((sg_rows, sg_cols)) = sg_logits.dims2() else {
        return Ok(None);
    };
    if sg_rows != n_rows
        || sg_cols == 0
        || !unsafe { ffi::mistralrs_v100_router_topk_supported(n_experts as i32, top_k as i32) }
    {
        return Ok(None);
    }
    let logits = logits.contiguous()?;
    let sg_logits = sg_logits.contiguous()?;
    let (weights, ids, shared_gate) = unsafe {
        (
            Tensor::empty((n_rows, top_k), DType::F32, logits.device())?,
            Tensor::empty((n_rows, top_k), DType::U32, logits.device())?,
            Tensor::empty(n_rows, DType::F32, logits.device())?,
        )
    };
    retain_graph_tensors([&logits, &sg_logits, &weights, &ids, &shared_gate])?;
    let status = unsafe {
        ffi::mistralrs_v100_router_topk_softmax_with_gate(
            device_ptr::<f16>(&logits)? as *const core::ffi::c_void,
            device_ptr::<f32>(&weights)? as *mut f32,
            device_ptr::<u32>(&ids)? as *mut u32,
            device_ptr::<f16>(&sg_logits)? as *const core::ffi::c_void,
            sg_cols as i32,
            device_ptr::<f32>(&shared_gate)? as *mut f32,
            n_rows as i32,
            n_experts as i32,
            top_k as i32,
            renormalize,
            output_scale,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 router top-k with gate failed with CUDA status {status}");
    }
    Ok(Some((weights, ids, Some(shared_gate))))
}

/// The routing and the shared expert's output of one MoE block.
pub struct MoeFront {
    /// Softmax weights of the selected experts, `[tokens, top_k]` f32.
    pub weights: Tensor,
    /// Selected expert ids, `[tokens, top_k]` u32.
    pub ids: Tensor,
    /// `(silu(gate) * up) @ shared_down.T`, `[tokens, n]` f16.
    pub shared_out: Tensor,
    /// Precomputed `sigmoid(x @ shared_expert_gate.T)`, `[tokens]` f32 when folded into front.
    pub shared_gate: Option<Tensor>,
    /// Pre-binned `MoeDecodeTile` array (`[routes * 32]` u8) for grouped decode when fused.
    pub tiles: Option<Tensor>,
    /// Pre-binned tile count (`[1]` u32) matching `tiles`.
    pub num_tiles: Option<Tensor>,
}

pub(crate) struct MoeFrontFusedParams<'a> {
    pub(crate) router_logits: &'a Tensor,
    pub(crate) gate_up: &'a Tensor,
    pub(crate) shared_down_f16: &'a Tensor,
    pub(crate) shared_down_w8: Option<&'a V100W8Linear>,
    pub(crate) shared_gate_logits: Option<&'a Tensor>,
    pub(crate) bin_tiles: bool,
    pub(crate) top_k: usize,
    pub(crate) renormalize: bool,
    pub(crate) output_scale: f32,
}

fn w8_down_shape(gate_up: &Tensor, w8: &V100W8Linear) -> Result<Option<GluShape>> {
    let w_i8 = w8.weight_i8();
    let scales = w8.scales();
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
        || *col_stride != 1
        || !row_stride.is_multiple_of(VEC_HALVES)
        || !device_ptr::<f16>(gate_up)?.is_multiple_of(VEC_ALIGN_BYTES)
        || !device_ptr::<u8>(w_i8)?.is_multiple_of(W8_ALIGN_BYTES)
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

/// Single-launch mixed precision front projection (`tokens <= 8`): F16 `router_w` (+ optional F16 `shared_gate_w`)
/// and W8 `gu_w8`, returning `(router_logits, gate_up, shared_gate_logits)`.
pub(crate) fn moe_front_proj_mixed(
    x: &Tensor,
    router_w: &Tensor,
    shared_gate_w: Option<&Tensor>,
    gu_w8: &V100W8Linear,
) -> Result<Option<(Tensor, Tensor, Option<Tensor>)>> {
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let w_i8 = gu_w8.weight_i8();
    let scales = gu_w8.scales();
    if x.dtype() != DType::F16
        || router_w.dtype() != DType::F16
        || w_i8.dtype() != DType::U8
        || scales.dtype() != DType::F32
        || !super::sm70(x.device())
        || !router_w.is_contiguous()
        || !w_i8.is_contiguous()
    {
        return Ok(None);
    }
    let (Ok((tokens, k)), Ok((n_experts, rk)), Ok((n_gu, gk))) =
        (x.dims2(), router_w.dims2(), w_i8.dims2())
    else {
        return Ok(None);
    };
    if tokens == 0
        || tokens > PROJ_MIXED_MAX_TOKENS
        || n_experts == 0
        || n_gu == 0
        || k == 0
        || rk != k
        || gk != k
        || !k.is_multiple_of(VEC_HALVES)
        || scales.dims() != [n_gu]
        || !device_ptr::<f16>(router_w)?.is_multiple_of(VEC_ALIGN_BYTES)
        || !device_ptr::<u8>(w_i8)?.is_multiple_of(W8_ALIGN_BYTES)
    {
        return Ok(None);
    }
    let sg_w_c = match shared_gate_w {
        Some(sg) if sg.dtype() == DType::F16 && sg.elem_count() == k => {
            let mut c = sg.contiguous()?;
            if !device_ptr::<f16>(&c)?.is_multiple_of(VEC_ALIGN_BYTES) {
                c = c.copy()?;
            }
            Some(c)
        }
        Some(_) => return Ok(None),
        None => None,
    };
    let mut x_c = x.contiguous()?;
    if !device_ptr::<f16>(&x_c)?.is_multiple_of(VEC_ALIGN_BYTES) {
        x_c = x_c.copy()?;
    }
    let scales_c = scales.contiguous()?;
    let (router_out, gu_out, sg_out) = unsafe {
        (
            Tensor::empty((tokens, n_experts), DType::F16, x.device())?,
            Tensor::empty((tokens, n_gu), DType::F16, x.device())?,
            sg_w_c
                .as_ref()
                .map(|_| Tensor::empty((tokens, 1), DType::F16, x.device()))
                .transpose()?,
        )
    };
    retain_graph_tensors([&x_c, router_w, w_i8, &scales_c, &router_out, &gu_out])?;
    if let Some(sg) = &sg_w_c {
        retain_graph_tensors([sg])?;
    }
    if let Some(sgo) = &sg_out {
        retain_graph_tensors([sgo])?;
    }
    let args = ffi::MoeFrontProjMixedArgs {
        x: device_ptr::<f16>(&x_c)? as *const core::ffi::c_void,
        router_w: device_ptr::<f16>(router_w)? as *const core::ffi::c_void,
        shared_gate_w: sg_w_c.as_ref().map_or(Ok(0), device_ptr::<f16>)?
            as *const core::ffi::c_void,
        gu_w_i8: device_ptr::<u8>(w_i8)? as *const core::ffi::c_void,
        gu_scales: device_ptr::<f32>(&scales_c)? as *const f32,
        router_out: device_ptr::<f16>(&router_out)? as *mut core::ffi::c_void,
        shared_gate_out: sg_out.as_ref().map_or(Ok(0), device_ptr::<f16>)?
            as *mut core::ffi::c_void,
        gu_out: device_ptr::<f16>(&gu_out)? as *mut core::ffi::c_void,
        tokens: tokens as i32,
        n_experts: n_experts as i32,
        n_gu: n_gu as i32,
        k: k as i32,
    };
    let status =
        unsafe { ffi::mistralrs_v100_moe_front_proj_mixed(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 MoE front mixed projection failed with CUDA status {status}");
    }
    Ok(Some((router_out, gu_out, sg_out)))
}

pub(crate) fn moe_front_fused(p: MoeFrontFusedParams<'_>) -> Result<Option<MoeFront>> {
    let Device::Cuda(dev) = p.gate_up.device() else {
        return Ok(None);
    };
    let (use_w8, shape) = match p.shared_down_w8 {
        Some(w8) => match w8_down_shape(p.gate_up, w8)? {
            Some(s) => (true, s),
            None => match glu_shape(p.gate_up, p.shared_down_f16)? {
                Some(s) => (false, s),
                None => return Ok(None),
            },
        },
        None => match glu_shape(p.gate_up, p.shared_down_f16)? {
            Some(s) => (false, s),
            None => return Ok(None),
        },
    };
    let GluShape {
        tokens,
        n,
        k,
        row_stride,
    } = shape;
    let Ok((rows, n_experts)) = p.router_logits.dims2() else {
        return Ok(None);
    };
    if p.router_logits.dtype() != DType::F16
        || rows != tokens
        || !unsafe {
            ffi::mistralrs_v100_moe_front_supported(
                tokens as i32,
                n_experts as i32,
                p.top_k as i32,
                k as i32,
            )
        }
    {
        return Ok(None);
    }
    let sg_checked = match p.shared_gate_logits {
        Some(sg) if sg.dtype() == DType::F16 => {
            let Ok((sg_rows, sg_cols)) = sg.dims2() else {
                return Ok(None);
            };
            if sg_rows != tokens || sg_cols == 0 {
                return Ok(None);
            }
            Some((sg.contiguous()?, sg_cols))
        }
        Some(_) => return Ok(None),
        None => None,
    };
    let router_logits = p.router_logits.contiguous()?;
    let do_bin = p.bin_tiles && tokens > 1;
    let routes = tokens * p.top_k;
    let (weights, ids, shared_out, shared_gate, tiles, num_tiles) = unsafe {
        (
            Tensor::empty((tokens, p.top_k), DType::F32, p.gate_up.device())?,
            Tensor::empty((tokens, p.top_k), DType::U32, p.gate_up.device())?,
            Tensor::empty((tokens, n), DType::F16, p.gate_up.device())?,
            sg_checked
                .as_ref()
                .map(|_| Tensor::empty(tokens, DType::F32, p.gate_up.device()))
                .transpose()?,
            do_bin
                .then(|| Tensor::empty(routes * DECODE_TILE_BYTES, DType::U8, p.gate_up.device()))
                .transpose()?,
            do_bin
                .then(|| Tensor::empty(1, DType::U32, p.gate_up.device()))
                .transpose()?,
        )
    };
    let w8_scales_c = if use_w8 {
        Some(
            p.shared_down_w8
                .expect("w8 checked")
                .scales()
                .contiguous()?,
        )
    } else {
        None
    };
    retain_graph_tensors([&router_logits, p.gate_up, &weights, &ids, &shared_out])?;
    if use_w8 {
        let w8 = p.shared_down_w8.expect("w8 checked");
        retain_graph_tensors([w8.weight_i8(), w8_scales_c.as_ref().expect("scales")])?;
    } else {
        retain_graph_tensors([p.shared_down_f16])?;
    }
    if let Some((sg, _)) = &sg_checked {
        retain_graph_tensors([sg])?;
    }
    for opt in [&shared_gate, &tiles, &num_tiles] {
        if let Some(t) = opt {
            retain_graph_tensors([t])?;
        }
    }
    let (w_ptr, w_scales_ptr) = if use_w8 {
        let w8 = p.shared_down_w8.expect("w8 checked");
        (
            device_ptr::<u8>(w8.weight_i8())? as *const core::ffi::c_void,
            device_ptr::<f32>(w8_scales_c.as_ref().expect("scales"))? as *const f32,
        )
    } else {
        (
            device_ptr::<f16>(p.shared_down_f16)? as *const core::ffi::c_void,
            std::ptr::null(),
        )
    };
    let (sg_logits_ptr, sg_ld, sg_out_ptr) = match (&sg_checked, &shared_gate) {
        (Some((sg, cols)), Some(out)) => (
            device_ptr::<f16>(sg)? as *const core::ffi::c_void,
            *cols as i32,
            device_ptr::<f32>(out)? as *mut f32,
        ),
        _ => (std::ptr::null(), 0, std::ptr::null_mut()),
    };
    let args = ffi::MoeFrontArgs {
        logits: device_ptr::<f16>(&router_logits)? as *const core::ffi::c_void,
        weights: device_ptr::<f32>(&weights)? as *mut f32,
        ids: device_ptr::<u32>(&ids)? as *mut u32,
        gate_up: device_ptr::<f16>(p.gate_up)? as *const core::ffi::c_void,
        w: w_ptr,
        w_scales: w_scales_ptr,
        y: device_ptr::<f16>(&shared_out)? as *mut core::ffi::c_void,
        shared_gate_logits: sg_logits_ptr,
        shared_gate_sigmoid: sg_out_ptr,
        tiles: tiles.as_ref().map_or(Ok(0), device_ptr::<u8>)? as *mut core::ffi::c_void,
        num_tiles: num_tiles.as_ref().map_or(Ok(0), device_ptr::<u32>)? as *mut i32,
        tokens: tokens as i32,
        n_experts: n_experts as i32,
        top_k: p.top_k as i32,
        ld: row_stride as i32,
        n: n as i32,
        k: k as i32,
        shared_gate_ld: sg_ld,
        output_scale: p.output_scale,
        renormalize: p.renormalize,
    };
    let status = unsafe { ffi::mistralrs_v100_moe_front(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 MoE front failed with CUDA status {status}");
    }
    Ok(Some(MoeFront {
        weights,
        ids,
        shared_out,
        shared_gate,
        tiles,
        num_tiles,
    }))
}

/// [`router_topk_softmax`] of `router_logits: [tokens, n_experts]` together with the shared expert's down projection
/// over `gate_up: [tokens, 2k]` and `shared_down: [n, k]`, in one launch.
pub fn moe_front(
    router_logits: &Tensor,
    gate_up: &Tensor,
    shared_down: &Tensor,
    top_k: usize,
    renormalize: bool,
    output_scale: f32,
) -> Result<Option<MoeFront>> {
    moe_front_fused(MoeFrontFusedParams {
        router_logits,
        gate_up,
        shared_down_f16: shared_down,
        shared_down_w8: None,
        shared_gate_logits: None,
        bin_tiles: false,
        top_k,
        renormalize,
        output_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v100::gemv::glu_forward;
    use crate::QuantMethod;
    use candle_core::cuda::cudarc::driver::sys::CUstream;

    extern "C" {
        fn mistralrs_v100_glu_gemv(
            x: *const core::ffi::c_void,
            ld: i32,
            w: *const core::ffi::c_void,
            y: *mut core::ffi::c_void,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
    }

    const HIDDEN: usize = 2560;
    const HIDDEN_2048: usize = 2048;
    const TOP_K: usize = 10;
    const TOP_K_QWEN4: usize = 8;
    const GLU_TC_TOLERANCE: f32 = 3e-3;
    const W8_TOLERANCE: f32 = 5e-2;
    const SHAPES: [(usize, usize); 4] = [(512, 80), (512, 160), (512, 320), (512, 640)];
    const SHAPES_256: [(usize, usize); 4] = [(256, 64), (256, 128), (256, 256), (256, 512)];
    const ROW_PADDINGS: [usize; 2] = [0, 8];

    fn random_f16(shape: (usize, usize), scale: f64, dev: &Device) -> Result<Tensor> {
        Tensor::randn(0f32, scale as f32, shape, dev)?.to_dtype(DType::F16)
    }

    fn glu_gemv_only(gate_up: &Tensor, w: &Tensor) -> Result<Tensor> {
        let shape = glu_shape(gate_up, w)?.expect("shapes are supported");
        let Device::Cuda(dev) = gate_up.device() else {
            candle_core::bail!("expected CUDA device");
        };
        let y = unsafe { Tensor::empty((shape.tokens, shape.n), DType::F16, gate_up.device())? };
        let status = unsafe {
            mistralrs_v100_glu_gemv(
                device_ptr::<f16>(gate_up)? as *const core::ffi::c_void,
                shape.row_stride as i32,
                device_ptr::<f16>(w)? as *const core::ffi::c_void,
                device_ptr::<f16>(&y)? as *mut core::ffi::c_void,
                shape.tokens as i32,
                shape.n as i32,
                shape.k as i32,
                dev.cuda_stream().cu_stream(),
            )
        };
        assert_eq!(status, 0, "glu_gemv failed with CUDA status {status}");
        Ok(y)
    }

    fn assert_same(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
        let got = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let want = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got, want, "{what}");
        Ok(())
    }

    fn assert_close(got: &Tensor, want: &Tensor, tol: f32, what: &str) -> Result<()> {
        let got = got.to_dtype(DType::F32)?;
        let want = want.to_dtype(DType::F32)?;
        let err = ((got - &want)?.abs()? / (want.abs()? + 1.0)?)?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(err < tol, "{what}: max_rel_err={err} limit={tol}");
        Ok(())
    }

    fn reference_decode_tiles(ids: &[u32], n_experts: usize) -> Vec<(i32, Vec<u16>)> {
        let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); n_experts];
        for (r, &e) in ids.iter().enumerate() {
            buckets[e as usize].push(r as u16);
        }
        let mut out = Vec::new();
        for (e, rs) in buckets.into_iter().enumerate() {
            for chunk in rs.chunks(8) {
                out.push((e as i32, chunk.to_vec()));
            }
        }
        out
    }

    fn decode_tiles_from_bytes(bytes: &[u8], num_tiles: usize) -> Vec<(i32, Vec<u16>)> {
        let mut out = Vec::with_capacity(num_tiles);
        for t in 0..num_tiles {
            let b = &bytes[t * DECODE_TILE_BYTES..(t + 1) * DECODE_TILE_BYTES];
            let expert = i32::from_le_bytes(b[0..4].try_into().unwrap());
            let count = i32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
            let mut routes = Vec::with_capacity(count);
            for i in 0..count {
                let off = 8 + i * 2;
                routes.push(u16::from_le_bytes(b[off..off + 2].try_into().unwrap()));
            }
            out.push((expert, routes));
        }
        out
    }

    #[test]
    fn fused_front_is_the_two_launches_bit_for_bit() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n_experts, k) in SHAPES {
            for padding in ROW_PADDINGS {
                let w = (random_f16((HIDDEN, k), 1.0, &dev)? / (k as f64).sqrt())?;
                for tokens in 1..=8 {
                    let logits = random_f16((tokens, n_experts), 2.0, &dev)?;
                    let wide = random_f16((tokens, 2 * k + padding), 1.0, &dev)?;
                    let gate_up = wide.narrow(1, 0, 2 * k)?;
                    for renormalize in [true, false] {
                        let what = format!(
                            "experts={n_experts} k={k} padding={padding} tokens={tokens} renormalize={renormalize}"
                        );
                        let front = moe_front(&logits, &gate_up, &w, TOP_K, renormalize, 1.0)?
                            .expect("shapes are built");
                        let (weights, ids) = router_topk_softmax(&logits, TOP_K, renormalize, 1.0)?
                            .expect("shapes are supported");
                        let shared_out = glu_forward(&gate_up, &w)?.expect("shapes are supported");
                        assert_same(&front.weights, &weights, &what)?;
                        assert_same(&front.ids, &ids, &what)?;
                        if tokens == 1 {
                            let shared_gemv = glu_gemv_only(&gate_up, &w)?;
                            assert_same(&front.shared_out, &shared_gemv, &what)?;
                            assert_same(&front.shared_out, &shared_out, &what)?;
                        } else {
                            assert_close(&front.shared_out, &shared_out, GLU_TC_TOLERANCE, &what)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn router_topk_picks_the_largest_logits() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        let tokens = 5;
        let n_experts = 512;
        let logits = random_f16((tokens, n_experts), 2.0, &dev)?;
        let (weights, ids) =
            router_topk_softmax(&logits, TOP_K, true, 1.0)?.expect("shapes are supported");
        let logits = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let weights = weights.to_vec2::<f32>()?;
        let ids = ids.to_vec2::<u32>()?;
        for ((row, row_weights), row_ids) in logits.iter().zip(&weights).zip(&ids) {
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
            let want: Vec<u32> = order[..TOP_K].iter().map(|e| *e as u32).collect();
            assert_eq!(row_ids, &want);
            let top = row[order[0]];
            let exps: Vec<f32> = order[..TOP_K]
                .iter()
                .map(|e| (row[*e] - top).exp())
                .collect();
            let denom: f32 = exps.iter().sum();
            for (got, exp) in row_weights.iter().zip(&exps) {
                assert!(
                    (got - exp / denom).abs() < 1e-5,
                    "{got} against {}",
                    exp / denom
                );
            }
        }
        Ok(())
    }

    #[test]
    fn moe_front_supports_256_and_512_experts() {
        for tokens in 1..=8 {
            for (n_experts, k) in SHAPES_256 {
                assert!(unsafe {
                    ffi::mistralrs_v100_moe_front_supported(
                        tokens,
                        n_experts as i32,
                        TOP_K_QWEN4 as i32,
                        k as i32,
                    )
                });
            }
            for (n_experts, k) in SHAPES {
                assert!(unsafe {
                    ffi::mistralrs_v100_moe_front_supported(
                        tokens,
                        n_experts as i32,
                        TOP_K as i32,
                        k as i32,
                    )
                });
            }
        }
        assert!(!unsafe { ffi::mistralrs_v100_moe_front_supported(1, 64, 8, 128) });
        assert!(!unsafe { ffi::mistralrs_v100_moe_front_supported(1, 1024, 8, 128) });
        assert!(!unsafe { ffi::mistralrs_v100_moe_front_supported(0, 256, 8, 128) });
        assert!(!unsafe { ffi::mistralrs_v100_moe_front_supported(9, 256, 8, 128) });
        assert!(!unsafe { ffi::mistralrs_v100_moe_front_supported(1, 256, 8, 124) });
    }

    #[test]
    fn fused_front_256_experts_matches_separate_launches_bit_for_bit() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n_experts, k) in SHAPES_256 {
            for padding in ROW_PADDINGS {
                let w = (random_f16((HIDDEN_2048, k), 1.0, &dev)? / (k as f64).sqrt())?;
                for tokens in 1..=8 {
                    let logits = random_f16((tokens, n_experts), 2.0, &dev)?;
                    let wide = random_f16((tokens, 2 * k + padding), 1.0, &dev)?;
                    let gate_up = wide.narrow(1, 0, 2 * k)?;
                    for renormalize in [true, false] {
                        let what = format!(
                            "experts={n_experts} k={k} padding={padding} tokens={tokens} renormalize={renormalize}"
                        );
                        let front =
                            moe_front(&logits, &gate_up, &w, TOP_K_QWEN4, renormalize, 1.0)?
                                .expect("256-expert shapes are built");
                        let (weights, ids) =
                            router_topk_softmax(&logits, TOP_K_QWEN4, renormalize, 1.0)?
                                .expect("256-expert router is supported");
                        let shared_out = glu_forward(&gate_up, &w)?.expect("shapes are supported");
                        assert_same(&front.weights, &weights, &what)?;
                        assert_same(&front.ids, &ids, &what)?;
                        if tokens == 1 {
                            let shared_gemv = glu_gemv_only(&gate_up, &w)?;
                            assert_same(&front.shared_out, &shared_gemv, &what)?;
                            assert_same(&front.shared_out, &shared_out, &what)?;
                        } else {
                            assert_close(&front.shared_out, &shared_out, GLU_TC_TOLERANCE, &what)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fused_front_tc_w8_bin_and_shared_gate_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n_experts, top_k, hidden, k) in [
            (256usize, TOP_K_QWEN4, HIDDEN_2048, 64usize),
            (256, TOP_K_QWEN4, HIDDEN_2048, 128),
            (256, TOP_K_QWEN4, HIDDEN_2048, 256),
            (512, TOP_K, HIDDEN, 160),
        ] {
            let w_f16 = (random_f16((hidden, k), 1.0, &dev)? / (k as f64).sqrt())?;
            let w8 = V100W8Linear::from_weight(&w_f16, None)?;
            for tokens in [1usize, 2, 5, 8] {
                let logits = random_f16((tokens, n_experts), 2.0, &dev)?;
                let gate_up = random_f16((tokens, 2 * k), 1.0, &dev)?;
                let sg_logits = random_f16((tokens, 8), 2.0, &dev)?;
                let front = moe_front_fused(MoeFrontFusedParams {
                    router_logits: &logits,
                    gate_up: &gate_up,
                    shared_down_f16: &w_f16,
                    shared_down_w8: Some(&w8),
                    shared_gate_logits: Some(&sg_logits),
                    bin_tiles: true,
                    top_k,
                    renormalize: true,
                    output_scale: 1.0,
                })?
                .expect("fused front supported");

                let (weights_ref, ids_ref) =
                    router_topk_softmax(&logits, top_k, true, 1.0)?.expect("router supported");
                assert_same(&front.weights, &weights_ref, "fused weights")?;
                assert_same(&front.ids, &ids_ref, "fused ids")?;

                let ref_shared = glu_forward(&gate_up, &w_f16)?.expect("glu_forward supported");
                assert_close(
                    &front.shared_out,
                    &ref_shared,
                    W8_TOLERANCE,
                    &format!("w8 shared_out e={n_experts} k={k} t={tokens}"),
                )?;

                let sg_got = front
                    .shared_gate
                    .as_ref()
                    .expect("shared_gate computed")
                    .to_vec1::<f32>()?;
                let sg_in = sg_logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                for (t, (&g, row)) in sg_got.iter().zip(&sg_in).enumerate() {
                    let want = 1.0f32 / (1.0f32 + (-row[0]).exp());
                    assert!(
                        (g - want).abs() < 1e-5,
                        "shared_gate t={t}: got {g} want {want}"
                    );
                }

                if tokens > 1 {
                    let num_tiles = front
                        .num_tiles
                        .as_ref()
                        .expect("num_tiles populated")
                        .to_vec1::<u32>()?[0] as usize;
                    let tile_bytes = front
                        .tiles
                        .as_ref()
                        .expect("tiles populated")
                        .to_vec1::<u8>()?;
                    let got_tiles = decode_tiles_from_bytes(&tile_bytes, num_tiles);
                    let ids_flat = ids_ref.flatten_all()?.to_vec1::<u32>()?;
                    let want_tiles = reference_decode_tiles(&ids_flat, n_experts);
                    assert_eq!(
                        got_tiles, want_tiles,
                        "pre-binned tiles mismatch e={n_experts} k={k} t={tokens}"
                    );
                } else {
                    assert!(front.tiles.is_none() && front.num_tiles.is_none());
                }
            }
        }

        // Verify router_topk_softmax_with_gate at tokens=64 (b=8 r=8).
        let logits64 = random_f16((64, 256), 2.0, &dev)?;
        let sg64 = random_f16((64, 8), 2.0, &dev)?;
        let (w64, ids64, gate64) =
            router_topk_softmax_with_gate(&logits64, Some(&sg64), TOP_K_QWEN4, true, 1.0)?
                .expect("router with gate supported");
        let (w64_ref, ids64_ref) =
            router_topk_softmax(&logits64, TOP_K_QWEN4, true, 1.0)?.expect("router supported");
        assert_same(&w64, &w64_ref, "t=64 weights")?;
        assert_same(&ids64, &ids64_ref, "t=64 ids")?;
        let gate64_v = gate64.expect("gate64").to_vec1::<f32>()?;
        let sg64_v = sg64.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (t, (&g, row)) in gate64_v.iter().zip(&sg64_v).enumerate() {
            let want = 1.0f32 / (1.0f32 + (-row[0]).exp());
            assert!(
                (g - want).abs() < 1e-5,
                "t=64 gate[{t}]: got {g} want {want}"
            );
        }
        Ok(())
    }

    #[test]
    fn moe_front_proj_mixed_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n_experts, n_gu, k) in [
            (256usize, 256usize, HIDDEN_2048),
            (512, 320, HIDDEN),
            (17, 19, 72),
        ] {
            let scale = 1.0 / (k as f64).sqrt();
            let router_w = random_f16((n_experts, k), scale, &dev)?;
            let gu_f16 = random_f16((n_gu, k), scale, &dev)?;
            let gu_w8 = V100W8Linear::from_weight(&gu_f16, None)?;
            let gu_deq = gu_w8.dequantize_w()?.to_dtype(DType::F32)?;
            let router_f32 = router_w.to_dtype(DType::F32)?;
            let sg_w_2d = random_f16((1, k), scale, &dev)?;
            let sg_w_1d = sg_w_2d.reshape(k)?;
            let sg_f32 = sg_w_2d.to_dtype(DType::F32)?;

            for tokens in [1usize, 2, 5, 8] {
                let x = random_f16((tokens, k), 0.5, &dev)?;
                let x_f32 = x.to_dtype(DType::F32)?;
                let want_router = x_f32.matmul(&router_f32.t()?)?;
                let want_gu = x_f32.matmul(&gu_deq.t()?)?;
                let want_sg = x_f32.matmul(&sg_f32.t()?)?;

                for sg_opt in [None, Some(&sg_w_2d), Some(&sg_w_1d)] {
                    let (got_router, got_gu, got_sg) =
                        moe_front_proj_mixed(&x, &router_w, sg_opt, &gu_w8)?
                            .expect("moe_front_proj_mixed supported");
                    let tag = format!(
                        "mixed e={n_experts} gu={n_gu} k={k} t={tokens} sg={}",
                        sg_opt.is_some()
                    );
                    assert_close(&got_router, &want_router, GLU_TC_TOLERANCE, &tag)?;
                    assert_close(&got_gu, &want_gu, 1e-2, &tag)?;
                    match (sg_opt, got_sg) {
                        (Some(_), Some(sgo)) => {
                            assert_eq!(sgo.dims(), &[tokens, 1]);
                            assert_close(&sgo, &want_sg, GLU_TC_TOLERANCE, &tag)?;
                        }
                        (None, None) => {}
                        _ => panic!("{tag}: unexpected shared_gate_out presence"),
                    }
                }
            }
        }
        Ok(())
    }
}
