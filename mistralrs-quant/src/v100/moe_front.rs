//! Softmax top-k MoE routing on SM70, alone and in one launch with the shared expert's GLU down GEMV.

use candle_core::{DType, Device, Result, Tensor, D};
use half::f16;

use super::device_ptr;
use super::gemv::{glu_shape, GluShape};

mod ffi {
    use core::ffi::c_void;

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    /// `MoeFrontArgs` in v100_moe_front.cu.
    #[repr(C)]
    pub(super) struct MoeFrontArgs {
        pub(super) logits: *const c_void,
        pub(super) weights: *mut f32,
        pub(super) ids: *mut u32,
        pub(super) gate_up: *const c_void,
        pub(super) w: *const c_void,
        pub(super) y: *mut c_void,
        pub(super) tokens: i32,
        pub(super) n_experts: i32,
        pub(super) top_k: i32,
        pub(super) ld: i32,
        pub(super) n: i32,
        pub(super) k: i32,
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
        pub(super) fn mistralrs_v100_moe_front_supported(
            tokens: i32,
            n_experts: i32,
            top_k: i32,
            k: i32,
        ) -> bool;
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
    // Safety: the kernel writes every selected weight and id.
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

/// The routing and the shared expert's output of one MoE block.
pub struct MoeFront {
    /// Softmax weights of the selected experts, `[tokens, top_k]` f32.
    pub weights: Tensor,
    /// Selected expert ids, `[tokens, top_k]` u32.
    pub ids: Tensor,
    /// `(silu(gate) * up) @ shared_down.T`, `[tokens, n]` f16.
    pub shared_out: Tensor,
}

/// [`router_topk_softmax`] of `router_logits: [tokens, n_experts]` together with the shared expert's down GEMV over
/// `gate_up: [tokens, 2k]` and `shared_down: [n, k]` (as [`super::gemv::glu_forward`]), in one launch because neither
/// needs the other. `None` when the kernel does not take the shapes; the two operations then run separately.
pub fn moe_front(
    router_logits: &Tensor,
    gate_up: &Tensor,
    shared_down: &Tensor,
    top_k: usize,
    renormalize: bool,
    output_scale: f32,
) -> Result<Option<MoeFront>> {
    let Device::Cuda(dev) = gate_up.device() else {
        return Ok(None);
    };
    let Some(GluShape {
        tokens,
        n,
        k,
        row_stride,
    }) = glu_shape(gate_up, shared_down)?
    else {
        return Ok(None);
    };
    let Ok((rows, n_experts)) = router_logits.dims2() else {
        return Ok(None);
    };
    if router_logits.dtype() != DType::F16
        || rows != tokens
        || !unsafe {
            ffi::mistralrs_v100_moe_front_supported(
                tokens as i32,
                n_experts as i32,
                top_k as i32,
                k as i32,
            )
        }
    {
        return Ok(None);
    }
    let router_logits = router_logits.contiguous()?;
    // Safety: the launch writes every selected weight and id and every output element.
    let (weights, ids, shared_out) = unsafe {
        (
            Tensor::empty((tokens, top_k), DType::F32, gate_up.device())?,
            Tensor::empty((tokens, top_k), DType::U32, gate_up.device())?,
            Tensor::empty((tokens, n), DType::F16, gate_up.device())?,
        )
    };
    let args = ffi::MoeFrontArgs {
        logits: device_ptr::<f16>(&router_logits)? as *const core::ffi::c_void,
        weights: device_ptr::<f32>(&weights)? as *mut f32,
        ids: device_ptr::<u32>(&ids)? as *mut u32,
        gate_up: device_ptr::<f16>(gate_up)? as *const core::ffi::c_void,
        w: device_ptr::<f16>(shared_down)? as *const core::ffi::c_void,
        y: device_ptr::<f16>(&shared_out)? as *mut core::ffi::c_void,
        tokens: tokens as i32,
        n_experts: n_experts as i32,
        top_k: top_k as i32,
        ld: row_stride as i32,
        n: n as i32,
        k: k as i32,
        output_scale,
        renormalize,
    };
    let status = unsafe { ffi::mistralrs_v100_moe_front(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 MoE front failed with CUDA status {status}");
    }
    Ok(Some(MoeFront {
        weights,
        ids,
        shared_out,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v100::gemv::glu_forward;

    const HIDDEN: usize = 2560;
    const TOP_K: usize = 10;
    // (experts, shared down k): Swift at TP8, TP4, TP2 and TP1.
    const SHAPES: [(usize, usize); 4] = [(512, 80), (512, 160), (512, 320), (512, 640)];
    // Gate/up rows wider than 2k, as when the rows are a view into a larger activation.
    const ROW_PADDINGS: [usize; 2] = [0, 8];

    fn random_f16(shape: (usize, usize), scale: f64, dev: &Device) -> Result<Tensor> {
        Tensor::randn(0f32, scale as f32, shape, dev)?.to_dtype(DType::F16)
    }

    fn assert_same(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
        let got = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let want = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got, want, "{what}");
        Ok(())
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
                        assert_same(&front.shared_out, &shared_out, &what)?;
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
}
