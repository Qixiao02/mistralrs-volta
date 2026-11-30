//! QSA output gate on SM70: `y * sigmoid(gate)` in one kernel that reads the gate straight out of the
//! merged q|gate projection, so the gate copy and the two unary passes it replaces disappear; see
//! `src/cuda/v100/qsa_gate.cu`.

use std::sync::OnceLock;

use candle_core::{DType, Result, Tensor};

use crate::cuda::qwen4_exp::dev_ptr;

mod ffi {
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_gate_mul(
            y: *const c_void,
            gate: *const c_void,
            gate_row: i64,
            gate_head: i64,
            out: *mut c_void,
            groups_per_row: i32,
            groups_per_head: i32,
            total: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Set to `0` to keep the separate sigmoid and broadcast multiply.
const ENABLE_ENV: &str = "MISTRALRS_V100_QSA_GATE";

/// Halfs per thread; the gate view's row and head strides must be multiples of it.
const VEC: usize = 8;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var(ENABLE_ENV).as_deref() != Ok("0"))
}

/// `y * sigmoid(gate)` for f16 contiguous `y: [b, s, heads * head_dim]` and `gate: [b, s, heads, head_dim]`
/// that is a strided view of the merged q|gate projection, or `None` outside the kernel's range.
pub(crate) fn gate_mul(y: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    if !enabled() || !super::enabled() {
        return Ok(None);
    }
    let (Ok((b, s, width)), Ok((gb, gs, heads, head_dim))) = (y.dims3(), gate.dims4()) else {
        return Ok(None);
    };
    let strides = gate.stride();
    if y.dtype() != DType::F16
        || gate.dtype() != DType::F16
        || !y.device().is_cuda()
        || !y.is_contiguous()
        || y.layout().start_offset() % VEC != 0
        || gate.layout().start_offset() % VEC != 0
        || (b, s) != (gb, gs)
        || width != heads * head_dim
        || head_dim == 0
        || head_dim % VEC != 0
        || strides[3] != 1
        || strides[2] % VEC != 0
        || strides[1] % VEC != 0
    {
        return Ok(None);
    }
    let groups_per_row = width / VEC;
    let groups_per_head = head_dim / VEC;
    let Some(total) = (b * s).checked_mul(groups_per_row) else {
        return Ok(None);
    };
    if total > i32::MAX as usize {
        return Ok(None);
    }
    let device = y.device();
    // Safety: the kernel writes every element of `out`.
    let out = unsafe { Tensor::empty((b, s, width), DType::F16, device)? };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_gate_mul(
            dev_ptr(y)? as *const _,
            dev_ptr(gate)? as *const _,
            strides[1] as i64,
            strides[2] as i64,
            dev_ptr(&out)? as *mut _,
            groups_per_row as i32,
            groups_per_head as i32,
            total as i32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA gate multiply failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, D};

    #[test]
    fn fused_gate_matches_the_separate_ops_on_a_strided_view() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (b, s, heads, head_dim) = (1usize, 5, 3, 128);
        let merged =
            Tensor::randn(0f32, 1.0, (b, s, heads, 2 * head_dim), &device)?.to_dtype(DType::F16)?;
        let y =
            Tensor::randn(0f32, 1.0, (b, s, heads * head_dim), &device)?.to_dtype(DType::F16)?;
        let gate = merged.narrow(D::Minus1, head_dim, head_dim)?;
        let fused = gate_mul(&y, &gate)?.expect("the kernel covers this layout");
        let reference = y.broadcast_mul(&candle_nn::ops::sigmoid(
            &gate.reshape((b, s, ()))?.to_dtype(DType::F16)?,
        )?)?;
        let diff = (fused.to_dtype(DType::F32)? - reference.to_dtype(DType::F32)?)?.abs()?;
        let worst = diff.max_all()?.to_scalar::<f32>()?;
        let mean = diff.mean_all()?.to_scalar::<f32>()?;
        // The kernel rounds the gate to half and the two paths are built with different
        // fast-math settings, so a few elements land a couple of half ulps apart; an
        // indexing mistake would move whole elements instead.
        assert!(
            worst <= 1e-2 && mean <= 1e-3,
            "fused gate: worst {worst}, mean {mean}"
        );
        Ok(())
    }

    #[test]
    fn a_head_dim_the_kernel_cannot_vectorize_falls_back() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let y = Tensor::zeros((1, 4, 178), DType::F16, &device)?;
        let gate = Tensor::zeros((1, 4, 2, 89), DType::F16, &device)?;
        assert!(gate_mul(&y, &gate)?.is_none());
        Ok(())
    }
}
