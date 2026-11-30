//! Small f32 operators shared by the layers.

use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::silu;
use mistralrs_quant::QuantMethod;

pub(super) fn capture_tensor(tensor: Tensor) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    mistralrs_quant::v100_retain_capture_tensors([&tensor])?;
    Ok(tensor)
}

/// `weight * (x * rsqrt(mean(x^2) + eps))` over the last axis, f32.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let square = capture_tensor(x.sqr()?)?;
    let mean_sq = capture_tensor(square.mean_keepdim(D::Minus1)?)?;
    drop(square);
    let shifted = capture_tensor((mean_sq + eps)?)?;
    let root = capture_tensor(shifted.sqrt()?)?;
    let inv = capture_tensor(root.recip()?)?;
    let scaled = capture_tensor(x.broadcast_mul(&inv)?)?;
    capture_tensor(scaled.broadcast_mul(weight)?)
}

/// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, f32; a zero limit means no clamp.
pub fn clamped_swiglu(gate: &Tensor, up: &Tensor, limit: f32) -> Result<Tensor> {
    let (gate, up) = (gate.to_dtype(DType::F32)?, up.to_dtype(DType::F32)?);
    if limit <= 0.0 {
        return silu(&gate)? * up;
    }
    let limit = limit as f64;
    let gate = gate.clamp(f64::NEG_INFINITY, limit)?;
    let up = up.clamp(-limit, limit)?;
    silu(&gate)? * up
}

/// `x [.., k] f32 x w[n, k]^T -> [.., n] f32` for replicated f32 weights.
pub fn linear_f32(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let k = *dims.last().unwrap();
    let rows = x.elem_count() / k;
    let out = x.reshape((rows, k))?.matmul(&weight.t()?)?;
    let mut shape = dims;
    *shape.last_mut().unwrap() = weight.dim(0)?;
    out.reshape(shape)
}

/// Runs a quantized layer on f32 activations; the layer casts to its own activation type and back.
pub fn quant_forward(layer: &Arc<dyn QuantMethod>, x: &Tensor) -> Result<Tensor> {
    layer.forward(x)
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn rms_norm_matches_the_definition() -> Result<()> {
        let x = Tensor::from_vec(
            vec![1f32, -2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5],
            (2, 4),
            &Device::Cpu,
        )?;
        let w = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], 4, &Device::Cpu)?;
        let out = rms_norm(&x, &w, 1e-20)?.flatten_all()?.to_vec1::<f32>()?;
        let rms0 = ((1.0f64 + 4.0 + 9.0 + 16.0) / 4.0).sqrt();
        assert!((out[1] as f64 - (-2.0 / rms0) * 2.0).abs() < 1e-6);
        assert!((out[7] as f64 - 4.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn rms_norm_with_the_model_epsilon_keeps_a_zero_row_finite() -> Result<()> {
        let x = Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?;
        let w = Tensor::ones(4, DType::F32, &Device::Cpu)?;
        let out = rms_norm(&x, &w, 1e-20)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(out.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn swiglu_clamps_gate_from_above_and_up_on_both_sides() -> Result<()> {
        let gate = Tensor::from_vec(vec![-20f32, 0.5, 15.0, 3.0], 4, &Device::Cpu)?;
        let up = Tensor::from_vec(vec![30f32, -30.0, 2.0, 0.5], 4, &Device::Cpu)?;
        let out = clamped_swiglu(&gate, &up, 10.0)?.to_vec1::<f32>()?;
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let expected = [
            silu(-20.0) * 10.0,
            silu(0.5) * -10.0,
            silu(10.0) * 2.0,
            silu(3.0) * 0.5,
        ];
        for (a, e) in out.iter().zip(expected) {
            assert!((*a as f64 - e).abs() < 1e-5, "{a} vs {e}");
        }
        let plain = clamped_swiglu(&gate, &up, 0.0)?.to_vec1::<f32>()?;
        assert!((plain[2] as f64 - silu(15.0) * 2.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn linear_f32_keeps_leading_dimensions() -> Result<()> {
        let x = Tensor::from_vec(
            (0..12).map(|v| v as f32).collect::<Vec<_>>(),
            (2, 2, 3),
            &Device::Cpu,
        )?;
        let w = Tensor::from_vec(vec![1f32, 0.0, 0.0, 0.0, 1.0, 1.0], (2, 3), &Device::Cpu)?;
        let out = linear_f32(&x, &w)?;
        assert_eq!(out.dims(), &[2, 2, 2]);
        assert_eq!(
            out.flatten_all()?.to_vec1::<f32>()?[..4],
            [0.0, 3.0, 3.0, 9.0]
        );
        Ok(())
    }
}
