//! Single-launch row-wise argmax along the last axis on SM70 for f16, bf16 and f32 logits.

use core::ffi::c_void;

use candle_core::{DType, Device, Result, Tensor, D};
use half::{bf16, f16};

use super::device_ptr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum ArgmaxDType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

impl ArgmaxDType {
    fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::BF16 => Some(Self::Bf16),
            DType::F32 => Some(Self::F32),
            _ => None,
        }
    }
}

mod ffi {
    use core::ffi::c_void;

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    extern "C" {
        pub(super) fn mistralrs_v100_argmax(
            logits: *const c_void,
            out: *mut u32,
            rows: i32,
            cols: i32,
            dtype: i32,
            stream: CUstream,
        ) -> i32;
    }
}

/// Native SM70 last-axis argmax returning `U32` indices of shape `logits.dims()[..rank - 1]`, or `None` off SM70.
pub fn try_argmax_last_dim(logits: &Tensor) -> Result<Option<Tensor>> {
    let Device::Cuda(dev) = logits.device() else {
        return Ok(None);
    };
    if !super::sm70(logits.device()) {
        return Ok(None);
    }
    let Some(dtype) = ArgmaxDType::of(logits.dtype()) else {
        return Ok(None);
    };
    let Some((&cols, out_dims)) = logits.dims().split_last() else {
        return Ok(None);
    };
    if cols == 0 || cols > i32::MAX as usize {
        return Ok(None);
    }
    let rows = logits.elem_count() / cols;
    if rows == 0 || rows > i32::MAX as usize {
        return Ok(None);
    }
    let logits = logits.contiguous()?;
    // Safety: the kernel writes one u32 per row, covering all elements of out_dims.
    let out = unsafe { Tensor::empty(out_dims, DType::U32, logits.device())? };
    let logits_ptr = match dtype {
        ArgmaxDType::F16 => device_ptr::<f16>(&logits)?,
        ArgmaxDType::Bf16 => device_ptr::<bf16>(&logits)?,
        ArgmaxDType::F32 => device_ptr::<f32>(&logits)?,
    };
    let out_ptr = device_ptr::<u32>(&out)?;
    let status = unsafe {
        ffi::mistralrs_v100_argmax(
            logits_ptr as *const c_void,
            out_ptr as *mut u32,
            rows as i32,
            cols as i32,
            dtype as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 argmax failed with CUDA status {status}");
    }
    Ok(Some(out))
}

/// Last-axis argmax returning `U32` indices of shape `logits.dims()[..rank - 1]`, using the single-launch SM70 kernel when eligible.
pub fn argmax_last_dim(logits: &Tensor) -> Result<Tensor> {
    if let Some(ids) = try_argmax_last_dim(logits)? {
        return Ok(ids);
    }
    match logits.dtype() {
        DType::F16 | DType::BF16 => logits.to_dtype(DType::F32)?.argmax(D::Minus1),
        _ => logits.argmax(D::Minus1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM_VOCAB: usize = 154_880;
    const ODD_VOCABS: [usize; 8] = [1, 7, 8, 31, 32, 33, 513, GLM_VOCAB + 3];
    const VERIFY_ROWS: [usize; 5] = [1, 4, 8, 17, 64];
    const VIEW_OFFSET: usize = 3;
    const F16_SIGN: u32 = 0x8000;
    const F16_MAG: u32 = 0x7fff;
    const F16_INF: u32 = 0x7c00;
    const F16_FULL: u32 = 0xffff;
    const LOW_ALL: u32 = 0xffff_ffff;

    fn order_bits_f16(raw: u16) -> u32 {
        let raw = u32::from(raw);
        let mag = raw & F16_MAG;
        if mag > F16_INF {
            0
        } else if mag == 0 {
            F16_SIGN
        } else if (raw & F16_SIGN) != 0 {
            (!raw) & F16_FULL
        } else {
            raw | F16_SIGN
        }
    }

    fn score_key_f16(raw: u16, index: u32) -> u64 {
        (u64::from(order_bits_f16(raw)) << 32) | u64::from(LOW_ALL - index)
    }

    fn reference_argmax_f32(row: &[f32]) -> u32 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut seen_non_nan = false;
        for (i, &v) in row.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            let v = if v == 0.0 { 0.0 } else { v };
            if !seen_non_nan || v > best_val {
                seen_non_nan = true;
                best_val = v;
                best_idx = i;
            }
        }
        best_idx as u32
    }

    #[test]
    fn bit_order_key_ranks_every_f16_pattern_and_breaks_ties_low() {
        let samples = [
            f16::NAN,
            f16::from_bits(0xfdff),
            f16::NEG_INFINITY,
            f16::MIN,
            f16::from_f32(-1.5),
            f16::from_bits(0x8001),
            f16::from_f32(-0.0),
            f16::from_f32(0.0),
            f16::from_bits(0x0001),
            f16::from_f32(1.5),
            f16::MAX,
            f16::INFINITY,
        ];
        for pair in samples.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let ka = order_bits_f16(a.to_bits());
            let kb = order_bits_f16(b.to_bits());
            if a.is_nan() && b.is_nan() || (a.to_f32() == 0.0 && b.to_f32() == 0.0) {
                assert_eq!(ka, kb);
            } else {
                assert!(ka < kb, "{a:?} ({ka:#x}) vs {b:?} ({kb:#x})");
            }
        }
        assert!(
            score_key_f16(f16::from_f32(-0.0).to_bits(), 2)
                > score_key_f16(f16::from_f32(0.0).to_bits(), 5)
        );
        assert!(score_key_f16(f16::NAN.to_bits(), 0) > score_key_f16(f16::NAN.to_bits(), 1));
        assert!(score_key_f16(f16::NAN.to_bits(), GLM_VOCAB as u32) > 0);
    }

    #[test]
    fn cpu_fallback_preserves_shapes_across_ranks() -> Result<()> {
        let dev = Device::Cpu;
        let v1 = Tensor::from_vec(vec![1.0f32, 5.0, 5.0, 2.0], 4, &dev)?.to_dtype(DType::F16)?;
        assert_eq!(argmax_last_dim(&v1)?.dims(), &[] as &[usize]);
        assert_eq!(argmax_last_dim(&v1)?.to_scalar::<u32>()?, 1);

        let v3 = Tensor::from_vec(
            vec![
                0.0f32, 3.0, 1.0, 9.0, 2.0, 4.0, -1.0, -2.0, -1.0, 7.0, 8.0, 6.0,
            ],
            (2, 2, 3),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let ids = argmax_last_dim(&v3)?;
        assert_eq!(ids.dims(), &[2, 2]);
        assert_eq!(ids.flatten_all()?.to_vec1::<u32>()?, vec![1, 0, 0, 1]);
        Ok(())
    }

    #[test]
    fn sm70_argmax_matches_reference_across_dtypes_shapes_and_edges() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for &rows in &VERIFY_ROWS {
                let logits = Tensor::randn(0f32, 4.0, (rows, GLM_VOCAB), &dev)?.to_dtype(dtype)?;
                let got = try_argmax_last_dim(&logits)?
                    .expect("SM70 argmax")
                    .to_vec1::<u32>()?;
                let host = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let want: Vec<u32> = host.iter().map(|r| reference_argmax_f32(r)).collect();
                assert_eq!(got, want, "dtype={dtype:?} rows={rows} vocab={GLM_VOCAB}");
            }
            for &vocab in &ODD_VOCABS {
                let wide =
                    Tensor::randn(0f32, 3.0, (5, vocab + VIEW_OFFSET), &dev)?.to_dtype(dtype)?;
                let sliced = wide.narrow(1, VIEW_OFFSET, vocab)?;
                let got = try_argmax_last_dim(&sliced)?
                    .expect("SM70 argmax on unaligned view")
                    .to_vec1::<u32>()?;
                let host = sliced.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let want: Vec<u32> = host.iter().map(|r| reference_argmax_f32(r)).collect();
                assert_eq!(got, want, "dtype={dtype:?} vocab={vocab}");
            }
        }

        // Ties, signed zeros, infinities and NaNs in f16.
        let special = vec![
            vec![
                f16::NAN,
                f16::from_f32(-3.0),
                f16::from_f32(2.0),
                f16::from_f32(2.0),
            ],
            vec![
                f16::from_f32(-0.0),
                f16::from_f32(0.0),
                f16::from_f32(-1.0),
                f16::NAN,
            ],
            vec![
                f16::NEG_INFINITY,
                f16::NEG_INFINITY,
                f16::NEG_INFINITY,
                f16::NAN,
            ],
            vec![f16::NAN, f16::NAN, f16::NAN, f16::NAN],
            vec![f16::from_f32(10.0), f16::INFINITY, f16::INFINITY, f16::NAN],
        ];
        let flat: Vec<f16> = special.iter().flatten().copied().collect();
        let t = Tensor::from_vec(flat, (special.len(), 4), &dev)?;
        let got = try_argmax_last_dim(&t)?
            .expect("SM70 special f16")
            .to_vec1::<u32>()?;
        assert_eq!(got, vec![2, 0, 0, 0, 1]);
        Ok(())
    }
}
