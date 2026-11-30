use candle_core::{DType, Device, Result, Tensor};
use half::{bf16, f16};
use sha2::{Digest, Sha256};

pub(super) fn hash_tensor_rows(tensor: &Tensor) -> Result<Vec<String>> {
    let rows = tensor.dim(0)?;
    let width = tensor.elem_count() / rows;
    let cpu = tensor
        .contiguous()?
        .to_device(&Device::Cpu)?
        .flatten_all()?;
    Ok(match cpu.dtype() {
        DType::F16 => hash_rows(&cpu.to_vec1::<f16>()?, width, |x| x.to_bits().to_le_bytes()),
        DType::BF16 => hash_rows(&cpu.to_vec1::<bf16>()?, width, |x| {
            x.to_bits().to_le_bytes()
        }),
        DType::F32 => hash_rows(&cpu.to_vec1::<f32>()?, width, |x| x.to_bits().to_le_bytes()),
        DType::U32 => hash_rows(&cpu.to_vec1::<u32>()?, width, u32::to_le_bytes),
        DType::I32 => hash_rows(&cpu.to_vec1::<i32>()?, width, i32::to_le_bytes),
        dtype => candle_core::bail!("unsupported probe dtype {dtype:?}"),
    })
}

fn hash_rows<T: Copy, const N: usize>(
    values: &[T],
    width: usize,
    bytes: impl Fn(T) -> [u8; N],
) -> Vec<String> {
    let mut row_bytes = Vec::with_capacity(width * N);
    values
        .chunks_exact(width)
        .map(|row| {
            row_bytes.clear();
            for &value in row {
                row_bytes.extend_from_slice(&bytes(value));
            }
            format!("{:x}", Sha256::digest(&row_bytes))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_hash_matches_an_independent_tensor() -> Result<()> {
        let device = &Device::Cpu;
        let batch = Tensor::new(&[[0.0f32, 1.0], [-0.0, 2.0]], device)?;
        let selected = batch.narrow(0, 1, 1)?;
        let single = Tensor::new(&[[-0.0f32, 2.0]], device)?;
        let batch_hashes = hash_tensor_rows(&batch)?;
        assert_eq!(hash_tensor_rows(&selected)?, hash_tensor_rows(&single)?);
        assert_eq!(hash_tensor_rows(&single)?[0], batch_hashes[1]);
        assert_ne!(batch_hashes[0], batch_hashes[1]);
        Ok(())
    }
}
