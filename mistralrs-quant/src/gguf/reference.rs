use candle_core::Result;
use half::f16;

use super::codecs::affine::Q8Matrix;

pub fn q8_matmul(input: &[f16], rows: usize, weight: Q8Matrix<'_>) -> Result<Vec<f32>> {
    if rows.checked_mul(weight.cols()) != Some(input.len()) {
        candle_core::bail!(
            "Q8 reference input does not match M={rows}, K={}",
            weight.cols()
        );
    }
    let output_elements = rows
        .checked_mul(weight.rows())
        .ok_or_else(|| candle_core::Error::msg("Q8 reference output size overflow"))?;
    let values = weight.decode_f16();
    let mut output = vec![0.0; output_elements];
    for (activation, row) in input
        .chunks_exact(weight.cols())
        .zip(output.chunks_exact_mut(weight.rows()))
    {
        for (destination, weights) in row.iter_mut().zip(values.chunks_exact(weight.cols())) {
            *destination = activation
                .iter()
                .zip(weights)
                .fold(0.0f32, |sum, (input, weight)| {
                    sum + input.to_f32() * weight.to_f32()
                });
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::archive::GgufEndian;

    #[test]
    fn reference_uses_signed_codes_and_fp32_accumulation() -> Result<()> {
        let mut bytes = Vec::new();
        for code in [127i8, -128i8] {
            bytes.extend_from_slice(&f16::ONE.to_bits().to_le_bytes());
            bytes.extend(std::iter::repeat_n(code as u8, 32));
        }
        let matrix = Q8Matrix::new(&bytes, 2, 32, GgufEndian::Little)?;
        let input = vec![f16::from_f32(64.0); 64];
        assert_eq!(
            q8_matmul(&input, 2, matrix)?,
            vec![260096.0, -262144.0, 260096.0, -262144.0]
        );
        assert!(q8_matmul(&input[..63], 2, matrix).is_err());
        assert!(q8_matmul(&[], usize::MAX, matrix).is_err());
        Ok(())
    }
}
