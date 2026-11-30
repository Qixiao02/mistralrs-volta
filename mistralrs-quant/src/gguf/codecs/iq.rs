use candle_core::Result;
use half::f16;

use crate::gguf::archive::GgufDType;

pub const CODEBOOKS: &[u8] = include_bytes!("../../../third_party/gguf/iq-codebooks.bin");
const IQ2_XXS_OFFSET: usize = 0;
const IQ2_XS_OFFSET: usize = 2048;
const IQ2_S_OFFSET: usize = 6144;
const IQ3_XXS_OFFSET: usize = 14336;
const IQ3_S_OFFSET: usize = 15360;
const IQ1_OFFSET: usize = 17408;
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const IQ1_DELTA: f32 = 0.125;

pub const fn supported(dtype: GgufDType) -> bool {
    matches!(dtype.raw(), 12..=14 | 16..=23 | 29 | 42)
}

pub const fn requires_packed(dtype: GgufDType) -> bool {
    matches!(dtype.raw(), 16..=23 | 29 | 42)
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn parity_signs(index: u32) -> u32 {
    index | ((index.count_ones() & 1) << 7)
}

fn grid(offset: usize, index: usize, width: usize, position: usize) -> f32 {
    CODEBOOKS[offset + index * width + position] as f32
}

pub fn decode_block(dtype: GgufDType, bytes: &[u8], output: &mut [f16]) -> Result<()> {
    if !supported(dtype)
        || Some(bytes.len()) != dtype.type_size()
        || Some(output.len()) != dtype.block_size()
    {
        candle_core::bail!("invalid {} block or decoded buffer length", dtype.name());
    }
    for (position, value) in output.iter_mut().enumerate() {
        *value = f16::from_f32(value_at(dtype, bytes, position));
    }
    Ok(())
}

pub(crate) fn value_at(dtype: GgufDType, b: &[u8], p: usize) -> f32 {
    if matches!(dtype.raw(), 12..=14) {
        return super::k_quants::value_at(dtype.raw(), b, p);
    }
    let d = f16::from_bits(u16_at(b, 0)).to_f32();
    let octet = p / 8;
    let lane = p % 8;
    let group = p / 32;
    let (scale, value, signs) = match dtype.raw() {
        20 => {
            let index = (b[2 + p % 16] >> (4 * (p / 16))) & 15;
            return d * IQ4_VALUES[index as usize] as f32;
        }
        23 => {
            let local = ((b[4 + group / 2] >> (4 * (group % 2))) & 15) as u16
                | (((u16_at(b, 2) >> (2 * group)) & 3) << 4);
            let scale = d * (local as f32 - 32.0);
            let index = (b[8 + group * 16 + p % 16] >> (4 * ((p % 32) / 16))) & 15;
            return scale * IQ4_VALUES[index as usize] as f32;
        }
        42 => return d * (((b[2 + p / 4] >> (2 * (p % 4))) & 3) as f32 - 1.0),
        16 => {
            let meta = u32_at(b, 6 + group * 8);
            let index = b[2 + group * 8 + octet % 4] as usize;
            (
                (d * (0.5 + (meta >> 28) as f32)) * 0.25,
                grid(IQ2_XXS_OFFSET, index, 8, lane),
                parity_signs((meta >> (7 * (octet % 4))) & 127),
            )
        }
        17 => {
            let code = u16_at(b, 2 + octet * 2);
            let local = (b[66 + group] >> (4 * ((p % 32) / 16))) & 15;
            (
                (d * (0.5 + local as f32)) * 0.25,
                grid(IQ2_XS_OFFSET, (code & 511) as usize, 8, lane),
                parity_signs((code >> 9) as u32),
            )
        }
        22 => {
            let index = b[2 + octet] as usize
                | ((((b[66 + group] >> (2 * (octet % 4))) & 3) as usize) << 8);
            let local = (b[74 + group] >> (4 * ((p % 32) / 16))) & 15;
            (
                (d * (0.5 + local as f32)) * 0.25,
                grid(IQ2_S_OFFSET, index, 8, lane),
                b[34 + octet] as u32,
            )
        }
        18 => {
            let meta = u32_at(b, 66 + group * 4);
            let index = b[2 + p / 4] as usize;
            (
                (d * (0.5 + (meta >> 28) as f32)) * 0.5,
                grid(IQ3_XXS_OFFSET, index, 4, p % 4),
                parity_signs((meta >> (7 * (octet % 4))) & 127),
            )
        }
        21 => {
            let index =
                b[2 + p / 4] as usize | ((((b[66 + group] >> ((p / 4) % 8)) & 1) as usize) << 8);
            let local = (b[106 + group / 2] >> (4 * (group % 2))) & 15;
            (
                d * (1 + 2 * local) as f32,
                grid(IQ3_S_OFFSET, index, 4, p % 4),
                b[74 + octet] as u32,
            )
        }
        19 => {
            let high = u16_at(b, 34 + group * 2);
            let index = b[2 + octet] as usize | ((((high >> (3 * (octet % 4))) & 7) as usize) << 8);
            let scale = d * (2 * ((high >> 12) & 7) + 1) as f32;
            let delta = if high & 0x8000 != 0 {
                -IQ1_DELTA
            } else {
                IQ1_DELTA
            };
            return scale * (CODEBOOKS[IQ1_OFFSET + index * 8 + lane] as i8 as f32 + delta);
        }
        29 => {
            let words = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
            let bits = (words[0] >> 12)
                | ((words[1] >> 8) & 0x00f0)
                | ((words[2] >> 4) & 0x0f00)
                | (words[3] & 0xf000);
            let base = f16::from_bits(bits).to_f32();
            let local = (words[p / 64] >> (3 * ((p / 16) % 4))) & 7;
            let high = b[32 + octet / 2] >> (4 * (octet % 2));
            let index = b[octet] as usize | (((high & 7) as usize) << 8);
            let delta = if high & 8 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
            return base
                * (2 * local + 1) as f32
                * (CODEBOOKS[IQ1_OFFSET + index * 8 + lane] as i8 as f32 + delta);
        }
        _ => unreachable!(),
    };
    let unsigned = scale * value;
    if signs & (1 << lane) != 0 {
        -unsigned
    } else {
        unsigned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_iq_formats_match_pinned_independent_f16_operands() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gguf/iq");
        for raw in [12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42] {
            let dtype = GgufDType::new(raw);
            let bytes = std::fs::read(root.join(format!("{}.bin", dtype.name())))?;
            let expected = std::fs::read(root.join(format!("{}.f16.bin", dtype.name())))?;
            let mut output = vec![f16::ZERO; dtype.block_size().unwrap()];
            for (i, block) in bytes.chunks_exact(dtype.type_size().unwrap()).enumerate() {
                decode_block(dtype, block, &mut output)?;
                for (j, actual) in output.iter().enumerate() {
                    let index = (i * output.len() + j) * 2;
                    let bits = u16::from_le_bytes([expected[index], expected[index + 1]]);
                    assert_eq!(
                        actual.to_bits(),
                        bits,
                        "{} block {i} value {j}",
                        dtype.name()
                    );
                }
            }
            assert!(
                decode_block(dtype, &bytes[..dtype.type_size().unwrap() - 1], &mut output).is_err()
            );
        }
        Ok(())
    }
}
