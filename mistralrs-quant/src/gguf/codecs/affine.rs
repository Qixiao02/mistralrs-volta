// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Q8 plane layout adapted from 1Cat-vLLM; see THIRD_PARTY_NOTICES.md.

use candle_core::Result;
use half::f16;

use crate::gguf::archive::{GgufDType, GgufEndian};

const Q8_0: GgufDType = GgufDType::new(8);
const SCALE_BYTES: usize = 2;
const TILE_ROWS: usize = 32;
const TILE_COLS: usize = 128;
const WORD_BYTES: usize = 4;
const WORDS_PER_LANE: usize = 4;
const HALVES_PER_BLOCK: usize = 2;
const SCALE_SHIFT: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Q8Matrix<'a> {
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
    endian: GgufEndian,
}

impl<'a> Q8Matrix<'a> {
    pub fn new(bytes: &'a [u8], rows: usize, cols: usize, endian: GgufEndian) -> Result<Self> {
        let block_size = Q8_0.block_size().unwrap();
        let type_size = Q8_0.type_size().unwrap();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(block_size) {
            candle_core::bail!("Q8_0 requires nonzero rows and columns divisible by {block_size}");
        }
        let expected = rows
            .checked_mul(cols / block_size)
            .and_then(|blocks| blocks.checked_mul(type_size));
        if expected != Some(bytes.len()) {
            candle_core::bail!(
                "Q8_0 byte length mismatch: expected {expected:?}, got {}",
                bytes.len()
            );
        }
        Ok(Self {
            bytes,
            rows,
            cols,
            endian,
        })
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn cols(self) -> usize {
        self.cols
    }

    pub fn decode_f16(self) -> Vec<f16> {
        let mut values = Vec::with_capacity(self.rows * self.cols);
        for block in self.bytes.as_chunks::<{ Q8_0.type_size().unwrap() }>().0 {
            let scale = f16::from_bits(self.scale_bits(block)).to_f32();
            values.extend(
                block[SCALE_BYTES..]
                    .iter()
                    .map(|&code| f16::from_f32(scale * (code as i8 as f32))),
            );
        }
        values
    }

    fn scale_bits(self, block: &[u8]) -> u16 {
        let bytes = [block[0], block[1]];
        match self.endian {
            GgufEndian::Little => u16::from_le_bytes(bytes),
            GgufEndian::Big => u16::from_be_bytes(bytes),
        }
    }
}

#[derive(Debug)]
pub struct Q8Planes {
    rows: usize,
    cols: usize,
    padded_rows: usize,
    padded_cols: usize,
    codes: Vec<u32>,
    scales: Vec<u32>,
}

impl Q8Planes {
    pub fn storage_bytes(rows: usize, cols: usize) -> Result<usize> {
        let elements = rows
            .div_ceil(TILE_ROWS)
            .checked_mul(TILE_ROWS)
            .and_then(|rows| {
                cols.div_ceil(TILE_COLS)
                    .checked_mul(TILE_COLS)
                    .and_then(|cols| rows.checked_mul(cols))
            })
            .ok_or_else(|| candle_core::Error::msg("Q8_0 padded plane size overflow"))?;
        elements
            .checked_add(elements / Q8_0.block_size().unwrap() * WORD_BYTES)
            .ok_or_else(|| candle_core::Error::msg("Q8_0 padded plane byte count overflow"))
    }

    pub fn pack(matrix: Q8Matrix<'_>) -> Result<Self> {
        let padded_rows = matrix.rows.div_ceil(TILE_ROWS).checked_mul(TILE_ROWS);
        let padded_cols = matrix.cols.div_ceil(TILE_COLS).checked_mul(TILE_COLS);
        let elements =
            padded_rows.and_then(|rows| padded_cols.and_then(|cols| rows.checked_mul(cols)));
        let Some(elements) = elements else {
            candle_core::bail!("Q8_0 padded plane size overflow");
        };
        let mut planes = Self {
            rows: matrix.rows,
            cols: matrix.cols,
            padded_rows: padded_rows.unwrap(),
            padded_cols: padded_cols.unwrap(),
            codes: vec![0; elements / WORD_BYTES],
            scales: vec![0; elements / Q8_0.block_size().unwrap()],
        };
        let blocks_per_row = matrix.cols / Q8_0.block_size().unwrap();
        for tile in 0..planes.padded_rows / TILE_ROWS {
            for lane in 0..TILE_ROWS {
                let row = tile * TILE_ROWS + lane_row(lane);
                if row >= matrix.rows {
                    continue;
                }
                for block in 0..blocks_per_row {
                    let start = (row * blocks_per_row + block) * Q8_0.type_size().unwrap();
                    let source = &matrix.bytes[start..start + Q8_0.type_size().unwrap()];
                    let scale = u32::from(matrix.scale_bits(source));
                    let scale_index = planes.scale_index(tile, lane, block);
                    planes.scales[scale_index] = scale | (scale << SCALE_SHIFT);
                    for half in 0..HALVES_PER_BLOCK {
                        for word in 0..WORDS_PER_LANE {
                            let offset = SCALE_BYTES + (half * WORDS_PER_LANE + word) * WORD_BYTES;
                            let value = u32::from_le_bytes(
                                source[offset..offset + WORD_BYTES].try_into().unwrap(),
                            );
                            let index = planes.code_index(tile, lane, block, half, word);
                            planes.codes[index] = value;
                        }
                    }
                }
            }
        }
        Ok(planes)
    }

    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    pub fn scales(&self) -> &[u32] {
        &self.scales
    }

    pub fn padded_shape(&self) -> (usize, usize) {
        (self.padded_rows, self.padded_cols)
    }

    pub fn byte_len(&self) -> usize {
        (self.codes.len() + self.scales.len()) * WORD_BYTES
    }

    pub fn unpack(&self, endian: GgufEndian) -> Vec<u8> {
        let blocks_per_row = self.cols / Q8_0.block_size().unwrap();
        let mut bytes = vec![0; self.rows * blocks_per_row * Q8_0.type_size().unwrap()];
        for tile in 0..self.padded_rows / TILE_ROWS {
            for lane in 0..TILE_ROWS {
                let row = tile * TILE_ROWS + lane_row(lane);
                if row >= self.rows {
                    continue;
                }
                for block in 0..blocks_per_row {
                    let start = (row * blocks_per_row + block) * Q8_0.type_size().unwrap();
                    let scale = self.scales[self.scale_index(tile, lane, block)] as u16;
                    let scale_bytes = match endian {
                        GgufEndian::Little => scale.to_le_bytes(),
                        GgufEndian::Big => scale.to_be_bytes(),
                    };
                    bytes[start..start + SCALE_BYTES].copy_from_slice(&scale_bytes);
                    for half in 0..HALVES_PER_BLOCK {
                        for word in 0..WORDS_PER_LANE {
                            let index = self.code_index(tile, lane, block, half, word);
                            let offset =
                                start + SCALE_BYTES + (half * WORDS_PER_LANE + word) * WORD_BYTES;
                            bytes[offset..offset + WORD_BYTES]
                                .copy_from_slice(&self.codes[index].to_le_bytes());
                        }
                    }
                }
            }
        }
        bytes
    }

    fn code_index(
        &self,
        tile: usize,
        lane: usize,
        block: usize,
        half: usize,
        word: usize,
    ) -> usize {
        let steps = self.padded_cols / Q8_0.block_size().unwrap();
        ((((tile * steps + block) * HALVES_PER_BLOCK + half) * TILE_ROWS + lane) * WORDS_PER_LANE)
            + word
    }

    fn scale_index(&self, tile: usize, lane: usize, block: usize) -> usize {
        let group = block / WORDS_PER_LANE;
        let step = block % WORDS_PER_LANE;
        let groups = self.padded_cols / TILE_COLS;
        ((tile * groups + group) * TILE_ROWS + lane) * WORDS_PER_LANE + step
    }
}

fn lane_row(lane: usize) -> usize {
    ((lane >> 2) & 3) * 8 + (lane & 3) + if lane & 16 != 0 { 4 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::archive::qtensor_from_gguf_data;
    use candle_core::{quantized::GgmlDType, Device};
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    const SHAPES: [(usize, usize, usize); 8] = [
        (1, 32, 4608),
        (1, 256, 9216),
        (35, 96, 9216),
        (32, 128, 4608),
        (32, 160, 9216),
        (35, 160, 18432),
        (33, 256, 18432),
        (64, 640, 46080),
    ];
    const SCALES: [u16; 8] = [0, 0x8000, 0x1c00, 0xb000, 0x3c00, 1, 0x6000, 0xe000];

    fn fixture(rows: usize, cols: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for block in 0..rows * cols / Q8_0.block_size().unwrap() {
            bytes.extend_from_slice(&SCALES[block % SCALES.len()].to_le_bytes());
            for index in 0..Q8_0.block_size().unwrap() {
                bytes.push((block * 37 + index * 13) as u8);
            }
        }
        bytes
    }

    #[test]
    fn q8_planes_preserve_bits_and_match_candle() -> Result<()> {
        for (rows, cols, expected_bytes) in SHAPES {
            let bytes = fixture(rows, cols);
            let matrix = Q8Matrix::new(&bytes, rows, cols, GgufEndian::Little)?;
            let planes = Q8Planes::pack(matrix)?;
            assert_eq!(planes.byte_len(), expected_bytes);
            assert_eq!(Q8Planes::storage_bytes(rows, cols)?, expected_bytes);
            assert_eq!(planes.unpack(GgufEndian::Little), bytes);
            let expected =
                qtensor_from_gguf_data(GgmlDType::Q8_0, &bytes, vec![rows, cols], &Device::Cpu)?
                    .dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
            for (actual, expected) in matrix.decode_f16().iter().zip(expected) {
                assert_eq!(actual.to_bits(), f16::from_f32(expected).to_bits());
            }
            assert!(planes
                .scales()
                .iter()
                .all(|word| word & 0xffff == word >> SCALE_SHIFT));
        }
        Ok(())
    }

    #[test]
    fn q8_planes_match_pinned_independent_reference() -> Result<()> {
        #[derive(Deserialize)]
        struct Golden {
            rows: usize,
            cols: usize,
            raw_sha256: String,
            codes_sha256: String,
            scales_sha256: String,
            decoded_f16_sha256: String,
            plane_bytes: usize,
        }
        #[derive(Deserialize)]
        struct Fixtures {
            cases: Vec<Golden>,
        }
        let fixtures: Fixtures = serde_json::from_str(include_str!(
            "../../../tests/fixtures/gguf/q8-planes-v1.json"
        ))
        .unwrap();
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        assert_eq!(fixtures.cases.len(), SHAPES.len());
        for case in fixtures.cases {
            let bytes = fixture(case.rows, case.cols);
            let matrix = Q8Matrix::new(&bytes, case.rows, case.cols, GgufEndian::Little)?;
            let planes = Q8Planes::pack(matrix)?;
            let codes = planes
                .codes()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            let scales = planes
                .scales()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            let decoded = matrix
                .decode_f16()
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(hash(&bytes), case.raw_sha256);
            assert_eq!(hash(&codes), case.codes_sha256);
            assert_eq!(hash(&scales), case.scales_sha256);
            assert_eq!(hash(&decoded), case.decoded_f16_sha256);
            assert_eq!(planes.byte_len(), case.plane_bytes);
        }
        Ok(())
    }

    #[test]
    fn q8_existing_sharding_preserves_block_parameters() -> Result<()> {
        let (rows, cols) = (32, 160);
        let bytes = fixture(rows, cols);
        let full = Q8Matrix::new(&bytes, rows, cols, GgufEndian::Little)?.decode_f16();
        for (axis, start, len) in [(0, 8, 8), (1, 32, 32)] {
            let shard = crate::slice_blocked_data(&bytes, &[rows, cols], 32, 34, axis, start, len)?;
            let (shard_rows, shard_cols) = if axis == 0 { (len, cols) } else { (rows, len) };
            let matrix = Q8Matrix::new(&shard, shard_rows, shard_cols, GgufEndian::Little)?;
            assert_eq!(Q8Planes::pack(matrix)?.unpack(GgufEndian::Little), shard);
            let expected = if axis == 0 {
                full[start * cols..(start + len) * cols].to_vec()
            } else {
                full.chunks_exact(cols)
                    .flat_map(|row| row[start..start + len].iter().copied())
                    .collect()
            };
            let actual = matrix.decode_f16();
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        assert!(crate::slice_blocked_data(&bytes, &[rows, cols], 32, 34, 1, 0, 40).is_err());
        Ok(())
    }

    #[test]
    fn q8_lane_and_word_positions_are_not_row_major() -> Result<()> {
        let bytes = fixture(32, 128);
        let planes = Q8Planes::pack(Q8Matrix::new(&bytes, 32, 128, GgufEndian::Little)?)?;
        // Lane 4 reads row 8; step 1 and the second half each contain distinct source bytes.
        let source = (8 * 4 + 1) * 34 + 2 + 16;
        let index = ((2 + 1) * 32 + 4) * 4;
        assert_eq!(
            planes.codes()[index],
            u32::from_le_bytes(bytes[source..source + 4].try_into().unwrap())
        );
        assert_eq!(planes.scales()[4 * 4 + 1] as u16, SCALES[33 % SCALES.len()]);
        Ok(())
    }

    #[test]
    fn q8_big_endian_and_padding() -> Result<()> {
        let mut bytes = fixture(1, 32);
        bytes[..2].copy_from_slice(&0xb000u16.to_be_bytes());
        let matrix = Q8Matrix::new(&bytes, 1, 32, GgufEndian::Big)?;
        let planes = Q8Planes::pack(matrix)?;
        assert_eq!(planes.padded_shape(), (32, 128));
        assert_eq!(planes.unpack(GgufEndian::Big), bytes);
        assert_eq!(planes.scales().iter().filter(|&&word| word != 0).count(), 1);
        assert_eq!(matrix.decode_f16()[1], f16::from_f32(-0.125 * 13.0));
        Ok(())
    }

    #[test]
    fn q8_signed_reference_avoids_affine_coefficient_overflow() -> Result<()> {
        let mut bytes = vec![127; 34];
        bytes[..2].copy_from_slice(&f16::from_f32(512.0).to_bits().to_le_bytes());
        let decoded = Q8Matrix::new(&bytes, 1, 32, GgufEndian::Little)?.decode_f16();
        assert!(f16::from_f32(-128.0 * 512.0).is_infinite());
        assert!(decoded.iter().all(|value| value.to_f32() == 65024.0));
        Ok(())
    }

    #[test]
    fn q8_rejects_invalid_matrix_boundaries() {
        for (bytes, rows, cols) in [
            (34, 0, 32),
            (34, 1, 0),
            (34, 1, 33),
            (33, 1, 32),
            (35, 1, 32),
            (0, usize::MAX, 32),
        ] {
            assert!(Q8Matrix::new(&vec![0; bytes], rows, cols, GgufEndian::Little).is_err());
        }
    }
}
