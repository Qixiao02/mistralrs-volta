//! Native MXFP4 (E2M1 + block-32 E8M0) SM70 packing and exact FP16 exponent-shift encoding.

use anyhow::{bail, ensure, Result};
use float8::F8E4M3;
use half::f16;

pub const MXFP4_BLOCK: usize = 32;
pub const NVFP4_GROUP: usize = 16;
pub const FP8_BLOCK32: usize = 32;
pub const SM70_TILE_ROWS: usize = 32;

const VALUES_PER_BYTE: usize = 2;
const NVFP4_GROUP_BYTES: usize = NVFP4_GROUP / VALUES_PER_BYTE;
const WARP_SIZE: usize = 32;
const E8M0_BIAS: i32 = 127;
const E8M0_NAN: u8 = 255;
// Max normal IEEE f16 exponent field (exp = +15) gives 6.0 * 2^-14 * 2^+15 = 12.0 < f16::MAX
// and keeps 25 octaves (delta <= 24) exact across all E2M1 magnitudes without overflow.
const FP16_MAX_NORMAL_EXP_BITS: i32 = 30;
const FP16_EXP_SHIFT: u16 = 10;
const E4M3_SIGN_EXP_DIFF_LIMIT: i32 = 24;
const E2M1_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// SM70 lane-major native MXFP4 tile payload matching the 32-row MMA B-fragment permutation.
#[derive(Clone, Debug, PartialEq)]
pub struct Mxfp4PackedTile {
    pub weight: Vec<u8>,
    pub scales: Vec<u8>,
    pub row_scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Mxfp4PackedTile {
    pub fn total_bytes(&self) -> usize {
        self.weight.len() + self.scales.len() + self.row_scales.len() * std::mem::size_of::<f32>()
    }
}

#[inline]
pub const fn lane_col(lane: usize) -> usize {
    ((lane >> 2) & 3) * 8 + (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 }
}

#[inline]
pub const fn nibble_k(pos: usize) -> usize {
    ((pos & 3) << 1) | (pos >> 2)
}

#[inline]
fn decode_e2m1(code: u8) -> f32 {
    let mag = E2M1_TABLE[usize::from(code & 7)];
    if (code & 8) != 0 {
        -mag
    } else {
        mag
    }
}

/// Converts a row of OCP E8M0 scales (one byte per 32 weights) into shifted SM70 f16 exponent bytes
/// and a single `f32` row multiplier `2^(row_exp_max - 128)`.
pub fn encode_mxfp4_row_scales(raw_e8m0: &[u8]) -> Result<(Vec<u8>, f32)> {
    ensure!(!raw_e8m0.is_empty(), "MXFP4 scale row cannot be empty");
    let mut max_exp = 0u8;
    for &e in raw_e8m0 {
        ensure!(e != E8M0_NAN, "MXFP4 E8M0 scale contains NaN (255)");
        max_exp = max_exp.max(e);
    }
    let row_scale = 2.0_f32.powi(i32::from(max_exp) - (E8M0_BIAS + 1));
    let mut shifted = Vec::with_capacity(raw_e8m0.len());
    for &e in raw_e8m0 {
        let delta = i32::from(max_exp) - i32::from(e);
        let sc = (FP16_MAX_NORMAL_EXP_BITS - delta).max(0) as u8;
        shifted.push(sc);
    }
    Ok((shifted, row_scale))
}

/// Packs row-major MXFP4 codes `[rows, cols / 2]` and E8M0 scales `[rows, cols / 32]` into SM70
/// lane-major layout where consecutive 16-weight groups share one 32-weight scale byte.
pub fn pack_mxfp4_matrix_sm70(
    raw_codes: &[u8],
    raw_e8m0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Mxfp4PackedTile> {
    ensure!(
        rows > 0 && cols > 0 && rows.is_multiple_of(SM70_TILE_ROWS) && cols.is_multiple_of(MXFP4_BLOCK),
        "SM70 MXFP4 requires non-zero rows % {SM70_TILE_ROWS} == 0 and cols % {MXFP4_BLOCK} == 0, got {rows}x{cols}"
    );
    let src_row_code_bytes = cols / VALUES_PER_BYTE;
    let groups16 = cols / NVFP4_GROUP;
    let groups32 = cols / MXFP4_BLOCK;
    ensure!(
        raw_codes.len() == rows * src_row_code_bytes,
        "expected {} packed weight bytes for {rows}x{cols}, got {}",
        rows * src_row_code_bytes,
        raw_codes.len()
    );
    ensure!(
        raw_e8m0.len() == rows * groups32,
        "expected {} scale bytes for {rows}x{cols}, got {}",
        rows * groups32,
        raw_e8m0.len()
    );

    let mut row_scales = Vec::with_capacity(rows);
    let mut row_shifted = Vec::with_capacity(raw_e8m0.len());
    for row in raw_e8m0.chunks_exact(groups32) {
        let (shifted, row_scale) = encode_mxfp4_row_scales(row)?;
        row_scales.push(row_scale);
        row_shifted.extend_from_slice(&shifted);
    }

    let row_tiles = rows / SM70_TILE_ROWS;
    let mut weight = vec![0u8; rows * src_row_code_bytes];
    for tile in 0..row_tiles {
        for g in 0..groups16 {
            for lane in 0..WARP_SIZE {
                let row = tile * SM70_TILE_ROWS + lane_col(lane);
                let src_row = &raw_codes[row * src_row_code_bytes..(row + 1) * src_row_code_bytes];
                let dst_base = ((tile * groups16 + g) * WARP_SIZE + lane) * NVFP4_GROUP_BYTES;
                let s = &src_row[g * NVFP4_GROUP_BYTES..][..NVFP4_GROUP_BYTES];
                let d = &mut weight[dst_base..][..NVFP4_GROUP_BYTES];
                d[0] = (s[0] & 0x0f) | ((s[1] & 0x0f) << 4);
                d[1] = (s[2] & 0x0f) | ((s[3] & 0x0f) << 4);
                d[2] = (s[0] >> 4) | (s[1] & 0xf0);
                d[3] = (s[2] >> 4) | (s[3] & 0xf0);
                d[4] = (s[4] & 0x0f) | ((s[5] & 0x0f) << 4);
                d[5] = (s[6] & 0x0f) | ((s[7] & 0x0f) << 4);
                d[6] = (s[4] >> 4) | (s[5] & 0xf0);
                d[7] = (s[6] >> 4) | (s[7] & 0xf0);
            }
        }
    }

    let mut scales = vec![0u8; rows * groups32];
    for tile in 0..row_tiles {
        for g in 0..groups32 {
            for lane in 0..WARP_SIZE {
                let row = tile * SM70_TILE_ROWS + lane_col(lane);
                let dst = (tile * groups32 + g) * WARP_SIZE + lane;
                scales[dst] = row_shifted[row * groups32 + g];
            }
        }
    }

    Ok(Mxfp4PackedTile {
        weight,
        scales,
        row_scales,
        rows,
        cols,
    })
}

/// Losslessly folds NVFP4 block-16 `F8_E4M3` scales `[rows, cols / 16]` back to raw block-32 E8M0
/// when each 32-element pair shares one power-of-two scale representable in E8M0.
pub fn try_fold_nvfp4_to_mxfp4(
    nvfp4_scales: &[u8],
    global_scale: f32,
    rows: usize,
    cols: usize,
) -> Option<Vec<u8>> {
    if !global_scale.is_finite()
        || global_scale <= 0.0
        || !cols.is_multiple_of(MXFP4_BLOCK)
        || nvfp4_scales.len() != rows * (cols / NVFP4_GROUP)
    {
        return None;
    }
    let mut e8m0 = Vec::with_capacity(rows * (cols / MXFP4_BLOCK));
    for pair in nvfp4_scales.chunks_exact(2) {
        if pair[0] != pair[1] {
            return None;
        }
        let s = F8E4M3::from_bits(pair[0]).to_f32() * global_scale;
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        let bits = s.to_bits();
        if (bits & 0x007f_ffff) != 0 {
            return None;
        }
        let exp = (bits >> 23) as i32;
        if !(0..=i32::from(E8M0_NAN - 1)).contains(&exp) {
            return None;
        }
        e8m0.push(exp as u8);
    }
    Some(e8m0)
}

/// Unpacks upstream `DeepSeek-V4.1-Flash-1017` FP8 weights (`F8_E4M3` + `F8_E8M0` `[32, 32]`) to `f32`.
pub fn dequant_fp8_e8m0_block32_to_f32(
    fp8_e4m3: &[u8],
    e8m0_scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(rows > 0 && cols > 0, "empty FP8 tensor {rows}x{cols}");
    ensure!(
        fp8_e4m3.len() == rows * cols,
        "expected {} FP8 elements, got {}",
        rows * cols,
        fp8_e4m3.len()
    );
    let scale_rows = rows.div_ceil(FP8_BLOCK32);
    let scale_cols = cols.div_ceil(FP8_BLOCK32);
    ensure!(
        e8m0_scales.len() == scale_rows * scale_cols,
        "expected {} [32,32] E8M0 scale bytes, got {}",
        scale_rows * scale_cols,
        e8m0_scales.len()
    );
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let sr = r / FP8_BLOCK32;
        for c in 0..cols {
            let sc = c / FP8_BLOCK32;
            let raw_scale = e8m0_scales[sr * scale_cols + sc];
            if raw_scale == E8M0_NAN {
                bail!("FP8 block32 E8M0 scale contains NaN (255)");
            }
            let scale = f32::from_bits(u32::from(raw_scale) << 23);
            let w = F8E4M3::from_bits(fp8_e4m3[r * cols + c]).to_f32();
            out.push(w * scale);
        }
    }
    Ok(out)
}

pub fn dequant_mxfp4_raw_reference(
    raw_codes: &[u8],
    raw_e8m0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(
        cols.is_multiple_of(MXFP4_BLOCK),
        "cols {cols} must be a multiple of {MXFP4_BLOCK}"
    );
    let code_cols = cols / VALUES_PER_BYTE;
    let groups32 = cols / MXFP4_BLOCK;
    ensure!(raw_codes.len() == rows * code_cols);
    ensure!(raw_e8m0.len() == rows * groups32);

    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row_codes = &raw_codes[r * code_cols..(r + 1) * code_cols];
        let row_scales = &raw_e8m0[r * groups32..(r + 1) * groups32];
        for g in 0..groups32 {
            let e = row_scales[g];
            ensure!(e != E8M0_NAN, "MXFP4 E8M0 scale contains NaN");
            let s = 2.0_f32.powi(i32::from(e) - E8M0_BIAS);
            for local in 0..MXFP4_BLOCK {
                let idx = g * MXFP4_BLOCK + local;
                let nibble = (row_codes[idx / 2] >> ((idx % 2) * 4)) & 0xf;
                out.push(decode_e2m1(nibble) * s);
            }
        }
    }
    Ok(out)
}

/// Bit-exact host simulation of the SM70 CUDA decode (`__ushort_as_half(sc << 10)` + `decode8`
/// in f16, followed by f32 `row_scale` multiply).
pub fn dequant_mxfp4_sm70_reference(tile: &Mxfp4PackedTile) -> Vec<f32> {
    let groups16 = tile.cols / NVFP4_GROUP;
    let groups32 = tile.cols / MXFP4_BLOCK;
    let row_tiles = tile.rows / SM70_TILE_ROWS;
    let mut out = vec![0.0_f32; tile.rows * tile.cols];

    for rtile in 0..row_tiles {
        for g16 in 0..groups16 {
            let g32 = g16 / 2;
            for lane in 0..WARP_SIZE {
                let row = rtile * SM70_TILE_ROWS + lane_col(lane);
                let sc = tile.scales[(rtile * groups32 + g32) * WARP_SIZE + lane];
                let scale_h = f16::from_bits(u16::from(sc) << FP16_EXP_SHIFT);
                let row_scale = tile.row_scales[row];
                let w_base = ((rtile * groups16 + g16) * WARP_SIZE + lane) * NVFP4_GROUP_BYTES;
                for byte in 0..NVFP4_GROUP_BYTES {
                    let packed = tile.weight[w_base + byte];
                    for h in 0..2 {
                        let code = (packed >> (h * 4)) & 0xf;
                        let pos = (byte % 4) * 2 + h;
                        let kk = g16 * NVFP4_GROUP + (byte / 4) * 8 + nibble_k(pos);
                        let raw_bits =
                            (((u16::from(code) & 8) << 12) | ((u16::from(code) & 7) << 9)) as u16;
                        let prod =
                            f16::from_f32(f16::from_bits(raw_bits).to_f32() * scale_h.to_f32());
                        let _ = E4M3_SIGN_EXP_DIFF_LIMIT;
                        out[row * tile.cols + kk] = prod.to_f32() * row_scale;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm70_mxfp4_matches_raw_exactly_across_25_octaves() {
        let rows = 64usize;
        let cols = 128usize;
        let groups32 = cols / MXFP4_BLOCK;
        let mut raw_codes = vec![0u8; rows * cols / 2];
        let mut raw_e8m0 = vec![0u8; rows * groups32];

        for r in 0..rows {
            // Test spans from 0 up to 24 octaves (E4M3 only supports 17) as well as all-zero row.
            let max_e: u8 = if r == 7 { 0 } else { 145 };
            for g in 0..groups32 {
                let delta = if r == 7 { 0 } else { ((r + g * 5) % 25) as u8 };
                raw_e8m0[r * groups32 + g] = max_e.saturating_sub(delta);
            }
            for i in 0..(cols / 2) {
                let lo = ((r * 3 + i) % 16) as u8;
                let hi = ((r * 7 + i * 5) % 16) as u8;
                raw_codes[r * (cols / 2) + i] = lo | (hi << 4);
            }
        }

        let packed = pack_mxfp4_matrix_sm70(&raw_codes, &raw_e8m0, rows, cols).unwrap();
        assert_eq!(packed.weight.len(), rows * cols / 2);
        assert_eq!(packed.scales.len(), rows * groups32);
        assert_eq!(packed.row_scales.len(), rows);

        let expected = dequant_mxfp4_raw_reference(&raw_codes, &raw_e8m0, rows, cols).unwrap();
        let actual = dequant_mxfp4_sm70_reference(&packed);
        for (idx, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "mismatch at idx={idx}: got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn delta_30_or_more_underflows_to_zero_without_nan_and_nan_scale_is_rejected() {
        let rows = 32usize;
        let cols = 64usize;
        let raw_codes = vec![0x77u8; rows * cols / 2];
        let mut raw_e8m0 = vec![140u8; rows * 2];
        raw_e8m0[1] = 110; // delta == 30 -> sc == 0 -> exact +0.0 without NaN

        let packed = pack_mxfp4_matrix_sm70(&raw_codes, &raw_e8m0, rows, cols).unwrap();
        let actual = dequant_mxfp4_sm70_reference(&packed);
        assert!(actual.iter().all(|v| v.is_finite()));
        assert!(actual[32..64].iter().all(|&v| v == 0.0));

        raw_e8m0[1] = 255;
        assert!(pack_mxfp4_matrix_sm70(&raw_codes, &raw_e8m0, rows, cols).is_err());
    }

    #[test]
    fn folds_modelopt_nvfp4_power_of_two_scales_losslessly() {
        let rows = 32;
        let cols = 64;
        // 4 groups of 16 per row = 2 pairs of 32
        let s0 = F8E4M3::from_f32(1.0).to_bits();
        let s1 = F8E4M3::from_f32(0.25).to_bits();
        let mut nvfp4_scales = Vec::with_capacity(rows * 4);
        for _ in 0..rows {
            nvfp4_scales.extend_from_slice(&[s0, s0, s1, s1]);
        }
        let folded = try_fold_nvfp4_to_mxfp4(&nvfp4_scales, 2.0, rows, cols).unwrap();
        assert_eq!(folded.len(), rows * 2);
        assert_eq!(folded[0], 128); // 1.0 * 2.0 = 2^1 -> e8m0 = 128
        assert_eq!(folded[1], 126); // 0.25 * 2.0 = 2^-1 -> e8m0 = 126

        // Mismatched pair cannot fold cleanly
        let mut broken = nvfp4_scales;
        broken[1] = s1;
        assert!(try_fold_nvfp4_to_mxfp4(&broken, 2.0, rows, cols).is_none());
    }

    #[test]
    fn fp8_e8m0_block32_dequant_respects_2d_tiles() {
        let rows = 64;
        let cols = 64;
        let mut fp8 = vec![F8E4M3::from_f32(1.5).to_bits(); rows * cols];
        fp8[33 * cols + 35] = F8E4M3::from_f32(-2.0).to_bits();
        let e8m0 = vec![127, 128, 129, 130]; // 1.0, 2.0, 4.0, 8.0
        let out = dequant_fp8_e8m0_block32_to_f32(&fp8, &e8m0, rows, cols).unwrap();
        assert_eq!(out[0], 1.5);
        assert_eq!(out[31 * cols + 32], 3.0);
        assert_eq!(out[32 * cols], 6.0);
        assert_eq!(out[33 * cols + 35], -16.0);
    }
}
