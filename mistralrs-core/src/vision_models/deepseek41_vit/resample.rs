//! Pillow's default `Image.resize` for 8-bit RGB (antialiased bicubic, fixed-point, two passes), byte for byte.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use rayon::prelude::*;

use super::image_processor::RgbView;

const CHANNELS: usize = 3;
const PRECISION_BITS: u32 = 22;
const ROUNDING: i32 = 1 << (PRECISION_BITS - 1);
const SUPPORT: f64 = 2.0;
const CUBIC_A: f64 = -0.5;

fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((CUBIC_A + 2.0) * x - (CUBIC_A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * CUBIC_A
    } else {
        0.0
    }
}

struct Coefficients {
    taps: usize,
    // first source index and used tap count per output index
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn coefficients(in_size: usize, out_size: usize) -> Coefficients {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = SUPPORT * filter_scale;
    let taps = support.ceil() as usize * 2 + 1;
    let inv_filter_scale = 1.0 / filter_scale;
    let fixed_one = (1u32 << PRECISION_BITS) as f64;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0i32; out_size * taps];
    let mut raw = vec![0f64; taps];
    for out_index in 0..out_size {
        let center = (out_index as f64 + 0.5) * scale;
        let first = ((center - support + 0.5) as i64).max(0) as usize;
        let end = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
        let used = end.saturating_sub(first);
        let mut total = 0.0;
        for (tap, slot) in raw.iter_mut().enumerate().take(used) {
            let w = bicubic(((tap + first) as f64 - center + 0.5) * inv_filter_scale);
            *slot = w;
            total += w;
        }
        for (tap, slot) in raw.iter().enumerate().take(used) {
            let w = if total != 0.0 { slot / total } else { *slot };
            let fixed = if w < 0.0 {
                -0.5 + w * fixed_one
            } else {
                0.5 + w * fixed_one
            };
            weights[out_index * taps + tap] = fixed as i32;
        }
        bounds.push((first, used));
    }
    Coefficients {
        taps,
        bounds,
        weights,
    }
}

fn clip8(accumulator: i32) -> u8 {
    (accumulator >> PRECISION_BITS).clamp(0, u8::MAX as i32) as u8
}

fn horizontal(
    src: &[u8],
    src_w: usize,
    rows: std::ops::Range<usize>,
    out_w: usize,
    coeffs: &Coefficients,
) -> Vec<u8> {
    let mut out = vec![0u8; rows.len() * out_w * CHANNELS];
    out.par_chunks_mut(out_w * CHANNELS)
        .zip(rows.into_par_iter())
        .for_each(|(out_row, y)| {
            let src_row = &src[y * src_w * CHANNELS..(y + 1) * src_w * CHANNELS];
            for (x, pixel) in out_row.chunks_exact_mut(CHANNELS).enumerate() {
                let (first, used) = coeffs.bounds[x];
                let taps = &coeffs.weights[x * coeffs.taps..x * coeffs.taps + used];
                for (channel, value) in pixel.iter_mut().enumerate() {
                    let mut acc = ROUNDING;
                    for (tap, weight) in taps.iter().enumerate() {
                        acc += src_row[(first + tap) * CHANNELS + channel] as i32 * weight;
                    }
                    *value = clip8(acc);
                }
            }
        });
    out
}

fn vertical(
    src: &[u8],
    width: usize,
    first_row: usize,
    out_h: usize,
    coeffs: &Coefficients,
) -> Vec<u8> {
    let row_len = width * CHANNELS;
    let mut out = vec![0u8; out_h * row_len];
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, out_row)| {
            let (first, used) = coeffs.bounds[y];
            let taps = &coeffs.weights[y * coeffs.taps..y * coeffs.taps + used];
            for (i, value) in out_row.iter_mut().enumerate() {
                let mut acc = ROUNDING;
                for (tap, weight) in taps.iter().enumerate() {
                    acc += src[(first + tap - first_row) * row_len + i] as i32 * weight;
                }
                *value = clip8(acc);
            }
        });
    out
}

/// Row-major interleaved RGB at `out_w` x `out_h`.
pub(crate) fn resize_bicubic(src: &RgbView<'_>, out_w: usize, out_h: usize) -> Vec<u8> {
    if src.width == out_w && src.height == out_h {
        return src.data.to_vec();
    }
    let vertical_coeffs = coefficients(src.height, out_h);
    let (first_row, last_row) = {
        let first = vertical_coeffs.bounds[0].0;
        let (last_first, last_used) = vertical_coeffs.bounds[out_h - 1];
        (first, last_first + last_used)
    };
    let mut width = src.width;
    let mut temp: Option<Vec<u8>> = None;
    if src.width != out_w {
        let horizontal_coeffs = coefficients(src.width, out_w);
        temp = Some(horizontal(
            src.data,
            src.width,
            first_row..last_row,
            out_w,
            &horizontal_coeffs,
        ));
        width = out_w;
    }
    match (temp, src.height != out_h) {
        (Some(rows), true) => vertical(&rows, width, first_row, out_h, &vertical_coeffs),
        (None, true) => vertical(src.data, width, 0, out_h, &vertical_coeffs),
        (Some(rows), false) => rows,
        (None, false) => src.data.to_vec(),
    }
}
