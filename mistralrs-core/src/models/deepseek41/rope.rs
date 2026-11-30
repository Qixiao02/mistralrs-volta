//! Rotary embedding on the last `rope_head_dim` channels, adjacent pairs, optional YaRN.

use candle_core::{DType, Device, Result, Tensor, D};

use super::config::Deepseek41Config;

const YARN_RAMP_FLOOR: f32 = 1e-3;

#[derive(Debug, Clone, Copy)]
pub struct Yarn {
    pub original_seq_len: usize,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

#[derive(Debug, Clone)]
pub struct RopeSpec {
    dim: usize,
    freqs: Vec<f32>,
}

impl RopeSpec {
    pub fn new(dim: usize, base: f64, yarn: Option<Yarn>) -> Self {
        let half = dim / 2;
        let base = base as f32;
        let mut freqs: Vec<f32> = (0..half)
            .map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32))
            .collect();
        if let Some(yarn) = yarn {
            let corrected = |rotations: f64| {
                dim as f64
                    * (yarn.original_seq_len as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * (base as f64).ln())
            };
            let low = corrected(yarn.beta_fast).floor().max(0.0) as f32;
            let high = corrected(yarn.beta_slow).ceil().min((dim - 1) as f64) as f32;
            let span = (high - low).max(YARN_RAMP_FLOOR);
            let factor = yarn.factor as f32;
            for (i, freq) in freqs.iter_mut().enumerate() {
                let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *freq = *freq / factor * (1.0 - smooth) + *freq * smooth;
            }
        }
        Self { dim, freqs }
    }

    /// Layers that compress get the long-context base and YaRN; pure window layers keep the short base.
    pub fn for_layer(config: &Deepseek41Config, compress_ratio: usize) -> Self {
        if compress_ratio == 0 {
            Self::new(config.rope_head_dim, config.rope_theta, None)
        } else {
            Self::new(
                config.rope_head_dim,
                config.compress_rope_theta,
                Some(Yarn {
                    original_seq_len: config.original_seq_len,
                    factor: config.rope_factor,
                    beta_fast: config.beta_fast,
                    beta_slow: config.beta_slow,
                }),
            )
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn freqs(&self) -> &[f32] {
        &self.freqs
    }

    pub fn angles(&self, positions: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let mut cos = Vec::with_capacity(positions.len() * self.freqs.len());
        let mut sin = Vec::with_capacity(cos.capacity());
        for &position in positions {
            for &freq in &self.freqs {
                let angle = position as f32 * freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        (cos, sin)
    }

    pub fn frame(&self, positions: &[usize], device: &Device) -> Result<RopeFrame> {
        let (cos, sin) = self.angles(positions);
        let shape = (positions.len(), self.freqs.len());
        Ok(RopeFrame {
            cos: Tensor::from_vec(cos, shape, device)?,
            sin: Tensor::from_vec(sin, shape, device)?,
        })
    }
}

/// cos and sin for one row of positions, `[n, rope_head_dim / 2]` f32.
#[derive(Debug, Clone)]
pub struct RopeFrame {
    cos: Tensor,
    sin: Tensor,
}

impl RopeFrame {
    pub fn len(&self) -> usize {
        self.cos.dims()[0]
    }

    pub fn rows(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            cos: self.cos.narrow(0, start, len)?,
            sin: self.sin.narrow(0, start, len)?,
        })
    }

    /// Rotates the last `2 * half` channels of `x` (`[n, .., d]` f32), row `i` by position `i` of the frame;
    /// `inverse` undoes the rotation.
    pub fn rotate_tail(&self, x: &Tensor, inverse: bool) -> Result<Tensor> {
        let rank = x.rank();
        let width = x.dim(D::Minus1)?;
        let half = self.cos.dim(1)?;
        let tail = 2 * half;
        let mut dims = x.dims().to_vec();
        dims.pop();
        dims.extend([half, 2]);
        let pairs = x
            .narrow(D::Minus1, width - tail, tail)?
            .contiguous()?
            .reshape(dims)?;
        let mut bshape = vec![self.len()];
        bshape.extend(std::iter::repeat_n(1, rank - 2));
        bshape.extend([half, 1]);
        let cos = self.cos.reshape(bshape.clone())?;
        let sin = if inverse {
            self.sin.neg()?
        } else {
            self.sin.clone()
        };
        let sin = sin.reshape(bshape)?;
        let a = pairs.narrow(rank, 0, 1)?;
        let b = pairs.narrow(rank, 1, 1)?;
        let rotated_a = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?;
        let rotated_b = (a.broadcast_mul(&sin)? + b.broadcast_mul(&cos)?)?;
        let mut flat = x.dims().to_vec();
        *flat.last_mut().unwrap() = tail;
        let rotated = Tensor::cat(&[rotated_a, rotated_b], rank)?.reshape(flat)?;
        if width == tail {
            return Ok(rotated);
        }
        let head = x.narrow(D::Minus1, 0, width - tail)?;
        Tensor::cat(&[head, rotated], D::Minus1)
    }

    pub fn rotate_tail_to(&self, x: &Tensor, inverse: bool, dtype: DType) -> Result<Tensor> {
        self.rotate_tail(x, inverse)?.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_rotate(x: &[f64], cos: f64, sin: f64, inverse: bool) -> (f64, f64) {
        let sin = if inverse { -sin } else { sin };
        (x[0] * cos - x[1] * sin, x[0] * sin + x[1] * cos)
    }

    #[test]
    fn plain_frequencies_follow_the_geometric_series() {
        let spec = RopeSpec::new(64, 10_000.0, None);
        assert_eq!(spec.freqs().len(), 32);
        assert_eq!(spec.freqs()[0], 1.0);
        for i in 0..32 {
            let expected = 10_000f64.powf(-(2.0 * i as f64) / 64.0);
            assert!(
                (spec.freqs()[i] as f64 / expected - 1.0).abs() < 1e-5,
                "i = {i}"
            );
        }
    }

    #[test]
    fn yarn_keeps_fast_dimensions_and_divides_slow_ones_by_the_factor() {
        let yarn = Yarn {
            original_seq_len: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let plain = RopeSpec::new(64, 160_000.0, None);
        let scaled = RopeSpec::new(64, 160_000.0, Some(yarn));
        for i in 0..=15 {
            assert_eq!(scaled.freqs()[i], plain.freqs()[i], "i = {i}");
        }
        for i in 25..32 {
            let expected = plain.freqs()[i] / 16.0;
            assert!((scaled.freqs()[i] / expected - 1.0).abs() < 1e-6, "i = {i}");
        }
        for i in 16..25 {
            let ratio = scaled.freqs()[i] / plain.freqs()[i];
            assert!(ratio < 1.0 && ratio > 1.0 / 16.0, "i = {i}: {ratio}");
        }
    }

    #[test]
    fn layer_specs_pick_the_base_by_compression() {
        let config = super::super::config::tests::flash_config();
        let window = RopeSpec::for_layer(&config, 0);
        let long = RopeSpec::for_layer(&config, 2);
        assert_eq!(
            window.freqs()[31],
            RopeSpec::new(64, 10_000.0, None).freqs()[31]
        );
        assert!(long.freqs()[31] < window.freqs()[31] / 16.0);
    }

    #[test]
    fn rotation_matches_complex_multiplication_and_inverts() -> Result<()> {
        let spec = RopeSpec::new(8, 100.0, None);
        let positions = [0usize, 3, 250];
        let frame = spec.frame(&positions, &Device::Cpu)?;
        let width = 12;
        let values: Vec<f32> = (0..3 * 2 * width)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let x = Tensor::from_vec(values.clone(), (3, 2, width), &Device::Cpu)?;
        let rotated = frame.rotate_tail(&x, false)?;
        assert_eq!(rotated.dims(), &[3, 2, width]);
        let out = rotated.flatten_all()?.to_vec1::<f32>()?;
        let (cos, sin) = spec.angles(&positions);
        for t in 0..3 {
            for h in 0..2 {
                let row = (t * 2 + h) * width;
                assert_eq!(&out[row..row + 4], &values[row..row + 4]);
                for pair in 0..4 {
                    let at = row + 4 + 2 * pair;
                    let (re, im) = reference_rotate(
                        &[values[at] as f64, values[at + 1] as f64],
                        cos[t * 4 + pair] as f64,
                        sin[t * 4 + pair] as f64,
                        false,
                    );
                    assert!((out[at] as f64 - re).abs() < 1e-6);
                    assert!((out[at + 1] as f64 - im).abs() < 1e-6);
                }
            }
        }
        let back = frame
            .rotate_tail(&rotated, true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in back.iter().zip(&values) {
            assert!((a - b).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn two_dimensional_rows_rotate_the_whole_vector_when_it_is_all_tail() -> Result<()> {
        let spec = RopeSpec::new(4, 10.0, None);
        let frame = spec.frame(&[1, 2], &Device::Cpu)?;
        let x = Tensor::from_vec(
            vec![1f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            (2, 4),
            &Device::Cpu,
        )?;
        let out = frame.rotate_tail(&x, false)?;
        assert_eq!(out.dims(), &[2, 4]);
        let rows = frame.rows(1, 1)?;
        assert_eq!(rows.len(), 1);
        let single = rows.rotate_tail(&x.narrow(0, 1, 1)?, false)?;
        assert_eq!(
            single.flatten_all()?.to_vec1::<f32>()?,
            out.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}
