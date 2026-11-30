use std::fmt::{self, Display};
use std::str::FromStr;

use anyhow::{bail, ensure, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;

use super::{config::Deepseek41Config, layer::Stream};
use crate::pipeline_parallel::{HandoffField, HandoffSpec};

pub const PP_CODEC_ENV: &str = "DSV41_PP_CODEC";
pub const STREAMS: usize = 4;
pub const HIDDEN: usize = 5120;
pub const PRE_MIX_ELEMS: usize = 4;
pub const STREAM_ELEMS: usize = STREAMS * HIDDEN;
pub const PACKED_STREAM_WORDS: usize = STREAM_ELEMS / 2;
pub const SCALE_WORDS: usize = STREAMS;
pub const PRE_MIX_WORDS: usize = PRE_MIX_ELEMS;
pub const SCALED_ROW_WORDS: usize = PACKED_STREAM_WORDS + SCALE_WORDS + PRE_MIX_WORDS;
pub const SCALED_ROW_BYTES: usize = SCALED_ROW_WORDS * 4;
pub const F32_ROW_BYTES: usize = (STREAM_ELEMS + PRE_MIX_ELEMS) * 4;
pub const STREAMS_FIELD_NAME: &str = "streams";
pub const PRE_MIX_FIELD_NAME: &str = "pre_mix";
pub const SCALED_HANDOFF_FIELD: &str = "scaled_streams_mix";

const _: () =
    assert!(SCALED_ROW_WORDS == 10_248 && SCALED_ROW_BYTES == 40_992 && F32_ROW_BYTES == 81_936);

const EXP_OFFSET: i32 = 14;
const MIN_POW2_EXP: i32 = -126;
const MAX_POW2_EXP: i32 = 126;
const IEEE_F32_ABS_MASK: u32 = 0x7fff_ffff;
const IEEE_F32_EXP_BIAS: i32 = 127;
const IEEE_F32_MANTISSA_BITS: u32 = 23;
const IEEE_F32_EXP_MASK: u32 = 0xff;
const IEEE_F32_MANTISSA_MASK: u32 = 0x007f_ffff;
const SUBNORMAL_LZ_BASE: i32 = 9;
const LOW_U16_MASK: u32 = 0xffff;
const U16_SHIFT: u32 = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpCodec {
    #[default]
    Auto,
    ScaledF16,
    F32,
}

impl PpCodec {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScaledF16 => "scaled_f16",
            Self::F32 => "f32",
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var(PP_CODEC_ENV) {
            Ok(raw) => raw
                .parse::<Self>()
                .map_err(|e| anyhow::anyhow!("{PP_CODEC_ENV}={raw:?}: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(e) => Err(e.into()),
        }
    }

    pub const fn resolve(self, is_host_transport: bool) -> ResolvedPpCodec {
        match self {
            Self::Auto => {
                if is_host_transport {
                    ResolvedPpCodec::ScaledF16
                } else {
                    ResolvedPpCodec::F32
                }
            }
            Self::ScaledF16 => ResolvedPpCodec::ScaledF16,
            Self::F32 => ResolvedPpCodec::F32,
        }
    }
}

impl Display for PpCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for PpCodec {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scaled_f16" | "scaled-f16" | "f16" => Ok(Self::ScaledF16),
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(format!("codec {other:?} must be auto, scaled_f16, or f32")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedPpCodec {
    ScaledF16,
    F32,
}

impl ResolvedPpCodec {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ScaledF16 => "scaled_f16",
            Self::F32 => "f32",
        }
    }
}

impl Display for ResolvedPpCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

pub fn scaled_row_words_for(hc_mult: usize, hidden_size: usize) -> Result<usize> {
    ensure!(
        hc_mult > 0 && hidden_size > 0 && hidden_size.is_multiple_of(2),
        "scaled_f16 requires non-zero hc_mult ({hc_mult}) and even hidden_size ({hidden_size})"
    );
    Ok((hc_mult * hidden_size) / 2 + 2 * hc_mult)
}

pub fn handoff_spec_for_codec(
    config: &Deepseek41Config,
    codec: ResolvedPpCodec,
) -> Result<HandoffSpec> {
    match codec {
        ResolvedPpCodec::F32 => Ok(HandoffSpec::new(vec![
            HandoffField {
                name: STREAMS_FIELD_NAME,
                dtype: DType::F32,
                row_elems: config.hc_mult * config.hidden_size,
            },
            HandoffField {
                name: PRE_MIX_FIELD_NAME,
                dtype: DType::F32,
                row_elems: config.hc_mult,
            },
        ])?),
        ResolvedPpCodec::ScaledF16 => {
            let row_words = scaled_row_words_for(config.hc_mult, config.hidden_size)?;
            Ok(HandoffSpec::new(vec![HandoffField {
                name: SCALED_HANDOFF_FIELD,
                dtype: DType::U32,
                row_elems: row_words,
            }])?)
        }
    }
}

fn ilogb_positive_f32(val: f32) -> i32 {
    let bits = val.to_bits() & IEEE_F32_ABS_MASK;
    let biased = ((bits >> IEEE_F32_MANTISSA_BITS) & IEEE_F32_EXP_MASK) as i32;
    if biased > 0 {
        return biased - IEEE_F32_EXP_BIAS;
    }
    let mant = bits & IEEE_F32_MANTISSA_MASK;
    let lz = mant.leading_zeros() as i32 - SUBNORMAL_LZ_BASE;
    1 - IEEE_F32_EXP_BIAS - lz
}

// Power-of-two scale shifts max_abs into [16384, 32768) so F16 uses full 11-bit precision with lossless rescale.
pub fn compute_pow2_scale(max_abs: f32) -> (f32, f32) {
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        return (1.0, 1.0);
    }
    let exp = (ilogb_positive_f32(max_abs) - EXP_OFFSET).clamp(MIN_POW2_EXP, MAX_POW2_EXP);
    let scale = f32::from_bits(((exp + IEEE_F32_EXP_BIAS) as u32) << IEEE_F32_MANTISSA_BITS);
    let inv_scale = f32::from_bits(((-exp + IEEE_F32_EXP_BIAS) as u32) << IEEE_F32_MANTISSA_BITS);
    (scale, inv_scale)
}

pub fn pack_scaled_f16_cpu(
    streams_f32: &[f32],
    pre_mix_f32: &[f32],
    rows: usize,
    hc_mult: usize,
    hidden_size: usize,
) -> Result<Vec<u32>> {
    let row_words = scaled_row_words_for(hc_mult, hidden_size)?;
    let stream_elems = hc_mult * hidden_size;
    ensure!(
        streams_f32.len() == rows * stream_elems,
        "streams length {} != {} * {stream_elems}",
        streams_f32.len(),
        rows
    );
    ensure!(
        pre_mix_f32.len() == rows * hc_mult,
        "pre_mix length {} != {} * {hc_mult}",
        pre_mix_f32.len(),
        rows
    );
    let words_per_stream = hidden_size / 2;
    let packed_stream_words = hc_mult * words_per_stream;
    let pre_mix_offset = packed_stream_words + hc_mult;
    let mut out = vec![0u32; rows * row_words];

    for r in 0..rows {
        let dst_row = &mut out[r * row_words..(r + 1) * row_words];
        let src_row = &streams_f32[r * stream_elems..(r + 1) * stream_elems];
        let mix_row = &pre_mix_f32[r * hc_mult..(r + 1) * hc_mult];
        for s in 0..hc_mult {
            let src_s = &src_row[s * hidden_size..(s + 1) * hidden_size];
            let max_abs = src_s.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let (scale, inv_scale) = compute_pow2_scale(max_abs);
            let dst_s = &mut dst_row[s * words_per_stream..(s + 1) * words_per_stream];
            for pair in 0..words_per_stream {
                let q0 = f16::from_f32(src_s[2 * pair] * inv_scale).to_bits() as u32;
                let q1 = f16::from_f32(src_s[2 * pair + 1] * inv_scale).to_bits() as u32;
                dst_s[pair] = q0 | (q1 << U16_SHIFT);
            }
            dst_row[packed_stream_words + s] = scale.to_bits();
        }
        for s in 0..hc_mult {
            dst_row[pre_mix_offset + s] = mix_row[s].to_bits();
        }
    }
    Ok(out)
}

pub fn unpack_scaled_f16_cpu(
    packed: &[u32],
    rows: usize,
    hc_mult: usize,
    hidden_size: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let row_words = scaled_row_words_for(hc_mult, hidden_size)?;
    ensure!(
        packed.len() >= rows * row_words,
        "packed length {} < {} * {row_words}",
        packed.len(),
        rows
    );
    let stream_elems = hc_mult * hidden_size;
    let words_per_stream = hidden_size / 2;
    let packed_stream_words = hc_mult * words_per_stream;
    let pre_mix_offset = packed_stream_words + hc_mult;
    let mut streams = vec![0.0f32; rows * stream_elems];
    let mut pre_mix = vec![0.0f32; rows * hc_mult];

    for r in 0..rows {
        let src_row = &packed[r * row_words..(r + 1) * row_words];
        let dst_row = &mut streams[r * stream_elems..(r + 1) * stream_elems];
        let dst_mix = &mut pre_mix[r * hc_mult..(r + 1) * hc_mult];
        for s in 0..hc_mult {
            let scale = f32::from_bits(src_row[packed_stream_words + s]);
            let src_s = &src_row[s * words_per_stream..(s + 1) * words_per_stream];
            let dst_s = &mut dst_row[s * hidden_size..(s + 1) * hidden_size];
            for pair in 0..words_per_stream {
                let word = src_s[pair];
                let q0 = f16::from_bits((word & LOW_U16_MASK) as u16).to_f32();
                let q1 = f16::from_bits((word >> U16_SHIFT) as u16).to_f32();
                dst_s[2 * pair] = q0 * scale;
                dst_s[2 * pair + 1] = q1 * scale;
            }
        }
        for s in 0..hc_mult {
            dst_mix[s] = f32::from_bits(src_row[pre_mix_offset + s]);
        }
    }
    Ok((streams, pre_mix))
}

pub fn pack_dsv41_scaled_f16(
    stream: &Stream,
    hc_mult: usize,
    hidden_size: usize,
) -> Result<Tensor> {
    let rows = stream.h.dim(0)?;
    let row_words = scaled_row_words_for(hc_mult, hidden_size)?;
    let device = stream.h.device();
    let stream_elems = hc_mult * hidden_size;

    if device.is_cuda() {
        let flat_h = stream
            .h
            .to_dtype(DType::F32)?
            .reshape((rows, stream_elems))?;
        let flat_mix = stream
            .pre_mix
            .to_dtype(DType::F32)?
            .reshape((rows, hc_mult))?;
        // Coalesce both tensors on GPU so PCIe DtoH synchronizes once per handoff.
        let combined = Tensor::cat(&[flat_h, flat_mix], 1)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let row_stride = stream_elems + hc_mult;
        let mut h_cpu = Vec::with_capacity(rows * stream_elems);
        let mut mix_cpu = Vec::with_capacity(rows * hc_mult);
        for row in combined.chunks_exact(row_stride) {
            h_cpu.extend_from_slice(&row[..stream_elems]);
            mix_cpu.extend_from_slice(&row[stream_elems..]);
        }
        let words = pack_scaled_f16_cpu(&h_cpu, &mix_cpu, rows, hc_mult, hidden_size)?;
        return Ok(Tensor::from_vec(words, (rows, row_words), device)?);
    }

    let h_cpu = stream
        .h
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mix_cpu = stream
        .pre_mix
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let words = pack_scaled_f16_cpu(&h_cpu, &mix_cpu, rows, hc_mult, hidden_size)?;
    Ok(Tensor::from_vec(words, (rows, row_words), device)?)
}

pub fn unpack_dsv41_scaled_f16(
    packed: &Tensor,
    rows: usize,
    hc_mult: usize,
    hidden_size: usize,
    device: &Device,
) -> Result<Stream> {
    let cpu = packed.to_device(&Device::Cpu)?.flatten_all()?;
    let words: Vec<u32> = match cpu.dtype() {
        DType::U32 => cpu.to_vec1::<u32>()?,
        DType::F32 => bytemuck::cast_slice(&cpu.to_vec1::<f32>()?).to_vec(),
        other => bail!("unsupported scaled handoff tensor dtype {other:?}"),
    };
    let (streams, pre_mix) = unpack_scaled_f16_cpu(&words, rows, hc_mult, hidden_size)?;
    Ok(Stream {
        h: Tensor::from_vec(streams, (rows, hc_mult, hidden_size), device)?,
        pre_mix: Tensor::from_vec(pre_mix, (rows, hc_mult), device)?,
    })
}

pub fn is_full_clique_with(ordinals: &[usize], can_access: impl Fn(usize, usize) -> bool) -> bool {
    if ordinals.is_empty() {
        return false;
    }
    for (i, &a) in ordinals.iter().enumerate() {
        for &b in &ordinals[i + 1..] {
            if a == b || !can_access(a, b) || !can_access(b, a) {
                return false;
            }
        }
    }
    true
}

// Rejects any cross-island ordinal set on dual-island 8xV100 servers so P2P is never attempted across islands.
pub fn is_full_p2p_clique(ordinals: &[usize]) -> bool {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};

        if ordinals.is_empty() || result::init().is_err() {
            return false;
        }
        let Ok(count) = result::device::get_count() else {
            return false;
        };
        let count = count as usize;
        if ordinals.iter().any(|&ord| ord >= count) {
            return false;
        }
        is_full_clique_with(ordinals, |a, b| {
            let (Ok(dev_a), Ok(dev_b)) =
                (result::device::get(a as i32), result::device::get(b as i32))
            else {
                return false;
            };
            let mut can = 0i32;
            let ok = unsafe {
                sys::cuDeviceCanAccessPeer(&mut can, dev_a, dev_b) == sys::CUresult::CUDA_SUCCESS
            };
            ok && can == 1
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinals;
        false
    }
}

pub fn probe_stage_p2p_clique(tp_size: usize) -> bool {
    tp_size > 0 && (0..tp_size).all(|r| is_full_p2p_clique(&[r, r + tp_size]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::config::tests::{flash_config, tiny_config};

    const MAX_SCALED_REL_ERR: f32 = 1e-3;
    const ISLAND_SIZE: usize = 4;

    #[test]
    fn scaled_f16_layout_matches_dsv41_row_bytes() {
        let flash = flash_config();
        let scaled = handoff_spec_for_codec(&flash, ResolvedPpCodec::ScaledF16).unwrap();
        let raw = handoff_spec_for_codec(&flash, ResolvedPpCodec::F32).unwrap();
        assert_eq!(scaled.fields().len(), 1);
        assert_eq!(scaled.fields()[0].name, SCALED_HANDOFF_FIELD);
        assert_eq!(scaled.fields()[0].row_elems, SCALED_ROW_WORDS);
        assert_eq!(scaled.payload_bytes(1), SCALED_ROW_BYTES);
        assert_eq!(raw.payload_bytes(1), F32_ROW_BYTES);
        assert!(scaled.payload_bytes(1) * 2 < raw.payload_bytes(1) + 64);

        let tiny = tiny_config();
        let tiny_scaled = handoff_spec_for_codec(&tiny, ResolvedPpCodec::ScaledF16).unwrap();
        assert_eq!(tiny_scaled.payload_bytes(1), ((4 * 32) / 2 + 8) * 4);

        let mut mid = tiny_config();
        mid.hidden_size = 64;
        let mid_scaled = handoff_spec_for_codec(&mid, ResolvedPpCodec::ScaledF16).unwrap();
        assert_eq!(mid_scaled.payload_bytes(1), ((4 * 64) / 2 + 8) * 4);
    }

    #[test]
    fn scaled_f16_pack_unpack_preserves_accuracy_and_extremes() {
        let rows = 4usize;
        let mut streams = vec![0.0f32; rows * STREAM_ELEMS];
        let mut pre_mix = vec![0.0f32; rows * STREAMS];

        // Row 0: realistic wide-range residual activations across 4 * 5120 elements.
        for s in 0..STREAMS {
            pre_mix[s] = 0.25 * (s as f32 + 1.0) - 0.37;
            let amp = 0.125f32 * 8.0f32.powi(s as i32);
            for i in 0..HIDDEN {
                let v = ((i as f32 * 0.0317 + s as f32 * 1.9).sin()
                    + 0.35 * (i as f32 * 0.113).cos())
                    * amp;
                streams[s * HIDDEN + i] = v;
            }
        }

        // Row 1: exact zeros including negative zero.
        streams[STREAM_ELEMS] = -0.0;
        pre_mix[STREAMS] = -0.0;

        // Row 2: F32 subnormals that would underflow unscaled F16 to zero.
        let sub_base = 2 * STREAM_ELEMS;
        for s in 0..STREAMS {
            pre_mix[2 * STREAMS + s] = 1e-41 * (s as f32 + 1.0);
            for i in 0..HIDDEN {
                streams[sub_base + s * HIDDEN + i] =
                    1e-40 * ((i % 31) as f32 - 15.0) * (s as f32 + 1.0);
            }
        }

        // Row 3: huge activation spikes that would overflow unscaled F16 to Inf.
        let big_base = 3 * STREAM_ELEMS;
        for s in 0..STREAMS {
            pre_mix[3 * STREAMS + s] = 1e25 * (s as f32 + 1.0);
            for i in 0..HIDDEN {
                streams[big_base + s * HIDDEN + i] =
                    1e30 * ((i as f32 * 0.07).cos()) * (s as f32 + 1.0);
            }
        }

        let packed = pack_scaled_f16_cpu(&streams, &pre_mix, rows, STREAMS, HIDDEN).unwrap();
        assert_eq!(packed.len(), rows * SCALED_ROW_WORDS);
        let (unpacked_s, unpacked_m) =
            unpack_scaled_f16_cpu(&packed, rows, STREAMS, HIDDEN).unwrap();

        for (&got, &want) in unpacked_m.iter().zip(&pre_mix) {
            assert_eq!(got.to_bits(), want.to_bits());
        }

        for r in [0usize, 2, 3] {
            let slice_got = &unpacked_s[r * STREAM_ELEMS..(r + 1) * STREAM_ELEMS];
            let slice_want = &streams[r * STREAM_ELEMS..(r + 1) * STREAM_ELEMS];
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&g, &w) in slice_got.iter().zip(slice_want) {
                assert!(g.is_finite(), "row {r} produced non-finite value {g}");
                let diff = f64::from(g) - f64::from(w);
                num += diff * diff;
                den += f64::from(w) * f64::from(w);
            }
            let rel_l2 = (num.sqrt() / den.sqrt()) as f32;
            assert!(rel_l2 < MAX_SCALED_REL_ERR, "row {r} rel_l2 {rel_l2:e}");
        }

        for &v in &unpacked_s[STREAM_ELEMS..2 * STREAM_ELEMS] {
            assert_eq!(v, 0.0);
        }
        assert_eq!(unpacked_s[STREAM_ELEMS].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn tensor_pack_unpack_roundtrips_stream() {
        let rows = 3usize;
        let hc = 4usize;
        let hidden = 64usize;
        let h_vals: Vec<f32> = (0..rows * hc * hidden)
            .map(|i| ((i as f32 * 0.19).sin()) * 17.5)
            .collect();
        let m_vals: Vec<f32> = (0..rows * hc).map(|i| i as f32 * 0.13 - 0.5).collect();
        let stream = Stream {
            h: Tensor::from_vec(h_vals.clone(), (rows, hc, hidden), &Device::Cpu).unwrap(),
            pre_mix: Tensor::from_vec(m_vals.clone(), (rows, hc), &Device::Cpu).unwrap(),
        };
        let packed = pack_dsv41_scaled_f16(&stream, hc, hidden).unwrap();
        assert_eq!(packed.dims(), &[rows, (hc * hidden) / 2 + 2 * hc]);
        let restored = unpack_dsv41_scaled_f16(&packed, rows, hc, hidden, &Device::Cpu).unwrap();
        let got_h = restored.h.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got_m = restored
            .pre_mix
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got_m, m_vals);
        let max_rel = got_h
            .iter()
            .zip(&h_vals)
            .filter(|(_, w)| w.abs() > 1e-3)
            .map(|(g, w)| ((g - w) / w).abs())
            .fold(0.0f32, f32::max);
        assert!(max_rel < MAX_SCALED_REL_ERR, "max_rel {max_rel:e}");
    }

    #[test]
    fn codec_resolution_and_dual_island_clique_guard() {
        assert_eq!("auto".parse::<PpCodec>().unwrap(), PpCodec::Auto);
        assert_eq!("scaled_f16".parse::<PpCodec>().unwrap(), PpCodec::ScaledF16);
        assert_eq!("f32".parse::<PpCodec>().unwrap(), PpCodec::F32);
        assert!("bogus".parse::<PpCodec>().is_err());

        assert_eq!(PpCodec::Auto.resolve(true), ResolvedPpCodec::ScaledF16);
        assert_eq!(PpCodec::Auto.resolve(false), ResolvedPpCodec::F32);
        assert_eq!(PpCodec::F32.resolve(true), ResolvedPpCodec::F32);
        assert_eq!(
            PpCodec::ScaledF16.resolve(false),
            ResolvedPpCodec::ScaledF16
        );

        let dual_island = |a: usize, b: usize| a != b && (a / ISLAND_SIZE) == (b / ISLAND_SIZE);
        assert!(is_full_clique_with(&[0, 1, 2, 3], dual_island));
        assert!(is_full_clique_with(&[4, 5, 6, 7], dual_island));
        assert!(!is_full_clique_with(&[0, 1, 2, 3, 4, 5, 6, 7], dual_island));
        assert!(!is_full_clique_with(&[2, 3, 4, 5], dual_island));
        assert!(!is_full_clique_with(&[0, 0], dual_island));
        assert!(!is_full_clique_with(&[], dual_island));
    }
}
