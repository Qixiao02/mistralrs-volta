//! GLM-5.3 vision encoder (`Glm5NextVisionModel`) and image processor (`Glm5NextImageProcessorPil`).

use std::{path::Path, sync::Arc};

use anyhow::{bail, ensure, Context};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::Linear;
use image::DynamicImage;
use mistralrs_quant::{distributed::SumAllReduce, Comm, ShardedVarBuilder};
use rayon::prelude::*;
use serde::Deserialize;

use super::{
    config::{Glm5NextVisionConfig, Glm5NextVisionTokens},
    layer::clamped_swiglu_packed,
};
use crate::vision_models::deepseek41_vit::{resize_bicubic, RgbView};

pub const PROCESSOR_CONFIG_FILE: &str = "processor_config.json";
pub const PREPROCESSOR_CONFIG_FILE: &str = "preprocessor_config.json";

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MIN_IMAGE_TOKENS: usize = 16;
const DEFAULT_MAX_IMAGE_TOKENS: usize = 8000;
const DEFAULT_RESCALE_FACTOR: f32 = 1.0 / 255.0;
const DEFAULT_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const DEFAULT_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const RGB_CHANNELS: usize = 3;
const U8_LEVELS: usize = 256;
const LAYER_NORM_EPS: f32 = 1e-5;
const ATTN_Q_TILE: usize = 512;
const PARALLEL_PATCH_THRESHOLD: usize = 256;
const QKV_PARTS: usize = 3;

const fn default_patch_size() -> usize {
    DEFAULT_PATCH_SIZE
}

const fn default_temporal_patch_size() -> usize {
    DEFAULT_TEMPORAL_PATCH_SIZE
}

const fn default_merge_size() -> usize {
    DEFAULT_MERGE_SIZE
}

const fn default_min_image_tokens() -> usize {
    DEFAULT_MIN_IMAGE_TOKENS
}

const fn default_max_image_tokens() -> usize {
    DEFAULT_MAX_IMAGE_TOKENS
}

const fn default_do_flag() -> bool {
    true
}

const fn default_rescale_factor() -> f32 {
    DEFAULT_RESCALE_FACTOR
}

const fn default_image_mean() -> [f32; 3] {
    DEFAULT_IMAGE_MEAN
}

const fn default_image_std() -> [f32; 3] {
    DEFAULT_IMAGE_STD
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Glm5NextImageProcessorConfig {
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub merge_size: usize,
    #[serde(default = "default_min_image_tokens")]
    pub min_image_tokens: usize,
    #[serde(default = "default_max_image_tokens")]
    pub max_image_tokens: usize,
    #[serde(default = "default_do_flag")]
    pub do_resize: bool,
    #[serde(default = "default_do_flag")]
    pub do_rescale: bool,
    #[serde(default = "default_rescale_factor")]
    pub rescale_factor: f32,
    #[serde(default = "default_do_flag")]
    pub do_normalize: bool,
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
}

impl Default for Glm5NextImageProcessorConfig {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            min_image_tokens: DEFAULT_MIN_IMAGE_TOKENS,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            do_resize: true,
            do_rescale: true,
            rescale_factor: DEFAULT_RESCALE_FACTOR,
            do_normalize: true,
            image_mean: DEFAULT_IMAGE_MEAN,
            image_std: DEFAULT_IMAGE_STD,
        }
    }
}

#[derive(Deserialize)]
struct HfProcessorBundle {
    image_processor: Option<Glm5NextImageProcessorConfig>,
}

impl Glm5NextImageProcessorConfig {
    pub fn from_vision_config(vision: Option<&Glm5NextVisionConfig>) -> Self {
        let mut cfg = Self::default();
        if let Some(v) = vision {
            cfg.patch_size = v.patch_size;
            cfg.temporal_patch_size = v.temporal_patch_size;
            cfg.merge_size = v.spatial_merge_size;
        }
        cfg
    }

    pub fn from_checkpoint_dir(
        dir: &Path,
        vision: Option<&Glm5NextVisionConfig>,
    ) -> anyhow::Result<Self> {
        let proc_path = dir.join(PROCESSOR_CONFIG_FILE);
        let preproc_path = dir.join(PREPROCESSOR_CONFIG_FILE);
        let cfg = if proc_path.exists() {
            let text = std::fs::read_to_string(&proc_path)
                .with_context(|| format!("reading {}", proc_path.display()))?;
            let bundle: HfProcessorBundle = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", proc_path.display()))?;
            match bundle.image_processor {
                Some(ip) => ip,
                None => serde_json::from_str(&text)
                    .with_context(|| format!("parsing {}", proc_path.display()))?,
            }
        } else if preproc_path.exists() {
            let text = std::fs::read_to_string(&preproc_path)
                .with_context(|| format!("reading {}", preproc_path.display()))?;
            serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", preproc_path.display()))?
        } else {
            Self::from_vision_config(vision)
        };
        cfg.validate(vision)?;
        Ok(cfg)
    }

    pub fn validate(&self, vision: Option<&Glm5NextVisionConfig>) -> anyhow::Result<()> {
        ensure!(
            self.patch_size > 0 && self.temporal_patch_size > 0 && self.merge_size > 0,
            "GLM-5.3 image processor patch/merge dimensions must be positive"
        );
        ensure!(
            self.min_image_tokens > 0 && self.max_image_tokens >= self.min_image_tokens,
            "GLM-5.3 image token budget [{}..={}] is invalid",
            self.min_image_tokens,
            self.max_image_tokens
        );
        ensure!(
            self.image_std.iter().all(|&s| s > 0.0),
            "GLM-5.3 image processor `image_std` must be positive"
        );
        if let Some(v) = vision {
            ensure!(
                self.patch_size == v.patch_size
                    && self.temporal_patch_size == v.temporal_patch_size
                    && self.merge_size == v.spatial_merge_size,
                "GLM-5.3 processor patch/merge ({}/{}/{}) disagrees with vision_config ({}/{}/{})",
                self.patch_size,
                self.temporal_patch_size,
                self.merge_size,
                v.patch_size,
                v.temporal_patch_size,
                v.spatial_merge_size
            );
        }
        Ok(())
    }

    pub const fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    pub const fn patch_dim(&self) -> usize {
        RGB_CHANNELS * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

fn align_up(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

/// Port of `image_processing_pil_glm5_next.py::smart_resize` returning `(aligned_height, aligned_width)`.
pub fn smart_resize(
    height: usize,
    width: usize,
    cfg: &Glm5NextImageProcessorConfig,
) -> anyhow::Result<(usize, usize)> {
    ensure!(
        height > 0 && width > 0,
        "image dimensions must be positive, got {width}x{height}"
    );
    let factor = cfg.factor();
    let temporal = cfg.temporal_patch_size as u64;
    let factor_u64 = factor as u64;
    let pixels_per_token = temporal * factor_u64 * factor_u64;
    let min_pixels = cfg.min_image_tokens as u64 * pixels_per_token;
    let max_pixels = cfg.max_image_tokens as u64 * pixels_per_token;
    let aligned_frames = temporal;

    let mut aligned_h = align_up(height, factor);
    let mut aligned_w = align_up(width, factor);
    let mut budget = aligned_frames * aligned_h as u64 * aligned_w as u64;

    if budget < min_pixels {
        let raw_budget = (temporal * height as u64 * width as u64) as f64;
        let scale = (min_pixels as f64 / raw_budget).sqrt();
        aligned_h = align_up(((height as f64 * scale).ceil() as usize).max(1), factor);
        aligned_w = align_up(((width as f64 * scale).ceil() as usize).max(1), factor);
        budget = aligned_frames * aligned_h as u64 * aligned_w as u64;
    }

    if budget > max_pixels {
        let min_patch_pixels = aligned_frames * factor_u64 * factor_u64;
        ensure!(
            max_pixels >= min_patch_pixels,
            "max_pixels={max_pixels} is smaller than one aligned patch ({min_patch_pixels})"
        );
        let mut low = 1usize;
        let mut high = height;
        let mut best_h = factor;
        let mut best_w = factor;
        while low <= high {
            let content_h = usize::midpoint(low, high);
            let content_w = ((width as u64 * content_h as u64) / height as u64).max(1) as usize;
            let cand_h = align_up(content_h, factor);
            let cand_w = align_up(content_w, factor);
            let cand_budget = aligned_frames * cand_h as u64 * cand_w as u64;
            if cand_budget <= max_pixels {
                best_h = cand_h;
                best_w = cand_w;
                low = content_h + 1;
            } else {
                high = content_h - 1;
            }
        }
        aligned_h = best_h;
        aligned_w = best_w;
    }

    Ok((aligned_h, aligned_w))
}

/// `(grid_h, grid_w)` in ViT patches (`14x14`) for an input image of `(width, height)`.
pub fn image_grid_hw(
    width: usize,
    height: usize,
    cfg: &Glm5NextImageProcessorConfig,
) -> anyhow::Result<(usize, usize)> {
    let (target_h, target_w) = if cfg.do_resize {
        smart_resize(height, width, cfg)?
    } else {
        ensure!(
            height.is_multiple_of(cfg.factor()) && width.is_multiple_of(cfg.factor()),
            "unresized image {width}x{height} is not divisible by {}",
            cfg.factor()
        );
        (height, width)
    };
    Ok((target_h / cfg.patch_size, target_w / cfg.patch_size))
}

/// Number of merged LLM `<|image|>` tokens produced for an image of `(width, height)`.
pub fn image_num_tokens(
    width: usize,
    height: usize,
    cfg: &Glm5NextImageProcessorConfig,
) -> anyhow::Result<usize> {
    let (grid_h, grid_w) = image_grid_hw(width, height, cfg)?;
    Ok((grid_h / cfg.merge_size) * (grid_w / cfg.merge_size))
}

/// Expands `<|image|>` placeholders outside `<|begin_of_video|>..<|end_of_video|>` spans to each image's token budget,
/// returning `(expanded_tokens, Vec<(start_offset, token_len)>)`. Already-expanded prompts pass through unchanged.
pub fn expand_image_placeholders(
    tokens: &[u32],
    image_dims_wh: &[(usize, usize)],
    cfg: &Glm5NextImageProcessorConfig,
    special: Glm5NextVisionTokens,
) -> anyhow::Result<(Vec<u32>, Vec<(usize, usize)>)> {
    if image_dims_wh.is_empty() {
        let mut video_depth = 0usize;
        for &tok in tokens {
            if tok == special.video_start_token_id {
                video_depth += 1;
            } else if tok == special.video_end_token_id {
                video_depth = video_depth.saturating_sub(1);
            } else if tok == special.image_token_id && video_depth == 0 {
                bail!(
                    "prompt contains `<|image|>` placeholder token(s), but no images were supplied"
                );
            }
        }
        return Ok((tokens.to_vec(), Vec::new()));
    }

    let expected_counts: Vec<usize> = image_dims_wh
        .iter()
        .map(|&(w, h)| image_num_tokens(w, h, cfg))
        .collect::<anyhow::Result<_>>()?;
    let expected_total: usize = expected_counts.iter().sum();

    let mut raw_image_positions = Vec::new();
    let mut contiguous_runs: Vec<(usize, usize)> = Vec::new();
    let mut video_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok == special.video_start_token_id {
            video_depth += 1;
            i += 1;
        } else if tok == special.video_end_token_id {
            video_depth = video_depth.saturating_sub(1);
            i += 1;
        } else if tok == special.image_token_id && video_depth == 0 {
            let start = i;
            while i < tokens.len() && tokens[i] == special.image_token_id {
                raw_image_positions.push(i);
                i += 1;
            }
            contiguous_runs.push((start, i - start));
        } else {
            i += 1;
        }
    }

    if raw_image_positions.len() == image_dims_wh.len() {
        let extra: usize = expected_counts.iter().map(|n| n.saturating_sub(1)).sum();
        let mut out = Vec::with_capacity(tokens.len() + extra);
        let mut ranges = Vec::with_capacity(image_dims_wh.len());
        let mut prev = 0usize;
        for (&pos, &count) in raw_image_positions.iter().zip(&expected_counts) {
            out.extend_from_slice(&tokens[prev..pos]);
            let start = out.len();
            out.extend(std::iter::repeat_n(special.image_token_id, count));
            ranges.push((start, count));
            prev = pos + 1;
        }
        out.extend_from_slice(&tokens[prev..]);
        return Ok((out, ranges));
    }

    if raw_image_positions.len() == expected_total && contiguous_runs.len() == expected_counts.len()
    {
        let matches = contiguous_runs
            .iter()
            .zip(&expected_counts)
            .all(|(&(_, len), &want)| len == want);
        if matches {
            return Ok((tokens.to_vec(), contiguous_runs));
        }
    }

    bail!(
        "GLM-5.3 prompt has {} `<|image|>` token(s) outside video spans, expected {} unexpanded placeholder(s) or {} expanded tokens for {} image(s)",
        raw_image_positions.len(),
        image_dims_wh.len(),
        expected_total,
        image_dims_wh.len()
    )
}

#[derive(Debug, Clone)]
pub struct PreparedImages {
    /// `[total_patches, patch_dim]` in the vision tower's compute dtype.
    pub pixel_values: Tensor,
    /// `(grid_h, grid_w)` in `14x14` ViT patches for each image.
    pub grids_hw: Vec<(usize, usize)>,
}

impl PreparedImages {
    pub fn total_tokens(&self, merge_size: usize) -> usize {
        self.grids_hw
            .iter()
            .map(|&(gh, gw)| (gh / merge_size) * (gw / merge_size))
            .sum()
    }
}

fn channel_lut(cfg: &Glm5NextImageProcessorConfig) -> [[f32; U8_LEVELS]; RGB_CHANNELS] {
    let rescale = if cfg.do_rescale {
        cfg.rescale_factor
    } else {
        1.0
    };
    let mut lut = [[0.0f32; U8_LEVELS]; RGB_CHANNELS];
    for c in 0..RGB_CHANNELS {
        let (mean, inv_std) = if cfg.do_normalize {
            (cfg.image_mean[c], 1.0 / cfg.image_std[c])
        } else {
            (0.0, 1.0)
        };
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = (v as f32 * rescale - mean) * inv_std;
        }
    }
    lut
}

fn preprocess_single_image(
    image: &DynamicImage,
    cfg: &Glm5NextImageProcessorConfig,
    lut: &[[f32; U8_LEVELS]; RGB_CHANNELS],
) -> anyhow::Result<(Vec<f32>, (usize, usize))> {
    let rgb = image.to_rgb8();
    let width = rgb.width() as usize;
    let height = rgb.height() as usize;
    let (target_h, target_w, content_h, content_w) = if cfg.do_resize {
        let (th, tw) = smart_resize(height, width, cfg)?;
        let factor = cfg.factor();
        let pixels_per_token = cfg.temporal_patch_size * factor * factor;
        let mut scale = f64::min(th as f64 / height as f64, tw as f64 / width as f64);
        if cfg.temporal_patch_size * height * width >= pixels_per_token * cfg.min_image_tokens {
            scale = scale.min(1.0);
        }
        let ch = ((height as f64 * scale).floor() as usize).clamp(1, th);
        let cw = ((width as f64 * scale).floor() as usize).clamp(1, tw);
        (th, tw, ch, cw)
    } else {
        ensure!(
            height.is_multiple_of(cfg.factor()) && width.is_multiple_of(cfg.factor()),
            "unresized image {width}x{height} is not divisible by {}",
            cfg.factor()
        );
        (height, width, height, width)
    };

    let view = RgbView::new(width, height, rgb.as_raw()).map_err(anyhow::Error::from)?;
    let resized_owned;
    let resized: &[u8] = if content_w == width && content_h == height {
        rgb.as_raw()
    } else {
        resized_owned = resize_bicubic(&view, content_w, content_h);
        &resized_owned
    };

    let ps = cfg.patch_size;
    let ms = cfg.merge_size;
    let pt = cfg.temporal_patch_size;
    let grid_h = target_h / ps;
    let grid_w = target_w / ps;
    let merged_w = grid_w / ms;
    let plane_elems = ps * ps;
    let channel_elems = pt * plane_elems;
    let patch_dim = RGB_CHANNELS * channel_elems;
    let total_patches = grid_h * grid_w;
    let mut out = vec![0.0f32; total_patches * patch_dim];
    let row_patches = merged_w * ms * ms;
    let row_floats = row_patches * patch_dim;

    let fill_merged_row = |gh: usize, row_buf: &mut [f32]| {
        for gw in 0..merged_w {
            for mh in 0..ms {
                let patch_h_idx = gh * ms + mh;
                let base_y = patch_h_idx * ps;
                for mw in 0..ms {
                    let patch_w_idx = gw * ms + mw;
                    let base_x = patch_w_idx * ps;
                    let local_patch = ((gw * ms) + mh) * ms + mw;
                    let patch_slice =
                        &mut row_buf[local_patch * patch_dim..(local_patch + 1) * patch_dim];
                    for c in 0..RGB_CHANNELS {
                        let ch_slice = &mut patch_slice[c * channel_elems..(c + 1) * channel_elems];
                        let pad = lut[c][0];
                        let first_plane = &mut ch_slice[..plane_elems];
                        for py in 0..ps {
                            let y = base_y + py;
                            let dst_row = &mut first_plane[py * ps..(py + 1) * ps];
                            if y < content_h {
                                let src_row_start = y * content_w * RGB_CHANNELS;
                                for (px, slot) in dst_row.iter_mut().enumerate() {
                                    let x = base_x + px;
                                    *slot = if x < content_w {
                                        let byte = resized[src_row_start + x * RGB_CHANNELS + c];
                                        lut[c][byte as usize]
                                    } else {
                                        pad
                                    };
                                }
                            } else {
                                dst_row.fill(pad);
                            }
                        }
                        for t in 1..pt {
                            ch_slice.copy_within(0..plane_elems, t * plane_elems);
                        }
                    }
                }
            }
        }
    };

    if total_patches >= PARALLEL_PATCH_THRESHOLD {
        out.par_chunks_mut(row_floats)
            .enumerate()
            .for_each(|(gh, row_buf)| fill_merged_row(gh, row_buf));
    } else {
        for (gh, row_buf) in out.chunks_mut(row_floats).enumerate() {
            fill_merged_row(gh, row_buf);
        }
    }

    Ok((out, (grid_h, grid_w)))
}

pub fn preprocess_images(
    images: &[DynamicImage],
    cfg: &Glm5NextImageProcessorConfig,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<PreparedImages> {
    ensure!(
        !images.is_empty(),
        "preprocess_images requires at least one image"
    );
    let lut = channel_lut(cfg);
    let per_image: Vec<(Vec<f32>, (usize, usize))> = if images.len() > 1 {
        images
            .par_iter()
            .map(|img| preprocess_single_image(img, cfg, &lut))
            .collect::<anyhow::Result<_>>()?
    } else {
        vec![preprocess_single_image(&images[0], cfg, &lut)?]
    };

    let patch_dim = cfg.patch_dim();
    let total_patches: usize = per_image.iter().map(|(_, (gh, gw))| gh * gw).sum();
    let mut flat = Vec::with_capacity(total_patches * patch_dim);
    let mut grids_hw = Vec::with_capacity(per_image.len());
    for (patches, grid) in per_image {
        flat.extend_from_slice(&patches);
        grids_hw.push(grid);
    }

    let pixel_values =
        Tensor::from_vec(flat, (total_patches, patch_dim), device)?.to_dtype(dtype)?;
    Ok(PreparedImages {
        pixel_values,
        grids_hw,
    })
}

#[derive(Debug, Clone)]
struct VisionRmsNorm {
    weight: Tensor,
    eps: f32,
}

impl VisionRmsNorm {
    fn load(dim: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            eps: eps as f32,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(xs, &self.weight, self.eps)
    }
}

#[derive(Debug, Clone)]
struct VisionLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl VisionLayerNorm {
    fn load(dim: usize, eps: f32, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            bias: vb.get(dim, "bias")?,
            eps,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        candle_nn::ops::layer_norm(xs, &self.weight, &self.bias, self.eps)
    }
}

#[derive(Debug, Clone)]
struct VisionRotaryEmbedding {
    inv_freq: Vec<f32>,
    head_dim: usize,
    spatial_merge_size: usize,
}

impl VisionRotaryEmbedding {
    fn new(cfg: &Glm5NextVisionConfig) -> Self {
        let head_dim = cfg.head_dim();
        let spatial_dim = head_dim / 2;
        let half_spatial = spatial_dim / 2;
        let theta = cfg.rope_theta();
        let inv_freq = (0..half_spatial)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();
        Self {
            inv_freq,
            head_dim,
            spatial_merge_size: cfg.spatial_merge_size,
        }
    }

    /// Computes `(cos, sin)` of shape `[total_patches, 1, head_dim]` in `F32` matching `Glm5NextVisionRotaryEmbedding`.
    fn forward(&self, grids_hw: &[(usize, usize)], device: &Device) -> Result<(Tensor, Tensor)> {
        let total_patches: usize = grids_hw.iter().map(|&(gh, gw)| gh * gw).sum();
        let half_spatial = self.inv_freq.len();
        let spatial_dim = half_spatial * 2;
        let ms = self.spatial_merge_size;
        let mut cos_buf = Vec::with_capacity(total_patches * self.head_dim);
        let mut sin_buf = Vec::with_capacity(total_patches * self.head_dim);

        for &(gh, gw) in grids_hw {
            let merged_h = gh / ms;
            let merged_w = gw / ms;
            let mut h_cos = vec![0.0f32; gh * half_spatial];
            let mut h_sin = vec![0.0f32; gh * half_spatial];
            for h in 0..gh {
                let row = &mut h_cos[h * half_spatial..(h + 1) * half_spatial];
                let srow = &mut h_sin[h * half_spatial..(h + 1) * half_spatial];
                for (k, &freq) in self.inv_freq.iter().enumerate() {
                    let angle = h as f32 * freq;
                    row[k] = angle.cos();
                    srow[k] = angle.sin();
                }
            }
            let mut w_cos = vec![0.0f32; gw * half_spatial];
            let mut w_sin = vec![0.0f32; gw * half_spatial];
            for w in 0..gw {
                let row = &mut w_cos[w * half_spatial..(w + 1) * half_spatial];
                let srow = &mut w_sin[w * half_spatial..(w + 1) * half_spatial];
                for (k, &freq) in self.inv_freq.iter().enumerate() {
                    let angle = w as f32 * freq;
                    row[k] = angle.cos();
                    srow[k] = angle.sin();
                }
            }

            for bh in 0..merged_h {
                for bw in 0..merged_w {
                    for mh in 0..ms {
                        let h = bh * ms + mh;
                        let hc = &h_cos[h * half_spatial..(h + 1) * half_spatial];
                        let hs = &h_sin[h * half_spatial..(h + 1) * half_spatial];
                        for mw in 0..ms {
                            let w = bw * ms + mw;
                            let wc = &w_cos[w * half_spatial..(w + 1) * half_spatial];
                            let ws = &w_sin[w * half_spatial..(w + 1) * half_spatial];
                            debug_assert_eq!(spatial_dim * 2, self.head_dim);
                            cos_buf.extend_from_slice(hc);
                            cos_buf.extend_from_slice(wc);
                            cos_buf.extend_from_slice(hc);
                            cos_buf.extend_from_slice(wc);
                            sin_buf.extend_from_slice(hs);
                            sin_buf.extend_from_slice(ws);
                            sin_buf.extend_from_slice(hs);
                            sin_buf.extend_from_slice(ws);
                        }
                    }
                }
            }
        }

        let cos = Tensor::from_vec(cos_buf, (total_patches, 1, self.head_dim), device)?;
        let sin = Tensor::from_vec(sin_buf, (total_patches, 1, self.head_dim), device)?;
        Ok((cos, sin))
    }
}

fn rotate_half_last(xs: &Tensor) -> Result<Tensor> {
    let last = xs.dim(candle_core::D::Minus1)?;
    let half = last / 2;
    let x1 = xs.narrow(candle_core::D::Minus1, 0, half)?;
    let x2 = xs.narrow(candle_core::D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], candle_core::D::Minus1)
}

fn apply_rotary_pos_emb_vision(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let orig_dtype = q.dtype();
    let q_f32 = q.to_dtype(DType::F32)?;
    let k_f32 = k.to_dtype(DType::F32)?;
    let q_rot = (q_f32.broadcast_mul(cos)? + rotate_half_last(&q_f32)?.broadcast_mul(sin)?)?
        .to_dtype(orig_dtype)?;
    let k_rot = (k_f32.broadcast_mul(cos)? + rotate_half_last(&k_f32)?.broadcast_mul(sin)?)?
        .to_dtype(orig_dtype)?;
    Ok((q_rot, k_rot))
}

#[derive(Clone, Copy)]
struct VisionTp {
    rank: usize,
    world_size: usize,
}

impl VisionTp {
    fn for_config(cfg: &Glm5NextVisionConfig, comm: &Arc<Comm>) -> Self {
        let ws = comm.world_size();
        if ws > 1
            && cfg.num_heads.is_multiple_of(ws)
            && cfg.intermediate_size.is_multiple_of(ws)
            && cfg.projection_intermediate_size.is_multiple_of(ws)
        {
            Self {
                rank: comm.rank(),
                world_size: ws,
            }
        } else {
            Self {
                rank: 0,
                world_size: 1,
            }
        }
    }
}

struct VisionAttention {
    qkv: Linear,
    proj: Linear,
    proj_bias: Option<Tensor>,
    q_norm: VisionRmsNorm,
    k_norm: VisionRmsNorm,
    local_heads: usize,
    head_dim: usize,
    scaling: f64,
    all_reduce: Option<SumAllReduce>,
}

impl VisionAttention {
    fn load(
        cfg: &Glm5NextVisionConfig,
        vb: ShardedVarBuilder,
        tp: VisionTp,
        all_reduce: Option<SumAllReduce>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let local_heads = cfg.num_heads / tp.world_size;
        let local_dim = local_heads * head_dim;
        let col_offset = tp.rank * local_dim;

        let qkv_vb = vb.pp("qkv");
        let qkv_w_full = qkv_vb.get((QKV_PARTS * hidden, hidden), "weight")?;
        let mut qkv_w_parts = Vec::with_capacity(QKV_PARTS);
        for part in 0..QKV_PARTS {
            qkv_w_parts.push(qkv_w_full.narrow(0, part * hidden + col_offset, local_dim)?);
        }
        let qkv_w = Tensor::cat(&qkv_w_parts, 0)?.contiguous()?;
        let qkv_b = if cfg.attention_bias {
            let b_full = qkv_vb.get(QKV_PARTS * hidden, "bias")?;
            let mut b_parts = Vec::with_capacity(QKV_PARTS);
            for part in 0..QKV_PARTS {
                b_parts.push(b_full.narrow(0, part * hidden + col_offset, local_dim)?);
            }
            Some(Tensor::cat(&b_parts, 0)?.contiguous()?)
        } else {
            None
        };

        let proj_vb = vb.pp("proj");
        let proj_w_full = proj_vb.get((hidden, hidden), "weight")?;
        let proj_weight = proj_w_full.narrow(1, col_offset, local_dim)?.contiguous()?;
        let proj_bias = if cfg.attention_bias {
            Some(proj_vb.get(hidden, "bias")?)
        } else {
            None
        };

        Ok(Self {
            qkv: Linear::new(qkv_w, qkv_b),
            proj: Linear::new(proj_weight, None),
            proj_bias,
            q_norm: VisionRmsNorm::load(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: VisionRmsNorm::load(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            local_heads,
            head_dim,
            scaling: (head_dim as f64).powf(-0.5),
            all_reduce,
        })
    }

    fn forward_segment(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let seg_len = q.dim(0)?;
        let act_dtype = q.dtype();
        let q_h = q.transpose(0, 1)?.contiguous()?;
        let k_ht = k.permute((1, 2, 0))?.contiguous()?;
        let v_h = v.transpose(0, 1)?.contiguous()?;

        let mut chunks = Vec::with_capacity(seg_len.div_ceil(ATTN_Q_TILE));
        let mut start = 0usize;
        while start < seg_len {
            let len = (seg_len - start).min(ATTN_Q_TILE);
            let q_tile = if len == seg_len {
                q_h.clone()
            } else {
                q_h.narrow(1, start, len)?.contiguous()?
            };
            let scores = (q_tile.matmul(&k_ht)?.to_dtype(DType::F32)? * self.scaling)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(act_dtype)?;
            chunks.push(probs.matmul(&v_h)?);
            start += len;
        }
        let merged = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            Tensor::cat(&chunks, 1)?
        };
        merged
            .transpose(0, 1)?
            .contiguous()?
            .reshape((seg_len, self.local_heads * self.head_dim))
    }

    fn forward(
        &self,
        xs: &Tensor,
        seg_lens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let seq_len = xs.dim(0)?;
        let qkv =
            self.qkv
                .forward(xs)?
                .reshape((seq_len, QKV_PARTS, self.local_heads, self.head_dim))?;
        let q = self
            .q_norm
            .forward(&qkv.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?)?;
        let k = self
            .k_norm
            .forward(&qkv.narrow(1, 1, 1)?.squeeze(1)?.contiguous()?)?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?.contiguous()?;
        let (q, k) = apply_rotary_pos_emb_vision(&q, &k, cos, sin)?;

        let attn_out = if seg_lens.len() == 1 {
            self.forward_segment(&q, &k, &v)?
        } else {
            let mut outs = Vec::with_capacity(seg_lens.len());
            let mut offset = 0usize;
            for &len in seg_lens {
                outs.push(self.forward_segment(
                    &q.narrow(0, offset, len)?,
                    &k.narrow(0, offset, len)?,
                    &v.narrow(0, offset, len)?,
                )?);
                offset += len;
            }
            Tensor::cat(&outs, 0)?
        };

        let mut out = self.proj.forward(&attn_out)?;
        if let Some(ar) = &self.all_reduce {
            out = ar.sum_all_reduce(&out)?;
        }
        if let Some(bias) = &self.proj_bias {
            out = out.broadcast_add(bias)?;
        }
        Ok(out)
    }
}

struct VisionSwiGluMlp {
    gate_up: Linear,
    down: Linear,
    down_bias: Option<Tensor>,
    swiglu_limit: f32,
    all_reduce: Option<SumAllReduce>,
}

impl VisionSwiGluMlp {
    fn load(
        in_dim: usize,
        inter_dim: usize,
        has_bias: bool,
        swiglu_limit: f32,
        vb: ShardedVarBuilder,
        tp: VisionTp,
        all_reduce: Option<SumAllReduce>,
    ) -> Result<Self> {
        let local_inter = inter_dim / tp.world_size;
        let offset = tp.rank * local_inter;

        let gate_vb = vb.pp("gate_proj");
        let up_vb = vb.pp("up_proj");
        let down_vb = vb.pp("down_proj");

        let wg = gate_vb
            .get((inter_dim, in_dim), "weight")?
            .narrow(0, offset, local_inter)?;
        let wu = up_vb
            .get((inter_dim, in_dim), "weight")?
            .narrow(0, offset, local_inter)?;
        let gate_up_w = Tensor::cat(&[&wg, &wu], 0)?.contiguous()?;
        let gate_up_b = if has_bias {
            let bg = gate_vb
                .get(inter_dim, "bias")?
                .narrow(0, offset, local_inter)?;
            let bu = up_vb
                .get(inter_dim, "bias")?
                .narrow(0, offset, local_inter)?;
            Some(Tensor::cat(&[&bg, &bu], 0)?.contiguous()?)
        } else {
            None
        };

        let down_weight = down_vb
            .get((in_dim, inter_dim), "weight")?
            .narrow(1, offset, local_inter)?
            .contiguous()?;
        let down_bias = if has_bias {
            Some(down_vb.get(in_dim, "bias")?)
        } else {
            None
        };

        Ok(Self {
            gate_up: Linear::new(gate_up_w, gate_up_b),
            down: Linear::new(down_weight, None),
            down_bias,
            swiglu_limit,
            all_reduce,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let act = clamped_swiglu_packed(&self.gate_up.forward(xs)?, self.swiglu_limit)?;
        let mut out = self.down.forward(&act)?;
        if let Some(ar) = &self.all_reduce {
            out = ar.sum_all_reduce(&out)?;
        }
        if let Some(bias) = &self.down_bias {
            out = out.broadcast_add(bias)?;
        }
        Ok(out)
    }
}

struct VisionBlock {
    norm1: VisionRmsNorm,
    norm2: VisionRmsNorm,
    attn: VisionAttention,
    mlp: VisionSwiGluMlp,
}

impl VisionBlock {
    fn load(
        cfg: &Glm5NextVisionConfig,
        vb: ShardedVarBuilder,
        tp: VisionTp,
        comm: Option<&Arc<Comm>>,
    ) -> Result<Self> {
        let ar = || comm.map(SumAllReduce::new);
        Ok(Self {
            norm1: VisionRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm1"))?,
            norm2: VisionRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm2"))?,
            attn: VisionAttention::load(cfg, vb.pp("attn"), tp, ar())?,
            mlp: VisionSwiGluMlp::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.attention_bias,
                cfg.swiglu_limit,
                vb.pp("mlp"),
                tp,
                ar(),
            )?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        seg_lens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let xs = (xs
            + self
                .attn
                .forward(&self.norm1.forward(xs)?, seg_lens, cos, sin)?)?;
        &xs + self.mlp.forward(&self.norm2.forward(&xs)?)?
    }
}

struct VisionPatchMerger {
    proj: Linear,
    post_projection_norm: VisionLayerNorm,
    ffn: VisionSwiGluMlp,
}

impl VisionPatchMerger {
    fn load(
        cfg: &Glm5NextVisionConfig,
        vb: ShardedVarBuilder,
        tp: VisionTp,
        comm: Option<&Arc<Comm>>,
    ) -> Result<Self> {
        let dim = cfg.out_hidden_size;
        let proj_w = vb.pp("proj").get((dim, dim), "weight")?;
        let post_projection_norm =
            VisionLayerNorm::load(dim, LAYER_NORM_EPS, vb.pp("post_projection_norm"))?;
        let ffn = VisionSwiGluMlp::load(
            dim,
            cfg.projection_intermediate_size,
            false,
            cfg.swiglu_limit,
            vb,
            tp,
            comm.map(SumAllReduce::new),
        )?;
        Ok(Self {
            proj: Linear::new(proj_w, None),
            post_projection_norm,
            ffn,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let act_dtype = xs.dtype();
        let normed = self.post_projection_norm.forward(&self.proj.forward(xs)?)?;
        let activated = normed
            .to_dtype(DType::F32)?
            .gelu_erf()?
            .to_dtype(act_dtype)?;
        self.ffn.forward(&activated)
    }
}

/// Fused + TP-sharded `Glm5NextVisionModel` (`model.visual.*`).
pub struct Glm5NextVisionTower {
    patch_embed: Linear,
    rotary_pos_emb: VisionRotaryEmbedding,
    blocks: Vec<VisionBlock>,
    post_layernorm: VisionRmsNorm,
    downsample: Linear,
    merger: VisionPatchMerger,
    hidden_size: usize,
    spatial_merge_size: usize,
    act_dtype: DType,
    device: Device,
}

impl std::fmt::Debug for Glm5NextVisionTower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Glm5NextVisionTower")
            .field("blocks", &self.blocks.len())
            .field("hidden_size", &self.hidden_size)
            .field("spatial_merge_size", &self.spatial_merge_size)
            .field("act_dtype", &self.act_dtype)
            .finish()
    }
}

impl Glm5NextVisionTower {
    pub fn load(
        cfg: &Glm5NextVisionConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
    ) -> Result<Self> {
        let tp = VisionTp::for_config(cfg, comm);
        let reduce_comm = (tp.world_size > 1).then_some(comm);
        Self::load_with_tp(cfg, vb, tp, reduce_comm)
    }

    fn load_with_tp(
        cfg: &Glm5NextVisionConfig,
        vb: ShardedVarBuilder,
        tp: VisionTp,
        comm: Option<&Arc<Comm>>,
    ) -> Result<Self> {
        let act_dtype = vb.dtype();
        let device = vb.device().clone();
        let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;

        let pe_vb = vb.pp("patch_embed").pp("proj");
        let pe_w = pe_vb
            .get(
                (
                    cfg.hidden_size,
                    cfg.in_channels,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size,
                ),
                "weight",
            )?
            .reshape((cfg.hidden_size, patch_dim))?
            .contiguous()?;
        let pe_b = pe_vb.get(cfg.hidden_size, "bias")?;
        let patch_embed = Linear::new(pe_w, Some(pe_b));

        let mut blocks = Vec::with_capacity(cfg.depth);
        let blocks_vb = vb.pp("blocks");
        for idx in 0..cfg.depth {
            blocks.push(VisionBlock::load(cfg, blocks_vb.pp(idx), tp, comm)?);
        }

        let post_layernorm =
            VisionRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("post_layernorm"))?;

        // Pre-permute `[out, hidden, mh, mw]` into `[out, mh * mw * hidden]` so merge-ordered patches run as one GEMM.
        let ms = cfg.spatial_merge_size;
        let ds_vb = vb.pp("downsample");
        let ds_w = ds_vb
            .get((cfg.out_hidden_size, cfg.hidden_size, ms, ms), "weight")?
            .permute((0, 2, 3, 1))?
            .reshape((cfg.out_hidden_size, ms * ms * cfg.hidden_size))?
            .contiguous()?;
        let ds_b = ds_vb.get(cfg.out_hidden_size, "bias")?;
        let downsample = Linear::new(ds_w, Some(ds_b));

        let merger = VisionPatchMerger::load(cfg, vb.pp("merger"), tp, comm)?;

        Ok(Self {
            patch_embed,
            rotary_pos_emb: VisionRotaryEmbedding::new(cfg),
            blocks,
            post_layernorm,
            downsample,
            merger,
            hidden_size: cfg.hidden_size,
            spatial_merge_size: ms,
            act_dtype,
            device,
        })
    }

    pub fn act_dtype(&self) -> DType {
        self.act_dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Encodes `prepared` into `[total_image_tokens, out_hidden_size]` in `act_dtype`.
    pub fn forward(&self, prepared: &PreparedImages) -> Result<Tensor> {
        let seg_lens: Vec<usize> = prepared.grids_hw.iter().map(|&(gh, gw)| gh * gw).collect();
        let total_patches: usize = seg_lens.iter().sum();
        let merge_unit = self.spatial_merge_size * self.spatial_merge_size;
        if !total_patches.is_multiple_of(merge_unit) {
            candle_core::bail!(
                "GLM-5.3 total vision patches {total_patches} is not divisible by merge_unit {merge_unit}"
            );
        }

        let xs_in = prepared
            .pixel_values
            .to_device(&self.device)?
            .to_dtype(self.act_dtype)?;
        let mut xs = self.patch_embed.forward(&xs_in)?;
        let (cos, sin) = self
            .rotary_pos_emb
            .forward(&prepared.grids_hw, &self.device)?;

        for block in &self.blocks {
            xs = block.forward(&xs, &seg_lens, &cos, &sin)?;
        }

        let xs = self.post_layernorm.forward(&xs)?;
        let merged_tokens = total_patches / merge_unit;
        let flat_blocks = xs.reshape((merged_tokens, merge_unit * self.hidden_size))?;
        let down = self.downsample.forward(&flat_blocks)?;
        self.merger.forward(&down)
    }

    pub fn encode_images(
        &self,
        images: &[DynamicImage],
        proc_cfg: &Glm5NextImageProcessorConfig,
    ) -> anyhow::Result<Tensor> {
        let prepared = preprocess_images(images, proc_cfg, self.act_dtype, &self.device)?;
        Ok(self.forward(&prepared)?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_nn::Conv2dConfig;
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::models::glm5_next::config::Glm5NextVisionRopeParameters;

    #[test]
    fn smart_resize_matches_hf_reference_cases() -> anyhow::Result<()> {
        let cfg = Glm5NextImageProcessorConfig::default();
        assert_eq!(smart_resize(10, 10, &cfg)?, (112, 112));
        assert_eq!(smart_resize(448, 448, &cfg)?, (448, 448));
        assert_eq!(smart_resize(300, 500, &cfg)?, (308, 504));
        let (h_big, w_big) = smart_resize(6000, 8000, &cfg)?;
        assert_eq!(h_big % 28, 0);
        assert_eq!(w_big % 28, 0);
        let tokens = (h_big / 28) * (w_big / 28);
        assert!(tokens <= cfg.max_image_tokens, "tokens={tokens}");
        assert!(tokens > 7000, "tokens={tokens}");
        Ok(())
    }

    #[test]
    fn preprocess_zero_pads_before_normalization_and_orders_merge_blocks() -> anyhow::Result<()> {
        let cfg = Glm5NextImageProcessorConfig::default();
        let mut rgb = RgbImage::new(112, 90);
        for (x, y, px) in rgb.enumerate_pixels_mut() {
            *px = Rgb([(x % 251) as u8, (y % 251) as u8, 128]);
        }
        let img = DynamicImage::ImageRgb8(rgb);
        let prepared = preprocess_images(&[img], &cfg, DType::F32, &Device::Cpu)?;
        assert_eq!(prepared.grids_hw, vec![(8, 8)]);
        assert_eq!(prepared.pixel_values.dims(), &[64, 1176]);

        // Bottom-right patch `(gh=3, gw=3, mh=1, mw=1)` is the 64th patch (index 63), covering y=98..112 (all zero-padded).
        let last_patch = prepared
            .pixel_values
            .narrow(0, 63, 1)?
            .squeeze(0)?
            .to_vec1::<f32>()?;
        let plane = 14 * 14;
        for c in 0..3 {
            let expected_pad = -cfg.image_mean[c] / cfg.image_std[c];
            let p0 = &last_patch[c * 2 * plane..c * 2 * plane + plane];
            let p1 = &last_patch[c * 2 * plane + plane..(c + 1) * 2 * plane];
            assert_eq!(p0, p1);
            for &val in p0 {
                assert!(
                    (val - expected_pad).abs() < 1e-6,
                    "got {val}, want {expected_pad}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn expand_placeholders_skips_video_spans_and_handles_idempotence() -> anyhow::Result<()> {
        let cfg = Glm5NextImageProcessorConfig::default();
        let sp = Glm5NextVisionTokens::default();
        let raw = vec![
            10,
            sp.video_start_token_id,
            sp.image_token_id,
            sp.video_end_token_id,
            sp.image_start_token_id,
            sp.image_token_id,
            sp.image_end_token_id,
            20,
            sp.image_start_token_id,
            sp.image_token_id,
            sp.image_end_token_id,
            30,
        ];
        let dims = [(448, 448), (112, 112)];
        let (expanded, ranges) = expand_image_placeholders(&raw, &dims, &cfg, sp)?;
        assert_eq!(ranges, vec![(5, 256), (5 + 256 + 3, 16)]);
        assert_eq!(expanded[2], sp.image_token_id);
        assert_eq!(expanded[3], sp.video_end_token_id);
        let (again, ranges2) = expand_image_placeholders(&expanded, &dims, &cfg, sp)?;
        assert_eq!(again, expanded);
        assert_eq!(ranges2, ranges);
        Ok(())
    }

    #[test]
    fn downsample_fused_gemm_matches_conv2d() -> Result<()> {
        let dev = Device::Cpu;
        let (tokens, hidden, out_dim, ms) = (5usize, 16usize, 24usize, 2usize);
        let x = Tensor::randn(0f32, 1.0, (tokens * ms * ms, hidden), &dev)?;
        let w = Tensor::randn(0f32, 0.2, (out_dim, hidden, ms, ms), &dev)?;
        let b = Tensor::randn(0f32, 0.1, out_dim, &dev)?;

        let conv = candle_nn::Conv2d::new(
            w.clone(),
            Some(b.clone()),
            Conv2dConfig {
                stride: ms,
                ..Default::default()
            },
        );
        let expected = conv
            .forward(&x.reshape((tokens, ms, ms, hidden))?.permute((0, 3, 1, 2))?)?
            .reshape((tokens, out_dim))?;

        let fused_w = w
            .permute((0, 2, 3, 1))?
            .reshape((out_dim, ms * ms * hidden))?
            .contiguous()?;
        let fused =
            Linear::new(fused_w, Some(b)).forward(&x.reshape((tokens, ms * ms * hidden))?)?;

        let max_diff = (&expected - &fused)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
        Ok(())
    }

    fn tiny_vision_config() -> Glm5NextVisionConfig {
        Glm5NextVisionConfig {
            depth: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4,
            attention_bias: true,
            in_channels: 3,
            image_size: 56,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 48,
            projection_intermediate_size: 96,
            rms_norm_eps: 1e-5,
            swiglu_limit: 10.0,
            hidden_act: "silu".to_string(),
            rope_parameters: Glm5NextVisionRopeParameters::default(),
        }
    }

    fn build_tiny_weights(
        cfg: &Glm5NextVisionConfig,
        dev: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut m = HashMap::new();
        let mut put = |name: &str, shape: &[usize], scale: f32| -> Result<()> {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + 11) % 97) as f32 / 48.5 - 1.0) * scale)
                .collect();
            m.insert(
                format!("model.visual.{name}"),
                Tensor::from_vec(vals, shape, dev)?,
            );
            Ok(())
        };
        put(
            "patch_embed.proj.weight",
            &[
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ],
            0.05,
        )?;
        put("patch_embed.proj.bias", &[cfg.hidden_size], 0.02)?;
        for i in 0..cfg.depth {
            put(&format!("blocks.{i}.norm1.weight"), &[cfg.hidden_size], 1.0)?;
            put(&format!("blocks.{i}.norm2.weight"), &[cfg.hidden_size], 1.0)?;
            put(
                &format!("blocks.{i}.attn.qkv.weight"),
                &[3 * cfg.hidden_size, cfg.hidden_size],
                0.1,
            )?;
            put(
                &format!("blocks.{i}.attn.qkv.bias"),
                &[3 * cfg.hidden_size],
                0.02,
            )?;
            put(
                &format!("blocks.{i}.attn.proj.weight"),
                &[cfg.hidden_size, cfg.hidden_size],
                0.1,
            )?;
            put(
                &format!("blocks.{i}.attn.proj.bias"),
                &[cfg.hidden_size],
                0.02,
            )?;
            put(
                &format!("blocks.{i}.attn.q_norm.weight"),
                &[cfg.head_dim()],
                1.0,
            )?;
            put(
                &format!("blocks.{i}.attn.k_norm.weight"),
                &[cfg.head_dim()],
                1.0,
            )?;
            put(
                &format!("blocks.{i}.mlp.gate_proj.weight"),
                &[cfg.intermediate_size, cfg.hidden_size],
                0.1,
            )?;
            put(
                &format!("blocks.{i}.mlp.gate_proj.bias"),
                &[cfg.intermediate_size],
                0.02,
            )?;
            put(
                &format!("blocks.{i}.mlp.up_proj.weight"),
                &[cfg.intermediate_size, cfg.hidden_size],
                0.1,
            )?;
            put(
                &format!("blocks.{i}.mlp.up_proj.bias"),
                &[cfg.intermediate_size],
                0.02,
            )?;
            put(
                &format!("blocks.{i}.mlp.down_proj.weight"),
                &[cfg.hidden_size, cfg.intermediate_size],
                0.1,
            )?;
            put(
                &format!("blocks.{i}.mlp.down_proj.bias"),
                &[cfg.hidden_size],
                0.02,
            )?;
        }
        put("post_layernorm.weight", &[cfg.hidden_size], 1.0)?;
        put(
            "downsample.weight",
            &[
                cfg.out_hidden_size,
                cfg.hidden_size,
                cfg.spatial_merge_size,
                cfg.spatial_merge_size,
            ],
            0.1,
        )?;
        put("downsample.bias", &[cfg.out_hidden_size], 0.02)?;
        put(
            "merger.proj.weight",
            &[cfg.out_hidden_size, cfg.out_hidden_size],
            0.1,
        )?;
        put(
            "merger.post_projection_norm.weight",
            &[cfg.out_hidden_size],
            1.0,
        )?;
        put(
            "merger.post_projection_norm.bias",
            &[cfg.out_hidden_size],
            0.01,
        )?;
        put(
            "merger.gate_proj.weight",
            &[cfg.projection_intermediate_size, cfg.out_hidden_size],
            0.1,
        )?;
        put(
            "merger.up_proj.weight",
            &[cfg.projection_intermediate_size, cfg.out_hidden_size],
            0.1,
        )?;
        put(
            "merger.down_proj.weight",
            &[cfg.out_hidden_size, cfg.projection_intermediate_size],
            0.1,
        )?;
        Ok(m)
    }

    #[test]
    fn vision_tower_tp4_matches_tp1_when_reduced() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_vision_config();
        cfg.validate(cfg.out_hidden_size)?;
        let weights = build_tiny_weights(&cfg, &dev)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(weights, DType::F32, dev.clone());
        let visual_vb = vb.pp("model").pp("visual");

        let single = Glm5NextVisionTower::load_with_tp(
            &cfg,
            visual_vb.clone(),
            VisionTp {
                rank: 0,
                world_size: 1,
            },
            None,
        )?;

        let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let prepared = PreparedImages {
            pixel_values: Tensor::randn(0f32, 0.5, (20, patch_dim), &dev)?,
            grids_hw: vec![(4, 4), (2, 2)],
        };
        let out_tp1 = single.forward(&prepared)?;
        assert_eq!(out_tp1.dims(), &[5, cfg.out_hidden_size]);

        // Verify per-layer TP4 sharding (attn, block MLP, merger SwiGLU) sums identically to TP1.
        let ranks: Vec<Glm5NextVisionTower> = (0..4)
            .map(|rank| {
                Glm5NextVisionTower::load_with_tp(
                    &cfg,
                    visual_vb.clone(),
                    VisionTp {
                        rank,
                        world_size: 4,
                    },
                    None,
                )
            })
            .collect::<Result<_>>()?;

        let seg_lens = [16usize, 4usize];
        let mut xs = single.patch_embed.forward(&prepared.pixel_values)?;
        let (cos, sin) = single.rotary_pos_emb.forward(&prepared.grids_hw, &dev)?;
        for b_idx in 0..cfg.depth {
            let norm1 = single.blocks[b_idx].norm1.forward(&xs)?;
            let mut attn_sum = Tensor::zeros_like(&xs)?;
            for r in &ranks {
                let part = r.blocks[b_idx]
                    .attn
                    .forward(&norm1, &seg_lens, &cos, &sin)?;
                let part_no_bias =
                    part.broadcast_sub(r.blocks[b_idx].attn.proj_bias.as_ref().unwrap())?;
                attn_sum = (&attn_sum + part_no_bias)?;
            }
            attn_sum =
                attn_sum.broadcast_add(single.blocks[b_idx].attn.proj_bias.as_ref().unwrap())?;
            xs = (&xs + attn_sum)?;

            let norm2 = single.blocks[b_idx].norm2.forward(&xs)?;
            let mut mlp_sum = Tensor::zeros_like(&xs)?;
            for r in &ranks {
                let part = r.blocks[b_idx].mlp.forward(&norm2)?;
                let part_no_bias =
                    part.broadcast_sub(r.blocks[b_idx].mlp.down_bias.as_ref().unwrap())?;
                mlp_sum = (&mlp_sum + part_no_bias)?;
            }
            mlp_sum =
                mlp_sum.broadcast_add(single.blocks[b_idx].mlp.down_bias.as_ref().unwrap())?;
            xs = (&xs + mlp_sum)?;
        }
        let xs = single.post_layernorm.forward(&xs)?;
        let down = single
            .downsample
            .forward(&xs.reshape((5, 4 * cfg.hidden_size))?)?;
        let mut merger_sum = Tensor::zeros((5, cfg.out_hidden_size), DType::F32, &dev)?;
        for r in &ranks {
            merger_sum = (&merger_sum + r.merger.forward(&down)?)?;
        }

        let max_diff = (&out_tp1 - &merger_sum)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff < 1e-5, "TP4 vs TP1 max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn checkpoint_vision_tower_matches_hf_reference_when_env_set() -> anyhow::Result<()> {
        let Ok(model_dir) = std::env::var("GLM53_VISION_REF_DIR") else {
            return Ok(());
        };
        let img_path = std::env::var("GLM53_VISION_REF_PNG")
            .unwrap_or_else(|_| "/tmp/glm53_vision_parity.png".to_string());
        let ref_path = std::env::var("GLM53_VISION_REF_ST")
            .unwrap_or_else(|_| "/tmp/glm53_vision_ref.safetensors".to_string());

        let dir = Path::new(&model_dir);
        let hf = crate::models::glm5_next::config::Glm5NextHfConfig::from_file(
            &dir.join("config.json"),
        )?;
        let vcfg = hf.vision.as_ref().context("missing vision_config")?;
        let proc_cfg = Glm5NextImageProcessorConfig::from_checkpoint_dir(dir, Some(vcfg))?;
        let ckpt = crate::models::glm5_next::hf_weights::Glm5NextHfCheckpoint::open(dir)?;

        let dev = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        let act_dtype = if dev.is_cuda() {
            DType::F16
        } else {
            DType::F32
        };
        let vb = ckpt
            .vision_var_builder(act_dtype, &dev)?
            .context("no vision weights in checkpoint")?;
        let comm = Arc::new(Comm::from_device(mistralrs_quant::Id::new(), &dev, 0, 1)?);
        let tower = Glm5NextVisionTower::load(vcfg, vb.pp("model").pp("visual"), &comm)?;

        let img = image::open(&img_path)?;
        let t_prep = std::time::Instant::now();
        let prepared = preprocess_images(
            std::slice::from_ref(&img),
            &proc_cfg,
            DType::F32,
            &Device::Cpu,
        )?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

        let ref_tensors = candle_core::safetensors::load(&ref_path, &Device::Cpu)?;
        let ref_pv = ref_tensors
            .get("pixel_values")
            .context("missing pixel_values")?;
        let pv_max_diff = (&prepared.pixel_values - ref_pv)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            pv_max_diff < 1e-6,
            "pixel_values mismatch vs Pillow reference: max_diff={pv_max_diff}"
        );

        let _ = tower.encode_images(std::slice::from_ref(&img), &proc_cfg)?;
        dev.synchronize()?;
        let t_enc = std::time::Instant::now();
        let out = tower.encode_images(std::slice::from_ref(&img), &proc_cfg)?;
        dev.synchronize()?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let out_cpu = out
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?;
        let ref_f32 = ref_tensors
            .get("out_f32")
            .context("missing out_f32")?
            .to_dtype(DType::F32)?
            .flatten_all()?;
        let ref_f16 = ref_tensors
            .get("out_f16")
            .context("missing out_f16")?
            .to_dtype(DType::F32)?
            .flatten_all()?;

        let dot = (&out_cpu * &ref_f32)?.sum_all()?.to_scalar::<f32>()?;
        let n_out = out_cpu.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let n_ref = ref_f32.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let cos_f32 = dot / (n_out * n_ref);

        let dot16 = (&out_cpu * &ref_f16)?.sum_all()?.to_scalar::<f32>()?;
        let n_ref16 = ref_f16.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let cos_f16 = dot16 / (n_out * n_ref16);
        let max_diff_f16 = (&out_cpu - &ref_f16)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;

        eprintln!(
            "[VISION PARITY] pv_max_diff={pv_max_diff:.3e} cos_vs_f32={cos_f32:.6} cos_vs_f16={cos_f16:.6} max_diff_vs_f16={max_diff_f16:.4e} prep_ms={prep_ms:.2} total_encode_ms={enc_ms:.2}"
        );
        if act_dtype == DType::F32 {
            assert!(
                cos_f32 > 0.999999,
                "FP32 cosine vs PyTorch FP32 too low: {cos_f32}"
            );
        } else {
            assert!(
                cos_f32 > 0.9998,
                "FP16 cosine vs PyTorch FP32 too low: {cos_f32}"
            );
            assert!(
                cos_f16 > 0.99985 && max_diff_f16 < 1e-2,
                "FP16 parity vs PyTorch FP16 out of bounds: cos={cos_f16}, max_diff={max_diff_f16}"
            );
        }
        Ok(())
    }
}
