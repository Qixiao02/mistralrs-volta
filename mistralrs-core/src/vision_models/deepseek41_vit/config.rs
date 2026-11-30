use candle_core::{bail, quantized::gguf_file::Value, Error, Result};
use mistralrs_quant::GgufArchive;

use super::image_processor::ImageProcessorConfig;

pub const GGUF_ARCHITECTURE: &str = "clip";
pub const GGUF_PROJECTOR_TYPE: &str = "deepseek4v";
pub const IN_CHANNELS: usize = 3;
pub const DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const DEFAULT_NORM_EPS: f64 = 1e-6;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 1024;
/// The processor hardcodes (x - 0.5) / 0.5; the file must agree.
const IMAGE_MEAN_STD: f32 = 0.5;

const KEY_ARCHITECTURE: &str = "general.architecture";
const KEY_PROJECTOR_TYPE: &str = "clip.projector_type";
const KEY_HIDDEN: &str = "clip.vision.embedding_length";
const KEY_FFN: &str = "clip.vision.feed_forward_length";
const KEY_LAYERS: &str = "clip.vision.block_count";
const KEY_HEADS: &str = "clip.vision.attention.head_count";
const KEY_PATCH: &str = "clip.vision.patch_size";
const KEY_LLM_DIM: &str = "clip.vision.projection_dim";
const KEY_DOWNSAMPLE: &str = "clip.vision.projector.scale_factor";
const KEY_EPS: &str = "clip.vision.attention.layer_norm_epsilon";
const KEY_MIN_PIXELS: &str = "clip.vision.image_min_pixels";
const KEY_IMAGE_MEAN: &str = "clip.vision.image_mean";
const KEY_IMAGE_STD: &str = "clip.vision.image_std";

#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekVitConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub llm_hidden_size: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<usize>,
}

impl DeepSeekVitConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn patch_len(&self) -> usize {
        IN_CHANNELS * self.patch_size * self.patch_size
    }

    pub fn aligner_in_dim(&self) -> usize {
        self.hidden_size * self.downsample_ratio * self.downsample_ratio
    }

    pub fn image_processor(&self) -> ImageProcessorConfig {
        ImageProcessorConfig {
            patch_size: self.patch_size,
            downsample_ratio: self.downsample_ratio,
            max_image_tokens: self.max_image_tokens,
            min_pixels: self.min_pixels,
            max_wh_ratio: self.max_wh_ratio,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            bail!(
                "ViT hidden size {} is not a multiple of {} heads",
                self.hidden_size,
                self.num_heads
            );
        }
        // 2D rope gives the row axis half the rotated pairs and the column axis the other half
        if !self.head_dim().is_multiple_of(4) {
            bail!("ViT head dim {} must be a multiple of 4", self.head_dim());
        }
        if self.num_layers == 0 || self.patch_size == 0 || self.downsample_ratio == 0 {
            bail!("ViT layers, patch size and downsample ratio must be positive");
        }
        Ok(())
    }

    pub fn from_gguf(archive: &GgufArchive) -> Result<Self> {
        let architecture = metadata_string(archive, KEY_ARCHITECTURE)?;
        if architecture != GGUF_ARCHITECTURE {
            bail!("mmproj architecture is `{architecture}`, expected `{GGUF_ARCHITECTURE}`");
        }
        let projector = metadata_string(archive, KEY_PROJECTOR_TYPE)?;
        if projector != GGUF_PROJECTOR_TYPE {
            bail!("mmproj projector type is `{projector}`, expected `{GGUF_PROJECTOR_TYPE}`");
        }
        for key in [KEY_IMAGE_MEAN, KEY_IMAGE_STD] {
            let values = metadata_f32_array(archive, key)?;
            if values.iter().any(|v| *v != IMAGE_MEAN_STD) {
                bail!("mmproj `{key}` is {values:?}, the preprocessing assumes {IMAGE_MEAN_STD}");
            }
        }
        let norm_eps = match archive.metadata_value(KEY_EPS) {
            Some(Value::F32(v)) => *v as f64,
            Some(Value::F64(v)) => *v,
            Some(other) => bail!("mmproj `{KEY_EPS}` must be a float, got {other:?}"),
            None => DEFAULT_NORM_EPS,
        };
        let cfg = Self {
            hidden_size: metadata_usize(archive, KEY_HIDDEN)?,
            num_heads: metadata_usize(archive, KEY_HEADS)?,
            intermediate_size: metadata_usize(archive, KEY_FFN)?,
            num_layers: metadata_usize(archive, KEY_LAYERS)?,
            patch_size: metadata_usize(archive, KEY_PATCH)?,
            downsample_ratio: metadata_usize(archive, KEY_DOWNSAMPLE)?,
            llm_hidden_size: metadata_usize(archive, KEY_LLM_DIM)?,
            rope_theta: DEFAULT_ROPE_THETA,
            norm_eps,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            min_pixels: metadata_usize(archive, KEY_MIN_PIXELS)?,
            max_wh_ratio: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn metadata_usize(archive: &GgufArchive, key: &str) -> Result<usize> {
    let value = archive
        .metadata_value(key)
        .ok_or_else(|| Error::msg(format!("mmproj metadata is missing `{key}`")))?;
    usize::try_from(value.to_u64()?)
        .map_err(|_| Error::msg(format!("mmproj `{key}` overflows usize")))
}

fn metadata_string(archive: &GgufArchive, key: &str) -> Result<String> {
    let value = archive
        .metadata_value(key)
        .ok_or_else(|| Error::msg(format!("mmproj metadata is missing `{key}`")))?;
    Ok(value.to_string()?.clone())
}

fn metadata_f32_array(archive: &GgufArchive, key: &str) -> Result<Vec<f32>> {
    let value = archive
        .metadata_value(key)
        .ok_or_else(|| Error::msg(format!("mmproj metadata is missing `{key}`")))?;
    value.to_vec()?.iter().map(Value::to_f32).collect()
}
