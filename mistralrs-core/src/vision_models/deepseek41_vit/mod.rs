//! DeepSeek-V4.1-Flash vision input: preprocessing, the ViT with its 3x3 aligner, and image span embeddings.
//! Weights are loaded from the mmproj GGUF checkpoint.

mod config;
mod image_processor;
mod model;
mod resample;
mod span;
mod weights;

pub use config::{
    DeepSeekVitConfig, DEFAULT_MAX_IMAGE_TOKENS, DEFAULT_NORM_EPS, DEFAULT_ROPE_THETA,
    GGUF_ARCHITECTURE, GGUF_PROJECTOR_TYPE, IN_CHANNELS,
};
pub use image_processor::{
    decode_rgb, plan_image, prepare_image, ImagePlan, ImageProcessorConfig, ImageTokenKind,
    PreparedImage, RgbView, TokenLayout, PAD_VALUE,
};
pub use model::{ActivationTrace, DeepSeekVit, VitPrecision};
pub(crate) use resample::resize_bicubic;
pub use span::{expand_image_placeholders, ExpandedPrompt, ImageSpan, IMAGE_TOKEN_ID};
pub use weights::{vision_bindings, LoadReport, TensorStat, IMAGE_END, IMAGE_NEWLINE, IMAGE_START};
