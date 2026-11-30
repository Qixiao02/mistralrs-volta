//! Port of the official `image_processor.py`: resize plan, ViT patches, and the image token span layout.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle_core::{bail, Device, Result, Tensor};
use half::bf16;

use super::{config::IN_CHANNELS, resample::resize_bicubic};

pub const PAD_VALUE: u8 = 127;
const RGB: usize = IN_CHANNELS;
const U8_SCALE: f32 = 255.0;
const NORM_MEAN: f32 = 0.5;
const NORM_STD: f32 = 0.5;
const CENTERING: f64 = 0.5;
/// Delimiter tokens around the rows of image tokens: Start and End.
const SPAN_DELIMITERS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageProcessorConfig {
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<usize>,
}

/// Row-major interleaved RGB, 8 bits per channel.
#[derive(Clone, Copy, Debug)]
pub struct RgbView<'a> {
    pub width: usize,
    pub height: usize,
    pub data: &'a [u8],
}

impl<'a> RgbView<'a> {
    pub fn new(width: usize, height: usize, data: &'a [u8]) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("image is {width}x{height}");
        }
        if data.len() != width * height * RGB {
            bail!(
                "{} bytes do not fill a {width}x{height} RGB image",
                data.len()
            );
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}

impl<'a> From<&'a image::RgbImage> for RgbView<'a> {
    fn from(image: &'a image::RgbImage) -> Self {
        Self {
            width: image.width() as usize,
            height: image.height() as usize,
            data: image.as_raw(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTokenKind {
    Start,
    Image,
    NewLine,
    End,
}

/// The aligner grid: `rows` x `cols` image tokens, one new-line token after each row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenLayout {
    pub rows: usize,
    pub cols: usize,
}

impl TokenLayout {
    pub fn n_tokens(&self) -> usize {
        self.rows * (self.cols + 1) + SPAN_DELIMITERS
    }

    /// Positions that take an aligner row.
    pub fn n_embeddings(&self) -> usize {
        self.rows * self.cols
    }

    pub fn kind(&self, index: usize) -> Option<ImageTokenKind> {
        let total = self.n_tokens();
        if index >= total {
            return None;
        }
        Some(if index == 0 {
            ImageTokenKind::Start
        } else if index == total - 1 {
            ImageTokenKind::End
        } else if (index - 1) % (self.cols + 1) == self.cols {
            ImageTokenKind::NewLine
        } else {
            ImageTokenKind::Image
        })
    }

    pub fn kinds(&self) -> impl Iterator<Item = ImageTokenKind> + '_ {
        (0..self.n_tokens()).map(|i| self.kind(i).expect("index below n_tokens"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub resized_height: usize,
    pub resized_width: usize,
    pub layout: TokenLayout,
}

impl ImagePlan {
    pub fn n_vit_h(&self, cfg: &ImageProcessorConfig) -> usize {
        self.resized_height / cfg.patch_size
    }

    pub fn n_vit_w(&self, cfg: &ImageProcessorConfig) -> usize {
        self.resized_width / cfg.patch_size
    }
}

#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// `[n_vit_h * n_vit_w, 3, patch, patch]` in bf16, patches in reading order.
    pub patches: Vec<bf16>,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub layout: TokenLayout,
}

impl PreparedImage {
    /// f32 `[n_patches, 3 * patch * patch]`; bf16 values are exact in f32.
    pub fn patches_tensor(&self, device: &Device) -> Result<Tensor> {
        let n = self.n_vit_h * self.n_vit_w;
        let values = self.patches.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
        let width = values.len() / n;
        Tensor::from_vec(values, (n, width), device)
    }
}

fn llm_grid(height: usize, width: usize, cfg: &ImageProcessorConfig) -> TokenLayout {
    TokenLayout {
        rows: (height / cfg.patch_size).div_ceil(cfg.downsample_ratio),
        cols: (width / cfg.patch_size).div_ceil(cfg.downsample_ratio),
    }
}

/// Largest aspect-preserving pixel size (height, width) whose token grid still fits the budget.
fn solve_resize_ratio(height: usize, width: usize, cfg: &ImageProcessorConfig) -> (usize, usize) {
    let patch = cfg.patch_size as f64;
    let cell = cfg.patch_size * cfg.downsample_ratio;
    let budget = cfg.max_image_tokens;
    let r = height as f64 / width as f64;
    let max_w = (((budget - SPAN_DELIMITERS) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    if max_w < 1.0 {
        return ((budget - SPAN_DELIMITERS) / 2 * cell, cell);
    }
    if max_h < 1.0 {
        return (cell, (budget - SPAN_DELIMITERS - 1) * cell);
    }
    let beta = ((max_w.floor() * cell as f64) / width as f64)
        .min((max_h.floor() * cell as f64) / height as f64);
    (
        ((height as f64 * beta / patch).floor() as usize) * cfg.patch_size,
        ((width as f64 * beta / patch).floor() as usize) * cfg.patch_size,
    )
}

fn safe_resize(
    height: usize,
    width: usize,
    best_height: usize,
    best_width: usize,
    cfg: &ImageProcessorConfig,
) -> Result<ImagePlan> {
    let (mut best_height, mut best_width) = (best_height, best_width);
    let mut layout = llm_grid(best_height, best_width, cfg);
    if layout.n_tokens() > cfg.max_image_tokens {
        (best_height, best_width) = solve_resize_ratio(height, width, cfg);
        layout = llm_grid(best_height, best_width, cfg);
        if layout.n_tokens() > cfg.max_image_tokens {
            bail!(
                "a {width}x{height} image needs {} tokens after resizing, the budget is {}",
                layout.n_tokens(),
                cfg.max_image_tokens
            );
        }
    }
    if best_height == 0 || best_width == 0 {
        bail!("a {width}x{height} image resizes to {best_width}x{best_height}");
    }
    Ok(ImagePlan {
        resized_height: best_height,
        resized_width: best_width,
        layout,
    })
}

/// Resize plan for an image of this size; a pure function of its arguments.
pub fn plan_image(width: usize, height: usize, cfg: &ImageProcessorConfig) -> Result<ImagePlan> {
    if width == 0 || height == 0 {
        bail!("image is {width}x{height}");
    }
    if cfg.patch_size == 0 || cfg.downsample_ratio == 0 || cfg.max_image_tokens <= SPAN_DELIMITERS {
        bail!("image processor config {cfg:?} cannot hold an image span");
    }
    let patch = cfg.patch_size;
    let (mut width, mut height) = (width, height);
    if let Some(ratio) = cfg.max_wh_ratio {
        if width > height * ratio {
            width = height * ratio;
        }
    }
    if width * height < cfg.min_pixels {
        // powf, not sqrt: the official code writes `** 0.5` and the two can differ in the last bit
        let ratio = (cfg.min_pixels as f64 / (width * height) as f64).powf(0.5);
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let best_width = width.div_ceil(patch) * patch;
    let best_height = height.div_ceil(patch) * patch;
    safe_resize(height, width, best_height, best_width, cfg)
}

/// `ImageOps.pad(image, (width, height), color=(127, 127, 127))` with centered placement.
fn pad_to(src: &RgbView<'_>, canvas_w: usize, canvas_h: usize) -> Result<Vec<u8>> {
    let (mut fit_w, mut fit_h) = (canvas_w, canvas_h);
    let image_ratio = src.width as f64 / src.height as f64;
    let canvas_ratio = canvas_w as f64 / canvas_h as f64;
    if image_ratio != canvas_ratio {
        if image_ratio > canvas_ratio {
            fit_h =
                (src.height as f64 / src.width as f64 * canvas_w as f64).round_ties_even() as usize;
        } else {
            fit_w =
                (src.width as f64 / src.height as f64 * canvas_h as f64).round_ties_even() as usize;
        }
    }
    if fit_w == 0 || fit_h == 0 {
        bail!(
            "a {}x{} image does not fit a {canvas_w}x{canvas_h} canvas",
            src.width,
            src.height
        );
    }
    let resized = resize_bicubic(src, fit_w, fit_h);
    if (fit_w, fit_h) == (canvas_w, canvas_h) {
        return Ok(resized);
    }
    let mut canvas = vec![PAD_VALUE; canvas_w * canvas_h * RGB];
    let (offset_x, offset_y) = if fit_w != canvas_w {
        let slack = canvas_w as f64 - fit_w as f64;
        ((slack * CENTERING).round_ties_even() as usize, 0)
    } else {
        let slack = canvas_h as f64 - fit_h as f64;
        (0, (slack * CENTERING).round_ties_even() as usize)
    };
    for y in 0..fit_h {
        let from = y * fit_w * RGB;
        let to = ((y + offset_y) * canvas_w + offset_x) * RGB;
        canvas[to..to + fit_w * RGB].copy_from_slice(&resized[from..from + fit_w * RGB]);
    }
    Ok(canvas)
}

fn normalize_lut() -> [bf16; 256] {
    std::array::from_fn(|v| bf16::from_f32(((v as f32 / U8_SCALE) - NORM_MEAN) / NORM_STD))
}

/// Resize or pad to the planned size, normalize to bf16 and cut into ViT patches.
pub fn prepare_image(image: &RgbView<'_>, cfg: &ImageProcessorConfig) -> Result<PreparedImage> {
    let plan = plan_image(image.width, image.height, cfg)?;
    let (width, height) = (plan.resized_width, plan.resized_height);
    let wide_resize = cfg
        .max_wh_ratio
        .is_some_and(|ratio| image.width >= ratio * image.height);
    let canvas = if wide_resize {
        resize_bicubic(image, width, height)
    } else {
        pad_to(image, width, height)?
    };
    let patch = cfg.patch_size;
    let (n_vit_h, n_vit_w) = (height / patch, width / patch);
    let lut = normalize_lut();
    let mut patches = Vec::with_capacity(n_vit_h * n_vit_w * RGB * patch * patch);
    for patch_row in 0..n_vit_h {
        for patch_col in 0..n_vit_w {
            for channel in 0..RGB {
                for y in 0..patch {
                    let row = (patch_row * patch + y) * width + patch_col * patch;
                    patches.extend(
                        (0..patch).map(|x| lut[canvas[(row + x) * RGB + channel] as usize]),
                    );
                }
            }
        }
    }
    Ok(PreparedImage {
        patches,
        n_vit_h,
        n_vit_w,
        layout: plan.layout,
    })
}

/// Decodes an encoded image file to 8-bit RGB the way `Image.open(...).convert("RGB")` does (alpha is dropped).
pub fn decode_rgb(bytes: &[u8]) -> Result<image::RgbImage> {
    image::load_from_memory(bytes)
        .map(|decoded| decoded.to_rgb8())
        .map_err(candle_core::Error::wrap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    const PLAN_CASES: &str =
        include_str!("../../../tests/fixtures/deepseek41/vision/plan_cases.json");
    const RESAMPLE_CASES: &str =
        include_str!("../../../tests/fixtures/deepseek41/vision/resample_cases.json");
    const PREPROCESS_CASES: &str =
        include_str!("../../../tests/fixtures/deepseek41/vision/preprocess_cases.json");

    const HASH_MUL_A: u32 = 2_654_435_761;
    const HASH_MUL_B: u32 = 2_246_822_519;

    pub(crate) fn official_config(max_wh_ratio: Option<usize>) -> ImageProcessorConfig {
        ImageProcessorConfig {
            patch_size: 14,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio,
        }
    }

    pub(crate) fn hash_pixels(width: usize, height: usize, seed: u32) -> Vec<u8> {
        (0..width * height * RGB)
            .map(|i| {
                let mut x = (i as u32).wrapping_mul(HASH_MUL_A).wrapping_add(seed);
                x ^= x >> 15;
                x = x.wrapping_mul(HASH_MUL_B);
                x ^= x >> 13;
                (x & 0xff) as u8
            })
            .collect()
    }

    fn sha_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    #[derive(Deserialize)]
    struct PlanCase {
        w: usize,
        h: usize,
        rows: usize,
        cols: usize,
        best_h: usize,
        best_w: usize,
        max_wh_ratio: Option<usize>,
    }

    #[test]
    fn plans_match_the_official_processor() {
        let cases: Vec<PlanCase> = serde_json::from_str(PLAN_CASES).unwrap();
        assert!(cases.len() > 500);
        for case in &cases {
            let plan = plan_image(case.w, case.h, &official_config(case.max_wh_ratio)).unwrap();
            let got = (
                plan.layout.rows,
                plan.layout.cols,
                plan.resized_height,
                plan.resized_width,
            );
            assert_eq!(
                got,
                (case.rows, case.cols, case.best_h, case.best_w),
                "{}x{} ratio {:?}",
                case.w,
                case.h,
                case.max_wh_ratio
            );
            assert!(plan.layout.n_tokens() <= 1024);
        }
    }

    #[test]
    fn token_layout_counts_and_kinds() {
        let layout = TokenLayout { rows: 2, cols: 3 };
        assert_eq!(layout.n_tokens(), 10);
        assert_eq!(layout.n_embeddings(), 6);
        use ImageTokenKind::*;
        let kinds = layout.kinds().collect::<Vec<_>>();
        assert_eq!(
            kinds,
            [Start, Image, Image, Image, NewLine, Image, Image, Image, NewLine, End]
        );
        assert_eq!(layout.kind(10), None);
        assert_eq!(kinds.iter().filter(|k| **k == Image).count(), 6);
    }

    #[derive(Deserialize)]
    struct ResizeCase {
        w: usize,
        h: usize,
        seed: u32,
        out_w: usize,
        out_h: usize,
        sha256: String,
    }

    #[derive(Deserialize)]
    struct PadCase {
        w: usize,
        h: usize,
        seed: u32,
        canvas_w: usize,
        canvas_h: usize,
        sha256: String,
    }

    #[derive(Deserialize)]
    struct ResampleCases {
        resize: Vec<ResizeCase>,
        pad: Vec<PadCase>,
    }

    #[test]
    fn bicubic_resize_matches_pillow_bytes() {
        let cases: ResampleCases = serde_json::from_str(RESAMPLE_CASES).unwrap();
        for case in &cases.resize {
            let pixels = hash_pixels(case.w, case.h, case.seed);
            let view = RgbView::new(case.w, case.h, &pixels).unwrap();
            let out = resize_bicubic(&view, case.out_w, case.out_h);
            assert_eq!(
                sha_hex(&out),
                case.sha256,
                "{}x{} -> {}x{}",
                case.w,
                case.h,
                case.out_w,
                case.out_h
            );
        }
    }

    #[test]
    fn pad_matches_pillow_bytes() {
        let cases: ResampleCases = serde_json::from_str(RESAMPLE_CASES).unwrap();
        for case in &cases.pad {
            let pixels = hash_pixels(case.w, case.h, case.seed);
            let view = RgbView::new(case.w, case.h, &pixels).unwrap();
            let out = pad_to(&view, case.canvas_w, case.canvas_h).unwrap();
            assert_eq!(
                sha_hex(&out),
                case.sha256,
                "{}x{} on {}x{}",
                case.w,
                case.h,
                case.canvas_w,
                case.canvas_h
            );
        }
    }

    #[derive(Deserialize)]
    struct PreprocessCase {
        w: usize,
        h: usize,
        seed: u32,
        max_wh_ratio: Option<usize>,
        n_vit_h: usize,
        n_vit_w: usize,
        rows: usize,
        cols: usize,
        n_patches: usize,
        sha256: String,
    }

    #[test]
    fn patches_match_the_official_processor_bits() {
        let cases: Vec<PreprocessCase> = serde_json::from_str(PREPROCESS_CASES).unwrap();
        for case in &cases {
            let pixels = hash_pixels(case.w, case.h, case.seed);
            let view = RgbView::new(case.w, case.h, &pixels).unwrap();
            let prepared = prepare_image(&view, &official_config(case.max_wh_ratio)).unwrap();
            let label = format!("{}x{} ratio {:?}", case.w, case.h, case.max_wh_ratio);
            assert_eq!(
                (prepared.n_vit_h, prepared.n_vit_w),
                (case.n_vit_h, case.n_vit_w),
                "{label}"
            );
            assert_eq!(
                (prepared.layout.rows, prepared.layout.cols),
                (case.rows, case.cols),
                "{label}"
            );
            assert_eq!(
                prepared.n_vit_h * prepared.n_vit_w,
                case.n_patches,
                "{label}"
            );
            let bytes = prepared
                .patches
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(sha_hex(&bytes), case.sha256, "{label}");
        }
    }

    #[test]
    fn degenerate_inputs_are_errors() {
        let cfg = official_config(None);
        assert!(plan_image(0, 10, &cfg).is_err());
        assert!(RgbView::new(2, 2, &[0; 11]).is_err());
        let no_room = ImageProcessorConfig {
            max_image_tokens: SPAN_DELIMITERS,
            ..cfg
        };
        assert!(plan_image(100, 100, &no_room).is_err());
    }
}
