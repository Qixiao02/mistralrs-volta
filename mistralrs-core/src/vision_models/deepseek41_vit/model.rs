//! ViT blocks (2D RoPE, bidirectional attention) and the 3x3 unshuffle aligner; the residual stream is always f32.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{fmt, str::FromStr, sync::Arc};

use candle_core::{bail, DType, Device, Error, Result, Tensor};
use candle_nn::{ops, rotary_emb};
use mistralrs_quant::{GgufArchive, GgufWeightSource, ShardedVarBuilder};

use crate::{
    attention::{AttentionMask, Sdpa, SdpaParams},
    pipeline::text_models_inputs_processor::FlashParams,
};

use super::{
    config::DeepSeekVitConfig,
    image_processor::{ImageTokenKind, PreparedImage, TokenLayout},
    weights::{
        fetch, max_abs_of, vision_bindings, LoadReport, IMAGE_END, IMAGE_NEWLINE, IMAGE_START,
    },
};

/// 16 heads x 256 rows x n keys of f32 scores stays small when no fused kernel is available.
const EAGER_QUERY_BLOCK_ROWS: usize = 256;

/// `F32` matches the f32 reference to about 1e-4; `F16` is faster and about 1% off (see VISION-NOTES.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VitPrecision {
    #[default]
    F32,
    F16,
}

impl VitPrecision {
    pub const fn gemm_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
        }
    }
}

impl FromStr for VitPrecision {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            other => bail!("unknown ViT precision `{other}`, expected f32 or f16"),
        }
    }
}

impl fmt::Display for VitPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        })
    }
}

/// Largest absolute residual-stream value after each block, for sizing f16 headroom.
#[derive(Clone, Debug, Default)]
pub struct ActivationTrace {
    pub block_max_abs: Vec<f32>,
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
}

/// Rotation angles `[n_h * n_w, head_dim / 2]`: the first half of the pairs follows the row, the second the column.
fn rope_angles(cfg: &DeepSeekVitConfig, n_h: usize, n_w: usize) -> Vec<f64> {
    let rope_dim = cfg.head_dim() / 2;
    let freqs = rope_dim / 2;
    let inv_freq = (0..freqs)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / rope_dim as f64))
        .collect::<Vec<_>>();
    let mut angles = Vec::with_capacity(n_h * n_w * rope_dim);
    for row in 0..n_h {
        for col in 0..n_w {
            angles.extend(inv_freq.iter().map(|f| row as f64 * f));
            angles.extend(inv_freq.iter().map(|f| col as f64 * f));
        }
    }
    angles
}

impl Rope {
    fn new(cfg: &DeepSeekVitConfig, n_h: usize, n_w: usize, device: &Device) -> Result<Self> {
        let angles = rope_angles(cfg, n_h, n_w);
        let shape = (n_h * n_w, cfg.head_dim() / 2);
        let cos = angles.iter().map(|a| a.cos() as f32).collect::<Vec<_>>();
        let sin = angles.iter().map(|a| a.sin() as f32).collect::<Vec<_>>();
        Ok(Self {
            cos: Tensor::from_vec(cos, shape, device)?,
            sin: Tensor::from_vec(sin, shape, device)?,
        })
    }
}

/// Whether `Sdpa` takes a fused non-causal kernel at this dtype, so one query block can span the whole sequence.
fn fused_attention_available(device: &Device, dtype: DType) -> bool {
    if device.is_cpu() {
        return true;
    }
    if dtype == DType::F32 {
        return false;
    }
    #[cfg(all(feature = "v100", target_family = "unix"))]
    if crate::v100::flash_prefill::enabled_on(device) {
        return true;
    }
    crate::using_flash_attn()
}

/// Bidirectional attention through `Sdpa`'s fused kernels (CPU flash, SM70 flash prefill, flash-attn).
fn fused_attention(q: &Tensor, k: &Tensor, v: &Tensor, head_dim: usize) -> Result<Tensor> {
    let params = SdpaParams {
        n_kv_groups: 1,
        sliding_window: None,
        softcap: None,
        softmax_scale: 1.0 / (head_dim as f32).sqrt(),
        sinks: None,
    };
    // a multi-token query would default to causal
    Sdpa.run_attention(
        q,
        k,
        v,
        &AttentionMask::None,
        Some(&FlashParams::empty(false)),
        &params,
    )
}

/// Query-blocked softmax attention in f32 scores. Each block syncs so the stream-ordered allocator hands its
/// score buffers back instead of growing to the whole card.
fn eager_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let n = q.dim(2)?;
    let key_t = k.transpose(2, 3)?.contiguous()?;
    let mut blocks = Vec::with_capacity(n.div_ceil(EAGER_QUERY_BLOCK_ROWS));
    for offset in (0..n).step_by(EAGER_QUERY_BLOCK_ROWS) {
        let rows = EAGER_QUERY_BLOCK_ROWS.min(n - offset);
        let scores = (q.narrow(2, offset, rows)?.contiguous()?.matmul(&key_t)? * scale)?
            .to_dtype(DType::F32)?;
        let probs = ops::softmax_last_dim(&scores)?.to_dtype(q.dtype())?;
        blocks.push(probs.matmul(v)?);
        q.device().synchronize()?;
    }
    Tensor::cat(&blocks, 2)
}

fn linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    x.matmul(&weight.t()?)
}

struct Block {
    norm1: Tensor,
    norm2: Tensor,
    wqkv: Tensor,
    bqkv: Tensor,
    wo: Tensor,
    bo: Tensor,
    w1: Tensor,
    w2: Tensor,
}

struct BlockContext<'a> {
    cfg: &'a DeepSeekVitConfig,
    rope: &'a Rope,
    gemm: DType,
    fused_attention: bool,
}

impl Block {
    fn load(
        cfg: &DeepSeekVitConfig,
        vb: &ShardedVarBuilder,
        gemm: DType,
        report: &mut LoadReport,
    ) -> Result<Self> {
        let (d, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let attn = vb.pp("attn");
        let mlp = vb.pp("mlp");
        let wqkv = attn.pp("wqkv");
        let wo = attn.pp("wo");
        Ok(Self {
            norm1: fetch(&vb.pp("norm1"), &[d], "weight", DType::F32, report)?,
            norm2: fetch(&vb.pp("norm2"), &[d], "weight", DType::F32, report)?,
            wqkv: fetch(&wqkv, &[3 * d, d], "weight", gemm, report)?,
            bqkv: fetch(&wqkv, &[3 * d], "bias", DType::F32, report)?,
            wo: fetch(&wo, &[d, d], "weight", gemm, report)?,
            bo: fetch(&wo, &[d], "bias", DType::F32, report)?,
            w1: fetch(&mlp.pp("w1"), &[2 * inter, d], "weight", gemm, report)?,
            w2: fetch(&mlp.pp("w2"), &[d, inter], "weight", gemm, report)?,
        })
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, ctx: &BlockContext) -> Result<Tensor> {
        let head_dim = ctx.cfg.head_dim();
        if ctx.fused_attention {
            fused_attention(q, k, v, head_dim)
        } else {
            eager_attention(q, k, v, 1.0 / (head_dim as f64).sqrt())
        }
    }

    fn forward(&self, x: &Tensor, ctx: &BlockContext) -> Result<Tensor> {
        let cfg = ctx.cfg;
        let (n, d) = x.dims2()?;
        let (heads, head_dim) = (cfg.num_heads, cfg.head_dim());
        let eps = cfg.norm_eps as f32;

        let normed = ops::rms_norm(x, &self.norm1, eps)?.to_dtype(ctx.gemm)?;
        let qkv = linear(&normed, &self.wqkv)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.bqkv)?;
        // [n, 3 * d] to [3, heads, n, head_dim]; each of q, k, v is then a contiguous [1, heads, n, head_dim]
        let qkv = qkv
            .reshape((n, 3, heads, head_dim))?
            .permute((1, 2, 0, 3))?
            .contiguous()?;
        let rope = |index: usize| {
            rotary_emb::rope(&qkv.narrow(0, index, 1)?, &ctx.rope.cos, &ctx.rope.sin)
        };
        let q = rope(0)?.to_dtype(ctx.gemm)?;
        let k = rope(1)?.to_dtype(ctx.gemm)?;
        let v = qkv.narrow(0, 2, 1)?.to_dtype(ctx.gemm)?;
        let attended = self
            .attention(&q, &k, &v, ctx)?
            .squeeze(0)?
            .transpose(0, 1)?
            .reshape((n, d))?;
        let projected = linear(&attended, &self.wo)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.bo)?;
        let x = (x + projected)?;

        let normed = ops::rms_norm(&x, &self.norm2, eps)?.to_dtype(ctx.gemm)?;
        let activated = ops::swiglu(&linear(&normed, &self.w1)?)?;
        let mlp = linear(&activated, &self.w2)?.to_dtype(DType::F32)?;
        x + mlp
    }
}

struct Aligner {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    ratio: usize,
    gemm: DType,
}

/// `F.unfold(x, r, stride=r)` of a `[n_h, n_w, c]` grid padded to multiples of `r`: rows are blocks in reading order,
/// columns are `(channel, kh, kw)`.
fn unfold(x: &Tensor, n_h: usize, n_w: usize, ratio: usize) -> Result<Tensor> {
    let channels = x.dim(1)?;
    let pad_h = (ratio - n_h % ratio) % ratio;
    let pad_w = (ratio - n_w % ratio) % ratio;
    x.reshape((n_h, n_w, channels))?
        .pad_with_zeros(0, 0, pad_h)?
        .pad_with_zeros(1, 0, pad_w)?
        .reshape((
            (n_h + pad_h) / ratio,
            ratio,
            (n_w + pad_w) / ratio,
            ratio,
            channels,
        ))?
        .permute((0, 2, 4, 1, 3))?
        .reshape((
            (n_h + pad_h) / ratio * ((n_w + pad_w) / ratio),
            channels * ratio * ratio,
        ))
}

impl Aligner {
    fn load(
        cfg: &DeepSeekVitConfig,
        vb: &ShardedVarBuilder,
        gemm: DType,
        report: &mut LoadReport,
    ) -> Result<Self> {
        let (inner, out) = (cfg.aligner_in_dim(), cfg.llm_hidden_size);
        let (w1, w2) = (vb.pp("w1"), vb.pp("w2"));
        Ok(Self {
            w1: fetch(&w1, &[out, inner], "weight", gemm, report)?,
            b1: fetch(&w1, &[out], "bias", DType::F32, report)?,
            w2: fetch(&w2, &[out, out], "weight", gemm, report)?,
            b2: fetch(&w2, &[out], "bias", DType::F32, report)?,
            ratio: cfg.downsample_ratio,
            gemm,
        })
    }

    fn forward(&self, x: &Tensor, n_h: usize, n_w: usize) -> Result<Tensor> {
        let blocks = unfold(x, n_h, n_w, self.ratio)?.to_dtype(self.gemm)?;
        let hidden = linear(&blocks, &self.w1)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.b1)?
            .gelu_erf()?
            .to_dtype(self.gemm)?;
        linear(&hidden, &self.w2)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.b2)
    }
}

pub struct DeepSeekVit {
    cfg: DeepSeekVitConfig,
    precision: VitPrecision,
    device: Device,
    patch_proj: Tensor,
    patch_bias: Tensor,
    blocks: Vec<Block>,
    final_norm: Tensor,
    aligner: Aligner,
    image_start: Tensor,
    image_end: Tensor,
    image_newline: Tensor,
}

impl DeepSeekVit {
    /// Loads from the mmproj GGUF alone.
    pub fn from_gguf(
        archive: Arc<GgufArchive>,
        device: &Device,
        precision: VitPrecision,
    ) -> Result<(Self, LoadReport)> {
        let cfg = DeepSeekVitConfig::from_gguf(&archive)?;
        let source = Arc::new(GgufWeightSource::new(
            archive,
            &vision_bindings(&cfg),
            DType::F32,
        )?);
        let vb = source.sharded_var_builder(device.clone());
        let mut report = LoadReport::default();
        let model = Self::load(cfg, &vb, precision, &mut report)?;
        tracing::info!("DeepSeek ViT ({precision}) loaded: {}", report.summary());
        Ok((model, report))
    }

    /// `vb` is the model root: it must resolve the names `vision_bindings` lists.
    pub fn load(
        cfg: DeepSeekVitConfig,
        vb: &ShardedVarBuilder,
        precision: VitPrecision,
        report: &mut LoadReport,
    ) -> Result<Self> {
        cfg.validate()?;
        let gemm = precision.gemm_dtype();
        let (d, llm) = (cfg.hidden_size, cfg.llm_hidden_size);
        let vision = vb.pp("vision");
        let patch = vision.pp("patch_embed").pp("proj");
        let patch_proj = fetch(&patch, &[d, cfg.patch_len()], "weight", DType::F32, report)?;
        let patch_bias = fetch(&patch, &[d], "bias", DType::F32, report)?;
        let blocks = (0..cfg.num_layers)
            .map(|i| Block::load(&cfg, &vision.pp("blocks").pp(i), gemm, report))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = fetch(&vision.pp("norm"), &[d], "weight", DType::F32, report)?;
        let aligner = Aligner::load(&cfg, &vb.pp("aligner"), gemm, report)?;
        let device = vb.device().clone();
        Ok(Self {
            image_start: fetch(vb, &[llm], IMAGE_START, DType::F32, report)?,
            image_end: fetch(vb, &[llm], IMAGE_END, DType::F32, report)?,
            image_newline: fetch(vb, &[llm], IMAGE_NEWLINE, DType::F32, report)?,
            cfg,
            precision,
            device,
            patch_proj,
            patch_bias,
            blocks,
            final_norm,
            aligner,
        })
    }

    pub fn config(&self) -> &DeepSeekVitConfig {
        &self.cfg
    }

    pub fn precision(&self) -> VitPrecision {
        self.precision
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn check_grid(&self, patches: &Tensor, n_h: usize, n_w: usize) -> Result<()> {
        let n = n_h * n_w;
        if n == 0 || patches.elem_count() != n * self.cfg.patch_len() {
            bail!(
                "{} patch values do not fill a {n_h}x{n_w} grid of {} values per patch",
                patches.elem_count(),
                self.cfg.patch_len()
            );
        }
        Ok(())
    }

    /// ViT features `[n_h * n_w, hidden]` in f32, after the final norm. `patches` holds `n_h * n_w` patches of
    /// `3 * patch * patch` values in reading order (any float dtype, any shape that flattens to that).
    pub fn encode_vit(&self, patches: &Tensor, n_h: usize, n_w: usize) -> Result<Tensor> {
        self.encode_vit_traced(patches, n_h, n_w, None)
    }

    pub fn encode_vit_traced(
        &self,
        patches: &Tensor,
        n_h: usize,
        n_w: usize,
        mut trace: Option<&mut ActivationTrace>,
    ) -> Result<Tensor> {
        self.check_grid(patches, n_h, n_w)?;
        let patches = patches
            .to_device(&self.device)?
            .to_dtype(DType::F32)?
            .reshape((n_h * n_w, self.cfg.patch_len()))?;
        let mut x = linear(&patches, &self.patch_proj)?.broadcast_add(&self.patch_bias)?;
        let rope = Rope::new(&self.cfg, n_h, n_w, &self.device)?;
        let ctx = BlockContext {
            cfg: &self.cfg,
            rope: &rope,
            gemm: self.precision.gemm_dtype(),
            fused_attention: fused_attention_available(&self.device, self.precision.gemm_dtype()),
        };
        for block in &self.blocks {
            x = block.forward(&x, &ctx)?;
            if let Some(trace) = trace.as_deref_mut() {
                trace.block_max_abs.push(max_abs_of(&x)?);
            }
        }
        ops::rms_norm(&x, &self.final_norm, self.cfg.norm_eps as f32)
    }

    /// Aligner rows `[ceil(n_h / r) * ceil(n_w / r), llm_hidden]` in f32 from ViT features.
    pub fn align(&self, vit: &Tensor, n_h: usize, n_w: usize) -> Result<Tensor> {
        self.aligner.forward(vit, n_h, n_w)
    }

    /// ViT plus aligner: one row per `Image` position of the token layout, f32 `[n_image_tokens, llm_hidden]`.
    pub fn encode_image(&self, patches: &Tensor, n_h: usize, n_w: usize) -> Result<Tensor> {
        let vit = self.encode_vit(patches, n_h, n_w)?;
        self.align(&vit, n_h, n_w)
    }

    /// `encode_image` on the output of `prepare_image`.
    pub fn encode_prepared(&self, prepared: &PreparedImage) -> Result<Tensor> {
        let patches = prepared.patches_tensor(&self.device)?;
        self.encode_image(&patches, prepared.n_vit_h, prepared.n_vit_w)
    }

    /// The full span `[layout.n_tokens(), llm_hidden]` in `dtype`: aligner rows plus the learned start/new-line/end vectors.
    pub fn image_span_embeddings(
        &self,
        encoded: &Tensor,
        layout: TokenLayout,
        dtype: DType,
    ) -> Result<Tensor> {
        let (rows, width) = encoded.dims2()?;
        if rows != layout.n_embeddings() || width != self.cfg.llm_hidden_size {
            bail!(
                "encoded image is {rows}x{width}, the layout needs {}x{}",
                layout.n_embeddings(),
                self.cfg.llm_hidden_size
            );
        }
        let vector = |kind: ImageTokenKind| -> Tensor {
            match kind {
                ImageTokenKind::Start => &self.image_start,
                ImageTokenKind::End => &self.image_end,
                ImageTokenKind::NewLine => &self.image_newline,
                ImageTokenKind::Image => unreachable!("image positions take aligner rows"),
            }
            .clone()
        };
        let mut parts = Vec::with_capacity(layout.rows * 2 + 2);
        parts.push(vector(ImageTokenKind::Start).unsqueeze(0)?);
        for row in 0..layout.rows {
            parts.push(
                encoded
                    .narrow(0, row * layout.cols, layout.cols)?
                    .to_device(&self.device)?,
            );
            parts.push(vector(ImageTokenKind::NewLine).unsqueeze(0)?);
        }
        parts.push(vector(ImageTokenKind::End).unsqueeze(0)?);
        Tensor::cat(&parts, 0)?.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> DeepSeekVitConfig {
        DeepSeekVitConfig {
            hidden_size: 32,
            num_heads: 2,
            intermediate_size: 48,
            num_layers: 1,
            patch_size: 14,
            downsample_ratio: 3,
            llm_hidden_size: 40,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        }
    }

    #[test]
    fn unfold_orders_channel_then_kernel_row_major() -> Result<()> {
        let (n_h, n_w, channels, ratio) = (4usize, 5usize, 2usize, 3usize);
        let values = (0..n_h * n_w * channels)
            .map(|v| v as f32)
            .collect::<Vec<_>>();
        let x = Tensor::from_vec(values.clone(), (n_h * n_w, channels), &Device::Cpu)?;
        let out = unfold(&x, n_h, n_w, ratio)?;
        let (block_rows, block_cols) = (n_h.div_ceil(ratio), n_w.div_ceil(ratio));
        assert_eq!(
            out.dims(),
            [block_rows * block_cols, channels * ratio * ratio]
        );
        let got = out.to_vec2::<f32>()?;
        for br in 0..block_rows {
            for bc in 0..block_cols {
                for c in 0..channels {
                    for kh in 0..ratio {
                        for kw in 0..ratio {
                            let (h, w) = (br * ratio + kh, bc * ratio + kw);
                            let expected = if h < n_h && w < n_w {
                                values[(h * n_w + w) * channels + c]
                            } else {
                                0.0
                            };
                            let column = c * ratio * ratio + kh * ratio + kw;
                            assert_eq!(got[br * block_cols + bc][column], expected);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rope_rows_then_columns() {
        let cfg = tiny_config();
        let (n_h, n_w) = (2, 3);
        let angles = rope_angles(&cfg, n_h, n_w);
        let half = cfg.head_dim() / 2;
        assert_eq!(angles.len(), n_h * n_w * half);
        // patch (row 1, col 2) is index 5; its first angle uses row 1, the angle after the row half uses col 2
        let patch = &angles[5 * half..6 * half];
        let (row_half, col_half) = patch.split_at(half / 2);
        assert_eq!(row_half[0], 1.0);
        assert_eq!(col_half[0], 2.0);
        assert!((row_half[1] - 1.0 / 10_000f64.powf(2.0 / 8.0)).abs() < 1e-15);
        assert!(angles[..half].iter().all(|a| *a == 0.0));
    }

    #[test]
    fn eager_attention_matches_the_fused_kernel() -> Result<()> {
        let device = Device::Cpu;
        // 300 rows cross the 256-row block boundary
        let (heads, n, head_dim) = (2, 300, 16);
        let make = || Tensor::randn(0f32, 1f32, (1, heads, n, head_dim), &device);
        let (q, k, v) = (make()?, make()?, make()?);
        let eager = eager_attention(&q, &k, &v, 1.0 / (head_dim as f64).sqrt())?;
        let fused = fused_attention(&q, &k, &v, head_dim)?;
        let worst = (eager - fused)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(worst < 1e-4, "max abs difference {worst}");
        Ok(())
    }

    #[test]
    fn precision_parses_once_and_prints_back() {
        for text in ["f32", "f16"] {
            assert_eq!(text, text.parse::<VitPrecision>().unwrap().to_string());
        }
        assert!("bf16".parse::<VitPrecision>().is_err());
        assert_eq!(VitPrecision::default(), VitPrecision::F32);
    }

    #[test]
    fn config_geometry() {
        let cfg = tiny_config();
        assert_eq!(cfg.head_dim(), 16);
        assert_eq!(cfg.patch_len(), 588);
        assert_eq!(cfg.aligner_in_dim(), 288);
        cfg.validate().unwrap();
        let bad = DeepSeekVitConfig {
            num_heads: 3,
            ..cfg
        };
        assert!(bad.validate().is_err());
    }
}
