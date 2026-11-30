//! mmproj tensor bindings under the official `vision.py` parameter names, plus a load report with weight ranges.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle_core::{DType, Result, Tensor};
use mistralrs_quant::{GgufBindingMap, GgufTensorBinding, ShardedVarBuilder};

use super::config::DeepSeekVitConfig;

pub const IMAGE_START: &str = "image_start";
pub const IMAGE_END: &str = "image_end";
pub const IMAGE_NEWLINE: &str = "image_newline";

const GGUF_PATCH_EMBED: &str = "v.patch_embd";
const GGUF_POST_NORM: &str = "v.post_ln.weight";
const GGUF_IMG_START: &str = "v.token_embd.img_start";
const GGUF_IMG_END: &str = "v.token_embd.img_end";
const GGUF_IMG_NEWLINE: &str = "v.image_newline";
const GGUF_ALIGNER: [&str; 2] = ["mm.1", "mm.2"];
const ALIGNER_NATIVE: [&str; 2] = ["aligner.w1", "aligner.w2"];

/// Native name of the weight at `prefix.suffix`.
fn name(prefix: &str, suffix: &str) -> String {
    format!("{prefix}.{suffix}")
}

/// Bindings from the official parameter names to the mmproj GGUF tensors.
///
/// `mlp.w1` is the official fused gate/up projection (gate rows first); the file stores the halves apart.
pub fn vision_bindings(cfg: &DeepSeekVitConfig) -> GgufBindingMap {
    let mut map = GgufBindingMap::new();
    let tensor = |gguf: &str| GgufTensorBinding::tensor(gguf);
    let patch_len = cfg.patch_len();
    map.insert(
        "vision.patch_embed.proj.weight",
        tensor(&name(GGUF_PATCH_EMBED, "weight")).reshape(vec![cfg.hidden_size, patch_len]),
    );
    map.insert(
        "vision.patch_embed.proj.bias",
        tensor(&name(GGUF_PATCH_EMBED, "bias")),
    );
    map.insert("vision.norm.weight", tensor(GGUF_POST_NORM));
    for layer in 0..cfg.num_layers {
        let gguf = format!("v.blk.{layer}");
        let native = format!("vision.blocks.{layer}");
        let pairs = [
            ("norm1.weight", "ln1.weight"),
            ("norm2.weight", "ln2.weight"),
            ("attn.wqkv.weight", "attn_qkv.weight"),
            ("attn.wqkv.bias", "attn_qkv.bias"),
            ("attn.wo.weight", "attn_out.weight"),
            ("attn.wo.bias", "attn_out.bias"),
            ("mlp.w2.weight", "ffn_down.weight"),
        ];
        for (official, file) in pairs {
            map.insert(name(&native, official), tensor(&name(&gguf, file)));
        }
        map.insert(
            name(&native, "mlp.w1.weight"),
            GgufTensorBinding::concat(
                vec![
                    tensor(&name(&gguf, "ffn_gate.weight")),
                    tensor(&name(&gguf, "ffn_up.weight")),
                ],
                0,
            ),
        );
    }
    for (native, gguf) in ALIGNER_NATIVE.iter().zip(GGUF_ALIGNER) {
        map.insert(name(native, "weight"), tensor(&name(gguf, "weight")));
        map.insert(name(native, "bias"), tensor(&name(gguf, "bias")));
    }
    map.insert(IMAGE_START, tensor(GGUF_IMG_START));
    map.insert(IMAGE_END, tensor(GGUF_IMG_END));
    map.insert(IMAGE_NEWLINE, tensor(GGUF_IMG_NEWLINE));
    map
}

#[derive(Clone, Debug)]
pub struct TensorStat {
    pub name: String,
    pub elems: usize,
    /// Largest absolute value as stored in the file (BF16 widened to f32).
    pub max_abs: f32,
    pub stored_dtype: DType,
    /// False when the cast to the stored dtype produced an infinity or NaN.
    pub finite_when_stored: bool,
}

#[derive(Clone, Debug, Default)]
pub struct LoadReport {
    pub tensors: Vec<TensorStat>,
    pub stored_bytes: usize,
}

impl LoadReport {
    pub fn max_abs(&self) -> Option<&TensorStat> {
        self.tensors
            .iter()
            .max_by(|a, b| a.max_abs.total_cmp(&b.max_abs))
    }

    pub fn overflowed(&self) -> impl Iterator<Item = &TensorStat> {
        self.tensors.iter().filter(|t| !t.finite_when_stored)
    }

    pub fn summary(&self) -> String {
        let largest = self
            .max_abs()
            .map(|t| format!("{} = {}", t.name, t.max_abs))
            .unwrap_or_default();
        format!(
            "{} tensors, {:.1} MiB stored, largest weight {largest}, {} overflowing the stored dtype",
            self.tensors.len(),
            self.stored_bytes as f64 / (1 << 20) as f64,
            self.overflowed().count()
        )
    }
}

/// Reads `name` as f32, records its range, and returns it cast to `store`.
pub(super) fn fetch(
    vb: &ShardedVarBuilder,
    shape: &[usize],
    leaf: &str,
    store: DType,
    report: &mut LoadReport,
) -> Result<Tensor> {
    let source = vb.get_with_hints_dtype(shape, leaf, Default::default(), DType::F32)?;
    let max_abs = max_abs_of(&source)?;
    let stored = source.to_dtype(store)?;
    let finite = store == DType::F32 || max_abs_of(&stored)?.is_finite();
    report.stored_bytes += stored.elem_count() * store.size_in_bytes();
    report.tensors.push(TensorStat {
        name: format!("{}.{leaf}", vb.prefix()),
        elems: stored.elem_count(),
        max_abs,
        stored_dtype: store,
        finite_when_stored: finite,
    });
    Ok(stored)
}

pub(super) fn max_abs_of(tensor: &Tensor) -> Result<f32> {
    tensor
        .to_dtype(DType::F32)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()
}
