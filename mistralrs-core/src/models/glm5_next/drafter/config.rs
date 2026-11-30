use std::path::Path;

use candle_core::Result;
use serde::Deserialize;

use super::{BLOCK_ROWS, CANDIDATES, HIDDEN, MASK_TOKEN, TAP_LAYERS, WINDOW};

pub(super) const LAYERS: usize = 5;
pub(super) const HEADS: usize = 32;
pub(super) const KV_HEADS: usize = 8;
pub(super) const HEAD_DIM: usize = 128;
pub(super) const INTERMEDIATE: usize = 12_288;
pub(super) const VOCAB: usize = 154_880;
pub(super) const CONV_GROUP: usize = 16;
pub(super) const CONV_TAPS: usize = 2;
pub(super) const SELECTOR_RANK: usize = 256;
const CONFIG_FILE: &str = "config.json";

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: f64,
}

#[derive(Deserialize)]
struct DflashConfig {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Deserialize)]
struct RawConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    rope_parameters: Option<RopeParameters>,
    rope_theta: Option<f64>,
    sliding_window: usize,
    vocab_size: usize,
    dflash_config: DflashConfig,
}

/// The values of the checkpoint's config.json the forward reads; the shapes are checked against the constants.
#[derive(Clone, Copy, Debug)]
pub(super) struct DrafterConfig {
    pub eps: f64,
    pub rope_theta: f64,
}

impl DrafterConfig {
    pub fn read(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join(CONFIG_FILE))?;
        let raw: RawConfig = serde_json::from_str(&raw).map_err(candle_core::Error::wrap)?;
        let d = &raw.dflash_config;
        let checks = [
            ("hidden_size", raw.hidden_size, HIDDEN),
            ("num_hidden_layers", raw.num_hidden_layers, LAYERS),
            ("num_attention_heads", raw.num_attention_heads, HEADS),
            ("num_key_value_heads", raw.num_key_value_heads, KV_HEADS),
            ("head_dim", raw.head_dim, HEAD_DIM),
            ("intermediate_size", raw.intermediate_size, INTERMEDIATE),
            ("sliding_window", raw.sliding_window, WINDOW),
            ("vocab_size", raw.vocab_size, VOCAB),
            ("block_size", d.block_size, BLOCK_ROWS),
            ("conv_group_size", d.conv_group_size, CONV_GROUP),
            ("conv_kernel_size", d.conv_kernel_size, CONV_TAPS),
            (
                "mask_token_id",
                d.mask_token_id as usize,
                MASK_TOKEN as usize,
            ),
            ("selector_rank", d.selector_rank, SELECTOR_RANK),
            ("selector_top_k", d.selector_top_k, CANDIDATES),
        ];
        for (name, got, want) in checks {
            if got != want {
                candle_core::bail!(
                    "drafter config {name} is {got}, the GLM5 drafter is built for {want}"
                );
            }
        }
        if d.target_layer_ids != TAP_LAYERS {
            candle_core::bail!(
                "drafter target_layer_ids {:?} differ from {TAP_LAYERS:?}",
                d.target_layer_ids
            );
        }
        let Some(rope_theta) = raw.rope_parameters.map(|r| r.rope_theta).or(raw.rope_theta) else {
            candle_core::bail!("drafter config has no rope_theta");
        };
        Ok(Self {
            eps: raw.rms_norm_eps,
            rope_theta,
        })
    }
}
