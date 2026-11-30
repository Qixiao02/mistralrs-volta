use candle_core::DType;
use mistralrs_quant::QuantizedConfig;
use serde::{Deserialize, Serialize};

pub const GDN_V_HEAD_LAYOUT_CONFIG_KEY: &str = "_mistralrs_gdn_v_head_layout";

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub enum GdnStateDType {
    #[serde(rename = "float16", alias = "f16", alias = "half")]
    F16,
    #[serde(rename = "bfloat16", alias = "bf16")]
    BF16,
    #[default]
    #[serde(rename = "float32", alias = "f32", alias = "float")]
    F32,
}

impl GdnStateDType {
    pub fn dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
            Self::F32 => DType::F32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GdnVHeadLayout {
    #[default]
    Grouped,
    Tiled,
}

impl GdnVHeadLayout {
    pub fn k_head_for_v_head(self, v_head: usize, num_k_heads: usize, v_per_group: usize) -> usize {
        match self {
            Self::Grouped => v_head / v_per_group,
            Self::Tiled => v_head % num_k_heads,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GdnGateActivation {
    #[default]
    Silu,
    Sigmoid,
}

impl GdnGateActivation {
    #[cfg(feature = "cuda")]
    pub(crate) fn sigmoid_flag(self) -> i32 {
        i32::from(self == Self::Sigmoid)
    }
}

#[allow(dead_code)]
pub trait GdnConfig {
    fn hidden_size(&self) -> usize;
    fn rms_norm_eps(&self) -> f64;
    fn linear_conv_kernel_dim(&self) -> usize;
    fn linear_key_head_dim(&self) -> usize;
    fn linear_value_head_dim(&self) -> usize;
    fn linear_num_key_heads(&self) -> usize;
    fn linear_num_value_heads(&self) -> usize;
    fn quantization_config(&self) -> &Option<QuantizedConfig>;
    fn v_head_layout(&self) -> GdnVHeadLayout {
        GdnVHeadLayout::Grouped
    }
    fn output_gate_activation(&self) -> GdnGateActivation {
        GdnGateActivation::Silu
    }

    fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads() * self.linear_key_head_dim()
    }

    fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads() * self.linear_value_head_dim()
    }

    fn linear_conv_dim(&self) -> usize {
        self.linear_key_dim() * 2 + self.linear_value_dim()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnDims {
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_dim: usize,
    pub v_per_group: usize,
    pub v_head_layout: GdnVHeadLayout,
}

impl GdnDims {
    pub fn new(cfg: &dyn GdnConfig) -> Self {
        let hidden_size = cfg.hidden_size();
        let num_k_heads = cfg.linear_num_key_heads();
        let num_v_heads = cfg.linear_num_value_heads();
        let head_k_dim = cfg.linear_key_head_dim();
        let head_v_dim = cfg.linear_value_head_dim();
        let conv_kernel_size = cfg.linear_conv_kernel_dim();
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let v_per_group = num_v_heads / num_k_heads;

        Self {
            hidden_size,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            key_dim,
            value_dim,
            conv_dim,
            v_per_group,
            v_head_layout: cfg.v_head_layout(),
        }
    }

    pub fn qkvz_out_dim(&self) -> usize {
        self.key_dim * 2 + self.value_dim * 2
    }

    pub fn ba_out_dim(&self) -> usize {
        self.num_v_heads * 2
    }

    pub fn k_head_for_v_head(&self, v_head: usize) -> usize {
        self.v_head_layout
            .k_head_for_v_head(v_head, self.num_k_heads, self.v_per_group)
    }

    /// The rank's share of a layer split into `world` parts of whole key heads, or `None` when the heads don't
    /// split evenly. Grouped value heads of a key head are adjacent, so every part is one range; tiled value heads
    /// repeat the key heads once per value tile, so a rank's value heads sit in `v_per_group` ranges, joined in
    /// tile order, which keeps the rank-local layout tiled.
    #[cfg_attr(not(feature = "v100"), allow(dead_code))]
    pub(crate) fn head_shard(&self, rank: usize, world: usize) -> Option<GdnHeadShard> {
        if world == 0
            || rank >= world
            || !self.num_k_heads.is_multiple_of(world)
            || self.num_k_heads * self.v_per_group != self.num_v_heads
        {
            return None;
        }
        let local_k = self.num_k_heads / world;
        let span = |start: usize, len: usize| start..start + len;
        let heads: Vec<_> = match self.v_head_layout {
            GdnVHeadLayout::Grouped => {
                vec![span(
                    rank * local_k * self.v_per_group,
                    local_k * self.v_per_group,
                )]
            }
            GdnVHeadLayout::Tiled => (0..self.v_per_group)
                .map(|tile| span(tile * self.num_k_heads + rank * local_k, local_k))
                .collect(),
        };
        let value: Vec<_> = heads
            .iter()
            .map(|h| h.start * self.head_v_dim..h.end * self.head_v_dim)
            .collect();
        let key = local_k * self.head_k_dim;
        let qkv = [span(rank * key, key), span(self.key_dim + rank * key, key)]
            .into_iter()
            .chain(
                value
                    .iter()
                    .map(|v| 2 * self.key_dim + v.start..2 * self.key_dim + v.end),
            )
            .collect();
        Some(GdnHeadShard {
            qkv,
            value,
            heads,
            dims: GdnDims {
                num_k_heads: local_k,
                num_v_heads: self.num_v_heads / world,
                key_dim: self.key_dim / world,
                value_dim: self.value_dim / world,
                conv_dim: self.conv_dim / world,
                ..*self
            },
        })
    }
}

/// One rank's part of a GDN layer split by whole key heads (see [`GdnDims::head_shard`]): the ranges it keeps,
/// each list joined in order, and its per-rank dims.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(crate) struct GdnHeadShard {
    /// in_proj_qkv rows and conv1d channels.
    pub(crate) qkv: Vec<std::ops::Range<usize>>,
    /// in_proj_z rows and out_proj input columns.
    pub(crate) value: Vec<std::ops::Range<usize>>,
    /// in_proj_b and in_proj_a rows, dt_bias and A_log.
    pub(crate) heads: Vec<std::ops::Range<usize>>,
    pub(crate) dims: GdnDims,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct StateDTypeConfig {
        #[serde(default)]
        mamba_ssm_dtype: GdnStateDType,
    }

    #[test]
    fn recurrent_state_dtype_honors_checkpoint_metadata() {
        let config: StateDTypeConfig =
            serde_json::from_str(r#"{"mamba_ssm_dtype":"float32"}"#).unwrap();
        assert_eq!(config.mamba_ssm_dtype.dtype(), DType::F32);
        let config: StateDTypeConfig =
            serde_json::from_str(r#"{"mamba_ssm_dtype":"bfloat16"}"#).unwrap();
        assert_eq!(config.mamba_ssm_dtype.dtype(), DType::BF16);
        let config: StateDTypeConfig =
            serde_json::from_str(r#"{"mamba_ssm_dtype":"float16"}"#).unwrap();
        assert_eq!(config.mamba_ssm_dtype.dtype(), DType::F16);
        let config: StateDTypeConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.mamba_ssm_dtype.dtype(), DType::F32);
    }

    #[test]
    fn qwen35_tiled_head_mapping_matches_converter_order() {
        let num_k_heads = 3;
        let v_per_group = 4;
        let num_v_heads = num_k_heads * v_per_group;
        let grouped = (0..num_v_heads)
            .map(|head| head / v_per_group)
            .collect::<Vec<_>>();
        let converter_order = (0..v_per_group)
            .flat_map(|within_group| {
                (0..num_k_heads).map(move |k_head| k_head * v_per_group + within_group)
            })
            .collect::<Vec<_>>();
        let expected = converter_order
            .iter()
            .map(|grouped_head| grouped[*grouped_head])
            .collect::<Vec<_>>();
        let actual = (0..num_v_heads)
            .map(|v_head| GdnVHeadLayout::Tiled.k_head_for_v_head(v_head, num_k_heads, v_per_group))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    fn flash_next_dims(layout: GdnVHeadLayout) -> GdnDims {
        let (num_k_heads, num_v_heads, head_dim) = (16, 48, 128);
        GdnDims {
            hidden_size: 2560,
            num_k_heads,
            num_v_heads,
            head_k_dim: head_dim,
            head_v_dim: head_dim,
            conv_kernel_size: 4,
            key_dim: num_k_heads * head_dim,
            value_dim: num_v_heads * head_dim,
            conv_dim: 2 * num_k_heads * head_dim + num_v_heads * head_dim,
            v_per_group: num_v_heads / num_k_heads,
            v_head_layout: layout,
        }
    }

    fn indices(ranges: &[std::ops::Range<usize>]) -> Vec<usize> {
        ranges.iter().flat_map(Clone::clone).collect()
    }

    #[test]
    fn tiled_head_shard_takes_one_block_per_value_tile() {
        let dims = flash_next_dims(GdnVHeadLayout::Tiled);
        let shard = dims.head_shard(1, 4).unwrap();
        assert_eq!(shard.heads, vec![4..8, 20..24, 36..40]);
        assert_eq!(shard.value, vec![512..1024, 2560..3072, 4608..5120]);
        assert_eq!(
            shard.qkv,
            vec![512..1024, 2560..3072, 4608..5120, 6656..7168, 8704..9216]
        );
        assert_eq!(
            (
                shard.dims.num_k_heads,
                shard.dims.num_v_heads,
                shard.dims.conv_dim
            ),
            (4, 12, 2560)
        );
        // out_proj columns are cut in whole 256-value K-quant superblocks
        assert!(shard
            .value
            .iter()
            .all(|r| r.start % 256 == 0 && r.len() % 256 == 0));
    }

    #[test]
    fn head_shards_partition_every_tensor_and_keep_local_heads_paired() {
        for layout in [GdnVHeadLayout::Grouped, GdnVHeadLayout::Tiled] {
            let dims = flash_next_dims(layout);
            let world = 4;
            let shards = (0..world)
                .map(|rank| dims.head_shard(rank, world).unwrap())
                .collect::<Vec<_>>();
            let totals = [dims.conv_dim, dims.value_dim, dims.num_v_heads];
            for (kind, total) in totals.into_iter().enumerate() {
                let mut all = shards
                    .iter()
                    .flat_map(|s| indices([&s.qkv, &s.value, &s.heads][kind]))
                    .collect::<Vec<_>>();
                all.sort_unstable();
                assert_eq!(
                    all,
                    (0..total).collect::<Vec<_>>(),
                    "{layout:?} kind {kind}"
                );
            }
            for (rank, shard) in shards.iter().enumerate() {
                let local = shard.dims;
                for (local_head, global_head) in indices(&shard.heads).into_iter().enumerate() {
                    assert_eq!(
                        local.k_head_for_v_head(local_head) + rank * local.num_k_heads,
                        dims.k_head_for_v_head(global_head),
                        "{layout:?} rank {rank}"
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_head_shard_is_one_contiguous_block() {
        let dims = flash_next_dims(GdnVHeadLayout::Grouped);
        let shard = dims.head_shard(2, 4).unwrap();
        assert_eq!(shard.heads, vec![24..36]);
        assert_eq!(shard.value, vec![3072..4608]);
        assert_eq!(shard.qkv, vec![1024..1536, 3072..3584, 7168..8704]);
        assert!(dims.head_shard(0, 3).is_none());
    }
}
