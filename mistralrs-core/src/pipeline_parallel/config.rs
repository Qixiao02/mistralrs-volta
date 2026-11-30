use std::ops::Range;
use std::sync::Arc;

use crate::paged_attention::{
    AttentionBackendKind, KvCacheLayout, KvCacheTopology, ModelConfigLike,
    PrefixPrefillAttentionFeatures, QsaPagedPrefillFeatures,
};

/// The cache description to size this process's KV memory from: the whole model's, or one stage's share of it.
pub fn for_stage(
    config: Arc<dyn ModelConfigLike + Send + Sync>,
    stage: Option<&crate::pipeline_parallel::PipelineStage>,
) -> anyhow::Result<Arc<dyn ModelConfigLike + Send + Sync>> {
    let Some(stage) = stage else {
        return Ok(config);
    };
    let layers = stage.layers(config.num_layers())?;
    Ok(Arc::new(StagedModelConfig::new(config, layers)))
}

/// A model's cache description as one pipeline stage sees it: layers of other stages keep no paged KV here.
pub struct StagedModelConfig {
    inner: Arc<dyn ModelConfigLike + Send + Sync>,
    layers: Range<usize>,
}

impl StagedModelConfig {
    pub fn new(inner: Arc<dyn ModelConfigLike + Send + Sync>, layers: Range<usize>) -> Self {
        Self { inner, layers }
    }
}

impl ModelConfigLike for StagedModelConfig {
    fn qsa_paged_prefill_features(&self, layer_idx: usize) -> Option<QsaPagedPrefillFeatures> {
        self.inner.qsa_paged_prefill_features(layer_idx)
    }

    fn supports_v100_int8_paged_kv(&self) -> bool {
        self.inner.supports_v100_int8_paged_kv()
    }

    fn defaults_to_v100_int8_paged_kv(&self) -> bool {
        self.inner.defaults_to_v100_int8_paged_kv()
    }

    fn paged_kv_auxiliary_bytes_per_token(&self, layer_idx: usize) -> usize {
        if self.layers.contains(&layer_idx) {
            self.inner.paged_kv_auxiliary_bytes_per_token(layer_idx)
        } else {
            0
        }
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }

    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }

    fn num_attn_heads(&self) -> usize {
        self.inner.num_attn_heads()
    }

    fn k_head_dim(&self) -> usize {
        self.inner.k_head_dim()
    }

    fn v_head_dim(&self) -> usize {
        self.inner.v_head_dim()
    }

    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.inner.num_attn_heads_for_layer(layer_idx)
    }

    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.inner.num_kv_heads_for_layer(layer_idx)
    }

    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.inner.k_head_dim_for_layer(layer_idx)
    }

    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.inner.v_head_dim_for_layer(layer_idx)
    }

    fn has_kv_cache_sharing(&self) -> bool {
        self.inner.has_kv_cache_sharing()
    }

    fn kv_cache_topology(&self) -> KvCacheTopology {
        self.inner.kv_cache_topology()
    }

    fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        self.inner.uses_own_kv_cache_for_layer(layer_idx)
    }

    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.layers.contains(&layer_idx) && self.inner.layer_has_paged_kv_cache(layer_idx)
    }

    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.layers
            .contains(&layer_idx)
            .then(|| self.inner.layer_kv_cache_elements_per_token(layer_idx))
            .flatten()
    }

    fn kv_cache_group_ids(&self) -> Vec<u32> {
        self.inner.kv_cache_group_ids()
    }

    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.inner.attention_backend_kind()
    }

    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        self.inner.attention_backend_kind_for_layer(layer_idx)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.inner.kv_cache_layout()
    }

    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        self.inner.kv_cache_layout_for_layer(layer_idx)
    }

    fn kv_cache_elements_per_token(&self) -> usize {
        self.inner.kv_cache_elements_per_token()
    }

    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        self.inner.prefix_prefill_attention_features(layer_idx)
    }

    fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
        self.inner.prefix_prefill_kv_len_cap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::ModelConfigMetadata;

    fn config() -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(ModelConfigMetadata {
            max_seq_len: 1024,
            num_layers: 6,
            hidden_size: 256,
            num_kv_heads: 2,
            num_attn_heads: 4,
            sliding_window: None,
            k_head_dim: 64,
            v_head_dim: 64,
            kv_cache_layout: KvCacheLayout::Standard,
        })
    }

    #[test]
    fn only_owned_layers_keep_a_paged_cache() {
        let staged = StagedModelConfig::new(config(), 2..5);
        let owned = (0..6)
            .filter(|&layer| staged.layer_has_paged_kv_cache(layer))
            .collect::<Vec<_>>();
        assert_eq!(owned, vec![2, 3, 4]);
        assert_eq!(staged.num_layers(), 6);
    }

    #[test]
    fn kv_bytes_per_token_shrink_with_the_stage() {
        let whole = config();
        let per_layer = whole.kv_cache_elements_per_token();
        assert_eq!(whole.total_kv_cache_elements_per_token(), 6 * per_layer);
        let staged = StagedModelConfig::new(config(), 0..2);
        assert_eq!(staged.total_kv_cache_elements_per_token(), 2 * per_layer);
        assert_eq!(staged.layer_kv_cache_elements_per_token(3), None);
        assert_eq!(staged.layer_kv_cache_elements_per_token(1), Some(per_layer));
    }
}
