use candle_core::{DType, Result};

use super::{
    config::{
        QsaPagedChunkRead, QsaPagedIndexer, QsaPagedPrefillFeatures, INT8_KV_BLOCK_SIZE,
        INT8_KV_HEAD_DIM,
    },
    plan::PromptPrefillWorkspaceInput,
};

const INDEX_HEADS: usize = 4;
const INDEX_HEAD_DIM: usize = 128;
const COMPRESSION_RATIO: usize = 4;
const TC_QUERY_TILE: usize = 32;
const TC_KEY_TILE: usize = 64;
const TC_MAX_BLOCKS: usize = 1 << 18;
const TC_WORKSPACE_BYTES: usize = 128 << 20;
const GEMM_SCORE_BYTES: usize = 64 << 20;
const GEMM_LOGITS_BYTES: usize = 128 << 20;
const GEMM_MIN_ROWS: usize = 512;
const GEMM_MIN_ELEMENTS: usize = 1 << 20;
const GEMM_TILE_COLUMNS: usize = 256;
const SG_ROWS: usize = 48;
const SG_MAX_QUERIES: usize = 8;
const SG_QUERY_LIMITS: [usize; 3] = [2, 4, 8];
const SG_STEP_BLOCKS: usize = 16;
const WARP_HEADS_PER_CTA: usize = 6;
const WARP_TARGET_CTAS: usize = 160;
const WARP_MAX_SPLITS: usize = 256;
const F16_BYTES: usize = size_of::<half::f16>();
const F32_BYTES: usize = size_of::<f32>();
const I32_BYTES: usize = size_of::<i32>();

#[derive(Clone, Copy)]
pub(super) struct QsaWorkspaceInput<'a> {
    pub features: QsaPagedPrefillFeatures,
    pub prompt: PromptPrefillWorkspaceInput<'a>,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| candle_core::Error::msg("QSA prefill workspace size overflow"))
}

fn sum(parts: &[usize]) -> Result<usize> {
    parts
        .iter()
        .try_fold(0usize, |size, &part| size.checked_add(part))
        .ok_or_else(|| candle_core::Error::msg("QSA prefill workspace size overflow"))
}

fn padded(value: usize, tile: usize) -> Result<usize> {
    product(&[value.div_ceil(tile), tile])
}

fn gemm_score_bytes(rows: usize, columns: usize) -> Result<usize> {
    if rows == 0 {
        return Ok(0);
    }
    let fit = GEMM_SCORE_BYTES / product(&[rows, INDEX_HEADS, F32_BYTES])?;
    let tile = fit.min(columns).max(GEMM_TILE_COLUMNS) / GEMM_TILE_COLUMNS * GEMM_TILE_COLUMNS;
    product(&[rows, INDEX_HEADS, tile.min(columns), F32_BYTES])
}

fn indexer_scratch(
    features: QsaPagedPrefillFeatures,
    rows: usize,
    columns: usize,
    prompt: PromptPrefillWorkspaceInput<'_>,
) -> Result<usize> {
    match features.indexer {
        QsaPagedIndexer::TensorCore => {
            let stride = padded(columns.max(1), TC_KEY_TILE)?;
            let chunk_rows =
                ((TC_WORKSPACE_BYTES / product(&[stride, F32_BYTES])? / TC_QUERY_TILE).max(1)
                    * TC_QUERY_TILE)
                    .min(rows);
            product(&[chunk_rows, stride, F32_BYTES])
        }
        QsaPagedIndexer::Gemm => {
            let columns = columns.max(features.topk);
            let eligible = prompt.query_lens.iter().try_fold(true, |eligible, &len| {
                Ok::<_, candle_core::Error>(
                    eligible
                        && len >= GEMM_MIN_ROWS
                        && product(&[len, columns])? >= GEMM_MIN_ELEMENTS,
                )
            })?;
            if !eligible {
                return product(&[rows, columns.max(features.topk + 1), F32_BYTES]);
            }
            let chunk_rows = (GEMM_LOGITS_BYTES / product(&[columns, F32_BYTES])?).max(1);
            let max_rows = prompt.query_lens.iter().copied().max().unwrap();
            let logits_rows = chunk_rows.min(max_rows);
            let mut scores = 0;
            // Packed and padded batches give requests different owned spans.
            for len in prompt.query_lens.iter().copied().chain([max_rows]) {
                scores = scores.max(gemm_score_bytes(len.min(chunk_rows), columns)?);
                scores = scores.max(gemm_score_bytes(len % chunk_rows, columns)?);
            }
            sum(&[
                product(&[rows, I32_BYTES])?,
                product(&[columns, INDEX_HEAD_DIM, F16_BYTES])?,
                columns,
                product(&[logits_rows, columns, F32_BYTES])?,
                scores,
            ])
        }
        QsaPagedIndexer::PerQuery => product(&[rows, columns.max(features.topk + 1), F32_BYTES]),
    }
}

fn grouped_plan_bytes(rows: usize, group: usize, topk: usize) -> Result<usize> {
    if group == 0 || group > SG_ROWS {
        return Ok(0);
    }
    let queries = (SG_ROWS / group).min(SG_MAX_QUERIES);
    SG_QUERY_LIMITS.iter().try_fold(0, |peak, &limit| {
        let queries = queries.min(limit);
        let groups = rows.div_ceil(queries);
        let stride = padded(product(&[queries, topk + 1])?, SG_STEP_BLOCKS)?;
        Ok(peak.max(sum(&[
            product(&[groups, stride, 2, I32_BYTES])?,
            product(&[groups, I32_BYTES])?,
        ])?))
    })
}

fn warp_attention_scratch(
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    topk: usize,
) -> Result<usize> {
    let group = q_heads / kv_heads;
    let ctas = product(&[rows, kv_heads, group.div_ceil(WARP_HEADS_PER_CTA)])?;
    let splits = if ctas >= WARP_TARGET_CTAS {
        1
    } else {
        WARP_TARGET_CTAS / ctas
    }
    .min(WARP_MAX_SPLITS)
    .min(topk + 1);
    if splits <= 1 {
        return Ok(0);
    }
    product(&[rows, q_heads, splits, INT8_KV_HEAD_DIM + 2, F32_BYTES])
}

pub(super) fn workspace_bytes(ctx: QsaWorkspaceInput<'_>) -> Result<usize> {
    let QsaWorkspaceInput {
        features,
        prompt,
        q_heads,
        kv_heads,
        head_dim,
    } = ctx;
    if prompt.cache_dtype != DType::U8
        || prompt.activation_dtype != DType::F16
        || !prompt.device_is_cuda
        || !prompt.v100_prefill_available
        || prompt.block_size != INT8_KV_BLOCK_SIZE
        || !prompt.causality_known
        || !prompt.is_causal
        || prompt.has_custom_mask
        || prompt.has_noncausal_mm_context
        || prompt.has_sliding_window
        || features.compression_ratio != COMPRESSION_RATIO
        || features.index_heads != INDEX_HEADS
        || features.index_head_dim != INDEX_HEAD_DIM
        || features.topk == 0
        || features.topk > TC_MAX_BLOCKS
        || head_dim != INT8_KV_HEAD_DIM
        || kv_heads == 0
        || q_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || prompt
            .query_lens
            .iter()
            .zip(prompt.full_context_lens)
            .any(|(query, full)| query > full)
    {
        candle_core::bail!("I8G64 QSA requires the supported SM70 causal sparse prefill geometry");
    }
    let batch = prompt.query_lens.len();
    let max_query = prompt.query_lens.iter().copied().max().unwrap();
    let rows = product(&[batch, max_query])?;
    let max_kv = prompt.full_context_lens.iter().copied().max().unwrap();
    let columns = max_kv / features.compression_ratio;
    if padded(columns.max(1), TC_KEY_TILE)? > TC_MAX_BLOCKS {
        candle_core::bail!("I8G64 QSA prefill exceeds the supported block count");
    }
    let metadata = sum(&[
        product(&[batch, prompt.max_pages_per_sequence, I32_BYTES])?,
        product(&[batch, 3, I32_BYTES])?,
        product(&[rows, 2, I32_BYTES])?,
    ])?;
    let current_kv = product(&[rows, kv_heads, head_dim, 2, F16_BYTES])?;
    let index_q = product(&[rows, INDEX_HEADS, INDEX_HEAD_DIM, F16_BYTES])?;
    let common = sum(&[metadata, current_kv, index_q])?;
    let output = product(&[rows, q_heads, head_dim, F16_BYTES])?;
    let dense_limit = product(&[features.topk, features.compression_ratio])?
        .checked_add(features.compression_ratio - 1)
        .ok_or_else(|| candle_core::Error::msg("QSA dense budget overflow"))?;
    if max_kv <= dense_limit {
        let attention = if prompt.requires_prefix_attention {
            product(&[output, 2])?
        } else {
            sum(&[
                product(&[batch, q_heads, max_query, max_kv, F32_BYTES])?,
                output,
            ])?
            .max(product(&[output, 2])?)
        };
        return sum(&[common, attention]);
    }
    let selection = product(&[rows, features.topk + 1, I32_BYTES])?;
    let indexer = sum(&[selection, indexer_scratch(features, rows, columns, prompt)?])?;
    let grouped = if batch == 1 {
        let dense_kv = match features.chunk_read {
            QsaPagedChunkRead::Dequant => product(&[max_kv, kv_heads, head_dim, 2, F16_BYTES])?,
            QsaPagedChunkRead::Direct => 0,
        };
        sum(&[
            grouped_plan_bytes(rows, q_heads / kv_heads, features.topk)?,
            dense_kv,
        ])?
    } else {
        0
    };
    let attention = sum(&[
        product(&[selection, 2])?,
        product(&[output, 3])?,
        grouped.max(warp_attention_scratch(
            rows,
            q_heads,
            kv_heads,
            features.topk,
        )?),
    ])?;
    sum(&[common, indexer.max(attention)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features(indexer: QsaPagedIndexer) -> QsaPagedPrefillFeatures {
        QsaPagedPrefillFeatures {
            compression_ratio: COMPRESSION_RATIO,
            topk: 512,
            index_heads: INDEX_HEADS,
            index_head_dim: INDEX_HEAD_DIM,
            indexer,
            chunk_read: QsaPagedChunkRead::Dequant,
        }
    }

    fn prompt<'a>(
        query_lens: &'a [usize],
        kv_lens: &'a [usize],
    ) -> PromptPrefillWorkspaceInput<'a> {
        PromptPrefillWorkspaceInput {
            activation_dtype: DType::F16,
            cache_dtype: DType::U8,
            device_is_cuda: true,
            v100_prefill_available: true,
            is_later_prompt_chunk: true,
            block_size: INT8_KV_BLOCK_SIZE,
            query_lens,
            full_context_lens: kv_lens,
            max_pages_per_sequence: kv_lens
                .iter()
                .copied()
                .max()
                .unwrap()
                .div_ceil(INT8_KV_BLOCK_SIZE),
            requires_prefix_attention: true,
            is_causal: true,
            causality_known: true,
            has_custom_mask: false,
            has_noncausal_mm_context: false,
            has_sliding_window: false,
            fa3_num_sm_by_layer: &[],
        }
    }

    #[test]
    fn qsa_workspace_scores_use_actual_frontier_and_bounded_tc_rows() -> Result<()> {
        let first = prompt(&[4096], &[4096]);
        assert_eq!(
            indexer_scratch(features(QsaPagedIndexer::TensorCore), 4096, 1024, first)?,
            16 << 20
        );
        let long = prompt(&[4096], &[262144]);
        assert_eq!(
            indexer_scratch(features(QsaPagedIndexer::TensorCore), 4096, 65536, long)?,
            128 << 20
        );
        assert_eq!(
            indexer_scratch(features(QsaPagedIndexer::PerQuery), 4096, 65536, long)?,
            1 << 30
        );
        Ok(())
    }

    #[test]
    fn qsa_workspace_gemm_includes_keys_scores_and_fallback() -> Result<()> {
        let full = prompt(&[4096], &[262144]);
        let expected = (16 << 20) + 65536 + (128 << 20) + (64 << 20) + 4096 * I32_BYTES;
        assert_eq!(
            indexer_scratch(features(QsaPagedIndexer::Gemm), 4096, 65536, full)?,
            expected
        );
        let ragged = prompt(&[4096, 17], &[262144, 262144]);
        assert_eq!(
            indexer_scratch(features(QsaPagedIndexer::Gemm), 8192, 65536, ragged)?,
            2 << 30
        );
        Ok(())
    }

    #[test]
    fn qsa_workspace_attention_accounts_plan_padding_and_decode_splits() -> Result<()> {
        assert_eq!(grouped_plan_bytes(4096, 6, 512)?, 17_047_552);
        // eight queries per CTA at three heads (TP8) reserve what six heads do
        assert_eq!(grouped_plan_bytes(4096, 3, 512)?, 17_047_552);
        assert_eq!(grouped_plan_bytes(4096, 49, 512)?, 0);
        assert_eq!(warp_attention_scratch(4, 6, 1, 512)?, 990_720);
        assert_eq!(warp_attention_scratch(4096, 6, 1, 512)?, 0);
        Ok(())
    }

    #[test]
    fn qsa_workspace_first_chunk_is_not_free_and_no_future_keys_are_scored() -> Result<()> {
        let mut first = prompt(&[4096], &[4096]);
        first.requires_prefix_attention = false;
        first.is_later_prompt_chunk = false;
        let ctx = QsaWorkspaceInput {
            features: features(QsaPagedIndexer::TensorCore),
            prompt: first,
            q_heads: 6,
            kv_heads: 1,
            head_dim: INT8_KV_HEAD_DIM,
        };
        let common = 128 * 4 + 12 + 4096 * 8 + (4 << 20) + (4 << 20);
        let attention = 4096 * 513 * 4 * 2 + (36 << 20) + 17_047_552;
        let dense_kv = 4096 * INT8_KV_HEAD_DIM * 2 * F16_BYTES;
        assert_eq!(workspace_bytes(ctx)?, common + attention + dense_kv);
        let direct = QsaWorkspaceInput {
            features: QsaPagedPrefillFeatures {
                chunk_read: QsaPagedChunkRead::Direct,
                ..ctx.features
            },
            ..ctx
        };
        assert_eq!(workspace_bytes(direct)?, common + attention);
        let invalid = QsaWorkspaceInput {
            prompt: PromptPrefillWorkspaceInput {
                v100_prefill_available: false,
                ..first
            },
            ..ctx
        };
        assert!(workspace_bytes(invalid).is_err());
        Ok(())
    }

    #[test]
    fn qsa_workspace_supports_1m_prefill_and_rejects_past_block_limit() -> Result<()> {
        let prompt_512k = prompt(&[4096], &[524_288]);
        assert_eq!(
            indexer_scratch(
                features(QsaPagedIndexer::TensorCore),
                4096,
                1 << 17,
                prompt_512k,
            )?,
            TC_WORKSPACE_BYTES
        );
        let prompt_1m = prompt(&[4096], &[1_048_576]);
        assert_eq!(
            indexer_scratch(
                features(QsaPagedIndexer::TensorCore),
                4096,
                TC_MAX_BLOCKS,
                prompt_1m,
            )?,
            TC_WORKSPACE_BYTES
        );
        let ctx_direct = QsaWorkspaceInput {
            features: QsaPagedPrefillFeatures {
                chunk_read: QsaPagedChunkRead::Direct,
                ..features(QsaPagedIndexer::TensorCore)
            },
            prompt: prompt_1m,
            q_heads: 6,
            kv_heads: 1,
            head_dim: INT8_KV_HEAD_DIM,
        };
        let ws_1m = workspace_bytes(ctx_direct)?;
        assert!(ws_1m >= TC_WORKSPACE_BYTES);
        let ctx_gqa4 = QsaWorkspaceInput {
            q_heads: 4,
            kv_heads: 1,
            ..ctx_direct
        };
        let ws_1m_gqa4 = workspace_bytes(ctx_gqa4)?;
        assert!(ws_1m_gqa4 >= TC_WORKSPACE_BYTES);
        let over_limit = prompt(&[4096], &[1_048_580]);
        let ctx_over = QsaWorkspaceInput {
            prompt: over_limit,
            ..ctx_direct
        };
        assert!(workspace_bytes(ctx_over).is_err());
        Ok(())
    }

    #[test]
    fn qsa_workspace_kernel_geometry_matches_allocation_contract() {
        let tc = include_str!("../v100/qsa_indexer.rs");
        assert!(tc.contains("const WORKSPACE_BYTES: usize = 128 << 20;"));
        assert!(tc.contains("const QUERY_TILE: usize = 32;"));
        assert!(tc.contains("const KEY_TILE: usize = 64;"));
        assert!(tc.contains("pub(crate) const MAX_INDEX_BLOCKS: usize = 1 << 18;"));
        let tc_cu = include_str!("../cuda/v100/qsa_indexer.cu");
        assert!(tc_cu.contains("constexpr int MAX_BLOCKS = 1 << 18;"));
        let gemm = include_str!("../v100/qsa_indexer_gemm.rs");
        assert!(gemm.contains("score_tile_bytes: 64 * MIB,"));
        assert!(gemm.contains("logits_workspace_bytes: 128 * MIB,"));
        assert!(gemm.contains("cublas_min_rows: 512,"));
        assert!(gemm.contains("cublas_min_score_elements: 1 << 20,"));
        let grouped = include_str!("../cuda/v100/qsa_grouped.cu");
        assert!(grouped.contains("constexpr int ROWS = 48;"));
        assert!(grouped.contains("constexpr int STEP_BLOCKS = 16;"));
        let warp = include_str!("../cuda/v100/qsa_decode_attn.cu");
        assert!(warp.contains("constexpr int MAX_HPW = 6;"));
        assert!(warp.contains("constexpr int TARGET_CTAS = 160;"));
        assert!(warp.contains("constexpr int MAX_SPLITS = 256;"));
    }
}
