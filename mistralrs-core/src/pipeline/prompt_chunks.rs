use std::sync::OnceLock;

use crate::{
    paged_attention::block_hash::{MultiModalFeature, MultimodalAttentionPolicy},
    prefix_cacher::{
        paged_recurrent_checkpoint_budget, paged_recurrent_fine_checkpoints,
        PAGED_RECURRENT_CHECKPOINTS_PER_OWNER, PAGED_RECURRENT_CHECKPOINT_ANCHORS,
    },
    speculative::{target::clamp_speculative_prefix_cache_hit, SpeculativePrefixReplay},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptChunkPlan {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) attention_policy: MultimodalAttentionPolicy,
}

pub(crate) struct RecurrentCheckpointCapture<'a> {
    pub(crate) total_len: usize,
    pub(crate) prefix_len: usize,
    pub(crate) block_size: Option<usize>,
    pub(crate) replay: SpeculativePrefixReplay,
    pub(crate) features: &'a [MultiModalFeature],
    pub(crate) chunk: PromptChunkPlan,
}

pub(crate) fn next_prompt_chunk_group(
    plan_indices: &[usize],
    chunk_plans: &[Vec<PromptChunkPlan>],
    require_uniform_query_len: bool,
) -> Option<(Vec<usize>, MultimodalAttentionPolicy, bool)> {
    let (attention_policy, is_final, query_len) =
        plan_indices
            .iter()
            .zip(chunk_plans)
            .find_map(|(&plan_idx, plan)| {
                plan.get(plan_idx).map(|chunk| {
                    (
                        chunk.attention_policy,
                        plan_idx + 1 == plan.len(),
                        chunk.end - chunk.start,
                    )
                })
            })?;
    let active_indices = plan_indices
        .iter()
        .zip(chunk_plans)
        .enumerate()
        .filter_map(|(idx, (&plan_idx, plan))| {
            plan.get(plan_idx)
                .filter(|chunk| {
                    chunk.attention_policy == attention_policy
                        && (plan_idx + 1 == plan.len()) == is_final
                        && (!require_uniform_query_len || chunk.end - chunk.start == query_len)
                })
                .map(|_| idx)
        })
        .collect();
    Some((active_indices, attention_policy, is_final))
}

fn noncausal_component_end(
    pos: usize,
    total_len: usize,
    features: &[&MultiModalFeature],
) -> Option<usize> {
    let mut end = features
        .iter()
        .filter(|feature| {
            feature.attention_policy == MultimodalAttentionPolicy::NonCausal
                && feature.offset <= pos
                && feature.end() > pos
        })
        .map(|feature| feature.end())
        .max()?
        .min(total_len);

    loop {
        let extended_end = features
            .iter()
            .filter(|feature| {
                feature.attention_policy == MultimodalAttentionPolicy::NonCausal
                    && feature.offset < end
                    && feature.end() > pos
            })
            .map(|feature| feature.end())
            .max()
            .unwrap_or(end)
            .min(total_len);
        if extended_end == end {
            return Some(end);
        }
        end = extended_end;
    }
}

fn causal_unsplittable_component_end(
    pos: usize,
    total_len: usize,
    features: &[&MultiModalFeature],
) -> Option<usize> {
    let mut end = features
        .iter()
        .filter(|feature| {
            feature.attention_policy == MultimodalAttentionPolicy::Causal
                && !feature.splittable
                && feature.offset <= pos
                && feature.end() > pos
        })
        .map(|feature| feature.end())
        .max()?
        .min(total_len);

    loop {
        let extended_end = features
            .iter()
            .filter(|feature| {
                feature.attention_policy == MultimodalAttentionPolicy::Causal
                    && !feature.splittable
                    && feature.offset < end
                    && feature.end() > pos
            })
            .map(|feature| feature.end())
            .max()
            .unwrap_or(end)
            .min(total_len);
        if extended_end == end {
            return Some(end);
        }
        end = extended_end;
    }
}

fn normalize_prefix_boundary(
    mut boundary: usize,
    block_size: usize,
    features: &[&MultiModalFeature],
) -> usize {
    for feature in features.iter().rev() {
        if feature.offset < boundary && boundary < feature.end() {
            boundary = feature.offset / block_size * block_size;
        }
    }
    boundary
}

pub(crate) fn effective_recurrent_prefix_boundary(
    max_cached_tokens: usize,
    minimum_exclusive: usize,
    block_size: usize,
    replay: SpeculativePrefixReplay,
    features: &[MultiModalFeature],
) -> Option<usize> {
    if block_size == 0 || max_cached_tokens == 0 {
        return None;
    }
    let mut features = features.iter().collect::<Vec<_>>();
    features.sort_by_key(|feature| feature.offset);
    let max_cached_tokens = normalize_prefix_boundary(max_cached_tokens, block_size, &features);
    let replay_boundary = clamp_speculative_prefix_cache_hit(max_cached_tokens, block_size, replay);
    let replay_boundary = normalize_prefix_boundary(replay_boundary, block_size, &features);
    (minimum_exclusive < replay_boundary).then_some(replay_boundary)
}

/// Long prompts run in one bigger forward: two 4096-token forwards cost more than an 8192-token one.
// Well under 65,536: a prompt that leaves room for its output in a 64K window is a few tokens short of it.
const LONG_PROMPT_TOKENS: usize = 32_768;
const LONG_PROMPT_CHUNK: usize = 8192;
// A 128K prompt that leaves room for its output is a few tokens short of 131,072; the GGUF routed prefill gains 5% there.
const VERY_LONG_PROMPT_TOKENS: usize = 122_880;
// The routed expert copy is decoded once per chunk and layer, so wider chunks spread it over more tokens (+1.7 GB a GPU).
const VERY_LONG_PROMPT_CHUNK: usize = 16_384;
// At --max-seqs 16 the wider forward peaked ~150 MiB short of a V100's 32 GB.
const LONG_PROMPT_MAX_SEQS: usize = 8;
/// Set to `0` to keep the scheduler's chunk size on long prompts, or to a positive token count to choose one
/// long-prompt chunk size for every prompt of 32,768 tokens and more (no 16384 tier), at any `--max-seqs`.
const LONG_CHUNK_ENV: &str = "MISTRALRS_V100_LONG_CHUNK";
const GDN_CHUNK_ALIGNMENT: usize = 64;

fn recurrent_grid_anchors(total_len: usize) -> Vec<usize> {
    let slots = PAGED_RECURRENT_CHECKPOINTS_PER_OWNER - 1;
    // Completed chunks keep short suffixes from changing the checkpoint grid.
    let frontier = total_len / LONG_PROMPT_CHUNK * LONG_PROMPT_CHUNK;
    let stride = (frontier / slots)
        .next_power_of_two()
        .max(LONG_PROMPT_CHUNK);
    let mut anchors = (stride..=total_len)
        .step_by(stride)
        .take(slots)
        .collect::<Vec<_>>();
    let first_anchor = PAGED_RECURRENT_CHECKPOINT_ANCHORS[0];
    if anchors.len() < slots && first_anchor <= total_len && !anchors.contains(&first_anchor) {
        anchors.push(first_anchor);
    }
    anchors.sort_unstable();
    anchors
}

/// How far before a hybrid prompt's end its recurrent checkpoint sits, so a follow-up forking that close still hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointMargin {
    tokens: usize,
    // Shorter prompts keep the upstream boundary: the margin turns their 1-32 token tail into a 65-96 token forward.
    min_prompt: usize,
    // Only prompts long enough to hold several scheduler chunks profit from a wider one.
    long_prompt_chunk: usize,
    // Wider still on prompts of VERY_LONG_PROMPT_TOKENS and more, for the models that profit from it.
    very_long_prompt_chunk: usize,
    grid_checkpoints: bool,
    fine_checkpoints: bool,
}

impl CheckpointMargin {
    /// The last block boundary before the final token.
    pub(crate) const NONE: Self = Self {
        tokens: 0,
        min_prompt: 0,
        long_prompt_chunk: 0,
        very_long_prompt_chunk: 0,
        grid_checkpoints: false,
        fine_checkpoints: true,
    };
    /// 64 tokens of fork room on prompts of 8K tokens and more.
    pub(crate) const V100: Self = Self {
        tokens: 64,
        min_prompt: 8192,
        long_prompt_chunk: LONG_PROMPT_CHUNK,
        very_long_prompt_chunk: 0,
        grid_checkpoints: false,
        fine_checkpoints: true,
    };

    /// Runtime margin with the long-prompt chunk a scheduler of `max_num_seqs` sequences may use.
    pub(crate) fn for_max_seqs(max_num_seqs: usize) -> Self {
        if !crate::v100::enabled() {
            return Self::NONE;
        }
        static LONG_CHUNK: OnceLock<Option<usize>> = OnceLock::new();
        let explicit = *LONG_CHUNK.get_or_init(|| {
            std::env::var(LONG_CHUNK_ENV)
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        });
        static VERY_LONG_CHUNK: OnceLock<usize> = OnceLock::new();
        let very_long = *VERY_LONG_CHUNK.get_or_init(|| {
            let decodes_copies = mistralrs_quant::GgufIqPolicy::from_env()
                .is_ok_and(|policy| policy.decodes_expert_copies(VERY_LONG_PROMPT_CHUNK));
            if decodes_copies {
                VERY_LONG_PROMPT_CHUNK
            } else {
                0
            }
        });
        Self::V100
            .with_grid_checkpoints(paged_recurrent_checkpoint_budget() > 0)
            .with_fine_checkpoints(paged_recurrent_fine_checkpoints())
            .with_very_long_prompt_chunk(very_long)
            .with_long_prompt_chunk(explicit, max_num_seqs)
    }

    fn with_very_long_prompt_chunk(self, chunk: usize) -> Self {
        Self {
            very_long_prompt_chunk: chunk,
            ..self
        }
    }

    fn with_grid_checkpoints(self, grid_checkpoints: bool) -> Self {
        Self {
            grid_checkpoints,
            ..self
        }
    }

    fn with_fine_checkpoints(self, fine_checkpoints: bool) -> Self {
        Self {
            fine_checkpoints,
            ..self
        }
    }

    fn grid_only(self, replay: SpeculativePrefixReplay, features: &[MultiModalFeature]) -> bool {
        self.grid_checkpoints
            && !self.fine_checkpoints
            && features.is_empty()
            && replay.preserves_grid()
    }

    pub(crate) fn captures_checkpoint(self, capture: RecurrentCheckpointCapture<'_>) -> bool {
        let RecurrentCheckpointCapture {
            total_len,
            prefix_len,
            block_size,
            replay,
            features,
            chunk,
        } = capture;
        if !self.grid_only(replay, features) {
            return self
                .boundaries(total_len, prefix_len, block_size, replay, features)
                .contains(&chunk.end);
        }
        let Some(block_size) = block_size.filter(|size| *size > 0) else {
            return false;
        };
        if total_len < LONG_PROMPT_TOKENS
            || self.long_prompt_chunk != LONG_PROMPT_CHUNK
            || self.very_long_prompt_chunk != 0
            || chunk.end - chunk.start != LONG_PROMPT_CHUNK
            || !chunk.start.is_multiple_of(LONG_PROMPT_CHUNK)
            || !chunk.end.is_multiple_of(block_size)
            || chunk.end <= prefix_len
        {
            return false;
        }
        recurrent_grid_anchors(total_len).contains(&chunk.end)
            || (chunk.end < total_len && total_len - chunk.end <= chunk.end - chunk.start)
    }

    /// An explicit chunk applies at any `max_num_seqs` and to every long prompt, the default ones only up to
    /// [`LONG_PROMPT_MAX_SEQS`].
    fn with_long_prompt_chunk(self, explicit: Option<usize>, max_num_seqs: usize) -> Self {
        let (long_prompt_chunk, very_long_prompt_chunk) = match explicit {
            Some(chunk) => (chunk, 0),
            None if max_num_seqs <= LONG_PROMPT_MAX_SEQS => {
                (self.long_prompt_chunk, self.very_long_prompt_chunk)
            }
            None => (0, 0),
        };
        Self {
            long_prompt_chunk,
            very_long_prompt_chunk,
            ..self
        }
    }

    fn tokens_for(self, total_len: usize) -> usize {
        if total_len >= self.min_prompt {
            self.tokens
        } else {
            0
        }
    }

    fn chunk_size_for(self, total_len: usize, chunk_size: usize) -> usize {
        if self.long_prompt_chunk == 0 || total_len < LONG_PROMPT_TOKENS {
            return chunk_size;
        }
        if self.very_long_prompt_chunk > 0 && total_len >= VERY_LONG_PROMPT_TOKENS {
            chunk_size.max(self.very_long_prompt_chunk)
        } else {
            chunk_size.max(self.long_prompt_chunk)
        }
    }

    pub(crate) fn boundary(
        self,
        total_len: usize,
        prefix_len: usize,
        block_size: Option<usize>,
        replay: SpeculativePrefixReplay,
        features: &[MultiModalFeature],
    ) -> Option<usize> {
        let block_size = block_size.filter(|size| *size > 0)?;
        let block_size = if self.grid_checkpoints
            && total_len > PAGED_RECURRENT_CHECKPOINT_ANCHORS[0]
            && features.is_empty()
            && replay.preserves_grid()
        {
            block_size.max(GDN_CHUNK_ALIGNMENT)
        } else {
            block_size
        };
        let max_cached_tokens =
            total_len.saturating_sub(1 + self.tokens_for(total_len)) / block_size * block_size;
        effective_recurrent_prefix_boundary(
            max_cached_tokens,
            prefix_len,
            block_size,
            replay,
            features,
        )
        .filter(|boundary| *boundary < total_len)
    }

    fn boundaries(
        self,
        total_len: usize,
        prefix_len: usize,
        block_size: Option<usize>,
        replay: SpeculativePrefixReplay,
        features: &[MultiModalFeature],
    ) -> Vec<usize> {
        let mut boundaries = self
            .boundary(total_len, prefix_len, block_size, replay, features)
            .into_iter()
            .collect::<Vec<_>>();
        if self.grid_checkpoints && features.is_empty() && replay.preserves_grid() {
            if let Some(block_size) = block_size.filter(|size| *size > 0) {
                boundaries.extend(
                    recurrent_grid_anchors(total_len)
                        .into_iter()
                        .map(|anchor| anchor / block_size * block_size)
                        .filter(|anchor| prefix_len < *anchor && *anchor <= total_len),
                );
            }
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }
}

fn cap_at_reusable_boundary(pos: usize, end: usize, boundaries: &[usize]) -> usize {
    boundaries
        .iter()
        .copied()
        .find(|boundary| pos < *boundary && *boundary < end)
        .unwrap_or(end)
}

impl CheckpointMargin {
    /// `block_align` ends text chunks on paged-attention block boundaries. Hybrid models can only
    /// checkpoint recurrent state between forwards, so without this the boundary a prefix lookup asks
    /// for is never observed.
    pub(crate) fn chunk_plan(
        self,
        total_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        block_align: Option<usize>,
        replay: SpeculativePrefixReplay,
        features: &[MultiModalFeature],
    ) -> Vec<PromptChunkPlan> {
        let chunk_size = self.chunk_size_for(total_len, chunk_size);
        let mut pos = prefix_len.min(total_len);
        let mut chunks = Vec::new();
        if self.grid_only(replay, features) {
            while pos < total_len {
                let end = pos.saturating_add(chunk_size).min(total_len);
                chunks.push(PromptChunkPlan {
                    start: pos,
                    end,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                });
                pos = end;
            }
            return chunks;
        }
        // A scheduler replan must remember a tail boundary it has already reached.
        let tail_prefix = if self.grid_checkpoints && features.is_empty() && replay.preserves_grid()
        {
            0
        } else {
            pos
        };
        let tail_boundary = self.boundary(total_len, tail_prefix, block_align, replay, features);
        let reusable_boundaries = self.boundaries(total_len, pos, block_align, replay, features);
        // Past a margin checkpoint nothing else is snapshotted, so the rest of the prompt runs as one forward
        let align_past_checkpoint = self.tokens_for(total_len) == 0;
        let mut features = features
            .iter()
            .filter(|feature| feature.offset < total_len && feature.end() > pos)
            .collect::<Vec<_>>();
        features.sort_by_key(|feature| feature.offset);

        while pos < total_len {
            if let Some(end) = noncausal_component_end(pos, total_len, &features) {
                let end = cap_at_reusable_boundary(pos, end, &reusable_boundaries);
                chunks.push(PromptChunkPlan {
                    start: pos,
                    end,
                    attention_policy: MultimodalAttentionPolicy::NonCausal,
                });
                pos = end;
                continue;
            }

            if let Some(end) = causal_unsplittable_component_end(pos, total_len, &features) {
                let end = features
                    .iter()
                    .filter(|feature| {
                        feature.attention_policy == MultimodalAttentionPolicy::NonCausal
                            && feature.offset > pos
                            && feature.offset < end
                    })
                    .map(|feature| feature.offset)
                    .min()
                    .unwrap_or(end);
                let end = cap_at_reusable_boundary(pos, end, &reusable_boundaries);
                chunks.push(PromptChunkPlan {
                    start: pos,
                    end,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                });
                pos = end;
                continue;
            }

            let active_features = features
                .iter()
                .filter(|feature| feature.offset <= pos && feature.end() > pos)
                .collect::<Vec<_>>();
            if !active_features.is_empty() {
                let attention_policy = if active_features
                    .iter()
                    .any(|feature| feature.attention_policy == MultimodalAttentionPolicy::NonCausal)
                {
                    MultimodalAttentionPolicy::NonCausal
                } else {
                    MultimodalAttentionPolicy::Causal
                };
                let next_feature_start = features
                    .iter()
                    .filter(|feature| feature.offset > pos)
                    .map(|feature| feature.offset)
                    .min()
                    .unwrap_or(total_len);
                let next_feature_end = active_features
                    .iter()
                    .map(|feature| feature.end())
                    .min()
                    .unwrap_or(total_len);
                let end = next_feature_start
                    .min(next_feature_end)
                    .min(pos.saturating_add(chunk_size))
                    .min(total_len);
                let end = cap_at_reusable_boundary(pos, end, &reusable_boundaries);
                chunks.push(PromptChunkPlan {
                    start: pos,
                    end,
                    attention_policy,
                });
                pos = end;
                continue;
            }

            let next_feature_start = features
                .iter()
                .filter(|feature| feature.offset > pos)
                .map(|feature| feature.offset)
                .min()
                .unwrap_or(total_len);
            let mut end = (pos + chunk_size).min(next_feature_start).min(total_len);
            let past_checkpoint = tail_boundary.is_some_and(|boundary| pos >= boundary);
            if let Some(block_size) = block_align
                .filter(|size| *size > 0)
                .filter(|_| align_past_checkpoint || !past_checkpoint)
            {
                let aligned = end / block_size * block_size;
                if aligned > pos && aligned < end {
                    end = aligned;
                }
            }
            end = cap_at_reusable_boundary(pos, end, &reusable_boundaries);
            chunks.push(PromptChunkPlan {
                start: pos,
                end,
                attention_policy: MultimodalAttentionPolicy::Causal,
            });
            pos = end;
        }

        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::block_hash::MultimodalKind;

    const MAX_ADAPTIVE_PROMPT: usize = 262_144;
    const REPLANNING_BLOCK_SIZE: usize = 32;

    fn natural_trace(
        margin: CheckpointMargin,
        total: usize,
        prefix: usize,
        alignment: Option<usize>,
    ) -> Vec<PromptChunkPlan> {
        let mut position = prefix;
        let mut trace = Vec::new();
        while position < total {
            let chunk = margin.chunk_plan(
                total,
                position,
                4096,
                alignment,
                SpeculativePrefixReplay::NotRequired,
                &[],
            )[0];
            assert_eq!(chunk.start, position);
            assert!(position < chunk.end && chunk.end <= total);
            position = chunk.end;
            trace.push(chunk);
        }
        trace
    }

    fn natural_capture_points(
        margin: CheckpointMargin,
        total: usize,
        trace: &[PromptChunkPlan],
    ) -> Vec<usize> {
        trace
            .iter()
            .filter(|&&chunk| {
                margin.captures_checkpoint(RecurrentCheckpointCapture {
                    total_len: total,
                    prefix_len: 0,
                    block_size: Some(REPLANNING_BLOCK_SIZE),
                    replay: SpeculativePrefixReplay::NotRequired,
                    features: &[],
                    chunk,
                })
            })
            .map(|chunk| chunk.end)
            .collect()
    }

    #[test]
    fn natural_grid_replanning_matches_uncached_forward_boundaries() {
        let cold = CheckpointMargin::V100;
        let grid = cold
            .with_grid_checkpoints(true)
            .with_fine_checkpoints(false);
        for total in [251, 32_768, 33_019, 65_536, 65_787, 131_072, 131_195] {
            let reference = natural_trace(cold, total, 0, None);
            let candidate = natural_trace(grid, total, 0, Some(REPLANNING_BLOCK_SIZE));
            assert_eq!(candidate, reference, "total={total}");
            let points = natural_capture_points(grid, total, &candidate);
            assert!(points.len() <= PAGED_RECURRENT_CHECKPOINTS_PER_OWNER);
            for prefix in points.into_iter().filter(|&point| point < total) {
                let expected = reference
                    .iter()
                    .copied()
                    .filter(|chunk| chunk.start >= prefix)
                    .collect::<Vec<_>>();
                assert_eq!(
                    natural_trace(grid, total, prefix, Some(REPLANNING_BLOCK_SIZE)),
                    expected,
                    "total={total} prefix={prefix}",
                );
            }
        }
    }

    #[test]
    fn natural_grid_retains_the_last_natural_boundary_before_exact_repeats() {
        let grid = CheckpointMargin::V100
            .with_grid_checkpoints(true)
            .with_fine_checkpoints(false);
        for total in [32_768, 33_019, 65_536, 65_787, 131_072, 131_195] {
            let trace = natural_trace(grid, total, 0, Some(REPLANNING_BLOCK_SIZE));
            let points = natural_capture_points(grid, total, &trace);
            let latest = points.iter().copied().filter(|&point| point < total).max();
            assert_eq!(
                latest,
                Some((total - 1) / LONG_PROMPT_CHUNK * LONG_PROMPT_CHUNK)
            );
            assert!(total - latest.unwrap() <= LONG_PROMPT_CHUNK);
            assert!(points
                .iter()
                .all(|point| point.is_multiple_of(LONG_PROMPT_CHUNK)));
        }
    }

    #[test]
    fn natural_grid_growth_and_document_forks_resume_on_cold_boundaries() {
        let cold = CheckpointMargin::V100;
        let grid = cold
            .with_grid_checkpoints(true)
            .with_fine_checkpoints(false);
        for (producer, target, common) in [
            (32_832, 33_019, 32_768),
            (33_019, 33_425, 33_019),
            (73_600, 73_750, 73_600),
            (131_136, 131_451, 131_136),
            (32_768, 32_768, 30_720),
            (131_072, 131_072, 98_304),
        ] {
            let source = natural_trace(grid, producer, 0, Some(REPLANNING_BLOCK_SIZE));
            let prefix = natural_capture_points(grid, producer, &source)
                .into_iter()
                .filter(|&point| point <= common && point < target)
                .max()
                .unwrap();
            let expected = natural_trace(cold, target, 0, None)
                .into_iter()
                .filter(|chunk| chunk.start >= prefix)
                .collect::<Vec<_>>();
            assert_eq!(
                natural_trace(grid, target, prefix, Some(REPLANNING_BLOCK_SIZE)),
                expected,
                "producer={producer} target={target} prefix={prefix}",
            );
        }
    }

    #[test]
    fn natural_grid_capture_requires_an_executed_full_chunk_in_the_fixed_profile() {
        let grid = CheckpointMargin::V100
            .with_grid_checkpoints(true)
            .with_fine_checkpoints(false);
        let capture = |margin: CheckpointMargin, total, start, end| {
            margin.captures_checkpoint(RecurrentCheckpointCapture {
                total_len: total,
                prefix_len: 0,
                block_size: Some(REPLANNING_BLOCK_SIZE),
                replay: SpeculativePrefixReplay::NotRequired,
                features: &[],
                chunk: PromptChunkPlan {
                    start,
                    end,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
            })
        };
        assert!(capture(grid, 33_019, 24_576, 32_768));
        assert!(!capture(grid, 33_019, 32_768, 33_019));
        assert!(!capture(grid, 16_000, 0, 8192));
        assert!(!capture(
            grid.with_long_prompt_chunk(Some(4096), 1),
            33_019,
            24_576,
            32_768
        ));
        assert!(!capture(
            grid.with_very_long_prompt_chunk(16_384),
            131_195,
            122_880,
            131_072
        ));
        assert_eq!(
            CheckpointMargin::V100
                .with_fine_checkpoints(false)
                .chunk_plan(
                    33_019,
                    0,
                    4096,
                    Some(REPLANNING_BLOCK_SIZE),
                    SpeculativePrefixReplay::NotRequired,
                    &[],
                ),
            CheckpointMargin::V100.chunk_plan(
                33_019,
                0,
                4096,
                Some(REPLANNING_BLOCK_SIZE),
                SpeculativePrefixReplay::NotRequired,
                &[],
            ),
        );
    }

    fn feature(
        offset: usize,
        length: usize,
        attention_policy: MultimodalAttentionPolicy,
    ) -> MultiModalFeature {
        MultiModalFeature {
            kind: MultimodalKind::Image,
            item_range: 0..1,
            hashes: vec![1],
            offset,
            length,
            attention_policy,
            splittable: false,
        }
    }

    fn policies(chunks: Vec<PromptChunkPlan>) -> Vec<(usize, usize, MultimodalAttentionPolicy)> {
        chunks
            .into_iter()
            .map(|chunk| (chunk.start, chunk.end, chunk.attention_policy))
            .collect()
    }

    #[test]
    fn chunk_groups_do_not_mix_final_and_nonfinal_sequences() {
        let plans = vec![
            vec![PromptChunkPlan {
                start: 0,
                end: 4,
                attention_policy: MultimodalAttentionPolicy::Causal,
            }],
            vec![
                PromptChunkPlan {
                    start: 0,
                    end: 2,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 2,
                    end: 4,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
            ],
        ];

        assert_eq!(
            next_prompt_chunk_group(&[0, 0], &plans, false),
            Some((vec![0], MultimodalAttentionPolicy::Causal, true))
        );
        assert_eq!(
            next_prompt_chunk_group(&[1, 0], &plans, false),
            Some((vec![1], MultimodalAttentionPolicy::Causal, false))
        );
    }

    #[test]
    fn uniform_chunk_group_separates_unequal_final_tails() {
        let plans = vec![
            vec![
                PromptChunkPlan {
                    start: 0,
                    end: 4,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 4,
                    end: 5,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
            ],
            vec![
                PromptChunkPlan {
                    start: 0,
                    end: 4,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 4,
                    end: 7,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
            ],
        ];

        assert_eq!(
            next_prompt_chunk_group(&[1, 1], &plans, false),
            Some((vec![0, 1], MultimodalAttentionPolicy::Causal, true))
        );
        assert_eq!(
            next_prompt_chunk_group(&[1, 1], &plans, true),
            Some((vec![0], MultimodalAttentionPolicy::Causal, true))
        );
    }

    #[test]
    fn keeps_media_spans_policy_homogeneous() {
        let chunks = CheckpointMargin::NONE.chunk_plan(
            25,
            0,
            8,
            None,
            SpeculativePrefixReplay::NotRequired,
            &[feature(10, 6, MultimodalAttentionPolicy::NonCausal)],
        );

        assert_eq!(
            chunks,
            vec![
                PromptChunkPlan {
                    start: 0,
                    end: 8,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 8,
                    end: 10,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 10,
                    end: 16,
                    attention_policy: MultimodalAttentionPolicy::NonCausal,
                },
                PromptChunkPlan {
                    start: 16,
                    end: 24,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
                PromptChunkPlan {
                    start: 24,
                    end: 25,
                    attention_policy: MultimodalAttentionPolicy::Causal,
                },
            ]
        );
    }

    #[test]
    fn only_splittable_causal_media_respects_chunk_size() {
        let unsplittable = feature(2, 10, MultimodalAttentionPolicy::Causal);
        let mut splittable = unsplittable.clone();
        splittable.splittable = true;

        assert_eq!(
            policies(CheckpointMargin::NONE.chunk_plan(
                16,
                0,
                4,
                None,
                SpeculativePrefixReplay::NotRequired,
                &[unsplittable],
            )),
            vec![
                (0, 2, MultimodalAttentionPolicy::Causal),
                (2, 12, MultimodalAttentionPolicy::Causal),
                (12, 16, MultimodalAttentionPolicy::Causal),
            ]
        );
        assert_eq!(
            policies(CheckpointMargin::NONE.chunk_plan(
                16,
                0,
                4,
                None,
                SpeculativePrefixReplay::NotRequired,
                &[splittable],
            )),
            vec![
                (0, 2, MultimodalAttentionPolicy::Causal),
                (2, 6, MultimodalAttentionPolicy::Causal),
                (6, 10, MultimodalAttentionPolicy::Causal),
                (10, 12, MultimodalAttentionPolicy::Causal),
                (12, 16, MultimodalAttentionPolicy::Causal),
            ]
        );
    }

    #[test]
    fn overlapping_unsplittable_causal_media_keeps_its_atomic_boundary() {
        let unsplittable = feature(2, 10, MultimodalAttentionPolicy::Causal);
        let mut splittable = feature(2, 4, MultimodalAttentionPolicy::Causal);
        splittable.splittable = true;

        assert_eq!(
            policies(CheckpointMargin::NONE.chunk_plan(
                16,
                0,
                4,
                None,
                SpeculativePrefixReplay::NotRequired,
                &[unsplittable, splittable],
            )),
            vec![
                (0, 2, MultimodalAttentionPolicy::Causal),
                (2, 12, MultimodalAttentionPolicy::Causal),
                (12, 16, MultimodalAttentionPolicy::Causal),
            ]
        );
    }

    #[test]
    fn overlapping_noncausal_media_is_one_atomic_chunk() {
        let chunks = CheckpointMargin::NONE.chunk_plan(
            20,
            0,
            8,
            None,
            SpeculativePrefixReplay::NotRequired,
            &[
                feature(4, 8, MultimodalAttentionPolicy::NonCausal),
                feature(8, 4, MultimodalAttentionPolicy::NonCausal),
            ],
        );

        assert_eq!(
            policies(chunks),
            vec![
                (0, 4, MultimodalAttentionPolicy::Causal),
                (4, 12, MultimodalAttentionPolicy::NonCausal),
                (12, 20, MultimodalAttentionPolicy::Causal),
            ]
        );
    }

    #[test]
    fn transitively_overlapping_noncausal_media_is_one_atomic_chunk() {
        let chunks = CheckpointMargin::NONE.chunk_plan(
            24,
            0,
            8,
            None,
            SpeculativePrefixReplay::NotRequired,
            &[
                feature(4, 6, MultimodalAttentionPolicy::NonCausal),
                feature(8, 6, MultimodalAttentionPolicy::NonCausal),
                feature(13, 5, MultimodalAttentionPolicy::NonCausal),
            ],
        );

        assert_eq!(
            policies(chunks),
            vec![
                (0, 4, MultimodalAttentionPolicy::Causal),
                (4, 18, MultimodalAttentionPolicy::NonCausal),
                (18, 24, MultimodalAttentionPolicy::Causal),
            ]
        );
    }

    #[test]
    fn mixed_overlapping_policies_use_non_causal() {
        let chunks = CheckpointMargin::NONE.chunk_plan(
            14,
            0,
            8,
            None,
            SpeculativePrefixReplay::NotRequired,
            &[
                feature(2, 8, MultimodalAttentionPolicy::Causal),
                feature(4, 4, MultimodalAttentionPolicy::NonCausal),
            ],
        );

        assert_eq!(
            policies(chunks),
            vec![
                (0, 2, MultimodalAttentionPolicy::Causal),
                (2, 4, MultimodalAttentionPolicy::Causal),
                (4, 8, MultimodalAttentionPolicy::NonCausal),
                (8, 10, MultimodalAttentionPolicy::Causal),
                (10, 14, MultimodalAttentionPolicy::Causal),
            ]
        );
    }

    #[test]
    fn block_align_splits_the_prompt_tail() {
        let spans = |plan: Vec<PromptChunkPlan>| {
            plan.into_iter()
                .map(|chunk| (chunk.start, chunk.end))
                .collect::<Vec<_>>()
        };

        assert_eq!(
            spans(CheckpointMargin::NONE.chunk_plan(
                65,
                0,
                4096,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            )),
            vec![(0, 64), (64, 65)]
        );
        assert_eq!(
            spans(CheckpointMargin::NONE.chunk_plan(
                64,
                0,
                4096,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            )),
            vec![(0, 32), (32, 64)]
        );
        // Shorter than one block: nothing to snapshot, so do not split.
        assert_eq!(
            spans(CheckpointMargin::NONE.chunk_plan(
                20,
                0,
                4096,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            )),
            vec![(0, 20)]
        );
        assert_eq!(
            spans(CheckpointMargin::NONE.chunk_plan(
                6712,
                0,
                4096,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            )),
            vec![(0, 4096), (4096, 6688), (6688, 6712)]
        );
        assert_eq!(
            spans(CheckpointMargin::NONE.chunk_plan(
                65,
                0,
                4096,
                None,
                SpeculativePrefixReplay::NotRequired,
                &[],
            )),
            vec![(0, 65)]
        );
    }

    #[test]
    fn block_aligned_long_prompt_exposes_the_maximum_reusable_prefix() {
        let spans = CheckpointMargin::NONE
            .chunk_plan(
                65_536,
                0,
                4096,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            )
            .into_iter()
            .map(|chunk| (chunk.start, chunk.end))
            .collect::<Vec<_>>();

        assert_eq!(spans.len(), 17);
        assert_eq!(
            spans[spans.len() - 2..],
            [(61_440, 65_504), (65_504, 65_536)]
        );
    }

    #[test]
    fn target_checkpoint_boundary_handles_aligned_and_unaligned_prompts() {
        assert_eq!(
            CheckpointMargin::NONE.boundary(
                65_536,
                0,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            ),
            Some(65_504)
        );
        assert_eq!(
            CheckpointMargin::NONE.boundary(
                65_537,
                0,
                Some(32),
                SpeculativePrefixReplay::NotRequired,
                &[],
            ),
            Some(65_536)
        );
    }

    #[test]
    fn suffix_replay_checkpoint_boundary_handles_aligned_and_unaligned_prompts() {
        let replay = SpeculativePrefixReplay::Suffix(2048);
        assert_eq!(
            CheckpointMargin::NONE.boundary(65_536, 0, Some(32), replay, &[]),
            Some(63_456)
        );
        assert_eq!(
            CheckpointMargin::NONE.boundary(65_537, 0, Some(32), replay, &[]),
            Some(63_488)
        );

        let aligned = CheckpointMargin::NONE.chunk_plan(65_536, 0, 4096, Some(32), replay, &[]);
        let unaligned = CheckpointMargin::NONE.chunk_plan(65_537, 0, 4096, Some(32), replay, &[]);
        assert!(aligned.iter().any(|chunk| chunk.end == 63_456));
        assert!(unaligned.iter().any(|chunk| chunk.end == 63_488));
    }

    #[test]
    fn v100_margin_moves_long_prompt_checkpoints_and_keeps_one_tail_forward() {
        let spans = |plan: Vec<PromptChunkPlan>| {
            plan.into_iter()
                .map(|chunk| (chunk.start, chunk.end))
                .collect::<Vec<_>>()
        };
        let none = SpeculativePrefixReplay::NotRequired;
        let margin = CheckpointMargin::V100;
        assert_eq!(
            spans(margin.chunk_plan(10_000, 0, 4096, Some(32), none, &[])),
            vec![(0, 4096), (4096, 8192), (8192, 9920), (9920, 10_000)]
        );
        // Short prompts keep the upstream plan and its 1-32 token tail.
        for len in [64, 1541, 6712] {
            assert_eq!(
                spans(margin.chunk_plan(len, 0, 4096, Some(32), none, &[])),
                spans(CheckpointMargin::NONE.chunk_plan(len, 0, 4096, Some(32), none, &[]))
            );
        }
        assert_eq!(
            margin.boundary(65_536, 0, Some(32), none, &[]),
            Some(65_440)
        );
        assert_eq!(
            margin.boundary(65_537, 0, Some(32), none, &[]),
            Some(65_472)
        );
        let replay = SpeculativePrefixReplay::Suffix(2048);
        assert_eq!(
            margin.boundary(65_536, 0, Some(32), replay, &[]),
            Some(63_392)
        );
        assert_eq!(
            margin.boundary(65_537, 0, Some(32), replay, &[]),
            Some(63_424)
        );
    }

    #[test]
    fn grid_checkpoints_cover_long_forks_and_preserve_tail_boundary() {
        let margin = CheckpointMargin::V100.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        assert_eq!(
            margin.boundaries(131_072, 0, Some(32), none, &[]),
            vec![16_384, 32_768, 65_536, 98_304, 130_944, 131_072]
        );
        assert_eq!(
            margin.boundaries(32_768, 0, Some(32), none, &[]),
            vec![8192, 16_384, 24_576, 32_640, 32_768]
        );
        assert_eq!(
            margin.boundaries(131_072, 98_304, Some(32), none, &[]),
            vec![130_944, 131_072]
        );
        let ends = margin
            .chunk_plan(131_072, 0, 8192, Some(32), none, &[])
            .into_iter()
            .map(|chunk| chunk.end)
            .collect::<Vec<_>>();
        for boundary in margin.boundaries(131_072, 0, Some(32), none, &[]) {
            assert!(ends.contains(&boundary));
        }
        let unaligned = margin.chunk_plan(131_072, 0, 20_000, Some(32), none, &[]);
        for boundary in margin.boundaries(131_072, 0, Some(32), none, &[]) {
            assert!(unaligned.iter().any(|chunk| chunk.end == boundary));
        }
    }

    #[test]
    fn adaptive_grid_anchors_follow_completed_chunk_frontiers() {
        for (tokens, expected) in [
            (32_768, vec![8192, 16_384, 24_576, 32_768]),
            (65_536, vec![16_384, 32_768, 49_152, 65_536]),
            (131_072, vec![16_384, 32_768, 65_536, 98_304, 131_072]),
            (49_152 - 1, vec![8192, 16_384, 24_576, 32_768, 40_960]),
            (49_152, vec![16_384, 32_768, 49_152]),
            (90_112 - 1, vec![16_384, 32_768, 49_152, 65_536, 81_920]),
            (90_112, vec![16_384, 32_768, 65_536]),
            (172_032 - 1, vec![32_768, 65_536, 98_304, 131_072, 163_840]),
            (172_032, vec![16_384, 65_536, 131_072]),
        ] {
            assert_eq!(recurrent_grid_anchors(tokens), expected);
        }
        for tokens in [32_768, 65_536, 131_072, 49_152, 90_112, 172_032] {
            for extra in [1, 96, LONG_PROMPT_CHUNK - 1] {
                assert_eq!(
                    recurrent_grid_anchors(tokens),
                    recurrent_grid_anchors(tokens + extra),
                );
            }
        }
    }

    #[test]
    fn adaptive_grid_boundaries_stay_bounded_at_every_supported_length() {
        let margin = CheckpointMargin::V100.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        for tokens in 0..=MAX_ADAPTIVE_PROMPT {
            let all = margin.boundaries(tokens, 0, Some(32), none, &[]);
            assert!(all.len() <= PAGED_RECURRENT_CHECKPOINTS_PER_OWNER);
            assert!(all.iter().all(|boundary| 0 < *boundary
                && *boundary <= tokens
                && boundary.is_multiple_of(32)));
            assert!(all.windows(2).all(|pair| pair[0] < pair[1]));
            if tokens > PAGED_RECURRENT_CHECKPOINT_ANCHORS[0] {
                assert!(all
                    .iter()
                    .all(|boundary| boundary.is_multiple_of(GDN_CHUNK_ALIGNMENT)));
            }
            for prefix in [tokens / 2, tokens, tokens + 1] {
                assert_eq!(
                    margin.boundaries(tokens, prefix, Some(32), none, &[]),
                    all.iter()
                        .copied()
                        .filter(|boundary| prefix < *boundary)
                        .collect::<Vec<_>>(),
                );
            }
        }
        for block_size in [None, Some(0)] {
            assert!(margin
                .boundaries(MAX_ADAPTIVE_PROMPT, 0, block_size, none, &[])
                .is_empty());
        }
    }

    #[test]
    fn adaptive_grid_reuses_shared_document_chunks_without_more_forwards() {
        let margin = CheckpointMargin::V100.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        for (tokens, expected_ends) in [
            (32_832, vec![8192, 16_384, 24_576, 32_704, 32_768, 32_832]),
            (32_864, vec![8192, 16_384, 24_576, 32_768, 32_864]),
        ] {
            let plan = margin.chunk_plan(tokens, 0, 8192, Some(32), none, &[]);
            assert_eq!(
                plan.iter().map(|chunk| chunk.end).collect::<Vec<_>>(),
                expected_ends,
            );
            let anchors = margin.boundaries(tokens, 0, Some(32), none, &[]);
            assert_eq!(
                anchors
                    .iter()
                    .copied()
                    .filter(|anchor| *anchor <= 30 * 1024)
                    .max(),
                Some(24_576),
            );
            assert!(anchors
                .iter()
                .all(|anchor| plan.iter().any(|chunk| chunk.end == *anchor)));
        }
    }

    #[test]
    fn grid_tail_alignment_preserves_legacy_and_resumed_prefix_bounds() {
        let legacy = CheckpointMargin::V100;
        let grid = legacy.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        for (tokens, old_boundary, new_boundary) in
            [(32_768, 32_672, 32_640), (33_019, 32_928, 32_896)]
        {
            assert_eq!(
                legacy.boundary(tokens, 0, Some(32), none, &[]),
                Some(old_boundary)
            );
            assert_eq!(
                grid.boundary(tokens, 0, Some(32), none, &[]),
                Some(new_boundary)
            );
            for block_size in [16, 32, 64, 128] {
                for boundary in grid.boundaries(tokens, 0, Some(block_size), none, &[]) {
                    assert!(boundary.is_multiple_of(GDN_CHUNK_ALIGNMENT));
                    assert!(boundary.is_multiple_of(block_size));
                }
            }
        }
        let first_anchor = PAGED_RECURRENT_CHECKPOINT_ANCHORS[0];
        assert_eq!(
            grid.boundary(first_anchor, 0, Some(32), none, &[]),
            legacy.boundary(first_anchor, 0, Some(32), none, &[])
        );
        for prefix in [0, 32_768, 32_832, 32_896, 32_928, 33_019, 33_020] {
            let boundaries = grid.boundaries(33_019, prefix, Some(32), none, &[]);
            assert!(boundaries
                .iter()
                .all(|boundary| prefix < *boundary && *boundary <= 33_019));
            let plan = grid.chunk_plan(33_019, prefix, 8192, Some(32), none, &[]);
            assert!(plan.iter().all(|chunk| prefix <= chunk.start
                && chunk.start < chunk.end
                && chunk.end <= 33_019));
            assert_eq!(
                plan.first().map(|chunk| chunk.start),
                (prefix < 33_019).then_some(prefix)
            );
        }
    }

    fn replanned_chunks(
        margin: CheckpointMargin,
        tokens: usize,
        prefix: usize,
        replay: SpeculativePrefixReplay,
        features: &[MultiModalFeature],
    ) -> Vec<PromptChunkPlan> {
        let mut pos = prefix;
        let mut chunks = Vec::new();
        while pos < tokens {
            let plan = margin.chunk_plan(
                tokens,
                pos,
                LONG_PROMPT_CHUNK,
                Some(REPLANNING_BLOCK_SIZE),
                replay,
                features,
            );
            let chunk = *plan.first().expect("uncomputed prompt must have a chunk");
            assert_eq!(chunk.start, pos);
            assert!(pos < chunk.end && chunk.end <= tokens);
            pos = chunk.end;
            chunks.push(chunk);
        }
        chunks
    }

    #[test]
    fn grid_text_replanning_keeps_one_shot_prompt_ranges() {
        let grid = CheckpointMargin::V100.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        for family in [32_768, 65_536, 131_072] {
            for suffix in [0, 64, 96, 251, 406] {
                let tokens = family + suffix;
                let tail = grid
                    .boundary(tokens, 0, Some(REPLANNING_BLOCK_SIZE), none, &[])
                    .unwrap();
                let mut prefixes =
                    grid.boundaries(tokens, 0, Some(REPLANNING_BLOCK_SIZE), none, &[]);
                prefixes.extend([0, tail, tail + REPLANNING_BLOCK_SIZE]);
                for prefix in prefixes.into_iter().filter(|prefix| *prefix <= tokens) {
                    let once = grid.chunk_plan(
                        tokens,
                        prefix,
                        LONG_PROMPT_CHUNK,
                        Some(REPLANNING_BLOCK_SIZE),
                        none,
                        &[],
                    );
                    assert_eq!(
                        replanned_chunks(grid, tokens, prefix, none, &[]),
                        once,
                        "tokens={tokens} prefix={prefix}",
                    );
                }
            }
        }
        assert_eq!(
            replanned_chunks(grid, 33_019, 32_768, none, &[])
                .into_iter()
                .map(|chunk| (chunk.start, chunk.end))
                .collect::<Vec<_>>(),
            [(32_768, 32_896), (32_896, 33_019)],
        );
        assert_eq!(
            replanned_chunks(grid, 33_019, 32_896, none, &[])
                .into_iter()
                .map(|chunk| chunk.end - chunk.start)
                .collect::<Vec<_>>(),
            [123],
        );
    }

    #[test]
    fn grid_tail_replanning_is_scoped_to_text_without_replay() {
        let legacy = CheckpointMargin::V100;
        let grid = legacy.with_grid_checkpoints(true);
        let none = SpeculativePrefixReplay::NotRequired;
        let features = [feature(
            0,
            REPLANNING_BLOCK_SIZE,
            MultimodalAttentionPolicy::Causal,
        )];
        for prefix in [0, 32_768, 32_896, 32_928] {
            assert_eq!(
                replanned_chunks(grid, 33_019, prefix, none, &features),
                replanned_chunks(legacy, 33_019, prefix, none, &features),
            );
            for replay in [
                SpeculativePrefixReplay::Suffix(2048),
                SpeculativePrefixReplay::Full,
            ] {
                assert_eq!(
                    replanned_chunks(grid, 33_019, prefix, replay, &[]),
                    replanned_chunks(legacy, 33_019, prefix, replay, &[]),
                );
            }
        }
        assert_eq!(
            replanned_chunks(legacy, 33_019, 32_928, none, &[])
                .into_iter()
                .map(|chunk| chunk.end - chunk.start)
                .collect::<Vec<_>>(),
            [64, 27],
        );
    }

    #[test]
    fn grid_checkpoints_keep_media_and_speculative_boundaries_unchanged() {
        let margin = CheckpointMargin::V100.with_grid_checkpoints(true);
        let replay = SpeculativePrefixReplay::Suffix(2048);
        assert_eq!(
            margin.boundaries(131_072, 0, Some(32), replay, &[]),
            CheckpointMargin::V100
                .boundary(131_072, 0, Some(32), replay, &[])
                .into_iter()
                .collect::<Vec<_>>()
        );
        let features = [feature(0, 32, MultimodalAttentionPolicy::Causal)];
        let none = SpeculativePrefixReplay::NotRequired;
        assert_eq!(
            margin.boundaries(131_072, 0, Some(32), none, &features),
            CheckpointMargin::V100
                .boundary(131_072, 0, Some(32), none, &features)
                .into_iter()
                .collect::<Vec<_>>()
        );
        assert!(margin
            .boundaries(131_072, 0, Some(32), SpeculativePrefixReplay::Full, &[])
            .is_empty());
    }

    #[test]
    fn v100_long_prompts_use_the_wider_chunk() {
        let none = SpeculativePrefixReplay::NotRequired;
        let spans = |plan: Vec<PromptChunkPlan>| {
            plan.into_iter()
                .map(|chunk| (chunk.start, chunk.end))
                .collect::<Vec<_>>()
        };
        // 65,528 tokens is the "64K" prompt of the long-context benches.
        let wide = spans(CheckpointMargin::V100.chunk_plan(65_528, 0, 4096, Some(32), none, &[]));
        assert_eq!(wide[0], (0, 8192));
        assert_eq!(wide[1], (8192, 16_384));
        assert_eq!(*wide.last().unwrap(), (65_440, 65_528));
        assert!(wide
            .iter()
            .all(|(start, end)| end - start <= LONG_PROMPT_CHUNK));

        let narrow = spans(CheckpointMargin::NONE.chunk_plan(65_528, 0, 4096, Some(32), none, &[]));
        assert_eq!(narrow[0], (0, 4096));
        assert_eq!(narrow[1], (4096, 8192));

        // Wider scheduler chunks keep whatever they were given.
        let wide_request =
            spans(CheckpointMargin::V100.chunk_plan(65_528, 0, 16_384, Some(32), none, &[]));
        assert_eq!(wide_request[0], (0, 16_384));

        let disabled = CheckpointMargin {
            long_prompt_chunk: 0,
            ..CheckpointMargin::V100
        };
        let off = spans(disabled.chunk_plan(65_528, 0, 4096, Some(32), none, &[]));
        assert_eq!(off[0], (0, 4096));
    }

    #[test]
    fn v100_long_prompt_threshold_boundary() {
        let none = SpeculativePrefixReplay::NotRequired;
        let first_chunk = |len: usize| {
            let plan = CheckpointMargin::V100.chunk_plan(len, 0, 4096, Some(32), none, &[]);
            plan[0].end - plan[0].start
        };
        // 32,528 tokens is the "32K" bench prompt.
        assert_eq!(first_chunk(32_528), 4096);
        assert_eq!(first_chunk(LONG_PROMPT_TOKENS - 1), 4096);
        assert_eq!(first_chunk(LONG_PROMPT_TOKENS), LONG_PROMPT_CHUNK);
        assert_eq!(first_chunk(65_528), LONG_PROMPT_CHUNK);

        // A wider --max-seqs keeps the scheduler's chunk unless the operator names a chunk explicitly.
        let first_chunk_with = |explicit: Option<usize>, max_num_seqs: usize| {
            let margin = CheckpointMargin::V100.with_long_prompt_chunk(explicit, max_num_seqs);
            let plan = margin.chunk_plan(65_528, 0, 4096, Some(32), none, &[]);
            plan[0].end - plan[0].start
        };
        assert_eq!(first_chunk_with(None, 4), LONG_PROMPT_CHUNK);
        assert_eq!(
            first_chunk_with(None, LONG_PROMPT_MAX_SEQS),
            LONG_PROMPT_CHUNK
        );
        assert_eq!(first_chunk_with(None, LONG_PROMPT_MAX_SEQS + 1), 4096);
        assert_eq!(first_chunk_with(None, 16), 4096);
        assert_eq!(first_chunk_with(Some(8192), 16), 8192);
        assert_eq!(first_chunk_with(Some(16_384), 4), 16_384);
        assert_eq!(first_chunk_with(Some(0), 4), 4096);

        // The width follows the full prompt length, not what is left after a cached prefix.
        let resumed = CheckpointMargin::V100.chunk_plan(65_528, 57_344, 4096, Some(32), none, &[]);
        assert_eq!((resumed[0].start, resumed[0].end), (57_344, 65_440));
    }

    #[test]
    fn v100_very_long_prompts_use_the_widest_chunk_where_the_policy_asks_for_it() {
        let none = SpeculativePrefixReplay::NotRequired;
        let first_chunk = |margin: CheckpointMargin, len: usize| {
            let plan = margin.chunk_plan(len, 0, 4096, Some(32), none, &[]);
            plan[0].end - plan[0].start
        };
        let widest = CheckpointMargin::V100.with_very_long_prompt_chunk(VERY_LONG_PROMPT_CHUNK);
        // 131,064 and 262,136 tokens are the "128K" and "256K" bench prompts.
        assert_eq!(first_chunk(widest, 65_528), LONG_PROMPT_CHUNK);
        assert_eq!(
            first_chunk(widest, VERY_LONG_PROMPT_TOKENS - 1),
            LONG_PROMPT_CHUNK
        );
        assert_eq!(
            first_chunk(widest, VERY_LONG_PROMPT_TOKENS),
            VERY_LONG_PROMPT_CHUNK
        );
        assert_eq!(first_chunk(widest, 131_064), VERY_LONG_PROMPT_CHUNK);
        assert_eq!(first_chunk(widest, 262_136), VERY_LONG_PROMPT_CHUNK);
        assert_eq!(
            first_chunk(CheckpointMargin::V100, 262_136),
            LONG_PROMPT_CHUNK
        );
        assert_eq!(first_chunk(CheckpointMargin::NONE, 262_136), 4096);

        // An explicit chunk replaces both tiers, a wider --max-seqs drops them.
        let first_chunk_with = |explicit: Option<usize>, max_num_seqs: usize| {
            first_chunk(
                widest.with_long_prompt_chunk(explicit, max_num_seqs),
                262_136,
            )
        };
        assert_eq!(first_chunk_with(None, 4), VERY_LONG_PROMPT_CHUNK);
        assert_eq!(
            first_chunk_with(None, LONG_PROMPT_MAX_SEQS),
            VERY_LONG_PROMPT_CHUNK
        );
        assert_eq!(first_chunk_with(None, LONG_PROMPT_MAX_SEQS + 1), 4096);
        assert_eq!(first_chunk_with(Some(8192), 4), 8192);
        assert_eq!(first_chunk_with(Some(8192), 16), 8192);
        assert_eq!(first_chunk_with(Some(0), 4), 4096);

        let plan = widest.chunk_plan(131_064, 0, 4096, Some(32), none, &[]);
        assert!(plan
            .iter()
            .all(|chunk| chunk.end - chunk.start <= VERY_LONG_PROMPT_CHUNK));
        assert!(plan.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert_eq!(plan.last().unwrap().end, 131_064);

        // The width follows the full prompt length, not what is left after a cached prefix.
        let resumed = widest.chunk_plan(131_064, 114_688, 4096, Some(32), none, &[]);
        assert_eq!((resumed[0].start, resumed[0].end), (114_688, 130_976));
    }

    #[test]
    fn full_replay_has_no_recurrent_checkpoint_boundary() {
        assert_eq!(
            CheckpointMargin::NONE.boundary(
                65_536,
                0,
                Some(32),
                SpeculativePrefixReplay::Full,
                &[],
            ),
            None
        );
    }

    #[test]
    fn reusable_prefix_boundary_stays_outside_atomic_media() {
        let chunks = CheckpointMargin::NONE.chunk_plan(
            64,
            0,
            32,
            Some(8),
            SpeculativePrefixReplay::NotRequired,
            &[feature(50, 10, MultimodalAttentionPolicy::Causal)],
        );
        let spans = chunks
            .into_iter()
            .map(|chunk| (chunk.start, chunk.end))
            .collect::<Vec<_>>();

        assert!(spans.iter().any(|(_, end)| *end == 48));
        assert!(!spans.iter().any(|(_, end)| 50 < *end && *end < 60));
    }

    #[test]
    fn replay_boundary_normalizes_transitive_media_in_one_sorted_pass() {
        let features = [
            feature(50, 10, MultimodalAttentionPolicy::Causal),
            feature(45, 4, MultimodalAttentionPolicy::Causal),
        ];
        assert_eq!(
            effective_recurrent_prefix_boundary(
                56,
                0,
                8,
                SpeculativePrefixReplay::NotRequired,
                &features,
            ),
            Some(40)
        );
        assert_eq!(
            effective_recurrent_prefix_boundary(
                56,
                0,
                8,
                SpeculativePrefixReplay::Suffix(8),
                &features,
            ),
            Some(32)
        );
    }
}
