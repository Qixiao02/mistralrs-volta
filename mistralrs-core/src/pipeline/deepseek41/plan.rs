//! Pure planning of what one engine step feeds the model: chunks, state capacity, image slices, the stage split.

use std::ops::Range;

use anyhow::{ensure, Context, Result};

use crate::{
    models::deepseek41::{
        config::{Deepseek41Config, SegmentSpec},
        pp_scaled::{handoff_spec_for_codec, probe_stage_p2p_clique, PpCodec, ResolvedPpCodec},
    },
    pipeline_parallel::{HandoffSpec, PipelineStage},
    vision_models::deepseek41_vit::ImageSpan,
};

pub const DEFAULT_MAX_SEQ_LEN: usize = 32_768;
#[allow(dead_code)]
pub const OPEN_ENDED_INITIAL_GEN_TOKENS: usize = 8_192;
pub const CAPACITY_QUANTUM: usize = 1024;
const CAPACITY_BUCKETS: &[usize] = &[
    4096, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576,
];

#[allow(dead_code)]
pub const STREAMS_FIELD: &str = "streams";
#[allow(dead_code)]
pub const PRE_MIX_FIELD: &str = "pre_mix";
#[allow(dead_code)]
pub const SCALED_HANDOFF_FIELD: &str = crate::models::deepseek41::pp_scaled::SCALED_HANDOFF_FIELD;

/// Consecutive pieces of `0..len`, none longer than `chunk`.
pub fn chunk_ranges(len: usize, chunk: usize) -> Vec<Range<usize>> {
    (0..len)
        .step_by(chunk.max(1))
        .map(|start| start..(start + chunk.max(1)).min(len))
        .collect()
}

/// Positions a sequence's state must hold, rounded to fixed tiers to avoid cuMemPool fragmentation.
pub fn state_capacity(prompt_len: usize, max_generation: usize, max_seq_len: usize) -> usize {
    let need = prompt_len
        .saturating_add(max_generation)
        .min(max_seq_len)
        .max(prompt_len)
        .max(1);
    let cap_limit = max_seq_len
        .max(need)
        .div_ceil(CAPACITY_QUANTUM)
        .saturating_mul(CAPACITY_QUANTUM);
    let bucket = CAPACITY_BUCKETS
        .iter()
        .copied()
        .find(|&tier| tier >= need)
        .unwrap_or_else(|| {
            need.div_ceil(CAPACITY_QUANTUM)
                .saturating_mul(CAPACITY_QUANTUM)
        });
    bucket.min(cap_limit)
}

#[allow(dead_code)]
pub fn initial_state_capacity(
    prompt_len: usize,
    explicit_max_gen: Option<usize>,
    max_seq_len: usize,
) -> usize {
    state_capacity(
        prompt_len,
        explicit_max_gen.unwrap_or(OPEN_ENDED_INITIAL_GEN_TOKENS),
        max_seq_len,
    )
}

#[allow(dead_code)]
pub fn next_state_capacity(
    current_capacity: usize,
    needed_positions: usize,
    max_seq_len: usize,
) -> usize {
    state_capacity(needed_positions, OPEN_ENDED_INITIAL_GEN_TOKENS, max_seq_len)
        .max(current_capacity)
}

/// The layers this process runs: all of the first `loaded` ones, or its pipeline stage's share of them.
pub fn segment_for(stage: Option<&PipelineStage>, loaded: usize) -> Result<SegmentSpec> {
    let Some(stage) = stage else {
        return Ok(SegmentSpec::whole(loaded));
    };
    let layers = stage.layers(loaded)?;
    Ok(SegmentSpec {
        layer_start: layers.start,
        layer_end: layers.end,
        has_embed: stage.is_first(),
        has_head: stage.is_last(),
    })
}

/// Topology-aware segment planner: Hierarchical-TP8 owns all layers without pipeline stages,
/// while PP2xTP4 keeps the existing pipeline stage split intact.
pub fn segment_for_topology(
    stage: Option<&PipelineStage>,
    loaded: usize,
    hierarchical_tp8: bool,
) -> Result<SegmentSpec> {
    if hierarchical_tp8 {
        ensure!(
            stage.is_none(),
            "DSV41_HIERARCHICAL_TP8=1 runs all {loaded} layers across 8 GPUs without pipeline stages"
        );
        return Ok(SegmentSpec::whole(loaded));
    }
    segment_for(stage, loaded)
}

pub fn handoff_spec_with_codec(
    config: &Deepseek41Config,
    codec: ResolvedPpCodec,
) -> Result<HandoffSpec> {
    handoff_spec_for_codec(config, codec)
        .context("the stage handoff of DeepSeek-V4.1 is not aligned")
}

/// What a stage hands to the next one per row: the residual streams and the pending input mix.
pub fn handoff_spec(config: &Deepseek41Config) -> Result<HandoffSpec> {
    let requested = PpCodec::from_env()?;
    let tp_size = crate::distributed::tensor_parallel_size().max(1);
    let is_host_transport =
        crate::pipeline_parallel::pipeline_stage().is_some() && !probe_stage_p2p_clique(tp_size);
    handoff_spec_with_codec(config, requested.resolve(is_host_transport))
}

/// Rows of one image's span that land inside a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSlice {
    pub image: usize,
    /// Position inside the chunk of the first row.
    pub offset: usize,
    /// Rows of the span, counted from the span's first position.
    pub rows: Range<usize>,
}

/// The parts of `spans` inside the absolute positions `chunk`, in image order.
pub fn chunk_image_slices(spans: &[ImageSpan], chunk: &Range<usize>) -> Vec<ImageSlice> {
    spans
        .iter()
        .enumerate()
        .filter_map(|(image, span)| {
            let from = span.start.max(chunk.start);
            let to = span.end().min(chunk.end);
            (from < to).then(|| ImageSlice {
                image,
                offset: from - chunk.start,
                rows: from - span.start..to - span.start,
            })
        })
        .collect()
}

/// One flag per position of `chunk`: true inside any span.
pub fn chunk_image_mask(spans: &[ImageSpan], chunk: &Range<usize>) -> Vec<bool> {
    let mut mask = vec![false; chunk.len()];
    for slice in chunk_image_slices(spans, chunk) {
        mask[slice.offset..slice.offset + slice.rows.len()].fill(true);
    }
    mask
}

/// Checks that a span list is ordered and stays inside a prompt of `len` positions.
pub fn check_spans(spans: &[ImageSpan], len: usize) -> Result<()> {
    let mut end = 0;
    for span in spans {
        ensure!(
            span.start >= end && span.end() <= len,
            "image span {}..{} does not fit a prompt of {len} positions after {end}",
            span.start,
            span.end()
        );
        end = span.end();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_models::deepseek41_vit::TokenLayout;

    fn span(start: usize, rows: usize, cols: usize) -> ImageSpan {
        ImageSpan {
            start,
            layout: TokenLayout { rows, cols },
        }
    }

    #[test]
    fn chunks_cover_the_sequence_without_overlap() {
        assert_eq!(chunk_ranges(0, 4), Vec::<Range<usize>>::new());
        assert_eq!(chunk_ranges(1, 4), vec![0..1]);
        assert_eq!(chunk_ranges(8, 4), vec![0..4, 4..8]);
        assert_eq!(chunk_ranges(9, 4), vec![0..4, 4..8, 8..9]);
        assert_eq!(chunk_ranges(3, 0), vec![0..1, 1..2, 2..3]);
        for len in 0..40 {
            for chunk in 1..12 {
                let ranges = chunk_ranges(len, chunk);
                assert_eq!(ranges.iter().map(Range::len).sum::<usize>(), len);
                assert!(ranges.iter().all(|r| r.len() <= chunk && !r.is_empty()));
                assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
            }
        }
    }

    #[test]
    fn capacity_rounds_up_and_never_undercuts_the_prompt() {
        assert_eq!(state_capacity(10, 20, 32_768), 4096);
        assert_eq!(state_capacity(1024, 1, 32_768), 4096);
        assert_eq!(state_capacity(4096, 0, 32_768), 4096);
        assert_eq!(state_capacity(4096, 1, 32_768), 16_384);
        assert_eq!(state_capacity(16_384, 0, 32_768), 16_384);
        assert_eq!(state_capacity(16_384, 1, 32_768), 32_768);
        assert_eq!(state_capacity(32_768, 500, 32_768), 32_768);
        assert_eq!(state_capacity(1000, 100_000, 4096), 4096);
        assert_eq!(state_capacity(5000, 10, 4096), 5120);
        assert_eq!(state_capacity(0, 0, 4096), 4096);
        assert_eq!(state_capacity(10, 20, 256), CAPACITY_QUANTUM);
        assert_eq!(state_capacity(100, 100, 2048), 2048);
        assert_eq!(state_capacity(100, usize::MAX, 1 << 20), 1 << 20);
    }

    #[test]
    fn capacity_tiers_cover_large_contexts_and_quantum_fallback() {
        let max_len = 2_000_000;
        assert_eq!(state_capacity(32_769, 0, max_len), 65_536);
        assert_eq!(state_capacity(65_536, 0, max_len), 65_536);
        assert_eq!(state_capacity(65_537, 0, max_len), 131_072);
        assert_eq!(state_capacity(131_073, 0, max_len), 262_144);
        assert_eq!(state_capacity(262_145, 0, max_len), 524_288);
        assert_eq!(state_capacity(524_289, 0, max_len), 1_048_576);
        assert_eq!(state_capacity(1_048_576, 0, max_len), 1_048_576);
        assert_eq!(state_capacity(1_048_577, 0, max_len), 1_049_600);
        assert_eq!(state_capacity(2_000_000, 10_000, max_len), 2_000_896);
    }

    #[test]
    fn initial_and_next_state_capacity_grow_stepwise_without_shrinking() {
        assert_eq!(initial_state_capacity(500, None, 131_072), 16_384);
        assert_eq!(initial_state_capacity(500, Some(64), 131_072), 4096);
        assert_eq!(initial_state_capacity(100, None, 4096), 4096);
        assert_eq!(initial_state_capacity(10_000, None, 131_072), 32_768);

        assert_eq!(next_state_capacity(16_384, 16_385, 131_072), 32_768);
        assert_eq!(next_state_capacity(32_768, 1_000, 131_072), 32_768);
        assert_eq!(next_state_capacity(32_768, 32_769, 131_072), 65_536);
        assert_eq!(next_state_capacity(32_768, 32_769, 32_768), 33_792);
    }

    #[test]
    fn a_stage_owns_its_layers_and_the_ends_own_the_embedding_and_the_head() {
        let whole = segment_for(None, 4).unwrap();
        assert_eq!((whole.layer_start, whole.layer_end), (0, 4));
        assert!(whole.has_embed && whole.has_head);
        let first: PipelineStage = "0/2:2@test".parse().unwrap();
        let second: PipelineStage = "1/2:2@test".parse().unwrap();
        let a = segment_for(Some(&first), 4).unwrap();
        let b = segment_for(Some(&second), 4).unwrap();
        assert_eq!(
            (a.layer_start, a.layer_end, a.has_embed, a.has_head),
            (0, 2, true, false)
        );
        assert_eq!(
            (b.layer_start, b.layer_end, b.has_embed, b.has_head),
            (2, 4, false, true)
        );
        let third: PipelineStage = "0/2:9@test".parse().unwrap();
        assert!(segment_for(Some(&third), 4).is_err());
    }

    #[test]
    fn the_handoff_carries_four_streams_and_the_mix_per_row() {
        let config = crate::models::deepseek41::config::tests::flash_config();
        let spec = handoff_spec(&config).unwrap();
        let fields = spec.fields();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, STREAMS_FIELD);
        assert_eq!(fields[0].row_bytes(), 4 * 5120 * 4);
        assert_eq!(fields[1].row_bytes(), 16);
        assert_eq!(spec.payload_bytes(3), 3 * (4 * 5120 * 4 + 16));
    }

    #[test]
    fn scaled_f16_handoff_halves_cross_stage_row_bytes() {
        let config = crate::models::deepseek41::config::tests::flash_config();
        let f32_spec = handoff_spec_with_codec(&config, ResolvedPpCodec::F32).unwrap();
        let scaled_spec = handoff_spec_with_codec(&config, ResolvedPpCodec::ScaledF16).unwrap();
        assert_eq!(scaled_spec.fields().len(), 1);
        assert_eq!(scaled_spec.fields()[0].name, SCALED_HANDOFF_FIELD);
        assert_eq!(scaled_spec.payload_bytes(1), 40_992);
        assert_eq!(f32_spec.payload_bytes(1), 81_936);

        let tiny = crate::models::deepseek41::config::tests::tiny_config();
        let tiny_scaled = handoff_spec_with_codec(&tiny, ResolvedPpCodec::ScaledF16).unwrap();
        assert_eq!(tiny_scaled.payload_bytes(2), 2 * (((4 * 32) / 2 + 8) * 4));
    }

    #[test]
    fn image_slices_follow_the_chunk_borders() {
        let spans = [span(2, 1, 2), span(10, 2, 2)];
        let (first, second) = (spans[0].layout.n_tokens(), spans[1].layout.n_tokens());
        assert_eq!((first, second), (5, 8));
        let all = chunk_image_slices(&spans, &(0..30));
        assert_eq!(
            all,
            vec![
                ImageSlice {
                    image: 0,
                    offset: 2,
                    rows: 0..5
                },
                ImageSlice {
                    image: 1,
                    offset: 10,
                    rows: 0..8
                },
            ]
        );
        let tail_of_first = chunk_image_slices(&spans, &(4..11));
        assert_eq!(
            tail_of_first,
            vec![
                ImageSlice {
                    image: 0,
                    offset: 0,
                    rows: 2..5
                },
                ImageSlice {
                    image: 1,
                    offset: 6,
                    rows: 0..1
                },
            ]
        );
        assert!(chunk_image_slices(&spans, &(7..10)).is_empty());
        assert!(chunk_image_slices(&spans, &(18..30)).is_empty());
    }

    #[test]
    fn chunked_slices_and_masks_tile_every_image_exactly_once() {
        let spans = [span(3, 3, 3), span(20, 1, 1), span(24, 2, 2)];
        let total = 40;
        for chunk in 1..16 {
            let mut covered = vec![vec![false; 0]; spans.len()];
            for (i, span) in spans.iter().enumerate() {
                covered[i] = vec![false; span.layout.n_tokens()];
            }
            let mut masked = 0;
            for range in chunk_ranges(total, chunk) {
                let absolute = range.clone();
                for slice in chunk_image_slices(&spans, &absolute) {
                    for row in slice.rows.clone() {
                        assert!(!covered[slice.image][row], "chunk {chunk}");
                        covered[slice.image][row] = true;
                    }
                }
                let mask = chunk_image_mask(&spans, &absolute);
                assert_eq!(mask.len(), absolute.len());
                masked += mask.iter().filter(|&&m| m).count();
            }
            assert!(covered.iter().flatten().all(|&c| c), "chunk {chunk}");
            assert_eq!(
                masked,
                spans.iter().map(|s| s.layout.n_tokens()).sum::<usize>()
            );
        }
    }

    #[test]
    fn spans_must_be_ordered_and_inside_the_prompt() {
        let ok = [span(2, 1, 1), span(10, 1, 1)];
        assert!(check_spans(&ok, 20).is_ok());
        assert!(check_spans(&ok, 12).is_err());
        assert!(check_spans(&[span(10, 1, 1), span(2, 1, 1)], 40).is_err());
        assert!(check_spans(&[span(2, 2, 2), span(5, 1, 1)], 40).is_err());
    }

    #[test]
    fn hierarchical_tp8_topology_owns_all_layers_and_preserves_pp2_mode() {
        let whole = segment_for_topology(None, 40, true).unwrap();
        assert_eq!(whole, SegmentSpec::whole(40));
        let stage0: PipelineStage = "0/2:20@test".parse().unwrap();
        assert!(segment_for_topology(Some(&stage0), 40, true).is_err());
        let pp_seg = segment_for_topology(Some(&stage0), 40, false).unwrap();
        assert_eq!((pp_seg.layer_start, pp_seg.layer_end), (0, 20));
        assert!(pp_seg.has_embed && !pp_seg.has_head);
    }
}
