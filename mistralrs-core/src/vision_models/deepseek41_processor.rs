//! DeepSeek-V4.1 image inputs for the engine: placeholders expanded to the official span layout, the order-preserving
//! prompt prefixer, and the span and image data one forward pass hands to the language model.
//!
//! The chat template renders one placeholder token per image block, in client order. Planning replaces each with its
//! span (`TokenLayout::n_tokens` positions, all carrying the placeholder id) and records the spans for prefix caching.
//! Images are prepared only for the forward passes whose query overlaps their span.

use std::{any::Any, ops::Range, sync::Arc};

use candle_core::Device;
use image::GenericImageView;
use tokenizers::Tokenizer;

use super::{
    deepseek41_vit::{
        expand_image_placeholders, plan_image, prepare_image, ImageProcessorConfig, ImageSpan,
        PreparedImage, RgbView, TokenLayout, IMAGE_TOKEN_ID,
    },
    ModelInputs,
};
use crate::{
    device_map::DeviceMapper,
    paged_attention::block_hash::MultimodalKind,
    pipeline::{
        text_models_inputs_processor::{
            self, get_completion_input, get_prompt_input, PagedAttentionMeta,
        },
        InputProcessorOutput, InputsProcessor, InputsProcessorType, InputsProcessorValidationError,
        MessagesAction, MultimodalPromptPrefixer, Processor, RecurrentBatchKind,
    },
    sequence::{build_mm_features_from_ranges, Sequence},
};

/// Images, spans and hashes of one sequence for one forward pass.
#[derive(Default)]
pub struct Deepseek41SequenceImages {
    /// Spans of all the sequence's images over the whole prompt, in image order; present on decode steps too, because
    /// Engram n-grams and routing treat image positions specially for the whole life of the sequence.
    pub spans: Vec<ImageSpan>,
    /// Content hash of each image, in image order; the key for caching encoded spans across chunks.
    pub hashes: Vec<u64>,
    /// Absolute prompt positions this pass feeds the model.
    pub query: Range<usize>,
    /// Prepared images whose span overlaps `query`, with their image index; empty when none does.
    pub images: Vec<(usize, PreparedImage)>,
}

/// `model_specific_args` of the DeepSeek-V4.1 multimodal pipeline, one entry per input row.
#[derive(Default)]
pub struct Deepseek41VisionArgs {
    pub sequences: Vec<Deepseek41SequenceImages>,
}

/// The template places images; the server keeps the content parts in the client's order.
pub struct Deepseek41Prefixer;

impl MultimodalPromptPrefixer for Deepseek41Prefixer {
    fn preserves_content_order(&self) -> bool {
        true
    }
}

pub struct Deepseek41Processor {
    inputs_processor: Arc<Deepseek41InputsProcessor>,
}

impl Deepseek41Processor {
    pub fn new(image_config: ImageProcessorConfig) -> Self {
        Self {
            inputs_processor: Arc::new(Deepseek41InputsProcessor { image_config }),
        }
    }
}

impl Processor for Deepseek41Processor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        self.inputs_processor.clone()
    }

    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }

    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

pub struct Deepseek41InputsProcessor {
    image_config: ImageProcessorConfig,
}

/// Indices of the spans that overlap the absolute positions `query`.
fn spans_overlapping(spans: &[ImageSpan], query: &Range<usize>) -> Vec<usize> {
    spans
        .iter()
        .enumerate()
        .filter(|(_, span)| span.start < query.end && query.start < span.end())
        .map(|(index, _)| index)
        .collect()
}

impl Deepseek41InputsProcessor {
    fn layouts(&self, images: &[image::DynamicImage]) -> candle_core::Result<Vec<TokenLayout>> {
        images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                plan_image(width as usize, height as usize, &self.image_config)
                    .map(|plan| plan.layout)
            })
            .collect()
    }

    pub(crate) fn new(image_config: ImageProcessorConfig) -> Self {
        Self { image_config }
    }

    /// Replaces each placeholder with its span and records the spans; a no-op after the first call.
    pub(crate) fn expand_sequence(
        &self,
        seq: &mut Sequence,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if seq.multimodal.has_changed_prompt {
            return Ok(());
        }
        let Some(images) = seq.multimodal.images().filter(|images| !images.is_empty()) else {
            return Ok(());
        };
        let layouts = self.layouts(images)?;
        let expanded = expand_image_placeholders(seq.get_toks(), IMAGE_TOKEN_ID, &layouts)
            .map_err(|error| InputsProcessorValidationError(error.to_string()))?;
        if seq.mm_features().is_empty() {
            if let Some(hashes) = seq.image_hashes().map(<[u64]>::to_vec) {
                let ranges = expanded
                    .spans
                    .iter()
                    .map(|span| (span.start, span.layout.n_tokens()))
                    .collect::<Vec<_>>();
                seq.set_mm_features(build_mm_features_from_ranges(
                    &ranges,
                    &hashes,
                    MultimodalKind::Image,
                ));
            }
        }
        seq.set_toks_and_reallocate(expanded.tokens, paged_attn_metadata);
        seq.multimodal.has_changed_prompt = true;
        Ok(())
    }

    pub(crate) fn sequence_images(
        &self,
        seq: &Sequence,
        is_prompt: bool,
    ) -> anyhow::Result<Deepseek41SequenceImages> {
        let token_len = seq.get_toks().len();
        let query = if is_prompt {
            seq.active_prompt_query_range().unwrap_or(0..token_len)
        } else {
            token_len.saturating_sub(1)..token_len
        };
        let Some(images) = seq.multimodal.images().filter(|images| !images.is_empty()) else {
            return Ok(Deepseek41SequenceImages {
                query,
                ..Default::default()
            });
        };
        let layouts = self.layouts(images)?;
        let mut spans = Vec::with_capacity(layouts.len());
        for feature in seq
            .mm_features()
            .iter()
            .filter(|feature| feature.kind == MultimodalKind::Image)
        {
            let layout = *layouts.get(feature.item_range.start).ok_or_else(|| {
                anyhow::anyhow!("image feature {:?} has no image", feature.item_range)
            })?;
            if feature.item_range.len() != 1 || feature.length != layout.n_tokens() {
                anyhow::bail!(
                    "image feature {:?} of {} positions does not match its {} position layout",
                    feature.item_range,
                    feature.length,
                    layout.n_tokens()
                );
            }
            spans.push(ImageSpan {
                start: feature.offset,
                layout,
            });
        }
        if spans.len() != layouts.len() {
            anyhow::bail!(
                "{} image spans for {} images; the prompt was not expanded",
                spans.len(),
                layouts.len()
            );
        }
        let mut prepared = Vec::new();
        if is_prompt {
            for index in spans_overlapping(&spans, &query) {
                let rgb = images[index].to_rgb8();
                prepared.push((
                    index,
                    prepare_image(&RgbView::from(&rgb), &self.image_config)?,
                ));
            }
        }
        Ok(Deepseek41SequenceImages {
            spans,
            hashes: seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default(),
            query,
            images: prepared,
        })
    }
}

impl InputsProcessor for Deepseek41InputsProcessor {
    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Vision
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        _device: &Device,
        _other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        for seq in input_seqs.iter_mut() {
            self.expand_sequence(seq, paged_attn_metadata.as_deref_mut())?;
        }
        Ok(())
    }

    fn process_inputs(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        is_xlora: bool,
        device: &Device,
        no_kv_cache: bool,
        last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        sliding_window: Option<usize>,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        if is_xlora {
            anyhow::bail!("Cannot make inputs for X-LoRA vision model.");
        }
        if no_kv_cache {
            anyhow::bail!("Vision model must have kv cache.");
        }
        for seq in input_seqs.iter_mut() {
            self.expand_sequence(seq, paged_attn_metadata.as_mut())?;
        }

        if !input_seqs.iter().any(|seq| seq.has_images()) {
            let InputProcessorOutput {
                inputs,
                seq_indices,
            } = text_models_inputs_processor::TextInputsProcessor.process_inputs(
                tokenizer,
                input_seqs,
                is_prompt,
                is_xlora,
                device,
                no_kv_cache,
                last_n_context_len,
                return_raw_logits,
                sliding_window,
                other_config,
                paged_attn_metadata,
                mapper,
            )?;
            let text_models_inputs_processor::ModelInputs {
                input_ids,
                seqlen_offsets,
                context_lens,
                position_ids,
                paged_attn_meta,
                flash_meta,
                recurrent_batch_kind,
                adapter_leases,
                ..
            } = *inputs
                .downcast::<text_models_inputs_processor::ModelInputs>()
                .expect("Downcast failed.");
            let sequences = seq_indices
                .iter()
                .map(|_| Deepseek41SequenceImages::default())
                .collect();
            return Ok(InputProcessorOutput {
                inputs: Box::new(ModelInputs {
                    input_ids,
                    seqlen_offsets,
                    context_lens,
                    position_ids,
                    pixel_values: None,
                    model_specific_args: Box::new(Deepseek41VisionArgs { sequences }),
                    paged_attn_meta,
                    flash_meta,
                    recurrent_batch_kind,
                    adapter_leases,
                }),
                seq_indices,
            });
        }

        let toks = input_seqs
            .iter()
            .map(|seq| seq.get_toks())
            .collect::<Vec<_>>();
        let metadata = if is_prompt {
            get_prompt_input(
                toks,
                input_seqs,
                device,
                last_n_context_len,
                return_raw_logits,
                paged_attn_metadata.as_mut(),
                mapper,
                sliding_window,
            )
        } else {
            get_completion_input(
                toks,
                input_seqs,
                device,
                no_kv_cache,
                last_n_context_len,
                return_raw_logits,
                paged_attn_metadata.as_mut(),
                mapper,
                sliding_window,
            )
        };
        let text_models_inputs_processor::InnerInputProcessorOutput {
            inputs:
                text_models_inputs_processor::InputMetadata {
                    input,
                    positions,
                    context_lens,
                    position_ids,
                    paged_attn_meta,
                    flash_meta,
                },
            seq_indices,
        } = metadata?;
        if is_prompt && flash_meta.packed {
            anyhow::bail!("DeepSeek-V4.1 image prefill is not packed across sequences");
        }
        let sequences = seq_indices
            .iter()
            .map(|&index| self.sequence_images(&*input_seqs[index], is_prompt))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(InputProcessorOutput {
            inputs: Box::new(ModelInputs {
                input_ids: input,
                seqlen_offsets: positions,
                context_lens,
                position_ids,
                pixel_values: None,
                model_specific_args: Box::new(Deepseek41VisionArgs { sequences }),
                paged_attn_meta,
                flash_meta,
                recurrent_batch_kind: if is_prompt {
                    RecurrentBatchKind::Prefill
                } else {
                    RecurrentBatchKind::Decode
                },
                adapter_leases: super::adapter_leases(input_seqs, &seq_indices),
            }),
            seq_indices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_models::deepseek41_vit::ImageTokenKind;

    const OFFICIAL_IMAGE_CONFIG: ImageProcessorConfig = ImageProcessorConfig {
        patch_size: 14,
        downsample_ratio: 3,
        max_image_tokens: 1024,
        min_pixels: 295_936,
        max_wh_ratio: None,
    };
    const GOLDEN: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/deepseek41/vision_prompt_golden.json"
    );

    #[derive(serde::Deserialize)]
    struct GoldenCase {
        name: String,
        prompt_ids: Vec<u32>,
        sizes: Vec<(usize, usize)>,
        expanded_len: usize,
        spans: Vec<(usize, usize, usize)>,
    }

    #[test]
    fn expansion_matches_the_official_prepare_vl_inputs() {
        let text = std::fs::read_to_string(GOLDEN)
            .expect("vision_prompt_golden.json is in the repository");
        let cases: Vec<GoldenCase> = serde_json::from_str(&text).unwrap();
        let mut images = 0;
        for case in &cases {
            let layouts = case
                .sizes
                .iter()
                .map(|&(width, height)| {
                    plan_image(width, height, &OFFICIAL_IMAGE_CONFIG)
                        .unwrap()
                        .layout
                })
                .collect::<Vec<_>>();
            let expanded =
                expand_image_placeholders(&case.prompt_ids, IMAGE_TOKEN_ID, &layouts).unwrap();
            assert_eq!(expanded.tokens.len(), case.expanded_len, "{}", case.name);
            let got = expanded
                .spans
                .iter()
                .map(|span| (span.start, span.layout.rows, span.layout.cols))
                .collect::<Vec<_>>();
            assert_eq!(got, case.spans, "{}", case.name);
            images += case.spans.len();
            for span in &expanded.spans {
                assert_eq!(
                    span.layout.kind(0),
                    Some(ImageTokenKind::Start),
                    "{}",
                    case.name
                );
                assert!(expanded.tokens[span.start..span.end()]
                    .iter()
                    .all(|token| *token == IMAGE_TOKEN_ID));
            }
            assert_eq!(
                expanded
                    .image_mask()
                    .iter()
                    .filter(|masked| **masked)
                    .count(),
                expanded
                    .spans
                    .iter()
                    .map(|s| s.layout.n_tokens())
                    .sum::<usize>(),
                "{}",
                case.name
            );
        }
        assert!(images >= 18, "the golden file covers {images} images");
    }

    #[test]
    fn only_spans_that_overlap_the_query_are_prepared() {
        let layout = TokenLayout { rows: 1, cols: 2 };
        let spans = [0, 10, 20].map(|start| ImageSpan { start, layout });
        assert_eq!(spans_overlapping(&spans, &(0..5)), [0]);
        assert_eq!(spans_overlapping(&spans, &(5..8)), Vec::<usize>::new());
        assert_eq!(spans_overlapping(&spans, &(4..11)), [0, 1]);
        assert_eq!(spans_overlapping(&spans, &(14..40)), [1, 2]);
        assert_eq!(spans_overlapping(&spans, &(30..40)), Vec::<usize>::new());
    }

    #[test]
    fn the_prefixer_adds_nothing_and_keeps_content_order() {
        let prefixer = Deepseek41Prefixer;
        assert_eq!(prefixer.prefix_image(vec![0, 1], "hello"), "hello");
        assert_eq!(prefixer.prefix_audio(vec![0], "hello"), "hello");
        assert_eq!(prefixer.prefix_video(vec![0], "hello"), "hello");
        assert!(prefixer.preserves_content_order());
    }

    fn sequence_with_images(tokens: Vec<u32>, sizes: &[(u32, u32)]) -> Sequence {
        use crate::{
            sampler::Sampler,
            sequence::{SeqStepType, SequenceGroup, SequenceRecognizer},
        };
        use std::collections::HashMap;

        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let sampler = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            32,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
            1, false, true, None,
        )));
        let images = sizes
            .iter()
            .map(|&(width, height)| image::DynamicImage::new_rgb8(width, height))
            .collect::<Vec<_>>();
        Sequence::new_waiting(
            tokens,
            "prompt".to_string(),
            0,
            0,
            0,
            tx,
            sampler,
            vec![],
            vec![],
            None,
            false,
            false,
            group,
            0,
            0,
            SequenceRecognizer::None,
            None,
            None,
            Some(images),
            None,
            None,
            None,
            None,
            None,
            SeqStepType::PromptAndDecode,
            None,
            None,
            None,
            false,
            false,
            vec![],
            None,
        )
    }

    const TEXT_BEFORE: u32 = 11;
    const TEXT_BETWEEN: u32 = 22;
    const TEXT_AFTER: u32 = 33;

    fn processor() -> Deepseek41InputsProcessor {
        Deepseek41InputsProcessor {
            image_config: OFFICIAL_IMAGE_CONFIG,
        }
    }

    #[test]
    fn expanding_a_sequence_replaces_placeholders_and_records_the_spans_once() {
        let sizes = [(200, 120), (300, 2000)];
        let tokens = vec![
            TEXT_BEFORE,
            IMAGE_TOKEN_ID,
            TEXT_BETWEEN,
            IMAGE_TOKEN_ID,
            TEXT_AFTER,
        ];
        let mut seq = sequence_with_images(tokens, &sizes);
        let processor = processor();
        processor.expand_sequence(&mut seq, None).unwrap();

        let layouts = sizes
            .iter()
            .map(|&(w, h)| {
                plan_image(w as usize, h as usize, &OFFICIAL_IMAGE_CONFIG)
                    .unwrap()
                    .layout
            })
            .collect::<Vec<_>>();
        let (first, second) = (layouts[0].n_tokens(), layouts[1].n_tokens());
        assert_eq!(seq.get_toks().len(), 3 + first + second);
        assert!(seq.multimodal.has_changed_prompt);
        let features = seq.mm_features().to_vec();
        assert_eq!(
            features
                .iter()
                .map(|f| (f.offset, f.length))
                .collect::<Vec<_>>(),
            [(1, first), (2 + first, second)]
        );

        let before = seq.get_toks().to_vec();
        processor.expand_sequence(&mut seq, None).unwrap();
        assert_eq!(seq.get_toks(), before);
        assert_eq!(seq.mm_features().len(), 2);
    }

    #[test]
    fn a_pass_prepares_only_the_images_its_query_touches() {
        let sizes = [(200, 120), (300, 2000)];
        let tokens = vec![
            TEXT_BEFORE,
            IMAGE_TOKEN_ID,
            TEXT_BETWEEN,
            IMAGE_TOKEN_ID,
            TEXT_AFTER,
        ];
        let mut seq = sequence_with_images(tokens, &sizes);
        let processor = processor();
        processor.expand_sequence(&mut seq, None).unwrap();

        let prompt = processor.sequence_images(&seq, true).unwrap();
        assert_eq!(prompt.spans.len(), 2);
        assert_eq!(prompt.hashes.len(), 2);
        assert_eq!(prompt.query, 0..seq.get_toks().len());
        assert_eq!(
            prompt
                .images
                .iter()
                .map(|(index, image)| (*index, image.layout))
                .collect::<Vec<_>>(),
            [(0, prompt.spans[0].layout), (1, prompt.spans[1].layout)]
        );
        for (_, image) in &prompt.images {
            assert_eq!(
                image.patches.len(),
                image.n_vit_h * image.n_vit_w * 3 * 14 * 14
            );
        }

        let decode = processor.sequence_images(&seq, false).unwrap();
        assert_eq!(decode.spans, prompt.spans);
        assert_eq!(decode.query, seq.get_toks().len() - 1..seq.get_toks().len());
        assert!(decode.images.is_empty());
    }

    #[test]
    fn placeholder_and_image_counts_must_agree_for_a_sequence() {
        let mut seq =
            sequence_with_images(vec![TEXT_BEFORE, IMAGE_TOKEN_ID], &[(10, 10), (10, 10)]);
        assert!(processor().expand_sequence(&mut seq, None).is_err());
        assert!(!seq.multimodal.has_changed_prompt);

        let mut text_only = sequence_with_images(vec![TEXT_BEFORE, TEXT_AFTER], &[]);
        processor().expand_sequence(&mut text_only, None).unwrap();
        assert!(!text_only.multimodal.has_changed_prompt);
        assert_eq!(text_only.get_toks(), [TEXT_BEFORE, TEXT_AFTER]);
    }
}
