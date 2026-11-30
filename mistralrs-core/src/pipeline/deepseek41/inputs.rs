//! What the engine's scheduler hands the pipeline each step, as plain rows: one sequence, the tokens to feed and where.

use std::{any::Any, sync::Arc};

use anyhow::{ensure, Result};
use candle_core::Device;
use tokenizers::Tokenizer;

use super::plan::initial_state_capacity;
use crate::{
    device_map::DeviceMapper,
    pipeline::{
        text_models_inputs_processor::PagedAttentionMeta, InputProcessorOutput, InputsProcessor,
        InputsProcessorType, InputsProcessorValidationError, MessagesAction, Processor,
    },
    sequence::Sequence,
    vision_models::{
        deepseek41_processor::{Deepseek41InputsProcessor, Deepseek41SequenceImages},
        deepseek41_vit::ImageProcessorConfig,
    },
};

/// One sequence of a step.
pub struct StepRow {
    pub seq_id: usize,
    pub prompt: bool,
    /// Absolute position of `tokens[0]`.
    pub start: usize,
    pub tokens: Vec<u32>,
    /// Positions the state must hold; only a prompt sizes it.
    pub capacity: usize,
    pub images: Option<Deepseek41SequenceImages>,
}

pub struct StepInputs {
    pub rows: Vec<StepRow>,
    pub speculative_prefixes: Vec<usize>,
}

pub struct Deepseek41StepProcessor {
    inputs: Arc<Deepseek41StepInputs>,
}

impl Deepseek41StepProcessor {
    pub fn new(
        max_seq_len: usize,
        images: Option<ImageProcessorConfig>,
        dspark_tokens: usize,
    ) -> Self {
        Self {
            inputs: Arc::new(Deepseek41StepInputs {
                max_seq_len,
                vision: images.map(Deepseek41InputsProcessor::new),
                dspark_tokens,
            }),
        }
    }
}

impl Processor for Deepseek41StepProcessor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        self.inputs.clone()
    }

    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }

    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

struct Deepseek41StepInputs {
    max_seq_len: usize,
    vision: Option<Deepseek41InputsProcessor>,
    dspark_tokens: usize,
}

impl Deepseek41StepInputs {
    fn prompt_row(&self, seq: &mut Sequence) -> Result<StepRow> {
        if let Some(vision) = &self.vision {
            vision.expand_sequence(seq, None)?;
        }
        ensure!(
            seq.prefix_cache_len() == 0,
            "DeepSeek-V4.1 does not take a cached prefix"
        );
        let tokens = seq.get_toks().to_vec();
        if tokens.len() > self.max_seq_len {
            return Err(InputsProcessorValidationError(format!(
                "the prompt is {} tokens, the model length is {}",
                tokens.len(),
                self.max_seq_len
            ))
            .into());
        }
        let images = match &self.vision {
            Some(vision) if seq.has_images() => Some(vision.sequence_images(seq, true)?),
            _ => None,
        };
        Ok(StepRow {
            seq_id: *seq.id(),
            prompt: true,
            start: 0,
            capacity: initial_state_capacity(
                tokens.len(),
                seq.explicit_max_len(),
                self.max_seq_len,
            ),
            tokens,
            images,
        })
    }
}

fn decode_row(seq: &Sequence) -> Result<StepRow> {
    let tokens = seq.get_toks();
    let Some(&last) = tokens.last() else {
        anyhow::bail!("sequence {} has no tokens to continue from", seq.id());
    };
    Ok(StepRow {
        seq_id: *seq.id(),
        prompt: false,
        start: tokens.len() - 1,
        tokens: vec![last],
        capacity: 0,
        images: None,
    })
}

impl InputsProcessor for Deepseek41StepInputs {
    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Text
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        _device: &Device,
        _other_config: Option<Arc<dyn Any>>,
        _paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> Result<()> {
        if let Some(vision) = &self.vision {
            for seq in input_seqs.iter_mut() {
                vision.expand_sequence(seq, None)?;
            }
        }
        Ok(())
    }

    fn process_inputs(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        is_xlora: bool,
        _device: &Device,
        _no_kv_cache: bool,
        _last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        _sliding_window: Option<usize>,
        _other_config: Option<Arc<dyn Any>>,
        paged_attn_metadata: Option<PagedAttentionMeta>,
        _mapper: Option<&dyn DeviceMapper>,
    ) -> Result<InputProcessorOutput> {
        ensure!(!is_xlora, "DeepSeek-V4.1 has no X-LoRA");
        ensure!(
            !return_raw_logits,
            "DeepSeek-V4.1 does not return raw logits"
        );
        ensure!(
            paged_attn_metadata.is_none(),
            "DeepSeek-V4.1 keeps its own cache and takes no PagedAttention metadata"
        );
        let speculative_prefixes = input_seqs
            .iter()
            .map(|seq| {
                if is_prompt || input_seqs.len() != 1 {
                    0
                } else {
                    speculative_prefix(seq, self.max_seq_len, self.dspark_tokens)
                }
            })
            .collect();
        let rows = input_seqs
            .iter_mut()
            .map(|seq| {
                if is_prompt {
                    self.prompt_row(seq)
                } else {
                    decode_row(seq)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(InputProcessorOutput {
            seq_indices: (0..rows.len()).collect(),
            inputs: Box::new(StepInputs {
                rows,
                speculative_prefixes,
            }),
        })
    }
}

fn speculative_prefix(seq: &Sequence, max_seq_len: usize, configured: usize) -> usize {
    #[cfg(feature = "v100")]
    if configured > 0
        && dspark_sampler_compatible(&seq.sampler())
        && matches!(seq.recognizer, crate::sequence::SequenceRecognizer::None)
        && seq.tool_call_state.is_none()
        && !seq.has_images()
        && !seq.sampling_logprob_required()
    {
        let remaining = seq
            .max_generation_len(max_seq_len)
            .saturating_sub(seq.generated_len())
            .min(max_seq_len.saturating_sub(seq.get_toks().len()));
        return configured.min(remaining.saturating_sub(1));
    }
    let _ = (seq, max_seq_len, configured);
    0
}

#[cfg(feature = "v100")]
fn dspark_sampler_compatible(sampler: &crate::sampler::Sampler) -> bool {
    sampler.is_argmax() && sampler.cuda_batch_sampling_plan(false).is_some()
}

#[cfg(all(test, feature = "v100"))]
mod tests {
    use super::*;
    use crate::sampler::Sampler;

    #[test]
    fn greedy_logprobs_still_allow_native_dspark() {
        let sampler = |temperature, top_n_logprobs, penalty, bias| {
            Sampler::new(
                temperature,
                top_n_logprobs,
                None,
                None,
                None,
                penalty,
                None,
                -1,
                1.,
                0.,
                bias,
                vec![],
            )
            .unwrap()
        };
        for top_n in [0, 1, 5] {
            let greedy = sampler(Some(0.), top_n, Some(1.), Default::default());
            assert!(dspark_sampler_compatible(&greedy));
            assert!(greedy.cuda_batch_sampling_plan(true).is_none());
        }
        for other in [
            sampler(Some(0.7), 0, None, Default::default()),
            sampler(None, 0, Some(1.1), Default::default()),
            sampler(None, 0, None, [(1, -10.)].into_iter().collect()),
        ] {
            assert!(!dspark_sampler_compatible(&other));
        }
    }
}
