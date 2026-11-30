//! `Pipeline` of DeepSeek-V4.1: the engine's sequences run one at a time through the layer-segmented model, which keeps
//! its own per-sequence state instead of the engine's KV cache.

use std::{any::Any, sync::Arc};

use candle_core::{Device, Tensor};
use mistralrs_quant::IsqType;
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

#[cfg(feature = "v100")]
use {
    super::{
        plan::initial_state_capacity,
        runner::ced_prompt::{CedPromptAdvance, CedPromptRequest},
    },
    crate::{models::deepseek41::model_ced::CedPrefillCursor, pipeline::DefaultPrefillQuantum},
    candle_core::IndexOp,
    std::collections::HashMap,
};

use super::{
    inputs::{Deepseek41StepProcessor, StepInputs},
    runner::Deepseek41Runner,
};
use crate::{
    device_map::DeviceMapper,
    kv_cache::{Cache, EitherCache},
    pipeline::{
        sampling::sample_and_add_toks, AnyMoePipelineMixin, CacheManagerMixin, ChatTemplate,
        ClusterVramHealth, ClusterWashReport, ForwardInputsResult, GeneralMetadata,
        IsqPipelineMixin, MetadataMixin, ModelCategory, Pipeline, PreProcessingMixin, Processor,
        VramAdmissionEstimate,
    },
    pipeline_parallel::{HandoffSpec, StageRuntime},
    prefix_cacher::PrefixCacheManagerV2,
    sequence::Sequence,
    vision_models::deepseek41_processor::Deepseek41Prefixer,
};

pub struct Deepseek41Pipeline {
    pub(super) runner: Deepseek41Runner,
    #[cfg(feature = "v100")]
    pub(super) ced_prefills: HashMap<usize, CedPrefillCursor>,
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) chat_template: Arc<ChatTemplate>,
    pub(super) model_id: String,
    pub(super) metadata: Arc<GeneralMetadata>,
    pub(super) generation_defaults: Option<crate::ModelGenerationDefaults>,
    pub(super) processor: Arc<Deepseek41StepProcessor>,
    pub(super) dummy_cache: EitherCache,
    pub(super) handoff: HandoffSpec,
    pub(super) has_vision: bool,
}

impl PreProcessingMixin for Deepseek41Pipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        self.processor.clone()
    }

    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        Some(self.chat_template.clone())
    }

    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for Deepseek41Pipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> anyhow::Result<()> {
        anyhow::bail!(
            "DeepSeek-V4.1 is served from its GGUF quantization and cannot be requantized"
        )
    }
}

impl CacheManagerMixin for Deepseek41Pipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) -> candle_core::Result<()> {
        Ok(())
    }

    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}

    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) -> candle_core::Result<()> {
        Ok(())
    }

    fn cache(&self) -> &EitherCache {
        &self.dummy_cache
    }
}

impl MetadataMixin for Deepseek41Pipeline {
    fn device(&self) -> Device {
        self.runner.model().device.clone()
    }

    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }

    fn name(&self) -> String {
        self.model_id.clone()
    }

    fn reset_non_granular_state(&self) {}

    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }

    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        self.generation_defaults.clone()
    }

    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
}

impl AnyMoePipelineMixin for Deepseek41Pipeline {}

pub(super) fn dummy_cache() -> EitherCache {
    EitherCache::Full(Cache::new(0, false))
}

#[async_trait::async_trait]
impl Pipeline for Deepseek41Pipeline {
    fn requires_uniform_prompt_batch(&self) -> bool {
        false
    }

    fn requires_uniform_completion_batch(&self) -> bool {
        false
    }

    fn supports_batched_cuda_sampling(&self) -> bool {
        !self.runner.has_dspark()
    }

    fn keeps_argmax_through_tools(&self) -> bool {
        true
    }

    fn replicates_prompts(&self) -> bool {
        !self.has_vision && self.runner.stage().is_none()
    }

    #[cfg(feature = "v100")]
    fn supports_ragged_default_decode(&self) -> bool {
        self.runner.ragged_decode_enabled()
    }

    #[cfg(feature = "v100")]
    fn supports_default_prefill_quantum(&self) -> bool {
        !self.has_vision && self.runner.ced_prompt_quantum_enabled()
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn supports_active_ram_schedule(&self) -> bool {
        self.runner.active_ram_ready()
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn apply_active_ram_transition(
        &mut self,
        transition: crate::distributed::ActiveRamTransition,
        sequence: Option<&Sequence>,
    ) -> anyhow::Result<bool> {
        use crate::distributed::ActiveRamTransition::{Park, Resume};

        match transition {
            Park(command) => self.runner.park_active_ram_after_step(sequence, command),
            Resume(command) => self.runner.resume_active_ram(sequence, command),
        }
    }

    fn supports_cluster_vram_maintenance(&self) -> bool {
        true
    }

    fn probe_cluster_vram_health(&mut self) -> anyhow::Result<Option<ClusterVramHealth>> {
        self.runner.probe_cluster_vram_health()
    }

    fn wash_idle_cluster_memory(&mut self) -> anyhow::Result<ClusterWashReport> {
        #[cfg(feature = "v100")]
        for seq_id in self
            .ced_prefills
            .drain()
            .map(|(id, _)| id)
            .collect::<Vec<_>>()
        {
            self.runner.discard_incomplete_ced_prompt(seq_id);
        }
        self.runner.wash_idle_memory()
    }

    fn estimate_request_vram(
        &self,
        prompt_tokens_est: usize,
        max_gen_tokens: usize,
        n_choices: usize,
    ) -> Option<VramAdmissionEstimate> {
        Some(self.runner.estimate_request_vram(
            prompt_tokens_est,
            max_gen_tokens,
            n_choices,
            self.metadata.max_seq_len,
        ))
    }

    #[cfg(feature = "v100")]
    async fn step_default_prefill_quantum(
        &mut self,
        sequence: &mut Sequence,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<DefaultPrefillQuantum> {
        let seq_id = *sequence.id();
        let tokens = sequence.get_toks();
        let max_len = self.metadata.max_seq_len;
        if tokens.len() > max_len {
            candle_core::bail!(
                "the prompt is {} tokens, the model length is {max_len}",
                tokens.len()
            );
        }
        let start = sequence.num_computed_tokens();
        let request = CedPromptRequest {
            seq_id,
            start,
            tokens,
            capacity: initial_state_capacity(tokens.len(), sequence.explicit_max_len(), max_len),
        };
        let result = self
            .runner
            .advance_ced_prompt_quantum(request, self.ced_prefills.remove(&seq_id))
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?;
        let (processed_tokens, cached_tokens, finished) = match result {
            CedPromptAdvance::Pending {
                cursor,
                processed_tokens,
                cached_tokens,
            } => {
                if start == 0 && cached_tokens > 0 {
                    sequence.set_prefix_cache_len(cached_tokens);
                }
                self.ced_prefills.insert(seq_id, cursor);
                (processed_tokens, cached_tokens, false)
            }
            CedPromptAdvance::Complete {
                logits,
                processed_tokens,
                cached_tokens,
            } => {
                // Set before sampling so the first streamed chunk and max_tokens=1 usage include cached_tokens.
                if start == 0 && cached_tokens > 0 {
                    sequence.set_prefix_cache_len(cached_tokens);
                }
                self.sample_causal_gen(
                    &mut [sequence],
                    vec![logits.i(0)?],
                    prefix_cacher,
                    disable_eos_stop,
                    rng,
                )
                .await?;
                (processed_tokens, cached_tokens, true)
            }
        };
        Ok(DefaultPrefillQuantum {
            processed: processed_tokens,
            cached_tokens,
            finished,
        })
    }

    fn stage_runtime(&self) -> Option<&StageRuntime> {
        self.runner.stage()
    }

    fn stage_handoff_spec(&self) -> Option<HandoffSpec> {
        Some(self.handoff.clone())
    }

    fn stage_handoff_rows(&self) -> Option<usize> {
        Some(self.runner.chunk())
    }

    fn attach_stage_runtime(&mut self, runtime: StageRuntime) -> candle_core::Result<()> {
        self.runner
            .attach_stage(runtime)
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> candle_core::Result<()> {
        #[cfg(feature = "v100")]
        for &seq_id in seq_ids {
            if self.ced_prefills.remove(&seq_id).is_some() {
                self.runner.discard_incomplete_ced_prompt(seq_id);
            }
        }
        self.runner.release(seq_ids);
        Ok(())
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> candle_core::Result<ForwardInputsResult> {
        if return_raw_logits {
            candle_core::bail!("DeepSeek-V4.1 does not return raw logits");
        }
        let StepInputs {
            rows,
            speculative_prefixes,
        } = *inputs.downcast().map_err(|_| {
            candle_core::Error::msg("the DeepSeek-V4.1 pipeline was handed another model's inputs")
        })?;
        let logits = self
            .runner
            .run_with_speculation(&rows, &speculative_prefixes)
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?;
        Ok(ForwardInputsResult::CausalGeneration { logits })
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<()> {
        for seq in seqs.iter_mut() {
            if let Some(cached) = self.runner.take_prompt_cached_tokens(*seq.id()) {
                if cached > 0 {
                    seq.set_prefix_cache_len(cached);
                }
            }
        }
        #[cfg(feature = "v100")]
        if let Some(emission) = self.runner.take_dspark_emission() {
            if seqs.len() != 1 || *seqs[0].id() != emission.seq_id {
                candle_core::bail!("DSpark emission does not match the active sequence");
            }
            let count = emission.logits.dim(0)?;
            let mut emitted = 0;
            for index in 0..count {
                if !seqs[0].is_running() {
                    break;
                }
                if let Err(error) = sample_and_add_toks(
                    self,
                    seqs,
                    vec![emission.logits.narrow(0, index, 1)?.unsqueeze(0)?],
                    prefix_cacher,
                    disable_eos_stop,
                    rng.clone(),
                )
                .await
                {
                    self.runner.discard_dspark_tail(emission.seq_id);
                    if self.runner.model().tp.world > 1 {
                        crate::distributed::group_fail_stop(&format!(
                            "DSpark sampling failed: {error}"
                        ));
                    }
                    return Err(error);
                }
                emitted += 1;
            }
            self.runner.record_dspark_emitted(emitted);
            if let Err(error) = self.runner.agree_dspark_emitted(emitted) {
                if self.runner.model().tp.world > 1 {
                    crate::distributed::group_fail_stop(&format!(
                        "DSpark emission failed: {error:#}"
                    ));
                }
                return Err(candle_core::Error::msg(error.to_string()));
            }
            if emitted != count {
                self.runner.discard_dspark_tail(emission.seq_id);
            }
            return Ok(());
        }
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }

    fn category(&self) -> ModelCategory {
        if self.has_vision {
            ModelCategory::Multimodal {
                prefixer: Arc::new(Deepseek41Prefixer),
                video_sampling: Default::default(),
            }
        } else {
            ModelCategory::Text
        }
    }
}
