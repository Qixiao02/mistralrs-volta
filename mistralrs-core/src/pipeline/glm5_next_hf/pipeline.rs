//! `Pipeline` of GLM-5.3 served from its NVFP4 checkpoint: the engine's sequences run one after another through this
//! process's stage of the model, which keeps its own per-sequence state instead of the engine's KV cache.

use std::{any::Any, sync::Arc};

use candle_core::{DType, Device, IndexOp, Tensor};
use mistralrs_quant::IsqType;
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use super::{
    inputs::{
        greedy_sequence, sequence_image_spans, sequence_stop_limits, Glm5NextPrefixer,
        Glm5NextStepProcessor, StepInputs, IDS_TARGET,
    },
    options::Glm5NextOptions,
    plan::{mailbox_rows, token_hash},
    runner::{
        ChunkOutcome, ChunkRequest, Glm5NextRunner, NextPrefillHint, PassModel, PromptVisuals,
        StepOutput,
    },
    serve_tuning::Glm5NextPromptIds,
    stage_model::Glm5NextStageModel,
};
use crate::{
    device_map::DeviceMapper,
    kv_cache::{Cache, EitherCache},
    models::glm5_next::spec_multi::MAX_MULTI_VERIFY_ROWS,
    pipeline::{
        sampling::{finish_or_add_toks_to_seq, sample_and_add_toks, sample_and_add_toks_batched},
        AnyMoePipelineMixin, CacheManagerMixin, ChatTemplate, ClusterVramHealth, ClusterWashReport,
        DefaultPrefillQuantum, ForwardInputsResult, GeneralMetadata, IsqPipelineMixin,
        MetadataMixin, ModelCategory, Pipeline, PreProcessingMixin, Processor,
        VramAdmissionEstimate,
    },
    pipeline_parallel::{stop_group, HandoffSpec, PipelineStage, RowOutcome, StageRuntime},
    prefix_cacher::PrefixCacheManagerV2,
    response::Response,
    sampler::Logprobs,
    sequence::{Sequence, SequenceState},
};

pub(super) enum ParkedTokens {
    Unexchanged(Vec<u32>),
    Exchanged(Vec<u32>),
    ExchangedMulti(Vec<Vec<u32>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TieredAdmissionSpec {
    pub hot_gpu_tokens: usize,
    pub hot_ring_bytes: usize,
    pub cold_bytes_per_position: usize,
}

pub(super) fn adjust_tiered_vram_estimate(
    mut est: VramAdmissionEstimate,
    tiered: Option<TieredAdmissionSpec>,
    capacity: usize,
    n_choices: usize,
) -> VramAdmissionEstimate {
    if let Some(spec) = tiered {
        // Long requests pay fixed ring buffers in HBM; short requests stay full-HBM.
        let extra = if capacity > spec.hot_gpu_tokens {
            spec.hot_ring_bytes
        } else {
            capacity.saturating_mul(spec.cold_bytes_per_position)
        };
        est.persistent_kv_bytes = est
            .persistent_kv_bytes
            .saturating_add(extra.saturating_mul(n_choices.max(1)));
    }
    est
}

pub struct Glm5NextHfPipeline {
    pub(super) runner: Glm5NextRunner<Glm5NextStageModel>,
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) chat_template: Arc<ChatTemplate>,
    pub(super) model_id: String,
    pub(super) metadata: Arc<GeneralMetadata>,
    pub(super) generation_defaults: Option<crate::ModelGenerationDefaults>,
    pub(super) processor: Arc<Glm5NextStepProcessor>,
    pub(super) dummy_cache: EitherCache,
    pub(super) handoff: HandoffSpec,
    pub(super) options: Glm5NextOptions,
    pub(super) tp_size: usize,
    pub(super) pp_p2p_ok: bool,
    pub(super) has_vision: bool,
    pub(super) admission_bytes_per_position: usize,
    pub(super) tiered_admission: Option<TieredAdmissionSpec>,
    /// The greedy tokens of the step that just ran, until the sampler takes them.
    pub(super) pending_tokens: std::sync::Mutex<Option<ParkedTokens>>,
}

impl PreProcessingMixin for Glm5NextHfPipeline {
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

impl IsqPipelineMixin for Glm5NextHfPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> anyhow::Result<()> {
        anyhow::bail!("GLM-5.3 is served from its NVFP4 checkpoint and cannot be requantized")
    }
}

impl CacheManagerMixin for Glm5NextHfPipeline {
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
        *self
            .pending_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        Ok(())
    }

    fn cache(&self) -> &EitherCache {
        &self.dummy_cache
    }
}

impl MetadataMixin for Glm5NextHfPipeline {
    fn device(&self) -> Device {
        self.runner.model().device().clone()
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

    fn reclaim_cuda_graph_memory(
        &self,
        _max_entries: usize,
        _origin: crate::distributed::GraphReclaimOrigin,
    ) -> usize {
        self.runner.reclaim_shared_graphs()
    }
}

impl AnyMoePipelineMixin for Glm5NextHfPipeline {}

pub(super) fn dummy_cache() -> EitherCache {
    EitherCache::Full(Cache::new(0, false))
}

pub(super) fn sampled_logprobs(token: u32) -> Logprobs {
    Logprobs {
        token,
        logprob: 0.0,
        bytes: None,
        top_logprobs: None,
    }
}

fn sampled(token: u32) -> RowOutcome {
    RowOutcome::Sampled(sampled_logprobs(token))
}

fn trace_sampled_tokens(seqs: &[&mut Sequence]) {
    if tracing::enabled!(target: IDS_TARGET, tracing::Level::DEBUG) {
        for seq in seqs.iter() {
            let tokens = seq.get_toks();
            if let Some(&token) = tokens.last() {
                tracing::debug!(
                    target: IDS_TARGET,
                    seq = *seq.id(),
                    position = tokens.len() - 1,
                    token
                );
            }
        }
    }
}

impl Glm5NextHfPipeline {
    // Parks the greedy tokens of a step for the sampler; a stage without them has nothing to park.
    fn keep_tokens(&self, output: StepOutput) -> candle_core::Result<()> {
        let parked = match output {
            StepOutput::Tokens(tokens) => Some(ParkedTokens::Unexchanged(tokens)),
            StepOutput::ExchangedTokens(tokens) => Some(ParkedTokens::Exchanged(tokens)),
            StepOutput::ExchangedMultiTokens(tokens) => Some(ParkedTokens::ExchangedMulti(tokens)),
            StepOutput::Placeholder | StepOutput::Logits(_) => None,
        };
        if let Some(parked) = parked {
            *self
                .pending_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(parked);
        }
        Ok(())
    }

    // One logits tensor per sequence for the sampler, which takes the parked tokens or the published rows instead
    // when this stage has no logits to give.
    fn sampler_inputs(&self, output: StepOutput, rows: usize) -> candle_core::Result<Vec<Tensor>> {
        match output {
            StepOutput::Logits(logits) => (0..rows).map(|row| logits.i(row)).collect(),
            other => {
                self.keep_tokens(other)?;
                (0..rows)
                    .map(|_| Tensor::zeros(1, DType::F32, &Device::Cpu))
                    .collect()
            }
        }
    }

    #[cfg(feature = "v100")]
    fn connect_host_link(
        &mut self,
        stage: &PipelineStage,
        max_rows: usize,
        rank: usize,
        tp_size: usize,
    ) -> anyhow::Result<StageRuntime> {
        use super::options::Glm5NextHandoff;
        use crate::{
            models::glm5_next::{
                pp::{
                    connect_stage_serving_dynamic, HandoffMode, LinkSetup, StageIndex, StagePlan,
                    Transport,
                },
                tuning::glm5_next_tuning,
            },
            pipeline_parallel::{StageVoteRing, MAX_VOTE_RANKS},
        };

        let (runtime, dynamic_link) = {
            let model = self.runner.model().inner();
            let plan = StagePlan {
                index: if stage.is_first() {
                    StageIndex::First
                } else {
                    StageIndex::Last
                },
                spec: model.stage_spec().clone(),
                pipeline: stage.clone(),
            };
            let setup = LinkSetup {
                plan: &plan,
                num_layers: self.metadata.num_hidden_layers,
                spec: self.handoff.clone(),
                max_rows,
                depth: self.options.depth,
                rank,
                tp_size,
                transport: Transport::from_env()?.resolve(self.pp_p2p_ok),
                handoff: match self.options.handoff {
                    Glm5NextHandoff::Sliced => HandoffMode::Sliced,
                    Glm5NextHandoff::Whole => HandoffMode::Whole,
                },
                device: model.device(),
            };
            connect_stage_serving_dynamic(
                setup,
                glm5_next_tuning(),
                &self.options.serve.to_string(),
            )?
        };
        self.runner.set_dynamic_link(dynamic_link);
        let world_size = stage.count() * tp_size;
        if world_size > 1 {
            anyhow::ensure!(
                world_size <= MAX_VOTE_RANKS,
                "GLM-5.3 world_size {world_size} exceeds MAX_VOTE_RANKS ({MAX_VOTE_RANKS})"
            );
            let global_rank = stage.index() * tp_size + rank;
            let ring = StageVoteRing::open(&stage.session().to_string(), world_size, global_rank)?;
            self.runner.set_vote_ring(ring);
            if tp_size > 1 && !self.runner.has_stage_vote_ring() {
                let stage_ring = StageVoteRing::open(
                    &format!("{}-s{}", stage.session(), stage.index()),
                    tp_size,
                    rank,
                )?;
                self.runner.set_stage_vote_ring(stage_ring);
            }
        }
        Ok(runtime)
    }

    #[cfg(not(feature = "v100"))]
    fn connect_host_link(
        &mut self,
        _stage: &PipelineStage,
        _max_rows: usize,
        _rank: usize,
        _tp_size: usize,
    ) -> anyhow::Result<StageRuntime> {
        let _ = self.pp_p2p_ok;
        anyhow::bail!("GLM-5.3 pipeline stages need the v100 build")
    }
}

#[async_trait::async_trait]
impl Pipeline for Glm5NextHfPipeline {
    fn requires_uniform_prompt_batch(&self) -> bool {
        false
    }

    fn requires_uniform_completion_batch(&self) -> bool {
        false
    }

    // The sequences of a step have states of their own, so sequences of any lengths decode in the same step.
    fn supports_ragged_default_decode(&self) -> bool {
        true
    }

    fn supports_batched_cuda_sampling(&self) -> bool {
        true
    }

    fn keeps_argmax_through_tools(&self) -> bool {
        true
    }

    fn replicates_prompts(&self) -> bool {
        self.options.serve.prompt_ids == Glm5NextPromptIds::Replicated
    }

    // A prompt advances one chunk per engine step, so the sequences that are decoding keep going and a closed
    // connection is noticed between chunks.
    fn supports_default_prefill_quantum(&self) -> bool {
        true
    }

    fn set_next_prefill_hint(&mut self, next: Option<&Sequence>) {
        // Warm-next prefill only runs on stage 0 of a multi-stage pipeline; skip cloning prompt tokens on PP=1.
        let spec = self.runner.model().spec();
        if !spec.embed || spec.head || self.runner.stage().is_none() {
            self.runner.set_next_prefill_hint(None);
            return;
        }
        let Some(seq) = next else {
            self.runner.set_next_prefill_hint(None);
            return;
        };
        let tokens = seq.get_toks();
        let max_len = self.metadata.max_seq_len;
        if seq.num_computed_tokens() != 0
            || seq.images().is_some()
            || tokens.is_empty()
            || tokens.len() > max_len
        {
            self.runner.set_next_prefill_hint(None);
            return;
        }
        let capacity = self.runner.reserve_policy().initial(
            tokens.len(),
            seq.max_generation_len(max_len),
            max_len,
        );
        if self
            .runner
            .matches_next_prefill_hint(*seq.id(), tokens.len(), capacity)
        {
            return;
        }
        self.runner.set_next_prefill_hint(Some(NextPrefillHint {
            seq_id: *seq.id(),
            tokens: tokens.to_vec(),
            capacity,
        }));
    }

    async fn step_default_prefill_quantum(
        &mut self,
        sequence: &mut Sequence,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<DefaultPrefillQuantum> {
        *self
            .pending_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.processor.set_disable_eos_stop(disable_eos_stop);
        let start = sequence.num_computed_tokens();
        if start == 0 {
            self.processor
                .expand_sequence(sequence)
                .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?;
        }
        let seq_id = *sequence.id();
        let max_len = self.metadata.max_seq_len;
        let prompt_len = sequence.get_toks().len();
        if prompt_len > max_len {
            candle_core::bail!("the prompt is {prompt_len} tokens, the model length is {max_len}");
        }
        if start == 0 {
            if let Some(tools) = sequence
                .tool_call_state
                .as_ref()
                .and_then(|s| s.declared_tools())
            {
                self.runner.register_sequence_tools(seq_id, tools);
            }
        }
        let capacity = self.runner.reserve_policy().initial(
            prompt_len,
            sequence.max_generation_len(max_len),
            max_len,
        );
        let greedy = greedy_sequence(sequence);
        if start == 0 {
            if !greedy {
                if let Some(spec) = self.processor.draw_sequence_sample_spec(sequence, 0) {
                    self.runner.set_prompt_sample(seq_id, spec);
                } else {
                    self.runner.clear_prompt_sample(seq_id);
                }
            } else {
                self.runner.clear_prompt_sample(seq_id);
            }
        }
        let (max_new_remaining, stop_tokens, _) =
            sequence_stop_limits(sequence, &self.metadata.eos_tok, disable_eos_stop, max_len);
        let speculate = greedy || self.runner.has_prompt_sample(seq_id);
        let image_spans = if start == 0 {
            let tokens = sequence.get_toks();
            tracing::debug!(
                target: IDS_TARGET,
                seq = seq_id,
                prompt_tokens = tokens.len(),
                prompt_hash = %format_args!("{:016x}", token_hash(tokens)),
            );
            sequence_image_spans(sequence)
        } else {
            Vec::new()
        };
        let embed_stage = self.runner.model().spec().embed;
        let visuals = PromptVisuals {
            images: (start == 0 && embed_stage)
                .then(|| sequence.images())
                .flatten(),
            spans: &image_spans,
        };
        let outcome = self
            .runner
            .run_chunk_with_visuals(
                ChunkRequest {
                    seq_id,
                    start,
                    tokens: sequence.get_toks(),
                    capacity,
                    max_new_remaining,
                    stop_tokens: &stop_tokens,
                    speculate,
                },
                visuals,
                greedy,
            )
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?;
        let cached_tokens = self.runner.last_chunk_cached_tokens();
        if start == 0 && cached_tokens > 0 {
            sequence.set_prefix_cache_len(cached_tokens);
        }
        if start == 0 && !matches!(outcome, ChunkOutcome::Waiting) {
            let _ = sequence.take_images();
        }
        let (processed_tokens, finished) = match outcome {
            ChunkOutcome::Waiting => (0, false),
            ChunkOutcome::Pending { processed } => (processed, false),
            ChunkOutcome::Done { processed, output } => {
                let logits = self.sampler_inputs(output, 1)?;
                self.sample_causal_gen(
                    &mut [sequence],
                    logits,
                    prefix_cacher,
                    disable_eos_stop,
                    rng,
                )
                .await?;
                (processed, true)
            }
        };
        Ok(DefaultPrefillQuantum {
            processed: processed_tokens,
            cached_tokens,
            finished,
        })
    }

    fn can_step_completion_sequence(&self, seq_id: usize) -> bool {
        self.runner.can_step_completion_sequence(seq_id)
    }

    fn supports_cluster_vram_maintenance(&self) -> bool {
        true
    }

    fn probe_cluster_vram_health(&mut self) -> anyhow::Result<Option<ClusterVramHealth>> {
        self.runner.probe_cluster_vram_health()
    }

    fn wash_idle_cluster_memory(&mut self) -> anyhow::Result<ClusterWashReport> {
        self.runner.wash_idle_memory()
    }

    fn estimate_request_vram(
        &self,
        prompt_tokens_est: usize,
        max_gen_tokens: usize,
        n_choices: usize,
    ) -> Option<VramAdmissionEstimate> {
        let base = self.runner.estimate_request_vram(
            prompt_tokens_est,
            max_gen_tokens,
            n_choices,
            self.metadata.max_seq_len,
            self.admission_bytes_per_position,
        );
        let capacity = self.runner.reserve_policy().initial(
            prompt_tokens_est,
            max_gen_tokens,
            self.metadata.max_seq_len,
        );
        Some(adjust_tiered_vram_estimate(
            base,
            self.tiered_admission,
            capacity,
            n_choices,
        ))
    }

    fn stage_runtime(&self) -> Option<&StageRuntime> {
        self.runner.stage()
    }

    fn stage_handoff_spec(&self) -> Option<HandoffSpec> {
        Some(self.handoff.clone())
    }

    fn stage_handoff_rows(&self) -> Option<usize> {
        Some(mailbox_rows(
            self.options.handoff,
            self.options.pass_rows.get().max(MAX_MULTI_VERIFY_ROWS),
            self.tp_size,
        ))
    }

    fn connect_stage_runtime(
        &mut self,
        stage: &PipelineStage,
        max_rows: usize,
        rank: usize,
        tp_size: usize,
    ) -> Option<anyhow::Result<StageRuntime>> {
        Some(self.connect_host_link(stage, max_rows, rank, tp_size))
    }

    fn attach_stage_runtime(&mut self, runtime: StageRuntime) -> candle_core::Result<()> {
        self.runner
            .attach_stage(runtime)
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> candle_core::Result<()> {
        self.runner.release(seq_ids);
        Ok(())
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> candle_core::Result<ForwardInputsResult> {
        *self
            .pending_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        if return_raw_logits {
            candle_core::bail!("GLM-5.3 does not return raw logits");
        }
        let StepInputs {
            rows,
            greedy,
            visuals,
            tools,
        } = *inputs.downcast().map_err(|_| {
            candle_core::Error::msg("the GLM-5.3 pipeline was handed another model's inputs")
        })?;
        for (seq_id, seq_tools) in tools {
            self.runner.register_sequence_tools(seq_id, &seq_tools);
        }
        let output = self
            .runner
            .run_with_visuals(&rows, &visuals, greedy)
            .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?;
        let logits = match output {
            StepOutput::Logits(logits) => logits,
            other => {
                self.keep_tokens(other)?;
                Tensor::zeros((rows.len(), 1), DType::F32, &Device::Cpu)?
            }
        };
        Ok(ForwardInputsResult::CausalGeneration { logits })
    }

    async fn try_sample_causal_gen_batched(
        &self,
        seqs: &mut [&mut Sequence],
        logits: &Tensor,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<bool> {
        if seqs.iter().all(|seq| greedy_sequence(seq))
            || self
                .pending_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
        {
            return Ok(false);
        }
        self.processor.set_disable_eos_stop(disable_eos_stop);
        crate::speculative::driver::clear_staged_speculative_tokens(seqs);
        sample_and_add_toks_batched(
            self,
            seqs,
            logits.clone(),
            prefix_cacher,
            disable_eos_stop,
            rng,
        )
        .await?;
        trace_sampled_tokens(seqs);
        Ok(true)
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<()> {
        self.processor.set_disable_eos_stop(disable_eos_stop);
        let parked = self
            .pending_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        match parked {
            Some(ParkedTokens::Unexchanged(tokens)) => {
                self.sample_greedy(seqs, tokens, prefix_cacher, disable_eos_stop)
                    .await?
            }
            Some(ParkedTokens::Exchanged(tokens)) => {
                self.sample_exchanged(seqs, tokens, prefix_cacher, disable_eos_stop)
                    .await?
            }
            Some(ParkedTokens::ExchangedMulti(per_seq)) => {
                self.sample_exchanged_multi(seqs, per_seq, prefix_cacher, disable_eos_stop)
                    .await?
            }
            None => {
                sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng)
                    .await?
            }
        }
        trace_sampled_tokens(seqs);
        Ok(())
    }

    fn category(&self) -> ModelCategory {
        if self.has_vision {
            ModelCategory::Multimodal {
                prefixer: Arc::new(Glm5NextPrefixer),
                video_sampling: Default::default(),
            }
        } else {
            ModelCategory::Text
        }
    }
}

impl Glm5NextHfPipeline {
    /// The last stage's greedy tokens, exchanged with the other ranks and stages like any sampled outcome.
    async fn sample_greedy(
        &self,
        seqs: &mut [&mut Sequence],
        tokens: Vec<u32>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
    ) -> candle_core::Result<()> {
        if tokens.len() != seqs.len() {
            candle_core::bail!(
                "the head picked {} tokens for {} sequences",
                tokens.len(),
                seqs.len()
            );
        }
        let outcomes = match self.runner.stage() {
            Some(runtime) => match runtime.exchange_outcomes(tokens.len(), || {
                tokens.iter().map(|&t| sampled(t)).collect()
            }) {
                Ok(outcomes) => outcomes,
                Err(error) => {
                    stop_group(&format!("{error:#}"));
                }
            },
            None => tokens.iter().map(|&t| sampled(t)).collect(),
        };
        let metadata = self.get_metadata();
        for (outcome, seq) in std::iter::zip(outcomes, seqs.iter_mut()) {
            let logprobs = match outcome.into_result() {
                Ok(lp) => lp,
                Err(err) => {
                    if seq
                        .responder()
                        .send(Response::InternalError(err.into()))
                        .await
                        .is_err()
                    {
                        tracing::warn!("Receiver disconnected");
                    }
                    seq.set_state(SequenceState::Error);
                    continue;
                }
            };
            let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);
            finish_or_add_toks_to_seq(self, prefix_cacher, seq, logprobs, eos_tok, true).await?;
        }
        Ok(())
    }

    async fn sample_exchanged(
        &self,
        seqs: &mut [&mut Sequence],
        tokens: Vec<u32>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
    ) -> candle_core::Result<()> {
        let metadata = self.get_metadata();
        if seqs.len() == 1 {
            if tokens.is_empty() {
                candle_core::bail!("exchanged speculative step returned zero tokens");
            }
            let seq = &mut seqs[0];
            for token in tokens {
                if seq.is_finished_paged_attn() {
                    break;
                }
                let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);
                finish_or_add_toks_to_seq(
                    self,
                    prefix_cacher,
                    seq,
                    sampled_logprobs(token),
                    eos_tok,
                    true,
                )
                .await?;
            }
            return Ok(());
        }
        if tokens.len() != seqs.len() {
            candle_core::bail!(
                "exchanged {} tokens for {} sequences",
                tokens.len(),
                seqs.len()
            );
        }
        for (token, seq) in std::iter::zip(tokens, seqs.iter_mut()) {
            let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);
            finish_or_add_toks_to_seq(
                self,
                prefix_cacher,
                seq,
                sampled_logprobs(token),
                eos_tok,
                true,
            )
            .await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{adjust_tiered_vram_estimate, TieredAdmissionSpec};
    use crate::pipeline::VramAdmissionEstimate;

    #[test]
    fn tiered_admission_charges_full_hbm_below_hot_window_and_ring_above() {
        let mla_layers = 11usize;
        let kpool_pos = 64 * mla_layers;
        let tiered = TieredAdmissionSpec {
            hot_gpu_tokens: 33_792,
            hot_ring_bytes: 35 * 540_672 * mla_layers,
            cold_bytes_per_position: 528 * mla_layers,
        };
        let overhead = 64usize << 20;

        let short_cap = 8_192usize;
        let short_base = VramAdmissionEstimate {
            persistent_kv_bytes: short_cap * kpool_pos + overhead,
            transient_prefill_bytes: 0,
        };
        let short_est = adjust_tiered_vram_estimate(short_base, Some(tiered), short_cap, 1);
        assert_eq!(
            short_est.persistent_kv_bytes,
            short_cap * (592 * mla_layers) + overhead
        );

        let long_cap = 262_144usize;
        let long_base = VramAdmissionEstimate {
            persistent_kv_bytes: (long_cap * kpool_pos + overhead) * 2,
            transient_prefill_bytes: 0,
        };
        let long_est = adjust_tiered_vram_estimate(long_base, Some(tiered), long_cap, 2);
        assert_eq!(
            long_est.persistent_kv_bytes,
            (long_cap * kpool_pos + tiered.hot_ring_bytes + overhead) * 2
        );
    }
}
