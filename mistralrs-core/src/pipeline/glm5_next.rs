use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{bail, ensure, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{
    distributed::AllGather, Comm, GgufArchive, GgufBindingMap, GgufWeightSource, Id, IsqType,
    QuantizedConfig,
};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::info;

use crate::{
    device_map::DeviceMapper,
    distributed,
    kv_cache::{Cache, EitherCache},
    models::glm5_next::{
        config::Glm5NextHfConfig,
        hf_weights::Glm5NextHfCheckpoint,
        layer::Glm5NextRoutedExperts,
        prefix_cache::{
            should_checkpoint_prefill_step, Glm5PrefixCache, Glm5PrefixCacheConfig, MlaShardGather,
            PrefixMatch, DEFAULT_HOST_RAM_MIB,
        },
        Glm5NextCache, Glm5NextConfig, Glm5NextModel,
    },
    paged_attention::{KvCacheLayout, ModelConfigMetadata},
    pipeline::{
        chat_template::{calculate_eos_tokens, GenerationConfig},
        llg::build_llg_factory,
        sampling::sample_and_add_toks,
        text_models_inputs_processor::PagedAttentionMeta,
        AnyMoePipelineMixin, CacheManagerMixin, ChatTemplate, ForwardInputsResult, GeneralMetadata,
        InputProcessorOutput, InputsProcessor, InputsProcessorType, InputsProcessorValidationError,
        IsqPipelineMixin, MessagesAction, MetadataMixin, Modalities, ModelCategory, ModelKind,
        Pipeline, PreProcessingMixin, Processor, SupportedModality,
    },
    prefix_cacher::PrefixCacheManagerV2,
    sequence::Sequence,
};

pub const DEFAULT_MAX_SEQ_LEN: usize = 32_768;
pub const DEFAULT_PREFILL_CHUNK: usize = 512;
const PREFILL_CHUNK_ENV: &str = "MISTRALRS_GLM5_PREFILL_CHUNK";
const GPU_CACHE_MIB_ENV: &str = "MISTRALRS_GLM5_GPU_CACHE_MIB";
const RAM_CACHE_MIB_ENV: &str = "MISTRALRS_GLM5_RAM_CACHE_MIB";
const MAX_IDLE_STATES: usize = 4;

pub struct Glm5NextLoadArgs<'a> {
    pub archive: Arc<GgufArchive>,
    pub model_files: &'a [PathBuf],
    pub config: Glm5NextConfig,
    pub bindings: GgufBindingMap,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub generation_config: Option<GenerationConfig>,
    pub model_id: String,
    pub kind: ModelKind,
    pub max_model_len: Option<usize>,
}

pub type LoadArgs<'a> = Glm5NextLoadArgs<'a>;

#[derive(Debug, Clone)]
pub struct Glm5NextStepRow {
    pub seq_id: usize,
    pub prompt: bool,
    pub start: usize,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Glm5NextStepInputs {
    pub rows: Vec<Glm5NextStepRow>,
}

pub struct Glm5NextStepProcessor {
    inputs: Arc<Glm5NextInputsProcessor>,
}

impl Glm5NextStepProcessor {
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            inputs: Arc::new(Glm5NextInputsProcessor { max_seq_len }),
        }
    }
}

impl Processor for Glm5NextStepProcessor {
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

struct Glm5NextInputsProcessor {
    max_seq_len: usize,
}

impl Glm5NextInputsProcessor {
    fn prompt_row(&self, seq: &Sequence) -> Result<Glm5NextStepRow> {
        ensure!(
            seq.prefix_cache_len() == 0,
            "GLM-5-Next pipeline manages its own state and does not accept a cached prefix"
        );
        let tokens = seq.get_toks().to_vec();
        if tokens.is_empty() {
            bail!("prompt sequence {} has no tokens", seq.id());
        }
        if tokens.len() > self.max_seq_len {
            return Err(InputsProcessorValidationError(format!(
                "the prompt is {} tokens, the model length is {}",
                tokens.len(),
                self.max_seq_len
            ))
            .into());
        }
        Ok(Glm5NextStepRow {
            seq_id: *seq.id(),
            prompt: true,
            start: 0,
            tokens,
        })
    }

    fn decode_row(&self, seq: &Sequence) -> Result<Glm5NextStepRow> {
        let tokens = seq.get_toks();
        let Some(&last) = tokens.last() else {
            bail!("sequence {} has no tokens to continue from", seq.id());
        };
        Ok(Glm5NextStepRow {
            seq_id: *seq.id(),
            prompt: false,
            start: tokens.len() - 1,
            tokens: vec![last],
        })
    }
}

impl InputsProcessor for Glm5NextInputsProcessor {
    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Text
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
        ensure!(!is_xlora, "GLM-5-Next does not support X-LoRA");
        ensure!(
            !return_raw_logits,
            "GLM-5-Next does not return raw prompt logits"
        );
        ensure!(
            paged_attn_metadata.is_none(),
            "GLM-5-Next manages its own hybrid KDA + MLA state without PagedAttention"
        );
        let rows = input_seqs
            .iter()
            .map(|seq| {
                if is_prompt {
                    self.prompt_row(seq)
                } else {
                    self.decode_row(seq)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(InputProcessorOutput {
            seq_indices: (0..rows.len()).collect(),
            inputs: Box::new(Glm5NextStepInputs { rows }),
        })
    }
}

pub struct Glm5NextSlot {
    pub cache: Glm5NextCache,
    pub tokens: Vec<u32>,
}

#[derive(Default)]
pub struct Glm5NextStateBook {
    active: HashMap<usize, Glm5NextSlot>,
    idle: VecDeque<Glm5NextCache>,
}

impl Glm5NextStateBook {
    pub fn held_tokens(&self) -> (usize, usize) {
        let active_tok: usize = self
            .active
            .values()
            .map(|slot| slot.cache.mla_capacity())
            .sum();
        let idle_tok: usize = self.idle.iter().map(Glm5NextCache::mla_capacity).sum();
        (active_tok + idle_tok, self.active.len() + self.idle.len())
    }

    pub fn begin(
        &mut self,
        seq_id: usize,
        make: impl FnOnce() -> candle_core::Result<Glm5NextCache>,
    ) -> Result<Glm5NextCache> {
        if let Some(mut slot) = self.active.remove(&seq_id) {
            slot.cache.reset();
            return Ok(slot.cache);
        }
        while self.active.len() > MAX_IDLE_STATES {
            let Some((&evict_id, _)) = self.active.iter().next() else {
                break;
            };
            if let Some(mut evicted) = self.active.remove(&evict_id) {
                evicted.cache.reset();
                if self.idle.len() < MAX_IDLE_STATES {
                    self.idle.push_back(evicted.cache);
                }
            }
        }
        if let Some(mut cache) = self.idle.pop_front() {
            cache.reset();
            return Ok(cache);
        }
        Ok(make()?)
    }

    #[cfg(test)]
    pub fn checkout(&mut self, seq_id: usize) -> Result<Glm5NextCache> {
        self.checkout_slot(seq_id).map(|slot| slot.cache)
    }

    pub fn checkout_slot(&mut self, seq_id: usize) -> Result<Glm5NextSlot> {
        self.active
            .remove(&seq_id)
            .ok_or_else(|| anyhow::anyhow!("sequence {seq_id} has no active GLM-5-Next state"))
    }

    #[cfg(test)]
    pub fn put_back(&mut self, seq_id: usize, cache: Glm5NextCache) {
        self.put_back_slot(
            seq_id,
            Glm5NextSlot {
                cache,
                tokens: Vec::new(),
            },
        );
    }

    pub fn put_back_slot(&mut self, seq_id: usize, slot: Glm5NextSlot) {
        self.active.insert(seq_id, slot);
    }

    pub fn release_with(&mut self, seq_ids: &[usize], mut on_release: impl FnMut(&Glm5NextSlot)) {
        for &seq_id in seq_ids {
            if let Some(mut slot) = self.active.remove(&seq_id) {
                on_release(&slot);
                slot.cache.reset();
                if self.idle.len() < MAX_IDLE_STATES {
                    self.idle.push_back(slot.cache);
                }
            }
        }
    }

    #[cfg(test)]
    pub fn release(&mut self, seq_ids: &[usize]) {
        self.release_with(seq_ids, |_| {});
    }
}

pub struct Glm5NextRunner {
    model: Glm5NextModel,
    states: Glm5NextStateBook,
    prefix_cache: Glm5PrefixCache,
    prefill_chunk: usize,
    max_seq_len: usize,
}

impl Glm5NextRunner {
    #[allow(dead_code)]
    pub fn new(model: Glm5NextModel, prefill_chunk: usize) -> Self {
        Self::with_prefix_cache(
            model,
            prefill_chunk,
            DEFAULT_MAX_SEQ_LEN,
            Glm5PrefixCacheConfig::default(),
        )
    }

    pub fn with_prefix_cache(
        model: Glm5NextModel,
        prefill_chunk: usize,
        max_seq_len: usize,
        cache_cfg: Glm5PrefixCacheConfig,
    ) -> Self {
        let prefix_cache = Glm5PrefixCache::new(
            model.config(),
            &model.stage_spec().layers,
            model.device().clone(),
            cache_cfg,
        );
        Self {
            model,
            states: Glm5NextStateBook::default(),
            prefix_cache,
            prefill_chunk: prefill_chunk.max(1),
            max_seq_len: max_seq_len.max(1),
        }
    }

    pub fn model(&self) -> &Glm5NextModel {
        &self.model
    }

    #[allow(dead_code)]
    pub fn prefix_cache(&self) -> &Glm5PrefixCache {
        &self.prefix_cache
    }

    pub fn release(&mut self, seq_ids: &[usize]) {
        let prefix_cache = &mut self.prefix_cache;
        self.states.release_with(seq_ids, |slot| {
            if !slot.tokens.is_empty() && slot.cache.seqlen == slot.tokens.len() {
                let _ = prefix_cache.save_checkpoint(&slot.tokens, &slot.cache, None, false);
            }
        });
        let (held_tokens, slot_count) = self.states.held_tokens();
        let _ = self.prefix_cache.set_active_tokens(held_tokens, slot_count);
    }

    pub fn run_rows(&mut self, rows: &[Glm5NextStepRow]) -> Result<Tensor> {
        ensure!(
            !rows.is_empty(),
            "Glm5NextRunner::run_rows received no rows"
        );
        let mut logits = Vec::with_capacity(rows.len());
        for row in rows {
            logits.push(self.run_row(row)?);
        }
        Ok(Tensor::cat(&logits, 0)?)
    }

    fn run_row(&mut self, row: &Glm5NextStepRow) -> Result<Tensor> {
        ensure!(
            !row.tokens.is_empty(),
            "sequence {} step row has no tokens",
            row.seq_id
        );
        let mut slot = if row.prompt {
            let model = &self.model;
            let cache = self.states.begin(row.seq_id, || model.new_cache())?;
            Glm5NextSlot {
                cache,
                tokens: Vec::new(),
            }
        } else {
            self.states.checkout_slot(row.seq_id)?
        };
        if slot.cache.seqlen != row.start {
            if row.prompt && row.start == 0 {
                slot.cache.reset();
                slot.tokens.clear();
            } else {
                bail!(
                    "sequence {} cache is at position {} but step starts at {}",
                    row.seq_id,
                    slot.cache.seqlen,
                    row.start
                );
            }
        }

        let dev = self.model.device().clone();
        let logits = if row.prompt {
            let target_cap = self.max_seq_len.max(row.tokens.len());
            let prefix_start =
                match self
                    .prefix_cache
                    .lookup(&row.tokens, target_cap, &mut slot.cache)?
                {
                    PrefixMatch::Exact { logits: Some(l) } => {
                        let out = l.to_dtype(self.model.act_dtype())?;
                        slot.tokens.clear();
                        slot.tokens.extend_from_slice(&row.tokens);
                        self.states.put_back_slot(row.seq_id, slot);
                        let (held_tokens, slot_count) = self.states.held_tokens();
                        self.prefix_cache
                            .set_active_tokens(held_tokens, slot_count)?;
                        return Ok(out);
                    }
                    PrefixMatch::Exact { logits: None } => 0,
                    PrefixMatch::Partial { len } => len,
                    PrefixMatch::Miss => 0,
                };
            let rem = &row.tokens[prefix_start..];
            let mut offset = 0usize;
            let mut final_logits = None;
            while offset < rem.len() {
                let end = (offset + self.prefill_chunk).min(rem.len());
                let chunk = &rem[offset..end];
                let input_ids = Tensor::from_slice(chunk, (1, chunk.len()), &dev)?;
                if end < rem.len() {
                    self.model.advance_prefill(&input_ids, &mut slot.cache)?;
                    let pos = slot.cache.seqlen;
                    if should_checkpoint_prefill_step(pos) {
                        self.prefix_cache.save_checkpoint(
                            &row.tokens[..pos],
                            &slot.cache,
                            None,
                            false,
                        )?;
                    }
                } else {
                    let out = self.model.forward(&input_ids, &mut slot.cache)?;
                    self.prefix_cache.save_checkpoint(
                        &row.tokens,
                        &slot.cache,
                        Some(&out),
                        true,
                    )?;
                    final_logits = Some(out);
                }
                offset = end;
            }
            slot.tokens.clear();
            slot.tokens.extend_from_slice(&row.tokens);
            final_logits.expect("non-empty prompt produces final chunk logits")
        } else {
            let input_ids = Tensor::from_slice(&row.tokens, (1, row.tokens.len()), &dev)?;
            let out = self.model.forward(&input_ids, &mut slot.cache)?;
            slot.tokens.extend_from_slice(&row.tokens);
            out
        };

        self.states.put_back_slot(row.seq_id, slot);
        let (held_tokens, slot_count) = self.states.held_tokens();
        self.prefix_cache
            .set_active_tokens(held_tokens, slot_count)?;
        Ok(logits)
    }
}

pub struct Glm5NextPipeline {
    runner: Glm5NextRunner,
    tokenizer: Arc<Tokenizer>,
    chat_template: Arc<ChatTemplate>,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    generation_defaults: Option<crate::ModelGenerationDefaults>,
    processor: Arc<Glm5NextStepProcessor>,
    dummy_cache: EitherCache,
}

impl PreProcessingMixin for Glm5NextPipeline {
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

impl IsqPipelineMixin for Glm5NextPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        bail!("GLM-5-Next is served directly from its GGUF quantization and cannot be requantized")
    }
}

impl CacheManagerMixin for Glm5NextPipeline {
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

impl MetadataMixin for Glm5NextPipeline {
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
}

impl AnyMoePipelineMixin for Glm5NextPipeline {}

#[async_trait::async_trait]
impl Pipeline for Glm5NextPipeline {
    fn requires_uniform_prompt_batch(&self) -> bool {
        false
    }

    fn requires_uniform_completion_batch(&self) -> bool {
        false
    }

    fn supports_batched_cuda_sampling(&self) -> bool {
        true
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
        if return_raw_logits {
            candle_core::bail!("GLM-5-Next does not return raw logits");
        }
        let Glm5NextStepInputs { rows } = *inputs.downcast().map_err(|_| {
            candle_core::Error::msg("the GLM-5-Next pipeline received incompatible step inputs")
        })?;
        let logits = self
            .runner
            .run_rows(&rows)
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
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::Text
    }
}

fn rank_device(engine_device: &Device) -> Result<(Device, Arc<Comm>)> {
    let world = distributed::tensor_parallel_size();
    let device = if world > 1 {
        Device::new_cuda(distributed::tensor_parallel_rank())?
    } else {
        engine_device.clone()
    };
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = &device {
        unsafe { dev.disable_event_tracking() };
    }
    let comm = if world > 1 {
        distributed::establish_tensor_parallel_comm(&device, 1, world, false)?
    } else {
        Comm::from_device(Id::new(), &device, 0, 1)?
    };
    Ok((device, Arc::new(comm)))
}

fn resolve_prefill_chunk() -> Result<usize> {
    match std::env::var(PREFILL_CHUNK_ENV) {
        Ok(val) => {
            let parsed = val.parse::<usize>()?;
            ensure!(parsed > 0, "{PREFILL_CHUNK_ENV} must be > 0");
            Ok(parsed)
        }
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_PREFILL_CHUNK),
        Err(err) => Err(err.into()),
    }
}

fn resolve_cache_mib(env_name: &str) -> Result<Option<usize>> {
    match std::env::var(env_name) {
        Ok(val) if val.eq_ignore_ascii_case("auto") => Ok(None),
        Ok(val) => Ok(Some(val.parse::<usize>()?)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

pub fn load_glm5_next_pipeline(
    args: Glm5NextLoadArgs<'_>,
    engine_device: &Device,
) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
    let (device, comm) = rank_device(engine_device)?;
    Ok(Arc::new(Mutex::new(assemble_glm5_next_pipeline(
        args, device, comm,
    )?)))
}

pub fn load_pipeline(
    args: Glm5NextLoadArgs<'_>,
    engine_device: &Device,
) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
    load_glm5_next_pipeline(args, engine_device)
}

/// GLM-5.3 loaded from an HF ModelOpt NVFP4 checkpoint directory for one tensor-parallel rank.
pub struct Glm5NextHfModel {
    pub model: Glm5NextModel,
    pub cache: Glm5NextCache,
    pub config: Glm5NextHfConfig,
}

/// The text model of the HF checkpoint in `dir` for `comm`'s rank on `device`, with a fresh cache; the MTP layer and
/// the vision tower are not loaded.
pub fn load_glm5_next_hf_model(
    dir: &Path,
    device: &Device,
    comm: &Arc<Comm>,
) -> Result<Glm5NextHfModel> {
    let checkpoint = Glm5NextHfCheckpoint::open(dir)?;
    let config = checkpoint.config()?;
    let Some(quant @ QuantizedConfig::ModelOpt { .. }) = &config.quantization else {
        bail!(
            "GLM-5.3 checkpoint {} needs ModelOpt NVFP4 routed experts",
            dir.display()
        );
    };
    let act_dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    };
    info!(
        "GLM-5.3 HF rank {} of {}: {} layers ({} KDA + {} MLA) from {}",
        comm.rank(),
        comm.world_size(),
        config.model.num_hidden_layers,
        config.model.num_kda_layers(),
        config.model.num_mla_layers(),
        dir.display(),
    );
    let vb = checkpoint.var_builder(&config.model, act_dtype, device)?;
    let model = Glm5NextModel::new_with_experts(
        &config.model,
        vb,
        comm,
        act_dtype,
        &Glm5NextRoutedExperts::ModelOptNvfp4(quant.clone()),
    )?;
    device.synchronize()?;
    let cache = model.new_cache()?;
    Ok(Glm5NextHfModel {
        model,
        cache,
        config,
    })
}

pub fn assemble_glm5_next_pipeline(
    args: Glm5NextLoadArgs<'_>,
    device: Device,
    comm: Arc<Comm>,
) -> Result<Glm5NextPipeline> {
    let Glm5NextLoadArgs {
        archive,
        model_files: _model_files,
        config,
        bindings,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        max_model_len,
    } = args;

    let max_seq_len = max_model_len
        .unwrap_or(DEFAULT_MAX_SEQ_LEN)
        .min(config.max_position_embeddings);
    let act_dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    };
    let prefill_chunk = resolve_prefill_chunk()?;

    info!(
        "GLM-5-Next rank {} of {}: {} layers ({} KDA + {} MLA), max_seq_len={}, prefill_chunk={}",
        comm.rank(),
        comm.world_size(),
        config.num_hidden_layers,
        config.num_kda_layers(),
        config.num_mla_layers(),
        max_seq_len,
        prefill_chunk,
    );

    #[allow(unused_mut)]
    let mut source = GgufWeightSource::new(archive, &bindings, act_dtype)?;
    #[cfg(feature = "v100")]
    if device.is_cuda() {
        source = source.with_v100_q8_backend(mistralrs_quant::GgufQ8Backend::Auto)?;
        source = source.with_v100_iq_policy(
            mistralrs_quant::GgufIqPolicy::new(mistralrs_quant::GgufIqProfile::TensorCoreGemvAll)
                .with_prefill(mistralrs_quant::GgufPrefillGemm::Tile),
        );
    }
    let source = Arc::new(source);

    let model = Glm5NextModel::new(
        &config,
        source.sharded_var_builder(device.clone()),
        &comm,
        act_dtype,
    )?;
    device.synchronize()?;

    let eos = calculate_eos_tokens(&chat_template, generation_config.as_ref(), &tokenizer);
    let generation_defaults = generation_config
        .as_ref()
        .and_then(GenerationConfig::generation_defaults);
    let llg_factory = build_llg_factory(tokenizer.clone())?;
    let metadata = Arc::new(GeneralMetadata {
        max_seq_len,
        llg_factory: Some(llg_factory),
        no_kv_cache: false,
        no_prefix_cache: true,
        num_hidden_layers: config.num_hidden_layers,
        eos_tok: eos,
        kind,
        is_xlora: false,
        activation_dtype: act_dtype,
        sliding_window: None,
        cache_config: None,
        cache_engine: None,
        model_metadata: Some(Arc::new(ModelConfigMetadata {
            max_seq_len,
            num_layers: config.num_hidden_layers,
            hidden_size: config.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: config.num_attention_heads,
            sliding_window: None,
            k_head_dim: config.qk_head_dim(),
            v_head_dim: config.v_head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        })),
        modalities: Modalities {
            input: vec![SupportedModality::Text],
            output: vec![SupportedModality::Text],
        },
        loaded_for_uqff_write: false,
    });

    let tp_size = comm.world_size();
    let gather =
        (tp_size > 1).then(|| Arc::new(AllGather::new(&comm, 0)) as Arc<dyn MlaShardGather>);
    let gpu_pool_mib = resolve_cache_mib(GPU_CACHE_MIB_ENV)?;
    let host_ram_mib = resolve_cache_mib(RAM_CACHE_MIB_ENV)?.unwrap_or(DEFAULT_HOST_RAM_MIB);
    let runner = Glm5NextRunner::with_prefix_cache(
        model,
        prefill_chunk,
        max_seq_len,
        Glm5PrefixCacheConfig {
            gpu_pool_mib,
            host_ram_mib,
            rank: comm.rank(),
            tp_size,
            gather,
            ..Glm5PrefixCacheConfig::default()
        },
    );

    Ok(Glm5NextPipeline {
        runner,
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(chat_template),
        model_id,
        metadata,
        generation_defaults,
        processor: Arc::new(Glm5NextStepProcessor::new(max_seq_len)),
        dummy_cache: EitherCache::Full(Cache::new(0, false)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::Glm5NextLayerType;

    #[test]
    fn state_book_reuses_and_resets_released_sequences() -> Result<()> {
        let cfg = Glm5NextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: 4,
            num_hidden_layers: 2,
            nextn_predict_layers: 0,
            num_attention_heads: 4,
            n_shared_experts: 1,
            n_routed_experts: 8,
            routed_scaling_factor: 2.5,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            q_lora_rank: 4,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 0,
            v_head_dim: 4,
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 4,
            kpool_size: 2,
            linear_num_heads: 4,
            linear_head_dim: 2,
            linear_conv_kernel_dim: 4,
            kda_gate_lower_bound: -5.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 20,
            mhc_norm_eps: 1e-6,
            swiglu_limit: 10.0,
            shared_swiglu_limit: 10.0,
            max_position_embeddings: 64,
            tie_word_embeddings: false,
            layer_types: vec![
                Glm5NextLayerType::LinearAttention,
                Glm5NextLayerType::MlaAttention,
            ],
        };

        let mut book = Glm5NextStateBook::default();
        let mut cache = book.begin(7, || Glm5NextCache::new(&cfg))?;
        cache.seqlen = 12;
        book.put_back(7, cache);

        let checked = book.checkout(7)?;
        assert_eq!(checked.seqlen, 12);
        book.put_back(7, checked);

        book.release(&[7]);
        let reused = book.begin(8, || Glm5NextCache::new(&cfg))?;
        assert_eq!(reused.seqlen, 0);
        Ok(())
    }
}
