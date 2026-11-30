//! What the engine's scheduler hands the pipeline each step, as plain rows: one sequence, the tokens to feed and where.

use std::{
    any::Any,
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use anyhow::{ensure, Result};
use candle_core::Device;
use rand::{
    distr::{Distribution, Uniform},
    SeedableRng,
};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use super::{
    plan::token_hash,
    reserve::{generation_cap, LengthCaps, ReservePolicy},
    states::ImageSpan,
};
use crate::{
    device_map::DeviceMapper,
    models::glm5_next::{
        config::Glm5NextVisionTokens,
        vision::{expand_image_placeholders, Glm5NextImageProcessorConfig},
    },
    paged_attention::block_hash::MultimodalKind,
    pipeline::{
        text_models_inputs_processor::PagedAttentionMeta, InputProcessorOutput, InputsProcessor,
        InputsProcessorType, InputsProcessorValidationError, MessagesAction,
        MultimodalPromptPrefixer, Processor,
    },
    sequence::{build_mm_features_from_ranges, Sequence, StopReason},
};

/// GLM-5.3 chat template already emits `<|begin_of_image|><|image|><|end_of_image|>` in content order.
#[derive(Debug)]
pub struct Glm5NextPrefixer;

impl MultimodalPromptPrefixer for Glm5NextPrefixer {
    fn prefix_image(&self, _image_indexes: Vec<usize>, prompt: &str) -> String {
        prompt.to_string()
    }

    fn preserves_content_order(&self) -> bool {
        true
    }
}

#[derive(Clone, Debug, Default)]
pub struct OwnedPromptVisuals {
    pub images: Vec<image::DynamicImage>,
    pub spans: Vec<ImageSpan>,
}

pub fn sequence_image_spans(seq: &Sequence) -> Vec<ImageSpan> {
    seq.mm_features()
        .iter()
        .filter(|feat| feat.kind == MultimodalKind::Image)
        .map(|feat| ImageSpan {
            range: feat.offset..feat.end(),
            hash: feat.hashes.first().copied().unwrap_or(0),
        })
        .collect()
}

/// Target of the debug lines that name prompts and sampled tokens; `RUST_LOG=glm5_ids=debug` turns them on.
pub(super) const IDS_TARGET: &str = "glm5_ids";

const DEFAULT_SAMPLE_SEED: u64 = 0;
pub(super) const SPEC_ACCEPT_STREAM: u64 = 0xa076_1d64_78bd_642f;
pub(super) const SPEC_BONUS_STREAM: u64 = 0xe703_7ed1_a0b4_28db;
pub(super) const SPEC_DRAFT_STREAM: u64 = 0x8ebc_6af0_9c88_c6e3;

/// Per-row sampling parameters carried into PP2 two-microbatch execution.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowSampleKind {
    #[default]
    Greedy,
    TopK {
        inv_temp_bits: u32,
        top_k: u32,
        top_p_bits: u32,
        min_p_bits: u32,
    },
    Categorical {
        inv_temp_bits: u32,
    },
}

/// Deterministic sampling specification and lockstep uniform draws for one step row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowSampleSpec {
    pub kind: RowSampleKind,
    pub uniform_bits: u32,
    pub flush_uniform_bits: u32,
}

impl RowSampleSpec {
    pub const fn greedy() -> Self {
        Self {
            kind: RowSampleKind::Greedy,
            uniform_bits: 0,
            flush_uniform_bits: 0,
        }
    }

    pub const fn is_greedy(self) -> bool {
        matches!(self.kind, RowSampleKind::Greedy)
    }

    pub const fn is_categorical(self) -> bool {
        matches!(self.kind, RowSampleKind::Categorical { .. })
    }

    pub fn uniform(self) -> f32 {
        f32::from_bits(self.uniform_bits)
    }

    pub fn with_flush_uniform(self) -> Self {
        Self {
            uniform_bits: self.flush_uniform_bits,
            ..self
        }
    }

    pub fn to_draft_spec(self) -> Option<crate::models::glm5_next::drafter::SampleDraftSpec> {
        match self.kind {
            RowSampleKind::Greedy => None,
            RowSampleKind::Categorical { inv_temp_bits } => {
                Some(crate::models::glm5_next::drafter::SampleDraftSpec {
                    inverse_temperature: f32::from_bits(inv_temp_bits),
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                })
            }
            RowSampleKind::TopK {
                inv_temp_bits,
                top_k,
                top_p_bits,
                min_p_bits,
            } => Some(crate::models::glm5_next::drafter::SampleDraftSpec {
                inverse_temperature: f32::from_bits(inv_temp_bits),
                top_k: top_k as usize,
                top_p: f32::from_bits(top_p_bits),
                min_p: f32::from_bits(min_p_bits),
            }),
        }
    }
}

pub(super) fn derive_spec_uniform(
    seq_id: usize,
    pos: usize,
    stream: u64,
    idx: usize,
    base_bits: u32,
) -> f32 {
    let mut x = (seq_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ stream
        ^ (idx as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ u64::from(base_bits);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 40) as f32) * (1.0f32 / ((1u64 << 24) as f32))
}

pub(super) fn derive_flush_uniform_bits(seq_id: usize, next_pos: usize, uniform_bits: u32) -> u32 {
    let mut x = (seq_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (next_pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ u64::from(uniform_bits);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let frac = ((x >> 40) as f32) * (1.0f32 / ((1u64 << 24) as f32));
    frac.to_bits()
}

/// One sequence of a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRow {
    pub seq_id: usize,
    pub prompt: bool,
    /// Absolute position of `tokens[0]`.
    pub start: usize,
    pub tokens: Vec<u32>,
    /// Positions of the state: what a prompt reserves, and for a decode step the most its sequence can ever fill, which
    /// a state that runs out may grow to.
    pub capacity: usize,
    pub max_new_remaining: usize,
    pub stop_tokens: Vec<u32>,
    pub can_lookahead: bool,
    /// This row may take a DFlash2 run.
    pub speculate: bool,
    pub microbatch_sample: Option<RowSampleSpec>,
}

#[derive(Debug)]
pub struct StepInputs {
    pub rows: Vec<StepRow>,
    /// Every sequence of the step takes the argmax of the logits and nothing else.
    pub greedy: bool,
    pub visuals: HashMap<usize, OwnedPromptVisuals>,
    pub tools: HashMap<usize, Vec<crate::Tool>>,
}

pub(super) fn sequence_stop_limits(
    seq: &Sequence,
    default_eos: &[u32],
    disable_eos_stop: bool,
    max_seq_len: usize,
) -> (usize, Vec<u32>, bool) {
    let eos = seq.effective_eos_tokens(default_eos, disable_eos_stop);
    let mut stop_tokens = Vec::new();
    for &tok in eos.into_iter().flatten().chain(seq.stop_tokens()) {
        if !stop_tokens.contains(&tok)
            && matches!(
                seq.is_done(tok, eos, usize::MAX),
                Some(StopReason::Eos | StopReason::StopTok(_))
            )
        {
            stop_tokens.push(tok);
        }
    }
    let gen_limit = seq
        .max_generation_len(max_seq_len)
        .saturating_sub(seq.generated_len());
    let model_limit = (max_seq_len + 1).saturating_sub(seq.get_toks().len());
    let max_new_remaining = gen_limit.min(model_limit).max(1);
    let can_lookahead = seq.stop_strings().is_empty()
        && seq
            .tool_call_state
            .as_ref()
            .is_none_or(|state| !state.blocks_argmax());
    (max_new_remaining, stop_tokens, can_lookahead)
}

pub struct Glm5NextStepProcessor {
    inputs: Arc<Glm5NextStepInputs>,
}

impl Glm5NextStepProcessor {
    /// `policy` and `caps` are the runner's: the rows reserve as it does and its length caps reach the sequences here.
    pub fn new(
        max_seq_len: usize,
        policy: ReservePolicy,
        caps: Arc<LengthCaps>,
        eos_tok: Vec<u32>,
    ) -> Self {
        Self {
            inputs: Arc::new(Glm5NextStepInputs {
                max_seq_len,
                policy,
                caps,
                eos_tok,
                disable_eos_stop: AtomicBool::new(false),
                vision: None,
                embed_stage: false,
                sample_rng: Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(DEFAULT_SAMPLE_SEED))),
            }),
        }
    }

    pub fn with_vision(
        self,
        proc_cfg: Glm5NextImageProcessorConfig,
        tokens: Glm5NextVisionTokens,
        embed_stage: bool,
    ) -> Self {
        let prev = &*self.inputs;
        Self {
            inputs: Arc::new(Glm5NextStepInputs {
                max_seq_len: prev.max_seq_len,
                policy: prev.policy,
                caps: prev.caps.clone(),
                eos_tok: prev.eos_tok.clone(),
                disable_eos_stop: AtomicBool::new(prev.disable_eos_stop.load(Ordering::Relaxed)),
                vision: Some((proc_cfg, tokens)),
                embed_stage,
                sample_rng: prev.sample_rng.clone(),
            }),
        }
    }

    pub fn expand_sequence(&self, seq: &mut Sequence) -> Result<()> {
        self.inputs.expand_sequence(seq, None)
    }

    pub fn set_disable_eos_stop(&self, disable: bool) {
        self.inputs
            .disable_eos_stop
            .store(disable, Ordering::Relaxed);
    }

    pub fn draw_sequence_sample_spec(&self, seq: &Sequence, start: usize) -> Option<RowSampleSpec> {
        let kind = sequence_microbatch_sample_kind(seq)?;
        Some(draw_row_sample_spec(
            kind,
            *seq.id(),
            start,
            seq,
            &self.inputs.sample_rng,
        ))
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

struct Glm5NextStepInputs {
    max_seq_len: usize,
    policy: ReservePolicy,
    caps: Arc<LengthCaps>,
    eos_tok: Vec<u32>,
    disable_eos_stop: AtomicBool,
    vision: Option<(Glm5NextImageProcessorConfig, Glm5NextVisionTokens)>,
    embed_stage: bool,
    sample_rng: Arc<Mutex<Isaac64Rng>>,
}

impl Glm5NextStepInputs {
    fn limits(&self, seq: &Sequence) -> (usize, Vec<u32>, bool) {
        sequence_stop_limits(
            seq,
            &self.eos_tok,
            self.disable_eos_stop.load(Ordering::Relaxed),
            self.max_seq_len,
        )
    }

    fn expand_sequence(
        &self,
        seq: &mut Sequence,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> Result<()> {
        if seq.has_audios() || seq.has_videos() {
            return Err(InputsProcessorValidationError(
                "GLM-5.3 supports text and image inputs only (no audio or video)".to_string(),
            )
            .into());
        }
        if !seq.has_images() {
            if let Some((proc_cfg, special)) = &self.vision {
                if !seq.multimodal.has_changed_prompt {
                    expand_image_placeholders(seq.get_toks(), &[], proc_cfg, *special)
                        .map_err(|err| InputsProcessorValidationError(err.to_string()))?;
                }
            }
            return Ok(());
        }
        let Some((proc_cfg, special)) = &self.vision else {
            return Err(InputsProcessorValidationError(
                "GLM-5.3 checkpoint has no vision weights and is served as a text model"
                    .to_string(),
            )
            .into());
        };
        if seq.multimodal.has_changed_prompt {
            return Ok(());
        }
        let images = seq.images().unwrap_or_default();
        let dims = images
            .iter()
            .map(|img| (img.width() as usize, img.height() as usize))
            .collect::<Vec<_>>();
        let (expanded, ranges) =
            expand_image_placeholders(seq.get_toks(), &dims, proc_cfg, *special)
                .map_err(|err| InputsProcessorValidationError(err.to_string()))?;
        if seq.mm_features().is_empty() {
            let hashes = seq
                .image_hashes()
                .map(<[u64]>::to_vec)
                .unwrap_or_else(|| vec![0; ranges.len()]);
            seq.set_mm_features(build_mm_features_from_ranges(
                &ranges,
                &hashes,
                MultimodalKind::Image,
            ));
        }
        seq.set_toks_and_reallocate(expanded, paged_attn_metadata);
        seq.multimodal.has_changed_prompt = true;
        Ok(())
    }

    fn prompt_row(&self, seq: &Sequence) -> Result<StepRow> {
        ensure!(
            seq.prefix_cache_len() == 0,
            "GLM-5.3 does not take a cached prefix"
        );
        if seq.has_images() && self.vision.is_none() {
            return Err(InputsProcessorValidationError(
                "GLM-5.3 checkpoint has no vision weights and is served as a text model"
                    .to_string(),
            )
            .into());
        }
        let tokens = seq.get_toks().to_vec();
        if tokens.is_empty() {
            return Err(InputsProcessorValidationError(format!(
                "sequence {} has an empty prompt",
                seq.id()
            ))
            .into());
        }
        if tokens.len() > self.max_seq_len {
            return Err(InputsProcessorValidationError(format!(
                "the prompt is {} tokens, the model length is {}",
                tokens.len(),
                self.max_seq_len
            ))
            .into());
        }
        tracing::debug!(
            target: IDS_TARGET,
            seq = *seq.id(),
            prompt_tokens = tokens.len(),
            prompt_hash = %format_args!("{:016x}", token_hash(&tokens)),
        );
        let (max_new_remaining, stop_tokens, can_lookahead) = self.limits(seq);
        Ok(StepRow {
            seq_id: *seq.id(),
            prompt: true,
            start: 0,
            capacity: self.policy.initial(
                tokens.len(),
                seq.max_generation_len(self.max_seq_len),
                self.max_seq_len,
            ),
            tokens,
            max_new_remaining,
            stop_tokens,
            can_lookahead,
            speculate: false,
            microbatch_sample: None,
        })
    }

    fn decode_row(&self, seq: &Sequence) -> Result<StepRow> {
        let tokens = seq.get_toks();
        let Some(&last) = tokens.last() else {
            anyhow::bail!("sequence {} has no tokens to continue from", seq.id());
        };
        let (max_new_remaining, stop_tokens, can_lookahead) = self.limits(seq);
        Ok(StepRow {
            seq_id: *seq.id(),
            prompt: false,
            start: tokens.len() - 1,
            tokens: vec![last],
            capacity: self.policy.ceiling(
                seq.prompt_tokens(),
                seq.max_generation_len(self.max_seq_len),
                self.max_seq_len,
            ),
            max_new_remaining,
            stop_tokens,
            can_lookahead,
            speculate: false,
            microbatch_sample: None,
        })
    }

    fn finish_row(&self, seq: &Sequence, mut row: StepRow) -> StepRow {
        row.speculate = greedy_sequence(seq) || sequence_microbatch_sample_kind(seq).is_some();
        row
    }

    // A sequence whose state cannot grow ends by length when its last position is fed, as if the request had asked
    // for that many tokens; every process caps its copy of the sequence in the same step.
    fn cap_generation(&self, seq: &mut Sequence) {
        if let Some(capacity) = self.caps.capacity(*seq.id()) {
            seq.set_max_len(generation_cap(capacity, seq.prompt_tokens()));
        }
    }
}

/// Argmax is still the next token: no grammar, and a tool parser only reads the token after it is chosen.
#[cfg(any(feature = "cuda", test))]
pub(super) fn sequence_takes_argmax(seq: &Sequence) -> bool {
    matches!(seq.recognizer, crate::sequence::SequenceRecognizer::None)
        && !seq
            .tool_call_state
            .as_ref()
            .is_some_and(|state| state.blocks_argmax())
        && seq.active_staged_speculative_len() == 0
        && seq.sampler().is_argmax()
}

/// Whether the sequence's next token is the argmax of the logits and nothing else needs them.
#[cfg(feature = "cuda")]
pub(super) fn greedy_sequence(seq: &Sequence) -> bool {
    let sampler = seq.sampler();
    sequence_takes_argmax(seq)
        && !seq.sampling_logprob_required()
        && sampler
            .cuda_batch_sampling_plan(seq.return_logprobs())
            .is_some()
}

#[cfg(not(feature = "cuda"))]
pub(super) fn greedy_sequence(_seq: &Sequence) -> bool {
    false
}

#[cfg(feature = "cuda")]
fn sequence_microbatch_sample_kind(seq: &Sequence) -> Option<RowSampleKind> {
    if !matches!(seq.recognizer, crate::sequence::SequenceRecognizer::None)
        || seq
            .tool_call_state
            .as_ref()
            .is_some_and(|state| state.blocks_argmax())
        || seq.active_staged_speculative_len() != 0
        || seq.sampling_logprob_required()
    {
        return None;
    }
    let plan = seq
        .sampler()
        .cuda_batch_sampling_plan(seq.return_logprobs())?;
    Some(match plan.kind {
        crate::sampler::CudaBatchSamplingKind::Greedy => RowSampleKind::Greedy,
        crate::sampler::CudaBatchSamplingKind::TopK { k } => RowSampleKind::TopK {
            inv_temp_bits: plan.inverse_temperature.to_bits(),
            top_k: k as u32,
            top_p_bits: plan.top_p.to_bits(),
            min_p_bits: plan.min_p.to_bits(),
        },
        crate::sampler::CudaBatchSamplingKind::Categorical => RowSampleKind::Categorical {
            inv_temp_bits: plan.inverse_temperature.to_bits(),
        },
    })
}

#[cfg(not(feature = "cuda"))]
fn sequence_microbatch_sample_kind(_seq: &Sequence) -> Option<RowSampleKind> {
    None
}

fn microbatch_sample_kinds(seqs: &[&mut Sequence]) -> Option<Vec<RowSampleKind>> {
    let mut kinds = Vec::with_capacity(seqs.len());
    let mut categorical = None;
    for seq in seqs {
        let kind = sequence_microbatch_sample_kind(seq)?;
        let is_cat = matches!(kind, RowSampleKind::Categorical { .. });
        if categorical.is_some_and(|prev| prev != is_cat) {
            return None;
        }
        categorical = Some(is_cat);
        kinds.push(kind);
    }
    Some(kinds)
}

fn draw_row_sample_spec(
    kind: RowSampleKind,
    seq_id: usize,
    start: usize,
    seq: &Sequence,
    fallback_rng: &Arc<Mutex<Isaac64Rng>>,
) -> RowSampleSpec {
    if matches!(kind, RowSampleKind::Greedy) {
        return RowSampleSpec::greedy();
    }
    let rng = seq.sampling_rng(fallback_rng);
    let uniform: f32 = {
        let mut guard = rng.lock().unwrap_or_else(|e| e.into_inner());
        Uniform::new(0.0f32, 1.0f32)
            .expect("valid unit uniform distribution")
            .sample(&mut *guard)
    };
    let uniform_bits = uniform.to_bits();
    let flush_uniform_bits =
        derive_flush_uniform_bits(seq_id, start.saturating_add(1), uniform_bits);
    RowSampleSpec {
        kind,
        uniform_bits,
        flush_uniform_bits,
    }
}

impl InputsProcessor for Glm5NextStepInputs {
    fn get_type(&self) -> InputsProcessorType {
        if self.vision.is_some() {
            InputsProcessorType::Vision
        } else {
            InputsProcessorType::Text
        }
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        _device: &Device,
        _other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> Result<()> {
        for seq in input_seqs.iter_mut() {
            self.expand_sequence(seq, paged_attn_metadata.as_deref_mut())?;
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
        ensure!(!is_xlora, "GLM-5.3 has no X-LoRA");
        ensure!(!return_raw_logits, "GLM-5.3 does not return raw logits");
        ensure!(
            paged_attn_metadata.is_none(),
            "GLM-5.3 keeps its own cache and takes no PagedAttention metadata"
        );
        let greedy = input_seqs.iter().all(|seq| greedy_sequence(seq));
        let sample_kinds =
            if !is_prompt && !greedy && input_seqs.len() >= super::runner::MICROBATCH_MIN_ROWS {
                microbatch_sample_kinds(input_seqs)
            } else {
                None
            };
        let mut visuals = HashMap::new();
        let mut tools = HashMap::new();
        let mut rows = input_seqs
            .iter_mut()
            .map(|seq| {
                if is_prompt {
                    self.expand_sequence(seq, None)?;
                    if let Some(seq_tools) = seq
                        .tool_call_state
                        .as_ref()
                        .and_then(|s| s.declared_tools())
                    {
                        tools.insert(*seq.id(), seq_tools.to_vec());
                    }
                    let spans = sequence_image_spans(seq);
                    if !spans.is_empty() {
                        let images = if self.embed_stage {
                            seq.take_images().unwrap_or_default()
                        } else {
                            let _ = seq.take_images();
                            Vec::new()
                        };
                        visuals.insert(*seq.id(), OwnedPromptVisuals { images, spans });
                    }
                    self.prompt_row(seq)
                } else {
                    self.cap_generation(seq);
                    self.decode_row(seq)
                }
                .map(|row| self.finish_row(seq, row))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(kinds) = sample_kinds {
            for ((seq, row), kind) in input_seqs.iter().zip(rows.iter_mut()).zip(kinds) {
                row.microbatch_sample = Some(draw_row_sample_spec(
                    kind,
                    row.seq_id,
                    row.start,
                    seq,
                    &self.sample_rng,
                ));
            }
        } else if !greedy && input_seqs.len() == 1 {
            if let Some(kind) = sequence_microbatch_sample_kind(input_seqs[0]) {
                let row = &mut rows[0];
                row.microbatch_sample = Some(draw_row_sample_spec(
                    kind,
                    row.seq_id,
                    row.start,
                    input_seqs[0],
                    &self.sample_rng,
                ));
            }
        }
        Ok(InputProcessorOutput {
            seq_indices: (0..rows.len()).collect(),
            inputs: Box::new(StepInputs {
                rows,
                greedy,
                visuals,
                tools,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        pipeline::glm5_next_hf::serve_tuning::Glm5NextServeTuning,
        sequence::{host_session_test_sequence, StopReason},
        tools::{ToolCallState, ToolChoice},
        Function, Tool, ToolType,
    };

    fn tool_state(choice: ToolChoice) -> ToolCallState {
        let tool = Tool {
            tp: ToolType::Function,
            function: Function {
                description: Some("Read a file".to_string()),
                name: "read_file".to_string(),
                parameters: None,
                strict: None,
            },
        };
        ToolCallState::new(choice, Some(&[tool]), None).unwrap()
    }

    const MODEL_LEN: usize = 262_400;
    const MODEL_CEILING: usize = 263_168;
    const TOKEN: u32 = 9;

    fn inputs(serve: &Glm5NextServeTuning) -> Glm5NextStepInputs {
        Glm5NextStepInputs {
            max_seq_len: MODEL_LEN,
            policy: ReservePolicy::new(serve),
            caps: Arc::new(LengthCaps::default()),
            eos_tok: Vec::new(),
            disable_eos_stop: AtomicBool::new(false),
            vision: None,
            embed_stage: false,
            sample_rng: Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(DEFAULT_SAMPLE_SEED))),
        }
    }

    fn row(inputs: &Glm5NextStepInputs, seq: &mut Sequence, is_prompt: bool) -> StepRow {
        let out = inputs
            .process_inputs(
                None,
                &mut [seq],
                is_prompt,
                false,
                &Device::Cpu,
                false,
                None,
                false,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let step = out.inputs.downcast::<StepInputs>().unwrap();
        step.rows.into_iter().next().unwrap()
    }

    #[test]
    fn a_prompt_without_max_tokens_reserves_the_reserve_and_its_decode_steps_carry_the_ceiling() {
        let inputs = inputs(&Glm5NextServeTuning::default());
        let mut seq = host_session_test_sequence();
        let prompt = row(&inputs, &mut seq, true);
        assert_eq!(
            (prompt.prompt, prompt.start, prompt.capacity),
            (true, 0, 8192)
        );
        let decode = row(&inputs, &mut seq, false);
        assert_eq!(
            (decode.prompt, decode.start, decode.capacity),
            (false, 7, MODEL_CEILING)
        );
        assert_eq!(seq.max_generation_len(MODEL_LEN), MODEL_LEN);
    }

    #[test]
    fn the_baseline_and_a_max_tokens_reserve_everything_at_the_prompt() {
        let baseline = inputs(&Glm5NextServeTuning::BASELINE);
        let mut seq = host_session_test_sequence();
        assert_eq!(row(&baseline, &mut seq, true).capacity, MODEL_CEILING);
        assert_eq!(row(&baseline, &mut seq, false).capacity, MODEL_CEILING);
        let default = inputs(&Glm5NextServeTuning::default());
        seq.set_max_len(100);
        assert_eq!(row(&default, &mut seq, true).capacity, 4096);
        assert_eq!(row(&default, &mut seq, false).capacity, 4096);
        assert_eq!(row(&baseline, &mut seq, true).capacity, 1024);
    }

    #[test]
    fn a_capped_sequence_ends_by_length_when_its_last_position_is_fed() {
        let inputs = inputs(&Glm5NextServeTuning::default());
        let mut seq = host_session_test_sequence();
        let prompt_len = seq.prompt_tokens();
        inputs.caps.cap(*seq.id() + 1, 16);
        row(&inputs, &mut seq, false);
        assert_eq!(seq.max_generation_len(MODEL_LEN), MODEL_LEN);
        inputs.caps.cap(*seq.id(), prompt_len + 4);
        row(&inputs, &mut seq, true);
        assert_eq!(seq.max_generation_len(MODEL_LEN), MODEL_LEN);
        row(&inputs, &mut seq, false);
        assert_eq!(seq.max_generation_len(MODEL_LEN), 5);
        assert_eq!(seq.is_done(TOKEN, None, MODEL_LEN), None);
        inputs.caps.cap(*seq.id(), prompt_len);
        row(&inputs, &mut seq, false);
        assert_eq!(seq.max_generation_len(MODEL_LEN), 1);
        assert_eq!(
            seq.is_done(TOKEN, None, MODEL_LEN),
            Some(StopReason::Length(1))
        );
    }

    #[test]
    fn an_auto_tool_request_keeps_the_argmax_path() {
        let mut seq = host_session_test_sequence();
        seq.tool_call_state = Some(tool_state(ToolChoice::Auto));
        assert!(sequence_takes_argmax(&seq));
        let built = inputs(&Glm5NextServeTuning::default());
        let decode = row(&built, &mut seq, false);
        assert!(decode.stop_tokens.is_empty());
        assert!(decode.can_lookahead);
        assert_eq!(decode.speculate, greedy_sequence(&seq));
    }

    #[test]
    fn a_required_tool_request_does_not_take_the_argmax() {
        let mut seq = host_session_test_sequence();
        seq.tool_call_state = Some(tool_state(ToolChoice::Required));
        assert!(!sequence_takes_argmax(&seq));
        let built = inputs(&Glm5NextServeTuning::default());
        assert!(!row(&built, &mut seq, false).can_lookahead);
    }

    #[test]
    fn derive_flush_uniform_is_deterministic_and_within_unit_interval() {
        for seq_id in [0usize, 1, 7, 42] {
            for next_pos in [1usize, 1024, 65_537] {
                for raw in [0.0f32, 0.125, 0.5, 0.999_999_94] {
                    let bits_a = derive_flush_uniform_bits(seq_id, next_pos, raw.to_bits());
                    let bits_b = derive_flush_uniform_bits(seq_id, next_pos, raw.to_bits());
                    assert_eq!(bits_a, bits_b);
                    let u = f32::from_bits(bits_a);
                    assert!((0.0..1.0).contains(&u), "out of [0, 1): {u}");
                }
            }
        }
    }
}
