//! Multi-token prediction head shipped inside Qwen4-Exp checkpoints (`mtp.*`).
//!
//! Mirrors vLLM's `Qwen4ExpMultiTokenPredictor`: `fc_embedding(norm(embed(next_token)))` is added to every
//! stream of `fc_hidden(norm(target_hidden))`, then one QSA + MoE block with hyper-connections runs and the
//! head's own final mixer collapses the streams for `lm_head`. The pre-mixer 4-stream residual feeds the next
//! chained draft.

use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor};
use mistralrs_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use super::{
    config::{QsaConfig, TextConfig},
    hyper::GatedResidual,
    qsa::{QsaAttention, QsaMode, QsaStep},
    text::SparseMoeBlock,
};
use crate::{
    device_map::DeviceMapper,
    layers::{GemmaRmsNorm, Qwen3VLRotaryEmbedding},
    paged_attention::AttentionImplementation,
    pipeline::text_models_inputs_processor::PagedAttentionInputMetadata,
    speculative::builtin_mtp::{MtpAttentionInputs, MtpDraftOutput},
    utils::unvarbuilder::UnVarBuilder,
};

pub const MTP_FC_WEIGHT: &str = "mtp.fc_embedding.weight";

pub(super) enum MtpRawTailMode<'a> {
    Prefill {
        is_final_prompt_chunk: bool,
        chunk_ranges: &'a [(usize, usize)],
    },
    Refresh {
        base_lens: &'a [usize],
    },
    Chain,
}

pub(super) struct MtpRawTailCall<'a> {
    pub(super) owners: &'a [(usize, u32)],
    pub(super) capacity: usize,
    pub(super) mode: MtpRawTailMode<'a>,
}

// Excludes the final-chunk placeholder token at end - 1 so Turn 1 refresh commits the real key.
fn prefill_effective_ranges(
    chunk_ranges: &[(usize, usize)],
    is_final_prompt_chunk: bool,
) -> Vec<(usize, usize)> {
    chunk_ranges
        .iter()
        .map(|&(start, end)| {
            let eff_end = if is_final_prompt_chunk {
                end.saturating_sub(1).max(start)
            } else {
                end
            };
            (start, eff_end)
        })
        .collect()
}

fn reconstruct_mtp_refresh_spans(
    row_ctx_lens: &[usize],
    base_lens: &[usize],
) -> Result<(Vec<(usize, usize)>, Vec<usize>, Vec<u32>)> {
    let mut spans = Vec::with_capacity(base_lens.len());
    let mut kv_lens = Vec::with_capacity(base_lens.len());
    let mut last_rows = Vec::with_capacity(base_lens.len());
    let mut cursor = 0usize;
    for &base_len in base_lens {
        if cursor >= row_ctx_lens.len() {
            candle_core::bail!(
                "MTP refresh row_ctx_lens exhausted before base_len={base_len} (len={})",
                row_ctx_lens.len()
            );
        }
        let mut end = cursor;
        loop {
            if end >= row_ctx_lens.len() {
                candle_core::bail!(
                    "MTP refresh run starting at row {cursor} never reached base_len={base_len}"
                );
            }
            if end > cursor && row_ctx_lens[end] != row_ctx_lens[end - 1].saturating_add(1) {
                candle_core::bail!(
                    "MTP refresh context lens must step by 1 within a sequence (row {end}: {} -> {})",
                    row_ctx_lens[end - 1],
                    row_ctx_lens[end]
                );
            }
            let cur = row_ctx_lens[end];
            end += 1;
            if cur == base_len {
                break;
            }
            if cur > base_len {
                candle_core::bail!(
                    "MTP refresh context len {cur} exceeded base_len={base_len} at row {}",
                    end - 1
                );
            }
        }
        spans.push((cursor, end - cursor));
        kv_lens.push(base_len);
        last_rows.push(u32::try_from(end - 1).map_err(candle_core::Error::wrap)?);
        cursor = end;
    }
    if cursor != row_ctx_lens.len() {
        candle_core::bail!(
            "MTP refresh row_ctx_lens has trailing rows: consumed {cursor} of {}",
            row_ctx_lens.len()
        );
    }
    Ok((spans, kv_lens, last_rows))
}

#[allow(clippy::type_complexity)]
fn reconstruct_mtp_prefill_row_spans(
    row_ctx_lens: &[usize],
    owners: &[(usize, u32)],
    chunk_ranges: &[(usize, usize)],
    is_final_prompt_chunk: bool,
) -> Result<(Vec<(usize, u32)>, Vec<(usize, usize)>, Vec<usize>, Vec<u32>)> {
    if owners.len() != chunk_ranges.len() {
        candle_core::bail!(
            "MTP prefill owners ({}) do not match chunk ranges ({})",
            owners.len(),
            chunk_ranges.len()
        );
    }
    let eff_ranges = prefill_effective_ranges(chunk_ranges, is_final_prompt_chunk);
    let mut active_owners = Vec::with_capacity(owners.len());
    let mut spans = Vec::with_capacity(owners.len());
    let mut kv_lens = Vec::with_capacity(owners.len());
    let mut last_rows = Vec::with_capacity(owners.len());
    let mut cursor = 0usize;
    for (&owner, (start, eff_end)) in owners.iter().zip(eff_ranges) {
        let count = eff_end.saturating_sub(start);
        if count == 0 {
            continue;
        }
        if cursor.saturating_add(count) > row_ctx_lens.len() {
            candle_core::bail!(
                "MTP prefill rows shorter than expected: need {}, got {}",
                cursor + count,
                row_ctx_lens.len()
            );
        }
        for r in 0..count {
            let expected = start + r + 1;
            let got = row_ctx_lens[cursor + r];
            if got != expected {
                candle_core::bail!(
                    "MTP prefill row {} context len mismatch: expected {expected}, got {got}",
                    cursor + r
                );
            }
        }
        active_owners.push(owner);
        spans.push((cursor, count));
        kv_lens.push(eff_end);
        last_rows.push(u32::try_from(cursor + count - 1).map_err(candle_core::Error::wrap)?);
        cursor += count;
    }
    if cursor != row_ctx_lens.len() {
        candle_core::bail!(
            "MTP prefill rows have trailing entries: consumed {cursor} of {}",
            row_ctx_lens.len()
        );
    }
    Ok((active_owners, spans, kv_lens, last_rows))
}

#[cfg(feature = "cuda")]
fn dedup_paged_metadata(
    metadata: &PagedAttentionInputMetadata,
    dev: &Device,
    last_rows: &[u32],
    kv_lens: &[usize],
) -> Result<PagedAttentionInputMetadata> {
    let mut dedup = metadata.clone();
    let loc = dev.location();
    let idx = Tensor::from_slice(last_rows, (last_rows.len(),), dev)?;
    if let Some(tables_map) = dedup.block_tables.as_mut() {
        if let Some(tables) = tables_map.get_mut(&loc) {
            *tables = tables.contiguous()?.index_select(&idx, 0)?.contiguous()?;
        }
    }
    if let Some(lens_map) = dedup.context_lens.as_mut() {
        if let Some(lens) = lens_map.get_mut(&loc) {
            *lens = lens.contiguous()?.index_select(&idx, 0)?.contiguous()?;
        }
    }
    dedup.full_paged_context_lens_cpu = Some(kv_lens.to_vec());
    Ok(dedup)
}

/// `cfg` without quantization when the checkpoint leaves the MTP experts unquantized, so they
/// load via the unquantized / W8 path instead of quantized per-expert tensors.
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
fn unquantized_experts_cfg(cfg: &TextConfig, experts: &ShardedVarBuilder) -> Option<TextConfig> {
    use mistralrs_quant::QuantizedConfig;
    let quant = cfg.quantization_config.as_ref()?;
    let unquantized = match quant {
        QuantizedConfig::ModelOpt { .. } | QuantizedConfig::CompressedTensors { .. } => {
            let probe = format!("{}.0.gate_proj", experts.prefix());
            matches!(quant.resolve_checkpoint(&probe), Ok(None))
        }
        QuantizedConfig::Fp8 { .. } => {
            let probe = format!("{}.0.gate_proj", experts.prefix());
            let has_scales = experts.contains_tensor("gate_up_proj.weight_scale_inv")
                || experts.contains_tensor("gate_up_proj_scale_inv")
                || experts
                    .pp("0")
                    .contains_tensor("gate_proj.weight_scale_inv")
                || experts.pp("0").contains_tensor("gate_proj.weight_scale");
            matches!(quant.resolve_checkpoint(&probe), Ok(None)) || !has_scales
        }
        _ => false,
    };
    unquantized.then(|| TextConfig {
        quantization_config: None,
        ..cfg.clone()
    })
}

struct MtpQsaMeta {
    cos_sin: (Tensor, Tensor),
    mode: QsaMode,
    #[cfg(feature = "cuda")]
    layout: Option<crate::cuda::qwen4_exp::TokenLayout>,
    dedup_meta: Option<PagedAttentionInputMetadata>,
    is_verify: bool,
}

struct MtpPreAttn {
    res: Tensor,
    xn: Tensor,
    qsa_meta: MtpQsaMeta,
}

pub(super) struct Qwen4ExpMtpHead {
    pre_fc_norm_embedding: GemmaRmsNorm,
    pre_fc_norm_hidden: GemmaRmsNorm,
    fc_embedding: Arc<dyn QuantMethod>,
    fc_hidden: Arc<dyn QuantMethod>,
    attn: QsaAttention,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    moe: SparseMoeBlock,
    mixer: GatedResidual,
    rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    qsa: QsaConfig,
    max_seq_len: usize,
    kv_layer_idx: usize,
    hc: usize,
    hidden: usize,
    device: Device,
    dtype: DType,
    raw_tail_enabled: bool,
}

impl Qwen4ExpMtpHead {
    /// `vb` is the checkpoint root; the head lives on the non-mapped device with `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        vb: &ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        mapper: &dyn DeviceMapper,
        loading_isq: bool,
        device: &Device,
        attention_mechanism: &AttentionImplementation,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        qsa_ordinal: usize,
    ) -> Result<Self> {
        if !crate::layers::contains_tensor_or_uqff(vb, MTP_FC_WEIGHT) {
            candle_core::bail!(
                "`--mtp` requested but the checkpoint has no built-in MTP head (`{MTP_FC_WEIGHT}`)."
            );
        }
        if cfg.mtp_num_hidden_layers != 1 {
            candle_core::bail!(
                "Qwen4-Exp MTP supports exactly one MTP layer, config has {}",
                cfg.mtp_num_hidden_layers
            );
        }
        if cfg.mtp_use_dedicated_embeddings {
            candle_core::bail!("Qwen4-Exp MTP with dedicated embeddings is not supported");
        }
        let device = device.clone();
        let vb_mtp = vb.pp("mtp");
        let vb_quant = mapper.set_nm_device(vb_mtp.clone(), loading_isq);
        let vb_plain = mapper.set_nm_device(vb_mtp, false);
        let kv_layer_idx = cfg.num_hidden_layers;
        let full_comm = mapper.get_comm_for(kv_layer_idx)?;
        // Mirror MTP4 as intra-island TP=4 under HTP8: inter_local=160 fixes Q8_0 alignment and gives 0 cross-island syncs.
        #[cfg(feature = "v100")]
        let comm = if super::config::hierarchical_tp8_enabled()
            && full_comm.world_size() == super::config::HTP8_WORLD
        {
            full_comm.split_island(&device)?.unwrap_or(full_comm)
        } else {
            full_comm
        };
        #[cfg(not(feature = "v100"))]
        let comm = full_comm;
        let hc_hidden = cfg.hc_hidden_size();

        let linear = |vb: ShardedVarBuilder| -> Result<Arc<dyn QuantMethod>> {
            let layer = ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb,
            )?;
            #[cfg(feature = "v100")]
            {
                mistralrs_quant::v100_quantize_linear_w8(layer)
            }
            #[cfg(not(feature = "v100"))]
            {
                Ok(layer)
            }
        };
        let vb_layer_quant = vb_quant.pp("layers").pp(0);
        let vb_layer = vb_plain.pp("layers").pp(0);
        #[cfg(feature = "v100")]
        let moe_cfg = unquantized_experts_cfg(cfg, &vb_layer_quant.pp("mlp").pp("experts"));
        #[cfg(feature = "v100")]
        let moe_cfg = moe_cfg.as_ref().unwrap_or(cfg);
        #[cfg(not(feature = "v100"))]
        let moe_cfg = cfg;
        let attn_hc = GatedResidual::load(cfg, vb_layer.pp("attn_hyper_connection"), true)?;
        let mlp_hc = GatedResidual::load(cfg, vb_layer.pp("mlp_hyper_connection"), true)?;
        #[cfg(feature = "v100")]
        let (attn_hc, mlp_hc) = if comm.world_size() > 1 {
            (
                attn_hc.with_v100_gather(&comm),
                mlp_hc.with_v100_gather(&comm),
            )
        } else {
            (attn_hc, mlp_hc)
        };
        #[cfg(feature = "v100")]
        let moe = SparseMoeBlock::new_mtp_w8(
            moe_cfg,
            vb_layer_quant.pp("mlp"),
            device.clone(),
            loading_isq,
            &comm,
        )?;
        #[cfg(not(feature = "v100"))]
        let moe = SparseMoeBlock::new(
            moe_cfg,
            vb_layer_quant.pp("mlp"),
            device.clone(),
            loading_isq,
            &comm,
        )?;
        Ok(Self {
            pre_fc_norm_embedding: GemmaRmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("pre_fc_norm_embedding"),
            )?,
            pre_fc_norm_hidden: GemmaRmsNorm::new(
                hc_hidden,
                cfg.rms_norm_eps,
                vb_plain.pp("pre_fc_norm_hidden"),
            )?,
            fc_embedding: linear(vb_quant.pp("fc_embedding"))?,
            fc_hidden: linear(vb_quant.pp("fc_hidden"))?,
            attn: QsaAttention::load(
                vb_layer_quant.pp("self_attn"),
                vb_layer.pp("self_attn"),
                cfg,
                qsa,
                rotary_emb.clone(),
                matches!(attention_mechanism, AttentionImplementation::PagedAttention),
                &comm,
                cfg.num_hidden_layers,
                qsa_ordinal,
            )?,
            attn_hc,
            mlp_hc,
            moe,
            mixer: GatedResidual::load(cfg, vb_plain.pp("hyper_connection_mixer"), false)?,
            rotary_emb,
            qsa,
            max_seq_len: cfg.max_position_embeddings,
            kv_layer_idx,
            hc: cfg.hc_count,
            hidden: cfg.hidden_size,
            device,
            dtype: vb.dtype(),
            raw_tail_enabled: false,
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn set_cold_tier(&self, tier: Arc<crate::v100::qsa_cold_tier::ColdQsaTier>) {
        self.attn.set_cold_tier(tier);
    }

    #[cfg(feature = "cuda")]
    pub(super) fn supports_raw_tail(&self) -> bool {
        self.attn.supports_raw_tail()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn configure_raw_tail(&mut self, capacity: usize) -> Result<()> {
        self.attn.configure_raw_tail(capacity, self.dtype)?;
        self.raw_tail_enabled = true;
        Ok(())
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(super) fn hc(&self) -> usize {
        self.hc
    }

    pub(super) fn hidden(&self) -> usize {
        self.hidden
    }

    /// Absolute paged-KV layer index the head writes to and reads from.
    pub(super) fn kv_layer_idx(&self) -> usize {
        self.kv_layer_idx
    }

    pub(super) fn paged_aux_layer(&self) -> super::qsa::QsaPagedAuxLayer {
        self.attn.paged_aux_layer(self.dtype)
    }

    pub(super) fn supports_int8_paged_kv(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.attn.supports_raw_tail()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_qsa_step_meta(
        &self,
        positions: &Tensor,
        attention: &MtpAttentionInputs<'_>,
        dtype: DType,
        dev: &Device,
        n_tokens: usize,
        rows: usize,
        raw_tail: Option<&MtpRawTailCall<'_>>,
    ) -> Result<MtpQsaMeta> {
        let metadata = attention.metadata;
        let chunk_ranges = attention.chunk_ranges;
        let cos_sin = self.rotary_emb.compute_cos_sin(positions, dtype)?;
        let raw_tail = self.raw_tail_enabled.then_some(raw_tail).flatten();
        let (mode, spans, kv_lens) = match chunk_ranges {
            Some(ranges) => {
                let is_final = matches!(
                    raw_tail.map(|rt| &rt.mode),
                    Some(MtpRawTailMode::Prefill {
                        is_final_prompt_chunk: true,
                        ..
                    })
                );
                let eff_ranges = prefill_effective_ranges(ranges, is_final);
                let spans = eff_ranges
                    .iter()
                    .enumerate()
                    .map(|(b, &(start, end))| (b * rows, end - start))
                    .collect::<Vec<_>>();
                let kv_lens = eff_ranges.iter().map(|&(_, end)| end).collect::<Vec<_>>();
                let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
                (QsaMode::for_max_kv_len(&self.qsa, max_kv), spans, kv_lens)
            }
            None => {
                let cap_blocks = (self.max_seq_len / self.qsa.compress_ratio).max(1);
                let max_blocks = metadata
                    .max_context_len
                    .or_else(|| {
                        let block_size = metadata.block_size?;
                        let tables = metadata.block_tables.as_ref()?.get(&dev.location())?;
                        Some(tables.dim(1).ok()? * block_size)
                    })
                    .map_or(cap_blocks, |max_kv| {
                        (max_kv / self.qsa.compress_ratio).clamp(1, cap_blocks)
                    });
                (QsaMode::Sparse { max_blocks }, Vec::new(), Vec::new())
            }
        };
        let mut dedup_meta = None;
        let mut is_verify = false;
        #[cfg(feature = "cuda")]
        let layout = if !dev.is_cuda() {
            None
        } else if let Some(rt) = raw_tail {
            let attach_raw_tail = |layout: &mut crate::cuda::qwen4_exp::TokenLayout,
                                   owners: &[(usize, u32)],
                                   spans: Vec<(usize, usize)>,
                                   kv_lens: Vec<usize>,
                                   capacity: usize|
             -> Result<()> {
                let slots = Tensor::from_vec(
                    owners.iter().map(|&(_, slot)| slot).collect::<Vec<_>>(),
                    owners.len(),
                    dev,
                )?;
                layout.raw_tail = Some(Arc::new(crate::cuda::qwen4_exp::QsaTailLayout {
                    slots,
                    owners: owners.to_vec(),
                    spans,
                    kv_lens,
                    capacity,
                }));
                Ok(())
            };
            if chunk_ranges.is_some() {
                if rt.owners.len() != spans.len() {
                    candle_core::bail!(
                        "MTP raw-tail owners ({}) do not match prefill spans ({})",
                        rt.owners.len(),
                        spans.len()
                    );
                }
                let mut layout = crate::cuda::qwen4_exp::TokenLayout::from_host(
                    &spans, &kv_lens, n_tokens, dev,
                )?;
                attach_raw_tail(&mut layout, rt.owners, spans, kv_lens, rt.capacity)?;
                Some(layout)
            } else {
                let row_ctx_lens =
                    metadata
                        .full_paged_context_lens_cpu
                        .as_deref()
                        .ok_or_else(|| {
                            candle_core::Error::msg(
                                "MTP raw-tail requires CPU paged context lengths",
                            )
                        })?;
                match rt.mode {
                    MtpRawTailMode::Prefill {
                        is_final_prompt_chunk,
                        chunk_ranges: prefill_ranges,
                    } => {
                        let (active_owners, spans, kv_lens, last_rows) =
                            reconstruct_mtp_prefill_row_spans(
                                row_ctx_lens,
                                rt.owners,
                                prefill_ranges,
                                is_final_prompt_chunk,
                            )?;
                        let mut layout = if n_tokens == active_owners.len() {
                            crate::cuda::qwen4_exp::TokenLayout::rectangular(n_tokens, 1)
                        } else {
                            dedup_meta =
                                Some(dedup_paged_metadata(metadata, dev, &last_rows, &kv_lens)?);
                            crate::cuda::qwen4_exp::TokenLayout::from_host(
                                &spans, &kv_lens, n_tokens, dev,
                            )?
                        };
                        attach_raw_tail(&mut layout, &active_owners, spans, kv_lens, rt.capacity)?;
                        Some(layout)
                    }
                    MtpRawTailMode::Refresh { base_lens } => {
                        if rt.owners.len() != base_lens.len() {
                            candle_core::bail!(
                                "MTP refresh owners ({}) do not match base_lens ({})",
                                rt.owners.len(),
                                base_lens.len()
                            );
                        }
                        let (spans, kv_lens, last_rows) =
                            reconstruct_mtp_refresh_spans(row_ctx_lens, base_lens)?;
                        let mut layout = if n_tokens == rt.owners.len() {
                            crate::cuda::qwen4_exp::TokenLayout::rectangular(n_tokens, 1)
                        } else {
                            dedup_meta =
                                Some(dedup_paged_metadata(metadata, dev, &last_rows, &kv_lens)?);
                            crate::cuda::qwen4_exp::TokenLayout::from_host(
                                &spans, &kv_lens, n_tokens, dev,
                            )?
                        };
                        attach_raw_tail(&mut layout, rt.owners, spans, kv_lens, rt.capacity)?;
                        Some(layout)
                    }
                    MtpRawTailMode::Chain => {
                        if row_ctx_lens.len() != rt.owners.len() || row_ctx_lens.len() != n_tokens {
                            candle_core::bail!(
                                "MTP chain row count mismatch: ctx_lens={}, owners={}, n_tokens={n_tokens}",
                                row_ctx_lens.len(),
                                rt.owners.len()
                            );
                        }
                        let spans = (0..n_tokens).map(|b| (b, 1)).collect::<Vec<_>>();
                        let kv_lens = row_ctx_lens.to_vec();
                        let mut layout =
                            crate::cuda::qwen4_exp::TokenLayout::rectangular(n_tokens, 1);
                        attach_raw_tail(&mut layout, rt.owners, spans, kv_lens, rt.capacity)?;
                        // Keep tail_raw pinned to accepted refresh tokens during speculative drafting.
                        is_verify = true;
                        Some(layout)
                    }
                }
            }
        } else if chunk_ranges.is_some() {
            Some(crate::cuda::qwen4_exp::TokenLayout::from_host(
                &spans, &kv_lens, n_tokens, dev,
            )?)
        } else {
            Some(crate::cuda::qwen4_exp::TokenLayout::rectangular(
                n_tokens, 1,
            ))
        };
        #[cfg(not(feature = "cuda"))]
        let _ = (spans, kv_lens, n_tokens, raw_tail);
        Ok(MtpQsaMeta {
            cos_sin,
            mode,
            #[cfg(feature = "cuda")]
            layout,
            dedup_meta,
            is_verify,
        })
    }

    fn pre_attn(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: &MtpAttentionInputs<'_>,
        raw_tail: Option<&MtpRawTailCall<'_>>,
    ) -> Result<MtpPreAttn> {
        let (batch, rows, _) = input_embeds.dims3()?;
        let embeds = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(input_embeds)?)?;
        let hidden = self.pre_fc_norm_hidden.forward(target_hidden)?.reshape((
            batch,
            rows * self.hc,
            self.hidden,
        ))?;
        let hidden = self.fc_hidden.forward(&hidden)?;
        let (res, xn) = self
            .attn_hc
            .add_embed_and_norm(&hidden, &embeds, batch, rows)?;
        let n_tokens = batch * rows;
        let qsa_meta = self.build_qsa_step_meta(
            positions,
            attention,
            res.dtype(),
            res.device(),
            n_tokens,
            rows,
            raw_tail,
        )?;
        Ok(MtpPreAttn { res, xn, qsa_meta })
    }

    pub(super) fn prefill_kv_only_with_raw_tail(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
        raw_tail: Option<&MtpRawTailCall<'_>>,
    ) -> Result<()> {
        if self.raw_tail_enabled {
            if let Some(rt) = raw_tail {
                if let MtpRawTailMode::Prefill {
                    is_final_prompt_chunk: true,
                    chunk_ranges,
                } = rt.mode
                {
                    let ranges = attention.chunk_ranges.unwrap_or(chunk_ranges);
                    if ranges
                        .iter()
                        .all(|&(start, end)| end.saturating_sub(1).max(start) == start)
                    {
                        return Ok(());
                    }
                }
            }
        }
        #[cfg(all(feature = "v100", feature = "nccl"))]
        {
            let (batch, rows, _) = input_embeds.dims3()?;
            let n_tokens = batch * rows;
            if let Some(shard_rows) = self.attn_hc.v100_rows(n_tokens) {
                let sub_len = shard_rows.len();
                let sub_embeds = shard_rows.narrow(input_embeds)?.unsqueeze(0)?;
                let sub_hidden = shard_rows.narrow(target_hidden)?.unsqueeze(0)?;
                let embeds = self
                    .fc_embedding
                    .forward(&self.pre_fc_norm_embedding.forward(&sub_embeds)?)?;
                let hidden = self.pre_fc_norm_hidden.forward(&sub_hidden)?.reshape((
                    1,
                    sub_len * self.hc,
                    self.hidden,
                ))?;
                let hidden = self.fc_hidden.forward(&hidden)?;
                let (_res, xn) = self
                    .attn_hc
                    .add_embed_and_norm(&hidden, &embeds, 1, sub_len)?;
                let h = self
                    .attn_hc
                    .v100_mix_rows_only(&xn.squeeze(0)?, shard_rows)?
                    .reshape((batch, rows, self.hidden))?;
                let qsa_meta = self.build_qsa_step_meta(
                    positions,
                    &attention,
                    h.dtype(),
                    h.device(),
                    n_tokens,
                    rows,
                    raw_tail,
                )?;
                let step = QsaStep {
                    mode: qsa_meta.mode,
                    positions: &[],
                    #[cfg(feature = "cuda")]
                    layout: qsa_meta.layout.as_ref(),
                    single_kv_len: None,
                    rows: None,
                };
                let metadata = qsa_meta.dedup_meta.as_ref().unwrap_or(attention.metadata);
                return self.attn.prefill_write_kv_only(
                    &h,
                    attention.attention_mask,
                    &qsa_meta.cos_sin,
                    Some((attention.kv_cache, metadata)),
                    attention.flash_params,
                    &step,
                );
            }
        }
        let pre = self.pre_attn(input_embeds, target_hidden, positions, &attention, raw_tail)?;
        let step = QsaStep {
            mode: pre.qsa_meta.mode,
            positions: &[],
            #[cfg(feature = "cuda")]
            layout: pre.qsa_meta.layout.as_ref(),
            single_kv_len: None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            rows: None,
        };
        let (h, _inject) = self.attn_hc.mix_inject(&pre.xn)?;
        let metadata = pre
            .qsa_meta
            .dedup_meta
            .as_ref()
            .unwrap_or(attention.metadata);
        self.attn.prefill_write_kv_only(
            &h,
            attention.attention_mask,
            &pre.qsa_meta.cos_sin,
            Some((attention.kv_cache, metadata)),
            attention.flash_params,
            &step,
        )
    }

    /// One drafter forward over `[b, rows, hidden]` embeddings and `[b, rows, hc * hidden]` target (or chained)
    /// residuals with `[3, b, rows]` MRoPE positions.
    pub(super) fn forward(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<MtpDraftOutput> {
        self.forward_with_raw_tail(input_embeds, target_hidden, positions, attention, None)
    }

    pub(super) fn forward_with_raw_tail(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
        raw_tail: Option<&MtpRawTailCall<'_>>,
    ) -> Result<MtpDraftOutput> {
        let (batch, rows, _) = input_embeds.dims3()?;
        let pre = self.pre_attn(input_embeds, target_hidden, positions, &attention, raw_tail)?;
        let step = QsaStep {
            mode: pre.qsa_meta.mode,
            positions: &[],
            #[cfg(feature = "cuda")]
            layout: pre.qsa_meta.layout.as_ref(),
            single_kv_len: None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            rows: None,
        };

        let (h, inject) = self.attn_hc.mix_inject(&pre.xn)?;
        #[cfg(feature = "v100")]
        let hc_ar_attn =
            pre.res.dtype() == DType::F16 && self.attn_hc.can_allreduce_combine(batch * rows);
        #[cfg(not(feature = "v100"))]
        let hc_ar_attn = false;
        let metadata = pre
            .qsa_meta
            .dedup_meta
            .as_ref()
            .unwrap_or(attention.metadata);
        let out = self.attn.forward_ext(
            &h,
            attention.attention_mask,
            &pre.qsa_meta.cos_sin,
            None,
            Some((attention.kv_cache, metadata)),
            attention.flash_params,
            &step,
            hc_ar_attn,
            pre.qsa_meta.is_verify,
        )?;
        #[cfg(feature = "v100")]
        let (res, xn) = if hc_ar_attn {
            self.attn_hc
                .allreduce_combine(&pre.res, &out, &inject, Some(&self.mlp_hc))?
                .ok_or_else(|| candle_core::Error::msg("MTP attn fused allreduce_combine failed"))?
        } else {
            self.attn_hc
                .combine(&pre.res, &out, &inject, Some(&self.mlp_hc))?
        };
        #[cfg(not(feature = "v100"))]
        let (res, xn) = self
            .attn_hc
            .combine(&pre.res, &out, &inject, Some(&self.mlp_hc))?;
        let xn = match xn {
            Some(xn) => xn,
            None => self.mlp_hc.norm(&res)?,
        };
        let (h, inject) = self.mlp_hc.mix_inject(&xn)?;
        #[cfg(feature = "v100")]
        let (res, xn) = if self.mlp_hc.can_allreduce_combine(batch * rows) {
            if let Some(partial) = self.moe.forward_partial(&h)? {
                self.mlp_hc
                    .allreduce_combine(&res, &partial, &inject, Some(&self.mixer))?
                    .ok_or_else(|| candle_core::Error::msg("MTP fused allreduce_combine failed"))?
            } else {
                let out = self.moe.forward(&h)?;
                self.mlp_hc
                    .combine(&res, &out, &inject, Some(&self.mixer))?
            }
        } else {
            let out = self.moe.forward(&h)?;
            self.mlp_hc
                .combine(&res, &out, &inject, Some(&self.mixer))?
        };
        #[cfg(not(feature = "v100"))]
        let (res, xn) = {
            let _ = (batch, rows);
            let out = self.moe.forward(&h)?;
            self.mlp_hc
                .combine(&res, &out, &inject, Some(&self.mixer))?
        };
        let xn = match xn {
            Some(xn) => xn,
            None => self.mixer.norm(&res)?,
        };
        Ok(MtpDraftOutput {
            logits_hidden: self.mixer.mix(&xn)?,
            chain_hidden: Some(res),
        })
    }

    pub(super) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        let uvb_mtp = uvb.pp("mtp");
        uvb_mtp
            .pp("pre_fc_norm_embedding")
            .add(&self.pre_fc_norm_embedding);
        uvb_mtp
            .pp("pre_fc_norm_hidden")
            .add(&self.pre_fc_norm_hidden);
        let add_hc = |uvb: &UnVarBuilder, hc: &GatedResidual| {
            uvb.pp("hc_norm")
                .add_tensor("weight", (&hc.norm_weight - 1.0).expect("hc norm weight"));
        };
        add_hc(&uvb_mtp.pp("hyper_connection_mixer"), &self.mixer);
        let uvb_l = uvb_mtp.pp("layers").pp(0);
        add_hc(&uvb_l.pp("attn_hyper_connection"), &self.attn_hc);
        add_hc(&uvb_l.pp("mlp_hyper_connection"), &self.mlp_hc);
        let sa = uvb_l.pp("self_attn");
        sa.pp("q_norm").add(&self.attn.q_norm);
        sa.pp("k_norm").add(&self.attn.k_norm);
        sa.pp("indexer")
            .pp("q_layernorm")
            .add(&self.attn.index_q_norm);
        sa.pp("indexer")
            .pp("k_layernorm")
            .add(&self.attn.index_k_norm);
        self.moe.add_residual_tensors(&uvb_l.pp("mlp"));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::{DType, Device, Tensor};
    use mistralrs_quant::{Fp8ActivationScheme, QuantizedConfig, ShardedSafeTensors};

    use super::{
        prefill_effective_ranges, reconstruct_mtp_prefill_row_spans, reconstruct_mtp_refresh_spans,
        unquantized_experts_cfg,
    };

    #[test]
    fn prefill_effective_ranges_trims_final_placeholder_without_underflow() {
        assert_eq!(
            prefill_effective_ranges(&[(0, 4096), (32, 64)], false),
            vec![(0, 4096), (32, 64)]
        );
        assert_eq!(
            prefill_effective_ranges(&[(0, 4096), (32, 33), (0, 1)], true),
            vec![(0, 4095), (32, 32), (0, 0)]
        );
    }

    #[test]
    fn reconstruct_mtp_refresh_spans_splits_ragged_and_single_row_batches() {
        let (spans, kv_lens, last_rows) =
            reconstruct_mtp_refresh_spans(&[10, 11, 12, 5, 20, 21], &[12, 5, 21]).unwrap();
        assert_eq!(spans, vec![(0, 3), (3, 1), (4, 2)]);
        assert_eq!(kv_lens, vec![12, 5, 21]);
        assert_eq!(last_rows, vec![2, 3, 5]);

        let (single_spans, single_kv, single_last) =
            reconstruct_mtp_refresh_spans(&[8, 16, 24], &[8, 16, 24]).unwrap();
        assert_eq!(single_spans, vec![(0, 1), (1, 1), (2, 1)]);
        assert_eq!(single_kv, vec![8, 16, 24]);
        assert_eq!(single_last, vec![0, 1, 2]);

        assert!(reconstruct_mtp_refresh_spans(&[10, 12], &[12]).is_err());
        assert!(reconstruct_mtp_refresh_spans(&[10, 11, 12], &[11]).is_err());
    }

    #[test]
    fn reconstruct_mtp_prefill_row_spans_skips_empty_final_seqs() {
        let owners = [(100usize, 2u32), (101, 5), (102, 7)];
        let ranges = [(0usize, 1usize), (4, 7), (8, 11)];
        // Final chunk trims (0,1)->(0,0), (4,7)->(4,6) [5,6], (8,11)->(8,10) [9,10].
        let (active, spans, kv_lens, last_rows) =
            reconstruct_mtp_prefill_row_spans(&[5, 6, 9, 10], &owners, &ranges, true).unwrap();
        assert_eq!(active, vec![(101, 5), (102, 7)]);
        assert_eq!(spans, vec![(0, 2), (2, 2)]);
        assert_eq!(kv_lens, vec![6, 10]);
        assert_eq!(last_rows, vec![1, 3]);
    }

    #[test]
    fn unquantized_experts_cfg_handles_fp8_with_and_without_scales() {
        let mut cfg = super::super::config::tests::qwen4_35b_a3b_text_config(4);
        cfg.quantization_config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![128, 128]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: None,
            modules_to_not_convert: vec![],
        });

        let empty_vb = ShardedSafeTensors::wrap(HashMap::new(), DType::F32, Device::Cpu)
            .pp("mtp.layers.0.mlp.experts");
        let stripped = unquantized_experts_cfg(&cfg, &empty_vb);
        assert!(stripped
            .as_ref()
            .is_some_and(|c| c.quantization_config.is_none()));

        let mut scaled = HashMap::new();
        scaled.insert(
            "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv".to_string(),
            Tensor::ones((4, 16), DType::F32, &Device::Cpu).unwrap(),
        );
        let scaled_vb = ShardedSafeTensors::wrap(scaled, DType::F32, Device::Cpu)
            .pp("mtp.layers.0.mlp.experts");
        assert!(unquantized_experts_cfg(&cfg, &scaled_vb).is_none());

        cfg.quantization_config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![128, 128]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: None,
            modules_to_not_convert: vec!["mtp.layers.0.mlp.experts.0.gate_proj".to_string()],
        });
        assert!(unquantized_experts_cfg(&cfg, &scaled_vb)
            .as_ref()
            .is_some_and(|c| c.quantization_config.is_none()));
    }
}
