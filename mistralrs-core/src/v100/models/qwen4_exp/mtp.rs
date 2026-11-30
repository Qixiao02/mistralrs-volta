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
    speculative::builtin_mtp::{MtpAttentionInputs, MtpDraftOutput},
    utils::unvarbuilder::UnVarBuilder,
};

pub const MTP_FC_WEIGHT: &str = "mtp.fc_embedding.weight";

/// `cfg` without quantization when the checkpoint's ignore list leaves the MTP experts unquantized, so they
/// load from the fused `gate_up_proj` / `down_proj` stacks instead of per-expert quantized tensors.
#[cfg(feature = "v100")]
fn unquantized_experts_cfg(cfg: &TextConfig, experts: &ShardedVarBuilder) -> Option<TextConfig> {
    use mistralrs_quant::QuantizedConfig;
    let quant = cfg.quantization_config.as_ref()?;
    if !matches!(
        quant,
        QuantizedConfig::ModelOpt { .. } | QuantizedConfig::CompressedTensors { .. }
    ) {
        return None;
    }
    let probe = format!("{}.0.gate_proj", experts.prefix());
    matches!(quant.resolve_checkpoint(&probe), Ok(None)).then(|| TextConfig {
        quantization_config: None,
        ..cfg.clone()
    })
}

struct MtpPreAttn {
    res: Tensor,
    xn: Tensor,
    cos_sin: (Tensor, Tensor),
    mode: QsaMode,
    #[cfg(feature = "cuda")]
    layout: Option<crate::cuda::qwen4_exp::TokenLayout>,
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
                super::qsa::QSA_ORDINAL_NONE,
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
        })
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

    #[allow(clippy::type_complexity)]
    fn build_qsa_step_meta(
        &self,
        positions: &Tensor,
        attention: &MtpAttentionInputs<'_>,
        dtype: DType,
        dev: &Device,
        n_tokens: usize,
        rows: usize,
    ) -> Result<(
        (Tensor, Tensor),
        QsaMode,
        Option<crate::cuda::qwen4_exp::TokenLayout>,
    )> {
        let metadata = attention.metadata;
        let chunk_ranges = attention.chunk_ranges;
        let cos_sin = self.rotary_emb.compute_cos_sin(positions, dtype)?;
        let (mode, spans, kv_lens) = match chunk_ranges {
            Some(ranges) => {
                let spans = ranges
                    .iter()
                    .enumerate()
                    .map(|(b, (start, end))| (b * rows, end - start))
                    .collect::<Vec<_>>();
                let kv_lens = ranges.iter().map(|(_, end)| *end).collect::<Vec<_>>();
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
        #[cfg(feature = "cuda")]
        let layout = if !dev.is_cuda() {
            None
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
        let layout = {
            let _ = (spans, kv_lens, n_tokens);
            None
        };
        Ok((cos_sin, mode, layout))
    }

    fn pre_attn(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: &MtpAttentionInputs<'_>,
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
        let (cos_sin, mode, layout) = self.build_qsa_step_meta(
            positions,
            attention,
            res.dtype(),
            res.device(),
            n_tokens,
            rows,
        )?;
        #[cfg(not(feature = "cuda"))]
        let _ = layout;
        Ok(MtpPreAttn {
            res,
            xn,
            cos_sin,
            mode,
            #[cfg(feature = "cuda")]
            layout,
        })
    }

    pub(super) fn prefill_kv_only(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<()> {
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
                let (cos_sin, mode, layout) = self.build_qsa_step_meta(
                    positions,
                    &attention,
                    h.dtype(),
                    h.device(),
                    n_tokens,
                    rows,
                )?;
                let step = QsaStep {
                    mode,
                    positions: &[],
                    #[cfg(feature = "cuda")]
                    layout: layout.as_ref(),
                    single_kv_len: None,
                    rows: None,
                };
                return self.attn.prefill_write_kv_only(
                    &h,
                    attention.attention_mask,
                    &cos_sin,
                    Some((attention.kv_cache, attention.metadata)),
                    attention.flash_params,
                    &step,
                );
            }
        }
        let pre = self.pre_attn(input_embeds, target_hidden, positions, &attention)?;
        let step = QsaStep {
            mode: pre.mode,
            positions: &[],
            #[cfg(feature = "cuda")]
            layout: pre.layout.as_ref(),
            single_kv_len: None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            rows: None,
        };
        let (h, _inject) = self.attn_hc.mix_inject(&pre.xn)?;
        self.attn.prefill_write_kv_only(
            &h,
            attention.attention_mask,
            &pre.cos_sin,
            Some((attention.kv_cache, attention.metadata)),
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
        let (batch, rows, _) = input_embeds.dims3()?;
        let pre = self.pre_attn(input_embeds, target_hidden, positions, &attention)?;
        let step = QsaStep {
            mode: pre.mode,
            positions: &[],
            #[cfg(feature = "cuda")]
            layout: pre.layout.as_ref(),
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
        let out = self.attn.forward_ext(
            &h,
            attention.attention_mask,
            &pre.cos_sin,
            None,
            Some((attention.kv_cache, attention.metadata)),
            attention.flash_params,
            &step,
            hc_ar_attn,
            false,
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
