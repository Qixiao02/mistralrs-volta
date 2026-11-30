//! SM70 pieces of the MoE experts: ModelOpt NVFP4 experts split over the intermediate dimension for tensor
//! parallelism, the fused W4A16 decode, and sharded outputs left partial for the caller's own reduction.

use std::sync::Arc;

use candle_core::{Result, Tensor};
use mistralrs_quant::{PreQuantizedExperts, QuantizedConfig, ShardedVarBuilder};

use super::backends::{experts_are_prequantized, FastExpertsWeights};
use super::forward::{MoEForward, MoEForwardConfig};
use super::{MoEExperts, MoEExpertsBackendImpl, MoEExpertsConfig};
use crate::layers::Activation;

impl FastExpertsWeights {
    /// ModelOpt NVFP4 experts split over the intermediate dimension across tensor-parallel ranks;
    /// `None` when there is no tensor parallelism or the checkpoint is not ModelOpt.
    pub(super) fn load_prequantized_tp(
        cfg: &MoEExpertsConfig,
        vb: &ShardedVarBuilder,
        quantization_config: &Option<QuantizedConfig>,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Option<FastExpertsWeights>> {
        let Some(config @ QuantizedConfig::ModelOpt { .. }) = quantization_config else {
            return Ok(None);
        };
        if !crate::v100::enabled()
            || comm.world_size() == 1
            || !experts_are_prequantized(quantization_config, &vb.pp("experts"))
        {
            return Ok(None);
        }
        let PreQuantizedExperts {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
        } = PreQuantizedExperts::new_tp_nvfp4(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            config,
            vb.clone(),
            comm,
        )?;
        Ok(Some(FastExpertsWeights {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
            sharded: true,
        }))
    }

    /// The fused decode of stacked NVFP4 (W4A16) or tiled GGUF experts, with the shared expert folded in when given;
    /// `None` when neither applies.
    fn fused_decode(
        &self,
        xs_flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        shared: Option<&mistralrs_quant::V100SharedExpert<'_>>,
    ) -> Result<Option<Tensor>> {
        let (gate, up, down) = (
            &*self.fused_gate_proj,
            &*self.fused_up_proj,
            &*self.fused_down_proj,
        );
        if let Some(out) = mistralrs_quant::v100_nvfp4_moe_decode(
            gate,
            up,
            down,
            xs_flat,
            topk_ids,
            topk_weights,
            shared,
        )? {
            return Ok(Some(out));
        }
        mistralrs_quant::v100_gguf_moe_decode(
            gate,
            up,
            down,
            xs_flat,
            topk_ids,
            topk_weights,
            shared,
        )
    }

    /// up * silu(gate) of the routed experts in one prefill call, rounded as the unfused ops round it; `None` when the
    /// GGUF F16 route doesn't take it. Swish rounds differently (x * sigmoid(x)), so only Silu qualifies.
    pub(super) fn v100_glu(
        &self,
        xs: &Tensor,
        topk_ids: &Tensor,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        if self.fused_gate_proj.stats_snapshot().is_some()
            || !matches!(config.act, Activation::Silu)
        {
            return Ok(None);
        }
        mistralrs_quant::v100_gguf_expert_glu(
            &*self.fused_gate_proj,
            &*self.fused_up_proj,
            xs,
            topk_ids,
        )
    }

    /// The routed rows of down(up * silu(gate)) in one prefill call under one expert sort, rounded as the separate
    /// calls round them; `None` when the GGUF copy route doesn't take all three stacks, or down collects stats.
    pub(super) fn v100_moe(
        &self,
        xs: &Tensor,
        topk_ids: &Tensor,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        if self.fused_gate_proj.stats_snapshot().is_some()
            || self.fused_down_proj.stats_snapshot().is_some()
            || !matches!(config.act, Activation::Silu)
        {
            return Ok(None);
        }
        mistralrs_quant::v100_gguf_expert_moe(
            &*self.fused_gate_proj,
            &*self.fused_up_proj,
            &*self.fused_down_proj,
            xs,
            topk_ids,
        )
    }

    /// The fused decode behind a SiLU gate; `None` when it doesn't apply.
    pub(super) fn v100_decode(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        if self.fused_gate_proj.stats_snapshot().is_some()
            || !matches!(config.act, Activation::Silu | Activation::Swish)
        {
            return Ok(None);
        }
        let out = self.fused_decode(
            forward.xs_flat,
            forward.topk_ids,
            forward.topk_weights,
            None,
        )?;
        if out.is_none() && mistralrs_quant::v100_enabled() {
            mistralrs_quant::v100_warn_fallback_once(
                "MoE v100_decode",
                forward.xs_flat.dim(0)?,
                || "fused decode declined".to_string(),
            );
        }
        out.map(|ys| ys.to_dtype(forward.original_dtype))
            .transpose()
    }
}

impl MoEExperts {
    /// Leaves sharded outputs as per-rank partial sums for the caller to reduce together with its other
    /// partials; true when the outputs are partial.
    pub fn defer_all_reduce(&mut self) -> bool {
        let sharded = match &self.backend {
            MoEExpertsBackendImpl::Fast(w) => w.sharded,
            _ => true,
        };
        self.defer_all_reduce = self.world_size > 1 && sharded;
        self.defer_all_reduce
    }

    /// Routed experts plus the gated shared expert in one decode launch pair, for stacked NVFP4 or tiled GGUF experts
    /// whose output shares the shared expert's reduction; `None` when that path doesn't apply.
    pub fn v100_forward_with_shared(
        &self,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
        shared: &mistralrs_quant::V100SharedExpert<'_>,
    ) -> Result<Option<Tensor>> {
        let MoEExpertsBackendImpl::Fast(w) = &self.backend else {
            return Ok(None);
        };
        if self.lora_site.is_some()
            || (self.world_size > 1 && !self.defer_all_reduce)
            || !matches!(self.act, Activation::Silu | Activation::Swish)
            || w.fused_gate_proj.stats_snapshot().is_some()
        {
            let rows = xs.elem_count() / xs.dim(candle_core::D::Minus1)?.max(1);
            mistralrs_quant::v100_warn_fallback_once("MoE v100_forward_with_shared", rows, || {
                "skipped for LoRA, deferred reduce, activation or stats".to_string()
            });
            return Ok(None);
        }
        let (b_size, seq_len, hidden) = xs.dims3()?;
        let xs_flat = xs.reshape((b_size * seq_len, hidden))?;
        let out = w.fused_decode(&xs_flat, topk_ids, topk_weights, Some(shared))?;
        if out.is_none() {
            mistralrs_quant::v100_warn_fallback_once(
                "MoE v100_forward_with_shared",
                b_size * seq_len,
                || "fused decode declined".to_string(),
            );
        }
        out.map(|ys| ys.to_dtype(xs.dtype())?.reshape((b_size, seq_len, hidden)))
            .transpose()
    }
}
