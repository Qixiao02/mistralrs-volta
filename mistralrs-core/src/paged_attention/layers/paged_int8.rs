use candle_core::{DType, Result, Tensor};
use mistralrs_paged_attn::int8_kv::{PackedInt8KvLayout, INT8_KV_HEAD_DIM};
use mistralrs_paged_attn::{
    v100_flash_prefill_paged_int8, v100_int8_kv_decode, v100_int8_kv_write, V100Int8KvDecode,
    V100Int8KvWrite, V100PagedFlashPrefill,
};

use crate::attention::{AttentionMask, SdpaParams};
use crate::layers::Sdpa;
use crate::paged_attention::block_hash::MultimodalAttentionPolicy;
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};

pub(super) struct Int8PagedForward<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub attention_mask: &'a AttentionMask,
    pub metadata: &'a PagedAttentionInputMetadata,
    pub params: &'a SdpaParams,
    pub flash_params: Option<&'a FlashParams>,
    pub write_cache: bool,
}

fn kv_write_fastpath_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MISTRALRS_W7_I8_KV_FASTPATH")
            .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

pub(super) fn forward(ctx: Int8PagedForward<'_>) -> Result<Tensor> {
    let layout = PackedInt8KvLayout::validate(ctx.key_cache, ctx.value_cache)?;
    let (batch, heads, seq, dim) = ctx.query.dims4()?;
    let declared_causal = ctx.flash_params.map_or(
        ctx.metadata.prompt_chunk_attention_policy == MultimodalAttentionPolicy::Causal,
        |params| params.causal,
    );
    if ctx.query.dtype() != DType::F16
        || dim != INT8_KV_HEAD_DIM
        || ctx.key.dims() != [batch, layout.heads, seq, dim]
        || ctx.value.dims() != ctx.key.dims()
        || !heads.is_multiple_of(layout.heads)
        || ctx.params.n_kv_groups != heads / layout.heads
        || !ctx.write_cache
        || ctx.params.softcap.is_some()
        || ctx.params.sinks.is_some()
        || ctx.params.sliding_window.is_some()
        || ctx.metadata.has_noncausal_mm_context
        || ctx.metadata.mm_prefix_ranges.is_some()
        || ctx.metadata.full_mm_prefix_ranges.is_some()
        || ctx
            .flash_params
            .is_some_and(|params| params.packed || params.varlen_segment_lens.is_some())
        || !ctx.metadata.is_decode_step() && !declared_causal
    {
        candle_core::bail!("I8G64 KV supports owned f16 D256 causal Qwen attention without packed/window/custom features");
    }
    if ctx.metadata.is_decode_step()
        && (seq != 1 || !matches!(ctx.attention_mask, AttentionMask::None))
    {
        candle_core::bail!("I8G64 KV does not support speculative multi-token verification");
    }
    if !ctx.metadata.is_first_prompt_chunk && ctx.attention_mask.is_custom() {
        candle_core::bail!("I8G64 KV prefix prefill does not support custom masks");
    }
    let location = ctx.query.device().location();
    let slots = ctx
        .metadata
        .slot_mappings
        .get(&location)
        .ok_or_else(|| candle_core::Error::msg("I8G64 KV write is missing slot mappings"))?;
    let (key, value) = if seq == 1 && kv_write_fastpath_enabled() {
        // Decode keys and values are [batch, kv_heads, 1, dim]; that memory order is already
        // [batch, kv_heads, dim], so the transposed contiguous copy is a pure round trip.
        (
            ctx.key.reshape((batch, layout.heads, dim))?,
            ctx.value.reshape((batch, layout.heads, dim))?,
        )
    } else {
        (
            ctx.key
                .transpose(1, 2)?
                .contiguous()?
                .reshape((batch * seq, layout.heads, dim))?,
            ctx.value
                .transpose(1, 2)?
                .contiguous()?
                .reshape((batch * seq, layout.heads, dim))?,
        )
    };
    v100_int8_kv_write(&V100Int8KvWrite {
        key: &key,
        value: &value,
        key_cache: ctx.key_cache,
        value_cache: ctx.value_cache,
        slot_mapping: slots,
    })?;
    if ctx.metadata.is_first_prompt_chunk && ctx.metadata.num_cached_tokens.is_none() {
        return Sdpa.run_attention(
            ctx.query,
            ctx.key,
            ctx.value,
            ctx.attention_mask,
            ctx.flash_params,
            ctx.params,
        );
    }
    let tables = ctx
        .metadata
        .full_block_tables
        .as_ref()
        .or(ctx.metadata.block_tables.as_ref())
        .and_then(|tables| tables.get(&location))
        .ok_or_else(|| candle_core::Error::msg("I8G64 KV is missing full block tables"))?;
    let output = if ctx.metadata.is_decode_step() {
        let lengths = ctx
            .metadata
            .full_context_lens
            .as_ref()
            .or(ctx.metadata.context_lens.as_ref())
            .and_then(|lengths| lengths.get(&location))
            .ok_or_else(|| candle_core::Error::msg("I8G64 KV decode is missing context lengths"))?;
        v100_int8_kv_decode(&V100Int8KvDecode {
            query: &ctx.query.reshape((batch, heads, dim))?,
            key_cache: ctx.key_cache,
            value_cache: ctx.value_cache,
            block_tables: tables,
            context_lens: lengths,
            max_context_len: ctx
                .metadata
                .full_max_context_len
                .or(ctx.metadata.max_context_len)
                .ok_or_else(|| {
                    candle_core::Error::msg("I8G64 KV decode is missing maximum context length")
                })?,
            softmax_scale: ctx.params.softmax_scale,
        })?
        .reshape((batch, heads, seq, dim))?
    } else {
        if ctx.attention_mask.is_custom() {
            candle_core::bail!("I8G64 KV prefix prefill does not support custom masks");
        }
        let query_lens = ctx.metadata.query_lens.as_deref().ok_or_else(|| {
            candle_core::Error::msg("I8G64 KV prefix prefill is missing query lengths")
        })?;
        let kv_lens = ctx
            .metadata
            .full_paged_context_lens_cpu
            .as_deref()
            .or(ctx.metadata.paged_context_lens_cpu.as_deref())
            .ok_or_else(|| {
                candle_core::Error::msg("I8G64 KV prefix prefill is missing context lengths")
            })?;
        v100_flash_prefill_paged_int8(&V100PagedFlashPrefill {
            query: ctx.query,
            key_cache: ctx.key_cache,
            value_cache: ctx.value_cache,
            block_tables: tables,
            query_lens,
            kv_lens,
            softmax_scale: ctx.params.softmax_scale,
        })?
    };
    if matches!(ctx.attention_mask, AttentionMask::None) {
        output.transpose(1, 2)?.contiguous()
    } else {
        Ok(output)
    }
}
