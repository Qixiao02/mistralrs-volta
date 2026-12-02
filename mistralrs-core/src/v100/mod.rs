//! V100 (Volta / SM70) port and optimization layer.
//!
//! Everything added for the V100 port lives under this module or under directories
//! named `v100`.

pub mod capability;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub mod comm_overlap;
#[cfg(feature = "v100")]
pub mod dsv41_idx;
// Pure logic so CPU builds can test it.
pub mod dsv41_idx_ref;
// The DeepSeek-V4.1 model wires these kernels in.
#[cfg(feature = "v100")]
pub mod dsv41_mhc;
#[cfg(feature = "v100")]
pub mod glm5_dense;
#[cfg(feature = "v100")]
pub mod glm5_drafter;
#[cfg(feature = "v100")]
pub mod glm5_drafter_select;
#[cfg(feature = "v100")]
pub mod glm5_embed;
#[cfg(feature = "v100")]
pub mod glm5_kda;
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub mod glm5_kda_leapquant;
#[cfg(feature = "v100")]
pub mod glm5_kda_verify;
#[cfg(feature = "v100")]
pub mod glm5_mla;
#[cfg(feature = "v100")]
pub mod glm5_mla_index;
pub mod glm5_mla_tier;
#[cfg(feature = "v100")]
pub mod glm5_moe_nvfp4;
#[cfg(feature = "v100")]
pub mod glm5_moe_prefill;
pub mod glm5_next_mhc;
#[cfg(feature = "v100")]
pub mod glm5_verify_rows;
// DeepSeek-V4.1 attention kernels; the model that calls them lands separately.
#[cfg(feature = "v100")]
#[allow(dead_code)]
pub(crate) mod dsv41_attn;
#[cfg(all(test, feature = "v100"))]
pub(crate) mod dsv41_attn_test;
#[cfg(feature = "v100")]
#[allow(dead_code)]
pub(crate) mod dsv41_moe_mxfp4;
#[cfg(all(feature = "v100", target_family = "unix"))]
pub(crate) mod flash_prefill;
#[cfg(feature = "v100")]
pub(crate) mod gdn_chunk;
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(crate) mod gdn_leapquant;
#[cfg(feature = "v100")]
pub(crate) mod hc_mix;
#[cfg(feature = "v100")]
pub(crate) mod load_pool;
#[cfg(feature = "v100")]
pub(crate) mod models;
#[cfg(feature = "v100")]
pub(crate) mod peer;
#[cfg(feature = "v100")]
pub(crate) mod ple_fp8;
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(crate) mod ple_overlay;
pub mod policy;
#[cfg(all(feature = "v100", target_family = "unix"))]
pub(crate) mod pp_mailbox;
#[cfg(feature = "v100")]
pub(crate) mod qsa_backend;
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(crate) mod qsa_cold_tier;
#[cfg(feature = "v100")]
pub(crate) mod qsa_decode_attn;
#[cfg(feature = "v100")]
pub(crate) mod qsa_gate;
#[cfg(feature = "v100")]
pub(crate) mod qsa_grouped;
#[cfg(feature = "v100")]
pub(crate) mod qsa_index;
#[cfg(feature = "v100")]
pub(crate) mod qsa_indexer;
#[cfg(feature = "v100")]
pub(crate) mod qsa_indexer_gemm;
#[cfg(all(test, feature = "v100"))]
pub(crate) mod qsa_int8_test;
#[cfg(feature = "v100")]
pub(crate) mod qsa_page4;
#[cfg(feature = "v100")]
pub(crate) mod qsa_splitk;
#[cfg(feature = "v100")]
// 1Cat's long-row top-k, kept as the reference for a decode selection rewrite; nothing routes to it yet.
#[allow(dead_code)]
pub(crate) mod qsa_topk_long;
#[cfg(feature = "v100")]
pub(crate) mod router_topk;
#[cfg(feature = "v100")]
pub(crate) mod thread_context;
// Pure logic so CPU builds can test it; the TP replica frames it checks are nccl-gated, not v100-gated.
#[allow(dead_code)]
pub(crate) mod step_check;

#[cfg(feature = "v100")]
const WORKER_LOG_DIR_ENV: &str = "MISTRALRS_V100_WORKER_LOG_DIR";

/// Decides [`enabled`] ahead of `MISTRALRS_V100` (e.g. from `--v100`); call it before loading anything.
#[cfg(feature = "v100")]
pub fn set_enabled(on: bool) {
    mistralrs_quant::v100_set_enabled(on);
}

/// Whether this build's V100 paths run: built with `v100` and not switched off with `MISTRALRS_V100=0`.
pub fn enabled() -> bool {
    #[cfg(feature = "v100")]
    return mistralrs_quant::v100_enabled();
    #[cfg(not(feature = "v100"))]
    false
}

/// Sends a tensor-parallel worker's stdout and stderr to `$MISTRALRS_V100_WORKER_LOG_DIR/worker-<rank>.log`.
#[cfg(feature = "v100")]
pub(crate) fn redirect_worker_logs(cmd: &mut std::process::Command, worker_rank: usize) {
    let Ok(dir) = std::env::var(WORKER_LOG_DIR_ENV) else {
        if worker_rank == 0 {
            tracing::warn!(
                "[v100] tensor-parallel worker output is discarded; set {WORKER_LOG_DIR_ENV} to a directory to keep worker-<rank>.log"
            );
        }
        return;
    };
    let path = std::path::Path::new(&dir).join(format!("worker-{worker_rank}.log"));
    match std::fs::File::create(&path).and_then(|log| Ok((log.try_clone()?, log))) {
        Ok((out, err)) => {
            cmd.stdout(out);
            cmd.stderr(err);
        }
        Err(e) => tracing::warn!("[v100] cannot open worker log {}: {e}", path.display()),
    }
}

/// Releases all module-static V100 GPU scratchpads on `device` during idle wash or OOM rescue.
pub(crate) fn purge_all_v100_scratchpads(device: &candle_core::Device) {
    #[cfg(feature = "v100")]
    {
        if !device.is_cuda() {
            return;
        }
        mistralrs_quant::v100_nvfp4_purge_prefill_workspaces(device);
        glm5_moe_prefill::purge_prefill_scratch(device);
        glm5_dense::purge_dequant_scratch(device);
        glm5_kda::purge_prefill_scratch(device);
        glm5_mla::purge_indexer_scratch(device);
        glm5_next_mhc::purge_shared_workspaces(device);
        dsv41_moe_mxfp4::purge_prefill_scratch(device);
        crate::models::glm5_next::mla::cold_tier::purge_compact_workspace(device);
    }
    #[cfg(not(feature = "v100"))]
    {
        let _ = device;
    }
}

/// Cross-device copy that later work on `dst` is ordered after; a plain `to_device` without `v100`.
pub(crate) fn ordered_to_device(
    t: &candle_core::Tensor,
    dst: &candle_core::Device,
) -> candle_core::Result<candle_core::Tensor> {
    #[cfg(feature = "v100")]
    return peer::synced_to_device(t, dst);
    #[cfg(not(feature = "v100"))]
    t.to_device(dst)
}

#[cfg(feature = "v100")]
pub(crate) mod qwen4_spec {
    use core::ffi::c_void;

    use candle_core::{DType, Device, Result, Tensor};

    use crate::cuda::qwen4_exp::{dev_ptr, Q4PleHashParams, TokenLayout};

    const TOPK_SPLITS: usize = 4;
    const ARGMAX_SPLITS: usize = 16;
    const SHARDED_HEAD_MAX_K: usize = 64;

    const DTYPE_F16: i32 = 0;
    const DTYPE_BF16: i32 = 1;
    const DTYPE_F32: i32 = 2;

    const POS_DTYPE_F32: i32 = 0;
    const POS_DTYPE_I64: i32 = 1;
    const POS_DTYPE_U32: i32 = 2;

    pub(crate) const SPEC_CURSORS_INLINE_MAX: usize = 16;

    mod ffi {
        use core::ffi::c_void;

        extern "C" {
            pub(super) fn mistralrs_v100_ple_hash_ring(
                tokens: *const u32,
                tok_seq: *const i32,
                tok_local: *const i32,
                seq_start: *const i32,
                seq_len: *const i32,
                n_tokens: i32,
                n_seqs: i32,
                q_len: i32,
                hist_meta: *mut f32,
                slots: *const u32,
                context_len: i32,
                is_verify: i32,
                params: *const c_void,
                rows_out: *mut i64,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_ple_gate_stats(
                key_local: *const c_void,
                hidden_states: *const c_void,
                value_local: *const c_void,
                w_key_local: *const f32,
                w_query_local: *const f32,
                stats_out: *mut f32,
                n_tokens: i32,
                hc: i32,
                hidden_total: i32,
                hidden_local: i32,
                col_offset: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_ple_fused_gate_conv_ring(
                stats: *const f32,
                value_local: *const c_void,
                residual: *const c_void,
                w_conv_local: *const f32,
                conv_weight_local: *const c_void,
                conv_ring: *mut c_void,
                hist_meta: *mut f32,
                slots: *const u32,
                out_buf: *mut c_void,
                n_seqs: i32,
                q_len: i32,
                hc: i32,
                hidden_total: i32,
                hidden_local: i32,
                kernel_size: i32,
                dilation: i32,
                eps: f32,
                add_residual_inline: i32,
                advance_head: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_ple_prefill_gate_conv_ring(
                stats: *const f32,
                value_local: *const c_void,
                residual: *const c_void,
                w_conv_local: *const f32,
                conv_weight_local: *const c_void,
                gated_scratch: *mut c_void,
                normed_scratch: *mut c_void,
                conv_ring: *mut c_void,
                hist_meta: *mut f32,
                slots: *const u32,
                out_buf: *mut c_void,
                tok_seq: *const i32,
                tok_local: *const i32,
                seq_start: *const i32,
                seq_len: *const i32,
                n_tokens: i32,
                n_seqs: i32,
                q_len: i32,
                hc: i32,
                hidden_total: i32,
                hidden_local: i32,
                kernel_size: i32,
                dilation: i32,
                state_len: i32,
                eps: f32,
                add_residual_inline: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_ple_scatter_add_residual(
                residual: *const c_void,
                gathered_deltas: *const c_void,
                out: *mut c_void,
                n_tokens: i32,
                world_size: i32,
                hc: i32,
                hidden_local: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_gdn_fast_ring_step(
                mixed_qkv: *const c_void,
                conv_weight: *const c_void,
                conv_ring: *mut c_void,
                convolved_out: *mut c_void,
                o_tmp: *mut f32,
                b_gate: *const c_void,
                a_gate: *const c_void,
                a_log: *const f32,
                dt_bias: *const f32,
                z_gate: *const c_void,
                norm_weight: *const c_void,
                rec_ring: *mut f32,
                ring_cursor: *const u32,
                slot_indices: *const i32,
                out: *mut c_void,
                batch_size: i32,
                rows: i32,
                conv_dim: i32,
                conv_width: i32,
                num_k_heads: i32,
                num_v_heads: i32,
                ring_lanes: i32,
                tiled_v_heads: i32,
                sigmoid_gate: i32,
                rms_eps: f32,
                qkv_stride_b: i64,
                qkv_stride_s: i64,
                b_stride_b: i64,
                b_stride_s: i64,
                a_stride_b: i64,
                a_stride_s: i64,
                z_stride_b: i64,
                z_stride_s: i64,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_gdn_fast_ring_sync(
                pool_conv: *mut c_void,
                conv_ring: *mut c_void,
                pool_rec: *mut f32,
                rec_ring: *mut f32,
                ring_cursor: *const u32,
                slots: *const u32,
                n_slots: i32,
                conv_elems: i32,
                rec_elems: usize,
                ring_lanes: i32,
                to_pool: i32,
                conv_dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_spec_cursors_advance(
                slots: *const u32,
                keep_rows: *const u32,
                n_rows: i32,
                uniform_keep: u32,
                gdn_cursor: *mut u32,
                gdn_lanes: i32,
                ple_hist_meta: *mut f32,
                qsa_commit_state: *mut u32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_spec_cursors_advance_inline(
                host_slots: *const u32,
                host_keep_rows: *const u32,
                n_rows: i32,
                uniform_keep: u32,
                gdn_cursor: *mut u32,
                gdn_lanes: i32,
                ple_hist_meta: *mut f32,
                qsa_commit_state: *mut u32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_qwen3_vl_mrope_sincos(
                pos_ids: *const c_void,
                inv_freq: *const f32,
                cos_out: *mut c_void,
                sin_out: *mut c_void,
                n_tokens: i32,
                half_dim: i32,
                sec_h: i32,
                sec_w: i32,
                attn_factor: f32,
                pos_dtype: i32,
                out_dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_local_vocab_topk(
                logits: *const c_void,
                part_scratch: *mut f32,
                dst_out: *mut f32,
                rows: i32,
                local_vocab: i32,
                k: i32,
                vocab_offset: u32,
                dst_world: i32,
                dst_rank: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_merge_sharded_topk(
                gathered_in: *const f32,
                out_packed: *mut f32,
                rows: i32,
                world_size: i32,
                k: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_local_vocab_argmax(
                logits: *const c_void,
                part_scratch: *mut f32,
                rank_out: *mut f32,
                final_ids: *mut u32,
                rows: i32,
                local_vocab: i32,
                vocab_offset: u32,
                dst_world: i32,
                dst_rank: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_merge_sharded_argmax(
                gathered_in: *const f32,
                final_ids: *mut u32,
                rows: i32,
                world_size: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_sample_mtp_ranked_step(
                ranked_packed: *const f32,
                row_params: *const f32,
                step_uniforms: *const f32,
                out_next_tokens: *mut u32,
                out_all_drafts: *mut u32,
                out_cand_ids: *mut u32,
                out_cand_probs: *mut f32,
                batch_size: i32,
                width: i32,
                n_predict: i32,
                step: i32,
                stream: i64,
            ) -> i32;
        }
    }

    fn dtype_code(dtype: DType) -> Result<i32> {
        match dtype {
            DType::F16 => Ok(DTYPE_F16),
            DType::BF16 => Ok(DTYPE_BF16),
            DType::F32 => Ok(DTYPE_F32),
            other => candle_core::bail!("unsupported v100 spec kernel dtype {other:?}"),
        }
    }

    fn stream_id(device: &Device) -> Result<i64> {
        Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
    }

    fn check(status: i32, name: &'static str) -> Result<()> {
        if status != 0 {
            candle_core::bail!("{name} failed with CUDA status {status}");
        }
        Ok(())
    }

    fn int32_contiguous(t: &Tensor) -> Result<Tensor> {
        if matches!(t.dtype(), DType::U32 | DType::I32) {
            t.contiguous()
        } else {
            t.to_dtype(DType::U32)?.contiguous()
        }
    }

    pub(crate) struct PleHashRingArgs<'a> {
        pub tokens: &'a Tensor,
        pub layout: &'a TokenLayout,
        pub hist_meta: &'a Tensor,
        pub slots: &'a Tensor,
        pub params: &'a Q4PleHashParams,
        pub context_len: usize,
        pub is_verify: bool,
    }

    pub(crate) fn ple_hash_ring(args: PleHashRingArgs<'_>) -> Result<Tensor> {
        let device = args.hist_meta.device();
        let num_heads = args.params.num_heads as usize;
        let rows = unsafe { Tensor::empty((args.layout.n_tokens, num_heads), DType::I64, device)? };
        ple_hash_ring_into_on_stream(args, &rows, stream_id(device)?)?;
        Ok(rows)
    }

    pub(crate) fn ple_hash_ring_into_on_stream(
        args: PleHashRingArgs<'_>,
        rows: &Tensor,
        stream: i64,
    ) -> Result<()> {
        let tokens = int32_contiguous(args.tokens)?;
        let slots = int32_contiguous(args.slots)?;
        mistralrs_quant::v100_retain_capture_tensors([&tokens, &slots, rows])?;
        let l = args.layout.ffi()?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_hash_ring(
                dev_ptr(&tokens)? as *const u32,
                l.tok_seq as *const i32,
                l.tok_local as *const i32,
                l.seq_start as *const i32,
                l.seq_len as *const i32,
                l.n_tokens,
                l.n_seqs,
                l.q_len,
                dev_ptr(args.hist_meta)? as *mut f32,
                dev_ptr(&slots)? as *const u32,
                args.context_len as i32,
                i32::from(args.is_verify),
                std::ptr::from_ref(args.params) as *const c_void,
                dev_ptr(rows)? as *mut i64,
                stream,
            )
        };
        check(status, "mistralrs_v100_ple_hash_ring")
    }

    pub(crate) struct PleGateStatsArgs<'a> {
        pub key_local: &'a Tensor,
        pub hidden_states: &'a Tensor,
        pub value_local: &'a Tensor,
        pub w_key_local: &'a Tensor,
        pub w_query_local: &'a Tensor,
        pub hc: usize,
        pub hidden_total: usize,
        pub hidden_local: usize,
        pub col_offset: usize,
    }

    pub(crate) fn ple_gate_stats(args: PleGateStatsArgs<'_>) -> Result<Tensor> {
        let device = args.hidden_states.device();
        let n_tokens = args.hidden_states.dim(0)?;
        let key_local = args.key_local.contiguous()?;
        let hidden_states = args.hidden_states.contiguous()?;
        let value_local = args.value_local.contiguous()?;
        let stats_cols = (3 * args.hc + 1).next_multiple_of(4);
        let stats = unsafe { Tensor::empty((n_tokens, stats_cols), DType::F32, device)? };
        mistralrs_quant::v100_retain_capture_tensors([
            &key_local,
            &hidden_states,
            &value_local,
            &stats,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_gate_stats(
                dev_ptr(&key_local)? as *const c_void,
                dev_ptr(&hidden_states)? as *const c_void,
                dev_ptr(&value_local)? as *const c_void,
                dev_ptr(args.w_key_local)? as *const f32,
                dev_ptr(args.w_query_local)? as *const f32,
                dev_ptr(&stats)? as *mut f32,
                n_tokens as i32,
                args.hc as i32,
                args.hidden_total as i32,
                args.hidden_local as i32,
                args.col_offset as i32,
                dtype_code(hidden_states.dtype())?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_ple_gate_stats")?;
        Ok(stats)
    }

    pub(crate) struct PleFusedRingArgs<'a> {
        pub stats: &'a Tensor,
        pub value_local: &'a Tensor,
        pub residual: &'a Tensor,
        pub w_conv_local: &'a Tensor,
        pub conv_weight_local: &'a Tensor,
        pub conv_ring: &'a Tensor,
        pub hist_meta: &'a Tensor,
        pub slots: &'a Tensor,
        pub n_seqs: usize,
        pub q_len: usize,
        pub hc: usize,
        pub hidden_total: usize,
        pub hidden_local: usize,
        pub kernel_size: usize,
        pub dilation: usize,
        pub eps: f64,
        pub add_residual_inline: bool,
        pub advance_head: bool,
    }

    pub(crate) fn ple_fused_gate_conv_ring(args: PleFusedRingArgs<'_>) -> Result<Tensor> {
        let device = args.residual.device();
        let dtype = args.residual.dtype();
        let stats = args.stats.contiguous()?;
        let value_local = args.value_local.contiguous()?;
        let residual = args.residual.contiguous()?;
        let slots = int32_contiguous(args.slots)?;
        let out_cols = args.hc * args.hidden_local;
        let out = unsafe { Tensor::empty((args.n_seqs * args.q_len, out_cols), dtype, device)? };
        mistralrs_quant::v100_retain_capture_tensors([
            &stats,
            &value_local,
            &residual,
            &slots,
            &out,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_fused_gate_conv_ring(
                dev_ptr(&stats)? as *const f32,
                dev_ptr(&value_local)? as *const c_void,
                dev_ptr(&residual)? as *const c_void,
                dev_ptr(args.w_conv_local)? as *const f32,
                dev_ptr(args.conv_weight_local)? as *const c_void,
                dev_ptr(args.conv_ring)? as *mut c_void,
                dev_ptr(args.hist_meta)? as *mut f32,
                dev_ptr(&slots)? as *const u32,
                dev_ptr(&out)? as *mut c_void,
                args.n_seqs as i32,
                args.q_len as i32,
                args.hc as i32,
                args.hidden_total as i32,
                args.hidden_local as i32,
                args.kernel_size as i32,
                args.dilation as i32,
                args.eps as f32,
                i32::from(args.add_residual_inline),
                i32::from(args.advance_head),
                dtype_code(dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_ple_fused_gate_conv_ring")?;
        Ok(out)
    }

    pub(crate) struct PlePrefillRingArgs<'a> {
        pub stats: &'a Tensor,
        pub value_local: &'a Tensor,
        pub residual: &'a Tensor,
        pub w_conv_local: &'a Tensor,
        pub conv_weight_local: &'a Tensor,
        pub conv_ring: &'a Tensor,
        pub hist_meta: &'a Tensor,
        pub slots: &'a Tensor,
        pub layout: &'a TokenLayout,
        pub hc: usize,
        pub hidden_total: usize,
        pub hidden_local: usize,
        pub kernel_size: usize,
        pub dilation: usize,
        pub state_len: usize,
        pub eps: f64,
        pub add_residual_inline: bool,
    }

    pub(crate) fn ple_prefill_gate_conv_ring(args: PlePrefillRingArgs<'_>) -> Result<Tensor> {
        let device = args.residual.device();
        let dtype = args.residual.dtype();
        let stats = args.stats.contiguous()?;
        let value_local = args.value_local.contiguous()?;
        let residual = args.residual.contiguous()?;
        let slots = int32_contiguous(args.slots)?;
        let local_cols = args.hc * args.hidden_local;
        let shape = (args.layout.n_tokens, local_cols);
        let (gated, normed, out) = unsafe {
            (
                Tensor::empty(shape, dtype, device)?,
                Tensor::empty(shape, dtype, device)?,
                Tensor::empty(shape, dtype, device)?,
            )
        };
        mistralrs_quant::v100_retain_capture_tensors([
            &stats,
            &value_local,
            &residual,
            &slots,
            &gated,
            &normed,
            &out,
        ])?;
        let l = args.layout.ffi()?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_prefill_gate_conv_ring(
                dev_ptr(&stats)? as *const f32,
                dev_ptr(&value_local)? as *const c_void,
                dev_ptr(&residual)? as *const c_void,
                dev_ptr(args.w_conv_local)? as *const f32,
                dev_ptr(args.conv_weight_local)? as *const c_void,
                dev_ptr(&gated)? as *mut c_void,
                dev_ptr(&normed)? as *mut c_void,
                dev_ptr(args.conv_ring)? as *mut c_void,
                dev_ptr(args.hist_meta)? as *mut f32,
                dev_ptr(&slots)? as *const u32,
                dev_ptr(&out)? as *mut c_void,
                l.tok_seq as *const i32,
                l.tok_local as *const i32,
                l.seq_start as *const i32,
                l.seq_len as *const i32,
                l.n_tokens,
                l.n_seqs,
                l.q_len,
                args.hc as i32,
                args.hidden_total as i32,
                args.hidden_local as i32,
                args.kernel_size as i32,
                args.dilation as i32,
                args.state_len as i32,
                args.eps as f32,
                i32::from(args.add_residual_inline),
                dtype_code(dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_ple_prefill_gate_conv_ring")?;
        Ok(out)
    }

    pub(crate) struct PleScatterAddArgs<'a> {
        pub residual: &'a Tensor,
        pub gathered_deltas: &'a Tensor,
        pub world_size: usize,
        pub hc: usize,
        pub hidden_local: usize,
    }

    pub(crate) fn ple_scatter_add_residual(args: PleScatterAddArgs<'_>) -> Result<Tensor> {
        let device = args.residual.device();
        let dtype = args.residual.dtype();
        let residual = args.residual.contiguous()?;
        let gathered = args.gathered_deltas.contiguous()?;
        let n_tokens = residual.dim(0)?;
        let out = unsafe { Tensor::empty(residual.shape(), dtype, device)? };
        mistralrs_quant::v100_retain_capture_tensors([&residual, &gathered, &out])?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_scatter_add_residual(
                dev_ptr(&residual)? as *const c_void,
                dev_ptr(&gathered)? as *const c_void,
                dev_ptr(&out)? as *mut c_void,
                n_tokens as i32,
                args.world_size as i32,
                args.hc as i32,
                args.hidden_local as i32,
                dtype_code(dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_ple_scatter_add_residual")?;
        Ok(out)
    }

    pub(crate) struct GdnFastRingExec<'a> {
        pub x: &'a Tensor,
        pub batch_kind: crate::pipeline::RecurrentBatchKind,
        pub defer_output_reduce: bool,
        pub conv_ring: &'a Tensor,
        pub rec_ring: &'a Tensor,
        pub ring_cursor: &'a Tensor,
        pub active_slots: &'a Tensor,
        pub ring_lanes: usize,
        pub num_k_heads: usize,
        pub num_v_heads: usize,
        pub conv_dim: usize,
        pub conv_width: usize,
    }

    pub(crate) struct GdnFastRingStepArgs<'a> {
        pub mixed_qkv: &'a Tensor,
        pub conv_weight: &'a Tensor,
        pub conv_ring: &'a Tensor,
        pub b_gate: &'a Tensor,
        pub a_gate: &'a Tensor,
        pub a_log: &'a Tensor,
        pub dt_bias: &'a Tensor,
        pub z_gate: &'a Tensor,
        pub norm_weight: &'a Tensor,
        pub rec_ring: &'a Tensor,
        pub ring_cursor: &'a Tensor,
        pub active_slots: &'a Tensor,
        pub num_k_heads: usize,
        pub num_v_heads: usize,
        pub ring_lanes: usize,
        pub tiled_v_heads: bool,
        pub sigmoid_gate: bool,
        pub rms_eps: f64,
    }

    pub(crate) fn gdn_fast_ring_step(args: GdnFastRingStepArgs<'_>) -> Result<Tensor> {
        let (batch_size, rows, conv_dim) = args.mixed_qkv.dims3()?;
        let conv_width = args.conv_weight.dim(args.conv_weight.rank() - 1)?;
        let device = args.mixed_qkv.device();
        let dtype = args.mixed_qkv.dtype();
        let conv_w = if args.conv_weight.dtype() == dtype {
            args.conv_weight.contiguous()?
        } else {
            args.conv_weight.to_dtype(dtype)?.contiguous()?
        };
        let slots = int32_contiguous(args.active_slots)?;
        let value_dim = args.num_v_heads * 128;
        let z_view = if args.z_gate.dims() == [batch_size, rows, value_dim] {
            args.z_gate.clone()
        } else {
            args.z_gate.reshape((batch_size, rows, value_dim))?
        };
        let stride_pair = |t: &Tensor| -> Result<(i64, i64)> {
            let s = t.stride();
            if s.len() < 3 || s[2] != 1 {
                return Ok((usize::MAX as i64, 0));
            }
            Ok((s[0] as i64, s[1] as i64))
        };
        let prep_3d = |t: &Tensor| -> Result<(Tensor, i64, i64)> {
            let (sb, ss) = stride_pair(t)?;
            if sb == usize::MAX as i64 {
                let c = t.contiguous()?;
                let (s0, s1) = {
                    let sc = c.stride();
                    (sc[0] as i64, sc[1] as i64)
                };
                Ok((c, s0, s1))
            } else {
                Ok((t.clone(), sb, ss))
            }
        };
        let (qkv, qkv_sb, qkv_ss) = prep_3d(args.mixed_qkv)?;
        let (b_t, b_sb, b_ss) = prep_3d(args.b_gate)?;
        let (a_t, a_sb, a_ss) = prep_3d(args.a_gate)?;
        let (z_t, z_sb, z_ss) = prep_3d(&z_view)?;
        let (convolved, o_tmp, out) = unsafe {
            (
                Tensor::empty((batch_size, rows, conv_dim), dtype, device)?,
                Tensor::empty((batch_size, rows, value_dim), DType::F32, device)?,
                Tensor::empty((batch_size, rows, value_dim), dtype, device)?,
            )
        };
        mistralrs_quant::v100_retain_capture_tensors([
            &conv_w, &slots, &qkv, &b_t, &a_t, &z_t, &convolved, &o_tmp, &out,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_gdn_fast_ring_step(
                dev_ptr(&qkv)? as *const c_void,
                dev_ptr(&conv_w)? as *const c_void,
                dev_ptr(args.conv_ring)? as *mut c_void,
                dev_ptr(&convolved)? as *mut c_void,
                dev_ptr(&o_tmp)? as *mut f32,
                dev_ptr(&b_t)? as *const c_void,
                dev_ptr(&a_t)? as *const c_void,
                dev_ptr(args.a_log)? as *const f32,
                dev_ptr(args.dt_bias)? as *const f32,
                dev_ptr(&z_t)? as *const c_void,
                dev_ptr(args.norm_weight)? as *const c_void,
                dev_ptr(args.rec_ring)? as *mut f32,
                dev_ptr(args.ring_cursor)? as *const u32,
                dev_ptr(&slots)? as *const i32,
                dev_ptr(&out)? as *mut c_void,
                batch_size as i32,
                rows as i32,
                conv_dim as i32,
                conv_width as i32,
                args.num_k_heads as i32,
                args.num_v_heads as i32,
                args.ring_lanes as i32,
                i32::from(args.tiled_v_heads),
                i32::from(args.sigmoid_gate),
                args.rms_eps as f32,
                qkv_sb,
                qkv_ss,
                b_sb,
                b_ss,
                a_sb,
                a_ss,
                z_sb,
                z_ss,
                dtype_code(dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_gdn_fast_ring_step")?;
        Ok(out)
    }

    pub(crate) struct GdnFastRingSyncArgs<'a> {
        pub pool_conv: &'a Tensor,
        pub conv_ring: &'a Tensor,
        pub pool_rec: &'a Tensor,
        pub rec_ring: &'a Tensor,
        pub ring_cursor: &'a Tensor,
        pub slots: &'a Tensor,
        pub ring_lanes: usize,
        pub to_pool: bool,
    }

    pub(crate) fn gdn_fast_ring_sync(args: GdnFastRingSyncArgs<'_>) -> Result<()> {
        let n_slots = args.slots.elem_count();
        if n_slots == 0 {
            return Ok(());
        }
        let device = args.pool_conv.device();
        let slots = int32_contiguous(args.slots)?;
        mistralrs_quant::v100_retain_capture_tensors([
            args.pool_conv,
            args.conv_ring,
            args.pool_rec,
            args.rec_ring,
            args.ring_cursor,
            &slots,
        ])?;
        let conv_elems = args.pool_conv.elem_count() / args.pool_conv.dim(0)?.max(1);
        let rec_elems = args.pool_rec.elem_count() / args.pool_rec.dim(0)?.max(1);
        let status = unsafe {
            ffi::mistralrs_v100_gdn_fast_ring_sync(
                dev_ptr(args.pool_conv)? as *mut c_void,
                dev_ptr(args.conv_ring)? as *mut c_void,
                dev_ptr(args.pool_rec)? as *mut f32,
                dev_ptr(args.rec_ring)? as *mut f32,
                dev_ptr(args.ring_cursor)? as *const u32,
                dev_ptr(&slots)? as *const u32,
                n_slots as i32,
                conv_elems as i32,
                rec_elems,
                args.ring_lanes as i32,
                i32::from(args.to_pool),
                dtype_code(args.pool_conv.dtype())?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_gdn_fast_ring_sync")
    }

    pub(crate) struct SpecCursorsAdvanceArgs<'a> {
        pub device: &'a Device,
        pub slots: &'a Tensor,
        pub keep_rows: Option<&'a Tensor>,
        pub uniform_keep: u32,
        pub gdn_cursor: Option<(&'a Tensor, usize)>,
        pub ple_hist_meta: Option<&'a Tensor>,
        pub qsa_commit_state: Option<&'a Tensor>,
    }

    pub(crate) struct SpecCursorsAdvanceInlineArgs<'a> {
        pub device: &'a Device,
        pub slots: &'a [u32],
        pub keep_rows: Option<&'a [u32]>,
        pub uniform_keep: u32,
        pub gdn_cursor: Option<(&'a Tensor, usize)>,
        pub ple_hist_meta: Option<&'a Tensor>,
        pub qsa_commit_state: Option<&'a Tensor>,
    }

    fn resolve_cursor_ptrs(
        gdn_cursor: Option<(&Tensor, usize)>,
        ple_hist_meta: Option<&Tensor>,
        qsa_commit_state: Option<&Tensor>,
    ) -> Result<(*mut u32, i32, *mut f32, *mut u32)> {
        let (gdn_ptr, gdn_lanes) = match gdn_cursor {
            Some((cursor, lanes)) => (dev_ptr(cursor)? as *mut u32, lanes as i32),
            None => (std::ptr::null_mut(), 0),
        };
        let ple_ptr = match ple_hist_meta {
            Some(meta) => dev_ptr(meta)? as *mut f32,
            None => std::ptr::null_mut(),
        };
        let qsa_ptr = match qsa_commit_state {
            Some(state) => dev_ptr(state)? as *mut u32,
            None => std::ptr::null_mut(),
        };
        Ok((gdn_ptr, gdn_lanes, ple_ptr, qsa_ptr))
    }

    pub(crate) fn spec_cursors_advance(args: SpecCursorsAdvanceArgs<'_>) -> Result<()> {
        let n_rows = args.slots.elem_count();
        if n_rows == 0 {
            return Ok(());
        }
        let slots = int32_contiguous(args.slots)?;
        let keep = args.keep_rows.map(int32_contiguous).transpose()?;
        mistralrs_quant::v100_retain_capture_tensors(std::iter::once(&slots).chain(keep.as_ref()))?;
        let (gdn_ptr, gdn_lanes, ple_ptr, qsa_ptr) =
            resolve_cursor_ptrs(args.gdn_cursor, args.ple_hist_meta, args.qsa_commit_state)?;
        let keep_ptr = match &keep {
            Some(t) => dev_ptr(t)? as *const u32,
            None => std::ptr::null(),
        };
        let status = unsafe {
            ffi::mistralrs_v100_spec_cursors_advance(
                dev_ptr(&slots)? as *const u32,
                keep_ptr,
                n_rows as i32,
                args.uniform_keep,
                gdn_ptr,
                gdn_lanes,
                ple_ptr,
                qsa_ptr,
                stream_id(args.device)?,
            )
        };
        check(status, "mistralrs_v100_spec_cursors_advance")
    }

    pub(crate) fn spec_cursors_advance_inline(
        args: SpecCursorsAdvanceInlineArgs<'_>,
    ) -> Result<()> {
        let n_rows = args.slots.len();
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows > SPEC_CURSORS_INLINE_MAX {
            candle_core::bail!(
                "inline cursor advance supports at most {SPEC_CURSORS_INLINE_MAX} rows, got {n_rows}"
            );
        }
        if let Some(keep) = args.keep_rows {
            if keep.len() != n_rows {
                candle_core::bail!(
                    "inline cursor advance keep_rows length {} != slots length {n_rows}",
                    keep.len()
                );
            }
        }
        let (gdn_ptr, gdn_lanes, ple_ptr, qsa_ptr) =
            resolve_cursor_ptrs(args.gdn_cursor, args.ple_hist_meta, args.qsa_commit_state)?;
        let keep_ptr = args.keep_rows.map_or(std::ptr::null(), <[u32]>::as_ptr);
        let status = unsafe {
            ffi::mistralrs_v100_spec_cursors_advance_inline(
                args.slots.as_ptr(),
                keep_ptr,
                n_rows as i32,
                args.uniform_keep,
                gdn_ptr,
                gdn_lanes,
                ple_ptr,
                qsa_ptr,
                stream_id(args.device)?,
            )
        };
        check(status, "mistralrs_v100_spec_cursors_advance_inline")
    }

    pub(crate) fn qwen3_vl_mrope_sincos(
        position_ids: &Tensor,
        inv_freq: &Tensor,
        mrope_section: [usize; 3],
        attention_factor: f32,
        dtype: DType,
    ) -> Result<Option<(Tensor, Tensor)>> {
        if !super::enabled()
            || !position_ids.device().is_cuda()
            || !inv_freq.device().same_device(position_ids.device())
            || inv_freq.dtype() != DType::F32
            || !matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        {
            return Ok(None);
        }
        let &[planes, batch, seq_len] = position_ids.dims() else {
            return Ok(None);
        };
        let n_tokens = batch.saturating_mul(seq_len);
        if planes != 3 || n_tokens == 0 {
            return Ok(None);
        }
        let pos_dtype = match position_ids.dtype() {
            DType::F32 => POS_DTYPE_F32,
            DType::I64 => POS_DTYPE_I64,
            DType::U32 => POS_DTYPE_U32,
            _ => return Ok(None),
        };
        let half_dim = inv_freq.dims1()?;
        if half_dim == 0 {
            return Ok(None);
        }
        let device = position_ids.device();
        let pos = position_ids.contiguous()?;
        let inv = inv_freq.contiguous()?;
        let (cos, sin) = unsafe {
            (
                Tensor::empty((batch, seq_len, half_dim), dtype, device)?,
                Tensor::empty((batch, seq_len, half_dim), dtype, device)?,
            )
        };
        mistralrs_quant::v100_retain_capture_tensors([&pos, &inv, &cos, &sin])?;
        let status = unsafe {
            ffi::mistralrs_v100_qwen3_vl_mrope_sincos(
                dev_ptr(&pos)? as *const c_void,
                dev_ptr(&inv)? as *const f32,
                dev_ptr(&cos)? as *mut c_void,
                dev_ptr(&sin)? as *mut c_void,
                i32::try_from(n_tokens).map_err(candle_core::Error::wrap)?,
                i32::try_from(half_dim).map_err(candle_core::Error::wrap)?,
                i32::try_from(mrope_section[1]).map_err(candle_core::Error::wrap)?,
                i32::try_from(mrope_section[2]).map_err(candle_core::Error::wrap)?,
                attention_factor,
                pos_dtype,
                dtype_code(dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_qwen3_vl_mrope_sincos")?;
        Ok(Some((cos, sin)))
    }

    pub(crate) fn sharded_vocab_topk_packed(
        local_logits: &Tensor,
        k: usize,
        vocab_offset: u32,
        all_reduce: Option<(&mistralrs_quant::SumAllReduce, usize, usize)>,
    ) -> Result<Tensor> {
        let local_vocab = local_logits.dim(candle_core::D::Minus1)?;
        let rows = local_logits.elem_count() / local_vocab.max(1);
        if k == 0 || k > SHARDED_HEAD_MAX_K {
            candle_core::bail!(
                "sharded_vocab_topk_packed expects k in 1..={SHARDED_HEAD_MAX_K}, got {k}"
            );
        }
        let device = local_logits.device();
        let logits_2d = local_logits.reshape((rows, local_vocab))?.contiguous()?;
        let part_scratch =
            unsafe { Tensor::empty((rows, TOPK_SPLITS, 2 * k), DType::F32, device)? };
        match all_reduce {
            Some((ar, rank, world_size)) if world_size > 1 => {
                let rank_buf = Tensor::zeros((rows, world_size, 2 * k), DType::F32, device)?;
                let status = unsafe {
                    ffi::mistralrs_v100_local_vocab_topk(
                        dev_ptr(&logits_2d)? as *const c_void,
                        dev_ptr(&part_scratch)? as *mut f32,
                        dev_ptr(&rank_buf)? as *mut f32,
                        rows as i32,
                        local_vocab as i32,
                        k as i32,
                        vocab_offset,
                        world_size as i32,
                        rank as i32,
                        dtype_code(logits_2d.dtype())?,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_local_vocab_topk")?;
                let gathered = ar.sum_all_reduce(&rank_buf)?.contiguous()?;
                let out = unsafe { Tensor::empty((rows, 2 * k), DType::F32, device)? };
                mistralrs_quant::v100_retain_capture_tensors([
                    &logits_2d,
                    &part_scratch,
                    &rank_buf,
                    &gathered,
                    &out,
                ])?;
                let status = unsafe {
                    ffi::mistralrs_v100_merge_sharded_topk(
                        dev_ptr(&gathered)? as *const f32,
                        dev_ptr(&out)? as *mut f32,
                        rows as i32,
                        world_size as i32,
                        k as i32,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_merge_sharded_topk")?;
                Ok(out)
            }
            _ => {
                let out = unsafe { Tensor::empty((rows, 2 * k), DType::F32, device)? };
                mistralrs_quant::v100_retain_capture_tensors([&logits_2d, &part_scratch, &out])?;
                let status = unsafe {
                    ffi::mistralrs_v100_local_vocab_topk(
                        dev_ptr(&logits_2d)? as *const c_void,
                        dev_ptr(&part_scratch)? as *mut f32,
                        dev_ptr(&out)? as *mut f32,
                        rows as i32,
                        local_vocab as i32,
                        k as i32,
                        vocab_offset,
                        1,
                        0,
                        dtype_code(logits_2d.dtype())?,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_local_vocab_topk")?;
                Ok(out)
            }
        }
    }

    pub(crate) fn sharded_vocab_argmax(
        local_logits: &Tensor,
        vocab_offset: u32,
        all_reduce: Option<(&mistralrs_quant::SumAllReduce, usize, usize)>,
    ) -> Result<Tensor> {
        let local_vocab = local_logits.dim(candle_core::D::Minus1)?;
        let rows = local_logits.elem_count() / local_vocab.max(1);
        let device = local_logits.device();
        let logits_2d = local_logits.reshape((rows, local_vocab))?.contiguous()?;
        let part_scratch = unsafe { Tensor::empty((rows, ARGMAX_SPLITS, 2), DType::F32, device)? };
        match all_reduce {
            Some((ar, rank, world_size)) if world_size > 1 => {
                let rank_buf = Tensor::zeros((rows, world_size, 2), DType::F32, device)?;
                let status = unsafe {
                    ffi::mistralrs_v100_local_vocab_argmax(
                        dev_ptr(&logits_2d)? as *const c_void,
                        dev_ptr(&part_scratch)? as *mut f32,
                        dev_ptr(&rank_buf)? as *mut f32,
                        std::ptr::null_mut(),
                        rows as i32,
                        local_vocab as i32,
                        vocab_offset,
                        world_size as i32,
                        rank as i32,
                        dtype_code(logits_2d.dtype())?,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_local_vocab_argmax")?;
                let gathered = ar.sum_all_reduce(&rank_buf)?.contiguous()?;
                let out_ids = unsafe { Tensor::empty(rows, DType::U32, device)? };
                mistralrs_quant::v100_retain_capture_tensors([
                    &logits_2d,
                    &part_scratch,
                    &rank_buf,
                    &gathered,
                    &out_ids,
                ])?;
                let status = unsafe {
                    ffi::mistralrs_v100_merge_sharded_argmax(
                        dev_ptr(&gathered)? as *const f32,
                        dev_ptr(&out_ids)? as *mut u32,
                        rows as i32,
                        world_size as i32,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_merge_sharded_argmax")?;
                Ok(out_ids)
            }
            _ => {
                let out_ids = unsafe { Tensor::empty(rows, DType::U32, device)? };
                mistralrs_quant::v100_retain_capture_tensors([
                    &logits_2d,
                    &part_scratch,
                    &out_ids,
                ])?;
                let status = unsafe {
                    ffi::mistralrs_v100_local_vocab_argmax(
                        dev_ptr(&logits_2d)? as *const c_void,
                        dev_ptr(&part_scratch)? as *mut f32,
                        std::ptr::null_mut(),
                        dev_ptr(&out_ids)? as *mut u32,
                        rows as i32,
                        local_vocab as i32,
                        vocab_offset,
                        1,
                        0,
                        dtype_code(logits_2d.dtype())?,
                        stream_id(device)?,
                    )
                };
                check(status, "mistralrs_v100_local_vocab_argmax")?;
                Ok(out_ids)
            }
        }
    }

    pub(crate) struct MtpRankedStepArgs<'a> {
        pub ranked_packed: &'a Tensor,
        pub row_params: &'a Tensor,
        pub step_uniforms: &'a Tensor,
        pub out_next_tokens: &'a Tensor,
        pub out_all_drafts: &'a Tensor,
        pub out_cand_ids: &'a Tensor,
        pub out_cand_probs: &'a Tensor,
        pub step: usize,
    }

    pub(crate) fn sample_mtp_ranked_step(args: MtpRankedStepArgs<'_>) -> Result<()> {
        let (batch_size, packed_cols) = args.ranked_packed.dims2()?;
        if !packed_cols.is_multiple_of(2) || packed_cols == 0 {
            candle_core::bail!("ranked_packed cols {packed_cols} must be even and non-zero");
        }
        let width = packed_cols / 2;
        let (draft_b, n_predict) = args.out_all_drafts.dims2()?;
        if draft_b != batch_size
            || args.row_params.dims() != [batch_size, 4]
            || args.step_uniforms.dims() != [batch_size]
            || args.out_next_tokens.elem_count() != batch_size
            || args.out_cand_ids.dims() != [batch_size, n_predict, width]
            || args.out_cand_probs.dims() != [batch_size, n_predict, width]
            || args.step >= n_predict
        {
            candle_core::bail!("MTP ranked step tensor shapes do not agree");
        }
        let device = args.ranked_packed.device();
        let ranked = args.ranked_packed.contiguous()?;
        let params = args.row_params.contiguous()?;
        let uniforms = args.step_uniforms.contiguous()?;
        mistralrs_quant::v100_retain_capture_tensors([
            &ranked,
            &params,
            &uniforms,
            args.out_next_tokens,
            args.out_all_drafts,
            args.out_cand_ids,
            args.out_cand_probs,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_sample_mtp_ranked_step(
                dev_ptr(&ranked)? as *const f32,
                dev_ptr(&params)? as *const f32,
                dev_ptr(&uniforms)? as *const f32,
                dev_ptr(args.out_next_tokens)? as *mut u32,
                dev_ptr(args.out_all_drafts)? as *mut u32,
                dev_ptr(args.out_cand_ids)? as *mut u32,
                dev_ptr(args.out_cand_probs)? as *mut f32,
                batch_size as i32,
                width as i32,
                n_predict as i32,
                args.step as i32,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_sample_mtp_ranked_step")
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::layers::{Qwen3VLRotaryEmbedding, YarnRopeConfig};

        fn host_mrope_ref(
            pos: &[f32],
            inv_freq: &[f32],
            batch: usize,
            seq_len: usize,
            sec_h: usize,
            sec_w: usize,
            attn_factor: f32,
        ) -> (Vec<f32>, Vec<f32>) {
            let n_tokens = batch * seq_len;
            let half_dim = inv_freq.len();
            let mut cos = Vec::with_capacity(n_tokens * half_dim);
            let mut sin = Vec::with_capacity(n_tokens * half_dim);
            for tok in 0..n_tokens {
                for (d, &inv) in inv_freq.iter().enumerate() {
                    let plane = match (d % 3, d / 3) {
                        (1, g) if g < sec_h => 1,
                        (2, g) if g < sec_w => 2,
                        _ => 0,
                    };
                    let theta = (pos[plane * n_tokens + tok] as f64) * (inv as f64);
                    cos.push((theta.cos() as f32) * attn_factor);
                    sin.push((theta.sin() as f32) * attn_factor);
                }
            }
            (cos, sin)
        }

        #[test]
        fn mrope_sincos_matches_reference_and_yarn() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            let head_dim = 128usize;
            let half_dim = head_dim / 2;
            let batch = 3usize;
            let seq_len = 5usize;
            let n_tokens = batch * seq_len;
            let section = [11usize, 11, 42];
            let pos_u32: Vec<u32> = (0..3 * n_tokens)
                .map(|i| ((i * 97) % 16_384) as u32)
                .collect();
            let pos_f32: Vec<f32> = pos_u32.iter().map(|&v| v as f32).collect();
            let inv_vec: Vec<f32> = (0..head_dim)
                .step_by(2)
                .map(|i| 1.0 / 10_000_000.0f32.powf(i as f32 / head_dim as f32))
                .collect();
            let inv_t = Tensor::from_vec(inv_vec.clone(), (half_dim,), &device)?;
            let pos_u32_t = Tensor::from_vec(pos_u32.clone(), (3, batch, seq_len), &device)?;
            let pos_f32_t = Tensor::from_vec(pos_f32.clone(), (3, batch, seq_len), &device)?;
            let pos_i64_t = Tensor::from_vec(
                pos_u32.iter().map(|&v| v as i64).collect::<Vec<_>>(),
                (3, batch, seq_len),
                &device,
            )?;

            let rope =
                Qwen3VLRotaryEmbedding::new(10_000_000.0, head_dim, &device, section.to_vec())?;
            for (pos_t, dt, tol) in [
                (&pos_f32_t, DType::F32, 2e-5f32),
                (&pos_i64_t, DType::F16, 2e-3f32),
                (&pos_u32_t, DType::F16, 2e-3f32),
            ] {
                let (ref_cos, ref_sin) = host_mrope_ref(
                    &pos_f32, &inv_vec, batch, seq_len, section[1], section[2], 1.0,
                );
                let (cos_t, sin_t) = rope.compute_cos_sin(pos_t, dt)?;
                assert_eq!(cos_t.dims(), &[batch, seq_len, half_dim]);
                assert_eq!(sin_t.dims(), &[batch, seq_len, half_dim]);
                let got_cos = cos_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let got_sin = sin_t
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (i, ((&gc, &rc), (&gs, &rs))) in got_cos
                    .iter()
                    .zip(&ref_cos)
                    .zip(got_sin.iter().zip(&ref_sin))
                    .enumerate()
                {
                    assert!(
                        (gc - rc).abs() <= tol && (gs - rs).abs() <= tol,
                        "idx {i} dt={dt:?}: cos=({gc},{rc}) sin=({gs},{rs})"
                    );
                }
            }

            let yarn = Qwen3VLRotaryEmbedding::new_yarn(
                &YarnRopeConfig {
                    base: 10_000_000.0,
                    head_dim,
                    max_position_embeddings: 1_000_000,
                    original_max_position_embeddings: 262_144,
                    factor: 4.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    mscale: 1.0,
                    mscale_all_dim: 0.0,
                    attention_factor: Some(1.15),
                },
                &device,
                section.to_vec(),
            )?;
            let (yarn_cos, yarn_sin) = yarn.compute_cos_sin(&pos_f32_t, DType::F32)?;
            assert_eq!(yarn_cos.dims(), &[batch, seq_len, half_dim]);
            assert_eq!(yarn_sin.dims(), &[batch, seq_len, half_dim]);

            let (ref_cos, ref_sin) = host_mrope_ref(
                &pos_f32, &inv_vec, batch, seq_len, section[1], section[2], 1.15,
            );
            let (cos_scaled, sin_scaled) =
                qwen3_vl_mrope_sincos(&pos_f32_t, &inv_t, section, 1.15, DType::F32)?
                    .expect("v100 mrope sincos active");
            let got_cos = cos_scaled.flatten_all()?.to_vec1::<f32>()?;
            let got_sin = sin_scaled.flatten_all()?.to_vec1::<f32>()?;
            for (i, ((&gc, &rc), (&gs, &rs))) in got_cos
                .iter()
                .zip(&ref_cos)
                .zip(got_sin.iter().zip(&ref_sin))
                .enumerate()
            {
                assert!(
                    (gc - rc).abs() <= 2e-5 && (gs - rs).abs() <= 2e-5,
                    "scaled idx {i}: cos=({gc},{rc}) sin=({gs},{rs})"
                );
            }
            Ok(())
        }

        #[test]
        fn spec_cursors_advance_inline_matches_device_kernel() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            let cap = 12usize;
            let slots = [3u32, 1, 3, u32::MAX, 7];
            let keeps = [2u32, 4, 1, 3, 5];

            let gdn_ref = Tensor::from_vec(vec![1u32; cap], cap, &device)?;
            let gdn_inl = gdn_ref.copy()?;
            let mut meta_init = vec![0.0f32; cap * 33];
            for s in 0..cap {
                meta_init[s * 33 + 32] = (s % 32) as f32;
            }
            let meta_ref = Tensor::from_vec(meta_init.clone(), (cap, 33), &device)?;
            let meta_inl = Tensor::from_vec(meta_init, (cap, 33), &device)?;
            let qsa_ref = Tensor::zeros((cap, 2), DType::U32, &device)?;
            let qsa_inl = Tensor::zeros((cap, 2), DType::U32, &device)?;

            let slots_t = Tensor::from_slice(&slots, slots.len(), &device)?;
            let keeps_t = Tensor::from_slice(&keeps, keeps.len(), &device)?;
            spec_cursors_advance(SpecCursorsAdvanceArgs {
                device: &device,
                slots: &slots_t,
                keep_rows: Some(&keeps_t),
                uniform_keep: 0,
                gdn_cursor: Some((&gdn_ref, 6)),
                ple_hist_meta: Some(&meta_ref),
                qsa_commit_state: Some(&qsa_ref),
            })?;
            spec_cursors_advance_inline(SpecCursorsAdvanceInlineArgs {
                device: &device,
                slots: &slots,
                keep_rows: Some(&keeps),
                uniform_keep: 0,
                gdn_cursor: Some((&gdn_inl, 6)),
                ple_hist_meta: Some(&meta_inl),
                qsa_commit_state: Some(&qsa_inl),
            })?;
            device.synchronize()?;
            assert_eq!(gdn_inl.to_vec1::<u32>()?, gdn_ref.to_vec1::<u32>()?);
            assert_eq!(meta_inl.to_vec2::<f32>()?, meta_ref.to_vec2::<f32>()?);
            assert_eq!(qsa_inl.to_vec2::<u32>()?, qsa_ref.to_vec2::<u32>()?);
            Ok(())
        }
    }
}
