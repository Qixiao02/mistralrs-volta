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
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use candle_core::{DType, Device, DeviceLocation, Result, Tensor};

    use crate::cuda::qwen4_exp::{dev_ptr, Q4PleHashParams, TokenLayout};

    const TOPK_RADIX_SPLITS: usize = 16;
    const TOPK_AR_MAX_ROWS: usize = 128;
    const TOPK_AR_MAX_RANKS: usize = 8;
    const ARGMAX_SPLITS: usize = 16;
    const SHARDED_HEAD_MAX_K: usize = 64;
    const GDN_RING_FP16_ENV: &str = "MISTRALRS_V100_GDN_RING_FP16";
    const GDN_ZERO_SNAP_ENV: &str = "MISTRALRS_V100_GDN_ZERO_SNAP";
    const GDN_HEAD_DIM: usize = 128;
    const GDN_MAX_ROWS: usize = 8;
    const GDN_FUSED_MAX_V_SPLITS: usize = 8;
    const GDN_L2_SYNC_MAX_HEADS: usize = 256;

    const DTYPE_F16: i32 = 0;
    const DTYPE_BF16: i32 = 1;
    const DTYPE_F32: i32 = 2;

    const POS_DTYPE_F32: i32 = 0;
    const POS_DTYPE_I64: i32 = 1;
    const POS_DTYPE_U32: i32 = 2;

    pub(crate) const SPEC_CURSORS_INLINE_MAX: usize = 16;

    #[repr(C)]
    #[derive(Default)]
    struct GatherLayout {
        counters: i64,
        globals: i64,
        packets: i64,
        wide: i64,
        slot_elems: i32,
        wide_elems: i32,
        max_ctas: i32,
        max_globals: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GdnReplayLayerDesc {
        rec_ring: u64,
        saved_k: u64,
        saved_v: u64,
        saved_gb: u64,
        num_k_heads: i32,
        num_v_heads: i32,
        max_rows: i32,
        tiled_v_heads: i32,
    }

    const _: () = assert!(std::mem::size_of::<GdnReplayLayerDesc>() == 48);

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
                fp16_ring: i32,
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
            pub(super) fn mistralrs_v100_gdn_fast_ring_step_fused(
                mixed_qkv: *const c_void,
                conv_weight: *const c_void,
                conv_ring: *mut c_void,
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
                saved_k: *mut c_void,
                saved_v: *mut c_void,
                saved_gb: *mut f32,
                l2_sum_sq: *mut f32,
                l2_arrived: *mut u32,
                l2_epoch: *mut u32,
                batch_size: i32,
                rows: i32,
                conv_dim: i32,
                conv_width: i32,
                num_k_heads: i32,
                num_v_heads: i32,
                ring_lanes: i32,
                stash_max_rows: i32,
                tiled_v_heads: i32,
                sigmoid_gate: i32,
                fp16_ring: i32,
                zero_snap: i32,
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
            pub(super) fn mistralrs_v100_gdn_fast_ring_replay_batch_inline(
                layers_desc: *const c_void,
                num_layers: i32,
                max_v_heads: i32,
                ring_cursor: *const u32,
                ring_lanes: i32,
                host_slots: *const u32,
                host_keep_rows: *const u32,
                n_rows: i32,
                written_rows: u32,
                fp16_ring: i32,
                dtype: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_gdn_fast_ring_replay_batch_device(
                layers_desc: *const c_void,
                num_layers: i32,
                max_v_heads: i32,
                ring_cursor: *const u32,
                ring_lanes: i32,
                slots: *const u32,
                keep_rows: *const u32,
                n_rows: i32,
                written_rows: u32,
                fp16_ring: i32,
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
                fp16_ring: i32,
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
            pub(super) fn mistralrs_v100_push_gather_layout(
                world: i32,
                layout: *mut super::GatherLayout,
            );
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
            pub(super) fn mistralrs_v100_sharded_vocab_topk_p2p(
                logits: *const c_void,
                part_scratch: *mut f32,
                out_packed: *mut f32,
                rows: i32,
                local_vocab: i32,
                k: i32,
                vocab_offset: u32,
                bases: *const u64,
                rank: i32,
                world: i32,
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

    /// Slot-indexed per-layer replay stash (`[cap, max_rows, ...]`) for zero-snapshot GDN verify steps.
    pub(crate) struct GdnZeroSnapStash {
        pub saved_k: Tensor,
        pub saved_v: Tensor,
        pub saved_gb: Tensor,
        pub max_rows: usize,
    }

    impl GdnZeroSnapStash {
        pub(crate) fn new(
            cap: usize,
            max_rows: usize,
            num_k_heads: usize,
            num_v_heads: usize,
            dtype: DType,
            device: &Device,
        ) -> Result<Self> {
            let _ = gdn_l2_sync_ptrs(device, stream_id(device)?)?;
            Ok(Self {
                saved_k: Tensor::zeros((cap, max_rows, num_k_heads, GDN_HEAD_DIM), dtype, device)?,
                saved_v: Tensor::zeros((cap, max_rows, num_v_heads, GDN_HEAD_DIM), dtype, device)?,
                saved_gb: Tensor::zeros((cap, max_rows, num_v_heads, 2), DType::F32, device)?,
                max_rows,
            })
        }

        pub(crate) fn grow(&mut self, delta: usize) -> Result<()> {
            if delta == 0 {
                return Ok(());
            }
            let grow_dim0 = |t: &Tensor| -> Result<Tensor> {
                let mut dims = t.dims().to_vec();
                dims[0] = delta;
                let extra = Tensor::zeros(dims, t.dtype(), t.device())?;
                Tensor::cat(&[t, &extra], 0)
            };
            self.saved_k = grow_dim0(&self.saved_k)?;
            self.saved_v = grow_dim0(&self.saved_v)?;
            self.saved_gb = grow_dim0(&self.saved_gb)?;
            Ok(())
        }
    }

    pub(crate) struct GdnReplayLayerSpec<'a> {
        pub rec_ring: &'a Tensor,
        pub stash: &'a GdnZeroSnapStash,
        pub num_k_heads: usize,
        pub num_v_heads: usize,
        pub tiled_v_heads: bool,
    }

    /// Fixed device descriptor table enabling 1-launch replay across all GDN layers on partial accept.
    pub(crate) struct GdnReplayBatchTable {
        desc_gpu: Tensor,
        num_layers: usize,
        max_v_heads: usize,
        dtype: DType,
    }

    impl GdnReplayBatchTable {
        pub(crate) fn new(
            layers: &[GdnReplayLayerSpec<'_>],
            dtype: DType,
            device: &Device,
        ) -> Result<Self> {
            let _ = gdn_l2_sync_ptrs(device, stream_id(device)?)?;
            let desc_size = std::mem::size_of::<GdnReplayLayerDesc>();
            let mut bytes = Vec::with_capacity(layers.len() * desc_size);
            let mut max_v_heads = 0usize;
            for spec in layers {
                max_v_heads = max_v_heads.max(spec.num_v_heads);
                let d = GdnReplayLayerDesc {
                    rec_ring: dev_ptr(spec.rec_ring)?,
                    saved_k: dev_ptr(&spec.stash.saved_k)?,
                    saved_v: dev_ptr(&spec.stash.saved_v)?,
                    saved_gb: dev_ptr(&spec.stash.saved_gb)?,
                    num_k_heads: spec.num_k_heads as i32,
                    num_v_heads: spec.num_v_heads as i32,
                    max_rows: spec.stash.max_rows as i32,
                    tiled_v_heads: i32::from(spec.tiled_v_heads),
                };
                bytes.extend_from_slice(&d.rec_ring.to_le_bytes());
                bytes.extend_from_slice(&d.saved_k.to_le_bytes());
                bytes.extend_from_slice(&d.saved_v.to_le_bytes());
                bytes.extend_from_slice(&d.saved_gb.to_le_bytes());
                bytes.extend_from_slice(&d.num_k_heads.to_le_bytes());
                bytes.extend_from_slice(&d.num_v_heads.to_le_bytes());
                bytes.extend_from_slice(&d.max_rows.to_le_bytes());
                bytes.extend_from_slice(&d.tiled_v_heads.to_le_bytes());
            }
            let desc_gpu = if bytes.is_empty() {
                Tensor::zeros((1,), DType::U8, device)?
            } else {
                let len = bytes.len();
                Tensor::from_vec(bytes, (len,), device)?
            };
            Ok(Self {
                desc_gpu,
                num_layers: layers.len(),
                max_v_heads,
                dtype,
            })
        }
    }

    fn is_capturing(device: &Device) -> bool {
        let Device::Cuda(cuda) = device else {
            return false;
        };
        let status = unsafe {
            candle_core::cuda::cudarc::driver::result::stream::is_capturing(
                cuda.cuda_stream().cu_stream(),
            )
        };
        !matches!(
            status,
            Ok(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        )
    }

    struct GdnL2SyncBuf {
        sum_sq: Tensor,
        arrived: Tensor,
        epoch: Tensor,
    }

    fn gdn_l2_sync_ptrs(
        device: &Device,
        stream: i64,
    ) -> Result<Option<(*mut f32, *mut u32, *mut u32)>> {
        static CACHE: OnceLock<Mutex<HashMap<(DeviceLocation, i64), GdnL2SyncBuf>>> =
            OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().expect("gdn l2 sync cache poisoned");
        let buf = match guard.entry((device.location(), stream)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                // Never allocate or cache capture-only tensors inside graph capture.
                if is_capturing(device) {
                    return Ok(None);
                }
                let sum_sq = Tensor::zeros(
                    (
                        2,
                        GDN_L2_SYNC_MAX_HEADS,
                        GDN_MAX_ROWS,
                        GDN_FUSED_MAX_V_SPLITS,
                    ),
                    DType::F32,
                    device,
                )?;
                let arrived = Tensor::zeros((2, GDN_L2_SYNC_MAX_HEADS), DType::U32, device)?;
                let epoch = Tensor::zeros((GDN_L2_SYNC_MAX_HEADS,), DType::U32, device)?;
                e.insert(GdnL2SyncBuf {
                    sum_sq,
                    arrived,
                    epoch,
                })
            }
        };
        Ok(Some((
            dev_ptr(&buf.sum_sq)? as *mut f32,
            dev_ptr(&buf.arrived)? as *mut u32,
            dev_ptr(&buf.epoch)? as *mut u32,
        )))
    }

    pub(crate) fn prewarm_gdn_l2_sync(device: &Device) -> Result<()> {
        if !device.is_cuda() || is_capturing(device) {
            return Ok(());
        }
        let _ = gdn_l2_sync_ptrs(device, stream_id(device)?)?;
        Ok(())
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
        pub zero_snap_stash: Option<&'a GdnZeroSnapStash>,
    }

    pub(crate) fn gdn_ring_fp16_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| !std::env::var(GDN_RING_FP16_ENV).is_ok_and(|v| v == "0"))
    }

    pub(crate) fn gdn_zero_snap_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            !matches!(
                std::env::var(GDN_ZERO_SNAP_ENV).ok().as_deref(),
                Some("0") | Some("false") | Some("off")
            )
        })
    }

    pub(crate) fn gdn_fast_ring_step(args: GdnFastRingStepArgs<'_>) -> Result<Tensor> {
        gdn_fast_ring_step_with_mode(args, gdn_ring_fp16_enabled(), gdn_zero_snap_enabled())
    }

    pub(crate) fn gdn_fast_ring_step_with_mode(
        args: GdnFastRingStepArgs<'_>,
        fp16_ring: bool,
        zero_snap: bool,
    ) -> Result<Tensor> {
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
        let value_dim = args.num_v_heads * GDN_HEAD_DIM;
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
        let stream = stream_id(device)?;
        let out = unsafe { Tensor::empty((batch_size, rows, value_dim), dtype, device)? };
        if batch_size * args.num_v_heads <= GDN_L2_SYNC_MAX_HEADS && args.ring_lanes > rows {
            if let Some((l2_sum_sq, l2_arrived, l2_epoch)) = gdn_l2_sync_ptrs(device, stream)? {
                let use_stash = args
                    .zero_snap_stash
                    .filter(|s| zero_snap && rows > 1 && s.max_rows >= rows);
                let (saved_k_ptr, saved_v_ptr, saved_gb_ptr, stash_max_rows) = match use_stash {
                    Some(s) => {
                        mistralrs_quant::v100_retain_capture_tensors([
                            &conv_w,
                            &slots,
                            &qkv,
                            &b_t,
                            &a_t,
                            &z_t,
                            &out,
                            &s.saved_k,
                            &s.saved_v,
                            &s.saved_gb,
                        ])?;
                        (
                            dev_ptr(&s.saved_k)? as *mut c_void,
                            dev_ptr(&s.saved_v)? as *mut c_void,
                            dev_ptr(&s.saved_gb)? as *mut f32,
                            s.max_rows as i32,
                        )
                    }
                    None => {
                        mistralrs_quant::v100_retain_capture_tensors([
                            &conv_w, &slots, &qkv, &b_t, &a_t, &z_t, &out,
                        ])?;
                        (
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            0,
                        )
                    }
                };
                let status = unsafe {
                    ffi::mistralrs_v100_gdn_fast_ring_step_fused(
                        dev_ptr(&qkv)? as *const c_void,
                        dev_ptr(&conv_w)? as *const c_void,
                        dev_ptr(args.conv_ring)? as *mut c_void,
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
                        saved_k_ptr,
                        saved_v_ptr,
                        saved_gb_ptr,
                        l2_sum_sq,
                        l2_arrived,
                        l2_epoch,
                        batch_size as i32,
                        rows as i32,
                        conv_dim as i32,
                        conv_width as i32,
                        args.num_k_heads as i32,
                        args.num_v_heads as i32,
                        args.ring_lanes as i32,
                        stash_max_rows,
                        i32::from(args.tiled_v_heads),
                        i32::from(args.sigmoid_gate),
                        i32::from(fp16_ring),
                        i32::from(use_stash.is_some()),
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
                        stream,
                    )
                };
                check(status, "mistralrs_v100_gdn_fast_ring_step_fused")?;
                return Ok(out);
            }
        }
        let (convolved, o_tmp) = unsafe {
            (
                Tensor::empty((batch_size, rows, conv_dim), dtype, device)?,
                Tensor::empty((batch_size, rows, value_dim), DType::F32, device)?,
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
                i32::from(fp16_ring),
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
                stream,
            )
        };
        check(status, "mistralrs_v100_gdn_fast_ring_step")?;
        Ok(out)
    }

    pub(crate) fn replay_gdn_fast_ring_batch_inline(
        table: &GdnReplayBatchTable,
        ring_cursor: &Tensor,
        ring_lanes: usize,
        slots: &[u32],
        keep_rows: &[u32],
        written_rows: u32,
    ) -> Result<()> {
        replay_gdn_fast_ring_batch_inline_with_mode(
            table,
            ring_cursor,
            ring_lanes,
            slots,
            keep_rows,
            written_rows,
            gdn_ring_fp16_enabled(),
        )
    }

    pub(crate) fn replay_gdn_fast_ring_batch_inline_with_mode(
        table: &GdnReplayBatchTable,
        ring_cursor: &Tensor,
        ring_lanes: usize,
        slots: &[u32],
        keep_rows: &[u32],
        written_rows: u32,
        fp16_ring: bool,
    ) -> Result<()> {
        if table.num_layers == 0 || slots.is_empty() {
            return Ok(());
        }
        if keep_rows.len() != slots.len() {
            candle_core::bail!(
                "GDN batch replay keep_rows length {} != slots length {}",
                keep_rows.len(),
                slots.len()
            );
        }
        // Full accept (keep >= written_rows) already has the final state in rec_ring; skip launch.
        let needs_replay = slots.iter().zip(keep_rows).any(|(&slot, &keep)| {
            slot != u32::MAX && keep > 0 && (written_rows == 0 || keep < written_rows)
        });
        if !needs_replay {
            return Ok(());
        }
        let device = ring_cursor.device();
        if slots.len() > SPEC_CURSORS_INLINE_MAX {
            let slots_gpu = Tensor::from_slice(slots, (slots.len(),), device)?;
            let keep_gpu = Tensor::from_slice(keep_rows, (keep_rows.len(),), device)?;
            return replay_gdn_fast_ring_batch_device_with_mode(
                table,
                ring_cursor,
                ring_lanes,
                &slots_gpu,
                &keep_gpu,
                written_rows,
                fp16_ring,
            );
        }
        mistralrs_quant::v100_retain_capture_tensors([&table.desc_gpu, ring_cursor])?;
        let status = unsafe {
            ffi::mistralrs_v100_gdn_fast_ring_replay_batch_inline(
                dev_ptr(&table.desc_gpu)? as *const c_void,
                table.num_layers as i32,
                table.max_v_heads as i32,
                dev_ptr(ring_cursor)? as *const u32,
                ring_lanes as i32,
                slots.as_ptr(),
                keep_rows.as_ptr(),
                slots.len() as i32,
                written_rows,
                i32::from(fp16_ring),
                dtype_code(table.dtype)?,
                stream_id(device)?,
            )
        };
        check(status, "mistralrs_v100_gdn_fast_ring_replay_batch_inline")
    }

    pub(crate) fn replay_gdn_fast_ring_batch_device(
        table: &GdnReplayBatchTable,
        ring_cursor: &Tensor,
        ring_lanes: usize,
        slots: &Tensor,
        keep_rows: &Tensor,
        written_rows: u32,
    ) -> Result<()> {
        replay_gdn_fast_ring_batch_device_with_mode(
            table,
            ring_cursor,
            ring_lanes,
            slots,
            keep_rows,
            written_rows,
            gdn_ring_fp16_enabled(),
        )
    }

    pub(crate) fn replay_gdn_fast_ring_batch_device_with_mode(
        table: &GdnReplayBatchTable,
        ring_cursor: &Tensor,
        ring_lanes: usize,
        slots: &Tensor,
        keep_rows: &Tensor,
        written_rows: u32,
        fp16_ring: bool,
    ) -> Result<()> {
        let n_rows = slots.elem_count();
        if table.num_layers == 0 || n_rows == 0 {
            return Ok(());
        }
        if keep_rows.elem_count() != n_rows {
            candle_core::bail!(
                "GDN device batch replay keep_rows length {} != slots length {n_rows}",
                keep_rows.elem_count()
            );
        }
        let slots_u = int32_contiguous(slots)?;
        let keep_u = int32_contiguous(keep_rows)?;
        mistralrs_quant::v100_retain_capture_tensors([
            &table.desc_gpu,
            ring_cursor,
            &slots_u,
            &keep_u,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_gdn_fast_ring_replay_batch_device(
                dev_ptr(&table.desc_gpu)? as *const c_void,
                table.num_layers as i32,
                table.max_v_heads as i32,
                dev_ptr(ring_cursor)? as *const u32,
                ring_lanes as i32,
                dev_ptr(&slots_u)? as *const u32,
                dev_ptr(&keep_u)? as *const u32,
                n_rows as i32,
                written_rows,
                i32::from(fp16_ring),
                dtype_code(table.dtype)?,
                stream_id(ring_cursor.device())?,
            )
        };
        check(status, "mistralrs_v100_gdn_fast_ring_replay_batch_device")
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
        gdn_fast_ring_sync_with_mode(args, gdn_ring_fp16_enabled())
    }

    pub(crate) fn gdn_fast_ring_sync_with_mode(
        args: GdnFastRingSyncArgs<'_>,
        fp16_ring: bool,
    ) -> Result<()> {
        let n_slots = args.slots.elem_count();
        if n_slots == 0 {
            return Ok(());
        }
        let device = args.pool_conv.device();
        let stream = stream_id(device)?;
        // Pre-warm the stream-keyed L2 sync workspace ahead of any CUDA graph capture.
        let _ = gdn_l2_sync_ptrs(device, stream)?;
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
                i32::from(fp16_ring),
                dtype_code(args.pool_conv.dtype())?,
                stream,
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

    fn topk_peer_bases(peers: &mistralrs_quant::V100GatherPeers) -> [u64; TOPK_AR_MAX_RANKS] {
        let mut layout = GatherLayout::default();
        unsafe { ffi::mistralrs_v100_push_gather_layout(peers.world, &mut layout) };
        let mut bases = [0u64; TOPK_AR_MAX_RANKS];
        let world = (peers.world as usize).min(TOPK_AR_MAX_RANKS);
        for (r, slot) in bases.iter_mut().enumerate().take(world) {
            *slot = peers.packets[r] - layout.packets as u64;
        }
        bases
    }

    pub(crate) fn sharded_vocab_topk_packed(
        local_logits: &Tensor,
        k: usize,
        vocab_offset: u32,
        all_reduce: Option<(&mistralrs_quant::SumAllReduce, usize, usize)>,
    ) -> Result<Tensor> {
        sharded_vocab_topk_packed_with_peers(local_logits, k, vocab_offset, all_reduce, None)
    }

    pub(crate) fn sharded_vocab_topk_packed_with_peers(
        local_logits: &Tensor,
        k: usize,
        vocab_offset: u32,
        all_reduce: Option<(&mistralrs_quant::SumAllReduce, usize, usize)>,
        peers: Option<&mistralrs_quant::V100GatherPeers>,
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
            unsafe { Tensor::empty((rows, TOPK_RADIX_SPLITS, 2 * k), DType::F32, device)? };
        match all_reduce {
            Some((ar, rank, world_size)) if world_size > 1 => {
                if let Some(p) = peers.filter(|p| {
                    rows <= TOPK_AR_MAX_ROWS
                        && (2..=TOPK_AR_MAX_RANKS).contains(&world_size)
                        && p.world as usize == world_size
                        && p.rank as usize == rank
                }) {
                    let bases = topk_peer_bases(p);
                    let out = unsafe { Tensor::empty((rows, 2 * k), DType::F32, device)? };
                    mistralrs_quant::v100_retain_capture_tensors([
                        &logits_2d,
                        &part_scratch,
                        &out,
                    ])?;
                    let status = unsafe {
                        ffi::mistralrs_v100_sharded_vocab_topk_p2p(
                            dev_ptr(&logits_2d)? as *const c_void,
                            dev_ptr(&part_scratch)? as *mut f32,
                            dev_ptr(&out)? as *mut f32,
                            rows as i32,
                            local_vocab as i32,
                            k as i32,
                            vocab_offset,
                            bases.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            dtype_code(logits_2d.dtype())?,
                            stream_id(device)?,
                        )
                    };
                    check(status, "mistralrs_v100_sharded_vocab_topk_p2p")?;
                    return Ok(out);
                }
                // Safety: merge_radix_topk_kernel writes dst_rank and zeros all other rank slices.
                let rank_buf =
                    unsafe { Tensor::empty((rows, world_size, 2 * k), DType::F32, device)? };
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
                // Safety: reduce_argmax_splits_kernel writes dst_rank and zeros all other rank slices.
                let rank_buf = unsafe { Tensor::empty((rows, world_size, 2), DType::F32, device)? };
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

        fn rel_l2_slice(got: &[f32], want: &[f32]) -> f32 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&a, &b) in got.iter().zip(want) {
                let d = (a - b) as f64;
                num += d * d;
                den += (b as f64) * (b as f64);
            }
            (num.sqrt() / den.sqrt().max(1e-12)) as f32
        }

        fn cpu_sigmoid(x: f32) -> f32 {
            1.0 / (1.0 + (-x).exp())
        }

        fn cpu_silu(x: f32) -> f32 {
            x * cpu_sigmoid(x)
        }

        fn cpu_softplus(x: f32) -> f32 {
            if x > 20.0 {
                x
            } else {
                x.exp().ln_1p()
            }
        }

        #[test]
        fn gdn_fast_ring_vsplit8_fused_norm_and_fp16_parity() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            const CAP: usize = 3;
            const LANES: usize = 9;
            const NK: usize = 2;
            const NV: usize = 8;
            const D: usize = 128;
            const CW: usize = 4;
            const ROWS: usize = 8;
            const KEY_DIM: usize = NK * D;
            const VAL_DIM: usize = NV * D;
            const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM;
            const EPS: f32 = 1e-6;

            let det_f32 = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = ((i.wrapping_mul(1103515245).wrapping_add(seed * 12345)) & 0xffff)
                            as f32
                            / 32768.0
                            - 1.0;
                        x * scale
                    })
                    .collect()
            };

            let conv_w_f32 = det_f32(CONV_DIM * CW, 1, 0.25);
            let a_log_f32 = det_f32(NV, 2, 0.5)
                .into_iter()
                .map(|v| v - 1.5)
                .collect::<Vec<_>>();
            let dt_bias_f32 = det_f32(NV, 3, 0.3);
            let norm_w_f32 = det_f32(D, 4, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let init_conv_f32 = det_f32(CONV_DIM * CW, 5, 0.2);
            let init_rec_f32 = det_f32(NV * D * D, 6, 0.15);

            let conv_w_gpu =
                Tensor::from_vec(conv_w_f32, (CONV_DIM, CW), &device)?.to_dtype(DType::F16)?;
            let conv_w_f32 = conv_w_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let a_log_gpu = Tensor::from_vec(a_log_f32.clone(), (NV,), &device)?;
            let dt_bias_gpu = Tensor::from_vec(dt_bias_f32.clone(), (NV,), &device)?;
            let norm_w_gpu = Tensor::from_vec(norm_w_f32, (D,), &device)?.to_dtype(DType::F16)?;
            let norm_w_f32 = norm_w_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let init_conv_f32 = Tensor::from_vec(init_conv_f32, (CONV_DIM, CW), &device)?
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let keep_seq = [3u32, 5, 2, 4];
            let round_f16 = |v: Vec<f32>, shape: &[usize]| -> Result<Vec<f32>> {
                Tensor::from_vec(v, shape, &device)?
                    .to_dtype(DType::F16)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let step_inputs: Vec<_> = (0..keep_seq.len())
                .map(|st| -> Result<_> {
                    let qkv = round_f16(
                        det_f32(2 * ROWS * CONV_DIM, 10 + st * 4, 0.5),
                        &[2, ROWS, CONV_DIM],
                    )?;
                    let bg = round_f16(det_f32(2 * ROWS * NV, 11 + st * 4, 0.6), &[2, ROWS, NV])?;
                    let ag = round_f16(det_f32(2 * ROWS * NV, 12 + st * 4, 0.6), &[2, ROWS, NV])?;
                    let zg = round_f16(
                        det_f32(2 * ROWS * VAL_DIM, 13 + st * 4, 0.8),
                        &[2, ROWS, VAL_DIM],
                    )?;
                    Ok((qkv, bg, ag, zg))
                })
                .collect::<Result<Vec<_>>>()?;

            // Pure FP32 CPU reference over live slot 1 (batch index 0) across 4 multi-step verify rounds.
            let mut ref_conv = init_conv_f32.clone();
            let mut ref_rec = init_rec_f32.clone();
            let mut ref_step_outs = Vec::new();
            for (st, &keep) in keep_seq.iter().enumerate() {
                let (qkv, bg, ag, zg) = &step_inputs[st];
                let mut conv_snaps = vec![vec![0.0f32; CONV_DIM * CW]; ROWS];
                let mut rec_snaps = vec![vec![0.0f32; NV * D * D]; ROWS];
                let mut conv_cur = ref_conv.clone();
                let mut rec_cur = ref_rec.clone();
                let mut step_out = vec![0.0f32; ROWS * VAL_DIM];
                for t in 0..ROWS {
                    let mut conv_out = vec![0.0f32; CONV_DIM];
                    for ch in 0..CONV_DIM {
                        let base = ch * CW;
                        for i in 0..CW - 1 {
                            conv_cur[base + i] = conv_cur[base + i + 1];
                        }
                        conv_cur[base + CW - 1] = qkv[t * CONV_DIM + ch];
                        let mut acc = 0.0f32;
                        for i in 0..CW {
                            acc += conv_cur[base + i] * conv_w_f32[base + i];
                        }
                        conv_out[ch] = cpu_silu(acc);
                    }
                    conv_snaps[t].clone_from(&conv_cur);
                    for hv in 0..NV {
                        let hk = hv / (NV / NK);
                        let q_slice = &conv_out[hk * D..(hk + 1) * D];
                        let k_slice = &conv_out[KEY_DIM + hk * D..KEY_DIM + (hk + 1) * D];
                        let v_slice = &conv_out[2 * KEY_DIM + hv * D..2 * KEY_DIM + (hv + 1) * D];
                        let q_norm = (q_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let k_norm = (k_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let q_scale = 1.0 / (q_norm * (D as f32).sqrt());
                        let k_scale = 1.0 / k_norm;
                        let decay = (-a_log_f32[hv].exp()
                            * cpu_softplus(ag[t * NV + hv] + dt_bias_f32[hv]))
                        .exp();
                        let beta = cpu_sigmoid(bg[t * NV + hv]);
                        let s_base = hv * D * D;
                        for v in 0..D {
                            let mut m = 0.0f32;
                            for k in 0..D {
                                let idx = s_base + k * D + v;
                                rec_cur[idx] *= decay;
                                m += rec_cur[idx] * (k_slice[k] * k_scale);
                            }
                            let u = beta * (v_slice[v] - m);
                            let mut o_v = 0.0f32;
                            for k in 0..D {
                                let idx = s_base + k * D + v;
                                rec_cur[idx] += (k_slice[k] * k_scale) * u;
                                o_v += rec_cur[idx] * (q_slice[k] * q_scale);
                            }
                            step_out[t * VAL_DIM + hv * D + v] = o_v;
                        }
                        let o_row = &mut step_out[t * VAL_DIM + hv * D..t * VAL_DIM + (hv + 1) * D];
                        let rms = (o_row.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS)
                            .sqrt()
                            .recip();
                        for v in 0..D {
                            let z = zg[t * VAL_DIM + hv * D + v];
                            o_row[v] *= rms * norm_w_f32[v] * cpu_silu(z);
                        }
                    }
                    rec_snaps[t].clone_from(&rec_cur);
                }
                ref_conv = conv_snaps[keep as usize - 1].clone();
                ref_rec = rec_snaps[keep as usize - 1].clone();
                ref_step_outs.push(step_out);
            }

            for (fp16_ring, out_tol, state_tol) in
                [(false, 1.5e-3f32, 1.5e-3f32), (true, 2e-3, 2e-3)]
            {
                let mut pool_conv_host = vec![0.0f32; CAP * CONV_DIM * CW];
                pool_conv_host[CONV_DIM * CW..2 * CONV_DIM * CW].copy_from_slice(&init_conv_f32);
                let mut pool_rec_host = vec![0.0f32; CAP * NV * D * D];
                pool_rec_host[NV * D * D..2 * NV * D * D].copy_from_slice(&init_rec_f32);

                let pool_conv = Tensor::from_vec(pool_conv_host, (CAP, CONV_DIM, CW), &device)?
                    .to_dtype(DType::F16)?;
                let pool_rec = Tensor::from_vec(pool_rec_host, (CAP, NV, D, D), &device)?;
                let conv_ring = Tensor::zeros((CAP, LANES, CONV_DIM, CW), DType::F16, &device)?;
                let rec_ring = Tensor::zeros((CAP, LANES, NV, D, D), DType::F32, &device)?;
                let ring_cursor = Tensor::zeros((CAP,), DType::U32, &device)?;
                let sync_slot = Tensor::from_slice(&[1u32], 1, &device)?;
                gdn_fast_ring_sync_with_mode(
                    GdnFastRingSyncArgs {
                        pool_conv: &pool_conv,
                        conv_ring: &conv_ring,
                        pool_rec: &pool_rec,
                        rec_ring: &rec_ring,
                        ring_cursor: &ring_cursor,
                        slots: &sync_slot,
                        ring_lanes: LANES,
                        to_pool: false,
                    },
                    fp16_ring,
                )?;

                // Batch row 0 = live slot 1, batch row 1 = padding slot -1 (must output exact zeros).
                let active_slots = Tensor::from_slice(&[1i32, -1], 2, &device)?;
                for (st, &keep) in keep_seq.iter().enumerate() {
                    let (qkv, bg, ag, zg) = &step_inputs[st];
                    let qkv_t = Tensor::from_vec(qkv.clone(), (2, ROWS, CONV_DIM), &device)?
                        .to_dtype(DType::F16)?;
                    let b_t = Tensor::from_vec(bg.clone(), (2, ROWS, NV), &device)?
                        .to_dtype(DType::F16)?;
                    let a_t = Tensor::from_vec(ag.clone(), (2, ROWS, NV), &device)?
                        .to_dtype(DType::F16)?;
                    let z_t = Tensor::from_vec(zg.clone(), (2, ROWS, VAL_DIM), &device)?
                        .to_dtype(DType::F16)?;
                    let out = gdn_fast_ring_step_with_mode(
                        GdnFastRingStepArgs {
                            mixed_qkv: &qkv_t,
                            conv_weight: &conv_w_gpu,
                            conv_ring: &conv_ring,
                            b_gate: &b_t,
                            a_gate: &a_t,
                            a_log: &a_log_gpu,
                            dt_bias: &dt_bias_gpu,
                            z_gate: &z_t,
                            norm_weight: &norm_w_gpu,
                            rec_ring: &rec_ring,
                            ring_cursor: &ring_cursor,
                            active_slots: &active_slots,
                            num_k_heads: NK,
                            num_v_heads: NV,
                            ring_lanes: LANES,
                            tiled_v_heads: false,
                            sigmoid_gate: false,
                            rms_eps: EPS as f64,
                            zero_snap_stash: None,
                        },
                        fp16_ring,
                        false,
                    )?;
                    let got_all = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    let live_len = ROWS * VAL_DIM;
                    let err = rel_l2_slice(&got_all[..live_len], &ref_step_outs[st]);
                    assert!(
                        err < out_tol,
                        "gdn_fast_ring fp16_ring={fp16_ring} step={st} rel_l2={err} >= {out_tol}"
                    );
                    assert!(
                        got_all[live_len..].iter().all(|&v| v == 0.0),
                        "padding slot row must output exact zeros"
                    );
                    spec_cursors_advance_inline(SpecCursorsAdvanceInlineArgs {
                        device: &device,
                        slots: &[1u32],
                        keep_rows: Some(&[keep]),
                        uniform_keep: 0,
                        gdn_cursor: Some((&ring_cursor, LANES)),
                        ple_hist_meta: None,
                        qsa_commit_state: None,
                    })?;
                }
                gdn_fast_ring_sync_with_mode(
                    GdnFastRingSyncArgs {
                        pool_conv: &pool_conv,
                        conv_ring: &conv_ring,
                        pool_rec: &pool_rec,
                        rec_ring: &rec_ring,
                        ring_cursor: &ring_cursor,
                        slots: &sync_slot,
                        ring_lanes: LANES,
                        to_pool: true,
                    },
                    fp16_ring,
                )?;
                let synced_rec = pool_rec.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?;
                let st_err = rel_l2_slice(&synced_rec, &ref_rec);
                assert!(
                    st_err < state_tol,
                    "gdn_fast_ring synced state fp16_ring={fp16_ring} rel_l2={st_err} >= {state_tol}"
                );
            }
            Ok(())
        }

        struct CpuGdnStepRef<'a> {
            qkv: &'a [f32],
            bg: &'a [f32],
            ag: &'a [f32],
            zg: &'a [f32],
            conv_w: &'a [f32],
            a_log: &'a [f32],
            dt_bias: &'a [f32],
            norm_w: &'a [f32],
            init_conv: &'a [f32],
            init_rec: &'a [f32],
            nk: usize,
            nv: usize,
            rows: usize,
            cw: usize,
            tiled_v_heads: bool,
            sigmoid_gate: bool,
            eps: f32,
        }

        fn cpu_gdn_step_ref(a: CpuGdnStepRef<'_>) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
            let CpuGdnStepRef {
                qkv,
                bg,
                ag,
                zg,
                conv_w,
                a_log,
                dt_bias,
                norm_w,
                init_conv,
                init_rec,
                nk,
                nv,
                rows,
                cw,
                tiled_v_heads,
                sigmoid_gate,
                eps,
            } = a;
            let d = GDN_HEAD_DIM;
            let key_dim = nk * d;
            let val_dim = nv * d;
            let conv_dim = 2 * key_dim + val_dim;
            let mut conv_cur = init_conv.to_vec();
            let mut rec_cur = init_rec.to_vec();
            let mut conv_snaps = Vec::with_capacity(rows);
            let mut rec_snaps = Vec::with_capacity(rows);
            let mut step_out = vec![0.0f32; rows * val_dim];
            for t in 0..rows {
                let mut conv_out = vec![0.0f32; conv_dim];
                for ch in 0..conv_dim {
                    let base = ch * cw;
                    for i in 0..cw - 1 {
                        conv_cur[base + i] = conv_cur[base + i + 1];
                    }
                    conv_cur[base + cw - 1] = qkv[t * conv_dim + ch];
                    let mut acc = 0.0f32;
                    for i in 0..cw {
                        acc += conv_cur[base + i] * conv_w[base + i];
                    }
                    conv_out[ch] = cpu_silu(acc);
                }
                conv_snaps.push(conv_cur.clone());
                for hv in 0..nv {
                    let hk = if tiled_v_heads {
                        hv % nk
                    } else {
                        hv / (nv / nk)
                    };
                    let q_slice = &conv_out[hk * d..(hk + 1) * d];
                    let k_slice = &conv_out[key_dim + hk * d..key_dim + (hk + 1) * d];
                    let v_slice = &conv_out[2 * key_dim + hv * d..2 * key_dim + (hv + 1) * d];
                    let q_norm = (q_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let k_norm = (k_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let q_scale = 1.0 / (q_norm * (d as f32).sqrt());
                    let k_scale = 1.0 / k_norm;
                    let decay =
                        (-a_log[hv].exp() * cpu_softplus(ag[t * nv + hv] + dt_bias[hv])).exp();
                    let beta = cpu_sigmoid(bg[t * nv + hv]);
                    let s_base = hv * d * d;
                    for v in 0..d {
                        let mut m = 0.0f32;
                        for k in 0..d {
                            let idx = s_base + k * d + v;
                            rec_cur[idx] *= decay;
                            m += rec_cur[idx] * (k_slice[k] * k_scale);
                        }
                        let u = beta * (v_slice[v] - m);
                        let mut o_v = 0.0f32;
                        for k in 0..d {
                            let idx = s_base + k * d + v;
                            rec_cur[idx] += (k_slice[k] * k_scale) * u;
                            o_v += rec_cur[idx] * (q_slice[k] * q_scale);
                        }
                        step_out[t * val_dim + hv * d + v] = o_v;
                    }
                    let o_row = &mut step_out[t * val_dim + hv * d..t * val_dim + (hv + 1) * d];
                    let rms = (o_row.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                        .sqrt()
                        .recip();
                    for v in 0..d {
                        let z = zg[t * val_dim + hv * d + v];
                        let act = if sigmoid_gate {
                            cpu_sigmoid(z)
                        } else {
                            cpu_silu(z)
                        };
                        o_row[v] *= rms * norm_w[v] * act;
                    }
                }
                rec_snaps.push(rec_cur.clone());
            }
            (step_out, conv_snaps, rec_snaps)
        }

        #[test]
        fn gdn_fused_mega_kernel_vsplit8_vsplit4_seq1_and_zero_snap_parity() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            const CAP: usize = 3;
            const LANES: usize = 9;
            const D: usize = GDN_HEAD_DIM;
            const CW: usize = 4;
            const EPS: f32 = 1e-6;

            let det_f32 = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = ((i.wrapping_mul(1103515245).wrapping_add(seed * 12345)) & 0xffff)
                            as f32
                            / 32768.0
                            - 1.0;
                        x * scale
                    })
                    .collect()
            };
            let round_f16 = |v: Vec<f32>, shape: &[usize]| -> Result<Vec<f32>> {
                Tensor::from_vec(v, shape, &device)?
                    .to_dtype(DType::F16)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };

            // Covers V_SPLITS=8 (nv=8) and V_SPLITS=4 (nv=16), seq_len=1 and 8, tiled/sigmoid, zero_snap=false/true.
            let cases = [
                (2usize, 8usize, 1usize, false, false, false),
                (2, 8, 8, false, false, true),
                (2, 8, 8, true, true, false),
                (4, 16, 1, false, false, false),
                (4, 16, 8, false, false, true),
                (4, 16, 8, true, false, false),
            ];
            for (cidx, &(nk, nv, rows, tiled, sig_gate, zero_snap)) in cases.iter().enumerate() {
                let key_dim = nk * D;
                let val_dim = nv * D;
                let conv_dim = 2 * key_dim + val_dim;

                let conv_w_gpu = Tensor::from_vec(
                    det_f32(conv_dim * CW, 100 + cidx, 0.25),
                    (conv_dim, CW),
                    &device,
                )?
                .to_dtype(DType::F16)?;
                let conv_w_f32 = conv_w_gpu
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let a_log_f32: Vec<f32> = det_f32(nv, 120 + cidx, 0.5)
                    .into_iter()
                    .map(|v| v - 1.5)
                    .collect();
                let dt_bias_f32 = det_f32(nv, 140 + cidx, 0.3);
                let norm_w_gpu = Tensor::from_vec(
                    det_f32(D, 160 + cidx, 0.2)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    (D,),
                    &device,
                )?
                .to_dtype(DType::F16)?;
                let norm_w_f32 = norm_w_gpu
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let a_log_gpu = Tensor::from_vec(a_log_f32.clone(), (nv,), &device)?;
                let dt_bias_gpu = Tensor::from_vec(dt_bias_f32.clone(), (nv,), &device)?;

                let init_conv_f32 =
                    round_f16(det_f32(conv_dim * CW, 180 + cidx, 0.2), &[conv_dim, CW])?;
                let init_rec_f32 = det_f32(nv * D * D, 200 + cidx, 0.15);

                // Run 3 consecutive rounds to exercise dual-epoch ping-pong L2 sync across odd/even epochs.
                let rounds = 3usize;
                let mut ref_conv = init_conv_f32.clone();
                let mut ref_rec = init_rec_f32.clone();
                let mut inputs = Vec::with_capacity(rounds);
                let mut ref_outs = Vec::with_capacity(rounds);
                for r in 0..rounds {
                    let qkv = round_f16(
                        det_f32(2 * rows * conv_dim, 300 + cidx * 20 + r * 4, 0.5),
                        &[2, rows, conv_dim],
                    )?;
                    let bg = round_f16(
                        det_f32(2 * rows * nv, 301 + cidx * 20 + r * 4, 0.6),
                        &[2, rows, nv],
                    )?;
                    let ag = round_f16(
                        det_f32(2 * rows * nv, 302 + cidx * 20 + r * 4, 0.6),
                        &[2, rows, nv],
                    )?;
                    let zg = round_f16(
                        det_f32(2 * rows * val_dim, 303 + cidx * 20 + r * 4, 0.8),
                        &[2, rows, val_dim],
                    )?;
                    let (step_out, conv_snaps, rec_snaps) = cpu_gdn_step_ref(CpuGdnStepRef {
                        qkv: &qkv,
                        bg: &bg,
                        ag: &ag,
                        zg: &zg,
                        conv_w: &conv_w_f32,
                        a_log: &a_log_f32,
                        dt_bias: &dt_bias_f32,
                        norm_w: &norm_w_f32,
                        init_conv: &ref_conv,
                        init_rec: &ref_rec,
                        nk,
                        nv,
                        rows,
                        cw: CW,
                        tiled_v_heads: tiled,
                        sigmoid_gate: sig_gate,
                        eps: EPS,
                    });
                    ref_conv = conv_snaps[rows - 1].clone();
                    ref_rec = rec_snaps[rows - 1].clone();
                    ref_outs.push(step_out);
                    inputs.push((qkv, bg, ag, zg));
                }

                for fp16_ring in [false, true] {
                    let mut pool_conv_host = vec![0.0f32; CAP * conv_dim * CW];
                    pool_conv_host[conv_dim * CW..2 * conv_dim * CW]
                        .copy_from_slice(&init_conv_f32);
                    let mut pool_rec_host = vec![0.0f32; CAP * nv * D * D];
                    pool_rec_host[nv * D * D..2 * nv * D * D].copy_from_slice(&init_rec_f32);

                    let pool_conv = Tensor::from_vec(pool_conv_host, (CAP, conv_dim, CW), &device)?
                        .to_dtype(DType::F16)?;
                    let pool_rec = Tensor::from_vec(pool_rec_host, (CAP, nv, D, D), &device)?;
                    let conv_ring = Tensor::zeros((CAP, LANES, conv_dim, CW), DType::F16, &device)?;
                    let rec_ring = Tensor::zeros((CAP, LANES, nv, D, D), DType::F32, &device)?;
                    let ring_cursor = Tensor::zeros((CAP,), DType::U32, &device)?;
                    let stash =
                        GdnZeroSnapStash::new(CAP, GDN_MAX_ROWS, nk, nv, DType::F16, &device)?;
                    let sync_slot = Tensor::from_slice(&[1u32], 1, &device)?;
                    gdn_fast_ring_sync_with_mode(
                        GdnFastRingSyncArgs {
                            pool_conv: &pool_conv,
                            conv_ring: &conv_ring,
                            pool_rec: &pool_rec,
                            rec_ring: &rec_ring,
                            ring_cursor: &ring_cursor,
                            slots: &sync_slot,
                            ring_lanes: LANES,
                            to_pool: false,
                        },
                        fp16_ring,
                    )?;
                    let active_slots = Tensor::from_slice(&[1i32, -1], 2, &device)?;
                    for r in 0..rounds {
                        let (qkv, bg, ag, zg) = &inputs[r];
                        let qkv_t = Tensor::from_vec(qkv.clone(), (2, rows, conv_dim), &device)?
                            .to_dtype(DType::F16)?;
                        let b_t = Tensor::from_vec(bg.clone(), (2, rows, nv), &device)?
                            .to_dtype(DType::F16)?;
                        let a_t = Tensor::from_vec(ag.clone(), (2, rows, nv), &device)?
                            .to_dtype(DType::F16)?;
                        let z_t = Tensor::from_vec(zg.clone(), (2, rows, val_dim), &device)?
                            .to_dtype(DType::F16)?;
                        let out = gdn_fast_ring_step_with_mode(
                            GdnFastRingStepArgs {
                                mixed_qkv: &qkv_t,
                                conv_weight: &conv_w_gpu,
                                conv_ring: &conv_ring,
                                b_gate: &b_t,
                                a_gate: &a_t,
                                a_log: &a_log_gpu,
                                dt_bias: &dt_bias_gpu,
                                z_gate: &z_t,
                                norm_weight: &norm_w_gpu,
                                rec_ring: &rec_ring,
                                ring_cursor: &ring_cursor,
                                active_slots: &active_slots,
                                num_k_heads: nk,
                                num_v_heads: nv,
                                ring_lanes: LANES,
                                tiled_v_heads: tiled,
                                sigmoid_gate: sig_gate,
                                rms_eps: EPS as f64,
                                zero_snap_stash: zero_snap.then_some(&stash),
                            },
                            fp16_ring,
                            zero_snap,
                        )?;
                        let got = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                        let live_len = rows * val_dim;
                        let err = rel_l2_slice(&got[..live_len], &ref_outs[r]);
                        assert!(
                            err < 2e-3,
                            "fused gdn nv={nv} rows={rows} zero_snap={zero_snap} fp16={fp16_ring} r={r} rel_l2={err}"
                        );
                        assert!(
                            got[live_len..].iter().all(|&v| v == 0.0),
                            "fused gdn padding row must be exact zeros"
                        );
                        if r == 0 {
                            // Repeat identical step across the alternate L2 epoch; output must be bit-exact.
                            let out_rep = gdn_fast_ring_step_with_mode(
                                GdnFastRingStepArgs {
                                    mixed_qkv: &qkv_t,
                                    conv_weight: &conv_w_gpu,
                                    conv_ring: &conv_ring,
                                    b_gate: &b_t,
                                    a_gate: &a_t,
                                    a_log: &a_log_gpu,
                                    dt_bias: &dt_bias_gpu,
                                    z_gate: &z_t,
                                    norm_weight: &norm_w_gpu,
                                    rec_ring: &rec_ring,
                                    ring_cursor: &ring_cursor,
                                    active_slots: &active_slots,
                                    num_k_heads: nk,
                                    num_v_heads: nv,
                                    ring_lanes: LANES,
                                    tiled_v_heads: tiled,
                                    sigmoid_gate: sig_gate,
                                    rms_eps: EPS as f64,
                                    zero_snap_stash: zero_snap.then_some(&stash),
                                },
                                fp16_ring,
                                zero_snap,
                            )?;
                            let got_rep = out_rep
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                            assert_eq!(
                                got_rep, got,
                                "fused gdn nv={nv} rows={rows} zero_snap={zero_snap} fp16={fp16_ring} must be bit-exact across repeats"
                            );
                        }
                        spec_cursors_advance_inline(SpecCursorsAdvanceInlineArgs {
                            device: &device,
                            slots: &[1u32],
                            keep_rows: Some(&[rows as u32]),
                            uniform_keep: 0,
                            gdn_cursor: Some((&ring_cursor, LANES)),
                            ple_hist_meta: None,
                            qsa_commit_state: None,
                        })?;
                    }
                    gdn_fast_ring_sync_with_mode(
                        GdnFastRingSyncArgs {
                            pool_conv: &pool_conv,
                            conv_ring: &conv_ring,
                            pool_rec: &pool_rec,
                            rec_ring: &rec_ring,
                            ring_cursor: &ring_cursor,
                            slots: &sync_slot,
                            ring_lanes: LANES,
                            to_pool: true,
                        },
                        fp16_ring,
                    )?;
                    let synced_rec = pool_rec.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?;
                    let st_err = rel_l2_slice(&synced_rec, &ref_rec);
                    assert!(
                        st_err < 2e-3,
                        "fused gdn state nv={nv} rows={rows} zero_snap={zero_snap} fp16={fp16_ring} rel_l2={st_err}"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn gdn_fast_ring_replay_batch_30_layers_parity() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            const NUM_LAYERS: usize = 30;
            const CAP: usize = 2;
            const LANES: usize = 9;
            const NK: usize = 2;
            const NV: usize = 8;
            const D: usize = GDN_HEAD_DIM;
            const CW: usize = 4;
            const ROWS: usize = 8;
            const CONV_DIM: usize = 2 * NK * D + NV * D;
            const VAL_DIM: usize = NV * D;
            const EPS: f64 = 1e-6;

            let det_f32 = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = ((i.wrapping_mul(1664525).wrapping_add(seed * 1013904223)) & 0xffff)
                            as f32
                            / 32768.0
                            - 1.0;
                        x * scale
                    })
                    .collect()
            };

            let conv_w =
                Tensor::from_vec(det_f32(CONV_DIM * CW, 11, 0.25), (CONV_DIM, CW), &device)?
                    .to_dtype(DType::F16)?;
            let a_log = Tensor::from_vec(
                det_f32(NV, 12, 0.4).into_iter().map(|v| v - 1.5).collect(),
                (NV,),
                &device,
            )?;
            let dt_bias = Tensor::from_vec(det_f32(NV, 13, 0.3), (NV,), &device)?;
            let norm_w = Tensor::from_vec(
                det_f32(D, 14, 0.2).into_iter().map(|v| 1.0 + v).collect(),
                (D,),
                &device,
            )?
            .to_dtype(DType::F16)?;

            for fp16_ring in [false, true] {
                let mut conv_rings_full = Vec::with_capacity(NUM_LAYERS);
                let mut rec_rings_full = Vec::with_capacity(NUM_LAYERS);
                let mut conv_rings_zs = Vec::with_capacity(NUM_LAYERS);
                let mut rec_rings_zs = Vec::with_capacity(NUM_LAYERS);
                let mut stashes = Vec::with_capacity(NUM_LAYERS);
                let mut pool_convs = Vec::with_capacity(NUM_LAYERS);
                let mut pool_recs_full = Vec::with_capacity(NUM_LAYERS);
                let mut pool_recs_zs = Vec::with_capacity(NUM_LAYERS);
                let cursor_full = Tensor::zeros((CAP,), DType::U32, &device)?;
                let cursor_zs = Tensor::zeros((CAP,), DType::U32, &device)?;
                let sync_slot = Tensor::from_slice(&[0u32], 1, &device)?;

                for l in 0..NUM_LAYERS {
                    let pc = Tensor::from_vec(
                        det_f32(CAP * CONV_DIM * CW, 100 + l, 0.2),
                        (CAP, CONV_DIM, CW),
                        &device,
                    )?
                    .to_dtype(DType::F16)?;
                    let pr_init = Tensor::from_vec(
                        det_f32(CAP * NV * D * D, 200 + l, 0.15),
                        (CAP, NV, D, D),
                        &device,
                    )?;
                    let pr_zs = pr_init.copy()?;
                    let cr_f = Tensor::zeros((CAP, LANES, CONV_DIM, CW), DType::F16, &device)?;
                    let rr_f = Tensor::zeros((CAP, LANES, NV, D, D), DType::F32, &device)?;
                    let cr_z = Tensor::zeros((CAP, LANES, CONV_DIM, CW), DType::F16, &device)?;
                    let rr_z = Tensor::zeros((CAP, LANES, NV, D, D), DType::F32, &device)?;
                    let st = GdnZeroSnapStash::new(CAP, ROWS, NK, NV, DType::F16, &device)?;
                    for (cr, rr, pr, cur) in [
                        (&cr_f, &rr_f, &pr_init, &cursor_full),
                        (&cr_z, &rr_z, &pr_zs, &cursor_zs),
                    ] {
                        gdn_fast_ring_sync_with_mode(
                            GdnFastRingSyncArgs {
                                pool_conv: &pc,
                                conv_ring: cr,
                                pool_rec: pr,
                                rec_ring: rr,
                                ring_cursor: cur,
                                slots: &sync_slot,
                                ring_lanes: LANES,
                                to_pool: false,
                            },
                            fp16_ring,
                        )?;
                    }
                    pool_convs.push(pc);
                    pool_recs_full.push(pr_init);
                    pool_recs_zs.push(pr_zs);
                    conv_rings_full.push(cr_f);
                    rec_rings_full.push(rr_f);
                    conv_rings_zs.push(cr_z);
                    rec_rings_zs.push(rr_z);
                    stashes.push(st);
                }

                let specs: Vec<GdnReplayLayerSpec<'_>> = (0..NUM_LAYERS)
                    .map(|l| GdnReplayLayerSpec {
                        rec_ring: &rec_rings_zs[l],
                        stash: &stashes[l],
                        num_k_heads: NK,
                        num_v_heads: NV,
                        tiled_v_heads: l % 2 == 1,
                    })
                    .collect();
                let table = GdnReplayBatchTable::new(&specs, DType::F16, &device)?;

                // Test every partial keep_rows in 1..=7 plus full accept 8 (inline & device replay).
                let active_slots = Tensor::from_slice(&[0i32], 1, &device)?;
                for (step_idx, &keep) in [1u32, 2, 3, 4, 5, 6, 7, 8].iter().enumerate() {
                    for l in 0..NUM_LAYERS {
                        let seed = 1000 + step_idx * 100 + l;
                        let qkv = Tensor::from_vec(
                            det_f32(ROWS * CONV_DIM, seed, 0.45),
                            (1, ROWS, CONV_DIM),
                            &device,
                        )?
                        .to_dtype(DType::F16)?;
                        let bg = Tensor::from_vec(
                            det_f32(ROWS * NV, seed + 1, 0.5),
                            (1, ROWS, NV),
                            &device,
                        )?
                        .to_dtype(DType::F16)?;
                        let ag = Tensor::from_vec(
                            det_f32(ROWS * NV, seed + 2, 0.5),
                            (1, ROWS, NV),
                            &device,
                        )?
                        .to_dtype(DType::F16)?;
                        let zg = Tensor::from_vec(
                            det_f32(ROWS * VAL_DIM, seed + 3, 0.7),
                            (1, ROWS, VAL_DIM),
                            &device,
                        )?
                        .to_dtype(DType::F16)?;
                        let tiled = l % 2 == 1;
                        let out_full = gdn_fast_ring_step_with_mode(
                            GdnFastRingStepArgs {
                                mixed_qkv: &qkv,
                                conv_weight: &conv_w,
                                conv_ring: &conv_rings_full[l],
                                b_gate: &bg,
                                a_gate: &ag,
                                a_log: &a_log,
                                dt_bias: &dt_bias,
                                z_gate: &zg,
                                norm_weight: &norm_w,
                                rec_ring: &rec_rings_full[l],
                                ring_cursor: &cursor_full,
                                active_slots: &active_slots,
                                num_k_heads: NK,
                                num_v_heads: NV,
                                ring_lanes: LANES,
                                tiled_v_heads: tiled,
                                sigmoid_gate: false,
                                rms_eps: EPS,
                                zero_snap_stash: None,
                            },
                            fp16_ring,
                            false,
                        )?;
                        let out_zs = gdn_fast_ring_step_with_mode(
                            GdnFastRingStepArgs {
                                mixed_qkv: &qkv,
                                conv_weight: &conv_w,
                                conv_ring: &conv_rings_zs[l],
                                b_gate: &bg,
                                a_gate: &ag,
                                a_log: &a_log,
                                dt_bias: &dt_bias,
                                z_gate: &zg,
                                norm_weight: &norm_w,
                                rec_ring: &rec_rings_zs[l],
                                ring_cursor: &cursor_zs,
                                active_slots: &active_slots,
                                num_k_heads: NK,
                                num_v_heads: NV,
                                ring_lanes: LANES,
                                tiled_v_heads: tiled,
                                sigmoid_gate: false,
                                rms_eps: EPS,
                                zero_snap_stash: Some(&stashes[l]),
                            },
                            fp16_ring,
                            true,
                        )?;
                        let gf = out_full
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let gz = out_zs
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let out_err = rel_l2_slice(&gz, &gf);
                        assert!(
                            out_err < 2e-3,
                            "30L replay out mismatch fp16={fp16_ring} step={step_idx} keep={keep} l={l} err={out_err}"
                        );
                    }

                    // 1-launch batched replay across all 30 layers BEFORE advancing ring_cursor!
                    if step_idx % 2 == 0 {
                        replay_gdn_fast_ring_batch_inline_with_mode(
                            &table,
                            &cursor_zs,
                            LANES,
                            &[0u32],
                            &[keep],
                            ROWS as u32,
                            fp16_ring,
                        )?;
                    } else {
                        let s_dev = Tensor::from_slice(&[0u32], 1, &device)?;
                        let k_dev = Tensor::from_slice(&[keep], 1, &device)?;
                        replay_gdn_fast_ring_batch_device_with_mode(
                            &table,
                            &cursor_zs,
                            LANES,
                            &s_dev,
                            &k_dev,
                            ROWS as u32,
                            fp16_ring,
                        )?;
                    }
                    for cur in [&cursor_full, &cursor_zs] {
                        spec_cursors_advance_inline(SpecCursorsAdvanceInlineArgs {
                            device: &device,
                            slots: &[0u32],
                            keep_rows: Some(&[keep]),
                            uniform_keep: 0,
                            gdn_cursor: Some((cur, LANES)),
                            ple_hist_meta: None,
                            qsa_commit_state: None,
                        })?;
                    }
                }

                for l in 0..NUM_LAYERS {
                    gdn_fast_ring_sync_with_mode(
                        GdnFastRingSyncArgs {
                            pool_conv: &pool_convs[l],
                            conv_ring: &conv_rings_full[l],
                            pool_rec: &pool_recs_full[l],
                            rec_ring: &rec_rings_full[l],
                            ring_cursor: &cursor_full,
                            slots: &sync_slot,
                            ring_lanes: LANES,
                            to_pool: true,
                        },
                        fp16_ring,
                    )?;
                    gdn_fast_ring_sync_with_mode(
                        GdnFastRingSyncArgs {
                            pool_conv: &pool_convs[l],
                            conv_ring: &conv_rings_zs[l],
                            pool_rec: &pool_recs_zs[l],
                            rec_ring: &rec_rings_zs[l],
                            ring_cursor: &cursor_zs,
                            slots: &sync_slot,
                            ring_lanes: LANES,
                            to_pool: true,
                        },
                        fp16_ring,
                    )?;
                    let want = pool_recs_full[l]
                        .narrow(0, 0, 1)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let got = pool_recs_zs[l]
                        .narrow(0, 0, 1)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let err = rel_l2_slice(&got, &want);
                    assert!(
                        err < 2e-3,
                        "30L replay final state fp16={fp16_ring} layer={l} rel_l2={err}"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn sharded_vocab_radix_topk_and_p2p_merge_parity() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }

            // 1) Local 16-split radix histogram top-k across tokens=[1,8,64], vocab=[1003,62080], plus all-equal stress.
            for &(rows, local_vocab, vocab_offset, all_equal) in &[
                (1usize, 1003usize, 0u32, false),
                (8, 62_080, 62_080, false),
                (64, 62_080, 124_160, false),
                (8, 62_080, 1000, true),
            ] {
                let mut host = vec![0.0f32; rows * local_vocab];
                for r in 0..rows {
                    if all_equal {
                        for c in 0..local_vocab {
                            host[r * local_vocab + c] = 3.5;
                        }
                        host[r * local_vocab + local_vocab - 1 - r] = 9.0;
                    } else {
                        for c in 0..local_vocab {
                            let h = (r * 131_071 + c * 2654435761usize) ^ (c >> 3);
                            host[r * local_vocab + c] = ((h & 0x3fff) as f32 - 8192.0) * 0.002;
                        }
                        let peak = 18.5 + (r as f32) * 0.25;
                        host[r * local_vocab + (r * 37 + 5) % local_vocab] = peak;
                        host[r * local_vocab + (local_vocab - 1 - r)] = peak;
                        host[r * local_vocab + local_vocab / 2 + (r % 17)] = peak - 0.5;
                    }
                }
                for dt in [DType::F16, DType::F32] {
                    let logits = Tensor::from_vec(host.clone(), (rows, local_vocab), &device)?
                        .to_dtype(dt)?;
                    let ref_f32 = logits
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for k in [1usize, 8, 64] {
                        let packed = sharded_vocab_topk_packed(&logits, k, vocab_offset, None)?;
                        let got = packed.to_vec2::<f32>()?;
                        for r in 0..rows {
                            let mut pairs: Vec<(f32, u32)> = (0..local_vocab)
                                .map(|c| (ref_f32[r * local_vocab + c], vocab_offset + c as u32))
                                .collect();
                            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            for i in 0..k {
                                assert_eq!(
                                    got[r][i], pairs[i].0,
                                    "radix topk val mismatch all_eq={all_equal} dt={dt:?} rows={rows} vocab={local_vocab} k={k} r={r} i={i}"
                                );
                                assert_eq!(
                                    got[r][k + i] as u32, pairs[i].1,
                                    "radix topk id mismatch all_eq={all_equal} dt={dt:?} rows={rows} vocab={local_vocab} k={k} r={r} i={i}"
                                );
                            }
                        }
                    }
                }
            }

            // 2) Single-GPU simulation of 4-rank NVLink2 P2P merge kernel across 2 ping-pong epochs.
            const WORLD: usize = 4;
            const HEADER_WORDS: usize = 2048;
            const MAX_PACKS: usize = 2048 * 128;
            const SENTINEL_U32: u32 = 0x7f7f7f7f;
            const BASE_STRIPE: usize = 896;
            const PUSH_THREADS: usize = 128;
            let ar_words = HEADER_WORDS + 2 * WORLD * MAX_PACKS * 4;
            let mut peer_bufs = Vec::with_capacity(WORLD);
            let zero_hdr = Tensor::zeros((HEADER_WORDS,), DType::U32, &device)?;
            for _ in 0..WORLD {
                let buf = Tensor::full(SENTINEL_U32, (ar_words,), &device)?;
                buf.slice_set(&zero_hdr, 0, 0)?;
                peer_bufs.push(buf);
            }
            let bases: [u64; WORLD] = [
                dev_ptr(&peer_bufs[0])?,
                dev_ptr(&peer_bufs[1])?,
                dev_ptr(&peer_bufs[2])?,
                dev_ptr(&peer_bufs[3])?,
            ];

            let slot_word_off = |epoch: usize, src: usize, stripe: usize, pack_in_stripe: usize| {
                let pack = stripe * PUSH_THREADS + pack_in_stripe;
                HEADER_WORDS + ((epoch * WORLD + src) * MAX_PACKS + pack) * 4
            };

            let mut cur_epoch = 0usize;
            for &(rows, local_vocab, k) in
                &[(1usize, 1003usize, 1usize), (8, 62_080, 64), (64, 1003, 8)]
            {
                for round in 0..2usize {
                    let mut rank_logits = Vec::with_capacity(WORLD);
                    let mut rank_topks = Vec::with_capacity(WORLD);
                    for src in 0..WORLD {
                        let offset = (src * local_vocab) as u32;
                        let mut host = vec![0.0f32; rows * local_vocab];
                        for r in 0..rows {
                            for c in 0..local_vocab {
                                let h = ((src + 1) * 73856093
                                    ^ (round + 1) * 19349663
                                    ^ r * 83492791
                                    ^ c * 2654435761usize)
                                    & 0x3fff;
                                host[r * local_vocab + c] = (h as f32 - 8192.0) * 0.002;
                            }
                            // Deliberate cross-rank exact tie broken by smallest global token id.
                            let tie_val = 21.0 + (r as f32) * 0.125 + (round as f32);
                            host[r * local_vocab + (r * 13 + src) % local_vocab] = tie_val;
                            if src == (r + round) % WORLD {
                                host[r * local_vocab + (r * 7 + 3) % local_vocab] = tie_val + 1.5;
                            }
                        }
                        let t_gpu = Tensor::from_vec(host, (rows, local_vocab), &device)?
                            .to_dtype(DType::F16)?;
                        let f32_v = t_gpu
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let mut per_row = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let mut pairs: Vec<(f32, u32)> = (0..local_vocab)
                                .map(|c| (f32_v[r * local_vocab + c], offset + c as u32))
                                .collect();
                            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            pairs.truncate(k);
                            per_row.push(pairs);
                        }
                        rank_logits.push(t_gpu);
                        rank_topks.push(per_row);
                    }

                    // Pre-populate peer ranks 1..WORLD into rank 0's receive slots for `cur_epoch`.
                    let n_packs = k.div_ceil(2);
                    for src in 1..WORLD {
                        for r in 0..rows {
                            let mut words = Vec::with_capacity(n_packs * 4);
                            for p in 0..n_packs {
                                let i0 = 2 * p;
                                let i1 = i0 + 1;
                                let (v0, id0) = rank_topks[src][r][i0];
                                let (v1, id1) = if i1 < k {
                                    rank_topks[src][r][i1]
                                } else {
                                    (-f32::MAX, u32::MAX)
                                };
                                words.push(v0.to_bits());
                                words.push(id0);
                                words.push(v1.to_bits());
                                words.push(id1);
                            }
                            let t = Tensor::from_vec(words, (n_packs * 4,), &device)?;
                            let off = slot_word_off(cur_epoch, src, BASE_STRIPE + r, 0);
                            peer_bufs[0].slice_set(&t, 0, off)?;
                        }
                    }

                    let part_scratch = unsafe {
                        Tensor::empty((rows, TOPK_RADIX_SPLITS, 2 * k), DType::F32, &device)?
                    };
                    let out = unsafe { Tensor::empty((rows, 2 * k), DType::F32, &device)? };
                    let status = unsafe {
                        ffi::mistralrs_v100_sharded_vocab_topk_p2p(
                            dev_ptr(&rank_logits[0])? as *const c_void,
                            dev_ptr(&part_scratch)? as *mut f32,
                            dev_ptr(&out)? as *mut f32,
                            rows as i32,
                            local_vocab as i32,
                            k as i32,
                            0,
                            bases.as_ptr(),
                            0,
                            WORLD as i32,
                            DTYPE_F16,
                            stream_id(&device)?,
                        )
                    };
                    check(status, "mistralrs_v100_sharded_vocab_topk_p2p")?;
                    device.synchronize()?;

                    let got = out.to_vec2::<f32>()?;
                    for r in 0..rows {
                        let mut all: Vec<(f32, u32)> = Vec::with_capacity(WORLD * k);
                        for topk_r in &rank_topks {
                            all.extend_from_slice(&topk_r[r]);
                        }
                        all.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        for i in 0..k {
                            assert_eq!(
                                got[r][i], all[i].0,
                                "p2p topk val mismatch rows={rows} k={k} round={round} r={r} i={i}"
                            );
                            assert_eq!(
                                got[r][k + i] as u32,
                                all[i].1,
                                "p2p topk id mismatch rows={rows} k={k} round={round} r={r} i={i}"
                            );
                        }
                    }

                    // Verify epoch flipped and receive slots were restored to SENTINEL_U32.
                    let hdr = peer_bufs[0]
                        .narrow(0, BASE_STRIPE, rows)?
                        .to_vec1::<u32>()?;
                    let next_epoch = cur_epoch ^ 1;
                    assert!(
                        hdr.iter().all(|&e| e == next_epoch as u32),
                        "p2p topk epochs did not flip to {next_epoch}: {hdr:?}"
                    );
                    for src in 1..WORLD {
                        let off = slot_word_off(cur_epoch, src, BASE_STRIPE, 0);
                        let cleared = peer_bufs[0].narrow(0, off, n_packs * 4)?.to_vec1::<u32>()?;
                        assert!(
                            cleared.iter().all(|&w| w == SENTINEL_U32),
                            "p2p topk receive slots not reset to sentinel"
                        );
                    }
                    // Verify rank 0 pushed its exact local top-k to peer_bufs[1] and reset peer buffers.
                    let pushed = peer_bufs[1]
                        .narrow(0, slot_word_off(cur_epoch, 0, BASE_STRIPE, 0), n_packs * 4)?
                        .to_vec1::<u32>()?;
                    assert_eq!(f32::from_bits(pushed[0]), rank_topks[0][0][0].0);
                    assert_eq!(pushed[1], rank_topks[0][0][0].1);
                    let reset_sent = Tensor::full(SENTINEL_U32, (n_packs * 4,), &device)?;
                    for dst in 1..WORLD {
                        for r in 0..rows {
                            let off = slot_word_off(cur_epoch, 0, BASE_STRIPE + r, 0);
                            peer_bufs[dst].slice_set(&reset_sent, 0, off)?;
                        }
                    }
                    // Sync remaining stripes' epochs when rows shrinks on next case.
                    peer_bufs[0].slice_set(&zero_hdr, 0, 0)?;
                    cur_epoch = 0;
                    if round == 0 {
                        let ep1 = Tensor::full(1u32, (rows,), &device)?;
                        peer_bufs[0].slice_set(&ep1, 0, BASE_STRIPE)?;
                        cur_epoch = 1;
                    }
                }
            }
            Ok(())
        }

        #[test]
        fn sharded_vocab_topk_and_argmax_16split_parity() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            for &(rows, local_vocab, vocab_offset) in
                &[(1usize, 1003usize, 0u32), (8, 62_080, 62_080)]
            {
                let mut host = vec![0.0f32; rows * local_vocab];
                for r in 0..rows {
                    for c in 0..local_vocab {
                        // Deterministic pseudo-random logits with deliberate exact ties near the top.
                        let h = (r * 131_071 + c * 2654435761usize) ^ (c >> 3);
                        let v = ((h & 0x3fff) as f32 - 8192.0) * 0.002;
                        host[r * local_vocab + c] = v;
                    }
                    let peak = 18.5 + (r as f32) * 0.25;
                    host[r * local_vocab + (r * 37 + 5) % local_vocab] = peak;
                    host[r * local_vocab + (local_vocab - 1 - r)] = peak;
                    host[r * local_vocab + local_vocab / 2 + r] = peak - 0.5;
                }
                for dt in [DType::F16, DType::F32] {
                    let logits = Tensor::from_vec(host.clone(), (rows, local_vocab), &device)?
                        .to_dtype(dt)?;
                    let ref_f32 = logits
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for k in [1usize, 8, 32, 64] {
                        let packed = sharded_vocab_topk_packed(&logits, k, vocab_offset, None)?;
                        let got = packed.to_vec2::<f32>()?;
                        for r in 0..rows {
                            let mut pairs: Vec<(f32, u32)> = (0..local_vocab)
                                .map(|c| (ref_f32[r * local_vocab + c], vocab_offset + c as u32))
                                .collect();
                            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            for i in 0..k {
                                assert_eq!(
                                    got[r][i], pairs[i].0,
                                    "topk val mismatch dt={dt:?} rows={rows} vocab={local_vocab} k={k} r={r} i={i}"
                                );
                                assert_eq!(
                                    got[r][k + i] as u32, pairs[i].1,
                                    "topk id mismatch dt={dt:?} rows={rows} vocab={local_vocab} k={k} r={r} i={i}"
                                );
                            }
                        }
                    }
                    let got_argmax =
                        sharded_vocab_argmax(&logits, vocab_offset, None)?.to_vec1::<u32>()?;
                    for r in 0..rows {
                        let mut best_v = f32::NEG_INFINITY;
                        let mut best_id = vocab_offset;
                        for c in 0..local_vocab {
                            let v = ref_f32[r * local_vocab + c];
                            let gid = vocab_offset + c as u32;
                            if v > best_v || (v == best_v && gid < best_id) {
                                best_v = v;
                                best_id = gid;
                            }
                        }
                        assert_eq!(
                            got_argmax[r], best_id,
                            "argmax mismatch dt={dt:?} rows={rows} vocab={local_vocab} r={r}"
                        );
                    }
                }
            }
            Ok(())
        }

        #[test]
        fn gdn_chunk_tp2_h16_matches_reference() -> Result<()> {
            let Ok(device) = Device::new_cuda(0) else {
                return Ok(());
            };
            if !super::super::enabled() {
                return Ok(());
            }
            const BATCH: usize = 2;
            const NK: usize = 8;
            const NV: usize = 16;
            const D: usize = 128;
            const SEQ: usize = 135;
            const BH: usize = BATCH * NV;
            const KEY_DIM: usize = NK * D;
            const CONV_DIM: usize = 2 * KEY_DIM + NV * D;

            let det = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = ((i.wrapping_mul(1664525).wrapping_add(seed * 1013904223)) & 0xffff)
                            as f32
                            / 32768.0
                            - 1.0;
                        x * scale
                    })
                    .collect()
            };

            let mixed_f32 = det(BATCH * SEQ * CONV_DIM, 21, 0.4);
            let b_f32 = det(BATCH * SEQ * NV, 22, 0.5);
            let a_f32 = det(BATCH * SEQ * NV, 23, 0.5);
            let a_log_f32 = det(NV, 24, 0.4)
                .into_iter()
                .map(|v| v - 1.5)
                .collect::<Vec<_>>();
            let dt_bias_f32 = det(NV, 25, 0.25);
            let init_state = det(BATCH * NV * D * D, 26, 0.1);

            let mixed_gpu = Tensor::from_vec(mixed_f32, (BATCH, SEQ, CONV_DIM), &device)?
                .to_dtype(DType::F16)?;
            let b_gpu = Tensor::from_vec(b_f32, (BATCH, SEQ, NV), &device)?.to_dtype(DType::F16)?;
            let a_gpu = Tensor::from_vec(a_f32, (BATCH, SEQ, NV), &device)?.to_dtype(DType::F16)?;
            let a_log_gpu = Tensor::from_vec(a_log_f32.clone(), (NV,), &device)?;
            let dt_bias_gpu = Tensor::from_vec(dt_bias_f32.clone(), (NV,), &device)?;
            let state_gpu = Tensor::from_vec(init_state.clone(), (BATCH, NV, D, D), &device)?;
            let out_gpu = unsafe { Tensor::empty((BATCH, SEQ, NV, D), DType::F16, &device)? };

            let mixed_ref = mixed_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let b_ref = b_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let a_ref = a_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let cuda_dev = device.as_cuda_device()?;
            unsafe {
                super::super::gdn_chunk::launch_convolved_f16(
                    cuda_dev,
                    &super::super::gdn_chunk::ConvolvedF16ChunkedPrefill {
                        mixed_qkv: dev_ptr(&mixed_gpu)? as *const half::f16,
                        b: dev_ptr(&b_gpu)? as *const half::f16,
                        a: dev_ptr(&a_gpu)? as *const half::f16,
                        a_log: dev_ptr(&a_log_gpu)? as *const f32,
                        dt_bias: dev_ptr(&dt_bias_gpu)? as *const f32,
                        state: dev_ptr(&state_gpu)? as *mut f32,
                        out: dev_ptr(&out_gpu)? as *mut half::f16,
                        bh: BH,
                        seq_len: SEQ,
                        slot_indices: std::ptr::null(),
                        num_k_heads: NK,
                        num_heads: NV,
                        tiled_v_heads: false,
                    },
                )?;
            }
            device.synchronize()?;

            let mut ref_state = init_state;
            let mut ref_out = vec![0.0f32; BATCH * SEQ * NV * D];
            for bi in 0..BATCH {
                for hv in 0..NV {
                    let hk = hv / (NV / NK);
                    let s_base = (bi * NV + hv) * D * D;
                    for t in 0..SEQ {
                        let row =
                            &mixed_ref[(bi * SEQ + t) * CONV_DIM..(bi * SEQ + t + 1) * CONV_DIM];
                        let q_sl = &row[hk * D..(hk + 1) * D];
                        let k_sl = &row[KEY_DIM + hk * D..KEY_DIM + (hk + 1) * D];
                        let v_sl = &row[2 * KEY_DIM + hv * D..2 * KEY_DIM + (hv + 1) * D];
                        let q_mul = (q_sl.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                            .sqrt()
                            .recip()
                            / (D as f32).sqrt();
                        let k_mul = (k_sl.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                            .sqrt()
                            .recip();
                        let decay = (-a_log_f32[hv].exp()
                            * cpu_softplus(a_ref[(bi * SEQ + t) * NV + hv] + dt_bias_f32[hv]))
                        .exp();
                        let beta = cpu_sigmoid(b_ref[(bi * SEQ + t) * NV + hv]);
                        for v in 0..D {
                            let mut m = 0.0f32;
                            for k in 0..D {
                                let idx = s_base + k * D + v;
                                ref_state[idx] *= decay;
                                m += ref_state[idx] * (k_sl[k] * k_mul);
                            }
                            let u = beta * (v_sl[v] - m);
                            let mut o_v = 0.0f32;
                            for k in 0..D {
                                let idx = s_base + k * D + v;
                                ref_state[idx] += (k_sl[k] * k_mul) * u;
                                o_v += ref_state[idx] * (q_sl[k] * q_mul);
                            }
                            ref_out[((bi * SEQ + t) * NV + hv) * D + v] = o_v;
                        }
                    }
                }
            }
            let got_out = out_gpu
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let got_state = state_gpu.flatten_all()?.to_vec1::<f32>()?;
            let out_err = rel_l2_slice(&got_out, &ref_out);
            let st_err = rel_l2_slice(&got_state, &ref_state);
            assert!(out_err < 1e-2, "gdn_chunk H16 out rel_l2={out_err}");
            assert!(st_err < 1e-2, "gdn_chunk H16 state rel_l2={st_err}");
            Ok(())
        }
    }
}
