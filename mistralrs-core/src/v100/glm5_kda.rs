//! GLM-5.3-Flash KDA kernels. Decode is one kernel per (value tile, head, row): short convs, q/k norms, f_b/g_b low
//! rank with the gates, recurrence and gated RMSNorm. Prefill runs the short convs and gates, then a chunked WY
//! recurrence with the gated RMSNorm fused into its output. Both update the f32 conv and recurrent states in place,
//! so decode continues where a prefill stopped.

use std::sync::Mutex;

use candle_core::{DType, Device, Result, Tensor};

use crate::cuda::qwen4_exp::dev_ptr;

static PREFILL_SCRATCH: Mutex<Vec<Tensor>> = Mutex::new(Vec::new());

pub(crate) fn purge_prefill_scratch(device: &Device) {
    if let Ok(mut pool) = PREFILL_SCRATCH.lock() {
        pool.retain(|t| !t.device().same_device(device));
    }
}

fn prefill_scratch(device: &Device, need_floats: usize) -> Result<Tensor> {
    let mut pool = PREFILL_SCRATCH
        .lock()
        .map_err(|_| candle_core::Error::Msg("glm5 kda prefill scratch pool poisoned".into()))?;
    if let Some(slot) = pool.iter().position(|t| t.device().same_device(device)) {
        if pool[slot].elem_count() >= need_floats {
            return Ok(pool[slot].clone());
        }
        let buf = unsafe { Tensor::empty(need_floats, DType::F32, device)? };
        pool[slot] = buf.clone();
        return Ok(buf);
    }
    let buf = unsafe { Tensor::empty(need_floats, DType::F32, device)? };
    pool.push(buf.clone());
    Ok(buf)
}

pub const HEAD_DIM: usize = 128;
pub const CONV_TAPS: usize = 4;
const QKV: usize = 3;
// f_a and g_a, one head dim each, close the projection row after beta.
const LOW_RANK_INPUTS: usize = 2;
// The kernels read f_a / g_a and projection rows as 16-byte vectors, which needs heads in multiples of 8.
const HEAD_ALIGN: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RaggedKdaRow {
    pub conv_state: [u64; QKV],
    pub state: u64,
}

mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;
    use core::ffi::c_void;

    /// `KdaArgs` in glm5_kda.cu.
    #[repr(C)]
    pub(super) struct KdaArgs {
        pub(super) proj: *const c_void,
        pub(super) f_b_out: *const c_void,
        pub(super) g_b_out: *const c_void,
        pub(super) conv_w: [*const f32; super::QKV],
        pub(super) f_b: *const c_void,
        pub(super) g_b: *const c_void,
        pub(super) dt_bias: *const f32,
        pub(super) exp_a: *const f32,
        pub(super) norm_w: *const f32,
        pub(super) conv_state: [*mut f32; super::QKV],
        pub(super) state: *mut f32,
        pub(super) ragged: *const super::RaggedKdaRow,
        pub(super) scratch: *mut f32,
        pub(super) counters: *mut i32,
        pub(super) out: *mut c_void,
        pub(super) batch: i32,
        pub(super) seqlen: i32,
        pub(super) heads: i32,
        pub(super) proj_ld: i32,
        pub(super) lower_bound: f32,
        pub(super) rms_eps: f32,
    }

    extern "C" {
        pub(super) fn mistralrs_glm5_kda_prefill_scratch_floats(
            batch: i32,
            seqlen: i32,
            heads: i32,
        ) -> usize;
        pub(super) fn mistralrs_glm5_kda_decode_scratch_floats(batch: i32, heads: i32) -> usize;
        pub(super) fn mistralrs_glm5_kda_decode_counters(heads: i32) -> i32;
        pub(super) fn mistralrs_glm5_kda_decode(a: *const KdaArgs, stream: CUstream) -> i32;
        pub(super) fn mistralrs_glm5_kda_prefill(a: *const KdaArgs, stream: CUstream) -> i32;
        #[cfg(test)]
        pub(super) fn mistralrs_glm5_kda_prefill_prepare_mode(
            a: *const KdaArgs,
            use_ptx: i32,
            stream: CUstream,
        ) -> i32;
    }
}

/// Column offsets of the merged projection `[q | k | v | b | f_a | g_a]` for `heads` local heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaProjLayout {
    pub heads: usize,
}

impl KdaProjLayout {
    pub fn conv_dim(&self) -> usize {
        self.heads * HEAD_DIM
    }

    pub fn beta(&self) -> usize {
        QKV * self.conv_dim()
    }

    pub fn width(&self) -> usize {
        self.beta() + self.heads + LOW_RANK_INPUTS * HEAD_DIM
    }
}

/// The layer tensors the kernels read; [`KdaKernelWeights::new`] checks and reshapes them.
pub struct KdaKernelSpec<'a> {
    /// f32 q, k, v short-conv weights, `[LC, 1, 4]` in any leading shape.
    pub conv: [&'a Tensor; QKV],
    /// f16 `[LC, 128]`.
    pub f_b: &'a Tensor,
    pub g_b: &'a Tensor,
    /// f32 `[LC]`.
    pub dt_bias: &'a Tensor,
    /// f32 `exp(A_log)`, `[H]`.
    pub exp_a: &'a Tensor,
    /// f32 o_norm weight, `[128]`.
    pub norm: &'a Tensor,
    pub heads: usize,
    pub lower_bound: f32,
    pub rms_eps: f32,
}

#[derive(Clone)]
pub struct KdaKernelWeights {
    pub(super) conv: [Tensor; QKV],
    pub(super) f_b: Tensor,
    pub(super) g_b: Tensor,
    pub(super) dt_bias: Tensor,
    pub(super) exp_a: Tensor,
    pub(super) norm: Tensor,
    // Per-head completion counters of the decode recurrence, zero between launches.
    pub(super) counters: Tensor,
    layout: KdaProjLayout,
    pub(super) lower_bound: f32,
    pub(super) rms_eps: f32,
}

/// Per-sequence states the kernels update in place: conv `[B, LC, 3]` and recurrent `[B, H, V, K]`, all f32.
pub struct KdaState {
    pub conv: [Tensor; QKV],
    pub recurrent: Tensor,
}

fn f32_flat(t: &Tensor, len: usize, name: &str) -> Result<Tensor> {
    if t.elem_count() != len {
        candle_core::bail!(
            "glm5 kda {name} has {} elements, expected {len}",
            t.elem_count()
        );
    }
    t.to_dtype(DType::F32)?.flatten_all()?.contiguous()
}

impl KdaKernelWeights {
    /// Whether the kernels take a layer of `heads` local heads of `head_dim` with `conv_taps`-wide short convs.
    pub fn supports(heads: usize, head_dim: usize, conv_taps: usize) -> bool {
        heads > 0
            && heads.is_multiple_of(HEAD_ALIGN)
            && head_dim == HEAD_DIM
            && conv_taps == CONV_TAPS
    }

    pub fn new(spec: KdaKernelSpec<'_>) -> Result<Self> {
        if !Self::supports(spec.heads, HEAD_DIM, CONV_TAPS) {
            candle_core::bail!("glm5 kda kernels do not take {} local heads", spec.heads);
        }
        let layout = KdaProjLayout { heads: spec.heads };
        let lc = layout.conv_dim();
        let conv = [
            f32_flat(spec.conv[0], lc * CONV_TAPS, "q conv")?,
            f32_flat(spec.conv[1], lc * CONV_TAPS, "k conv")?,
            f32_flat(spec.conv[2], lc * CONV_TAPS, "v conv")?,
        ];
        let low_rank = |t: &Tensor, name: &str| -> Result<Tensor> {
            if t.dims() != [lc, HEAD_DIM] {
                candle_core::bail!(
                    "glm5 kda {name} is {:?}, expected [{lc}, {HEAD_DIM}]",
                    t.dims()
                );
            }
            t.to_dtype(DType::F16)?.contiguous()
        };
        Ok(Self {
            conv,
            f_b: low_rank(spec.f_b, "f_b")?,
            g_b: low_rank(spec.g_b, "g_b")?,
            dt_bias: f32_flat(spec.dt_bias, lc, "dt_bias")?,
            exp_a: f32_flat(spec.exp_a, spec.heads, "exp(A_log)")?,
            norm: f32_flat(spec.norm, HEAD_DIM, "o_norm")?,
            counters: Tensor::zeros(
                unsafe { ffi::mistralrs_glm5_kda_decode_counters(spec.heads as i32) } as usize,
                DType::I32,
                spec.dt_bias.device(),
            )?,
            layout,
            lower_bound: spec.lower_bound,
            rms_eps: spec.rms_eps,
        })
    }

    pub fn layout(&self) -> KdaProjLayout {
        self.layout
    }

    fn check_state(&self, state: &KdaState, batch: usize) -> Result<()> {
        let lc = self.layout.conv_dim();
        let conv_dims = [batch, lc, CONV_TAPS - 1];
        let rec_dims = [batch, self.layout.heads, HEAD_DIM, HEAD_DIM];
        for t in &state.conv {
            if t.dims() != conv_dims || t.dtype() != DType::F32 || !t.is_contiguous() {
                candle_core::bail!(
                    "glm5 kda conv state is {:?} {:?}, expected f32 {conv_dims:?}",
                    t.dims(),
                    t.dtype()
                );
            }
        }
        let r = &state.recurrent;
        if r.dims() != rec_dims || r.dtype() != DType::F32 || !r.is_contiguous() {
            candle_core::bail!(
                "glm5 kda state is {:?} {:?}, expected f32 {rec_dims:?}",
                r.dims(),
                r.dtype()
            );
        }
        Ok(())
    }

    fn check_rows(&self, t: &Tensor, rows: usize, width: usize, name: &str) -> Result<()> {
        if t.dims() != [rows, width] || t.dtype() != DType::F16 || !t.is_contiguous() {
            candle_core::bail!(
                "glm5 kda {name} is {:?} {:?}, expected contiguous f16 [{rows}, {width}]",
                t.dims(),
                t.dtype()
            );
        }
        Ok(())
    }

    pub fn ragged_row(&self, state: &KdaState) -> Result<RaggedKdaRow> {
        self.check_state(state, 1)?;
        Ok(RaggedKdaRow {
            conv_state: [
                dev_ptr(&state.conv[0])?,
                dev_ptr(&state.conv[1])?,
                dev_ptr(&state.conv[2])?,
            ],
            state: dev_ptr(&state.recurrent)?,
        })
    }

    fn args(&self, launch: &Launch<'_>) -> Result<ffi::KdaArgs> {
        let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
        let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
        let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
        let opt = |t: Option<&Tensor>| t.map_or(Ok(std::ptr::null()), ptr);
        let (conv_state, state, ragged) = match launch.state {
            LaunchState::Uniform(st) => (
                [
                    mut_f32(&st.conv[0])?,
                    mut_f32(&st.conv[1])?,
                    mut_f32(&st.conv[2])?,
                ],
                mut_f32(&st.recurrent)?,
                std::ptr::null(),
            ),
            LaunchState::Ragged(ptr) => (
                [std::ptr::null_mut(); QKV],
                std::ptr::null_mut(),
                ptr as *const RaggedKdaRow,
            ),
        };
        Ok(ffi::KdaArgs {
            proj: ptr(launch.proj)?,
            f_b_out: opt(launch.low_rank.map(|(f, _)| f))?,
            g_b_out: opt(launch.low_rank.map(|(_, g)| g))?,
            conv_w: [
                ptr_f32(&self.conv[0])?,
                ptr_f32(&self.conv[1])?,
                ptr_f32(&self.conv[2])?,
            ],
            f_b: ptr(&self.f_b)?,
            g_b: ptr(&self.g_b)?,
            dt_bias: ptr_f32(&self.dt_bias)?,
            exp_a: ptr_f32(&self.exp_a)?,
            norm_w: ptr_f32(&self.norm)?,
            conv_state,
            state,
            ragged,
            scratch: dev_ptr(launch.scratch)? as *mut f32,
            counters: dev_ptr(&self.counters)? as *mut i32,
            out: dev_ptr(launch.out)? as *mut core::ffi::c_void,
            batch: launch.batch as i32,
            seqlen: launch.seqlen as i32,
            heads: self.layout.heads as i32,
            proj_ld: self.layout.width() as i32,
            lower_bound: self.lower_bound,
            rms_eps: self.rms_eps,
        })
    }
}

enum LaunchState<'a> {
    Uniform(&'a KdaState),
    Ragged(u64),
}

struct Launch<'a> {
    proj: &'a Tensor,
    low_rank: Option<(&'a Tensor, &'a Tensor)>,
    state: LaunchState<'a>,
    scratch: &'a Tensor,
    out: &'a Tensor,
    batch: usize,
    seqlen: usize,
}

fn stream(device: &Device) -> Result<candle_core::cuda::cudarc::driver::sys::CUstream> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
}

/// One token per sequence: `proj: [B, width]` f16 rows of the merged projection; returns the gated RMSNorm output
/// `[B, LC]` f16 that feeds o_proj.
pub fn decode(w: &KdaKernelWeights, proj: &Tensor, state: &KdaState) -> Result<Tensor> {
    let batch = proj.dim(0)?;
    w.check_rows(proj, batch, w.layout.width(), "projection")?;
    w.check_state(state, batch)?;
    let scratch_floats = unsafe {
        ffi::mistralrs_glm5_kda_decode_scratch_floats(batch as i32, w.layout.heads as i32)
    };
    // Safety: the kernels write every element of both before reading it.
    let (scratch, out) = unsafe {
        (
            Tensor::empty(scratch_floats, DType::F32, proj.device())?,
            Tensor::empty((batch, w.layout.conv_dim()), DType::F16, proj.device())?,
        )
    };
    let args = w.args(&Launch {
        proj,
        low_rank: None,
        state: LaunchState::Uniform(state),
        scratch: &scratch,
        out: &out,
        batch,
        seqlen: 1,
    })?;
    let status = unsafe { ffi::mistralrs_glm5_kda_decode(&args, stream(proj.device())?) };
    if status != 0 {
        candle_core::bail!("glm5 kda decode failed with CUDA status {status}");
    }
    Ok(out)
}

pub fn decode_ragged(
    w: &KdaKernelWeights,
    proj: &Tensor,
    table: &Tensor,
    byte_offset: usize,
) -> Result<Tensor> {
    let batch = proj.dim(0)?;
    w.check_rows(proj, batch, w.layout.width(), "projection")?;
    let need_bytes = batch * std::mem::size_of::<RaggedKdaRow>();
    if table.dtype() != DType::U8
        || !table.is_contiguous()
        || !table.device().is_cuda()
        || byte_offset + need_bytes > table.elem_count()
    {
        candle_core::bail!(
            "glm5 kda ragged table {:?} {:?} cannot cover {need_bytes} bytes at {byte_offset}",
            table.dtype(),
            table.dims()
        );
    }
    let ragged_ptr = dev_ptr(table)? + byte_offset as u64;
    if !ragged_ptr.is_multiple_of(std::mem::align_of::<RaggedKdaRow>() as u64) {
        candle_core::bail!("glm5 kda ragged table pointer is unaligned");
    }
    let scratch_floats = unsafe {
        ffi::mistralrs_glm5_kda_decode_scratch_floats(batch as i32, w.layout.heads as i32)
    };
    let (scratch, out) = unsafe {
        (
            Tensor::empty(scratch_floats, DType::F32, proj.device())?,
            Tensor::empty((batch, w.layout.conv_dim()), DType::F16, proj.device())?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([proj, table, &scratch, &out])?;
    let args = w.args(&Launch {
        proj,
        low_rank: None,
        state: LaunchState::Ragged(ragged_ptr),
        scratch: &scratch,
        out: &out,
        batch,
        seqlen: 1,
    })?;
    let status = unsafe { ffi::mistralrs_glm5_kda_decode(&args, stream(proj.device())?) };
    if status != 0 {
        candle_core::bail!("glm5 kda ragged decode failed with CUDA status {status}");
    }
    Ok(out)
}

/// The f_b / g_b outputs of a prefill span, `[B * S, LC]` f16 each.
pub struct KdaLowRank<'a> {
    pub f_b_out: &'a Tensor,
    pub g_b_out: &'a Tensor,
}

/// `seqlen` tokens of `batch` sequences: `proj: [B * S, width]` f16 sequence-major rows; returns `[B * S, LC]` f16.
pub fn prefill(
    w: &KdaKernelWeights,
    proj: &Tensor,
    low_rank: KdaLowRank<'_>,
    state: &KdaState,
    seqlen: usize,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    if seqlen == 0 || !rows.is_multiple_of(seqlen) {
        candle_core::bail!(
            "glm5 kda prefill of {rows} rows does not split into sequences of {seqlen}"
        );
    }
    let batch = rows / seqlen;
    let lc = w.layout.conv_dim();
    w.check_rows(proj, rows, w.layout.width(), "projection")?;
    w.check_rows(low_rank.f_b_out, rows, lc, "f_b output")?;
    w.check_rows(low_rank.g_b_out, rows, lc, "g_b output")?;
    w.check_state(state, batch)?;
    let device = proj.device();
    let scratch_floats = unsafe {
        ffi::mistralrs_glm5_kda_prefill_scratch_floats(
            batch as i32,
            seqlen as i32,
            w.layout.heads as i32,
        )
    };
    let scratch = prefill_scratch(device, scratch_floats)?;
    let out = unsafe { Tensor::empty((rows, lc), DType::F16, device)? };
    let args = w.args(&Launch {
        proj,
        low_rank: Some((low_rank.f_b_out, low_rank.g_b_out)),
        state: LaunchState::Uniform(state),
        scratch: &scratch,
        out: &out,
        batch,
        seqlen,
    })?;
    let status = unsafe { ffi::mistralrs_glm5_kda_prefill(&args, stream(device)?) };
    if status != 0 {
        candle_core::bail!("glm5 kda prefill failed with CUDA status {status}");
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn prefill_with_prepare_mode(
    w: &KdaKernelWeights,
    proj: &Tensor,
    low_rank: KdaLowRank<'_>,
    state: &KdaState,
    seqlen: usize,
    use_ptx: bool,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    if seqlen == 0 || !rows.is_multiple_of(seqlen) {
        candle_core::bail!(
            "glm5 kda prefill of {rows} rows does not split into sequences of {seqlen}"
        );
    }
    let batch = rows / seqlen;
    let lc = w.layout.conv_dim();
    w.check_rows(proj, rows, w.layout.width(), "projection")?;
    w.check_rows(low_rank.f_b_out, rows, lc, "f_b output")?;
    w.check_rows(low_rank.g_b_out, rows, lc, "g_b output")?;
    w.check_state(state, batch)?;
    let device = proj.device();
    let scratch_floats = unsafe {
        ffi::mistralrs_glm5_kda_prefill_scratch_floats(
            batch as i32,
            seqlen as i32,
            w.layout.heads as i32,
        )
    };
    let scratch = prefill_scratch(device, scratch_floats)?;
    let out = unsafe { Tensor::empty((rows, lc), DType::F16, device)? };
    let args = w.args(&Launch {
        proj,
        low_rank: Some((low_rank.f_b_out, low_rank.g_b_out)),
        state: LaunchState::Uniform(state),
        scratch: &scratch,
        out: &out,
        batch,
        seqlen,
    })?;
    let status = unsafe {
        ffi::mistralrs_glm5_kda_prefill_prepare_mode(&args, i32::from(use_ptx), stream(device)?)
    };
    if status != 0 {
        candle_core::bail!("glm5 kda prefill (use_ptx={use_ptx}) failed with CUDA status {status}");
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{collections::HashMap, sync::Arc, time::Instant};

    use candle_core::{DType, Device, Result, Tensor};
    use mistralrs_quant::{Comm, Id, ShardedSafeTensors};

    use super::{CONV_TAPS, HEAD_DIM};
    use crate::models::glm5_next::{
        kda::{Glm5NextKda, Glm5NextKdaCache},
        Glm5NextConfig, Glm5NextLayerType,
    };

    pub(crate) const HIDDEN: usize = 4096;
    const TP1_HEADS: usize = 64;
    pub(crate) const TP4_HEADS: usize = 16;
    pub(crate) const TP8_HEADS: usize = 8;
    const SEED: u64 = 0x6c6d_3533_6b64_6131;
    const X_STD: f32 = 1.0;
    const PROJ_STD: f32 = 0.02;
    const CONV_STD: f32 = 0.4;
    const LOW_RANK_STD: f32 = 0.1;
    const DT_BIAS_MEAN: f32 = -0.5;
    const A_LOG_STD: f32 = 0.5;
    const NORM_STD: f32 = 0.1;
    const DECODE_STEPS: usize = 12;
    // Max abs error over the reference's max abs.
    const OUT_TOL: f32 = 5e-3;
    const STATE_TOL: f32 = 2e-3;
    const RAGGED_PAST: [usize; 4] = [0, 3, 17, 129];
    const RAGGED_PAD_ROWS: usize = 2;
    const BENCH_WARMUP: usize = 10;
    const BENCH_ITERS: usize = 200;
    const BENCH_PREFILL_ITERS: usize = 10;

    fn config(heads: usize) -> Glm5NextConfig {
        Glm5NextConfig {
            vocab_size: 32,
            hidden_size: HIDDEN,
            intermediate_size: 32,
            moe_intermediate_size: 16,
            num_hidden_layers: 1,
            nextn_predict_layers: 0,
            num_attention_heads: heads,
            n_shared_experts: 1,
            n_routed_experts: 8,
            routed_scaling_factor: 2.5,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            q_lora_rank: 8,
            kv_lora_rank: 8,
            qk_nope_head_dim: 8,
            qk_rope_head_dim: 0,
            v_head_dim: 8,
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 8,
            kpool_size: 4,
            linear_num_heads: heads,
            linear_head_dim: HEAD_DIM,
            linear_conv_kernel_dim: CONV_TAPS,
            kda_gate_lower_bound: -5.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 20,
            mhc_norm_eps: 1e-6,
            swiglu_limit: 10.0,
            shared_swiglu_limit: 10.0,
            max_position_embeddings: 1 << 20,
            tie_word_embeddings: false,
            layer_types: vec![Glm5NextLayerType::LinearAttention],
        }
    }

    fn randn(dev: &Device, std: f32, shape: &[usize], dtype: DType) -> Result<Tensor> {
        Tensor::randn(0f32, std, shape, dev)?.to_dtype(dtype)
    }

    pub(crate) fn kda_layer(dev: &Device, heads: usize) -> Result<Glm5NextKda> {
        let lc = heads * HEAD_DIM;
        let mut t = HashMap::new();
        for p in ["q_proj", "k_proj", "v_proj"] {
            t.insert(
                format!("{p}.weight"),
                randn(dev, PROJ_STD, &[lc, HIDDEN], DType::F16)?,
            );
        }
        t.insert(
            "o_proj.weight".into(),
            randn(dev, PROJ_STD, &[HIDDEN, lc], DType::F16)?,
        );
        for c in ["conv1d_q", "conv1d_k", "conv1d_v"] {
            t.insert(
                format!("{c}.weight"),
                randn(dev, CONV_STD, &[lc, 1, CONV_TAPS], DType::F32)?,
            );
        }
        for p in ["f_a_proj", "g_a_proj"] {
            t.insert(
                format!("{p}.weight"),
                randn(dev, PROJ_STD, &[HEAD_DIM, HIDDEN], DType::F16)?,
            );
        }
        for p in ["f_b_proj", "g_b_proj"] {
            t.insert(
                format!("{p}.weight"),
                randn(dev, LOW_RANK_STD, &[lc, HEAD_DIM], DType::F16)?,
            );
        }
        t.insert(
            "b_proj.weight".into(),
            randn(dev, PROJ_STD, &[heads, HIDDEN], DType::F16)?,
        );
        t.insert(
            "dt_bias".into(),
            (randn(dev, 1.0, &[lc], DType::F32)? + DT_BIAS_MEAN as f64)?,
        );
        t.insert(
            "ssm_a".into(),
            randn(dev, A_LOG_STD, &[heads], DType::F32)?.exp()?.neg()?,
        );
        t.insert(
            "norm.weight".into(),
            (randn(dev, NORM_STD, &[HEAD_DIM], DType::F32)? + 1.0)?,
        );
        let vb = ShardedSafeTensors::wrap(t, DType::F16, dev.clone());
        let comm = Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?);
        let kda = Glm5NextKda::load(vb, &config(heads), &comm)?
            .with_state_codec(crate::models::glm5_next::tuning::KdaStateCodec::F32);
        assert!(kda.has_v100_kernels(), "the V100 KDA path did not engage");
        Ok(kda)
    }

    pub(crate) fn device() -> Result<Device> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        Ok(dev)
    }

    fn rel_err(a: &Tensor, b: &Tensor) -> Result<(f32, f32)> {
        let a = a.to_dtype(DType::F32)?;
        let b = b.to_dtype(DType::F32)?;
        let abs = (&a - &b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let scale = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        Ok((abs, abs / scale.max(f32::MIN_POSITIVE)))
    }

    pub(crate) fn input(dev: &Device, batch: usize, tokens: usize) -> Result<Tensor> {
        randn(dev, X_STD, &[batch, tokens, HIDDEN], DType::F16)
    }

    fn state_err(fast: &Glm5NextKdaCache, slow: &Glm5NextKdaCache) -> Result<(f32, f32)> {
        let (Some(a), Some(b)) = (&fast.recurrent_state, &slow.recurrent_state) else {
            candle_core::bail!("missing recurrent state");
        };
        let (Some(ca), Some(cb)) = (&fast.conv_v, &slow.conv_v) else {
            candle_core::bail!("missing conv state");
        };
        let (_, conv_rel) = rel_err(ca, cb)?;
        assert!(conv_rel < 1e-6, "conv state differs: rel {conv_rel}");
        rel_err(a, b)
    }

    #[test]
    fn glm5_kda_v100_decode_matches_reference() -> Result<()> {
        let dev = device()?;
        // 70 rows take two decode launches of the per-head counters.
        let cases: &[(usize, &[usize])] = &[
            (TP4_HEADS, &[1, 8]),
            (TP8_HEADS, &[1, 8, 70]),
            (TP1_HEADS, &[1, 8]),
        ];
        for &(heads, batches) in cases {
            let kda = kda_layer(&dev, heads)?;
            for &batch in batches {
                let (mut fast, mut slow) =
                    (Glm5NextKdaCache::default(), Glm5NextKdaCache::default());
                let mut worst = (0f32, 0f32);
                for _ in 0..DECODE_STEPS {
                    let x = input(&dev, batch, 1)?;
                    let a = kda.forward(&x, &mut fast)?;
                    let b = kda.forward_reference(&x, &mut slow)?;
                    let (abs, rel) = rel_err(&a, &b)?;
                    worst = (worst.0.max(abs), worst.1.max(rel));
                }
                let (s_abs, s_rel) = state_err(&fast, &slow)?;
                println!(
                    "decode heads={heads} batch={batch} steps={DECODE_STEPS}: out max abs {:.3e} rel {:.3e}, state max abs {s_abs:.3e} rel {s_rel:.3e}",
                    worst.0, worst.1
                );
                assert!(worst.1 < OUT_TOL && s_rel < STATE_TOL);
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_v100_prefill_matches_reference() -> Result<()> {
        let dev = device()?;
        let cases: &[(usize, usize, &[usize])] = &[
            (TP4_HEADS, 1, &[1, 7, 31, 32, 33, 63, 64, 65, 300, 1024]),
            (TP4_HEADS, 2, &[37]),
            (TP8_HEADS, 1, &[7, 33, 300]),
            (TP1_HEADS, 1, &[64]),
        ];
        for &(heads, batch, lens) in cases {
            let kda = kda_layer(&dev, heads)?;
            for &tokens in lens {
                let x = input(&dev, batch, tokens)?;
                let (mut fast, mut slow) =
                    (Glm5NextKdaCache::default(), Glm5NextKdaCache::default());
                let a = kda.forward(&x, &mut fast)?;
                let b = kda.forward_reference(&x, &mut slow)?;
                let (abs, rel) = rel_err(&a, &b)?;
                let (s_abs, s_rel) = state_err(&fast, &slow)?;
                println!(
                    "prefill heads={heads} batch={batch} T={tokens}: out max abs {abs:.3e} rel {rel:.3e}, state max abs {s_abs:.3e} rel {s_rel:.3e}"
                );
                assert!(rel < OUT_TOL && s_rel < STATE_TOL);
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_v100_prepare_ptx_matches_legacy_and_reference() -> Result<()> {
        let dev = device()?;
        let cases: &[(usize, usize, &[usize])] = &[
            (TP4_HEADS, 1, &[1, 7, 31, 32, 33, 63, 64, 65, 300]),
            (TP4_HEADS, 2, &[37, 129]),
            (TP8_HEADS, 1, &[7, 64, 300]),
            (TP1_HEADS, 1, &[64]),
        ];
        for &(heads, batch, lens) in cases {
            let kda = kda_layer(&dev, heads)?;
            for &tokens in lens {
                let x = input(&dev, batch, tokens)?;
                let mut c_ptx = Glm5NextKdaCache::default();
                let mut c_leg = Glm5NextKdaCache::default();
                let mut c_ref = Glm5NextKdaCache::default();
                let out_ptx = kda.prefill_with_prepare_mode(&x, &mut c_ptx, true)?;
                let out_leg = kda.prefill_with_prepare_mode(&x, &mut c_leg, false)?;
                let out_ref = kda.forward_reference(&x, &mut c_ref)?;
                let (_, rel_pl) = rel_err(&out_ptx, &out_leg)?;
                let (_, st_pl) = state_err(&c_ptx, &c_leg)?;
                let (_, rel_pr) = rel_err(&out_ptx, &out_ref)?;
                let (_, st_pr) = state_err(&c_ptx, &c_ref)?;
                assert!(
                    rel_pl < OUT_TOL && st_pl < STATE_TOL && rel_pr < OUT_TOL && st_pr < STATE_TOL,
                    "heads={heads} B={batch} T={tokens}: ptx vs legacy ({rel_pl:.3e}, {st_pl:.3e}), ptx vs ref ({rel_pr:.3e}, {st_pr:.3e})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_v100_prefill_then_decode_matches_reference() -> Result<()> {
        let dev = device()?;
        for (heads, spans) in [(TP4_HEADS, [300usize, 2, 129]), (TP8_HEADS, [5, 64, 1])] {
            let kda = kda_layer(&dev, heads)?;
            let (mut fast, mut slow) = (Glm5NextKdaCache::default(), Glm5NextKdaCache::default());
            let mut worst = (0f32, 0f32);
            let mut feed = |x: &Tensor, worst: &mut (f32, f32)| -> Result<()> {
                let a = kda.forward(x, &mut fast)?;
                let b = kda.forward_reference(x, &mut slow)?;
                let (abs, rel) = rel_err(&a, &b)?;
                *worst = (worst.0.max(abs), worst.1.max(rel));
                Ok(())
            };
            for tokens in spans {
                feed(&input(&dev, 1, tokens)?, &mut worst)?;
                for _ in 0..DECODE_STEPS / 2 {
                    feed(&input(&dev, 1, 1)?, &mut worst)?;
                }
            }
            let (s_abs, s_rel) = state_err(&fast, &slow)?;
            println!(
                "prefill+decode heads={heads} spans={spans:?}: out max abs {:.3e} rel {:.3e}, state max abs {s_abs:.3e} rel {s_rel:.3e}",
                worst.0, worst.1
            );
            assert!(worst.1 < OUT_TOL && s_rel < STATE_TOL);
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_v100_ragged_decode_matches_sequential() -> Result<()> {
        let dev = device()?;
        let row_bytes = std::mem::size_of::<super::RaggedKdaRow>();
        let byte_offset = RAGGED_PAD_ROWS * row_bytes;
        for heads in [TP4_HEADS, TP8_HEADS, TP1_HEADS] {
            let kda = kda_layer(&dev, heads)?;
            let mut ragged: Vec<Glm5NextKdaCache> =
                (0..RAGGED_PAST.len()).map(|_| Default::default()).collect();
            let mut sequential: Vec<Glm5NextKdaCache> =
                (0..RAGGED_PAST.len()).map(|_| Default::default()).collect();
            for (i, &tokens) in RAGGED_PAST.iter().enumerate() {
                if tokens > 0 {
                    let x = input(&dev, 1, tokens)?;
                    let _ = kda.forward(&x, &mut ragged[i])?;
                    let _ = kda.forward(&x, &mut sequential[i])?;
                }
            }
            let mut bytes = vec![0u8; byte_offset];
            for cache in &mut ragged {
                let row = kda.ragged_row(cache, &dev)?;
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        (&row as *const super::RaggedKdaRow).cast::<u8>(),
                        row_bytes,
                    )
                };
                bytes.extend_from_slice(raw);
            }
            let table = Tensor::from_slice(&bytes, bytes.len(), &dev)?;
            let mut worst = (0f32, 0f32);
            for _ in 0..DECODE_STEPS {
                let x = input(&dev, RAGGED_PAST.len(), 1)?;
                let got = kda.forward_ragged(&x, &table, byte_offset)?;
                let mut rows = Vec::with_capacity(RAGGED_PAST.len());
                for (i, cache) in sequential.iter_mut().enumerate() {
                    rows.push(kda.forward(&x.narrow(0, i, 1)?.contiguous()?, cache)?);
                }
                let want = Tensor::cat(&rows, 0)?;
                let (abs, rel) = rel_err(&got, &want)?;
                worst = (worst.0.max(abs), worst.1.max(rel));
            }
            let mut worst_state = (0f32, 0f32);
            let mut worst_conv = 0f32;
            for (r, s) in ragged.iter().zip(&sequential) {
                let (Some(ra), Some(sa)) = (&r.recurrent_state, &s.recurrent_state) else {
                    candle_core::bail!("missing recurrent state");
                };
                let (Some(rc), Some(sc)) = (&r.conv_v, &s.conv_v) else {
                    candle_core::bail!("missing conv state");
                };
                let (abs, rel) = rel_err(ra, sa)?;
                let (_, crel) = rel_err(rc, sc)?;
                worst_state = (worst_state.0.max(abs), worst_state.1.max(rel));
                worst_conv = worst_conv.max(crel);
            }
            println!(
                "ragged decode heads={heads} past={RAGGED_PAST:?} steps={DECODE_STEPS}: out max abs {:.3e} rel {:.3e}, state max abs {:.3e} rel {:.3e}, conv rel {worst_conv:.3e}",
                worst.0, worst.1, worst_state.0, worst_state.1
            );
            assert!(worst.1 < OUT_TOL && worst_state.1 < STATE_TOL && worst_conv < STATE_TOL);
        }
        Ok(())
    }

    pub(crate) fn time_us(
        dev: &Device,
        iters: usize,
        mut f: impl FnMut() -> Result<()>,
    ) -> Result<f64> {
        for _ in 0..BENCH_WARMUP.min(iters) {
            f()?;
        }
        dev.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        dev.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1e6 / iters as f64)
    }

    #[test]
    fn glm5_kda_v100_fused_f16_scratch_and_8192_span() -> Result<()> {
        let scratch_4k_tp8 =
            unsafe { super::ffi::mistralrs_glm5_kda_prefill_scratch_floats(1, 4096, 8) } * 4;
        let scratch_8k_tp8 =
            unsafe { super::ffi::mistralrs_glm5_kda_prefill_scratch_floats(1, 8192, 8) } * 4;
        let scratch_8k_tp4 =
            unsafe { super::ffi::mistralrs_glm5_kda_prefill_scratch_floats(1, 8192, 16) } * 4;
        // Fused prep eliminates q/k/v/g/beta scratch (freeing ~40 MiB at 4K TP8, ~80 MiB at 8K TP8).
        assert!(
            scratch_4k_tp8 <= 62 << 20,
            "4K TP8 scratch {scratch_4k_tp8} exceeds 62 MiB"
        );
        assert!(
            scratch_8k_tp8 <= 124 << 20,
            "8K TP8 scratch {scratch_8k_tp8} exceeds 124 MiB"
        );
        assert!(
            scratch_8k_tp4 <= 248 << 20,
            "8K TP4 scratch {scratch_8k_tp4} exceeds 248 MiB"
        );

        let dev = device()?;
        let kda = kda_layer(&dev, TP8_HEADS)?;
        let x = input(&dev, 1, 8192)?;
        let mut full_cache = Glm5NextKdaCache::default();
        let full_out = kda.forward(&x, &mut full_cache)?;

        let mut split_cache = Glm5NextKdaCache::default();
        let a = kda.forward(&x.narrow(1, 0, 4096)?.contiguous()?, &mut split_cache)?;
        let b = kda.forward(&x.narrow(1, 4096, 4096)?.contiguous()?, &mut split_cache)?;
        let split_out = Tensor::cat(&[a, b], 1)?;

        let (_, out_rel) = rel_err(&full_out, &split_out)?;
        let (_, st_rel) = state_err(&full_cache, &split_cache)?;
        assert!(
            out_rel < OUT_TOL && st_rel < STATE_TOL,
            "8192-row single pass vs 2x4096 mismatch: out_rel={out_rel} st_rel={st_rel}"
        );
        Ok(())
    }

    #[test]
    #[ignore]
    fn glm5_kda_v100_bench() -> Result<()> {
        let dev = device()?;
        for heads in [TP4_HEADS, TP8_HEADS] {
            let kda = kda_layer(&dev, heads)?;
            for batch in [1, 8] {
                let x = input(&dev, batch, 1)?;
                let mut cache = Glm5NextKdaCache::default();
                let full = time_us(&dev, BENCH_ITERS, || {
                    kda.forward(&x, &mut cache).map(|_| ())
                })?;
                let proj = time_us(&dev, BENCH_ITERS, || kda.project(&x).map(|_| ()))?;
                let gated = Tensor::zeros((batch, 1, heads * HEAD_DIM), DType::F16, &dev)?;
                let o = time_us(&dev, BENCH_ITERS, || {
                    kda.o_proj().forward(&gated).map(|_| ())
                })?;
                let mut slow = Glm5NextKdaCache::default();
                let reference = time_us(&dev, BENCH_PREFILL_ITERS, || {
                    kda.forward_reference(&x, &mut slow).map(|_| ())
                })?;
                println!(
                    "bench decode heads={heads} M={batch}: layer {full:.1} us (in-proj GEMV {proj:.1}, o_proj {o:.1}, rest {:.1}); candle reference {reference:.1} us",
                    full - proj - o
                );
            }
            for tokens in [1024usize, 4096] {
                let x = input(&dev, 1, tokens)?;
                let full = time_us(&dev, BENCH_PREFILL_ITERS, || {
                    let mut c = Glm5NextKdaCache::default();
                    kda.forward(&x, &mut c).map(|_| ())
                })?;
                let proj = time_us(&dev, BENCH_PREFILL_ITERS, || kda.project(&x).map(|_| ()))?;
                let gated = Tensor::zeros((1, tokens, heads * HEAD_DIM), DType::F16, &dev)?;
                let o = time_us(&dev, BENCH_PREFILL_ITERS, || {
                    kda.o_proj().forward(&gated).map(|_| ())
                })?;
                println!(
                    "bench prefill heads={heads} T={tokens}: layer {:.3} ms (in-proj GEMM {:.3}, o_proj {:.3}, rest {:.3})",
                    full / 1e3,
                    proj / 1e3,
                    o / 1e3,
                    (full - proj - o) / 1e3
                );
            }
        }
        Ok(())
    }
}
