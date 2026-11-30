//! Launch wrappers for the Qwen4-Exp CUDA kernels in `qwen4_exp.cu`.
#![allow(clippy::cast_possible_truncation)]

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};

pub(crate) const PLE_MAX_NGRAM: usize = 8;
pub(crate) const PLE_MAX_HEADS: usize = 64;
pub(crate) const QSA_HEAD_DIM: usize = 128;
pub(crate) const QSA_RAW_TAIL_RATIO: usize = 4;
pub(crate) const QSA_RAW_TAIL_TOKENS: usize = QSA_RAW_TAIL_RATIO - 1;
pub(crate) const QSA_MAX_INDEX_HEADS: usize = 8;
// The block selection reads score rows as float4.
const QSA_SCORE_STRIDE_ALIGN: usize = 4;
pub(crate) const ATTN_HEAD_DIM: usize = 256;
const ATTN_TARGET_CTAS: usize = 256;
const ATTN_MIN_ITEMS_PER_SPLIT: usize = 64;
const ATTN_MAX_SPLITS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4Tokens {
    pub tok_seq: u64,
    pub tok_local: u64,
    pub seq_start: u64,
    pub seq_len: u64,
    pub n_tokens: i32,
    pub n_seqs: i32,
    pub q_len: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4Paged {
    pub block_tables: u64,
    pub kv_lens: u64,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4RawTail {
    raw_key: u64,
    cos: u64,
    sin: u64,
    tail_raw: u64,
    tail_rope: u64,
    slots: u64,
    block_keys: u64,
    norm_weight: u64,
    slot_mapping: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4PleHashParams {
    pub multipliers: [u64; PLE_MAX_NGRAM],
    pub vocab_sizes: [u64; PLE_MAX_HEADS],
    pub offsets: [u64; PLE_MAX_HEADS],
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub num_heads: i32,
    pub eos: u32,
}

mod ffi {
    use super::{Q4Paged, Q4PleHashParams, Q4RawTail, Q4Tokens};
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn qwen4_hc_norm(
            x: *const c_void,
            weight: *const f32,
            out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_hc_mix(
            xn: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            tokens: i32,
            hc: i32,
            hidden: i32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_mtp_add_hc_norm(
            hidden_in: *const c_void,
            embeds: *const c_void,
            weight: *const f32,
            res_out: *mut c_void,
            xn_out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_hc_combine(
            res: *const c_void,
            block_out: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_ple_hash(
            tokens: *const u32,
            layout: Q4Tokens,
            hist_pool: *const f32,
            slots: *const u32,
            hist_len: i32,
            params: *const Q4PleHashParams,
            rows_out: *mut i64,
            stream: i64,
        );
        pub(super) fn qwen4_ple_hist_update(
            tokens: *const u32,
            layout: Q4Tokens,
            hist_pool: *mut f32,
            slots: *const u32,
            hist_len: i32,
            stream: i64,
        );
        pub(super) fn qwen4_ple_gather(
            rows: *const i64,
            n_lookups: i32,
            shard_ptrs: *const u64,
            shard_starts: *const i64,
            n_shards: i32,
            head_dim: i32,
            out: *mut c_void,
            stream: i64,
        );
        pub(super) fn qwen4_ple_gather_quant(
            rows: *const i64,
            n_lookups: i32,
            data: *const u8,
            scales: *const c_void,
            head_dim: i32,
            format: i32,
            out: *mut c_void,
            stream: i64,
        );
        #[cfg(any(feature = "cutile", all(test, feature = "v100")))]
        pub(super) fn qwen4_qsa_topk(
            scores: *const f32,
            score_stride: i32,
            layout: Q4Tokens,
            paged: Q4Paged,
            ratio: i32,
            topk: i32,
            selected: *mut i32,
            n_selected: *mut i32,
            stream: i64,
        );
        pub(super) fn qwen4_ple_gate(
            key: *const c_void,
            hidden_states: *const c_void,
            value: *const c_void,
            w_key: *const f32,
            w_query: *const f32,
            w_conv: *const f32,
            gated_out: *mut c_void,
            normed_out: *mut c_void,
            tokens: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_ple_conv(
            normed: *const c_void,
            gated: *const c_void,
            residual: *const c_void,
            weight: *const c_void,
            state_pool: *mut c_void,
            slots: *const u32,
            out: *mut c_void,
            layout: Q4Tokens,
            channels: i32,
            kernel_size: i32,
            dilation: i32,
            state_len: i32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_qsa_aux_write(
            raw_key: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            slot_mapping: *const i64,
            aux: *mut c_void,
            n_tokens: i32,
            key_dim: i32,
            half_rot: i32,
            aux_dim: i32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_qsa_finalize(
            aux: *const c_void,
            block_keys: *mut c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            norm_weight: *const f32,
            ratio: i32,
            half_rot: i32,
            aux_dim: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_qsa_raw_tail(
            args: Q4RawTail,
            layout: Q4Tokens,
            paged: Q4Paged,
            half_rot: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_embed_shard(
            ids: *const u32,
            weight: *const c_void,
            out: *mut c_void,
            tokens: i32,
            hidden_vecs: i32,
            start: i64,
            rows: i64,
            stream: i64,
        );
        pub(super) fn qwen4_qsa_select(
            q: *const c_void,
            block_keys: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            scores: *mut f32,
            score_stride: i32,
            n_heads: i32,
            ratio: i32,
            topk: i32,
            key_dim: i32,
            selected: *mut i32,
            n_selected: *mut i32,
            dtype: i32,
            stream: i64,
        );
        pub(super) fn qwen4_qsa_attention(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            selected: *const i32,
            n_selected: *const i32,
            topk: i32,
            ratio: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            splits: i32,
            items_per_split: i32,
            interleaved: i32,
            scale: f32,
            flashinfer_layout: i32,
            out: *mut c_void,
            part_acc: *mut f32,
            part_ml: *mut f32,
            dtype: i32,
            stream: i64,
        );
    }
}

/// Device address of a tensor's first element. The tensor must stay alive while it is used.
pub(crate) fn dev_ptr(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::BF16 => ptr!(half::bf16),
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::U8 => ptr!(u8),
        DType::F8E4M3 => ptr!(float8::F8E4M3),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

fn opt_ptr(t: Option<&Tensor>) -> Result<u64> {
    t.map_or(Ok(0), dev_ptr)
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F32 => Ok(2),
        other => candle_core::bail!("Qwen4-Exp CUDA kernels do not support {other:?}"),
    }
}

fn half_dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        other => candle_core::bail!("Qwen4-Exp QSA kernels require f16/bf16, got {other:?}"),
    }
}

fn empty(shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    // Safety: every element is written by the kernel before it is read.
    unsafe { Tensor::empty(shape, dtype, device) }
}

/// Device-side token layout; `None` fields mean decode, where token `t` is sequence `t`'s new token.
#[derive(Clone)]
pub(crate) struct TokenLayout {
    pub tok_seq: Option<Tensor>,
    pub tok_local: Option<Tensor>,
    pub seq_start: Option<Tensor>,
    pub seq_len: Option<Tensor>,
    /// Kv length after this step per sequence; `None` means the paged metadata's own lengths.
    pub kv_lens: Option<Tensor>,
    pub n_tokens: usize,
    pub n_seqs: usize,
    // Tokens per sequence of the rectangular (tensor-free) layout
    pub q_len: usize,
    pub raw_tail: Option<std::sync::Arc<QsaTailLayout>>,
    #[cfg(feature = "cutile")]
    pub cutile: Option<CutileTokens>,
}

pub(crate) struct QsaTailLayout {
    pub owners: Vec<(usize, u32)>,
    pub spans: Vec<(usize, usize)>,
    pub kv_lens: Vec<usize>,
    pub capacity: usize,
    pub slots: Tensor,
}

/// Prefill metadata of the cuTile QSA kernels: score tiles `[n, 4]` (first token, sequence, tokens,
/// first position) of one sequence each, and `[tokens, 2]` (sequence or -1, kv position) rows.
#[cfg(feature = "cutile")]
#[derive(Clone)]
pub(crate) struct CutileTokens {
    pub tiles: Tensor,
    pub tokens: Tensor,
}

#[cfg(feature = "cutile")]
impl CutileTokens {
    fn from_host(
        seqs: &[(usize, usize)],
        kv_lens: &[usize],
        n_tokens: usize,
        device: &Device,
    ) -> Result<Self> {
        let tile_tokens = mistralrs_quant::cutile::QSA_SCORE_TOKENS;
        let mut tokens = vec![[-1i32, 0]; n_tokens];
        let mut tiles = Vec::new();
        for (seq, (&(start, len), &kv_len)) in seqs.iter().zip(kv_lens).enumerate() {
            let pos0 = kv_len - len;
            for local in 0..len {
                tokens[start + local] = [seq as i32, (pos0 + local) as i32];
            }
            for first in (0..len).step_by(tile_tokens) {
                tiles.extend([
                    (start + first) as i32,
                    seq as i32,
                    tile_tokens.min(len - first) as i32,
                    (pos0 + first) as i32,
                ]);
            }
        }
        let n_tiles = tiles.len() / 4;
        Ok(Self {
            tiles: Tensor::from_vec(tiles, (n_tiles, 4), device)?,
            tokens: Tensor::from_vec(tokens.concat(), (n_tokens, 2), device)?,
        })
    }
}

impl TokenLayout {
    /// `q_len` consecutive new tokens per sequence (decode is `q_len` 1); kv lengths come from the paged
    /// metadata, so nothing is staged from the host and the layout is graph-safe.
    pub(crate) fn rectangular(n_seqs: usize, q_len: usize) -> Self {
        Self {
            tok_seq: None,
            tok_local: None,
            seq_start: None,
            seq_len: None,
            kv_lens: None,
            n_tokens: n_seqs * q_len,
            n_seqs,
            q_len,
            raw_tail: None,
            #[cfg(feature = "cutile")]
            cutile: None,
        }
    }

    /// `seqs[i]` is `(start, len)` on the flattened token axis, `kv_lens[i]` its kv length after this step.
    pub(crate) fn from_host(
        seqs: &[(usize, usize)],
        kv_lens: &[usize],
        n_tokens: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut tok_seq = vec![-1i32; n_tokens];
        let mut tok_local = vec![0i32; n_tokens];
        for (seq, &(start, len)) in seqs.iter().enumerate() {
            for local in 0..len {
                tok_seq[start + local] = seq as i32;
                tok_local[start + local] = local as i32;
            }
        }
        let starts = seqs.iter().map(|(s, _)| *s as i32).collect::<Vec<_>>();
        let lens = seqs.iter().map(|(_, l)| *l as i32).collect::<Vec<_>>();
        Ok(Self {
            tok_seq: Some(Tensor::from_vec(tok_seq, n_tokens, device)?),
            tok_local: Some(Tensor::from_vec(tok_local, n_tokens, device)?),
            seq_start: Some(Tensor::from_vec(starts, seqs.len(), device)?),
            seq_len: Some(Tensor::from_vec(lens, seqs.len(), device)?),
            kv_lens: Some(Tensor::from_vec(
                kv_lens.iter().map(|l| *l as u32).collect::<Vec<_>>(),
                kv_lens.len(),
                device,
            )?),
            n_tokens,
            n_seqs: seqs.len(),
            q_len: 1,
            raw_tail: None,
            #[cfg(feature = "cutile")]
            cutile: Some(CutileTokens::from_host(seqs, kv_lens, n_tokens, device)?),
        })
    }

    pub(crate) fn ffi(&self) -> Result<Q4Tokens> {
        Ok(Q4Tokens {
            tok_seq: opt_ptr(self.tok_seq.as_ref())?,
            tok_local: opt_ptr(self.tok_local.as_ref())?,
            seq_start: opt_ptr(self.seq_start.as_ref())?,
            seq_len: opt_ptr(self.seq_len.as_ref())?,
            n_tokens: self.n_tokens as i32,
            n_seqs: self.n_seqs as i32,
            q_len: self.q_len as i32,
        })
    }
}

/// 32-bit `[seqs, max_blocks]` block tables and `[seqs]` kv lengths after this step.
pub(crate) struct PagedView<'a> {
    pub block_tables: &'a Tensor,
    pub kv_lens: &'a Tensor,
    pub block_size: usize,
}

impl PagedView<'_> {
    pub(crate) fn ffi(&self) -> Result<Q4Paged> {
        Ok(Q4Paged {
            block_tables: dev_ptr(self.block_tables)?,
            kv_lens: dev_ptr(self.kv_lens)?,
            max_blocks_per_seq: self.block_tables.dim(1)? as i32,
            block_size: self.block_size as i32,
        })
    }
}

/// Grouped RMSNorm over each of the `hc` streams of `x: [tokens, hc * hidden]`.
pub(crate) fn hc_norm(x: &Tensor, weight: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
    let x = x.contiguous()?;
    let width = x.dim(candle_core::D::Minus1)?;
    let rows = x.elem_count() / (width / hc);
    let out = empty(x.dims(), x.dtype(), x.device())?;
    unsafe {
        ffi::qwen4_hc_norm(
            dev_ptr(&x)? as *const _,
            dev_ptr(weight)? as *const f32,
            dev_ptr(&out)? as *mut _,
            rows as i32,
            hc as i32,
            (width / hc) as i32,
            eps as f32,
            dtype_code(x.dtype())?,
            stream(x.device())?,
        );
    }
    Ok(out)
}

pub(crate) fn mtp_add_hc_norm(
    hidden_in: &Tensor,
    embeds: &Tensor,
    weight: &Tensor,
    hc: usize,
    eps: f64,
    out_shape: &[usize],
) -> Result<(Tensor, Tensor)> {
    let hidden_in = hidden_in.contiguous()?;
    let embeds = embeds.contiguous()?;
    let hidden = embeds.dim(candle_core::D::Minus1)?;
    let rows = hidden_in.elem_count() / hidden;
    let res = empty(out_shape, hidden_in.dtype(), hidden_in.device())?;
    let xn = empty(out_shape, hidden_in.dtype(), hidden_in.device())?;
    unsafe {
        ffi::qwen4_mtp_add_hc_norm(
            dev_ptr(&hidden_in)? as *const _,
            dev_ptr(&embeds)? as *const _,
            dev_ptr(weight)? as *const f32,
            dev_ptr(&res)? as *mut _,
            dev_ptr(&xn)? as *mut _,
            rows as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(hidden_in.dtype())?,
            stream(hidden_in.device())?,
        );
    }
    Ok((res, xn))
}

/// Mean over streams of `xn * sigmoid(gate)`: `[.., hc * hidden] -> [.., hidden]`.
pub(crate) fn hc_mix(xn: &Tensor, gate: &Tensor, hc: usize) -> Result<Tensor> {
    let xn = xn.contiguous()?;
    let gate = gate.contiguous()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    let mut shape = xn.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = hidden;
    let out = empty(&shape, xn.dtype(), xn.device())?;
    unsafe {
        ffi::qwen4_hc_mix(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&gate)? as *const _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            hc as i32,
            hidden as i32,
            dtype_code(xn.dtype())?,
            stream(xn.device())?,
        );
    }
    Ok(out)
}

/// `res + block_out * 2 * sigmoid(inject / hc)` per stream, plus the next mixer's grouped norm.
pub(crate) fn hc_combine(
    res: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let res = res.contiguous()?;
    let block_out = block_out.contiguous()?;
    let inject = inject.contiguous()?;
    let width = res.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let rows = res.elem_count() / hidden;
    let out = empty(res.dims(), res.dtype(), res.device())?;
    let xn = next_norm
        .map(|_| empty(res.dims(), res.dtype(), res.device()))
        .transpose()?;
    unsafe {
        ffi::qwen4_hc_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(&block_out)? as *const _,
            dev_ptr(&inject)? as *const _,
            dev_ptr(&out)? as *mut _,
            opt_ptr(next_norm)? as *const f32,
            opt_ptr(xn.as_ref())? as *mut _,
            rows as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(res.dtype())?,
            stream(res.device())?,
        );
    }
    Ok((out, xn))
}

/// `[tokens, heads]` table rows from each token's n-gram context; also advances `hist_pool`.
pub(crate) fn ple_hash(
    tokens: &Tensor,
    layout: &TokenLayout,
    hist_pool: &Tensor,
    slots: &Tensor,
    params: &Q4PleHashParams,
) -> Result<Tensor> {
    let tokens = tokens.flatten_all()?.contiguous()?;
    let device = tokens.device();
    let hist_len = hist_pool.dim(1)?;
    let rows = empty(
        &[layout.n_tokens, params.num_heads as usize],
        DType::I64,
        device,
    )?;
    let ffi_layout = layout.ffi()?;
    unsafe {
        ffi::qwen4_ple_hash(
            dev_ptr(&tokens)? as *const u32,
            ffi_layout,
            dev_ptr(hist_pool)? as *const f32,
            dev_ptr(slots)? as *const u32,
            hist_len as i32,
            params as *const Q4PleHashParams,
            dev_ptr(&rows)? as *mut i64,
            stream(device)?,
        );
        ffi::qwen4_ple_hist_update(
            dev_ptr(&tokens)? as *const u32,
            ffi_layout,
            dev_ptr(hist_pool)? as *mut f32,
            dev_ptr(slots)? as *const u32,
            hist_len as i32,
            stream(device)?,
        );
    }
    Ok(rows)
}

/// Gather 16-bit rows from shard base addresses the device can dereference (ATS/HMM).
pub(crate) fn ple_gather(
    rows: &Tensor,
    shard_ptrs: &Tensor,
    shard_starts: &Tensor,
    head_dim: usize,
    dtype: DType,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let out = empty(&[tokens, heads * head_dim], dtype, rows.device())?;
    unsafe {
        ffi::qwen4_ple_gather(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(shard_ptrs)? as *const u64,
            dev_ptr(shard_starts)? as *const i64,
            shard_ptrs.dim(0)? as i32,
            head_dim as i32,
            dev_ptr(&out)? as *mut _,
            stream(rows.device())?,
        );
    }
    Ok(out)
}

/// Row encodings of the device-resident n-gram table; values match `Q4_PLE_FMT_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleTableFormat {
    Q8 = 0,
    Q4 = 1,
    Iq4Nl = 2,
}

/// Gather and dequantize rows from the device-resident table into `[tokens, heads * head_dim]` bf16.
pub(crate) fn ple_gather_quant(
    rows: &Tensor,
    data: &Tensor,
    scales: Option<&Tensor>,
    head_dim: usize,
    format: PleTableFormat,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let out = empty(&[tokens, heads * head_dim], DType::BF16, rows.device())?;
    unsafe {
        ffi::qwen4_ple_gather_quant(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(data)? as *const u8,
            dev_ptr(scales.unwrap_or(data))? as *const _,
            head_dim as i32,
            format as i32,
            dev_ptr(&out)? as *mut _,
            stream(rows.device())?,
        );
    }
    Ok(out)
}

pub(crate) struct PleGateWeights<'a> {
    pub key: &'a Tensor,
    pub query: &'a Tensor,
    pub conv: &'a Tensor,
}

/// Returns `(gated, gated_normed)`, both `[tokens, hc * hidden]`.
pub(crate) fn ple_gate(
    key: &Tensor,
    hidden_states: &Tensor,
    value: &Tensor,
    weights: PleGateWeights<'_>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let key = key.contiguous()?;
    let hidden_states = hidden_states.contiguous()?;
    let value = value.contiguous()?;
    let hidden = value.dim(candle_core::D::Minus1)?;
    let tokens = value.elem_count() / hidden;
    let gated = empty(key.dims(), key.dtype(), key.device())?;
    let normed = empty(key.dims(), key.dtype(), key.device())?;
    unsafe {
        ffi::qwen4_ple_gate(
            dev_ptr(&key)? as *const _,
            dev_ptr(&hidden_states)? as *const _,
            dev_ptr(&value)? as *const _,
            dev_ptr(weights.key)? as *const f32,
            dev_ptr(weights.query)? as *const f32,
            dev_ptr(weights.conv)? as *const f32,
            dev_ptr(&gated)? as *mut _,
            dev_ptr(&normed)? as *mut _,
            tokens as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(key.dtype())?,
            stream(key.device())?,
        );
    }
    Ok((gated, normed))
}

pub(crate) struct PleConvArgs<'a> {
    pub normed: &'a Tensor,
    pub gated: &'a Tensor,
    pub residual: &'a Tensor,
    pub weight: &'a Tensor,
    pub state_pool: &'a Tensor,
    pub slots: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub dilation: usize,
}

/// `residual + gated + silu(conv(normed))`, advancing the pooled conv state in place.
pub(crate) fn ple_conv(args: PleConvArgs<'_>) -> Result<Tensor> {
    let normed = args.normed.contiguous()?;
    let gated = args.gated.contiguous()?;
    let residual = args.residual.contiguous()?;
    let (channels, kernel_size) = args.weight.dims2()?;
    let state_len = args.state_pool.dim(2)?;
    let out = empty(residual.dims(), residual.dtype(), residual.device())?;
    unsafe {
        ffi::qwen4_ple_conv(
            dev_ptr(&normed)? as *const _,
            dev_ptr(&gated)? as *const _,
            dev_ptr(&residual)? as *const _,
            dev_ptr(args.weight)? as *const _,
            dev_ptr(args.state_pool)? as *mut _,
            dev_ptr(args.slots)? as *const u32,
            dev_ptr(&out)? as *mut _,
            args.layout.ffi()?,
            channels as i32,
            kernel_size as i32,
            args.dilation as i32,
            state_len as i32,
            dtype_code(residual.dtype())?,
            stream(residual.device())?,
        );
    }
    Ok(out)
}

/// Embeddings of `ids` from the rows `[start, start + rows)` of the table; other tokens give zero rows.
pub(crate) fn embed_shard(ids: &Tensor, weight: &Tensor, start: usize) -> Result<Tensor> {
    const VEC_HALVES: usize = 8;
    let (rows, hidden) = weight.dims2()?;
    if !hidden.is_multiple_of(VEC_HALVES) || !matches!(weight.dtype(), DType::F16 | DType::BF16) {
        candle_core::bail!("vocab-sharded embedding needs a f16 or bf16 table with 16-byte rows");
    }
    let weight = weight.contiguous()?;
    let ids = ids.to_dtype(DType::U32)?.contiguous()?;
    let mut shape = ids.dims().to_vec();
    shape.push(hidden);
    let out = empty(&shape, weight.dtype(), weight.device())?;
    unsafe {
        ffi::qwen4_embed_shard(
            dev_ptr(&ids)? as *const u32,
            dev_ptr(&weight)? as *const _,
            dev_ptr(&out)? as *mut _,
            ids.elem_count() as i32,
            (hidden / VEC_HALVES) as i32,
            start as i64,
            rows as i64,
            stream(weight.device())?,
        );
    }
    Ok(out)
}

/// Store `[raw key | cos | sin]` of every token at its slot of the aux cache.
pub(crate) fn qsa_aux_write(
    raw_key: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    slot_mapping: &Tensor,
    aux: &Tensor,
) -> Result<()> {
    let raw_key = raw_key.contiguous()?;
    let cos = cos.contiguous()?;
    let sin = sin.contiguous()?;
    if slot_mapping.dtype() != DType::I64 {
        candle_core::bail!(
            "QSA expects i64 slot mappings, got {:?}",
            slot_mapping.dtype()
        );
    }
    let slot_mapping = slot_mapping.flatten_all()?;
    let n_tokens = slot_mapping.dim(0)?;
    let key_dim = raw_key.elem_count() / n_tokens;
    let half_rot = cos.elem_count() / n_tokens;
    unsafe {
        ffi::qwen4_qsa_aux_write(
            dev_ptr(&raw_key)? as *const _,
            dev_ptr(&cos)? as *const _,
            dev_ptr(&sin)? as *const _,
            dev_ptr(&slot_mapping)? as *const i64,
            dev_ptr(aux)? as *mut _,
            n_tokens as i32,
            key_dim as i32,
            half_rot as i32,
            aux.dim(candle_core::D::Minus1)? as i32,
            half_dtype_code(aux.dtype())?,
            stream(aux.device())?,
        );
    }
    Ok(())
}

pub(crate) struct QsaShape {
    pub ratio: usize,
    pub topk: usize,
    pub half_rot: usize,
    pub n_index_heads: usize,
}

pub(crate) struct QsaFinalizeArgs<'a> {
    pub aux: &'a Tensor,
    pub block_keys: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub norm_weight: &'a Tensor,
    pub shape: &'a QsaShape,
    pub eps: f64,
}

pub(crate) struct QsaRawTailArgs<'a> {
    pub raw_key: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub tail_raw: &'a Tensor,
    pub tail_rope: &'a Tensor,
    pub slots: &'a Tensor,
    /// Negative entries mark padding rows that must leave the tail and block keys alone.
    pub slot_mapping: Option<&'a Tensor>,
    pub block_keys: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub norm_weight: &'a Tensor,
    pub shape: &'a QsaShape,
    pub eps: f64,
}

pub(crate) fn qsa_raw_tail(args: QsaRawTailArgs<'_>) -> Result<()> {
    let raw_key = args.raw_key.contiguous()?;
    let cos = args.cos.contiguous()?;
    let sin = args.sin.contiguous()?;
    let half_rot = args.shape.half_rot;
    if args.shape.ratio != QSA_RAW_TAIL_RATIO
        || half_rot == 0
        || half_rot > QSA_HEAD_DIM / 2
        || !half_rot.is_multiple_of(4)
        || args.tail_raw.dims() != [args.tail_rope.dim(0)?, QSA_RAW_TAIL_TOKENS, QSA_HEAD_DIM]
        || args.tail_rope.dim(1)? != 2 * half_rot
        || args.slots.elem_count() != args.layout.n_seqs
        || args.slots.dtype() != DType::U32
        || raw_key.elem_count() != args.layout.n_tokens * QSA_HEAD_DIM
        || cos.elem_count() != args.layout.n_tokens * half_rot
        || sin.elem_count() != args.layout.n_tokens * half_rot
    {
        candle_core::bail!("invalid QSA raw-tail shape");
    }
    unsafe {
        ffi::qwen4_qsa_raw_tail(
            Q4RawTail {
                raw_key: dev_ptr(&raw_key)?,
                cos: dev_ptr(&cos)?,
                sin: dev_ptr(&sin)?,
                tail_raw: dev_ptr(args.tail_raw)?,
                tail_rope: dev_ptr(args.tail_rope)?,
                slots: dev_ptr(args.slots)?,
                block_keys: dev_ptr(args.block_keys)?,
                norm_weight: dev_ptr(args.norm_weight)?,
                slot_mapping: args.slot_mapping.map_or(Ok(0), dev_ptr)?,
            },
            args.layout.ffi()?,
            args.paged.ffi()?,
            half_rot as i32,
            args.eps as f32,
            half_dtype_code(raw_key.dtype())?,
            stream(raw_key.device())?,
        );
    }
    Ok(())
}

/// Pool, normalize and rotate the key of every compressed block this step completes.
pub(crate) fn qsa_finalize(args: QsaFinalizeArgs<'_>) -> Result<()> {
    let QsaFinalizeArgs {
        aux,
        block_keys,
        layout,
        paged,
        norm_weight,
        shape,
        eps,
    } = args;
    unsafe {
        ffi::qwen4_qsa_finalize(
            dev_ptr(aux)? as *const _,
            dev_ptr(block_keys)? as *mut _,
            layout.ffi()?,
            paged.ffi()?,
            dev_ptr(norm_weight)? as *const f32,
            shape.ratio as i32,
            shape.half_rot as i32,
            aux.dim(candle_core::D::Minus1)? as i32,
            eps as f32,
            half_dtype_code(aux.dtype())?,
            stream(aux.device())?,
        );
    }
    Ok(())
}

/// Per-query top-k blocks as `(selected [tokens, topk], n_selected [tokens])`, both i32.
pub(crate) fn qsa_select(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
) -> Result<(Tensor, Tensor)> {
    if shape.n_index_heads > QSA_MAX_INDEX_HEADS || q.dim(candle_core::D::Minus1)? != QSA_HEAD_DIM {
        candle_core::bail!(
            "QSA selection supports at most {QSA_MAX_INDEX_HEADS} indexer heads of dim {QSA_HEAD_DIM}"
        );
    }
    let q = q.contiguous()?;
    let device = q.device();
    let n_tokens = layout.n_tokens;
    let score_stride = max_blocks
        .max(shape.topk + 1)
        .next_multiple_of(QSA_SCORE_STRIDE_ALIGN);
    let scores = empty(&[n_tokens, score_stride], DType::F32, device)?;
    let selected = empty(&[n_tokens, shape.topk], DType::I32, device)?;
    let n_selected = empty(&[n_tokens], DType::I32, device)?;
    unsafe {
        ffi::qwen4_qsa_select(
            dev_ptr(&q)? as *const _,
            dev_ptr(block_keys)? as *const _,
            layout.ffi()?,
            paged.ffi()?,
            dev_ptr(&scores)? as *mut f32,
            score_stride as i32,
            shape.n_index_heads as i32,
            shape.ratio as i32,
            shape.topk as i32,
            block_keys.dim(candle_core::D::Minus1)? as i32,
            dev_ptr(&selected)? as *mut i32,
            dev_ptr(&n_selected)? as *mut i32,
            half_dtype_code(block_keys.dtype())?,
            stream(device)?,
        );
    }
    Ok((selected, n_selected))
}

/// cuTile scoring plus the CUDA top-k, for prefill layouts on devices with the tile JIT.
pub(crate) fn qsa_select_cutile(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "cutile")]
    {
        let (Some(meta), Device::Cuda(dev)) = (layout.cutile.as_ref(), q.device()) else {
            return Ok(None);
        };
        if q.dtype() != DType::BF16
            || shape.n_index_heads != mistralrs_quant::cutile::QSA_INDEX_HEADS
            || q.dim(candle_core::D::Minus1)? != mistralrs_quant::cutile::QSA_INDEX_DIM
            || !mistralrs_quant::cutile::jit_available(dev)
        {
            return Ok(None);
        }
        let q = q.contiguous()?;
        let n_tokens = layout.n_tokens;
        let score_stride = max_blocks.max(shape.topk + 1);
        let scores = empty(&[n_tokens, score_stride], DType::F32, q.device())?;
        let block_tables = paged.block_tables.contiguous()?;
        let tile_paged = mistralrs_quant::cutile::QsaPaged {
            block_tables: &block_tables,
            max_blocks_per_seq: block_tables.dim(1)?,
            block_size: paged.block_size,
        };
        mistralrs_quant::cutile::cutile_qsa_score(
            &mistralrs_quant::cutile::QsaScoreArgs {
                q: &q,
                block_keys,
                paged: &tile_paged,
                tiles: &meta.tiles,
                scores: &scores,
                max_blocks,
                ratio: shape.ratio,
                topk: shape.topk,
            },
            dev,
        )?;
        let selected = empty(&[n_tokens, shape.topk], DType::I32, q.device())?;
        let n_selected = empty(&[n_tokens], DType::I32, q.device())?;
        unsafe {
            ffi::qwen4_qsa_topk(
                dev_ptr(&scores)? as *const f32,
                score_stride as i32,
                layout.ffi()?,
                paged.ffi()?,
                shape.ratio as i32,
                shape.topk as i32,
                dev_ptr(&selected)? as *mut i32,
                dev_ptr(&n_selected)? as *mut i32,
                stream(q.device())?,
            );
        }
        Ok(Some((selected, n_selected)))
    }
    #[cfg(not(feature = "cutile"))]
    {
        let _ = (q, block_keys, layout, paged, shape, max_blocks);
        Ok(None)
    }
}

/// cuTile sparse attention for prefill layouts on devices with the tile JIT.
pub(crate) fn qsa_attention_cutile(args: &QsaAttentionArgs<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "cutile")]
    {
        let (Some(meta), Device::Cuda(dev)) = (args.layout.cutile.as_ref(), args.q.device()) else {
            return Ok(None);
        };
        let (_, n_q_heads, head_dim) = args.q.dims3()?;
        if args.q.dtype() != DType::BF16
            || args.key_cache.rank() != 4
            || head_dim != mistralrs_quant::cutile::QSA_ATTN_HEAD_DIM
            || n_q_heads % args.n_kv_heads != 0
            || !mistralrs_quant::cutile::jit_available(dev)
        {
            return Ok(None);
        }
        let block_tables = args.paged.block_tables.contiguous()?;
        let tile_paged = mistralrs_quant::cutile::QsaPaged {
            block_tables: &block_tables,
            max_blocks_per_seq: block_tables.dim(1)?,
            block_size: args.paged.block_size,
        };
        let out = mistralrs_quant::cutile::cutile_qsa_attention(
            &mistralrs_quant::cutile::QsaAttentionArgs {
                q: &args.q.contiguous()?,
                key_cache: args.key_cache,
                value_cache: args.value_cache,
                paged: &tile_paged,
                selected: args.selected,
                n_selected: args.n_selected,
                tokens: &meta.tokens,
                n_kv_heads: args.n_kv_heads,
                ratio: args.shape.ratio,
                scale: args.scale,
            },
            dev,
        )?;
        Ok(Some(out))
    }
    #[cfg(not(feature = "cutile"))]
    {
        let _ = args;
        Ok(None)
    }
}

pub(crate) struct QsaAttentionArgs<'a> {
    pub q: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub selected: &'a Tensor,
    pub n_selected: &'a Tensor,
    pub shape: &'a QsaShape,
    pub n_kv_heads: usize,
    pub scale: f32,
}

/// Attention of `q: [tokens, q_heads, 256]` over each query's selected blocks plus its tail.
pub(crate) fn qsa_attention(args: QsaAttentionArgs<'_>) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    if let Some(y) = crate::v100::qsa_backend::AttnBackend::from_env().attention(&args)? {
        return Ok(y);
    }
    qsa_attention_scalar(args)
}

/// The per-query scalar kernel behind [`qsa_attention`].
pub(crate) fn qsa_attention_scalar(args: QsaAttentionArgs<'_>) -> Result<Tensor> {
    let q = args.q.contiguous()?;
    let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!("QSA attention requires head dim {ATTN_HEAD_DIM}, got {head_dim}");
    }
    let device = q.device();
    let flashinfer_layout = args.key_cache.rank() == 4;
    let max_items = args.shape.topk * args.shape.ratio + args.shape.ratio - 1;
    let ctas = n_tokens * args.n_kv_heads;
    let splits = ATTN_TARGET_CTAS
        .div_ceil(ctas.max(1))
        .min(max_items.div_ceil(ATTN_MIN_ITEMS_PER_SPLIT))
        .clamp(1, ATTN_MAX_SPLITS);
    let items_per_split = max_items.div_ceil(splits);
    let out = empty(q.dims(), q.dtype(), device)?;
    let (part_acc, part_ml) = if splits > 1 {
        let rows = n_tokens * n_q_heads * splits;
        (
            Some(empty(&[rows, ATTN_HEAD_DIM], DType::F32, device)?),
            Some(empty(&[rows, 2], DType::F32, device)?),
        )
    } else {
        (None, None)
    };
    unsafe {
        ffi::qwen4_qsa_attention(
            dev_ptr(&q)? as *const _,
            dev_ptr(args.key_cache)? as *const _,
            dev_ptr(args.value_cache)? as *const _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            dev_ptr(args.selected)? as *const i32,
            dev_ptr(args.n_selected)? as *const i32,
            args.shape.topk as i32,
            args.shape.ratio as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            splits as i32,
            items_per_split as i32,
            // Splits sized for the full budget leave short decode contexts on one or two CTAs; V100 deals items
            // round-robin.
            i32::from(crate::v100::enabled()),
            args.scale,
            i32::from(flashinfer_layout),
            dev_ptr(&out)? as *mut _,
            opt_ptr(part_acc.as_ref())? as *mut f32,
            opt_ptr(part_ml.as_ref())? as *mut f32,
            half_dtype_code(q.dtype())?,
            stream(device)?,
        );
    }
    Ok(out)
}

#[cfg(all(test, feature = "v100"))]
#[path = "qwen4_exp_selection_tests.rs"]
mod selection_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK_SIZE: usize = 4;
    const RATIO: usize = 4;
    const HALF_ROT: usize = 32;
    const TOKENS: usize = 8;
    const SLOTS: usize = 12;
    const REPLACED_TOKENS: usize = 2;

    #[test]
    fn embed_shards_sum_to_the_full_table_lookup() -> Result<()> {
        const VOCAB: usize = 64;
        const HIDDEN: usize = 24;
        const WORLD: usize = 4;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        for dtype in [DType::F16, DType::BF16] {
            let table = Tensor::from_vec(
                (0..VOCAB * HIDDEN)
                    .map(|i| (i as f32 * 0.37).sin())
                    .collect::<Vec<_>>(),
                (VOCAB, HIDDEN),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?;
            let ids = Tensor::from_vec(
                vec![0u32, 15, 16, 31, 32, 47, 48, 63, 5, 5],
                (2, 5),
                &Device::Cpu,
            )?;
            let want = table
                .index_select(&ids.flatten_all()?, 0)?
                .reshape((2, 5, HIDDEN))?
                .to_dtype(DType::F32)?
                .to_vec3::<f32>()?;
            let ids = ids.to_device(&device)?;
            let rows = VOCAB / WORLD;
            let mut sum: Option<Tensor> = None;
            for rank in 0..WORLD {
                let shard = table.narrow(0, rank * rows, rows)?.to_device(&device)?;
                let owned = embed_shard(&ids, &shard, rank * rows)?;
                assert_eq!(owned.dims(), [2, 5, HIDDEN]);
                let owned = owned.to_dtype(DType::F32)?;
                sum = Some(match sum {
                    Some(sum) => (sum + owned)?,
                    None => owned,
                });
            }
            assert_eq!(
                sum.unwrap().to_device(&Device::Cpu)?.to_vec3::<f32>()?,
                want
            );
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    mod block_rope {
        use super::*;

        const PAGE_SIZE: usize = 8;
        const PAGE_COUNT: usize = 6;
        const SEQ_LENS: [usize; 3] = [13, 9, 7];
        const CHUNKS: [[usize; 3]; 3] = [[3, 5, 2], [4, 1, 3], [6, 3, 2]];
        const PAGE_TABLES: [[u32; 2]; 3] = [[4, 1], [0, 5], [3, 2]];
        const COMPACT_ROPE: usize = 2 * HALF_ROT / RATIO;
        const ROLLBACK_START: usize = 5;

        struct Caches {
            aux: [Tensor; 2],
            keys: [Tensor; 2],
            tables: Tensor,
            weight: Tensor,
            shape: QsaShape,
        }

        struct Step<'a> {
            raw: &'a Tensor,
            cos: &'a Tensor,
            sin: &'a Tensor,
            indices: &'a [u32],
            slots: &'a [i64],
            seqs: &'a [(usize, usize)],
            kv_lens: &'a [usize],
        }

        impl Caches {
            fn new(dtype: DType, device: &Device) -> Result<Self> {
                let slots = PAGE_SIZE * PAGE_COUNT;
                let make_aux = |rope| {
                    Tensor::zeros((slots, QSA_HEAD_DIM + rope), dtype, &Device::Cpu)?
                        .to_device(device)
                };
                let make_keys = || {
                    Tensor::zeros((slots / RATIO, QSA_HEAD_DIM), dtype, &Device::Cpu)?
                        .to_device(device)
                };
                Ok(Self {
                    aux: [make_aux(2 * HALF_ROT)?, make_aux(COMPACT_ROPE)?],
                    keys: [make_keys()?, make_keys()?],
                    tables: Tensor::new(&PAGE_TABLES, device)?,
                    weight: Tensor::ones(QSA_HEAD_DIM, DType::F32, device)?,
                    shape: QsaShape {
                        ratio: RATIO,
                        topk: 1,
                        half_rot: HALF_ROT,
                        n_index_heads: 1,
                    },
                })
            }

            fn write_step(&self, step: Step<'_>) -> Result<()> {
                let device = self.aux[0].device();
                let n_tokens = step.indices.len();
                let indices = Tensor::new(step.indices, &Device::Cpu)?;
                let raw = step.raw.index_select(&indices, 0)?.to_device(device)?;
                let cos = step.cos.index_select(&indices, 0)?.to_device(device)?;
                let sin = step.sin.index_select(&indices, 0)?.to_device(device)?;
                let slots = Tensor::new(step.slots, device)?;
                let kv_lens = Tensor::new(
                    step.kv_lens
                        .iter()
                        .map(|&len| len as u32)
                        .collect::<Vec<_>>(),
                    device,
                )?;
                let layout = TokenLayout::from_host(step.seqs, step.kv_lens, n_tokens, device)?;
                let paged = PagedView {
                    block_tables: &self.tables,
                    kv_lens: &kv_lens,
                    block_size: PAGE_SIZE,
                };
                for (aux, keys) in self.aux.iter().zip(&self.keys) {
                    qsa_aux_write(&raw, &cos, &sin, &slots, aux)?;
                    let before = aux
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?;
                    qsa_finalize(QsaFinalizeArgs {
                        aux,
                        block_keys: keys,
                        layout: &layout,
                        paged: &paged,
                        norm_weight: &self.weight,
                        shape: &self.shape,
                        eps: 1e-6,
                    })?;
                    assert_eq!(
                        aux.to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .to_vec2::<f32>()?,
                        before
                    );
                }
                let dense = self.aux[0]
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                let compact = self.aux[1]
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                for (old, new) in dense.iter().zip(&compact) {
                    assert_eq!(&old[..QSA_HEAD_DIM], &new[..QSA_HEAD_DIM]);
                }
                for start in (0..PAGE_SIZE * PAGE_COUNT).step_by(RATIO) {
                    let rope = compact[start..start + RATIO]
                        .iter()
                        .flat_map(|row| row[QSA_HEAD_DIM..].iter().copied())
                        .collect::<Vec<_>>();
                    assert_eq!(&dense[start][QSA_HEAD_DIM..], rope.as_slice());
                }
                assert_eq!(
                    self.keys[0]
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?,
                    self.keys[1]
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?
                );
                Ok(())
            }

            fn compare_selection(&self, raw: &Tensor) -> Result<()> {
                let total = SEQ_LENS.iter().sum::<usize>();
                let device = self.aux[0].device();
                let q = raw.to_device(device)?.reshape((total, 1, QSA_HEAD_DIM))?;
                let seqs = full_seqs();
                let layout = TokenLayout::from_host(&seqs, &SEQ_LENS, total, device)?;
                let kv_lens = Tensor::new(SEQ_LENS.map(|len| len as u32).as_slice(), device)?;
                let paged = PagedView {
                    block_tables: &self.tables,
                    kv_lens: &kv_lens,
                    block_size: PAGE_SIZE,
                };
                let select =
                    |keys| qsa_select(&q, keys, &layout, &paged, &self.shape, SEQ_LENS[0] / RATIO);
                let (old_indices, old_counts) = select(&self.keys[0])?;
                let (new_indices, new_counts) = select(&self.keys[1])?;
                let counts = old_counts.to_vec1::<i32>()?;
                assert_eq!(counts, new_counts.to_vec1::<i32>()?);
                let old_indices = old_indices.to_vec2::<i32>()?;
                let new_indices = new_indices.to_vec2::<i32>()?;
                for ((old, new), count) in old_indices.iter().zip(&new_indices).zip(counts) {
                    let count =
                        usize::try_from(count).expect("selection count must be nonnegative");
                    assert!(count <= self.shape.topk);
                    assert!(count <= old.len() && count <= new.len());
                    assert_eq!(&old[..count], &new[..count]);
                }
                Ok(())
            }
        }

        fn full_seqs() -> Vec<(usize, usize)> {
            let mut start = 0;
            SEQ_LENS
                .into_iter()
                .map(|len| {
                    let seq = (start, len);
                    start += len;
                    seq
                })
                .collect()
        }

        fn slot(seq: usize, pos: usize) -> i64 {
            i64::from(PAGE_TABLES[seq][pos / PAGE_SIZE]) * PAGE_SIZE as i64
                + (pos % PAGE_SIZE) as i64
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn qsa_raw_tail_ragged_fragments_reordering_and_slot_reuse_match_dense() -> Result<()> {
            let device = Device::new_cuda(0)?;
            let total = SEQ_LENS.iter().sum::<usize>() + SEQ_LENS.len();
            let full = full_seqs();
            const TAIL_CAPACITY: usize = 5;
            const STATE_SLOTS: [u32; 3] = [3, 0, 4];
            for dtype in [DType::F16, DType::BF16] {
                eprintln!("raw_tail dtype={dtype:?} start");
                let tensor = |width: usize, scale: f32| {
                    Tensor::from_vec(
                        (0..total * width)
                            .map(|i| (i as f32 * scale).sin())
                            .collect::<Vec<_>>(),
                        (total, width),
                        &Device::Cpu,
                    )?
                    .to_dtype(dtype)
                };
                let raw = tensor(QSA_HEAD_DIM, 0.019)?;
                let cos = tensor(HALF_ROT, 0.031)?;
                let sin = tensor(HALF_ROT, 0.053)?;
                let zeros =
                    |dims: &[usize]| Tensor::zeros(dims, dtype, &Device::Cpu)?.to_device(&device);
                let aux = zeros(&[PAGE_COUNT * PAGE_SIZE, QSA_HEAD_DIM + 2 * HALF_ROT])?;
                let dense_keys = zeros(&[PAGE_COUNT * PAGE_SIZE / RATIO, QSA_HEAD_DIM])?;
                let tail_keys = zeros(dense_keys.dims())?;
                let mut tail_raw = zeros(&[TAIL_CAPACITY, QSA_RAW_TAIL_TOKENS, QSA_HEAD_DIM])?;
                let mut tail_rope = zeros(&[TAIL_CAPACITY, 2 * HALF_ROT])?;
                let weight = Tensor::from_vec(
                    (0..QSA_HEAD_DIM)
                        .map(|i| 1.0 + i as f32 * 0.001)
                        .collect::<Vec<_>>(),
                    QSA_HEAD_DIM,
                    &device,
                )?;
                let shape = QsaShape {
                    ratio: RATIO,
                    topk: 1,
                    half_rot: HALF_ROT,
                    n_index_heads: 1,
                };
                let mut seen = [0; SEQ_LENS.len()];
                let run = |order: &[usize], lens: &[usize], starts: &[usize]| -> Result<()> {
                    let decode = order.iter().all(|&seq| lens[seq] == 1);
                    let mut indices = if decode { Vec::new() } else { vec![0u32] };
                    let mut physical_slots = if decode { Vec::new() } else { vec![-1i64] };
                    let mut spans = Vec::new();
                    let mut kv = Vec::new();
                    let mut table_rows = Vec::new();
                    let mut state_slots = Vec::new();
                    for &seq in order {
                        let len = lens[seq];
                        let start = starts[seq];
                        spans.push((indices.len(), len));
                        kv.push(start + len);
                        table_rows.push(PAGE_TABLES[seq]);
                        state_slots.push(STATE_SLOTS[seq]);
                        for pos in start..start + len {
                            indices.push((full[seq].0 + pos) as u32);
                            physical_slots.push(slot(seq, pos));
                        }
                        if !decode {
                            indices.push(0);
                            physical_slots.push(-1);
                        }
                    }
                    let indices = Tensor::new(indices.as_slice(), &Device::Cpu)?;
                    let raw = raw.index_select(&indices, 0)?.to_device(&device)?;
                    let cos = cos.index_select(&indices, 0)?.to_device(&device)?;
                    let sin = sin.index_select(&indices, 0)?.to_device(&device)?;
                    let tables = Tensor::from_vec(
                        table_rows.iter().flatten().copied().collect::<Vec<_>>(),
                        (table_rows.len(), PAGE_TABLES[0].len()),
                        &device,
                    )?;
                    let kv_gpu = Tensor::new(
                        kv.iter().map(|&len| len as u32).collect::<Vec<_>>(),
                        &device,
                    )?;
                    let slots = Tensor::new(state_slots.as_slice(), &device)?;
                    let layout = if decode {
                        TokenLayout::rectangular(order.len(), 1)
                    } else {
                        TokenLayout::from_host(&spans, &kv, raw.dim(0)?, &device)?
                    };
                    let paged = PagedView {
                        block_tables: &tables,
                        kv_lens: &kv_gpu,
                        block_size: PAGE_SIZE,
                    };
                    qsa_aux_write(
                        &raw,
                        &cos,
                        &sin,
                        &Tensor::new(physical_slots.as_slice(), &device)?,
                        &aux,
                    )?;
                    qsa_finalize(QsaFinalizeArgs {
                        aux: &aux,
                        block_keys: &dense_keys,
                        layout: &layout,
                        paged: &paged,
                        norm_weight: &weight,
                        shape: &shape,
                        eps: 1e-6,
                    })?;
                    qsa_raw_tail(QsaRawTailArgs {
                        raw_key: &raw,
                        cos: &cos,
                        sin: &sin,
                        tail_raw: &tail_raw,
                        tail_rope: &tail_rope,
                        slots: &slots,
                        slot_mapping: None,
                        block_keys: &tail_keys,
                        layout: &layout,
                        paged: &paged,
                        norm_weight: &weight,
                        shape: &shape,
                        eps: 1e-6,
                    })?;
                    assert_eq!(
                        dense_keys
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .to_vec2::<f32>()?,
                        tail_keys
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .to_vec2::<f32>()?
                    );
                    let raw_rows = tail_raw
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec3::<f32>()?;
                    let rope_rows = tail_rope
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?;
                    let source_raw = raw
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?;
                    let source_cos = cos
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?;
                    let source_sin = sin
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?;
                    for (row, &seq) in order.iter().enumerate() {
                        let end = kv[row];
                        let group_start = end - end % RATIO;
                        for pos in group_start.max(starts[seq])..end {
                            assert_eq!(
                                raw_rows[STATE_SLOTS[seq] as usize][pos % RATIO],
                                source_raw[spans[row].0 + pos - starts[seq]]
                            );
                        }
                        if starts[seq] == 0 {
                            for row in end % RATIO..QSA_RAW_TAIL_TOKENS {
                                assert!(raw_rows[STATE_SLOTS[seq] as usize][row]
                                    .iter()
                                    .all(|&value| value == 0.0));
                            }
                        }
                        if end % RATIO != 0 && group_start >= starts[seq] {
                            let first = spans[row].0 + group_start - starts[seq];
                            assert_eq!(
                                &rope_rows[STATE_SLOTS[seq] as usize][..HALF_ROT],
                                source_cos[first].as_slice()
                            );
                            assert_eq!(
                                &rope_rows[STATE_SLOTS[seq] as usize][HALF_ROT..],
                                source_sin[first].as_slice()
                            );
                        }
                    }
                    let q = raw.reshape((layout.n_tokens, 1, QSA_HEAD_DIM))?;
                    let select =
                        |keys| qsa_select(&q, keys, &layout, &paged, &shape, SEQ_LENS[0] / RATIO);
                    let (old, old_counts) = select(&dense_keys)?;
                    let (new, new_counts) = select(&tail_keys)?;
                    let counts = old_counts.to_vec1::<i32>()?;
                    assert_eq!(counts, new_counts.to_vec1::<i32>()?);
                    let old = old.to_vec2::<i32>()?;
                    let new = new.to_vec2::<i32>()?;
                    for ((old, new), count) in old.iter().zip(&new).zip(counts) {
                        let count = usize::try_from(count).expect("nonnegative selection count");
                        assert!(count <= shape.topk);
                        assert_eq!(&old[..count], &new[..count]);
                    }
                    Ok(())
                };
                for (chunk, lens) in CHUNKS.iter().enumerate() {
                    let order = if chunk == 1 { [2, 0, 1] } else { [0, 1, 2] };
                    run(&order, lens, &seen)?;
                    for (seen, len) in seen.iter_mut().zip(lens) {
                        *seen += len;
                    }
                }
                run(&[1, 2, 0], &[1; 3], &seen)?;
                run(&[2], &[0, 0, 1], &[0; 3])?;
                let raw_extra = zeros(&[2, QSA_RAW_TAIL_TOKENS, QSA_HEAD_DIM])?;
                let rope_extra = zeros(&[2, 2 * HALF_ROT])?;
                let before_raw = tail_raw
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec3::<f32>()?;
                let before_rope = tail_rope
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                tail_raw = Tensor::cat(
                    &[
                        tail_raw.to_device(&Device::Cpu)?,
                        raw_extra.to_device(&Device::Cpu)?,
                    ],
                    0,
                )?
                .to_device(&device)?;
                tail_rope = Tensor::cat(
                    &[
                        tail_rope.to_device(&Device::Cpu)?,
                        rope_extra.to_device(&Device::Cpu)?,
                    ],
                    0,
                )?
                .to_device(&device)?;
                assert_eq!(
                    &tail_raw
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec3::<f32>()?[..TAIL_CAPACITY],
                    before_raw.as_slice()
                );
                assert_eq!(
                    &tail_rope
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?[..TAIL_CAPACITY],
                    before_rope.as_slice()
                );
                eprintln!("raw_tail dtype={dtype:?} passed");
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn qsa_block_rope_ragged_fragments_and_rollback_match_dense() -> Result<()> {
            let device = Device::new_cuda(0)?;
            let total = SEQ_LENS.iter().sum::<usize>();
            let seqs = full_seqs();
            for dtype in [DType::F16, DType::BF16] {
                eprintln!("block_rope dtype={dtype:?} start");
                let mut raw_values = (0..total * QSA_HEAD_DIM)
                    .map(|i| (i as f32 / QSA_HEAD_DIM as f32).sin())
                    .collect::<Vec<_>>();
                let mut cos_values = (0..total * HALF_ROT)
                    .map(|i| (i as f32 / HALF_ROT as f32).cos())
                    .collect::<Vec<_>>();
                let mut sin_values = (0..total * HALF_ROT)
                    .map(|i| (i as f32 / HALF_ROT as f32).sin())
                    .collect::<Vec<_>>();
                let tensors = |raw: &[f32], cos: &[f32], sin: &[f32]| {
                    Ok::<_, candle_core::Error>((
                        Tensor::new(raw, &Device::Cpu)?
                            .reshape((total, QSA_HEAD_DIM))?
                            .to_dtype(dtype)?,
                        Tensor::new(cos, &Device::Cpu)?
                            .reshape((total, HALF_ROT))?
                            .to_dtype(dtype)?,
                        Tensor::new(sin, &Device::Cpu)?
                            .reshape((total, HALF_ROT))?
                            .to_dtype(dtype)?,
                    ))
                };
                let (raw, cos, sin) = tensors(&raw_values, &cos_values, &sin_values)?;
                let caches = Caches::new(dtype, &device)?;
                let mut seen = [0; SEQ_LENS.len()];
                for lengths in CHUNKS {
                    let mut indices = vec![0];
                    let mut slots = vec![-1];
                    let mut ranges = Vec::new();
                    for (seq, &len) in lengths.iter().enumerate() {
                        ranges.push((indices.len(), len));
                        for pos in seen[seq]..seen[seq] + len {
                            indices.push((seqs[seq].0 + pos) as u32);
                            slots.push(slot(seq, pos));
                        }
                        seen[seq] += len;
                        indices.push(0);
                        slots.push(-1);
                    }
                    caches.write_step(Step {
                        raw: &raw,
                        cos: &cos,
                        sin: &sin,
                        indices: &indices,
                        slots: &slots,
                        seqs: &ranges,
                        kv_lens: &seen,
                    })?;
                }
                assert_eq!(seen, SEQ_LENS);
                caches.compare_selection(&raw)?;
                for pos in ROLLBACK_START..SEQ_LENS[0] {
                    for value in &mut raw_values[pos * QSA_HEAD_DIM..(pos + 1) * QSA_HEAD_DIM] {
                        *value = -*value;
                    }
                    for value in &mut cos_values[pos * HALF_ROT..(pos + 1) * HALF_ROT] {
                        *value = -*value;
                    }
                    for value in &mut sin_values[pos * HALF_ROT..(pos + 1) * HALF_ROT] {
                        *value = -*value;
                    }
                }
                let (raw, cos, sin) = tensors(&raw_values, &cos_values, &sin_values)?;
                let indices = (ROLLBACK_START..SEQ_LENS[0])
                    .map(|pos| pos as u32)
                    .collect::<Vec<_>>();
                let slots = (ROLLBACK_START..SEQ_LENS[0])
                    .map(|pos| slot(0, pos))
                    .collect::<Vec<_>>();
                let ranges = [(0, indices.len()), (indices.len(), 0), (indices.len(), 0)];
                caches.write_step(Step {
                    raw: &raw,
                    cos: &cos,
                    sin: &sin,
                    indices: &indices,
                    slots: &slots,
                    seqs: &ranges,
                    kv_lens: &SEQ_LENS,
                })?;
                let fresh = Caches::new(dtype, &device)?;
                let indices = (0..total as u32).collect::<Vec<_>>();
                let slots = SEQ_LENS
                    .iter()
                    .enumerate()
                    .flat_map(|(seq, &len)| (0..len).map(move |pos| slot(seq, pos)))
                    .collect::<Vec<_>>();
                fresh.write_step(Step {
                    raw: &raw,
                    cos: &cos,
                    sin: &sin,
                    indices: &indices,
                    slots: &slots,
                    seqs: &seqs,
                    kv_lens: &SEQ_LENS,
                })?;
                for (old, new) in caches.keys.iter().zip(&fresh.keys) {
                    assert_eq!(
                        old.to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .to_vec2::<f32>()?,
                        new.to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .to_vec2::<f32>()?
                    );
                }
                caches.compare_selection(&raw)?;
                eprintln!("block_rope dtype={dtype:?} passed");
            }
            Ok(())
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn qsa_reopened_block_matches_fresh_prefill() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let aux_dim = QSA_HEAD_DIM + 2 * HALF_ROT;
        let head_dim = u32::try_from(QSA_HEAD_DIM).unwrap();
        let half_rot = u32::try_from(HALF_ROT).unwrap();
        let raw = (Tensor::arange(0u32, u32::try_from(TOKENS).unwrap() * head_dim, &device)?
            .to_dtype(DType::F32)?
            .reshape((TOKENS, QSA_HEAD_DIM))?
            / f64::from(head_dim))?
        .sin()?
        .to_dtype(dtype)?;
        let angles = (Tensor::arange(0u32, u32::try_from(TOKENS).unwrap() * half_rot, &device)?
            .to_dtype(DType::F32)?
            .reshape((TOKENS, HALF_ROT))?
            / f64::from(half_rot))?;
        let cos = angles.cos()?.to_dtype(dtype)?;
        let sin = angles.sin()?.to_dtype(dtype)?;
        let slots = Tensor::new(&[8i64, 9, 10, 11, 0, 1, 2, 3], &device)?;
        let tables = Tensor::new(&[[2u32, 0]], &device)?;
        let kv_lens = Tensor::new(&[TOKENS as u32], &device)?;
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: 1,
            half_rot: HALF_ROT,
            n_index_heads: 1,
        };
        let weight = Tensor::ones(QSA_HEAD_DIM, DType::F32, &device)?;
        let full_layout = TokenLayout::from_host(&[(0, TOKENS)], &[TOKENS], TOKENS, &device)?;
        let suffix_layout =
            TokenLayout::from_host(&[(0, REPLACED_TOKENS)], &[TOKENS], REPLACED_TOKENS, &device)?;
        let aux = Tensor::zeros((SLOTS, aux_dim), dtype, &device)?;
        let keys = Tensor::zeros((SLOTS / RATIO, QSA_HEAD_DIM), dtype, &device)?;
        let finalize = |aux: &Tensor, keys: &Tensor, layout: &TokenLayout| {
            qsa_finalize(QsaFinalizeArgs {
                aux,
                block_keys: keys,
                layout,
                paged: &paged,
                norm_weight: &weight,
                shape: &shape,
                eps: 1e-6,
            })
        };
        qsa_aux_write(&raw, &cos, &sin, &slots, &aux)?;
        let initial_aux = aux.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        finalize(&aux, &keys, &full_layout)?;
        assert_eq!(aux.to_dtype(DType::F32)?.to_vec2::<f32>()?, initial_aux);

        let suffix_start = TOKENS - REPLACED_TOKENS;
        let replacement = raw.narrow(0, suffix_start, REPLACED_TOKENS)?.neg()?;
        qsa_aux_write(
            &replacement,
            &cos.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &sin.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &slots.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &aux,
        )?;
        finalize(&aux, &keys, &suffix_layout)?;

        let fresh_aux = Tensor::zeros((SLOTS, aux_dim), dtype, &device)?;
        let fresh_keys = Tensor::zeros((SLOTS / RATIO, QSA_HEAD_DIM), dtype, &device)?;
        let accepted = Tensor::cat(&[raw.narrow(0, 0, suffix_start)?, replacement], 0)?;
        qsa_aux_write(&accepted, &cos, &sin, &slots, &fresh_aux)?;
        finalize(&fresh_aux, &fresh_keys, &full_layout)?;
        assert_eq!(
            keys.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            fresh_keys.to_dtype(DType::F32)?.to_vec2::<f32>()?
        );
        Ok(())
    }
}
