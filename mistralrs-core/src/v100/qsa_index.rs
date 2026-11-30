//! QSA indexer helpers on SM70: the query RMSNorm + partial NeoX RoPE in one kernel, and selected key blocks as
//! bitmasks for the block-sparse flash prefill; see `src/cuda/v100/qsa_index.cu`.

use std::sync::Once;

use candle_core::{DType, Result, Tensor, D};

use crate::cuda::qwen4_exp::dev_ptr;

mod ffi {
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_index_query_supported(head_dim: i32, half: i32) -> bool;
        pub(super) fn mistralrs_v100_qsa_index_query(
            x: *const c_void,
            token_stride: i64,
            tokens: i32,
            heads: i32,
            head_dim: i32,
            weight: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            half: i32,
            eps: f32,
            out: *mut c_void,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_select_bits_max_words() -> i32;
        pub(super) fn mistralrs_v100_qsa_select_bits(
            selected: *const i32,
            n_selected: *const i32,
            bits: *mut u32,
            tokens: i32,
            topk: i32,
            words: i32,
            stream: i64,
        ) -> i32;
    }
}

/// `rope_partial_neox(rms_norm(x, weight, eps), cos, sin)` for f16 `x: [b, s, heads, head_dim]` and
/// `cos`/`sin: [b, s, half]`, or `None` outside the kernel's range.
pub(crate) fn index_query(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    eps: f64,
) -> Result<Option<Tensor>> {
    let (b, s, heads, head_dim) = x.dims4()?;
    let half = cos.dim(D::Minus1)?;
    let supported =
        unsafe { ffi::mistralrs_v100_qsa_index_query_supported(head_dim as i32, half as i32) };
    if [x, weight, cos, sin]
        .iter()
        .any(|t| t.dtype() != DType::F16)
        || !x.device().is_cuda()
        || !supported
        || weight.elem_count() != head_dim
        || cos.elem_count() != b * s * half
        || sin.elem_count() != b * s * half
    {
        return Ok(None);
    }
    // Token rows may sit inside a wider projection output; anything else is made contiguous.
    let rows_fit = |t: &Tensor| {
        let st = t.stride();
        st[3] == 1 && st[2] == head_dim && (b == 1 || st[0] == s * st[1])
    };
    let x = if rows_fit(x) {
        x.clone()
    } else {
        x.contiguous()?
    };
    let token_stride = x.stride()[1];
    let (weight, cos, sin) = (weight.contiguous()?, cos.contiguous()?, sin.contiguous()?);
    let device = x.device();
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((b, s, heads, head_dim), DType::F16, device)? };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_index_query(
            dev_ptr(&x)? as *const _,
            token_stride as i64,
            (b * s) as i32,
            heads as i32,
            head_dim as i32,
            dev_ptr(&weight)? as *const _,
            dev_ptr(&cos)? as *const _,
            dev_ptr(&sin)? as *const _,
            half as i32,
            eps as f32,
            dev_ptr(&out)? as *mut _,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA index query failed with CUDA status {status}");
    }
    Ok(Some(out))
}

/// u32 `[tokens, ceil(n_blocks / 32)]` with bit `b` of row `t` set when token `t` selected block `b`, from i32
/// `selected: [tokens, topk]` (first `n_selected[t]` valid); `None` past the kernel's row width.
pub(crate) fn select_bits(
    selected: &Tensor,
    n_selected: &Tensor,
    n_blocks: usize,
) -> Result<Option<Tensor>> {
    let (tokens, topk) = selected.dims2()?;
    let words = n_blocks.div_ceil(32).max(1);
    let max_words = unsafe { ffi::mistralrs_v100_qsa_select_bits_max_words() } as usize;
    if words > max_words {
        fallback_once(words, max_words, n_blocks);
        return Ok(None);
    }
    if selected.dtype() != DType::I32 || n_selected.dtype() != DType::I32 {
        return Ok(None);
    }
    let (selected, n_selected) = (selected.contiguous()?, n_selected.contiguous()?);
    let device = selected.device();
    // Safety: the kernel writes every word of every row.
    let bits = unsafe { Tensor::empty((tokens, words), DType::U32, device)? };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_select_bits(
            dev_ptr(&selected)? as *const i32,
            dev_ptr(&n_selected)? as *const i32,
            dev_ptr(&bits)? as *mut u32,
            tokens as i32,
            topk as i32,
            words as i32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA select bits failed with CUDA status {status}");
    }
    Ok(Some(bits))
}

fn fallback_once(words: usize, max_words: usize, n_blocks: usize) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "[v100] QSA select_bits fell back past MAX_SELECT_WORDS={max_words} (words={words} n_blocks={n_blocks})"
        );
    });
}
