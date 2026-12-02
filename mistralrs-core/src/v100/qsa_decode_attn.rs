//! QSA sparse attention on SM70 for decode and per-query prompt rows: one warp per selected 4-key block, with all q
//! heads of a KV group sharing its K/V reads; see `src/cuda/v100/qsa_decode_attn.cu`.

use candle_core::{DType, Result, Tensor};

use crate::cuda::qwen4_exp::{dev_ptr, QsaAttentionArgs, ATTN_HEAD_DIM};

/// `v2` routes QSA attention through this kernel; anything else keeps the per-query scalar kernel.
const FALLBACK_SITE: &str = "qsa attention warp-block";
const VEC_ALIGN_BYTES: u64 = 16;
const INT8_SPARSE_RATIO: usize = 4;
const STAGED_POOL_KEYS: usize = 4;
const STAGED_I8G64_ROW_BYTES: usize = 264;

mod ffi {
    use core::ffi::c_void;

    use crate::cuda::qwen4_exp::{Q4Paged, Q4Tokens};

    #[repr(C)]
    pub(super) struct Int8DecodeParams {
        pub q: *const c_void,
        pub k_cache: *const c_void,
        pub v_cache: *const c_void,
        pub layout: Q4Tokens,
        pub paged: Q4Paged,
        pub selected: *const i32,
        pub n_selected: *const i32,
        pub topk: i32,
        pub n_q_heads: i32,
        pub n_kv_heads: i32,
        pub splits: i32,
        pub scale: f32,
        pub out: *mut c_void,
        pub part_acc: *mut f32,
        pub part_ml: *mut f32,
    }

    #[repr(C)]
    pub(super) struct StagedAttnParams {
        pub q: *const c_void,
        pub k_pools: *const c_void,
        pub v_pools: *const c_void,
        pub pool_slots: *const i32,
        pub n_pools: *const i32,
        pub tail_live: *const i32,
        pub out: *mut c_void,
        pub part_acc: *mut f32,
        pub part_ml: *mut f32,
        pub n_tokens: i32,
        pub slot_stride: i32,
        pub n_q_heads: i32,
        pub n_kv_heads: i32,
        pub splits: i32,
        pub packed_int8: i32,
        pub scale: f32,
        pub pad: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_decode_attn_int8(
            params: *const Int8DecodeParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_attn_staged(
            params: *const StagedAttnParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_attn_supported(
            ratio: i32,
            block_size: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_qsa_decode_attn_splits(
            n_tokens: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            topk: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_attn(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            selected: *const i32,
            n_selected: *const i32,
            topk: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            splits: i32,
            scale: f32,
            flashinfer_layout: i32,
            out: *mut c_void,
            part_acc: *mut f32,
            part_ml: *mut f32,
            dtype: i32,
            stream: i64,
        ) -> i32;
    }
}

fn fallback(reason: &'static str, rows: usize) -> Result<Option<Tensor>> {
    mistralrs_quant::v100_warn_fallback_once(FALLBACK_SITE, rows, || reason.to_string());
    Ok(None)
}

/// `qsa_attention` on the warp-per-block kernel, or `None` for a configuration it does not take; the choice
/// depends only on shapes, dtypes and the caches, never on lengths or selections.
pub(crate) fn attention(args: &QsaAttentionArgs<'_>) -> Result<Option<Tensor>> {
    let q = args.q.contiguous()?;
    let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
    let dtype = match q.dtype() {
        DType::F16 => 0,
        DType::BF16 => 1,
        _ => return fallback("dtype", n_tokens),
    };
    let supported = unsafe {
        ffi::mistralrs_v100_qsa_decode_attn_supported(
            args.shape.ratio as i32,
            args.paged.block_size as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
        )
    };
    if !supported
        || head_dim != ATTN_HEAD_DIM
        || !q.device().is_cuda()
        || args.key_cache.dtype() != q.dtype()
        || args.value_cache.dtype() != q.dtype()
    {
        return fallback("shape", n_tokens);
    }
    for cache in [args.key_cache, args.value_cache] {
        if !dev_ptr(cache)?.is_multiple_of(VEC_ALIGN_BYTES) {
            return fallback("unaligned_cache", n_tokens);
        }
    }
    let splits = unsafe {
        ffi::mistralrs_v100_qsa_decode_attn_splits(
            n_tokens as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            args.shape.topk as i32,
        )
    } as usize;
    let device = q.device();
    let partial_rows = n_tokens * n_q_heads * splits;
    // Safety: the kernels write every element of `out`, and the reduce reads only the partials they wrote.
    let (out, part_acc, part_ml) = unsafe {
        (
            Tensor::empty(q.dims(), q.dtype(), device)?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, ATTN_HEAD_DIM), DType::F32, device))
                .transpose()?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, 2), DType::F32, device))
                .transpose()?,
        )
    };
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let status = unsafe {
        ffi::mistralrs_v100_qsa_decode_attn(
            dev_ptr(&q)? as *const _,
            dev_ptr(args.key_cache)? as *const _,
            dev_ptr(args.value_cache)? as *const _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            dev_ptr(args.selected)? as *const i32,
            dev_ptr(args.n_selected)? as *const i32,
            args.shape.topk as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            splits as i32,
            args.scale,
            i32::from(args.key_cache.rank() == 4),
            dev_ptr(&out)? as *mut _,
            opt_ptr(part_acc.as_ref())? as *mut f32,
            opt_ptr(part_ml.as_ref())? as *mut f32,
            dtype,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA attention failed with CUDA status {status}");
    }
    Ok(Some(out))
}

pub(crate) fn attention_int8(args: &QsaAttentionArgs<'_>) -> Result<Tensor> {
    use candle_core::cuda::cudarc::driver::DevicePtr;
    use candle_core::Storage;
    use half::f16;
    use mistralrs_paged_attn::int8_kv::{PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM};

    let layout = PackedInt8KvLayout::validate(args.key_cache, args.value_cache)?;
    let (n_tokens, n_q_heads, head_dim) = args.q.dims3()?;
    if args.q.dtype() != DType::F16
        || head_dim != INT8_KV_HEAD_DIM
        || n_tokens == 0
        || n_q_heads == 0
        || args.layout.n_tokens != n_tokens
        || args.n_kv_heads != layout.heads
        || !n_q_heads.is_multiple_of(layout.heads)
        || args.shape.ratio != INT8_SPARSE_RATIO
        || args.paged.block_size != INT8_KV_BLOCK_SIZE
        || args.selected.dtype() != DType::I32
        || args.selected.dims() != [n_tokens, args.shape.topk]
        || args.n_selected.dtype() != DType::I32
        || args.n_selected.dims() != [n_tokens]
        || !mistralrs_paged_attn::v100_flash_prefill_available(args.q.device())
    {
        candle_core::bail!(
            "I8G64 sparse QSA requires f16 D256 queries, ratio4 pages and i32 selections"
        );
    }
    let int = |value: usize| i32::try_from(value).map_err(candle_core::Error::wrap);
    let splits = unsafe {
        ffi::mistralrs_v100_qsa_decode_attn_splits(
            int(n_tokens)?,
            int(n_q_heads)?,
            int(layout.heads)?,
            int(args.shape.topk)?,
        )
    } as usize;
    let q = args.q.contiguous()?;
    let q = if (q.layout().start_offset() * size_of::<f16>())
        .is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        q
    } else {
        q.copy()?
    };
    let selected = args.selected.contiguous()?;
    let n_selected = args.n_selected.contiguous()?;
    let tables = args.paged.block_tables.contiguous()?;
    let kv_lens = args.paged.kv_lens.contiguous()?;
    let paged = crate::cuda::qwen4_exp::PagedView {
        block_tables: &tables,
        kv_lens: &kv_lens,
        block_size: args.paged.block_size,
    };
    let device = q.device();
    let partial_rows = n_tokens * n_q_heads * splits;
    let (out, part_acc, part_ml) = unsafe {
        (
            Tensor::empty(q.shape(), DType::F16, device)?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, ATTN_HEAD_DIM), DType::F32, device))
                .transpose()?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, 2), DType::F32, device))
                .transpose()?,
        )
    };
    let mut tensors = vec![
        &q,
        args.key_cache,
        args.value_cache,
        &selected,
        &n_selected,
        &out,
        part_acc.as_ref().unwrap_or(&out),
        part_ml.as_ref().unwrap_or(&out),
        &tables,
        &kv_lens,
    ];
    for tensor in [
        args.layout.tok_seq.as_ref(),
        args.layout.tok_local.as_ref(),
        args.layout.seq_start.as_ref(),
        args.layout.seq_len.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        tensors.push(tensor);
    }
    if tensors.iter().any(|t| !t.device().same_device(device)) {
        candle_core::bail!("I8G64 sparse QSA tensors must share the execution device");
    }
    let storage = tensors
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let stream = device.as_cuda_device()?.cuda_stream();
    let pointers = storage
        .iter()
        .zip(tensors)
        .map(|((s, l), t)| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("I8G64 sparse QSA requires CUDA storage");
            };
            let (ptr, guard) = match t.dtype() {
                DType::F16 => s.as_cuda_slice::<f16>()?.device_ptr(&stream),
                DType::F32 => s.as_cuda_slice::<f32>()?.device_ptr(&stream),
                DType::U8 => s.as_cuda_slice::<u8>()?.device_ptr(&stream),
                DType::I32 => s.as_cuda_slice::<i32>()?.device_ptr(&stream),
                DType::U32 => s.as_cuda_slice::<u32>()?.device_ptr(&stream),
                _ => candle_core::bail!("I8G64 sparse QSA has unsupported metadata dtype"),
            };
            Ok((
                ptr + (l.start_offset() * t.dtype().size_in_bytes()) as u64,
                guard,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let params = ffi::Int8DecodeParams {
        q: pointers[0].0 as *const _,
        k_cache: pointers[1].0 as *const _,
        v_cache: pointers[2].0 as *const _,
        layout: args.layout.ffi()?,
        paged: paged.ffi()?,
        selected: pointers[3].0 as *const i32,
        n_selected: pointers[4].0 as *const i32,
        topk: int(args.shape.topk)?,
        n_q_heads: int(n_q_heads)?,
        n_kv_heads: int(layout.heads)?,
        splits: int(splits)?,
        scale: args.scale,
        out: pointers[5].0 as *mut _,
        part_acc: if splits > 1 {
            pointers[6].0 as *mut f32
        } else {
            std::ptr::null_mut()
        },
        part_ml: if splits > 1 {
            pointers[7].0 as *mut f32
        } else {
            std::ptr::null_mut()
        },
    };
    let status =
        unsafe { ffi::mistralrs_v100_qsa_decode_attn_int8(&params, stream.cu_stream() as i64) };
    if status != 0 {
        candle_core::bail!("I8G64 sparse QSA failed with CUDA status {status}");
    }
    Ok(out.clone())
}

#[allow(dead_code)]
pub(crate) struct QsaStagedAttnArgs<'a> {
    pub q: &'a Tensor,
    pub k_pools: &'a Tensor,
    pub v_pools: &'a Tensor,
    pub pool_slots: Option<&'a Tensor>,
    pub n_pools: &'a Tensor,
    pub tail_live: Option<&'a Tensor>,
    pub slot_stride: usize,
    pub n_kv_heads: usize,
    pub scale: f32,
}

#[allow(dead_code)]
pub(crate) fn attention_staged_int8(args: &QsaStagedAttnArgs<'_>) -> Result<Tensor> {
    attention_staged_impl(args, true)
}

#[allow(dead_code)]
pub(crate) fn attention_staged_f16(args: &QsaStagedAttnArgs<'_>) -> Result<Tensor> {
    attention_staged_impl(args, false)
}

#[allow(dead_code)]
fn attention_staged_impl(args: &QsaStagedAttnArgs<'_>, packed_int8: bool) -> Result<Tensor> {
    use half::f16;

    let (n_tokens, n_q_heads, head_dim) = args.q.dims3()?;
    if args.q.dtype() != DType::F16
        || head_dim != ATTN_HEAD_DIM
        || n_tokens == 0
        || n_q_heads == 0
        || args.n_kv_heads == 0
        || !n_q_heads.is_multiple_of(args.n_kv_heads)
        || args.slot_stride == 0
        || args.n_pools.dtype() != DType::I32
        || args.n_pools.dims() != [n_tokens]
        || !args.q.device().is_cuda()
    {
        candle_core::bail!(
            "staged QSA attention requires CUDA f16 [B, H, 256] queries and i32 [B] n_pools"
        );
    }
    if let Some(slots) = args.pool_slots {
        if slots.dtype() != DType::I32 || slots.dims() != [n_tokens, args.slot_stride] {
            candle_core::bail!(
                "staged QSA pool_slots expects i32 [{n_tokens}, {}], got {:?} {:?}",
                args.slot_stride,
                slots.dtype(),
                slots.dims()
            );
        }
    }
    if let Some(tail) = args.tail_live {
        if tail.dtype() != DType::I32 || tail.dims() != [n_tokens] {
            candle_core::bail!(
                "staged QSA tail_live expects i32 [{n_tokens}], got {:?} {:?}",
                tail.dtype(),
                tail.dims()
            );
        }
    }
    let expected_dtype = if packed_int8 { DType::U8 } else { DType::F16 };
    let unit_elems = if packed_int8 {
        args.n_kv_heads * STAGED_POOL_KEYS * STAGED_I8G64_ROW_BYTES
    } else {
        args.n_kv_heads * STAGED_POOL_KEYS * ATTN_HEAD_DIM
    };
    if args.k_pools.dtype() != expected_dtype
        || args.v_pools.dtype() != expected_dtype
        || args.k_pools.elem_count() != args.v_pools.elem_count()
        || !args.k_pools.elem_count().is_multiple_of(unit_elems)
    {
        candle_core::bail!(
            "staged QSA pools shape/dtype mismatch: k {:?} {:?}, v {:?} {:?}",
            args.k_pools.dtype(),
            args.k_pools.dims(),
            args.v_pools.dtype(),
            args.v_pools.dims()
        );
    }
    let q = args.q.contiguous()?;
    let q = if (q.layout().start_offset() * size_of::<f16>())
        .is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        q
    } else {
        q.copy()?
    };
    let k_pools = args.k_pools.contiguous()?;
    let v_pools = args.v_pools.contiguous()?;
    if !packed_int8
        && (!dev_ptr(&k_pools)?.is_multiple_of(VEC_ALIGN_BYTES)
            || !dev_ptr(&v_pools)?.is_multiple_of(VEC_ALIGN_BYTES))
    {
        candle_core::bail!("staged f16 QSA pools must be 16-byte aligned");
    }
    let n_pools = args.n_pools.contiguous()?;
    let pool_slots = args.pool_slots.map(Tensor::contiguous).transpose()?;
    let tail_live = args.tail_live.map(Tensor::contiguous).transpose()?;
    let int = |value: usize| i32::try_from(value).map_err(candle_core::Error::wrap);
    let splits = unsafe {
        ffi::mistralrs_v100_qsa_decode_attn_splits(
            int(n_tokens)?,
            int(n_q_heads)?,
            int(args.n_kv_heads)?,
            int(args.slot_stride.saturating_sub(1))?,
        )
    } as usize;
    let device = q.device();
    let partial_rows = n_tokens * n_q_heads * splits;
    let (out, part_acc, part_ml) = unsafe {
        (
            Tensor::empty(q.shape(), DType::F16, device)?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, ATTN_HEAD_DIM), DType::F32, device))
                .transpose()?,
            (splits > 1)
                .then(|| Tensor::empty((partial_rows, 2), DType::F32, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors(
        [&q, &k_pools, &v_pools, &n_pools, &out]
            .into_iter()
            .chain(pool_slots.as_ref())
            .chain(tail_live.as_ref())
            .chain(part_acc.as_ref())
            .chain(part_ml.as_ref()),
    )?;
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let params = ffi::StagedAttnParams {
        q: dev_ptr(&q)? as *const _,
        k_pools: dev_ptr(&k_pools)? as *const _,
        v_pools: dev_ptr(&v_pools)? as *const _,
        pool_slots: opt_ptr(pool_slots.as_ref())? as *const i32,
        n_pools: dev_ptr(&n_pools)? as *const i32,
        tail_live: opt_ptr(tail_live.as_ref())? as *const i32,
        out: dev_ptr(&out)? as *mut _,
        part_acc: opt_ptr(part_acc.as_ref())? as *mut f32,
        part_ml: opt_ptr(part_ml.as_ref())? as *mut f32,
        n_tokens: int(n_tokens)?,
        slot_stride: int(args.slot_stride)?,
        n_q_heads: int(n_q_heads)?,
        n_kv_heads: int(args.n_kv_heads)?,
        splits: int(splits)?,
        packed_int8: i32::from(packed_int8),
        scale: args.scale,
        pad: 0,
    };
    let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe { ffi::mistralrs_v100_qsa_decode_attn_staged(&params, stream) };
    if status != 0 {
        candle_core::bail!("staged QSA attention failed with CUDA status {status}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::attention;
    use crate::cuda::qwen4_exp::{
        qsa_attention_scalar, PagedView, QsaAttentionArgs, QsaShape, TokenLayout,
    };

    const HEAD_DIM: usize = 256;
    const BLOCK_SIZE: usize = 32;
    const RATIO: usize = 4;
    const TOPK: usize = 512;
    // One rank of Qwen3.8-Flash-Next under TP4, then under TP8 where three query heads share the replicated KV head.
    const Q_HEADS: usize = 6;
    const TP8_Q_HEADS: usize = 3;
    const HEAD_COUNTS: [usize; 2] = [Q_HEADS, TP8_Q_HEADS];
    const KV_HEADS: usize = 1;
    const HALF_ROT: usize = 32;
    const INDEX_HEADS: usize = 4;
    const SCALE: f32 = 0.0625;
    // Paged keys split head dims into 16-byte runs: [pages, kv_heads, 256 / 8, block_size, 8].
    const K_SPLIT: usize = 8;
    const SPARE_PAGES: usize = 3;
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    // 1.5K keeps every block selected, 8K and 32K select 512 of them; each length ends in a partial block.
    const KV_LENS: [usize; 3] = [1539, 8193, 32770];
    const DECODE_ROWS: [usize; 4] = [1, 2, 8, 16];
    const PROMPT_ROWS: usize = 64;
    const PADDING_ROWS: usize = 2;
    // Enough rows for one split per query, so the kernel writes its output without the reduce.
    const WIDE_ROWS: usize = 192;
    const MAX_ABS_DIFF: f32 = 2e-3;
    const MIN_COSINE: f64 = 0.9999;
    const INT8_PARAMS_BYTES: usize = 160;
    const STAGED_PARAMS_BYTES: usize = 104;

    #[test]
    fn int8_sparse_launch_context_matches_cuda_abi() {
        let source = include_str!("../cuda/v100/qsa_decode_attn.cu");
        assert_eq!(size_of::<super::ffi::Int8DecodeParams>(), INT8_PARAMS_BYTES);
        assert!(source.contains(&format!(
            "constexpr size_t INT8_DECODE_PARAMS_BYTES = {INT8_PARAMS_BYTES};"
        )));
        assert_eq!(
            size_of::<super::ffi::StagedAttnParams>(),
            STAGED_PARAMS_BYTES
        );
        assert!(source.contains(&format!(
            "constexpr size_t STAGED_ATTN_PARAMS_BYTES = {STAGED_PARAMS_BYTES};"
        )));
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn shuffle<T>(&mut self, items: &mut [T]) {
            for i in (1..items.len()).rev() {
                let j = self.below(i + 1);
                items.swap(i, j);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Spec<'a> {
        kv_lens: &'a [usize],
        // Query rows per sequence, the last positions of its kv
        rows: usize,
        padding: usize,
        token_major: bool,
    }

    struct Case {
        q: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_tables: Tensor,
        kv_lens: Tensor,
        selected: Tensor,
        n_selected: Tensor,
        layout: TokenLayout,
    }

    fn poison(cache: &Tensor, dead: &Tensor) -> Result<Tensor> {
        let nan = Tensor::full(f32::NAN, (), cache.device())?
            .to_dtype(cache.dtype())?
            .broadcast_as(cache.shape())?;
        dead.broadcast_as(cache.shape())?.where_cond(&nan, cache)
    }

    impl Case {
        fn build(device: &Device, spec: &Spec<'_>, q_heads: usize, rng: &mut Rng) -> Result<Self> {
            let dtype = DType::F16;
            let n_seqs = spec.kv_lens.len();
            let pages = spec
                .kv_lens
                .iter()
                .map(|len| len.div_ceil(BLOCK_SIZE))
                .collect::<Vec<_>>();
            let max_pages = pages.iter().copied().max().unwrap_or(0);
            let n_pages = pages.iter().sum::<usize>() + SPARE_PAGES;
            let mut order = (0..n_pages).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            let mut order = order.into_iter();
            let mut tables = vec![0u32; n_seqs * max_pages];
            let mut dead = vec![0u8; n_pages * BLOCK_SIZE];
            for (s, (&len, &n)) in spec.kv_lens.iter().zip(&pages).enumerate() {
                for b in 0..n {
                    tables[s * max_pages + b] = order.next().expect("a page per block") as u32;
                }
                // Slots past the sequence end hold NaN, so any read of them reaches the output
                for pos in len..n * BLOCK_SIZE {
                    let page = tables[s * max_pages + pos / BLOCK_SIZE] as usize;
                    dead[page * BLOCK_SIZE + pos % BLOCK_SIZE] = 1;
                }
            }
            let dead = Tensor::from_vec(dead, (n_pages, BLOCK_SIZE), device)?;
            let (key_cache, value_cache) = if spec.token_major {
                let shape = (n_pages, KV_HEADS, BLOCK_SIZE, HEAD_DIM);
                let dead = dead.reshape((n_pages, 1, BLOCK_SIZE, 1))?;
                let k = Tensor::randn(0f32, 1.0, shape, device)?.to_dtype(dtype)?;
                let v = Tensor::rand(-1f32, 1.0, shape, device)?.to_dtype(dtype)?;
                (poison(&k, &dead)?, poison(&v, &dead)?)
            } else {
                let k_shape = (n_pages, KV_HEADS, HEAD_DIM / K_SPLIT, BLOCK_SIZE, K_SPLIT);
                let v_shape = (n_pages, KV_HEADS, HEAD_DIM, BLOCK_SIZE);
                let k = Tensor::randn(0f32, 1.0, k_shape, device)?.to_dtype(dtype)?;
                let v = Tensor::rand(-1f32, 1.0, v_shape, device)?.to_dtype(dtype)?;
                (
                    poison(&k, &dead.reshape((n_pages, 1, 1, BLOCK_SIZE, 1))?)?,
                    poison(&v, &dead.reshape((n_pages, 1, 1, BLOCK_SIZE))?)?,
                )
            };
            let n_tokens = n_seqs * spec.rows + spec.padding;
            let mut selected = vec![0i32; n_tokens * TOPK];
            let mut n_selected = vec![0i32; n_tokens];
            for (s, &len) in spec.kv_lens.iter().enumerate() {
                for local in 0..spec.rows {
                    let t = s * spec.rows + local;
                    let blocks = (len - spec.rows + local + 1) / RATIO;
                    let mut picks = (0..blocks as i32).collect::<Vec<_>>();
                    // Past the budget the top-k kernel emits its picks in no particular order
                    if blocks > TOPK {
                        rng.shuffle(&mut picks);
                        picks.truncate(TOPK);
                    }
                    selected[t * TOPK..t * TOPK + picks.len()].copy_from_slice(&picks);
                    n_selected[t] = picks.len() as i32;
                }
            }
            let layout = if spec.rows == 1 && spec.padding == 0 {
                TokenLayout::rectangular(n_seqs, 1)
            } else {
                let seqs = (0..n_seqs)
                    .map(|s| (s * spec.rows, spec.rows))
                    .collect::<Vec<_>>();
                TokenLayout::from_host(&seqs, spec.kv_lens, n_tokens, device)?
            };
            let kv_lens = spec.kv_lens.iter().map(|&l| l as u32).collect::<Vec<_>>();
            Ok(Self {
                q: Tensor::randn(0f32, 1.0, (n_tokens, q_heads, HEAD_DIM), device)?
                    .to_dtype(dtype)?,
                key_cache,
                value_cache,
                block_tables: Tensor::from_vec(tables, (n_seqs, max_pages), device)?,
                kv_lens: Tensor::from_vec(kv_lens, n_seqs, device)?,
                selected: Tensor::from_vec(selected, (n_tokens, TOPK), device)?,
                n_selected: Tensor::from_vec(n_selected, n_tokens, device)?,
                layout,
            })
        }

        fn run(&self, warp_kernel: bool) -> Result<Tensor> {
            let paged = PagedView {
                block_tables: &self.block_tables,
                kv_lens: &self.kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = QsaShape {
                ratio: RATIO,
                topk: TOPK,
                half_rot: HALF_ROT,
                n_index_heads: INDEX_HEADS,
            };
            let args = QsaAttentionArgs {
                q: &self.q,
                key_cache: &self.key_cache,
                value_cache: &self.value_cache,
                layout: &self.layout,
                paged: &paged,
                selected: &self.selected,
                n_selected: &self.n_selected,
                shape: &shape,
                n_kv_heads: KV_HEADS,
                scale: SCALE,
            };
            if warp_kernel {
                attention(&args)?
                    .ok_or_else(|| candle_core::Error::msg("left on the scalar kernel"))
            } else {
                qsa_attention_scalar(args)
            }
        }
    }

    fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
        t.to_dtype(DType::F32)?
            .reshape(((), HEAD_DIM))?
            .to_vec2::<f32>()
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn check(case: &Case, what: &str) -> Result<()> {
        let want = rows(&case.run(false)?)?;
        let got = case.run(true)?;
        assert_eq!(
            bits(&got)?,
            bits(&case.run(true)?)?,
            "{what}: reruns differ"
        );
        let got = rows(&got)?;
        let mut max_abs = 0f32;
        let mut min_cos = 1f64;
        for (w, g) in want.iter().zip(&got) {
            assert!(
                w.iter().chain(g).all(|v| v.is_finite()),
                "{what}: non-finite output"
            );
            let (mut dot, mut ww, mut gg) = (0f64, 0f64, 0f64);
            for (&a, &b) in w.iter().zip(g) {
                max_abs = max_abs.max((a - b).abs());
                dot += f64::from(a) * f64::from(b);
                ww += f64::from(a) * f64::from(a);
                gg += f64::from(b) * f64::from(b);
            }
            // Padding rows are zero from both kernels
            if ww > 0.0 || gg > 0.0 {
                min_cos = min_cos.min(dot / (ww.sqrt() * gg.sqrt()).max(f64::MIN_POSITIVE));
            }
        }
        assert!(
            max_abs <= MAX_ABS_DIFF && min_cos >= MIN_COSINE,
            "{what}: max |diff| {max_abs}, min cosine {min_cos}"
        );
        Ok(())
    }

    fn decode_lens(kv: usize, rows: usize) -> Vec<usize> {
        // Neighbouring rows end at different offsets in their last block
        (0..rows).map(|r| kv - r).collect()
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_sparse_matches_stored_pages_for_ragged_prefill_and_decode() -> Result<()> {
        let device = Device::new_cuda(0)?;
        if !mistralrs_paged_attn::v100_flash_prefill_available(&device) {
            candle_core::bail!("I8G64 sparse test requires SM70");
        }
        let mut rng = Rng(SEED);
        let decode_lengths = [1539, 8193, 32770, 257];
        let prompt_lengths = [8193, 8191, 8201, 4097];
        let wide_lengths = [8193];
        let specs = [
            Spec {
                kv_lens: &decode_lengths,
                rows: 1,
                padding: 0,
                token_major: true,
            },
            Spec {
                kv_lens: &prompt_lengths,
                rows: 7,
                padding: PADDING_ROWS,
                token_major: true,
            },
            Spec {
                kv_lens: &wide_lengths,
                rows: WIDE_ROWS,
                padding: PADDING_ROWS,
                token_major: true,
            },
        ];
        for (q_heads, spec) in HEAD_COUNTS
            .into_iter()
            .flat_map(|q_heads| specs.map(|spec| (q_heads, spec)))
        {
            let mut case = Case::build(&device, &spec, q_heads, &mut rng)?;
            let packed =
                crate::v100::qsa_int8_test::quantize_pages(&case.key_cache, &case.value_cache)?;
            case.key_cache = packed.reference_key;
            case.value_cache = packed.reference_value;
            let before = (
                case.selected.to_vec2::<i32>()?,
                case.n_selected.to_vec1::<i32>()?,
            );
            for table_dtype in [DType::U32, DType::I32] {
                case.block_tables = case
                    .block_tables
                    .to_device(&Device::Cpu)?
                    .to_dtype(table_dtype)?
                    .to_device(&device)?;
                let paged = PagedView {
                    block_tables: &case.block_tables,
                    kv_lens: &case.kv_lens,
                    block_size: BLOCK_SIZE,
                };
                let shape = QsaShape {
                    ratio: RATIO,
                    topk: TOPK,
                    half_rot: HALF_ROT,
                    n_index_heads: INDEX_HEADS,
                };
                let args = QsaAttentionArgs {
                    q: &case.q,
                    key_cache: &packed.key,
                    value_cache: &packed.value,
                    layout: &case.layout,
                    paged: &paged,
                    selected: &case.selected,
                    n_selected: &case.n_selected,
                    shape: &shape,
                    n_kv_heads: KV_HEADS,
                    scale: SCALE,
                };
                let actual = super::attention_int8(&args)?;
                let expected = case.run(true)?;
                let got = rows(&actual)?;
                let want = rows(&expected)?;
                assert!(got
                    .iter()
                    .chain(&want)
                    .flatten()
                    .all(|value| value.is_finite()));
                let max_abs = got
                    .iter()
                    .flatten()
                    .zip(want.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= MAX_ABS_DIFF,
                    "rows={} table={table_dtype:?}: {max_abs}",
                    spec.rows
                );
                assert_eq!(bits(&actual)?, bits(&super::attention_int8(&args)?)?);
                for row in got.iter().rev().take(spec.padding * q_heads) {
                    assert!(row.iter().all(|value| *value == 0.0));
                }
            }
            assert_eq!(
                before,
                (
                    case.selected.to_vec2::<i32>()?,
                    case.n_selected.to_vec1::<i32>()?
                )
            );
        }
        Ok(())
    }

    #[test]
    fn decode_and_prompt_rows_match_scalar_kernel() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        for (q_heads, kv) in HEAD_COUNTS
            .into_iter()
            .flat_map(|q_heads| KV_LENS.map(|kv| (q_heads, kv)))
        {
            for rows in DECODE_ROWS {
                let kv_lens = decode_lens(kv, rows);
                let spec = Spec {
                    kv_lens: &kv_lens,
                    rows: 1,
                    padding: 0,
                    token_major: false,
                };
                let case = Case::build(&device, &spec, q_heads, &mut rng)?;
                check(&case, &format!("decode {rows} x {kv}, {q_heads} heads"))?;
            }
            let spec = Spec {
                kv_lens: &[kv],
                rows: PROMPT_ROWS,
                padding: PADDING_ROWS,
                token_major: false,
            };
            check(
                &Case::build(&device, &spec, q_heads, &mut rng)?,
                &format!("prompt {PROMPT_ROWS} x {kv}, {q_heads} heads"),
            )?;
        }
        Ok(())
    }

    #[test]
    fn single_split_and_token_major_cache_match_scalar_kernel() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        let kv = KV_LENS[1];
        let kv_lens = decode_lens(kv, DECODE_ROWS[2]);
        for q_heads in HEAD_COUNTS {
            let wide = Spec {
                kv_lens: &[kv],
                rows: WIDE_ROWS,
                padding: 0,
                token_major: false,
            };
            check(
                &Case::build(&device, &wide, q_heads, &mut rng)?,
                &format!("single split, {q_heads} heads"),
            )?;
            let decode = Spec {
                kv_lens: &kv_lens,
                rows: 1,
                padding: 0,
                token_major: true,
            };
            check(
                &Case::build(&device, &decode, q_heads, &mut rng)?,
                &format!("token-major decode, {q_heads} heads"),
            )?;
            let prompt = Spec {
                kv_lens: &[kv],
                rows: PROMPT_ROWS,
                padding: PADDING_ROWS,
                token_major: true,
            };
            check(
                &Case::build(&device, &prompt, q_heads, &mut rng)?,
                &format!("token-major prompt, {q_heads} heads"),
            )?;
        }
        Ok(())
    }

    #[test]
    fn staged_pool_b16_f16_and_int8_match_paged_attention() -> Result<()> {
        let device = Device::new_cuda(0)?;
        if !mistralrs_paged_attn::v100_flash_prefill_available(&device) {
            return Ok(());
        }
        let mut rng = Rng(SEED ^ 0x16_57a9);
        let kv_lens = decode_lens(2051, 16);
        let spec = Spec {
            kv_lens: &kv_lens,
            rows: 1,
            padding: 0,
            token_major: true,
        };
        let case = Case::build(&device, &spec, Q_HEADS, &mut rng)?;
        let expected_f16 = case.run(true)?;

        // Gather each sequence's selected 4-key pools + partial tail into compact pool tensors.
        let tables = case.block_tables.to_vec2::<u32>()?;
        let sel = case.selected.to_vec2::<i32>()?;
        let nsel = case.n_selected.to_vec1::<i32>()?;
        let k_host = case.key_cache.flatten_all()?.to_vec1::<half::f16>()?;
        let v_host = case.value_cache.flatten_all()?.to_vec1::<half::f16>()?;
        let n_tokens = kv_lens.len();
        let slot_stride = TOPK + 1;
        let mut pool_slots = vec![-1i32; n_tokens * slot_stride];
        let mut n_pools = vec![0i32; n_tokens];
        let mut tail_live = vec![0i32; n_tokens];
        let mut k_pools_vec: Vec<half::f16> = Vec::new();
        let mut v_pools_vec: Vec<half::f16> = Vec::new();
        let mut next_slot = 0i32;
        let mut push_pool = |seq: usize, first_pos: usize, live: usize| -> i32 {
            let page = tables[seq][first_pos / BLOCK_SIZE] as usize;
            let off = first_pos % BLOCK_SIZE;
            for j in 0..RATIO {
                if j < live {
                    let base = ((page * KV_HEADS) * BLOCK_SIZE + off + j) * HEAD_DIM;
                    k_pools_vec.extend_from_slice(&k_host[base..base + HEAD_DIM]);
                    v_pools_vec.extend_from_slice(&v_host[base..base + HEAD_DIM]);
                } else {
                    k_pools_vec.extend(std::iter::repeat_n(half::f16::ZERO, HEAD_DIM));
                    v_pools_vec.extend(std::iter::repeat_n(half::f16::ZERO, HEAD_DIM));
                }
            }
            let id = next_slot;
            next_slot += 1;
            id
        };
        for (t, &kv_len) in kv_lens.iter().enumerate() {
            let ns = nsel[t] as usize;
            n_pools[t] = ns as i32;
            for gi in 0..ns {
                let first = (sel[t][gi] as usize) * RATIO;
                pool_slots[t * slot_stride + gi] = push_pool(t, first, RATIO);
            }
            let tail_start = (kv_len / RATIO) * RATIO;
            let live = kv_len - tail_start;
            tail_live[t] = live as i32;
            if live > 0 {
                pool_slots[t * slot_stride + ns] = push_pool(t, tail_start, live);
            }
        }
        let n_pool_slots = next_slot as usize;
        let k_pools = Tensor::from_vec(
            k_pools_vec,
            (n_pool_slots, KV_HEADS, RATIO, HEAD_DIM),
            &device,
        )?;
        let v_pools = Tensor::from_vec(
            v_pools_vec,
            (n_pool_slots, KV_HEADS, RATIO, HEAD_DIM),
            &device,
        )?;
        let pool_slots_t = Tensor::from_vec(pool_slots, (n_tokens, slot_stride), &device)?;
        let n_pools_t = Tensor::from_vec(n_pools, n_tokens, &device)?;
        let tail_live_t = Tensor::from_vec(tail_live, n_tokens, &device)?;

        let staged_f16 = super::attention_staged_f16(&super::QsaStagedAttnArgs {
            q: &case.q,
            k_pools: &k_pools,
            v_pools: &v_pools,
            pool_slots: Some(&pool_slots_t),
            n_pools: &n_pools_t,
            tail_live: Some(&tail_live_t),
            slot_stride,
            n_kv_heads: KV_HEADS,
            scale: SCALE,
        })?;
        assert_eq!(bits(&staged_f16)?, bits(&expected_f16)?);

        // Quantize the same pool pages to I8G64 (reshape into 32-row chunks for quantize_pages).
        let pad_pools = n_pool_slots.next_multiple_of(BLOCK_SIZE / RATIO);
        let pad_extra = pad_pools - n_pool_slots;
        let (k_pad, v_pad) = if pad_extra > 0 {
            let z = Tensor::zeros((pad_extra, KV_HEADS, RATIO, HEAD_DIM), DType::F16, &device)?;
            (
                Tensor::cat(&[&k_pools, &z], 0)?,
                Tensor::cat(&[&v_pools, &z], 0)?,
            )
        } else {
            (k_pools.clone(), v_pools.clone())
        };
        let pages_n = pad_pools / (BLOCK_SIZE / RATIO);
        let k_as_pages = k_pad.reshape((pages_n, KV_HEADS, BLOCK_SIZE, HEAD_DIM))?;
        let v_as_pages = v_pad.reshape((pages_n, KV_HEADS, BLOCK_SIZE, HEAD_DIM))?;
        let packed = crate::v100::qsa_int8_test::quantize_pages(&k_as_pages, &v_as_pages)?;
        let k_pools_i8 =
            packed
                .key
                .reshape((pad_pools, KV_HEADS, RATIO, super::STAGED_I8G64_ROW_BYTES))?;
        let v_pools_i8 =
            packed
                .value
                .reshape((pad_pools, KV_HEADS, RATIO, super::STAGED_I8G64_ROW_BYTES))?;
        let staged_i8 = super::attention_staged_int8(&super::QsaStagedAttnArgs {
            q: &case.q,
            k_pools: &k_pools_i8,
            v_pools: &v_pools_i8,
            pool_slots: Some(&pool_slots_t),
            n_pools: &n_pools_t,
            tail_live: Some(&tail_live_t),
            slot_stride,
            n_kv_heads: KV_HEADS,
            scale: SCALE,
        })?;
        let ref_f16 = super::attention_staged_f16(&super::QsaStagedAttnArgs {
            q: &case.q,
            k_pools: &packed
                .reference_key
                .reshape((pad_pools, KV_HEADS, RATIO, HEAD_DIM))?,
            v_pools: &packed
                .reference_value
                .reshape((pad_pools, KV_HEADS, RATIO, HEAD_DIM))?,
            pool_slots: Some(&pool_slots_t),
            n_pools: &n_pools_t,
            tail_live: Some(&tail_live_t),
            slot_stride,
            n_kv_heads: KV_HEADS,
            scale: SCALE,
        })?;
        assert_eq!(bits(&staged_i8)?, bits(&ref_f16)?);
        Ok(())
    }
}
