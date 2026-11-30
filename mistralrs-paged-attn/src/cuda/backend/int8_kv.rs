use candle_core::{Result, Tensor};

pub struct V100Int8KvWrite<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub slot_mapping: &'a Tensor,
}

pub struct V100Int8KvDecode<'a> {
    pub query: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub context_lens: &'a Tensor,
    pub max_context_len: usize,
    pub softmax_scale: f32,
}

pub fn v100_int8_kv_write(ctx: &V100Int8KvWrite<'_>) -> Result<()> {
    #[cfg(has_v100)]
    {
        run_write(ctx)
    }
    #[cfg(not(has_v100))]
    {
        let _ = ctx;
        candle_core::bail!("I8G64 KV needs a v100 CUDA_COMPUTE_CAP=70 build");
    }
}

pub fn v100_int8_kv_decode(ctx: &V100Int8KvDecode<'_>) -> Result<Tensor> {
    #[cfg(has_v100)]
    {
        run_decode(ctx)
    }
    #[cfg(not(has_v100))]
    {
        let _ = ctx;
        candle_core::bail!("I8G64 KV needs a v100 CUDA_COMPUTE_CAP=70 build");
    }
}

#[cfg(has_v100)]
mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;
    use core::ffi::{c_int, c_void};

    #[repr(C)]
    pub(super) struct WriteParams {
        pub key: *const c_void,
        pub value: *const c_void,
        pub key_cache: *mut u8,
        pub value_cache: *mut u8,
        pub slots: *const i64,
        pub key_stride: i64,
        pub value_stride: i64,
        pub heads: c_int,
        pub tokens: c_int,
    }

    #[repr(C)]
    pub(super) struct DecodeParams {
        pub query: *const c_void,
        pub key_cache: *const u8,
        pub value_cache: *const u8,
        pub block_tables: *const i32,
        pub context_lens: *const u32,
        pub partial_out: *mut f32,
        pub partial_max: *mut f32,
        pub partial_sum: *mut f32,
        pub out: *mut c_void,
        pub batch: c_int,
        pub query_heads: c_int,
        pub kv_heads: c_int,
        pub table_stride: c_int,
        pub partitions: c_int,
        pub scale: f32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_int8_kv_write(
            params: *const WriteParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_int8_kv_decode(
            params: *const DecodeParams,
            stream: CUstream,
        ) -> c_int;
    }
}

#[cfg(has_v100)]
fn c_int(value: usize) -> Result<core::ffi::c_int> {
    core::ffi::c_int::try_from(value).map_err(candle_core::Error::wrap)
}

#[cfg(has_v100)]
fn check_device(query: &Tensor, caches: &[&Tensor]) -> Result<()> {
    if !super::v100::v100_flash_prefill_available(query.device())
        || caches
            .iter()
            .any(|cache| !query.device().same_device(cache.device()))
    {
        candle_core::bail!("I8G64 KV requires tensors on the same SM70 CUDA device");
    }
    Ok(())
}

#[cfg(has_v100)]
struct Int8DecodeScratch {
    partial: Tensor,
    maxes: Tensor,
    sums: Tensor,
    device: candle_core::Device,
    batch: usize,
    heads: usize,
    partitions: usize,
    dim: usize,
}

#[cfg(has_v100)]
thread_local! {
    static DECODE_SCRATCH: std::cell::RefCell<Option<Int8DecodeScratch>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(has_v100)]
fn decode_scratch_reuse_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MISTRALRS_W7_I8_WS_REUSE")
            .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

#[cfg(has_v100)]
fn decode_scratch(
    batch: usize,
    heads: usize,
    partitions: usize,
    dim: usize,
    device: &candle_core::Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    use candle_core::DType;

    DECODE_SCRATCH.with(|slot| {
        let mut slot = slot.borrow_mut();
        let reusable = slot.as_ref().is_some_and(|scratch| {
            scratch.batch == batch
                && scratch.heads == heads
                && scratch.partitions == partitions
                && scratch.dim == dim
                && scratch.device.same_device(device)
        });
        if !reusable {
            let partial =
                unsafe { Tensor::empty((batch, heads, partitions, dim), DType::F32, device)? };
            let maxes = unsafe { Tensor::empty((batch, heads, partitions), DType::F32, device)? };
            let sums = unsafe { Tensor::empty((batch, heads, partitions), DType::F32, device)? };
            *slot = Some(Int8DecodeScratch {
                partial,
                maxes,
                sums,
                device: device.clone(),
                batch,
                heads,
                partitions,
                dim,
            });
        }
        let scratch = slot.as_ref().expect("decode scratch installed");
        Ok((
            scratch.partial.clone(),
            scratch.maxes.clone(),
            scratch.sums.clone(),
        ))
    })
}

#[cfg(has_v100)]
fn run_write(ctx: &V100Int8KvWrite<'_>) -> Result<()> {
    use super::slice_ptr_on_stream;
    use crate::int8_kv::{PackedInt8KvLayout, INT8_KV_HEAD_DIM};
    use candle_core::{DType, Storage};
    use half::f16;

    let layout = PackedInt8KvLayout::validate(ctx.key_cache, ctx.value_cache)?;
    let (tokens, heads, dim) = ctx.key.dims3()?;
    if dim != INT8_KV_HEAD_DIM
        || heads != layout.heads
        || ctx.value.dims() != ctx.key.dims()
        || ctx.key.dtype() != DType::F16
        || ctx.value.dtype() != DType::F16
        || ctx.slot_mapping.dtype() != DType::I64
        || ctx.slot_mapping.elem_count() != tokens
    {
        candle_core::bail!("I8G64 KV write requires f16 [tokens, heads, 256] and i64 slots");
    }
    check_device(
        ctx.key,
        &[ctx.value, ctx.key_cache, ctx.value_cache, ctx.slot_mapping],
    )?;
    let key = ctx.key.contiguous()?;
    let value = ctx.value.contiguous()?;
    let slots = ctx.slot_mapping.contiguous()?;
    let (ks, kl) = key.storage_and_layout();
    let (vs, vl) = value.storage_and_layout();
    let (kcs, kcl) = ctx.key_cache.storage_and_layout();
    let (vcs, vcl) = ctx.value_cache.storage_and_layout();
    let (ss, sl) = slots.storage_and_layout();
    let (
        Storage::Cuda(ks),
        Storage::Cuda(vs),
        Storage::Cuda(kcs),
        Storage::Cuda(vcs),
        Storage::Cuda(ss),
    ) = (&*ks, &*vs, &*kcs, &*vcs, &*ss)
    else {
        candle_core::bail!("I8G64 KV write requires CUDA storage");
    };
    let stream = key.device().as_cuda_device()?.cuda_stream();
    let kc = kcs.as_cuda_slice::<u8>()?;
    let vc = vcs.as_cuda_slice::<u8>()?;
    if !std::sync::Arc::ptr_eq(kc.stream(), &stream)
        || !std::sync::Arc::ptr_eq(vc.stream(), &stream)
    {
        candle_core::bail!("I8G64 KV write requires cache allocation on the execution stream");
    }
    let (kp, _kg) = slice_ptr_on_stream(ks.as_cuda_slice::<f16>()?, kl.start_offset(), &stream);
    let (vp, _vg) = slice_ptr_on_stream(vs.as_cuda_slice::<f16>()?, vl.start_offset(), &stream);
    let (kcp, _kcg) = slice_ptr_on_stream(kc, kcl.start_offset(), &stream);
    let (vcp, _vcg) = slice_ptr_on_stream(vc, vcl.start_offset(), &stream);
    let (sp, _sg) = slice_ptr_on_stream(ss.as_cuda_slice::<i64>()?, sl.start_offset(), &stream);
    let params = ffi::WriteParams {
        key: kp as *const core::ffi::c_void,
        value: vp as *const core::ffi::c_void,
        key_cache: kcp as *mut u8,
        value_cache: vcp as *mut u8,
        slots: sp as *const i64,
        key_stride: kl.stride()[0] as i64,
        value_stride: vl.stride()[0] as i64,
        heads: c_int(heads)?,
        tokens: c_int(tokens)?,
    };
    let status = unsafe { ffi::mistralrs_v100_int8_kv_write(&params, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("I8G64 KV write failed with CUDA status {status}");
    }
    Ok(())
}

#[cfg(has_v100)]
fn run_decode(ctx: &V100Int8KvDecode<'_>) -> Result<Tensor> {
    use super::slice_ptr_on_stream;
    use crate::int8_kv::{
        PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM, INT8_KV_PARTITION_SIZE,
    };
    use candle_core::{DType, Storage};
    use half::f16;

    let layout = PackedInt8KvLayout::validate(ctx.key_cache, ctx.value_cache)?;
    let (batch, heads, dim) = ctx.query.dims3()?;
    let (table_batch, table_width) = ctx.block_tables.dims2()?;
    if ctx.query.dtype() != DType::F16
        || dim != INT8_KV_HEAD_DIM
        || batch == 0
        || heads == 0
        || !heads.is_multiple_of(layout.heads)
        || table_batch != batch
        || table_width < ctx.max_context_len.div_ceil(INT8_KV_BLOCK_SIZE)
        || !matches!(ctx.block_tables.dtype(), DType::I32 | DType::U32)
        || ctx.context_lens.dtype() != DType::U32
        || ctx.context_lens.dims() != [batch]
        || ctx.max_context_len == 0
    {
        candle_core::bail!(
            "I8G64 decode requires f16 [batch, heads, 256], block tables and u32 lengths"
        );
    }
    check_device(
        ctx.query,
        &[
            ctx.key_cache,
            ctx.value_cache,
            ctx.block_tables,
            ctx.context_lens,
        ],
    )?;
    let query = ctx.query.contiguous()?;
    let tables = ctx.block_tables.contiguous()?;
    let lengths = ctx.context_lens.contiguous()?;
    let partitions = ctx.max_context_len.div_ceil(INT8_KV_PARTITION_SIZE);
    let (partial, maxes, sums, out) = if decode_scratch_reuse_enabled() {
        let (partial, maxes, sums) = decode_scratch(batch, heads, partitions, dim, query.device())?;
        let out = unsafe { Tensor::empty(query.shape(), DType::F16, query.device())? };
        (partial, maxes, sums, out)
    } else {
        unsafe {
            (
                Tensor::empty((batch, heads, partitions, dim), DType::F32, query.device())?,
                Tensor::empty((batch, heads, partitions), DType::F32, query.device())?,
                Tensor::empty((batch, heads, partitions), DType::F32, query.device())?,
                Tensor::empty(query.shape(), DType::F16, query.device())?,
            )
        }
    };
    let tensors = [
        &query,
        ctx.key_cache,
        ctx.value_cache,
        &tables,
        &lengths,
        &partial,
        &maxes,
        &sums,
        &out,
    ];
    let storage = tensors
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let cuda = storage
        .iter()
        .map(|(s, _)| match &**s {
            Storage::Cuda(s) => Ok(s),
            _ => candle_core::bail!("I8G64 decode requires CUDA storage"),
        })
        .collect::<Result<Vec<_>>>()?;
    let stream = query.device().as_cuda_device()?.cuda_stream();
    let capture = stream
        .capture_status()
        .map_err(|error| candle_core::Error::Cuda(Box::new(error)))?;
    if capture
        != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    {
        // The partition count follows max_context_len, which a captured graph would freeze.
        candle_core::bail!("I8G64 paged decode cannot be graph captured");
    }
    let (qp, _qg) = slice_ptr_on_stream(
        cuda[0].as_cuda_slice::<f16>()?,
        storage[0].1.start_offset(),
        &stream,
    );
    let (kp, _kg) = slice_ptr_on_stream(
        cuda[1].as_cuda_slice::<u8>()?,
        storage[1].1.start_offset(),
        &stream,
    );
    let (vp, _vg) = slice_ptr_on_stream(
        cuda[2].as_cuda_slice::<u8>()?,
        storage[2].1.start_offset(),
        &stream,
    );
    let (bp, _bg) = match tables.dtype() {
        DType::I32 => slice_ptr_on_stream(
            cuda[3].as_cuda_slice::<i32>()?,
            storage[3].1.start_offset(),
            &stream,
        ),
        DType::U32 => slice_ptr_on_stream(
            cuda[3].as_cuda_slice::<u32>()?,
            storage[3].1.start_offset(),
            &stream,
        ),
        _ => unreachable!(),
    };
    let (lp, _lg) = slice_ptr_on_stream(
        cuda[4].as_cuda_slice::<u32>()?,
        storage[4].1.start_offset(),
        &stream,
    );
    let (pp, _pg) = slice_ptr_on_stream(
        cuda[5].as_cuda_slice::<f32>()?,
        storage[5].1.start_offset(),
        &stream,
    );
    let (mp, _mg) = slice_ptr_on_stream(
        cuda[6].as_cuda_slice::<f32>()?,
        storage[6].1.start_offset(),
        &stream,
    );
    let (sp, _sg) = slice_ptr_on_stream(
        cuda[7].as_cuda_slice::<f32>()?,
        storage[7].1.start_offset(),
        &stream,
    );
    let (op, _og) = slice_ptr_on_stream(
        cuda[8].as_cuda_slice::<f16>()?,
        storage[8].1.start_offset(),
        &stream,
    );
    let params = ffi::DecodeParams {
        query: qp as *const core::ffi::c_void,
        key_cache: kp as *const u8,
        value_cache: vp as *const u8,
        block_tables: bp as *const i32,
        context_lens: lp as *const u32,
        partial_out: pp as *mut f32,
        partial_max: mp as *mut f32,
        partial_sum: sp as *mut f32,
        out: op as *mut core::ffi::c_void,
        batch: c_int(batch)?,
        query_heads: c_int(heads)?,
        kv_heads: c_int(layout.heads)?,
        table_stride: c_int(table_width)?,
        partitions: c_int(partitions)?,
        scale: ctx.softmax_scale,
    };
    let status = unsafe { ffi::mistralrs_v100_int8_kv_decode(&params, stream.cu_stream()) };
    if status != 0 {
        candle_core::bail!("I8G64 KV decode failed with CUDA status {status}");
    }
    Ok(out.clone())
}

#[cfg(all(test, has_v100))]
mod tests {
    use super::*;
    use crate::int8_kv::{
        tests::{decode, encode},
        PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM, INT8_KV_ROW_BYTES,
    };
    use candle_core::{DType, Device};
    use half::f16;
    use std::collections::HashMap;

    const LENGTHS: [usize; 2] = [521, 33];
    const QUERY_HEADS: usize = 2;
    const PAGES: usize = 21;
    const TABLE_WIDTH: usize = 17;
    const OUTPUT_LIMIT: f32 = 0.03;
    const PIPE_ENV: &str = "MISTRALRS_W7_DECODE_PIPE";
    const ALIGNMENT_HEADS: usize = 6;
    const CACHE_OFFSETS: [usize; 4] = [0, 2, 4, 6];
    const ALIGNMENT_CASES: [(usize, &[u32]); 5] = [
        (32_768, &[32_768, 0, 513, 32_765]),
        (131_072, &[131_072]),
        (32_768, &[32_768, 513, 32_765]),
        (65_536, &[65_536, 65_533]),
        (98_304, &[98_304]),
    ];
    const SPARE_PAGES: usize = 3;
    const PAGE_STEP: usize = 37;
    const PAGE_BIAS: usize = 11;
    const PAYLOAD_ROW_STEP: usize = 17;
    const PAYLOAD_DIM_STEP: usize = 13;
    const VALUE_SALT: usize = 31;
    const ALIGNMENT_SCALE_BITS: [u16; 4] = [0x1400, 0x1800, 0x1c00, 0x2000];
    const QUERY_STEP: f32 = 0.015625;

    fn reference(q: &[f16], key: &[u8], value: &[u8], tables: &[i32]) -> Vec<f32> {
        let layout = PackedInt8KvLayout {
            pages: PAGES,
            heads: 1,
        };
        let mut output = Vec::new();
        let scale = 1.0 / (INT8_KV_HEAD_DIM as f32).sqrt();
        for (batch, &length) in LENGTHS.iter().enumerate() {
            for head in 0..QUERY_HEADS {
                let query =
                    &q[(batch * QUERY_HEADS + head) * INT8_KV_HEAD_DIM..][..INT8_KV_HEAD_DIM];
                let mut scores = Vec::new();
                for token in 0..length {
                    let page = tables[batch * TABLE_WIDTH + token / INT8_KV_BLOCK_SIZE] as usize;
                    let offset = layout.row_offset(page, 0, token % INT8_KV_BLOCK_SIZE);
                    let row = key[offset..offset + INT8_KV_ROW_BYTES].try_into().unwrap();
                    scores.push(
                        (0..INT8_KV_HEAD_DIM)
                            .map(|dim| query[dim].to_f32() * decode(row, dim).to_f32())
                            .sum::<f32>()
                            * scale,
                    );
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum = scores.iter().map(|score| (score - max).exp()).sum::<f32>();
                for dim in 0..INT8_KV_HEAD_DIM {
                    let mut result = 0.0f32;
                    for token in 0..length {
                        let page =
                            tables[batch * TABLE_WIDTH + token / INT8_KV_BLOCK_SIZE] as usize;
                        let offset = layout.row_offset(page, 0, token % INT8_KV_BLOCK_SIZE);
                        let row = value[offset..offset + INT8_KV_ROW_BYTES]
                            .try_into()
                            .unwrap();
                        result += (scores[token] - max).exp() / sum * decode(row, dim).to_f32();
                    }
                    output.push(result);
                }
            }
        }
        output
    }

    #[test]
    #[ignore = "requires an SM70 GPU and an isolated --exact test process"]
    fn int8_decode_pipe_aligned_and_shifted_caches_match_bits() -> Result<()> {
        unsafe { std::env::set_var(PIPE_ENV, "1") };
        let device = Device::new_cuda(0)?;
        assert!(super::super::v100::v100_flash_prefill_available(&device));
        for (context, lengths) in ALIGNMENT_CASES {
            let batch = lengths.len();
            let table_width = context.div_ceil(INT8_KV_BLOCK_SIZE);
            let table_entries = batch * table_width;
            let layout = PackedInt8KvLayout {
                pages: table_entries + SPARE_PAGES,
                heads: 1,
            };
            let bytes = layout.pages * INT8_KV_BLOCK_SIZE * INT8_KV_ROW_BYTES;
            let mut caches = [vec![0u8; bytes], vec![0u8; bytes]];
            for (kind, cache) in caches.iter_mut().enumerate() {
                for (row, packed) in cache.chunks_exact_mut(INT8_KV_ROW_BYTES).enumerate() {
                    for (dim, code) in packed[..INT8_KV_HEAD_DIM].iter_mut().enumerate() {
                        *code = (row * PAYLOAD_ROW_STEP
                            + dim * PAYLOAD_DIM_STEP
                            + kind * VALUE_SALT) as u8;
                    }
                    for (group, scale) in packed[INT8_KV_HEAD_DIM..]
                        .chunks_exact_mut(size_of::<f16>())
                        .enumerate()
                    {
                        scale.copy_from_slice(
                            &ALIGNMENT_SCALE_BITS
                                [(row + group + kind) % ALIGNMENT_SCALE_BITS.len()]
                            .to_ne_bytes(),
                        );
                    }
                }
            }
            let tables = (0..table_entries)
                .map(|index| ((index * PAGE_STEP + PAGE_BIAS) % layout.pages) as i32)
                .collect::<Vec<_>>();
            let mut unique_pages = tables.clone();
            unique_pages.sort_unstable();
            unique_pages.dedup();
            assert_eq!(unique_pages.len(), table_entries);
            let tables = Tensor::from_vec(tables, (batch, table_width), &device)?;
            let lengths = Tensor::from_vec(lengths.to_vec(), batch, &device)?;
            let query = (0..batch * ALIGNMENT_HEADS * INT8_KV_HEAD_DIM)
                .map(|index| {
                    f16::from_f32(
                        ((index % INT8_KV_BLOCK_SIZE) as f32 - (INT8_KV_BLOCK_SIZE / 2) as f32)
                            * QUERY_STEP,
                    )
                })
                .collect::<Vec<_>>();
            let query =
                Tensor::from_vec(query, (batch, ALIGNMENT_HEADS, INT8_KV_HEAD_DIM), &device)?;
            let shifted_cache = |packed: &[u8], offset: usize| -> Result<Tensor> {
                let mut storage = vec![0u8; offset];
                storage.extend_from_slice(packed);
                let view = Tensor::from_vec(storage, offset + packed.len(), &device)?
                    .narrow(0, offset, packed.len())?
                    .reshape(layout.shape())?;
                assert_eq!(view.layout().start_offset(), offset);
                assert!(view.is_contiguous());
                Ok(view)
            };
            let mut aligned = None;
            for offset in CACHE_OFFSETS {
                let key = shifted_cache(&caches[0], offset)?;
                let value = shifted_cache(&caches[1], offset)?;
                assert_eq!(PackedInt8KvLayout::validate(&key, &value)?, layout);
                let output = v100_int8_kv_decode(&V100Int8KvDecode {
                    query: &query,
                    key_cache: &key,
                    value_cache: &value,
                    block_tables: &tables,
                    context_lens: &lengths,
                    max_context_len: context,
                    softmax_scale: 1.0 / (INT8_KV_HEAD_DIM as f32).sqrt(),
                })?
                .flatten_all()?
                .to_vec1::<f16>()?;
                assert!(output.iter().all(|value| value.is_finite()));
                assert!(output.iter().any(|value| *value != f16::ZERO));
                let bits = output
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>();
                if let Some(aligned) = aligned.as_ref() {
                    assert_eq!(
                        &bits, aligned,
                        "batch={batch} context={context} offset={offset}"
                    );
                } else {
                    aligned = Some(bits);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_write_decode_fragmented_slot_reuse_and_page_copy() -> Result<()> {
        let device = Device::new_cuda(0)?;
        assert!(super::super::v100::v100_flash_prefill_available(&device));
        let layout = PackedInt8KvLayout {
            pages: PAGES,
            heads: 1,
        };
        let mut key_cache = Tensor::zeros(layout.shape(), DType::U8, &device)?;
        let mut value_cache = Tensor::zeros(layout.shape(), DType::U8, &device)?;
        let mut tables = vec![0i32; LENGTHS.len() * TABLE_WIDTH];
        for page in 0..TABLE_WIDTH {
            tables[page] = (19 - page) as i32;
        }
        tables[TABLE_WIDTH] = 1;
        tables[TABLE_WIDTH + 1] = 2;
        let mut slots = Vec::new();
        let mut key = Vec::new();
        let mut value = Vec::new();
        for (batch, &length) in LENGTHS.iter().enumerate() {
            for token in 0..length {
                let page = tables[batch * TABLE_WIDTH + token / INT8_KV_BLOCK_SIZE];
                slots.push(
                    page as i64 * INT8_KV_BLOCK_SIZE as i64 + (token % INT8_KV_BLOCK_SIZE) as i64,
                );
                for dim in 0..INT8_KV_HEAD_DIM {
                    let k = if token == 0 {
                        0.0
                    } else if token == 1 {
                        f16::from_bits(1).to_f32()
                    } else if token == 3 {
                        match dim % 64 {
                            0 => 63.5,
                            1 => 0.25,
                            2 => 0.75,
                            3 => -0.25,
                            4 => -0.75,
                            5 => f16::from_bits(f16::from_f32(0.25).to_bits() - 1).to_f32(),
                            6 => f16::from_bits(f16::from_f32(0.25).to_bits() + 1).to_f32(),
                            _ => 0.0,
                        }
                    } else if token == 2 && dim < 64 {
                        f16::MAX.to_f32()
                    } else {
                        ((token * 17 + dim * 3 + batch * 7) % 101) as f32 * 0.03 - 1.5
                    };
                    key.push(f16::from_f32(k));
                    value.push(f16::from_f32(
                        ((token * 11 + dim * 7 + batch * 13) % 79) as f32 * 0.04 - 1.6,
                    ));
                }
            }
        }
        slots.push(-1);
        key.extend([f16::MAX; INT8_KV_HEAD_DIM]);
        value.extend([f16::MIN; INT8_KV_HEAD_DIM]);
        let tokens = slots.len();
        let k = Tensor::from_vec(key.clone(), (tokens, 1, INT8_KV_HEAD_DIM), &device)?;
        let v = Tensor::from_vec(value.clone(), (tokens, 1, INT8_KV_HEAD_DIM), &device)?;
        let slot_tensor = Tensor::from_vec(slots.clone(), tokens, &device)?;
        v100_int8_kv_write(&V100Int8KvWrite {
            key: &k,
            value: &v,
            key_cache: &key_cache,
            value_cache: &value_cache,
            slot_mapping: &slot_tensor,
        })?;
        let packed = key_cache.flatten_all()?.to_vec1::<u8>()?;
        let packed_value = value_cache.flatten_all()?.to_vec1::<u8>()?;
        for (source, bytes) in [(&key, &packed), (&value, &packed_value)] {
            for token in 0..tokens - 1 {
                let offset = layout.row_offset(
                    slots[token] as usize / INT8_KV_BLOCK_SIZE,
                    0,
                    slots[token] as usize % INT8_KV_BLOCK_SIZE,
                );
                let row = source[token * INT8_KV_HEAD_DIM..(token + 1) * INT8_KV_HEAD_DIM]
                    .try_into()
                    .unwrap();
                let expected = encode(row);
                assert_eq!(&bytes[offset..offset + INT8_KV_ROW_BYTES], &expected);
            }
        }
        assert!(packed[..INT8_KV_BLOCK_SIZE * INT8_KV_ROW_BYTES]
            .iter()
            .all(|&x| x == 0));
        let replacement = vec![f16::from_f32(-0.25); INT8_KV_HEAD_DIM];
        let replacement_key =
            Tensor::from_vec(replacement.clone(), (1, 1, INT8_KV_HEAD_DIM), &device)?;
        let replacement_slot = Tensor::new(&[slots[2]], &device)?;
        v100_int8_kv_write(&V100Int8KvWrite {
            key: &replacement_key,
            value: &replacement_key,
            key_cache: &key_cache,
            value_cache: &value_cache,
            slot_mapping: &replacement_slot,
        })?;
        let packed = key_cache.flatten_all()?.to_vec1::<u8>()?;
        let offset = layout.row_offset(
            slots[2] as usize / INT8_KV_BLOCK_SIZE,
            0,
            slots[2] as usize % INT8_KV_BLOCK_SIZE,
        );
        assert_eq!(
            &packed[offset..offset + INT8_KV_ROW_BYTES],
            &encode(replacement.as_slice().try_into().unwrap())
        );
        crate::cuda::backend::copy_blocks(
            vec![&mut key_cache],
            vec![&mut value_cache],
            &HashMap::from([(19, vec![20])]),
        )?;
        tables[0] = 20;
        let query = (0..LENGTHS.len() * QUERY_HEADS * INT8_KV_HEAD_DIM)
            .map(|index| f16::from_f32(((index * 3) % 31) as f32 * 0.02 - 0.3))
            .collect::<Vec<_>>();
        let q = Tensor::from_vec(
            query.clone(),
            (LENGTHS.len(), QUERY_HEADS, INT8_KV_HEAD_DIM),
            &device,
        )?;
        let table_tensor = Tensor::from_vec(tables.clone(), (LENGTHS.len(), TABLE_WIDTH), &device)?;
        let lengths = Tensor::new(&LENGTHS.map(|x| x as u32), &device)?;
        let got = v100_int8_kv_decode(&V100Int8KvDecode {
            query: &q,
            key_cache: &key_cache,
            value_cache: &value_cache,
            block_tables: &table_tensor,
            context_lens: &lengths,
            max_context_len: LENGTHS[0],
            softmax_scale: 1.0 / (INT8_KV_HEAD_DIM as f32).sqrt(),
        })?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let want = reference(
            &query,
            &key_cache.flatten_all()?.to_vec1::<u8>()?,
            &value_cache.flatten_all()?.to_vec1::<u8>()?,
            &tables,
        );
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error < OUTPUT_LIMIT, "I8G64 decode max abs error {error}");
        Ok(())
    }
}
