//! SM70 sharded top-16 candidate pack/merge, greedy key limb pack/unpack, and device-resident bilinear selector walk.

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};

use crate::{
    models::glm5_next::drafter::{BLOCK_ROWS, CANDIDATES, DRAFTS},
    v100::glm5_drafter::SELECTOR_RANK,
};

pub const KEY_LIMBS: usize = 4;
pub const MAX_WORLD: usize = 8;
pub const MAX_TOPK_ROWS: usize = 8 * BLOCK_ROWS;
pub const SPARSE_TOPK: usize = 128;
pub const MAX_SPARSE_TOPK_ROWS: usize = 64;
pub const MAX_MULTI_SLOTS: usize = 8;
pub const SAMPLE_SPEC_FIELDS: usize = 4;

const KEY_WORDS: usize = 2;
const TOPK_CHUNK: usize = 4096;
const TOPK_WARPS: usize = 8;
const VEC_ALIGN: u64 = 16;
const FLOATS: &[DType] = &[DType::F16, DType::F32];
const REJECT_SLOT_WORDS: usize = 8 + 2 * DRAFTS + 2 * DRAFTS * CANDIDATES;
const REJECT_OUT_WORDS: usize = 3;
const REJECT_STATUS_OK: u32 = 0;

mod ffi {
    #[repr(C)]
    pub(super) struct ShardTopkPackArgs {
        pub logits: u64,
        pub keys: u64,
        pub packed: u64,
        pub rows: i32,
        pub local_vocab: i32,
        pub chunks: i32,
        pub dt: i32,
        pub vocab_base: u32,
        pub rank: i32,
        pub world: i32,
    }

    #[repr(C)]
    pub(super) struct ShardTopkMergeArgs {
        pub packed: u64,
        pub vals: u64,
        pub ids: u64,
        pub world: i32,
        pub rows: i32,
    }

    #[repr(C)]
    pub(super) struct SelectorStepsArgs {
        pub vals: u64,
        pub ids: u64,
        pub g: u64,
        pub pred: u64,
        pub succ: u64,
        pub anchor: u64,
        pub lattice: u64,
        pub drafts: u64,
        pub steps: i32,
        pub vocab: u32,
    }

    #[repr(C)]
    pub(super) struct SelectorMultiArgs {
        pub vals: u64,
        pub ids: u64,
        pub g: u64,
        pub pred: u64,
        pub succ: u64,
        pub anchors: u64,
        pub specs: u64,
        pub uniforms: u64,
        pub lattice: u64,
        pub drafts: u64,
        pub probs: u64,
        pub slots: i32,
        pub steps: i32,
        pub uniform_stride: i32,
        pub vocab: u32,
    }

    #[repr(C)]
    pub(super) struct SparseRejectMultiArgs {
        pub top_vals: u64,
        pub top_ids: u64,
        pub slots: u64,
        pub out_words: u64,
        pub n_slots: i32,
        pub total_rows: i32,
    }

    #[repr(C)]
    pub(super) struct KeyPackArgs {
        pub keys: u64,
        pub packed: u64,
        pub rows: i32,
        pub rank: i32,
        pub world: i32,
    }

    #[repr(C)]
    pub(super) struct KeyUnpackArgs {
        pub packed: u64,
        pub keys: u64,
        pub total: i32,
    }

    #[repr(C)]
    pub(super) struct PackSampledOutArgs {
        pub drafts: u64,
        pub ids: u64,
        pub probs: u64,
        pub packed: u64,
        pub drafts_elems: i32,
        pub cand_elems: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_glm5_drafter_select_shard_topk16_pack(
            a: *const ShardTopkPackArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_shard_topk16_merge(
            a: *const ShardTopkMergeArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_shard_topk128_pack(
            a: *const ShardTopkPackArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_shard_topk128_merge(
            a: *const ShardTopkMergeArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_walk_steps(
            a: *const SelectorStepsArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_walk_multi_greedy(
            a: *const SelectorMultiArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_walk_multi_sampled(
            a: *const SelectorMultiArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_pack_sampled_out(
            a: *const PackSampledOutArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_sparse_topk_reject_multi(
            a: *const SparseRejectMultiArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_pack_u64_keys_f32(
            a: *const KeyPackArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_unpack_u64_keys_u32(
            a: *const KeyUnpackArgs,
            stream: i64,
        ) -> i32;
    }
}

fn ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("glm5 drafter select kernels expect CUDA tensors");
    };
    macro_rules! dev_ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::F16 => dev_ptr!(half::f16),
        DType::F32 => dev_ptr!(f32),
        DType::I32 => dev_ptr!(i32),
        DType::U32 => dev_ptr!(u32),
        DType::I64 => dev_ptr!(i64),
        other => candle_core::bail!("glm5 drafter select kernels have no pointer for {other:?}"),
    })
}

fn aligned_ptr(what: &str, t: &Tensor, align: u64) -> Result<u64> {
    let p = ptr(t)?;
    if !p.is_multiple_of(align) {
        candle_core::bail!("glm5 drafter select {what} must be {align}-byte aligned");
    }
    Ok(p)
}

fn check(what: &str, t: &Tensor, dtypes: &[DType], dims: &[usize]) -> Result<()> {
    if !dtypes.contains(&t.dtype())
        || t.dims() != dims
        || !t.is_contiguous()
        || !t.device().is_cuda()
    {
        candle_core::bail!(
            "glm5 drafter select {what}: expected contiguous CUDA {dtypes:?} {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

fn check_scalar(what: &str, t: &Tensor, dtype: DType) -> Result<()> {
    if t.dtype() != dtype || t.elem_count() != 1 || !t.device().is_cuda() {
        candle_core::bail!(
            "glm5 drafter select {what}: expected a CUDA {dtype:?} scalar, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

fn dt_code(t: &Tensor) -> i32 {
    match t.dtype() {
        DType::F32 => 1,
        _ => 0,
    }
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn status(op: &str, code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("glm5 drafter select {op} failed with CUDA status {code}");
    }
    Ok(())
}

fn int(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(candle_core::Error::wrap)
}

/// Packs this shard's top-16 global-id keys into slice `rank` of f32 `[world, rows, 16, 4]`, zeroing `r != rank`.
pub fn shard_topk16_pack(
    logits: &Tensor,
    vocab_base: usize,
    rank: usize,
    world: usize,
) -> Result<Tensor> {
    let (rows, local_vocab) = logits.dims2()?;
    check(
        "shard_topk16_pack logits",
        logits,
        FLOATS,
        &[rows, local_vocab],
    )?;
    if !(1..=MAX_TOPK_ROWS).contains(&rows)
        || local_vocab < CANDIDATES
        || !(1..=MAX_WORLD).contains(&world)
        || rank >= world
    {
        candle_core::bail!(
            "glm5 drafter shard_topk16_pack takes rows 1..={MAX_TOPK_ROWS}, local_vocab >= {CANDIDATES}, rank < world in 1..={MAX_WORLD}, got rows={rows} local_vocab={local_vocab} rank={rank} world={world}"
        );
    }
    if vocab_base
        .checked_add(local_vocab)
        .is_none_or(|end| end > u32::MAX as usize)
    {
        candle_core::bail!(
            "glm5 drafter shard_topk16_pack global id range {vocab_base} + {local_vocab} exceeds u32"
        );
    }
    let chunks = local_vocab.div_ceil(TOPK_CHUNK);
    let dev = logits.device();
    // Safety: the partial and merge/pack kernels write every element before it is read.
    let keys = unsafe { Tensor::empty((rows, chunks * TOPK_WARPS * CANDIDATES), DType::I64, dev)? };
    let packed = unsafe { Tensor::empty((world, rows, CANDIDATES, KEY_LIMBS), DType::F32, dev)? };
    let args = ffi::ShardTopkPackArgs {
        logits: ptr(logits)?,
        keys: ptr(&keys)?,
        packed: ptr(&packed)?,
        rows: int(rows)?,
        local_vocab: int(local_vocab)?,
        chunks: int(chunks)?,
        dt: dt_code(logits),
        vocab_base: vocab_base as u32,
        rank: int(rank)?,
        world: int(world)?,
    };
    status("shard_topk16_pack", unsafe {
        ffi::mistralrs_glm5_drafter_select_shard_topk16_pack(&args, stream(dev)?)
    })?;
    Ok(packed)
}

/// Merges `world * 16` candidate keys from summed `packed` f32 `[world, rows, 16, 4]` into `(vals, ids)`.
pub fn shard_topk16_merge(packed: &Tensor, world: usize, rows: usize) -> Result<(Tensor, Tensor)> {
    if !(1..=MAX_WORLD).contains(&world) || !(1..=MAX_TOPK_ROWS).contains(&rows) {
        candle_core::bail!(
            "glm5 drafter shard_topk16_merge takes world 1..={MAX_WORLD} and rows 1..={MAX_TOPK_ROWS}, got world={world} rows={rows}"
        );
    }
    check(
        "shard_topk16_merge packed",
        packed,
        &[DType::F32],
        &[world, rows, CANDIDATES, KEY_LIMBS],
    )?;
    let dev = packed.device();
    // Safety: the merge kernel writes every element of `vals` and `ids`.
    let vals = unsafe { Tensor::empty((rows, CANDIDATES), DType::F32, dev)? };
    let ids = unsafe { Tensor::empty((rows, CANDIDATES), DType::U32, dev)? };
    let args = ffi::ShardTopkMergeArgs {
        packed: ptr(packed)?,
        vals: ptr(&vals)?,
        ids: ptr(&ids)?,
        world: int(world)?,
        rows: int(rows)?,
    };
    status("shard_topk16_merge", unsafe {
        ffi::mistralrs_glm5_drafter_select_shard_topk16_merge(&args, stream(dev)?)
    })?;
    Ok((vals, ids))
}

/// Device-resident inputs for [`selector_walk_device`].
pub struct DeviceSelectorInputs<'a> {
    pub vals: &'a Tensor,
    pub ids: &'a Tensor,
    pub g: &'a Tensor,
    pub pred: &'a Tensor,
    pub succ: &'a Tensor,
    pub anchor: &'a Tensor,
}

/// Runs the bilinear selector lattice and greedy walk over `0..steps` on device, returning u32 `[steps]`.
pub fn selector_walk_device(a: &DeviceSelectorInputs<'_>, steps: usize) -> Result<Tensor> {
    selector_walk_with_lattice_device(a, steps).map(|(drafts, _)| drafts)
}

pub fn selector_walk_with_lattice_device(
    a: &DeviceSelectorInputs<'_>,
    steps: usize,
) -> Result<(Tensor, Tensor)> {
    if !(1..=DRAFTS).contains(&steps) {
        candle_core::bail!(
            "glm5 drafter selector_walk_device takes steps 1..={DRAFTS}, got {steps}"
        );
    }
    let rows = a.vals.dim(0)?;
    let g_rows = a.g.dim(0)?;
    let vocab = a.pred.dim(0)?;
    if !(steps..=DRAFTS).contains(&rows)
        || !(steps..=DRAFTS).contains(&g_rows)
        || vocab == 0
        || vocab > u32::MAX as usize
    {
        candle_core::bail!(
            "glm5 drafter selector_walk_device needs rows in {steps}..={DRAFTS} and vocab in 1..=u32::MAX, got vals_rows={rows} g_rows={g_rows} vocab={vocab}"
        );
    }
    check("selector vals", a.vals, &[DType::F32], &[rows, CANDIDATES])?;
    check("selector ids", a.ids, &[DType::U32], &[rows, CANDIDATES])?;
    check("selector g", a.g, &[DType::F32], &[g_rows, SELECTOR_RANK])?;
    check(
        "selector pred",
        a.pred,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check(
        "selector succ",
        a.succ,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check_scalar("selector anchor", a.anchor, DType::U32)?;
    let dev = a.vals.device();
    for (what, t) in [
        ("ids", a.ids),
        ("g", a.g),
        ("pred", a.pred),
        ("succ", a.succ),
        ("anchor", a.anchor),
    ] {
        if !t.device().same_device(dev) {
            candle_core::bail!("glm5 drafter selector {what} is on a different device than vals");
        }
    }
    // Safety: the lattice and walk kernels write every element of `lattice` and `drafts`.
    let lattice = unsafe { Tensor::empty((steps, CANDIDATES, CANDIDATES), DType::F32, dev)? };
    let drafts = unsafe { Tensor::empty(steps, DType::U32, dev)? };
    let args = ffi::SelectorStepsArgs {
        vals: ptr(a.vals)?,
        ids: ptr(a.ids)?,
        g: ptr(a.g)?,
        pred: aligned_ptr("selector pred", a.pred, VEC_ALIGN)?,
        succ: aligned_ptr("selector succ", a.succ, VEC_ALIGN)?,
        anchor: ptr(a.anchor)?,
        lattice: ptr(&lattice)?,
        drafts: ptr(&drafts)?,
        steps: int(steps)?,
        vocab: vocab as u32,
    };
    status("selector_walk_device", unsafe {
        ffi::mistralrs_glm5_drafter_select_walk_steps(&args, stream(dev)?)
    })?;
    Ok((drafts, lattice))
}

/// Packs u32 `[rows, 2]` greedy keys into f32 `[world, rows, 4]` limbs in slice `rank` with zeros in `r != rank`.
pub fn pack_u64_keys_f32(keys_u32: &Tensor, rank: usize, world: usize) -> Result<Tensor> {
    let rows = keys_u32.dim(0)?;
    if rows == 0 || !(1..=MAX_WORLD).contains(&world) || rank >= world {
        candle_core::bail!(
            "glm5 drafter pack_u64_keys_f32 takes rows >= 1 and rank < world in 1..={MAX_WORLD}, got rows={rows} rank={rank} world={world}"
        );
    }
    check(
        "pack_u64_keys_f32 keys",
        keys_u32,
        &[DType::U32],
        &[rows, KEY_WORDS],
    )?;
    let dev = keys_u32.device();
    let _ = int(world.checked_mul(rows).ok_or_else(|| {
        candle_core::Error::Msg("pack_u64_keys_f32 world * rows overflow".into())
    })?)?;
    // Safety: the kernel writes every `[world, rows, 4]` element.
    let packed = unsafe { Tensor::empty((world, rows, KEY_LIMBS), DType::F32, dev)? };
    let args = ffi::KeyPackArgs {
        keys: ptr(keys_u32)?,
        packed: ptr(&packed)?,
        rows: int(rows)?,
        rank: int(rank)?,
        world: int(world)?,
    };
    status("pack_u64_keys_f32", unsafe {
        ffi::mistralrs_glm5_drafter_select_pack_u64_keys_f32(&args, stream(dev)?)
    })?;
    Ok(packed)
}

/// Unpacks summed f32 `[world, rows, 4]` limbs into u32 `[world * rows, 2]` keys matching `AllGather(0)` rank order.
pub fn unpack_u64_keys_u32(packed_f32: &Tensor, world: usize, rows: usize) -> Result<Tensor> {
    if rows == 0 || !(1..=MAX_WORLD).contains(&world) {
        candle_core::bail!(
            "glm5 drafter unpack_u64_keys_u32 takes rows >= 1 and world in 1..={MAX_WORLD}, got rows={rows} world={world}"
        );
    }
    check(
        "unpack_u64_keys_u32 packed",
        packed_f32,
        &[DType::F32],
        &[world, rows, KEY_LIMBS],
    )?;
    let total = world.checked_mul(rows).ok_or_else(|| {
        candle_core::Error::Msg("unpack_u64_keys_u32 world * rows overflow".into())
    })?;
    let dev = packed_f32.device();
    // Safety: the kernel writes both u32 words of every item in `0..total`.
    let keys = unsafe { Tensor::empty((total, KEY_WORDS), DType::U32, dev)? };
    let args = ffi::KeyUnpackArgs {
        packed: ptr(packed_f32)?,
        keys: ptr(&keys)?,
        total: int(total)?,
    };
    status("unpack_u64_keys_u32", unsafe {
        ffi::mistralrs_glm5_drafter_select_unpack_u64_keys_u32(&args, stream(dev)?)
    })?;
    Ok(keys)
}

/// Packs this shard's top-128 global-id keys into slice `rank` of f32 `[world, rows, 128, 4]`, zeroing `r != rank`.
pub fn shard_topk128_pack(
    logits: &Tensor,
    vocab_base: usize,
    rank: usize,
    world: usize,
) -> Result<Tensor> {
    let (rows, local_vocab) = logits.dims2()?;
    check(
        "shard_topk128_pack logits",
        logits,
        FLOATS,
        &[rows, local_vocab],
    )?;
    if !(1..=MAX_SPARSE_TOPK_ROWS).contains(&rows)
        || local_vocab == 0
        || !(1..=MAX_WORLD).contains(&world)
        || rank >= world
    {
        candle_core::bail!(
            "glm5 drafter shard_topk128_pack takes rows 1..={MAX_SPARSE_TOPK_ROWS}, local_vocab >= 1, rank < world in 1..={MAX_WORLD}, got rows={rows} local_vocab={local_vocab} rank={rank} world={world}"
        );
    }
    if vocab_base
        .checked_add(local_vocab)
        .is_none_or(|end| end > u32::MAX as usize)
    {
        candle_core::bail!(
            "glm5 drafter shard_topk128_pack global id range {vocab_base} + {local_vocab} exceeds u32"
        );
    }
    let chunks = local_vocab.div_ceil(TOPK_CHUNK);
    let dev = logits.device();
    // Safety: the partial and merge/pack kernels write every element before it is read.
    let keys =
        unsafe { Tensor::empty((rows, chunks * TOPK_WARPS * SPARSE_TOPK), DType::I64, dev)? };
    let packed = unsafe { Tensor::empty((world, rows, SPARSE_TOPK, KEY_LIMBS), DType::F32, dev)? };
    let args = ffi::ShardTopkPackArgs {
        logits: ptr(logits)?,
        keys: ptr(&keys)?,
        packed: ptr(&packed)?,
        rows: int(rows)?,
        local_vocab: int(local_vocab)?,
        chunks: int(chunks)?,
        dt: dt_code(logits),
        vocab_base: vocab_base as u32,
        rank: int(rank)?,
        world: int(world)?,
    };
    status("shard_topk128_pack", unsafe {
        ffi::mistralrs_glm5_drafter_select_shard_topk128_pack(&args, stream(dev)?)
    })?;
    Ok(packed)
}

pub fn shard_topk128_merge_into(
    packed: &Tensor,
    world: usize,
    rows: usize,
    vals_out: &Tensor,
    ids_out: &Tensor,
) -> Result<()> {
    if !(1..=MAX_WORLD).contains(&world) || !(1..=MAX_SPARSE_TOPK_ROWS).contains(&rows) {
        candle_core::bail!(
            "glm5 drafter shard_topk128_merge takes world 1..={MAX_WORLD} and rows 1..={MAX_SPARSE_TOPK_ROWS}, got world={world} rows={rows}"
        );
    }
    check(
        "shard_topk128_merge packed",
        packed,
        &[DType::F32],
        &[world, rows, SPARSE_TOPK, KEY_LIMBS],
    )?;
    check(
        "shard_topk128_merge vals_out",
        vals_out,
        &[DType::F32],
        &[rows, SPARSE_TOPK],
    )?;
    check(
        "shard_topk128_merge ids_out",
        ids_out,
        &[DType::U32],
        &[rows, SPARSE_TOPK],
    )?;
    let dev = packed.device();
    if !vals_out.device().same_device(dev) || !ids_out.device().same_device(dev) {
        candle_core::bail!("glm5 drafter shard_topk128_merge outputs are on a different device");
    }
    let args = ffi::ShardTopkMergeArgs {
        packed: ptr(packed)?,
        vals: ptr(vals_out)?,
        ids: ptr(ids_out)?,
        world: int(world)?,
        rows: int(rows)?,
    };
    status("shard_topk128_merge", unsafe {
        ffi::mistralrs_glm5_drafter_select_shard_topk128_merge(&args, stream(dev)?)
    })
}

/// Merges `world * 128` candidate keys from summed `packed` f32 `[world, rows, 128, 4]` into `(vals, ids)`.
pub fn shard_topk128_merge(packed: &Tensor, world: usize, rows: usize) -> Result<(Tensor, Tensor)> {
    let dev = packed.device();
    // Safety: the merge kernel writes every element of `vals` and `ids`.
    let vals = unsafe { Tensor::empty((rows, SPARSE_TOPK), DType::F32, dev)? };
    let ids = unsafe { Tensor::empty((rows, SPARSE_TOPK), DType::U32, dev)? };
    shard_topk128_merge_into(packed, world, rows, &vals, &ids)?;
    Ok((vals, ids))
}

pub struct MultiSelectorInputs<'a> {
    pub vals: &'a Tensor,
    pub ids: &'a Tensor,
    pub g: &'a Tensor,
    pub pred: &'a Tensor,
    pub succ: &'a Tensor,
    pub anchors: &'a Tensor,
}

fn validate_multi_selector(
    a: &MultiSelectorInputs<'_>,
    slots: usize,
    steps: usize,
) -> Result<(Device, usize)> {
    if !(1..=MAX_MULTI_SLOTS).contains(&slots) || !(1..=DRAFTS).contains(&steps) {
        candle_core::bail!(
            "glm5 drafter multi selector takes slots 1..={MAX_MULTI_SLOTS} and steps 1..={DRAFTS}, got slots={slots} steps={steps}"
        );
    }
    let total_rows = slots * steps;
    let vocab = a.pred.dim(0)?;
    if vocab == 0 || vocab > u32::MAX as usize {
        candle_core::bail!("glm5 drafter multi selector invalid vocab {vocab}");
    }
    check(
        "multi selector vals",
        a.vals,
        &[DType::F32],
        &[total_rows, CANDIDATES],
    )?;
    check(
        "multi selector ids",
        a.ids,
        &[DType::U32],
        &[total_rows, CANDIDATES],
    )?;
    check(
        "multi selector g",
        a.g,
        &[DType::F32],
        &[total_rows, SELECTOR_RANK],
    )?;
    check(
        "multi selector pred",
        a.pred,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check(
        "multi selector succ",
        a.succ,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check("multi selector anchors", a.anchors, &[DType::U32], &[slots])?;
    let dev = a.vals.device().clone();
    for (what, t) in [
        ("ids", a.ids),
        ("g", a.g),
        ("pred", a.pred),
        ("succ", a.succ),
        ("anchors", a.anchors),
    ] {
        if !t.device().same_device(&dev) {
            candle_core::bail!(
                "glm5 drafter multi selector {what} is on a different device than vals"
            );
        }
    }
    Ok((dev, vocab))
}

pub fn selector_walk_multi_greedy_into(
    a: &MultiSelectorInputs<'_>,
    slots: usize,
    steps: usize,
    drafts_out: &Tensor,
) -> Result<()> {
    let (dev, vocab) = validate_multi_selector(a, slots, steps)?;
    check(
        "multi selector drafts_out",
        drafts_out,
        &[DType::U32],
        &[slots, steps],
    )?;
    if !drafts_out.device().same_device(&dev) {
        candle_core::bail!("glm5 drafter multi selector drafts_out device mismatch");
    }
    // Safety: lattice kernel writes every element before the walk reads it.
    let lattice =
        unsafe { Tensor::empty((slots * steps, CANDIDATES, CANDIDATES), DType::F32, &dev)? };
    let args = ffi::SelectorMultiArgs {
        vals: ptr(a.vals)?,
        ids: ptr(a.ids)?,
        g: ptr(a.g)?,
        pred: aligned_ptr("multi selector pred", a.pred, VEC_ALIGN)?,
        succ: aligned_ptr("multi selector succ", a.succ, VEC_ALIGN)?,
        anchors: ptr(a.anchors)?,
        specs: 0,
        uniforms: 0,
        lattice: ptr(&lattice)?,
        drafts: ptr(drafts_out)?,
        probs: 0,
        slots: int(slots)?,
        steps: int(steps)?,
        uniform_stride: int(steps)?,
        vocab: vocab as u32,
    };
    status("selector_walk_multi_greedy", unsafe {
        ffi::mistralrs_glm5_drafter_select_walk_multi_greedy(&args, stream(&dev)?)
    })
}

pub struct MultiSampledWalkOut<'a> {
    pub drafts: &'a Tensor,
    pub probs: &'a Tensor,
}

pub fn selector_walk_multi_sampled_into(
    a: &MultiSelectorInputs<'_>,
    specs: &Tensor,
    uniforms: &Tensor,
    slots: usize,
    steps: usize,
    out: MultiSampledWalkOut<'_>,
) -> Result<()> {
    let drafts_out = out.drafts;
    let probs_out = out.probs;
    let (dev, vocab) = validate_multi_selector(a, slots, steps)?;
    let uniform_stride = uniforms.dim(1)?;
    if uniform_stride < steps {
        candle_core::bail!(
            "glm5 drafter multi sampled selector uniforms width {uniform_stride} < steps {steps}"
        );
    }
    check(
        "multi selector specs",
        specs,
        &[DType::F32],
        &[slots, SAMPLE_SPEC_FIELDS],
    )?;
    check(
        "multi selector uniforms",
        uniforms,
        &[DType::F32],
        &[slots, uniform_stride],
    )?;
    check(
        "multi selector drafts_out",
        drafts_out,
        &[DType::U32],
        &[slots, steps],
    )?;
    check(
        "multi selector probs_out",
        probs_out,
        &[DType::F32],
        &[slots * steps, CANDIDATES],
    )?;
    for (what, t) in [
        ("specs", specs),
        ("uniforms", uniforms),
        ("drafts_out", drafts_out),
        ("probs_out", probs_out),
    ] {
        if !t.device().same_device(&dev) {
            candle_core::bail!("glm5 drafter multi sampled {what} device mismatch");
        }
    }
    // Safety: lattice kernel writes every element before the walk reads it.
    let lattice =
        unsafe { Tensor::empty((slots * steps, CANDIDATES, CANDIDATES), DType::F32, &dev)? };
    let args = ffi::SelectorMultiArgs {
        vals: ptr(a.vals)?,
        ids: ptr(a.ids)?,
        g: ptr(a.g)?,
        pred: aligned_ptr("multi selector pred", a.pred, VEC_ALIGN)?,
        succ: aligned_ptr("multi selector succ", a.succ, VEC_ALIGN)?,
        anchors: ptr(a.anchors)?,
        specs: ptr(specs)?,
        uniforms: ptr(uniforms)?,
        lattice: ptr(&lattice)?,
        drafts: ptr(drafts_out)?,
        probs: ptr(probs_out)?,
        slots: int(slots)?,
        steps: int(steps)?,
        uniform_stride: int(uniform_stride)?,
        vocab: vocab as u32,
    };
    status("selector_walk_multi_sampled", unsafe {
        ffi::mistralrs_glm5_drafter_select_walk_multi_sampled(&args, stream(&dev)?)
    })
}

pub fn selector_walk_multi_sampled(
    a: &MultiSelectorInputs<'_>,
    specs: &Tensor,
    uniforms: &Tensor,
    slots: usize,
    steps: usize,
) -> Result<(Tensor, Tensor)> {
    let dev = a.vals.device();
    // Safety: `selector_walk_multi_sampled_into` populates every element of `drafts` and `probs`.
    let drafts = unsafe { Tensor::empty((slots, steps), DType::U32, dev)? };
    let probs = unsafe { Tensor::empty((slots * steps, CANDIDATES), DType::F32, dev)? };
    selector_walk_multi_sampled_into(
        a,
        specs,
        uniforms,
        slots,
        steps,
        MultiSampledWalkOut {
            drafts: &drafts,
            probs: &probs,
        },
    )?;
    Ok((drafts, probs))
}

pub fn pack_sampled_drafter_out_into(
    drafts: &Tensor,
    ids: &Tensor,
    probs: &Tensor,
    packed_out: &Tensor,
) -> Result<()> {
    let drafts_elems = drafts.elem_count();
    let cand_elems = ids.elem_count();
    let total_elems = drafts_elems + 2 * cand_elems;
    if drafts_elems == 0 || cand_elems == 0 || probs.elem_count() != cand_elems {
        candle_core::bail!(
            "glm5 pack_sampled_drafter_out element mismatch: drafts={drafts_elems} ids={cand_elems} probs={}",
            probs.elem_count()
        );
    }
    check(
        "pack_sampled_drafter_out drafts",
        drafts,
        &[DType::U32],
        drafts.dims(),
    )?;
    check(
        "pack_sampled_drafter_out ids",
        ids,
        &[DType::U32],
        ids.dims(),
    )?;
    check(
        "pack_sampled_drafter_out probs",
        probs,
        &[DType::F32],
        probs.dims(),
    )?;
    check(
        "pack_sampled_drafter_out packed",
        packed_out,
        &[DType::U32],
        &[total_elems],
    )?;
    let dev = drafts.device();
    if !ids.device().same_device(dev)
        || !probs.device().same_device(dev)
        || !packed_out.device().same_device(dev)
    {
        candle_core::bail!("glm5 pack_sampled_drafter_out device mismatch");
    }
    let args = ffi::PackSampledOutArgs {
        drafts: ptr(drafts)?,
        ids: ptr(ids)?,
        probs: ptr(probs)?,
        packed: ptr(packed_out)?,
        drafts_elems: int(drafts_elems)?,
        cand_elems: int(cand_elems)?,
    };
    status("pack_sampled_drafter_out", unsafe {
        ffi::mistralrs_glm5_drafter_select_pack_sampled_out(&args, stream(dev)?)
    })
}

#[derive(Clone, Copy, Debug)]
pub struct SparseRejectSlotParams<'a> {
    pub row_offset: usize,
    pub drafts: &'a [u32],
    pub q_token_ids: Option<&'a [u32]>,
    pub q_probs: Option<&'a [f32]>,
    pub q_width: usize,
    pub inv_temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub accept_uniforms: &'a [f32],
    pub bonus_uniform: f32,
}

pub fn sparse_topk_reject_multi(
    top_vals: &Tensor,
    top_ids: &Tensor,
    slots: &[SparseRejectSlotParams<'_>],
) -> Result<Vec<(usize, u32)>> {
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    if slots.len() > MAX_MULTI_SLOTS {
        candle_core::bail!(
            "glm5 sparse_topk_reject_multi supports 1..={MAX_MULTI_SLOTS} slots, got {}",
            slots.len()
        );
    }
    let total_rows = top_vals.dim(0)?;
    if !(1..=MAX_SPARSE_TOPK_ROWS).contains(&total_rows) {
        candle_core::bail!(
            "glm5 sparse_topk_reject_multi takes 1..={MAX_SPARSE_TOPK_ROWS} rows, got {total_rows}"
        );
    }
    check(
        "sparse_topk_reject top_vals",
        top_vals,
        &[DType::F32],
        &[total_rows, SPARSE_TOPK],
    )?;
    check(
        "sparse_topk_reject top_ids",
        top_ids,
        &[DType::U32],
        &[total_rows, SPARSE_TOPK],
    )?;
    let dev = top_vals.device();
    if !top_ids.device().same_device(dev) {
        candle_core::bail!("glm5 sparse_topk_reject_multi top_ids device mismatch");
    }

    let n_slots = slots.len();
    let mut words = vec![0u32; n_slots * REJECT_SLOT_WORDS];
    for (idx, s) in slots.iter().enumerate() {
        let k_eff = s.drafts.len();
        if k_eff > DRAFTS
            || s.accept_uniforms.len() < k_eff
            || s.row_offset.saturating_add(k_eff) >= total_rows
        {
            candle_core::bail!(
                "glm5 sparse_topk_reject_multi invalid slot {idx}: row_offset={} drafts={} uniforms={} total_rows={total_rows}",
                s.row_offset,
                k_eff,
                s.accept_uniforms.len()
            );
        }
        let has_q = s.q_token_ids.is_some() && s.q_probs.is_some() && s.q_width > 0 && k_eff > 0;
        let q_w = if has_q { s.q_width } else { 0 };
        if q_w > CANDIDATES {
            candle_core::bail!("glm5 sparse_topk_reject_multi q_width {q_w} exceeds {CANDIDATES}");
        }
        let base = idx * REJECT_SLOT_WORDS;
        words[base] = int(s.row_offset)? as u32;
        words[base + 1] = int(k_eff)? as u32;
        words[base + 2] = int(q_w)? as u32;
        words[base + 3] = if s.top_k == 0 {
            SPARSE_TOPK as u32
        } else {
            s.top_k.min(SPARSE_TOPK as u32)
        };
        words[base + 4] = s.inv_temperature.to_bits();
        words[base + 5] = s.top_p.to_bits();
        words[base + 6] = s.min_p.to_bits();
        words[base + 7] = s.bonus_uniform.to_bits();
        let drafts_off = base + 8;
        words[drafts_off..(drafts_off + k_eff)].copy_from_slice(s.drafts);
        let acc_off = drafts_off + DRAFTS;
        for t in 0..k_eff {
            words[acc_off + t] = s.accept_uniforms[t].to_bits();
        }
        if has_q {
            let q_ids = s.q_token_ids.expect("checked q_token_ids");
            let q_probs = s.q_probs.expect("checked q_probs");
            let needed = k_eff * q_w;
            if q_ids.len() < needed || q_probs.len() < needed {
                candle_core::bail!(
                    "glm5 sparse_topk_reject_multi slot {idx} q slices shorter than {needed}"
                );
            }
            let q_ids_off = acc_off + DRAFTS;
            let q_probs_off = q_ids_off + DRAFTS * CANDIDATES;
            for t in 0..k_eff {
                for j in 0..q_w {
                    words[q_ids_off + t * CANDIDATES + j] = q_ids[t * q_w + j];
                    words[q_probs_off + t * CANDIDATES + j] = q_probs[t * q_w + j].to_bits();
                }
            }
        }
    }

    let slots_dev = Tensor::from_vec(words, n_slots * REJECT_SLOT_WORDS, dev)?;
    // Safety: the kernel writes all 3 output words for every slot.
    let out_dev = unsafe { Tensor::empty(n_slots * REJECT_OUT_WORDS, DType::U32, dev)? };
    let args = ffi::SparseRejectMultiArgs {
        top_vals: ptr(top_vals)?,
        top_ids: ptr(top_ids)?,
        slots: ptr(&slots_dev)?,
        out_words: ptr(&out_dev)?,
        n_slots: int(n_slots)?,
        total_rows: int(total_rows)?,
    };
    status("sparse_topk_reject_multi", unsafe {
        ffi::mistralrs_glm5_drafter_select_sparse_topk_reject_multi(&args, stream(dev)?)
    })?;
    let raw = out_dev.to_vec1::<u32>()?;
    let mut out = Vec::with_capacity(n_slots);
    for idx in 0..n_slots {
        let st = raw[idx * REJECT_OUT_WORDS];
        let accepted = raw[idx * REJECT_OUT_WORDS + 1] as usize;
        let bonus = raw[idx * REJECT_OUT_WORDS + 2];
        if st != REJECT_STATUS_OK || accepted > slots[idx].drafts.len() {
            candle_core::bail!(
                "glm5 sparse_topk_reject_multi failed on slot {idx} with status {st}"
            );
        }
        out.push((accepted, bonus));
    }
    Ok(out)
}

#[cfg(test)]
mod limb_cpu_tests {
    use super::KEY_LIMBS;

    const LIMB_BITS: usize = 16;
    const LIMB_MASK: u32 = 0xffff;
    const PUSH_AR_SENTINEL_BITS: u32 = 0x7f7f_7f7f;
    const F32_SIGN: u32 = 0x8000_0000;
    const F32_MAG: u32 = 0x7fff_ffff;
    const CANONICAL_QNAN_BITS: u32 = 0x7fc0_0000;

    fn pack_u64_limbs_cpu(key: u64) -> [f32; KEY_LIMBS] {
        std::array::from_fn(|i| ((key >> (LIMB_BITS * i)) & u64::from(LIMB_MASK)) as u16 as f32)
    }

    fn unpack_u64_limbs_cpu(limbs: [f32; KEY_LIMBS]) -> u64 {
        let mut key = 0u64;
        for (i, limb) in limbs.into_iter().enumerate() {
            let w = (limb.round_ties_even() as u32) & LIMB_MASK;
            key |= u64::from(w) << (LIMB_BITS * i);
        }
        key
    }

    fn topk_key_cpu(v: f32, id: u32) -> u64 {
        let ord = if v.is_nan() {
            0u32
        } else {
            let b = if v == 0.0 { 0u32 } else { v.to_bits() };
            if (b & F32_SIGN) != 0 {
                !b
            } else {
                b | F32_SIGN
            }
        };
        (u64::from(ord) << 32) | u64::from(u32::MAX - id)
    }

    fn topk_unkey_cpu(key: u64) -> (f32, u32) {
        let ord = (key >> 32) as u32;
        let id = u32::MAX - (key as u32);
        let v = if ord == 0 {
            f32::from_bits(CANONICAL_QNAN_BITS)
        } else if (ord & F32_SIGN) != 0 {
            f32::from_bits(ord & F32_MAG)
        } else {
            f32::from_bits(!ord)
        };
        (v, id)
    }

    #[test]
    fn u64_f32_limbs_roundtrip_exact_and_sum_cleanly() {
        let mut keys = vec![
            0u64,
            1,
            u64::MAX,
            0x0000_ffff_0000_ffff,
            0xffff_0000_ffff_0000,
            0x8000_7fff_0001_fffe,
            0xdead_beef_cafe_f00d,
        ];
        for bit in 0..64 {
            keys.push(1u64 << bit);
            keys.push(!(1u64 << bit));
        }
        let edge_floats = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            -65504.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc0_0001),
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x807f_ffff),
        ];
        let edge_ids = [0u32, 1, 15, 38_719, 38_720, 154_879, u32::MAX - 1];
        for &v in &edge_floats {
            for &id in &edge_ids {
                keys.push(topk_key_cpu(v, id));
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..4096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            keys.push(state);
        }

        for key in keys {
            let limbs = pack_u64_limbs_cpu(key);
            for limb in limbs {
                assert!((0.0..=65535.0).contains(&limb));
                assert_eq!(limb.fract(), 0.0);
                assert_ne!(limb.to_bits(), PUSH_AR_SENTINEL_BITS);
            }
            assert_eq!(unpack_u64_limbs_cpu(limbs), key);

            for world in [2usize, 4, 8] {
                for rank in 0..world {
                    let mut fwd = [0.0f32; KEY_LIMBS];
                    for r in 0..world {
                        let contrib = if r == rank { limbs } else { [0.0; KEY_LIMBS] };
                        for (acc, &c) in fwd.iter_mut().zip(&contrib) {
                            *acc += c;
                        }
                    }
                    let mut rev = [0.0f32; KEY_LIMBS];
                    for r in (0..world).rev() {
                        let contrib = if r == rank { limbs } else { [0.0; KEY_LIMBS] };
                        for (acc, &c) in rev.iter_mut().zip(&contrib) {
                            *acc += c;
                        }
                    }
                    for (&f, (&r, &l)) in fwd.iter().zip(rev.iter().zip(&limbs)) {
                        assert_eq!(f.to_bits(), l.to_bits());
                        assert_eq!(r.to_bits(), l.to_bits());
                    }
                    assert_eq!(unpack_u64_limbs_cpu(fwd), key);
                }
            }
        }
    }

    #[test]
    fn topk_key_orders_negatives_subnormals_nans_and_ties() {
        let ordered_desc = [
            f32::INFINITY,
            f32::MAX,
            1.0,
            f32::MIN_POSITIVE,
            f32::from_bits(0x007f_ffff),
            f32::from_bits(1),
            0.0,
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x807f_ffff),
            -f32::MIN_POSITIVE,
            -1.0,
            f32::MIN,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for pair in ordered_desc.windows(2) {
            let hi = topk_key_cpu(pair[0], 100);
            let lo = topk_key_cpu(pair[1], 0);
            assert!(hi > lo, "{:?} vs {:?}", pair[0], pair[1]);
        }

        // -0.0 and +0.0 share value rank and break ties by ascending global id, unpacking to +0.0.
        let k_pos = topk_key_cpu(0.0, 5);
        let k_neg = topk_key_cpu(-0.0, 6);
        assert!(k_pos > k_neg);
        assert!(topk_key_cpu(-0.0, 4) > k_pos);
        assert_eq!(topk_unkey_cpu(k_neg).0.to_bits(), 0.0f32.to_bits());

        for &v in &ordered_desc {
            for id in [0u32, 17, 154_879, u32::MAX - 1] {
                let key = unpack_u64_limbs_cpu(pack_u64_limbs_cpu(topk_key_cpu(v, id)));
                let (uv, uid) = topk_unkey_cpu(key);
                assert_eq!(uid, id);
                if v.is_nan() {
                    assert!(uv.is_nan());
                } else {
                    assert_eq!(uv.to_bits(), v.to_bits());
                }
            }
        }
    }
}

#[cfg(all(test, feature = "v100"))]
mod tests {
    use candle_core::{
        cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstreamCaptureMode},
        DType, Device, Result, Tensor,
    };
    use half::f16;

    use super::{
        pack_u64_keys_f32, ptr, selector_walk_device, shard_topk16_merge, shard_topk16_pack,
        unpack_u64_keys_u32, DeviceSelectorInputs, BLOCK_ROWS, DRAFTS, SELECTOR_RANK,
    };
    use crate::{
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        },
        v100::{
            glm5_drafter::{selector_walk, topk16_rows, SelectorInputs},
            glm5_embed::{combine_tokens, shard_argmax},
        },
    };

    const SEED: u64 = 0x5345_4c45_4354_3730;
    const VOCAB: usize = 154_880;
    const LOGIT_STD: f32 = 4.0;
    const SELECTOR_G_STD: f32 = 0.3;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn uniform(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        fn normal(&mut self) -> f32 {
            let s: f32 = (0..4).map(|_| self.uniform()).sum();
            (s - 2.0) * 3f32.sqrt()
        }
    }

    fn dev() -> Result<Device> {
        let d = Device::new_cuda(0)?;
        d.set_seed(SEED)?;
        Ok(d)
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        let flat = t.flatten_all()?;
        Ok(match t.dtype() {
            DType::U32 => flat.to_vec1::<u32>()?,
            DType::F32 => flat
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect(),
            DType::F16 => flat
                .to_vec1::<f16>()?
                .into_iter()
                .map(|x| u32::from(x.to_bits()))
                .collect(),
            other => candle_core::bail!("no bit view of {other:?}"),
        })
    }

    fn assert_same(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
        let (x, y) = (bits(a)?, bits(b)?);
        assert_eq!(x, y, "{what}");
        Ok(())
    }

    fn copy_into(dst: &Tensor, src: &Tensor) -> Result<()> {
        assert_eq!(dst.elem_count(), src.elem_count());
        assert_eq!(dst.dtype(), src.dtype());
        let bytes = src.elem_count() * src.dtype().size_in_bytes();
        let st = dst.device().as_cuda_device()?.cuda_stream().cu_stream();
        // Safety: both are live contiguous device buffers of `bytes` ordered on `st`.
        unsafe { memcpy_dtod_async(ptr(dst)?, ptr(src)?, bytes, st) }
            .map_err(candle_core::Error::wrap)
    }

    fn adversarial_logits(
        dev: &Device,
        rng: &mut Rng,
        rows: usize,
        vocab: usize,
        dt: DType,
    ) -> Result<Tensor> {
        let ties: Vec<usize> = (0..48).map(|_| rng.below(vocab)).collect();
        let finite: Vec<usize> = (0..6).map(|_| rng.below(vocab)).collect();
        let extremes: Vec<usize> = (0..24).map(|_| rng.below(vocab)).collect();
        let mut data = Vec::with_capacity(rows * vocab);
        for r in 0..rows {
            for c in 0..vocab {
                let val = match r % BLOCK_ROWS {
                    0 => 0.0,
                    1 if ties.contains(&c) => 7.25,
                    1 => rng.normal(),
                    2 if finite.contains(&c) => rng.normal(),
                    2 => f32::NAN,
                    3 => -(c as f32) * 1e-3,
                    4 if c % 3 == 0 => -0.0,
                    4 if c % 3 == 1 => 0.0,
                    4 => -1.5,
                    5 if dt == DType::F32 => f32::from_bits(1 + (c as u32 % 1024)),
                    5 => c as f32 * 1e-4,
                    6 if finite.contains(&c) => -5.0,
                    6 => f32::NEG_INFINITY,
                    _ => {
                        if c == extremes[0] {
                            f32::INFINITY
                        } else if extremes[1..12].contains(&c) {
                            65504.0
                        } else if extremes[12..].contains(&c) {
                            -65504.0
                        } else {
                            rng.normal() * LOGIT_STD
                        }
                    }
                };
                data.push(val);
            }
        }
        Tensor::from_vec(data, (rows, vocab), dev)?.to_dtype(dt)
    }

    fn check_sharded_topk(logits: &Tensor, world: usize, what: &str) -> Result<()> {
        let (rows, total_vocab) = logits.dims2()?;
        assert_eq!(total_vocab % world, 0);
        let local_vocab = total_vocab / world;
        let mut summed: Option<Tensor> = None;
        for rank in 0..world {
            let base = rank * local_vocab;
            let shard = logits.narrow(1, base, local_vocab)?.contiguous()?;
            let packed = shard_topk16_pack(&shard, base, rank, world)?;
            summed = Some(match summed {
                Some(acc) => (&acc + &packed)?,
                None => packed,
            });
        }
        let (got_vals, got_ids) = shard_topk16_merge(&summed.unwrap(), world, rows)?;
        let (want_vals, want_ids) = topk16_rows(logits)?;
        assert_same(&got_ids, &want_ids, &format!("{what} ids"))?;
        assert_same(&got_vals, &want_vals, &format!("{what} vals"))
    }

    #[test]
    fn shard_topk16_pack_sum_merge_matches_full_topk16_rows() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED);
        for world in [1, 2, 4, 8] {
            for rows in [1, 4, DRAFTS, BLOCK_ROWS] {
                let rand_f16 =
                    Tensor::randn(0f32, LOGIT_STD, (rows, VOCAB), &dev)?.to_dtype(DType::F16)?;
                check_sharded_topk(&rand_f16, world, &format!("rand f16 w={world} r={rows}"))?;
            }
            for dt in [DType::F16, DType::F32] {
                for local_vocab in [251usize, 1003, VOCAB / world] {
                    let full_vocab = local_vocab * world;
                    let adv = adversarial_logits(&dev, &mut rng, BLOCK_ROWS, full_vocab, dt)?;
                    check_sharded_topk(
                        &adv,
                        world,
                        &format!("adv {dt:?} w={world} lv={local_vocab}"),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn selector_walk_device_matches_selector_walk_steps_4_and_7() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 0x55aa);
        let pred = Tensor::randn(0f32, 1.0, (VOCAB, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        let succ = Tensor::randn(0f32, 1.0, (VOCAB, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;

        for round in 0..8 {
            let logits =
                Tensor::randn(0f32, LOGIT_STD, (DRAFTS, VOCAB), &dev)?.to_dtype(DType::F16)?;
            let (vals, ids) = topk16_rows(&logits)?;
            let g = Tensor::randn(0f32, SELECTOR_G_STD, (DRAFTS, SELECTOR_RANK), &dev)?;
            let anchor_1d = Tensor::new(&[rng.below(VOCAB) as u32], &dev)?;
            let anchor_0d = anchor_1d.squeeze(0)?;

            let want = selector_walk(&SelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &pred,
                succ: &succ,
                anchor: &anchor_1d,
            })?
            .to_vec1::<u32>()?;

            for steps in [1usize, 4, DRAFTS] {
                let got_full = selector_walk_device(
                    &DeviceSelectorInputs {
                        vals: &vals,
                        ids: &ids,
                        g: &g,
                        pred: &pred,
                        succ: &succ,
                        anchor: &anchor_0d,
                    },
                    steps,
                )?
                .to_vec1::<u32>()?;
                assert_eq!(
                    got_full,
                    want[..steps],
                    "round {round} full rows steps={steps}"
                );

                let vals_s = vals.narrow(0, 0, steps)?.contiguous()?;
                let ids_s = ids.narrow(0, 0, steps)?.contiguous()?;
                let g_s = g.narrow(0, 0, steps)?.contiguous()?;
                let got_narrow = selector_walk_device(
                    &DeviceSelectorInputs {
                        vals: &vals_s,
                        ids: &ids_s,
                        g: &g_s,
                        pred: &pred,
                        succ: &succ,
                        anchor: &anchor_1d,
                    },
                    steps,
                )?
                .to_vec1::<u32>()?;
                assert_eq!(
                    got_narrow,
                    want[..steps],
                    "round {round} narrow steps={steps}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn greedy_key_limbs_pack_unpack_matches_allgather_combine() -> Result<()> {
        let dev = dev()?;
        for world in [2usize, 4, 8] {
            for rows in [1usize, 4, BLOCK_ROWS] {
                let local_vocab = 1003;
                let full = Tensor::randn(0f32, LOGIT_STD, (rows, world * local_vocab), &dev)?
                    .to_dtype(DType::F16)?;
                let mut gathered_parts = Vec::with_capacity(world);
                let mut summed: Option<Tensor> = None;
                for rank in 0..world {
                    let base = rank * local_vocab;
                    let shard = full.narrow(1, base, local_vocab)?.contiguous()?;
                    let keys = shard_argmax(&shard, base)?;
                    let packed = pack_u64_keys_f32(&keys, rank, world)?;
                    summed = Some(match summed {
                        Some(acc) => (&acc + &packed)?,
                        None => packed,
                    });
                    gathered_parts.push(keys);
                }
                let unpacked = unpack_u64_keys_u32(&summed.unwrap(), world, rows)?;
                let want_gathered = Tensor::cat(&gathered_parts, 0)?;
                assert_same(
                    &unpacked,
                    &want_gathered,
                    &format!("keys w={world} r={rows}"),
                )?;

                let got_ids = combine_tokens(&unpacked, world, None)?;
                let full_keys = shard_argmax(&full, 0)?;
                let want_ids = combine_tokens(&full_keys, 1, None)?;
                assert_same(&got_ids, &want_ids, &format!("tokens w={world} r={rows}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn drafter_select_graph_replay_matches_eager() -> Result<()> {
        let dev = dev()?;
        let world = 4usize;
        let steps = 4usize;
        let local_vocab = VOCAB / world;
        let shards: Vec<Tensor> = (0..world)
            .map(|_| {
                Tensor::randn(0f32, LOGIT_STD, (steps, local_vocab), &dev)?.to_dtype(DType::F16)
            })
            .collect::<Result<_>>()?;
        let g = Tensor::randn(0f32, SELECTOR_G_STD, (steps, SELECTOR_RANK), &dev)?;
        let pred = Tensor::randn(0f32, 1.0, (VOCAB, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        let succ = Tensor::randn(0f32, 1.0, (VOCAB, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        let anchor = Tensor::new(&[19u32], &dev)?;

        let run = || -> Result<(Tensor, Tensor, Tensor, Tensor)> {
            let mut sum_topk: Option<Tensor> = None;
            let mut sum_greedy: Option<Tensor> = None;
            for (rank, shard) in shards.iter().enumerate() {
                let base = rank * local_vocab;
                let pk = shard_topk16_pack(shard, base, rank, world)?;
                sum_topk = Some(match sum_topk {
                    Some(acc) => (&acc + &pk)?,
                    None => pk,
                });
                let gk = shard_argmax(shard, base)?;
                let gpk = pack_u64_keys_f32(&gk, rank, world)?;
                sum_greedy = Some(match sum_greedy {
                    Some(acc) => (&acc + &gpk)?,
                    None => gpk,
                });
            }
            let (vals, ids) = shard_topk16_merge(&sum_topk.unwrap(), world, steps)?;
            let drafts = selector_walk_device(
                &DeviceSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &pred,
                    succ: &succ,
                    anchor: &anchor,
                },
                steps,
            )?;
            let greedy_keys = unpack_u64_keys_u32(&sum_greedy.unwrap(), world, steps)?;
            let greedy_ids = combine_tokens(&greedy_keys, world, None)?;
            Ok((vals, ids, drafts, greedy_ids))
        };

        run()?;
        let cuda = dev.as_cuda_device()?;
        dev.synchronize()?;
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let captured = run();
        let handle = if captured.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (g_vals, g_ids, g_drafts, g_greedy) = captured?;
        let handle = handle?.expect("capture produced a graph");
        drop(scope);
        handle.upload()?;

        for round in 0..3 {
            for shard in &shards {
                copy_into(
                    shard,
                    &Tensor::randn(0f32, LOGIT_STD, (steps, local_vocab), &dev)?
                        .to_dtype(DType::F16)?,
                )?;
            }
            copy_into(
                &g,
                &Tensor::randn(0f32, SELECTOR_G_STD, (steps, SELECTOR_RANK), &dev)?,
            )?;
            copy_into(&anchor, &Tensor::new(&[100u32 + round], &dev)?)?;
            handle.launch()?;
            let (e_vals, e_ids, e_drafts, e_greedy) = run()?;
            assert_same(&g_vals, &e_vals, &format!("round {round} vals"))?;
            assert_same(&g_ids, &e_ids, &format!("round {round} ids"))?;
            assert_same(&g_drafts, &e_drafts, &format!("round {round} drafts"))?;
            assert_same(&g_greedy, &e_greedy, &format!("round {round} greedy"))?;
        }
        Ok(())
    }

    #[test]
    fn shard_topk128_pack_sum_merge_and_pack_sampled_out_match_host() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 0x128);
        for world in [1usize, 4] {
            for rows in [1usize, 4, 16] {
                let full =
                    Tensor::randn(0f32, LOGIT_STD, (rows, VOCAB), &dev)?.to_dtype(DType::F16)?;
                let local_vocab = VOCAB / world;
                let mut summed: Option<Tensor> = None;
                for rank in 0..world {
                    let base = rank * local_vocab;
                    let shard = full.narrow(1, base, local_vocab)?.contiguous()?;
                    let packed = super::shard_topk128_pack(&shard, base, rank, world)?;
                    summed = Some(match summed {
                        Some(acc) => (&acc + &packed)?,
                        None => packed,
                    });
                }
                let (got_vals, got_ids) =
                    super::shard_topk128_merge(&summed.unwrap(), world, rows)?;
                let full_host = full.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let got_v = got_vals.to_vec2::<f32>()?;
                let got_i = got_ids.to_vec2::<u32>()?;
                for r in 0..rows {
                    let mut pairs: Vec<(f32, u32)> = full_host[r]
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (v, i as u32))
                        .collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    for k in 0..super::SPARSE_TOPK {
                        assert_eq!(got_v[r][k].to_bits(), pairs[k].0.to_bits());
                        assert_eq!(got_i[r][k], pairs[k].1);
                    }
                }
            }
            let adv = adversarial_logits(&dev, &mut rng, BLOCK_ROWS, 1003 * world, DType::F16)?;
            let local_vocab = 1003;
            let mut summed: Option<Tensor> = None;
            for rank in 0..world {
                let base = rank * local_vocab;
                let shard = adv.narrow(1, base, local_vocab)?.contiguous()?;
                let packed = super::shard_topk128_pack(&shard, base, rank, world)?;
                summed = Some(match summed {
                    Some(acc) => (&acc + &packed)?,
                    None => packed,
                });
            }
            let (got_vals, got_ids) =
                super::shard_topk128_merge(&summed.unwrap(), world, BLOCK_ROWS)?;
            let adv_host = adv.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let got_v = got_vals.to_vec2::<f32>()?;
            let got_i = got_ids.to_vec2::<u32>()?;
            let topk_key = |v: f32, id: u32| -> u64 {
                let ord = if v.is_nan() {
                    0u32
                } else {
                    let b = if v == 0.0 { 0u32 } else { v.to_bits() };
                    if (b & 0x8000_0000) != 0 {
                        !b
                    } else {
                        b | 0x8000_0000
                    }
                };
                (u64::from(ord) << 32) | u64::from(u32::MAX - id)
            };
            let topk_unkey = |key: u64| -> (u32, u32) {
                let ord = (key >> 32) as u32;
                let id = u32::MAX - (key as u32);
                let val_bits = if ord == 0 {
                    0x7fc0_0000u32
                } else if (ord & 0x8000_0000) != 0 {
                    ord & 0x7fff_ffff
                } else {
                    !ord
                };
                (val_bits, id)
            };
            for r in 0..BLOCK_ROWS {
                let mut keys: Vec<u64> = adv_host[r]
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| topk_key(v, i as u32))
                    .collect();
                keys.sort_unstable_by(|a, b| b.cmp(a));
                for k in 0..super::SPARSE_TOPK {
                    let (want_bits, want_id) = topk_unkey(keys[k]);
                    assert_eq!(got_i[r][k], want_id, "w={world} r={r} k={k} id");
                    assert_eq!(
                        got_v[r][k].to_bits(),
                        want_bits,
                        "w={world} r={r} k={k} val_bits"
                    );
                }
            }
        }

        let drafts = Tensor::from_slice(&[1u32, 2, 3, 4], (2, 2), &dev)?;
        let ids = Tensor::from_slice(&(10u32..74).collect::<Vec<_>>(), (4, 16), &dev)?;
        let probs_vec: Vec<f32> = (0..64).map(|i| (i as f32) * 0.01).collect();
        let probs = Tensor::from_slice(&probs_vec, (4, 16), &dev)?;
        let packed = unsafe { Tensor::empty(4 + 2 * 64, DType::U32, &dev)? };
        super::pack_sampled_drafter_out_into(&drafts, &ids, &probs, &packed)?;
        let host = packed.to_vec1::<u32>()?;
        assert_eq!(&host[..4], &[1, 2, 3, 4]);
        assert_eq!(&host[4..68], &(10u32..74).collect::<Vec<_>>()[..]);
        for (i, &w) in host[68..].iter().enumerate() {
            assert_eq!(w, probs_vec[i].to_bits());
        }
        Ok(())
    }
}
