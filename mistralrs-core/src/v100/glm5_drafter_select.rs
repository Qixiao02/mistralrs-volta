//! SM70 sharded top-16 candidate pack/merge, greedy key limb pack/unpack, and device-resident bilinear selector walk.

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};

use crate::{
    models::glm5_next::drafter::{BLOCK_ROWS, CANDIDATES, DRAFTS},
    v100::glm5_drafter::{DrafterW4Weight, SELECTOR_RANK, W4_GROUP},
};
use mistralrs_quant::{distributed::SumAllReduce, V100GatherPeers};

pub const KEY_LIMBS: usize = 4;
pub const MAX_WORLD: usize = 8;
pub const MAX_TOPK_ROWS: usize = 8 * BLOCK_ROWS;
pub const SPARSE_TOPK: usize = 128;
pub const MAX_SPARSE_TOPK_ROWS: usize = 64;
pub const MAX_MULTI_SLOTS: usize = 8;
pub const SAMPLE_SPEC_FIELDS: usize = 4;
pub const VERIFY_PREP_OUT_WORDS: usize = 3 + BLOCK_ROWS + DRAFTS;
pub const VERIFY_PREP_STATUS_OK: u32 = 0;
pub const VERIFY_PREP_STATUS_BOUNDS: u32 = 5;
pub const VERIFY_PREP_TARGETS_OFF: usize = 3;
pub const VERIFY_PREP_DRAFTS_OFF: usize = 3 + BLOCK_ROWS;

const KEY_WORDS: usize = 2;
const TOPK_CHUNK: usize = 4096;
const TOPK_WARPS: usize = 8;
const HEAD_CTA_N: usize = 16;
const HEAD_TARGET_CHUNKS: usize = 160;
const P2P_TOPK_WIDE_TOTAL: usize = MAX_TOPK_ROWS * 2 * CANDIDATES;
const VEC_ALIGN: u64 = 16;
const FLOATS: &[DType] = &[DType::F16, DType::F32];
const REJECT_SLOT_WORDS: usize = 8 + 2 * DRAFTS + 2 * DRAFTS * CANDIDATES;
const REJECT_OUT_WORDS: usize = 3;
const REJECT_STATUS_OK: u32 = 0;
const VERIFY_PACKED_COLS: usize = 128;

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
        pub next_input_ids: u64,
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

    #[repr(C)]
    pub(super) struct W4HeadTopkArgs {
        pub x: u64,
        pub w: u64,
        pub scales: u64,
        pub keys: u64,
        pub vals: u64,
        pub ids: u64,
        pub packed: u64,
        pub rows: i32,
        pub local_vocab: i32,
        pub k: i32,
        pub chunk_v: i32,
        pub num_chunks: i32,
        pub x_dt: i32,
        pub vocab_base: u32,
        pub rank: i32,
        pub world: i32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct SpecVerifyPrepArgs {
        pub packed_logits: u64,
        pub prev_drafts: u64,
        pub drafter_scalars: u64,
        pub drafter_anchor: u64,
        pub verify_out: u64,
        pub staged_len: i32,
        pub base_len: i32,
        pub prev_valid_len: i32,
        pub vocab_bound: u32,
    }

    #[repr(C)]
    pub(super) struct SpecPrepVerifiedArgs {
        pub outcomes: u64,
        pub prev_drafts: u64,
        pub drafter_scalars: u64,
        pub drafter_anchor: u64,
        pub verify_out: u64,
        pub staged_len: i32,
        pub base_len: i32,
        pub prev_valid_len: i32,
        pub vocab_bound: u32,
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
        pub(super) fn mistralrs_glm5_drafter_select_w4_head_topk16_local(
            a: *const W4HeadTopkArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_w4_head_topk16_pack(
            a: *const W4HeadTopkArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_w4_head_topk16_p2p(
            a: *const W4HeadTopkArgs,
            peers: *const mistralrs_quant::V100GatherPeers,
            stream: i64,
        ) -> i32;
        #[cfg(test)]
        pub(super) fn mistralrs_glm5_drafter_select_topk16_p2p_merge_only(
            a: *const W4HeadTopkArgs,
            peers: *const mistralrs_quant::V100GatherPeers,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_spec_verify_prep(
            a: *const SpecVerifyPrepArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_select_spec_prep_verified(
            a: *const SpecPrepVerifiedArgs,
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
        DType::U8 => dev_ptr!(u8),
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

pub fn selector_walk_multi_greedy_into_with_next(
    a: &MultiSelectorInputs<'_>,
    slots: usize,
    steps: usize,
    drafts_out: &Tensor,
    next_input_ids: Option<&Tensor>,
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
    let next_ptr = match next_input_ids {
        Some(next) => {
            check(
                "multi selector next_input_ids",
                next,
                &[DType::U32],
                &[slots, steps + 1],
            )?;
            if !next.device().same_device(&dev) {
                candle_core::bail!("glm5 drafter multi selector next_input_ids device mismatch");
            }
            ptr(next)?
        }
        None => 0,
    };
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
        next_input_ids: next_ptr,
        slots: int(slots)?,
        steps: int(steps)?,
        uniform_stride: int(steps)?,
        vocab: vocab as u32,
    };
    status("selector_walk_multi_greedy", unsafe {
        ffi::mistralrs_glm5_drafter_select_walk_multi_greedy(&args, stream(&dev)?)
    })
}

pub fn selector_walk_multi_greedy_into(
    a: &MultiSelectorInputs<'_>,
    slots: usize,
    steps: usize,
    drafts_out: &Tensor,
) -> Result<()> {
    selector_walk_multi_greedy_into_with_next(a, slots, steps, drafts_out, None)
}

pub struct MultiSampledWalkOut<'a> {
    pub drafts: &'a Tensor,
    pub probs: &'a Tensor,
}

pub fn selector_walk_multi_sampled_into_with_next(
    a: &MultiSelectorInputs<'_>,
    specs: &Tensor,
    uniforms: &Tensor,
    slots: usize,
    steps: usize,
    out: MultiSampledWalkOut<'_>,
    next_input_ids: Option<&Tensor>,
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
    let next_ptr = match next_input_ids {
        Some(next) => {
            check(
                "multi selector next_input_ids",
                next,
                &[DType::U32],
                &[slots, steps + 1],
            )?;
            if !next.device().same_device(&dev) {
                candle_core::bail!("glm5 drafter multi sampled next_input_ids device mismatch");
            }
            ptr(next)?
        }
        None => 0,
    };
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
        next_input_ids: next_ptr,
        slots: int(slots)?,
        steps: int(steps)?,
        uniform_stride: int(uniform_stride)?,
        vocab: vocab as u32,
    };
    status("selector_walk_multi_sampled", unsafe {
        ffi::mistralrs_glm5_drafter_select_walk_multi_sampled(&args, stream(&dev)?)
    })
}

pub fn selector_walk_multi_sampled_into(
    a: &MultiSelectorInputs<'_>,
    specs: &Tensor,
    uniforms: &Tensor,
    slots: usize,
    steps: usize,
    out: MultiSampledWalkOut<'_>,
) -> Result<()> {
    selector_walk_multi_sampled_into_with_next(a, specs, uniforms, slots, steps, out, None)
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

pub struct W4HeadShard<'a> {
    pub all_reduce: &'a SumAllReduce,
    pub peers: Option<&'a V100GatherPeers>,
    pub rank: usize,
    pub world_size: usize,
}

/// Fused W4G64 draft `lm_head` GEMM + per-CTA warp Top-16 + optional P2P gather across vocab shards.
pub fn w4_head_topk16(
    x: &Tensor,
    w: &DrafterW4Weight,
    shard: Option<W4HeadShard<'_>>,
) -> Result<(Tensor, Tensor)> {
    let (rows, xk) = x.dims2()?;
    check("w4_head_topk16 x", x, FLOATS, &[rows, xk])?;
    if !(1..=MAX_TOPK_ROWS).contains(&rows)
        || xk != w.k
        || w.k == 0
        || !w.k.is_multiple_of(W4_GROUP)
        || w.n < CANDIDATES
        || !w.n.is_multiple_of(HEAD_CTA_N)
    {
        candle_core::bail!(
            "glm5 drafter w4_head_topk16 invalid dims rows={rows} xk={xk} n={} k={}",
            w.n,
            w.k
        );
    }
    check("w4_head_topk16 q", &w.q, &[DType::U8], &[w.n, w.k / 2])?;
    check(
        "w4_head_topk16 scales",
        &w.scales,
        &[DType::F16],
        &[w.n, w.k / W4_GROUP],
    )?;
    let dev = x.device();
    if !w.q.device().same_device(dev) || !w.scales.device().same_device(dev) {
        candle_core::bail!("glm5 drafter w4_head_topk16 weight device mismatch");
    }
    let chunk_v =
        w.n.div_ceil(HEAD_TARGET_CHUNKS)
            .next_multiple_of(HEAD_CTA_N)
            .max(HEAD_CTA_N);
    let num_chunks = w.n.div_ceil(chunk_v);
    let (rank, world, vocab_base) = match &shard {
        Some(s) => {
            if !(1..=MAX_WORLD).contains(&s.world_size) || s.rank >= s.world_size {
                candle_core::bail!(
                    "glm5 drafter w4_head_topk16 invalid shard rank={} world={}",
                    s.rank,
                    s.world_size
                );
            }
            let base = s.rank.checked_mul(w.n).ok_or_else(|| {
                candle_core::Error::Msg("w4_head_topk16 vocab_base overflow".into())
            })?;
            if base
                .checked_add(w.n)
                .is_none_or(|end| end > u32::MAX as usize)
            {
                candle_core::bail!("glm5 drafter w4_head_topk16 global vocab range exceeds u32");
            }
            (s.rank, s.world_size, base as u32)
        }
        None => (0, 1, 0),
    };
    // Safety: stage 1 writes every key before stage 2 reads it.
    let keys = unsafe { Tensor::empty((rows, num_chunks * CANDIDATES), DType::I64, dev)? };
    let use_p2p = shard.as_ref().and_then(|s| s.peers).filter(|p| {
        world > 1
            && p.world as usize == world
            && p.rank as usize == rank
            && p.wide_elems as usize >= P2P_TOPK_WIDE_TOTAL
            && p.max_ctas as usize >= MAX_TOPK_ROWS
    });
    if world == 1 || use_p2p.is_some() {
        // Safety: stage 2 writes every element of vals and ids.
        let vals = unsafe { Tensor::empty((rows, CANDIDATES), DType::F32, dev)? };
        let ids = unsafe { Tensor::empty((rows, CANDIDATES), DType::U32, dev)? };
        let args = ffi::W4HeadTopkArgs {
            x: aligned_ptr("w4_head_topk16 x", x, VEC_ALIGN)?,
            w: aligned_ptr("w4_head_topk16 q", &w.q, VEC_ALIGN)?,
            scales: ptr(&w.scales)?,
            keys: ptr(&keys)?,
            vals: ptr(&vals)?,
            ids: ptr(&ids)?,
            packed: 0,
            rows: int(rows)?,
            local_vocab: int(w.n)?,
            k: int(w.k)?,
            chunk_v: int(chunk_v)?,
            num_chunks: int(num_chunks)?,
            x_dt: dt_code(x),
            vocab_base,
            rank: int(rank)?,
            world: int(world)?,
            pad: 0,
        };
        if let Some(peers) = use_p2p {
            status("w4_head_topk16_p2p", unsafe {
                ffi::mistralrs_glm5_drafter_select_w4_head_topk16_p2p(
                    &args,
                    peers as *const V100GatherPeers,
                    stream(dev)?,
                )
            })?;
        } else {
            status("w4_head_topk16_local", unsafe {
                ffi::mistralrs_glm5_drafter_select_w4_head_topk16_local(&args, stream(dev)?)
            })?;
        }
        return Ok((vals, ids));
    }
    let shard = shard.expect("world > 1 requires shard");
    // Safety: merge_pack writes every slice of packed before all_reduce reads it.
    let packed = unsafe { Tensor::empty((world, rows, CANDIDATES, KEY_LIMBS), DType::F32, dev)? };
    let args = ffi::W4HeadTopkArgs {
        x: aligned_ptr("w4_head_topk16 x", x, VEC_ALIGN)?,
        w: aligned_ptr("w4_head_topk16 q", &w.q, VEC_ALIGN)?,
        scales: ptr(&w.scales)?,
        keys: ptr(&keys)?,
        vals: 0,
        ids: 0,
        packed: ptr(&packed)?,
        rows: int(rows)?,
        local_vocab: int(w.n)?,
        k: int(w.k)?,
        chunk_v: int(chunk_v)?,
        num_chunks: int(num_chunks)?,
        x_dt: dt_code(x),
        vocab_base,
        rank: int(rank)?,
        world: int(world)?,
        pad: 0,
    };
    status("w4_head_topk16_pack", unsafe {
        ffi::mistralrs_glm5_drafter_select_w4_head_topk16_pack(&args, stream(dev)?)
    })?;
    let summed = shard.all_reduce.sum_all_reduce(&packed)?;
    shard_topk16_merge(&summed, world, rows)
}

pub struct SpecVerifyPrepInputs<'a> {
    pub packed_logits: &'a Tensor,
    pub prev_drafts: &'a Tensor,
    pub drafter_scalars: &'a Tensor,
    pub drafter_anchor: &'a Tensor,
    pub verify_out: &'a Tensor,
    pub staged_len: usize,
    pub base_len: usize,
    pub prev_valid_len: usize,
    pub vocab_bound: usize,
}

/// GPU-side greedy verify + drafter scalar/anchor prep for b=1 (0 CPU sync before drafter_graph).
pub fn spec_verify_and_prep(inp: &SpecVerifyPrepInputs<'_>) -> Result<()> {
    if !(1..=DRAFTS).contains(&inp.staged_len)
        || inp.vocab_bound == 0
        || inp.vocab_bound > u32::MAX as usize
    {
        candle_core::bail!(
            "glm5 spec_verify_and_prep invalid staged_len={} vocab_bound={}",
            inp.staged_len,
            inp.vocab_bound
        );
    }
    check(
        "spec_verify_and_prep packed_logits",
        inp.packed_logits,
        &[DType::F32],
        &[inp.staged_len + 1, VERIFY_PACKED_COLS],
    )?;
    check(
        "spec_verify_and_prep prev_drafts",
        inp.prev_drafts,
        &[DType::U32],
        &[inp.staged_len],
    )?;
    check(
        "spec_verify_and_prep drafter_scalars",
        inp.drafter_scalars,
        &[DType::I32],
        &[3],
    )?;
    check(
        "spec_verify_and_prep drafter_anchor",
        inp.drafter_anchor,
        &[DType::U32],
        &[1],
    )?;
    check(
        "spec_verify_and_prep verify_out",
        inp.verify_out,
        &[DType::U32],
        &[VERIFY_PREP_OUT_WORDS],
    )?;
    let dev = inp.verify_out.device();
    if !inp.packed_logits.device().same_device(dev)
        || !inp.prev_drafts.device().same_device(dev)
        || !inp.drafter_scalars.device().same_device(dev)
        || !inp.drafter_anchor.device().same_device(dev)
    {
        candle_core::bail!("glm5 spec_verify_and_prep device mismatch");
    }
    let args = ffi::SpecVerifyPrepArgs {
        packed_logits: ptr(inp.packed_logits)?,
        prev_drafts: ptr(inp.prev_drafts)?,
        drafter_scalars: ptr(inp.drafter_scalars)?,
        drafter_anchor: ptr(inp.drafter_anchor)?,
        verify_out: ptr(inp.verify_out)?,
        staged_len: int(inp.staged_len)?,
        base_len: int(inp.base_len)?,
        prev_valid_len: int(inp.prev_valid_len)?,
        vocab_bound: inp.vocab_bound as u32,
    };
    status("spec_verify_and_prep", unsafe {
        ffi::mistralrs_glm5_drafter_select_spec_verify_prep(&args, stream(dev)?)
    })
}

pub struct SpecPrepVerifiedInputs<'a> {
    pub outcomes: &'a Tensor,
    pub prev_drafts: &'a Tensor,
    pub drafter_scalars: &'a Tensor,
    pub drafter_anchor: &'a Tensor,
    pub verify_out: &'a Tensor,
    pub staged_len: usize,
    pub base_len: usize,
    pub prev_valid_len: usize,
    pub vocab_bound: usize,
}

/// Prepares drafter scalars/anchor and compact host readback from `sparse_rejection_topk_f32` outcomes.
pub fn spec_prep_from_verified(inp: &SpecPrepVerifiedInputs<'_>) -> Result<()> {
    if !(1..=DRAFTS).contains(&inp.staged_len)
        || inp.vocab_bound == 0
        || inp.vocab_bound > u32::MAX as usize
    {
        candle_core::bail!(
            "glm5 spec_prep_from_verified invalid staged_len={} vocab_bound={}",
            inp.staged_len,
            inp.vocab_bound
        );
    }
    check(
        "spec_prep_from_verified outcomes",
        inp.outcomes,
        &[DType::U32],
        &[REJECT_OUT_WORDS],
    )?;
    check(
        "spec_prep_from_verified prev_drafts",
        inp.prev_drafts,
        &[DType::U32],
        &[inp.staged_len],
    )?;
    check(
        "spec_prep_from_verified drafter_scalars",
        inp.drafter_scalars,
        &[DType::I32],
        &[3],
    )?;
    check(
        "spec_prep_from_verified drafter_anchor",
        inp.drafter_anchor,
        &[DType::U32],
        &[1],
    )?;
    check(
        "spec_prep_from_verified verify_out",
        inp.verify_out,
        &[DType::U32],
        &[VERIFY_PREP_OUT_WORDS],
    )?;
    let dev = inp.verify_out.device();
    if !inp.outcomes.device().same_device(dev)
        || !inp.prev_drafts.device().same_device(dev)
        || !inp.drafter_scalars.device().same_device(dev)
        || !inp.drafter_anchor.device().same_device(dev)
    {
        candle_core::bail!("glm5 spec_prep_from_verified device mismatch");
    }
    let args = ffi::SpecPrepVerifiedArgs {
        outcomes: ptr(inp.outcomes)?,
        prev_drafts: ptr(inp.prev_drafts)?,
        drafter_scalars: ptr(inp.drafter_scalars)?,
        drafter_anchor: ptr(inp.drafter_anchor)?,
        verify_out: ptr(inp.verify_out)?,
        staged_len: int(inp.staged_len)?,
        base_len: int(inp.base_len)?,
        prev_valid_len: int(inp.prev_valid_len)?,
        vocab_bound: inp.vocab_bound as u32,
    };
    status("spec_prep_from_verified", unsafe {
        ffi::mistralrs_glm5_drafter_select_spec_prep_verified(&args, stream(dev)?)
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
        ffi, pack_u64_keys_f32, ptr, selector_walk_device,
        selector_walk_multi_greedy_into_with_next, selector_walk_multi_sampled_into,
        selector_walk_multi_sampled_into_with_next, shard_topk16_merge, shard_topk16_pack,
        spec_prep_from_verified, spec_verify_and_prep, status, stream, unpack_u64_keys_u32,
        w4_head_topk16, DeviceSelectorInputs, MultiSampledWalkOut, MultiSelectorInputs,
        SpecPrepVerifiedInputs, SpecVerifyPrepInputs, BLOCK_ROWS, CANDIDATES, DRAFTS,
        MAX_TOPK_ROWS, P2P_TOPK_WIDE_TOTAL, REJECT_OUT_WORDS, SAMPLE_SPEC_FIELDS, SELECTOR_RANK,
        VERIFY_PACKED_COLS, VERIFY_PREP_DRAFTS_OFF, VERIFY_PREP_OUT_WORDS,
        VERIFY_PREP_STATUS_BOUNDS, VERIFY_PREP_STATUS_OK, VERIFY_PREP_TARGETS_OFF,
    };
    use crate::{
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        },
        v100::{
            glm5_drafter::{
                linear_m8_w4, linear_m8_w8, selector_walk, topk16_rows, DrafterW4Weight,
                DrafterW8Weight, SelectorInputs, HIDDEN_2048,
            },
            glm5_embed::{combine_tokens, shard_argmax},
        },
    };
    use mistralrs_quant::V100GatherPeers;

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

    fn test_topk_key(v: f32, id: u32) -> u64 {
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
    }

    #[test]
    fn w4_head_topk16_local_matches_w4_linear_and_w8_recall() -> Result<()> {
        let dev = dev()?;
        let k = HIDDEN_2048;
        let small_v = 2048usize;
        let w = Tensor::randn(0f32, 0.25, (small_v, k), &dev)?.to_dtype(DType::F16)?;
        let w4 = DrafterW4Weight::quantize(&w)?;
        for rows in [1usize, DRAFTS, BLOCK_ROWS, 14, 28, 56] {
            let x = Tensor::randn(0f32, 1.0, (rows, k), &dev)?.to_dtype(DType::F16)?;
            let (got_v, got_i) = w4_head_topk16(&x, &w4, None)?;
            let ref_logits = linear_m8_w4(&x, &w4, 1.0, None, DType::F32)?;
            let (want_v, want_i) = topk16_rows(&ref_logits)?;
            let gv = got_v.to_vec2::<f32>()?;
            let gi = got_i.to_vec2::<u32>()?;
            let wv = want_v.to_vec2::<f32>()?;
            let wi = want_i.to_vec2::<u32>()?;
            for r in 0..rows {
                for c in 0..CANDIDATES {
                    let diff = (gv[r][c] - wv[r][c]).abs();
                    assert!(
                        diff <= 2e-3 * wv[r][c].abs().max(1.0),
                        "w4_head_topk16 rows={rows} r={r} c={c} val {} vs {}",
                        gv[r][c],
                        wv[r][c]
                    );
                    if gi[r][c] != wi[r][c] {
                        assert!(
                            diff <= 1e-3,
                            "w4_head_topk16 rows={rows} r={r} c={c} id {} vs {} val {} vs {}",
                            gi[r][c],
                            wi[r][c],
                            gv[r][c],
                            wv[r][c]
                        );
                    }
                }
            }
        }

        // Top-16 recall >= 99% vs W8 head on TP4 shard shape (62080 x 2048, 7 rows).
        let local_vocab = 62_080usize;
        let rows = DRAFTS;
        let mut rng = Rng(SEED ^ 0xbeef);
        let mut x_host = vec![0.0f32; rows * k];
        for r in 0..rows {
            let mut norm2 = 0.0f32;
            for j in 0..k {
                let v = rng.normal();
                x_host[r * k + j] = v;
                norm2 += v * v;
            }
            let inv = 1.0 / norm2.sqrt();
            for j in 0..k {
                x_host[r * k + j] *= inv;
            }
        }
        let mut w_host: Vec<f16> = (0..local_vocab * k)
            .map(|_| f16::from_f32(rng.normal() * 0.05))
            .collect();
        // Plant 24 distinct Zipfian candidate rows per draft row (top-16 above 62k background noise).
        for r in 0..rows {
            for c in 0..24usize {
                let tok = r * 1024 + c * 37 + 11;
                let gain = if c < CANDIDATES {
                    1.60 - 0.04 * c as f32
                } else {
                    0.88 - 0.03 * (c - CANDIDATES) as f32
                };
                for j in 0..k {
                    let base = w_host[tok * k + j].to_f32();
                    w_host[tok * k + j] = f16::from_f32(base + gain * x_host[r * k + j]);
                }
            }
        }
        let x_f16 = Tensor::from_vec(x_host, (rows, k), &dev)?.to_dtype(DType::F16)?;
        let w_f16 = Tensor::from_vec(w_host, (local_vocab, k), &dev)?;
        let w8 = DrafterW8Weight::quantize(&w_f16)?;
        let w4 = DrafterW4Weight::quantize(&w_f16)?;
        let (_, w8_ids) = topk16_rows(&linear_m8_w8(&x_f16, &w8, 1.0, None, DType::F32)?)?;
        let (_, w4_ids) = w4_head_topk16(&x_f16, &w4, None)?;
        let ref_ids = w8_ids.to_vec2::<u32>()?;
        let got_ids = w4_ids.to_vec2::<u32>()?;
        let mut hits = 0usize;
        for r in 0..rows {
            for &id in &ref_ids[r] {
                if got_ids[r].contains(&id) {
                    hits += 1;
                }
            }
        }
        let recall = hits as f64 / (rows * CANDIDATES) as f64;
        assert!(
            recall >= 0.99,
            "W4 draft head top-16 recall vs W8 was {:.4} ({hits}/{}), expected >= 0.99",
            recall,
            rows * CANDIDATES
        );
        Ok(())
    }

    #[test]
    fn w4_head_topk16_p2p_merge_only_matches_full_topk16() -> Result<()> {
        let dev = dev()?;
        let world = 4usize;
        let rows = DRAFTS;
        let local_vocab = 1024usize;
        let full_vocab = local_vocab * world;
        let logits = Tensor::randn(0f32, LOGIT_STD, (rows, full_vocab), &dev)?;
        let (want_vals, want_ids) = topk16_rows(&logits)?;

        let wide_elems = P2P_TOPK_WIDE_TOTAL;
        let mut wide_host = vec![0u32; 2 * world * wide_elems * 2];
        let mut rank0_keys = vec![0i64; rows * CANDIDATES];
        let tag: u32 = 0xd000_0001;
        let slot = 1usize;
        for src in 0..world {
            let base = src * local_vocab;
            let shard = logits.narrow(1, base, local_vocab)?.contiguous()?;
            let (sv, si) = topk16_rows(&shard)?;
            let sv = sv.to_vec2::<f32>()?;
            let si = si.to_vec2::<u32>()?;
            for r in 0..rows {
                for lane in 0..CANDIDATES {
                    let key = test_topk_key(sv[r][lane], base as u32 + si[r][lane]);
                    if src == 0 {
                        rank0_keys[r * CANDIDATES + lane] = key as i64;
                    } else {
                        let lo = (key & 0xffff_ffff) as u32;
                        let hi = (key >> 32) as u32;
                        let row_base =
                            ((slot * world + src) * wide_elems + r * (2 * CANDIDATES)) * 2;
                        wide_host[row_base + lane * 2] = tag;
                        wide_host[row_base + lane * 2 + 1] = lo;
                        wide_host[row_base + (lane + CANDIDATES) * 2] = tag;
                        wide_host[row_base + (lane + CANDIDATES) * 2 + 1] = hi;
                    }
                }
            }
        }
        let keys_dev = Tensor::from_vec(rank0_keys, (rows, CANDIDATES), &dev)?;
        let wide_dev = Tensor::from_vec(wide_host, 2 * world * wide_elems * 2, &dev)?;
        let counters_dev = Tensor::zeros(MAX_TOPK_ROWS, DType::U32, &dev)?;
        let sink_dev = Tensor::zeros(2 * world * wide_elems * 2, DType::U32, &dev)?;
        let vals_out = Tensor::zeros((rows, CANDIDATES), DType::F32, &dev)?;
        let ids_out = Tensor::zeros((rows, CANDIDATES), DType::U32, &dev)?;

        let wide_ptr0 = ptr(&wide_dev)?;
        let sink_ptr = ptr(&sink_dev)?;
        let mut wide_ptrs = [0u64; 8];
        wide_ptrs[0] = wide_ptr0;
        for slot_p in wide_ptrs.iter_mut().take(world).skip(1) {
            *slot_p = sink_ptr;
        }
        let peers = V100GatherPeers {
            packets: [0u64; 8],
            wide: wide_ptrs,
            counters: ptr(&counters_dev)?,
            globals: 0,
            rank: 0,
            world: world as i32,
            slot_elems: 0,
            wide_elems: wide_elems as i32,
            max_ctas: MAX_TOPK_ROWS as i32,
            max_globals: 0,
        };
        let args = ffi::W4HeadTopkArgs {
            x: 0,
            w: 0,
            scales: 0,
            keys: ptr(&keys_dev)?,
            vals: ptr(&vals_out)?,
            ids: ptr(&ids_out)?,
            packed: 0,
            rows: rows as i32,
            local_vocab: local_vocab as i32,
            k: 0,
            chunk_v: 0,
            num_chunks: 1,
            x_dt: 0,
            vocab_base: 0,
            rank: 0,
            world: world as i32,
            pad: 0,
        };
        status("topk16_p2p_merge_only", unsafe {
            ffi::mistralrs_glm5_drafter_select_topk16_p2p_merge_only(&args, &peers, stream(&dev)?)
        })?;
        assert_same(&ids_out, &want_ids, "p2p merge ids")?;
        assert_same(&vals_out, &want_vals, "p2p merge vals")
    }

    #[test]
    fn selector_walk_multi_greedy_writes_resident_next_input_ids() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 0x1234);
        let small_vocab = 2048usize;
        let pred =
            Tensor::randn(0f32, 1.0, (small_vocab, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        let succ =
            Tensor::randn(0f32, 1.0, (small_vocab, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        for n_slots in [1usize, 4] {
            let steps = DRAFTS;
            let logits = Tensor::randn(0f32, LOGIT_STD, (n_slots * steps, small_vocab), &dev)?
                .to_dtype(DType::F16)?;
            let (vals, ids) = topk16_rows(&logits)?;
            let g = Tensor::randn(0f32, SELECTOR_G_STD, (n_slots * steps, SELECTOR_RANK), &dev)?;
            let anchor_vec: Vec<u32> = (0..n_slots)
                .map(|_| rng.below(small_vocab) as u32)
                .collect();
            let anchors = Tensor::from_vec(anchor_vec.clone(), n_slots, &dev)?;
            let drafts_out = Tensor::zeros((n_slots, steps), DType::U32, &dev)?;
            let next_ids = Tensor::zeros((n_slots, steps + 1), DType::U32, &dev)?;
            selector_walk_multi_greedy_into_with_next(
                &MultiSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &pred,
                    succ: &succ,
                    anchors: &anchors,
                },
                n_slots,
                steps,
                &drafts_out,
                Some(&next_ids),
            )?;
            let d = drafts_out.to_vec2::<u32>()?;
            let n = next_ids.to_vec2::<u32>()?;
            for s in 0..n_slots {
                assert_eq!(n[s][0], anchor_vec[s], "slot {s} anchor");
                assert_eq!(&n[s][1..], d[s].as_slice(), "slot {s} drafts");
            }
        }
        Ok(())
    }

    #[test]
    fn spec_verify_and_prep_all_accept_partial_zero_bad_and_clamp() -> Result<()> {
        let dev = dev()?;
        let staged_len = DRAFTS;
        let rows = staged_len + 1;
        let vocab_bound = 248_320usize;
        let make_packed = |top1: &[f32]| -> Result<Tensor> {
            let mut buf = vec![0.0f32; rows * VERIFY_PACKED_COLS];
            for (r, &v) in top1.iter().enumerate() {
                buf[r * VERIFY_PACKED_COLS + 64] = v;
            }
            Tensor::from_vec(buf, (rows, VERIFY_PACKED_COLS), &dev)
        };
        let drafts_vec = [10u32, 20, 30, 40, 50, 60, 70];
        let prev_drafts = Tensor::from_slice(&drafts_vec, staged_len, &dev)?;
        let scalars = Tensor::zeros(3, DType::I32, &dev)?;
        let anchor = Tensor::zeros(1, DType::U32, &dev)?;
        let verify_out = Tensor::zeros(VERIFY_PREP_OUT_WORDS, DType::U32, &dev)?;

        // (a) All 7 accepted + window clamp (prev_valid_len=2045 + keep=8 -> 2047).
        let packed_all = make_packed(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 999.0])?;
        spec_verify_and_prep(&SpecVerifyPrepInputs {
            packed_logits: &packed_all,
            prev_drafts: &prev_drafts,
            drafter_scalars: &scalars,
            drafter_anchor: &anchor,
            verify_out: &verify_out,
            staged_len,
            base_len: 3000,
            prev_valid_len: 2045,
            vocab_bound,
        })?;
        assert_eq!(scalars.to_vec1::<i32>()?, vec![3000, 3008, 2047]);
        assert_eq!(anchor.to_vec1::<u32>()?, vec![999]);
        let out = verify_out.to_vec1::<u32>()?;
        assert_eq!((out[0], out[1], out[2]), (VERIFY_PREP_STATUS_OK, 7, 999));
        assert_eq!(
            &out[VERIFY_PREP_TARGETS_OFF..VERIFY_PREP_TARGETS_OFF + rows],
            &[10, 20, 30, 40, 50, 60, 70, 999]
        );
        assert_eq!(
            &out[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + staged_len],
            &drafts_vec
        );

        // (b) Partial accept (3 accepted, mismatch at idx 3 -> bonus = 777).
        let packed_part = make_packed(&[10.0, 20.0, 30.0, 777.0, 50.0, 60.0, 70.0, 888.0])?;
        spec_verify_and_prep(&SpecVerifyPrepInputs {
            packed_logits: &packed_part,
            prev_drafts: &prev_drafts,
            drafter_scalars: &scalars,
            drafter_anchor: &anchor,
            verify_out: &verify_out,
            staged_len,
            base_len: 100,
            prev_valid_len: 100,
            vocab_bound,
        })?;
        assert_eq!(scalars.to_vec1::<i32>()?, vec![100, 104, 104]);
        assert_eq!(anchor.to_vec1::<u32>()?, vec![777]);
        let out = verify_out.to_vec1::<u32>()?;
        assert_eq!((out[0], out[1], out[2]), (VERIFY_PREP_STATUS_OK, 3, 777));

        // (c) Zero accepted (mismatch at idx 0 -> bonus = 555).
        let packed_zero = make_packed(&[555.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 888.0])?;
        spec_verify_and_prep(&SpecVerifyPrepInputs {
            packed_logits: &packed_zero,
            prev_drafts: &prev_drafts,
            drafter_scalars: &scalars,
            drafter_anchor: &anchor,
            verify_out: &verify_out,
            staged_len,
            base_len: 50,
            prev_valid_len: 50,
            vocab_bound,
        })?;
        assert_eq!(scalars.to_vec1::<i32>()?, vec![50, 51, 51]);
        assert_eq!(anchor.to_vec1::<u32>()?, vec![555]);
        let out = verify_out.to_vec1::<u32>()?;
        assert_eq!((out[0], out[1], out[2]), (VERIFY_PREP_STATUS_OK, 0, 555));

        // (d) Invalid logits (NaN, out-of-range, fractional) flag error status while preserving prev_drafts.
        for bad_val in [f32::NAN, vocab_bound as f32, 3.5] {
            let packed_bad = make_packed(&[10.0, bad_val, 30.0, 40.0, 50.0, 60.0, 70.0, 888.0])?;
            spec_verify_and_prep(&SpecVerifyPrepInputs {
                packed_logits: &packed_bad,
                prev_drafts: &prev_drafts,
                drafter_scalars: &scalars,
                drafter_anchor: &anchor,
                verify_out: &verify_out,
                staged_len,
                base_len: 50,
                prev_valid_len: 50,
                vocab_bound,
            })?;
            let out = verify_out.to_vec1::<u32>()?;
            assert_ne!(out[0], VERIFY_PREP_STATUS_OK);
            assert_eq!(
                &out[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + staged_len],
                &drafts_vec
            );
        }
        Ok(())
    }

    #[test]
    fn selector_walk_multi_sampled_writes_resident_next_input_ids() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 0x5678);
        let small_vocab = 2048usize;
        let pred =
            Tensor::randn(0f32, 1.0, (small_vocab, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        let succ =
            Tensor::randn(0f32, 1.0, (small_vocab, SELECTOR_RANK), &dev)?.to_dtype(DType::F16)?;
        for n_slots in [1usize, 4] {
            let steps = DRAFTS;
            let logits = Tensor::randn(0f32, LOGIT_STD, (n_slots * steps, small_vocab), &dev)?
                .to_dtype(DType::F16)?;
            let (vals, ids) = topk16_rows(&logits)?;
            let g = Tensor::randn(0f32, SELECTOR_G_STD, (n_slots * steps, SELECTOR_RANK), &dev)?;
            let anchor_vec: Vec<u32> = (0..n_slots)
                .map(|_| rng.below(small_vocab) as u32)
                .collect();
            let anchors = Tensor::from_vec(anchor_vec.clone(), n_slots, &dev)?;
            let mut specs_vec = Vec::with_capacity(n_slots * SAMPLE_SPEC_FIELDS);
            let mut u_vec = Vec::with_capacity(n_slots * steps);
            for _ in 0..n_slots {
                specs_vec.extend_from_slice(&[1.0f32 / 0.6, 20.0, 0.95, 0.0]);
                for _ in 0..steps {
                    u_vec.push((rng.below(10_000) as f32) / 10_000.0);
                }
            }
            let specs = Tensor::from_vec(specs_vec, (n_slots, SAMPLE_SPEC_FIELDS), &dev)?;
            let uniforms = Tensor::from_vec(u_vec, (n_slots, steps), &dev)?;
            let sel_in = MultiSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &pred,
                succ: &succ,
                anchors: &anchors,
            };
            let ref_drafts = Tensor::zeros((n_slots, steps), DType::U32, &dev)?;
            let ref_probs = Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, &dev)?;
            selector_walk_multi_sampled_into(
                &sel_in,
                &specs,
                &uniforms,
                n_slots,
                steps,
                MultiSampledWalkOut {
                    drafts: &ref_drafts,
                    probs: &ref_probs,
                },
            )?;
            let drafts_out = Tensor::zeros((n_slots, steps), DType::U32, &dev)?;
            let probs_out = Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, &dev)?;
            let next_ids = Tensor::zeros((n_slots, steps + 1), DType::U32, &dev)?;
            selector_walk_multi_sampled_into_with_next(
                &sel_in,
                &specs,
                &uniforms,
                n_slots,
                steps,
                MultiSampledWalkOut {
                    drafts: &drafts_out,
                    probs: &probs_out,
                },
                Some(&next_ids),
            )?;
            assert_eq!(drafts_out.to_vec2::<u32>()?, ref_drafts.to_vec2::<u32>()?);
            assert_eq!(probs_out.to_vec2::<f32>()?, ref_probs.to_vec2::<f32>()?);
            let d = drafts_out.to_vec2::<u32>()?;
            let n = next_ids.to_vec2::<u32>()?;
            for s in 0..n_slots {
                assert_eq!(n[s][0], anchor_vec[s], "slot {s} anchor");
                assert_eq!(&n[s][1..], d[s].as_slice(), "slot {s} drafts");
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_rejection_and_spec_prep_verified_parity() -> Result<()> {
        use crate::cuda::speculative_rejection::{
            SPARSE_REJECTION_STATUS_INVALID_TARGET, SPARSE_REJECTION_STATUS_OK,
        };

        let dev = dev()?;
        let staged_len = DRAFTS;
        let rows = staged_len + 1;
        let packed_k = VERIFY_PACKED_COLS / 2;
        let vocab_bound = 248_320usize;
        let drafts_vec = [10u32, 20, 30, 40, 50, 60, 70];
        let prev_drafts = Tensor::from_slice(&drafts_vec, staged_len, &dev)?;
        let det_q_probs = Tensor::ones(staged_len, DType::F32, &dev)?;
        let mut q_ids_host = vec![0u32; staged_len * CANDIDATES];
        let mut q_probs_host = vec![0.0f32; staged_len * CANDIDATES];
        for (pos, &d) in drafts_vec.iter().enumerate() {
            q_ids_host[pos * CANDIDATES] = d;
            q_probs_host[pos * CANDIDATES] = 0.7f32;
            for c in 1..CANDIDATES {
                q_ids_host[pos * CANDIDATES + c] = 1000 + (pos * CANDIDATES + c) as u32;
                q_probs_host[pos * CANDIDATES + c] = 0.3f32 / (CANDIDATES - 1) as f32;
            }
        }
        let q_ids_16 = Tensor::from_vec(q_ids_host, (staged_len, CANDIDATES), &dev)?;
        let q_probs_16 = Tensor::from_vec(q_probs_host, (staged_len, CANDIDATES), &dev)?;

        let make_packed_rows = |top_tokens: &[u32; BLOCK_ROWS], bad_row0: bool| -> Result<Tensor> {
            let mut buf = vec![0.0f32; rows * VERIFY_PACKED_COLS];
            for (r, &top_id) in top_tokens.iter().enumerate() {
                let row = &mut buf[r * VERIFY_PACKED_COLS..(r + 1) * VERIFY_PACKED_COLS];
                row[0] = if bad_row0 && r == 0 { f32::NAN } else { 12.0 };
                row[packed_k] = top_id as f32;
                for k in 1..packed_k {
                    row[k] = 4.0 - 0.1 * (k as f32);
                    row[packed_k + k] = (2000 + r * packed_k + k) as f32;
                }
            }
            Tensor::from_vec(buf, (rows, VERIFY_PACKED_COLS), &dev)
        };

        let inv_t = Tensor::from_slice(&[1.0f32 / 0.6], 1, &dev)?;
        let top_k = Tensor::from_slice(&[20u32], 1, &dev)?;
        let top_p = Tensor::from_slice(&[0.95f32], 1, &dev)?;
        let min_p = Tensor::from_slice(&[0.0f32], 1, &dev)?;
        let sample_u = Tensor::from_slice(&[0.125f32], 1, &dev)?;
        let outcomes = Tensor::zeros(REJECT_OUT_WORDS, DType::U32, &dev)?;
        let scalars = Tensor::zeros(3, DType::I32, &dev)?;
        let anchor = Tensor::zeros(1, DType::U32, &dev)?;
        let verify_out = Tensor::zeros(VERIFY_PREP_OUT_WORDS, DType::U32, &dev)?;
        let st_i64 = stream(&dev)?;

        let cases: [(&str, [u32; BLOCK_ROWS], [f32; DRAFTS], usize, usize, usize); 3] = [
            (
                "accept_0",
                [555, 20, 30, 40, 50, 60, 70, 888],
                [0.5; DRAFTS],
                50,
                50,
                0,
            ),
            (
                "accept_partial",
                [10, 20, 30, 777, 50, 60, 70, 888],
                [0.1, 0.1, 0.1, 0.99, 0.1, 0.1, 0.1],
                100,
                100,
                3,
            ),
            (
                "accept_all_clamp",
                [10, 20, 30, 40, 50, 60, 70, 999],
                [0.01; DRAFTS],
                3000,
                2045,
                DRAFTS,
            ),
        ];

        for q_width in [1usize, CANDIDATES] {
            let (q_ids_p, q_probs_p) = if q_width == 1 {
                (ptr(&prev_drafts)?, ptr(&det_q_probs)?)
            } else {
                (ptr(&q_ids_16)?, ptr(&q_probs_16)?)
            };
            for (name, top_toks, acc_u_arr, base_len, prev_valid_len, want_acc) in &cases {
                let packed = make_packed_rows(top_toks, false)?;
                let accept_u = Tensor::from_slice(acc_u_arr, staged_len, &dev)?;
                unsafe {
                    crate::cuda::ffi::sparse_rejection_topk_f32(
                        ptr(&packed)? as *const f32,
                        ptr(&prev_drafts)? as *const u32,
                        q_ids_p as *const u32,
                        q_probs_p as *const f32,
                        ptr(&inv_t)? as *const f32,
                        ptr(&top_k)? as *const u32,
                        ptr(&top_p)? as *const f32,
                        ptr(&min_p)? as *const f32,
                        ptr(&accept_u)? as *const f32,
                        ptr(&sample_u)? as *const f32,
                        ptr(&outcomes)? as *mut u32,
                        1,
                        staged_len as i32,
                        vocab_bound as i32,
                        q_width as i32,
                        packed_k as i32,
                        st_i64,
                    );
                }
                spec_prep_from_verified(&SpecPrepVerifiedInputs {
                    outcomes: &outcomes,
                    prev_drafts: &prev_drafts,
                    drafter_scalars: &scalars,
                    drafter_anchor: &anchor,
                    verify_out: &verify_out,
                    staged_len,
                    base_len: *base_len,
                    prev_valid_len: *prev_valid_len,
                    vocab_bound,
                })?;
                let raw_out = outcomes.to_vec1::<u32>()?;
                let out = verify_out.to_vec1::<u32>()?;
                assert_eq!(raw_out[2], SPARSE_REJECTION_STATUS_OK, "{name} q={q_width}");
                assert_eq!(raw_out[0] as usize, *want_acc, "{name} q={q_width} acc");
                assert_eq!(
                    (out[0], out[1], out[2]),
                    (SPARSE_REJECTION_STATUS_OK, raw_out[0], raw_out[1]),
                    "{name} q={q_width} verify_out"
                );
                let keep = want_acc + 1;
                let want_ctx = (*prev_valid_len + keep).min(2047) as i32;
                assert_eq!(
                    scalars.to_vec1::<i32>()?,
                    vec![*base_len as i32, (*base_len + keep) as i32, want_ctx],
                    "{name} q={q_width} scalars"
                );
                assert_eq!(
                    anchor.to_vec1::<u32>()?,
                    vec![raw_out[1]],
                    "{name} q={q_width} anchor"
                );
                assert_eq!(
                    &out[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + staged_len],
                    &drafts_vec,
                    "{name} q={q_width} prev_drafts"
                );
            }
        }

        // Invalid target logit (NaN) preserves status, clamps scalars/anchor safely to 0, keeps prev_drafts.
        let packed_bad = make_packed_rows(&[10, 20, 30, 40, 50, 60, 70, 888], true)?;
        let accept_u = Tensor::from_slice(&[0.5f32; DRAFTS], staged_len, &dev)?;
        unsafe {
            crate::cuda::ffi::sparse_rejection_topk_f32(
                ptr(&packed_bad)? as *const f32,
                ptr(&prev_drafts)? as *const u32,
                ptr(&q_ids_16)? as *const u32,
                ptr(&q_probs_16)? as *const f32,
                ptr(&inv_t)? as *const f32,
                ptr(&top_k)? as *const u32,
                ptr(&top_p)? as *const f32,
                ptr(&min_p)? as *const f32,
                ptr(&accept_u)? as *const f32,
                ptr(&sample_u)? as *const f32,
                ptr(&outcomes)? as *mut u32,
                1,
                staged_len as i32,
                vocab_bound as i32,
                CANDIDATES as i32,
                packed_k as i32,
                st_i64,
            );
        }
        spec_prep_from_verified(&SpecPrepVerifiedInputs {
            outcomes: &outcomes,
            prev_drafts: &prev_drafts,
            drafter_scalars: &scalars,
            drafter_anchor: &anchor,
            verify_out: &verify_out,
            staged_len,
            base_len: 50,
            prev_valid_len: 50,
            vocab_bound,
        })?;
        let out = verify_out.to_vec1::<u32>()?;
        assert_eq!(out[0], SPARSE_REJECTION_STATUS_INVALID_TARGET);
        assert_eq!((out[1], out[2]), (0, 0));
        assert_eq!(scalars.to_vec1::<i32>()?, vec![50, 51, 51]);
        assert_eq!(anchor.to_vec1::<u32>()?, vec![0]);
        assert_eq!(
            &out[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + staged_len],
            &drafts_vec
        );

        // Out-of-bounds outcome with OK status is flagged with VERIFY_PREP_STATUS_BOUNDS.
        let bad_bounds = Tensor::from_slice(&[0u32, vocab_bound as u32, 0u32], 3, &dev)?;
        spec_prep_from_verified(&SpecPrepVerifiedInputs {
            outcomes: &bad_bounds,
            prev_drafts: &prev_drafts,
            drafter_scalars: &scalars,
            drafter_anchor: &anchor,
            verify_out: &verify_out,
            staged_len,
            base_len: 50,
            prev_valid_len: 50,
            vocab_bound,
        })?;
        let out = verify_out.to_vec1::<u32>()?;
        assert_eq!(out[0], VERIFY_PREP_STATUS_BOUNDS);
        assert_eq!((out[1], out[2]), (0, 0));
        assert_eq!(anchor.to_vec1::<u32>()?, vec![0]);
        Ok(())
    }
}
