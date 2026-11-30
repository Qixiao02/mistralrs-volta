//! SM70 launches of the tensor-parallel MLA index kernels (`cuda/v100/glm5_mla_index.cu`). The `ffi` struct mirrors its
//! C ABI field for field.

use candle_core::{DType, Result, Tensor};

use super::glm5_mla::{
    absorb_launch, expect, int, ptr, row_score, status, stream, LatentCache, Step, KV_DIM,
    TOPK_POOLS,
};
use crate::models::glm5_next::mla::index_plan::{self, PoolShards};

// The kernels lay a candidate out as key high, key low, pool + 1 and select as many pools as the unsplit top-k.
const _: () = assert!(index_plan::CANDIDATE_FIELDS == 3 && index_plan::TOPK_POOLS == TOPK_POOLS);

mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub(super) struct ShardParams {
        pub iq: u64,
        pub w: u64,
        pub kpool: u64,
        pub scores: u64,
        pub cands: u64,
        pub past: u64,
        pub s_prev: i32,
        pub cap_pools: i32,
        pub capacity: i32,
        pub chunks: i32,
        pub rank: i32,
        pub world: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_mla_index_shard_qside(
            shard: *const ShardParams,
            absorb: *const c_void,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_index_shard_candidates(
            shard: *const ShardParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_index_shard_merge(
            cands: *const f32,
            selected: *mut i32,
            slots: i32,
            stream: i64,
        ) -> i32;
    }
}

/// The q side of a single-row step: `qp [1, width]` with q_nope at column 0 and the index queries at `q_col`, the index
/// head weights `w_idx [1, 32]`, the absorb weight `w_k [heads, 512, 256]` and the cache the row reads.
pub(crate) struct RowQside<'a> {
    pub qp: &'a Tensor,
    pub q_col: usize,
    pub w_idx: &'a Tensor,
    pub w_k: &'a Tensor,
    pub cache: &'a LatentCache,
    pub step: Step,
}

/// One rank's part of a single-row step whose pools the ranks split.
pub(crate) struct ShardedQside {
    /// f16 `[1, heads, 512]`, q_nope absorbed into the latent as [`super::glm5_mla::absorb_select`] leaves it.
    pub q_abs: Tensor,
    /// f32 `[shards.candidate_elems()]`: the candidates of this rank's run of pools in its own chunks, zero elsewhere, so
    /// the sum over the ranks holds every rank's candidates in pool order.
    pub candidates: Tensor,
}

/// The absorb of the row and the scores of rank `rank`'s run of its pools in one launch, then the run's candidates for
/// the top-512. The run follows the pools the row sees, read from the device when the cache has a device past.
pub(crate) fn absorb_score_shard(
    row: &RowQside<'_>,
    shards: PoolShards,
    rank: usize,
) -> Result<ShardedQside> {
    let heads = row.w_k.dim(0)?;
    let score = row_score(
        row.qp,
        row.q_col,
        row.w_idx,
        row.cache,
        row.step,
        shards.capacity,
    )?;
    let absorb = absorb_launch(row.qp, row.w_k)?;
    let device = row.qp.device();
    // Safety: the candidate kernel writes every chunk of every rank, its own with candidates and the others with zeros.
    let candidates = unsafe { Tensor::empty(shards.candidate_elems(), DType::F32, device)? };
    let params = ffi::ShardParams {
        iq: score.iq,
        w: score.w,
        kpool: score.kpool,
        scores: ptr(&score.scores)?,
        cands: ptr(&candidates)?,
        past: score.past,
        s_prev: score.s_prev,
        cap_pools: score.cap_pools,
        capacity: int(shards.capacity)?,
        chunks: int(shards.chunks)?,
        rank: int(rank)?,
        world: int(shards.world)?,
    };
    status("split absorb + index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_shard_qside(&params, absorb.params(), stream(device)?)
    })?;
    status("index candidates", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_shard_candidates(&params, stream(device)?)
    })?;
    Ok(ShardedQside {
        q_abs: absorb.out.reshape((1, heads, KV_DIM))?,
        candidates,
    })
}

/// The row's top-512 pools from the summed candidates of every rank: i32 `[1, 512]`, ascending and -1 padded, the pools
/// [`super::glm5_mla::index_select`] selects from the same scores.
pub(crate) fn merge_candidates(candidates: &Tensor, shards: PoolShards) -> Result<Tensor> {
    expect(
        "index candidates",
        candidates,
        DType::F32,
        &[shards.candidate_elems()],
    )?;
    let device = candidates.device();
    // Safety: the merge writes every entry.
    let selected = unsafe { Tensor::empty((1, TOPK_POOLS), DType::I32, device)? };
    status("index merge", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_shard_merge(
            ptr(candidates)? as *const f32,
            ptr(&selected)? as *mut i32,
            int(shards.slots())?,
            stream(device)?,
        )
    })?;
    Ok(selected)
}
