//! SM70 GLM-5.3 Sparse MLA 32 KB bitset union-pool gather and top-k index remapping.
#![cfg_attr(not(feature = "v100"), allow(dead_code))]

#[cfg(feature = "v100")]
use candle_core::{DType, Device, Result, Tensor};

#[cfg(feature = "v100")]
use super::glm5_mla::{
    expect, int, ptr, status, stream, FinishWeights, Finished, LatentCache, Step, INDEX_DIM,
    INDEX_HEADS, Q_LORA, RING_ROW, X_WIDTH,
};
#[cfg(feature = "v100")]
use crate::models::glm5_next::spec::MAX_VERIFY_ROWS;

pub const BLOCK_TOKENS: usize = 1024;
#[allow(dead_code)]
pub const BLOCK_SHIFT: usize = 10;
#[allow(dead_code)]
pub const BLOCK_MASK: usize = BLOCK_TOKENS - 1;
pub const KPOOL: usize = 4;
pub const POOLS_PER_BLOCK: usize = BLOCK_TOKENS / KPOOL;
pub const TOPK_POOLS: usize = 512;
pub const TOPK_TOKENS: usize = TOPK_POOLS * KPOOL;
#[allow(dead_code)]
pub const KV_DIM: usize = 512;
#[allow(dead_code)]
pub const LATENT_GROUP: usize = 64;
#[allow(dead_code)]
pub const LATENT_GROUPS: usize = KV_DIM / LATENT_GROUP;
#[allow(dead_code)]
pub const F16_BYTES: usize = 2;
#[allow(dead_code)]
pub const LATENT_SCALE_BYTES: usize = LATENT_GROUPS * F16_BYTES;
pub const LATENT_I8_ROW_BYTES: usize = KV_DIM + LATENT_SCALE_BYTES;
pub const BLOCK_KV_BYTES: usize = BLOCK_TOKENS * KV_DIM;
#[allow(dead_code)]
pub const BLOCK_SCALE_BYTES: usize = BLOCK_TOKENS * LATENT_SCALE_BYTES;
pub const BLOCK_TOTAL_BYTES: usize = BLOCK_KV_BYTES + BLOCK_SCALE_BYTES;
pub const POOL_KV_BYTES: usize = KPOOL * KV_DIM;
pub const POOL_SCALE_BYTES: usize = KPOOL * LATENT_SCALE_BYTES;
pub const POOL_TOTAL_BYTES: usize = POOL_KV_BYTES + POOL_SCALE_BYTES;
pub const MAX_BATCH_COLD_SLOTS: usize = 16;

pub const MAX_TIER_TOKENS: usize = 1 << 20;
pub const MAX_TIER_BLOCKS: usize = MAX_TIER_TOKENS / BLOCK_TOKENS;
pub const MAX_TIER_POOLS: usize = MAX_TIER_TOKENS / KPOOL;
pub const WORD_BITS: usize = 32;
pub const BLOCK_MASK_WORDS: usize = MAX_TIER_BLOCKS / WORD_BITS;
pub const BITSET_WORDS: usize = MAX_TIER_POOLS / WORD_BITS;
pub const BITSET_BYTES: usize = BITSET_WORDS * std::mem::size_of::<u32>();
pub const DEDUP_THREADS: usize = 1024;
pub const WORDS_PER_THREAD: usize = BITSET_WORDS / DEDUP_THREADS;
#[allow(dead_code)]
pub const POOLS_PER_THREAD_SHIFT: usize = 8;
#[allow(dead_code)]
pub const WORD_IN_THREAD_MASK: usize = WORDS_PER_THREAD - 1;
pub const MAX_U16_CAP_POOLS: usize = u16::MAX as usize - 1;
pub const MULTI_VERIFY_INDEX_MAX_GROUP: usize = 8;

pub const COMPACT_MIN_BASE_POOL: usize = TOPK_POOLS + 1;
pub const SPARSE_GATHER_MIN_PAST: usize = COMPACT_MIN_BASE_POOL * KPOOL;
pub const MAX_DIR_UPDATES: usize = 16;

#[cfg(feature = "v100")]
const VEC_ALIGN_BYTES: u64 = 16;

const _: () = assert!(BITSET_BYTES == 32_768);
const _: () = assert!(DEDUP_THREADS * WORDS_PER_THREAD == BITSET_WORDS);
const _: () = assert!(DEDUP_THREADS == MAX_TIER_BLOCKS);
const _: () = assert!(WORDS_PER_THREAD * WORD_BITS == POOLS_PER_BLOCK);
const _: () = assert!(POOL_TOTAL_BYTES == 2112 && POOL_TOTAL_BYTES.is_multiple_of(16));

pub const fn can_pack_row_shares_u16_for_tokens(active_tokens: usize, capacity: usize) -> bool {
    let eff = if active_tokens < capacity {
        active_tokens
    } else {
        capacity
    };
    eff / KPOOL <= MAX_U16_CAP_POOLS
}

pub fn multi_verify_index_group(slot_rows: &[usize]) -> usize {
    let max_rows = slot_rows.iter().copied().max().unwrap_or(1);
    max_rows.clamp(1, MULTI_VERIFY_INDEX_MAX_GROUP)
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactStepLayout {
    pub base_pool: usize,
    pub compact_s_prev: usize,
    pub tail_src_base: usize,
    pub tail_dst_base: usize,
    pub tail_tokens: usize,
    pub required_cap: usize,
}

pub fn compact_step_layout(
    rows: usize,
    max_pools: usize,
    unique_count: Option<usize>,
    true_past: usize,
    s: usize,
) -> CompactStepLayout {
    let worst_pools = rows
        .saturating_mul(TOPK_POOLS)
        .min(max_pools.min(MAX_TIER_POOLS));
    let mut base_pool = worst_pools.max(COMPACT_MIN_BASE_POOL);
    if let Some(u) = unique_count {
        base_pool = base_pool.max(u);
    }
    let rem = true_past & (KPOOL - 1);
    let tail_src_base = (true_past / KPOOL) * KPOOL;
    let tail_dst_base = base_pool * KPOOL;
    let tail_tokens = rem + s;
    CompactStepLayout {
        base_pool,
        compact_s_prev: tail_dst_base + rem,
        tail_src_base,
        tail_dst_base,
        tail_tokens,
        required_cap: tail_dst_base + tail_tokens,
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedCompactStepLayout {
    pub layout: CompactStepLayout,
    pub worst_pools: usize,
    pub may_overflow: bool,
}

pub fn compact_step_layout_bounded(
    rows: usize,
    max_pools: usize,
    true_past: usize,
    s: usize,
    compact_cap: usize,
    device_past: bool,
) -> Option<BoundedCompactStepLayout> {
    let rem = true_past & (KPOOL - 1);
    let tail_src_base = (true_past / KPOOL) * KPOOL;
    let tail_tokens = rem + s;
    if compact_cap < tail_tokens {
        return None;
    }
    let cap_pools = (compact_cap - tail_tokens) / KPOOL;
    if cap_pools < COMPACT_MIN_BASE_POOL {
        return None;
    }
    let pool_space = if device_past {
        max_pools.min(MAX_TIER_POOLS)
    } else {
        // Host-past steps only select complete pools before true_past + s.
        (true_past.saturating_add(s) / KPOOL)
            .min(max_pools)
            .min(MAX_TIER_POOLS)
    };
    let worst_pools = rows.saturating_mul(TOPK_POOLS).min(pool_space);
    let may_overflow = worst_pools > cap_pools;
    if device_past && may_overflow {
        return None;
    }
    let base_pool = worst_pools.min(cap_pools).max(COMPACT_MIN_BASE_POOL);
    let tail_dst_base = base_pool * KPOOL;
    Some(BoundedCompactStepLayout {
        layout: CompactStepLayout {
            base_pool,
            compact_s_prev: tail_dst_base + rem,
            tail_src_base,
            tail_dst_base,
            tail_tokens,
            required_cap: tail_dst_base + tail_tokens,
        },
        worst_pools,
        may_overflow,
    })
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnionRemapOutput {
    pub unique_pools: Vec<i32>,
    pub remapped: Vec<i32>,
    pub remapped_pools: Option<Vec<i32>>,
}

/// CPU mirror of the SM70 32 KB shared-memory bitmask + 1024-group prefix-sum kernel.
#[allow(dead_code)]
pub struct BitsetUnionEngine {
    seen: Box<[u32; BITSET_WORDS]>,
    thread_offset: Box<[u32; DEDUP_THREADS]>,
}

impl Default for BitsetUnionEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl BitsetUnionEngine {
    pub fn new() -> Self {
        Self {
            seen: vec![0u32; BITSET_WORDS]
                .into_boxed_slice()
                .try_into()
                .expect("exact 8192 u32 words"),
            thread_offset: vec![0u32; DEDUP_THREADS]
                .into_boxed_slice()
                .try_into()
                .expect("exact 1024 thread offsets"),
        }
    }

    pub fn seen_words(&self) -> &[u32; BITSET_WORDS] {
        &self.seen
    }

    pub fn used_block_mask(&self) -> [u32; BLOCK_MASK_WORDS] {
        let mut mask = [0u32; BLOCK_MASK_WORDS];
        for blk in 0..MAX_TIER_BLOCKS {
            let base_w = blk * WORDS_PER_THREAD;
            if self.seen[base_w..base_w + WORDS_PER_THREAD]
                .iter()
                .any(|&w| w != 0)
            {
                mask[blk / WORD_BITS] |= 1u32 << (blk % WORD_BITS);
            }
        }
        mask
    }

    pub fn dedup_and_remap_pools(
        &mut self,
        sel: &[i32],
        rows: usize,
        width: usize,
        max_pools: usize,
    ) -> UnionRemapOutput {
        self.run_inner(sel, rows, width, false, max_pools)
    }

    pub fn dedup_and_remap_tokens(
        &mut self,
        topk: &[i32],
        rows: usize,
        width: usize,
        max_pools: usize,
    ) -> UnionRemapOutput {
        self.run_inner(topk, rows, width, true, max_pools)
    }

    fn run_inner(
        &mut self,
        topk_in: &[i32],
        rows: usize,
        width: usize,
        token_mode: bool,
        max_pools: usize,
    ) -> UnionRemapOutput {
        let total = rows.saturating_mul(width);
        assert_eq!(topk_in.len(), total);
        let pool_limit = max_pools.min(MAX_TIER_POOLS);
        self.seen.fill(0);

        for &raw in topk_in {
            if raw >= 0 {
                let raw_u = raw as usize;
                let pool = if token_mode { raw_u >> 2 } else { raw_u };
                if pool < pool_limit {
                    self.seen[pool >> 5] |= 1u32 << (pool & 31);
                }
            }
        }

        let mut running = 0u32;
        for tid in 0..DEDUP_THREADS {
            self.thread_offset[tid] = running;
            let base_w = tid * WORDS_PER_THREAD;
            for w in 0..WORDS_PER_THREAD {
                running += self.seen[base_w + w].count_ones();
            }
        }

        let mut unique_pools = Vec::with_capacity(running as usize);
        for tid in 0..DEDUP_THREADS {
            let base_w = tid * WORDS_PER_THREAD;
            for w in 0..WORDS_PER_THREAD {
                let mut mask = self.seen[base_w + w];
                let pool_base = (base_w + w) * WORD_BITS;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    unique_pools.push((pool_base + bit) as i32);
                    mask &= mask - 1;
                }
            }
        }
        debug_assert_eq!(unique_pools.len(), running as usize);

        let mut remapped = vec![-1i32; total];
        let mut remapped_pools = if token_mode && width.is_multiple_of(KPOOL) {
            Some(vec![-1i32; total / KPOOL])
        } else {
            None
        };
        for (idx, (dst, &raw)) in remapped.iter_mut().zip(topk_in.iter()).enumerate() {
            let mut pool_val = -1i32;
            if raw >= 0 {
                let raw_u = raw as usize;
                let pool = if token_mode { raw_u >> 2 } else { raw_u };
                if pool < pool_limit {
                    let owner = pool >> POOLS_PER_THREAD_SHIFT;
                    let rem_w = (pool >> 5) & WORD_IN_THREAD_MASK;
                    let bit = pool & 31;
                    let mut rank = self.thread_offset[owner];
                    let owner_base = owner * WORDS_PER_THREAD;
                    for u in 0..rem_w {
                        rank += self.seen[owner_base + u].count_ones();
                    }
                    let mask_below = (1u32 << bit) - 1;
                    rank += (self.seen[owner_base + rem_w] & mask_below).count_ones();
                    pool_val = rank as i32;
                    *dst = if token_mode {
                        ((rank as usize) << 2 | (raw_u & 3)) as i32
                    } else {
                        pool_val
                    };
                }
            }
            if let Some(pools_out) = remapped_pools.as_mut() {
                if (idx & (KPOOL - 1)) == 0 {
                    pools_out[idx >> 2] = pool_val;
                }
            }
        }

        UnionRemapOutput {
            unique_pools,
            remapped,
            remapped_pools,
        }
    }
}

/// CPU reference gather from `(kv_blocks, scale_blocks)` into compact `[cap, 528]` `I8G64` layout.
#[allow(dead_code)]
pub fn gather_compact_cpu(
    kv_blocks: &[&[u8]],
    scale_blocks: &[&[u8]],
    unique_pools: &[i32],
    rows: usize,
    true_past: usize,
    s: usize,
) -> (Vec<u8>, CompactStepLayout) {
    assert_eq!(kv_blocks.len(), scale_blocks.len());
    let max_pools = kv_blocks.len() * POOLS_PER_BLOCK;
    let layout = compact_step_layout(rows, max_pools, Some(unique_pools.len()), true_past, s);
    let mut compact = vec![0u8; layout.required_cap * LATENT_I8_ROW_BYTES];

    let copy_tok = |compact: &mut [u8], src_tok: usize, dst_tok: usize| {
        let blk = src_tok >> BLOCK_SHIFT;
        let off = src_tok & BLOCK_MASK;
        let kv_src = &kv_blocks[blk][off * KV_DIM..(off + 1) * KV_DIM];
        let sc_src = &scale_blocks[blk][off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES];
        let dst = &mut compact[dst_tok * LATENT_I8_ROW_BYTES..(dst_tok + 1) * LATENT_I8_ROW_BYTES];
        dst[..KV_DIM].copy_from_slice(kv_src);
        dst[KV_DIM..].copy_from_slice(sc_src);
    };

    for (u, &pool) in unique_pools.iter().enumerate() {
        if pool >= 0 && (pool as usize) < max_pools {
            let p = pool as usize;
            for j in 0..KPOOL {
                copy_tok(&mut compact, p * KPOOL + j, u * KPOOL + j);
            }
        }
    }

    let max_tok = kv_blocks.len() * BLOCK_TOKENS;
    for j in 0..layout.tail_tokens {
        let src_tok = layout.tail_src_base + j;
        if src_tok < max_tok {
            copy_tok(&mut compact, src_tok, layout.tail_dst_base + j);
        }
    }

    (compact, layout)
}

/// Packs one 4-token pool from a cold 1024-token block (`[524288 B KV | 16384 B scales]`) into `[2048 B KV | 64 B scales]`.
#[allow(dead_code)]
pub fn pack_pool_from_block_cpu(block_bytes: &[u8], pool_in_block: usize, dst: &mut [u8]) {
    assert_eq!(block_bytes.len(), BLOCK_TOTAL_BYTES);
    assert!(pool_in_block < POOLS_PER_BLOCK);
    assert_eq!(dst.len(), POOL_TOTAL_BYTES);
    let kv_off = pool_in_block * POOL_KV_BYTES;
    let sc_off = BLOCK_KV_BYTES + pool_in_block * POOL_SCALE_BYTES;
    dst[..POOL_KV_BYTES].copy_from_slice(&block_bytes[kv_off..kv_off + POOL_KV_BYTES]);
    dst[POOL_KV_BYTES..].copy_from_slice(&block_bytes[sc_off..sc_off + POOL_SCALE_BYTES]);
}

/// CPU reference gather from HBM pool cache (cold pools) + HBM block table (hot pools & tail) into compact `[cap, 528]`.
#[allow(dead_code)]
pub fn gather_from_pool_cache_cpu(
    pool_cache: &[u8],
    hot_kv_blocks: &[Option<&[u8]>],
    hot_scale_blocks: &[Option<&[u8]>],
    unique_pools: &[i32],
    pool_cache_slots: &[i32],
    tail_src_base: usize,
    tail_dst_base: usize,
    tail_tokens: usize,
    compact_cap: usize,
) -> Vec<u8> {
    assert_eq!(unique_pools.len(), pool_cache_slots.len());
    assert_eq!(hot_kv_blocks.len(), hot_scale_blocks.len());
    let mut compact = vec![0u8; compact_cap * LATENT_I8_ROW_BYTES];
    for (u, (&orig_pool, &cache_slot)) in
        unique_pools.iter().zip(pool_cache_slots.iter()).enumerate()
    {
        if cache_slot >= 0 {
            let pbase = (cache_slot as usize) * POOL_TOTAL_BYTES;
            for j in 0..KPOOL {
                let dst_tok = u * KPOOL + j;
                let dst = &mut compact
                    [dst_tok * LATENT_I8_ROW_BYTES..(dst_tok + 1) * LATENT_I8_ROW_BYTES];
                dst[..KV_DIM]
                    .copy_from_slice(&pool_cache[pbase + j * KV_DIM..pbase + (j + 1) * KV_DIM]);
                let s0 = pbase + POOL_KV_BYTES + j * LATENT_SCALE_BYTES;
                dst[KV_DIM..].copy_from_slice(&pool_cache[s0..s0 + LATENT_SCALE_BYTES]);
            }
        } else if orig_pool >= 0 {
            for j in 0..KPOOL {
                let src_tok = (orig_pool as usize) * KPOOL + j;
                let blk = src_tok >> BLOCK_SHIFT;
                let off = src_tok & BLOCK_MASK;
                if let (Some(kv), Some(sc)) = (
                    hot_kv_blocks.get(blk).and_then(|v| *v),
                    hot_scale_blocks.get(blk).and_then(|v| *v),
                ) {
                    let dst_tok = u * KPOOL + j;
                    let dst = &mut compact
                        [dst_tok * LATENT_I8_ROW_BYTES..(dst_tok + 1) * LATENT_I8_ROW_BYTES];
                    dst[..KV_DIM].copy_from_slice(&kv[off * KV_DIM..(off + 1) * KV_DIM]);
                    dst[KV_DIM..].copy_from_slice(
                        &sc[off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES],
                    );
                }
            }
        }
    }
    for j in 0..tail_tokens {
        let src_tok = tail_src_base + j;
        let blk = src_tok >> BLOCK_SHIFT;
        let off = src_tok & BLOCK_MASK;
        if let (Some(kv), Some(sc)) = (
            hot_kv_blocks.get(blk).and_then(|v| *v),
            hot_scale_blocks.get(blk).and_then(|v| *v),
        ) {
            let dst_tok = tail_dst_base + j;
            let dst =
                &mut compact[dst_tok * LATENT_I8_ROW_BYTES..(dst_tok + 1) * LATENT_I8_ROW_BYTES];
            dst[..KV_DIM].copy_from_slice(&kv[off * KV_DIM..(off + 1) * KV_DIM]);
            dst[KV_DIM..]
                .copy_from_slice(&sc[off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES]);
        }
    }
    compact
}

#[derive(Clone, Copy, Debug)]
pub struct DirEntry {
    pub block_idx: usize,
    pub kv_ptr: u64,
    pub scale_ptr: u64,
}

#[cfg(feature = "v100")]
mod ffi {
    use super::{MAX_BATCH_COLD_SLOTS, MAX_DIR_UPDATES};

    #[repr(C)]
    pub(super) struct DirUpdateBatch {
        pub kv_dir: u64,
        pub scale_dir: u64,
        pub count: i32,
        pub pad: i32,
        pub block_idx: [i32; MAX_DIR_UPDATES],
        pub kv_ptr: [u64; MAX_DIR_UPDATES],
        pub scale_ptr: [u64; MAX_DIR_UPDATES],
    }

    #[repr(C)]
    pub(super) struct TierFinishParams {
        pub x: u64,
        pub q_norm: u64,
        pub kv_norm: u64,
        pub k_norm_w: u64,
        pub k_norm_b: u64,
        pub ape: u64,
        pub q_lora: u64,
        pub kv_block_ptrs: u64,
        pub scale_block_ptrs: u64,
        pub kpool: u64,
        pub ring: u64,
        pub scratch: u64,
        pub w_out: u64,
        pub past: u64,
        pub x_ld: i32,
        pub rows: i32,
        pub s: i32,
        pub s_prev: i32,
        pub cap: i32,
        pub max_blocks: i32,
        pub rms_eps: f32,
        pub ln_eps: f32,
        pub w_scale: f32,
        pub kpool_shard_world: i32,
        pub kpool_shard_rank: i32,
    }

    #[repr(C)]
    pub(super) struct TierGatherParams {
        pub kv_block_ptrs: u64,
        pub scale_block_ptrs: u64,
        pub topk_in: u64,
        pub topk_out: u64,
        pub remapped_pools_out: u64,
        pub unique_pools: u64,
        pub unique_count: u64,
        pub compact_past: u64,
        pub compact_latent_i8: u64,
        pub d_past: u64,
        pub used_block_mask: u64,
        pub rows: i32,
        pub width: i32,
        pub token_mode: i32,
        pub s: i32,
        pub s_prev: i32,
        pub max_blocks: i32,
        pub base_pool: i32,
        pub compact_cap: i32,
        pub skip_tail: i32,
        pub gather_pad: i32,
    }

    #[repr(C)]
    pub(super) struct TierSpanParams {
        pub kv_block_ptrs: u64,
        pub scale_block_ptrs: u64,
        pub flat_latent_i8: u64,
        pub d_past: u64,
        pub start: i32,
        pub len: i32,
        pub max_blocks: i32,
        pub flat_cap: i32,
    }

    #[repr(C)]
    pub(super) struct PoolScatterParams {
        pub staged_pools: u64,
        pub pool_cache: u64,
        pub dst_slots: u64,
        pub count: i32,
        pub pool_cap: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct BatchColdSlotDesc {
        pub kv_block_ptrs: u64,
        pub scale_block_ptrs: u64,
        pub max_blocks: i32,
        pub unique_offset: i32,
        pub unique_count: i32,
        pub compact_tok_base: i32,
        pub tail_src_base: i32,
        pub tail_dst_base: i32,
        pub tail_tokens: i32,
        pub tail_work_offset: i32,
    }

    impl BatchColdSlotDesc {
        pub(super) const EMPTY: Self = Self {
            kv_block_ptrs: 0,
            scale_block_ptrs: 0,
            max_blocks: 0,
            unique_offset: 0,
            unique_count: 0,
            compact_tok_base: 0,
            tail_src_base: 0,
            tail_dst_base: 0,
            tail_tokens: 0,
            tail_work_offset: 0,
        };
    }

    #[repr(C)]
    pub(super) struct BatchPoolGatherParams {
        pub pool_cache: u64,
        pub unique_pools: u64,
        pub pool_cache_slots: u64,
        pub compact_latent_i8: u64,
        pub slots: [BatchColdSlotDesc; MAX_BATCH_COLD_SLOTS],
        pub n_slots: i32,
        pub total_unique: i32,
        pub pool_cap: i32,
        pub compact_cap: i32,
        pub total_tail_tokens: i32,
        pub pad0: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_mla_tier_update_dir(
            batch: *const DirUpdateBatch,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_finish(
            params: *const TierFinishParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_finish_verify(
            params: *const TierFinishParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_dedup_remap(
            params: *const TierGatherParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_gather_only(
            params: *const TierGatherParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_gather_remap(
            params: *const TierGatherParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_gather_prefix(
            params: *const TierSpanParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_pack_span(
            params: *const TierSpanParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_unpack_span(
            params: *const TierSpanParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_scatter_pools(
            params: *const PoolScatterParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_tier_gather_from_pool_cache(
            params: *const BatchPoolGatherParams,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(feature = "v100")]
fn aligned_u8_ptr(what: &str, t: &Tensor) -> Result<u64> {
    let p = ptr(t)?;
    if !p.is_multiple_of(VEC_ALIGN_BYTES) {
        candle_core::bail!("glm5 mla tier {what} must be {VEC_ALIGN_BYTES}-byte aligned");
    }
    Ok(p)
}

#[cfg(feature = "v100")]
pub(crate) fn update_block_dir(
    kv_dir: u64,
    scale_dir: u64,
    updates: &[DirEntry],
    cu_stream: i64,
) -> Result<()> {
    for chunk in updates.chunks(MAX_DIR_UPDATES) {
        let mut block_idx = [0i32; MAX_DIR_UPDATES];
        let mut kv_ptr = [0u64; MAX_DIR_UPDATES];
        let mut scale_ptr = [0u64; MAX_DIR_UPDATES];
        for (i, entry) in chunk.iter().enumerate() {
            block_idx[i] = int(entry.block_idx)?;
            kv_ptr[i] = entry.kv_ptr;
            scale_ptr[i] = entry.scale_ptr;
        }
        let batch = ffi::DirUpdateBatch {
            kv_dir,
            scale_dir,
            count: int(chunk.len())?,
            pad: 0,
            block_idx,
            kv_ptr,
            scale_ptr,
        };
        status("tier update dir", unsafe {
            ffi::mistralrs_v100_glm5_mla_tier_update_dir(&batch, cu_stream)
        })?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TierBlockTable {
    pub kv_block_ptrs: u64,
    pub scale_block_ptrs: u64,
    pub max_blocks: usize,
}

#[cfg(feature = "v100")]
fn tier_finish_launch(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    table: TierBlockTable,
    step: Step,
    scratch: Option<&Tensor>,
) -> Result<(Finished, ffi::TierFinishParams)> {
    if step.batch != 1 || step.tokens == 0 || step.total() > cache.capacity() {
        candle_core::bail!(
            "glm5 mla tier step {step:?} exceeds tiered capacity {}",
            cache.capacity()
        );
    }
    let rows = step.rows();
    expect("xp", xp, DType::F16, &[rows, X_WIDTH])?;
    expect("q_norm", w.q_norm, DType::F32, &[Q_LORA])?;
    expect("kv_norm", w.kv_norm, DType::F32, &[KV_DIM])?;
    expect("k_norm_w", w.k_norm_w, DType::F32, &[INDEX_DIM])?;
    expect("k_norm_b", w.k_norm_b, DType::F32, &[INDEX_DIM])?;
    expect("ape", w.ape, DType::F32, &[KPOOL, INDEX_DIM])?;
    let device = xp.device();
    let q_lora = unsafe { Tensor::empty((rows, Q_LORA), DType::F16, device)? };
    let w_idx = unsafe { Tensor::empty((rows, INDEX_HEADS), DType::F32, device)? };
    let params = ffi::TierFinishParams {
        x: ptr(xp)?,
        q_norm: ptr(w.q_norm)?,
        kv_norm: ptr(w.kv_norm)?,
        k_norm_w: ptr(w.k_norm_w)?,
        k_norm_b: ptr(w.k_norm_b)?,
        ape: ptr(w.ape)?,
        q_lora: ptr(&q_lora)?,
        kv_block_ptrs: table.kv_block_ptrs,
        scale_block_ptrs: table.scale_block_ptrs,
        kpool: ptr(cache.kpool())?,
        ring: ptr(cache.ring())?,
        scratch: scratch.map_or(Ok(0), ptr)?,
        w_out: ptr(&w_idx)?,
        past: cache.past_device_ptr(step)?,
        x_ld: int(X_WIDTH)?,
        rows: int(rows)?,
        s: int(step.tokens)?,
        s_prev: int(step.past)?,
        cap: int(cache.capacity())?,
        max_blocks: int(table.max_blocks)?,
        rms_eps: w.rms_eps,
        ln_eps: w.ln_eps,
        w_scale: w.w_scale,
        kpool_shard_world: int(cache.kpool_shard_world())?,
        kpool_shard_rank: int(cache.kpool_shard_rank())?,
    };
    Ok((Finished { q_lora, w_idx }, params))
}

#[cfg(feature = "v100")]
pub(crate) fn finish_tiered(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    table: TierBlockTable,
    step: Step,
) -> Result<Finished> {
    let device = xp.device();
    let scratch = if step.tokens > 1 {
        Some(unsafe { Tensor::empty((step.rows(), RING_ROW), DType::F16, device)? })
    } else {
        None
    };
    let (finished, params) = tier_finish_launch(xp, w, cache, table, step, scratch.as_ref())?;
    status("tier finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_finish(&params, stream(device)?)
    })?;
    Ok(finished)
}

#[cfg(feature = "v100")]
pub(crate) fn finish_verify_tiered(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    table: TierBlockTable,
    step: Step,
) -> Result<Finished> {
    if !cache.verify_pass() || step.batch != 1 || step.tokens > MAX_VERIFY_ROWS {
        candle_core::bail!(
            "glm5 mla tier verify expects batch=1 and tokens <= {MAX_VERIFY_ROWS}, got {step:?}"
        );
    }
    let (finished, params) =
        tier_finish_launch(xp, w, cache, table, step, Some(cache.verify_scratch()))?;
    status("tier verify finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_finish_verify(&params, stream(xp.device())?)
    })?;
    Ok(finished)
}

#[cfg(feature = "v100")]
pub(crate) struct TierGatherScratch<'a> {
    pub remapped_topk: &'a Tensor,
    pub remapped_pools_out: Option<&'a Tensor>,
    pub unique_pools: &'a Tensor,
    pub unique_count: &'a Tensor,
    pub compact_past: &'a Tensor,
    pub compact_latent_i8: &'a Tensor,
    pub used_block_mask: Option<&'a Tensor>,
    pub compact_cap: usize,
}

#[cfg(feature = "v100")]
fn build_gather_params(
    table: TierBlockTable,
    topk_in: &Tensor,
    token_mode: bool,
    step: Step,
    d_past_ptr: u64,
    scratch: &TierGatherScratch<'_>,
    skip_tail: bool,
) -> Result<(ffi::TierGatherParams, BoundedCompactStepLayout)> {
    let rows = step.rows();
    let width = if token_mode { TOPK_TOKENS } else { TOPK_POOLS };
    expect("topk_in", topk_in, DType::I32, &[rows, width])?;
    expect(
        "remapped_topk",
        scratch.remapped_topk,
        DType::I32,
        &[rows, width],
    )?;
    expect("unique_count", scratch.unique_count, DType::I32, &[1])?;
    let remapped_pools_out = match scratch.remapped_pools_out {
        Some(pools) => {
            if !token_mode {
                candle_core::bail!("glm5 mla tier remapped_pools_out requires token_mode");
            }
            expect("remapped_pools_out", pools, DType::I32, &[rows, TOPK_POOLS])?;
            ptr(pools)?
        }
        None => 0,
    };
    let used_block_mask = match scratch.used_block_mask {
        Some(mask) => {
            expect("used_block_mask", mask, DType::U32, &[BLOCK_MASK_WORDS])?;
            ptr(mask)?
        }
        None => 0,
    };
    let max_pools = table.max_blocks * POOLS_PER_BLOCK;
    let bounded = compact_step_layout_bounded(
        rows,
        max_pools,
        step.past,
        step.tokens,
        scratch.compact_cap,
        d_past_ptr != 0,
    )
    .ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "glm5 mla tier compact capacity {} cannot hold step {step:?}",
            scratch.compact_cap
        ))
    })?;
    let params = ffi::TierGatherParams {
        kv_block_ptrs: table.kv_block_ptrs,
        scale_block_ptrs: table.scale_block_ptrs,
        topk_in: ptr(topk_in)?,
        topk_out: ptr(scratch.remapped_topk)?,
        remapped_pools_out,
        unique_pools: ptr(scratch.unique_pools)?,
        unique_count: ptr(scratch.unique_count)?,
        compact_past: ptr(scratch.compact_past)?,
        compact_latent_i8: aligned_u8_ptr("compact_latent_i8", scratch.compact_latent_i8)?,
        d_past: d_past_ptr,
        used_block_mask,
        rows: int(rows)?,
        width: int(width)?,
        token_mode: i32::from(token_mode),
        s: int(step.tokens)?,
        s_prev: int(step.past)?,
        max_blocks: int(table.max_blocks)?,
        base_pool: int(bounded.layout.base_pool)?,
        compact_cap: int(scratch.compact_cap)?,
        skip_tail: i32::from(skip_tail),
        gather_pad: 0,
    };
    Ok((params, bounded))
}

#[cfg(feature = "v100")]
pub(crate) fn union_gather_remap(
    table: TierBlockTable,
    topk_in: &Tensor,
    token_mode: bool,
    step: Step,
    d_past_ptr: u64,
    scratch: &TierGatherScratch<'_>,
    device: &Device,
) -> Result<BoundedCompactStepLayout> {
    let (params, bounded) =
        build_gather_params(table, topk_in, token_mode, step, d_past_ptr, scratch, false)?;
    status("tier gather remap", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_gather_remap(&params, stream(device)?)
    })?;
    Ok(bounded)
}

#[cfg(feature = "v100")]
pub(crate) fn dedup_remap_only(
    table: TierBlockTable,
    topk_in: &Tensor,
    token_mode: bool,
    step: Step,
    d_past_ptr: u64,
    scratch: &TierGatherScratch<'_>,
    device: &Device,
) -> Result<BoundedCompactStepLayout> {
    let (params, bounded) =
        build_gather_params(table, topk_in, token_mode, step, d_past_ptr, scratch, false)?;
    status("tier dedup remap", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_dedup_remap(&params, stream(device)?)
    })?;
    Ok(bounded)
}

#[cfg(feature = "v100")]
pub(crate) fn gather_compact_only(
    table: TierBlockTable,
    topk_in: &Tensor,
    token_mode: bool,
    step: Step,
    d_past_ptr: u64,
    scratch: &TierGatherScratch<'_>,
    skip_tail: bool,
    device: &Device,
) -> Result<()> {
    let (params, _) = build_gather_params(
        table, topk_in, token_mode, step, d_past_ptr, scratch, skip_tail,
    )?;
    status("tier gather only", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_gather_only(&params, stream(device)?)
    })
}

#[cfg(feature = "v100")]
pub(crate) fn gather_dense_prefix(
    table: TierBlockTable,
    step: Step,
    d_past_ptr: u64,
    compact_latent_i8: &Tensor,
    compact_cap: usize,
    device: &Device,
) -> Result<()> {
    if step.total() > compact_cap {
        candle_core::bail!(
            "glm5 mla tier dense prefix {} exceeds compact capacity {compact_cap}",
            step.total()
        );
    }
    let params = ffi::TierSpanParams {
        kv_block_ptrs: table.kv_block_ptrs,
        scale_block_ptrs: table.scale_block_ptrs,
        flat_latent_i8: aligned_u8_ptr("compact_latent_i8", compact_latent_i8)?,
        d_past: d_past_ptr,
        start: int(step.past)?,
        len: int(step.tokens)?,
        max_blocks: int(table.max_blocks)?,
        flat_cap: int(compact_cap)?,
    };
    status("tier gather prefix", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_gather_prefix(&params, stream(device)?)
    })
}

#[cfg(feature = "v100")]
pub(crate) fn pack_span_into(
    table: TierBlockTable,
    start: usize,
    len: usize,
    out: &Tensor,
    device: &Device,
) -> Result<()> {
    expect("span out", out, DType::U8, &[1, len, LATENT_I8_ROW_BYTES])?;
    let params = ffi::TierSpanParams {
        kv_block_ptrs: table.kv_block_ptrs,
        scale_block_ptrs: table.scale_block_ptrs,
        flat_latent_i8: aligned_u8_ptr("span out", out)?,
        d_past: 0,
        start: int(start)?,
        len: int(len)?,
        max_blocks: int(table.max_blocks)?,
        flat_cap: int(len)?,
    };
    status("tier pack span", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_pack_span(&params, stream(device)?)
    })
}

#[cfg(feature = "v100")]
pub(crate) fn pack_span(
    table: TierBlockTable,
    start: usize,
    len: usize,
    device: &Device,
) -> Result<Tensor> {
    let out = unsafe { Tensor::empty((1, len, LATENT_I8_ROW_BYTES), DType::U8, device)? };
    pack_span_into(table, start, len, &out, device)?;
    Ok(out)
}

#[cfg(feature = "v100")]
pub(crate) fn unpack_span(
    table: TierBlockTable,
    offset: usize,
    flat_latent_i8: &Tensor,
    len: usize,
    device: &Device,
) -> Result<()> {
    expect(
        "flat_latent_i8",
        flat_latent_i8,
        DType::U8,
        &[1, len, LATENT_I8_ROW_BYTES],
    )?;
    let params = ffi::TierSpanParams {
        kv_block_ptrs: table.kv_block_ptrs,
        scale_block_ptrs: table.scale_block_ptrs,
        flat_latent_i8: aligned_u8_ptr("flat_latent_i8", flat_latent_i8)?,
        d_past: 0,
        start: int(offset)?,
        len: int(len)?,
        max_blocks: int(table.max_blocks)?,
        flat_cap: int(len)?,
    };
    status("tier unpack span", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_unpack_span(&params, stream(device)?)
    })
}

#[cfg(feature = "v100")]
pub(crate) fn scatter_staged_pools(
    staged_pools_ptr: u64,
    pool_cache_ptr: u64,
    dst_slots_ptr: u64,
    count: usize,
    pool_cap: usize,
    cu_stream: i64,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let params = ffi::PoolScatterParams {
        staged_pools: staged_pools_ptr,
        pool_cache: pool_cache_ptr,
        dst_slots: dst_slots_ptr,
        count: int(count)?,
        pool_cap: int(pool_cap)?,
    };
    status("tier scatter pools", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_scatter_pools(&params, cu_stream)
    })
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchColdSlotGather {
    pub table: TierBlockTable,
    pub unique_offset: usize,
    pub unique_count: usize,
    pub compact_tok_base: usize,
    pub tail_src_base: usize,
    pub tail_dst_base: usize,
    pub tail_tokens: usize,
    pub tail_work_offset: usize,
}

#[cfg(feature = "v100")]
pub(crate) struct BatchPoolGatherArgs<'a> {
    pub pool_cache_ptr: u64,
    pub pool_cap: usize,
    pub unique_pools_ptr: u64,
    pub pool_cache_slots_ptr: u64,
    pub total_unique: usize,
    pub compact_latent_i8: &'a Tensor,
    pub compact_cap: usize,
    pub slots: &'a [BatchColdSlotGather],
    pub total_tail_tokens: usize,
}

#[cfg(feature = "v100")]
pub(crate) fn gather_compact_from_pool_cache(
    args: &BatchPoolGatherArgs<'_>,
    device: &Device,
) -> Result<()> {
    if args.slots.is_empty() || args.slots.len() > MAX_BATCH_COLD_SLOTS {
        candle_core::bail!(
            "glm5 mla tier batch pool gather takes 1..={MAX_BATCH_COLD_SLOTS} slots, got {}",
            args.slots.len()
        );
    }
    let mut slots = [ffi::BatchColdSlotDesc::EMPTY; MAX_BATCH_COLD_SLOTS];
    for (i, sl) in args.slots.iter().enumerate() {
        slots[i] = ffi::BatchColdSlotDesc {
            kv_block_ptrs: sl.table.kv_block_ptrs,
            scale_block_ptrs: sl.table.scale_block_ptrs,
            max_blocks: int(sl.table.max_blocks)?,
            unique_offset: int(sl.unique_offset)?,
            unique_count: int(sl.unique_count)?,
            compact_tok_base: int(sl.compact_tok_base)?,
            tail_src_base: int(sl.tail_src_base)?,
            tail_dst_base: int(sl.tail_dst_base)?,
            tail_tokens: int(sl.tail_tokens)?,
            tail_work_offset: int(sl.tail_work_offset)?,
        };
    }
    let params = ffi::BatchPoolGatherParams {
        pool_cache: args.pool_cache_ptr,
        unique_pools: args.unique_pools_ptr,
        pool_cache_slots: args.pool_cache_slots_ptr,
        compact_latent_i8: aligned_u8_ptr("compact_latent_i8", args.compact_latent_i8)?,
        slots,
        n_slots: int(args.slots.len())?,
        total_unique: int(args.total_unique)?,
        pool_cap: int(args.pool_cap)?,
        compact_cap: int(args.compact_cap)?,
        total_tail_tokens: int(args.total_tail_tokens)?,
        pad0: 0,
    };
    status("tier batch pool gather", unsafe {
        ffi::mistralrs_v100_glm5_mla_tier_gather_from_pool_cache(&params, stream(device)?)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *state
    }

    #[test]
    fn bitset_32kb_handles_full_1m_token_pool_space_and_boundaries() {
        assert_eq!(BITSET_BYTES, 32_768);
        assert_eq!(MAX_TIER_POOLS, 262_144);
        assert_eq!(MAX_TIER_POOLS * KPOOL, 1_048_576);

        let mut engine = BitsetUnionEngine::new();
        let rows = 4usize;
        let mut sel = vec![-1i32; rows * TOPK_POOLS];
        // Exercise pool 0, word boundaries (31, 32), thread boundaries (255, 256), and max pool 262,143.
        let special = [
            0i32, 1, 31, 32, 255, 256, 511, 512, 131_071, 131_072, 262_142, 262_143,
        ];
        for (i, &p) in special.iter().enumerate() {
            sel[i] = p;
            sel[TOPK_POOLS + i] = p;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for r in 2..rows {
            let mut row_pools = Vec::with_capacity(TOPK_POOLS);
            while row_pools.len() < TOPK_POOLS {
                let cand = (lcg_next(&mut seed) >> 32) as usize % MAX_TIER_POOLS;
                if !row_pools.contains(&(cand as i32)) {
                    row_pools.push(cand as i32);
                }
            }
            row_pools.sort_unstable();
            sel[r * TOPK_POOLS..(r + 1) * TOPK_POOLS].copy_from_slice(&row_pools);
        }

        let out = engine.dedup_and_remap_pools(&sel, rows, TOPK_POOLS, MAX_TIER_POOLS);
        for w in out.unique_pools.windows(2) {
            assert!(w[0] < w[1], "unique_pools must be strictly ascending");
        }
        assert_eq!(out.unique_pools[0], 0);
        assert_eq!(*out.unique_pools.last().unwrap(), 262_143);

        for r in 0..rows {
            let mut prev = -1i32;
            for c in 0..TOPK_POOLS {
                let orig = sel[r * TOPK_POOLS + c];
                let remapped = out.remapped[r * TOPK_POOLS + c];
                if orig < 0 {
                    assert_eq!(remapped, -1);
                } else {
                    assert!(remapped >= 0);
                    assert_eq!(out.unique_pools[remapped as usize], orig);
                    if c > 0 && sel[r * TOPK_POOLS + c - 1] >= 0 {
                        assert!(remapped > prev);
                    }
                    prev = remapped;
                }
            }
        }
    }

    #[test]
    fn token_mode_2048_dedup_and_remap_covers_decode_verify_and_256_row_prefill_subtile() {
        let mut engine = BitsetUnionEngine::new();
        let max_pools = MAX_TIER_POOLS;
        for &rows in &[1usize, 8, 16, 256] {
            let mut seed = 0x517c_c1b7_2722_0a95u64 ^ (rows as u64);
            let mut topk_tokens = vec![-1i32; rows * TOPK_TOKENS];
            for r in 0..rows {
                // Mix shared sink/hot pools with scattered cold pools across 1M context, plus shuffled intra-pool offsets.
                for p_slot in 0..TOPK_POOLS {
                    let pool = if p_slot < 64 {
                        p_slot
                    } else if p_slot < 192 {
                        max_pools - 256 + (p_slot - 64)
                    } else {
                        256 + ((lcg_next(&mut seed) >> 20) as usize % (max_pools - 512))
                    };
                    let perm = (lcg_next(&mut seed) & 3) as usize;
                    for j in 0..KPOOL {
                        let intra = (j + perm) & 3;
                        topk_tokens[r * TOPK_TOKENS + p_slot * KPOOL + j] =
                            (pool * KPOOL + intra) as i32;
                    }
                }
                // Pad a few entries on the last row with -1 to verify sentinel preservation.
                if r + 1 == rows {
                    for tail_pad in 2040..TOPK_TOKENS {
                        topk_tokens[r * TOPK_TOKENS + tail_pad] = -1;
                    }
                }
            }

            let res = engine.dedup_and_remap_tokens(&topk_tokens, rows, TOPK_TOKENS, max_pools);
            assert!(res.unique_pools.len() <= rows * TOPK_POOLS);
            for w in res.unique_pools.windows(2) {
                assert!(w[0] < w[1]);
            }

            for idx in 0..topk_tokens.len() {
                let orig = topk_tokens[idx];
                let mapped = res.remapped[idx];
                if orig < 0 {
                    assert_eq!(mapped, -1);
                } else {
                    let orig_u = orig as usize;
                    let mapped_u = mapped as usize;
                    let compact_pool = mapped_u >> 2;
                    assert_eq!(mapped_u & 3, orig_u & 3);
                    assert_eq!(res.unique_pools[compact_pool] as usize, orig_u >> 2);
                }
            }

            let pools_out = res
                .remapped_pools
                .as_ref()
                .expect("token mode emits direct remapped pools");
            assert_eq!(pools_out.len(), rows * TOPK_POOLS);
            for r in 0..rows {
                for p_slot in 0..TOPK_POOLS {
                    let first_tok = res.remapped[r * TOPK_TOKENS + p_slot * KPOOL];
                    let expected = if first_tok < 0 { -1 } else { first_tok >> 2 };
                    let legacy_floor = ((first_tok as f32) * 0.25).floor() as i32;
                    assert_eq!(pools_out[r * TOPK_POOLS + p_slot], expected);
                    assert_eq!(pools_out[r * TOPK_POOLS + p_slot], legacy_floor);
                }
            }
        }
    }

    #[test]
    fn bounded_compact_layout_caps_base_pool_and_flags_overflow() {
        let cap_pools = 46_080usize;
        let compact_cap = cap_pools * KPOOL + 3 + 256;

        // 256 rows at 128K context: visible pools (32,832) <= cap_pools, so no overflow possible.
        let mid =
            compact_step_layout_bounded(256, MAX_TIER_POOLS, 131_072, 256, compact_cap, false)
                .expect("128K context fits cleanly");
        assert!(!mid.may_overflow);
        assert_eq!(mid.worst_pools, (131_072 + 256) / KPOOL);
        assert_eq!(mid.layout.base_pool, mid.worst_pools);
        assert!(mid.layout.required_cap <= compact_cap);

        // 256 rows at 512K context: worst pools (128,064) > cap_pools, so base_pool clamps and flags overflow.
        let long =
            compact_step_layout_bounded(256, MAX_TIER_POOLS, 512_000, 256, compact_cap, false)
                .expect("512K context clamps base_pool to workspace capacity");
        assert!(long.may_overflow);
        assert_eq!(long.layout.base_pool, cap_pools);
        assert!(long.layout.required_cap <= compact_cap);

        // 64-row fallback subtile at 1M context never overflows.
        let fallback =
            compact_step_layout_bounded(64, MAX_TIER_POOLS, 1_000_000, 64, compact_cap, false)
                .expect("64-row fallback fits without overflow");
        assert!(!fallback.may_overflow);
        assert_eq!(fallback.layout.base_pool, 64 * TOPK_POOLS);
        assert!(fallback.layout.required_cap <= compact_cap);

        // Device-past decode/verify rejects any step that could overflow.
        assert!(
            compact_step_layout_bounded(16, MAX_TIER_POOLS, 512_000, 16, compact_cap, true)
                .is_some()
        );
        assert!(
            compact_step_layout_bounded(256, MAX_TIER_POOLS, 512_000, 256, compact_cap, true)
                .is_none()
        );
    }

    #[test]
    fn compact_gather_and_tail_layout_match_flat_entry_tokens_for_all_alignments() {
        let num_blocks = 5usize;
        let total_cap = num_blocks * BLOCK_TOKENS;
        let mut flat = vec![0u8; total_cap * LATENT_I8_ROW_BYTES];
        let mut kv_storage = vec![vec![0u8; BLOCK_KV_BYTES]; num_blocks];
        let mut sc_storage = vec![vec![0u8; BLOCK_SCALE_BYTES]; num_blocks];

        for tok in 0..total_cap {
            let blk = tok >> BLOCK_SHIFT;
            let off = tok & BLOCK_MASK;
            for d in 0..KV_DIM {
                let v = ((tok * 131 + d * 17 + 7) & 0xff) as u8;
                flat[tok * LATENT_I8_ROW_BYTES + d] = v;
                kv_storage[blk][off * KV_DIM + d] = v;
            }
            for g in 0..LATENT_SCALE_BYTES {
                let s_byte = ((tok * 29 + g * 5 + 3) & 0xff) as u8;
                flat[tok * LATENT_I8_ROW_BYTES + KV_DIM + g] = s_byte;
                sc_storage[blk][off * LATENT_SCALE_BYTES + g] = s_byte;
            }
        }

        let kv_refs: Vec<&[u8]> = kv_storage.iter().map(Vec::as_slice).collect();
        let sc_refs: Vec<&[u8]> = sc_storage.iter().map(Vec::as_slice).collect();
        let mut engine = BitsetUnionEngine::new();

        // Test every (past % 4) alignment and block-straddling verify/prefill steps past 2052.
        for true_past in [2052usize, 2053, 2054, 2055, 3070, 3071, 3072, 3073] {
            for s in [1usize, 4, 7, 8] {
                let mut seed = (true_past as u64) * 97 + (s as u64);
                let mut sel = vec![-1i32; s * TOPK_POOLS];
                for r in 0..s {
                    let vis_pools = (true_past + r + 1) / KPOOL;
                    let mut chosen = Vec::with_capacity(TOPK_POOLS);
                    while chosen.len() < TOPK_POOLS {
                        let p = (lcg_next(&mut seed) >> 24) as usize % vis_pools;
                        if !chosen.contains(&(p as i32)) {
                            chosen.push(p as i32);
                        }
                    }
                    chosen.sort_unstable();
                    sel[r * TOPK_POOLS..(r + 1) * TOPK_POOLS].copy_from_slice(&chosen);
                }

                let remap =
                    engine.dedup_and_remap_pools(&sel, s, TOPK_POOLS, num_blocks * POOLS_PER_BLOCK);
                let (compact, layout) =
                    gather_compact_cpu(&kv_refs, &sc_refs, &remap.unique_pools, s, true_past, s);

                // Mirror glm5_mla.cu row_info + entry_token on both flat and compact!
                for r in 0..s {
                    let flat_pos = true_past + r;
                    let flat_npools = (flat_pos + 1) / KPOOL;
                    let flat_hist = flat_npools.min(TOPK_POOLS) * KPOOL;
                    let flat_tail_start = flat_npools * KPOOL;
                    let flat_entries = flat_hist + flat_pos + 1 - flat_tail_start;

                    let comp_pos = layout.compact_s_prev + r;
                    let comp_npools = (comp_pos + 1) / KPOOL;
                    let comp_hist = comp_npools.min(TOPK_POOLS) * KPOOL;
                    let comp_tail_start = comp_npools * KPOOL;
                    let comp_entries = comp_hist + comp_pos + 1 - comp_tail_start;

                    assert_eq!(comp_hist, flat_hist);
                    assert_eq!(comp_entries, flat_entries);

                    for e in 0..flat_entries {
                        let flat_tok = if e < flat_hist {
                            let p = sel[r * TOPK_POOLS + e / KPOOL];
                            assert!(p >= 0);
                            p as usize * KPOOL + e % KPOOL
                        } else {
                            flat_tail_start + (e - flat_hist)
                        };

                        let comp_tok = if e < comp_hist {
                            let p = remap.remapped[r * TOPK_POOLS + e / KPOOL];
                            assert!(p >= 0);
                            p as usize * KPOOL + e % KPOOL
                        } else {
                            comp_tail_start + (e - comp_hist)
                        };

                        let flat_row = &flat
                            [flat_tok * LATENT_I8_ROW_BYTES..(flat_tok + 1) * LATENT_I8_ROW_BYTES];
                        let comp_row = &compact
                            [comp_tok * LATENT_I8_ROW_BYTES..(comp_tok + 1) * LATENT_I8_ROW_BYTES];
                        assert_eq!(
                            comp_row, flat_row,
                            "mismatch at past={true_past} s={s} r={r} e={e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn u16_row_shares_uses_active_tokens_on_large_capacity() {
        for &cap in &[524_288usize, 1_048_576usize] {
            assert!(can_pack_row_shares_u16_for_tokens(32_768, cap));
            assert!(can_pack_row_shares_u16_for_tokens(262_136, cap));
            assert!(can_pack_row_shares_u16_for_tokens(262_139, cap));
            assert!(!can_pack_row_shares_u16_for_tokens(262_140, cap));
            assert!(!can_pack_row_shares_u16_for_tokens(524_288, cap));
        }
        assert!(can_pack_row_shares_u16_for_tokens(500_000, 262_136));
    }

    #[test]
    fn multi_verify_index_group_clamps_and_used_block_mask_tracks_blocks() {
        assert_eq!(multi_verify_index_group(&[]), 1);
        assert_eq!(multi_verify_index_group(&[1; 8]), 1);
        assert_eq!(multi_verify_index_group(&[8; 8]), 8);
        assert_eq!(multi_verify_index_group(&[1, 5, 3]), 5);
        assert_eq!(
            multi_verify_index_group(&[16, 4]),
            MULTI_VERIFY_INDEX_MAX_GROUP
        );

        let mut engine = BitsetUnionEngine::new();
        let mut sel = vec![-1i32; 2 * TOPK_POOLS];
        // Touch block 0 (pool 0), block 3 (pool 3*256 + 17), and block 35 (pool 35*256 + 255).
        sel[0] = 0;
        sel[1] = (3 * POOLS_PER_BLOCK + 17) as i32;
        sel[TOPK_POOLS] = (35 * POOLS_PER_BLOCK + 255) as i32;
        let out = engine.dedup_and_remap_pools(&sel, 2, TOPK_POOLS, 64 * POOLS_PER_BLOCK);
        assert_eq!(out.unique_pools.len(), 3);
        let mask = engine.used_block_mask();
        assert_eq!(mask[0], (1u32 << 0) | (1u32 << 3));
        assert_eq!(mask[1], 1u32 << (35 - 32));
        for &w in &mask[2..] {
            assert_eq!(w, 0);
        }
    }

    #[test]
    fn pool_granular_constants_and_pack_roundtrip() {
        assert_eq!(POOL_KV_BYTES, 2048);
        assert_eq!(POOL_SCALE_BYTES, 64);
        assert_eq!(POOL_TOTAL_BYTES, 2112);
        assert_eq!(MAX_BATCH_COLD_SLOTS, 16);
        assert_eq!(POOL_TOTAL_BYTES * POOLS_PER_BLOCK, BLOCK_TOTAL_BYTES);

        let mut block = vec![0u8; BLOCK_TOTAL_BYTES];
        for (i, b) in block.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) + 13) & 0xff) as u8;
        }
        let mut pool_buf = vec![0u8; POOL_TOTAL_BYTES];
        pack_pool_from_block_cpu(&block, 19, &mut pool_buf);
        assert_eq!(
            &pool_buf[..POOL_KV_BYTES],
            &block[19 * POOL_KV_BYTES..20 * POOL_KV_BYTES]
        );
        assert_eq!(
            &pool_buf[POOL_KV_BYTES..],
            &block[BLOCK_KV_BYTES + 19 * POOL_SCALE_BYTES..BLOCK_KV_BYTES + 20 * POOL_SCALE_BYTES]
        );
    }
}
