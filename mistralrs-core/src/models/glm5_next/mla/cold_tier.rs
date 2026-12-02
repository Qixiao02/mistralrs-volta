//! Sliding active I8G64 latent KV tiering across V100 HBM (sink + hot ring) and NUMA-local DEVICEMAP Host-RAM.

use std::collections::VecDeque;

use candle_core::{Device, Result};

use crate::models::glm5_next::config::Glm5NextKvFormat;
#[cfg(any(feature = "v100", test))]
use crate::v100::glm5_mla_tier::BLOCK_KV_BYTES;
#[cfg(feature = "v100")]
use crate::v100::glm5_mla_tier::BLOCK_MASK_WORDS;
use crate::v100::glm5_mla_tier::{
    BLOCK_TOKENS, BLOCK_TOTAL_BYTES, COMPACT_MIN_BASE_POOL, KPOOL, LATENT_I8_ROW_BYTES,
    MAX_TIER_POOLS, TOPK_POOLS, TOPK_TOKENS,
};

#[cfg(feature = "v100")]
use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Condvar, Mutex, OnceLock, Weak,
    },
};

#[cfg(feature = "v100")]
use candle_core::{
    cuda_backend::cudarc::driver::{result, sys, CudaContext},
    DType, DeviceLocation, IndexOp, Tensor,
};

#[cfg(feature = "v100")]
use crate::v100::{
    glm5_mla::{self as kernels, AttnRows, FinishWeights, Finished, LatentCache, Step},
    glm5_mla_tier::{
        self as tier_kernels, BoundedCompactStepLayout, DirEntry, TierBlockTable,
        TierGatherScratch, SPARSE_GATHER_MIN_PAST,
    },
};

pub const HOT_KV_TOKENS_ENV: &str = "GLM5_ACTIVE_HOT_KV_TOKENS";
pub const COLD_RAM_MIB_ENV: &str = "GLM5_ACTIVE_COLD_RAM_MIB";
pub const MAX_HOT_SEQS_ENV: &str = "GLM5_ACTIVE_MAX_HOT_SEQS";
pub const PREFILL_SUBTILE_ENV: &str = "GLM5_COLD_PREFILL_SUBTILE";
pub const COLD_STAGE_DMA_ENV: &str = "GLM5_COLD_STAGE_DMA";
pub const COLD_STAGE_CACHE_MIB_ENV: &str = "GLM5_COLD_STAGE_CACHE_MIB";
pub const COLD_PREWARM_SLABS_ENV: &str = "GLM5_COLD_PREWARM_SLABS";
pub const DEFAULT_HOT_GPU_TOKENS: usize = 65_536;
pub const MIN_HOT_GPU_TOKENS: usize = 8 * BLOCK_TOKENS;
pub const AUTO_TIER_MIN_CAPACITY_TOKENS: usize = 270_336;
pub const DEFAULT_TIERED_MAX_HOT_SEQS: usize = 8;
pub const DEFAULT_COLD_RAM_AUTO_DIVISOR: u64 = 4;
pub const DEFAULT_COLD_RAM_FALLBACK_MIB: usize = 8_192;
pub const DEFAULT_STANDALONE_TP_FALLBACK: usize = 8;
pub const DEFAULT_COLD_STAGE_CACHE_MIB: usize = 48;
pub const MIN_COLD_STAGE_CACHE_MIB: usize = 8;
pub const MAX_COLD_STAGE_CACHE_MIB: usize = 128;
pub const DEFAULT_COLD_PREWARM_SLABS: usize = 2;
pub const MAX_COLD_PREWARM_SLABS: usize = 16;
pub const PREWARM_APPROACH_NUM: usize = 3;
pub const PREWARM_APPROACH_DEN: usize = 4;
pub const HOT_POOL_SLAB_BLOCKS: usize = 32;
#[cfg(feature = "v100")]
const STAGE_READBACK_WORDS: usize = BLOCK_MASK_WORDS + 1;
pub const KPOOL_BYTES_PER_TOKEN_PER_LAYER: usize = 64;
pub const COLD_BYTES_PER_TOKEN_PER_LAYER: usize = LATENT_I8_ROW_BYTES;
// Fixed buffers per LatentCache::new_kpool_only (latent[1,1,528] + ring[1,4,256]*2B + verify[16,256]*2B).
pub const TIERED_SEQ_FIXED_BYTES_PER_LAYER: usize = LATENT_I8_ROW_BYTES + 2_048 + 8_192;
// Rounded ceiling over CompactWorkspace (~96.44 MiB at 256 rows, ~99.07 MiB at 512 rows), shared once per GPU.
pub const SHARED_COMPACT_WORKSPACE_RESERVE_BYTES: usize = 100 * 1024 * 1024;
const MIB_BYTES: usize = 1 << 20;
pub const SINK_BLOCKS: usize = 1;
pub const SINK_TOKENS: usize = SINK_BLOCKS * BLOCK_TOKENS;
pub const EVICT_LOOKAHEAD_BLOCKS: usize = 2;
pub const TREE_HOT_HEADROOM_BLOCKS: usize = 2;

pub const COLD_FRAME_BYTES: usize = 2 << 20;
pub const BLOCKS_PER_COLD_FRAME: usize = COLD_FRAME_BYTES / BLOCK_TOTAL_BYTES;
pub const FRAMES_PER_SUPER_SLAB: usize = 32;
pub const SUPER_SLAB_BYTES: usize = FRAMES_PER_SUPER_SLAB * COLD_FRAME_BYTES;
pub const BLOCKS_PER_SUPER_SLAB: usize = FRAMES_PER_SUPER_SLAB * BLOCKS_PER_COLD_FRAME;

pub const MIN_PREFILL_SUBTILE_ROWS: usize = 64;
pub const DEFAULT_PREFILL_SUBTILE_ROWS: usize = 256;
pub const MAX_PREFILL_SUBTILE_ROWS: usize = 512;
pub const PREFILL_SUBTILE_ALIGN: usize = 16;
// Caps compact_latent_i8 below 94 MiB while holding up to 46,080 unique pools (~180K tokens) per subtile.
pub const COMPACT_MAX_UNIQUE_POOLS: usize = 90 * TOPK_POOLS;
pub const SUBTILE_COUNT_CAP: usize = 256;
#[cfg(feature = "v100")]
const PAGE_FAULT_STRIDE_BYTES: usize = 4096;

pub const fn compact_workspace_max_pools(subtile_rows: usize) -> usize {
    let worst = subtile_rows.saturating_mul(TOPK_POOLS);
    let capped = if worst > COMPACT_MAX_UNIQUE_POOLS {
        COMPACT_MAX_UNIQUE_POOLS
    } else {
        worst
    };
    if capped < COMPACT_MIN_BASE_POOL {
        COMPACT_MIN_BASE_POOL
    } else {
        capped
    }
}

pub const fn compact_workspace_tokens(subtile_rows: usize) -> usize {
    let max_pools = compact_workspace_max_pools(subtile_rows);
    let max_tail = (KPOOL - 1) + subtile_rows;
    max_pools * KPOOL + max_tail
}

pub const fn compact_workspace_bytes(subtile_rows: usize) -> usize {
    let compact_cap = compact_workspace_tokens(subtile_rows);
    let latent_bytes = compact_cap * LATENT_I8_ROW_BYTES;
    let remapped_pools_bytes = subtile_rows * TOPK_POOLS * std::mem::size_of::<i32>();
    let remapped_tokens_bytes = subtile_rows * TOPK_TOKENS * std::mem::size_of::<i32>();
    let unique_pools_bytes = MAX_TIER_POOLS * std::mem::size_of::<i32>();
    let scalar_bytes = (1 + SUBTILE_COUNT_CAP) * std::mem::size_of::<i32>();
    latent_bytes + remapped_pools_bytes + remapped_tokens_bytes + unique_pools_bytes + scalar_bytes
}

pub const fn next_fallback_subtile_rows(current: usize) -> usize {
    let half = current / 2;
    let aligned = (half / PREFILL_SUBTILE_ALIGN) * PREFILL_SUBTILE_ALIGN;
    if aligned < MIN_PREFILL_SUBTILE_ROWS {
        MIN_PREFILL_SUBTILE_ROWS
    } else {
        aligned
    }
}

const _: () = assert!(BLOCKS_PER_COLD_FRAME == 3);
const _: () = assert!(BLOCK_TOTAL_BYTES.is_multiple_of(16));
const _: () = assert!(MIN_PREFILL_SUBTILE_ROWS.is_multiple_of(PREFILL_SUBTILE_ALIGN));
const _: () = assert!(DEFAULT_PREFILL_SUBTILE_ROWS.is_multiple_of(PREFILL_SUBTILE_ALIGN));
const _: () = assert!(MAX_PREFILL_SUBTILE_ROWS.is_multiple_of(PREFILL_SUBTILE_ALIGN));
const _: () = assert!(PREFILL_SUBTILE_ALIGN.is_multiple_of(KPOOL));
const _: () = assert!(COMPACT_MAX_UNIQUE_POOLS >= MIN_PREFILL_SUBTILE_ROWS * TOPK_POOLS);
const _: () = assert!(COMPACT_MAX_UNIQUE_POOLS <= MAX_TIER_POOLS);
const _: () = assert!(
    compact_workspace_bytes(MAX_PREFILL_SUBTILE_ROWS) <= SHARED_COMPACT_WORKSPACE_RESERVE_BYTES
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotWindowPolicy {
    Auto,
    Disabled,
    Tokens(usize),
}

impl HotWindowPolicy {
    pub fn from_env() -> Self {
        Self::parse(std::env::var(HOT_KV_TOKENS_ENV).ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Auto;
        };
        if s == "0"
            || s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("none")
        {
            return Self::Disabled;
        }
        match s.parse::<usize>() {
            Ok(tokens) if tokens > 0 => Self::Tokens(tokens),
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredPoolSpec {
    pub sink_blocks: usize,
    pub hot_window_blocks: usize,
    pub ring_slots: usize,
    pub hot_gpu_tokens: usize,
    pub hot_ring_bytes_per_layer: usize,
    pub kpool_bytes_per_token_per_layer: usize,
    pub cold_bytes_per_token_per_layer: usize,
    pub fixed_seq_bytes_per_layer: usize,
    pub shared_compact_workspace_bytes: usize,
}

// Explicit hot-window overrides opt the startup pool into kpool-in-HBM + host-RAM slab sizing.
pub fn tiered_pool_config(
    format: Glm5NextKvFormat,
    dcp_size: usize,
    policy: HotWindowPolicy,
) -> Option<TieredPoolSpec> {
    if format != Glm5NextKvFormat::I8G64 || dcp_size != 1 {
        return None;
    }
    let hot_tokens = match policy {
        HotWindowPolicy::Tokens(req) => req.max(MIN_HOT_GPU_TOKENS),
        HotWindowPolicy::Auto | HotWindowPolicy::Disabled => return None,
    };
    let hot_window_blocks = hot_tokens.div_ceil(BLOCK_TOKENS);
    let ring_slots = hot_window_blocks + EVICT_LOOKAHEAD_BLOCKS;
    Some(TieredPoolSpec {
        sink_blocks: SINK_BLOCKS,
        hot_window_blocks,
        ring_slots,
        hot_gpu_tokens: (SINK_BLOCKS + hot_window_blocks) * BLOCK_TOKENS,
        hot_ring_bytes_per_layer: (SINK_BLOCKS + ring_slots) * BLOCK_TOTAL_BYTES,
        kpool_bytes_per_token_per_layer: KPOOL_BYTES_PER_TOKEN_PER_LAYER,
        cold_bytes_per_token_per_layer: COLD_BYTES_PER_TOKEN_PER_LAYER,
        fixed_seq_bytes_per_layer: TIERED_SEQ_FIXED_BYTES_PER_LAYER,
        shared_compact_workspace_bytes: SHARED_COMPACT_WORKSPACE_RESERVE_BYTES,
    })
}

pub fn resolve_max_hot_seqs_from(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_TIERED_MAX_HOT_SEQS)
}

pub fn resolve_max_hot_seqs() -> usize {
    resolve_max_hot_seqs_from(std::env::var(MAX_HOT_SEQS_ENV).ok().as_deref())
}

pub fn resolve_prefill_subtile_rows_from(raw: Option<&str>) -> usize {
    let Some(v) = raw
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    else {
        return DEFAULT_PREFILL_SUBTILE_ROWS;
    };
    let clamped = v.clamp(MIN_PREFILL_SUBTILE_ROWS, MAX_PREFILL_SUBTILE_ROWS);
    (clamped / PREFILL_SUBTILE_ALIGN) * PREFILL_SUBTILE_ALIGN
}

pub fn resolve_prefill_subtile_rows() -> usize {
    resolve_prefill_subtile_rows_from(std::env::var(PREFILL_SUBTILE_ENV).ok().as_deref())
}

pub fn resolve_cold_ram_budget_bytes_from(
    raw: Option<&str>,
    tp_size: usize,
    mem_available_bytes: Option<u64>,
) -> usize {
    if let Some(mib) = raw
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return mib.saturating_mul(MIB_BYTES);
    }
    let ranks = tp_size.max(1) as u64;
    match mem_available_bytes {
        Some(avail) if avail > 0 => {
            let per_rank = avail / (ranks * DEFAULT_COLD_RAM_AUTO_DIVISOR);
            usize::try_from(per_rank).unwrap_or(usize::MAX)
        }
        _ => DEFAULT_COLD_RAM_FALLBACK_MIB.saturating_mul(MIB_BYTES),
    }
}

pub fn resolve_cold_ram_budget_bytes(tp_size: usize, mem_available_bytes: Option<u64>) -> usize {
    resolve_cold_ram_budget_bytes_from(
        std::env::var(COLD_RAM_MIB_ENV).ok().as_deref(),
        tp_size,
        mem_available_bytes,
    )
}

pub fn cold_stage_dma_enabled_from(raw: Option<&str>, iommu_allows_devicemap: bool) -> bool {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => false,
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") => false,
        Some("1") => true,
        Some(s) if s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") => true,
        _ => !iommu_allows_devicemap,
    }
}

pub fn cold_stage_dma_enabled() -> bool {
    let iommu_ok = crate::v100::glm5_next_mhc::host_iommu_allows_shm_devicemap();
    cold_stage_dma_enabled_from(std::env::var(COLD_STAGE_DMA_ENV).ok().as_deref(), iommu_ok)
}

pub fn resolve_cold_stage_cache_slots_from(raw: Option<&str>) -> usize {
    let mib = raw
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_COLD_STAGE_CACHE_MIB)
        .clamp(MIN_COLD_STAGE_CACHE_MIB, MAX_COLD_STAGE_CACHE_MIB);
    (mib * MIB_BYTES / BLOCK_TOTAL_BYTES).max(1)
}

pub fn resolve_cold_stage_cache_slots() -> usize {
    resolve_cold_stage_cache_slots_from(std::env::var(COLD_STAGE_CACHE_MIB_ENV).ok().as_deref())
}

pub fn resolve_cold_prewarm_slabs_from(raw: Option<&str>) -> usize {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => 0,
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") => 0,
        Some(s) => s
            .parse::<usize>()
            .map(|v| v.min(MAX_COLD_PREWARM_SLABS))
            .unwrap_or(DEFAULT_COLD_PREWARM_SLABS),
        None => DEFAULT_COLD_PREWARM_SLABS,
    }
}

pub fn resolve_cold_prewarm_slabs() -> usize {
    resolve_cold_prewarm_slabs_from(std::env::var(COLD_PREWARM_SLABS_ENV).ok().as_deref())
}

pub fn prewarm_slabs_needed(
    allocated_slabs: usize,
    ready_slabs: usize,
    in_flight: usize,
    free_slots: usize,
    max_slabs: usize,
    target_headroom_slabs: usize,
) -> usize {
    let total_slabs = allocated_slabs
        .saturating_add(ready_slabs)
        .saturating_add(in_flight);
    if total_slabs >= max_slabs || target_headroom_slabs == 0 {
        return 0;
    }
    let effective_headroom = ready_slabs
        .saturating_add(in_flight)
        .saturating_add(free_slots / BLOCKS_PER_SUPER_SLAB);
    target_headroom_slabs
        .saturating_sub(effective_headroom)
        .min(max_slabs - total_slabs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSlotPlan {
    pub slot_idx: usize,
    pub needs_htod: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColdStageEntry {
    key: (u64, usize),
    last_used: u64,
}

#[derive(Clone, Debug)]
pub struct ColdStageLru {
    entries: Vec<Option<ColdStageEntry>>,
    tick: u64,
}

impl ColdStageLru {
    pub fn new(slots: usize) -> Self {
        Self {
            entries: vec![None; slots.max(1)],
            tick: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.fill(None);
        self.tick = 0;
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    pub fn stage_batch(&mut self, keys: &[(u64, usize)]) -> Result<Vec<StageSlotPlan>> {
        if keys.len() > self.entries.len() {
            candle_core::bail!(
                "cold stage batch of {} exceeds staging cache capacity {}",
                keys.len(),
                self.entries.len()
            );
        }
        let mut pinned = vec![false; self.entries.len()];
        for &key in keys {
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.is_some_and(|ent| ent.key == key))
            {
                pinned[pos] = true;
            }
        }
        let mut plan = Vec::with_capacity(keys.len());
        for &key in keys {
            let now = self.next_tick();
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.is_some_and(|ent| ent.key == key))
            {
                if let Some(ent) = &mut self.entries[pos] {
                    ent.last_used = now;
                }
                pinned[pos] = true;
                plan.push(StageSlotPlan {
                    slot_idx: pos,
                    needs_htod: false,
                });
                continue;
            }
            let victim = self
                .entries
                .iter()
                .position(Option::is_none)
                .or_else(|| {
                    self.entries
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| !pinned[idx])
                        .min_by_key(|&(_, e)| e.map_or(0, |ent| ent.last_used))
                        .map(|(idx, _)| idx)
                })
                .ok_or_else(|| {
                    candle_core::Error::Msg("cold stage cache has no evictable slot".into())
                })?;
            self.entries[victim] = Some(ColdStageEntry {
                key,
                last_used: now,
            });
            pinned[victim] = true;
            plan.push(StageSlotPlan {
                slot_idx: victim,
                needs_htod: true,
            });
        }
        Ok(plan)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticTierLimits {
    pub target_hot_window_blocks: usize,
    pub target_ring_slots: usize,
    pub floor_total_blocks: usize,
}

// Include pool_remaining when the reservation did not hit exhaustion so unmapped chunks do not evict early.
pub fn effective_elastic_limits(
    limits: ElasticTierLimits,
    live_ring_slots: usize,
    avail_for_ring: usize,
    pool_remaining: usize,
) -> (usize, usize) {
    let max_growable = live_ring_slots
        .saturating_add(avail_for_ring)
        .saturating_add(pool_remaining);
    let eff_ring = limits.target_ring_slots.min(max_growable);
    let eff_hot = limits
        .target_hot_window_blocks
        .min(eff_ring.saturating_sub(EVICT_LOOKAHEAD_BLOCKS))
        .max(1)
        .min(eff_ring);
    (eff_hot, eff_ring)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TierBudgetEntry {
    tier_id: u64,
    base_hot_window_blocks: usize,
    lookahead_blocks: usize,
    floor_total_blocks: usize,
    held_blocks: usize,
    active: bool,
}

#[derive(Clone, Debug)]
pub struct ElasticHotPoolBudget {
    max_total_blocks: usize,
    mla_layers: usize,
    max_hot_seqs: usize,
    tiers: Vec<TierBudgetEntry>,
}

impl ElasticHotPoolBudget {
    pub fn new(mla_layers: usize, max_hot_seqs: usize, floor_blocks_per_tier: usize) -> Self {
        let layers = mla_layers.max(1);
        let seqs = max_hot_seqs.max(1);
        Self {
            max_total_blocks: seqs
                .saturating_mul(floor_blocks_per_tier)
                .saturating_mul(layers),
            mla_layers: layers,
            max_hot_seqs: seqs,
            tiers: Vec::new(),
        }
    }

    pub fn update_geometry(&mut self, mla_layers: usize, floor_blocks_per_tier: usize) {
        let layers = mla_layers.max(1);
        let new_max = self
            .max_hot_seqs
            .saturating_mul(floor_blocks_per_tier)
            .saturating_mul(layers);
        if layers > self.mla_layers {
            self.mla_layers = layers;
        }
        if new_max > self.max_total_blocks {
            self.max_total_blocks = new_max;
        }
    }

    pub fn max_total_blocks(&self) -> usize {
        self.max_total_blocks
    }

    pub fn total_held(&self) -> usize {
        self.tiers.iter().map(|t| t.held_blocks).sum()
    }

    pub fn remaining_capacity(&self) -> usize {
        self.max_total_blocks.saturating_sub(self.total_held())
    }

    pub fn register_tier(
        &mut self,
        tier_id: u64,
        base_hot_window_blocks: usize,
        lookahead_blocks: usize,
    ) {
        if self.tiers.iter().any(|t| t.tier_id == tier_id) {
            return;
        }
        let floor_total_blocks = SINK_BLOCKS + base_hot_window_blocks + lookahead_blocks;
        self.tiers.push(TierBudgetEntry {
            tier_id,
            base_hot_window_blocks,
            lookahead_blocks,
            floor_total_blocks,
            held_blocks: 0,
            active: false,
        });
    }

    pub fn unregister_tier(&mut self, tier_id: u64) -> usize {
        if let Some(pos) = self.tiers.iter().position(|t| t.tier_id == tier_id) {
            self.tiers.swap_remove(pos).held_blocks
        } else {
            0
        }
    }

    pub fn set_active(&mut self, tier_id: u64, active: bool) {
        if let Some(entry) = self.tiers.iter_mut().find(|t| t.tier_id == tier_id) {
            entry.active = active;
        }
    }

    pub fn held_of(&self, tier_id: u64) -> usize {
        self.tiers
            .iter()
            .find(|t| t.tier_id == tier_id)
            .map_or(0, |t| t.held_blocks)
    }

    pub fn note_acquire(&mut self, tier_id: u64, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        if self.total_held().saturating_add(count) > self.max_total_blocks {
            return false;
        }
        if let Some(entry) = self.tiers.iter_mut().find(|t| t.tier_id == tier_id) {
            entry.held_blocks = entry.held_blocks.saturating_add(count);
            entry.active = true;
            true
        } else {
            false
        }
    }

    pub fn note_release(&mut self, tier_id: u64, count: usize) {
        if let Some(entry) = self.tiers.iter_mut().find(|t| t.tier_id == tier_id) {
            entry.held_blocks = entry.held_blocks.saturating_sub(count);
            if entry.held_blocks == 0 {
                entry.active = false;
            }
        }
    }

    pub fn limits_for(&self, tier_id: u64) -> Option<ElasticTierLimits> {
        let entry = self.tiers.iter().find(|t| t.tier_id == tier_id)?;
        let active_tiers = self
            .tiers
            .iter()
            .filter(|t| t.active || t.tier_id == tier_id)
            .count()
            .max(1);
        let layers = self.mla_layers.max(1);
        let effective_seqs = active_tiers.div_ceil(layers).max(1);
        let per_layer_pool = self.max_total_blocks / layers;
        let fair_total = (per_layer_pool / effective_seqs).max(entry.floor_total_blocks);
        let min_ring = entry.base_hot_window_blocks + entry.lookahead_blocks;
        let target_ring_slots = fair_total.saturating_sub(SINK_BLOCKS).max(min_ring);
        let target_hot_window_blocks = target_ring_slots
            .saturating_sub(entry.lookahead_blocks)
            .max(entry.base_hot_window_blocks);
        Some(ElasticTierLimits {
            target_hot_window_blocks,
            target_ring_slots,
            floor_total_blocks: entry.floor_total_blocks,
        })
    }

    pub fn reclaim_plan(&self, requester_id: u64, needed: usize) -> Vec<(u64, usize)> {
        let deficit = needed.saturating_sub(self.remaining_capacity());
        if deficit == 0 {
            return Vec::new();
        }
        let fair_cap = self
            .limits_for(requester_id)
            .map_or(0, |l| SINK_BLOCKS + l.target_ring_slots);
        let mut plan: Vec<(u64, usize)> = Vec::new();
        let mut collected = 0usize;

        let mut above_fair: Vec<(u64, usize)> = self
            .tiers
            .iter()
            .filter(|t| {
                t.tier_id != requester_id && t.held_blocks > fair_cap.max(t.floor_total_blocks)
            })
            .map(|t| {
                (
                    t.tier_id,
                    t.held_blocks - fair_cap.max(t.floor_total_blocks),
                )
            })
            .collect();
        above_fair.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, excess) in above_fair {
            if collected >= deficit {
                break;
            }
            let take = excess.min(deficit - collected);
            if take > 0 {
                plan.push((id, take));
                collected += take;
            }
        }

        if collected < deficit {
            let mut above_floor: Vec<(u64, usize)> = self
                .tiers
                .iter()
                .filter(|t| t.tier_id != requester_id && t.held_blocks > t.floor_total_blocks)
                .map(|t| {
                    let already = plan
                        .iter()
                        .find(|&&(id, _)| id == t.tier_id)
                        .map_or(0, |&(_, c)| c);
                    let rem = t
                        .held_blocks
                        .saturating_sub(t.floor_total_blocks)
                        .saturating_sub(already);
                    (t.tier_id, rem)
                })
                .filter(|&(_, rem)| rem > 0)
                .collect();
            above_floor.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (id, rem) in above_floor {
                if collected >= deficit {
                    break;
                }
                let take = rem.min(deficit - collected);
                if take > 0 {
                    if let Some(existing) = plan.iter_mut().find(|(eid, _)| *eid == id) {
                        existing.1 += take;
                    } else {
                        plan.push((id, take));
                    }
                    collected += take;
                }
            }
        }
        plan
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierConfig {
    pub max_blocks: usize,
    pub sink_blocks: usize,
    pub hot_window_blocks: usize,
    pub ring_slots: usize,
}

impl TierConfig {
    pub fn resolve(
        batch: usize,
        capacity_tokens: usize,
        format: Glm5NextKvFormat,
        policy: HotWindowPolicy,
    ) -> Option<Self> {
        if batch != 1 || format != Glm5NextKvFormat::I8G64 {
            return None;
        }
        let hot_tokens = match policy {
            HotWindowPolicy::Disabled => return None,
            HotWindowPolicy::Auto => {
                if capacity_tokens <= AUTO_TIER_MIN_CAPACITY_TOKENS {
                    return None;
                }
                DEFAULT_HOT_GPU_TOKENS
            }
            HotWindowPolicy::Tokens(req) => req.max(MIN_HOT_GPU_TOKENS),
        };
        let hot_window_blocks = hot_tokens.max(MIN_HOT_GPU_TOKENS).div_ceil(BLOCK_TOKENS);
        let max_blocks = capacity_tokens.max(1).div_ceil(BLOCK_TOKENS);
        if max_blocks <= SINK_BLOCKS + hot_window_blocks {
            return None;
        }
        Some(Self {
            max_blocks,
            sink_blocks: SINK_BLOCKS,
            hot_window_blocks,
            ring_slots: hot_window_blocks + EVICT_LOOKAHEAD_BLOCKS,
        })
    }

    pub fn capacity_tokens(self) -> usize {
        self.max_blocks * BLOCK_TOKENS
    }

    pub fn hot_gpu_tokens(self) -> usize {
        (self.sink_blocks + self.hot_window_blocks) * BLOCK_TOKENS
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockResidency {
    Unmapped,
    Sink,
    Hot { ring_slot: usize },
    Evicting { ring_slot: usize, cold_slot: usize },
    Cold { cold_slot: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingSlotState {
    Unallocated,
    Free { wait_before_reuse: bool },
    Active { block_idx: usize },
    Evicting { block_idx: usize, cold_slot: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanAction {
    MapSink {
        block_idx: usize,
    },
    AllocHotSlot {
        ring_slot: usize,
    },
    ReleaseHotSlot {
        ring_slot: usize,
    },
    MapHot {
        block_idx: usize,
        ring_slot: usize,
        wait_prev_evict: bool,
    },
    StartEvict {
        block_idx: usize,
        ring_slot: usize,
        cold_slot: usize,
    },
    FinishEvict {
        block_idx: usize,
        cold_slot: usize,
    },
    WaitAndFinishEvict {
        ring_slot: usize,
        block_idx: usize,
        cold_slot: usize,
    },
}

/// Pure state machine managing HBM sink block 0, elastic HBM hot ring, lookahead DtoH eviction, and cold freelist.
#[derive(Clone, Debug)]
pub struct TierBlockPlanner {
    cfg: TierConfig,
    residency: Vec<BlockResidency>,
    ring_states: Vec<RingSlotState>,
    active_fifo: VecDeque<usize>,
    evicting_fifo: VecDeque<usize>,
    cold_free: Vec<usize>,
    next_cold_slot: usize,
    cold_blocks_count: usize,
    live_ring_slots: usize,
    sink_initialized: bool,
    elastic: bool,
}

impl TierBlockPlanner {
    pub fn new(cfg: TierConfig) -> Self {
        let mut residency = vec![BlockResidency::Unmapped; cfg.max_blocks];
        residency[0] = BlockResidency::Sink;
        let ring_states = vec![
            RingSlotState::Free {
                wait_before_reuse: false,
            };
            cfg.ring_slots
        ];
        Self {
            cfg,
            residency,
            ring_states,
            active_fifo: VecDeque::with_capacity(cfg.hot_window_blocks + 1),
            evicting_fifo: VecDeque::with_capacity(cfg.ring_slots),
            cold_free: Vec::new(),
            next_cold_slot: 0,
            cold_blocks_count: 0,
            live_ring_slots: cfg.ring_slots,
            sink_initialized: false,
            elastic: false,
        }
    }

    pub fn new_elastic(cfg: TierConfig) -> Self {
        let mut residency = vec![BlockResidency::Unmapped; cfg.max_blocks];
        residency[0] = BlockResidency::Sink;
        Self {
            cfg,
            residency,
            ring_states: Vec::new(),
            active_fifo: VecDeque::with_capacity(cfg.hot_window_blocks + 1),
            evicting_fifo: VecDeque::with_capacity(cfg.ring_slots),
            cold_free: Vec::new(),
            next_cold_slot: 0,
            cold_blocks_count: 0,
            live_ring_slots: 0,
            sink_initialized: false,
            elastic: true,
        }
    }

    pub fn config(&self) -> TierConfig {
        self.cfg
    }

    pub fn residency(&self, block_idx: usize) -> BlockResidency {
        self.residency[block_idx]
    }

    pub fn cold_blocks_count(&self) -> usize {
        self.cold_blocks_count
    }

    pub fn has_evicted_cold_blocks(&self) -> bool {
        self.cold_blocks_count > 0
    }

    pub fn live_ring_slots(&self) -> usize {
        self.live_ring_slots
    }

    pub fn active_hot_blocks(&self) -> usize {
        self.active_fifo.len()
    }

    pub fn allocated_cold_slots(&self) -> usize {
        self.next_cold_slot
    }

    pub fn approaching_hot_threshold(&self, target_hot_window_blocks: usize) -> bool {
        let eff_hot = target_hot_window_blocks.max(self.cfg.hot_window_blocks);
        self.active_fifo.len().saturating_mul(PREWARM_APPROACH_DEN)
            >= eff_hot.saturating_mul(PREWARM_APPROACH_NUM)
    }

    pub fn blocks_needed_for(
        &self,
        write_start_tok: usize,
        write_len_tok: usize,
        target_ring_slots: usize,
    ) -> usize {
        let mut need = usize::from(!self.sink_initialized);
        if write_len_tok == 0 || !self.elastic {
            return need;
        }
        let need_end_block = (write_start_tok + write_len_tok)
            .div_ceil(BLOCK_TOKENS)
            .min(self.cfg.max_blocks);
        let unmapped = (1..need_end_block)
            .filter(|&blk| matches!(self.residency[blk], BlockResidency::Unmapped))
            .count();
        let free_slots = self
            .ring_states
            .iter()
            .filter(|s| matches!(s, RingSlotState::Free { .. }))
            .count();
        let eff_ring = target_ring_slots.max(self.cfg.ring_slots);
        let room_to_grow = eff_ring.saturating_sub(self.live_ring_slots);
        need += unmapped.saturating_sub(free_slots).min(room_to_grow);
        need
    }

    pub fn window_hot_ready(
        &self,
        write_start_tok: usize,
        write_len_tok: usize,
        eff_hot_window_blocks: usize,
        eff_ring_slots: usize,
    ) -> bool {
        if !self.sink_initialized || !self.evicting_fifo.is_empty() {
            return false;
        }
        if self.elastic
            && (self.live_ring_slots > eff_ring_slots
                || self.active_fifo.len() > eff_hot_window_blocks)
        {
            return false;
        }
        if write_len_tok == 0 {
            return true;
        }
        let need_end_block = (write_start_tok + write_len_tok)
            .div_ceil(BLOCK_TOKENS)
            .min(self.cfg.max_blocks);
        (1..need_end_block).all(|blk| !matches!(self.residency[blk], BlockResidency::Unmapped))
    }

    // Keeps at least TREE_HOT_HEADROOM_BLOCKS of margin so tree verify drops to linear before any eviction fires.
    pub fn can_stay_hot_for_window(
        &self,
        write_start_tok: usize,
        write_len_tok: usize,
        eff_hot_window_blocks: usize,
        eff_ring_slots: usize,
    ) -> bool {
        if self.has_evicted_cold_blocks() || !self.evicting_fifo.is_empty() {
            return false;
        }
        let need_end_block = (write_start_tok + write_len_tok)
            .div_ceil(BLOCK_TOKENS)
            .min(self.cfg.max_blocks);
        let unmapped = (1..need_end_block)
            .filter(|&blk| matches!(self.residency[blk], BlockResidency::Unmapped))
            .count();
        let projected_active = self.active_fifo.len().saturating_add(unmapped);
        let projected_ring = self.live_ring_slots.saturating_add(unmapped);
        projected_active.saturating_add(TREE_HOT_HEADROOM_BLOCKS) <= eff_hot_window_blocks
            && projected_ring <= eff_ring_slots
    }

    pub fn grow(&mut self, new_max_blocks: usize) {
        if new_max_blocks > self.cfg.max_blocks {
            self.residency
                .resize(new_max_blocks, BlockResidency::Unmapped);
            self.cfg.max_blocks = new_max_blocks;
        }
    }

    pub fn reset(&mut self) {
        for blk in 1..self.cfg.max_blocks {
            match self.residency[blk] {
                BlockResidency::Cold { cold_slot } => self.cold_free.push(cold_slot),
                BlockResidency::Evicting { cold_slot, .. } => self.cold_free.push(cold_slot),
                BlockResidency::Unmapped | BlockResidency::Sink | BlockResidency::Hot { .. } => {}
            }
            self.residency[blk] = BlockResidency::Unmapped;
        }
        for state in &mut self.ring_states {
            if matches!(*state, RingSlotState::Unallocated) {
                continue;
            }
            let needs_wait = matches!(
                *state,
                RingSlotState::Evicting { .. }
                    | RingSlotState::Free {
                        wait_before_reuse: true
                    }
            );
            *state = RingSlotState::Free {
                wait_before_reuse: needs_wait,
            };
        }
        self.active_fifo.clear();
        self.evicting_fifo.clear();
        self.cold_blocks_count = 0;
    }

    pub fn reset_after_sync(&mut self) {
        self.reset();
        for state in &mut self.ring_states {
            if !matches!(*state, RingSlotState::Unallocated) {
                *state = RingSlotState::Free {
                    wait_before_reuse: false,
                };
            }
        }
    }

    pub fn reset_releasing_cold_slots(&mut self) {
        self.reset_after_sync();
        self.cold_free.clear();
        self.next_cold_slot = 0;
    }

    pub fn reset_elastic(&mut self) -> Vec<usize> {
        self.reset_releasing_cold_slots();
        let mut released = Vec::new();
        for (slot, state) in self.ring_states.iter_mut().enumerate() {
            if !matches!(*state, RingSlotState::Unallocated) {
                *state = RingSlotState::Unallocated;
                released.push(slot);
            }
        }
        self.live_ring_slots = 0;
        self.sink_initialized = false;
        released
    }

    fn alloc_cold_slot(&mut self) -> usize {
        if let Some(slot) = self.cold_free.pop() {
            slot
        } else {
            let slot = self.next_cold_slot;
            self.next_cold_slot += 1;
            slot
        }
    }

    fn alloc_elastic_ring_slot(&mut self) -> usize {
        if let Some(pos) = self
            .ring_states
            .iter()
            .position(|s| matches!(s, RingSlotState::Unallocated))
        {
            self.live_ring_slots += 1;
            pos
        } else {
            let pos = self.ring_states.len();
            self.ring_states.push(RingSlotState::Unallocated);
            self.live_ring_slots += 1;
            pos
        }
    }

    pub fn prepare_window<F>(
        &mut self,
        write_start_tok: usize,
        write_len_tok: usize,
        sealed_before_tok: usize,
        is_evict_complete: F,
    ) -> candle_core::Result<Vec<PlanAction>>
    where
        F: FnMut(usize) -> bool,
    {
        self.prepare_window_elastic(
            write_start_tok,
            write_len_tok,
            sealed_before_tok,
            self.cfg.hot_window_blocks,
            self.cfg.ring_slots,
            is_evict_complete,
        )
    }

    pub fn prepare_window_elastic<F>(
        &mut self,
        write_start_tok: usize,
        write_len_tok: usize,
        sealed_before_tok: usize,
        target_hot_window_blocks: usize,
        target_ring_slots: usize,
        mut is_evict_complete: F,
    ) -> candle_core::Result<Vec<PlanAction>>
    where
        F: FnMut(usize) -> bool,
    {
        let eff_ring = if self.elastic {
            target_ring_slots
        } else {
            self.cfg.ring_slots
        };
        let eff_hot = if self.elastic {
            target_hot_window_blocks
                .min(eff_ring.saturating_sub(EVICT_LOOKAHEAD_BLOCKS))
                .max(1)
                .min(eff_ring)
        } else {
            self.cfg.hot_window_blocks
        };
        let mut actions = Vec::new();
        if !self.sink_initialized {
            self.sink_initialized = true;
            actions.push(PlanAction::MapSink { block_idx: 0 });
        }

        let mut remaining_evicting = VecDeque::with_capacity(self.evicting_fifo.len());
        while let Some(ring_slot) = self.evicting_fifo.pop_front() {
            let RingSlotState::Evicting {
                block_idx,
                cold_slot,
            } = self.ring_states[ring_slot]
            else {
                continue;
            };
            if is_evict_complete(ring_slot) {
                self.residency[block_idx] = BlockResidency::Cold { cold_slot };
                actions.push(PlanAction::FinishEvict {
                    block_idx,
                    cold_slot,
                });
                if self.elastic && self.live_ring_slots > eff_ring {
                    self.ring_states[ring_slot] = RingSlotState::Unallocated;
                    self.live_ring_slots -= 1;
                    actions.push(PlanAction::ReleaseHotSlot { ring_slot });
                } else {
                    self.ring_states[ring_slot] = RingSlotState::Free {
                        wait_before_reuse: false,
                    };
                }
            } else {
                remaining_evicting.push_back(ring_slot);
            }
        }
        self.evicting_fifo = remaining_evicting;

        if self.elastic && self.live_ring_slots > eff_ring {
            for (slot, state) in self.ring_states.iter_mut().enumerate() {
                if self.live_ring_slots <= eff_ring {
                    break;
                }
                if matches!(
                    *state,
                    RingSlotState::Free {
                        wait_before_reuse: false
                    }
                ) {
                    *state = RingSlotState::Unallocated;
                    self.live_ring_slots -= 1;
                    actions.push(PlanAction::ReleaseHotSlot { ring_slot: slot });
                }
            }
        }

        let sealed_blocks = sealed_before_tok / BLOCK_TOKENS;
        if write_len_tok > 0 {
            let need_end_block = (write_start_tok + write_len_tok)
                .div_ceil(BLOCK_TOKENS)
                .min(self.cfg.max_blocks);
            let first_map_block = 1usize;

            for blk in first_map_block..need_end_block {
                if !matches!(self.residency[blk], BlockResidency::Unmapped) {
                    continue;
                }

                while self.active_fifo.len() >= eff_hot {
                    let Some(&oldest_slot) = self.active_fifo.front() else {
                        break;
                    };
                    let RingSlotState::Active {
                        block_idx: oldest_blk,
                    } = self.ring_states[oldest_slot]
                    else {
                        self.active_fifo.pop_front();
                        continue;
                    };
                    if oldest_blk >= sealed_blocks {
                        break;
                    }
                    self.active_fifo.pop_front();
                    let cold_slot = self.alloc_cold_slot();
                    self.ring_states[oldest_slot] = RingSlotState::Evicting {
                        block_idx: oldest_blk,
                        cold_slot,
                    };
                    self.residency[oldest_blk] = BlockResidency::Evicting {
                        ring_slot: oldest_slot,
                        cold_slot,
                    };
                    self.evicting_fifo.push_back(oldest_slot);
                    self.cold_blocks_count += 1;
                    actions.push(PlanAction::StartEvict {
                        block_idx: oldest_blk,
                        ring_slot: oldest_slot,
                        cold_slot,
                    });
                }

                let chosen = if let Some(free_slot) = self
                    .ring_states
                    .iter()
                    .position(|s| matches!(s, RingSlotState::Free { .. }))
                {
                    let wait_prev = matches!(
                        self.ring_states[free_slot],
                        RingSlotState::Free {
                            wait_before_reuse: true
                        }
                    );
                    (free_slot, wait_prev)
                } else if self.elastic && self.live_ring_slots < eff_ring {
                    let slot = self.alloc_elastic_ring_slot();
                    actions.push(PlanAction::AllocHotSlot { ring_slot: slot });
                    (slot, false)
                } else if let Some(ev_slot) = self.evicting_fifo.pop_front() {
                    if let RingSlotState::Evicting {
                        block_idx: ev_blk,
                        cold_slot: ev_cold,
                    } = self.ring_states[ev_slot]
                    {
                        self.residency[ev_blk] = BlockResidency::Cold { cold_slot: ev_cold };
                        actions.push(PlanAction::WaitAndFinishEvict {
                            ring_slot: ev_slot,
                            block_idx: ev_blk,
                            cold_slot: ev_cold,
                        });
                    }
                    (ev_slot, false)
                } else {
                    candle_core::bail!(
                        "hot ring exhausted without sealed blocks (hot_window_blocks={}, blk={blk}, sealed_blocks={sealed_blocks})",
                        eff_hot
                    );
                };

                let (ring_slot, wait_prev_evict) = chosen;
                self.ring_states[ring_slot] = RingSlotState::Active { block_idx: blk };
                self.residency[blk] = BlockResidency::Hot { ring_slot };
                self.active_fifo.push_back(ring_slot);
                actions.push(PlanAction::MapHot {
                    block_idx: blk,
                    ring_slot,
                    wait_prev_evict,
                });
            }
        }

        if self.elastic && self.active_fifo.len() > eff_hot {
            while self.active_fifo.len() > eff_hot {
                let Some(&oldest_slot) = self.active_fifo.front() else {
                    break;
                };
                let RingSlotState::Active {
                    block_idx: oldest_blk,
                } = self.ring_states[oldest_slot]
                else {
                    self.active_fifo.pop_front();
                    continue;
                };
                if oldest_blk >= sealed_blocks {
                    break;
                }
                self.active_fifo.pop_front();
                let cold_slot = self.alloc_cold_slot();
                self.ring_states[oldest_slot] = RingSlotState::Evicting {
                    block_idx: oldest_blk,
                    cold_slot,
                };
                self.residency[oldest_blk] = BlockResidency::Evicting {
                    ring_slot: oldest_slot,
                    cold_slot,
                };
                self.evicting_fifo.push_back(oldest_slot);
                self.cold_blocks_count += 1;
                actions.push(PlanAction::StartEvict {
                    block_idx: oldest_blk,
                    ring_slot: oldest_slot,
                    cold_slot,
                });
            }
        }

        Ok(actions)
    }

    pub fn plan_reclaim(
        &mut self,
        max_reclaim: usize,
        sealed_before_tok: usize,
    ) -> Vec<PlanAction> {
        if !self.elastic || max_reclaim == 0 || self.live_ring_slots <= self.cfg.ring_slots {
            return Vec::new();
        }
        let limit = max_reclaim.min(self.live_ring_slots - self.cfg.ring_slots);
        let mut reclaimed = 0usize;
        let mut actions = Vec::new();

        for (slot, state) in self.ring_states.iter_mut().enumerate() {
            if reclaimed >= limit {
                break;
            }
            if matches!(
                *state,
                RingSlotState::Free {
                    wait_before_reuse: false
                }
            ) {
                *state = RingSlotState::Unallocated;
                self.live_ring_slots -= 1;
                reclaimed += 1;
                actions.push(PlanAction::ReleaseHotSlot { ring_slot: slot });
            }
        }

        while reclaimed < limit {
            let Some(ev_slot) = self.evicting_fifo.pop_front() else {
                break;
            };
            let RingSlotState::Evicting {
                block_idx,
                cold_slot,
            } = self.ring_states[ev_slot]
            else {
                continue;
            };
            self.residency[block_idx] = BlockResidency::Cold { cold_slot };
            self.ring_states[ev_slot] = RingSlotState::Unallocated;
            self.live_ring_slots -= 1;
            reclaimed += 1;
            actions.push(PlanAction::WaitAndFinishEvict {
                ring_slot: ev_slot,
                block_idx,
                cold_slot,
            });
            actions.push(PlanAction::ReleaseHotSlot { ring_slot: ev_slot });
        }

        let sealed_blocks = sealed_before_tok / BLOCK_TOKENS;
        while reclaimed < limit && self.active_fifo.len() > self.cfg.hot_window_blocks {
            let Some(&oldest_slot) = self.active_fifo.front() else {
                break;
            };
            let RingSlotState::Active {
                block_idx: oldest_blk,
            } = self.ring_states[oldest_slot]
            else {
                self.active_fifo.pop_front();
                continue;
            };
            if oldest_blk >= sealed_blocks {
                break;
            }
            self.active_fifo.pop_front();
            let cold_slot = self.alloc_cold_slot();
            self.residency[oldest_blk] = BlockResidency::Cold { cold_slot };
            self.ring_states[oldest_slot] = RingSlotState::Unallocated;
            self.live_ring_slots -= 1;
            self.cold_blocks_count += 1;
            reclaimed += 1;
            actions.push(PlanAction::StartEvict {
                block_idx: oldest_blk,
                ring_slot: oldest_slot,
                cold_slot,
            });
            actions.push(PlanAction::WaitAndFinishEvict {
                ring_slot: oldest_slot,
                block_idx: oldest_blk,
                cold_slot,
            });
            actions.push(PlanAction::ReleaseHotSlot {
                ring_slot: oldest_slot,
            });
        }

        actions
    }
}

#[cfg(all(feature = "v100", target_os = "linux"))]
struct NumaAffinityGuard {
    saved: Option<libc::cpu_set_t>,
}

#[cfg(all(feature = "v100", target_os = "linux"))]
impl NumaAffinityGuard {
    fn pin_for_device(context: &CudaContext) -> Self {
        let mut bus = [0i8; 32];
        let ok = unsafe {
            sys::cuDeviceGetPCIBusId(bus.as_mut_ptr(), bus.len() as i32, context.cu_device())
        };
        if ok != sys::CUresult::CUDA_SUCCESS {
            return Self { saved: None };
        }
        let bdf = unsafe { std::ffi::CStr::from_ptr(bus.as_ptr()) }
            .to_string_lossy()
            .to_ascii_lowercase();
        let node_path = format!("/sys/bus/pci/devices/{bdf}/numa_node");
        let Ok(node_txt) = std::fs::read_to_string(node_path) else {
            return Self { saved: None };
        };
        let Ok(node) = node_txt.trim().parse::<i32>() else {
            return Self { saved: None };
        };
        if node < 0 {
            return Self { saved: None };
        }
        let cpulist_path = format!("/sys/devices/system/node/node{node}/cpulist");
        let Ok(cpulist) = std::fs::read_to_string(cpulist_path) else {
            return Self { saved: None };
        };
        unsafe {
            let mut target: libc::cpu_set_t = std::mem::zeroed();
            let mut any = false;
            for part in cpulist.trim().split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        for cpu in lo..=hi {
                            if cpu < libc::CPU_SETSIZE as usize {
                                libc::CPU_SET(cpu, &mut target);
                                any = true;
                            }
                        }
                    }
                } else if let Ok(cpu) = part.parse::<usize>() {
                    if cpu < libc::CPU_SETSIZE as usize {
                        libc::CPU_SET(cpu, &mut target);
                        any = true;
                    }
                }
            }
            if !any {
                return Self { saved: None };
            }
            let mut saved: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut saved) != 0 {
                return Self { saved: None };
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target) != 0 {
                return Self { saved: None };
            }
            Self { saved: Some(saved) }
        }
    }
}

#[cfg(all(feature = "v100", target_os = "linux"))]
impl Drop for NumaAffinityGuard {
    fn drop(&mut self) {
        if let Some(saved) = &self.saved {
            unsafe {
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), saved);
            }
        }
    }
}

#[cfg(feature = "v100")]
static LOADED_MLA_LAYERS: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();

#[cfg(feature = "v100")]
pub(crate) struct MlaLayerGuard {
    gpu_id: usize,
}

#[cfg(feature = "v100")]
impl MlaLayerGuard {
    pub(crate) fn register(device: &Device) -> Option<Self> {
        let DeviceLocation::Cuda { gpu_id } = device.location() else {
            return None;
        };
        let map = LOADED_MLA_LAYERS.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = map.lock() {
            *guard.entry(gpu_id).or_insert(0) += 1;
        }
        Some(Self { gpu_id })
    }
}

#[cfg(feature = "v100")]
impl Drop for MlaLayerGuard {
    fn drop(&mut self) {
        if let Some(map) = LOADED_MLA_LAYERS.get() {
            if let Ok(mut guard) = map.lock() {
                if let Some(cnt) = guard.get_mut(&self.gpu_id) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        guard.remove(&self.gpu_id);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "v100")]
fn loaded_mla_layers(gpu_id: usize) -> usize {
    LOADED_MLA_LAYERS
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|g| g.get(&gpu_id).copied())
        .unwrap_or(1)
        .max(1)
}

#[cfg(feature = "v100")]
struct ColdSuperSlab {
    host_ptr: *mut u8,
    dev_ptr: u64,
    #[cfg(unix)]
    registered: bool,
    context: Arc<CudaContext>,
}

// Safety: ColdSuperSlab owns its pinned host memory allocation and is only accessed behind a mutex.
#[cfg(feature = "v100")]
unsafe impl Send for ColdSuperSlab {}

#[cfg(feature = "v100")]
impl ColdSuperSlab {
    fn allocate(context: &Arc<CudaContext>, use_dma_stage: bool) -> Result<Self> {
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        #[cfg(unix)]
        {
            #[cfg(target_os = "linux")]
            let _numa_guard = NumaAffinityGuard::pin_for_device(context);
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { libc::posix_memalign(&mut raw, COLD_FRAME_BYTES, SUPER_SLAB_BYTES) };
            if rc != 0 || raw.is_null() {
                candle_core::bail!(
                    "glm5 cold tier posix_memalign({SUPER_SLAB_BYTES}) failed with {rc}"
                );
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(raw, SUPER_SLAB_BYTES, libc::MADV_NOHUGEPAGE);
            }
            let bytes_ptr = raw.cast::<u8>();
            for offset in (0..SUPER_SLAB_BYTES).step_by(PAGE_FAULT_STRIDE_BYTES) {
                unsafe { std::ptr::write_volatile(bytes_ptr.add(offset), 0u8) };
            }
            // Omit DEVICEMAP in DMA staging mode so strict VT-d IOMMU never maps GPU SM UVA pages.
            let flags = if use_dma_stage {
                sys::CU_MEMHOSTREGISTER_PORTABLE
            } else {
                sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP
            };
            if let Err(err) =
                unsafe { sys::cuMemHostRegister_v2(raw, SUPER_SLAB_BYTES, flags) }.result()
            {
                unsafe { libc::free(raw) };
                return Err(candle_core::Error::wrap(err));
            }
            let dev_ptr = if use_dma_stage {
                0u64
            } else {
                let mut dp: sys::CUdeviceptr = 0;
                if let Err(err) =
                    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dp, raw, 0) }.result()
                {
                    unsafe {
                        let _ = sys::cuMemHostUnregister(raw);
                        libc::free(raw);
                    }
                    return Err(candle_core::Error::wrap(err));
                }
                dp as u64
            };
            Ok(Self {
                host_ptr: bytes_ptr,
                dev_ptr,
                registered: true,
                context: context.clone(),
            })
        }
        #[cfg(not(unix))]
        {
            let mut raw: *mut c_void = std::ptr::null_mut();
            let flags = if use_dma_stage {
                sys::CU_MEMHOSTALLOC_PORTABLE
            } else {
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP
            };
            unsafe { sys::cuMemHostAlloc(&mut raw, SUPER_SLAB_BYTES, flags) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            let dev_ptr = if use_dma_stage {
                0u64
            } else {
                let mut dp: sys::CUdeviceptr = 0;
                if let Err(err) =
                    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dp, raw, 0) }.result()
                {
                    unsafe {
                        let _ = sys::cuMemFreeHost(raw);
                    }
                    return Err(candle_core::Error::wrap(err));
                }
                dp as u64
            };
            Ok(Self {
                host_ptr: raw.cast::<u8>(),
                dev_ptr,
                context: context.clone(),
            })
        }
    }
}

#[cfg(feature = "v100")]
impl Drop for ColdSuperSlab {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        #[cfg(unix)]
        unsafe {
            if self.registered {
                let _ = sys::cuMemHostUnregister(self.host_ptr.cast());
            }
            libc::free(self.host_ptr.cast());
        }
        #[cfg(not(unix))]
        unsafe {
            let _ = sys::cuMemFreeHost(self.host_ptr.cast());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdSlotAllocator {
    free_slots: Vec<usize>,
    next_fresh_slot: usize,
    max_slots: usize,
    allocated_slabs: usize,
}

impl ColdSlotAllocator {
    pub fn from_budget_bytes(budget_bytes: usize) -> Self {
        let max_slabs = budget_bytes / SUPER_SLAB_BYTES;
        Self::with_max_slots(max_slabs.saturating_mul(BLOCKS_PER_SUPER_SLAB))
    }

    pub fn with_max_slots(max_slots: usize) -> Self {
        Self {
            free_slots: Vec::new(),
            next_fresh_slot: 0,
            max_slots,
            allocated_slabs: 0,
        }
    }

    pub fn alloc_slot(&mut self) -> Result<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Ok(slot);
        }
        if self.next_fresh_slot >= self.max_slots {
            candle_core::bail!(
                "glm5 cold host-ram arena exhausted ({} of {} slots in use)",
                self.in_use_slots(),
                self.max_slots
            );
        }
        let slot = self.next_fresh_slot;
        self.next_fresh_slot += 1;
        let needed_slabs = slot / BLOCKS_PER_SUPER_SLAB + 1;
        if needed_slabs > self.allocated_slabs {
            self.allocated_slabs = needed_slabs;
        }
        Ok(slot)
    }

    pub fn release_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if slot < self.next_fresh_slot {
                self.free_slots.push(slot);
            }
        }
    }

    #[cfg(feature = "v100")]
    fn rollback_failed_slot(&mut self, slot: usize, actual_slabs: usize) {
        if slot + 1 == self.next_fresh_slot {
            self.next_fresh_slot -= 1;
        } else {
            self.free_slots.push(slot);
        }
        self.allocated_slabs = actual_slabs;
    }

    pub fn set_budget_bytes(&mut self, budget_bytes: usize) {
        let max_slabs = budget_bytes / SUPER_SLAB_BYTES;
        self.max_slots = max_slabs.saturating_mul(BLOCKS_PER_SUPER_SLAB);
    }

    pub fn in_use_slots(&self) -> usize {
        self.next_fresh_slot.saturating_sub(self.free_slots.len())
    }

    pub fn free_slots_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_slabs(&self) -> usize {
        self.max_slots / BLOCKS_PER_SUPER_SLAB
    }

    pub fn allocated_slabs(&self) -> usize {
        self.allocated_slabs
    }
}

#[cfg(feature = "v100")]
struct SharedDevicemapColdArena {
    slabs: Vec<ColdSuperSlab>,
    ready_slabs: Vec<ColdSuperSlab>,
    prewarm_in_flight: usize,
    prewarm_cv: Arc<Condvar>,
    alloc: ColdSlotAllocator,
    slot_gens: Vec<u64>,
    next_gen: u64,
    use_dma_stage: bool,
    context: Arc<CudaContext>,
}

#[cfg(feature = "v100")]
impl SharedDevicemapColdArena {
    fn new(context: Arc<CudaContext>, budget_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            ready_slabs: Vec::new(),
            prewarm_in_flight: 0,
            prewarm_cv: Arc::new(Condvar::new()),
            alloc: ColdSlotAllocator::from_budget_bytes(budget_bytes),
            slot_gens: Vec::new(),
            next_gen: 0,
            use_dma_stage: cold_stage_dma_enabled(),
            context,
        }
    }

    fn set_budget_bytes(&mut self, budget_bytes: usize) {
        self.alloc.set_budget_bytes(budget_bytes);
    }

    fn use_dma_stage(&self) -> bool {
        self.use_dma_stage
    }

    fn maybe_spawn_prewarm(arena_arc: &Arc<Mutex<Self>>, target_headroom_slabs: usize) {
        let (count, context, use_dma_stage, cv) = {
            let Ok(mut guard) = arena_arc.lock() else {
                return;
            };
            let free_in_active = guard
                .slabs
                .len()
                .saturating_mul(BLOCKS_PER_SUPER_SLAB)
                .saturating_sub(guard.alloc.in_use_slots());
            let need = prewarm_slabs_needed(
                guard.slabs.len(),
                guard.ready_slabs.len(),
                guard.prewarm_in_flight,
                free_in_active,
                guard.alloc.max_slabs(),
                target_headroom_slabs,
            );
            if need == 0 {
                return;
            }
            guard.prewarm_in_flight += need;
            (
                need,
                guard.context.clone(),
                guard.use_dma_stage,
                guard.prewarm_cv.clone(),
            )
        };
        let weak = Arc::downgrade(arena_arc);
        let _ = std::thread::Builder::new()
            .name("glm5-cold-prewarm".into())
            .spawn(move || {
                for rem in (0..count).rev() {
                    let Some(strong) = weak.upgrade() else {
                        break;
                    };
                    let allocated = ColdSuperSlab::allocate(&context, use_dma_stage);
                    if let Ok(mut guard) = strong.lock() {
                        match allocated {
                            Ok(slab) => {
                                guard.ready_slabs.push(slab);
                                guard.prewarm_in_flight = guard.prewarm_in_flight.saturating_sub(1);
                            }
                            Err(_) => {
                                // Stop prewarming on allocation/pinning failure and release remaining reservations.
                                guard.prewarm_in_flight =
                                    guard.prewarm_in_flight.saturating_sub(rem + 1);
                                cv.notify_all();
                                break;
                            }
                        }
                    }
                    cv.notify_all();
                }
            });
    }

    fn alloc_slot_arc(arena_arc: &Arc<Mutex<Self>>) -> Result<(usize, u64)> {
        let cv = {
            let guard = arena_arc
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
            guard.prewarm_cv.clone()
        };
        let mut guard = arena_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
        let slot = guard.alloc.alloc_slot()?;
        let slab_idx = slot / BLOCKS_PER_SUPER_SLAB;
        while guard.slabs.len() <= slab_idx {
            if let Some(ready) = guard.ready_slabs.pop() {
                guard.slabs.push(ready);
                continue;
            }
            if guard.prewarm_in_flight > 0 {
                guard = cv.wait(guard).map_err(|_| {
                    candle_core::Error::Msg("shared cold arena mutex poisoned".into())
                })?;
                continue;
            }
            guard.prewarm_in_flight += 1;
            let ctx = guard.context.clone();
            let use_dma = guard.use_dma_stage;
            drop(guard);
            let res = ColdSuperSlab::allocate(&ctx, use_dma);
            guard = arena_arc
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
            guard.prewarm_in_flight = guard.prewarm_in_flight.saturating_sub(1);
            match res {
                Ok(slab) => {
                    if guard.slabs.len() <= slab_idx {
                        guard.slabs.push(slab);
                    } else {
                        guard.ready_slabs.push(slab);
                    }
                    cv.notify_all();
                }
                Err(err) => {
                    let slabs_len = guard.slabs.len();
                    guard.alloc.rollback_failed_slot(slot, slabs_len);
                    cv.notify_all();
                    return Err(err);
                }
            }
        }
        guard.next_gen = guard.next_gen.wrapping_add(1).max(1);
        let gen = guard.next_gen;
        if slot >= guard.slot_gens.len() {
            guard.slot_gens.resize(slot + 1, 0);
        }
        guard.slot_gens[slot] = gen;
        drop(guard);
        Self::maybe_spawn_prewarm(arena_arc, resolve_cold_prewarm_slabs());
        Ok((slot, gen))
    }

    fn release_slots(&mut self, slots: &[usize]) {
        self.alloc.release_slots(slots);
    }

    fn slot_ptrs(&self, global_slot: usize) -> (*mut u8, u64, u64) {
        let slab_idx = global_slot / BLOCKS_PER_SUPER_SLAB;
        let in_slab = global_slot % BLOCKS_PER_SUPER_SLAB;
        let frame_idx = in_slab / BLOCKS_PER_COLD_FRAME;
        let sub_idx = in_slab % BLOCKS_PER_COLD_FRAME;
        let byte_offset = frame_idx * COLD_FRAME_BYTES + sub_idx * BLOCK_TOTAL_BYTES;
        let slab = &self.slabs[slab_idx];
        let host_ptr = unsafe { slab.host_ptr.add(byte_offset) };
        if self.use_dma_stage {
            return (host_ptr, 0, 0);
        }
        let kv_dev_ptr = slab.dev_ptr + byte_offset as u64;
        let scale_dev_ptr = kv_dev_ptr + BLOCK_KV_BYTES as u64;
        (host_ptr, kv_dev_ptr, scale_dev_ptr)
    }
}

#[cfg(feature = "v100")]
static SHARED_COLD_ARENAS: OnceLock<Mutex<HashMap<usize, Arc<Mutex<SharedDevicemapColdArena>>>>> =
    OnceLock::new();

#[cfg(feature = "v100")]
static SHARED_COLD_BUDGET_MIB: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();

#[cfg(feature = "v100")]
pub fn configure_shared_cold_arena_budget_mib(device: &Device, mib: usize) -> Result<()> {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        return Ok(());
    };
    let budget_map = SHARED_COLD_BUDGET_MIB.get_or_init(|| Mutex::new(HashMap::new()));
    budget_map
        .lock()
        .map_err(|_| candle_core::Error::Msg("cold arena budget registry poisoned".into()))?
        .insert(gpu_id, mib);
    let context = device.as_cuda_device()?.cuda_stream().context().clone();
    let arena_arc = shared_cold_arena(device, &context)?;
    arena_arc
        .lock()
        .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?
        .set_budget_bytes(mib.saturating_mul(MIB_BYTES));
    SharedDevicemapColdArena::maybe_spawn_prewarm(&arena_arc, resolve_cold_prewarm_slabs());
    Ok(())
}

#[cfg(not(feature = "v100"))]
pub fn configure_shared_cold_arena_budget_mib(_device: &Device, _mib: usize) -> Result<()> {
    Ok(())
}

#[cfg(feature = "v100")]
#[allow(dead_code)]
pub(crate) fn purge_cold_arena(device: &Device) {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        return;
    };
    if let Some(map_mutex) = SHARED_COLD_ARENAS.get() {
        if let Ok(mut map) = map_mutex.lock() {
            if map
                .get(&gpu_id)
                .is_some_and(|arena| Arc::strong_count(arena) == 1)
            {
                map.remove(&gpu_id);
            }
        }
    }
}

#[cfg(feature = "v100")]
fn shared_cold_arena(
    device: &Device,
    context: &Arc<CudaContext>,
) -> Result<Arc<Mutex<SharedDevicemapColdArena>>> {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        candle_core::bail!("glm5 cold host-ram arena requires a CUDA device");
    };
    let configured_mib = SHARED_COLD_BUDGET_MIB
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|g| g.get(&gpu_id).copied());
    let budget_bytes = match configured_mib {
        Some(mib) => mib.saturating_mul(MIB_BYTES),
        None => resolve_cold_ram_budget_bytes(
            DEFAULT_STANDALONE_TP_FALLBACK,
            crate::models::glm5_next::prefix_cache::host_mem_available_bytes(),
        ),
    };
    let map_mutex = SHARED_COLD_ARENAS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex
        .lock()
        .map_err(|_| candle_core::Error::Msg("shared cold arena registry poisoned".into()))?;
    if let Some(arena) = map.get(&gpu_id) {
        return Ok(arena.clone());
    }
    let created = Arc::new(Mutex::new(SharedDevicemapColdArena::new(
        context.clone(),
        budget_bytes,
    )));
    map.insert(gpu_id, created.clone());
    Ok(created)
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
struct ColdBlockRef {
    block_idx: usize,
    global_slot: usize,
    gen: u64,
    host_ptr: *mut u8,
}

#[cfg(feature = "v100")]
struct SharedColdStageCache {
    hbm_base: sys::CUdeviceptr,
    lru: ColdStageLru,
    context: Arc<CudaContext>,
}

// Safety: SharedColdStageCache owns its HBM buffer and is accessed strictly behind a mutex.
#[cfg(feature = "v100")]
unsafe impl Send for SharedColdStageCache {}

#[cfg(feature = "v100")]
impl SharedColdStageCache {
    fn new(context: Arc<CudaContext>, slots: usize) -> Result<Self> {
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let bytes = slots.max(1) * BLOCK_TOTAL_BYTES;
        let mut hbm_base: sys::CUdeviceptr = 0;
        unsafe {
            sys::cuMemAlloc_v2(&mut hbm_base, bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        Ok(Self {
            hbm_base,
            lru: ColdStageLru::new(slots),
            context,
        })
    }

    fn capacity(&self) -> usize {
        self.lru.capacity()
    }

    fn slot_ptrs(&self, slot_idx: usize) -> (u64, u64) {
        let kv = self.hbm_base as u64 + (slot_idx * BLOCK_TOTAL_BYTES) as u64;
        (kv, kv + BLOCK_KV_BYTES as u64)
    }

    fn stage_chunk(
        &mut self,
        blocks: &[ColdBlockRef],
        cu_stream: sys::CUstream,
    ) -> Result<Vec<DirEntry>> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let keys: Vec<(u64, usize)> = blocks.iter().map(|b| (b.gen, b.global_slot)).collect();
        let plan = self.lru.stage_batch(&keys)?;
        let mut updates = Vec::with_capacity(blocks.len());
        for (blk, slot_plan) in blocks.iter().zip(plan.iter()) {
            let (kv_ptr, scale_ptr) = self.slot_ptrs(slot_plan.slot_idx);
            if slot_plan.needs_htod {
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        kv_ptr as sys::CUdeviceptr,
                        blk.host_ptr.cast(),
                        BLOCK_TOTAL_BYTES,
                        cu_stream,
                    )
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                }
            }
            updates.push(DirEntry {
                block_idx: blk.block_idx,
                kv_ptr,
                scale_ptr,
            });
        }
        Ok(updates)
    }
}

#[cfg(feature = "v100")]
impl Drop for SharedColdStageCache {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() && self.hbm_base != 0 {
            unsafe {
                let _ = sys::cuMemFree_v2(self.hbm_base);
            }
        }
    }
}

#[cfg(feature = "v100")]
static SHARED_COLD_STAGE_CACHES: OnceLock<Mutex<HashMap<usize, Arc<Mutex<SharedColdStageCache>>>>> =
    OnceLock::new();

#[cfg(feature = "v100")]
fn shared_cold_stage_cache(
    device: &Device,
    context: &Arc<CudaContext>,
) -> Result<Arc<Mutex<SharedColdStageCache>>> {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        candle_core::bail!("glm5 cold stage cache requires a CUDA device");
    };
    let map_mutex = SHARED_COLD_STAGE_CACHES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex
        .lock()
        .map_err(|_| candle_core::Error::Msg("cold stage cache registry poisoned".into()))?;
    if let Some(cache) = map.get(&gpu_id) {
        return Ok(cache.clone());
    }
    let slots = resolve_cold_stage_cache_slots();
    let created = Arc::new(Mutex::new(SharedColdStageCache::new(
        context.clone(),
        slots,
    )?));
    map.insert(gpu_id, created.clone());
    Ok(created)
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug)]
struct PhysHotBlock {
    kv_ptr: u64,
}

#[cfg(feature = "v100")]
impl PhysHotBlock {
    fn ptrs(self) -> (u64, u64) {
        (self.kv_ptr, self.kv_ptr + BLOCK_KV_BYTES as u64)
    }
}

#[cfg(feature = "v100")]
struct HotBlockSlab {
    ptr: sys::CUdeviceptr,
}

#[cfg(feature = "v100")]
struct SharedHotBlockPool {
    gpu_id: usize,
    context: Arc<CudaContext>,
    slabs: Vec<HotBlockSlab>,
    free_blocks: Vec<PhysHotBlock>,
    allocated_blocks: usize,
    budget: ElasticHotPoolBudget,
    donors: HashMap<u64, Weak<Mutex<ColdLatentTierInner>>>,
}

// Safety: SharedHotBlockPool owns device memory pointers and is accessed behind a mutex.
#[cfg(feature = "v100")]
unsafe impl Send for SharedHotBlockPool {}

#[cfg(feature = "v100")]
impl SharedHotBlockPool {
    fn new(
        gpu_id: usize,
        context: Arc<CudaContext>,
        mla_layers: usize,
        max_hot_seqs: usize,
        floor_blocks_per_tier: usize,
    ) -> Self {
        Self {
            gpu_id,
            context,
            slabs: Vec::new(),
            free_blocks: Vec::new(),
            allocated_blocks: 0,
            budget: ElasticHotPoolBudget::new(mla_layers, max_hot_seqs, floor_blocks_per_tier),
            donors: HashMap::new(),
        }
    }

    fn register_tier(
        &mut self,
        tier_id: u64,
        cfg: TierConfig,
        weak: Weak<Mutex<ColdLatentTierInner>>,
    ) {
        let floor_blocks = cfg.sink_blocks + cfg.ring_slots;
        self.budget
            .update_geometry(loaded_mla_layers(self.gpu_id), floor_blocks);
        self.budget
            .register_tier(tier_id, cfg.hot_window_blocks, EVICT_LOOKAHEAD_BLOCKS);
        self.donors.insert(tier_id, weak);
    }

    fn unregister_tier(&mut self, tier_id: u64) {
        self.budget.unregister_tier(tier_id);
        self.donors.remove(&tier_id);
    }

    fn set_active(&mut self, tier_id: u64, active: bool) {
        self.budget.set_active(tier_id, active);
    }

    fn limits_for(&self, tier_id: u64) -> Option<ElasticTierLimits> {
        self.budget.limits_for(tier_id)
    }

    fn available_for(&self) -> usize {
        self.budget.remaining_capacity()
    }

    fn alloc_block(&mut self, tier_id: u64) -> Result<Option<PhysHotBlock>> {
        if !self.budget.note_acquire(tier_id, 1) {
            return Ok(None);
        }
        if let Some(blk) = self.free_blocks.pop() {
            return Ok(Some(blk));
        }
        let max_total = self.budget.max_total_blocks();
        let rem = max_total.saturating_sub(self.allocated_blocks);
        if rem == 0 {
            self.budget.note_release(tier_id, 1);
            return Ok(None);
        }
        let take = HOT_POOL_SLAB_BLOCKS.min(rem);
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let mut ptr: sys::CUdeviceptr = 0;
        let bytes = take * BLOCK_TOTAL_BYTES;
        if let Err(err) = unsafe { sys::cuMemAlloc_v2(&mut ptr, bytes) }.result() {
            self.budget.note_release(tier_id, 1);
            return Err(candle_core::Error::wrap(err));
        }
        self.slabs.push(HotBlockSlab { ptr });
        self.allocated_blocks += take;
        for i in (1..take).rev() {
            self.free_blocks.push(PhysHotBlock {
                kv_ptr: ptr as u64 + (i * BLOCK_TOTAL_BYTES) as u64,
            });
        }
        Ok(Some(PhysHotBlock { kv_ptr: ptr as u64 }))
    }

    fn release_blocks(&mut self, tier_id: u64, blocks: &[PhysHotBlock]) {
        if blocks.is_empty() {
            return;
        }
        self.free_blocks.extend_from_slice(blocks);
        self.budget.note_release(tier_id, blocks.len());
    }

    fn ensure_capacity(
        pool_arc: &Arc<Mutex<Self>>,
        requester_id: u64,
        needed: usize,
        device: &Device,
    ) -> Result<()> {
        if needed == 0 {
            return Ok(());
        }
        let donors: Vec<(Arc<Mutex<ColdLatentTierInner>>, usize)> = {
            let mut pool = pool_arc
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared hot pool mutex poisoned".into()))?;
            let plan = pool.budget.reclaim_plan(requester_id, needed);
            if plan.is_empty() {
                return Ok(());
            }
            let mut upgraded = Vec::with_capacity(plan.len());
            for (donor_id, want) in plan {
                if let Some(weak) = pool.donors.get(&donor_id) {
                    if let Some(arc) = weak.upgrade() {
                        upgraded.push((arc, want));
                    } else {
                        pool.donors.remove(&donor_id);
                    }
                }
            }
            upgraded
        };
        // Lock donors one at a time without holding the pool lock to keep lock ordering acyclic.
        for (donor_arc, want) in donors {
            if let Ok(mut donor) = donor_arc.lock() {
                let _ = donor.reclaim_borrowed_blocks(want, device);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
impl Drop for SharedHotBlockPool {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        for slab in self.slabs.drain(..) {
            if slab.ptr != 0 {
                unsafe {
                    let _ = sys::cuMemFree_v2(slab.ptr);
                }
            }
        }
    }
}

#[cfg(feature = "v100")]
static SHARED_HOT_POOLS: OnceLock<Mutex<HashMap<usize, Arc<Mutex<SharedHotBlockPool>>>>> =
    OnceLock::new();

#[cfg(feature = "v100")]
static NEXT_TIER_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "v100")]
fn shared_hot_pool(
    device: &Device,
    context: &Arc<CudaContext>,
    cfg: TierConfig,
) -> Result<Arc<Mutex<SharedHotBlockPool>>> {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        candle_core::bail!("glm5 shared hot block pool requires a CUDA device");
    };
    let map_mutex = SHARED_HOT_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex
        .lock()
        .map_err(|_| candle_core::Error::Msg("shared hot pool registry poisoned".into()))?;
    if let Some(pool) = map.get(&gpu_id) {
        return Ok(pool.clone());
    }
    let created = Arc::new(Mutex::new(SharedHotBlockPool::new(
        gpu_id,
        context.clone(),
        loaded_mla_layers(gpu_id),
        resolve_max_hot_seqs(),
        cfg.sink_blocks + cfg.ring_slots,
    )));
    map.insert(gpu_id, created.clone());
    Ok(created)
}

#[cfg(feature = "v100")]
struct CompactWorkspace {
    compact_latent_i8: Tensor,
    compact_cap: usize,
    subtile_rows: usize,
    remapped_pools: Tensor,
    remapped_tokens: Tensor,
    unique_pools: Tensor,
    subtile_counts: Tensor,
    compact_past: Tensor,
    used_block_mask: Tensor,
    work_kv_dir: sys::CUdeviceptr,
    work_scale_dir: sys::CUdeviceptr,
    work_dir_cap_blocks: usize,
    host_readback: *mut u32,
    readback_done: sys::CUevent,
    context: Arc<CudaContext>,
}

// Safety: CompactWorkspace owns pinned host readback and device buffers accessed behind a mutex.
#[cfg(feature = "v100")]
unsafe impl Send for CompactWorkspace {}

#[cfg(feature = "v100")]
impl CompactWorkspace {
    fn new(device: &Device) -> Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let subtile_rows = resolve_prefill_subtile_rows();
        let compact_cap = compact_workspace_tokens(subtile_rows);
        let mut raw_rb: *mut c_void = std::ptr::null_mut();
        unsafe {
            sys::cuMemHostAlloc(
                &mut raw_rb,
                STAGE_READBACK_WORDS * std::mem::size_of::<u32>(),
                sys::CU_MEMHOSTALLOC_PORTABLE,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
        let readback_done = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(|e| {
                unsafe {
                    let _ = sys::cuMemFreeHost(raw_rb);
                }
                candle_core::Error::wrap(e)
            })?;
        Ok(Self {
            compact_latent_i8: Tensor::zeros(
                (1, compact_cap, LATENT_I8_ROW_BYTES),
                DType::U8,
                device,
            )?,
            compact_cap,
            subtile_rows,
            remapped_pools: Tensor::zeros((subtile_rows, TOPK_POOLS), DType::I32, device)?,
            remapped_tokens: Tensor::zeros((subtile_rows, TOPK_TOKENS), DType::I32, device)?,
            unique_pools: Tensor::zeros(MAX_TIER_POOLS, DType::I32, device)?,
            subtile_counts: Tensor::zeros(SUBTILE_COUNT_CAP, DType::I32, device)?,
            compact_past: Tensor::zeros(1, DType::I32, device)?,
            used_block_mask: Tensor::zeros(BLOCK_MASK_WORDS, DType::U32, device)?,
            work_kv_dir: 0,
            work_scale_dir: 0,
            work_dir_cap_blocks: 0,
            host_readback: raw_rb.cast::<u32>(),
            readback_done,
            context,
        })
    }

    fn ensure_work_dir(&mut self, max_blocks: usize) -> Result<(u64, u64)> {
        if self.work_dir_cap_blocks >= max_blocks && self.work_kv_dir != 0 {
            return Ok((self.work_kv_dir as u64, self.work_scale_dir as u64));
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let bytes = max_blocks.max(1) * std::mem::size_of::<u64>();
        let mut new_kv: sys::CUdeviceptr = 0;
        let mut new_sc: sys::CUdeviceptr = 0;
        unsafe {
            sys::cuMemAlloc_v2(&mut new_kv, bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            if let Err(err) = sys::cuMemAlloc_v2(&mut new_sc, bytes).result() {
                let _ = sys::cuMemFree_v2(new_kv);
                return Err(candle_core::Error::wrap(err));
            }
            if self.work_kv_dir != 0 {
                let _ = sys::cuMemFree_v2(self.work_kv_dir);
            }
            if self.work_scale_dir != 0 {
                let _ = sys::cuMemFree_v2(self.work_scale_dir);
            }
        }
        self.work_kv_dir = new_kv;
        self.work_scale_dir = new_sc;
        self.work_dir_cap_blocks = max_blocks;
        Ok((self.work_kv_dir as u64, self.work_scale_dir as u64))
    }

    fn readback_mask_and_count(
        &self,
        count_view: &Tensor,
        cu_stream: sys::CUstream,
    ) -> Result<([u32; BLOCK_MASK_WORDS], usize)> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let mask_ptr = kernels::ptr(&self.used_block_mask)?;
        let count_ptr = kernels::ptr(count_view)?;
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                self.host_readback.cast(),
                mask_ptr as sys::CUdeviceptr,
                BLOCK_MASK_WORDS * std::mem::size_of::<u32>(),
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyDtoHAsync_v2(
                self.host_readback.add(BLOCK_MASK_WORDS).cast(),
                count_ptr as sys::CUdeviceptr,
                std::mem::size_of::<u32>(),
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            sys::cuEventRecord(self.readback_done, cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuEventSynchronize(self.readback_done)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        let mut mask = [0u32; BLOCK_MASK_WORDS];
        unsafe {
            std::ptr::copy_nonoverlapping(self.host_readback, mask.as_mut_ptr(), BLOCK_MASK_WORDS);
            let raw_count = *self.host_readback.add(BLOCK_MASK_WORDS) as i32;
            Ok((mask, raw_count.max(0) as usize))
        }
    }
}

#[cfg(feature = "v100")]
impl Drop for CompactWorkspace {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        unsafe {
            let _ = result::event::destroy(self.readback_done);
            if !self.host_readback.is_null() {
                let _ = sys::cuMemFreeHost(self.host_readback.cast());
            }
            if self.work_kv_dir != 0 {
                let _ = sys::cuMemFree_v2(self.work_kv_dir);
            }
            if self.work_scale_dir != 0 {
                let _ = sys::cuMemFree_v2(self.work_scale_dir);
            }
        }
    }
}

#[cfg(feature = "v100")]
static COMPACT_WORKSPACES: OnceLock<Mutex<HashMap<usize, Arc<Mutex<CompactWorkspace>>>>> =
    OnceLock::new();

#[cfg(feature = "v100")]
pub(crate) fn purge_compact_workspace(device: &Device) {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        return;
    };
    if let Some(map_mutex) = COMPACT_WORKSPACES.get() {
        if let Ok(mut map) = map_mutex.lock() {
            if map
                .get(&gpu_id)
                .is_some_and(|ws| Arc::strong_count(ws) == 1)
            {
                map.remove(&gpu_id);
            }
        }
    }
    if let Some(map_mutex) = SHARED_COLD_STAGE_CACHES.get() {
        if let Ok(mut map) = map_mutex.lock() {
            if map
                .get(&gpu_id)
                .is_some_and(|cache| Arc::strong_count(cache) == 1)
            {
                map.remove(&gpu_id);
            }
        }
    }
    if let Some(map_mutex) = SHARED_HOT_POOLS.get() {
        if let Ok(mut map) = map_mutex.lock() {
            if map
                .get(&gpu_id)
                .is_some_and(|pool| Arc::strong_count(pool) == 1)
            {
                map.remove(&gpu_id);
            }
        }
    }
}

#[cfg(feature = "v100")]
fn shared_compact_workspace(device: &Device) -> Result<Arc<Mutex<CompactWorkspace>>> {
    let DeviceLocation::Cuda { gpu_id } = device.location() else {
        candle_core::bail!("glm5 cold tier compact workspace requires a CUDA device");
    };
    let map_mutex = COMPACT_WORKSPACES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex
        .lock()
        .map_err(|_| candle_core::Error::Msg("compact workspace registry poisoned".into()))?;
    if let Some(ws) = map.get(&gpu_id) {
        return Ok(ws.clone());
    }
    let created = Arc::new(Mutex::new(CompactWorkspace::new(device)?));
    map.insert(gpu_id, created.clone());
    Ok(created)
}

#[cfg(feature = "v100")]
struct ColdLatentTierInner {
    tier_id: u64,
    planner: TierBlockPlanner,
    sink_phys: Option<PhysHotBlock>,
    ring_phys: Vec<Option<PhysHotBlock>>,
    d_kv_dir: sys::CUdeviceptr,
    d_scale_dir: sys::CUdeviceptr,
    offload_stream: sys::CUstream,
    compute_ready: sys::CUevent,
    evict_done: Vec<sys::CUevent>,
    hot_pool: Arc<Mutex<SharedHotBlockPool>>,
    cold_arena: Arc<Mutex<SharedDevicemapColdArena>>,
    local_to_global_cold: Vec<Option<(usize, u64)>>,
    evicted_cold_blocks: Arc<AtomicUsize>,
    last_sealed_tok: usize,
    workspace: Arc<Mutex<CompactWorkspace>>,
    context: Arc<CudaContext>,
}

#[cfg(feature = "v100")]
unsafe impl Send for ColdLatentTierInner {}

#[cfg(feature = "v100")]
impl ColdLatentTierInner {
    fn new(
        device: &Device,
        cfg: TierConfig,
        tier_id: u64,
        hot_pool: Arc<Mutex<SharedHotBlockPool>>,
        cold_arena: Arc<Mutex<SharedDevicemapColdArena>>,
        evicted_cold_blocks: Arc<AtomicUsize>,
    ) -> Result<Self> {
        let cuda_dev = device.as_cuda_device()?;
        let context = cuda_dev.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;

        let dir_bytes = cfg.max_blocks * std::mem::size_of::<u64>();
        let mut d_kv_dir: sys::CUdeviceptr = 0;
        let mut d_scale_dir: sys::CUdeviceptr = 0;

        unsafe {
            sys::cuMemAlloc_v2(&mut d_kv_dir, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            if let Err(err) = sys::cuMemAlloc_v2(&mut d_scale_dir, dir_bytes).result() {
                let _ = sys::cuMemFree_v2(d_kv_dir);
                return Err(candle_core::Error::wrap(err));
            }
            sys::cuMemsetD8_v2(d_kv_dir, 0, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8_v2(d_scale_dir, 0, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }

        let offload_stream = result::stream::create(result::stream::StreamKind::NonBlocking)
            .map_err(candle_core::Error::wrap)?;
        let compute_ready = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(candle_core::Error::wrap)?;
        let workspace = shared_compact_workspace(device)?;
        Ok(Self {
            tier_id,
            planner: TierBlockPlanner::new_elastic(cfg),
            sink_phys: None,
            ring_phys: Vec::new(),
            d_kv_dir,
            d_scale_dir,
            offload_stream,
            compute_ready,
            evict_done: Vec::new(),
            hot_pool,
            cold_arena,
            local_to_global_cold: Vec::new(),
            evicted_cold_blocks,
            last_sealed_tok: 0,
            workspace,
            context,
        })
    }

    fn ensure_slot_capacity(&mut self, ring_slot: usize) -> Result<()> {
        if ring_slot >= self.ring_phys.len() {
            self.ring_phys.resize(ring_slot + 1, None);
        }
        while self.evict_done.len() <= ring_slot {
            let ev = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                .map_err(candle_core::Error::wrap)?;
            self.evict_done.push(ev);
        }
        Ok(())
    }

    fn sync_cold_count(&self) {
        self.evicted_cold_blocks
            .store(self.planner.cold_blocks_count(), Ordering::Relaxed);
    }

    fn release_all_cold_slots(&mut self) {
        let to_release: Vec<usize> = self
            .local_to_global_cold
            .iter_mut()
            .filter_map(Option::take)
            .map(|(global_slot, _)| global_slot)
            .collect();
        self.local_to_global_cold.clear();
        if !to_release.is_empty() {
            if let Ok(mut arena) = self.cold_arena.lock() {
                arena.release_slots(&to_release);
            }
        }
    }

    fn release_all_hot_blocks(&mut self) {
        let mut released = Vec::new();
        if let Some(sink) = self.sink_phys.take() {
            released.push(sink);
        }
        for slot in &mut self.ring_phys {
            if let Some(blk) = slot.take() {
                released.push(blk);
            }
        }
        if let Ok(mut pool) = self.hot_pool.lock() {
            if !released.is_empty() {
                pool.release_blocks(self.tier_id, &released);
            }
            pool.set_active(self.tier_id, false);
        }
    }

    fn block_table(&self) -> TierBlockTable {
        TierBlockTable {
            kv_block_ptrs: self.d_kv_dir as u64,
            scale_block_ptrs: self.d_scale_dir as u64,
            max_blocks: self.planner.config().max_blocks,
        }
    }

    fn grow_directory(&mut self, new_tokens: usize, device: &Device) -> Result<()> {
        let new_max_blocks = new_tokens.max(1).div_ceil(BLOCK_TOKENS);
        let old_max_blocks = self.planner.config().max_blocks;
        if new_max_blocks <= old_max_blocks {
            return Ok(());
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let old_bytes = old_max_blocks * std::mem::size_of::<u64>();
        let new_bytes = new_max_blocks * std::mem::size_of::<u64>();
        let cu_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        let mut new_kv_dir: sys::CUdeviceptr = 0;
        let mut new_scale_dir: sys::CUdeviceptr = 0;
        unsafe {
            sys::cuMemAlloc_v2(&mut new_kv_dir, new_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemAlloc_v2(&mut new_scale_dir, new_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8Async(new_kv_dir, 0, new_bytes, cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8Async(new_scale_dir, 0, new_bytes, cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyDtoDAsync_v2(new_kv_dir, self.d_kv_dir, old_bytes, cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyDtoDAsync_v2(new_scale_dir, self.d_scale_dir, old_bytes, cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuStreamSynchronize(cu_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            let _ = sys::cuMemFree_v2(self.d_kv_dir);
            let _ = sys::cuMemFree_v2(self.d_scale_dir);
        }
        self.d_kv_dir = new_kv_dir;
        self.d_scale_dir = new_scale_dir;
        self.planner.grow(new_max_blocks);
        Ok(())
    }

    fn execute_actions(
        &mut self,
        actions: Vec<PlanAction>,
        cu_compute: sys::CUstream,
        reserved: &mut Vec<PhysHotBlock>,
    ) -> Result<()> {
        if actions.is_empty() {
            return Ok(());
        }
        self.sync_cold_count();

        let mut resolved_cold: Vec<(usize, (*mut u8, u64, u64))> = Vec::new();
        let needs_arena = actions.iter().any(|a| {
            matches!(
                a,
                PlanAction::StartEvict { .. }
                    | PlanAction::FinishEvict { .. }
                    | PlanAction::WaitAndFinishEvict { .. }
            )
        });
        if needs_arena {
            for action in &actions {
                if let PlanAction::StartEvict { cold_slot, .. } = *action {
                    if cold_slot >= self.local_to_global_cold.len() {
                        self.local_to_global_cold.resize(cold_slot + 1, None);
                    }
                    if self.local_to_global_cold[cold_slot].is_none() {
                        let global = SharedDevicemapColdArena::alloc_slot_arc(&self.cold_arena)?;
                        self.local_to_global_cold[cold_slot] = Some(global);
                    }
                }
            }
            let arena = self
                .cold_arena
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
            for action in &actions {
                let local_slot = match *action {
                    PlanAction::StartEvict { cold_slot, .. }
                    | PlanAction::FinishEvict { cold_slot, .. }
                    | PlanAction::WaitAndFinishEvict { cold_slot, .. } => cold_slot,
                    PlanAction::MapSink { .. }
                    | PlanAction::AllocHotSlot { .. }
                    | PlanAction::ReleaseHotSlot { .. }
                    | PlanAction::MapHot { .. } => continue,
                };
                if resolved_cold.iter().any(|&(k, _)| k == local_slot) {
                    continue;
                }
                let (global_slot, _) = self
                    .local_to_global_cold
                    .get(local_slot)
                    .and_then(|s| *s)
                    .ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "missing global cold slot mapping for local slot {local_slot}"
                    ))
                })?;
                resolved_cold.push((local_slot, arena.slot_ptrs(global_slot)));
            }
        }
        let lookup_cold = |local_slot: usize| -> (*mut u8, u64, u64) {
            resolved_cold
                .iter()
                .find(|&&(k, _)| k == local_slot)
                .map(|&(_, v)| v)
                .expect("cold slot resolved above")
        };

        let mut dir_updates = Vec::with_capacity(actions.len());
        let mut released_phys = Vec::new();
        let mut recorded_compute_ready = false;

        let flush_updates =
            |updates: &mut Vec<DirEntry>, d_kv: u64, d_sc: u64, s: sys::CUstream| -> Result<()> {
                if !updates.is_empty() {
                    tier_kernels::update_block_dir(d_kv, d_sc, updates, s as i64)?;
                    updates.clear();
                }
                Ok(())
            };

        for action in actions {
            match action {
                PlanAction::MapSink { block_idx } => {
                    if self.sink_phys.is_none() {
                        let blk = match reserved.pop() {
                            Some(blk) => blk,
                            None => self
                                .hot_pool
                                .lock()
                                .map_err(|_| {
                                    candle_core::Error::Msg("shared hot pool mutex poisoned".into())
                                })?
                                .alloc_block(self.tier_id)?
                                .ok_or_else(|| {
                                    candle_core::Error::Msg(
                                        "shared hot pool exhausted allocating sink block".into(),
                                    )
                                })?,
                        };
                        self.sink_phys = Some(blk);
                    }
                    let (kv_ptr, scale_ptr) = self.sink_phys.expect("sink allocated").ptrs();
                    dir_updates.push(DirEntry {
                        block_idx,
                        kv_ptr,
                        scale_ptr,
                    });
                }
                PlanAction::AllocHotSlot { ring_slot } => {
                    self.ensure_slot_capacity(ring_slot)?;
                    if self.ring_phys[ring_slot].is_none() {
                        let blk = match reserved.pop() {
                            Some(blk) => blk,
                            None => self
                                .hot_pool
                                .lock()
                                .map_err(|_| {
                                    candle_core::Error::Msg("shared hot pool mutex poisoned".into())
                                })?
                                .alloc_block(self.tier_id)?
                                .ok_or_else(|| {
                                    candle_core::Error::Msg(
                                        "shared hot pool exhausted allocating ring block".into(),
                                    )
                                })?,
                        };
                        self.ring_phys[ring_slot] = Some(blk);
                    }
                }
                PlanAction::ReleaseHotSlot { ring_slot } => {
                    if let Some(blk) = self.ring_phys.get_mut(ring_slot).and_then(Option::take) {
                        released_phys.push(blk);
                    }
                }
                PlanAction::FinishEvict {
                    block_idx,
                    cold_slot,
                } => {
                    let (_, kv_ptr, scale_ptr) = lookup_cold(cold_slot);
                    dir_updates.push(DirEntry {
                        block_idx,
                        kv_ptr,
                        scale_ptr,
                    });
                }
                PlanAction::StartEvict {
                    block_idx: _,
                    ring_slot,
                    cold_slot,
                } => {
                    self.ensure_slot_capacity(ring_slot)?;
                    let (host_dst, _, _) = lookup_cold(cold_slot);
                    let (hbm_src, _) = self.ring_phys[ring_slot]
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "missing hot block for evicting ring slot {ring_slot}"
                            ))
                        })?
                        .ptrs();
                    unsafe {
                        if !recorded_compute_ready {
                            sys::cuEventRecord(self.compute_ready, cu_compute)
                                .result()
                                .map_err(candle_core::Error::wrap)?;
                            sys::cuStreamWaitEvent(self.offload_stream, self.compute_ready, 0)
                                .result()
                                .map_err(candle_core::Error::wrap)?;
                            recorded_compute_ready = true;
                        }
                        sys::cuMemcpyDtoHAsync_v2(
                            host_dst.cast(),
                            hbm_src as sys::CUdeviceptr,
                            BLOCK_TOTAL_BYTES,
                            self.offload_stream,
                        )
                        .result()
                        .map_err(candle_core::Error::wrap)?;
                        sys::cuEventRecord(self.evict_done[ring_slot], self.offload_stream)
                            .result()
                            .map_err(candle_core::Error::wrap)?;
                    }
                }
                PlanAction::WaitAndFinishEvict {
                    ring_slot,
                    block_idx,
                    cold_slot,
                } => {
                    flush_updates(
                        &mut dir_updates,
                        self.d_kv_dir as u64,
                        self.d_scale_dir as u64,
                        cu_compute,
                    )?;
                    unsafe {
                        sys::cuStreamWaitEvent(cu_compute, self.evict_done[ring_slot], 0)
                            .result()
                            .map_err(candle_core::Error::wrap)?;
                    }
                    let (_, kv_ptr, scale_ptr) = lookup_cold(cold_slot);
                    dir_updates.push(DirEntry {
                        block_idx,
                        kv_ptr,
                        scale_ptr,
                    });
                }
                PlanAction::MapHot {
                    block_idx,
                    ring_slot,
                    wait_prev_evict,
                } => {
                    if wait_prev_evict {
                        flush_updates(
                            &mut dir_updates,
                            self.d_kv_dir as u64,
                            self.d_scale_dir as u64,
                            cu_compute,
                        )?;
                        unsafe {
                            sys::cuStreamWaitEvent(cu_compute, self.evict_done[ring_slot], 0)
                                .result()
                                .map_err(candle_core::Error::wrap)?;
                        }
                    }
                    let (kv_ptr, scale_ptr) = self.ring_phys[ring_slot]
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "missing hot block for mapped ring slot {ring_slot}"
                            ))
                        })?
                        .ptrs();
                    dir_updates.push(DirEntry {
                        block_idx,
                        kv_ptr,
                        scale_ptr,
                    });
                }
            }
        }

        flush_updates(
            &mut dir_updates,
            self.d_kv_dir as u64,
            self.d_scale_dir as u64,
            cu_compute,
        )?;
        if !released_phys.is_empty() {
            if let Ok(mut pool) = self.hot_pool.lock() {
                pool.release_blocks(self.tier_id, &released_phys);
            }
        }
        Ok(())
    }

    fn reclaim_borrowed_blocks(&mut self, max_reclaim: usize, device: &Device) -> Result<usize> {
        let cuda_stream = device.as_cuda_device()?.cuda_stream();
        let capture = cuda_stream
            .capture_status()
            .map_err(candle_core::Error::wrap)?;
        if capture != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Ok(0);
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let actions = self.planner.plan_reclaim(max_reclaim, self.last_sealed_tok);
        let released = actions
            .iter()
            .filter(|a| matches!(a, PlanAction::ReleaseHotSlot { .. }))
            .count();
        let mut no_reserved = Vec::new();
        self.execute_actions(actions, cuda_stream.cu_stream(), &mut no_reserved)?;
        Ok(released)
    }

    fn prepare_window(
        &mut self,
        write_start_tok: usize,
        write_len_tok: usize,
        sealed_before_tok: usize,
        device: &Device,
    ) -> Result<()> {
        let cuda_stream = device.as_cuda_device()?.cuda_stream();
        let capture = cuda_stream
            .capture_status()
            .map_err(candle_core::Error::wrap)?;
        if capture != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Ok(());
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        if sealed_before_tok > self.last_sealed_tok {
            self.last_sealed_tok = sealed_before_tok;
        }
        let (target_hot, target_ring, mut reserved, may_mutate_fail) = {
            let mut pool = self
                .hot_pool
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared hot pool mutex poisoned".into()))?;
            if write_len_tok > 0 {
                pool.set_active(self.tier_id, true);
            }
            let limits = pool.limits_for(self.tier_id).unwrap_or(ElasticTierLimits {
                target_hot_window_blocks: self.planner.config().hot_window_blocks,
                target_ring_slots: self.planner.config().ring_slots,
                floor_total_blocks: self.planner.config().sink_blocks
                    + self.planner.config().ring_slots,
            });
            let max_alloc = self.planner.blocks_needed_for(
                write_start_tok,
                write_len_tok,
                limits.target_ring_slots,
            );
            let mut reserved = Vec::with_capacity(max_alloc);
            for _ in 0..max_alloc {
                match pool.alloc_block(self.tier_id) {
                    Ok(Some(blk)) => reserved.push(blk),
                    Ok(None) => break,
                    Err(err) => {
                        pool.release_blocks(self.tier_id, &reserved);
                        return Err(err);
                    }
                }
            }
            let sink_need = usize::from(self.sink_phys.is_none());
            if sink_need > reserved.len() {
                pool.release_blocks(self.tier_id, &reserved);
                candle_core::bail!("shared hot pool exhausted allocating sink block");
            }
            let avail_for_ring = reserved.len() - sink_need;
            let pool_remaining = if reserved.len() < max_alloc {
                0
            } else {
                pool.available_for()
            };
            let (eff_hot, eff_ring) = effective_elastic_limits(
                limits,
                self.planner.live_ring_slots(),
                avail_for_ring,
                pool_remaining,
            );
            let may_fail = max_alloc > 0 || eff_ring < self.planner.config().ring_slots;
            (eff_hot, eff_ring, reserved, may_fail)
        };

        let prev_planner = may_mutate_fail.then(|| self.planner.clone());
        let cu_compute = cuda_stream.cu_stream();
        let evict_events = &self.evict_done;
        let actions = match self.planner.prepare_window_elastic(
            write_start_tok,
            write_len_tok,
            sealed_before_tok,
            target_hot,
            target_ring,
            |ring_slot| {
                evict_events.get(ring_slot).is_none_or(|&ev| unsafe {
                    sys::cuEventQuery(ev) == sys::CUresult::CUDA_SUCCESS
                })
            },
        ) {
            Ok(actions) => actions,
            Err(err) => {
                if let Some(prev) = prev_planner {
                    self.planner = prev;
                }
                if !reserved.is_empty() {
                    if let Ok(mut pool) = self.hot_pool.lock() {
                        pool.release_blocks(self.tier_id, &reserved);
                    }
                }
                return Err(err);
            }
        };
        let res = self.execute_actions(actions, cu_compute, &mut reserved);
        if !reserved.is_empty() {
            if let Ok(mut pool) = self.hot_pool.lock() {
                pool.release_blocks(self.tier_id, &reserved);
            }
        }
        res
    }

    fn collect_cold_blocks_from_mask(
        &self,
        mask: &[u32; BLOCK_MASK_WORDS],
    ) -> Result<Vec<ColdBlockRef>> {
        let arena = self
            .cold_arena
            .lock()
            .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
        let max_blocks = self.planner.config().max_blocks;
        let mut out = Vec::new();
        for (w, &word_init) in mask.iter().enumerate() {
            let mut word = word_init;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let blk = w * 32 + bit;
                if blk < max_blocks {
                    if let BlockResidency::Cold { cold_slot } = self.planner.residency(blk) {
                        if let Some((global_slot, gen)) =
                            self.local_to_global_cold.get(cold_slot).and_then(|s| *s)
                        {
                            let (host_ptr, _, _) = arena.slot_ptrs(global_slot);
                            out.push(ColdBlockRef {
                                block_idx: blk,
                                global_slot,
                                gen,
                                host_ptr,
                            });
                        }
                    }
                }
                word &= word - 1;
            }
        }
        Ok(out)
    }

    fn collect_cold_blocks_in_range(
        &self,
        start_blk: usize,
        end_blk: usize,
    ) -> Result<Vec<ColdBlockRef>> {
        let arena = self
            .cold_arena
            .lock()
            .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
        let limit = end_blk.min(self.planner.config().max_blocks);
        let mut out = Vec::new();
        for blk in start_blk..limit {
            if let BlockResidency::Cold { cold_slot } = self.planner.residency(blk) {
                if let Some((global_slot, gen)) =
                    self.local_to_global_cold.get(cold_slot).and_then(|s| *s)
                {
                    let (host_ptr, _, _) = arena.slot_ptrs(global_slot);
                    out.push(ColdBlockRef {
                        block_idx: blk,
                        global_slot,
                        gen,
                        host_ptr,
                    });
                }
            }
        }
        Ok(out)
    }
}

#[cfg(feature = "v100")]
impl Drop for ColdLatentTierInner {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            self.release_all_cold_slots();
            self.release_all_hot_blocks();
            if let Ok(mut pool) = self.hot_pool.lock() {
                pool.unregister_tier(self.tier_id);
            }
            return;
        }
        unsafe {
            let _ = sys::cuStreamSynchronize(self.offload_stream);
        }
        // Release global cold slots and shared hot blocks only after syncing offload DMAs.
        self.release_all_cold_slots();
        self.release_all_hot_blocks();
        if let Ok(mut pool) = self.hot_pool.lock() {
            pool.unregister_tier(self.tier_id);
        }
        unsafe {
            for &ev in &self.evict_done {
                let _ = result::event::destroy(ev);
            }
            let _ = result::event::destroy(self.compute_ready);
            let _ = result::stream::destroy(self.offload_stream);
            let _ = sys::cuMemFree_v2(self.d_kv_dir);
            let _ = sys::cuMemFree_v2(self.d_scale_dir);
        }
    }
}

#[cfg(feature = "v100")]
#[derive(Clone)]
pub(crate) struct ColdLatentTier {
    inner: Arc<Mutex<ColdLatentTierInner>>,
    evicted_cold_blocks: Arc<AtomicUsize>,
    tier_id: u64,
    hot_pool: Arc<Mutex<SharedHotBlockPool>>,
    cold_arena: Arc<Mutex<SharedDevicemapColdArena>>,
}

#[cfg(feature = "v100")]
impl std::fmt::Debug for ColdLatentTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cfg = self.inner.lock().ok().map(|g| g.planner.config());
        f.debug_struct("ColdLatentTier")
            .field("config", &cfg)
            .field(
                "evicted_cold_blocks",
                &self.evicted_cold_blocks.load(Ordering::Relaxed),
            )
            .finish()
    }
}

#[cfg(feature = "v100")]
impl ColdLatentTier {
    pub(super) fn maybe_new(
        device: &Device,
        batch: usize,
        capacity_tokens: usize,
        format: Glm5NextKvFormat,
    ) -> Result<Option<Self>> {
        let Some(cfg) =
            TierConfig::resolve(batch, capacity_tokens, format, HotWindowPolicy::from_env())
        else {
            return Ok(None);
        };
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        let tier_id = NEXT_TIER_ID.fetch_add(1, Ordering::Relaxed);
        let hot_pool = shared_hot_pool(device, &context, cfg)?;
        let cold_arena = shared_cold_arena(device, &context)?;
        let evicted_cold_blocks = Arc::new(AtomicUsize::new(0));
        let inner = Arc::new(Mutex::new(ColdLatentTierInner::new(
            device,
            cfg,
            tier_id,
            hot_pool.clone(),
            cold_arena.clone(),
            evicted_cold_blocks.clone(),
        )?));
        hot_pool
            .lock()
            .map_err(|_| candle_core::Error::Msg("shared hot pool mutex poisoned".into()))?
            .register_tier(tier_id, cfg, Arc::downgrade(&inner));
        Ok(Some(Self {
            inner,
            evicted_cold_blocks,
            tier_id,
            hot_pool,
            cold_arena,
        }))
    }

    pub fn has_evicted_cold_blocks(&self) -> bool {
        self.evicted_cold_blocks.load(Ordering::Relaxed) > 0
    }

    pub fn can_stay_hot_for_tree(&self, seqlen: usize) -> bool {
        if self.has_evicted_cold_blocks() {
            return false;
        }
        let Ok(guard) = self.inner.lock() else {
            return false;
        };
        let (limits, pool_remaining) = match self.hot_pool.lock() {
            Ok(pool) => {
                let limits = pool.limits_for(self.tier_id).unwrap_or(ElasticTierLimits {
                    target_hot_window_blocks: guard.planner.config().hot_window_blocks,
                    target_ring_slots: guard.planner.config().ring_slots,
                    floor_total_blocks: guard.planner.config().sink_blocks
                        + guard.planner.config().ring_slots,
                });
                (limits, pool.available_for())
            }
            Err(_) => return false,
        };
        let (eff_hot, eff_ring) =
            effective_elastic_limits(limits, guard.planner.live_ring_slots(), 0, pool_remaining);
        let cap = guard.planner.config().capacity_tokens();
        let map_len =
            (MAX_VERIFY_ROW_LOOKAHEAD_LIMIT + BLOCK_TOKENS).min(cap.saturating_sub(seqlen));
        guard
            .planner
            .can_stay_hot_for_window(seqlen, map_len, eff_hot, eff_ring)
    }

    pub(super) fn evicted_cold_counter(&self) -> Arc<AtomicUsize> {
        self.evicted_cold_blocks.clone()
    }

    pub(super) fn block_table(&self) -> Result<TierBlockTable> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .block_table())
    }

    pub(super) fn reset(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.context.bind_to_thread().is_ok() {
                unsafe {
                    let _ = sys::cuStreamSynchronize(guard.offload_stream);
                    for &ev in &guard.evict_done {
                        let _ = sys::cuEventSynchronize(ev);
                    }
                    let dir_bytes = guard.planner.config().max_blocks * std::mem::size_of::<u64>();
                    let _ = sys::cuMemsetD8_v2(guard.d_kv_dir, 0, dir_bytes);
                    let _ = sys::cuMemsetD8_v2(guard.d_scale_dir, 0, dir_bytes);
                }
            }
            guard.release_all_cold_slots();
            let _ = guard.planner.reset_elastic();
            guard.release_all_hot_blocks();
            guard.last_sealed_tok = 0;
            guard.sync_cold_count();
        }
    }

    pub(super) fn grow(&self, new_tokens: usize, device: &Device) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
        guard.grow_directory(new_tokens, device)
    }

    fn prepare_window_reclaiming(
        &self,
        write_start_tok: usize,
        write_len_tok: usize,
        sealed_before_tok: usize,
        device: &Device,
    ) -> Result<()> {
        let cuda_stream = device.as_cuda_device()?.cuda_stream();
        if cuda_stream
            .capture_status()
            .map_err(candle_core::Error::wrap)?
            != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Ok(());
        }
        let (need_blocks, approaching, hot_ready) = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
            if sealed_before_tok > guard.last_sealed_tok {
                guard.last_sealed_tok = sealed_before_tok;
            }
            let (limits, pool_remaining) = {
                let mut pool = self.hot_pool.lock().map_err(|_| {
                    candle_core::Error::Msg("shared hot pool mutex poisoned".into())
                })?;
                if write_len_tok > 0 {
                    pool.set_active(self.tier_id, true);
                }
                let limits = pool.limits_for(self.tier_id).unwrap_or(ElasticTierLimits {
                    target_hot_window_blocks: guard.planner.config().hot_window_blocks,
                    target_ring_slots: guard.planner.config().ring_slots,
                    floor_total_blocks: guard.planner.config().sink_blocks
                        + guard.planner.config().ring_slots,
                });
                (limits, pool.available_for())
            };
            let (eff_hot, eff_ring) = effective_elastic_limits(
                limits,
                guard.planner.live_ring_slots(),
                0,
                pool_remaining,
            );
            let hot_ready =
                guard
                    .planner
                    .window_hot_ready(write_start_tok, write_len_tok, eff_hot, eff_ring);
            let need = if hot_ready {
                0
            } else {
                guard.planner.blocks_needed_for(
                    write_start_tok,
                    write_len_tok,
                    limits.target_ring_slots,
                )
            };
            (
                need,
                guard
                    .planner
                    .approaching_hot_threshold(limits.target_hot_window_blocks),
                hot_ready,
            )
        };
        if approaching {
            SharedDevicemapColdArena::maybe_spawn_prewarm(
                &self.cold_arena,
                resolve_cold_prewarm_slabs(),
            );
        }
        if hot_ready {
            return Ok(());
        }
        if need_blocks > 0 {
            SharedHotBlockPool::ensure_capacity(&self.hot_pool, self.tier_id, need_blocks, device)?;
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
        guard.prepare_window(write_start_tok, write_len_tok, sealed_before_tok, device)
    }

    pub(super) fn prepare_step(
        &self,
        past: usize,
        new_tokens: usize,
        device: &Device,
    ) -> Result<()> {
        // Keep up to EVICT_LOOKAHEAD_BLOCKS extra blocks mapped ahead so captured decode graphs cross 1024 boundaries safely.
        let lookahead = if new_tokens <= MAX_VERIFY_ROW_LOOKAHEAD_LIMIT {
            BLOCK_TOKENS
        } else {
            0
        };
        let cap = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .planner
            .config()
            .capacity_tokens();
        let map_len = (new_tokens + lookahead).min(cap.saturating_sub(past));
        self.prepare_window_reclaiming(past, map_len, past, device)
    }

    pub(super) fn finish(
        &self,
        xp: &Tensor,
        w: &FinishWeights<'_>,
        store: &LatentCache,
        step: Step,
    ) -> Result<Finished> {
        self.prepare_step(step.past, step.tokens, xp.device())?;
        let table = self.block_table()?;
        tier_kernels::finish_tiered(xp, w, store, table, step)
    }

    pub(super) fn finish_verify(
        &self,
        xp: &Tensor,
        w: &FinishWeights<'_>,
        store: &LatentCache,
        step: Step,
    ) -> Result<Finished> {
        self.prepare_step(step.past, step.tokens, xp.device())?;
        let table = self.block_table()?;
        tier_kernels::finish_verify_tiered(xp, w, store, table, step)
    }

    pub(super) fn attention(
        &self,
        q_abs: &Tensor,
        store: &LatentCache,
        sel: Option<&Tensor>,
        step: Step,
        scale: f32,
        planned: AttnRows,
    ) -> Result<Tensor> {
        self.attention_with_mode(q_abs, store, sel, false, step, scale, planned)
    }

    fn use_dma_stage_now(&self) -> bool {
        self.has_evicted_cold_blocks()
            && self
                .cold_arena
                .lock()
                .map(|a| a.use_dma_stage())
                .unwrap_or(false)
    }

    pub(super) fn attention_with_mode(
        &self,
        q_abs: &Tensor,
        store: &LatentCache,
        topk: Option<&Tensor>,
        token_mode: bool,
        step: Step,
        scale: f32,
        planned: AttnRows,
    ) -> Result<Tensor> {
        let device = q_abs.device();
        let (table, ws_arc, context) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
            (
                guard.block_table(),
                guard.workspace.clone(),
                guard.context.clone(),
            )
        };
        let mut ws = ws_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("compact workspace mutex poisoned".into()))?;
        let use_dma = self.use_dma_stage_now();

        let d_past_ptr = store.past_device_ptr(step)?;
        if topk.is_none() || (d_past_ptr == 0 && step.past < SPARSE_GATHER_MIN_PAST) {
            if use_dma {
                let end_blk = step.total().div_ceil(BLOCK_TOKENS);
                let cold_blocks = self
                    .inner
                    .lock()
                    .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
                    .collect_cold_blocks_in_range(0, end_blk)?;
                if cold_blocks.is_empty() {
                    tier_kernels::gather_dense_prefix(
                        table,
                        step,
                        d_past_ptr,
                        &ws.compact_latent_i8,
                        ws.compact_cap,
                        device,
                    )?;
                } else {
                    let stage_arc = shared_cold_stage_cache(device, &context)?;
                    let mut stage = stage_arc.lock().map_err(|_| {
                        candle_core::Error::Msg("cold stage cache mutex poisoned".into())
                    })?;
                    let cu_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
                    let (work_kv, work_sc) = ws.ensure_work_dir(table.max_blocks)?;
                    let dir_bytes = table.max_blocks * std::mem::size_of::<u64>();
                    let work_table = TierBlockTable {
                        kv_block_ptrs: work_kv,
                        scale_block_ptrs: work_sc,
                        max_blocks: table.max_blocks,
                    };
                    let cap = stage.capacity();
                    for (pass_idx, chunk) in cold_blocks.chunks(cap).enumerate() {
                        prepare_work_dir_pass(table, work_table, dir_bytes, pass_idx, cu_stream)?;
                        let updates = stage.stage_chunk(chunk, cu_stream)?;
                        tier_kernels::update_block_dir(
                            work_kv,
                            work_sc,
                            &updates,
                            cu_stream as i64,
                        )?;
                        tier_kernels::gather_dense_prefix(
                            work_table,
                            step,
                            d_past_ptr,
                            &ws.compact_latent_i8,
                            ws.compact_cap,
                            device,
                        )?;
                    }
                }
            } else {
                tier_kernels::gather_dense_prefix(
                    table,
                    step,
                    d_past_ptr,
                    &ws.compact_latent_i8,
                    ws.compact_cap,
                    device,
                )?;
            }
            let compact_store = LatentCache::from_compact_parts(
                ws.compact_latent_i8.clone(),
                ws.compact_cap,
                store.kpool().clone(),
                store.ring().clone(),
                store.verify_scratch().clone(),
                store.bound_past_cloned(),
                store.verify_pass(),
            );
            return kernels::attention(q_abs, &compact_store, topk, step, scale, planned);
        }

        let topk_all = topk.expect("checked Some above");
        let subtile_rows = ws.subtile_rows;
        let mut ctx = SparseAttnCtx {
            tier: self,
            ws: &mut ws,
            context: &context,
            table,
            store,
            token_mode,
            use_dma,
            scale,
            planned,
        };
        run_sparse_range(&mut ctx, q_abs, topk_all, step, d_past_ptr, subtile_rows)
    }

    pub(super) fn capture_span(&self, start: usize, len: usize, device: &Device) -> Result<Tensor> {
        let (table, ws_arc, context) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
            (
                guard.block_table(),
                guard.workspace.clone(),
                guard.context.clone(),
            )
        };
        if !self.use_dma_stage_now() || len == 0 {
            return tier_kernels::pack_span(table, start, len, device);
        }
        let start_blk = start / BLOCK_TOKENS;
        let end_blk = (start + len).div_ceil(BLOCK_TOKENS);
        let cold_blocks = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .collect_cold_blocks_in_range(start_blk, end_blk)?;
        if cold_blocks.is_empty() {
            return tier_kernels::pack_span(table, start, len, device);
        }
        let mut ws = ws_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("compact workspace mutex poisoned".into()))?;
        let stage_arc = shared_cold_stage_cache(device, &context)?;
        let mut stage = stage_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold stage cache mutex poisoned".into()))?;
        let cu_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        let (work_kv, work_sc) = ws.ensure_work_dir(table.max_blocks)?;
        let dir_bytes = table.max_blocks * std::mem::size_of::<u64>();
        let work_table = TierBlockTable {
            kv_block_ptrs: work_kv,
            scale_block_ptrs: work_sc,
            max_blocks: table.max_blocks,
        };
        let out = unsafe { Tensor::empty((1, len, LATENT_I8_ROW_BYTES), DType::U8, device)? };
        let cap = stage.capacity();
        for (pass_idx, chunk) in cold_blocks.chunks(cap).enumerate() {
            prepare_work_dir_pass(table, work_table, dir_bytes, pass_idx, cu_stream)?;
            let updates = stage.stage_chunk(chunk, cu_stream)?;
            tier_kernels::update_block_dir(work_kv, work_sc, &updates, cu_stream as i64)?;
            tier_kernels::pack_span_into(work_table, start, len, &out, device)?;
        }
        Ok(out)
    }

    pub(super) fn restore_span_at(
        &self,
        offset: usize,
        latent: &Tensor,
        device: &Device,
    ) -> Result<()> {
        let len = latent.dim(1)?;
        let chunk_max = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
            (guard.planner.config().hot_window_blocks.max(2) / 2) * BLOCK_TOKENS
        };
        let mut done = 0usize;
        while done < len {
            let take = chunk_max.min(len - done);
            let cur_off = offset + done;
            self.prepare_window_reclaiming(cur_off, take, cur_off, device)?;
            let table = self.block_table()?;
            let sub = latent.narrow(1, done, take)?.contiguous()?;
            tier_kernels::unpack_span(table, cur_off, &sub, take, device)?;
            done += take;
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
fn prepare_work_dir_pass(
    src_table: TierBlockTable,
    work_table: TierBlockTable,
    dir_bytes: usize,
    pass_idx: usize,
    cu_stream: sys::CUstream,
) -> Result<()> {
    unsafe {
        if pass_idx == 0 {
            sys::cuMemcpyDtoDAsync_v2(
                work_table.kv_block_ptrs as sys::CUdeviceptr,
                src_table.kv_block_ptrs as sys::CUdeviceptr,
                dir_bytes,
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyDtoDAsync_v2(
                work_table.scale_block_ptrs as sys::CUdeviceptr,
                src_table.scale_block_ptrs as sys::CUdeviceptr,
                dir_bytes,
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
        } else {
            sys::cuMemsetD8Async(
                work_table.kv_block_ptrs as sys::CUdeviceptr,
                0,
                dir_bytes,
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8Async(
                work_table.scale_block_ptrs as sys::CUdeviceptr,
                0,
                dir_bytes,
                cu_stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
struct SparseAttnCtx<'a> {
    tier: &'a ColdLatentTier,
    ws: &'a mut CompactWorkspace,
    context: &'a Arc<CudaContext>,
    table: TierBlockTable,
    store: &'a LatentCache,
    token_mode: bool,
    use_dma: bool,
    scale: f32,
    planned: AttnRows,
}

#[cfg(feature = "v100")]
enum SubtileRun {
    Ready(Tensor, BoundedCompactStepLayout),
    Overflow { unique: usize, base_pool: usize },
}

#[cfg(feature = "v100")]
fn run_sparse_subtile(
    ctx: &mut SparseAttnCtx<'_>,
    q_abs: &Tensor,
    topk_in: &Tensor,
    step: Step,
    d_past_ptr: u64,
    count_slot: usize,
) -> Result<SubtileRun> {
    let rows = step.rows();
    let device = q_abs.device();
    let remapped_pools_view = ctx.ws.remapped_pools.narrow(0, 0, rows)?;
    let remapped_topk_view = if ctx.token_mode {
        ctx.ws.remapped_tokens.narrow(0, 0, rows)?
    } else {
        remapped_pools_view.clone()
    };
    let unique_count_view = ctx.ws.subtile_counts.narrow(0, count_slot, 1)?;
    let bounded = if !ctx.use_dma {
        let scratch = TierGatherScratch {
            remapped_topk: &remapped_topk_view,
            remapped_pools_out: ctx.token_mode.then_some(&remapped_pools_view),
            unique_pools: &ctx.ws.unique_pools,
            unique_count: &unique_count_view,
            compact_past: &ctx.ws.compact_past,
            compact_latent_i8: &ctx.ws.compact_latent_i8,
            used_block_mask: None,
            compact_cap: ctx.ws.compact_cap,
        };
        tier_kernels::union_gather_remap(
            ctx.table,
            topk_in,
            ctx.token_mode,
            step,
            d_past_ptr,
            &scratch,
            device,
        )?
    } else {
        let cu_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        let bounded = {
            let scratch = TierGatherScratch {
                remapped_topk: &remapped_topk_view,
                remapped_pools_out: ctx.token_mode.then_some(&remapped_pools_view),
                unique_pools: &ctx.ws.unique_pools,
                unique_count: &unique_count_view,
                compact_past: &ctx.ws.compact_past,
                compact_latent_i8: &ctx.ws.compact_latent_i8,
                used_block_mask: Some(&ctx.ws.used_block_mask),
                compact_cap: ctx.ws.compact_cap,
            };
            tier_kernels::dedup_remap_only(
                ctx.table,
                topk_in,
                ctx.token_mode,
                step,
                d_past_ptr,
                &scratch,
                device,
            )?
        };
        let (mask, unique) = ctx
            .ws
            .readback_mask_and_count(&unique_count_view, cu_stream)?;
        if unique > bounded.layout.base_pool {
            return Ok(SubtileRun::Overflow {
                unique,
                base_pool: bounded.layout.base_pool,
            });
        }
        let cold_blocks = ctx
            .tier
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .collect_cold_blocks_from_mask(&mask)?;
        if cold_blocks.is_empty() {
            let scratch = TierGatherScratch {
                remapped_topk: &remapped_topk_view,
                remapped_pools_out: ctx.token_mode.then_some(&remapped_pools_view),
                unique_pools: &ctx.ws.unique_pools,
                unique_count: &unique_count_view,
                compact_past: &ctx.ws.compact_past,
                compact_latent_i8: &ctx.ws.compact_latent_i8,
                used_block_mask: None,
                compact_cap: ctx.ws.compact_cap,
            };
            tier_kernels::gather_compact_only(
                ctx.table,
                topk_in,
                ctx.token_mode,
                step,
                d_past_ptr,
                &scratch,
                false,
                device,
            )?;
        } else {
            let stage_arc = shared_cold_stage_cache(device, ctx.context)?;
            let mut stage = stage_arc
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold stage cache mutex poisoned".into()))?;
            let (work_kv, work_sc) = ctx.ws.ensure_work_dir(ctx.table.max_blocks)?;
            let dir_bytes = ctx.table.max_blocks * std::mem::size_of::<u64>();
            let work_table = TierBlockTable {
                kv_block_ptrs: work_kv,
                scale_block_ptrs: work_sc,
                max_blocks: ctx.table.max_blocks,
            };
            let scratch = TierGatherScratch {
                remapped_topk: &remapped_topk_view,
                remapped_pools_out: ctx.token_mode.then_some(&remapped_pools_view),
                unique_pools: &ctx.ws.unique_pools,
                unique_count: &unique_count_view,
                compact_past: &ctx.ws.compact_past,
                compact_latent_i8: &ctx.ws.compact_latent_i8,
                used_block_mask: None,
                compact_cap: ctx.ws.compact_cap,
            };
            let cap = stage.capacity();
            for (pass_idx, chunk) in cold_blocks.chunks(cap).enumerate() {
                prepare_work_dir_pass(ctx.table, work_table, dir_bytes, pass_idx, cu_stream)?;
                let updates = stage.stage_chunk(chunk, cu_stream)?;
                tier_kernels::update_block_dir(work_kv, work_sc, &updates, cu_stream as i64)?;
                tier_kernels::gather_compact_only(
                    work_table,
                    topk_in,
                    ctx.token_mode,
                    step,
                    d_past_ptr,
                    &scratch,
                    pass_idx > 0,
                    device,
                )?;
            }
        }
        bounded
    };

    let bound_past = if d_past_ptr != 0 {
        Some(ctx.ws.compact_past.clone())
    } else {
        None
    };
    let compact_store = LatentCache::from_compact_parts(
        ctx.ws.compact_latent_i8.clone(),
        ctx.ws.compact_cap,
        ctx.store.kpool().clone(),
        ctx.store.ring().clone(),
        ctx.store.verify_scratch().clone(),
        bound_past,
        ctx.store.verify_pass(),
    );
    let compact_step = Step {
        batch: 1,
        tokens: step.tokens,
        past: bounded.layout.compact_s_prev,
    };
    let out = kernels::attention(
        q_abs,
        &compact_store,
        Some(&remapped_pools_view),
        compact_step,
        ctx.scale,
        ctx.planned,
    )?;
    Ok(SubtileRun::Ready(out, bounded))
}

#[cfg(feature = "v100")]
fn run_sparse_range(
    ctx: &mut SparseAttnCtx<'_>,
    q_abs: &Tensor,
    topk_all: &Tensor,
    step: Step,
    d_past_ptr: u64,
    max_subtile_rows: usize,
) -> Result<Tensor> {
    let total_rows = step.rows();
    if total_rows <= max_subtile_rows {
        let (out, bounded) = match run_sparse_subtile(ctx, q_abs, topk_all, step, d_past_ptr, 0)? {
            SubtileRun::Ready(out, bounded) => (out, bounded),
            SubtileRun::Overflow { unique, base_pool } => {
                let fallback_rows = next_fallback_subtile_rows(total_rows);
                if fallback_rows >= total_rows {
                    candle_core::bail!(
                        "glm5 cold tier subtile unique pools {unique} exceed base_pool {base_pool} at {total_rows} rows"
                    );
                }
                return run_sparse_range(ctx, q_abs, topk_all, step, 0, fallback_rows);
            }
        };
        if ctx.use_dma || !bounded.may_overflow {
            return Ok(out);
        }
        let count = ctx.ws.subtile_counts.narrow(0, 0, 1)?.to_vec1::<i32>()?;
        let unique = count[0].max(0) as usize;
        if unique <= bounded.layout.base_pool {
            return Ok(out);
        }
        let fallback_rows = next_fallback_subtile_rows(total_rows);
        if fallback_rows >= total_rows {
            candle_core::bail!(
                "glm5 cold tier subtile unique pools {unique} exceed base_pool {} at {total_rows} rows",
                bounded.layout.base_pool
            );
        }
        return run_sparse_range(ctx, q_abs, topk_all, step, 0, fallback_rows);
    }

    struct PendingSubtile {
        part_idx: usize,
        offset: usize,
        sub_rows: usize,
        count_slot: usize,
        base_pool: usize,
    }

    let mut parts = Vec::with_capacity(total_rows.div_ceil(max_subtile_rows));
    let mut pending = Vec::new();
    let mut offset = 0usize;
    let mut next_slot = 0usize;

    while offset < total_rows {
        let sub_rows = max_subtile_rows.min(total_rows - offset);
        let sub_q = q_abs.narrow(0, offset, sub_rows)?.contiguous()?;
        let sub_topk = topk_all.narrow(0, offset, sub_rows)?.contiguous()?;
        let sub_step = Step {
            batch: 1,
            tokens: sub_rows,
            past: step.past + offset,
        };
        let count_slot = next_slot;
        match run_sparse_subtile(ctx, &sub_q, &sub_topk, sub_step, 0, count_slot)? {
            SubtileRun::Overflow { unique, base_pool } => {
                let fallback_rows = next_fallback_subtile_rows(sub_rows);
                if fallback_rows >= sub_rows {
                    candle_core::bail!(
                        "glm5 cold tier subtile unique pools {unique} exceed base_pool {base_pool} at {sub_rows} rows"
                    );
                }
                let out = run_sparse_range(ctx, &sub_q, &sub_topk, sub_step, 0, fallback_rows)?;
                parts.push(out);
            }
            SubtileRun::Ready(out, bounded) => {
                let part_idx = parts.len();
                parts.push(out);
                if !ctx.use_dma && bounded.may_overflow {
                    pending.push(PendingSubtile {
                        part_idx,
                        offset,
                        sub_rows,
                        count_slot,
                        base_pool: bounded.layout.base_pool,
                    });
                    next_slot += 1;
                }
            }
        }
        offset += sub_rows;

        let batch_full = next_slot == SUBTILE_COUNT_CAP;
        let finished = offset >= total_rows;
        if !pending.is_empty() && (batch_full || finished) {
            let counts = ctx
                .ws
                .subtile_counts
                .narrow(0, 0, next_slot)?
                .to_vec1::<i32>()?;
            for item in pending.drain(..) {
                let unique = counts[item.count_slot].max(0) as usize;
                if unique > item.base_pool {
                    let fallback_rows = next_fallback_subtile_rows(item.sub_rows);
                    if fallback_rows >= item.sub_rows {
                        candle_core::bail!(
                            "glm5 cold tier subtile unique pools {unique} exceed base_pool {} at {} rows",
                            item.base_pool,
                            item.sub_rows
                        );
                    }
                    let retry_q = q_abs.narrow(0, item.offset, item.sub_rows)?.contiguous()?;
                    let retry_topk = topk_all
                        .narrow(0, item.offset, item.sub_rows)?
                        .contiguous()?;
                    let retry_step = Step {
                        batch: 1,
                        tokens: item.sub_rows,
                        past: step.past + item.offset,
                    };
                    parts[item.part_idx] =
                        run_sparse_range(ctx, &retry_q, &retry_topk, retry_step, 0, fallback_rows)?;
                }
            }
            next_slot = 0;
        }
    }
    Tensor::cat(&parts, 0)
}

#[cfg(feature = "v100")]
const MAX_VERIFY_ROW_LOOKAHEAD_LIMIT: usize = 16;

#[cfg(feature = "v100")]
pub(super) fn alloc_store_and_tier(
    device: &Device,
    batch: usize,
    tokens: usize,
    format: Glm5NextKvFormat,
    dcp_size: usize,
    dcp_rank: usize,
) -> Result<(LatentCache, Option<ColdLatentTier>)> {
    if dcp_size > 1 {
        return Ok((
            LatentCache::new_with_dcp(device, batch, tokens, format, dcp_size, dcp_rank)?,
            None,
        ));
    }
    if let Some(tier) = ColdLatentTier::maybe_new(device, batch, tokens, format)? {
        let store = LatentCache::new_kpool_only(device, tokens)?
            .with_tier_block_table(Some(tier.block_table()?), Some(tier.evicted_cold_counter()));
        Ok((store, Some(tier)))
    } else {
        Ok((LatentCache::new(device, batch, tokens, format)?, None))
    }
}

#[cfg(feature = "v100")]
pub(super) fn grow_tiered_store(
    store: &mut LatentCache,
    tier_slot: &mut Option<ColdLatentTier>,
    seqlen: usize,
    tokens: usize,
) -> Result<bool> {
    if store.dcp_size() > 1 {
        return Ok(false);
    }
    let device = store.kpool().device().clone();
    let copy_kpool = |src: &LatentCache, dst: &LatentCache| -> Result<()> {
        let pools = seqlen / KPOOL;
        if pools > 0 {
            dst.kpool()
                .i(0)?
                .slice_set(&src.kpool().i(0)?.narrow(0, 0, pools)?, 0, 0)?;
        }
        dst.ring().slice_set(src.ring(), 0, 0)
    };
    if let Some(tier) = tier_slot.as_ref() {
        tier.grow(tokens, &device)?;
        let grown = LatentCache::new_kpool_only(&device, tokens)?
            .with_tier_block_table(Some(tier.block_table()?), Some(tier.evicted_cold_counter()));
        copy_kpool(store, &grown)?;
        device.synchronize()?;
        *store = grown;
        return Ok(true);
    }
    let Some(tier) = ColdLatentTier::maybe_new(&device, store.batch(), tokens, store.format())?
    else {
        return Ok(false);
    };
    let grown = LatentCache::new_kpool_only(&device, tokens)?
        .with_tier_block_table(Some(tier.block_table()?), Some(tier.evicted_cold_counter()));
    if seqlen > 0 {
        let written = store.latent().narrow(1, 0, seqlen)?.contiguous()?;
        tier.restore_span_at(0, &written, &device)?;
    }
    copy_kpool(store, &grown)?;
    device.synchronize()?;
    *store = grown;
    *tier_slot = Some(tier);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v100::glm5_mla_tier::{
        compact_step_layout_bounded, gather_compact_cpu, BitsetUnionEngine, BLOCK_MASK,
        BLOCK_SCALE_BYTES, BLOCK_SHIFT, KV_DIM, LATENT_GROUP, LATENT_GROUPS, LATENT_SCALE_BYTES,
        POOLS_PER_BLOCK, SPARSE_GATHER_MIN_PAST,
    };
    use half::f16;

    #[test]
    fn policy_and_auto_thresholds_activate_at_512k_and_1m() {
        assert_eq!(HotWindowPolicy::parse(None), HotWindowPolicy::Auto);
        assert_eq!(HotWindowPolicy::parse(Some("0")), HotWindowPolicy::Disabled);
        assert_eq!(
            HotWindowPolicy::parse(Some("off")),
            HotWindowPolicy::Disabled
        );
        assert_eq!(
            HotWindowPolicy::parse(Some("32768")),
            HotWindowPolicy::Tokens(32_768)
        );

        // <= 270,336 stays flat under Auto, while 512K and 1M activate tiering automatically.
        assert!(
            TierConfig::resolve(1, 262_144, Glm5NextKvFormat::I8G64, HotWindowPolicy::Auto)
                .is_none()
        );
        let cfg_512k =
            TierConfig::resolve(1, 524_288, Glm5NextKvFormat::I8G64, HotWindowPolicy::Auto)
                .expect("512K activates cold tier");
        assert_eq!(cfg_512k.max_blocks, 512);
        assert_eq!(cfg_512k.sink_blocks, 1);
        assert_eq!(cfg_512k.hot_window_blocks, 64);
        assert_eq!(cfg_512k.ring_slots, 66);

        let cfg_1m =
            TierConfig::resolve(1, 1_048_576, Glm5NextKvFormat::I8G64, HotWindowPolicy::Auto)
                .expect("1M activates cold tier");
        assert_eq!(cfg_1m.max_blocks, 1024);
        assert_eq!(cfg_1m.hot_gpu_tokens(), (1 + 64) * 1024);

        // F16 or batch > 1 does not tier.
        assert!(
            TierConfig::resolve(1, 1_048_576, Glm5NextKvFormat::F16, HotWindowPolicy::Auto)
                .is_none()
        );
        assert!(
            TierConfig::resolve(2, 1_048_576, Glm5NextKvFormat::I8G64, HotWindowPolicy::Auto)
                .is_none()
        );
    }

    #[test]
    fn planner_preserves_sink_rotates_hot_ring_and_recycles_cold_frames() {
        let cfg = TierConfig::resolve(
            1,
            32 * BLOCK_TOKENS,
            Glm5NextKvFormat::I8G64,
            HotWindowPolicy::Tokens(8 * BLOCK_TOKENS),
        )
        .unwrap();
        assert_eq!(cfg.hot_window_blocks, 8);
        assert_eq!(cfg.ring_slots, 10);

        let mut planner = TierBlockPlanner::new(cfg);
        let mut ready_ring_slots = vec![false; cfg.ring_slots];

        // Advance token-by-token / chunk-by-chunk up to 20,480 tokens (20 blocks).
        for step_idx in 0..40usize {
            let past = step_idx * 512;
            if step_idx % 3 == 0 {
                ready_ring_slots.fill(true);
            }
            let actions = planner
                .prepare_window(past, 512, past, |slot| ready_ring_slots[slot])
                .unwrap();
            for act in actions {
                if let PlanAction::StartEvict { ring_slot, .. } = act {
                    ready_ring_slots[ring_slot] = false;
                }
            }
            // Sink block 0 is permanently pinned in HBM.
            assert_eq!(planner.residency(0), BlockResidency::Sink);
            // Current frontier block is always Hot (or Sink for block 0).
            let cur_blk = past / BLOCK_TOKENS;
            if cur_blk > 0 {
                assert!(matches!(
                    planner.residency(cur_blk),
                    BlockResidency::Hot { .. }
                ));
            }
        }

        ready_ring_slots.fill(true);
        let _ = planner
            .prepare_window(20 * 512, 0, 20 * 512, |slot| ready_ring_slots[slot])
            .unwrap();
        assert!(planner.cold_blocks_count() >= 10);
        let allocated_before_recycle = planner.allocated_cold_slots();
        assert!(allocated_before_recycle >= 10);

        // Recycle resets sequence without freeing or re-allocating cold slots on the next sequence.
        planner.reset();
        assert_eq!(planner.cold_blocks_count(), 0);
        assert_eq!(planner.residency(0), BlockResidency::Sink);

        for step_idx in 0..40usize {
            let past = step_idx * 512;
            let _ = planner.prepare_window(past, 512, past, |_| true).unwrap();
        }
        assert_eq!(planner.allocated_cold_slots(), allocated_before_recycle);
    }

    fn quantize_i8g64_row(vals: &[f32; KV_DIM]) -> [u8; LATENT_I8_ROW_BYTES] {
        let mut out = [0u8; LATENT_I8_ROW_BYTES];
        let min_scale = 2.0f32.powi(-24);
        for g in 0..LATENT_GROUPS {
            let slice = &vals[g * LATENT_GROUP..(g + 1) * LATENT_GROUP];
            let gmax = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = f16::from_f32((gmax / 127.0).max(min_scale));
            let sc_f32 = sc.to_f32();
            for (i, &v) in slice.iter().enumerate() {
                let q = (v / sc_f32).round_ties_even().clamp(-127.0, 127.0) as i8;
                out[g * LATENT_GROUP + i] = q as u8;
            }
            out[KV_DIM + g * 2..KV_DIM + (g + 1) * 2].copy_from_slice(&sc.to_le_bytes());
        }
        out
    }

    fn dequantize_i8g64_row_f16(raw: &[u8]) -> [f16; KV_DIM] {
        let mut out = [f16::ZERO; KV_DIM];
        for g in 0..LATENT_GROUPS {
            let sc = f16::from_le_bytes([raw[KV_DIM + g * 2], raw[KV_DIM + g * 2 + 1]]);
            for i in 0..LATENT_GROUP {
                let q = raw[g * LATENT_GROUP + i] as i8;
                // Exact mirror of glm5_mla.cu I8Tile::halves: f16(q) * sc in f16!
                let v = f16::from_f32((q as f32) * sc.to_f32());
                out[g * LATENT_GROUP + i] = v;
            }
        }
        out
    }

    fn attend_row_cpu_f16_bits(
        q_abs: &[f16; KV_DIM],
        latent_i8: &[u8],
        sel_row: Option<&[i32]>,
        past: usize,
        s: usize,
        r: usize,
        scale: f32,
    ) -> Vec<u16> {
        let pos = past + r % s;
        let n_pools = (pos + 1) / KPOOL;
        let hist = n_pools.min(TOPK_POOLS) * KPOOL;
        let tail_start = n_pools * KPOOL;
        let entries = hist + pos + 1 - tail_start;
        let scale_log2 = scale * std::f32::consts::LOG2_E;

        let mut m_run = f32::NEG_INFINITY;
        let mut l_run = 0.0f32;
        let mut acc = vec![0.0f32; KV_DIM];

        for tile_start in (0..entries).step_by(64) {
            let tile_end = (tile_start + 64).min(entries);
            let mut scores = Vec::with_capacity(tile_end - tile_start);
            let mut rows_f16 = Vec::with_capacity(tile_end - tile_start);
            let mut mt = f32::NEG_INFINITY;

            for e in tile_start..tile_end {
                let tok = if e < hist {
                    match sel_row {
                        Some(sel) => {
                            let p = sel[e / KPOOL];
                            if p < 0 {
                                None
                            } else {
                                Some(p as usize * KPOOL + e % KPOOL)
                            }
                        }
                        None => Some(e),
                    }
                } else {
                    Some(tail_start + e - hist)
                };
                if let Some(t) = tok {
                    let raw = &latent_i8[t * LATENT_I8_ROW_BYTES..(t + 1) * LATENT_I8_ROW_BYTES];
                    let kv = dequantize_i8g64_row_f16(raw);
                    let mut dot = 0.0f32;
                    for d in 0..KV_DIM {
                        dot += q_abs[d].to_f32() * kv[d].to_f32();
                    }
                    let sc = dot * scale_log2;
                    mt = mt.max(sc);
                    scores.push(Some(sc));
                    rows_f16.push(kv);
                } else {
                    scores.push(None);
                    rows_f16.push([f16::ZERO; KV_DIM]);
                }
            }

            let m_new = m_run.max(mt);
            let alpha = if m_new.is_finite() {
                2.0f32.powf(m_run - m_new)
            } else {
                1.0
            };
            for a in &mut acc {
                *a *= alpha;
            }
            let mut l_tile = 0.0f32;
            for (sc_opt, kv) in scores.iter().zip(rows_f16.iter()) {
                if let Some(sc) = sc_opt {
                    let p = f16::from_f32(2.0f32.powf(*sc - m_new)).to_f32();
                    l_tile += p;
                    for d in 0..KV_DIM {
                        acc[d] += p * kv[d].to_f32();
                    }
                }
            }
            l_run = l_run * alpha + l_tile;
            m_run = m_new;
        }

        let inv = 1.0f32 / l_run;
        acc.into_iter()
            .map(|v| f16::from_f32(v * inv).to_bits())
            .collect()
    }

    #[test]
    fn tiered_sink_hot_ring_and_cold_host_ram_match_flat_hbm_bit_for_bit() {
        let cap_blocks = 20usize;
        let cap_tokens = cap_blocks * BLOCK_TOKENS;
        let cfg = TierConfig::resolve(
            1,
            cap_tokens,
            Glm5NextKvFormat::I8G64,
            HotWindowPolicy::Tokens(8 * BLOCK_TOKENS),
        )
        .unwrap();

        let mut planner = TierBlockPlanner::new(cfg);
        let mut hbm_sink_kv = vec![0u8; BLOCK_KV_BYTES];
        let mut hbm_sink_sc = vec![0u8; BLOCK_SCALE_BYTES];
        let mut hbm_ring_kv = vec![vec![0u8; BLOCK_KV_BYTES]; cfg.ring_slots];
        let mut hbm_ring_sc = vec![vec![0u8; BLOCK_SCALE_BYTES]; cfg.ring_slots];
        let mut cold_host_kv: Vec<Vec<u8>> = Vec::new();
        let mut cold_host_sc: Vec<Vec<u8>> = Vec::new();

        #[derive(Clone, Copy)]
        enum PtrTarget {
            Unmapped,
            Sink,
            Ring(usize),
            Cold(usize),
        }
        let mut block_dir = vec![PtrTarget::Unmapped; cap_blocks];
        let mut flat_hbm = vec![0u8; cap_tokens * LATENT_I8_ROW_BYTES];
        let mut bitset_engine = BitsetUnionEngine::new();
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*s >> 40) as i32 - (1 << 23)) as f32) * (1.0 / (1 << 23) as f32)
        };

        let apply_actions = |actions: Vec<PlanAction>,
                             dir: &mut [PtrTarget],
                             ring_kv: &[Vec<u8>],
                             ring_sc: &[Vec<u8>],
                             cold_kv: &mut Vec<Vec<u8>>,
                             cold_sc: &mut Vec<Vec<u8>>| {
            for act in actions {
                match act {
                    PlanAction::MapSink { block_idx } => dir[block_idx] = PtrTarget::Sink,
                    PlanAction::MapHot {
                        block_idx,
                        ring_slot,
                        ..
                    } => dir[block_idx] = PtrTarget::Ring(ring_slot),
                    PlanAction::StartEvict {
                        ring_slot,
                        cold_slot,
                        ..
                    } => {
                        while cold_kv.len() <= cold_slot {
                            cold_kv.push(vec![0u8; BLOCK_KV_BYTES]);
                            cold_sc.push(vec![0u8; BLOCK_SCALE_BYTES]);
                        }
                        cold_kv[cold_slot].copy_from_slice(&ring_kv[ring_slot]);
                        cold_sc[cold_slot].copy_from_slice(&ring_sc[ring_slot]);
                    }
                    PlanAction::FinishEvict {
                        block_idx,
                        cold_slot,
                    }
                    | PlanAction::WaitAndFinishEvict {
                        block_idx,
                        cold_slot,
                        ..
                    } => {
                        dir[block_idx] = PtrTarget::Cold(cold_slot);
                    }
                    PlanAction::AllocHotSlot { .. } | PlanAction::ReleaseHotSlot { .. } => {}
                }
            }
        };

        let write_token = |pos: usize,
                           row: &[u8; LATENT_I8_ROW_BYTES],
                           flat: &mut [u8],
                           dir: &[PtrTarget],
                           sink_kv: &mut [u8],
                           sink_sc: &mut [u8],
                           ring_kv: &mut [Vec<u8>],
                           ring_sc: &mut [Vec<u8>]| {
            flat[pos * LATENT_I8_ROW_BYTES..(pos + 1) * LATENT_I8_ROW_BYTES].copy_from_slice(row);
            let blk = pos >> BLOCK_SHIFT;
            let off = pos & BLOCK_MASK;
            match dir[blk] {
                PtrTarget::Sink => {
                    sink_kv[off * KV_DIM..(off + 1) * KV_DIM].copy_from_slice(&row[..KV_DIM]);
                    sink_sc[off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES]
                        .copy_from_slice(&row[KV_DIM..]);
                }
                PtrTarget::Ring(slot) => {
                    ring_kv[slot][off * KV_DIM..(off + 1) * KV_DIM].copy_from_slice(&row[..KV_DIM]);
                    ring_sc[slot][off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES]
                        .copy_from_slice(&row[KV_DIM..]);
                }
                other => panic!(
                    "active write to block {blk} must target Sink or Hot Ring, got {}",
                    match other {
                        PtrTarget::Unmapped => "Unmapped",
                        PtrTarget::Cold(_) => "Cold",
                        _ => "Other",
                    }
                ),
            }
        };

        // Sequence schedule: prefill chunks across 12,300 tokens (evicting multiple blocks to Cold Host-RAM),
        // speculative verify (s=6, commit 3), and single-token decode across 4-token pool boundaries.
        let schedule: &[(usize, Option<usize>)] = &[
            (1024, None),
            (1029, None),
            (2048, None),
            (2048, None),
            (2048, None),
            (2048, None),
            (2048, None),
            (1, None),
            (1, None),
            (6, Some(3)), // Speculative verify of 6 draft tokens, accept 3!
            (1, None),
            (1, None),
            (8, Some(5)), // Speculative verify of 8 draft tokens, accept 5!
            (1, None),
        ];

        let mut seqlen = 0usize;
        let empty_kv = vec![0u8; BLOCK_KV_BYTES];
        let empty_sc = vec![0u8; BLOCK_SCALE_BYTES];

        for &(s, commit_opt) in schedule {
            let actions = planner.prepare_window(seqlen, s, seqlen, |_| true).unwrap();
            apply_actions(
                actions,
                &mut block_dir,
                &hbm_ring_kv,
                &hbm_ring_sc,
                &mut cold_host_kv,
                &mut cold_host_sc,
            );

            let mut queries = Vec::with_capacity(s);
            for r in 0..s {
                let mut lat_vals = [0.0f32; KV_DIM];
                let mut q_vals = [f16::ZERO; KV_DIM];
                for d in 0..KV_DIM {
                    lat_vals[d] = next_f32(&mut rng);
                    q_vals[d] = f16::from_f32(next_f32(&mut rng));
                }
                let qrow = quantize_i8g64_row(&lat_vals);
                write_token(
                    seqlen + r,
                    &qrow,
                    &mut flat_hbm,
                    &block_dir,
                    &mut hbm_sink_kv,
                    &mut hbm_sink_sc,
                    &mut hbm_ring_kv,
                    &mut hbm_ring_sc,
                );
                queries.push(q_vals);
            }

            let sparse = (seqlen + s) / KPOOL > TOPK_POOLS;
            let sel_opt = if sparse {
                let mut sel = vec![-1i32; s * TOPK_POOLS];
                for r in 0..s {
                    let vis_pools = (seqlen + r + 1) / KPOOL;
                    if vis_pools <= TOPK_POOLS {
                        for p in 0..vis_pools {
                            sel[r * TOPK_POOLS + p] = p as i32;
                        }
                    } else {
                        let mut picks = Vec::with_capacity(TOPK_POOLS);
                        // Explicitly include sink pools (0..8), cold evicted pools, and hot frontier pools!
                        for p in 0..8 {
                            picks.push(p as i32);
                        }
                        while picks.len() < TOPK_POOLS {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            let p = ((rng >> 24) as usize % vis_pools) as i32;
                            if !picks.contains(&p) {
                                picks.push(p);
                            }
                        }
                        picks.sort_unstable();
                        sel[r * TOPK_POOLS..(r + 1) * TOPK_POOLS].copy_from_slice(&picks);
                    }
                }
                Some(sel)
            } else {
                None
            };

            let kv_ptrs: Vec<&[u8]> = block_dir
                .iter()
                .map(|t| match *t {
                    PtrTarget::Unmapped => empty_kv.as_slice(),
                    PtrTarget::Sink => hbm_sink_kv.as_slice(),
                    PtrTarget::Ring(slot) => hbm_ring_kv[slot].as_slice(),
                    PtrTarget::Cold(cslot) => cold_host_kv[cslot].as_slice(),
                })
                .collect();
            let sc_ptrs: Vec<&[u8]> = block_dir
                .iter()
                .map(|t| match *t {
                    PtrTarget::Unmapped => empty_sc.as_slice(),
                    PtrTarget::Sink => hbm_sink_sc.as_slice(),
                    PtrTarget::Ring(slot) => hbm_ring_sc[slot].as_slice(),
                    PtrTarget::Cold(cslot) => cold_host_sc[cslot].as_slice(),
                })
                .collect();

            let scale = (256.0f32).powf(-0.5);
            if sel_opt.is_none() || seqlen < SPARSE_GATHER_MIN_PAST {
                let total = seqlen + s;
                let mut dense_compact = vec![0u8; total * LATENT_I8_ROW_BYTES];
                for tok in 0..total {
                    let blk = tok >> BLOCK_SHIFT;
                    let off = tok & BLOCK_MASK;
                    let dst = &mut dense_compact
                        [tok * LATENT_I8_ROW_BYTES..(tok + 1) * LATENT_I8_ROW_BYTES];
                    dst[..KV_DIM].copy_from_slice(&kv_ptrs[blk][off * KV_DIM..(off + 1) * KV_DIM]);
                    dst[KV_DIM..].copy_from_slice(
                        &sc_ptrs[blk][off * LATENT_SCALE_BYTES..(off + 1) * LATENT_SCALE_BYTES],
                    );
                }
                for r in 0..s {
                    if s > 16 && !(r < 8 || r + 8 >= s || r % 128 < 4) {
                        continue;
                    }
                    let flat_sel = sel_opt
                        .as_ref()
                        .map(|v| &v[r * TOPK_POOLS..(r + 1) * TOPK_POOLS]);
                    let want = attend_row_cpu_f16_bits(
                        &queries[r],
                        &flat_hbm,
                        flat_sel,
                        seqlen,
                        s,
                        r,
                        scale,
                    );
                    let got = attend_row_cpu_f16_bits(
                        &queries[r],
                        &dense_compact,
                        flat_sel,
                        seqlen,
                        s,
                        r,
                        scale,
                    );
                    assert_eq!(got, want, "dense prefix mismatch at seqlen={seqlen} r={r}");
                }
            } else {
                let sel = sel_opt.as_ref().unwrap();
                let remap = bitset_engine.dedup_and_remap_pools(
                    sel,
                    s,
                    TOPK_POOLS,
                    cap_blocks * POOLS_PER_BLOCK,
                );
                let (compact_i8, layout) =
                    gather_compact_cpu(&kv_ptrs, &sc_ptrs, &remap.unique_pools, s, seqlen, s);
                for r in 0..s {
                    if s > 16 && !(r < 8 || r + 8 >= s || r % 128 < 4) {
                        continue;
                    }
                    let want = attend_row_cpu_f16_bits(
                        &queries[r],
                        &flat_hbm,
                        Some(&sel[r * TOPK_POOLS..(r + 1) * TOPK_POOLS]),
                        seqlen,
                        s,
                        r,
                        scale,
                    );
                    let got = attend_row_cpu_f16_bits(
                        &queries[r],
                        &compact_i8,
                        Some(&remap.remapped[r * TOPK_POOLS..(r + 1) * TOPK_POOLS]),
                        layout.compact_s_prev,
                        s,
                        r,
                        scale,
                    );
                    assert_eq!(
                        got, want,
                        "bit-exact tiered vs flat mismatch at seqlen={seqlen} s={s} r={r} (cold_blocks={})",
                        planner.cold_blocks_count()
                    );
                }
            }

            seqlen += commit_opt.unwrap_or(s);
        }

        assert!(
            planner.cold_blocks_count() >= 3,
            "simulation must exercise cold Host-RAM reads"
        );
    }

    #[test]
    fn cold_slot_allocator_recycles_and_enforces_slab_budget() {
        // 1 slab = 64 MiB = 96 cold block slots.
        let mut alloc = ColdSlotAllocator::from_budget_bytes(SUPER_SLAB_BYTES);
        assert_eq!(alloc.max_slots(), BLOCKS_PER_SUPER_SLAB);
        assert_eq!(alloc.allocated_slabs(), 0);

        let mut leased = Vec::new();
        for i in 0..BLOCKS_PER_SUPER_SLAB {
            let slot = alloc.alloc_slot().expect("slot within budget");
            assert_eq!(slot, i);
            leased.push(slot);
        }
        assert_eq!(alloc.allocated_slabs(), 1);
        assert_eq!(alloc.in_use_slots(), BLOCKS_PER_SUPER_SLAB);
        assert!(alloc.alloc_slot().is_err());

        // Release a subset across sequence resets and reuse before hitting budget cap again.
        alloc.release_slots(&[leased[0], leased[17], leased[95]]);
        assert_eq!(alloc.in_use_slots(), BLOCKS_PER_SUPER_SLAB - 3);
        assert_eq!(alloc.free_slots_count(), 3);

        let mut recycled = Vec::new();
        for _ in 0..3 {
            recycled.push(alloc.alloc_slot().expect("reused free slot"));
        }
        recycled.sort_unstable();
        assert_eq!(recycled, vec![0, 17, 95]);
        assert_eq!(alloc.allocated_slabs(), 1);
        assert!(alloc.alloc_slot().is_err());

        // Expanding to 2 slabs preserves leased slots and opens 96..192.
        alloc.set_budget_bytes(2 * SUPER_SLAB_BYTES);
        assert_eq!(alloc.max_slots(), 2 * BLOCKS_PER_SUPER_SLAB);
        let next = alloc.alloc_slot().expect("slot in second slab");
        assert_eq!(next, BLOCKS_PER_SUPER_SLAB);
        assert_eq!(alloc.allocated_slabs(), 2);
    }

    #[test]
    fn tiered_pool_config_activates_only_for_explicit_i8g64_dcp1() {
        assert_eq!(
            tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Auto),
            None
        );
        assert_eq!(
            tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Disabled),
            None
        );
        assert_eq!(
            tiered_pool_config(Glm5NextKvFormat::F16, 1, HotWindowPolicy::Tokens(32_768)),
            None
        );
        assert_eq!(
            tiered_pool_config(Glm5NextKvFormat::I8G64, 2, HotWindowPolicy::Tokens(32_768)),
            None
        );

        let spec = tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Tokens(32_768))
            .expect("explicit 32K hot window enables tiered pool");
        assert_eq!(spec.sink_blocks, 1);
        assert_eq!(spec.hot_window_blocks, 32);
        assert_eq!(spec.ring_slots, 34);
        assert_eq!(spec.hot_gpu_tokens, 33 * BLOCK_TOKENS);
        assert_eq!(spec.hot_ring_bytes_per_layer, 35 * BLOCK_TOTAL_BYTES);
        assert_eq!(spec.kpool_bytes_per_token_per_layer, 64);
        assert_eq!(spec.cold_bytes_per_token_per_layer, 528);
        assert_eq!(
            spec.shared_compact_workspace_bytes,
            SHARED_COMPACT_WORKSPACE_RESERVE_BYTES
        );
    }

    #[test]
    fn cold_ram_budget_and_max_hot_seqs_resolvers() {
        let gib = 1024u64 * 1024 * 1024;
        // 250 GiB / (8 ranks * 4) = 7.8125 GiB = 8000 MiB per rank.
        let auto_budget = resolve_cold_ram_budget_bytes_from(None, 8, Some(250 * gib));
        assert_eq!(auto_budget, 8_000 * (1 << 20));
        assert_eq!(auto_budget / SUPER_SLAB_BYTES, 125);

        let override_budget =
            resolve_cold_ram_budget_bytes_from(Some(" 16384 "), 8, Some(250 * gib));
        assert_eq!(override_budget, 16_384 * (1 << 20));

        let fallback_budget = resolve_cold_ram_budget_bytes_from(Some("invalid"), 8, None);
        assert_eq!(fallback_budget, DEFAULT_COLD_RAM_FALLBACK_MIB * (1 << 20));

        assert_eq!(resolve_max_hot_seqs_from(None), DEFAULT_TIERED_MAX_HOT_SEQS);
        assert_eq!(
            resolve_max_hot_seqs_from(Some("0")),
            DEFAULT_TIERED_MAX_HOT_SEQS
        );
        assert_eq!(resolve_max_hot_seqs_from(Some(" 12 ")), 12);
    }

    #[test]
    fn prefill_subtile_env_parser_clamps_and_aligns() {
        assert_eq!(
            resolve_prefill_subtile_rows_from(None),
            DEFAULT_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("")),
            DEFAULT_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("invalid")),
            DEFAULT_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("0")),
            DEFAULT_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("16")),
            MIN_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("64")),
            MIN_PREFILL_SUBTILE_ROWS
        );
        assert_eq!(resolve_prefill_subtile_rows_from(Some("79")), 64);
        assert_eq!(resolve_prefill_subtile_rows_from(Some("100")), 96);
        assert_eq!(resolve_prefill_subtile_rows_from(Some(" 128 ")), 128);
        assert_eq!(resolve_prefill_subtile_rows_from(Some("256")), 256);
        assert_eq!(resolve_prefill_subtile_rows_from(Some("512")), 512);
        assert_eq!(
            resolve_prefill_subtile_rows_from(Some("1024")),
            MAX_PREFILL_SUBTILE_ROWS
        );
    }

    #[test]
    fn compact_workspace_budget_and_fallback_invariants() {
        let old_64_cap = (64 * TOPK_POOLS + COMPACT_MIN_BASE_POOL) * KPOOL + 3 + 64;
        let old_64_i32s = 64 * TOPK_POOLS + 64 * TOPK_TOKENS + MAX_TIER_POOLS + 2;
        let old_64_bytes =
            old_64_cap * LATENT_I8_ROW_BYTES + old_64_i32s * std::mem::size_of::<i32>();
        assert_eq!(old_64_bytes, 72_028_792);

        let bytes_64 = compact_workspace_bytes(MIN_PREFILL_SUBTILE_ROWS);
        let bytes_256 = compact_workspace_bytes(DEFAULT_PREFILL_SUBTILE_ROWS);
        let bytes_512 = compact_workspace_bytes(MAX_PREFILL_SUBTILE_ROWS);
        assert!(bytes_64 < old_64_bytes);
        assert!(bytes_256 - old_64_bytes <= 32 * MIB_BYTES);
        assert!(bytes_512 - old_64_bytes <= 32 * MIB_BYTES);
        assert!(bytes_512 <= SHARED_COMPACT_WORKSPACE_RESERVE_BYTES);
        assert_eq!(
            compact_workspace_max_pools(MIN_PREFILL_SUBTILE_ROWS),
            MIN_PREFILL_SUBTILE_ROWS * TOPK_POOLS
        );
        assert_eq!(
            compact_workspace_max_pools(DEFAULT_PREFILL_SUBTILE_ROWS),
            COMPACT_MAX_UNIQUE_POOLS
        );
        assert_eq!(
            compact_workspace_max_pools(MAX_PREFILL_SUBTILE_ROWS),
            COMPACT_MAX_UNIQUE_POOLS
        );

        // Fallback progression strictly decreases until MIN_PREFILL_SUBTILE_ROWS and never overflows at 64 rows.
        assert_eq!(next_fallback_subtile_rows(512), 256);
        assert_eq!(next_fallback_subtile_rows(256), 128);
        assert_eq!(next_fallback_subtile_rows(128), 64);
        assert_eq!(next_fallback_subtile_rows(96), 64);
        assert_eq!(next_fallback_subtile_rows(65), 64);
        for rows in (MIN_PREFILL_SUBTILE_ROWS + 1)..=MAX_PREFILL_SUBTILE_ROWS {
            let next = next_fallback_subtile_rows(rows);
            assert!(next < rows);
            assert!(next >= MIN_PREFILL_SUBTILE_ROWS);
            assert!(next.is_multiple_of(PREFILL_SUBTILE_ALIGN));
        }

        for &subtile_rows in &[
            MIN_PREFILL_SUBTILE_ROWS,
            DEFAULT_PREFILL_SUBTILE_ROWS,
            MAX_PREFILL_SUBTILE_ROWS,
        ] {
            let cap = compact_workspace_tokens(subtile_rows);
            for rem in 0..KPOOL {
                let past = 1_000_000 + rem;
                let safe = compact_step_layout_bounded(
                    MIN_PREFILL_SUBTILE_ROWS,
                    MAX_TIER_POOLS,
                    past,
                    MIN_PREFILL_SUBTILE_ROWS,
                    cap,
                    false,
                )
                .expect("64-row fallback always fits workspace");
                assert!(!safe.may_overflow);
                assert!(safe.layout.required_cap <= cap);
            }
        }
    }

    #[test]
    fn elastic_hot_pool_borrows_and_reclaims_down_to_fairness_floor() {
        let mla_layers = 15usize;
        let max_hot_seqs = 8usize;
        let cfg = TierConfig::resolve(
            1,
            512 * BLOCK_TOKENS,
            Glm5NextKvFormat::I8G64,
            HotWindowPolicy::Tokens(32 * BLOCK_TOKENS),
        )
        .expect("32K hot window");
        let floor_blocks = cfg.sink_blocks + cfg.ring_slots;
        assert_eq!(floor_blocks, 35);

        let mut budget = ElasticHotPoolBudget::new(mla_layers, max_hot_seqs, floor_blocks);
        assert_eq!(budget.max_total_blocks(), 15 * 8 * 35);

        // Register 2 sequences x 15 MLA layers; only seq A (tier 1..=15) is active initially.
        for seq in 0..2u64 {
            for layer in 0..mla_layers as u64 {
                let id = seq * 100 + layer + 1;
                budget.register_tier(id, cfg.hot_window_blocks, EVICT_LOOKAHEAD_BLOCKS);
            }
        }
        for layer in 0..mla_layers as u64 {
            budget.set_active(layer + 1, true);
        }

        // B=1 borrows full per-layer reserve (8 * 35 = 280 blocks -> 277 hot window + 1 sink + 2 lookahead).
        let lim_b1 = budget.limits_for(1).expect("tier 1 limits");
        assert_eq!(lim_b1.target_ring_slots, 279);
        assert_eq!(lim_b1.target_hot_window_blocks, 277);
        assert_eq!(lim_b1.floor_total_blocks, 35);

        let mut planner = TierBlockPlanner::new_elastic(cfg);
        assert!(!planner.has_evicted_cold_blocks());
        let mut held = 0usize;
        for blk in 0..200usize {
            let start = blk * BLOCK_TOKENS;
            let actions = planner
                .prepare_window_elastic(
                    start,
                    BLOCK_TOKENS,
                    start,
                    lim_b1.target_hot_window_blocks,
                    lim_b1.target_ring_slots,
                    |_| true,
                )
                .expect("elastic prepare within borrowed budget");
            for act in actions {
                match act {
                    PlanAction::MapSink { .. } | PlanAction::AllocHotSlot { .. } => {
                        assert!(budget.note_acquire(1, 1));
                        held += 1;
                    }
                    PlanAction::ReleaseHotSlot { .. } => {
                        budget.note_release(1, 1);
                        held -= 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(held, 200);
        assert!(!planner.has_evicted_cold_blocks());
        assert_eq!(planner.cold_blocks_count(), 0);
        assert_eq!(budget.held_of(1), 200);

        // Activate seq B (tiers 101..=115): B=2 fair share drops to 140 blocks/layer.
        for layer in 0..mla_layers as u64 {
            budget.set_active(100 + layer + 1, true);
        }
        let lim_b2 = budget.limits_for(101).expect("tier 101 limits");
        assert_eq!(lim_b2.target_ring_slots, 139);
        assert_eq!(lim_b2.target_hot_window_blocks, 137);

        // Fill other layers of seq A evenly (200 blocks each, plus 80 more on every layer = 4200 full pool).
        for layer in 0..mla_layers as u64 {
            let id = layer + 1;
            let want = 280usize.saturating_sub(budget.held_of(id));
            assert!(budget.note_acquire(id, want));
        }
        assert_eq!(budget.remaining_capacity(), 0);
        let plan = budget.reclaim_plan(101, 40);
        assert_eq!(plan, vec![(1, 40)]);

        // Reclaim 60 blocks from planner: evicts oldest hot blocks to cold and frees ring slots, keeping floor intact.
        let reclaim_acts = planner.plan_reclaim(60, 200 * BLOCK_TOKENS);
        let released = reclaim_acts
            .iter()
            .filter(|a| matches!(a, PlanAction::ReleaseHotSlot { .. }))
            .count();
        assert_eq!(released, 60);
        assert!(planner.has_evicted_cold_blocks());
        assert_eq!(planner.cold_blocks_count(), 60);
        assert!(planner.live_ring_slots() >= cfg.ring_slots);

        // Over-requesting reclaim never breaches the per-seq fairness floor (cfg.ring_slots).
        let floor_acts = planner.plan_reclaim(500, 200 * BLOCK_TOKENS);
        let floor_released = floor_acts
            .iter()
            .filter(|a| matches!(a, PlanAction::ReleaseHotSlot { .. }))
            .count();
        assert!(floor_released > 0);
        assert_eq!(planner.live_ring_slots(), cfg.ring_slots);
        assert!(planner.plan_reclaim(10, 200 * BLOCK_TOKENS).is_empty());

        let freed_slots = planner.reset_elastic();
        assert_eq!(freed_slots.len(), cfg.ring_slots);
        assert!(!planner.has_evicted_cold_blocks());
        assert_eq!(planner.live_ring_slots(), 0);
    }

    #[test]
    fn dma_staging_policy_lru_and_prewarm_helpers() {
        // Strict VT-d (devicemap disallowed) defaults to DMA staging; non-IOMMU defaults to DEVICEMAP.
        assert!(cold_stage_dma_enabled_from(None, false));
        assert!(!cold_stage_dma_enabled_from(None, true));
        assert!(!cold_stage_dma_enabled_from(Some("0"), false));
        assert!(!cold_stage_dma_enabled_from(Some("false"), false));
        assert!(cold_stage_dma_enabled_from(Some("1"), true));
        assert!(cold_stage_dma_enabled_from(Some("true"), true));

        let default_slots = resolve_cold_stage_cache_slots_from(None);
        assert_eq!(
            default_slots,
            (DEFAULT_COLD_STAGE_CACHE_MIB * MIB_BYTES) / BLOCK_TOTAL_BYTES
        );
        assert!(
            resolve_cold_stage_cache_slots_from(Some("64"))
                > resolve_cold_stage_cache_slots_from(Some("32"))
        );
        assert_eq!(
            resolve_cold_stage_cache_slots_from(Some("1")),
            (MIN_COLD_STAGE_CACHE_MIB * MIB_BYTES) / BLOCK_TOTAL_BYTES
        );

        assert_eq!(
            resolve_cold_prewarm_slabs_from(None),
            DEFAULT_COLD_PREWARM_SLABS
        );
        assert_eq!(resolve_cold_prewarm_slabs_from(Some("0")), 0);
        assert_eq!(resolve_cold_prewarm_slabs_from(Some("3")), 3);
        assert_eq!(prewarm_slabs_needed(0, 0, 0, 0, 8, 2), 2);
        assert_eq!(prewarm_slabs_needed(0, 1, 1, 0, 8, 2), 0);
        assert_eq!(
            prewarm_slabs_needed(1, 0, 0, BLOCKS_PER_SUPER_SLAB, 8, 2),
            1
        );
        assert_eq!(prewarm_slabs_needed(1, 0, 0, 10, 8, 2), 2);
        assert_eq!(prewarm_slabs_needed(8, 0, 0, 0, 8, 2), 0);

        let mut lru = ColdStageLru::new(2);
        assert_eq!(lru.capacity(), 2);
        let batch1 = lru.stage_batch(&[(1, 10), (1, 11)]).expect("fits 2 slots");
        assert!(batch1[0].needs_htod && batch1[1].needs_htod);
        assert_ne!(batch1[0].slot_idx, batch1[1].slot_idx);
        let (s0, s1) = (batch1[0].slot_idx, batch1[1].slot_idx);

        // Batch exceeding cache capacity fails cleanly so caller splits into multi-pass chunks.
        assert!(lru.stage_batch(&[(1, 10), (1, 11), (1, 12)]).is_err());

        // Pinning (1, 11) and adding (1, 12) hits 11 without H2D and evicts LRU (1, 10).
        let batch2 = lru.stage_batch(&[(1, 11), (1, 12)]).expect("evicts LRU");
        assert!(!batch2[0].needs_htod);
        assert_eq!(batch2[0].slot_idx, s1);
        assert!(batch2[1].needs_htod);
        assert_eq!(batch2[1].slot_idx, s0);

        // Reusing global_slot 11 with a newer generation misses stale cached bytes.
        let batch3 = lru.stage_batch(&[(2, 11)]).expect("new gen misses");
        assert!(batch3[0].needs_htod);
    }

    #[test]
    fn elastic_under_provisioned_respects_max_growable_without_alloc_overflow() {
        let cfg = TierConfig::resolve(
            1,
            64 * BLOCK_TOKENS,
            Glm5NextKvFormat::I8G64,
            HotWindowPolicy::Tokens(32 * BLOCK_TOKENS),
        )
        .expect("32K hot window");
        let mut planner = TierBlockPlanner::new_elastic(cfg);
        // Simulate pool pressure capping this tier at 10 ring slots (< cfg.ring_slots = 34).
        let cap_ring = 10usize;
        let cap_hot = cap_ring - EVICT_LOOKAHEAD_BLOCKS;
        for blk in 0..20usize {
            let start = blk * BLOCK_TOKENS;
            let actions = planner
                .prepare_window_elastic(start, BLOCK_TOKENS, start, cap_hot, cap_ring, |_| false)
                .expect("evicts and reuses within capped ring slots");
            let allocs = actions
                .iter()
                .filter(|a| matches!(a, PlanAction::AllocHotSlot { .. }))
                .count();
            if blk > cap_ring {
                assert_eq!(allocs, 0, "must not emit AllocHotSlot past max_growable");
            }
            assert!(planner.live_ring_slots() <= cap_ring);
        }
        assert_eq!(planner.live_ring_slots(), cap_ring);
        assert!(planner.has_evicted_cold_blocks());
    }

    #[test]
    fn elastic_prefill_and_decode_136k_keeps_zero_cold_blocks() {
        let mla_layers = 11usize;
        let max_hot_seqs = 8usize;
        let cfg = TierConfig::resolve(
            1,
            262_144,
            Glm5NextKvFormat::I8G64,
            HotWindowPolicy::Tokens(32 * BLOCK_TOKENS),
        )
        .expect("32K hot window for 256K capacity");
        let floor_blocks = cfg.sink_blocks + cfg.ring_slots;
        let mut budget = ElasticHotPoolBudget::new(mla_layers, max_hot_seqs, floor_blocks);
        let mut planners: Vec<TierBlockPlanner> = (0..mla_layers)
            .map(|layer| {
                let id = (layer + 1) as u64;
                budget.register_tier(id, cfg.hot_window_blocks, EVICT_LOOKAHEAD_BLOCKS);
                budget.set_active(id, true);
                TierBlockPlanner::new_elastic(cfg)
            })
            .collect();

        // Simulate 136K prefill in 8K chunks across all 11 MLA layers.
        let chunk = 8 * BLOCK_TOKENS;
        for step_idx in 0..17usize {
            let start = step_idx * chunk;
            for (layer, planner) in planners.iter_mut().enumerate() {
                let id = (layer + 1) as u64;
                let limits = budget.limits_for(id).expect("tier limits");
                let max_alloc = planner.blocks_needed_for(start, chunk, limits.target_ring_slots);
                let mut reserved = 0usize;
                for _ in 0..max_alloc {
                    if budget.note_acquire(id, 1) {
                        reserved += 1;
                    } else {
                        break;
                    }
                }
                let sink_need = usize::from(start == 0 && step_idx == 0);
                let avail_for_ring = reserved - sink_need;
                let pool_rem = if reserved < max_alloc {
                    0
                } else {
                    budget.remaining_capacity()
                };
                let (eff_hot, eff_ring) = effective_elastic_limits(
                    limits,
                    planner.live_ring_slots(),
                    avail_for_ring,
                    pool_rem,
                );
                let actions = planner
                    .prepare_window_elastic(start, chunk, start, eff_hot, eff_ring, |_| true)
                    .expect("chunk prepare succeeds without cold eviction");
                let used = actions
                    .iter()
                    .filter(|a| {
                        matches!(
                            a,
                            PlanAction::MapSink { .. } | PlanAction::AllocHotSlot { .. }
                        )
                    })
                    .count();
                assert!(used <= reserved);
                if reserved > used {
                    budget.note_release(id, reserved - used);
                }
                assert!(
                    !planner.has_evicted_cold_blocks(),
                    "layer {layer} evicted cold blocks at chunk {step_idx}"
                );
            }
        }

        // Verify decode with 1-block lookahead stays hot-ready and never evicts.
        let decode_start = 17 * chunk - 512;
        let decode_len = 8 + BLOCK_TOKENS;
        for (layer, planner) in planners.iter_mut().enumerate() {
            let id = (layer + 1) as u64;
            let limits = budget.limits_for(id).expect("tier limits");
            let max_alloc =
                planner.blocks_needed_for(decode_start, decode_len, limits.target_ring_slots);
            assert!(budget.note_acquire(id, max_alloc));
            let (eff_hot, eff_ring) = effective_elastic_limits(
                limits,
                planner.live_ring_slots(),
                max_alloc,
                budget.remaining_capacity(),
            );
            let _ = planner
                .prepare_window_elastic(
                    decode_start,
                    decode_len,
                    decode_start,
                    eff_hot,
                    eff_ring,
                    |_| true,
                )
                .expect("decode lookahead prepare");
            assert!(!planner.has_evicted_cold_blocks());
            let (hot2, ring2) = effective_elastic_limits(
                limits,
                planner.live_ring_slots(),
                0,
                budget.remaining_capacity(),
            );
            assert!(planner.window_hot_ready(decode_start + 8, decode_len, hot2, ring2));
            assert!(planner.can_stay_hot_for_window(decode_start + 8, decode_len, hot2, ring2));
        }

        // Near the eviction ceiling, tree headroom reports false before any cold eviction occurs.
        let mut near_full = TierBlockPlanner::new_elastic(cfg);
        let near_limits = ElasticTierLimits {
            target_hot_window_blocks: 10,
            target_ring_slots: 12,
            floor_total_blocks: 35,
        };
        let _ = near_full
            .prepare_window_elastic(0, 9 * BLOCK_TOKENS, 0, 10, 12, |_| true)
            .expect("9 blocks hot");
        assert!(!near_full.has_evicted_cold_blocks());
        assert!(!near_full.can_stay_hot_for_window(
            9 * BLOCK_TOKENS,
            BLOCK_TOKENS,
            near_limits.target_hot_window_blocks,
            near_limits.target_ring_slots,
        ));

        // Exhausted pool (pool_remaining == 0) caps eff_ring at live + avail so allocations never overflow.
        let tight = ElasticTierLimits {
            target_hot_window_blocks: 277,
            target_ring_slots: 279,
            floor_total_blocks: 35,
        };
        assert_eq!(effective_elastic_limits(tight, 40, 2, 0), (40, 42));
        assert_eq!(effective_elastic_limits(tight, 40, 0, 500), (277, 279));
    }
}
