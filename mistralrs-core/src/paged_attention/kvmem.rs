//! Tiered KV working-set planning.
//!
//! This module owns logical block metadata and host-side payloads. GPU cache
//! allocation and CUDA copies remain in the cache engine; keeping the planner
//! independent makes it usable by both CUDA and CPU tests.

use std::collections::{HashMap, HashSet};

use super::{
    block_pool::BlockPool,
    cache_engine::{CacheEngine, KVCacheBlockSnapshot},
};

const DEFAULT_GPU_TOKENS: usize = 32 * 1024;
const DEFAULT_GENERATION_TOKENS: usize = 2 * 1024;
const DEFAULT_BLOCK_TOKENS: usize = 32;
pub const KVMEM_NULL_LOGICAL_ID: u64 = 0;
pub const KVMEM_UNMAPPED_SLOT: usize = usize::MAX;

#[derive(Debug)]
pub struct KvMemSlotPool {
    logical_to_slot: HashMap<u64, usize>,
    slot_logical_refs: Vec<usize>,
    num_used_slots: usize,
}

impl KvMemSlotPool {
    pub fn new(num_gpu_blocks: usize) -> Self {
        Self {
            logical_to_slot: HashMap::new(),
            slot_logical_refs: vec![0; num_gpu_blocks],
            num_used_slots: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slot_logical_refs.len().saturating_sub(1)
    }

    pub fn num_free_slots(&self) -> usize {
        self.capacity() - self.num_used_slots
    }

    pub fn num_used_slots(&self) -> usize {
        self.num_used_slots
    }

    pub fn slot(&self, logical_id: u64) -> Option<usize> {
        self.logical_to_slot.get(&logical_id).copied()
    }

    pub fn allocate(
        &mut self,
        block_pool: &mut BlockPool,
        logical_ids: &[u64],
    ) -> Option<Vec<(u64, usize)>> {
        let mut seen = HashSet::with_capacity(logical_ids.len());
        let pending = logical_ids
            .iter()
            .copied()
            .filter(|id| {
                *id != KVMEM_NULL_LOGICAL_ID && self.slot(*id).is_none() && seen.insert(*id)
            })
            .collect::<Vec<_>>();
        let slots = block_pool.get_new_blocks(pending.len())?;
        let bindings = pending.into_iter().zip(slots).collect::<Vec<_>>();
        for &(logical_id, slot) in &bindings {
            self.bind(logical_id, slot);
        }
        Some(bindings)
    }

    pub fn bind(&mut self, logical_id: u64, physical_slot: usize) {
        assert!(
            physical_slot > 0,
            "KVMem cannot bind the null physical slot"
        );
        assert!(
            physical_slot < self.slot_logical_refs.len(),
            "KVMem physical slot is out of range"
        );
        assert_ne!(logical_id, KVMEM_NULL_LOGICAL_ID);
        if let Some(previous) = self.slot(logical_id) {
            assert_eq!(
                previous, physical_slot,
                "release a KVMem binding before remapping it"
            );
            return;
        }
        self.logical_to_slot.insert(logical_id, physical_slot);
        if self.slot_logical_refs[physical_slot] == 0 {
            self.num_used_slots += 1;
        }
        self.slot_logical_refs[physical_slot] += 1;
    }

    pub fn release(&mut self, logical_id: u64) -> Option<usize> {
        let slot = self.logical_to_slot.remove(&logical_id)?;
        self.slot_logical_refs[slot] -= 1;
        if self.slot_logical_refs[slot] == 0 {
            self.num_used_slots -= 1;
        }
        Some(slot)
    }

    pub fn release_to_block_pool(
        &mut self,
        block_pool: &mut BlockPool,
        logical_id: u64,
    ) -> Option<usize> {
        let slot = self.release(logical_id)?;
        block_pool.free_blocks(&[slot]);
        Some(slot)
    }

    pub fn clear(&mut self) {
        assert_eq!(
            self.num_used_slots, 0,
            "cannot clear an occupied KVMem slot pool"
        );
        self.logical_to_slot.clear();
        self.slot_logical_refs.fill(0);
    }

    pub fn contains_logical(&self, logical_id: u64) -> bool {
        self.logical_to_slot.contains_key(&logical_id)
    }

    pub fn slot_ref_count(&self, slot: usize) -> usize {
        self.slot_logical_refs[slot]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMemTier {
    Gpu,
    PinnedHost,
    Nvme,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KvMemBlock {
    pub id: u64,
    pub origin_pos: u64,
    pub token_count: u32,
    pub mean_key: Vec<f32>,
    pub payload: Vec<u8>,
    pub tier: KvMemTier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvMemConfig {
    pub block_tokens: usize,
    pub gpu_tokens: usize,
    pub generation_reserve_tokens: usize,
    pub sink_blocks: usize,
    pub recent_blocks: usize,
}

impl KvMemConfig {
    pub fn new(
        block_tokens: usize,
        gpu_tokens: usize,
        generation_reserve_tokens: usize,
    ) -> anyhow::Result<Self> {
        if block_tokens == 0 || gpu_tokens < block_tokens {
            anyhow::bail!("KVMem block and GPU token budgets must be positive and aligned");
        }
        if !gpu_tokens.is_multiple_of(block_tokens) {
            anyhow::bail!("KVMem GPU token budget must be block aligned");
        }
        if !generation_reserve_tokens.is_multiple_of(block_tokens) {
            anyhow::bail!("KVMem generation reserve must be block aligned");
        }
        if generation_reserve_tokens >= gpu_tokens {
            anyhow::bail!("KVMem generation reserve must leave a retrieval budget");
        }
        Ok(Self {
            block_tokens,
            gpu_tokens,
            generation_reserve_tokens,
            sink_blocks: 1,
            recent_blocks: 4,
        })
    }

    pub fn from_env() -> anyhow::Result<Option<Self>> {
        if std::env::var_os("MISTRALRS_V100_KVMEM").is_none() {
            return Ok(None);
        }
        let block_tokens = env_usize("MISTRALRS_V100_KVMEM_BLOCK_TOKENS", DEFAULT_BLOCK_TOKENS)?;
        let gpu_tokens = env_usize("MISTRALRS_V100_KVMEM_GPU_TOKENS", DEFAULT_GPU_TOKENS)?;
        let reserve = env_usize(
            "MISTRALRS_V100_KVMEM_GEN_RESERVE",
            DEFAULT_GENERATION_TOKENS,
        )?;
        let mut config = Self::new(block_tokens, gpu_tokens, reserve)?;
        config.sink_blocks = env_usize("MISTRALRS_V100_KVMEM_SINK_BLOCKS", config.sink_blocks)?;
        config.recent_blocks =
            env_usize("MISTRALRS_V100_KVMEM_RECENT_BLOCKS", config.recent_blocks)?;
        Ok(Some(config))
    }

    pub fn retrieval_capacity_blocks(&self) -> usize {
        self.gpu_tokens / self.block_tokens - self.generation_reserve_tokens / self.block_tokens
    }
}

fn env_usize(name: &str, default: usize) -> anyhow::Result<usize> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse::<usize>()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvMemPlan {
    pub selected: Vec<u64>,
    pub stage_in: Vec<u64>,
    pub stage_out: Vec<u64>,
    pub keep: Vec<u64>,
    pub generation_reserve_blocks: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvMemStats {
    pub stage_in_blocks: u64,
    pub stage_out_blocks: u64,
    pub stage_in_bytes: u64,
    pub stage_out_bytes: u64,
    pub host_snapshot_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvMemForwardPlan {
    pub plan: KvMemPlan,
    pub physical_block_table: Vec<i32>,
    pub physical_slot_mapping: Vec<i64>,
}

#[derive(Debug)]
pub struct KvMemStore {
    config: KvMemConfig,
    blocks: HashMap<u64, KvMemBlock>,
    resident: HashSet<u64>,
    resident_slots: HashMap<u64, usize>,
    snapshots: HashMap<u64, KVCacheBlockSnapshot>,
    stats: KvMemStats,
}

impl KvMemStore {
    pub fn new(config: KvMemConfig) -> Self {
        Self {
            config,
            blocks: HashMap::new(),
            resident: HashSet::new(),
            resident_slots: HashMap::new(),
            snapshots: HashMap::new(),
            stats: KvMemStats::default(),
        }
    }

    pub fn config(&self) -> KvMemConfig {
        self.config
    }

    pub fn insert(&mut self, mut block: KvMemBlock) -> Option<KvMemBlock> {
        block.tier = KvMemTier::PinnedHost;
        self.blocks.insert(block.id, block)
    }

    pub fn remove(&mut self, id: u64) -> Option<KvMemBlock> {
        self.resident.remove(&id);
        self.resident_slots.remove(&id);
        if let Some(snapshot) = self.snapshots.remove(&id) {
            self.stats.host_snapshot_bytes = self
                .stats
                .host_snapshot_bytes
                .saturating_sub(snapshot_bytes(&snapshot));
        }
        self.blocks.remove(&id)
    }

    pub fn block(&self, id: u64) -> Option<&KvMemBlock> {
        self.blocks.get(&id)
    }

    pub fn resident(&self) -> &HashSet<u64> {
        &self.resident
    }

    pub fn resident_slot(&self, id: u64) -> Option<usize> {
        self.resident_slots.get(&id).copied()
    }

    pub fn physical_block_table(
        &self,
        logical_blocks: &[u64],
        max_blocks: usize,
    ) -> anyhow::Result<Vec<i32>> {
        if logical_blocks.len() > max_blocks {
            anyhow::bail!(
                "KVMem logical table has {} blocks but capacity is {max_blocks}",
                logical_blocks.len()
            );
        }
        let mut table = Vec::with_capacity(max_blocks);
        for &logical_id in logical_blocks {
            let physical = self
                .resident_slots
                .get(&logical_id)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("KVMem block {logical_id} is not resident"))?;
            table.push(i32::try_from(physical)?);
        }
        table.resize(max_blocks, 0);
        Ok(table)
    }

    pub fn physical_slot_mapping(
        &self,
        logical_blocks: &[u64],
        block_tokens: usize,
        start_token: usize,
        num_tokens: usize,
    ) -> anyhow::Result<Vec<i64>> {
        if block_tokens == 0 {
            anyhow::bail!("KVMem block size must be positive");
        }
        let mut slots = Vec::with_capacity(num_tokens);
        for token_pos in start_token..start_token.saturating_add(num_tokens) {
            let block_index = token_pos / block_tokens;
            let offset = token_pos % block_tokens;
            let logical_id = logical_blocks.get(block_index).ok_or_else(|| {
                anyhow::anyhow!("KVMem token position {token_pos} exceeds logical table")
            })?;
            let physical = self
                .resident_slots
                .get(logical_id)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("KVMem block {logical_id} is not resident"))?;
            let slot = physical
                .checked_mul(block_tokens)
                .and_then(|base| base.checked_add(offset))
                .ok_or_else(|| anyhow::anyhow!("KVMem slot index overflow"))?;
            slots.push(i64::try_from(slot)?);
        }
        Ok(slots)
    }

    pub fn snapshot(&self, id: u64) -> Option<&KVCacheBlockSnapshot> {
        self.snapshots.get(&id)
    }

    pub fn stats(&self) -> KvMemStats {
        self.stats
    }

    pub fn query_vector(query: &candle_core::Tensor) -> candle_core::Result<Vec<f32>> {
        let head_dim = query.dims().last().copied().ok_or_else(|| {
            candle_core::Error::msg("KVMem query tensor must have a head dimension")
        })?;
        if head_dim == 0 || query.elem_count() % head_dim != 0 {
            candle_core::bail!("KVMem query tensor has an invalid head dimension");
        }
        let rows = query.elem_count() / head_dim;
        let query = query
            .to_dtype(candle_core::DType::F32)?
            .contiguous()?
            .reshape((rows, head_dim))?
            .mean(0)?
            .to_device(&candle_core::Device::Cpu)?;
        query.to_vec1::<f32>()
    }

    pub fn observe_resident(
        &mut self,
        block: KvMemBlock,
        physical_slot: usize,
        start_offset: usize,
    ) -> bool {
        let id = block.id;
        let mut block = block;
        if let Some(previous) = self.blocks.get(&id) {
            if previous.token_count as usize != start_offset
                || previous.mean_key.len() != block.mean_key.len()
                || self.resident_slot(id) != Some(physical_slot)
            {
                return false;
            }
            let total = previous.token_count + block.token_count;
            for (key, old_key) in block.mean_key.iter_mut().zip(&previous.mean_key) {
                *key = (*old_key * previous.token_count as f32 + *key * block.token_count as f32)
                    / total as f32;
            }
            block.token_count = total;
        } else if start_offset != 0 {
            return false;
        }
        block.tier = KvMemTier::Gpu;
        self.blocks.insert(id, block);
        self.resident.insert(id);
        self.resident_slots.insert(id, physical_slot);
        true
    }

    pub fn stage_resident_plan(
        &mut self,
        plan: &KvMemPlan,
        physical_slots: &[(u64, usize)],
    ) -> anyhow::Result<()> {
        if !plan.stage_in.is_empty() || !plan.stage_out.is_empty() {
            anyhow::bail!("KVMem dense forward cannot move nonresident pages");
        }
        let slots = physical_slots.iter().copied().collect::<HashMap<_, _>>();
        if plan.selected.len() != slots.len()
            || plan.selected.iter().any(|id| {
                slots
                    .get(id)
                    .is_none_or(|slot| self.resident_slot(*id) != Some(*slot))
            })
        {
            anyhow::bail!("KVMem dense plan does not match its resident slots");
        }
        Ok(())
    }

    pub fn prepare_forward(
        &mut self,
        cache_engine: &CacheEngine,
        query: &candle_core::Tensor,
        logical_blocks: &[u64],
        sink: &[u64],
        recent: &[u64],
        pinned: &[u64],
        physical_slots: &[(u64, usize)],
        max_blocks: usize,
        block_tokens: usize,
        start_token: usize,
        num_tokens: usize,
    ) -> candle_core::Result<KvMemForwardPlan> {
        let query = Self::query_vector(query)?;
        let plan = self
            .plan(&query, sink, recent, pinned)
            .map_err(candle_core::Error::msg)?;
        self.stage_plan(cache_engine, &plan, physical_slots)?;
        let physical_block_table = self
            .physical_block_table(logical_blocks, max_blocks)
            .map_err(candle_core::Error::msg)?;
        let physical_slot_mapping = self
            .physical_slot_mapping(logical_blocks, block_tokens, start_token, num_tokens)
            .map_err(candle_core::Error::msg)?;
        Ok(KvMemForwardPlan {
            plan,
            physical_block_table,
            physical_slot_mapping,
        })
    }

    pub fn stage_out_block(
        &mut self,
        cache_engine: &CacheEngine,
        logical_id: u64,
        physical_block: usize,
    ) -> candle_core::Result<()> {
        if !self.blocks.contains_key(&logical_id) {
            candle_core::bail!("KVMem block {logical_id} is not registered");
        }
        let snapshot = cache_engine.export_block(physical_block)?;
        let bytes = snapshot_bytes(&snapshot);
        if let Some(previous) = self.snapshots.insert(logical_id, snapshot) {
            self.stats.host_snapshot_bytes = self
                .stats
                .host_snapshot_bytes
                .saturating_sub(snapshot_bytes(&previous));
        }
        self.stats.host_snapshot_bytes = self.stats.host_snapshot_bytes.saturating_add(bytes);
        self.stats.stage_out_blocks = self.stats.stage_out_blocks.saturating_add(1);
        self.stats.stage_out_bytes = self.stats.stage_out_bytes.saturating_add(bytes);
        self.resident.remove(&logical_id);
        self.resident_slots.remove(&logical_id);
        if let Some(block) = self.blocks.get_mut(&logical_id) {
            block.tier = KvMemTier::PinnedHost;
        }
        Ok(())
    }

    pub fn stage_in_block(
        &mut self,
        cache_engine: &CacheEngine,
        logical_id: u64,
        physical_block: usize,
    ) -> candle_core::Result<bool> {
        let Some(snapshot) = self.snapshots.get(&logical_id).cloned() else {
            return Ok(false);
        };
        cache_engine.import_block(physical_block, &snapshot)?;
        let bytes = snapshot_bytes(&snapshot);
        self.stats.stage_in_blocks = self.stats.stage_in_blocks.saturating_add(1);
        self.stats.stage_in_bytes = self.stats.stage_in_bytes.saturating_add(bytes);
        self.resident.insert(logical_id);
        self.resident_slots.insert(logical_id, physical_block);
        if let Some(block) = self.blocks.get_mut(&logical_id) {
            block.tier = KvMemTier::Gpu;
        }
        Ok(true)
    }

    pub fn stage_plan(
        &mut self,
        cache_engine: &CacheEngine,
        plan: &KvMemPlan,
        physical_slots: &[(u64, usize)],
    ) -> candle_core::Result<()> {
        let selected = plan.selected.iter().copied().collect::<HashSet<_>>();
        let mut mapped = HashSet::with_capacity(physical_slots.len());
        for &(logical_id, physical_block) in physical_slots {
            if !selected.contains(&logical_id) {
                candle_core::bail!(
                    "KVMem physical slot map contains unselected block {logical_id}"
                );
            }
            if !mapped.insert(physical_block) {
                candle_core::bail!("KVMem physical block {physical_block} is mapped twice");
            }
        }
        if selected
            .iter()
            .any(|logical_id| !physical_slots.iter().any(|(id, _)| id == logical_id))
        {
            candle_core::bail!("KVMem stage plan is missing a selected physical slot");
        }
        let old_slots = self.resident_slots.clone();
        for &(logical_id, physical_block) in physical_slots {
            if plan.stage_in.contains(&logical_id)
                && plan.keep.iter().any(|keep_id| {
                    old_slots
                        .get(keep_id)
                        .is_some_and(|slot| *slot == physical_block)
                })
            {
                candle_core::bail!(
                    "KVMem stage-in block {logical_id} would overwrite a kept physical block"
                );
            }
        }
        for &logical_id in &plan.stage_out {
            let Some(&physical_block) = old_slots.get(&logical_id) else {
                candle_core::bail!("KVMem stage-out block {logical_id} has no resident slot");
            };
            self.stage_out_block(cache_engine, logical_id, physical_block)?;
        }
        for &(logical_id, physical_block) in physical_slots {
            if plan.stage_in.contains(&logical_id) {
                let restored = self.stage_in_block(cache_engine, logical_id, physical_block)?;
                if !restored {
                    candle_core::bail!(
                        "KVMem block {logical_id} has no host snapshot for stage-in"
                    );
                }
            }
        }
        self.commit_resident_slots(plan, physical_slots);
        Ok(())
    }

    pub fn commit_resident(&mut self, plan: &KvMemPlan) {
        self.resident.clear();
        self.resident_slots.clear();
        self.resident.extend(plan.selected.iter().copied());
        for block in self.blocks.values_mut() {
            block.tier = if self.resident.contains(&block.id) {
                KvMemTier::Gpu
            } else {
                KvMemTier::PinnedHost
            };
        }
    }

    pub fn commit_resident_slots(&mut self, plan: &KvMemPlan, physical_slots: &[(u64, usize)]) {
        self.commit_resident(plan);
        let selected = plan.selected.iter().copied().collect::<HashSet<_>>();
        self.resident_slots.extend(
            physical_slots
                .iter()
                .copied()
                .filter(|(id, _)| selected.contains(id)),
        );
    }

    pub fn plan(
        &self,
        query: &[f32],
        sink: &[u64],
        recent: &[u64],
        pinned: &[u64],
    ) -> anyhow::Result<KvMemPlan> {
        let blocks = self.blocks.keys().copied().collect::<Vec<_>>();
        self.plan_for_blocks(query, &blocks, sink, recent, pinned)
    }

    pub fn plan_for_blocks(
        &self,
        query: &[f32],
        logical_blocks: &[u64],
        sink: &[u64],
        recent: &[u64],
        pinned: &[u64],
    ) -> anyhow::Result<KvMemPlan> {
        if query.is_empty() {
            anyhow::bail!("KVMem query vector must not be empty");
        }
        let owned = logical_blocks.iter().copied().collect::<HashSet<_>>();
        if logical_blocks.iter().any(|id| {
            self.blocks
                .get(id)
                .is_none_or(|block| block.mean_key.len() != query.len())
        }) {
            anyhow::bail!("KVMem request has missing or incompatible mean-key metadata");
        }
        let capacity = self.config.retrieval_capacity_blocks();
        let mut selected = Vec::with_capacity(capacity);
        let mut selected_set = HashSet::with_capacity(capacity);
        for &id in sink.iter().chain(recent).chain(pinned) {
            if owned.contains(&id) && selected_set.insert(id) {
                selected.push(id);
            }
        }
        if selected.len() > capacity {
            anyhow::bail!("KVMem pinned blocks exceed retrieval capacity");
        }

        let mut candidates = self
            .blocks
            .values()
            .filter(|block| owned.contains(&block.id) && !selected_set.contains(&block.id))
            .map(|block| (score(query, &block.mean_key), block.origin_pos, block.id))
            .collect::<Vec<_>>();
        candidates.sort_by(|lhs, rhs| {
            rhs.0
                .total_cmp(&lhs.0)
                .then_with(|| lhs.1.cmp(&rhs.1))
                .then_with(|| lhs.2.cmp(&rhs.2))
        });
        for (_, _, id) in candidates.into_iter().take(capacity - selected.len()) {
            selected.push(id);
            selected_set.insert(id);
        }
        selected.sort_by_key(|id| self.blocks[id].origin_pos);

        let keep = selected
            .iter()
            .copied()
            .filter(|id| self.resident.contains(id))
            .collect::<Vec<_>>();
        let stage_in = selected
            .iter()
            .copied()
            .filter(|id| !self.resident.contains(id))
            .collect::<Vec<_>>();
        let stage_out = self
            .resident
            .iter()
            .copied()
            .filter(|id| owned.contains(id) && !selected_set.contains(id))
            .collect::<Vec<_>>();
        Ok(KvMemPlan {
            selected,
            stage_in,
            stage_out,
            keep,
            generation_reserve_blocks: self.config.generation_reserve_tokens
                / self.config.block_tokens,
        })
    }
}

fn snapshot_bytes(snapshot: &KVCacheBlockSnapshot) -> u64 {
    snapshot
        .iter()
        .map(|(_, key, value)| {
            (key.elem_count() * key.dtype().size_in_bytes()
                + value.elem_count() * value.dtype().size_in_bytes()) as u64
        })
        .sum()
}

fn score(query: &[f32], key: &[f32]) -> f32 {
    query.iter().zip(key).map(|(query, key)| query * key).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::{CacheConfig, KvCacheLayout, ModelConfigMetadata, PagedCacheType};
    use candle_core::{DType, Device};

    fn block(id: u64, pos: u64, key: &[f32]) -> KvMemBlock {
        KvMemBlock {
            id,
            origin_pos: pos,
            token_count: 32,
            mean_key: key.to_vec(),
            payload: vec![id as u8; 8],
            tier: KvMemTier::PinnedHost,
        }
    }

    #[test]
    fn plan_is_position_ordered_but_scores_candidates() -> anyhow::Result<()> {
        let config = KvMemConfig::new(32, 128, 32)?;
        let mut store = KvMemStore::new(config);
        store.insert(block(1, 32, &[1.0, 0.0]));
        store.insert(block(2, 64, &[0.0, 1.0]));
        store.insert(block(3, 96, &[0.9, 0.1]));
        store.insert(block(4, 128, &[0.0, 0.9]));
        store.commit_resident(&store.plan(&[1.0, 0.0], &[], &[1], &[])?);
        let plan = store.plan(&[0.0, 1.0], &[], &[4], &[])?;
        assert_eq!(plan.selected, vec![2, 3, 4]);
        assert_eq!(plan.keep, vec![2, 3]);
        assert_eq!(plan.stage_in, vec![4]);
        assert_eq!(plan.stage_out, vec![1]);
        Ok(())
    }

    #[test]
    fn pinned_capacity_is_checked() -> anyhow::Result<()> {
        let config = KvMemConfig::new(32, 64, 32)?;
        let mut store = KvMemStore::new(config);
        store.insert(block(1, 0, &[1.0]));
        store.insert(block(2, 32, &[1.0]));
        store.insert(block(3, 64, &[1.0]));
        assert!(store.plan(&[1.0], &[1, 2, 3], &[], &[]).is_err());
        Ok(())
    }

    #[test]
    fn environment_gate_is_opt_in() {
        assert!(
            std::env::var_os("MISTRALRS_V100_KVMEM").is_none() || KvMemConfig::from_env().is_ok()
        );
    }

    #[test]
    fn remaps_logical_blocks_in_position_order() -> anyhow::Result<()> {
        let config = KvMemConfig::new(32, 128, 32)?;
        let mut store = KvMemStore::new(config);
        store.insert(block(10, 0, &[1.0]));
        store.insert(block(20, 32, &[1.0]));
        store.commit_resident_slots(
            &KvMemPlan {
                selected: vec![10, 20],
                stage_in: vec![],
                stage_out: vec![],
                keep: vec![10, 20],
                generation_reserve_blocks: 1,
            },
            &[(10, 3), (20, 1)],
        );
        assert_eq!(store.physical_block_table(&[10, 20], 4)?, vec![3, 1, 0, 0]);
        assert_eq!(
            store.physical_slot_mapping(&[10, 20], 32, 31, 2)?,
            vec![127, 32]
        );
        Ok(())
    }

    #[test]
    fn query_vector_reduces_all_query_rows_to_one_head_vector() -> candle_core::Result<()> {
        let query = candle_core::Tensor::new(
            &[
                1.0f32, 3.0, 5.0, 7.0, // first token
                3.0, 5.0, 7.0, 9.0, // second token
            ],
            &candle_core::Device::Cpu,
        )?
        .reshape((2, 2, 2))?;
        assert_eq!(KvMemStore::query_vector(&query)?, vec![4.0, 6.0]);
        Ok(())
    }

    #[test]
    fn stage_plan_round_trips_a_host_snapshot() -> candle_core::Result<()> {
        let model = ModelConfigMetadata {
            max_seq_len: 4096,
            num_layers: 2,
            hidden_size: 1024,
            num_kv_heads: 4,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 2,
            cache_type: PagedCacheType::Auto,
            kv_cache_group_ids: vec![0],
        };
        let engine = CacheEngine::new(&model, &cache, DType::BF16, &Device::Cpu, vec![None; 2])?;
        let config = KvMemConfig::new(32, 64, 32).expect("valid test config");
        let mut store = KvMemStore::new(config);
        store.insert(block(7, 0, &[1.0, 0.0]));
        store.commit_resident_slots(
            &KvMemPlan {
                selected: vec![7],
                stage_in: vec![],
                stage_out: vec![],
                keep: vec![7],
                generation_reserve_blocks: 1,
            },
            &[(7, 0)],
        );
        let plan = KvMemPlan {
            selected: vec![],
            stage_in: vec![],
            stage_out: vec![7],
            keep: vec![],
            generation_reserve_blocks: 1,
        };
        store.stage_plan(&engine, &plan, &[])?;
        assert!(store.snapshot(7).is_some());
        assert!(store.resident().is_empty());
        assert_eq!(store.stats().stage_out_blocks, 1);
        assert!(store.stats().stage_out_bytes > 0);

        let restore = KvMemPlan {
            selected: vec![7],
            stage_in: vec![7],
            stage_out: vec![],
            keep: vec![],
            generation_reserve_blocks: 1,
        };
        store.stage_plan(&engine, &restore, &[(7, 1)])?;
        assert_eq!(store.resident_slot(7), Some(1));
        assert_eq!(store.stats().stage_in_blocks, 1);
        Ok(())
    }
}
