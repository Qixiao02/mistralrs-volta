//! KV Cache Manager for paged attention.
//!
//! This is a port of vLLM's v1 `KVCacheManager` + `FullAttentionManager`.
//! It manages block allocation, prefix cache lookups, and per-request block tracking.
//!
//! The manager owns a `BlockPool` and provides high-level operations:
//! - `get_computed_blocks`: Find the longest prefix cache hit for a request.
//! - `allocate_slots`: Allocate blocks for new tokens.
//! - `free`: Free blocks when a request completes or is preempted.
//! - `cache_blocks`: Cache newly-full blocks after computation.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};

use crate::{
    kv_cache::{HybridCache, RecurrentStateSnapshot},
    sequence::Sequence,
};

use super::block_hash::BlockHash;
use super::block_pool::{BlockPool, PrefixBlockRetention};
use super::{
    cache_engine::{CacheEngine, SwappedKvBlocks},
    kvmem::{
        KvMemBlock, KvMemConfig, KvMemForwardPlan, KvMemPlan, KvMemSlotPool, KvMemStore, KvMemTier,
        KVMEM_NULL_LOGICAL_ID, KVMEM_UNMAPPED_SLOT,
    },
    l2_prefix_cache::{CompactAuxBlockPayload, PagedKvAuxiliaryBlockStore, SwappedAuxTailState},
};

const KVMEM_SCHEDULER_LOGICAL_ID_BASE: u64 = 1 << 63;
const PAGED_SWAP_MIB_ENV: &str = "MISTRALRS_PAGED_SWAP_MIB";
const DEFAULT_PAGED_SWAP_MIB: usize = 16 * 1024;
const BYTES_PER_MIB: usize = 1024 * 1024;

#[derive(Debug)]
pub(crate) enum SwappedRecurrentBlocks {
    Snapshots {
        snapshots: Vec<RecurrentStateSnapshot>,
        bytes: usize,
    },
    #[cfg(feature = "cuda")]
    PinnedDma(crate::cuda::pinned_arena::PinnedRecurrentSwap),
}

impl SwappedRecurrentBlocks {
    pub(crate) fn from_snapshots(snapshots: Vec<RecurrentStateSnapshot>) -> Self {
        let bytes = snapshots
            .iter()
            .map(|snap| {
                snap.conv_state
                    .elem_count()
                    .saturating_mul(snap.conv_state.dtype().size_in_bytes())
                    .saturating_add(
                        snap.recurrent_state
                            .elem_count()
                            .saturating_mul(snap.recurrent_state.dtype().size_in_bytes()),
                    )
            })
            .fold(0usize, usize::saturating_add);
        Self::Snapshots { snapshots, bytes }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Snapshots { bytes, .. } => *bytes,
            #[cfg(feature = "cuda")]
            Self::PinnedDma(pinned) => pinned.bytes,
        }
    }
}

#[derive(Debug)]
pub(crate) struct SwappedPagedSession {
    pub computed_tokens: usize,
    pub was_completion: bool,
    pub kv_blocks: SwappedKvBlocks,
    pub recurrent_state: SwappedRecurrentBlocks,
    pub aux_blocks: Option<Vec<CompactAuxBlockPayload>>,
    pub aux_tail: Option<SwappedAuxTailState>,
    pub bytes: usize,
}

impl SwappedPagedSession {
    pub fn from_swapped(
        computed_tokens: usize,
        was_completion: bool,
        kv_blocks: SwappedKvBlocks,
        recurrent_state: SwappedRecurrentBlocks,
        aux_blocks: Option<Vec<CompactAuxBlockPayload>>,
        aux_tail: Option<SwappedAuxTailState>,
    ) -> Self {
        let aux_block_bytes = aux_blocks
            .as_ref()
            .map_or(0, |blocks| blocks.iter().map(|b| b.bytes()).sum());
        let aux_tail_bytes = aux_tail.as_ref().map_or(0, |tail| tail.bytes);
        let bytes = kv_blocks
            .bytes()
            .saturating_add(recurrent_state.bytes())
            .saturating_add(aux_block_bytes)
            .saturating_add(aux_tail_bytes);
        Self {
            computed_tokens,
            was_completion,
            kv_blocks,
            recurrent_state,
            aux_blocks,
            aux_tail,
            bytes,
        }
    }
}

#[derive(Debug)]
pub(crate) struct SwappedPagedStore {
    sessions: HashMap<usize, SwappedPagedSession>,
    order: VecDeque<usize>,
    total_bytes: usize,
    max_bytes: usize,
}

impl SwappedPagedStore {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            sessions: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    pub fn from_env() -> Self {
        let mib = crate::utils::cuda_oom_ctx::effective_host_cache_mib(
            DEFAULT_PAGED_SWAP_MIB,
            PAGED_SWAP_MIB_ENV,
            4,
        );
        Self::new(mib.saturating_mul(BYTES_PER_MIB))
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn peek_meta(&self, sequence_id: usize) -> Option<(usize, bool)> {
        self.sessions
            .get(&sequence_id)
            .map(|session| (session.computed_tokens, session.was_completion))
    }

    pub fn insert(&mut self, sequence_id: usize, session: SwappedPagedSession) -> bool {
        self.remove(sequence_id);
        if self.max_bytes == 0 || session.bytes > self.max_bytes {
            return false;
        }
        while self.total_bytes.saturating_add(session.bytes) > self.max_bytes {
            let Some(evicted_id) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.sessions.remove(&evicted_id) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(session.bytes);
        self.order.push_back(sequence_id);
        self.sessions.insert(sequence_id, session);
        true
    }

    pub fn take(&mut self, sequence_id: usize) -> Option<SwappedPagedSession> {
        let session = self.sessions.remove(&sequence_id)?;
        self.total_bytes = self.total_bytes.saturating_sub(session.bytes);
        self.order.retain(|&id| id != sequence_id);
        Some(session)
    }

    pub fn remove(&mut self, sequence_id: usize) -> bool {
        self.take(sequence_id).is_some()
    }

    pub fn remove_many(&mut self, sequence_ids: &[usize]) {
        for &sequence_id in sequence_ids {
            self.remove(sequence_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swap_out(
        &mut self,
        seq: &mut Sequence,
        block_ids: &[usize],
        block_size: usize,
        was_completion: bool,
        cache_engine: Option<&CacheEngine>,
        mut hybrid: Option<&mut HybridCache>,
        aux_store: Option<&dyn PagedKvAuxiliaryBlockStore>,
    ) -> candle_core::Result<bool> {
        let sequence_id = *seq.id();
        let computed_tokens = seq.num_computed_tokens();
        let can_swap = self.max_bytes > 0
            && computed_tokens > 0
            && crate::scheduler::modality_signature(seq) == 0
            && !seq.has_suffix_only_prefill_toks()
            && block_size > 0
            && cache_engine.is_some()
            && block_ids.len() >= computed_tokens.div_ceil(block_size)
            && hybrid.as_ref().is_none_or(|cache| {
                seq.recurrent_state_idx()
                    .is_some_and(|slot_idx| cache.is_slot_initialized(slot_idx))
            });

        if !can_swap {
            self.remove(sequence_id);
            if let (Some(cache), Some(slot_idx)) =
                (hybrid.as_deref_mut(), seq.recurrent_state_idx())
            {
                if let Some(store) = aux_store {
                    store.release_slot_tail(sequence_id, slot_idx);
                }
                cache.release_seq(sequence_id, slot_idx)?;
                seq.set_recurrent_state_idx(None);
            }
            return Ok(false);
        }

        let cache_engine = cache_engine.expect("validated above");
        let needed_blocks = computed_tokens.div_ceil(block_size);
        let recurrent_state = match (hybrid.as_deref(), seq.recurrent_state_idx()) {
            (Some(cache), Some(slot_idx)) => {
                #[cfg(feature = "cuda")]
                {
                    if let Some(pinned) =
                        cache.export_swapped_recurrent_state_pinned(sequence_id, slot_idx)?
                    {
                        SwappedRecurrentBlocks::PinnedDma(pinned)
                    } else {
                        SwappedRecurrentBlocks::from_snapshots(
                            cache.export_swapped_recurrent_state(sequence_id, slot_idx)?,
                        )
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    SwappedRecurrentBlocks::from_snapshots(
                        cache.export_swapped_recurrent_state(sequence_id, slot_idx)?,
                    )
                }
            }
            _ => SwappedRecurrentBlocks::from_snapshots(Vec::new()),
        };
        let kv_blocks = cache_engine.export_blocks_swapped(&block_ids[..needed_blocks])?;
        let aux_blocks = aux_store
            .map(|store| store.export_blocks(&block_ids[..needed_blocks]))
            .transpose()?;
        let aux_tail = match (aux_store, seq.recurrent_state_idx()) {
            (Some(store), Some(slot_idx)) => {
                store.export_slot_tail(sequence_id, slot_idx, computed_tokens)?
            }
            _ => None,
        };
        if let (Some(cache), Some(slot_idx)) = (hybrid.as_deref_mut(), seq.recurrent_state_idx()) {
            if let Some(store) = aux_store {
                store.release_slot_tail(sequence_id, slot_idx);
            }
            cache.release_seq(sequence_id, slot_idx)?;
            seq.set_recurrent_state_idx(None);
        }
        Ok(self.insert(
            sequence_id,
            SwappedPagedSession::from_swapped(
                computed_tokens,
                was_completion,
                kv_blocks,
                recurrent_state,
                aux_blocks,
                aux_tail,
            ),
        ))
    }

    pub fn swap_in(
        &mut self,
        seq: &mut Sequence,
        new_block_ids: &[usize],
        cache_engine: Option<&CacheEngine>,
        mut hybrid: Option<&mut HybridCache>,
        aux_store: Option<&dyn PagedKvAuxiliaryBlockStore>,
    ) -> candle_core::Result<bool> {
        let sequence_id = *seq.id();
        let Some(session) = self.take(sequence_id) else {
            return Ok(false);
        };
        let Some(cache_engine) = cache_engine else {
            return Ok(false);
        };
        let num_kv_blocks = session.kv_blocks.num_blocks();
        if new_block_ids.len() < num_kv_blocks {
            return Ok(false);
        }

        let mut allocated_new_slot = false;
        let rollback_slot =
            |allocated: bool,
             seq: &mut Sequence,
             hybrid: Option<&mut HybridCache>,
             aux_store: Option<&dyn PagedKvAuxiliaryBlockStore>| {
                if let Some(slot_idx) = seq.recurrent_state_idx() {
                    if let Some(store) = aux_store {
                        store.release_slot_tail(sequence_id, slot_idx);
                    }
                    if allocated {
                        if let Some(cache) = hybrid {
                            let _ = cache.release_seq(sequence_id, slot_idx);
                        }
                        seq.set_recurrent_state_idx(None);
                    }
                }
            };

        if let Some(cache) = hybrid.as_deref_mut() {
            let slot_idx = match seq.recurrent_state_idx() {
                Some(slot_idx) => slot_idx,
                None => {
                    if !cache.has_free_slot() {
                        candle_core::bail!(
                            "no free recurrent slot for swap-in of sequence {sequence_id}"
                        );
                    }
                    let slot_idx = cache.reserve_seq_uninitialized(sequence_id)?;
                    seq.set_recurrent_state_idx(Some(slot_idx));
                    allocated_new_slot = true;
                    slot_idx
                }
            };
            let restore_res = match &session.recurrent_state {
                SwappedRecurrentBlocks::Snapshots { snapshots, .. } => {
                    cache.restore_recurrent_state(sequence_id, slot_idx, snapshots)
                }
                #[cfg(feature = "cuda")]
                SwappedRecurrentBlocks::PinnedDma(pinned) => {
                    cache.restore_swapped_recurrent_state_pinned(sequence_id, slot_idx, pinned)
                }
            };
            if let Err(err) = restore_res {
                rollback_slot(allocated_new_slot, seq, hybrid.as_deref_mut(), aux_store);
                return Err(err);
            }
        }

        if let Err(err) =
            cache_engine.import_blocks_swapped(&new_block_ids[..num_kv_blocks], &session.kv_blocks)
        {
            rollback_slot(allocated_new_slot, seq, hybrid.as_deref_mut(), aux_store);
            return Err(err);
        }
        if let Some(aux_blocks) = &session.aux_blocks {
            let Some(store) = aux_store else {
                rollback_slot(allocated_new_slot, seq, hybrid.as_deref_mut(), None);
                candle_core::bail!(
                    "swapped session has auxiliary blocks without an auxiliary block store"
                );
            };
            let aux_refs: Vec<&_> = aux_blocks.iter().collect();
            if let Err(err) = store.import_blocks(&new_block_ids[..num_kv_blocks], &aux_refs) {
                rollback_slot(allocated_new_slot, seq, hybrid.as_deref_mut(), aux_store);
                return Err(err);
            }
        }
        if let (Some(store), Some(slot_idx)) = (aux_store, seq.recurrent_state_idx()) {
            if let Err(err) = store.import_slot_tail(
                sequence_id,
                slot_idx,
                session.computed_tokens,
                session.aux_tail.as_ref(),
            ) {
                rollback_slot(allocated_new_slot, seq, hybrid, Some(store));
                return Err(err);
            }
        }
        Ok(true)
    }
}

/// Result of `get_computed_blocks`: cached block IDs and how many tokens they cover.
#[derive(Debug)]
pub struct ComputedBlocks {
    /// Block IDs from the prefix cache, one per block position.
    /// For models with sliding window layers, early blocks may be `null_block_id`
    /// (placeholder for blocks outside the attention window).
    pub block_ids: Vec<usize>,
    /// Number of tokens covered by the cached blocks.
    /// Always a multiple of `block_size`.
    pub num_computed_tokens: usize,
}

/// Per-request block allocation state.
struct RequestBlocks {
    /// Block IDs allocated for this request, in sequence order.
    block_ids: Vec<usize>,
    /// Number of blocks that are already cached (skip during `cache_blocks`).
    num_cached_blocks: usize,
    /// Logical tail capacity reserved for future physical allocation.
    reserved_blocks: usize,
    logical_block_ids: Vec<u64>,
    tiered: bool,
}

/// KV Cache Manager, manages block allocation and prefix caching.
///
/// Each instance handles one "type" of KV cache layer (e.g., full attention).
/// For models with alternating sliding window layers (Gemma2, GPT-OSS),
/// separate instances manage the full-attention and sliding-window block tables,
/// sharing the same underlying `BlockPool`.
pub struct KVCacheManager {
    block_pool: BlockPool,
    block_size: usize,
    enable_caching: bool,
    /// KV cache group IDs used for prefix cache lookups.
    /// Most models have a single group `[0]`. Models with multiple attention
    /// types (e.g., full + sliding window) use different group IDs per manager.
    kv_cache_group_ids: Vec<u32>,
    /// Per-request block tracking.
    req_to_blocks: HashMap<usize, RequestBlocks>,
    total_reserved_blocks: usize,
    kvmem: Option<KvMemStore>,
    kvmem_slot_pool: Option<KvMemSlotPool>,
    next_kvmem_logical_id: u64,
}

impl KVCacheManager {
    /// Create a new KV cache manager.
    ///
    /// - `num_gpu_blocks`: Total number of physical GPU blocks.
    /// - `block_size`: Tokens per block.
    /// - `enable_caching`: Whether prefix caching is enabled.
    /// - `kv_cache_group_ids`: Group IDs for prefix cache lookups.
    pub fn new(
        num_gpu_blocks: usize,
        block_size: usize,
        enable_caching: bool,
        kv_cache_group_ids: Vec<u32>,
    ) -> Self {
        let mut block_pool = BlockPool::new(num_gpu_blocks, enable_caching, block_size);
        block_pool.set_retention_group_ids(kv_cache_group_ids.clone());
        Self {
            block_pool,
            block_size,
            enable_caching,
            kv_cache_group_ids,
            req_to_blocks: HashMap::new(),
            total_reserved_blocks: 0,
            kvmem: None,
            kvmem_slot_pool: None,
            next_kvmem_logical_id: KVMEM_SCHEDULER_LOGICAL_ID_BASE,
        }
    }

    /// Get a reference to the block pool.
    pub fn block_pool(&self) -> &BlockPool {
        &self.block_pool
    }

    /// Get a mutable reference to the block pool.
    pub fn block_pool_mut(&mut self) -> &mut BlockPool {
        assert_eq!(
            self.total_reserved_blocks, 0,
            "cannot mutate the block pool while prompt reservations are active"
        );
        &mut self.block_pool
    }

    /// Enable the opt-in KVMem host working-set planner.
    pub fn enable_kvmem(&mut self, config: KvMemConfig) {
        assert!(
            self.req_to_blocks.is_empty(),
            "KVMem must be enabled before requests are allocated"
        );
        self.kvmem = Some(KvMemStore::new(config));
        self.kvmem_slot_pool = Some(KvMemSlotPool::new(self.block_pool.num_gpu_blocks()));
        self.next_kvmem_logical_id = KVMEM_SCHEDULER_LOGICAL_ID_BASE;
    }

    /// Enable KVMem from environment variables when the feature is requested.
    pub fn enable_kvmem_from_env(&mut self) -> anyhow::Result<bool> {
        let Some(config) = KvMemConfig::from_env()? else {
            return Ok(false);
        };
        self.enable_kvmem(config);
        Ok(true)
    }

    pub fn kvmem(&self) -> Option<&KvMemStore> {
        self.kvmem.as_ref()
    }

    pub fn kvmem_mut(&mut self) -> Option<&mut KvMemStore> {
        self.kvmem.as_mut()
    }

    pub fn kvmem_enabled(&self) -> bool {
        self.kvmem.is_some()
    }

    pub fn kvmem_slot_pool(&self) -> Option<&KvMemSlotPool> {
        self.kvmem_slot_pool.as_ref()
    }

    pub fn kvmem_logical_block_ids(&self, request_id: usize) -> Option<&[u64]> {
        self.req_to_blocks
            .get(&request_id)
            .map(|request| request.logical_block_ids.as_slice())
    }

    pub fn kvmem_physical_slots(&self, request_id: usize) -> Option<Vec<(u64, usize)>> {
        let request = self.req_to_blocks.get(&request_id)?;
        Some(
            request
                .logical_block_ids
                .iter()
                .copied()
                .zip(request.block_ids.iter().copied())
                .filter(|(logical_id, physical_slot)| {
                    *logical_id != KVMEM_NULL_LOGICAL_ID
                        && *physical_slot != 0
                        && *physical_slot != KVMEM_UNMAPPED_SLOT
                })
                .collect(),
        )
    }

    pub fn num_kvmem_logical_blocks(&self, request_id: usize) -> usize {
        self.req_to_blocks
            .get(&request_id)
            .map(|request| {
                request
                    .logical_block_ids
                    .iter()
                    .filter(|logical_id| **logical_id != 0)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn num_active_logical_blocks(&self) -> usize {
        self.req_to_blocks
            .values()
            .map(|request| {
                request
                    .logical_block_ids
                    .iter()
                    .filter(|logical_id| **logical_id != 0)
                    .count()
            })
            .sum()
    }

    fn new_kvmem_logical_ids(&mut self, num_blocks: usize) -> Vec<u64> {
        if self.kvmem_slot_pool.is_none() {
            return Vec::new();
        }
        let start = self.next_kvmem_logical_id;
        self.next_kvmem_logical_id = start
            .checked_add(u64::try_from(num_blocks).expect("KVMem logical block count overflow"))
            .expect("KVMem logical block ID overflow");
        (start..self.next_kvmem_logical_id).collect()
    }

    fn bind_kvmem_physical_blocks(&mut self, logical_ids: &[u64], physical_blocks: &[usize]) {
        let Some(slot_pool) = self.kvmem_slot_pool.as_mut() else {
            return;
        };
        for (&logical_id, &physical_slot) in logical_ids.iter().zip(physical_blocks) {
            if physical_slot != self.block_pool.null_block_id() {
                slot_pool.bind(logical_id, physical_slot);
            }
        }
    }

    fn allocate_kvmem_logical_ids(&mut self, physical_blocks: &[usize]) -> Vec<u64> {
        let mut logical_ids = self.new_kvmem_logical_ids(physical_blocks.len());
        for (logical_id, &physical_slot) in logical_ids.iter_mut().zip(physical_blocks) {
            if physical_slot == self.block_pool.null_block_id() {
                *logical_id = KVMEM_NULL_LOGICAL_ID;
            }
        }
        self.bind_kvmem_physical_blocks(&logical_ids, physical_blocks);
        logical_ids
    }

    pub fn allocate_kvmem_logical_slots(
        &mut self,
        request_id: usize,
        num_tokens: usize,
    ) -> Option<Vec<u64>> {
        self.kvmem.as_ref()?;
        let required = num_tokens.div_ceil(self.block_size);
        let existing = self.req_to_blocks.get(&request_id);
        if existing.is_some_and(|request| !request.tiered) {
            return None;
        }
        let allocated = existing.map_or(0, |request| request.logical_block_ids.len());
        let new_ids = self.new_kvmem_logical_ids(required.saturating_sub(allocated));
        let request = self
            .req_to_blocks
            .entry(request_id)
            .or_insert_with(|| RequestBlocks {
                block_ids: Vec::new(),
                num_cached_blocks: 0,
                reserved_blocks: 0,
                logical_block_ids: Vec::new(),
                tiered: true,
            });
        request.logical_block_ids.extend_from_slice(&new_ids);
        request
            .block_ids
            .resize(request.logical_block_ids.len(), KVMEM_UNMAPPED_SLOT);
        self.debug_assert_kvmem_invariant();
        Some(new_ids)
    }

    pub fn materialize_kvmem_slots(
        &mut self,
        request_id: usize,
        logical_ids: &[u64],
    ) -> Option<Vec<(u64, usize)>> {
        let request = self.req_to_blocks.get(&request_id)?;
        if !request.tiered {
            let slots = self.kvmem_slot_pool.as_ref()?;
            let owned = request
                .logical_block_ids
                .iter()
                .copied()
                .collect::<HashSet<_>>();
            return logical_ids
                .iter()
                .map(|id| {
                    owned
                        .contains(id)
                        .then(|| slots.slot(*id).map(|slot| (*id, slot)))
                        .flatten()
                })
                .collect();
        }
        let owned = request
            .logical_block_ids
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        if logical_ids.iter().any(|id| !owned.contains(id)) {
            return None;
        }
        let pending = logical_ids.iter().copied().collect::<HashSet<_>>();
        let slot_pool = self.kvmem_slot_pool.as_ref()?;
        let required = pending
            .iter()
            .filter(|id| slot_pool.slot(**id).is_none())
            .count();
        if required > self.num_unreserved_blocks() {
            return None;
        }
        let bindings = self
            .kvmem_slot_pool
            .as_mut()?
            .allocate(&mut self.block_pool, logical_ids)?;
        let request = self.req_to_blocks.get_mut(&request_id).unwrap();
        let slot_pool = self.kvmem_slot_pool.as_ref().unwrap();
        for (logical_id, physical_slot) in
            request.logical_block_ids.iter().zip(&mut request.block_ids)
        {
            *physical_slot = slot_pool.slot(*logical_id).unwrap_or(KVMEM_UNMAPPED_SLOT);
        }
        self.debug_assert_kvmem_invariant();
        Some(bindings)
    }

    fn release_kvmem_logical_ids(&mut self, logical_ids: &[u64]) {
        let Some(slot_pool) = self.kvmem_slot_pool.as_mut() else {
            return;
        };
        for &logical_id in logical_ids.iter().rev() {
            if logical_id != KVMEM_NULL_LOGICAL_ID {
                slot_pool.release(logical_id);
                if let Some(store) = self.kvmem.as_mut() {
                    if store.block(logical_id).is_some() {
                        store.remove(logical_id);
                    }
                }
            }
        }
    }

    fn debug_assert_kvmem_invariant(&self) {
        let Some(slot_pool) = self.kvmem_slot_pool.as_ref() else {
            return;
        };
        for request in self.req_to_blocks.values() {
            if !request.tiered {
                continue;
            }
            debug_assert_eq!(request.block_ids.len(), request.logical_block_ids.len());
            for (&logical_id, &physical_slot) in
                request.logical_block_ids.iter().zip(&request.block_ids)
            {
                if physical_slot == KVMEM_UNMAPPED_SLOT {
                    debug_assert_eq!(slot_pool.slot(logical_id), None);
                } else if logical_id != KVMEM_NULL_LOGICAL_ID {
                    debug_assert_eq!(slot_pool.slot(logical_id), Some(physical_slot));
                }
            }
        }
    }

    pub fn plan_kvmem(
        &self,
        query: &[f32],
        sink: &[u64],
        recent: &[u64],
        pinned: &[u64],
    ) -> anyhow::Result<Option<KvMemPlan>> {
        self.kvmem
            .as_ref()
            .map(|store| store.plan(query, sink, recent, pinned))
            .transpose()
    }

    pub fn observe_kvmem_keys(
        &mut self,
        request_id: usize,
        start_token: usize,
        summaries: &[(usize, Vec<f32>)],
    ) -> bool {
        let Some(request) = self.req_to_blocks.get(&request_id) else {
            return false;
        };
        let Some(store) = self.kvmem.as_mut() else {
            return false;
        };
        let mut position = start_token;
        for (token_count, mean_key) in summaries {
            let index = position / self.block_size;
            let Some(&id) = request.logical_block_ids.get(index) else {
                return false;
            };
            let Some(&slot) = request.block_ids.get(index) else {
                return false;
            };
            if slot == KVMEM_UNMAPPED_SLOT || id == KVMEM_NULL_LOGICAL_ID {
                return false;
            }
            if !store.observe_resident(
                KvMemBlock {
                    id,
                    origin_pos: (index * self.block_size) as u64,
                    token_count: *token_count as u32,
                    mean_key: mean_key.clone(),
                    payload: Vec::new(),
                    tier: KvMemTier::Gpu,
                },
                slot,
                position % self.block_size,
            ) {
                return false;
            }
            position += token_count;
        }
        true
    }

    // Dense kernels require every historical page at its original token position.
    pub fn plan_kvmem_dense_for_request(
        &self,
        query: &[f32],
        request_id: usize,
    ) -> anyhow::Result<Option<KvMemPlan>> {
        let Some(store) = self.kvmem.as_ref() else {
            return Ok(None);
        };
        let Some(logical_blocks) = self.kvmem_logical_block_ids(request_id) else {
            return Ok(None);
        };
        if logical_blocks.is_empty()
            || logical_blocks
                .iter()
                .any(|logical_id| store.block(*logical_id).is_none())
        {
            tracing::debug!(
                request_id,
                blocks = logical_blocks.len(),
                "KVMem pages are not all indexed"
            );
            return Ok(None);
        }
        let config = store.config();
        let sink = logical_blocks
            .iter()
            .copied()
            .take(config.sink_blocks)
            .collect::<Vec<_>>();
        let recent = logical_blocks
            .iter()
            .copied()
            .rev()
            .take(config.recent_blocks)
            .collect::<Vec<_>>();
        let plan = store.plan_for_blocks(query, logical_blocks, &sink, &recent, &[])?;
        let selected = plan.selected.iter().copied().collect::<HashSet<_>>();
        if plan.selected.len() != logical_blocks.len()
            || logical_blocks
                .iter()
                .any(|logical_id| !selected.contains(logical_id))
        {
            tracing::debug!(
                request_id,
                selected = plan.selected.len(),
                blocks = logical_blocks.len(),
                "KVMem plan is sparse for legacy attention"
            );
            return Ok(None);
        }
        Ok(Some(plan))
    }

    pub fn plan_kvmem_sparse_for_request(
        &self,
        query: &[f32],
        request_id: usize,
    ) -> anyhow::Result<Option<KvMemPlan>> {
        let Some(store) = self.kvmem.as_ref() else {
            return Ok(None);
        };
        let Some(logical_blocks) = self.kvmem_logical_block_ids(request_id) else {
            return Ok(None);
        };
        if logical_blocks.is_empty()
            || logical_blocks
                .iter()
                .any(|logical_id| store.block(*logical_id).is_none())
        {
            return Ok(None);
        }
        let config = store.config();
        let sink = logical_blocks
            .iter()
            .copied()
            .take(config.sink_blocks)
            .collect::<Vec<_>>();
        let recent = logical_blocks
            .iter()
            .copied()
            .rev()
            .take(config.recent_blocks)
            .collect::<Vec<_>>();
        store
            .plan_for_blocks(query, logical_blocks, &sink, &recent, &[])
            .map(Some)
    }

    pub fn stage_kvmem_plan(
        &mut self,
        cache_engine: &CacheEngine,
        plan: &KvMemPlan,
        physical_slots: &[(u64, usize)],
    ) -> candle_core::Result<()> {
        {
            let Some(store) = self.kvmem.as_mut() else {
                return Ok(());
            };
            store.stage_plan(cache_engine, plan, physical_slots)?;
        }
        self.sync_kvmem_slot_pool(plan, physical_slots);
        self.debug_assert_kvmem_invariant();
        Ok(())
    }

    pub fn prepare_kvmem_forward(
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
    ) -> candle_core::Result<Option<KvMemForwardPlan>> {
        let forward = {
            let Some(store) = self.kvmem.as_mut() else {
                return Ok(None);
            };
            store.prepare_forward(
                cache_engine,
                query,
                logical_blocks,
                sink,
                recent,
                pinned,
                physical_slots,
                max_blocks,
                block_tokens,
                start_token,
                num_tokens,
            )?
        };
        self.sync_kvmem_slot_pool(&forward.plan, physical_slots);
        self.debug_assert_kvmem_invariant();
        Ok(Some(forward))
    }

    fn sync_kvmem_slot_pool(&mut self, plan: &KvMemPlan, physical_slots: &[(u64, usize)]) {
        if self.kvmem_slot_pool.is_none() {
            return;
        }
        for &logical_id in &plan.stage_out {
            let physical_slot = self
                .kvmem_slot_pool
                .as_mut()
                .and_then(|slot_pool| slot_pool.release(logical_id));
            if let Some(physical_slot) = physical_slot {
                let slot_is_unreferenced = self
                    .kvmem_slot_pool
                    .as_ref()
                    .is_none_or(|slot_pool| slot_pool.slot_ref_count(physical_slot) == 0);
                if slot_is_unreferenced {
                    self.block_pool.free_blocks(&[physical_slot]);
                }
                for request in self.req_to_blocks.values_mut() {
                    for (request_logical_id, physical_slot_ref) in
                        request.logical_block_ids.iter().zip(&mut request.block_ids)
                    {
                        if *request_logical_id == logical_id {
                            *physical_slot_ref = KVMEM_UNMAPPED_SLOT;
                        }
                    }
                }
            }
        }
        for &(logical_id, physical_slot) in physical_slots {
            self.kvmem_slot_pool
                .as_mut()
                .expect("KVMem slot pool disappeared")
                .bind(logical_id, physical_slot);
        }
    }

    pub(crate) fn prefix_block_retention(&self) -> PrefixBlockRetention {
        self.block_pool.prefix_block_retention()
    }

    pub(crate) fn attach_l2_runtime(
        &mut self,
        runtime: Arc<super::l2_prefix_cache::PagedL2Runtime>,
    ) {
        self.block_pool.attach_l2_runtime(runtime);
    }

    pub fn num_unretained_free_blocks(&mut self) -> usize {
        self.block_pool.sync_retention();
        self.block_pool.num_unretained_free_blocks()
    }

    pub fn count_cached_prefix_blocks(
        &self,
        block_hashes: &[BlockHash],
        max_blocks: usize,
    ) -> usize {
        if !self.enable_caching || block_hashes.is_empty() || max_blocks == 0 {
            return 0;
        }
        let limit = max_blocks.min(block_hashes.len());
        block_hashes[..limit]
            .iter()
            .take_while(|&&hash| {
                self.block_pool
                    .get_common_cached_block(hash, &self.kv_cache_group_ids)
                    .is_some()
            })
            .count()
    }

    pub(crate) fn inspect_prefix_for_l2_promotion(
        &mut self,
        prefix_hashes: &[BlockHash],
        num_required_blocks: usize,
    ) -> Option<super::block_pool::L2PromotionInspection> {
        if !self.enable_caching || self.kvmem.is_some() || prefix_hashes.is_empty() {
            return None;
        }
        let inspection = self
            .block_pool
            .inspect_l2_promotion(prefix_hashes, &self.kv_cache_group_ids);
        if num_required_blocks.saturating_sub(inspection.active_shared_blocks)
            > self.num_unreserved_blocks()
        {
            return None;
        }
        Some(inspection)
    }

    pub(crate) fn allocate_l2_promotion_blocks(
        &mut self,
        prefix_hashes: &[BlockHash],
    ) -> Option<super::block_pool::L2PromotedBlockAllocation> {
        if !self.enable_caching || self.kvmem.is_some() {
            return None;
        }
        self.block_pool
            .allocate_l2_promotion(prefix_hashes, &self.kv_cache_group_ids)
    }

    pub(crate) fn commit_l2_promotion_blocks(
        &mut self,
        alloc: super::block_pool::L2PromotedBlockAllocation,
    ) {
        self.block_pool.commit_l2_promotion(alloc);
    }

    pub(crate) fn rollback_l2_promotion_blocks(
        &mut self,
        alloc: super::block_pool::L2PromotedBlockAllocation,
    ) {
        self.block_pool.rollback_l2_promotion(alloc);
    }

    /// Get the null block ID (placeholder for skipped/unused slots).
    pub fn null_block_id(&self) -> usize {
        self.block_pool.null_block_id()
    }

    /// Get the block size (tokens per block).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Get KV cache usage as a fraction [0.0, 1.0].
    pub fn usage(&self) -> f64 {
        self.block_pool.usage()
    }

    /// Get the number of free blocks available.
    pub fn num_free_blocks(&self) -> usize {
        self.block_pool.num_free_blocks()
    }

    /// Physical blocks not committed to a logical prompt tail reservation.
    pub fn num_unreserved_blocks(&self) -> usize {
        self.num_free_blocks()
            .checked_sub(self.total_reserved_blocks)
            .expect("KV reservations exceed physical free blocks")
    }

    pub fn num_reserved_blocks(&self) -> usize {
        self.total_reserved_blocks
    }

    /// Total allocatable GPU blocks (excluding the null block).
    pub fn num_usable_blocks(&self) -> usize {
        self.block_pool.num_gpu_blocks().saturating_sub(1)
    }

    pub fn num_gpu_blocks(&self) -> usize {
        self.block_pool.num_gpu_blocks()
    }

    /// Number of distinct physical blocks referenced by active requests.
    pub fn num_active_blocks(&self) -> usize {
        self.num_usable_blocks()
            .saturating_sub(self.num_free_blocks())
    }

    /// Number of distinct physical blocks retaining prefix-cache keys.
    pub fn num_prefix_cached_blocks(&self) -> usize {
        self.block_pool.num_prefix_cached_physical_blocks()
    }

    pub fn num_retained_prefix_blocks(&self) -> usize {
        self.block_pool.num_retained_physical_blocks()
    }

    /// Whether prefix caching is enabled.
    pub fn caching_enabled(&self) -> bool {
        self.enable_caching
    }

    fn debug_assert_reservation_invariant(&self) {
        debug_assert_eq!(
            self.total_reserved_blocks,
            self.req_to_blocks
                .values()
                .map(|request| request.reserved_blocks)
                .sum::<usize>()
        );
        debug_assert!(
            self.num_active_blocks() + self.total_reserved_blocks <= self.num_usable_blocks()
        );
    }

    /// Find the longest prefix cache hit for a request.
    ///
    /// Walks the request's block hashes and checks for cached blocks.
    /// Returns cached block IDs and the number of computed tokens.
    ///
    /// **Important**: When all tokens hit the cache, we must recompute the
    /// last block to produce logits. So `max_length` should be
    /// `num_tokens - 1` (the caller is responsible for this).
    pub fn get_computed_blocks(
        &self,
        block_hashes: &[BlockHash],
        num_tokens: usize,
    ) -> ComputedBlocks {
        if !self.enable_caching || block_hashes.is_empty() {
            return ComputedBlocks {
                block_ids: Vec::new(),
                num_computed_tokens: 0,
            };
        }

        // Max cache hit: at most num_tokens - 1 (need to recompute last token for logits)
        let max_cache_hit_length = num_tokens.saturating_sub(1);
        let max_num_blocks = max_cache_hit_length / self.block_size;

        let mut cached_block_ids = Vec::new();

        for (i, &block_hash) in block_hashes.iter().enumerate() {
            if i >= max_num_blocks {
                break;
            }

            if let Some(block_id) = self
                .block_pool
                .get_common_cached_block(block_hash, &self.kv_cache_group_ids)
            {
                cached_block_ids.push(block_id);
            } else {
                break;
            }
        }

        let num_computed_tokens = cached_block_ids.len() * self.block_size;

        ComputedBlocks {
            block_ids: cached_block_ids,
            num_computed_tokens,
        }
    }

    /// Pin a validated cached prefix and reserve the remaining full-prompt capacity.
    pub fn reserve_prompt(
        &mut self,
        request_id: usize,
        num_tokens: usize,
        computed_blocks: &[usize],
    ) -> Option<()> {
        if self.req_to_blocks.contains_key(&request_id) {
            return None;
        }

        let num_required_blocks = num_tokens.div_ceil(self.block_size);
        let num_reserved_blocks = num_required_blocks.checked_sub(computed_blocks.len())?;
        let num_evictable = if self.enable_caching {
            computed_blocks
                .iter()
                .filter(|&&id| self.block_pool.block_ref_cnt(id) == 0)
                .count()
        } else {
            0
        };
        if num_reserved_blocks + num_evictable > self.num_unreserved_blocks() {
            return None;
        }

        if !computed_blocks.is_empty() && self.enable_caching {
            self.block_pool.touch(computed_blocks);
        }

        let logical_block_ids = self.allocate_kvmem_logical_ids(computed_blocks);
        self.req_to_blocks.insert(
            request_id,
            RequestBlocks {
                block_ids: computed_blocks.to_vec(),
                num_cached_blocks: computed_blocks.len(),
                reserved_blocks: num_reserved_blocks,
                logical_block_ids,
                tiered: false,
            },
        );
        self.total_reserved_blocks = self
            .total_reserved_blocks
            .checked_add(num_reserved_blocks)
            .expect("KV reservation count overflow");
        self.debug_assert_kvmem_invariant();
        self.debug_assert_reservation_invariant();
        Some(())
    }

    /// Allocate blocks for a request.
    ///
    /// This handles both new requests (with optional prefix cache hits) and
    /// running requests that need additional blocks.
    ///
    /// - `request_id`: The sequence ID.
    /// - `num_tokens`: Total number of tokens that need a slot (including
    ///   cached and new tokens).
    /// - `computed_blocks`: Block IDs from prefix cache (from `get_computed_blocks`).
    ///   Empty if no cache hit or if the request is already running.
    ///
    /// Returns `Some(new_block_ids)` on success, `None` if not enough free blocks.
    pub fn allocate_slots(
        &mut self,
        request_id: usize,
        num_tokens: usize,
        computed_blocks: &[usize],
    ) -> Option<Vec<usize>> {
        let num_required_blocks = num_tokens.div_ceil(self.block_size);

        if let Some(req) = self.req_to_blocks.get(&request_id) {
            let num_existing = req.block_ids.len();
            let num_new_blocks = num_required_blocks.saturating_sub(num_existing);

            if num_new_blocks == 0 {
                return Some(Vec::new());
            }

            let num_reserved = num_new_blocks.min(req.reserved_blocks);
            let num_unreserved = num_new_blocks - num_reserved;
            if num_unreserved > self.num_unreserved_blocks() {
                return None;
            }

            let new_block_ids = self.block_pool.get_new_blocks(num_new_blocks)?;
            let new_logical_ids = self.allocate_kvmem_logical_ids(&new_block_ids);
            let req = self.req_to_blocks.get_mut(&request_id).unwrap();
            req.block_ids.extend_from_slice(&new_block_ids);
            req.logical_block_ids.extend_from_slice(&new_logical_ids);
            req.reserved_blocks -= num_reserved;
            self.total_reserved_blocks -= num_reserved;
            self.debug_assert_kvmem_invariant();
            self.debug_assert_reservation_invariant();
            return Some(new_block_ids);
        }

        // New request, incorporate computed blocks + allocate new ones
        let num_computed = computed_blocks.len();
        let num_new_blocks = num_required_blocks.saturating_sub(num_computed);

        // Count evictable blocks among computed blocks (blocks with ref_cnt == 0
        // that are in the free list, touching them will remove them from the
        // free list, so we need to account for this in the capacity check).
        let num_evictable = if self.enable_caching {
            computed_blocks
                .iter()
                .filter(|&&id| self.block_pool.block_ref_cnt(id) == 0)
                .count()
        } else {
            0
        };

        let total_needed = num_new_blocks + num_evictable;
        if total_needed > self.num_unreserved_blocks() {
            return None;
        }

        // Touch the computed blocks (increment ref_cnt, remove from free list)
        if !computed_blocks.is_empty() && self.enable_caching {
            self.block_pool.touch(computed_blocks);
        }

        // Allocate new blocks
        let new_block_ids = if num_new_blocks > 0 {
            self.block_pool
                .get_new_blocks(num_new_blocks)
                .expect("Should have enough blocks after capacity check")
        } else {
            Vec::new()
        };

        // Build the full block list: computed + new
        let mut all_block_ids = Vec::with_capacity(num_required_blocks);
        all_block_ids.extend_from_slice(computed_blocks);
        all_block_ids.extend_from_slice(&new_block_ids);
        let logical_block_ids = self.allocate_kvmem_logical_ids(&all_block_ids);

        self.req_to_blocks.insert(
            request_id,
            RequestBlocks {
                block_ids: all_block_ids,
                num_cached_blocks: num_computed,
                reserved_blocks: 0,
                logical_block_ids,
                tiered: false,
            },
        );

        self.debug_assert_kvmem_invariant();
        self.debug_assert_reservation_invariant();
        Some(new_block_ids)
    }

    /// Free all blocks for a request.
    ///
    /// Blocks are freed in reverse order so that tail blocks (most specific)
    /// are evicted first when the free list is used for LRU eviction.
    pub fn free(&mut self, request_id: usize) {
        if let Some(req) = self.req_to_blocks.remove(&request_id) {
            self.total_reserved_blocks -= req.reserved_blocks;
            if req.tiered {
                let physical_blocks: Vec<usize> = req
                    .block_ids
                    .into_iter()
                    .rev()
                    .filter(|&block_id| block_id != KVMEM_UNMAPPED_SLOT)
                    .collect();
                self.release_kvmem_logical_ids(&req.logical_block_ids);
                self.block_pool.free_blocks(&physical_blocks);
                self.debug_assert_kvmem_invariant();
                self.debug_assert_reservation_invariant();
                return;
            }
            self.release_kvmem_logical_ids(&req.logical_block_ids);
            // Free in reverse order for LRU eviction priority
            let reversed: Vec<usize> = req.block_ids.into_iter().rev().collect();
            self.block_pool.free_blocks(&reversed);
            self.debug_assert_kvmem_invariant();
            self.debug_assert_reservation_invariant();
        }
    }

    /// Trim a running request's allocation to `num_tokens`.
    ///
    /// This is useful when a speculative path over-allocates temporary lookahead
    /// slots and then needs to release unneeded tail blocks.
    pub fn trim_request_to_num_tokens(&mut self, request_id: usize, num_tokens: usize) {
        let num_required_blocks = num_tokens.div_ceil(self.block_size);

        if self
            .req_to_blocks
            .get(&request_id)
            .is_some_and(|request| request.tiered)
        {
            let (removed_logical_ids, mut removed_blocks) = {
                let request = self.req_to_blocks.get_mut(&request_id).unwrap();
                if num_required_blocks >= request.logical_block_ids.len() {
                    return;
                }
                let removed_logical_ids = request
                    .logical_block_ids
                    .drain(num_required_blocks..)
                    .collect::<Vec<_>>();
                let removed_blocks = request
                    .block_ids
                    .drain(num_required_blocks..)
                    .filter(|&block_id| block_id != KVMEM_UNMAPPED_SLOT)
                    .collect::<Vec<_>>();
                (removed_logical_ids, removed_blocks)
            };
            self.release_kvmem_logical_ids(&removed_logical_ids);
            removed_blocks.reverse();
            self.block_pool.free_blocks(&removed_blocks);
            self.debug_assert_kvmem_invariant();
            return;
        }

        let (mut removed_blocks, removed_logical_ids, restored_reservation) = {
            let Some(req) = self.req_to_blocks.get_mut(&request_id) else {
                return;
            };

            if num_required_blocks >= req.block_ids.len() {
                req.num_cached_blocks = req.num_cached_blocks.min(req.block_ids.len());
                return;
            }

            let removed = req
                .block_ids
                .drain(num_required_blocks..)
                .collect::<Vec<_>>();
            let removed_logical_ids = if num_required_blocks < req.logical_block_ids.len() {
                req.logical_block_ids
                    .drain(num_required_blocks..)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            req.num_cached_blocks = req.num_cached_blocks.min(req.block_ids.len());
            let restored_reservation = if req.reserved_blocks != 0 {
                removed.len()
            } else {
                0
            };
            req.reserved_blocks = req
                .reserved_blocks
                .checked_add(restored_reservation)
                .expect("KV reservation count overflow");
            (removed, removed_logical_ids, restored_reservation)
        };

        // Free in reverse order for LRU eviction priority.
        removed_blocks.reverse();
        self.release_kvmem_logical_ids(&removed_logical_ids);
        self.block_pool.free_blocks(&removed_blocks);
        self.total_reserved_blocks = self
            .total_reserved_blocks
            .checked_add(restored_reservation)
            .expect("KV reservation count overflow");
        self.debug_assert_kvmem_invariant();
        self.debug_assert_reservation_invariant();
    }

    /// Cache newly-full blocks after tokens are computed.
    ///
    /// Called after each step (prefill or decode) to register full blocks
    /// in the prefix cache hash map so future requests can reuse them.
    ///
    /// - `request_id`: The sequence ID.
    /// - `block_hashes`: The block hashes for the request's token sequence.
    /// - `num_computed_tokens`: Total number of tokens computed so far
    ///   (including cached tokens from prefix hits).
    pub fn cache_blocks(
        &mut self,
        request_id: usize,
        block_hashes: &[BlockHash],
        num_computed_tokens: usize,
    ) {
        if !self.enable_caching {
            return;
        }

        let req = match self.req_to_blocks.get_mut(&request_id) {
            Some(r) => r,
            None => return,
        };
        if req.tiered {
            return;
        }

        // Clamp to allocated blocks: callers may pass token counts that run ahead of
        // allocation (e.g. block generation appends many tokens per step).
        let num_full_blocks = (num_computed_tokens / self.block_size)
            .min(req.block_ids.len())
            .min(block_hashes.len());
        if req.num_cached_blocks >= num_full_blocks {
            return;
        }

        // Cache each full block for each group ID
        for &group_id in &self.kv_cache_group_ids {
            self.block_pool.cache_full_blocks(
                &req.block_ids,
                block_hashes,
                req.num_cached_blocks,
                num_full_blocks,
                group_id,
            );
        }
        if let Some(runtime) = self.block_pool.l2_runtime() {
            runtime.record_pure_prefix(&block_hashes[..num_full_blocks]);
        }

        req.num_cached_blocks = num_full_blocks;
    }

    /// Get the block IDs allocated for a request.
    pub fn get_block_ids(&self, request_id: usize) -> Option<&[usize]> {
        let request = self.req_to_blocks.get(&request_id)?;
        request
            .block_ids
            .iter()
            .all(|block_id| *block_id != KVMEM_UNMAPPED_SLOT)
            .then_some(request.block_ids.as_slice())
    }

    /// Get the number of blocks allocated for a request.
    pub fn num_blocks_for_request(&self, request_id: usize) -> usize {
        self.req_to_blocks
            .get(&request_id)
            .map(|r| {
                if r.tiered {
                    r.logical_block_ids.len()
                } else {
                    r.block_ids.len()
                }
            })
            .unwrap_or(0)
    }

    /// Check if a request has allocated blocks.
    pub fn has_request(&self, request_id: usize) -> bool {
        self.req_to_blocks.contains_key(&request_id)
    }

    pub(crate) fn has_single_session_request(&self, request_id: usize) -> bool {
        self.req_to_blocks.len() == 1 && self.has_request(request_id) && !self.kvmem_enabled()
    }

    /// Get the number of cached blocks for a request.
    pub fn num_cached_blocks(&self, request_id: usize) -> usize {
        self.req_to_blocks
            .get(&request_id)
            .map(|r| r.num_cached_blocks)
            .unwrap_or(0)
    }

    /// Reset the prefix cache. Only succeeds if all blocks are free.
    pub fn reset_prefix_cache(&mut self) -> bool {
        if !self.req_to_blocks.is_empty() {
            return false;
        }
        let reset = self.block_pool.reset_prefix_cache();
        if reset {
            self.total_reserved_blocks = 0;
            if let Some(slot_pool) = self.kvmem_slot_pool.as_mut() {
                slot_pool.clear();
            }
            self.debug_assert_reservation_invariant();
            self.debug_assert_kvmem_invariant();
        }
        reset
    }

    /// Get the slot mapping for a request's tokens.
    ///
    /// Maps each token position to its physical slot in the KV cache:
    /// `slot = block_id * block_size + offset_within_block`
    ///
    /// - `start_token`: First token position to map (e.g., skip cached tokens).
    /// - `num_tokens`: Number of tokens to map.
    ///
    /// Returns a vector of slot indices, or `None` if the request doesn't exist.
    pub fn get_slot_mapping(
        &self,
        request_id: usize,
        start_token: usize,
        num_tokens: usize,
    ) -> Option<Vec<i64>> {
        let req = self.req_to_blocks.get(&request_id)?;
        if req
            .block_ids
            .iter()
            .any(|block_id| *block_id == KVMEM_UNMAPPED_SLOT)
        {
            return None;
        }
        let mut slots = Vec::with_capacity(num_tokens);

        for token_pos in start_token..start_token + num_tokens {
            let block_idx = token_pos / self.block_size;
            let offset = token_pos % self.block_size;

            if block_idx < req.block_ids.len() {
                let block_id = req.block_ids[block_idx];
                slots.push((block_id * self.block_size + offset) as i64);
            } else {
                // Should not happen if blocks are correctly allocated
                slots.push(super::_PAD_SLOT_ID);
            }
        }

        Some(slots)
    }

    /// Build the block table for a request (for the paged attention kernel).
    ///
    /// Returns the block IDs in sequence order, padded to `max_blocks` with 0.
    pub fn get_block_table(&self, request_id: usize, max_blocks: usize) -> Option<Vec<i32>> {
        let req = self.req_to_blocks.get(&request_id)?;
        if req
            .block_ids
            .iter()
            .any(|block_id| *block_id == KVMEM_UNMAPPED_SLOT)
        {
            return None;
        }
        let mut table = Vec::with_capacity(max_blocks);

        #[allow(clippy::cast_possible_truncation)]
        for &block_id in &req.block_ids {
            table.push(block_id as i32);
        }

        // Pad with zeros
        table.resize(max_blocks, 0);
        Some(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::block_hash::compute_block_hashes;

    #[test]
    fn test_basic_allocation() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        // Allocate for a request with 10 tokens (needs 3 blocks: ceil(10/4))
        let new_blocks = mgr.allocate_slots(1, 10, &[]).unwrap();
        assert_eq!(new_blocks.len(), 3);
        assert_eq!(mgr.num_blocks_for_request(1), 3);
    }

    #[test]
    fn test_running_request_extends() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        // Initial allocation: 8 tokens = 2 blocks
        mgr.allocate_slots(1, 8, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 2);

        // Request grows to 12 tokens = 3 blocks, needs 1 more
        let new_blocks = mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(new_blocks.len(), 1);
        assert_eq!(mgr.num_blocks_for_request(1), 3);
    }

    #[test]
    fn prompt_reservation_materializes_without_overcommitting() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 0);
        assert_eq!(mgr.num_reserved_blocks(), 5);
        assert_eq!(mgr.num_free_blocks(), 7);
        assert_eq!(mgr.num_unreserved_blocks(), 2);

        assert!(mgr.allocate_slots(2, 12, &[]).is_none());
        assert!(mgr.allocate_slots(2, 8, &[]).is_some());
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 7);
        assert_eq!(mgr.num_unreserved_blocks(), 0);

        assert_eq!(mgr.allocate_slots(1, 8, &[]).unwrap().len(), 2);
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_reserved_blocks(), 3);
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 7);

        assert_eq!(mgr.allocate_slots(1, 20, &[]).unwrap().len(), 3);
        assert_eq!(mgr.num_reserved_blocks(), 0);
        assert_eq!(mgr.num_free_blocks(), 0);
    }

    #[test]
    fn prompt_reservation_pins_cached_prefix_and_free_releases_tail() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);
        let tokens = vec![1; 20];
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);
        let computed = mgr.get_computed_blocks(&hashes, tokens.len());
        assert_eq!(computed.num_computed_tokens, 8);

        mgr.reserve_prompt(2, tokens.len(), &computed.block_ids)
            .unwrap();
        assert_eq!(mgr.num_blocks_for_request(2), 2);
        assert_eq!(mgr.num_active_blocks(), 2);
        assert_eq!(mgr.num_reserved_blocks(), 3);

        mgr.allocate_slots(2, 12, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(2), 3);
        assert_eq!(mgr.num_reserved_blocks(), 2);

        mgr.free(2);
        assert_eq!(mgr.num_active_blocks(), 0);
        assert_eq!(mgr.num_reserved_blocks(), 0);
        assert_eq!(mgr.num_free_blocks(), 7);
    }

    #[test]
    fn prefix_cache_reset_refuses_active_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        assert!(!mgr.reset_prefix_cache());
        assert_eq!(mgr.num_reserved_blocks(), 5);

        mgr.free(1);
        assert!(mgr.reset_prefix_cache());
        assert_eq!(mgr.num_reserved_blocks(), 0);
    }

    #[test]
    #[should_panic(expected = "cannot mutate the block pool while prompt reservations are active")]
    fn mutable_block_pool_refuses_active_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);
        mgr.reserve_prompt(1, 20, &[]).unwrap();
        let _ = mgr.block_pool_mut();
    }

    #[test]
    fn trim_restores_live_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        mgr.allocate_slots(1, 12, &[]).unwrap();
        mgr.trim_request_to_num_tokens(1, 4);

        assert_eq!(mgr.num_blocks_for_request(1), 1);
        assert_eq!(mgr.num_reserved_blocks(), 4);
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 5);

        assert_eq!(mgr.allocate_slots(1, 20, &[]).unwrap().len(), 4);
        assert_eq!(mgr.num_reserved_blocks(), 0);
    }

    #[test]
    fn test_allocation_fails_when_full() {
        let mut mgr = KVCacheManager::new(4, 4, false, vec![0]);
        // 4 blocks total, 1 null = 3 free

        mgr.allocate_slots(1, 12, &[]).unwrap(); // takes all 3
        assert!(mgr.allocate_slots(2, 4, &[]).is_none());
    }

    #[test]
    fn test_free_returns_blocks() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(mgr.num_free_blocks(), 4); // 8-1null-3alloc = 4

        mgr.free(1);
        assert_eq!(mgr.num_free_blocks(), 7); // 8-1null = 7
        assert!(!mgr.has_request(1));
    }

    #[test]
    fn test_prefix_cache_hit() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Request 1: tokens [1,2,3,4,5,6,7,8] = 2 blocks
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);

        // Free request 1 (blocks stay in cache)
        mgr.free(1);

        // Request 2: same prefix -> should get cache hit
        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);

        // Allocate with cached blocks
        let new_blocks = mgr.allocate_slots(2, 12, &computed.block_ids).unwrap();
        assert_eq!(new_blocks.len(), 1); // only 1 new block needed
        assert_eq!(mgr.num_blocks_for_request(2), 3); // 2 cached + 1 new
    }

    #[test]
    fn test_prefix_cache_partial_hit() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Cache 2 blocks
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // Request with 3 blocks: first 2 should hit cache, 3rd is new
        let tokens_ext: Vec<u32> = (1..=12).collect();
        let hashes_ext = compute_block_hashes(&tokens_ext, 4, &[], &[]);
        let computed = mgr.get_computed_blocks(&hashes_ext, 12);
        assert_eq!(computed.num_computed_tokens, 8);
    }

    #[test]
    fn test_prefix_cache_hit_with_group_aliases() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0, 1]);
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        assert_eq!(mgr.num_active_blocks(), 2);
        mgr.cache_blocks(1, &hashes, 8);
        assert_eq!(mgr.block_pool().num_cached_blocks(), 4);
        assert_eq!(mgr.num_prefix_cached_blocks(), 2);
        mgr.free(1);
        assert_eq!(mgr.num_active_blocks(), 0);
        assert_eq!(mgr.num_prefix_cached_blocks(), 2);

        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);
    }

    #[test]
    fn test_prefix_cache_hit_with_duplicate_group_aliases() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0, 1]);
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        for request_id in [1, 2] {
            mgr.allocate_slots(request_id, 8, &[]).unwrap();
            mgr.cache_blocks(request_id, &hashes, 8);
        }
        mgr.free(1);
        mgr.free(2);

        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);
    }

    #[test]
    fn test_cache_blocks_incremental() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=16).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 16, &[]).unwrap();

        // Cache first 2 blocks
        mgr.cache_blocks(1, &hashes, 8);
        assert_eq!(mgr.num_cached_blocks(1), 2);

        // Cache all 4 blocks
        mgr.cache_blocks(1, &hashes, 16);
        assert_eq!(mgr.num_cached_blocks(1), 4);
    }

    #[test]
    fn test_slot_mapping() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        let block_ids = mgr.get_block_ids(1).unwrap().to_vec();

        // Map tokens 0..8
        let slots = mgr.get_slot_mapping(1, 0, 8).unwrap();
        assert_eq!(slots.len(), 8);

        // First 4 tokens should be in block_ids[0]
        for (i, slot) in slots.iter().enumerate().take(4) {
            assert_eq!(*slot, (block_ids[0] * 4 + i) as i64);
        }
        // Next 4 in block_ids[1]
        for (i, slot) in slots[4..].iter().enumerate().take(4) {
            assert_eq!(*slot, (block_ids[1] * 4 + i) as i64);
        }
    }

    #[test]
    fn test_slot_mapping_skip_cached() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // New request reuses cache
        let computed = mgr.get_computed_blocks(&hashes, 12);
        mgr.allocate_slots(2, 12, &computed.block_ids).unwrap();

        // Slot mapping for only new tokens (starting from token 8)
        let slots = mgr.get_slot_mapping(2, 8, 4).unwrap();
        assert_eq!(slots.len(), 4);
    }

    #[test]
    fn test_block_table() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);
        mgr.allocate_slots(1, 8, &[]).unwrap();

        let table = mgr.get_block_table(1, 5).unwrap();
        assert_eq!(table.len(), 5);
        // Last entries should be 0 (padding)
        assert_eq!(table[2], 0);
        assert_eq!(table[3], 0);
        assert_eq!(table[4], 0);
    }

    #[test]
    fn test_trim_request_allocation() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);
        mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 3);
        assert_eq!(mgr.num_free_blocks(), 4); // 8 - 1 null - 3 alloc

        mgr.trim_request_to_num_tokens(1, 8); // 2 blocks
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_free_blocks(), 5);
    }

    #[test]
    fn test_trim_clamps_cached_blocks() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);
        let tokens: Vec<u32> = (1..=16).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 16, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 16);
        assert_eq!(mgr.num_cached_blocks(1), 4);

        mgr.trim_request_to_num_tokens(1, 8);
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_cached_blocks(1), 2);
    }

    #[test]
    fn test_get_computed_blocks_caps_at_prompt_minus_one() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Cache exactly 2 blocks (8 tokens)
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // If num_tokens == 8, max_cache_hit = 7, which is less than 8 (2 blocks)
        // So we can only use 1 block (4 tokens)
        let computed = mgr.get_computed_blocks(&hashes, 8);
        assert_eq!(computed.num_computed_tokens, 4);
        assert_eq!(computed.block_ids.len(), 1);
    }

    #[test]
    fn test_reset_prefix_cache() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=4).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 4, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 4);

        // Can't reset while blocks are in use
        assert!(!mgr.reset_prefix_cache());

        mgr.free(1);
        assert!(mgr.reset_prefix_cache());

        // Cache should be empty now
        let computed = mgr.get_computed_blocks(&hashes, 8);
        assert_eq!(computed.num_computed_tokens, 0);
    }

    #[test]
    fn kvmem_tracks_logical_blocks_and_releases_physical_slots() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);
        mgr.enable_kvmem(KvMemConfig::new(4, 16, 4).unwrap());

        mgr.allocate_slots(1, 8, &[]).unwrap();
        let logical = mgr.kvmem_logical_block_ids(1).unwrap().to_vec();
        let physical = mgr.get_block_ids(1).unwrap().to_vec();
        assert_eq!(logical.len(), physical.len());
        assert_eq!(mgr.num_kvmem_logical_blocks(1), 2);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 2);
        for (&logical_id, &physical_slot) in logical.iter().zip(&physical) {
            assert_eq!(
                mgr.kvmem_slot_pool().unwrap().slot(logical_id),
                Some(physical_slot)
            );
        }

        mgr.trim_request_to_num_tokens(1, 4);
        assert_eq!(mgr.num_kvmem_logical_blocks(1), 1);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 1);
        mgr.free(1);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 0);
        assert_eq!(
            mgr.kvmem_slot_pool().unwrap().num_free_slots(),
            mgr.num_usable_blocks()
        );
    }

    #[test]
    fn kvmem_prefix_aliases_share_a_physical_slot_reference() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);
        mgr.enable_kvmem(KvMemConfig::new(4, 16, 4).unwrap());
        let tokens = vec![1; 4];
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 4, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 4);
        let first_physical = mgr.get_block_ids(1).unwrap()[0];
        mgr.free(1);

        let computed = mgr.get_computed_blocks(&hashes, 8);
        mgr.allocate_slots(2, 8, &computed.block_ids).unwrap();
        let second_logical = mgr.kvmem_logical_block_ids(2).unwrap()[0];
        assert_eq!(mgr.get_block_ids(2).unwrap()[0], first_physical);
        assert_eq!(
            mgr.kvmem_slot_pool().unwrap().slot(second_logical),
            Some(first_physical)
        );
        mgr.free(2);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 0);
    }

    #[test]
    fn kvmem_tiered_slots_materialize_and_reuse_physical_blocks() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);
        mgr.enable_kvmem(KvMemConfig::new(4, 16, 4).unwrap());
        let free_before = mgr.num_free_blocks();

        let logical = mgr.allocate_kvmem_logical_slots(1, 8).unwrap();
        assert_eq!(logical.len(), 2);
        assert!(mgr.kvmem_physical_slots(1).unwrap().is_empty());
        let bindings = mgr.materialize_kvmem_slots(1, &logical).unwrap();
        assert_eq!(bindings.len(), 2);
        assert_eq!(mgr.num_free_blocks(), free_before - 2);
        assert_eq!(mgr.kvmem_physical_slots(1).unwrap().len(), 2);

        mgr.free(1);
        assert_eq!(mgr.num_free_blocks(), free_before);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 0);
    }

    #[test]
    fn kvmem_logical_capacity_is_separate_from_resident_slot_capacity() {
        let mut mgr = KVCacheManager::new(4, 4, false, vec![0]);
        mgr.enable_kvmem(KvMemConfig::new(4, 16, 4).unwrap());

        let logical = mgr.allocate_kvmem_logical_slots(7, 20).unwrap();
        assert_eq!(logical.len(), 5);
        assert_eq!(mgr.num_blocks_for_request(7), 5);
        assert!(mgr.get_block_ids(7).is_none());

        let resident = mgr.materialize_kvmem_slots(7, &logical[..2]).unwrap();
        assert_eq!(resident.len(), 2);
        assert_eq!(mgr.kvmem_physical_slots(7).unwrap().len(), 2);
        assert!(mgr.materialize_kvmem_slots(7, &logical[2..]).is_none());

        mgr.free(7);
        assert_eq!(mgr.kvmem_slot_pool().unwrap().num_used_slots(), 0);
        assert_eq!(mgr.num_free_blocks(), 3);
    }
}
