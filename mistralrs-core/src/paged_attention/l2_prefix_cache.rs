use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
};

use candle_core::{DType, Device, Result, Tensor};
use indexmap::IndexMap;
use tracing::{info, warn};

use super::{
    block_hash::BlockHash,
    cache_engine::{CacheEngine, CompactKvBlockPayload},
};
use crate::{
    kv_cache::{RecurrentStateLayout, RecurrentStateSnapshot},
    pipeline::GeneralMetadata,
    prefix_cacher::{PagedAuxiliaryPrefixState, PagedPrefixCheckpoint},
};

pub const PAGED_L2_CACHE_MIB_ENV: &str = "MISTRALRS_PAGED_L2_CACHE_MIB";
const DEFAULT_V100_L2_CACHE_MIB: usize = 16 * 1024;
const BYTES_PER_MIB: usize = 1024 * 1024;
const MAX_TRACKED_PURE_PREFIXES: usize = 1024;

const L2_HITS_TOTAL_METRIC: &str = "mistralrs_paged_l2_prefix_hits_total";
const L2_PROMOTED_BLOCKS_TOTAL_METRIC: &str = "mistralrs_paged_l2_prefix_promoted_blocks_total";
const L2_DEMOTIONS_TOTAL_METRIC: &str = "mistralrs_paged_l2_prefix_demotions_total";
const L2_EVICTIONS_TOTAL_METRIC: &str = "mistralrs_paged_l2_prefix_evictions_total";
const L2_BYTES_USED_METRIC: &str = "mistralrs_paged_l2_prefix_bytes_used";
const L2_ENTRIES_USED_METRIC: &str = "mistralrs_paged_l2_prefix_entries_used";

fn parse_paged_l2_cache_bytes(raw: Option<&str>, v100_enabled: bool) -> usize {
    match raw {
        None => {
            if v100_enabled {
                let mib = crate::utils::cuda_oom_ctx::effective_host_cache_mib(
                    DEFAULT_V100_L2_CACHE_MIB,
                    PAGED_L2_CACHE_MIB_ENV,
                    4,
                );
                mib.saturating_mul(BYTES_PER_MIB)
            } else {
                0
            }
        }
        Some(value) => match value.trim().parse::<usize>() {
            Ok(0) => 0,
            Ok(mib) => match mib.checked_mul(BYTES_PER_MIB) {
                Some(bytes) => bytes,
                None => {
                    warn!("Invalid {PAGED_L2_CACHE_MIB_ENV}={value:?}; disabling paged L2 cache");
                    0
                }
            },
            Err(_) => {
                warn!("Invalid {PAGED_L2_CACHE_MIB_ENV}={value:?}; disabling paged L2 cache");
                0
            }
        },
    }
}

pub fn configured_paged_l2_cache_bytes() -> usize {
    static BUDGET_BYTES: OnceLock<usize> = OnceLock::new();
    *BUDGET_BYTES.get_or_init(|| match std::env::var(PAGED_L2_CACHE_MIB_ENV) {
        Ok(value) => parse_paged_l2_cache_bytes(Some(&value), crate::v100::enabled()),
        Err(std::env::VarError::NotPresent) => {
            parse_paged_l2_cache_bytes(None, crate::v100::enabled())
        }
        Err(err) => {
            warn!("Failed reading {PAGED_L2_CACHE_MIB_ENV}: {err}; disabling paged L2 cache");
            0
        }
    })
}

#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactAuxLayerSpec {
    pub block_keys_bytes: usize,
    pub raw_bytes: usize,
    pub dtype: DType,
    pub block_keys_offset: usize,
    pub raw_offset: usize,
}

#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactAuxLayout {
    pub layers: Vec<CompactAuxLayerSpec>,
    pub total_block_bytes: usize,
}

#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
#[derive(Clone, Debug)]
pub struct CompactAuxBlockPayload {
    pub layout: Arc<CompactAuxLayout>,
    pub data: Arc<[u8]>,
}

impl CompactAuxBlockPayload {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}

#[derive(Debug)]
pub struct SwappedAuxTailLayer {
    pub raw: Tensor,
    pub rope: Tensor,
}

#[derive(Debug)]
pub struct SwappedAuxTailState {
    pub layers: Vec<Option<SwappedAuxTailLayer>>,
    pub bytes: usize,
}

pub trait PagedKvAuxiliaryBlockStore: Send + Sync {
    fn configure_pool(&self, num_gpu_blocks: usize, block_size: usize);

    fn export_blocks(&self, block_ids: &[usize]) -> Result<Vec<CompactAuxBlockPayload>>;

    fn import_blocks(
        &self,
        block_ids: &[usize],
        payloads: &[&CompactAuxBlockPayload],
    ) -> Result<()>;

    fn export_slot_tail(
        &self,
        _sequence_id: usize,
        _slot_idx: usize,
        _computed_tokens: usize,
    ) -> Result<Option<SwappedAuxTailState>> {
        Ok(None)
    }

    fn import_slot_tail(
        &self,
        _sequence_id: usize,
        _slot_idx: usize,
        _computed_tokens: usize,
        _state: Option<&SwappedAuxTailState>,
    ) -> Result<()> {
        Ok(())
    }

    fn release_slot_tail(&self, _sequence_id: usize, _slot_idx: usize) {}
}

#[derive(Clone)]
struct CpuRecurrentSnapshot {
    conv_state: Tensor,
    recurrent_state: Tensor,
    state_layout: RecurrentStateLayout,
    conv_device: Device,
    recurrent_device: Device,
}

#[derive(Clone)]
pub struct CpuPagedPrefixCheckpoint {
    snapshots: Vec<CpuRecurrentSnapshot>,
    auxiliary: Option<Arc<dyn PagedAuxiliaryPrefixState>>,
    bytes: usize,
}

impl CpuPagedPrefixCheckpoint {
    pub fn from_gpu(checkpoint: &PagedPrefixCheckpoint) -> Result<Self> {
        let mut snapshots = Vec::with_capacity(checkpoint.recurrent_snapshots.len());
        let mut bytes = 0usize;
        for snap in &checkpoint.recurrent_snapshots {
            let conv_device = snap.conv_state.device().clone();
            let recurrent_device = snap.recurrent_state.device().clone();
            let conv_state = snap
                .conv_state
                .detach()
                .force_contiguous()?
                .to_device(&Device::Cpu)?;
            let recurrent_state = snap
                .recurrent_state
                .detach()
                .force_contiguous()?
                .to_device(&Device::Cpu)?;
            let snap_bytes = conv_state
                .elem_count()
                .saturating_mul(conv_state.dtype().size_in_bytes())
                .saturating_add(
                    recurrent_state
                        .elem_count()
                        .saturating_mul(recurrent_state.dtype().size_in_bytes()),
                );
            bytes = bytes.saturating_add(snap_bytes);
            snapshots.push(CpuRecurrentSnapshot {
                conv_state,
                recurrent_state,
                state_layout: snap.state_layout,
                conv_device,
                recurrent_device,
            });
        }
        let auxiliary = match &checkpoint.auxiliary {
            Some(aux) => {
                let cpu_aux = aux.to_cpu()?.unwrap_or_else(|| Arc::clone(aux));
                bytes = bytes.saturating_add(cpu_aux.bytes());
                Some(cpu_aux)
            }
            None => None,
        };
        Ok(Self {
            snapshots,
            auxiliary,
            bytes,
        })
    }

    pub fn to_gpu(&self, fallback_device: &Device) -> Result<PagedPrefixCheckpoint> {
        let mut recurrent_snapshots = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            recurrent_snapshots.push(RecurrentStateSnapshot {
                conv_state: snap.conv_state.to_device(&snap.conv_device)?,
                recurrent_state: snap.recurrent_state.to_device(&snap.recurrent_device)?,
                state_layout: snap.state_layout,
            });
        }
        let auxiliary = match &self.auxiliary {
            Some(aux) => Some(
                aux.to_device(fallback_device)?
                    .unwrap_or_else(|| Arc::clone(aux)),
            ),
            None => None,
        };
        Ok(PagedPrefixCheckpoint {
            recurrent_snapshots,
            auxiliary,
        })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn has_auxiliary(&self) -> bool {
        self.auxiliary.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct L2ExportedBlock {
    pub hash: BlockHash,
    pub kv: CompactKvBlockPayload,
    pub aux: Option<CompactAuxBlockPayload>,
}

impl L2ExportedBlock {
    pub fn bytes(&self) -> usize {
        self.kv
            .bytes()
            .saturating_add(self.aux.as_ref().map_or(0, CompactAuxBlockPayload::bytes))
    }
}

struct L2BlockEntry {
    kv: CompactKvBlockPayload,
    aux: Option<CompactAuxBlockPayload>,
    ref_count: usize,
    bytes: usize,
}

struct L2PrefixEntry {
    unique_hashes: Box<[BlockHash]>,
    checkpoint: Option<CpuPagedPrefixCheckpoint>,
    checkpoint_bytes: usize,
}

pub struct L2StagedPromotion {
    pub missing_kv: Vec<CompactKvBlockPayload>,
    pub missing_aux: Option<Vec<CompactAuxBlockPayload>>,
    pub checkpoint: Option<PagedPrefixCheckpoint>,
}

// All ranks run identical token sequences and hold identically shaped shards, so deterministic
// byte accounting and IndexMap LRU order keep TP ranks in lockstep with zero control messages.
pub struct L2PrefixCache {
    max_bytes: usize,
    total_bytes: usize,
    blocks: HashMap<BlockHash, L2BlockEntry>,
    prefixes: IndexMap<Vec<BlockHash>, L2PrefixEntry>,
    pinned_prefixes: HashMap<Vec<BlockHash>, usize>,
}

impl L2PrefixCache {
    fn new_inner(max_bytes: usize, log_startup: bool) -> Self {
        metrics::counter!(L2_HITS_TOTAL_METRIC).increment(0);
        metrics::counter!(L2_PROMOTED_BLOCKS_TOTAL_METRIC).increment(0);
        metrics::counter!(L2_DEMOTIONS_TOTAL_METRIC).increment(0);
        metrics::counter!(L2_EVICTIONS_TOTAL_METRIC).increment(0);
        if log_startup && max_bytes > 0 {
            info!(
                budget_mib = max_bytes / BYTES_PER_MIB,
                "Enabled PagedAttention Host-RAM L2 prefix cache"
            );
        }
        let cache = Self {
            max_bytes,
            total_bytes: 0,
            blocks: HashMap::new(),
            prefixes: IndexMap::new(),
            pinned_prefixes: HashMap::new(),
        };
        cache.publish_gauges();
        cache
    }

    pub fn from_env() -> Self {
        Self::new_inner(configured_paged_l2_cache_bytes(), true)
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    pub fn num_prefixes(&self) -> usize {
        self.prefixes.len()
    }

    #[cfg(test)]
    pub fn num_unique_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn contains_block(&self, hash: BlockHash) -> bool {
        self.blocks.contains_key(&hash)
    }

    #[allow(clippy::cast_precision_loss)]
    fn publish_gauges(&self) {
        metrics::gauge!(L2_BYTES_USED_METRIC).set(self.total_bytes as f64);
        metrics::gauge!(L2_ENTRIES_USED_METRIC).set(self.prefixes.len() as f64);
    }

    pub fn missing_blocks(&self, key: &[BlockHash]) -> Vec<BlockHash> {
        if !self.is_enabled() || key.is_empty() {
            return Vec::new();
        }
        let mut missing = Vec::new();
        let mut seen = HashSet::with_capacity(key.len());
        for &hash in key {
            if seen.insert(hash) && !self.blocks.contains_key(&hash) {
                missing.push(hash);
            }
        }
        missing
    }

    pub fn insert_prefix(
        &mut self,
        key: Vec<BlockHash>,
        new_blocks: Vec<L2ExportedBlock>,
        checkpoint: Option<CpuPagedPrefixCheckpoint>,
    ) -> bool {
        if !self.is_enabled() || key.is_empty() {
            return false;
        }

        let mut unique_hashes = Vec::with_capacity(key.len());
        let mut seen = HashSet::with_capacity(key.len());
        for &hash in &key {
            if seen.insert(hash) {
                unique_hashes.push(hash);
            }
        }

        let mut incoming_blocks: HashMap<BlockHash, L2ExportedBlock> =
            HashMap::with_capacity(new_blocks.len());
        for block in new_blocks {
            incoming_blocks.entry(block.hash).or_insert(block);
        }

        let checkpoint_bytes = checkpoint
            .as_ref()
            .map_or(0, CpuPagedPrefixCheckpoint::bytes);
        let mut own_block_bytes = 0usize;
        for &hash in &unique_hashes {
            let block_bytes = if let Some(existing) = self.blocks.get(&hash) {
                existing.bytes
            } else if let Some(incoming) = incoming_blocks.get(&hash) {
                incoming.bytes()
            } else {
                return false;
            };
            own_block_bytes = own_block_bytes.saturating_add(block_bytes);
        }
        if own_block_bytes.saturating_add(checkpoint_bytes) > self.max_bytes {
            return false;
        }

        if let Some(previous) = self.prefixes.shift_remove(&key) {
            self.total_bytes = self
                .total_bytes
                .checked_sub(previous.checkpoint_bytes)
                .expect("L2 prefix checkpoint byte accounting underflow");
            self.total_bytes = self.total_bytes.saturating_add(checkpoint_bytes);
            self.prefixes.insert(
                key,
                L2PrefixEntry {
                    unique_hashes: previous.unique_hashes,
                    checkpoint,
                    checkpoint_bytes,
                },
            );
        } else {
            for &hash in &unique_hashes {
                if let Some(existing) = self.blocks.get_mut(&hash) {
                    existing.ref_count = existing
                        .ref_count
                        .checked_add(1)
                        .expect("L2 block refcount overflow");
                } else {
                    let incoming = incoming_blocks
                        .remove(&hash)
                        .expect("validated incoming L2 block missing");
                    let bytes = incoming.bytes();
                    self.total_bytes = self.total_bytes.saturating_add(bytes);
                    self.blocks.insert(
                        hash,
                        L2BlockEntry {
                            kv: incoming.kv,
                            aux: incoming.aux,
                            ref_count: 1,
                            bytes,
                        },
                    );
                }
            }
            self.total_bytes = self.total_bytes.saturating_add(checkpoint_bytes);
            self.prefixes.insert(
                key,
                L2PrefixEntry {
                    unique_hashes: unique_hashes.into_boxed_slice(),
                    checkpoint,
                    checkpoint_bytes,
                },
            );
            metrics::counter!(L2_DEMOTIONS_TOTAL_METRIC).increment(1);
        }

        while self.total_bytes > self.max_bytes {
            if !self.evict_lru_entry() {
                break;
            }
        }
        self.publish_gauges();
        true
    }

    fn evict_lru_entry(&mut self) -> bool {
        let Some(evict_idx) = self
            .prefixes
            .keys()
            .position(|key| !self.pinned_prefixes.contains_key(key))
        else {
            return false;
        };
        let Some((_, evicted)) = self.prefixes.shift_remove_index(evict_idx) else {
            return false;
        };
        self.total_bytes = self
            .total_bytes
            .checked_sub(evicted.checkpoint_bytes)
            .expect("L2 evicted checkpoint byte accounting underflow");
        for &hash in &evicted.unique_hashes {
            let remove_block = {
                let block = self
                    .blocks
                    .get_mut(&hash)
                    .expect("L2 block entry disappeared while referenced");
                block.ref_count = block
                    .ref_count
                    .checked_sub(1)
                    .expect("L2 block refcount underflow");
                block.ref_count == 0
            };
            if remove_block {
                let removed = self.blocks.remove(&hash).expect("checked above");
                self.total_bytes = self
                    .total_bytes
                    .checked_sub(removed.bytes)
                    .expect("L2 block byte accounting underflow");
            }
        }
        metrics::counter!(L2_EVICTIONS_TOTAL_METRIC).increment(1);
        true
    }

    fn entry_matches_requirements(
        entry: &L2PrefixEntry,
        require_checkpoint: bool,
        require_auxiliary: bool,
    ) -> bool {
        if !require_checkpoint {
            return true;
        }
        let Some(cp) = entry.checkpoint.as_ref() else {
            return false;
        };
        !require_auxiliary || cp.has_auxiliary()
    }

    pub fn peek_longest_prefix(
        &self,
        block_hashes: &[BlockHash],
        max_blocks: usize,
        require_checkpoint: bool,
        require_auxiliary: bool,
    ) -> Option<usize> {
        if !self.is_enabled() || self.prefixes.is_empty() {
            return None;
        }
        let limit = max_blocks.min(block_hashes.len());
        if limit == 0 {
            return None;
        }
        if limit <= self.prefixes.len() {
            for len in (1..=limit).rev() {
                if let Some(entry) = self.prefixes.get(&block_hashes[..len]) {
                    if Self::entry_matches_requirements(
                        entry,
                        require_checkpoint,
                        require_auxiliary,
                    ) {
                        return Some(len);
                    }
                }
            }
            None
        } else {
            self.prefixes
                .iter()
                .filter(|(key, entry)| {
                    key.len() <= limit
                        && block_hashes.starts_with(key)
                        && Self::entry_matches_requirements(
                            entry,
                            require_checkpoint,
                            require_auxiliary,
                        )
                })
                .map(|(key, _)| key.len())
                .max()
        }
    }

    pub fn touch_prefix(&mut self, key: &[BlockHash]) -> bool {
        let Some(entry) = self.prefixes.shift_remove(key) else {
            return false;
        };
        self.prefixes.insert(key.to_vec(), entry);
        true
    }

    pub fn stage_promotion(
        &self,
        key: &[BlockHash],
        missing_hashes: &[BlockHash],
        expect_aux: bool,
        fallback_device: &Device,
    ) -> Result<Option<L2StagedPromotion>> {
        let Some(entry) = self.prefixes.get(key) else {
            return Ok(None);
        };
        let mut missing_kv = Vec::with_capacity(missing_hashes.len());
        let mut missing_aux = expect_aux.then(|| Vec::with_capacity(missing_hashes.len()));
        for &hash in missing_hashes {
            let Some(block) = self.blocks.get(&hash) else {
                candle_core::bail!("L2 prefix entry references missing block payload");
            };
            missing_kv.push(block.kv.clone());
            if let Some(aux_vec) = missing_aux.as_mut() {
                let aux = block.aux.as_ref().ok_or_else(|| {
                    candle_core::Error::msg("L2 block is missing required QSA auxiliary payload")
                })?;
                aux_vec.push(aux.clone());
            }
        }
        let checkpoint = entry
            .checkpoint
            .as_ref()
            .map(|cp| cp.to_gpu(fallback_device))
            .transpose()?;
        Ok(Some(L2StagedPromotion {
            missing_kv,
            missing_aux,
            checkpoint,
        }))
    }

    pub fn commit_promotion_hit(&mut self, key: &[BlockHash], promoted_blocks: usize) {
        if self.touch_prefix(key) {
            metrics::counter!(L2_HITS_TOTAL_METRIC).increment(1);
            metrics::counter!(L2_PROMOTED_BLOCKS_TOTAL_METRIC)
                .increment(u64::try_from(promoted_blocks).unwrap_or(u64::MAX));
        }
    }

    pub fn pin_prefix(&mut self, key: &[BlockHash]) {
        if key.is_empty() {
            return;
        }
        let count = self.pinned_prefixes.entry(key.to_vec()).or_insert(0);
        *count = count.saturating_add(1);
    }

    pub fn unpin_prefix(&mut self, key: &[BlockHash]) {
        if let Some(count) = self.pinned_prefixes.get_mut(key) {
            if *count <= 1 {
                self.pinned_prefixes.remove(key);
            } else {
                *count -= 1;
            }
        }
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.prefixes.clear();
        self.pinned_prefixes.clear();
        self.total_bytes = 0;
        self.publish_gauges();
    }
}

pub enum PagedL2KvSource {
    Metadata(Arc<GeneralMetadata>),
    #[cfg(test)]
    Direct(Arc<CacheEngine>),
}

impl PagedL2KvSource {
    fn cache_engine(&self) -> Option<&CacheEngine> {
        match self {
            Self::Metadata(meta) => meta.cache_engine.as_ref(),
            #[cfg(test)]
            Self::Direct(engine) => Some(engine.as_ref()),
        }
    }
}

pub struct PagedL2Io {
    pub kv_source: PagedL2KvSource,
    pub aux_store: Option<Arc<dyn PagedKvAuxiliaryBlockStore>>,
    pub primary_device: Device,
    pub is_hybrid: bool,
}

pub struct L2PrefixPinGuard<'a> {
    runtime: &'a PagedL2Runtime,
    key: Vec<BlockHash>,
}

impl Drop for L2PrefixPinGuard<'_> {
    fn drop(&mut self) {
        self.runtime
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unpin_prefix(&self.key);
    }
}

pub struct PagedL2Runtime {
    cache: Mutex<L2PrefixCache>,
    hash_to_block: Mutex<HashMap<BlockHash, Vec<usize>>>,
    pure_prefixes: Mutex<IndexMap<BlockHash, Vec<BlockHash>>>,
    io: PagedL2Io,
}

pub struct L2PromotedPrefix {
    pub checkpoint: Option<PagedPrefixCheckpoint>,
    pub promoted_blocks: usize,
}

impl PagedL2Runtime {
    pub fn new(cache: L2PrefixCache, io: PagedL2Io) -> Option<Arc<Self>> {
        if !cache.is_enabled() || io.kv_source.cache_engine().is_none() {
            return None;
        }
        Some(Arc::new(Self {
            cache: Mutex::new(cache),
            hash_to_block: Mutex::new(HashMap::new()),
            pure_prefixes: Mutex::new(IndexMap::new()),
            io,
        }))
    }

    pub fn is_hybrid(&self) -> bool {
        self.io.is_hybrid
    }

    pub fn pin_prefix(&self, key: &[BlockHash]) -> L2PrefixPinGuard<'_> {
        self.cache
            .lock()
            .expect("L2 cache mutex poisoned")
            .pin_prefix(key);
        L2PrefixPinGuard {
            runtime: self,
            key: key.to_vec(),
        }
    }

    pub fn record_cached_block(&self, hash: BlockHash, block_id: usize) {
        let mut map = self
            .hash_to_block
            .lock()
            .expect("L2 hash_to_block mutex poisoned");
        let ids = map.entry(hash).or_default();
        if !ids.contains(&block_id) {
            ids.push(block_id);
        }
    }

    pub fn remove_cached_block(&self, hash: BlockHash, block_id: usize) {
        let mut map = self
            .hash_to_block
            .lock()
            .expect("L2 hash_to_block mutex poisoned");
        if let Some(ids) = map.get_mut(&hash) {
            ids.retain(|&id| id != block_id);
            if ids.is_empty() {
                map.remove(&hash);
            }
        }
    }

    pub fn clear_cached_blocks(&self) {
        self.hash_to_block
            .lock()
            .expect("L2 hash_to_block mutex poisoned")
            .clear();
        self.pure_prefixes
            .lock()
            .expect("L2 pure_prefixes mutex poisoned")
            .clear();
    }

    pub fn clear_all(&self) {
        self.cache.lock().expect("L2 cache mutex poisoned").clear();
        self.clear_cached_blocks();
    }

    pub fn record_pure_prefix(&self, prefix_hashes: &[BlockHash]) {
        if self.io.is_hybrid || prefix_hashes.is_empty() {
            return;
        }
        let owner = *prefix_hashes.last().expect("checked non-empty");
        let mut pure = self
            .pure_prefixes
            .lock()
            .expect("L2 pure_prefixes mutex poisoned");
        if pure.values().any(|existing| {
            existing.len() > prefix_hashes.len() && existing.starts_with(prefix_hashes)
        }) {
            return;
        }
        pure.retain(|_, existing| {
            !(existing.len() < prefix_hashes.len() && prefix_hashes.starts_with(existing))
        });
        pure.shift_remove(&owner);
        pure.insert(owner, prefix_hashes.to_vec());
        while pure.len() > MAX_TRACKED_PURE_PREFIXES {
            pure.shift_remove_index(0);
        }
    }

    pub fn demote_pure_prefixes_before_evict(&self, evicting_hashes: &[BlockHash]) {
        if self.io.is_hybrid || evicting_hashes.is_empty() {
            return;
        }
        let evict_set: HashSet<BlockHash> = evicting_hashes.iter().copied().collect();
        let candidates = {
            let mut pure = self
                .pure_prefixes
                .lock()
                .expect("L2 pure_prefixes mutex poisoned");
            if pure.is_empty() {
                return;
            }
            let matching_owners: Vec<BlockHash> = pure
                .iter()
                .filter(|(_, key)| key.iter().any(|h| evict_set.contains(h)))
                .map(|(owner, _)| *owner)
                .collect();
            matching_owners
                .into_iter()
                .filter_map(|owner| pure.shift_remove(&owner))
                .collect::<Vec<_>>()
        };

        for candidate in candidates {
            let usable_len = self.longest_exportable_prefix_len(&candidate);
            if usable_len > 0 {
                if let Err(err) = self.demote_prefix_inner(&candidate[..usable_len], None) {
                    warn!("Failed demoting pure PagedAttention prefix to L2: {err}");
                }
            }
        }
    }

    fn longest_exportable_prefix_len(&self, key: &[BlockHash]) -> usize {
        let already_in_l2: HashSet<BlockHash> = {
            let cache = self.cache.lock().expect("L2 cache mutex poisoned");
            key.iter()
                .copied()
                .filter(|&h| cache.contains_block(h))
                .collect()
        };
        let map = self
            .hash_to_block
            .lock()
            .expect("L2 hash_to_block mutex poisoned");
        key.iter()
            .take_while(|h| {
                already_in_l2.contains(h) || map.get(h).is_some_and(|ids| !ids.is_empty())
            })
            .count()
    }

    pub fn demote_checkpoint(
        &self,
        key: &[BlockHash],
        checkpoint: &PagedPrefixCheckpoint,
    ) -> Result<bool> {
        self.demote_prefix_inner(key, Some(checkpoint))
    }

    fn demote_prefix_inner(
        &self,
        key: &[BlockHash],
        checkpoint: Option<&PagedPrefixCheckpoint>,
    ) -> Result<bool> {
        if key.is_empty() {
            return Ok(false);
        }
        let Some(cache_engine) = self.io.kv_source.cache_engine() else {
            return Ok(false);
        };
        let missing_hashes = {
            let cache = self.cache.lock().expect("L2 cache mutex poisoned");
            if !cache.is_enabled() {
                return Ok(false);
            }
            cache.missing_blocks(key)
        };

        let mut missing_block_ids = Vec::with_capacity(missing_hashes.len());
        if !missing_hashes.is_empty() {
            let map = self
                .hash_to_block
                .lock()
                .expect("L2 hash_to_block mutex poisoned");
            for &hash in &missing_hashes {
                let Some(&block_id) = map.get(&hash).and_then(|ids| ids.last()) else {
                    return Ok(false);
                };
                missing_block_ids.push(block_id);
            }
        }

        let exported_blocks = if missing_block_ids.is_empty() {
            Vec::new()
        } else {
            let kv_blocks = cache_engine.export_blocks_compact(&missing_block_ids)?;
            let aux_blocks = match &self.io.aux_store {
                Some(aux_store) => Some(aux_store.export_blocks(&missing_block_ids)?),
                None => None,
            };
            missing_hashes
                .into_iter()
                .enumerate()
                .map(|(idx, hash)| L2ExportedBlock {
                    hash,
                    kv: kv_blocks[idx].clone(),
                    aux: aux_blocks.as_ref().map(|v| v[idx].clone()),
                })
                .collect()
        };

        let cpu_checkpoint = checkpoint
            .map(CpuPagedPrefixCheckpoint::from_gpu)
            .transpose()?;

        let mut cache = self.cache.lock().expect("L2 cache mutex poisoned");
        Ok(cache.insert_prefix(key.to_vec(), exported_blocks, cpu_checkpoint))
    }

    pub fn peek_longest_prefix(
        &self,
        block_hashes: &[BlockHash],
        max_blocks: usize,
        require_checkpoint: bool,
        require_auxiliary: bool,
    ) -> Option<usize> {
        self.cache
            .lock()
            .expect("L2 cache mutex poisoned")
            .peek_longest_prefix(
                block_hashes,
                max_blocks,
                require_checkpoint,
                require_auxiliary,
            )
    }

    pub fn import_promoted_prefix(
        &self,
        key: &[BlockHash],
        missing_hashes: &[BlockHash],
        new_block_ids: &[usize],
    ) -> Result<Option<L2PromotedPrefix>> {
        if missing_hashes.len() != new_block_ids.len() {
            candle_core::bail!(
                "L2 promotion missing block count mismatch: {} hashes vs {} block IDs",
                missing_hashes.len(),
                new_block_ids.len()
            );
        }
        let Some(cache_engine) = self.io.kv_source.cache_engine() else {
            candle_core::bail!("L2 promotion requires an active CacheEngine");
        };
        let staged = {
            let cache = self.cache.lock().expect("L2 cache mutex poisoned");
            cache.stage_promotion(
                key,
                missing_hashes,
                self.io.aux_store.is_some(),
                &self.io.primary_device,
            )?
        };
        let Some(staged) = staged else {
            return Ok(None);
        };

        if !new_block_ids.is_empty() {
            let kv_refs: Vec<&CompactKvBlockPayload> = staged.missing_kv.iter().collect();
            cache_engine.import_blocks_compact(new_block_ids, &kv_refs)?;
            if let (Some(aux_store), Some(missing_aux)) = (&self.io.aux_store, &staged.missing_aux)
            {
                let aux_refs: Vec<&CompactAuxBlockPayload> = missing_aux.iter().collect();
                aux_store.import_blocks(new_block_ids, &aux_refs)?;
            }
        }

        self.cache
            .lock()
            .expect("L2 cache mutex poisoned")
            .commit_promotion_hit(key, new_block_ids.len());

        Ok(Some(L2PromotedPrefix {
            checkpoint: staged.checkpoint,
            promoted_blocks: new_block_ids.len(),
        }))
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use std::any::Any;

    use super::*;
    use crate::paged_attention::{
        block_hash::compute_block_hashes_with_lookahead,
        cache_engine::{CacheConfig, CompactKvLayerSpec, CompactKvLayout, PagedCacheType},
        config::{KvCacheLayout, ModelConfigMetadata},
        KVCacheManager,
    };
    use crate::prefix_cacher::PrefixCacheManagerV2;

    fn test_kv_layout(bytes_per_block: usize) -> Arc<CompactKvLayout> {
        Arc::new(CompactKvLayout {
            layers: vec![CompactKvLayerSpec {
                layer: 0,
                key_page_dims: vec![bytes_per_block],
                value_page_dims: vec![0],
                key_dtype: DType::U8,
                value_dtype: DType::U8,
                key_page_bytes: bytes_per_block,
                value_page_bytes: 0,
                key_offset: 0,
                value_offset: bytes_per_block,
            }],
            total_block_bytes: bytes_per_block,
        })
    }

    fn dummy_block(hash: BlockHash, fill: u8, layout: &Arc<CompactKvLayout>) -> L2ExportedBlock {
        L2ExportedBlock {
            hash,
            kv: CompactKvBlockPayload {
                layout: Arc::clone(layout),
                data: Arc::from(vec![fill; layout.total_block_bytes]),
            },
            aux: None,
        }
    }

    struct MockAuxPrefixState {
        tensor: Tensor,
    }

    impl PagedAuxiliaryPrefixState for MockAuxPrefixState {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn bytes(&self) -> usize {
            self.tensor.elem_count() * self.tensor.dtype().size_in_bytes()
        }

        fn to_cpu(&self) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>> {
            Ok(Some(Arc::new(Self {
                tensor: self.tensor.to_device(&Device::Cpu)?,
            })))
        }

        fn to_device(&self, device: &Device) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>> {
            Ok(Some(Arc::new(Self {
                tensor: self.tensor.to_device(device)?,
            })))
        }
    }

    struct MockQsaAuxStore {
        num_blocks: usize,
        row_bytes: usize,
        layout: Arc<CompactAuxLayout>,
        storage: Mutex<Vec<Vec<u8>>>,
    }

    impl MockQsaAuxStore {
        fn new(num_blocks: usize, row_bytes: usize) -> Self {
            let layout = Arc::new(CompactAuxLayout {
                layers: vec![CompactAuxLayerSpec {
                    block_keys_bytes: row_bytes,
                    raw_bytes: 0,
                    dtype: DType::F16,
                    block_keys_offset: 0,
                    raw_offset: row_bytes,
                }],
                total_block_bytes: row_bytes,
            });
            Self {
                num_blocks,
                row_bytes,
                layout,
                storage: Mutex::new(vec![vec![0u8; row_bytes]; num_blocks]),
            }
        }

        fn write_block(&self, block_id: usize, data: Vec<u8>) {
            assert_eq!(data.len(), self.row_bytes);
            self.storage.lock().unwrap()[block_id] = data;
        }

        fn read_block(&self, block_id: usize) -> Vec<u8> {
            self.storage.lock().unwrap()[block_id].clone()
        }

        fn zero_all(&self) {
            let mut guard = self.storage.lock().unwrap();
            for block in guard.iter_mut() {
                block.fill(0);
            }
        }
    }

    impl PagedKvAuxiliaryBlockStore for MockQsaAuxStore {
        fn configure_pool(&self, num_gpu_blocks: usize, _block_size: usize) {
            assert_eq!(num_gpu_blocks, self.num_blocks);
        }

        fn export_blocks(&self, block_ids: &[usize]) -> Result<Vec<CompactAuxBlockPayload>> {
            let guard = self.storage.lock().unwrap();
            Ok(block_ids
                .iter()
                .map(|&id| CompactAuxBlockPayload {
                    layout: Arc::clone(&self.layout),
                    data: Arc::from(guard[id].clone()),
                })
                .collect())
        }

        fn import_blocks(
            &self,
            block_ids: &[usize],
            payloads: &[&CompactAuxBlockPayload],
        ) -> Result<()> {
            let mut guard = self.storage.lock().unwrap();
            for (&id, payload) in block_ids.iter().zip(payloads) {
                guard[id].copy_from_slice(&payload.data);
            }
            Ok(())
        }
    }

    #[test]
    fn config_parser_handles_defaults_zero_and_explicit_mib() {
        assert_eq!(
            parse_paged_l2_cache_bytes(None, true),
            DEFAULT_V100_L2_CACHE_MIB * BYTES_PER_MIB
        );
        assert_eq!(parse_paged_l2_cache_bytes(None, false), 0);
        assert_eq!(parse_paged_l2_cache_bytes(Some("0"), true), 0);
        assert_eq!(
            parse_paged_l2_cache_bytes(Some("512"), false),
            512 * BYTES_PER_MIB
        );
        assert_eq!(parse_paged_l2_cache_bytes(Some("invalid"), true), 0);
    }

    #[test]
    fn deduplicates_shared_blocks_and_frees_orphans_on_lru_eviction() {
        const BLOCK_BYTES: usize = 64;
        let layout = test_kv_layout(BLOCK_BYTES);
        let hashes: Vec<BlockHash> = (10..16).map(BlockHash::new).collect();
        let mut l2 = L2PrefixCache::new_inner(1024, false);

        let prefix_a = hashes[..4].to_vec();
        let blocks_a: Vec<L2ExportedBlock> = prefix_a
            .iter()
            .enumerate()
            .map(|(i, &h)| dummy_block(h, i as u8 + 1, &layout))
            .collect();
        assert!(l2.insert_prefix(prefix_a.clone(), blocks_a, None));
        assert_eq!(l2.num_prefixes(), 1);
        assert_eq!(l2.num_unique_blocks(), 4);
        assert_eq!(l2.total_bytes(), 4 * BLOCK_BYTES);

        let prefix_b = hashes[..6].to_vec();
        let missing = l2.missing_blocks(&prefix_b);
        assert_eq!(missing, hashes[4..6]);
        let blocks_b: Vec<L2ExportedBlock> = missing
            .iter()
            .enumerate()
            .map(|(i, &h)| dummy_block(h, i as u8 + 10, &layout))
            .collect();
        assert!(l2.insert_prefix(prefix_b.clone(), blocks_b, None));
        assert_eq!(l2.num_prefixes(), 2);
        assert_eq!(l2.num_unique_blocks(), 6);
        assert_eq!(l2.total_bytes(), 6 * BLOCK_BYTES);

        assert!(l2.evict_lru_entry());
        assert_eq!(l2.num_prefixes(), 1);
        assert_eq!(l2.num_unique_blocks(), 6);
        assert_eq!(l2.total_bytes(), 6 * BLOCK_BYTES);
        assert_eq!(l2.peek_longest_prefix(&hashes, 6, false, false), Some(6));

        assert!(l2.evict_lru_entry());
        assert_eq!(l2.num_prefixes(), 0);
        assert_eq!(l2.num_unique_blocks(), 0);
        assert_eq!(l2.total_bytes(), 0);
    }

    #[test]
    fn enforces_byte_budget_and_respects_lru_touch_ordering() {
        const BLOCK_BYTES: usize = 100;
        let layout = test_kv_layout(BLOCK_BYTES);
        let mut l2 = L2PrefixCache::new_inner(300, false);

        let p1 = vec![BlockHash::new(1)];
        let p2 = vec![BlockHash::new(2)];
        let p3 = vec![BlockHash::new(3)];
        let p4 = vec![BlockHash::new(4)];

        assert!(l2.insert_prefix(p1.clone(), vec![dummy_block(p1[0], 1, &layout)], None));
        assert!(l2.insert_prefix(p2.clone(), vec![dummy_block(p2[0], 2, &layout)], None));
        assert!(l2.insert_prefix(p3.clone(), vec![dummy_block(p3[0], 3, &layout)], None));
        assert_eq!(l2.total_bytes(), 300);

        assert!(l2.touch_prefix(&p1));

        assert!(l2.insert_prefix(p4.clone(), vec![dummy_block(p4[0], 4, &layout)], None));
        assert_eq!(l2.total_bytes(), 300);
        assert_eq!(l2.num_prefixes(), 3);
        assert_eq!(l2.peek_longest_prefix(&p2, 1, false, false), None);
        assert_eq!(l2.peek_longest_prefix(&p1, 1, false, false), Some(1));
        assert_eq!(l2.peek_longest_prefix(&p3, 1, false, false), Some(1));
        assert_eq!(l2.peek_longest_prefix(&p4, 1, false, false), Some(1));

        let oversized = vec![
            BlockHash::new(100),
            BlockHash::new(101),
            BlockHash::new(102),
            BlockHash::new(103),
        ];
        let oversized_blocks = oversized
            .iter()
            .map(|&h| dummy_block(h, 9, &layout))
            .collect();
        assert!(!l2.insert_prefix(oversized, oversized_blocks, None));
        assert_eq!(l2.num_prefixes(), 3);
    }

    #[test]
    fn roundtrips_kv_aux_and_recurrent_checkpoint_l1_to_l2_to_l1_bit_for_bit() -> Result<()> {
        const BLOCK_SIZE: usize = 8;
        const NUM_GPU_BLOCKS: usize = 8;
        const AUX_ROW_BYTES: usize = 32;

        let model_cfg = ModelConfigMetadata {
            max_seq_len: 256,
            num_layers: 2,
            hidden_size: 64,
            num_kv_heads: 2,
            num_attn_heads: 4,
            sliding_window: None,
            k_head_dim: 16,
            v_head_dim: 16,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let cache_cfg = CacheConfig {
            block_size: BLOCK_SIZE,
            num_gpu_blocks: NUM_GPU_BLOCKS,
            cache_type: PagedCacheType::Native,
            kv_cache_group_ids: vec![0],
        };
        let cache_engine = Arc::new(CacheEngine::new(
            &model_cfg,
            &cache_cfg,
            DType::F16,
            &Device::Cpu,
            vec![None; model_cfg.num_layers],
        )?);
        let mock_aux = Arc::new(MockQsaAuxStore::new(NUM_GPU_BLOCKS, AUX_ROW_BYTES));

        let l2 = L2PrefixCache::new_inner(1024 * 1024, false);
        let runtime = PagedL2Runtime::new(
            l2,
            PagedL2Io {
                kv_source: PagedL2KvSource::Direct(Arc::clone(&cache_engine)),
                aux_store: Some(Arc::clone(&mock_aux) as Arc<dyn PagedKvAuxiliaryBlockStore>),
                primary_device: Device::Cpu,
                is_hybrid: true,
            },
        )
        .expect("L2 runtime should be enabled");

        let mut kv_mgr = KVCacheManager::new(NUM_GPU_BLOCKS, BLOCK_SIZE, true, vec![0]);
        kv_mgr.attach_l2_runtime(Arc::clone(&runtime));

        let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, true);
        prefix_cacher.attach_paged_block_retention(kv_mgr.prefix_block_retention());
        prefix_cacher.attach_paged_l2_runtime(Arc::clone(&runtime));

        let tokens_1: Vec<u32> = (0..25).collect();
        let hashes_1 = compute_block_hashes_with_lookahead(&tokens_1, BLOCK_SIZE, &[], &[], 1);
        assert_eq!(hashes_1.len(), 3);

        kv_mgr
            .allocate_slots(1, tokens_1.len(), &[])
            .expect("allocate seq 1");
        let seq1_blocks = kv_mgr.get_block_ids(1).unwrap().to_vec();
        let prefix1_blocks = &seq1_blocks[..3];

        let mut expected_kv = Vec::new();
        {
            let kv_guard = cache_engine.get_kv_cache();
            for (layer_idx, (k_cache, v_cache)) in kv_guard.iter().enumerate() {
                for (logical_idx, &phys_block) in prefix1_blocks.iter().enumerate() {
                    let k_elems = k_cache.elem_count() / NUM_GPU_BLOCKS;
                    let v_elems = v_cache.elem_count() / NUM_GPU_BLOCKS;
                    let k_vals: Vec<half::f16> = (0..k_elems)
                        .map(|i| {
                            half::f16::from_f32((layer_idx * 1000 + logical_idx * 100 + i) as f32)
                        })
                        .collect();
                    let v_vals: Vec<half::f16> = (0..v_elems)
                        .map(|i| {
                            half::f16::from_f32(
                                -(layer_idx as f32 * 500.0 + logical_idx as f32 * 50.0 + i as f32),
                            )
                        })
                        .collect();
                    let k_page = Tensor::from_vec(
                        k_vals.clone(),
                        k_cache.narrow(0, 0, 1)?.shape(),
                        &Device::Cpu,
                    )?;
                    let v_page = Tensor::from_vec(
                        v_vals.clone(),
                        v_cache.narrow(0, 0, 1)?.shape(),
                        &Device::Cpu,
                    )?;
                    k_cache.slice_set(&k_page, 0, phys_block)?;
                    v_cache.slice_set(&v_page, 0, phys_block)?;
                    expected_kv.push((layer_idx, logical_idx, k_vals, v_vals));
                }
            }
        }

        let mut expected_aux = Vec::new();
        for (logical_idx, &phys_block) in prefix1_blocks.iter().enumerate() {
            let bytes: Vec<u8> = (0..AUX_ROW_BYTES)
                .map(|b| ((logical_idx * 37 + b * 7 + 3) & 0xff) as u8)
                .collect();
            mock_aux.write_block(phys_block, bytes.clone());
            expected_aux.push(bytes);
        }

        kv_mgr.cache_blocks(1, &hashes_1, 3 * BLOCK_SIZE);

        let conv_expected: Vec<f32> = vec![1.25, -2.5, 3.75, 0.5];
        let rec_expected: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0, -50.0, 60.0];
        let aux_expected: Vec<f32> = vec![7.0, 8.0, 9.0];
        let snap1 = vec![RecurrentStateSnapshot {
            conv_state: Tensor::from_vec(conv_expected.clone(), (1, 2, 2), &Device::Cpu)?,
            recurrent_state: Tensor::from_vec(rec_expected.clone(), (1, 2, 3), &Device::Cpu)?,
            state_layout: RecurrentStateLayout::GdnKeyMajor,
        }];
        let aux_state1: Arc<dyn PagedAuxiliaryPrefixState> = Arc::new(MockAuxPrefixState {
            tensor: Tensor::from_vec(aux_expected.clone(), (3,), &Device::Cpu)?,
        });
        prefix_cacher.add_paged_recurrent_prefix(
            hashes_1[2],
            hashes_1.clone(),
            snap1,
            Some(aux_state1),
        );
        kv_mgr.free(1);

        let tokens_2: Vec<u32> = (100..117).collect();
        let hashes_2 = compute_block_hashes_with_lookahead(&tokens_2, BLOCK_SIZE, &[], &[], 1);
        kv_mgr
            .allocate_slots(2, tokens_2.len(), &[])
            .expect("allocate seq 2");
        kv_mgr.cache_blocks(2, &hashes_2, 2 * BLOCK_SIZE);
        let snap2 = vec![RecurrentStateSnapshot {
            conv_state: Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?,
            recurrent_state: Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?,
            state_layout: RecurrentStateLayout::GdnKeyMajor,
        }];
        prefix_cacher.add_paged_recurrent_prefix(hashes_2[1], hashes_2.clone(), snap2, None);
        kv_mgr.free(2);

        assert!(prefix_cacher
            .peek_paged_recurrent_prefix(&hashes_1)
            .is_none());
        assert_eq!(
            runtime.peek_longest_prefix(&hashes_1, 3, true, true),
            Some(3)
        );

        let scrub = kv_mgr
            .allocate_slots(99, (NUM_GPU_BLOCKS - 1) * BLOCK_SIZE, &[])
            .expect("scrub all blocks");
        assert!(!scrub.is_empty());
        {
            let kv_guard = cache_engine.get_kv_cache();
            for (k_cache, v_cache) in kv_guard.iter() {
                k_cache.slice_set(
                    &Tensor::zeros(k_cache.shape(), DType::F16, &Device::Cpu)?,
                    0,
                    0,
                )?;
                v_cache.slice_set(
                    &Tensor::zeros(v_cache.shape(), DType::F16, &Device::Cpu)?,
                    0,
                    0,
                )?;
            }
        }
        mock_aux.zero_all();
        kv_mgr.free(99);

        assert_eq!(
            kv_mgr
                .get_computed_blocks(&hashes_1, tokens_1.len())
                .num_computed_tokens,
            0
        );

        let plan = kv_mgr
            .inspect_prefix_for_l2_promotion(&hashes_1, tokens_1.len().div_ceil(BLOCK_SIZE))
            .expect("promotion must fit");
        assert_eq!(plan.missing_hashes, hashes_1);

        while kv_mgr.num_unretained_free_blocks() < plan.missing_hashes.len() {
            assert!(prefix_cacher.evict_oldest_paged_recurrent_for_l2(&HashSet::new()));
        }
        let alloc = kv_mgr
            .allocate_l2_promotion_blocks(&hashes_1)
            .expect("allocate promotion blocks");
        let promoted = runtime
            .import_promoted_prefix(&hashes_1, &alloc.missing_hashes, &alloc.new_block_ids)?
            .expect("restored prefix");
        assert_eq!(promoted.promoted_blocks, 3);
        let checkpoint = promoted.checkpoint.expect("restored checkpoint");
        kv_mgr.commit_l2_promotion_blocks(alloc);
        prefix_cacher.add_paged_recurrent_prefix(
            hashes_1[2],
            hashes_1.clone(),
            checkpoint.recurrent_snapshots,
            checkpoint.auxiliary,
        );

        let computed = kv_mgr.get_computed_blocks(&hashes_1, tokens_1.len());
        assert_eq!(computed.num_computed_tokens, 3 * BLOCK_SIZE);
        assert_eq!(computed.block_ids.len(), 3);

        {
            let kv_guard = cache_engine.get_kv_cache();
            for (layer_idx, logical_idx, exp_k, exp_v) in expected_kv {
                let phys_block = computed.block_ids[logical_idx];
                let got_k = kv_guard[layer_idx]
                    .0
                    .narrow(0, phys_block, 1)?
                    .flatten_all()?
                    .to_vec1::<half::f16>()?;
                let got_v = kv_guard[layer_idx]
                    .1
                    .narrow(0, phys_block, 1)?
                    .flatten_all()?
                    .to_vec1::<half::f16>()?;
                assert_eq!(
                    got_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    exp_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    got_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    exp_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        for (logical_idx, exp_aux) in expected_aux.iter().enumerate() {
            let phys_block = computed.block_ids[logical_idx];
            assert_eq!(&mock_aux.read_block(phys_block), exp_aux);
        }

        let restored_cp = prefix_cacher
            .peek_paged_recurrent_prefix(&hashes_1)
            .expect("L1 checkpoint present after promotion");
        assert_eq!(
            restored_cp.recurrent_snapshots[0]
                .conv_state
                .flatten_all()?
                .to_vec1::<f32>()?,
            conv_expected
        );
        assert_eq!(
            restored_cp.recurrent_snapshots[0]
                .recurrent_state
                .flatten_all()?
                .to_vec1::<f32>()?,
            rec_expected
        );
        let restored_aux = restored_cp
            .auxiliary
            .as_ref()
            .unwrap()
            .as_any()
            .downcast_ref::<MockAuxPrefixState>()
            .unwrap();
        assert_eq!(restored_aux.tensor.to_vec1::<f32>()?, aux_expected);
        Ok(())
    }

    #[test]
    fn pure_paged_attention_demotes_on_block_eviction_and_promotes_back() -> Result<()> {
        const BLOCK_SIZE: usize = 8;
        const NUM_GPU_BLOCKS: usize = 6;

        let model_cfg = ModelConfigMetadata {
            max_seq_len: 128,
            num_layers: 1,
            hidden_size: 32,
            num_kv_heads: 2,
            num_attn_heads: 2,
            sliding_window: None,
            k_head_dim: 8,
            v_head_dim: 8,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let cache_cfg = CacheConfig {
            block_size: BLOCK_SIZE,
            num_gpu_blocks: NUM_GPU_BLOCKS,
            cache_type: PagedCacheType::Native,
            kv_cache_group_ids: vec![0],
        };
        let cache_engine = Arc::new(CacheEngine::new(
            &model_cfg,
            &cache_cfg,
            DType::F32,
            &Device::Cpu,
            vec![None; model_cfg.num_layers],
        )?);
        let runtime = PagedL2Runtime::new(
            L2PrefixCache::new_inner(512 * 1024, false),
            PagedL2Io {
                kv_source: PagedL2KvSource::Direct(Arc::clone(&cache_engine)),
                aux_store: None,
                primary_device: Device::Cpu,
                is_hybrid: false,
            },
        )
        .expect("L2 runtime enabled");

        let mut kv_mgr = KVCacheManager::new(NUM_GPU_BLOCKS, BLOCK_SIZE, true, vec![0]);
        kv_mgr.attach_l2_runtime(Arc::clone(&runtime));

        let tokens_a: Vec<u32> = (0..18).collect();
        let hashes_a = compute_block_hashes_with_lookahead(&tokens_a, BLOCK_SIZE, &[], &[], 0);
        assert_eq!(hashes_a.len(), 2);
        kv_mgr
            .allocate_slots(1, tokens_a.len(), &[])
            .expect("allocate seq a");
        let blocks_a = kv_mgr.get_block_ids(1).unwrap().to_vec();
        let k_shape = cache_engine.get_kv_cache()[0]
            .0
            .narrow(0, 0, 1)?
            .shape()
            .clone();
        let k_elems = k_shape.elem_count();
        let exp_b0: Vec<f32> = (0..k_elems).map(|i| (i + 1) as f32).collect();
        let exp_b1: Vec<f32> = (0..k_elems).map(|i| (i + 101) as f32).collect();
        {
            let kv_guard = cache_engine.get_kv_cache();
            kv_guard[0].0.slice_set(
                &Tensor::from_vec(exp_b0.clone(), &k_shape, &Device::Cpu)?,
                0,
                blocks_a[0],
            )?;
            kv_guard[0].0.slice_set(
                &Tensor::from_vec(exp_b1.clone(), &k_shape, &Device::Cpu)?,
                0,
                blocks_a[1],
            )?;
        }
        kv_mgr.cache_blocks(1, &hashes_a, 2 * BLOCK_SIZE);
        kv_mgr.free(1);

        kv_mgr
            .allocate_slots(2, (NUM_GPU_BLOCKS - 1) * BLOCK_SIZE, &[])
            .expect("evict cached blocks via pressure");
        {
            let kv_guard = cache_engine.get_kv_cache();
            kv_guard[0].0.slice_set(
                &Tensor::zeros(kv_guard[0].0.shape(), DType::F32, &Device::Cpu)?,
                0,
                0,
            )?;
        }
        kv_mgr.free(2);

        assert_eq!(
            kv_mgr
                .get_computed_blocks(&hashes_a, tokens_a.len())
                .num_computed_tokens,
            0
        );
        assert_eq!(
            runtime.peek_longest_prefix(&hashes_a, 2, false, false),
            Some(2)
        );

        let alloc = kv_mgr
            .allocate_l2_promotion_blocks(&hashes_a)
            .expect("allocate promotion");
        let promoted = runtime
            .import_promoted_prefix(&hashes_a, &alloc.missing_hashes, &alloc.new_block_ids)?
            .expect("promoted pure prefix");
        assert!(promoted.checkpoint.is_none());
        assert_eq!(promoted.promoted_blocks, 2);
        kv_mgr.commit_l2_promotion_blocks(alloc);

        let hit = kv_mgr.get_computed_blocks(&hashes_a, tokens_a.len());
        assert_eq!(hit.num_computed_tokens, 2 * BLOCK_SIZE);
        let kv_guard = cache_engine.get_kv_cache();
        let got_b0 = kv_guard[0]
            .0
            .narrow(0, hit.block_ids[0], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got_b1 = kv_guard[0]
            .0
            .narrow(0, hit.block_ids[1], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(got_b0, exp_b0);
        assert_eq!(got_b1, exp_b1);
        Ok(())
    }

    #[test]
    fn pinned_prefix_survives_lru_eviction() {
        const BLOCK_BYTES: usize = 100;
        let layout = test_kv_layout(BLOCK_BYTES);
        let mut l2 = L2PrefixCache::new_inner(200, false);

        let p1 = vec![BlockHash::new(1)];
        let p2 = vec![BlockHash::new(2)];
        let p3 = vec![BlockHash::new(3)];

        assert!(l2.insert_prefix(p1.clone(), vec![dummy_block(p1[0], 1, &layout)], None));
        l2.pin_prefix(&p1);
        assert!(l2.insert_prefix(p2.clone(), vec![dummy_block(p2[0], 2, &layout)], None));
        assert!(l2.insert_prefix(p3.clone(), vec![dummy_block(p3[0], 3, &layout)], None));

        assert_eq!(l2.peek_longest_prefix(&p1, 1, false, false), Some(1));
        assert_eq!(l2.peek_longest_prefix(&p2, 1, false, false), None);
        assert_eq!(l2.peek_longest_prefix(&p3, 1, false, false), Some(1));

        l2.unpin_prefix(&p1);
        assert!(l2.evict_lru_entry());
        assert_eq!(l2.peek_longest_prefix(&p1, 1, false, false), None);
    }

    #[test]
    fn pure_prefixes_dedup_and_hash_to_block_multiblock() -> Result<()> {
        let model_cfg = ModelConfigMetadata {
            max_seq_len: 128,
            num_layers: 1,
            hidden_size: 32,
            num_kv_heads: 2,
            num_attn_heads: 2,
            sliding_window: None,
            k_head_dim: 8,
            v_head_dim: 8,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let cache_cfg = CacheConfig {
            block_size: 8,
            num_gpu_blocks: 6,
            cache_type: PagedCacheType::Native,
            kv_cache_group_ids: vec![0],
        };
        let cache_engine = Arc::new(CacheEngine::new(
            &model_cfg,
            &cache_cfg,
            DType::F32,
            &Device::Cpu,
            vec![None],
        )?);
        let runtime = PagedL2Runtime::new(
            L2PrefixCache::new_inner(64 * BYTES_PER_MIB, false),
            PagedL2Io {
                kv_source: PagedL2KvSource::Direct(cache_engine),
                aux_store: None,
                primary_device: Device::Cpu,
                is_hybrid: false,
            },
        )
        .expect("L2 enabled");

        let h1 = BlockHash::new(11);
        let h2 = BlockHash::new(22);
        runtime.record_pure_prefix(&[h1]);
        runtime.record_pure_prefix(&[h1, h2]);
        {
            let pure = runtime.pure_prefixes.lock().unwrap();
            assert_eq!(pure.len(), 1);
            assert!(pure.contains_key(&h2));
        }
        runtime.record_pure_prefix(&[h1]);
        {
            let pure = runtime.pure_prefixes.lock().unwrap();
            assert_eq!(pure.len(), 1);
            assert!(!pure.contains_key(&h1));
        }

        runtime.record_cached_block(h1, 1);
        runtime.record_cached_block(h1, 3);
        runtime.remove_cached_block(h1, 1);
        assert_eq!(runtime.longest_exportable_prefix_len(&[h1]), 1);
        runtime.remove_cached_block(h1, 3);
        assert_eq!(runtime.longest_exportable_prefix_len(&[h1]), 0);
        Ok(())
    }
}
