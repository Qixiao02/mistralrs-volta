//! Active-decode Host-RAM KV tier for Qwen3.8 QSA (`MISTRALRS_V100_QSA_HOST_KV=1`):
//! keeps block_keys in HBM while storing I8G64 K+V in /dev/shm-deduped host slabs with
//! per-layer pool-granular HBM LRU caching, TP4 NVLink multicast, async prefetch, and
//! optional Rayon CPU sparse attention.

use std::collections::{HashMap, VecDeque};
#[cfg(all(feature = "v100", unix))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use half::f16;
use rayon::prelude::*;

pub const HOST_KV_ENV: &str = "MISTRALRS_V100_QSA_HOST_KV";
pub const HOST_CACHE_MIB_ENV: &str = "MISTRALRS_V100_QSA_HOST_CACHE_MIB";
pub const HOST_MAX_TOKENS_ENV: &str = "MISTRALRS_V100_QSA_HOST_MAX_TOKENS";
pub const CPU_ATTN_ENV: &str = "MISTRALRS_V100_QSA_CPU_ATTN";
pub const SHM_DEDUP_ENV: &str = "MISTRALRS_V100_QSA_HOST_SHM_DEDUP";
pub const NVLINK_MCAST_ENV: &str = "MISTRALRS_V100_QSA_HOST_MCAST";

pub const DEFAULT_HOST_CACHE_MIB: usize = 1536;
pub const MIN_HOST_CACHE_MIB: usize = 64;
pub const MAX_HOST_CACHE_MIB: usize = 8192;
pub const AUTO_MIN_HOST_CACHE_MIB: usize = 512;
pub const AUTO_MAX_HOST_CACHE_MIB: usize = 2560;
pub const AUTO_CACHE_HEADROOM_MIB: usize = 2816;
const AUTO_CACHE_TIGHT_HEADROOM_MIB: usize = 1536;
pub const AUTO_CACHE_ALIGN_MIB: usize = 64;
pub const DEFAULT_MAX_HOST_TOKENS: usize = 8 * 1024 * 1024;
pub const MAX_HOST_TOKENS_CAP: usize = 16 * 1024 * 1024;

pub const COLD_HEAD_DIM: usize = 256;
pub const COLD_I8_GROUP_SIZE: usize = 64;
pub const COLD_I8_GROUPS: usize = COLD_HEAD_DIM / COLD_I8_GROUP_SIZE;
pub const COLD_I8_SCALE_OFFSET: usize = COLD_HEAD_DIM;
pub const COLD_I8_ROW_BYTES: usize = COLD_HEAD_DIM + COLD_I8_GROUPS * size_of::<f16>();
pub const COLD_POOL_TOKENS: usize = 4;
pub const COLD_POOL_HALF_BYTES: usize = COLD_POOL_TOKENS * COLD_I8_ROW_BYTES;
pub const COLD_POOL_KV_BYTES: usize = 2 * COLD_POOL_HALF_BYTES;
pub const COLD_PAGE_TOKENS: usize = 32;
pub const COLD_POOLS_PER_PAGE: usize = COLD_PAGE_TOKENS / COLD_POOL_TOKENS;
// 2048 pages per slab = 34.6 MiB per layer per KV head for lazy host growth.
pub const COLD_SLAB_PAGES: usize = 2048;

const QUANT_MAX: f32 = 127.0;
const MIN_SCALE: f32 = 5.960_464_5e-8;
const MIB_BYTES: usize = 1 << 20;
const BLOCK_KEY_F16_BYTES_PER_TOK: usize = 64;
const BLOCK_KEY_I8_BYTES_PER_TOK: usize = 34;
const LRU_NONE: u32 = u32::MAX;
const EMPTY_POOL_KEY: u64 = u64::MAX;
#[cfg(all(feature = "v100", unix))]
const SHM_PAGE_BYTES: usize = 4096;
#[cfg(all(feature = "v100", unix))]
const SHM_SPIN_BEFORE_YIELD: u32 = 4096;
const STAGE_MAX_POOLS: usize = 16_384;
#[cfg(feature = "v100")]
const PACK_STAGE_INIT_TOKENS: usize = 4096;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_RING_SLOTS: usize = 2;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_SHM_HEADER_BYTES: usize = 1024;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_TAG_STRIDE: usize = 64;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_AGREE_BASE: usize = 256;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_AGREE_SLOT_STRIDE: usize = 128;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MCAST_GATHER_ALIGN: usize = 16;
const FNV64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;
const LAST_PREFETCH_CAP_POOLS: usize = STAGE_MAX_POOLS;
const LAST_PREFETCH_PER_OWNER_CAP: usize = 1024;
const MAX_SUB_BATCH_ROWS: usize = 128;

const _: () = assert!(COLD_I8_ROW_BYTES == 264);
const _: () = assert!(COLD_POOL_HALF_BYTES == 1056);
const _: () = assert!(COLD_POOL_KV_BYTES == 2112);
const _: () = assert!(COLD_POOL_KV_BYTES.is_multiple_of(16));
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const _: () = assert!(
    MCAST_AGREE_BASE + 2 * MCAST_RING_SLOTS * MCAST_AGREE_SLOT_STRIDE <= MCAST_SHM_HEADER_BYTES
);

/// Deterministic FNV-1a 64-bit hash over ordered missed pool keys for TP4 multicast agreement.
pub fn hash_miss_pool_keys(misses: &[(u64, u32)]) -> u64 {
    let mut h = FNV64_OFFSET_BASIS;
    for &(key, _) in misses {
        for b in key.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV64_PRIME);
        }
    }
    h
}

/// Returns true iff both ranks in a KV-head pair have identical non-empty ordered miss lists.
#[inline]
pub fn should_use_mcast(my_count: u64, my_hash: u64, peer_count: u64, peer_hash: u64) -> bool {
    my_count > 0 && my_count == peer_count && my_hash == peer_hash
}

fn parse_opt_in(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    s == "1"
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("yes")
}

fn parse_default_on(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(s == "0"
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdQsaConfig {
    pub host_kv: bool,
    pub cache_mib: usize,
    pub cache_mib_auto: bool,
    pub max_host_tokens: usize,
    pub cpu_attn: bool,
    pub shm_dedup: bool,
    pub nvlink_mcast: bool,
}

impl ColdQsaConfig {
    pub fn parse(
        host_kv_raw: Option<&str>,
        cache_mib_raw: Option<&str>,
        max_tokens_raw: Option<&str>,
        cpu_attn_raw: Option<&str>,
        shm_dedup_raw: Option<&str>,
        mcast_raw: Option<&str>,
    ) -> Self {
        let host_kv = parse_opt_in(host_kv_raw);
        let trimmed_cache = cache_mib_raw.map(str::trim).filter(|s| !s.is_empty());
        let (cache_mib, cache_mib_auto) = match trimmed_cache {
            None => (DEFAULT_HOST_CACHE_MIB, true),
            Some(s) if s.eq_ignore_ascii_case("auto") => (DEFAULT_HOST_CACHE_MIB, true),
            Some(s) => match s.parse::<usize>() {
                Ok(n) => (n.clamp(MIN_HOST_CACHE_MIB, MAX_HOST_CACHE_MIB), false),
                Err(_) => (DEFAULT_HOST_CACHE_MIB, true),
            },
        };
        let max_host_tokens = max_tokens_raw
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= COLD_PAGE_TOKENS)
            .unwrap_or(DEFAULT_MAX_HOST_TOKENS)
            .min(MAX_HOST_TOKENS_CAP);
        let cpu_attn = parse_opt_in(cpu_attn_raw);
        let shm_dedup = parse_default_on(shm_dedup_raw);
        let nvlink_mcast = parse_default_on(mcast_raw);
        Self {
            host_kv,
            cache_mib,
            cache_mib_auto,
            max_host_tokens,
            cpu_attn,
            shm_dedup,
            nvlink_mcast,
        }
    }

    pub fn from_env() -> Self {
        static CACHED: OnceLock<ColdQsaConfig> = OnceLock::new();
        *CACHED.get_or_init(|| {
            Self::parse(
                std::env::var(HOST_KV_ENV).ok().as_deref(),
                std::env::var(HOST_CACHE_MIB_ENV).ok().as_deref(),
                std::env::var(HOST_MAX_TOKENS_ENV).ok().as_deref(),
                std::env::var(CPU_ATTN_ENV).ok().as_deref(),
                std::env::var(SHM_DEDUP_ENV).ok().as_deref(),
                std::env::var(NVLINK_MCAST_ENV).ok().as_deref(),
            )
        })
    }

    pub fn layer_cache_slots(self, num_qsa_layers: usize, local_kv_heads: usize) -> usize {
        let layers = num_qsa_layers.max(1);
        let heads = local_kv_heads.max(1);
        let bytes_per_layer = (self.cache_mib * MIB_BYTES) / layers;
        let bytes_per_slot = heads * COLD_POOL_KV_BYTES;
        (bytes_per_layer / bytes_per_slot).max(1)
    }

    pub fn capacity_pages(self, block_size: usize) -> usize {
        self.max_host_tokens.div_ceil(block_size.max(1))
    }
}

pub fn host_kv_enabled() -> bool {
    ColdQsaConfig::from_env().host_kv
}

pub fn cpu_attn_enabled() -> bool {
    let cfg = ColdQsaConfig::from_env();
    cfg.host_kv && cfg.cpu_attn
}

pub fn cache_reserve_bytes() -> usize {
    let cfg = ColdQsaConfig::from_env();
    if cfg.host_kv {
        cfg.cache_mib * MIB_BYTES
    } else {
        0
    }
}

pub fn effective_gpu_kv_bytes_per_token(
    num_qsa_layers: usize,
    block_keys_bytes_per_tok_layer: usize,
) -> usize {
    num_qsa_layers.saturating_mul(block_keys_bytes_per_tok_layer)
}

/// Computes a VRAM-safe per-rank HBM LRU cache size in MiB from post-load free VRAM.
pub fn resolve_auto_cache_mib(
    min_free_bytes: u64,
    num_qsa_layers: usize,
    max_host_tokens: usize,
    index_i8: bool,
) -> usize {
    let free_mib = usize::try_from(min_free_bytes / (MIB_BYTES as u64)).unwrap_or(usize::MAX);
    let bk_bytes_per_tok = if index_i8 {
        BLOCK_KEY_I8_BYTES_PER_TOK
    } else {
        BLOCK_KEY_F16_BYTES_PER_TOK
    };
    let bk_bytes = effective_gpu_kv_bytes_per_token(num_qsa_layers, bk_bytes_per_tok)
        .saturating_mul(max_host_tokens);
    let bk_mib = bk_bytes.div_ceil(MIB_BYTES);
    let normal_budget = free_mib.saturating_sub(bk_mib.saturating_add(AUTO_CACHE_HEADROOM_MIB));
    let target_mib = if normal_budget >= AUTO_MIN_HOST_CACHE_MIB {
        normal_budget.min(AUTO_MAX_HOST_CACHE_MIB)
    } else {
        let tight_cap =
            free_mib.saturating_sub(bk_mib.saturating_add(AUTO_CACHE_TIGHT_HEADROOM_MIB));
        tight_cap.min(AUTO_MIN_HOST_CACHE_MIB)
    };
    let aligned = (target_mib / AUTO_CACHE_ALIGN_MIB) * AUTO_CACHE_ALIGN_MIB;
    aligned.max(MIN_HOST_CACHE_MIB)
}

/// Bounds rows per sparse-attention sub-batch so unique pools fit inside the layer HBM LRU.
#[inline]
pub fn sub_batch_rows(cache_slots: usize, topk: usize) -> usize {
    (cache_slots / topk.max(1)).clamp(1, MAX_SUB_BATCH_ROWS)
}

/// Deduplicates one owner's recorded pool keys and bounds per-owner prefetch fanout.
pub fn dedup_owner_pools(pools: &mut Vec<u64>) {
    pools.sort_unstable();
    pools.dedup();
    pools.truncate(LAST_PREFETCH_PER_OWNER_CAP);
}

/// Collects step t-1 pool keys across all active owners within the single-stage prefetch budget.
pub fn collect_prefetch_pools(
    active_owners: &[u64],
    last_pools_by_owner: &HashMap<u64, Vec<u64>>,
    pad_owner: u64,
) -> Vec<u64> {
    let mut predicted = Vec::new();
    for &owner in active_owners {
        if owner == pad_owner {
            continue;
        }
        if let Some(pools) = last_pools_by_owner.get(&owner) {
            let rem = LAST_PREFETCH_CAP_POOLS.saturating_sub(predicted.len());
            if rem == 0 {
                break;
            }
            let take = pools.len().min(rem);
            predicted.extend_from_slice(&pools[..take]);
        }
    }
    predicted
}

/// Maps a TP rank to its unique KV-head group and NVLink multicast partner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvHeadDedupPlan {
    pub rank: usize,
    pub world_size: usize,
    pub kv_group: usize,
    pub replicas_per_kv: usize,
    pub is_kv_leader: bool,
    pub leader_rank: usize,
    pub partner_rank: Option<usize>,
}

impl KvHeadDedupPlan {
    pub fn for_rank(rank: usize, world_size: usize, total_kv_heads: usize) -> Self {
        let world = world_size.max(1);
        let r = rank.min(world - 1);
        let heads = total_kv_heads.max(1);
        if world <= heads || !world.is_multiple_of(heads) {
            return Self {
                rank: r,
                world_size: world,
                kv_group: r,
                replicas_per_kv: 1,
                is_kv_leader: true,
                leader_rank: r,
                partner_rank: None,
            };
        }
        let replicas = world / heads;
        let kv_group = r / replicas;
        let leader_rank = kv_group * replicas;
        let is_kv_leader = r == leader_rank;
        // Pairwise NVLink multicast applies directly when replicas == 2 (TP4 with 2 KV heads).
        let partner_rank = (replicas == 2).then_some(r ^ 1);
        Self {
            rank: r,
            world_size: world,
            kv_group,
            replicas_per_kv: replicas,
            is_kv_leader,
            leader_rank,
            partner_rank,
        }
    }
}

#[inline]
pub fn encode_i8g64_row(row: &[f16; COLD_HEAD_DIM]) -> [u8; COLD_I8_ROW_BYTES] {
    let mut out = [0u8; COLD_I8_ROW_BYTES];
    for group in 0..COLD_I8_GROUPS {
        let start = group * COLD_I8_GROUP_SIZE;
        let values = &row[start..start + COLD_I8_GROUP_SIZE];
        let amax = values
            .iter()
            .map(|x| x.to_f32().abs())
            .fold(0.0f32, f32::max);
        let scale = f16::from_f32((amax / QUANT_MAX).max(MIN_SCALE));
        let scale_f = scale.to_f32();
        let off = COLD_I8_SCALE_OFFSET + group * size_of::<f16>();
        out[off..off + size_of::<f16>()].copy_from_slice(&scale.to_bits().to_ne_bytes());
        for (idx, val) in values.iter().enumerate() {
            let q = (val.to_f32() / scale_f)
                .round_ties_even()
                .clamp(-QUANT_MAX, QUANT_MAX) as i8;
            out[start + idx] = q as u8;
        }
    }
    out
}

#[inline]
pub fn decode_i8g64_row_into(row: &[u8], out: &mut [f32; COLD_HEAD_DIM]) {
    debug_assert!(row.len() >= COLD_I8_ROW_BYTES);
    for group in 0..COLD_I8_GROUPS {
        let off = COLD_I8_SCALE_OFFSET + group * size_of::<f16>();
        let scale = f16::from_bits(u16::from_ne_bytes([row[off], row[off + 1]])).to_f32();
        let start = group * COLD_I8_GROUP_SIZE;
        for i in 0..COLD_I8_GROUP_SIZE {
            out[start + i] = (row[start + i] as i8 as f32) * scale;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolLruStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetches: u64,
    pub evictions: u64,
}

/// Deterministic O(1) intrusive LRU cache mapping pool_key -> HBM cache slot.
pub struct PoolLruCache {
    capacity: usize,
    map: HashMap<u64, u32>,
    slot_key: Vec<u64>,
    slot_step: Vec<u64>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    free_list: VecDeque<u32>,
    step_epoch: u64,
    stats: PoolLruStats,
}

impl PoolLruCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut free_list = VecDeque::with_capacity(cap);
        for slot in 0..cap {
            free_list.push_back(slot as u32);
        }
        Self {
            capacity: cap,
            map: HashMap::with_capacity(cap),
            slot_key: vec![EMPTY_POOL_KEY; cap],
            slot_step: vec![0u64; cap],
            prev: vec![LRU_NONE; cap],
            next: vec![LRU_NONE; cap],
            head: LRU_NONE,
            tail: LRU_NONE,
            free_list,
            step_epoch: 0,
            stats: PoolLruStats::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn stats(&self) -> PoolLruStats {
        self.stats
    }

    pub fn lookup(&self, pool_key: u64) -> Option<u32> {
        self.map.get(&pool_key).copied()
    }

    fn unlink(&mut self, slot: u32) {
        let s = slot as usize;
        let p = self.prev[s];
        let n = self.next[s];
        if p != LRU_NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != LRU_NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[s] = LRU_NONE;
        self.next[s] = LRU_NONE;
    }

    fn push_front(&mut self, slot: u32) {
        let s = slot as usize;
        self.prev[s] = LRU_NONE;
        self.next[s] = self.head;
        if self.head != LRU_NONE {
            self.prev[self.head as usize] = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    fn touch(&mut self, slot: u32, epoch: u64) {
        self.slot_step[slot as usize] = epoch;
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
    }

    fn pop_evictable_slot(&mut self, protected_epoch: u64) -> Option<u32> {
        if let Some(slot) = self.free_list.pop_front() {
            return Some(slot);
        }
        let mut cur = self.tail;
        while cur != LRU_NONE {
            if self.slot_step[cur as usize] < protected_epoch {
                let old_key = self.slot_key[cur as usize];
                self.unlink(cur);
                if old_key != EMPTY_POOL_KEY {
                    self.map.remove(&old_key);
                    self.slot_key[cur as usize] = EMPTY_POOL_KEY;
                    self.stats.evictions += 1;
                }
                return Some(cur);
            }
            cur = self.prev[cur as usize];
        }
        None
    }

    /// Resolves a flattened batch of pool keys (`u64::MAX` for padding) into HBM cache slots,
    /// returning `(remapped_slots, unique_misses)` where misses are deduplicated in encounter order.
    pub fn resolve_batch(&mut self, pool_keys: &[u64]) -> (Vec<i32>, Vec<(u64, u32)>) {
        self.step_epoch = self.step_epoch.wrapping_add(1).max(1);
        let epoch = self.step_epoch;
        let mut remapped = vec![-1i32; pool_keys.len()];
        let mut misses: Vec<(u64, u32)> = Vec::new();

        // Pass 1 pins every hit in this step so Pass 2 never evicts an active pool.
        for (i, &key) in pool_keys.iter().enumerate() {
            if key == EMPTY_POOL_KEY {
                continue;
            }
            if let Some(&slot) = self.map.get(&key) {
                self.touch(slot, epoch);
                remapped[i] = slot as i32;
                self.stats.hits += 1;
            }
        }

        // Pass 2 allocates deterministic LRU slots for unique misses.
        for (i, &key) in pool_keys.iter().enumerate() {
            if key == EMPTY_POOL_KEY || remapped[i] >= 0 {
                continue;
            }
            if let Some(&slot) = self.map.get(&key) {
                self.touch(slot, epoch);
                remapped[i] = slot as i32;
                continue;
            }
            if let Some(slot) = self.pop_evictable_slot(epoch) {
                self.slot_key[slot as usize] = key;
                self.slot_step[slot as usize] = epoch;
                self.push_front(slot);
                self.map.insert(key, slot);
                remapped[i] = slot as i32;
                misses.push((key, slot));
                self.stats.misses += 1;
            }
        }

        (remapped, misses)
    }

    /// Plans an async prefetch for predicted `pool_keys`, returning only missing `(pool_key, slot)` pairs.
    pub fn plan_prefetch(&mut self, pool_keys: &[u64], max_pools: usize) -> Vec<(u64, u32)> {
        self.step_epoch = self.step_epoch.wrapping_add(1).max(1);
        let epoch = self.step_epoch;
        let mut to_fetch = Vec::new();
        for &key in pool_keys {
            if key == EMPTY_POOL_KEY {
                continue;
            }
            if let Some(&slot) = self.map.get(&key) {
                self.touch(slot, epoch);
                continue;
            }
            if to_fetch.len() >= max_pools {
                break;
            }
            if let Some(slot) = self.pop_evictable_slot(epoch) {
                self.slot_key[slot as usize] = key;
                self.slot_step[slot as usize] = epoch;
                self.push_front(slot);
                self.map.insert(key, slot);
                to_fetch.push((key, slot));
                self.stats.prefetches += 1;
            } else {
                break;
            }
        }
        to_fetch
    }

    /// Invalidates all pools belonging to `phys_page` (e.g. when a page is overwritten or freed).
    pub fn invalidate_page(&mut self, phys_page: usize, pools_per_page: usize) {
        let base = (phys_page as u64) * (pools_per_page as u64);
        for sub in 0..pools_per_page as u64 {
            let key = base + sub;
            if let Some(slot) = self.map.remove(&key) {
                self.unlink(slot);
                self.slot_key[slot as usize] = EMPTY_POOL_KEY;
                self.slot_step[slot as usize] = 0;
                self.free_list.push_back(slot);
            }
        }
    }

    pub fn invalidate_pool(&mut self, pool_key: u64) {
        if let Some(slot) = self.map.remove(&pool_key) {
            self.unlink(slot);
            self.slot_key[slot as usize] = EMPTY_POOL_KEY;
            self.slot_step[slot as usize] = 0;
            self.free_list.push_back(slot);
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.slot_key.fill(EMPTY_POOL_KEY);
        self.slot_step.fill(0);
        self.prev.fill(LRU_NONE);
        self.next.fill(LRU_NONE);
        self.head = LRU_NONE;
        self.tail = LRU_NONE;
        self.free_list.clear();
        for slot in 0..self.capacity {
            self.free_list.push_back(slot as u32);
        }
    }
}

enum HostSlab {
    Heap(Vec<u8>),
    #[cfg(all(feature = "v100", unix))]
    Shm {
        ptr: *mut u8,
        len: usize,
        unlink_path: Option<std::ffi::CString>,
    },
}

unsafe impl Send for HostSlab {}
unsafe impl Sync for HostSlab {}

impl HostSlab {
    fn alloc_heap(len: usize) -> Self {
        Self::Heap(vec![0u8; len])
    }

    #[cfg(all(feature = "v100", unix))]
    fn create_shm(name: &str, len: usize, is_leader: bool) -> std::io::Result<Self> {
        let path = format!("/dev/shm/{name}");
        let c_path = std::ffi::CString::new(path)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "bad shm name"))?;
        let (fd, prot) = if is_leader {
            let fd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = libc::close(fd);
                    let _ = libc::unlink(c_path.as_ptr());
                }
                return Err(err);
            }
            (fd, libc::PROT_READ | libc::PROT_WRITE)
        } else {
            let mut fd = -1;
            for _ in 0..SHM_SPIN_BEFORE_YIELD {
                fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
                if fd >= 0 {
                    break;
                }
                std::thread::yield_now();
            }
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            (fd, libc::PROT_READ)
        };
        let ptr = unsafe { libc::mmap(core::ptr::null_mut(), len, prot, libc::MAP_SHARED, fd, 0) };
        unsafe {
            let _ = libc::close(fd);
        }
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            if is_leader {
                unsafe {
                    let _ = libc::unlink(c_path.as_ptr());
                }
            }
            return Err(err);
        }
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
        }
        if is_leader {
            for off in (0..len).step_by(SHM_PAGE_BYTES) {
                unsafe {
                    let b = std::sync::atomic::AtomicU8::from_ptr(ptr.cast::<u8>().add(off));
                    b.fetch_or(0, Ordering::Relaxed);
                }
            }
        }
        Ok(Self::Shm {
            ptr: ptr.cast::<u8>(),
            len,
            unlink_path: is_leader.then_some(c_path),
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v.as_slice(),
            #[cfg(all(feature = "v100", unix))]
            Self::Shm { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Heap(v) => Some(v.as_mut_slice()),
            #[cfg(all(feature = "v100", unix))]
            Self::Shm {
                ptr,
                len,
                unlink_path,
            } => unlink_path
                .is_some()
                .then(|| unsafe { std::slice::from_raw_parts_mut(*ptr, *len) }),
        }
    }
}

impl Drop for HostSlab {
    fn drop(&mut self) {
        #[cfg(all(feature = "v100", unix))]
        if let Self::Shm {
            ptr,
            len,
            unlink_path,
        } = self
        {
            unsafe {
                let _ = libc::munmap((*ptr).cast(), *len);
            }
            if let Some(path) = unlink_path.take() {
                unsafe {
                    let _ = libc::unlink(path.as_ptr());
                }
            }
        }
    }
}

#[cfg(all(feature = "v100", unix))]
struct ShmArenaSync {
    ptr: *mut u8,
    unlink_path: Option<std::ffi::CString>,
}

#[cfg(all(feature = "v100", unix))]
unsafe impl Send for ShmArenaSync {}
#[cfg(all(feature = "v100", unix))]
unsafe impl Sync for ShmArenaSync {}

#[cfg(all(feature = "v100", unix))]
impl ShmArenaSync {
    fn open(name: &str, is_leader: bool) -> std::io::Result<Self> {
        let path = format!("/dev/shm/{name}");
        let c_path = std::ffi::CString::new(path)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "bad shm name"))?;
        let fd = if is_leader {
            let fd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if unsafe { libc::ftruncate(fd, SHM_PAGE_BYTES as libc::off_t) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = libc::close(fd);
                    let _ = libc::unlink(c_path.as_ptr());
                }
                return Err(err);
            }
            fd
        } else {
            let mut fd = -1;
            for _ in 0..SHM_SPIN_BEFORE_YIELD {
                fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
                if fd >= 0 {
                    break;
                }
                std::thread::yield_now();
            }
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            fd
        };
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                SHM_PAGE_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe {
            let _ = libc::close(fd);
        }
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            if is_leader {
                unsafe {
                    let _ = libc::unlink(c_path.as_ptr());
                }
            }
            return Err(err);
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            unlink_path: is_leader.then_some(c_path),
        })
    }

    #[inline]
    fn gen_atom(&self) -> &AtomicU64 {
        unsafe { AtomicU64::from_ptr(self.ptr.cast::<u64>()) }
    }

    fn publish_generation(&self, gen: u64) {
        self.gen_atom().store(gen, Ordering::Release);
    }

    fn wait_generation(&self, target: u64) {
        let mut spins = 0u32;
        while self.gen_atom().load(Ordering::Acquire) < target {
            spins = spins.wrapping_add(1);
            if spins >= SHM_SPIN_BEFORE_YIELD {
                spins = 0;
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

#[cfg(all(feature = "v100", unix))]
impl Drop for ShmArenaSync {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::munmap(self.ptr.cast(), SHM_PAGE_BYTES);
        }
        if let Some(path) = self.unlink_path.take() {
            unsafe {
                let _ = libc::unlink(path.as_ptr());
            }
        }
    }
}

/// Lazy-growing per-layer host arena holding interleaved I8G64 K+V 4-token pools (`2112 B` each).
pub struct HostQsaLayerArena {
    local_kv_heads: usize,
    pools_per_page: usize,
    slab_pages: usize,
    page_bytes: usize,
    slab_bytes: usize,
    slabs: Vec<HostSlab>,
    shm_prefix: Option<String>,
    is_writer: bool,
    write_gen: u64,
    #[cfg(all(feature = "v100", unix))]
    shm_sync: Option<ShmArenaSync>,
}

impl HostQsaLayerArena {
    pub fn new_heap(local_kv_heads: usize, block_size: usize, slab_pages: usize) -> Self {
        let pools_per_page = (block_size / COLD_POOL_TOKENS).max(1);
        let heads = local_kv_heads.max(1);
        let page_bytes = heads * pools_per_page * COLD_POOL_KV_BYTES;
        let sp = slab_pages.max(1);
        Self {
            local_kv_heads: heads,
            pools_per_page,
            slab_pages: sp,
            page_bytes,
            slab_bytes: sp * page_bytes,
            slabs: Vec::new(),
            shm_prefix: None,
            is_writer: true,
            write_gen: 0,
            #[cfg(all(feature = "v100", unix))]
            shm_sync: None,
        }
    }

    #[cfg(all(feature = "v100", unix))]
    fn from_shm_sync(
        prefix: String,
        sync: ShmArenaSync,
        local_kv_heads: usize,
        block_size: usize,
        slab_pages: usize,
        is_leader: bool,
    ) -> Self {
        let mut arena = Self::new_heap(local_kv_heads, block_size, slab_pages);
        arena.shm_prefix = Some(prefix);
        arena.is_writer = is_leader;
        arena.shm_sync = Some(sync);
        arena
    }

    pub fn pools_per_page(&self) -> usize {
        self.pools_per_page
    }

    pub fn local_kv_heads(&self) -> usize {
        self.local_kv_heads
    }

    pub fn allocated_pages(&self) -> usize {
        self.slabs.len() * self.slab_pages
    }

    pub fn allocated_bytes(&self) -> usize {
        self.slabs.len() * self.slab_bytes
    }

    pub fn ensure_page(&mut self, phys_page: usize) -> std::io::Result<()> {
        let need_slab = phys_page / self.slab_pages;
        while self.slabs.len() <= need_slab {
            #[cfg(all(feature = "v100", unix))]
            let idx = self.slabs.len();
            let slab = match &self.shm_prefix {
                #[cfg(all(feature = "v100", unix))]
                Some(prefix) => HostSlab::create_shm(
                    &format!("{prefix}_s{idx}"),
                    self.slab_bytes,
                    self.is_writer,
                )?,
                _ => HostSlab::alloc_heap(self.slab_bytes),
            };
            self.slabs.push(slab);
        }
        Ok(())
    }

    #[inline]
    fn pool_offset(&self, page_in_slab: usize, kv_head: usize, sub_pool: usize) -> usize {
        page_in_slab * self.page_bytes
            + (kv_head * self.pools_per_page + sub_pool) * COLD_POOL_KV_BYTES
    }

    /// Writes one packed I8G64 K+V token (`264 B` K + `264 B` V) into the arena (leader-only under shm dedup).
    pub fn write_packed_token(
        &mut self,
        phys_page: usize,
        kv_head: usize,
        tok_in_page: usize,
        k_row: &[u8],
        v_row: &[u8],
    ) -> std::io::Result<()> {
        debug_assert!(k_row.len() >= COLD_I8_ROW_BYTES && v_row.len() >= COLD_I8_ROW_BYTES);
        if !self.is_writer {
            return Ok(());
        }
        self.ensure_page(phys_page)?;
        let slab_idx = phys_page / self.slab_pages;
        let page_in_slab = phys_page % self.slab_pages;
        let sub_pool = tok_in_page / COLD_POOL_TOKENS;
        let tok_in_pool = tok_in_page % COLD_POOL_TOKENS;
        let base = self.pool_offset(page_in_slab, kv_head, sub_pool);
        let k_off = base + tok_in_pool * COLD_I8_ROW_BYTES;
        let v_off = base + COLD_POOL_HALF_BYTES + tok_in_pool * COLD_I8_ROW_BYTES;
        if let Some(buf) = self.slabs[slab_idx].as_mut_slice() {
            buf[k_off..k_off + COLD_I8_ROW_BYTES].copy_from_slice(&k_row[..COLD_I8_ROW_BYTES]);
            buf[v_off..v_off + COLD_I8_ROW_BYTES].copy_from_slice(&v_row[..COLD_I8_ROW_BYTES]);
        }
        Ok(())
    }

    pub fn publish_or_wait_write_fence(&mut self) {
        self.write_gen = self.write_gen.wrapping_add(1);
        #[cfg(all(feature = "v100", unix))]
        if let Some(sync) = &self.shm_sync {
            if self.is_writer {
                sync.publish_generation(self.write_gen);
            } else {
                sync.wait_generation(self.write_gen);
            }
        }
    }

    #[inline]
    pub fn pool_slice(&self, phys_page: usize, kv_head: usize, sub_pool: usize) -> Option<&[u8]> {
        let slab_idx = phys_page / self.slab_pages;
        let slab = self.slabs.get(slab_idx)?;
        let page_in_slab = phys_page % self.slab_pages;
        let off = self.pool_offset(page_in_slab, kv_head, sub_pool);
        Some(&slab.as_slice()[off..off + COLD_POOL_KV_BYTES])
    }

    pub fn copy_pool_all_heads(&mut self, pool_key: u64, dst: &mut [u8]) {
        let pools_per_page = self.pools_per_page as u64;
        let phys_page = (pool_key / pools_per_page) as usize;
        let sub_pool = (pool_key % pools_per_page) as usize;
        let need = self.local_kv_heads * COLD_POOL_KV_BYTES;
        debug_assert!(dst.len() >= need);
        let _ = self.ensure_page(phys_page);
        for h in 0..self.local_kv_heads {
            let out_slice = &mut dst[h * COLD_POOL_KV_BYTES..(h + 1) * COLD_POOL_KV_BYTES];
            if let Some(src) = self.pool_slice(phys_page, h, sub_pool) {
                out_slice.copy_from_slice(src);
            } else {
                out_slice.fill(0);
            }
        }
    }
}

/// Parameters for Rayon-parallel exact CPU sparse I8G64 attention over `HostQsaLayerArena`.
pub struct CpuSparseAttnArgs<'a> {
    pub q: &'a [f16],
    pub arena: &'a HostQsaLayerArena,
    pub block_tables: &'a [u32],
    pub max_pages_per_seq: usize,
    pub selected: &'a [i32],
    pub n_selected: &'a [i32],
    pub tok_seq: &'a [usize],
    pub tok_pos: &'a [Option<usize>],
    pub n_tokens: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub block_size: usize,
    pub topk: usize,
    pub scale: f32,
}

/// Exact Rayon-parallel CPU sparse I8G64 online-softmax attention (matches GPU kernel bit-semantics).
pub fn cpu_sparse_attention_i8g64(args: &CpuSparseAttnArgs<'_>) -> Vec<f16> {
    let n_tokens = args.n_tokens;
    let n_q_heads = args.n_q_heads;
    let n_kv_heads = args.n_kv_heads.max(1);
    let group = (n_q_heads / n_kv_heads).max(1);
    let pools_per_page = (args.block_size / COLD_POOL_TOKENS).max(1);
    let total_rows = n_tokens * n_q_heads;
    let mut out = vec![f16::ZERO; total_rows * COLD_HEAD_DIM];

    out.par_chunks_mut(COLD_HEAD_DIM)
        .enumerate()
        .for_each(|(q_row, dst_row)| {
            let tok = q_row / n_q_heads;
            let q_h = q_row % n_q_heads;
            let kv_h = q_h / group;
            let Some(pos) = args.tok_pos[tok] else {
                return;
            };
            let seq = args.tok_seq[tok];
            let tbl_base = seq * args.max_pages_per_seq;
            let q_slice = &args.q[q_row * COLD_HEAD_DIM..(q_row + 1) * COLD_HEAD_DIM];
            let mut q_f32 = [0.0f32; COLD_HEAD_DIM];
            for d in 0..COLD_HEAD_DIM {
                q_f32[d] = q_slice[d].to_f32() * args.scale;
            }

            let mut acc = [0.0f32; COLD_HEAD_DIM];
            let mut m = f32::NEG_INFINITY;
            let mut s = 0.0f32;
            let mut k_f32 = [0.0f32; COLD_HEAD_DIM];
            let mut v_f32 = [0.0f32; COLD_HEAD_DIM];

            let mut attend_pool = |pool_bytes: &[u8], count: usize| {
                for j in 0..count {
                    let k_off = j * COLD_I8_ROW_BYTES;
                    let v_off = COLD_POOL_HALF_BYTES + j * COLD_I8_ROW_BYTES;
                    decode_i8g64_row_into(
                        &pool_bytes[k_off..k_off + COLD_I8_ROW_BYTES],
                        &mut k_f32,
                    );
                    let mut dot = 0.0f32;
                    for d in 0..COLD_HEAD_DIM {
                        dot = q_f32[d].mul_add(k_f32[d], dot);
                    }
                    let m_new = m.max(dot);
                    let alpha = if m.is_finite() {
                        (m - m_new).exp()
                    } else {
                        0.0
                    };
                    let p = (dot - m_new).exp();
                    decode_i8g64_row_into(
                        &pool_bytes[v_off..v_off + COLD_I8_ROW_BYTES],
                        &mut v_f32,
                    );
                    s = s * alpha + p;
                    for d in 0..COLD_HEAD_DIM {
                        acc[d] = acc[d] * alpha + p * v_f32[d];
                    }
                    m = m_new;
                }
            };

            let n_sel = args.n_selected[tok].clamp(0, args.topk as i32) as usize;
            let sel_base = tok * args.topk;
            for j in 0..n_sel {
                let blk = args.selected[sel_base + j];
                if blk < 0 {
                    continue;
                }
                let blk_u = blk as usize;
                let logical_page = blk_u / pools_per_page;
                if logical_page >= args.max_pages_per_seq {
                    continue;
                }
                let phys_page = args.block_tables[tbl_base + logical_page] as usize;
                let sub_pool = blk_u % pools_per_page;
                if let Some(pool_bytes) = args.arena.pool_slice(phys_page, kv_h, sub_pool) {
                    attend_pool(pool_bytes, COLD_POOL_TOKENS);
                }
            }

            let tail_start = ((pos + 1) / COLD_POOL_TOKENS) * COLD_POOL_TOKENS;
            let tail_len = (pos + 1) - tail_start;
            if tail_len > 0 {
                let tail_blk = tail_start / COLD_POOL_TOKENS;
                let logical_page = tail_blk / pools_per_page;
                if logical_page < args.max_pages_per_seq {
                    let phys_page = args.block_tables[tbl_base + logical_page] as usize;
                    let sub_pool = tail_blk % pools_per_page;
                    if let Some(pool_bytes) = args.arena.pool_slice(phys_page, kv_h, sub_pool) {
                        attend_pool(pool_bytes, tail_len);
                    }
                }
            }

            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
            for d in 0..COLD_HEAD_DIM {
                dst_row[d] = f16::from_f32(acc[d] * inv_s);
            }
        });

    out
}

#[cfg(feature = "v100")]
mod gpu {
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaContext, DevicePtr};
    use candle_core::{DType, Device, Result, Storage, Tensor};

    use super::*;
    use crate::cuda::qwen4_exp::TokenLayout;

    #[repr(C)]
    struct ColdQsaAttnParams {
        q: *const c_void,
        lru_kv: *const u8,
        remapped_slots: *const i32,
        n_selected: *const i32,
        tail_kv: *const u8,
        tail_lens: *const i32,
        out: *mut c_void,
        part_acc: *mut f32,
        part_ml: *mut f32,
        n_tokens: i32,
        n_q_heads: i32,
        n_kv_heads: i32,
        topk: i32,
        cache_slots: i32,
        splits: i32,
        group: i32,
        slices: i32,
        scale: f32,
    }

    mod ffi {
        use core::ffi::c_void;

        use super::ColdQsaAttnParams;

        extern "C" {
            pub(super) fn mistralrs_v100_qsa_cold_splits(
                n_tokens: i32,
                n_q_heads: i32,
                n_kv_heads: i32,
                topk: i32,
            ) -> i32;
            pub(super) fn mistralrs_v100_qsa_cold_quantize_pack_i8g64(
                k: *const c_void,
                v: *const c_void,
                out: *mut u8,
                n_tokens: i32,
                n_kv_heads: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_qsa_cold_scatter_pools(
                staged: *const u8,
                dst_slots: *const i32,
                lru_kv: *mut u8,
                n_pools: i32,
                n_kv_heads: i32,
                cache_slots: i32,
                stream: i64,
            ) -> i32;
            pub(super) fn mistralrs_v100_qsa_cold_attn_i8g64(
                params: *const ColdQsaAttnParams,
                stream: i64,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_handle_bytes() -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_can_access_peer(
                dev: i32,
                peer: i32,
                can_access: *mut i32,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_alloc(
                bytes: usize,
                ptr_out: *mut *mut c_void,
                handle_out: *mut c_void,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_open(
                handle: *const c_void,
                ptr_out: *mut *mut c_void,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_close(ptr: *mut c_void, is_owner: i32)
                -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_event_handle_bytes() -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_event_create(
                ev_out: *mut *mut c_void,
                handle_out: *mut c_void,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_event_open(
                handle: *const c_void,
                ev_out: *mut *mut c_void,
            ) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_ipc_event_destroy(ev: *mut c_void) -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_event_record(ev: *mut c_void, stream: i64)
                -> i32;
            #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
            pub(super) fn mistralrs_v100_qsa_cold_stream_wait_event(
                stream: i64,
                ev: *mut c_void,
            ) -> i32;
        }
    }

    pub struct ColdQsaInit<'a> {
        pub num_qsa_layers: usize,
        pub total_kv_heads: usize,
        pub local_kv_heads: usize,
        pub head_dim: usize,
        pub block_size: usize,
        pub compress_ratio: usize,
        pub topk: usize,
        pub device: &'a Device,
        #[cfg(feature = "nccl")]
        pub comm: Option<&'a Arc<mistralrs_quant::Comm>>,
    }

    pub struct ColdQsaAttnCall<'a> {
        pub qsa_ordinal: usize,
        pub q: &'a Tensor,
        pub block_tables: &'a Tensor,
        pub kv_lens: &'a Tensor,
        pub selected: &'a Tensor,
        pub n_selected: &'a Tensor,
        pub layout: &'a TokenLayout,
        pub n_q_heads: usize,
        pub n_kv_heads: usize,
        pub block_size: usize,
        pub topk: usize,
        pub scale: f32,
        pub active_owners: &'a [u64],
    }

    struct PinnedHostBuf {
        ptr: *mut u8,
        bytes: usize,
        context: Arc<CudaContext>,
    }

    unsafe impl Send for PinnedHostBuf {}
    unsafe impl Sync for PinnedHostBuf {}

    impl PinnedHostBuf {
        fn alloc(bytes: usize, context: &Arc<CudaContext>) -> Result<Self> {
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let mut raw: *mut c_void = core::ptr::null_mut();
            // Portable pinned host buffer without DEVICEMAP avoids strict VT-d IOMMU faults.
            let st = unsafe {
                sys::cuMemHostAlloc(&mut raw, bytes.max(64), sys::CU_MEMHOSTALLOC_PORTABLE)
            };
            if st != sys::CUresult::CUDA_SUCCESS || raw.is_null() {
                candle_core::bail!("ColdQsaTier cuMemHostAlloc({bytes} B) failed: {st:?}");
            }
            unsafe {
                std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes.max(64));
            }
            Ok(Self {
                ptr: raw.cast::<u8>(),
                bytes: bytes.max(64),
                context: Arc::clone(context),
            })
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
        }
    }

    impl Drop for PinnedHostBuf {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr.cast());
            }
        }
    }

    fn create_high_priority_stream() -> Result<sys::CUstream> {
        let mut least = 0i32;
        let mut greatest = 0i32;
        let mut st: sys::CUstream = core::ptr::null_mut();
        let rc = unsafe {
            let pr = sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest);
            if pr == sys::CUresult::CUDA_SUCCESS && greatest != least {
                sys::cuStreamCreateWithPriority(
                    &mut st,
                    sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                    greatest,
                )
            } else {
                sys::cuStreamCreate(
                    &mut st,
                    sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                )
            }
        };
        if rc != sys::CUresult::CUDA_SUCCESS || st.is_null() {
            candle_core::bail!("ColdQsaTier stream create failed: {rc:?}");
        }
        Ok(st)
    }

    fn create_event() -> Result<sys::CUevent> {
        let mut ev: sys::CUevent = core::ptr::null_mut();
        let rc = unsafe {
            sys::cuEventCreate(
                &mut ev,
                sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        if rc != sys::CUresult::CUDA_SUCCESS || ev.is_null() {
            candle_core::bail!("ColdQsaTier event create failed: {rc:?}");
        }
        Ok(ev)
    }

    fn is_capturing(stream: sys::CUstream) -> bool {
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let rc = unsafe { sys::cuStreamIsCapturing(stream, &mut status) };
        rc == sys::CUresult::CUDA_SUCCESS
            && status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    }

    fn tensor_u8_ptr(t: &Tensor) -> Result<u64> {
        let (st, lay) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else {
            candle_core::bail!("ColdQsaTier expects CUDA tensor");
        };
        let stream = t.device().as_cuda_device()?.cuda_stream();
        let slice = cs.as_cuda_slice::<u8>()?;
        let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
        Ok(ptr)
    }

    fn tensor_i32_ptr(t: &Tensor) -> Result<u64> {
        let (st, lay) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else {
            candle_core::bail!("ColdQsaTier expects CUDA tensor");
        };
        let stream = t.device().as_cuda_device()?.cuda_stream();
        let slice = cs.as_cuda_slice::<i32>()?;
        let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
        Ok(ptr)
    }

    fn tensor_f16_ptr(t: &Tensor) -> Result<u64> {
        let (st, lay) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else {
            candle_core::bail!("ColdQsaTier expects CUDA tensor");
        };
        let stream = t.device().as_cuda_device()?.cuda_stream();
        let slice = cs.as_cuda_slice::<f16>()?;
        let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
        Ok(ptr)
    }

    fn tensor_f32_ptr(t: &Tensor) -> Result<u64> {
        let (st, lay) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else {
            candle_core::bail!("ColdQsaTier expects CUDA tensor");
        };
        let stream = t.device().as_cuda_device()?.cuda_stream();
        let slice = cs.as_cuda_slice::<f32>()?;
        let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
        Ok(ptr)
    }

    #[cfg(all(feature = "nccl", unix))]
    struct TpKvMulticast {
        is_leader: bool,
        own_stage_dev: *mut c_void,
        peer_stage_dev: *mut c_void,
        slot_bytes: usize,
        shm_ptr: *mut u8,
        unlink_path: Option<std::ffi::CString>,
        own_ev: [*mut c_void; MCAST_RING_SLOTS],
        peer_ev: [*mut c_void; MCAST_RING_SLOTS],
        seq: u64,
        agree_seq: u64,
        context: Arc<CudaContext>,
    }

    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Send for TpKvMulticast {}
    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Sync for TpKvMulticast {}

    #[cfg(all(feature = "nccl", unix))]
    impl TpKvMulticast {
        fn gather_records(
            comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
            device: &Device,
            record: &[u8],
        ) -> Result<Vec<Vec<u8>>> {
            let s = device.as_cuda_device()?.cuda_stream();
            let padded_len = record.len().next_multiple_of(MCAST_GATHER_ALIGN);
            let mut padded = vec![0u8; padded_len];
            padded[..record.len()].copy_from_slice(record);
            let send = s.clone_htod(&padded).map_err(candle_core::Error::wrap)?;
            let mut recv = s
                .alloc_zeros::<u8>(padded_len * comm.world_size())
                .map_err(candle_core::Error::wrap)?;
            comm.all_gather(&send, &mut recv)
                .map_err(|e| candle_core::Error::debug(e.0))?;
            let all = s.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
            Ok(all
                .chunks_exact(padded_len)
                .map(|c| c[..record.len()].to_vec())
                .collect())
        }

        fn cleanup_partial(
            own_ptr: *mut c_void,
            peer_ptr: *mut c_void,
            own_ev: [*mut c_void; MCAST_RING_SLOTS],
            peer_ev: [*mut c_void; MCAST_RING_SLOTS],
            shm_ptr: *mut u8,
            unlink_path: Option<std::ffi::CString>,
        ) {
            for ev in own_ev.into_iter().chain(peer_ev.into_iter()) {
                if !ev.is_null() {
                    unsafe {
                        let _ = ffi::mistralrs_v100_qsa_cold_ipc_event_destroy(ev);
                    }
                }
            }
            if !peer_ptr.is_null() {
                unsafe {
                    let _ = ffi::mistralrs_v100_qsa_cold_ipc_close(peer_ptr, 0);
                }
            }
            if !own_ptr.is_null() {
                unsafe {
                    let _ = ffi::mistralrs_v100_qsa_cold_ipc_close(own_ptr, 1);
                }
            }
            if !shm_ptr.is_null() {
                unsafe {
                    let _ = libc::munmap(shm_ptr.cast(), MCAST_SHM_HEADER_BYTES);
                }
            }
            if let Some(p) = unlink_path {
                unsafe {
                    let _ = libc::unlink(p.as_ptr());
                }
            }
        }

        fn try_new(
            comm: &Arc<mistralrs_quant::Comm>,
            dedup: KvHeadDedupPlan,
            slot_bytes: usize,
            device: &Device,
            context: &Arc<CudaContext>,
        ) -> Result<Option<Self>> {
            let Some(partner) = dedup.partner_rank else {
                return Ok(None);
            };
            let mistralrs_quant::Comm::Nccl(nccl) = comm.as_ref() else {
                return Ok(None);
            };
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let ordinal = context.ordinal() as i32;
            let ords = Self::gather_records(nccl.inner(), device, &ordinal.to_le_bytes())?;
            let peer_ord = i32::from_le_bytes(
                ords[partner][..4]
                    .try_into()
                    .unwrap_or((-1i32).to_le_bytes()),
            );
            let mut can = 0i32;
            let peer_ok = peer_ord >= 0
                && peer_ord != ordinal
                && unsafe {
                    ffi::mistralrs_v100_qsa_cold_can_access_peer(ordinal, peer_ord, &mut can)
                } == 0
                && can != 0;

            let mem_handle_bytes =
                unsafe { ffi::mistralrs_v100_qsa_cold_ipc_handle_bytes() } as usize;
            let ev_handle_bytes =
                unsafe { ffi::mistralrs_v100_qsa_cold_ipc_event_handle_bytes() } as usize;
            let ev_handles_total = MCAST_RING_SLOTS * ev_handle_bytes;
            let total_bytes = slot_bytes * MCAST_RING_SLOTS;
            let mut own_ptr: *mut c_void = core::ptr::null_mut();
            let mut own_ev = [core::ptr::null_mut(); MCAST_RING_SLOTS];
            let shm_name_cap = 64usize;
            let ev_off = 1 + mem_handle_bytes;
            let name_off = ev_off + ev_handles_total;
            let rec_len = name_off + shm_name_cap;
            let mut rec = vec![0u8; rec_len];
            let mut unlink_path: Option<std::ffi::CString> = None;
            let mut shm_ptr: *mut u8 = core::ptr::null_mut();

            if peer_ok {
                let st = unsafe {
                    ffi::mistralrs_v100_qsa_cold_ipc_alloc(
                        total_bytes,
                        &mut own_ptr,
                        rec[1..1 + mem_handle_bytes].as_mut_ptr().cast(),
                    )
                };
                let mut evs_ok = st == 0 && !own_ptr.is_null();
                if evs_ok {
                    for s in 0..MCAST_RING_SLOTS {
                        let off = ev_off + s * ev_handle_bytes;
                        let es = unsafe {
                            ffi::mistralrs_v100_qsa_cold_ipc_event_create(
                                &mut own_ev[s],
                                rec[off..off + ev_handle_bytes].as_mut_ptr().cast(),
                            )
                        };
                        if es != 0 || own_ev[s].is_null() {
                            evs_ok = false;
                            break;
                        }
                    }
                }
                if evs_ok {
                    if dedup.is_kv_leader {
                        static SEQ_ID: AtomicU64 = AtomicU64::new(1);
                        let id = SEQ_ID.fetch_add(1, Ordering::Relaxed);
                        let name = format!(
                            "mistralrs_qsa_mcast_{}_g{}_{}",
                            std::process::id(),
                            dedup.kv_group,
                            id
                        );
                        let path = format!("/dev/shm/{name}");
                        if name.len() < shm_name_cap {
                            if let Ok(c_path) = std::ffi::CString::new(path) {
                                let fd = unsafe {
                                    libc::open(
                                        c_path.as_ptr(),
                                        libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                                        0o600,
                                    )
                                };
                                if fd >= 0 {
                                    let trunc = unsafe {
                                        libc::ftruncate(fd, MCAST_SHM_HEADER_BYTES as libc::off_t)
                                    };
                                    let mapped = if trunc == 0 {
                                        unsafe {
                                            libc::mmap(
                                                core::ptr::null_mut(),
                                                MCAST_SHM_HEADER_BYTES,
                                                libc::PROT_READ | libc::PROT_WRITE,
                                                libc::MAP_SHARED,
                                                fd,
                                                0,
                                            )
                                        }
                                    } else {
                                        libc::MAP_FAILED
                                    };
                                    unsafe {
                                        let _ = libc::close(fd);
                                    }
                                    if mapped != libc::MAP_FAILED {
                                        shm_ptr = mapped.cast::<u8>();
                                        unlink_path = Some(c_path);
                                        let nb = name.as_bytes();
                                        rec[name_off..name_off + nb.len()].copy_from_slice(nb);
                                        rec[0] = 1;
                                    } else {
                                        unsafe {
                                            let _ = libc::unlink(c_path.as_ptr());
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        rec[0] = 1;
                    }
                }
            }

            let all = Self::gather_records(nccl.inner(), device, &rec)?;
            if !all.iter().all(|r| r[0] == 1) {
                Self::cleanup_partial(
                    own_ptr,
                    core::ptr::null_mut(),
                    own_ev,
                    [core::ptr::null_mut(); MCAST_RING_SLOTS],
                    shm_ptr,
                    unlink_path,
                );
                return Ok(None);
            }

            let mut peer_ptr: *mut c_void = core::ptr::null_mut();
            let mut peer_ev = [core::ptr::null_mut(); MCAST_RING_SLOTS];
            let mut opened = true;
            for s in 0..MCAST_RING_SLOTS {
                let off = ev_off + s * ev_handle_bytes;
                let es = unsafe {
                    ffi::mistralrs_v100_qsa_cold_ipc_event_open(
                        all[partner][off..off + ev_handle_bytes].as_ptr().cast(),
                        &mut peer_ev[s],
                    )
                };
                if es != 0 || peer_ev[s].is_null() {
                    opened = false;
                    break;
                }
            }
            if opened && dedup.is_kv_leader {
                let st = unsafe {
                    ffi::mistralrs_v100_qsa_cold_ipc_open(
                        all[partner][1..1 + mem_handle_bytes].as_ptr().cast(),
                        &mut peer_ptr,
                    )
                };
                if st != 0 || peer_ptr.is_null() {
                    opened = false;
                }
            } else if opened {
                let name_bytes = &all[partner][name_off..];
                let nul = name_bytes
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(name_bytes.len());
                if let Ok(name_str) = std::str::from_utf8(&name_bytes[..nul]) {
                    if let Ok(c_path) = std::ffi::CString::new(format!("/dev/shm/{name_str}")) {
                        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
                        if fd >= 0 {
                            let mapped = unsafe {
                                libc::mmap(
                                    core::ptr::null_mut(),
                                    MCAST_SHM_HEADER_BYTES,
                                    libc::PROT_READ | libc::PROT_WRITE,
                                    libc::MAP_SHARED,
                                    fd,
                                    0,
                                )
                            };
                            unsafe {
                                let _ = libc::close(fd);
                            }
                            if mapped != libc::MAP_FAILED {
                                shm_ptr = mapped.cast::<u8>();
                            } else {
                                opened = false;
                            }
                        } else {
                            opened = false;
                        }
                    } else {
                        opened = false;
                    }
                } else {
                    opened = false;
                }
            }

            let ack = Self::gather_records(nccl.inner(), device, &[u8::from(opened)])?;
            if ack.iter().any(|r| r[0] != 1) {
                Self::cleanup_partial(own_ptr, peer_ptr, own_ev, peer_ev, shm_ptr, unlink_path);
                return Ok(None);
            }

            Ok(Some(Self {
                is_leader: dedup.is_kv_leader,
                own_stage_dev: own_ptr,
                peer_stage_dev: peer_ptr,
                slot_bytes,
                shm_ptr,
                unlink_path,
                own_ev,
                peer_ev,
                seq: 0,
                agree_seq: 0,
                context: Arc::clone(context),
            }))
        }

        #[inline]
        fn flag(&self, which: usize, slot: usize) -> &AtomicU64 {
            let off = (which * MCAST_RING_SLOTS + slot) * MCAST_TAG_STRIDE;
            unsafe { AtomicU64::from_ptr(self.shm_ptr.add(off).cast::<u64>()) }
        }

        #[inline]
        fn agree_atom(&self, side: usize, slot: usize, field: usize) -> &AtomicU64 {
            let off = MCAST_AGREE_BASE
                + (side * MCAST_RING_SLOTS + slot) * MCAST_AGREE_SLOT_STRIDE
                + field * size_of::<u64>();
            unsafe { AtomicU64::from_ptr(self.shm_ptr.add(off).cast::<u64>()) }
        }

        fn wait_u64(atom: &AtomicU64, target: u64) {
            let mut spins = 0u32;
            while atom.load(Ordering::Acquire) < target {
                spins = spins.wrapping_add(1);
                if spins >= SHM_SPIN_BEFORE_YIELD {
                    spins = 0;
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }

        fn wait_flag(&self, which: usize, slot: usize, target: u64) {
            Self::wait_u64(self.flag(which, slot), target);
        }

        /// Two-way shm handshake verifying leader and follower have identical non-empty ordered misses;
        /// returns false on any 1-ULP tie-break divergence so both ranks cleanly fall back to local H2D.
        fn agree_misses(&mut self, misses: &[(u64, u32)]) -> bool {
            self.agree_seq += 1;
            let call_seq = self.agree_seq;
            let slot = (call_seq as usize) & (MCAST_RING_SLOTS - 1);
            let my_side = usize::from(!self.is_leader);
            let peer_side = my_side ^ 1;
            let my_count = misses.len() as u64;
            let my_hash = hash_miss_pool_keys(misses);
            self.agree_atom(my_side, slot, 1)
                .store(my_count, Ordering::Relaxed);
            self.agree_atom(my_side, slot, 2)
                .store(my_hash, Ordering::Relaxed);
            self.agree_atom(my_side, slot, 0)
                .store(call_seq, Ordering::Release);
            Self::wait_u64(self.agree_atom(peer_side, slot, 0), call_seq);
            let peer_count = self.agree_atom(peer_side, slot, 1).load(Ordering::Relaxed);
            let peer_hash = self.agree_atom(peer_side, slot, 2).load(Ordering::Relaxed);
            should_use_mcast(my_count, my_hash, peer_count, peer_hash)
        }

        /// Non-blocking forward-DAG staging: leader enqueues PCIe H2D + NVLink push + IPC event record
        /// without blocking CPU on GPU DMA; follower waits only for leader CPU enqueue then waits on GPU event.
        fn stage_pools(
            &mut self,
            host_src: *const u8,
            bytes: usize,
            copy_stream: sys::CUstream,
        ) -> Result<(u64, usize, u64)> {
            self.seq += 1;
            let seq = self.seq;
            let slot = (seq as usize) & (MCAST_RING_SLOTS - 1);
            let off = slot * self.slot_bytes;
            let own_slot_ptr = (self.own_stage_dev as u64) + off as u64;
            if self.is_leader {
                // Ensure follower has already enqueued own_ev[slot] for the prior occupant of this ring slot.
                if seq > MCAST_RING_SLOTS as u64 {
                    self.wait_flag(1, slot, seq - MCAST_RING_SLOTS as u64);
                    let w = unsafe {
                        ffi::mistralrs_v100_qsa_cold_stream_wait_event(
                            copy_stream as i64,
                            self.peer_ev[slot],
                        )
                    };
                    if w != 0 {
                        candle_core::bail!("ColdQsaTier leader IPC event wait failed: {w}");
                    }
                }
                let peer_slot_ptr = (self.peer_stage_dev as u64) + off as u64;
                unsafe {
                    let st = sys::cuMemcpyHtoDAsync_v2(
                        own_slot_ptr,
                        host_src.cast(),
                        bytes,
                        copy_stream,
                    );
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier leader H2D failed: {st:?}");
                    }
                    let st =
                        sys::cuMemcpyDtoDAsync_v2(peer_slot_ptr, own_slot_ptr, bytes, copy_stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier NVLink push failed: {st:?}");
                    }
                    let rec = ffi::mistralrs_v100_qsa_cold_event_record(
                        self.own_ev[slot],
                        copy_stream as i64,
                    );
                    if rec != 0 {
                        candle_core::bail!("ColdQsaTier leader IPC event record failed: {rec}");
                    }
                }
                self.flag(0, slot).store(seq, Ordering::Release);
                Ok((own_slot_ptr, slot, seq))
            } else {
                self.wait_flag(0, slot, seq);
                let w = unsafe {
                    ffi::mistralrs_v100_qsa_cold_stream_wait_event(
                        copy_stream as i64,
                        self.peer_ev[slot],
                    )
                };
                if w != 0 {
                    candle_core::bail!("ColdQsaTier follower IPC event wait failed: {w}");
                }
                Ok((own_slot_ptr, slot, seq))
            }
        }

        fn ack_follower_scatter(
            &self,
            slot: usize,
            seq: u64,
            copy_stream: sys::CUstream,
        ) -> Result<()> {
            if !self.is_leader {
                let rec = unsafe {
                    ffi::mistralrs_v100_qsa_cold_event_record(self.own_ev[slot], copy_stream as i64)
                };
                if rec != 0 {
                    candle_core::bail!("ColdQsaTier follower IPC event record failed: {rec}");
                }
                self.flag(1, slot).store(seq, Ordering::Release);
            }
            Ok(())
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    impl Drop for TpKvMulticast {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            Self::cleanup_partial(
                self.own_stage_dev,
                self.peer_stage_dev,
                self.own_ev,
                self.peer_ev,
                self.shm_ptr,
                self.unlink_path.take(),
            );
        }
    }

    struct ColdLayerState {
        arena: HostQsaLayerArena,
        lru: PoolLruCache,
        lru_kv_gpu: Tensor,
        ev_prefetch_done: sys::CUevent,
        prefetch_pending: bool,
        ev_attn_done: sys::CUevent,
        attn_in_flight: bool,
        context: Arc<CudaContext>,
        last_pools_by_owner: HashMap<u64, Vec<u64>>,
    }

    unsafe impl Send for ColdLayerState {}

    impl Drop for ColdLayerState {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            if !self.ev_prefetch_done.is_null() {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(self.ev_prefetch_done);
                }
            }
            if !self.ev_attn_done.is_null() {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(self.ev_attn_done);
                }
            }
        }
    }

    struct SharedScratch {
        pinned_stage: PinnedHostBuf,
        pinned_slots: PinnedHostBuf,
        pinned_pack: PinnedHostBuf,
        pinned_remapped: Option<PinnedHostBuf>,
        pinned_tail_kv: Option<PinnedHostBuf>,
        pinned_tail_lens: Option<PinnedHostBuf>,
        gpu_stage_kv: Tensor,
        gpu_stage_slots: Tensor,
        gpu_pack_buf: Option<Tensor>,
        gpu_remapped: Option<Tensor>,
        gpu_tail_kv: Option<Tensor>,
        gpu_tail_lens: Option<Tensor>,
        gpu_part_acc: Option<Tensor>,
        gpu_part_ml: Option<Tensor>,
        ev_stage_consumed: sys::CUevent,
        stage_in_flight: bool,
        ev_host_inputs_copied: sys::CUevent,
        host_inputs_in_flight: bool,
        ev_gpu_inputs_done: sys::CUevent,
        gpu_inputs_in_flight: bool,
        context: Arc<CudaContext>,
        #[cfg(all(feature = "nccl", unix))]
        mcast: Option<TpKvMulticast>,
    }

    unsafe impl Send for SharedScratch {}

    impl Drop for SharedScratch {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            if self.stage_in_flight && !self.ev_stage_consumed.is_null() {
                unsafe {
                    let _ = sys::cuEventSynchronize(self.ev_stage_consumed);
                }
            }
            if self.host_inputs_in_flight && !self.ev_host_inputs_copied.is_null() {
                unsafe {
                    let _ = sys::cuEventSynchronize(self.ev_host_inputs_copied);
                }
            }
            if self.gpu_inputs_in_flight && !self.ev_gpu_inputs_done.is_null() {
                unsafe {
                    let _ = sys::cuEventSynchronize(self.ev_gpu_inputs_done);
                }
            }
            for ev in [
                self.ev_stage_consumed,
                self.ev_host_inputs_copied,
                self.ev_gpu_inputs_done,
            ] {
                if !ev.is_null() {
                    unsafe {
                        let _ = sys::cuEventDestroy_v2(ev);
                    }
                }
            }
        }
    }

    fn upload_attn_inputs_async(
        scratch: &mut SharedScratch,
        remapped_dev: u64,
        remapped_bytes: usize,
        tail_h2d: Option<(u64, usize, u64, usize)>,
        compute_stream: sys::CUstream,
    ) -> Result<()> {
        let mut issued = false;
        let mut err: Option<candle_core::Error> = None;
        if remapped_bytes > 0 {
            issued = true;
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    remapped_dev,
                    scratch
                        .pinned_remapped
                        .as_ref()
                        .expect("pinned remapped")
                        .ptr
                        .cast(),
                    remapped_bytes,
                    compute_stream,
                )
            };
            if st != sys::CUresult::CUDA_SUCCESS {
                err = Some(candle_core::Error::msg(format!(
                    "ColdQsaTier remapped H2D failed: {st:?}"
                )));
            }
        }
        if let (None, Some((tail_kv_dev, tail_kv_bytes, tail_lens_dev, tail_lens_bytes))) =
            (&err, tail_h2d)
        {
            issued = true;
            let st_kv = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    tail_kv_dev,
                    scratch
                        .pinned_tail_kv
                        .as_ref()
                        .expect("pinned tail kv")
                        .ptr
                        .cast(),
                    tail_kv_bytes,
                    compute_stream,
                )
            };
            if st_kv != sys::CUresult::CUDA_SUCCESS {
                err = Some(candle_core::Error::msg(format!(
                    "ColdQsaTier tail_kv H2D failed: {st_kv:?}"
                )));
            } else {
                let st_len = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        tail_lens_dev,
                        scratch
                            .pinned_tail_lens
                            .as_ref()
                            .expect("pinned tail lens")
                            .ptr
                            .cast(),
                        tail_lens_bytes,
                        compute_stream,
                    )
                };
                if st_len != sys::CUresult::CUDA_SUCCESS {
                    err = Some(candle_core::Error::msg(format!(
                        "ColdQsaTier tail_lens H2D failed: {st_len:?}"
                    )));
                }
            }
        }
        if issued {
            let rec = unsafe { sys::cuEventRecord(scratch.ev_host_inputs_copied, compute_stream) };
            if rec == sys::CUresult::CUDA_SUCCESS {
                scratch.host_inputs_in_flight = true;
            }
            if let Some(e) = err {
                return Err(e);
            }
            if rec != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!("ColdQsaTier attn input H2D event record failed: {rec:?}");
            }
        } else if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    pub struct ColdQsaTier {
        config: ColdQsaConfig,
        #[allow(dead_code)]
        dedup: KvHeadDedupPlan,
        local_kv_heads: usize,
        #[allow(dead_code)]
        block_size: usize,
        compress_ratio: usize,
        #[allow(dead_code)]
        topk: usize,
        capacity_pages: usize,
        device: Device,
        context: Arc<CudaContext>,
        copy_stream: sys::CUstream,
        layers: Vec<Mutex<ColdLayerState>>,
        scratch: Mutex<SharedScratch>,
        logged_init: AtomicBool,
    }

    unsafe impl Send for ColdQsaTier {}
    unsafe impl Sync for ColdQsaTier {}

    impl Drop for ColdQsaTier {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            if !self.copy_stream.is_null() {
                unsafe {
                    let _ = result::stream::synchronize(self.copy_stream);
                    let _ = result::stream::destroy(self.copy_stream);
                }
            }
        }
    }

    impl ColdQsaTier {
        pub fn maybe_new(init: &ColdQsaInit<'_>) -> Result<Option<Arc<Self>>> {
            let mut config = ColdQsaConfig::from_env();
            if !config.host_kv || !init.device.is_cuda() || init.num_qsa_layers == 0 {
                return Ok(None);
            }
            if init.head_dim != COLD_HEAD_DIM || init.compress_ratio != COLD_POOL_TOKENS {
                tracing::warn!(
                    "[v100] ColdQsaTier skipped: requires head_dim={COLD_HEAD_DIM} ratio={COLD_POOL_TOKENS}, got {}/{}",
                    init.head_dim,
                    init.compress_ratio
                );
                return Ok(None);
            }
            let cuda = init.device.as_cuda_device()?;
            let context = cuda.cuda_stream().context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;

            #[cfg(feature = "nccl")]
            let (rank, world) = init.comm.map_or((0, 1), |c| (c.rank(), c.world_size()));
            #[cfg(not(feature = "nccl"))]
            let (rank, world) = (0, 1);
            let dedup = KvHeadDedupPlan::for_rank(rank, world, init.total_kv_heads);

            if config.cache_mib_auto && !config.cpu_attn {
                let mut free_bytes: usize = 0;
                let mut total_bytes: usize = 0;
                let mem_rc = unsafe { sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_bytes) };
                let local_free: u64 = if mem_rc == sys::CUresult::CUDA_SUCCESS {
                    free_bytes as u64
                } else {
                    0
                };
                // Sync minimum post-load free VRAM across TP ranks so every rank picks identical cache_slots.
                #[cfg(all(feature = "nccl", unix))]
                let min_free = if let Some(comm) = init.comm {
                    if let mistralrs_quant::Comm::Nccl(nccl) = comm.as_ref() {
                        let rec = local_free.to_le_bytes();
                        match TpKvMulticast::gather_records(nccl.inner(), init.device, &rec) {
                            Ok(all) => all
                                .iter()
                                .filter_map(|r| {
                                    <[u8; 8]>::try_from(r.as_slice())
                                        .ok()
                                        .map(u64::from_le_bytes)
                                })
                                .min()
                                .unwrap_or(local_free),
                            Err(_) => local_free,
                        }
                    } else {
                        local_free
                    }
                } else {
                    local_free
                };
                #[cfg(not(all(feature = "nccl", unix)))]
                let min_free = local_free;

                if min_free > 0 {
                    config.cache_mib = resolve_auto_cache_mib(
                        min_free,
                        init.num_qsa_layers,
                        config.max_host_tokens,
                        crate::v100::qsa_indexer::index_i8_enabled(),
                    );
                }
            }

            let cache_slots = config.layer_cache_slots(init.num_qsa_layers, init.local_kv_heads);
            let capacity_pages = config.capacity_pages(init.block_size);
            let copy_stream = create_high_priority_stream()?;

            let stage_pool_bytes = init.local_kv_heads * COLD_POOL_KV_BYTES;
            let stage_bytes = STAGE_MAX_POOLS * stage_pool_bytes;
            let pack_bytes = PACK_STAGE_INIT_TOKENS * init.local_kv_heads * 2 * COLD_I8_ROW_BYTES;
            let pinned_stage = PinnedHostBuf::alloc(stage_bytes, &context)?;
            let pinned_slots = PinnedHostBuf::alloc(STAGE_MAX_POOLS * size_of::<i32>(), &context)?;
            let pinned_pack = PinnedHostBuf::alloc(pack_bytes, &context)?;
            let ev_stage_consumed = create_event()?;
            let ev_host_inputs_copied = create_event()?;
            let ev_gpu_inputs_done = create_event()?;
            let gpu_stage_kv =
                Tensor::zeros((STAGE_MAX_POOLS, stage_pool_bytes), DType::U8, init.device)?;
            let gpu_stage_slots = Tensor::zeros(STAGE_MAX_POOLS, DType::I32, init.device)?;

            #[cfg(all(feature = "nccl", unix))]
            let (mut shm_arenas, mcast) = {
                let mut mcast_opt = None;
                let mut arenas_opt: Option<Vec<HostQsaLayerArena>> = None;
                if let Some(comm) = init.comm {
                    if let mistralrs_quant::Comm::Nccl(nccl) = comm.as_ref() {
                        if dedup.replicas_per_kv > 1 && config.shm_dedup {
                            static SHM_TIER_SEQ: AtomicU64 = AtomicU64::new(1);
                            let my_seq = SHM_TIER_SEQ.fetch_add(1, Ordering::Relaxed);
                            let mut id_rec = [0u8; 12];
                            id_rec[..4].copy_from_slice(&std::process::id().to_le_bytes());
                            id_rec[4..12].copy_from_slice(&my_seq.to_le_bytes());
                            if let Ok(all_ids) =
                                TpKvMulticast::gather_records(nccl.inner(), init.device, &id_rec)
                            {
                                let lr = &all_ids[dedup.leader_rank];
                                let leader_pid =
                                    u32::from_le_bytes(lr[..4].try_into().unwrap_or([0; 4]));
                                let leader_seq =
                                    u64::from_le_bytes(lr[4..12].try_into().unwrap_or([0; 8]));
                                let shm_session = format!("p{leader_pid}_t{leader_seq}");

                                // Leaders create and ftruncate all _ctl files before any follower opens them.
                                let mut opened: Vec<(String, ShmArenaSync)> =
                                    Vec::with_capacity(init.num_qsa_layers);
                                if dedup.is_kv_leader {
                                    for ord in 0..init.num_qsa_layers {
                                        let prefix = format!(
                                            "mistralrs_qsa_cold_{shm_session}_g{}_l{ord}",
                                            dedup.kv_group
                                        );
                                        if let Ok(sync) =
                                            ShmArenaSync::open(&format!("{prefix}_ctl"), true)
                                        {
                                            opened.push((prefix, sync));
                                        } else {
                                            opened.clear();
                                            break;
                                        }
                                    }
                                }
                                let leader_ok = u8::from(
                                    !dedup.is_kv_leader || opened.len() == init.num_qsa_layers,
                                );
                                if let Ok(b1) = TpKvMulticast::gather_records(
                                    nccl.inner(),
                                    init.device,
                                    &[leader_ok],
                                ) {
                                    if !dedup.is_kv_leader && b1[dedup.leader_rank][0] == 1 {
                                        for ord in 0..init.num_qsa_layers {
                                            let prefix = format!(
                                                "mistralrs_qsa_cold_{shm_session}_g{}_l{ord}",
                                                dedup.kv_group
                                            );
                                            if let Ok(sync) =
                                                ShmArenaSync::open(&format!("{prefix}_ctl"), false)
                                            {
                                                opened.push((prefix, sync));
                                            } else {
                                                opened.clear();
                                                break;
                                            }
                                        }
                                    }
                                    let local_ok = u8::from(opened.len() == init.num_qsa_layers);
                                    if let Ok(b2) = TpKvMulticast::gather_records(
                                        nccl.inner(),
                                        init.device,
                                        &[local_ok],
                                    ) {
                                        let g_start = dedup.leader_rank;
                                        let g_end = (g_start + dedup.replicas_per_kv).min(b2.len());
                                        let group_ok = b2[g_start..g_end].iter().all(|r| r[0] == 1);
                                        if group_ok && opened.len() == init.num_qsa_layers {
                                            arenas_opt = Some(
                                                opened
                                                    .into_iter()
                                                    .map(|(prefix, sync)| {
                                                        HostQsaLayerArena::from_shm_sync(
                                                            prefix,
                                                            sync,
                                                            init.local_kv_heads,
                                                            init.block_size,
                                                            COLD_SLAB_PAGES,
                                                            dedup.is_kv_leader,
                                                        )
                                                    })
                                                    .collect(),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if config.nvlink_mcast && !config.cpu_attn {
                        mcast_opt = TpKvMulticast::try_new(
                            comm,
                            dedup,
                            stage_bytes,
                            init.device,
                            &context,
                        )?;
                    }
                }
                (arenas_opt.map(|v| v.into_iter()), mcast_opt)
            };

            #[cfg(all(feature = "nccl", unix))]
            let shm_active = shm_arenas.is_some();
            #[cfg(not(all(feature = "nccl", unix)))]
            let shm_active = false;

            let mut layers = Vec::with_capacity(init.num_qsa_layers);
            for _ord in 0..init.num_qsa_layers {
                let lru_kv_gpu = if config.cpu_attn {
                    Tensor::zeros((1, stage_pool_bytes), DType::U8, init.device)?
                } else {
                    Tensor::zeros((cache_slots, stage_pool_bytes), DType::U8, init.device)?
                };
                #[cfg(all(feature = "nccl", unix))]
                let arena = shm_arenas
                    .as_mut()
                    .and_then(Iterator::next)
                    .unwrap_or_else(|| {
                        HostQsaLayerArena::new_heap(
                            init.local_kv_heads,
                            init.block_size,
                            COLD_SLAB_PAGES,
                        )
                    });
                #[cfg(not(all(feature = "nccl", unix)))]
                let arena = HostQsaLayerArena::new_heap(
                    init.local_kv_heads,
                    init.block_size,
                    COLD_SLAB_PAGES,
                );
                layers.push(Mutex::new(ColdLayerState {
                    arena,
                    lru: PoolLruCache::new(cache_slots),
                    lru_kv_gpu,
                    ev_prefetch_done: create_event()?,
                    prefetch_pending: false,
                    ev_attn_done: create_event()?,
                    attn_in_flight: false,
                    context: Arc::clone(&context),
                    last_pools_by_owner: HashMap::new(),
                }));
            }

            #[cfg(all(feature = "nccl", unix))]
            let has_mcast = mcast.is_some();
            #[cfg(not(all(feature = "nccl", unix)))]
            let has_mcast = false;

            let tier = Arc::new(Self {
                config,
                dedup,
                local_kv_heads: init.local_kv_heads,
                block_size: init.block_size,
                compress_ratio: init.compress_ratio,
                topk: init.topk,
                capacity_pages,
                device: init.device.clone(),
                context: Arc::clone(&context),
                copy_stream,
                layers,
                scratch: Mutex::new(SharedScratch {
                    pinned_stage,
                    pinned_slots,
                    pinned_pack,
                    pinned_remapped: None,
                    pinned_tail_kv: None,
                    pinned_tail_lens: None,
                    gpu_stage_kv,
                    gpu_stage_slots,
                    gpu_pack_buf: None,
                    gpu_remapped: None,
                    gpu_tail_kv: None,
                    gpu_tail_lens: None,
                    gpu_part_acc: None,
                    gpu_part_ml: None,
                    ev_stage_consumed,
                    stage_in_flight: false,
                    ev_host_inputs_copied,
                    host_inputs_in_flight: false,
                    ev_gpu_inputs_done,
                    gpu_inputs_in_flight: false,
                    context,
                    #[cfg(all(feature = "nccl", unix))]
                    mcast,
                }),
                logged_init: AtomicBool::new(false),
            });
            if rank == 0 && !tier.logged_init.swap(true, Ordering::Relaxed) {
                let cache_mode = if config.cache_mib_auto {
                    "auto"
                } else {
                    "explicit"
                };
                tracing::info!(
                    "[v100] ColdQsaTier enabled: layers={}, cache_mib={} ({}, {} slots/layer), max_tokens={}, shm_dedup={}, nvlink_mcast={}, cpu_attn={}",
                    init.num_qsa_layers,
                    config.cache_mib,
                    cache_mode,
                    cache_slots,
                    config.max_host_tokens,
                    shm_active,
                    has_mcast,
                    config.cpu_attn
                );
            }
            Ok(Some(tier))
        }

        pub fn capacity_pages(&self) -> usize {
            self.capacity_pages
        }

        pub fn config(&self) -> ColdQsaConfig {
            self.config
        }

        /// Quantizes newly computed F16 K and V tokens into I8G64 and ingests them into the host arena.
        pub fn ingest_kv(
            &self,
            qsa_ordinal: usize,
            k: &Tensor,
            v: &Tensor,
            slot_mapping: &Tensor,
            block_size: usize,
        ) -> Result<()> {
            let Some(layer_mtx) = self.layers.get(qsa_ordinal) else {
                return Ok(());
            };
            let compute_stream = self.device.as_cuda_device()?.cuda_stream().cu_stream();
            self.context
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            if is_capturing(compute_stream) {
                return Ok(());
            }
            let k_c = k
                .contiguous()?
                .reshape(((), self.local_kv_heads, COLD_HEAD_DIM))?;
            let v_c = v
                .contiguous()?
                .reshape(((), self.local_kv_heads, COLD_HEAD_DIM))?;
            let n_tokens = k_c.dim(0)?;
            if n_tokens == 0 {
                return Ok(());
            }
            let slots_host = slot_mapping.flatten_all()?.to_vec1::<i64>()?;
            if slots_host.len() < n_tokens {
                candle_core::bail!(
                    "ColdQsaTier slot_mapping len {} < n_tokens {n_tokens}",
                    slots_host.len()
                );
            }
            let pools_per_page = (block_size / self.compress_ratio).max(1);

            // Under /dev/shm KV-head dedup, followers skip GPU pack + D2H and wait for leader's write fence.
            let is_writer = layer_mtx
                .lock()
                .expect("cold qsa layer poisoned")
                .arena
                .is_writer;
            if !is_writer {
                let mut layer = layer_mtx.lock().expect("cold qsa layer poisoned");
                let mut max_phys_page: Option<usize> = None;
                for &slot in slots_host.iter().take(n_tokens) {
                    if slot < 0 {
                        continue;
                    }
                    let s_u = slot as usize;
                    let phys_page = s_u / block_size;
                    max_phys_page = Some(max_phys_page.map_or(phys_page, |m| m.max(phys_page)));
                    let sub_pool = (s_u % block_size) / self.compress_ratio;
                    let pool_key = (phys_page as u64) * (pools_per_page as u64) + (sub_pool as u64);
                    layer.lru.invalidate_pool(pool_key);
                }
                layer.arena.publish_or_wait_write_fence();
                // Map any newly grown leader slabs so cpu_attn and fallback H2D see populated slices.
                if let Some(max_page) = max_phys_page {
                    layer
                        .arena
                        .ensure_page(max_page)
                        .map_err(candle_core::Error::wrap)?;
                }
                return Ok(());
            }

            let pack_bytes = n_tokens * self.local_kv_heads * 2 * COLD_I8_ROW_BYTES;
            let mut scratch = self.scratch.lock().expect("cold qsa scratch poisoned");
            if scratch.pinned_pack.bytes < pack_bytes {
                scratch.pinned_pack = PinnedHostBuf::alloc(pack_bytes, &self.context)?;
            }
            let need_gpu_pack = scratch
                .gpu_pack_buf
                .as_ref()
                .is_none_or(|t| t.elem_count() < pack_bytes);
            if need_gpu_pack {
                scratch.gpu_pack_buf = Some(Tensor::zeros(pack_bytes, DType::U8, &self.device)?);
            }
            let pack_buf = scratch.gpu_pack_buf.as_ref().expect("allocated pack buf");
            let pack_dev = tensor_u8_ptr(pack_buf)?;
            let st = unsafe {
                ffi::mistralrs_v100_qsa_cold_quantize_pack_i8g64(
                    tensor_f16_ptr(&k_c)? as *const _,
                    tensor_f16_ptr(&v_c)? as *const _,
                    pack_dev as *mut u8,
                    n_tokens as i32,
                    self.local_kv_heads as i32,
                    compute_stream as i64,
                )
            };
            if st != 0 {
                candle_core::bail!("ColdQsaTier pack kernel failed with CUDA status {st}");
            }
            unsafe {
                let cp = sys::cuMemcpyDtoHAsync_v2(
                    scratch.pinned_pack.ptr.cast(),
                    pack_dev,
                    pack_bytes,
                    compute_stream,
                );
                if cp != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("ColdQsaTier pack D2H failed: {cp:?}");
                }
                let sy = sys::cuStreamSynchronize(compute_stream);
                if sy != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("ColdQsaTier pack sync failed: {sy:?}");
                }
            }

            let mut layer = layer_mtx.lock().expect("cold qsa layer poisoned");
            let packed = &scratch.pinned_pack.as_mut_slice()[..pack_bytes];
            let row_stride_tok = self.local_kv_heads * 2 * COLD_I8_ROW_BYTES;
            for (t, &slot) in slots_host.iter().take(n_tokens).enumerate() {
                if slot < 0 {
                    continue;
                }
                let s_u = slot as usize;
                let phys_page = s_u / block_size;
                let tok_in_page = s_u % block_size;
                let sub_pool = tok_in_page / self.compress_ratio;
                let pool_key = (phys_page as u64) * (pools_per_page as u64) + (sub_pool as u64);
                // Invalidate any stale cached copy of a pool that just received a new token.
                layer.lru.invalidate_pool(pool_key);
                let tok_off = t * row_stride_tok;
                for h in 0..self.local_kv_heads {
                    let h_off = tok_off + h * 2 * COLD_I8_ROW_BYTES;
                    let k_row = &packed[h_off..h_off + COLD_I8_ROW_BYTES];
                    let v_row = &packed[h_off + COLD_I8_ROW_BYTES..h_off + 2 * COLD_I8_ROW_BYTES];
                    layer
                        .arena
                        .write_packed_token(phys_page, h, tok_in_page, k_row, v_row)
                        .map_err(candle_core::Error::wrap)?;
                }
            }
            layer.arena.publish_or_wait_write_fence();
            Ok(())
        }

        /// Transfers `misses` (`(pool_key, lru_slot)`) from host arena into `layer.lru_kv_gpu` on `copy_stream`.
        /// When `mcast` is present, runs a 2-way shm miss-hash handshake even on empty misses and falls back to
        /// local H2D if a 1-ULP tie-break caused rank divergence.
        fn upload_misses_locked(
            &self,
            layer: &mut ColdLayerState,
            scratch: &mut SharedScratch,
            misses: &[(u64, u32)],
        ) -> Result<()> {
            #[cfg(all(feature = "nccl", unix))]
            let use_mcast = scratch
                .mcast
                .as_mut()
                .is_some_and(|mcast| mcast.agree_misses(misses));
            #[cfg(not(all(feature = "nccl", unix)))]
            let use_mcast = false;

            if misses.is_empty() {
                return Ok(());
            }
            let pool_bytes = self.local_kv_heads * COLD_POOL_KV_BYTES;
            let lru_dev = tensor_u8_ptr(&layer.lru_kv_gpu)?;
            let cache_slots = layer.lru.capacity() as i32;

            for chunk in misses.chunks(STAGE_MAX_POOLS) {
                if scratch.stage_in_flight {
                    let sy = unsafe { sys::cuEventSynchronize(scratch.ev_stage_consumed) };
                    if sy != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier stage wait failed: {sy:?}");
                    }
                    scratch.stage_in_flight = false;
                }
                let count = chunk.len();
                let xfer_bytes = count * pool_bytes;

                if !use_mcast || self.dedup.is_kv_leader {
                    let host_buf = scratch.pinned_stage.as_mut_slice();
                    for (idx, &(pool_key, _)) in chunk.iter().enumerate() {
                        layer.arena.copy_pool_all_heads(
                            pool_key,
                            &mut host_buf[idx * pool_bytes..(idx + 1) * pool_bytes],
                        );
                    }
                }
                let slot_slice = unsafe {
                    std::slice::from_raw_parts_mut(scratch.pinned_slots.ptr.cast::<i32>(), count)
                };
                for (dst, &(_, slot)) in slot_slice.iter_mut().zip(chunk.iter()) {
                    *dst = slot as i32;
                }
                let slots_dev = tensor_i32_ptr(&scratch.gpu_stage_slots)?;
                unsafe {
                    let st = sys::cuMemcpyHtoDAsync_v2(
                        slots_dev,
                        scratch.pinned_slots.ptr.cast(),
                        count * size_of::<i32>(),
                        self.copy_stream,
                    );
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier slot upload failed: {st:?}");
                    }
                }

                #[cfg(all(feature = "nccl", unix))]
                let (staged_dev, mcast_ack) = if use_mcast {
                    let mcast = scratch.mcast.as_mut().expect("agreed mcast");
                    let (dev_ptr, ring_slot, seq) = mcast.stage_pools(
                        scratch.pinned_stage.ptr,
                        xfer_bytes,
                        self.copy_stream,
                    )?;
                    (dev_ptr, Some((ring_slot, seq)))
                } else {
                    let dev_ptr = tensor_u8_ptr(&scratch.gpu_stage_kv)?;
                    unsafe {
                        let st = sys::cuMemcpyHtoDAsync_v2(
                            dev_ptr,
                            scratch.pinned_stage.ptr.cast(),
                            xfer_bytes,
                            self.copy_stream,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("ColdQsaTier pool H2D failed: {st:?}");
                        }
                    }
                    (dev_ptr, None)
                };
                #[cfg(not(all(feature = "nccl", unix)))]
                let staged_dev = {
                    let dev_ptr = tensor_u8_ptr(&scratch.gpu_stage_kv)?;
                    unsafe {
                        let st = sys::cuMemcpyHtoDAsync_v2(
                            dev_ptr,
                            scratch.pinned_stage.ptr.cast(),
                            xfer_bytes,
                            self.copy_stream,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("ColdQsaTier pool H2D failed: {st:?}");
                        }
                    }
                    dev_ptr
                };

                // Forward-DAG WAR guard: wait for prior compute_stream attention before overwriting LRU slots.
                if layer.attn_in_flight {
                    let w =
                        unsafe { sys::cuStreamWaitEvent(self.copy_stream, layer.ev_attn_done, 0) };
                    if w != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier copy wait on attn failed: {w:?}");
                    }
                    layer.attn_in_flight = false;
                }

                let sc_st = unsafe {
                    ffi::mistralrs_v100_qsa_cold_scatter_pools(
                        staged_dev as *const u8,
                        slots_dev as *const i32,
                        lru_dev as *mut u8,
                        count as i32,
                        self.local_kv_heads as i32,
                        cache_slots,
                        self.copy_stream as i64,
                    )
                };
                if sc_st != 0 {
                    candle_core::bail!("ColdQsaTier scatter failed with CUDA status {sc_st}");
                }

                #[cfg(all(feature = "nccl", unix))]
                if let (Some(mcast), Some((ring_slot, seq))) = (scratch.mcast.as_ref(), mcast_ack) {
                    mcast.ack_follower_scatter(ring_slot, seq, self.copy_stream)?;
                }

                let rec =
                    unsafe { sys::cuEventRecord(scratch.ev_stage_consumed, self.copy_stream) };
                if rec != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("ColdQsaTier stage event record failed: {rec:?}");
                }
                scratch.stage_in_flight = true;
            }
            Ok(())
        }

        /// Triggers async `copy_stream` prefetch of step t-1 Top-K cold pools for `qsa_ordinal`.
        pub fn prefetch_next_qsa_layer(
            &self,
            qsa_ordinal: usize,
            active_owners: &[u64],
            device: &Device,
        ) -> Result<()> {
            if self.config.cpu_attn || active_owners.is_empty() || !device.same_device(&self.device)
            {
                return Ok(());
            }
            let Some(layer_mtx) = self.layers.get(qsa_ordinal) else {
                return Ok(());
            };
            let compute_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
            if is_capturing(compute_stream) {
                return Ok(());
            }
            let mut layer = layer_mtx.lock().expect("cold qsa layer poisoned");
            let predicted = collect_prefetch_pools(
                active_owners,
                &layer.last_pools_by_owner,
                crate::kv_cache::HybridCache::GRAPH_PAD_OWNER as u64,
            );
            let misses = if predicted.is_empty() {
                Vec::new()
            } else {
                layer.lru.plan_prefetch(&predicted, STAGE_MAX_POOLS)
            };
            let mut scratch = self.scratch.lock().expect("cold qsa scratch poisoned");
            self.upload_misses_locked(&mut layer, &mut scratch, &misses)?;
            if !misses.is_empty() {
                unsafe {
                    let st = sys::cuEventRecord(layer.ev_prefetch_done, self.copy_stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier prefetch event record failed: {st:?}");
                    }
                }
                layer.prefetch_pending = true;
            }
            Ok(())
        }

        /// Executes sparse I8G64 attention from Host KV (via HBM pool LRU + DMA/multicast or CPU Rayon).
        pub fn sparse_attention(&self, call: &ColdQsaAttnCall<'_>) -> Result<Tensor> {
            let Some(layer_mtx) = self.layers.get(call.qsa_ordinal) else {
                candle_core::bail!(
                    "ColdQsaTier layer ordinal {} out of range",
                    call.qsa_ordinal
                );
            };
            let q = call.q.contiguous()?;
            let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
            if q.dtype() != DType::F16
                || head_dim != COLD_HEAD_DIM
                || n_q_heads != call.n_q_heads
                || call.n_kv_heads != self.local_kv_heads
            {
                candle_core::bail!(
                    "ColdQsaTier requires f16 [n_tokens, n_q_heads, 256] queries and {} local KV heads",
                    self.local_kv_heads
                );
            }
            let compute_stream = self.device.as_cuda_device()?.cuda_stream().cu_stream();
            self.context
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            if is_capturing(compute_stream) {
                candle_core::bail!(
                    "ColdQsaTier does not support CUDA graph capture; run eager when {HOST_KV_ENV}=1"
                );
            }
            let block_tables_host = match call.block_tables.dtype() {
                DType::U32 => call.block_tables.flatten_all()?.to_vec1::<u32>()?,
                DType::I32 => call
                    .block_tables
                    .flatten_all()?
                    .to_vec1::<i32>()?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect(),
                other => candle_core::bail!("ColdQsaTier unsupported block_tables dtype {other:?}"),
            };
            let (n_seqs, max_pages_per_seq) = call.block_tables.dims2()?;
            let kv_lens_host: Vec<usize> = match call.kv_lens.dtype() {
                DType::U32 => call
                    .kv_lens
                    .flatten_all()?
                    .to_vec1::<u32>()?
                    .into_iter()
                    .map(|v| v as usize)
                    .collect(),
                DType::I32 => call
                    .kv_lens
                    .flatten_all()?
                    .to_vec1::<i32>()?
                    .into_iter()
                    .map(|v| v.max(0) as usize)
                    .collect(),
                other => candle_core::bail!("ColdQsaTier unsupported kv_lens dtype {other:?}"),
            };
            let selected_host = call.selected.flatten_all()?.to_vec1::<i32>()?;
            let n_selected_host = call.n_selected.flatten_all()?.to_vec1::<i32>()?;

            let mut tok_seq = vec![0usize; n_tokens];
            let mut tok_pos = vec![None; n_tokens];
            if let (Some(ts), Some(tl), Some(sl)) = (
                &call.layout.tok_seq,
                &call.layout.tok_local,
                &call.layout.seq_len,
            ) {
                let ts_v = ts.flatten_all()?.to_vec1::<i32>()?;
                let tl_v = tl.flatten_all()?.to_vec1::<i32>()?;
                let sl_v = sl.flatten_all()?.to_vec1::<i32>()?;
                for t in 0..n_tokens {
                    let s = ts_v[t];
                    if s >= 0 && (s as usize) < n_seqs {
                        let su = s as usize;
                        tok_seq[t] = su;
                        let len = sl_v[su].max(0) as usize;
                        let local = tl_v[t].max(0) as usize;
                        if kv_lens_host[su] >= len {
                            tok_pos[t] = Some(kv_lens_host[su] - len + local);
                        }
                    }
                }
            } else {
                let q_len = call.layout.q_len.max(1);
                for t in 0..n_tokens {
                    let s = t / q_len;
                    let local = t % q_len;
                    if s < n_seqs && kv_lens_host[s] >= q_len {
                        tok_seq[t] = s;
                        tok_pos[t] = Some(kv_lens_host[s] - q_len + local);
                    }
                }
            }

            let pools_per_page = (call.block_size / self.compress_ratio).max(1);
            let mut layer = layer_mtx.lock().expect("cold qsa layer poisoned");

            if self.config.cpu_attn {
                let q_host = q.flatten_all()?.to_vec1::<f16>()?;
                let out_host = cpu_sparse_attention_i8g64(&CpuSparseAttnArgs {
                    q: &q_host,
                    arena: &layer.arena,
                    block_tables: &block_tables_host,
                    max_pages_per_seq,
                    selected: &selected_host,
                    n_selected: &n_selected_host,
                    tok_seq: &tok_seq,
                    tok_pos: &tok_pos,
                    n_tokens,
                    n_q_heads,
                    n_kv_heads: call.n_kv_heads,
                    block_size: call.block_size,
                    topk: call.topk,
                    scale: call.scale,
                });
                return Tensor::from_vec(
                    out_host,
                    (n_tokens, n_q_heads, COLD_HEAD_DIM),
                    &self.device,
                );
            }

            // Cap sub-batch rows so worst-case unique pools never exceed layer HBM LRU capacity.
            let max_sub_rows = sub_batch_rows(layer.lru.capacity(), call.topk);
            let pool_bytes = self.local_kv_heads * COLD_POOL_KV_BYTES;
            let mut owner_pools: HashMap<u64, Vec<u64>> = HashMap::new();
            let mut scratch = self.scratch.lock().expect("cold qsa scratch poisoned");
            let mut sub_outputs: Vec<Tensor> = Vec::with_capacity(n_tokens.div_ceil(max_sub_rows));

            for sub_start in (0..n_tokens).step_by(max_sub_rows) {
                let sub_len = (n_tokens - sub_start).min(max_sub_rows);
                let mut pool_keys = vec![EMPTY_POOL_KEY; sub_len * call.topk];
                for local_t in 0..sub_len {
                    let t = sub_start + local_t;
                    if tok_pos[t].is_none() {
                        continue;
                    }
                    let seq = tok_seq[t];
                    let n_sel = n_selected_host[t].clamp(0, call.topk as i32) as usize;
                    let owner =
                        call.active_owners.get(seq).copied().filter(|&ow| {
                            ow != crate::kv_cache::HybridCache::GRAPH_PAD_OWNER as u64
                        });
                    for j in 0..n_sel {
                        let blk = selected_host[t * call.topk + j];
                        if blk < 0 {
                            continue;
                        }
                        let blk_u = blk as usize;
                        let logical_page = blk_u / pools_per_page;
                        if logical_page >= max_pages_per_seq {
                            continue;
                        }
                        let phys_page =
                            block_tables_host[seq * max_pages_per_seq + logical_page] as usize;
                        let sub_pool = blk_u % pools_per_page;
                        let key = (phys_page as u64) * (pools_per_page as u64) + (sub_pool as u64);
                        pool_keys[local_t * call.topk + j] = key;
                        if let Some(ow) = owner {
                            let list = owner_pools.entry(ow).or_default();
                            if list.len() < LAST_PREFETCH_CAP_POOLS {
                                list.push(key);
                            }
                        }
                    }
                }

                let (remapped_host, misses) = layer.lru.resolve_batch(&pool_keys);
                self.upload_misses_locked(&mut layer, &mut scratch, &misses)?;
                if !misses.is_empty() {
                    unsafe {
                        let st = sys::cuEventRecord(layer.ev_prefetch_done, self.copy_stream);
                        if st != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("ColdQsaTier DMA event record failed: {st:?}");
                        }
                    }
                    layer.prefetch_pending = true;
                }
                if layer.prefetch_pending {
                    // Pure forward DAG: copy_stream already recorded ev_prefetch_done before compute waits.
                    unsafe {
                        let st = sys::cuStreamWaitEvent(compute_stream, layer.ev_prefetch_done, 0);
                        if st != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("ColdQsaTier compute wait failed: {st:?}");
                        }
                    }
                    layer.prefetch_pending = false;
                }

                // Wait for any prior compute_stream H2D of pinned inputs before overwriting host scratch.
                if scratch.host_inputs_in_flight {
                    let sy = unsafe { sys::cuEventSynchronize(scratch.ev_host_inputs_copied) };
                    if sy != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier attn input H2D wait failed: {sy:?}");
                    }
                    scratch.host_inputs_in_flight = false;
                }

                let cap_rows = sub_len.max(MAX_SUB_BATCH_ROWS);
                let remapped_elems = sub_len * call.topk;
                let remapped_bytes = remapped_elems * size_of::<i32>();
                let cap_remapped_elems = (cap_rows * call.topk).max(1);
                let cap_remapped_bytes = cap_remapped_elems * size_of::<i32>();
                if scratch
                    .pinned_remapped
                    .as_ref()
                    .is_none_or(|b| b.bytes < remapped_bytes)
                {
                    scratch.pinned_remapped =
                        Some(PinnedHostBuf::alloc(cap_remapped_bytes, &self.context)?);
                }
                if remapped_bytes > 0 {
                    let dst = scratch
                        .pinned_remapped
                        .as_mut()
                        .expect("pinned remapped")
                        .ptr;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            remapped_host.as_ptr().cast::<u8>(),
                            dst,
                            remapped_bytes,
                        );
                    }
                }

                // Populate per-token unpooled tail K+V (0..3 live tokens) directly in pinned host scratch.
                let tail_kv_bytes = sub_len * pool_bytes;
                let tail_lens_bytes = sub_len * size_of::<i32>();
                let cap_tail_kv_bytes = (cap_rows * pool_bytes).max(1);
                let cap_tail_lens_bytes = cap_rows * size_of::<i32>();
                if scratch
                    .pinned_tail_kv
                    .as_ref()
                    .is_none_or(|b| b.bytes < tail_kv_bytes)
                {
                    scratch.pinned_tail_kv =
                        Some(PinnedHostBuf::alloc(cap_tail_kv_bytes, &self.context)?);
                }
                if scratch
                    .pinned_tail_lens
                    .as_ref()
                    .is_none_or(|b| b.bytes < tail_lens_bytes)
                {
                    scratch.pinned_tail_lens =
                        Some(PinnedHostBuf::alloc(cap_tail_lens_bytes, &self.context)?);
                }
                let mut any_tail = false;
                {
                    let tail_lens_ptr = scratch
                        .pinned_tail_lens
                        .as_mut()
                        .expect("pinned tail lens")
                        .ptr
                        .cast::<i32>();
                    let tail_lens_slice =
                        unsafe { std::slice::from_raw_parts_mut(tail_lens_ptr, sub_len) };
                    tail_lens_slice.fill(0);
                    let tail_kv_slice = &mut scratch
                        .pinned_tail_kv
                        .as_mut()
                        .expect("pinned tail kv")
                        .as_mut_slice()[..tail_kv_bytes];
                    for local_t in 0..sub_len {
                        let t = sub_start + local_t;
                        let Some(pos) = tok_pos[t] else {
                            continue;
                        };
                        let tail_start = ((pos + 1) / self.compress_ratio) * self.compress_ratio;
                        let tlen = (pos + 1) - tail_start;
                        if tlen > 0 {
                            let seq = tok_seq[t];
                            let tail_blk = tail_start / self.compress_ratio;
                            let logical_page = tail_blk / pools_per_page;
                            if logical_page < max_pages_per_seq {
                                let phys_page = block_tables_host
                                    [seq * max_pages_per_seq + logical_page]
                                    as usize;
                                let sub_pool = tail_blk % pools_per_page;
                                let key = (phys_page as u64) * (pools_per_page as u64)
                                    + (sub_pool as u64);
                                layer.arena.copy_pool_all_heads(
                                    key,
                                    &mut tail_kv_slice
                                        [local_t * pool_bytes..(local_t + 1) * pool_bytes],
                                );
                                tail_lens_slice[local_t] = tlen as i32;
                                any_tail = true;
                            }
                        }
                    }
                }

                let splits = unsafe {
                    ffi::mistralrs_v100_qsa_cold_splits(
                        sub_len as i32,
                        n_q_heads as i32,
                        call.n_kv_heads as i32,
                        call.topk as i32,
                    )
                } as usize;
                let partial_rows = sub_len * n_q_heads * splits;

                let need_remapped_gpu = scratch
                    .gpu_remapped
                    .as_ref()
                    .is_none_or(|t| t.elem_count() < remapped_elems.max(1));
                let need_tail_kv_gpu = any_tail
                    && scratch
                        .gpu_tail_kv
                        .as_ref()
                        .is_none_or(|t| t.elem_count() < tail_kv_bytes.max(1));
                let need_tail_lens_gpu = any_tail
                    && scratch
                        .gpu_tail_lens
                        .as_ref()
                        .is_none_or(|t| t.elem_count() < sub_len);
                let need_acc = splits > 1
                    && scratch
                        .gpu_part_acc
                        .as_ref()
                        .is_none_or(|t| t.elem_count() < partial_rows * COLD_HEAD_DIM);
                let need_ml = splits > 1
                    && scratch
                        .gpu_part_ml
                        .as_ref()
                        .is_none_or(|t| t.elem_count() < partial_rows * 2);

                // Sync prior attention kernel only when growing/replacing persistent GPU scratch.
                if (need_remapped_gpu
                    || need_tail_kv_gpu
                    || need_tail_lens_gpu
                    || need_acc
                    || need_ml)
                    && scratch.gpu_inputs_in_flight
                {
                    let sy = unsafe { sys::cuEventSynchronize(scratch.ev_gpu_inputs_done) };
                    if sy != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("ColdQsaTier attn GPU scratch wait failed: {sy:?}");
                    }
                    scratch.gpu_inputs_in_flight = false;
                }
                if need_remapped_gpu {
                    scratch.gpu_remapped = Some(unsafe {
                        Tensor::empty(cap_remapped_elems, DType::I32, &self.device)?
                    });
                }
                if need_tail_kv_gpu {
                    scratch.gpu_tail_kv =
                        Some(unsafe { Tensor::empty(cap_tail_kv_bytes, DType::U8, &self.device)? });
                }
                if need_tail_lens_gpu {
                    scratch.gpu_tail_lens =
                        Some(unsafe { Tensor::empty(cap_rows, DType::I32, &self.device)? });
                }
                if need_acc {
                    scratch.gpu_part_acc = Some(unsafe {
                        Tensor::empty((partial_rows, COLD_HEAD_DIM), DType::F32, &self.device)?
                    });
                }
                if need_ml {
                    scratch.gpu_part_ml = Some(unsafe {
                        Tensor::empty((partial_rows, 2), DType::F32, &self.device)?
                    });
                }

                let remapped_dev =
                    tensor_i32_ptr(scratch.gpu_remapped.as_ref().expect("gpu remapped"))?;
                let (tail_kv_dev, tail_lens_dev) = if any_tail {
                    (
                        tensor_u8_ptr(scratch.gpu_tail_kv.as_ref().expect("gpu tail kv"))?,
                        tensor_i32_ptr(scratch.gpu_tail_lens.as_ref().expect("gpu tail lens"))?,
                    )
                } else {
                    (0u64, 0u64)
                };

                // Async H2D on compute_stream stays strictly FIFO after any prior attention kernel.
                let tail_h2d = any_tail.then_some((
                    tail_kv_dev,
                    tail_kv_bytes,
                    tail_lens_dev,
                    tail_lens_bytes,
                ));
                upload_attn_inputs_async(
                    &mut scratch,
                    remapped_dev,
                    remapped_bytes,
                    tail_h2d,
                    compute_stream,
                )?;

                let q_sub = if sub_start == 0 && sub_len == n_tokens {
                    q.clone()
                } else {
                    q.narrow(0, sub_start, sub_len)?.contiguous()?
                };
                let nsel_sub = if sub_start == 0 && sub_len == n_tokens {
                    call.n_selected.contiguous()?
                } else {
                    call.n_selected
                        .narrow(0, sub_start, sub_len)?
                        .contiguous()?
                };
                let out = unsafe {
                    Tensor::empty(
                        (sub_len, n_q_heads, COLD_HEAD_DIM),
                        DType::F16,
                        &self.device,
                    )?
                };
                let params = ColdQsaAttnParams {
                    q: tensor_f16_ptr(&q_sub)? as *const _,
                    lru_kv: tensor_u8_ptr(&layer.lru_kv_gpu)? as *const u8,
                    remapped_slots: remapped_dev as *const i32,
                    n_selected: tensor_i32_ptr(&nsel_sub)? as *const i32,
                    tail_kv: if any_tail {
                        tail_kv_dev as *const u8
                    } else {
                        core::ptr::null()
                    },
                    tail_lens: if any_tail {
                        tail_lens_dev as *const i32
                    } else {
                        core::ptr::null()
                    },
                    out: tensor_f16_ptr(&out)? as *mut _,
                    part_acc: if splits > 1 {
                        tensor_f32_ptr(scratch.gpu_part_acc.as_ref().expect("part_acc"))?
                            as *mut f32
                    } else {
                        core::ptr::null_mut()
                    },
                    part_ml: if splits > 1 {
                        tensor_f32_ptr(scratch.gpu_part_ml.as_ref().expect("part_ml"))? as *mut f32
                    } else {
                        core::ptr::null_mut()
                    },
                    n_tokens: sub_len as i32,
                    n_q_heads: n_q_heads as i32,
                    n_kv_heads: call.n_kv_heads as i32,
                    topk: call.topk as i32,
                    cache_slots: layer.lru.capacity() as i32,
                    splits: splits as i32,
                    group: (n_q_heads / call.n_kv_heads) as i32,
                    slices: 1,
                    scale: call.scale,
                };
                let st = unsafe {
                    ffi::mistralrs_v100_qsa_cold_attn_i8g64(&params, compute_stream as i64)
                };
                if st != 0 {
                    candle_core::bail!(
                        "ColdQsaTier GPU sparse attention failed with CUDA status {st}"
                    );
                }
                let rec_layer = unsafe { sys::cuEventRecord(layer.ev_attn_done, compute_stream) };
                if rec_layer == sys::CUresult::CUDA_SUCCESS {
                    layer.attn_in_flight = true;
                }
                let rec_gpu =
                    unsafe { sys::cuEventRecord(scratch.ev_gpu_inputs_done, compute_stream) };
                if rec_gpu == sys::CUresult::CUDA_SUCCESS {
                    scratch.gpu_inputs_in_flight = true;
                }
                if rec_layer != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("ColdQsaTier attn event record failed: {rec_layer:?}");
                }
                if rec_gpu != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("ColdQsaTier attn scratch event record failed: {rec_gpu:?}");
                }
                sub_outputs.push(out);
            }

            for (ow, mut pools) in owner_pools {
                dedup_owner_pools(&mut pools);
                layer.last_pools_by_owner.insert(ow, pools);
            }
            if sub_outputs.len() == 1 {
                Ok(sub_outputs.pop().expect("single sub output"))
            } else {
                Tensor::cat(&sub_outputs, 0)
            }
        }

        pub fn evict_sequences(&self, finished_owners: &[u64]) {
            if finished_owners.is_empty() {
                return;
            }
            for layer_mtx in &self.layers {
                let mut layer = layer_mtx.lock().expect("cold qsa layer poisoned");
                for owner in finished_owners {
                    layer.last_pools_by_owner.remove(owner);
                }
            }
        }

        pub fn purge_scratch(&self) {
            let mut scratch = self.scratch.lock().expect("cold qsa scratch poisoned");
            let _ = self.context.bind_to_thread();
            if scratch.gpu_inputs_in_flight {
                unsafe {
                    let _ = sys::cuEventSynchronize(scratch.ev_gpu_inputs_done);
                }
                scratch.gpu_inputs_in_flight = false;
            }
            if scratch.host_inputs_in_flight {
                unsafe {
                    let _ = sys::cuEventSynchronize(scratch.ev_host_inputs_copied);
                }
                scratch.host_inputs_in_flight = false;
            }
            scratch.gpu_pack_buf = None;
            scratch.gpu_remapped = None;
            scratch.gpu_tail_kv = None;
            scratch.gpu_tail_lens = None;
            scratch.gpu_part_acc = None;
            scratch.gpu_part_ml = None;
        }
    }

    #[cfg(test)]
    pub(super) fn run_gpu_pack_scatter_attn_roundtrip(
        dev: &Device,
        q: &[f16],
        k_pools_f16: &[f16],
        v_pools_f16: &[f16],
        remapped_slots: &[i32],
        n_selected: &[i32],
        n_tokens: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        n_pools: usize,
        cache_slots: usize,
        topk: usize,
        scale: f32,
    ) -> Result<Vec<f16>> {
        let cuda = dev.as_cuda_device()?;
        let stream = cuda.cuda_stream().cu_stream();
        let total_kv_tokens = n_pools * COLD_POOL_TOKENS;
        let k_gpu = Tensor::from_vec(
            k_pools_f16.to_vec(),
            (total_kv_tokens, n_kv_heads, COLD_HEAD_DIM),
            dev,
        )?;
        let v_gpu = Tensor::from_vec(
            v_pools_f16.to_vec(),
            (total_kv_tokens, n_kv_heads, COLD_HEAD_DIM),
            dev,
        )?;
        let pack_bytes = total_kv_tokens * n_kv_heads * 2 * COLD_I8_ROW_BYTES;
        let packed_gpu = Tensor::zeros(pack_bytes, DType::U8, dev)?;
        let st = unsafe {
            ffi::mistralrs_v100_qsa_cold_quantize_pack_i8g64(
                tensor_f16_ptr(&k_gpu)? as *const _,
                tensor_f16_ptr(&v_gpu)? as *const _,
                tensor_u8_ptr(&packed_gpu)? as *mut u8,
                total_kv_tokens as i32,
                n_kv_heads as i32,
                stream as i64,
            )
        };
        if st != 0 {
            candle_core::bail!("pack failed: {st}");
        }
        let packed_host = packed_gpu.to_vec1::<u8>()?;
        let pool_bytes = n_kv_heads * COLD_POOL_KV_BYTES;
        let mut staged_host = vec![0u8; n_pools * pool_bytes];
        for p in 0..n_pools {
            for j in 0..COLD_POOL_TOKENS {
                let tok = p * COLD_POOL_TOKENS + j;
                for h in 0..n_kv_heads {
                    let src_off = (tok * n_kv_heads + h) * 2 * COLD_I8_ROW_BYTES;
                    let dst_base = (p * n_kv_heads + h) * COLD_POOL_KV_BYTES;
                    staged_host
                        [dst_base + j * COLD_I8_ROW_BYTES..dst_base + (j + 1) * COLD_I8_ROW_BYTES]
                        .copy_from_slice(&packed_host[src_off..src_off + COLD_I8_ROW_BYTES]);
                    staged_host[dst_base + COLD_POOL_HALF_BYTES + j * COLD_I8_ROW_BYTES
                        ..dst_base + COLD_POOL_HALF_BYTES + (j + 1) * COLD_I8_ROW_BYTES]
                        .copy_from_slice(
                            &packed_host
                                [src_off + COLD_I8_ROW_BYTES..src_off + 2 * COLD_I8_ROW_BYTES],
                        );
                }
            }
        }
        let staged_gpu = Tensor::from_vec(staged_host, (n_pools, pool_bytes), dev)?;
        let dst_slots: Vec<i32> = (0..n_pools as i32).collect();
        let dst_slots_gpu = Tensor::from_vec(dst_slots, n_pools, dev)?;
        let lru_gpu = Tensor::zeros((cache_slots, pool_bytes), DType::U8, dev)?;
        let st = unsafe {
            ffi::mistralrs_v100_qsa_cold_scatter_pools(
                tensor_u8_ptr(&staged_gpu)? as *const u8,
                tensor_i32_ptr(&dst_slots_gpu)? as *const i32,
                tensor_u8_ptr(&lru_gpu)? as *mut u8,
                n_pools as i32,
                n_kv_heads as i32,
                cache_slots as i32,
                stream as i64,
            )
        };
        if st != 0 {
            candle_core::bail!("scatter failed: {st}");
        }
        let q_gpu = Tensor::from_vec(q.to_vec(), (n_tokens, n_q_heads, COLD_HEAD_DIM), dev)?;
        let sel_gpu = Tensor::from_vec(remapped_slots.to_vec(), (n_tokens, topk), dev)?;
        let nsel_gpu = Tensor::from_vec(n_selected.to_vec(), n_tokens, dev)?;
        let splits = unsafe {
            ffi::mistralrs_v100_qsa_cold_splits(
                n_tokens as i32,
                n_q_heads as i32,
                n_kv_heads as i32,
                topk as i32,
            )
        } as usize;
        let partial_rows = n_tokens * n_q_heads * splits;
        let part_acc = Tensor::zeros((partial_rows, COLD_HEAD_DIM), DType::F32, dev)?;
        let part_ml = Tensor::zeros((partial_rows, 2), DType::F32, dev)?;
        let out_gpu = Tensor::zeros((n_tokens, n_q_heads, COLD_HEAD_DIM), DType::F16, dev)?;
        let params = ColdQsaAttnParams {
            q: tensor_f16_ptr(&q_gpu)? as *const _,
            lru_kv: tensor_u8_ptr(&lru_gpu)? as *const u8,
            remapped_slots: tensor_i32_ptr(&sel_gpu)? as *const i32,
            n_selected: tensor_i32_ptr(&nsel_gpu)? as *const i32,
            tail_kv: core::ptr::null(),
            tail_lens: core::ptr::null(),
            out: tensor_f16_ptr(&out_gpu)? as *mut _,
            part_acc: if splits > 1 {
                tensor_f32_ptr(&part_acc)? as *mut f32
            } else {
                core::ptr::null_mut()
            },
            part_ml: if splits > 1 {
                tensor_f32_ptr(&part_ml)? as *mut f32
            } else {
                core::ptr::null_mut()
            },
            n_tokens: n_tokens as i32,
            n_q_heads: n_q_heads as i32,
            n_kv_heads: n_kv_heads as i32,
            topk: topk as i32,
            cache_slots: cache_slots as i32,
            splits: splits as i32,
            group: (n_q_heads / n_kv_heads) as i32,
            slices: 1,
            scale,
        };
        let st = unsafe { ffi::mistralrs_v100_qsa_cold_attn_i8g64(&params, stream as i64) };
        if st != 0 {
            candle_core::bail!("attn failed: {st}");
        }
        out_gpu.flatten_all()?.to_vec1::<f16>()
    }
}

#[cfg(feature = "v100")]
pub use gpu::{ColdQsaAttnCall, ColdQsaInit, ColdQsaTier};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_qsa_config_parsing_defaults_and_clamps() {
        let def = ColdQsaConfig::parse(None, None, None, None, None, None);
        assert!(!def.host_kv);
        assert_eq!(def.cache_mib, DEFAULT_HOST_CACHE_MIB);
        assert!(def.cache_mib_auto);
        assert_eq!(def.max_host_tokens, DEFAULT_MAX_HOST_TOKENS);
        assert!(!def.cpu_attn);
        assert!(def.shm_dedup);
        assert!(def.nvlink_mcast);
        // 1536 MiB across 12 QSA layers = 128 MiB/layer = 63,550 4-token I8G64 K+V pools.
        assert_eq!(def.layer_cache_slots(12, 1), 63_550);

        let auto_kw = ColdQsaConfig::parse(Some("1"), Some("AUTO"), None, None, None, None);
        assert!(auto_kw.host_kv);
        assert!(auto_kw.cache_mib_auto);
        assert_eq!(auto_kw.cache_mib, DEFAULT_HOST_CACHE_MIB);

        let custom = ColdQsaConfig::parse(
            Some("1"),
            Some("32"),
            Some("1048576"),
            Some("true"),
            Some("0"),
            Some("off"),
        );
        assert!(custom.host_kv);
        assert_eq!(custom.cache_mib, MIN_HOST_CACHE_MIB);
        assert!(!custom.cache_mib_auto);
        assert_eq!(custom.max_host_tokens, 1_048_576);
        assert!(custom.cpu_attn);
        assert!(!custom.shm_dedup);
        assert!(!custom.nvlink_mcast);

        let explicit_hi = ColdQsaConfig::parse(Some("1"), Some("99999"), None, None, None, None);
        assert!(!explicit_hi.cache_mib_auto);
        assert_eq!(explicit_hi.cache_mib, MAX_HOST_CACHE_MIB);

        assert_eq!(effective_gpu_kv_bytes_per_token(12, 64), 768);
        assert_eq!(effective_gpu_kv_bytes_per_token(12, 34), 408);
    }

    #[test]
    fn resolve_auto_cache_mib_handles_headroom_clamps_and_tight_vram() {
        let mib = MIB_BYTES as u64;
        // 13 QSA layers, 8M host tokens, I8 block_keys (3,536 MiB) + 2,816 MiB headroom = 6,352 MiB.
        assert_eq!(
            resolve_auto_cache_mib(8500 * mib, 13, DEFAULT_MAX_HOST_TOKENS, true),
            2112
        );
        // Abundant free VRAM clamps cleanly to AUTO_MAX_HOST_CACHE_MIB (2560 MiB).
        assert_eq!(
            resolve_auto_cache_mib(12000 * mib, 13, DEFAULT_MAX_HOST_TOKENS, true),
            AUTO_MAX_HOST_CACHE_MIB
        );
        // Moderate headroom below normal 2816 MiB but well above tight 1536 MiB holds 512 MiB floor.
        assert_eq!(
            resolve_auto_cache_mib(6600 * mib, 13, DEFAULT_MAX_HOST_TOKENS, true),
            AUTO_MIN_HOST_CACHE_MIB
        );
        // Tight VRAM (or F16 block_keys = 6,656 MiB) scales smoothly below 512 MiB in 64 MiB steps.
        let tight = resolve_auto_cache_mib(5400 * mib, 13, DEFAULT_MAX_HOST_TOKENS, true);
        assert_eq!(tight, 320);
        assert_eq!(tight % AUTO_CACHE_ALIGN_MIB, 0);
        let f16_tight = resolve_auto_cache_mib(8500 * mib, 13, DEFAULT_MAX_HOST_TOKENS, false);
        assert_eq!(f16_tight, 256);
        assert_eq!(f16_tight % AUTO_CACHE_ALIGN_MIB, 0);
        // Near-zero remaining VRAM floors at MIN_HOST_CACHE_MIB instead of OOMing.
        assert_eq!(
            resolve_auto_cache_mib(4000 * mib, 13, DEFAULT_MAX_HOST_TOKENS, true),
            MIN_HOST_CACHE_MIB
        );
    }

    #[test]
    fn prefetch_dedup_covers_all_sixteen_owners_and_single_subbatch_covers_80_rows() {
        let pad_owner = u64::MAX;
        let mut last_pools_by_owner: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut active_owners = Vec::with_capacity(17);
        for ow in 0u64..16 {
            active_owners.push(ow);
            // Simulate B=16 x MTP4 (5 verify rows x 512 pools = 2560 raw keys with cross-row overlap).
            let mut raw = Vec::with_capacity(5 * 512);
            let base = ow * 10_000;
            for row in 0u64..5 {
                for j in 0u64..512 {
                    raw.push(base + row * 160 + j);
                }
            }
            dedup_owner_pools(&mut raw);
            assert!(raw.len() <= LAST_PREFETCH_PER_OWNER_CAP);
            assert!(raw.windows(2).all(|w| w[0] < w[1]));
            last_pools_by_owner.insert(ow, raw);
        }
        active_owners.push(pad_owner);
        last_pools_by_owner.insert(pad_owner, vec![999_999]);

        let predicted = collect_prefetch_pools(&active_owners, &last_pools_by_owner, pad_owner);
        assert!(predicted.len() <= LAST_PREFETCH_CAP_POOLS);
        assert!(!predicted.contains(&999_999));
        for ow in 0u64..16 {
            let first_key = ow * 10_000;
            assert!(
                predicted.contains(&first_key),
                "owner {ow} missing from prefetch batch"
            );
        }

        // B=16 x MTP4 has 80 verify rows: both 1536 MiB and auto 2112 MiB fit in a single sub-batch.
        let cfg_1536 = ColdQsaConfig::parse(Some("1"), Some("1536"), None, None, None, None);
        let slots_1536 = cfg_1536.layer_cache_slots(13, 1);
        assert!(sub_batch_rows(slots_1536, 512) >= 80);

        let cfg_2112 = ColdQsaConfig::parse(Some("1"), Some("2112"), None, None, None, None);
        let slots_2112 = cfg_2112.layer_cache_slots(13, 1);
        assert_eq!(sub_batch_rows(slots_2112, 512), MAX_SUB_BATCH_ROWS);
        assert!(MAX_SUB_BATCH_ROWS >= 80);

        // Small LRU still bounds sub-batch rows below LRU capacity / topk.
        assert_eq!(sub_batch_rows(4096, 512), 8);
    }

    #[test]
    fn kv_head_dedup_plan_tp1_tp2_tp4_tp8_partner_symmetry() {
        let tp1 = KvHeadDedupPlan::for_rank(0, 1, 2);
        assert!(tp1.is_kv_leader);
        assert_eq!(tp1.replicas_per_kv, 1);
        assert_eq!(tp1.partner_rank, None);

        let tp2 = KvHeadDedupPlan::for_rank(1, 2, 2);
        assert!(tp2.is_kv_leader);
        assert_eq!(tp2.replicas_per_kv, 1);
        assert_eq!(tp2.partner_rank, None);

        // TP4 with 2 KV heads: (0, 1) share KV head 0; (2, 3) share KV head 1.
        let r0 = KvHeadDedupPlan::for_rank(0, 4, 2);
        let r1 = KvHeadDedupPlan::for_rank(1, 4, 2);
        let r2 = KvHeadDedupPlan::for_rank(2, 4, 2);
        let r3 = KvHeadDedupPlan::for_rank(3, 4, 2);
        assert_eq!(
            (r0.kv_group, r0.is_kv_leader, r0.partner_rank),
            (0, true, Some(1))
        );
        assert_eq!(
            (r1.kv_group, r1.is_kv_leader, r1.partner_rank),
            (0, false, Some(0))
        );
        assert_eq!(
            (r2.kv_group, r2.is_kv_leader, r2.partner_rank),
            (1, true, Some(3))
        );
        assert_eq!(
            (r3.kv_group, r3.is_kv_leader, r3.partner_rank),
            (1, false, Some(2))
        );

        let tp8_r5 = KvHeadDedupPlan::for_rank(5, 8, 2);
        assert_eq!(tp8_r5.kv_group, 1);
        assert_eq!(tp8_r5.replicas_per_kv, 4);
        assert!(!tp8_r5.is_kv_leader);
        assert_eq!(tp8_r5.leader_rank, 4);
    }

    #[test]
    fn pool_lru_cache_hits_misses_step_pinning_and_deterministic_eviction() {
        let mut lru = PoolLruCache::new(4);
        // Step 1: 3 unique pools (with duplicate 20 deduplicated across batch queries).
        let (slots1, miss1) = lru.resolve_batch(&[10, 20, 20, 30, EMPTY_POOL_KEY]);
        assert_eq!(miss1, vec![(10, 0), (20, 1), (30, 2)]);
        assert_eq!(slots1, vec![0, 1, 1, 2, -1]);
        assert_eq!(lru.len(), 3);

        // Step 2: touch 10 (MRU), add 40 (fills slot 3), add 50 (evicts LRU = 20 at slot 1!).
        let (slots2, miss2) = lru.resolve_batch(&[10, 40, 50]);
        assert_eq!(miss2, vec![(40, 3), (50, 1)]);
        assert_eq!(slots2, vec![0, 3, 1]);
        assert_eq!(lru.lookup(20), None);
        assert_eq!(lru.lookup(10), Some(0));

        // Step 3: batch requests 5 distinct pools into 4-slot cache -> pins 4, leaves 5th unmapped.
        let (slots3, miss3) = lru.resolve_batch(&[10, 40, 50, 30, 99]);
        assert_eq!(miss3.len(), 0);
        assert_eq!(slots3[0..4], [0, 3, 1, 2]);
        assert_eq!(slots3[4], -1);

        // Prefetch plans only missing pools.
        let pf = lru.plan_prefetch(&[10, 77, 88], 2);
        assert_eq!(pf.len(), 2);
        assert_eq!(pf[0].0, 77);
        assert_eq!(pf[1].0, 88);

        // Invalidate page removes all sub-pools on that page.
        lru.invalidate_page(1, 8);
        assert_eq!(lru.lookup(10), None);
    }

    #[test]
    fn host_arena_slab_growth_and_pool_roundtrip_addressing() {
        let mut arena = HostQsaLayerArena::new_heap(2, COLD_PAGE_TOKENS, 4);
        assert_eq!(arena.allocated_pages(), 0);
        let k_row_in: [f16; COLD_HEAD_DIM] =
            std::array::from_fn(|d| f16::from_f32(((d as f32) - 128.0) * 0.03125));
        let v_row_in: [f16; COLD_HEAD_DIM] =
            std::array::from_fn(|d| f16::from_f32(((d as f32) - 64.0) * 0.015625));
        let k_enc = encode_i8g64_row(&k_row_in);
        let v_enc = encode_i8g64_row(&v_row_in);

        // Write into page 9 (grows 3 slabs of 4 pages = 12 pages), kv_head 1, token 29 (pool 7, slot 1).
        arena
            .write_packed_token(9, 1, 29, &k_enc, &v_enc)
            .expect("write");
        assert_eq!(arena.allocated_pages(), 12);

        let pool = arena.pool_slice(9, 1, 7).expect("pool slice");
        assert_eq!(pool.len(), COLD_POOL_KV_BYTES);
        let mut k_dec = [0.0f32; COLD_HEAD_DIM];
        let mut v_dec = [0.0f32; COLD_HEAD_DIM];
        decode_i8g64_row_into(&pool[COLD_I8_ROW_BYTES..2 * COLD_I8_ROW_BYTES], &mut k_dec);
        decode_i8g64_row_into(
            &pool[COLD_POOL_HALF_BYTES + COLD_I8_ROW_BYTES
                ..COLD_POOL_HALF_BYTES + 2 * COLD_I8_ROW_BYTES],
            &mut v_dec,
        );
        for d in 0..COLD_HEAD_DIM {
            assert!((k_dec[d] - k_row_in[d].to_f32()).abs() < 0.05, "k dim {d}");
            assert!((v_dec[d] - v_row_in[d].to_f32()).abs() < 0.03, "v dim {d}");
        }
    }

    #[test]
    fn cpu_sparse_i8g64_attention_matches_f32_reference_decode_and_verify() {
        let n_seqs = 3usize;
        let q_len = 2usize;
        let n_tokens = n_seqs * q_len;
        let n_q_heads = 6usize;
        let n_kv_heads = 1usize;
        let topk = 4usize;
        let scale = 1.0f32 / (COLD_HEAD_DIM as f32).sqrt();
        let max_pages_per_seq = 2usize;
        // 3 sequences with shuffled physical pages and varying partial tails (0, 1, 3).
        let block_tables: Vec<u32> = vec![2, 5, 1, 4, 0, 3];
        let kv_lens = [40usize, 37usize, 43usize];

        let mut arena = HostQsaLayerArena::new_heap(n_kv_heads, COLD_PAGE_TOKENS, 8);
        let mut ref_k: HashMap<(usize, usize), [f32; COLD_HEAD_DIM]> = HashMap::new();
        let mut ref_v: HashMap<(usize, usize), [f32; COLD_HEAD_DIM]> = HashMap::new();
        for s in 0..n_seqs {
            for pos in 0..kv_lens[s] {
                let lp = pos / COLD_PAGE_TOKENS;
                let pp = block_tables[s * max_pages_per_seq + lp] as usize;
                let tp = pos % COLD_PAGE_TOKENS;
                let k_f16: [f16; COLD_HEAD_DIM] = std::array::from_fn(|d| {
                    f16::from_f32((((s * 31 + pos * 7 + d) % 29) as f32 - 14.0) * 0.0625)
                });
                let v_f16: [f16; COLD_HEAD_DIM] = std::array::from_fn(|d| {
                    f16::from_f32((((s * 17 + pos * 11 + d * 3) % 23) as f32 - 11.0) * 0.0625)
                });
                let k_enc = encode_i8g64_row(&k_f16);
                let v_enc = encode_i8g64_row(&v_f16);
                arena.write_packed_token(pp, 0, tp, &k_enc, &v_enc).unwrap();
                let mut kd = [0.0f32; COLD_HEAD_DIM];
                let mut vd = [0.0f32; COLD_HEAD_DIM];
                decode_i8g64_row_into(&k_enc, &mut kd);
                decode_i8g64_row_into(&v_enc, &mut vd);
                ref_k.insert((s, pos), kd);
                ref_v.insert((s, pos), vd);
            }
        }

        let mut q = vec![f16::ZERO; n_tokens * n_q_heads * COLD_HEAD_DIM];
        for (i, v) in q.iter_mut().enumerate() {
            *v = f16::from_f32(((i % 19) as f32 - 9.0) * 0.0625);
        }
        let mut tok_seq = Vec::with_capacity(n_tokens);
        let mut tok_pos = Vec::with_capacity(n_tokens);
        let mut selected = vec![-1i32; n_tokens * topk];
        let mut n_selected = vec![0i32; n_tokens];
        for s in 0..n_seqs {
            for local in 0..q_len {
                let t = s * q_len + local;
                let pos = kv_lens[s] - q_len + local;
                tok_seq.push(s);
                tok_pos.push(Some(pos));
                let complete_blks = (pos + 1) / COLD_POOL_TOKENS;
                let pick = [0usize, 2, complete_blks - 2, complete_blks - 1];
                for (j, &b) in pick.iter().enumerate() {
                    selected[t * topk + j] = b as i32;
                }
                n_selected[t] = pick.len() as i32;
            }
        }

        let got = cpu_sparse_attention_i8g64(&CpuSparseAttnArgs {
            q: &q,
            arena: &arena,
            block_tables: &block_tables,
            max_pages_per_seq,
            selected: &selected,
            n_selected: &n_selected,
            tok_seq: &tok_seq,
            tok_pos: &tok_pos,
            n_tokens,
            n_q_heads,
            n_kv_heads,
            block_size: COLD_PAGE_TOKENS,
            topk,
            scale,
        });

        // Exact F32 two-pass reference over dequantized I8G64 tokens.
        for t in 0..n_tokens {
            let s = tok_seq[t];
            let pos = tok_pos[t].unwrap();
            let mut positions = Vec::new();
            for j in 0..n_selected[t] as usize {
                let blk = selected[t * topk + j] as usize;
                for o in 0..COLD_POOL_TOKENS {
                    positions.push(blk * COLD_POOL_TOKENS + o);
                }
            }
            let tail_start = ((pos + 1) / COLD_POOL_TOKENS) * COLD_POOL_TOKENS;
            for p in tail_start..=pos {
                positions.push(p);
            }
            for h in 0..n_q_heads {
                let q_row = t * n_q_heads + h;
                let q_sl = &q[q_row * COLD_HEAD_DIM..(q_row + 1) * COLD_HEAD_DIM];
                let mut scores = Vec::with_capacity(positions.len());
                let mut mx = f32::NEG_INFINITY;
                for &p in &positions {
                    let kr = &ref_k[&(s, p)];
                    let mut dot = 0.0f32;
                    for d in 0..COLD_HEAD_DIM {
                        dot += q_sl[d].to_f32() * scale * kr[d];
                    }
                    mx = mx.max(dot);
                    scores.push(dot);
                }
                let mut denom = 0.0f32;
                let mut out_ref = [0.0f32; COLD_HEAD_DIM];
                for (&p, &sc) in positions.iter().zip(&scores) {
                    let w = (sc - mx).exp();
                    denom += w;
                    let vr = &ref_v[&(s, p)];
                    for d in 0..COLD_HEAD_DIM {
                        out_ref[d] += w * vr[d];
                    }
                }
                let got_sl = &got[q_row * COLD_HEAD_DIM..(q_row + 1) * COLD_HEAD_DIM];
                for d in 0..COLD_HEAD_DIM {
                    let want = f16::from_f32(out_ref[d] / denom).to_f32();
                    assert!(
                        (got_sl[d].to_f32() - want).abs() <= 2e-3,
                        "t={t} h={h} d={d} got={} want={want}",
                        got_sl[d].to_f32()
                    );
                }
            }
        }
    }

    #[cfg(feature = "v100")]
    #[test]
    fn gpu_pack_scatter_and_attn_i8g64_match_cpu_reference() {
        use candle_core::Device;

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let n_tokens = 4usize;
        let n_q_heads = 6usize;
        let n_kv_heads = 1usize;
        let n_pools = 8usize;
        let cache_slots = 16usize;
        let topk = 6usize;
        let scale = 1.0f32 / (COLD_HEAD_DIM as f32).sqrt();

        let total_kv_tokens = n_pools * COLD_POOL_TOKENS;
        let mut k_f16 = vec![f16::ZERO; total_kv_tokens * n_kv_heads * COLD_HEAD_DIM];
        let mut v_f16 = vec![f16::ZERO; total_kv_tokens * n_kv_heads * COLD_HEAD_DIM];
        for i in 0..k_f16.len() {
            k_f16[i] = f16::from_f32(((i % 29) as f32 - 14.0) * 0.0625);
            v_f16[i] = f16::from_f32(((i % 23) as f32 - 11.0) * 0.0625);
        }
        let mut q_f16 = vec![f16::ZERO; n_tokens * n_q_heads * COLD_HEAD_DIM];
        for (i, v) in q_f16.iter_mut().enumerate() {
            *v = f16::from_f32(((i % 19) as f32 - 9.0) * 0.0625);
        }
        let mut remapped = vec![-1i32; n_tokens * topk];
        let mut n_sel = vec![0i32; n_tokens];
        for t in 0..n_tokens {
            for j in 0..topk {
                remapped[t * topk + j] = ((t + j) % n_pools) as i32;
            }
            n_sel[t] = topk as i32;
        }

        let gpu_out = gpu::run_gpu_pack_scatter_attn_roundtrip(
            &dev,
            &q_f16,
            &k_f16,
            &v_f16,
            &remapped,
            &n_sel,
            n_tokens,
            n_q_heads,
            n_kv_heads,
            n_pools,
            cache_slots,
            topk,
            scale,
        )
        .expect("GPU ColdQsaTier roundtrip failed");

        let mut arena = HostQsaLayerArena::new_heap(n_kv_heads, COLD_PAGE_TOKENS, 4);
        for p in 0..n_pools {
            for j in 0..COLD_POOL_TOKENS {
                let tok = p * COLD_POOL_TOKENS + j;
                let kr: [f16; COLD_HEAD_DIM] = k_f16
                    [tok * COLD_HEAD_DIM..(tok + 1) * COLD_HEAD_DIM]
                    .try_into()
                    .unwrap();
                let vr: [f16; COLD_HEAD_DIM] = v_f16
                    [tok * COLD_HEAD_DIM..(tok + 1) * COLD_HEAD_DIM]
                    .try_into()
                    .unwrap();
                arena
                    .write_packed_token(0, 0, tok, &encode_i8g64_row(&kr), &encode_i8g64_row(&vr))
                    .unwrap();
            }
        }
        let block_tables = vec![0u32; n_tokens];
        let tok_seq: Vec<usize> = (0..n_tokens).collect();
        let tok_pos: Vec<Option<usize>> = vec![Some(total_kv_tokens - 1); n_tokens];
        let cpu_out = cpu_sparse_attention_i8g64(&CpuSparseAttnArgs {
            q: &q_f16,
            arena: &arena,
            block_tables: &block_tables,
            max_pages_per_seq: 1,
            selected: &remapped,
            n_selected: &n_sel,
            tok_seq: &tok_seq,
            tok_pos: &tok_pos,
            n_tokens,
            n_q_heads,
            n_kv_heads,
            block_size: COLD_PAGE_TOKENS,
            topk,
            scale,
        });
        for i in 0..gpu_out.len() {
            let diff = (gpu_out[i].to_f32() - cpu_out[i].to_f32()).abs();
            assert!(
                diff <= 3e-3,
                "idx {i}: gpu={} cpu={} diff={diff}",
                gpu_out[i].to_f32(),
                cpu_out[i].to_f32()
            );
        }
    }

    #[test]
    fn mcast_miss_agreement_hash_detects_count_order_and_key_divergence() {
        let a = [(10u64, 0u32), (25, 1), (42, 2)];
        let same_keys_diff_slots = [(10u64, 7u32), (25, 8), (42, 9)];
        let reordered = [(10u64, 0u32), (42, 2), (25, 1)];
        let diff_key = [(10u64, 0u32), (25, 1), (43, 2)];
        let empty: [(u64, u32); 0] = [];

        let ha = hash_miss_pool_keys(&a);
        let hs = hash_miss_pool_keys(&same_keys_diff_slots);
        let hr = hash_miss_pool_keys(&reordered);
        let hd = hash_miss_pool_keys(&diff_key);
        let he = hash_miss_pool_keys(&empty);

        assert_eq!(ha, hs);
        assert_ne!(ha, hr);
        assert_ne!(ha, hd);
        assert!(should_use_mcast(
            a.len() as u64,
            ha,
            same_keys_diff_slots.len() as u64,
            hs
        ));
        assert!(!should_use_mcast(
            a.len() as u64,
            ha,
            reordered.len() as u64,
            hr
        ));
        assert!(!should_use_mcast(
            a.len() as u64,
            ha,
            diff_key.len() as u64,
            hd
        ));
        assert!(!should_use_mcast(0, he, 0, he));
        assert!(!should_use_mcast(0, he, a.len() as u64, ha));
    }
}
