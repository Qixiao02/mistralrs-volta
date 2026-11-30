//! Sliding active I8G64 latent KV tiering across V100 HBM (sink + hot ring) and NUMA-local DEVICEMAP Host-RAM.

use std::collections::VecDeque;

use candle_core::{Device, Result};

use crate::models::glm5_next::config::Glm5NextKvFormat;
#[cfg(any(feature = "v100", test))]
use crate::v100::glm5_mla_tier::BLOCK_KV_BYTES;
use crate::v100::glm5_mla_tier::{BLOCK_TOKENS, BLOCK_TOTAL_BYTES, LATENT_I8_ROW_BYTES};

#[cfg(feature = "v100")]
use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{Arc, Mutex, OnceLock},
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
        self as tier_kernels, DirEntry, TierBlockTable, TierGatherScratch, COMPACT_MIN_BASE_POOL,
        KPOOL, MAX_TIER_POOLS, SPARSE_GATHER_MIN_PAST, TOPK_POOLS, TOPK_TOKENS,
    },
};

pub const HOT_KV_TOKENS_ENV: &str = "GLM5_ACTIVE_HOT_KV_TOKENS";
pub const COLD_RAM_MIB_ENV: &str = "GLM5_ACTIVE_COLD_RAM_MIB";
pub const MAX_HOT_SEQS_ENV: &str = "GLM5_ACTIVE_MAX_HOT_SEQS";
pub const DEFAULT_HOT_GPU_TOKENS: usize = 65_536;
pub const MIN_HOT_GPU_TOKENS: usize = 8 * BLOCK_TOKENS;
pub const AUTO_TIER_MIN_CAPACITY_TOKENS: usize = 270_336;
pub const DEFAULT_TIERED_MAX_HOT_SEQS: usize = 8;
pub const DEFAULT_COLD_RAM_AUTO_DIVISOR: u64 = 4;
pub const DEFAULT_COLD_RAM_FALLBACK_MIB: usize = 8_192;
pub const DEFAULT_STANDALONE_TP_FALLBACK: usize = 8;
pub const KPOOL_BYTES_PER_TOKEN_PER_LAYER: usize = 64;
pub const COLD_BYTES_PER_TOKEN_PER_LAYER: usize = LATENT_I8_ROW_BYTES;
// Fixed buffers per LatentCache::new_kpool_only (latent[1,1,528] + ring[1,4,256]*2B + verify[16,256]*2B).
pub const TIERED_SEQ_FIXED_BYTES_PER_LAYER: usize = LATENT_I8_ROW_BYTES + 2_048 + 8_192;
// Rounded ceiling over CompactWorkspace (~68.69 MiB) shared once per GPU across layers and sequences.
pub const SHARED_COMPACT_WORKSPACE_RESERVE_BYTES: usize = 72 * 1024 * 1024;
const MIB_BYTES: usize = 1 << 20;
pub const SINK_BLOCKS: usize = 1;
pub const SINK_TOKENS: usize = SINK_BLOCKS * BLOCK_TOKENS;
pub const EVICT_LOOKAHEAD_BLOCKS: usize = 2;

pub const COLD_FRAME_BYTES: usize = 2 << 20;
pub const BLOCKS_PER_COLD_FRAME: usize = COLD_FRAME_BYTES / BLOCK_TOTAL_BYTES;
pub const FRAMES_PER_SUPER_SLAB: usize = 32;
pub const SUPER_SLAB_BYTES: usize = FRAMES_PER_SUPER_SLAB * COLD_FRAME_BYTES;
pub const BLOCKS_PER_SUPER_SLAB: usize = FRAMES_PER_SUPER_SLAB * BLOCKS_PER_COLD_FRAME;

#[cfg(feature = "v100")]
const PREFILL_SUBTILE_ROWS: usize = 64;
#[cfg(feature = "v100")]
const MAX_SUBTILE_TAIL_TOKENS: usize = 3 + PREFILL_SUBTILE_ROWS;
#[cfg(feature = "v100")]
const COMPACT_WORKSPACE_TOKENS: usize =
    (PREFILL_SUBTILE_ROWS * TOPK_POOLS + COMPACT_MIN_BASE_POOL) * KPOOL + MAX_SUBTILE_TAIL_TOKENS;
#[cfg(feature = "v100")]
const PAGE_FAULT_STRIDE_BYTES: usize = 4096;

const _: () = assert!(BLOCKS_PER_COLD_FRAME == 3);
const _: () = assert!(BLOCK_TOTAL_BYTES.is_multiple_of(16));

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
    Free { wait_before_reuse: bool },
    Active { block_idx: usize },
    Evicting { block_idx: usize, cold_slot: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanAction {
    MapSink {
        block_idx: usize,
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

/// Pure state machine managing HBM sink block 0, sliding HBM hot ring, lookahead DtoH eviction, and cold freelist.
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
    sink_initialized: bool,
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
            sink_initialized: false,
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

    pub fn allocated_cold_slots(&self) -> usize {
        self.next_cold_slot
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
        self.ring_states.fill(RingSlotState::Free {
            wait_before_reuse: false,
        });
    }

    pub fn reset_releasing_cold_slots(&mut self) {
        self.reset_after_sync();
        self.cold_free.clear();
        self.next_cold_slot = 0;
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

    pub fn prepare_window<F>(
        &mut self,
        write_start_tok: usize,
        write_len_tok: usize,
        sealed_before_tok: usize,
        mut is_evict_complete: F,
    ) -> candle_core::Result<Vec<PlanAction>>
    where
        F: FnMut(usize) -> bool,
    {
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
                self.ring_states[ring_slot] = RingSlotState::Free {
                    wait_before_reuse: false,
                };
                self.residency[block_idx] = BlockResidency::Cold { cold_slot };
                actions.push(PlanAction::FinishEvict {
                    block_idx,
                    cold_slot,
                });
            } else {
                remaining_evicting.push_back(ring_slot);
            }
        }
        self.evicting_fifo = remaining_evicting;

        if write_len_tok == 0 {
            return Ok(actions);
        }

        let sealed_blocks = sealed_before_tok / BLOCK_TOKENS;
        let need_end_block = (write_start_tok + write_len_tok)
            .div_ceil(BLOCK_TOKENS)
            .min(self.cfg.max_blocks);
        let first_map_block = 1usize;

        for blk in first_map_block..need_end_block {
            if !matches!(self.residency[blk], BlockResidency::Unmapped) {
                continue;
            }

            while self.active_fifo.len() >= self.cfg.hot_window_blocks {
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
                    self.cfg.hot_window_blocks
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

        Ok(actions)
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
struct ColdSuperSlab {
    host_ptr: *mut u8,
    dev_ptr: u64,
    #[cfg(unix)]
    registered: bool,
}

// Safety: ColdSuperSlab owns its pinned host memory allocation and is only accessed behind a mutex.
#[cfg(feature = "v100")]
unsafe impl Send for ColdSuperSlab {}

#[cfg(feature = "v100")]
impl ColdSuperSlab {
    fn allocate(context: &Arc<CudaContext>) -> Result<Self> {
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
            let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
            if let Err(err) =
                unsafe { sys::cuMemHostRegister_v2(raw, SUPER_SLAB_BYTES, flags) }.result()
            {
                unsafe { libc::free(raw) };
                return Err(candle_core::Error::wrap(err));
            }
            let mut dev_ptr: sys::CUdeviceptr = 0;
            if let Err(err) =
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, raw, 0) }.result()
            {
                unsafe {
                    let _ = sys::cuMemHostUnregister(raw);
                    libc::free(raw);
                }
                return Err(candle_core::Error::wrap(err));
            }
            Ok(Self {
                host_ptr: bytes_ptr,
                dev_ptr: dev_ptr as u64,
                registered: true,
            })
        }
        #[cfg(not(unix))]
        {
            let mut raw: *mut c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            unsafe { sys::cuMemHostAlloc(&mut raw, SUPER_SLAB_BYTES, flags) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            let mut dev_ptr: sys::CUdeviceptr = 0;
            if let Err(err) =
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, raw, 0) }.result()
            {
                unsafe {
                    let _ = sys::cuMemFreeHost(raw);
                }
                return Err(candle_core::Error::wrap(err));
            }
            Ok(Self {
                host_ptr: raw.cast::<u8>(),
                dev_ptr: dev_ptr as u64,
            })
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

    pub fn allocated_slabs(&self) -> usize {
        self.allocated_slabs
    }
}

#[cfg(feature = "v100")]
struct SharedDevicemapColdArena {
    slabs: Vec<ColdSuperSlab>,
    alloc: ColdSlotAllocator,
    context: Arc<CudaContext>,
}

#[cfg(feature = "v100")]
impl SharedDevicemapColdArena {
    fn new(context: Arc<CudaContext>, budget_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            alloc: ColdSlotAllocator::from_budget_bytes(budget_bytes),
            context,
        }
    }

    fn set_budget_bytes(&mut self, budget_bytes: usize) {
        self.alloc.set_budget_bytes(budget_bytes);
    }

    fn alloc_slot(&mut self) -> Result<usize> {
        let slot = self.alloc.alloc_slot()?;
        let slab_idx = slot / BLOCKS_PER_SUPER_SLAB;
        while self.slabs.len() <= slab_idx {
            match ColdSuperSlab::allocate(&self.context) {
                Ok(slab) => self.slabs.push(slab),
                Err(err) => {
                    self.alloc.rollback_failed_slot(slot, self.slabs.len());
                    return Err(err);
                }
            }
        }
        Ok(slot)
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
        let kv_dev_ptr = slab.dev_ptr + byte_offset as u64;
        let scale_dev_ptr = kv_dev_ptr + BLOCK_KV_BYTES as u64;
        (host_ptr, kv_dev_ptr, scale_dev_ptr)
    }
}

#[cfg(feature = "v100")]
impl Drop for SharedDevicemapColdArena {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        for slab in self.slabs.drain(..) {
            #[cfg(unix)]
            unsafe {
                if slab.registered {
                    let _ = sys::cuMemHostUnregister(slab.host_ptr.cast());
                }
                libc::free(slab.host_ptr.cast());
            }
            #[cfg(not(unix))]
            unsafe {
                let _ = sys::cuMemFreeHost(slab.host_ptr.cast());
            }
        }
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
    if let Some(arenas_mutex) = SHARED_COLD_ARENAS.get() {
        let existing = arenas_mutex
            .lock()
            .map_err(|_| candle_core::Error::Msg("shared cold arena registry poisoned".into()))?
            .get(&gpu_id)
            .cloned();
        if let Some(arena_mutex) = existing {
            arena_mutex
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?
                .set_budget_bytes(mib.saturating_mul(MIB_BYTES));
        }
    }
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
struct CompactWorkspace {
    compact_latent_i8: Tensor,
    compact_cap: usize,
    remapped_pools: Tensor,
    remapped_tokens: Tensor,
    unique_pools: Tensor,
    unique_count: Tensor,
    compact_past: Tensor,
}

#[cfg(feature = "v100")]
impl CompactWorkspace {
    fn new(device: &Device) -> Result<Self> {
        let compact_cap = COMPACT_WORKSPACE_TOKENS;
        Ok(Self {
            compact_latent_i8: Tensor::zeros(
                (1, compact_cap, LATENT_I8_ROW_BYTES),
                DType::U8,
                device,
            )?,
            compact_cap,
            remapped_pools: Tensor::zeros((PREFILL_SUBTILE_ROWS, TOPK_POOLS), DType::I32, device)?,
            remapped_tokens: Tensor::zeros(
                (PREFILL_SUBTILE_ROWS, TOPK_TOKENS),
                DType::I32,
                device,
            )?,
            unique_pools: Tensor::zeros(MAX_TIER_POOLS, DType::I32, device)?,
            unique_count: Tensor::zeros(1, DType::I32, device)?,
            compact_past: Tensor::zeros(1, DType::I32, device)?,
        })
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
    planner: TierBlockPlanner,
    hbm_sink: sys::CUdeviceptr,
    hbm_ring: sys::CUdeviceptr,
    d_kv_dir: sys::CUdeviceptr,
    d_scale_dir: sys::CUdeviceptr,
    offload_stream: sys::CUstream,
    compute_ready: sys::CUevent,
    evict_done: Vec<sys::CUevent>,
    cold_arena: Arc<Mutex<SharedDevicemapColdArena>>,
    local_to_global_cold: Vec<Option<usize>>,
    workspace: Arc<Mutex<CompactWorkspace>>,
    context: Arc<CudaContext>,
}

#[cfg(feature = "v100")]
unsafe impl Send for ColdLatentTierInner {}

#[cfg(feature = "v100")]
impl ColdLatentTierInner {
    fn new(device: &Device, cfg: TierConfig) -> Result<Self> {
        let cuda_dev = device.as_cuda_device()?;
        let context = cuda_dev.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;

        let sink_bytes = cfg.sink_blocks * BLOCK_TOTAL_BYTES;
        let ring_bytes = cfg.ring_slots * BLOCK_TOTAL_BYTES;
        let dir_bytes = cfg.max_blocks * std::mem::size_of::<u64>();

        let mut hbm_sink: sys::CUdeviceptr = 0;
        let mut hbm_ring: sys::CUdeviceptr = 0;
        let mut d_kv_dir: sys::CUdeviceptr = 0;
        let mut d_scale_dir: sys::CUdeviceptr = 0;

        unsafe {
            sys::cuMemAlloc_v2(&mut hbm_sink, sink_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemAlloc_v2(&mut hbm_ring, ring_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemAlloc_v2(&mut d_kv_dir, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemAlloc_v2(&mut d_scale_dir, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8_v2(d_kv_dir, 0, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemsetD8_v2(d_scale_dir, 0, dir_bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }

        let offload_stream = result::stream::create(result::stream::StreamKind::NonBlocking)
            .map_err(candle_core::Error::wrap)?;
        let make_event = || {
            result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                .map_err(candle_core::Error::wrap)
        };
        let compute_ready = make_event()?;
        let mut evict_done = Vec::with_capacity(cfg.ring_slots);
        for _ in 0..cfg.ring_slots {
            evict_done.push(make_event()?);
        }

        let cold_arena = shared_cold_arena(device, &context)?;
        let workspace = shared_compact_workspace(device)?;
        Ok(Self {
            planner: TierBlockPlanner::new(cfg),
            hbm_sink,
            hbm_ring,
            d_kv_dir,
            d_scale_dir,
            offload_stream,
            compute_ready,
            evict_done,
            cold_arena,
            local_to_global_cold: Vec::new(),
            workspace,
            context,
        })
    }

    fn release_all_cold_slots(&mut self) {
        let to_release: Vec<usize> = self
            .local_to_global_cold
            .iter_mut()
            .filter_map(Option::take)
            .collect();
        self.local_to_global_cold.clear();
        if !to_release.is_empty() {
            if let Ok(mut arena) = self.cold_arena.lock() {
                arena.release_slots(&to_release);
            }
        }
    }

    fn sink_ptrs(&self) -> (u64, u64) {
        let kv = self.hbm_sink as u64;
        (kv, kv + BLOCK_KV_BYTES as u64)
    }

    fn ring_slot_ptrs(&self, ring_slot: usize) -> (u64, u64) {
        let kv = self.hbm_ring as u64 + (ring_slot * BLOCK_TOTAL_BYTES) as u64;
        (kv, kv + BLOCK_KV_BYTES as u64)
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
        let cu_compute = cuda_stream.cu_stream();
        let evict_events = &self.evict_done;
        let actions = self.planner.prepare_window(
            write_start_tok,
            write_len_tok,
            sealed_before_tok,
            |ring_slot| unsafe {
                sys::cuEventQuery(evict_events[ring_slot]) == sys::CUresult::CUDA_SUCCESS
            },
        )?;
        if actions.is_empty() {
            return Ok(());
        }

        // Resolve all cold slot allocations before issuing CUDA DMAs or directory writes.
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
            let mut arena = self
                .cold_arena
                .lock()
                .map_err(|_| candle_core::Error::Msg("shared cold arena mutex poisoned".into()))?;
            for action in &actions {
                let local_slot = match *action {
                    PlanAction::StartEvict { cold_slot, .. } => {
                        if cold_slot >= self.local_to_global_cold.len() {
                            self.local_to_global_cold.resize(cold_slot + 1, None);
                        }
                        if self.local_to_global_cold[cold_slot].is_none() {
                            let global_slot = arena.alloc_slot()?;
                            self.local_to_global_cold[cold_slot] = Some(global_slot);
                        }
                        cold_slot
                    }
                    PlanAction::FinishEvict { cold_slot, .. }
                    | PlanAction::WaitAndFinishEvict { cold_slot, .. } => cold_slot,
                    PlanAction::MapSink { .. } | PlanAction::MapHot { .. } => continue,
                };
                if resolved_cold.iter().any(|&(k, _)| k == local_slot) {
                    continue;
                }
                let global_slot = self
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
                    let (kv_ptr, scale_ptr) = self.sink_ptrs();
                    dir_updates.push(DirEntry {
                        block_idx,
                        kv_ptr,
                        scale_ptr,
                    });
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
                    let (host_dst, _, _) = lookup_cold(cold_slot);
                    let (hbm_src, _) = self.ring_slot_ptrs(ring_slot);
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
                    let (kv_ptr, scale_ptr) = self.ring_slot_ptrs(ring_slot);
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
        )
    }
}

#[cfg(feature = "v100")]
impl Drop for ColdLatentTierInner {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            self.release_all_cold_slots();
            return;
        }
        unsafe {
            let _ = sys::cuStreamSynchronize(self.offload_stream);
        }
        // Release global cold slots only after syncing offload DMAs.
        self.release_all_cold_slots();
        unsafe {
            for &ev in &self.evict_done {
                let _ = result::event::destroy(ev);
            }
            let _ = result::event::destroy(self.compute_ready);
            let _ = result::stream::destroy(self.offload_stream);
            let _ = sys::cuMemFree_v2(self.d_kv_dir);
            let _ = sys::cuMemFree_v2(self.d_scale_dir);
            let _ = sys::cuMemFree_v2(self.hbm_ring);
            let _ = sys::cuMemFree_v2(self.hbm_sink);
        }
    }
}

#[cfg(feature = "v100")]
#[derive(Clone)]
pub(crate) struct ColdLatentTier {
    inner: Arc<Mutex<ColdLatentTierInner>>,
}

#[cfg(feature = "v100")]
impl std::fmt::Debug for ColdLatentTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cfg = self.inner.lock().ok().map(|g| g.planner.config());
        f.debug_struct("ColdLatentTier")
            .field("config", &cfg)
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
        Ok(Some(Self {
            inner: Arc::new(Mutex::new(ColdLatentTierInner::new(device, cfg)?)),
        }))
    }

    pub(super) fn reset(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.context.bind_to_thread().is_ok() {
                unsafe {
                    let _ = sys::cuStreamSynchronize(guard.offload_stream);
                    for &ev in &guard.evict_done {
                        let _ = sys::cuEventSynchronize(ev);
                    }
                }
            }
            guard.release_all_cold_slots();
            guard.planner.reset_releasing_cold_slots();
        }
    }

    pub(super) fn grow(&self, new_tokens: usize, device: &Device) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
        guard.grow_directory(new_tokens, device)
    }

    pub(super) fn prepare_step(
        &self,
        past: usize,
        new_tokens: usize,
        device: &Device,
    ) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
        // Keep up to EVICT_LOOKAHEAD_BLOCKS extra blocks mapped ahead so captured decode graphs cross 1024 boundaries safely.
        let lookahead = if new_tokens <= MAX_VERIFY_ROW_LOOKAHEAD_LIMIT {
            BLOCK_TOKENS
        } else {
            0
        };
        let cap = guard.planner.config().capacity_tokens();
        let map_len = (new_tokens + lookahead).min(cap.saturating_sub(past));
        guard.prepare_window(past, map_len, past, device)
    }

    pub(super) fn finish(
        &self,
        xp: &Tensor,
        w: &FinishWeights<'_>,
        store: &LatentCache,
        step: Step,
    ) -> Result<Finished> {
        self.prepare_step(step.past, step.tokens, xp.device())?;
        let table = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .block_table();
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
        let table = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .block_table();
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
        let (table, ws_arc) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?;
            (guard.block_table(), guard.workspace.clone())
        };
        let ws = ws_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("compact workspace mutex poisoned".into()))?;

        let d_past_ptr = store.past_device_ptr(step)?;
        if topk.is_none() || (d_past_ptr == 0 && step.past < SPARSE_GATHER_MIN_PAST) {
            tier_kernels::gather_dense_prefix(
                table,
                step,
                d_past_ptr,
                &ws.compact_latent_i8,
                ws.compact_cap,
                device,
            )?;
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
        let total_rows = step.rows();
        if total_rows <= PREFILL_SUBTILE_ROWS {
            return self.run_sparse_subtile(
                &ws, table, q_abs, store, topk_all, token_mode, step, d_past_ptr, scale, planned,
            );
        }

        let mut parts = Vec::with_capacity(total_rows.div_ceil(PREFILL_SUBTILE_ROWS));
        let mut offset = 0usize;
        while offset < total_rows {
            let sub_rows = PREFILL_SUBTILE_ROWS.min(total_rows - offset);
            let sub_q = q_abs.narrow(0, offset, sub_rows)?.contiguous()?;
            let sub_topk = topk_all.narrow(0, offset, sub_rows)?.contiguous()?;
            let sub_step = Step {
                batch: 1,
                tokens: sub_rows,
                past: step.past + offset,
            };
            parts.push(self.run_sparse_subtile(
                &ws, table, &sub_q, store, &sub_topk, token_mode, sub_step, 0, scale, planned,
            )?);
            offset += sub_rows;
        }
        Tensor::cat(&parts, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sparse_subtile(
        &self,
        ws: &CompactWorkspace,
        table: TierBlockTable,
        q_abs: &Tensor,
        store: &LatentCache,
        topk_in: &Tensor,
        token_mode: bool,
        step: Step,
        d_past_ptr: u64,
        scale: f32,
        planned: AttnRows,
    ) -> Result<Tensor> {
        let rows = step.rows();
        let remapped_view = if token_mode {
            ws.remapped_tokens.narrow(0, 0, rows)?
        } else {
            ws.remapped_pools.narrow(0, 0, rows)?
        };
        let scratch = TierGatherScratch {
            remapped_topk: &remapped_view,
            unique_pools: &ws.unique_pools,
            unique_count: &ws.unique_count,
            compact_past: &ws.compact_past,
            compact_latent_i8: &ws.compact_latent_i8,
            compact_cap: ws.compact_cap,
        };
        let layout = tier_kernels::union_gather_remap(
            table,
            topk_in,
            token_mode,
            step,
            d_past_ptr,
            &scratch,
            q_abs.device(),
        )?;
        let sel_pools = if token_mode {
            // Every 4th remapped token index shifted right by 2 recovers its compact pool id.
            let remapped_2d = remapped_view.reshape((rows, TOPK_POOLS, KPOOL))?;
            let first_tok = remapped_2d.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
            (first_tok.to_dtype(DType::F32)? * 0.25)?
                .floor()?
                .to_dtype(DType::I32)?
        } else {
            remapped_view
        };
        let bound_past = if d_past_ptr != 0 {
            Some(ws.compact_past.clone())
        } else {
            None
        };
        let compact_store = LatentCache::from_compact_parts(
            ws.compact_latent_i8.clone(),
            ws.compact_cap,
            store.kpool().clone(),
            store.ring().clone(),
            store.verify_scratch().clone(),
            bound_past,
            store.verify_pass(),
        );
        let compact_step = Step {
            batch: 1,
            tokens: step.tokens,
            past: layout.compact_s_prev,
        };
        kernels::attention(
            q_abs,
            &compact_store,
            Some(&sel_pools),
            compact_step,
            scale,
            planned,
        )
    }

    pub(super) fn capture_span(&self, start: usize, len: usize, device: &Device) -> Result<Tensor> {
        let table = self
            .inner
            .lock()
            .map_err(|_| candle_core::Error::Msg("cold latent tier mutex poisoned".into()))?
            .block_table();
        tier_kernels::pack_span(table, start, len, device)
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
            {
                let mut guard = self.inner.lock().map_err(|_| {
                    candle_core::Error::Msg("cold latent tier mutex poisoned".into())
                })?;
                guard.prepare_window(cur_off, take, cur_off, device)?;
                let table = guard.block_table();
                let sub = latent.narrow(1, done, take)?.contiguous()?;
                tier_kernels::unpack_span(table, cur_off, &sub, take, device)?;
            }
            done += take;
        }
        Ok(())
    }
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
        Ok((LatentCache::new_kpool_only(device, tokens)?, Some(tier)))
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
        let grown = LatentCache::new_kpool_only(&device, tokens)?;
        copy_kpool(store, &grown)?;
        tier.grow(tokens, &device)?;
        device.synchronize()?;
        *store = grown;
        return Ok(true);
    }
    let Some(tier) = ColdLatentTier::maybe_new(&device, store.batch(), tokens, store.format())?
    else {
        return Ok(false);
    };
    let grown = LatentCache::new_kpool_only(&device, tokens)?;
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
        gather_compact_cpu, BitsetUnionEngine, BLOCK_MASK, BLOCK_SCALE_BYTES, BLOCK_SHIFT, KPOOL,
        KV_DIM, LATENT_GROUP, LATENT_GROUPS, LATENT_I8_ROW_BYTES, LATENT_SCALE_BYTES,
        POOLS_PER_BLOCK, SPARSE_GATHER_MIN_PAST, TOPK_POOLS,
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
}
