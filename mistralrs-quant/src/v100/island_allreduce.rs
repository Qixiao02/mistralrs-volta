//! Dual-island hierarchical SM70 all-reduce across two NVLink2 cliques bridged by host DEVICEMAP memory;
//! see `kernels/v100/v100_island_allreduce.cu`.

use candle_core::DType;
#[cfg(test)]
use half::f16;

/// Set to `0` (or `off`/`false`) to disable the dual-island hierarchical all-reduce path.
pub(crate) const ENABLE_ENV: &str = "MISTRALRS_V100_ISLAND_ALLREDUCE";
/// Opt-in for multi-process `/dev/shm` host bridge; Strict-IOMMU hosts automatically use DMA bounce buffers.
pub(crate) const IPC_ENABLE_ENV: &str = "MISTRALRS_V100_ISLAND_IPC";
/// Alias used by the multi-stage / TP8 serve launcher.
pub(crate) const IPC_ENABLE_ALT_ENV: &str = "MISTRALRS_V100_ISLAND_ALLREDUCE_IPC";
/// Short alias for enabling dual-island hierarchical all-reduce.
pub(crate) const ENABLE_SHORT_ENV: &str = "MISTRALRS_V100_ISLAND_AR";
/// Master hierarchical TP8 switches across GLM-5.3, Qwen3.8, and DeepSeek-V4.1.
pub(crate) const HIERARCHICAL_TP8_ENV: &str = "GLM5_HIERARCHICAL_TP8";
pub(crate) const QWEN_HIERARCHICAL_TP8_ENV: &str = "QWEN_HIERARCHICAL_TP8";
pub(crate) const DSV41_HIERARCHICAL_TP8_ENV: &str = "DSV41_HIERARCHICAL_TP8";
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) const COMPRESS_ENV: &str = "MISTRALRS_V100_ISLAND_AR_COMPRESS";
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) const PREFILL_BITS_ENV: &str = "MISTRALRS_V100_ISLAND_AR_PREFILL_BITS";

const PACK_BYTES: usize = 16;
#[cfg_attr(not(test), allow(dead_code))]
const CTA_PACKS: usize = 64;
#[cfg_attr(not(test), allow(dead_code))]
const MAX_BYTES: usize = 512 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const QUAD_SMALL_MAX_BYTES: usize = 128 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_MAX_BYTES: usize = 128 * 1024 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const DMA_SLOT_BYTES: usize = 512 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const DMA_TAIL_SLICE_BYTES: usize = 256 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const DMA_LARGE_SLICE_MIN_BYTES: usize = 1536 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const DMA_RING_SLOTS: usize = 16;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const DMA_RING_MASK: u32 = (DMA_RING_SLOTS - 1) as u32;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const DMA_FLAG_STRIDE: usize = 64;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const DMA_FLAG_BYTES: usize = 4096;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const ZC_PROXY_SLOT_BYTES: usize = 512 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) const ZC_INT8_ENV: &str = "MISTRALRS_V100_ISLAND_AR_ZC_INT8";
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const ZC_INT8_MIN_BYTES: usize = 32 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const COMPRESS_MIN_BYTES: usize = 1024 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_CHUNK_BYTES: usize = 64 * 1024 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_SCATTER_PACKS: usize = LARGE_CHUNK_BYTES / PACK_BYTES;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_STRIPE_PACKS: usize = LARGE_SCATTER_PACKS / 2;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const LARGE_HALF_STRIPE_PACKS: usize = LARGE_STRIPE_PACKS / 2;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_HALF_CHUNK_BYTES: usize = 32 * 1024 * 1024;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_HALF_SCATTER_PACKS: usize = LARGE_SCATTER_PACKS / 2;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_QUARTER_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const _: () = assert!(LARGE_QUARTER_CHUNK_BYTES == LARGE_HALF_STRIPE_PACKS * PACK_BYTES);
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_QUARTER_SCATTER_PACKS: usize = LARGE_SCATTER_PACKS / 4;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const P2P_LARGE_AG_MIN_BYTES: usize = 16 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT8_SB_IN_PACKS: usize = 16;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT8_SB_OUT_PACKS: usize = 9;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT8_SB_OUT_BYTES: usize = INT8_SB_OUT_PACKS * PACK_BYTES;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT6_SB_OUT_BYTES: usize = 7 * PACK_BYTES;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT5_SB_OUT_BYTES: usize = 6 * PACK_BYTES;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const INT4_SB_OUT_BYTES: usize = 5 * PACK_BYTES;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const COMPRESS_NONE: i32 = 0;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const COMPRESS_INT8: i32 = 1;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const COMPRESS_INT6: i32 = 2;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const COMPRESS_INT5: i32 = 3;
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
const COMPRESS_INT4: i32 = 4;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const LARGE_STRIPE_Q_PACKS: usize =
    LARGE_STRIPE_PACKS.div_ceil(INT8_SB_IN_PACKS) * INT8_SB_OUT_PACKS;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const SPIN_BEFORE_YIELD: u32 = 65_536;
#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
const ZC_PROXY_IDLE_SPINS: u32 = 15_000_000;
#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
const ZC_PROXY_WARM_ITERS: u32 = 400;
#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
const ZC_PROXY_WARM_SLEEP_US: u64 = 50;
#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
const ZC_PROXY_IDLE_SLEEP_US: u64 = 1_000;
#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
const ZC_PROXY_PIN_SLOT: usize = 5;
#[cfg_attr(not(test), allow(dead_code))]
const RING_SLOTS: usize = 4;
#[cfg_attr(not(test), allow(dead_code))]
const RING_MASK: u32 = (RING_SLOTS - 1) as u32;
#[cfg_attr(not(test), allow(dead_code))]
const MAX_ISLANDS: usize = 4;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const MAX_CLIQUE: usize = 4;
#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
const MAX_DMA_RANKS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum IslandElement {
    F16 = 0,
    F32 = 1,
}

impl IslandElement {
    pub(crate) fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::F32 => Some(Self::F32),
            _ => None,
        }
    }

    pub(crate) fn pair(in_dtype: DType, out_dtype: DType) -> Option<(Self, Self)> {
        let input = Self::of(in_dtype)?;
        let output = match (in_dtype, out_dtype) {
            (a, b) if a == b => Self::of(b)?,
            (DType::F32, DType::F16) => Self::F16,
            _ => return None,
        };
        Some((input, output))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IslandTopology {
    pub(crate) world: usize,
    pub(crate) clique_size: usize,
    pub(crate) num_islands: usize,
}

impl IslandTopology {
    pub(crate) const fn for_world(world: usize) -> Option<Self> {
        match world {
            8 => Some(Self {
                world: 8,
                clique_size: 4,
                num_islands: 2,
            }),
            4 => Some(Self {
                world: 4,
                clique_size: 2,
                num_islands: 2,
            }),
            _ => None,
        }
    }

    #[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
    pub(crate) const fn for_world_and_clique(world: usize, clique_size: usize) -> Option<Self> {
        match (world, clique_size) {
            (8, 4) => Some(Self {
                world: 8,
                clique_size: 4,
                num_islands: 2,
            }),
            (8, 2) => Some(Self {
                world: 8,
                clique_size: 2,
                num_islands: 4,
            }),
            (4, 2) => Some(Self {
                world: 4,
                clique_size: 2,
                num_islands: 2,
            }),
            _ => None,
        }
    }

    pub(crate) const fn island(self, rank: usize) -> usize {
        rank / self.clique_size
    }

    pub(crate) const fn lane(self, rank: usize) -> usize {
        rank % self.clique_size
    }

    pub(crate) const fn clique_start(self, island: usize) -> usize {
        island * self.clique_size
    }

    #[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
    pub(crate) fn rank_locally_eligible(
        self,
        rank: usize,
        mut can_access_peer: impl FnMut(usize) -> bool,
    ) -> bool {
        if rank >= self.world {
            return false;
        }
        let start = self.clique_start(self.island(rank));
        (start..start + self.clique_size)
            .filter(|&peer| peer != rank)
            .all(&mut can_access_peer)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn validate_peer_matrix(world: usize, matrix: &[Vec<bool>]) -> Option<Self> {
        let topo = Self::for_world(world)?;
        if matrix.len() != world || matrix.iter().any(|row| row.len() != world) {
            return None;
        }
        let ok = (0..world).all(|r| topo.rank_locally_eligible(r, |peer| matrix[r][peer]));
        ok.then_some(topo)
    }
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl", unix))),
    allow(dead_code)
)]
pub(crate) fn bridge_half_ranges(
    total_len: usize,
    split: usize,
) -> ((usize, usize), (usize, usize)) {
    let s = split.min(total_len);
    ((0, s), (s, total_len))
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn parse_linux_cpulist(spec: &str) -> Option<Vec<usize>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut cpus = Vec::new();
    for part in trimmed.split(',') {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = item.split_once('-') {
            let lo: usize = lo_s.trim().parse().ok()?;
            let hi: usize = hi_s.trim().parse().ok()?;
            if lo > hi || hi - lo > 4096 {
                return None;
            }
            cpus.extend(lo..=hi);
        } else {
            let cpu: usize = item.parse().ok()?;
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn intersect_numa_cpus(allowed: &[usize], node_cpus: Option<&[usize]>) -> Vec<usize> {
    if let Some(nc) = node_cpus {
        let filtered: Vec<usize> = allowed
            .iter()
            .copied()
            .filter(|c| nc.binary_search(c).is_ok())
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
    }
    allowed.to_vec()
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn select_numa_core_for_rank(
    allowed: &[usize],
    node_cpus: Option<&[usize]>,
    local_idx: usize,
    peers_on_node: usize,
    slot_offset: usize,
) -> Option<usize> {
    let pool = intersect_numa_cpus(allowed, node_cpus);
    if pool.is_empty() {
        return None;
    }
    let peers = peers_on_node.max(1);
    let idx = local_idx % peers;
    if pool.len() >= peers {
        let stride = pool.len() / peers;
        let rem = pool.len() % peers;
        let start = idx * stride + idx.min(rem);
        let len = stride + usize::from(idx < rem);
        Some(pool[start + (slot_offset % len)])
    } else {
        Some(pool[(idx + slot_offset) % pool.len()])
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) fn env_flag_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
    )
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn env_force_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("force")
    )
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) fn env_opt_in_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("force")
    )
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) fn island_env_enabled() -> bool {
    env_flag_enabled(std::env::var(ENABLE_ENV).ok().as_deref())
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn resolve_island_ipc_enabled(
    enable_val: Option<&str>,
    ipc_primary: Option<&str>,
    ipc_alt: Option<&str>,
) -> bool {
    if !env_flag_enabled(enable_val) {
        return false;
    }
    match ipc_primary.or(ipc_alt) {
        Some(v) => env_opt_in_enabled(Some(v)),
        None => env_opt_in_enabled(enable_val),
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn resolve_island_ipc_forced(
    enable_val: Option<&str>,
    ipc_primary: Option<&str>,
    ipc_alt: Option<&str>,
) -> bool {
    if !env_flag_enabled(enable_val) {
        return false;
    }
    match ipc_primary.or(ipc_alt) {
        Some(v) => env_force_enabled(Some(v)),
        None => env_force_enabled(enable_val),
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn resolve_island_ipc_with_htp8(
    enable_val: Option<&str>,
    ipc_primary: Option<&str>,
    ipc_alt: Option<&str>,
    htp8_val: Option<&str>,
) -> bool {
    if !env_flag_enabled(enable_val) {
        return false;
    }
    match ipc_primary.or(ipc_alt) {
        Some(v) => env_opt_in_enabled(Some(v)),
        None => env_opt_in_enabled(enable_val) || env_opt_in_enabled(htp8_val),
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn island_ipc_env_enabled() -> bool {
    let any_htp8 = [
        HIERARCHICAL_TP8_ENV,
        QWEN_HIERARCHICAL_TP8_ENV,
        DSV41_HIERARCHICAL_TP8_ENV,
        ENABLE_SHORT_ENV,
    ]
    .iter()
    .any(|k| env_opt_in_enabled(std::env::var(k).ok().as_deref()));
    resolve_island_ipc_with_htp8(
        std::env::var(ENABLE_ENV).ok().as_deref(),
        std::env::var(IPC_ENABLE_ENV).ok().as_deref(),
        std::env::var(IPC_ENABLE_ALT_ENV).ok().as_deref(),
        any_htp8.then_some("1"),
    )
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn island_ipc_env_forced() -> bool {
    resolve_island_ipc_forced(
        std::env::var(ENABLE_ENV).ok().as_deref(),
        std::env::var(IPC_ENABLE_ENV).ok().as_deref(),
        std::env::var(IPC_ENABLE_ALT_ENV).ok().as_deref(),
    )
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) fn island_compress_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_opt_in_enabled(std::env::var(COMPRESS_ENV).ok().as_deref()))
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
pub(crate) fn parse_prefill_compress_mode(val: Option<&str>) -> i32 {
    match val.map(str::trim) {
        Some("4") => COMPRESS_INT4,
        Some("5") => COMPRESS_INT5,
        Some("6") => COMPRESS_INT6,
        Some("8") => COMPRESS_INT8,
        Some("0" | "16" | "off" | "false") => COMPRESS_NONE,
        _ => COMPRESS_INT5,
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
pub(crate) fn island_prefill_compress_mode() -> i32 {
    static MODE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !island_compress_enabled() {
            return COMPRESS_NONE;
        }
        parse_prefill_compress_mode(std::env::var(PREFILL_BITS_ENV).ok().as_deref())
    })
}

#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
pub(crate) const fn compress_comm_bytes(stripe_packs: usize, mode: i32) -> usize {
    match mode {
        COMPRESS_INT4 => stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT4_SB_OUT_BYTES,
        COMPRESS_INT5 => stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT5_SB_OUT_BYTES,
        COMPRESS_INT6 => stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT6_SB_OUT_BYTES,
        COMPRESS_INT8 => stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT8_SB_OUT_BYTES,
        _ => stripe_packs * PACK_BYTES,
    }
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn island_zc_int8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(ZC_INT8_ENV) {
        Ok(raw) => env_flag_enabled(Some(raw.as_str())),
        Err(_) => island_compress_enabled(),
    })
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn cmdline_disables_strict_iommu(cmdline: &str) -> bool {
    cmdline.split_whitespace().any(|tok| {
        tok.eq_ignore_ascii_case("iommu=pt")
            || tok.eq_ignore_ascii_case("iommu=off")
            || tok.eq_ignore_ascii_case("intel_iommu=off")
            || tok.eq_ignore_ascii_case("amd_iommu=off")
            || tok.eq_ignore_ascii_case("iommu.passthrough=1")
    })
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn iommu_allows_shm_devicemap_parts(
    has_iommu_units: bool,
    cmdline: &str,
    all_groups_identity: bool,
) -> bool {
    !has_iommu_units || cmdline_disables_strict_iommu(cmdline) || all_groups_identity
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn host_iommu_allows_shm_devicemap() -> bool {
    static ALLOWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALLOWS.get_or_init(|| {
        let has_units = std::fs::read_dir("/sys/class/iommu")
            .ok()
            .is_some_and(|mut d| d.next().is_some());
        if !has_units {
            return true;
        }
        let cmdline = std::fs::read_to_string("/proc/cmdline").unwrap_or_default();
        let all_identity = std::fs::read_dir("/sys/kernel/iommu_groups")
            .ok()
            .is_some_and(|entries| {
                let mut saw = false;
                for entry in entries.flatten() {
                    let Ok(kind) = std::fs::read_to_string(entry.path().join("type")) else {
                        return false;
                    };
                    if kind.trim() != "identity" {
                        return false;
                    }
                    saw = true;
                }
                saw
            });
        iommu_allows_shm_devicemap_parts(has_units, &cmdline, all_identity)
    })
}

// 512 KiB slices halve driver DMA submissions on main bands while 256 KiB preserves low tail latency.
#[cfg_attr(
    not(any(test, all(feature = "v100", feature = "nccl"))),
    allow(dead_code)
)]
pub(crate) const fn dma_slice_bytes(total_bytes: usize) -> usize {
    if total_bytes >= DMA_LARGE_SLICE_MIN_BYTES {
        DMA_SLOT_BYTES
    } else {
        DMA_TAIL_SLICE_BYTES
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const fn next_nonzero_seq(prev: u32) -> u32 {
    let next = prev.wrapping_add(1);
    if next == 0 {
        RING_SLOTS as u32
    } else {
        next
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
mod gpu {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    use std::time::Duration;

    use candle_core::cuda::cudarc;
    use candle_core::cuda::cudarc::driver::{result, sys, CudaContext};
    use candle_core::{DType, Device, Result, Tensor};
    use half::f16;

    use super::{
        bridge_half_ranges, compress_comm_bytes, dma_slice_bytes, host_iommu_allows_shm_devicemap,
        island_compress_enabled, island_env_enabled, island_prefill_compress_mode,
        next_nonzero_seq, parse_linux_cpulist, select_numa_core_for_rank, IslandElement,
        IslandTopology, COMPRESS_MIN_BYTES, COMPRESS_NONE, CTA_PACKS, DMA_FLAG_BYTES,
        DMA_FLAG_STRIDE, DMA_RING_MASK, DMA_RING_SLOTS, DMA_SLOT_BYTES, DMA_TAIL_SLICE_BYTES,
        INT8_SB_IN_PACKS, INT8_SB_OUT_PACKS, LARGE_CHUNK_BYTES, LARGE_HALF_CHUNK_BYTES,
        LARGE_HALF_SCATTER_PACKS, LARGE_HALF_STRIPE_PACKS, LARGE_MAX_BYTES,
        LARGE_QUARTER_CHUNK_BYTES, LARGE_QUARTER_SCATTER_PACKS, LARGE_SCATTER_PACKS,
        LARGE_STRIPE_PACKS, LARGE_STRIPE_Q_PACKS, MAX_CLIQUE, MAX_DMA_RANKS,
        P2P_LARGE_AG_MIN_BYTES, PACK_BYTES, QUAD_SMALL_MAX_BYTES, RING_MASK, RING_SLOTS,
        SPIN_BEFORE_YIELD, ZC_PROXY_IDLE_SLEEP_US, ZC_PROXY_IDLE_SPINS, ZC_PROXY_PIN_SLOT,
        ZC_PROXY_SLOT_BYTES, ZC_PROXY_WARM_ITERS, ZC_PROXY_WARM_SLEEP_US,
    };
    use crate::v100::{device_ptr, sm70, warn_fallback_once};

    /// Pins a worker thread to cores on its GPU's NUMA node intersected with `sched_getaffinity`.
    #[cfg(target_os = "linux")]
    pub fn pin_thread_for_rank(rank: usize, slot_offset: usize) {
        unsafe {
            let mut cur: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut cur) != 0 {
                return;
            }
            let mut allowed = Vec::new();
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &cur) {
                    allowed.push(cpu);
                }
            }
            if allowed.is_empty() {
                return;
            }
            let (node_opt, local_idx, peers_on_node) = if let Some((node, lidx, pon)) =
                crate::v100::topology::lookup_rank_numa_peers(rank)
            {
                (Some(node), lidx, pon)
            } else if let Some(bdf) = crate::v100::topology::query_device_pci_bus_id(rank as i32) {
                (crate::v100::topology::read_pci_numa_node(&bdf), rank % 4, 4)
            } else {
                (None, rank, 8)
            };
            let node_cpus = node_opt.and_then(|node| {
                let path = format!("/sys/devices/system/node/node{node}/cpulist");
                std::fs::read_to_string(path)
                    .ok()
                    .and_then(|s| parse_linux_cpulist(&s))
            });
            if let Some(cpu) = select_numa_core_for_rank(
                &allowed,
                node_cpus.as_deref(),
                local_idx,
                peers_on_node,
                slot_offset,
            ) {
                let mut next: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cpu, &mut next);
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &next);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn pin_thread_for_rank(_rank: usize, _slot_offset: usize) {}

    #[cfg(unix)]
    const REGISTER_FLAGS: u32 =
        sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
    #[cfg(unix)]
    const HOST_ID_BYTES: usize = 64;
    #[cfg(unix)]
    const SHM_NAME_BYTES: usize = 96;
    const DMA_HEADER_BYTES: usize = 16384;
    const ZC_HEADER_BYTES: usize = 4096;
    const SHM_PAYLOAD_OFFSET: usize = DMA_HEADER_BYTES + ZC_HEADER_BYTES;
    const DMA_TAG_STRIDE: usize = 64;
    const DMA_TOTAL_SLOTS: usize = DMA_RING_SLOTS * MAX_DMA_RANKS;
    const DMA_ACK_HEADER_OFFSET: usize = DMA_TOTAL_SLOTS * DMA_TAG_STRIDE;
    const _: () =
        assert!(DMA_ACK_HEADER_OFFSET + DMA_TOTAL_SLOTS * DMA_TAG_STRIDE <= DMA_HEADER_BYTES);
    const _: () = assert!(RING_SLOTS * MAX_DMA_RANKS * DMA_TAG_STRIDE <= ZC_HEADER_BYTES);
    const _: () = assert!(2 * DMA_RING_SLOTS * DMA_FLAG_STRIDE <= DMA_FLAG_BYTES);
    const RANK_DMA_BYTES: usize = DMA_RING_SLOTS * DMA_SLOT_BYTES;
    const RANK_ZC_BYTES: usize = RING_SLOTS * ZC_PROXY_SLOT_BYTES;
    const RANK_PAYLOAD_BYTES: usize = RANK_DMA_BYTES + RANK_ZC_BYTES;
    #[cfg_attr(not(unix), allow(dead_code))]
    const DMA_HALF1_OFFSET: usize = SHM_PAYLOAD_OFFSET + (MAX_DMA_RANKS / 2) * RANK_PAYLOAD_BYTES;
    const DMA_SHM_BYTES: usize = SHM_PAYLOAD_OFFSET + MAX_DMA_RANKS * RANK_PAYLOAD_BYTES;
    const _: () = assert!(DMA_HALF1_OFFSET.is_multiple_of(4096));
    const _: () = assert!(DMA_SHM_BYTES.is_multiple_of(4096));

    const fn next_dma_seq(prev: u32) -> u32 {
        let next = prev.wrapping_add(1);
        if next == 0 {
            DMA_RING_SLOTS as u32
        } else {
            next
        }
    }

    mod ffi {
        use std::ffi::c_void;

        use candle_core::cuda::cudarc::driver::sys::CUstream;

        extern "C" {
            pub(super) fn mistralrs_v100_island_ar_max_bytes() -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_max_bytes() -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_chunk_bytes() -> i32;
            pub(super) fn mistralrs_v100_island_ar_bridge_bytes() -> usize;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_bridge_header_bytes() -> usize;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_zc_bridge_bytes() -> usize;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_zc_bridge_ptrs(
                host_bridge: *mut c_void,
                tx_seq: *mut *mut u32,
                tx_bytes: *mut *mut u32,
                rx_seq: *mut *mut u32,
                tx_data: *mut *mut u8,
                rx_data: *mut *mut u8,
                slot_stride: *mut usize,
            );
            pub(super) fn mistralrs_v100_island_ar_stage_ptrs(
                own_buf: *mut c_void,
                local_out: *mut u64,
                remote_out: *mut u64,
            );
            pub(super) fn mistralrs_v100_island_ar_large_ptrs(
                own_large_buf: *mut c_void,
                local_out: *mut u64,
                remote_out: *mut u64,
            );
            pub(super) fn mistralrs_v100_island_ar_large_q_ptrs(
                own_large_buf: *mut c_void,
                q_local_out: *mut u64,
            );
            pub(super) fn mistralrs_v100_island_ar_large_scatter_ptr(
                own_large_buf: *mut c_void,
                scatter_out: *mut u64,
            );
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_handle_bytes() -> i32;
            pub(super) fn mistralrs_v100_island_ar_can_access_peer(
                device: i32,
                peer: i32,
                allow_pcie_p2p: i32,
                can: *mut i32,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_alloc(buffer: *mut *mut c_void) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_alloc(buffer: *mut *mut c_void) -> i32;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_alloc_ipc(
                buffer: *mut *mut c_void,
                handle: *mut c_void,
            ) -> i32;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_large_alloc_ipc(
                buffer: *mut *mut c_void,
                handle: *mut c_void,
            ) -> i32;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_open_ipc(
                handle: *const c_void,
                buffer: *mut *mut c_void,
            ) -> i32;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_close_ipc(buffer: *mut c_void) -> i32;
            pub(super) fn mistralrs_v100_island_ar_free(buffer: *mut c_void) -> i32;
            pub(super) fn mistralrs_v100_island_ar_host_alloc(
                host_ptr: *mut *mut c_void,
                dev_ptr_out: *mut u64,
                bytes: usize,
                devicemap: i32,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_host_dev_ptr(
                host_ptr: *mut c_void,
                dev_ptr_out: *mut u64,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_host_free(host_ptr: *mut c_void) -> i32;
            pub(super) fn mistralrs_v100_island_ar_launch(
                input: *const c_void,
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                island_bases: *const u64,
                bridge_dev_ptr: u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                num_islands: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_nvlink_cross_launch(
                input: *const c_void,
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                island_bases: *const u64,
                partner_base: u64,
                cross_cum_weights: *const i32,
                island: i32,
                lane: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_nvlink_launch(
                input: *const c_void,
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                large_bases: *const u64,
                partner_large_base: u64,
                cross_cum_weights: *const i32,
                island: i32,
                lane: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_nvlink_exchange_launch(
                stripe_bytes: i64,
                stripe_off_bytes: i64,
                own_large_base: u64,
                partner_large_base: u64,
                stream: CUstream,
            ) -> i32;
            #[cfg_attr(not(unix), allow(dead_code))]
            pub(super) fn mistralrs_v100_island_ar_zc_launch(
                input: *const c_void,
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                use_int8: i32,
                island_bases: *const u64,
                zc_dev_ptr: u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_stage1_launch(
                input: *const c_void,
                bytes: i64,
                element: i32,
                island_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_stage3_launch(
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                island_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                num_islands: i32,
                remote_stride_vecs: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_stage1_launch(
                input: *const c_void,
                bytes: i64,
                element: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_stage3_launch(
                out: *mut c_void,
                bytes: i64,
                element: i32,
                out_element: i32,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                num_islands: i32,
                remote_stride_packs: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_stage1_int8_launch(
                input: *const c_void,
                bytes: i64,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_stage3_int8_launch(
                out: *mut c_void,
                bytes: i64,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                num_islands: i32,
                remote_stride_packs: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_band_ptrs(
                own_large_buf: *mut c_void,
                band_slot: i32,
                local_out: *mut u64,
                remote_out: *mut u64,
                q_local_out: *mut u64,
            );
            pub(super) fn mistralrs_v100_island_ar_large_stage1_band_launch(
                input: *const c_void,
                bytes: i64,
                band_slot: i32,
                use_int8: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_add_band_launch(
                bytes: i64,
                band_slot: i32,
                use_int8: i32,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_ag_band_launch(
                out: *mut c_void,
                bytes: i64,
                band_slot: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2band_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_single_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2band_ag_launch(
                out_full: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_ptrs(
                own_large_buf: *mut c_void,
                band_slot: i32,
                local_out: *mut u64,
                remote_out: *mut u64,
                q_local_out: *mut u64,
            );
            pub(super) fn mistralrs_v100_island_ar_large_stage1_4band_launch(
                input: *const c_void,
                bytes: i64,
                band_slot: i32,
                use_int8: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_add_4band_launch(
                bytes: i64,
                band_slot: i32,
                use_int8: i32,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_col_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                band_row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_col_ag_launch(
                out_full: *mut c_void,
                total_rows: i32,
                band_row_packs: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_row_repack_rs_launch(
                out_rows: *mut c_void,
                b0_rows: i32,
                b1_rows: i32,
                b2_rows: i32,
                b3_rows: i32,
                row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_row_ag_launch(
                out_full: *mut c_void,
                b0_rows: i32,
                b1_rows: i32,
                b2_rows: i32,
                b3_rows: i32,
                row_packs: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_stage1_flex_launch(
                input: *const c_void,
                bytes: i64,
                scatter_off: i32,
                stripe_off: i32,
                q_off: i32,
                use_int8: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_add_flex_launch(
                bytes: i64,
                stripe_off: i32,
                use_int8: i32,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_add_flex_scatter_launch(
                dst: *mut c_void,
                bytes: i64,
                stripe_off: i32,
                band_row_packs: i32,
                dst_row_packs: i32,
                dst_col_off: i32,
                use_int8: i32,
                large_bases: *const u64,
                island: i32,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_col_flex_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                band_row_packs: *const i32,
                stripe_offs: *const i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_col_flex_ag_launch(
                out_full: *mut c_void,
                total_rows: i32,
                band_row_packs: *const i32,
                stripe_offs: *const i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_row_flex_repack_rs_launch(
                out_rows: *mut c_void,
                band_rows: *const i32,
                stripe_offs: *const i32,
                row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_4band_row_flex_ag_launch(
                out_full: *mut c_void,
                band_rows: *const i32,
                stripe_offs: *const i32,
                row_packs: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2half_2col_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2half_2col_ag_launch(
                out_full: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2half_2col_flex_repack_rs_launch(
                out_rows: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                stripe_offs: *const i32,
                out_row_start: i32,
                out_row_len: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_island_ar_large_2half_2col_flex_ag_launch(
                out_full: *mut c_void,
                total_rows: i32,
                half_rows: i32,
                row_packs: i32,
                stripe_offs: *const i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_p2p_rs_f16_launch(
                input: *const c_void,
                out_stripe: *mut c_void,
                total_bytes: i64,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_p2p_ag_f16_in_place_launch(
                out_full: *mut c_void,
                local_bytes: i64,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_p2p_ag_f16_in_place_slot_launch(
                out_full: *mut c_void,
                local_bytes: i64,
                slot: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
            pub(super) fn mistralrs_v100_p2p_ag_f16_slot_launch(
                in_stripe: *const c_void,
                out_full: *mut c_void,
                local_bytes: i64,
                slot: i32,
                large_bases: *const u64,
                lane: i32,
                clique_size: i32,
                stream: CUstream,
            ) -> i32;
        }
    }

    struct Current(Option<sys::CUcontext>);

    impl Current {
        fn bind(context: &CudaContext) -> Option<Self> {
            let previous = result::ctx::get_current().ok()?;
            context.bind_to_thread().ok()?;
            Some(Self(previous))
        }
    }

    impl Drop for Current {
        fn drop(&mut self) {
            let _ = unsafe { result::ctx::set_current(self.0.unwrap_or(std::ptr::null_mut())) };
        }
    }

    fn gather_bytes(
        comm: &cudarc::nccl::Comm,
        device: &Device,
        record: &[u8],
    ) -> Result<Vec<Vec<u8>>> {
        let stream = device.as_cuda_device()?.cuda_stream();
        let padded_len = record.len().next_multiple_of(PACK_BYTES);
        let mut padded = vec![0u8; padded_len];
        padded[..record.len()].copy_from_slice(record);
        let send = stream
            .clone_htod(&padded)
            .map_err(candle_core::Error::wrap)?;
        let mut recv = stream
            .alloc_zeros::<u8>(padded_len * comm.world_size())
            .map_err(candle_core::Error::wrap)?;
        comm.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = stream.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks(padded_len)
            .map(|chunk| chunk[..record.len()].to_vec())
            .collect())
    }

    fn can_access_peer(ordinal: usize, peer: usize, allow_pcie_p2p: bool) -> bool {
        if ordinal == peer {
            return false;
        }
        let mut can = 0;
        let status = unsafe {
            ffi::mistralrs_v100_island_ar_can_access_peer(
                ordinal as i32,
                peer as i32,
                i32::from(allow_pcie_p2p),
                &mut can,
            )
        };
        status == 0 && can == 1
    }

    fn process_nonce() -> u64 {
        static NONCE: OnceLock<u64> = OnceLock::new();
        *NONCE.get_or_init(|| {
            std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish()
        })
    }

    fn next_bridge_id() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed) ^ process_nonce().rotate_left(17)
    }

    #[inline]
    fn dma_slot_index(slot: usize, island: usize, clique_size: usize, lane: usize) -> usize {
        slot * MAX_DMA_RANKS + island * clique_size + lane
    }

    unsafe fn dma_tag_ref<'a>(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        clique_size: usize,
        lane: usize,
    ) -> &'a AtomicU32 {
        let off = dma_slot_index(slot, island, clique_size, lane) * DMA_TAG_STRIDE;
        AtomicU32::from_ptr(shm_base.add(off).cast::<u32>())
    }

    unsafe fn dma_ack_ref<'a>(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        clique_size: usize,
        lane: usize,
    ) -> &'a AtomicU32 {
        let off = DMA_ACK_HEADER_OFFSET
            + dma_slot_index(slot, island, clique_size, lane) * DMA_TAG_STRIDE;
        AtomicU32::from_ptr(shm_base.add(off).cast::<u32>())
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    unsafe fn zc_tag_ref<'a>(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        clique_size: usize,
        lane: usize,
    ) -> &'a AtomicU32 {
        let off =
            DMA_HEADER_BYTES + dma_slot_index(slot, island, clique_size, lane) * DMA_TAG_STRIDE;
        AtomicU32::from_ptr(shm_base.add(off).cast::<u32>())
    }

    unsafe fn dma_payload_ptr(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        clique_size: usize,
        lane: usize,
    ) -> *mut u8 {
        let logical = island * clique_size + lane;
        let off = SHM_PAYLOAD_OFFSET + logical * RANK_PAYLOAD_BYTES + slot * DMA_SLOT_BYTES;
        shm_base.add(off)
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    unsafe fn zc_dma_payload_ptr(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        clique_size: usize,
        lane: usize,
    ) -> *mut u8 {
        let logical = island * clique_size + lane;
        let off = SHM_PAYLOAD_OFFSET
            + logical * RANK_PAYLOAD_BYTES
            + RANK_DMA_BYTES
            + slot * ZC_PROXY_SLOT_BYTES;
        shm_base.add(off)
    }

    fn wait_u32_eq(atom: &AtomicU32, target: u32) {
        let mut spin = 0u32;
        while atom.load(Ordering::Acquire) != target {
            spin = spin.wrapping_add(1);
            if spin >= SPIN_BEFORE_YIELD {
                spin = 0;
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    fn wait_cuda_event(ev: sys::CUevent) -> std::result::Result<(), i32> {
        let mut spin = 0u32;
        loop {
            let st = unsafe { sys::cuEventQuery(ev) };
            if st == sys::CUresult::CUDA_SUCCESS {
                return Ok(());
            }
            if st != sys::CUresult::CUDA_ERROR_NOT_READY {
                return Err(st as i32);
            }
            spin = spin.wrapping_add(1);
            if spin >= SPIN_BEFORE_YIELD {
                spin = 0;
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    #[derive(Clone, Copy)]
    struct AuxZcChannel {
        tx_seq: usize,
        tx_bytes: usize,
        rx_seq: usize,
        tx_data: usize,
        rx_data: usize,
        slot_stride: usize,
        my_tags: [usize; RING_SLOTS],
        rem_tags: [usize; RING_SLOTS],
        my_payloads: [usize; RING_SLOTS],
        rem_payloads: [usize; RING_SLOTS],
        expected: u32,
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    struct AuxZcSlot {
        epoch: AtomicU64,
        ack_epoch: AtomicU64,
        chan: Mutex<Option<AuxZcChannel>>,
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    struct ZcProxyRuntime {
        host_ptr: *mut c_void,
        dev_ptr: u64,
        stop: Arc<AtomicBool>,
        aux: Arc<AuxZcSlot>,
        worker: Option<std::thread::JoinHandle<()>>,
        context: Arc<CudaContext>,
    }

    unsafe impl Send for ZcProxyRuntime {}
    unsafe impl Sync for ZcProxyRuntime {}

    #[cfg_attr(not(unix), allow(dead_code))]
    impl ZcProxyRuntime {
        fn new(
            zc_shm_base: *mut u8,
            rank: usize,
            island: usize,
            clique_size: usize,
            lane: usize,
            context: &Arc<CudaContext>,
        ) -> std::result::Result<Self, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let zc_bytes = unsafe { ffi::mistralrs_v100_island_ar_zc_bridge_bytes() };
            let mut host_ptr: *mut c_void = std::ptr::null_mut();
            let mut dev_ptr = 0u64;
            let st = unsafe {
                ffi::mistralrs_v100_island_ar_host_alloc(&mut host_ptr, &mut dev_ptr, zc_bytes, 1)
            };
            if st != 0 || dev_ptr == 0 {
                if !host_ptr.is_null() {
                    unsafe {
                        let _ = ffi::mistralrs_v100_island_ar_host_free(host_ptr);
                    }
                }
                return Err(if st != 0 { st } else { -1 });
            }
            let mut tx_seq: *mut u32 = std::ptr::null_mut();
            let mut tx_bytes: *mut u32 = std::ptr::null_mut();
            let mut rx_seq: *mut u32 = std::ptr::null_mut();
            let mut tx_data: *mut u8 = std::ptr::null_mut();
            let mut rx_data: *mut u8 = std::ptr::null_mut();
            let mut slot_stride = 0usize;
            unsafe {
                ffi::mistralrs_v100_island_ar_zc_bridge_ptrs(
                    host_ptr,
                    &mut tx_seq,
                    &mut tx_bytes,
                    &mut rx_seq,
                    &mut tx_data,
                    &mut rx_data,
                    &mut slot_stride,
                );
            }
            let stop = Arc::new(AtomicBool::new(false));
            let stop_w = Arc::clone(&stop);
            let aux = Arc::new(AuxZcSlot {
                epoch: AtomicU64::new(0),
                ack_epoch: AtomicU64::new(0),
                chan: Mutex::new(None),
            });
            let aux_w = Arc::clone(&aux);
            let zc_shm_u = zc_shm_base as usize;
            let tx_seq_u = tx_seq as usize;
            let tx_bytes_u = tx_bytes as usize;
            let rx_seq_u = rx_seq as usize;
            let tx_data_u = tx_data as usize;
            let rx_data_u = rx_data as usize;
            let worker = std::thread::Builder::new()
                .name(format!("v100-island-zc-r{rank}"))
                .spawn(move || unsafe {
                    pin_thread_for_rank(rank, ZC_PROXY_PIN_SLOT);
                    let zc_shm = zc_shm_u as *mut u8;
                    let tx_seq_p = tx_seq_u as *mut u32;
                    let tx_bytes_p = tx_bytes_u as *mut u32;
                    let rx_seq_p = rx_seq_u as *mut u32;
                    let tx_data_p = tx_data_u as *const u8;
                    let rx_data_p = rx_data_u as *mut u8;
                    let mut expected = next_nonzero_seq(0);
                    let mut local_aux: Option<AuxZcChannel> = None;
                    let mut local_aux_epoch = 0u64;
                    let mut idle_spins = 0u32;
                    while !stop_w.load(Ordering::Relaxed) {
                        let cur_epoch = aux_w.epoch.load(Ordering::Acquire);
                        if cur_epoch != local_aux_epoch {
                            local_aux = *aux_w.chan.lock().expect("zc aux mutex poisoned");
                            local_aux_epoch = cur_epoch;
                            aux_w.ack_epoch.store(cur_epoch, Ordering::Release);
                        }
                        let mut did_work = false;
                        let slot = (expected & RING_MASK) as usize;
                        let seen = AtomicU32::from_ptr(tx_seq_p.add(slot)).load(Ordering::Acquire);
                        if seen == expected {
                            did_work = true;
                            let bytes = (AtomicU32::from_ptr(tx_bytes_p.add(slot))
                                .load(Ordering::Relaxed)
                                as usize)
                                .min(slot_stride);
                            let my_shm =
                                zc_dma_payload_ptr(zc_shm, slot, island, clique_size, lane);
                            std::ptr::copy_nonoverlapping(
                                tx_data_p.add(slot * slot_stride),
                                my_shm,
                                bytes,
                            );
                            zc_tag_ref(zc_shm, slot, island, clique_size, lane)
                                .store(expected, Ordering::Release);
                            let rem_tag = zc_tag_ref(zc_shm, slot, 1 - island, clique_size, lane);
                            let mut wait_spin = 0u32;
                            while rem_tag.load(Ordering::Acquire) != expected {
                                if stop_w.load(Ordering::Relaxed) {
                                    return;
                                }
                                wait_spin = wait_spin.wrapping_add(1);
                                if wait_spin >= SPIN_BEFORE_YIELD {
                                    wait_spin = 0;
                                    std::thread::yield_now();
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                            let rem_shm =
                                zc_dma_payload_ptr(zc_shm, slot, 1 - island, clique_size, lane);
                            std::ptr::copy_nonoverlapping(
                                rem_shm,
                                rx_data_p.add(slot * slot_stride),
                                bytes,
                            );
                            AtomicU32::from_ptr(rx_seq_p.add(slot))
                                .store(expected, Ordering::Release);
                            expected = next_nonzero_seq(expected);
                        }
                        if let Some(ch) = local_aux.as_mut() {
                            let aslot = (ch.expected & RING_MASK) as usize;
                            let aseen = AtomicU32::from_ptr((ch.tx_seq as *mut u32).add(aslot))
                                .load(Ordering::Acquire);
                            if aseen == ch.expected {
                                did_work = true;
                                let bytes =
                                    (AtomicU32::from_ptr((ch.tx_bytes as *mut u32).add(aslot))
                                        .load(Ordering::Relaxed)
                                        as usize)
                                        .min(ch.slot_stride);
                                std::ptr::copy_nonoverlapping(
                                    (ch.tx_data as *const u8).add(aslot * ch.slot_stride),
                                    ch.my_payloads[aslot] as *mut u8,
                                    bytes,
                                );
                                AtomicU32::from_ptr(ch.my_tags[aslot] as *mut u32)
                                    .store(ch.expected, Ordering::Release);
                                let rem_tag = AtomicU32::from_ptr(ch.rem_tags[aslot] as *mut u32);
                                let mut wait_spin = 0u32;
                                while rem_tag.load(Ordering::Acquire) != ch.expected {
                                    if stop_w.load(Ordering::Relaxed)
                                        || aux_w.epoch.load(Ordering::Acquire) != local_aux_epoch
                                    {
                                        break;
                                    }
                                    wait_spin = wait_spin.wrapping_add(1);
                                    if wait_spin >= SPIN_BEFORE_YIELD {
                                        wait_spin = 0;
                                        std::thread::yield_now();
                                    } else {
                                        std::hint::spin_loop();
                                    }
                                }
                                if rem_tag.load(Ordering::Acquire) == ch.expected {
                                    std::ptr::copy_nonoverlapping(
                                        ch.rem_payloads[aslot] as *const u8,
                                        (ch.rx_data as *mut u8).add(aslot * ch.slot_stride),
                                        bytes,
                                    );
                                    AtomicU32::from_ptr((ch.rx_seq as *mut u32).add(aslot))
                                        .store(ch.expected, Ordering::Release);
                                    ch.expected = next_nonzero_seq(ch.expected);
                                }
                            }
                        }
                        if did_work {
                            idle_spins = 0;
                        } else {
                            idle_spins = idle_spins.saturating_add(1);
                            if idle_spins < ZC_PROXY_IDLE_SPINS {
                                std::hint::spin_loop();
                            } else if idle_spins < ZC_PROXY_IDLE_SPINS + ZC_PROXY_WARM_ITERS {
                                std::thread::sleep(Duration::from_micros(ZC_PROXY_WARM_SLEEP_US));
                            } else {
                                std::thread::sleep(Duration::from_micros(ZC_PROXY_IDLE_SLEEP_US));
                            }
                        }
                    }
                })
                .map_err(|_| {
                    unsafe {
                        let _ = ffi::mistralrs_v100_island_ar_host_free(host_ptr);
                    }
                    -1
                })?;
            Ok(Self {
                host_ptr,
                dev_ptr,
                stop,
                aux,
                worker: Some(worker),
                context: context.clone(),
            })
        }

        fn register_aux(&self, ch: AuxZcChannel) -> bool {
            let mut guard = self.aux.chan.lock().expect("zc aux mutex poisoned");
            if guard.is_some() || self.stop.load(Ordering::Acquire) {
                return false;
            }
            *guard = Some(ch);
            let target = self.aux.epoch.fetch_add(1, Ordering::AcqRel) + 1;
            drop(guard);
            while self.aux.ack_epoch.load(Ordering::Acquire) < target
                && !self.stop.load(Ordering::Acquire)
            {
                std::thread::sleep(Duration::from_micros(ZC_PROXY_WARM_SLEEP_US));
            }
            !self.stop.load(Ordering::Acquire)
        }

        fn unregister_aux(&self) {
            let mut guard = self.aux.chan.lock().expect("zc aux mutex poisoned");
            if guard.is_none() {
                return;
            }
            *guard = None;
            let target = self.aux.epoch.fetch_add(1, Ordering::AcqRel) + 1;
            drop(guard);
            while self.aux.ack_epoch.load(Ordering::Acquire) < target
                && !self.stop.load(Ordering::Acquire)
            {
                std::thread::sleep(Duration::from_micros(ZC_PROXY_WARM_SLEEP_US));
            }
        }
    }

    impl Drop for ZcProxyRuntime {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            let _ = self.context.synchronize();
            let _current = Current::bind(&self.context);
            unsafe {
                let _ = ffi::mistralrs_v100_island_ar_host_free(self.host_ptr);
            }
        }
    }

    struct DmaRuntime {
        shm_base: *mut u8,
        direct_shm: bool,
        tx_pinned: [*mut c_void; 2],
        rx_pinned: [*mut c_void; 2],
        flag_host: *mut u8,
        flag_dev: sys::CUdeviceptr,
        st_d2h: sys::CUstream,
        st_h2d: sys::CUstream,
        ev_stage1: sys::CUevent,
        ev_d2h: [sys::CUevent; DMA_RING_SLOTS],
        ev_h2d: [sys::CUevent; DMA_RING_SLOTS],
        ev_h2d_done: sys::CUevent,
        h2d_in_flight: [bool; 2],
        last_tx_seq: [u32; DMA_RING_SLOTS],
        last_rx_seq: [u32; DMA_RING_SLOTS],
        seq: u32,
        island: usize,
        clique_size: usize,
        num_islands: usize,
        lane: usize,
        context: Arc<CudaContext>,
    }

    unsafe impl Send for DmaRuntime {}

    impl DmaRuntime {
        fn create_stream() -> std::result::Result<sys::CUstream, i32> {
            let mut st = std::ptr::null_mut();
            let (mut least, mut greatest) = (0i32, 0i32);
            let prc = unsafe { sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest) };
            let rc = if prc == sys::CUresult::CUDA_SUCCESS && greatest != least {
                unsafe {
                    sys::cuStreamCreateWithPriority(
                        &mut st,
                        sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                        greatest,
                    )
                }
            } else {
                sys::CUresult::CUDA_ERROR_NOT_SUPPORTED
            };
            let rc = if rc == sys::CUresult::CUDA_SUCCESS {
                rc
            } else {
                unsafe {
                    sys::cuStreamCreate(
                        &mut st,
                        sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                    )
                }
            };
            if rc != sys::CUresult::CUDA_SUCCESS {
                Err(rc as i32)
            } else {
                Ok(st)
            }
        }

        fn create_event() -> std::result::Result<sys::CUevent, i32> {
            let mut ev = std::ptr::null_mut();
            let rc = unsafe {
                sys::cuEventCreate(
                    &mut ev,
                    sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                )
            };
            if rc != sys::CUresult::CUDA_SUCCESS {
                Err(rc as i32)
            } else {
                Ok(ev)
            }
        }

        fn alloc_pinned_pair() -> std::result::Result<([*mut c_void; 2], [*mut c_void; 2]), i32> {
            let mut tx = [std::ptr::null_mut(); 2];
            let mut rx = [std::ptr::null_mut(); 2];
            for i in 0..2 {
                let s0 = unsafe {
                    ffi::mistralrs_v100_island_ar_host_alloc(
                        &mut tx[i],
                        std::ptr::null_mut(),
                        DMA_SLOT_BYTES,
                        0,
                    )
                };
                if s0 != 0 {
                    for p in tx.into_iter().chain(rx.into_iter()) {
                        if !p.is_null() {
                            unsafe {
                                let _ = ffi::mistralrs_v100_island_ar_host_free(p);
                            }
                        }
                    }
                    return Err(s0);
                }
                let s1 = unsafe {
                    ffi::mistralrs_v100_island_ar_host_alloc(
                        &mut rx[i],
                        std::ptr::null_mut(),
                        DMA_SLOT_BYTES,
                        0,
                    )
                };
                if s1 != 0 {
                    for p in tx.into_iter().chain(rx.into_iter()) {
                        if !p.is_null() {
                            unsafe {
                                let _ = ffi::mistralrs_v100_island_ar_host_free(p);
                            }
                        }
                    }
                    return Err(s1);
                }
            }
            Ok((tx, rx))
        }

        fn new(
            shm_base: *mut u8,
            try_register_shm: bool,
            island: usize,
            clique_size: usize,
            num_islands: usize,
            lane: usize,
            context: &Arc<CudaContext>,
        ) -> std::result::Result<Self, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let direct_shm = if try_register_shm {
                let mut ok = false;
                let mut last_port = sys::CUresult::CUDA_SUCCESS;
                let mut last_zero = sys::CUresult::CUDA_SUCCESS;
                for attempt in 0..2 {
                    let st_port = unsafe {
                        sys::cuMemHostRegister_v2(
                            shm_base.cast(),
                            DMA_SHM_BYTES,
                            sys::CU_MEMHOSTREGISTER_PORTABLE,
                        )
                    };
                    if st_port == sys::CUresult::CUDA_SUCCESS {
                        ok = true;
                        break;
                    }
                    let st_zero =
                        unsafe { sys::cuMemHostRegister_v2(shm_base.cast(), DMA_SHM_BYTES, 0) };
                    if st_zero == sys::CUresult::CUDA_SUCCESS {
                        ok = true;
                        break;
                    }
                    last_port = st_port;
                    last_zero = st_zero;
                    if attempt == 0 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                if !ok {
                    tracing::warn!(
                        "[v100] DmaRuntime cuMemHostRegister_v2 failed (island={island} lane={lane} port={last_port:?} zero={last_zero:?}); using bounce DMA"
                    );
                }
                ok
            } else {
                false
            };
            let (tx_pinned, rx_pinned) = if direct_shm {
                ([std::ptr::null_mut(); 2], [std::ptr::null_mut(); 2])
            } else {
                Self::alloc_pinned_pair()?
            };
            let free_host_bufs = || unsafe {
                if direct_shm {
                    let _ = sys::cuMemHostUnregister(shm_base.cast());
                } else {
                    for p in tx_pinned.into_iter().chain(rx_pinned.into_iter()) {
                        let _ = ffi::mistralrs_v100_island_ar_host_free(p);
                    }
                }
            };
            let st_d2h = match Self::create_stream() {
                Ok(s) => s,
                Err(e) => {
                    free_host_bufs();
                    return Err(e);
                }
            };
            let st_h2d = match Self::create_stream() {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        let _ = sys::cuStreamDestroy_v2(st_d2h);
                    }
                    free_host_bufs();
                    return Err(e);
                }
            };
            let cleanup_streams = || unsafe {
                let _ = sys::cuStreamDestroy_v2(st_d2h);
                let _ = sys::cuStreamDestroy_v2(st_h2d);
                free_host_bufs();
            };
            let ev_stage1 = match Self::create_event() {
                Ok(e) => e,
                Err(err) => {
                    cleanup_streams();
                    return Err(err);
                }
            };
            let mut ev_d2h = [std::ptr::null_mut(); DMA_RING_SLOTS];
            let mut ev_h2d = [std::ptr::null_mut(); DMA_RING_SLOTS];
            for i in 0..DMA_RING_SLOTS {
                match (Self::create_event(), Self::create_event()) {
                    (Ok(d), Ok(h)) => {
                        ev_d2h[i] = d;
                        ev_h2d[i] = h;
                    }
                    (d, h) => {
                        unsafe {
                            let _ = sys::cuEventDestroy_v2(ev_stage1);
                            if let Ok(e) = d {
                                let _ = sys::cuEventDestroy_v2(e);
                            }
                            if let Ok(e) = h {
                                let _ = sys::cuEventDestroy_v2(e);
                            }
                            for ev in ev_d2h.into_iter().chain(ev_h2d.into_iter()) {
                                if !ev.is_null() {
                                    let _ = sys::cuEventDestroy_v2(ev);
                                }
                            }
                        }
                        cleanup_streams();
                        return Err(d.err().or(h.err()).unwrap_or(-1));
                    }
                }
            }
            let ev_h2d_done = match Self::create_event() {
                Ok(e) => e,
                Err(err) => {
                    unsafe {
                        let _ = sys::cuEventDestroy_v2(ev_stage1);
                        for ev in ev_d2h.into_iter().chain(ev_h2d.into_iter()) {
                            let _ = sys::cuEventDestroy_v2(ev);
                        }
                    }
                    cleanup_streams();
                    return Err(err);
                }
            };
            // Host-mapped stream write-value flags replace cuEventQuery polling to avoid driver lock contention.
            let (flag_host, flag_dev) = {
                let mut hp = std::ptr::null_mut();
                let mut dp: sys::CUdeviceptr = 0;
                let ok = unsafe {
                    let r1 = sys::cuMemHostAlloc(
                        &mut hp,
                        DMA_FLAG_BYTES,
                        sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
                    );
                    if r1 == sys::CUresult::CUDA_SUCCESS && !hp.is_null() {
                        std::ptr::write_bytes(hp.cast::<u8>(), 0, DMA_FLAG_BYTES);
                        let r2 = sys::cuMemHostGetDevicePointer_v2(&mut dp, hp, 0);
                        if r2 == sys::CUresult::CUDA_SUCCESS && dp != 0 {
                            let r3 = sys::cuStreamWriteValue32_v2(st_d2h, dp, 0, 0);
                            let r4 = if r3 == sys::CUresult::CUDA_SUCCESS {
                                sys::cuStreamSynchronize(st_d2h)
                            } else {
                                r3
                            };
                            r4 == sys::CUresult::CUDA_SUCCESS
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if ok {
                    (hp.cast::<u8>(), dp)
                } else {
                    if !hp.is_null() {
                        unsafe {
                            let _ = sys::cuMemFreeHost(hp);
                        }
                    }
                    (std::ptr::null_mut(), 0)
                }
            };
            Ok(Self {
                shm_base,
                direct_shm,
                tx_pinned,
                rx_pinned,
                flag_host,
                flag_dev,
                st_d2h,
                st_h2d,
                ev_stage1,
                ev_d2h,
                ev_h2d,
                ev_h2d_done,
                h2d_in_flight: [false; 2],
                last_tx_seq: [0; DMA_RING_SLOTS],
                last_rx_seq: [0; DMA_RING_SLOTS],
                seq: 0,
                island,
                clique_size,
                num_islands,
                lane,
                context: context.clone(),
            })
        }

        fn is_direct_shm(&self) -> bool {
            self.direct_shm
        }

        fn downgrade_to_bounce(&mut self) -> std::result::Result<(), i32> {
            if !self.direct_shm {
                return Ok(());
            }
            self.context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let (tx, rx) = Self::alloc_pinned_pair()?;
            unsafe {
                let _ = sys::cuMemHostUnregister(self.shm_base.cast());
            }
            self.tx_pinned = tx;
            self.rx_pinned = rx;
            self.direct_shm = false;
            Ok(())
        }

        #[inline]
        fn reclaim_bounce_tx_slot(&mut self, slot: usize) {
            let need = self.last_tx_seq[slot];
            if need == 0 {
                return;
            }
            for other in (0..self.num_islands).filter(|&i| i != self.island) {
                unsafe {
                    let rem_ack =
                        dma_ack_ref(self.shm_base, slot, other, self.clique_size, self.lane);
                    wait_u32_eq(rem_ack, need);
                }
            }
            self.last_tx_seq[slot] = 0;
        }

        #[inline]
        fn ack_bounce_rx_slot(&self, slot: usize, seq: u32) {
            unsafe {
                dma_ack_ref(
                    self.shm_base,
                    slot,
                    self.island,
                    self.clique_size,
                    self.lane,
                )
                .store(seq, Ordering::Release);
            }
        }

        #[inline]
        fn d2h_flag_off(slot: usize) -> usize {
            slot * DMA_FLAG_STRIDE
        }

        #[inline]
        fn h2d_flag_off(slot: usize) -> usize {
            (DMA_RING_SLOTS + slot) * DMA_FLAG_STRIDE
        }

        #[inline]
        fn signal_d2h(
            &self,
            slot: usize,
            seq: u32,
            stream: sys::CUstream,
        ) -> std::result::Result<(), i32> {
            unsafe {
                let st = if !self.flag_host.is_null() {
                    sys::cuStreamWriteValue32_v2(
                        stream,
                        self.flag_dev + Self::d2h_flag_off(slot) as u64,
                        seq,
                        0,
                    )
                } else {
                    sys::cuEventRecord(self.ev_d2h[slot], stream)
                };
                if st != sys::CUresult::CUDA_SUCCESS {
                    Err(st as i32)
                } else {
                    Ok(())
                }
            }
        }

        #[inline]
        fn wait_d2h(&self, slot: usize, seq: u32) -> std::result::Result<(), i32> {
            if !self.flag_host.is_null() {
                unsafe {
                    let atom =
                        AtomicU32::from_ptr(self.flag_host.add(Self::d2h_flag_off(slot)).cast());
                    wait_u32_eq(atom, seq);
                }
                Ok(())
            } else {
                wait_cuda_event(self.ev_d2h[slot])
            }
        }

        #[inline]
        fn signal_h2d(
            &self,
            slot: usize,
            seq: u32,
            stream: sys::CUstream,
        ) -> std::result::Result<(), i32> {
            unsafe {
                let st = if !self.flag_host.is_null() {
                    sys::cuStreamWriteValue32_v2(
                        stream,
                        self.flag_dev + Self::h2d_flag_off(slot) as u64,
                        seq,
                        0,
                    )
                } else {
                    sys::cuEventRecord(self.ev_h2d[slot], stream)
                };
                if st != sys::CUresult::CUDA_SUCCESS {
                    Err(st as i32)
                } else {
                    Ok(())
                }
            }
        }

        #[inline]
        fn wait_h2d(&self, slot: usize, seq: u32) -> std::result::Result<(), i32> {
            if !self.flag_host.is_null() {
                unsafe {
                    let atom =
                        AtomicU32::from_ptr(self.flag_host.add(Self::h2d_flag_off(slot)).cast());
                    wait_u32_eq(atom, seq);
                }
                Ok(())
            } else {
                wait_cuda_event(self.ev_h2d[slot])
            }
        }

        #[inline]
        fn is_d2h_ready(&self, slot: usize, seq: u32) -> std::result::Result<bool, i32> {
            if !self.flag_host.is_null() {
                let seen = unsafe {
                    AtomicU32::from_ptr(self.flag_host.add(Self::d2h_flag_off(slot)).cast())
                        .load(Ordering::Acquire)
                };
                Ok(seen == seq)
            } else {
                match unsafe { sys::cuEventQuery(self.ev_d2h[slot]) } {
                    sys::CUresult::CUDA_SUCCESS => Ok(true),
                    sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
                    other => Err(other as i32),
                }
            }
        }

        #[inline]
        fn is_h2d_ready(&self, slot: usize, seq: u32) -> std::result::Result<bool, i32> {
            if !self.flag_host.is_null() {
                let seen = unsafe {
                    AtomicU32::from_ptr(self.flag_host.add(Self::h2d_flag_off(slot)).cast())
                        .load(Ordering::Acquire)
                };
                Ok(seen == seq)
            } else {
                match unsafe { sys::cuEventQuery(self.ev_h2d[slot]) } {
                    sys::CUresult::CUDA_SUCCESS => Ok(true),
                    sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
                    other => Err(other as i32),
                }
            }
        }

        #[inline]
        fn poll_h2d_acks(&mut self) -> std::result::Result<bool, i32> {
            let mut any = false;
            for slot in 0..DMA_RING_SLOTS {
                let ack_seq = self.last_rx_seq[slot];
                if ack_seq != 0 && self.is_h2d_ready(slot, ack_seq)? {
                    self.last_rx_seq[slot] = 0;
                    unsafe {
                        dma_ack_ref(
                            self.shm_base,
                            slot,
                            self.island,
                            self.clique_size,
                            self.lane,
                        )
                        .store(ack_seq, Ordering::Release);
                    }
                    any = true;
                }
            }
            Ok(any)
        }

        #[inline]
        fn try_reclaim_tx_slot(&mut self, slot: usize) -> bool {
            let need = self.last_tx_seq[slot];
            if need == 0 {
                return true;
            }
            let seen = unsafe {
                dma_ack_ref(
                    self.shm_base,
                    slot,
                    1 - self.island,
                    self.clique_size,
                    self.lane,
                )
                .load(Ordering::Acquire)
            };
            if seen == need {
                self.last_tx_seq[slot] = 0;
                true
            } else {
                false
            }
        }

        fn reclaim_direct_slot(&mut self, slot: usize) -> std::result::Result<(), i32> {
            // Publish local H2D completion before waiting for remote ack to guarantee lockstep progress.
            if self.last_rx_seq[slot] != 0 {
                let ack_seq = self.last_rx_seq[slot];
                self.wait_h2d(slot, ack_seq)?;
                self.last_rx_seq[slot] = 0;
                unsafe {
                    dma_ack_ref(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    )
                    .store(ack_seq, Ordering::Release);
                }
            }
            if self.last_tx_seq[slot] != 0 {
                let need = self.last_tx_seq[slot];
                for other in (0..self.num_islands).filter(|&i| i != self.island) {
                    unsafe {
                        let rem_ack =
                            dma_ack_ref(self.shm_base, slot, other, self.clique_size, self.lane);
                        wait_u32_eq(rem_ack, need);
                    }
                }
                self.last_tx_seq[slot] = 0;
            }
            Ok(())
        }

        fn exchange_direct_single(
            &mut self,
            src_dev: u64,
            dst_dev: u64,
            total_bytes: usize,
            d2h_stream: sys::CUstream,
            h2d_stream: sys::CUstream,
        ) -> std::result::Result<(), i32> {
            self.seq = next_dma_seq(self.seq);
            let seq = self.seq;
            let slot = (seq & DMA_RING_MASK) as usize;
            self.reclaim_direct_slot(slot)?;
            let rem_island = 1 - self.island;
            unsafe {
                let tx_dst = dma_payload_ptr(
                    self.shm_base,
                    slot,
                    self.island,
                    self.clique_size,
                    self.lane,
                );
                let st = sys::cuMemcpyDtoHAsync_v2(tx_dst.cast(), src_dev, total_bytes, d2h_stream);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            self.signal_d2h(slot, seq, d2h_stream)?;
            self.wait_d2h(slot, seq)?;
            unsafe {
                dma_tag_ref(
                    self.shm_base,
                    slot,
                    self.island,
                    self.clique_size,
                    self.lane,
                )
                .store(seq, Ordering::Release);
                let rem_tag =
                    dma_tag_ref(self.shm_base, slot, rem_island, self.clique_size, self.lane);
                wait_u32_eq(rem_tag, seq);
                let rx_src =
                    dma_payload_ptr(self.shm_base, slot, rem_island, self.clique_size, self.lane);
                let st = sys::cuMemcpyHtoDAsync_v2(dst_dev, rx_src.cast(), total_bytes, h2d_stream);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            self.signal_h2d(slot, seq, h2d_stream)?;
            self.last_tx_seq[slot] = seq;
            self.last_rx_seq[slot] = seq;
            Ok(())
        }

        // Decoupled 2-cursor TX/RX ring keeps D2H streaming under cross-island skew without blocking on rem_tag.
        fn exchange_direct_pipelined(
            &mut self,
            src_dev: u64,
            dst_dev: u64,
            total_bytes: usize,
        ) -> std::result::Result<(), i32> {
            let slice_bytes = dma_slice_bytes(total_bytes);
            let n_slices = total_bytes.div_ceil(slice_bytes);
            let rem_island = 1 - self.island;
            let mut tx_queued = 0usize;
            let mut tx_pub = 0usize;
            let mut rx_issued = 0usize;
            let mut q_seq = self.seq;
            let mut p_seq = self.seq;
            let mut r_seq = self.seq;
            let mut idle_spins = 0u32;

            while tx_pub < n_slices || rx_issued < n_slices {
                let mut progressed = self.poll_h2d_acks()?;

                while tx_queued < n_slices && tx_queued - tx_pub < DMA_RING_SLOTS {
                    let next_q = next_dma_seq(q_seq);
                    let slot = (next_q & DMA_RING_MASK) as usize;
                    if !self.try_reclaim_tx_slot(slot) {
                        break;
                    }
                    let off = tx_queued * slice_bytes;
                    let len = (total_bytes - off).min(slice_bytes);
                    unsafe {
                        let tx_dst = dma_payload_ptr(
                            self.shm_base,
                            slot,
                            self.island,
                            self.clique_size,
                            self.lane,
                        );
                        let st = sys::cuMemcpyDtoHAsync_v2(
                            tx_dst.cast(),
                            src_dev + off as u64,
                            len,
                            self.st_d2h,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                    self.signal_d2h(slot, next_q, self.st_d2h)?;
                    self.last_tx_seq[slot] = next_q;
                    q_seq = next_q;
                    tx_queued += 1;
                    progressed = true;
                }

                while tx_pub < tx_queued {
                    let next_p = next_dma_seq(p_seq);
                    let slot = (next_p & DMA_RING_MASK) as usize;
                    if !self.is_d2h_ready(slot, next_p)? {
                        break;
                    }
                    unsafe {
                        dma_tag_ref(
                            self.shm_base,
                            slot,
                            self.island,
                            self.clique_size,
                            self.lane,
                        )
                        .store(next_p, Ordering::Release);
                    }
                    p_seq = next_p;
                    tx_pub += 1;
                    progressed = true;
                }

                while rx_issued < n_slices {
                    let next_r = next_dma_seq(r_seq);
                    let slot = (next_r & DMA_RING_MASK) as usize;
                    if self.last_rx_seq[slot] != 0 {
                        break;
                    }
                    let seen = unsafe {
                        dma_tag_ref(self.shm_base, slot, rem_island, self.clique_size, self.lane)
                            .load(Ordering::Acquire)
                    };
                    if seen != next_r {
                        break;
                    }
                    let off = rx_issued * slice_bytes;
                    let len = (total_bytes - off).min(slice_bytes);
                    unsafe {
                        let rx_src = dma_payload_ptr(
                            self.shm_base,
                            slot,
                            rem_island,
                            self.clique_size,
                            self.lane,
                        );
                        let st = sys::cuMemcpyHtoDAsync_v2(
                            dst_dev + off as u64,
                            rx_src.cast(),
                            len,
                            self.st_h2d,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                    self.signal_h2d(slot, next_r, self.st_h2d)?;
                    self.last_rx_seq[slot] = next_r;
                    r_seq = next_r;
                    rx_issued += 1;
                    progressed = true;
                }

                if progressed {
                    idle_spins = 0;
                } else {
                    idle_spins = idle_spins.wrapping_add(1);
                    if idle_spins < SPIN_BEFORE_YIELD {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                        idle_spins = 0;
                    }
                }
            }
            self.seq = r_seq;
            Ok(())
        }

        fn exchange_multi_bytes(
            &mut self,
            src_dev: u64,
            dst_dev: u64,
            per_island_bytes: usize,
            remote_stride_bytes: usize,
            stream: sys::CUstream,
        ) -> std::result::Result<(), i32> {
            if per_island_bytes == 0 {
                return Ok(());
            }
            self.context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut cap_status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
            let cap_st = unsafe { sys::cuStreamIsCapturing(stream, &mut cap_status) };
            if cap_st == sys::CUresult::CUDA_SUCCESS
                && cap_status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            {
                return Err(sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED as i32);
            }
            unsafe {
                let st = sys::cuEventRecord(self.ev_stage1, stream);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(self.st_d2h, self.ev_stage1, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(self.st_h2d, self.ev_stage1, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            let slice_bytes = dma_slice_bytes(per_island_bytes);
            let n_slices = per_island_bytes.div_ceil(slice_bytes);
            for s in 0..n_slices {
                self.seq = next_dma_seq(self.seq);
                let seq = self.seq;
                let slot = (seq & DMA_RING_MASK) as usize;
                self.reclaim_direct_slot(slot)?;
                let off = s * slice_bytes;
                let len = (per_island_bytes - off).min(slice_bytes);
                if self.direct_shm {
                    unsafe {
                        let tx_dst = dma_payload_ptr(
                            self.shm_base,
                            slot,
                            self.island,
                            self.clique_size,
                            self.lane,
                        );
                        let st = sys::cuMemcpyDtoHAsync_v2(
                            tx_dst.cast(),
                            src_dev + off as u64,
                            len,
                            self.st_d2h,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                    self.signal_d2h(slot, seq, self.st_d2h)?;
                    self.wait_d2h(slot, seq)?;
                } else {
                    unsafe {
                        let st = sys::cuMemcpyDtoHAsync_v2(
                            self.tx_pinned[0],
                            src_dev + off as u64,
                            len,
                            self.st_d2h,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                        let st = sys::cuEventRecord(self.ev_d2h[slot], self.st_d2h);
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                    wait_cuda_event(self.ev_d2h[slot])?;
                    unsafe {
                        let tx_dst = dma_payload_ptr(
                            self.shm_base,
                            slot,
                            self.island,
                            self.clique_size,
                            self.lane,
                        );
                        std::ptr::copy_nonoverlapping(self.tx_pinned[0].cast::<u8>(), tx_dst, len);
                    }
                }
                unsafe {
                    dma_tag_ref(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    )
                    .store(seq, Ordering::Release);
                }
                for (rem_slot, other) in (0..self.num_islands)
                    .filter(|&i| i != self.island)
                    .enumerate()
                {
                    let rx_dst = dst_dev + (rem_slot * remote_stride_bytes + off) as u64;
                    unsafe {
                        let rem_tag =
                            dma_tag_ref(self.shm_base, slot, other, self.clique_size, self.lane);
                        wait_u32_eq(rem_tag, seq);
                        let rx_src = dma_payload_ptr(
                            self.shm_base,
                            slot,
                            other,
                            self.clique_size,
                            self.lane,
                        );
                        if self.direct_shm {
                            let st =
                                sys::cuMemcpyHtoDAsync_v2(rx_dst, rx_src.cast(), len, self.st_h2d);
                            if st != sys::CUresult::CUDA_SUCCESS {
                                return Err(st as i32);
                            }
                        } else {
                            if self.h2d_in_flight[0] {
                                wait_cuda_event(self.ev_h2d[0])?;
                                self.h2d_in_flight[0] = false;
                            }
                            std::ptr::copy_nonoverlapping(
                                rx_src,
                                self.rx_pinned[0].cast::<u8>(),
                                len,
                            );
                            let st = sys::cuMemcpyHtoDAsync_v2(
                                rx_dst,
                                self.rx_pinned[0],
                                len,
                                self.st_h2d,
                            );
                            if st != sys::CUresult::CUDA_SUCCESS {
                                return Err(st as i32);
                            }
                            let st = sys::cuEventRecord(self.ev_h2d[0], self.st_h2d);
                            if st != sys::CUresult::CUDA_SUCCESS {
                                return Err(st as i32);
                            }
                            self.h2d_in_flight[0] = true;
                        }
                    }
                }
                self.signal_h2d(slot, seq, self.st_h2d)?;
                self.last_tx_seq[slot] = seq;
                self.last_rx_seq[slot] = seq;
            }
            unsafe {
                let st = sys::cuEventRecord(self.ev_h2d_done, self.st_h2d);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(stream, self.ev_h2d_done, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            Ok(())
        }

        fn exchange_bytes(
            &mut self,
            src_dev: u64,
            dst_dev: u64,
            total_bytes: usize,
            stream: sys::CUstream,
        ) -> std::result::Result<(), i32> {
            if total_bytes == 0 {
                return Ok(());
            }
            self.context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut cap_status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
            let cap_st = unsafe { sys::cuStreamIsCapturing(stream, &mut cap_status) };
            if cap_st == sys::CUresult::CUDA_SUCCESS
                && cap_status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            {
                return Err(sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED as i32);
            }
            if self.direct_shm {
                if total_bytes <= DMA_TAIL_SLICE_BYTES {
                    return self.exchange_direct_single(
                        src_dev,
                        dst_dev,
                        total_bytes,
                        stream,
                        stream,
                    );
                }
                unsafe {
                    let st = sys::cuEventRecord(self.ev_stage1, stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuStreamWaitEvent(self.st_d2h, self.ev_stage1, 0);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuStreamWaitEvent(self.st_h2d, self.ev_stage1, 0);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                self.exchange_direct_pipelined(src_dev, dst_dev, total_bytes)?;
                unsafe {
                    let st = sys::cuEventRecord(self.ev_h2d_done, self.st_h2d);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuStreamWaitEvent(stream, self.ev_h2d_done, 0);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                return Ok(());
            }
            if total_bytes <= DMA_TAIL_SLICE_BYTES {
                if self.h2d_in_flight[0] {
                    wait_cuda_event(self.ev_h2d[0])?;
                    self.h2d_in_flight[0] = false;
                }
                self.seq = next_dma_seq(self.seq);
                let seq = self.seq;
                let slot = (seq & DMA_RING_MASK) as usize;
                self.reclaim_bounce_tx_slot(slot);
                unsafe {
                    let st =
                        sys::cuMemcpyDtoHAsync_v2(self.tx_pinned[0], src_dev, total_bytes, stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuEventRecord(self.ev_d2h[0], stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                wait_cuda_event(self.ev_d2h[0])?;
                unsafe {
                    let dst = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(self.tx_pinned[0].cast::<u8>(), dst, total_bytes);
                    dma_tag_ref(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    )
                    .store(seq, Ordering::Release);
                    self.last_tx_seq[slot] = seq;
                    let rem_island = 1 - self.island;
                    let rem_tag =
                        dma_tag_ref(self.shm_base, slot, rem_island, self.clique_size, self.lane);
                    wait_u32_eq(rem_tag, seq);
                    let src = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        rem_island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(src, self.rx_pinned[0].cast::<u8>(), total_bytes);
                    self.ack_bounce_rx_slot(slot, seq);
                    let st =
                        sys::cuMemcpyHtoDAsync_v2(dst_dev, self.rx_pinned[0], total_bytes, stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuEventRecord(self.ev_h2d[0], stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                self.h2d_in_flight[0] = true;
                return Ok(());
            }

            // Full-duplex ping-pong fallback when /dev/shm host registration is unavailable.
            unsafe {
                let st = sys::cuEventRecord(self.ev_stage1, stream);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(self.st_d2h, self.ev_stage1, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(self.st_h2d, self.ev_stage1, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            let slice_bytes = dma_slice_bytes(total_bytes);
            let n_slices = total_bytes.div_ceil(slice_bytes);
            let len0 = total_bytes.min(slice_bytes);
            unsafe {
                let st = sys::cuMemcpyDtoHAsync_v2(self.tx_pinned[0], src_dev, len0, self.st_d2h);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuEventRecord(self.ev_d2h[0], self.st_d2h);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            for s in 0..n_slices {
                let cur = s & 1;
                let cur_off = s * slice_bytes;
                let cur_len = (total_bytes - cur_off).min(slice_bytes);
                if s + 1 < n_slices {
                    let nxt = cur ^ 1;
                    let nxt_off = (s + 1) * slice_bytes;
                    let nxt_len = (total_bytes - nxt_off).min(slice_bytes);
                    unsafe {
                        let st = sys::cuMemcpyDtoHAsync_v2(
                            self.tx_pinned[nxt],
                            src_dev + nxt_off as u64,
                            nxt_len,
                            self.st_d2h,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                        let st = sys::cuEventRecord(self.ev_d2h[nxt], self.st_d2h);
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                }
                wait_cuda_event(self.ev_d2h[cur])?;
                self.seq = next_dma_seq(self.seq);
                let seq = self.seq;
                let slot = (seq & DMA_RING_MASK) as usize;
                self.reclaim_bounce_tx_slot(slot);
                unsafe {
                    let dst = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(self.tx_pinned[cur].cast::<u8>(), dst, cur_len);
                    dma_tag_ref(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    )
                    .store(seq, Ordering::Release);
                    self.last_tx_seq[slot] = seq;
                    let rem_island = 1 - self.island;
                    let rem_tag =
                        dma_tag_ref(self.shm_base, slot, rem_island, self.clique_size, self.lane);
                    wait_u32_eq(rem_tag, seq);
                    if self.h2d_in_flight[cur] {
                        wait_cuda_event(self.ev_h2d[cur])?;
                        self.h2d_in_flight[cur] = false;
                    }
                    let src = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        rem_island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(src, self.rx_pinned[cur].cast::<u8>(), cur_len);
                    self.ack_bounce_rx_slot(slot, seq);
                    let st = sys::cuMemcpyHtoDAsync_v2(
                        dst_dev + cur_off as u64,
                        self.rx_pinned[cur],
                        cur_len,
                        self.st_h2d,
                    );
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuEventRecord(self.ev_h2d[cur], self.st_h2d);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                self.h2d_in_flight[cur] = true;
            }
            unsafe {
                let st = sys::cuEventRecord(self.ev_h2d_done, self.st_h2d);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuStreamWaitEvent(stream, self.ev_h2d_done, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            Ok(())
        }

        fn exchange_bytes_from_event(
            &mut self,
            src_dev: u64,
            dst_dev: u64,
            total_bytes: usize,
            wait_ev: sys::CUevent,
            done_ev: sys::CUevent,
        ) -> std::result::Result<(), i32> {
            self.context.bind_to_thread().map_err(|e| e.0 as i32)?;
            if total_bytes == 0 {
                unsafe {
                    let st = sys::cuStreamWaitEvent(self.st_h2d, wait_ev, 0);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuEventRecord(done_ev, self.st_h2d);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                return Ok(());
            }
            unsafe {
                let st = sys::cuStreamWaitEvent(self.st_d2h, wait_ev, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                // Guard stripe_remote H2D writes against deferred add_stream reads from the prior layer.
                let st = sys::cuStreamWaitEvent(self.st_h2d, wait_ev, 0);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            if self.direct_shm {
                self.exchange_direct_pipelined(src_dev, dst_dev, total_bytes)?;
                unsafe {
                    let st = sys::cuEventRecord(done_ev, self.st_h2d);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                return Ok(());
            }
            let slice_bytes = dma_slice_bytes(total_bytes);
            let n_slices = total_bytes.div_ceil(slice_bytes);
            let len0 = total_bytes.min(slice_bytes);
            unsafe {
                let st = sys::cuMemcpyDtoHAsync_v2(self.tx_pinned[0], src_dev, len0, self.st_d2h);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
                let st = sys::cuEventRecord(self.ev_d2h[0], self.st_d2h);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            for s in 0..n_slices {
                let cur = s & 1;
                let cur_off = s * slice_bytes;
                let cur_len = (total_bytes - cur_off).min(slice_bytes);
                if s + 1 < n_slices {
                    let nxt = cur ^ 1;
                    let nxt_off = (s + 1) * slice_bytes;
                    let nxt_len = (total_bytes - nxt_off).min(slice_bytes);
                    unsafe {
                        let st = sys::cuMemcpyDtoHAsync_v2(
                            self.tx_pinned[nxt],
                            src_dev + nxt_off as u64,
                            nxt_len,
                            self.st_d2h,
                        );
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                        let st = sys::cuEventRecord(self.ev_d2h[nxt], self.st_d2h);
                        if st != sys::CUresult::CUDA_SUCCESS {
                            return Err(st as i32);
                        }
                    }
                }
                wait_cuda_event(self.ev_d2h[cur])?;
                self.seq = next_dma_seq(self.seq);
                let seq = self.seq;
                let slot = (seq & DMA_RING_MASK) as usize;
                self.reclaim_bounce_tx_slot(slot);
                unsafe {
                    let dst = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(self.tx_pinned[cur].cast::<u8>(), dst, cur_len);
                    dma_tag_ref(
                        self.shm_base,
                        slot,
                        self.island,
                        self.clique_size,
                        self.lane,
                    )
                    .store(seq, Ordering::Release);
                    self.last_tx_seq[slot] = seq;
                    let rem_island = 1 - self.island;
                    let rem_tag =
                        dma_tag_ref(self.shm_base, slot, rem_island, self.clique_size, self.lane);
                    wait_u32_eq(rem_tag, seq);
                    if self.h2d_in_flight[cur] {
                        wait_cuda_event(self.ev_h2d[cur])?;
                        self.h2d_in_flight[cur] = false;
                    }
                    let src = dma_payload_ptr(
                        self.shm_base,
                        slot,
                        rem_island,
                        self.clique_size,
                        self.lane,
                    );
                    std::ptr::copy_nonoverlapping(src, self.rx_pinned[cur].cast::<u8>(), cur_len);
                    self.ack_bounce_rx_slot(slot, seq);
                    let st = sys::cuMemcpyHtoDAsync_v2(
                        dst_dev + cur_off as u64,
                        self.rx_pinned[cur],
                        cur_len,
                        self.st_h2d,
                    );
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                    let st = sys::cuEventRecord(self.ev_h2d[cur], self.st_h2d);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        return Err(st as i32);
                    }
                }
                self.h2d_in_flight[cur] = true;
            }
            unsafe {
                let st = sys::cuEventRecord(done_ev, self.st_h2d);
                if st != sys::CUresult::CUDA_SUCCESS {
                    return Err(st as i32);
                }
            }
            Ok(())
        }
    }

    impl Drop for DmaRuntime {
        fn drop(&mut self) {
            let _ = self.context.synchronize();
            let _current = Current::bind(&self.context);
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.ev_stage1);
                let _ = sys::cuEventDestroy_v2(self.ev_h2d_done);
                for ev in self.ev_d2h.into_iter().chain(self.ev_h2d.into_iter()) {
                    let _ = sys::cuEventDestroy_v2(ev);
                }
                let _ = sys::cuStreamDestroy_v2(self.st_d2h);
                let _ = sys::cuStreamDestroy_v2(self.st_h2d);
                if !self.flag_host.is_null() {
                    let _ = sys::cuMemFreeHost(self.flag_host.cast());
                }
                if self.direct_shm {
                    let _ = sys::cuMemHostUnregister(self.shm_base.cast());
                } else {
                    for p in self.tx_pinned.into_iter().chain(self.rx_pinned.into_iter()) {
                        let _ = ffi::mistralrs_v100_island_ar_host_free(p);
                    }
                }
            }
        }
    }

    struct InProcPeerBuffer {
        base: u64,
        large_base: u64,
        context: Arc<CudaContext>,
    }

    fn live_peer_buffers() -> &'static Mutex<HashMap<u64, Weak<InProcPeerBuffer>>> {
        static LIVE: OnceLock<Mutex<HashMap<u64, Weak<InProcPeerBuffer>>>> = OnceLock::new();
        LIVE.get_or_init(Default::default)
    }

    impl InProcPeerBuffer {
        fn alloc(context: &Arc<CudaContext>) -> std::result::Result<Arc<Self>, i32> {
            let mut base = std::ptr::null_mut();
            let status = unsafe { ffi::mistralrs_v100_island_ar_alloc(&mut base) };
            if status != 0 {
                return Err(status);
            }
            let mut large_ptr = std::ptr::null_mut();
            let large_base =
                if unsafe { ffi::mistralrs_v100_island_ar_large_alloc(&mut large_ptr) } == 0 {
                    large_ptr as u64
                } else {
                    0
                };
            let buf = Arc::new(Self {
                base: base as u64,
                large_base,
                context: context.clone(),
            });
            live_peer_buffers()
                .lock()
                .unwrap()
                .insert(buf.base, Arc::downgrade(&buf));
            Ok(buf)
        }

        fn find(base: u64) -> Option<Arc<Self>> {
            live_peer_buffers().lock().unwrap().get(&base)?.upgrade()
        }
    }

    impl Drop for InProcPeerBuffer {
        fn drop(&mut self) {
            if let Ok(mut live) = live_peer_buffers().lock() {
                live.remove(&self.base);
            }
            let _current = Current::bind(&self.context);
            unsafe {
                if self.large_base != 0 {
                    ffi::mistralrs_v100_island_ar_free(self.large_base as *mut c_void);
                }
                ffi::mistralrs_v100_island_ar_free(self.base as *mut c_void);
            }
        }
    }

    fn enable_peer_access(from: &CudaContext, to: &CudaContext) -> std::result::Result<(), i32> {
        from.bind_to_thread().map_err(|e| e.0 as i32)?;
        match unsafe { sys::cuCtxEnablePeerAccess(to.cu_ctx(), 0) } {
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                Ok(())
            }
            status => Err(status as i32),
        }
    }

    struct InProcHostBridge {
        id: u64,
        host_ptr: *mut c_void,
        dma_region: Box<[u8]>,
        context: Arc<CudaContext>,
    }

    unsafe impl Send for InProcHostBridge {}
    unsafe impl Sync for InProcHostBridge {}

    fn live_host_bridges() -> &'static Mutex<HashMap<u64, Weak<InProcHostBridge>>> {
        static LIVE: OnceLock<Mutex<HashMap<u64, Weak<InProcHostBridge>>>> = OnceLock::new();
        LIVE.get_or_init(Default::default)
    }

    impl InProcHostBridge {
        fn alloc(len: usize, context: &Arc<CudaContext>) -> std::result::Result<Arc<Self>, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut host_ptr: *mut c_void = std::ptr::null_mut();
            let mut dev_ptr = 0u64;
            let status = unsafe {
                ffi::mistralrs_v100_island_ar_host_alloc(&mut host_ptr, &mut dev_ptr, len, 1)
            };
            if status != 0 {
                return Err(status);
            }
            let dma_region = vec![0u8; DMA_SHM_BYTES].into_boxed_slice();
            let id = next_bridge_id();
            let bridge = Arc::new(Self {
                id,
                host_ptr,
                dma_region,
                context: context.clone(),
            });
            live_host_bridges()
                .lock()
                .unwrap()
                .insert(id, Arc::downgrade(&bridge));
            Ok(bridge)
        }

        fn find(id: u64) -> Option<Arc<Self>> {
            live_host_bridges().lock().unwrap().get(&id)?.upgrade()
        }

        fn device_ptr_for(&self, context: &CudaContext) -> std::result::Result<u64, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut dev_ptr = 0u64;
            let status =
                unsafe { ffi::mistralrs_v100_island_ar_host_dev_ptr(self.host_ptr, &mut dev_ptr) };
            if status != 0 {
                return Err(status);
            }
            Ok(dev_ptr)
        }

        fn dma_ptr(&self) -> *mut u8 {
            self.dma_region.as_ptr() as *mut u8
        }
    }

    impl Drop for InProcHostBridge {
        fn drop(&mut self) {
            if let Ok(mut live) = live_host_bridges().lock() {
                live.remove(&self.id);
            }
            let _current = Current::bind(&self.context);
            unsafe {
                let _ = ffi::mistralrs_v100_island_ar_host_free(self.host_ptr);
            }
        }
    }

    #[cfg(unix)]
    mod ipc_unix {
        use std::ffi::{c_void, CString};
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Mutex};

        use candle_core::cuda::cudarc::driver::{sys, CudaContext};

        use super::super::{
            island_ipc_env_enabled, COMPRESS_INT4, COMPRESS_INT5, COMPRESS_INT6, COMPRESS_INT8,
            QUAD_SMALL_MAX_BYTES,
        };
        use super::{
            bridge_half_ranges, can_access_peer, ffi, gather_bytes,
            host_iommu_allows_shm_devicemap, island_compress_enabled, island_prefill_compress_mode,
            next_bridge_id, Current, DmaRuntime, IslandAllReduce, IslandBacking, IslandTopology,
            ZcProxyRuntime, DMA_HALF1_OFFSET, DMA_SHM_BYTES, DMA_SLOT_BYTES, HOST_ID_BYTES,
            LARGE_MAX_BYTES, LARGE_QUARTER_CHUNK_BYTES, MAX_CLIQUE, REGISTER_FLAGS, SHM_NAME_BYTES,
        };
        use candle_core::cuda::cudarc;
        use candle_core::{Device, Result};

        pub(super) struct ShmUnlinkGuard(CString);

        impl Drop for ShmUnlinkGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = libc::unlink(self.0.as_ptr());
                }
            }
        }

        pub(super) struct IpcPeers {
            pub(super) bases: [u64; MAX_CLIQUE],
            pub(super) large_bases: [u64; MAX_CLIQUE],
            pub(super) partner_base: u64,
            pub(super) partner_large_base: u64,
            pub(super) clique_size: usize,
            pub(super) own_lane: usize,
            pub(super) context: Arc<CudaContext>,
        }

        impl Drop for IpcPeers {
            fn drop(&mut self) {
                let _current = Current::bind(&self.context);
                if self.partner_large_base != 0 {
                    unsafe {
                        ffi::mistralrs_v100_island_ar_close_ipc(
                            self.partner_large_base as *mut c_void,
                        );
                    }
                }
                if self.partner_base != 0 {
                    unsafe {
                        ffi::mistralrs_v100_island_ar_close_ipc(self.partner_base as *mut c_void);
                    }
                }
                for lane in 0..self.clique_size {
                    let lptr = self.large_bases[lane] as *mut c_void;
                    if !lptr.is_null() {
                        unsafe {
                            if lane == self.own_lane {
                                ffi::mistralrs_v100_island_ar_free(lptr);
                            } else {
                                ffi::mistralrs_v100_island_ar_close_ipc(lptr);
                            }
                        }
                    }
                    let ptr = self.bases[lane] as *mut c_void;
                    if ptr.is_null() {
                        continue;
                    }
                    unsafe {
                        if lane == self.own_lane {
                            ffi::mistralrs_v100_island_ar_free(ptr);
                        } else {
                            ffi::mistralrs_v100_island_ar_close_ipc(ptr);
                        }
                    }
                }
            }
        }

        pub(super) struct IpcHostBridge {
            ptr: *mut c_void,
            len: usize,
            pub(super) dev_ptr: u64,
            registered: bool,
            context: Arc<CudaContext>,
        }

        unsafe impl Send for IpcHostBridge {}
        unsafe impl Sync for IpcHostBridge {}

        const PAGE_BYTES: usize = 4096;

        impl IpcHostBridge {
            fn init_region(
                ptr: *mut c_void,
                len: usize,
                zero_range: Option<(usize, usize)>,
                context: &Arc<CudaContext>,
            ) -> Self {
                #[cfg(target_os = "linux")]
                unsafe {
                    let _ = libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
                }
                if let Some((start, end)) = zero_range {
                    let s = start.min(len);
                    let e = end.min(len);
                    if e > s {
                        unsafe {
                            std::ptr::write_bytes(ptr.cast::<u8>().add(s), 0, e - s);
                        }
                    }
                }
                Self {
                    ptr,
                    len,
                    dev_ptr: 0,
                    registered: false,
                    context: context.clone(),
                }
            }

            // Defer cuMemHostRegister_v2 until both halves finish NUMA first-touch zeroing.
            fn finalize_mapping(
                &mut self,
                register_devicemap: bool,
            ) -> std::result::Result<(), i32> {
                if !register_devicemap {
                    for off in (0..self.len).step_by(PAGE_BYTES) {
                        unsafe {
                            let byte = std::sync::atomic::AtomicU8::from_ptr(
                                self.ptr.cast::<u8>().add(off),
                            );
                            byte.fetch_or(0, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    return Ok(());
                }
                if self.context.bind_to_thread().is_err() {
                    return Err(-1);
                }
                let reg = unsafe { sys::cuMemHostRegister_v2(self.ptr, self.len, REGISTER_FLAGS) };
                if reg != sys::CUresult::CUDA_SUCCESS {
                    return Err(reg as i32);
                }
                let mut dev_ptr: sys::CUdeviceptr = 0;
                let status =
                    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, self.ptr, 0) };
                if status != sys::CUresult::CUDA_SUCCESS {
                    unsafe {
                        let _ = sys::cuMemHostUnregister(self.ptr);
                    }
                    return Err(status as i32);
                }
                self.dev_ptr = dev_ptr as u64;
                self.registered = true;
                Ok(())
            }

            pub(super) fn create_rank0_split(
                prefix: &str,
                len: usize,
                zero_end: usize,
                context: &Arc<CudaContext>,
            ) -> std::result::Result<(Self, ShmUnlinkGuard, [u8; SHM_NAME_BYTES]), i32>
            {
                let name = format!("{prefix}_{}_{:016x}", std::process::id(), next_bridge_id());
                let c_name = CString::new(name.as_bytes()).map_err(|_| -1)?;
                if name.len() >= SHM_NAME_BYTES {
                    return Err(-1);
                }
                let fd = unsafe {
                    libc::open(
                        c_name.as_ptr(),
                        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                        0o600,
                    )
                };
                if fd < 0 {
                    return Err(-1);
                }
                let guard = ShmUnlinkGuard(c_name);
                if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    return Err(-1);
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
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
                    return Err(-1);
                }
                let bridge = Self::init_region(ptr, len, Some((0, zero_end)), context);
                let mut name_buf = [0u8; SHM_NAME_BYTES];
                name_buf[..name.len()].copy_from_slice(name.as_bytes());
                Ok((bridge, guard, name_buf))
            }

            pub(super) fn open_peer_split(
                prefix: &str,
                name_buf: &[u8; SHM_NAME_BYTES],
                len: usize,
                zero_range: Option<(usize, usize)>,
                context: &Arc<CudaContext>,
            ) -> std::result::Result<Self, i32> {
                let end = name_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(SHM_NAME_BYTES);
                let path = std::str::from_utf8(&name_buf[..end]).map_err(|_| -1)?;
                if !path.starts_with(prefix) {
                    return Err(-1);
                }
                let c_name = CString::new(path).map_err(|_| -1)?;
                let fd = unsafe { libc::open(c_name.as_ptr(), libc::O_RDWR, 0) };
                if fd < 0 {
                    return Err(-1);
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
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
                    return Err(-1);
                }
                Ok(Self::init_region(ptr, len, zero_range, context))
            }

            pub(super) fn host_ptr(&self) -> *mut u8 {
                self.ptr.cast::<u8>()
            }
        }

        impl Drop for IpcHostBridge {
            fn drop(&mut self) {
                if self.registered {
                    let _current = Current::bind(&self.context);
                    let status = unsafe { sys::cuMemHostUnregister(self.ptr) };
                    if status == sys::CUresult::CUDA_SUCCESS {
                        unsafe {
                            let _ = libc::munmap(self.ptr, self.len);
                        }
                    }
                } else {
                    unsafe {
                        let _ = libc::munmap(self.ptr, self.len);
                    }
                }
            }
        }

        fn read_host_identity() -> Option<[u8; HOST_ID_BYTES]> {
            let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
                .ok()
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            let mut host_raw = [0u8; 256];
            let rc = unsafe { libc::gethostname(host_raw.as_mut_ptr().cast(), host_raw.len()) };
            if rc != 0 {
                return None;
            }
            let host_len = host_raw
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(host_raw.len());
            let host = std::str::from_utf8(&host_raw[..host_len]).ok()?.trim();
            if boot.is_empty() && host.is_empty() {
                return None;
            }
            let combined = format!("{boot}:{host}");
            let mut out = [0u8; HOST_ID_BYTES];
            out[0] = 1;
            let copy_len = combined.len().min(HOST_ID_BYTES - 1);
            out[1..1 + copy_len].copy_from_slice(&combined.as_bytes()[..copy_len]);
            Some(out)
        }

        pub(super) fn setup_ipc(
            comm: &cudarc::nccl::Comm,
            device: &Device,
        ) -> Result<Option<IslandAllReduce>> {
            setup_ipc_with_topology(comm, device, None)
        }

        pub(super) fn setup_ipc_with_topology(
            comm: &cudarc::nccl::Comm,
            device: &Device,
            discovered: Option<&crate::v100::topology::DiscoveredTopology>,
        ) -> Result<Option<IslandAllReduce>> {
            const DEVICEMAP_SHM_PREFIX: &str = "/dev/shm/mistralrs_v100_ibridge";
            const DMA_SHM_PREFIX: &str = "/dev/shm/mistralrs_v100_idma";

            let (rank, world) = (comm.rank(), comm.world_size());
            let (
                topo,
                island,
                lane,
                clique_ranks,
                peer_ordinals,
                allow_pcie_p2p,
                partner_rank,
                cross_cum_weights,
                second_half_leader,
                is_quad,
            ) = if let Some(d) = discovered {
                if matches!(
                    d.topology.kind(),
                    crate::v100::topology::V100TopologyKind::FullNvSwitch { .. }
                        | crate::v100::topology::V100TopologyKind::FlatHostBridge { .. }
                ) {
                    return Ok(None);
                }
                let Some(t) = IslandTopology::for_world_and_clique(world, d.topology.clique_size())
                else {
                    return Ok(None);
                };
                let isl = d.topology.island_of(rank);
                let ln = d.topology.lane_of(rank);
                let cr = d.topology.clique_peers_physical(rank);
                let pr = d.topology.partner_of(rank);
                let cw = d.topology.cross_cum_weights();
                let leader2 = d.topology.logical_to_physical()[world / 2];
                let quad = matches!(
                    d.topology.kind(),
                    crate::v100::topology::V100TopologyKind::QuadPciePairs { .. }
                );
                (
                    t,
                    isl,
                    ln,
                    cr,
                    d.rank_ordinals.clone(),
                    d.allow_pcie_p2p,
                    pr,
                    cw,
                    leader2,
                    quad,
                )
            } else {
                let Some(t) = IslandTopology::for_world(world) else {
                    return Ok(None);
                };
                let isl = t.island(rank);
                let ln = t.lane(rank);
                let start = t.clique_start(isl);
                let cr: Vec<usize> = (start..start + t.clique_size).collect();
                (
                    t,
                    isl,
                    ln,
                    cr,
                    (0..world).collect(),
                    host_iommu_allows_shm_devicemap(),
                    None,
                    None,
                    world / 2,
                    false,
                )
            };

            let is_hybrid = partner_rank.is_some();
            let context = device.as_cuda_device()?.cuda_stream().context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let ordinal = context.ordinal();
            let handle_bytes = unsafe { ffi::mistralrs_v100_island_ar_handle_bytes() } as usize;

            let mut peers = IpcPeers {
                bases: [0; MAX_CLIQUE],
                large_bases: [0; MAX_CLIQUE],
                partner_base: 0,
                partner_large_base: 0,
                clique_size: topo.clique_size,
                own_lane: lane,
                context: context.clone(),
            };

            let mut offer = vec![0u8; 2 + HOST_ID_BYTES + 2 * handle_bytes];
            let ipc_req = island_ipc_env_enabled();
            let devicemap_ok =
                super::super::island_ipc_env_forced() || host_iommu_allows_shm_devicemap();
            let clique_p2p_ok = clique_ranks
                .iter()
                .filter(|&&pr| pr != rank)
                .all(|&pr| can_access_peer(ordinal, peer_ordinals[pr], allow_pcie_p2p));
            let partner_nvlink_ok = partner_rank.is_none_or(|pr| {
                crate::v100::topology::query_peer_link(ordinal as i32, peer_ordinals[pr] as i32)
                    .native_atomic
            });
            let eligible = ipc_req && super::sm70(device) && clique_p2p_ok && partner_nvlink_ok;
            if let (true, Some(host_id)) = (eligible, read_host_identity()) {
                let mut own: *mut c_void = std::ptr::null_mut();
                let status = unsafe {
                    ffi::mistralrs_v100_island_ar_alloc_ipc(
                        &mut own,
                        offer[2 + HOST_ID_BYTES..2 + HOST_ID_BYTES + handle_bytes]
                            .as_mut_ptr()
                            .cast(),
                    )
                };
                if status == 0 {
                    offer[0] = 1;
                    offer[2..2 + HOST_ID_BYTES].copy_from_slice(&host_id);
                    peers.bases[lane] = own as u64;
                    let mut own_large: *mut c_void = std::ptr::null_mut();
                    let lstatus = unsafe {
                        ffi::mistralrs_v100_island_ar_large_alloc_ipc(
                            &mut own_large,
                            offer[2 + HOST_ID_BYTES + handle_bytes..]
                                .as_mut_ptr()
                                .cast(),
                        )
                    };
                    if lstatus == 0 {
                        offer[1] = 1;
                        peers.large_bases[lane] = own_large as u64;
                    }
                }
            }

            let offers = gather_bytes(comm, device, &offer)?;
            let ref_host = &offers[0][2..2 + HOST_ID_BYTES];
            let all_same_host = ref_host[0] == 1
                && offers
                    .iter()
                    .all(|r| r[0] == 1 && &r[2..2 + HOST_ID_BYTES] == ref_host);
            if !all_same_host {
                return Ok(None);
            }
            let all_large = offers.iter().all(|r| r[1] == 1);

            let mut ipc_ok = true;
            let mut large_ok = all_large;
            for (peer_lane, &peer_rank) in clique_ranks.iter().enumerate() {
                if peer_rank == rank {
                    continue;
                }
                let mut base: *mut c_void = std::ptr::null_mut();
                let status = unsafe {
                    ffi::mistralrs_v100_island_ar_open_ipc(
                        offers[peer_rank][2 + HOST_ID_BYTES..2 + HOST_ID_BYTES + handle_bytes]
                            .as_ptr()
                            .cast(),
                        &mut base,
                    )
                };
                if status != 0 {
                    ipc_ok = false;
                    break;
                }
                peers.bases[peer_lane] = base as u64;
                if large_ok {
                    let mut lbase: *mut c_void = std::ptr::null_mut();
                    let lstatus = unsafe {
                        ffi::mistralrs_v100_island_ar_open_ipc(
                            offers[peer_rank][2 + HOST_ID_BYTES + handle_bytes..]
                                .as_ptr()
                                .cast(),
                            &mut lbase,
                        )
                    };
                    if lstatus == 0 {
                        peers.large_bases[peer_lane] = lbase as u64;
                    } else {
                        large_ok = false;
                    }
                }
            }

            if ipc_ok {
                if let Some(pr) = partner_rank {
                    let mut pbase: *mut c_void = std::ptr::null_mut();
                    let pstatus = unsafe {
                        ffi::mistralrs_v100_island_ar_open_ipc(
                            offers[pr][2 + HOST_ID_BYTES..2 + HOST_ID_BYTES + handle_bytes]
                                .as_ptr()
                                .cast(),
                            &mut pbase,
                        )
                    };
                    if pstatus == 0 && !pbase.is_null() {
                        peers.partner_base = pbase as u64;
                        if large_ok {
                            let mut plbase: *mut c_void = std::ptr::null_mut();
                            let plstatus = unsafe {
                                ffi::mistralrs_v100_island_ar_open_ipc(
                                    offers[pr][2 + HOST_ID_BYTES + handle_bytes..]
                                        .as_ptr()
                                        .cast(),
                                    &mut plbase,
                                )
                            };
                            if plstatus == 0 && !plbase.is_null() {
                                peers.partner_large_base = plbase as u64;
                            } else {
                                large_ok = false;
                            }
                        }
                    } else {
                        ipc_ok = false;
                    }
                }
            }

            let small_max = unsafe { ffi::mistralrs_v100_island_ar_max_bytes() } as usize;
            let raw_chunk_cap =
                unsafe { ffi::mistralrs_v100_island_ar_large_chunk_bytes() } as usize;

            if is_hybrid {
                let cross_stream = if ipc_ok && large_ok {
                    super::OwnedCuStream::new(&context).ok().map(Mutex::new)
                } else {
                    None
                };
                let acks = gather_bytes(
                    comm,
                    device,
                    &[
                        u8::from(ipc_ok),
                        u8::from(large_ok && cross_stream.is_some()),
                    ],
                )?;
                if acks.iter().any(|r| r[0] != 1) {
                    return Ok(None);
                }
                let collective_large =
                    acks.iter().all(|r| r[1] == 1) && peers.partner_large_base != 0;
                let large_bases = if collective_large {
                    peers.large_bases
                } else {
                    [0; MAX_CLIQUE]
                };
                let partner_base = peers.partner_base;
                let partner_large_base = if collective_large {
                    peers.partner_large_base
                } else {
                    0
                };
                let max_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    small_max
                };
                let (mut stage_local_ptr, mut stage_remote_ptr) = (0u64, 0u64);
                unsafe {
                    ffi::mistralrs_v100_island_ar_stage_ptrs(
                        peers.bases[lane] as *mut c_void,
                        &mut stage_local_ptr,
                        &mut stage_remote_ptr,
                    );
                }
                let (
                    mut large_scatter_ptr,
                    mut large_local_ptr,
                    mut large_remote_ptr,
                    mut large_q_local_ptr,
                ) = (0u64, 0u64, 0u64, 0u64);
                let mut large_band_local = [0u64; 2];
                let mut large_band_remote = [0u64; 2];
                let mut large_band_q_local = [0u64; 2];
                let mut large_4band_local = [0u64; 4];
                let mut large_4band_remote = [0u64; 4];
                let mut large_4band_q_local = [0u64; 4];
                if collective_large {
                    unsafe {
                        ffi::mistralrs_v100_island_ar_large_scatter_ptr(
                            large_bases[lane] as *mut c_void,
                            &mut large_scatter_ptr,
                        );
                        ffi::mistralrs_v100_island_ar_large_ptrs(
                            large_bases[lane] as *mut c_void,
                            &mut large_local_ptr,
                            &mut large_remote_ptr,
                        );
                        ffi::mistralrs_v100_island_ar_large_q_ptrs(
                            large_bases[lane] as *mut c_void,
                            &mut large_q_local_ptr,
                        );
                        for s in 0..2 {
                            ffi::mistralrs_v100_island_ar_large_band_ptrs(
                                large_bases[lane] as *mut c_void,
                                s as i32,
                                &mut large_band_local[s],
                                &mut large_band_remote[s],
                                &mut large_band_q_local[s],
                            );
                        }
                        for s in 0..4 {
                            ffi::mistralrs_v100_island_ar_large_4band_ptrs(
                                large_bases[lane] as *mut c_void,
                                s as i32,
                                &mut large_4band_local[s],
                                &mut large_4band_remote[s],
                                &mut large_4band_q_local[s],
                            );
                        }
                    }
                }
                if rank == 0 {
                    tracing::info!(
                        "[v100] hybrid cube-mesh {}x{} direct NVLink2 cross-island all-reduce enabled (cross_weights={:?}, max_mib={})",
                        topo.num_islands,
                        topo.clique_size,
                        cross_cum_weights,
                        max_bytes >> 20
                    );
                }
                return Ok(Some(IslandAllReduce {
                    island_bases: peers.bases,
                    large_bases,
                    partner_base,
                    partner_large_base,
                    cross_cum_weights,
                    bridge_dev_ptr: 0,
                    stage_local_ptr,
                    stage_remote_ptr,
                    large_scatter_ptr,
                    large_local_ptr,
                    large_remote_ptr,
                    large_q_local_ptr,
                    large_band_local,
                    large_band_remote,
                    large_band_q_local,
                    large_4band_local,
                    large_4band_remote,
                    large_4band_q_local,
                    topo,
                    rank,
                    island,
                    lane,
                    small_max_bytes: small_max,
                    large_chunk_cap: raw_chunk_cap,
                    max_bytes,
                    dma: None,
                    cross_stream: if collective_large { cross_stream } else { None },
                    ag_slot: AtomicUsize::new(0),
                    context,
                    zc_proxy: None,
                    _backing: IslandBacking::Ipc {
                        _peers: peers,
                        _dev_bridge: None,
                        _dma_bridge: None,
                    },
                }));
            }

            let bridge_bytes = unsafe { ffi::mistralrs_v100_island_ar_bridge_bytes() };
            let bridge_hdr_bytes = unsafe { ffi::mistralrs_v100_island_ar_bridge_header_bytes() };
            let dev_split = bridge_hdr_bytes + (bridge_bytes - bridge_hdr_bytes) / 2;
            let ((_, dma_half0_end), dma_half1) =
                bridge_half_ranges(DMA_SHM_BYTES, DMA_HALF1_OFFSET);
            let ((_, dev_half0_end), dev_half1) = bridge_half_ranges(bridge_bytes, dev_split);

            let mut rank0_dev_bridge: Option<IpcHostBridge> = None;
            let mut rank0_dma_bridge: Option<IpcHostBridge> = None;
            let mut dev_unlink: Option<ShmUnlinkGuard> = None;
            let mut dma_unlink: Option<ShmUnlinkGuard> = None;
            let mut shm_record = vec![0u8; 2 + 2 * SHM_NAME_BYTES];
            if rank == 0 && ipc_ok {
                if let Ok((dma_b, dma_g, dma_name)) = IpcHostBridge::create_rank0_split(
                    DMA_SHM_PREFIX,
                    DMA_SHM_BYTES,
                    dma_half0_end,
                    &context,
                ) {
                    shm_record[0] = 1;
                    shm_record[2..2 + SHM_NAME_BYTES].copy_from_slice(&dma_name);
                    rank0_dma_bridge = Some(dma_b);
                    dma_unlink = Some(dma_g);
                    if devicemap_ok {
                        if let Ok((dev_b, dev_g, dev_name)) = IpcHostBridge::create_rank0_split(
                            DEVICEMAP_SHM_PREFIX,
                            bridge_bytes,
                            dev_half0_end,
                            &context,
                        ) {
                            shm_record[1] = 1;
                            shm_record[2 + SHM_NAME_BYTES..].copy_from_slice(&dev_name);
                            rank0_dev_bridge = Some(dev_b);
                            dev_unlink = Some(dev_g);
                        }
                    }
                }
            } else {
                shm_record[0] = u8::from(ipc_ok);
                shm_record[1] = u8::from(ipc_ok && devicemap_ok);
            }

            let shm_records = gather_bytes(comm, device, &shm_record)?;
            if shm_records.iter().any(|r| r[0] != 1) {
                drop(dev_unlink);
                drop(dma_unlink);
                return Ok(None);
            }
            let use_devicemap = shm_records[0][1] == 1 && shm_records.iter().all(|r| r[1] == 1);

            let mut dma_name = [0u8; SHM_NAME_BYTES];
            dma_name.copy_from_slice(&shm_records[0][2..2 + SHM_NAME_BYTES]);
            let mut dma_bridge = if rank == 0 {
                rank0_dma_bridge
            } else {
                let zero_range = (rank == second_half_leader).then_some(dma_half1);
                IpcHostBridge::open_peer_split(
                    DMA_SHM_PREFIX,
                    &dma_name,
                    DMA_SHM_BYTES,
                    zero_range,
                    &context,
                )
                .ok()
            };

            let mut dev_bridge = if use_devicemap {
                let mut dev_name = [0u8; SHM_NAME_BYTES];
                dev_name.copy_from_slice(&shm_records[0][2 + SHM_NAME_BYTES..]);
                if rank == 0 {
                    rank0_dev_bridge
                } else {
                    let zero_range = (rank == second_half_leader).then_some(dev_half1);
                    IpcHostBridge::open_peer_split(
                        DEVICEMAP_SHM_PREFIX,
                        &dev_name,
                        bridge_bytes,
                        zero_range,
                        &context,
                    )
                    .ok()
                }
            } else {
                None
            };

            // Wait for Socket 0 and Socket 1 first-touch zeroing before cuMemHostRegister_v2.
            let zero_ok = dma_bridge.is_some() && (!use_devicemap || dev_bridge.is_some());
            let zero_acks = gather_bytes(comm, device, &[u8::from(zero_ok)])?;
            if zero_acks.iter().any(|r| r[0] != 1) {
                drop(dev_unlink);
                drop(dma_unlink);
                return Ok(None);
            }

            let dma_mapped_ok = dma_bridge
                .as_mut()
                .is_some_and(|b| b.finalize_mapping(false).is_ok());
            let dev_mapped_ok = !use_devicemap
                || dev_bridge
                    .as_mut()
                    .is_some_and(|b| b.finalize_mapping(true).is_ok());

            // Serialize SHM registration rank-by-rank to avoid os_lock_user_pages contention.
            let mut dma_rt = None;
            for reg_rank in 0..world {
                if rank == reg_rank && dma_mapped_ok && dev_mapped_ok {
                    dma_rt = dma_bridge.as_ref().and_then(|b| {
                        DmaRuntime::new(
                            b.host_ptr(),
                            true,
                            island,
                            topo.clique_size,
                            topo.num_islands,
                            lane,
                            &context,
                        )
                        .ok()
                    });
                }
                let _ = gather_bytes(comm, device, &[1u8])?;
            }
            let zc_proxy = if !use_devicemap && topo.num_islands == 2 && dma_mapped_ok {
                dma_bridge.as_ref().and_then(|b| {
                    ZcProxyRuntime::new(
                        b.host_ptr(),
                        rank,
                        island,
                        topo.clique_size,
                        lane,
                        &context,
                    )
                    .ok()
                })
            } else {
                None
            };
            let local_ready = dma_mapped_ok
                && dev_mapped_ok
                && dma_rt.is_some()
                && if use_devicemap {
                    dev_bridge.is_some()
                } else if topo.num_islands == 2 {
                    zc_proxy.is_some()
                } else {
                    true
                };
            let direct_ok = dma_rt.as_ref().is_some_and(DmaRuntime::is_direct_shm);
            let ack_res = gather_bytes(
                comm,
                device,
                &[
                    u8::from(local_ready),
                    u8::from(large_ok),
                    u8::from(direct_ok),
                ],
            );
            drop(dev_unlink);
            drop(dma_unlink);
            let acks = ack_res?;
            if acks.iter().any(|r| r[0] != 1) {
                return Ok(None);
            }
            let collective_large = acks.iter().all(|r| r[1] == 1);
            let collective_direct = acks.iter().all(|r| r[2] == 1);
            if !collective_direct {
                let bounce_ok = dma_rt
                    .as_mut()
                    .is_some_and(|rt| rt.downgrade_to_bounce().is_ok());
                let bounce_acks = gather_bytes(comm, device, &[u8::from(bounce_ok)])?;
                if bounce_acks.iter().any(|r| r[0] != 1) {
                    return Ok(None);
                }
            }
            let dma_bridge = dma_bridge.expect("verified collective DMA bridge");
            let dma_rt = dma_rt.expect("verified DMA runtime");
            let bridge_dev_ptr = dev_bridge.as_ref().map_or(0, |b| b.dev_ptr);
            let large_bases = if collective_large {
                peers.large_bases
            } else {
                [0; MAX_CLIQUE]
            };
            let (small_max_bytes, large_chunk_cap, max_bytes) = if is_quad {
                let s_max = small_max.min(QUAD_SMALL_MAX_BYTES);
                let l_cap = raw_chunk_cap.min(LARGE_QUARTER_CHUNK_BYTES);
                let m_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    s_max
                };
                (s_max, l_cap, m_bytes)
            } else {
                let m_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    small_max
                };
                (small_max, raw_chunk_cap, m_bytes)
            };
            let (mut stage_local_ptr, mut stage_remote_ptr) = (0u64, 0u64);
            unsafe {
                ffi::mistralrs_v100_island_ar_stage_ptrs(
                    peers.bases[lane] as *mut c_void,
                    &mut stage_local_ptr,
                    &mut stage_remote_ptr,
                );
            }
            let (
                mut large_scatter_ptr,
                mut large_local_ptr,
                mut large_remote_ptr,
                mut large_q_local_ptr,
            ) = (0u64, 0u64, 0u64, 0u64);
            let mut large_band_local = [0u64; 2];
            let mut large_band_remote = [0u64; 2];
            let mut large_band_q_local = [0u64; 2];
            let mut large_4band_local = [0u64; 4];
            let mut large_4band_remote = [0u64; 4];
            let mut large_4band_q_local = [0u64; 4];
            if collective_large {
                unsafe {
                    ffi::mistralrs_v100_island_ar_large_scatter_ptr(
                        large_bases[lane] as *mut c_void,
                        &mut large_scatter_ptr,
                    );
                    ffi::mistralrs_v100_island_ar_large_ptrs(
                        large_bases[lane] as *mut c_void,
                        &mut large_local_ptr,
                        &mut large_remote_ptr,
                    );
                    ffi::mistralrs_v100_island_ar_large_q_ptrs(
                        large_bases[lane] as *mut c_void,
                        &mut large_q_local_ptr,
                    );
                    for s in 0..2 {
                        ffi::mistralrs_v100_island_ar_large_band_ptrs(
                            large_bases[lane] as *mut c_void,
                            s as i32,
                            &mut large_band_local[s],
                            &mut large_band_remote[s],
                            &mut large_band_q_local[s],
                        );
                    }
                    for s in 0..4 {
                        ffi::mistralrs_v100_island_ar_large_4band_ptrs(
                            large_bases[lane] as *mut c_void,
                            s as i32,
                            &mut large_4band_local[s],
                            &mut large_4band_remote[s],
                            &mut large_4band_q_local[s],
                        );
                    }
                }
            }
            let compress_int8 = island_compress_enabled() && large_q_local_ptr != 0;
            let prefill_bits = if compress_int8 {
                match island_prefill_compress_mode() {
                    COMPRESS_INT4 => 4,
                    COMPRESS_INT5 => 5,
                    COMPRESS_INT6 => 6,
                    COMPRESS_INT8 => 8,
                    _ => 16,
                }
            } else {
                16
            };
            if rank == 0 {
                tracing::info!(
                    "[v100] multi-island {}x{} hierarchical all-reduce enabled (devicemap={}, zc_proxy={}, direct_dma={}, dma_slot_kib={}, compress_int8={}, prefill_bits={}, max_mib={})",
                    topo.num_islands,
                    topo.clique_size,
                    bridge_dev_ptr != 0,
                    zc_proxy.is_some(),
                    dma_rt.is_direct_shm(),
                    DMA_SLOT_BYTES >> 10,
                    compress_int8,
                    prefill_bits,
                    max_bytes >> 20
                );
            }
            Ok(Some(IslandAllReduce {
                island_bases: peers.bases,
                large_bases,
                partner_base: 0,
                partner_large_base: 0,
                cross_cum_weights: None,
                bridge_dev_ptr,
                stage_local_ptr,
                stage_remote_ptr,
                large_scatter_ptr,
                large_local_ptr,
                large_remote_ptr,
                large_q_local_ptr,
                large_band_local,
                large_band_remote,
                large_band_q_local,
                large_4band_local,
                large_4band_remote,
                large_4band_q_local,
                topo,
                rank,
                island,
                lane,
                small_max_bytes,
                large_chunk_cap,
                max_bytes,
                dma: Some(Mutex::new(dma_rt)),
                cross_stream: None,
                ag_slot: AtomicUsize::new(0),
                context,
                zc_proxy,
                _backing: IslandBacking::Ipc {
                    _peers: peers,
                    _dev_bridge: dev_bridge,
                    _dma_bridge: Some(dma_bridge),
                },
            }))
        }
    }

    pub(super) struct OwnedCuStream {
        stream: sys::CUstream,
        context: Arc<CudaContext>,
    }

    unsafe impl Send for OwnedCuStream {}

    impl OwnedCuStream {
        pub(super) fn new(context: &Arc<CudaContext>) -> std::result::Result<Self, i32> {
            DmaRuntime::create_stream().map(|stream| Self {
                stream,
                context: context.clone(),
            })
        }
    }

    impl Drop for OwnedCuStream {
        fn drop(&mut self) {
            if !self.stream.is_null() {
                let _current = Current::bind(&self.context);
                unsafe {
                    let _ = sys::cuStreamDestroy_v2(self.stream);
                }
            }
        }
    }

    enum IslandBacking {
        #[cfg(unix)]
        Ipc {
            _peers: ipc_unix::IpcPeers,
            _dev_bridge: Option<ipc_unix::IpcHostBridge>,
            _dma_bridge: Option<ipc_unix::IpcHostBridge>,
        },
        InProc {
            _peers: Vec<Arc<InProcPeerBuffer>>,
            _bridge: Option<Arc<InProcHostBridge>>,
        },
    }

    pub(crate) struct IslandAllReduce {
        island_bases: [u64; MAX_CLIQUE],
        large_bases: [u64; MAX_CLIQUE],
        partner_base: u64,
        partner_large_base: u64,
        cross_cum_weights: Option<[i32; 5]>,
        bridge_dev_ptr: u64,
        stage_local_ptr: u64,
        stage_remote_ptr: u64,
        large_scatter_ptr: u64,
        large_local_ptr: u64,
        large_remote_ptr: u64,
        large_q_local_ptr: u64,
        large_band_local: [u64; 2],
        large_band_remote: [u64; 2],
        large_band_q_local: [u64; 2],
        large_4band_local: [u64; 4],
        large_4band_remote: [u64; 4],
        large_4band_q_local: [u64; 4],
        topo: IslandTopology,
        rank: usize,
        island: usize,
        lane: usize,
        small_max_bytes: usize,
        large_chunk_cap: usize,
        max_bytes: usize,
        dma: Option<Mutex<DmaRuntime>>,
        cross_stream: Option<Mutex<OwnedCuStream>>,
        ag_slot: AtomicUsize,
        context: Arc<CudaContext>,
        #[cfg(unix)]
        zc_proxy: Option<ZcProxyRuntime>,
        _backing: IslandBacking,
    }

    impl std::fmt::Debug for IslandAllReduce {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("IslandAllReduce")
                .field("rank", &self.rank)
                .field("world", &self.topo.world)
                .field("island", &self.island)
                .field("lane", &self.lane)
                .field("hybrid", &(self.partner_base != 0))
                .field("max_bytes", &self.max_bytes)
                .finish()
        }
    }

    impl IslandAllReduce {
        pub(crate) fn max_bytes(&self) -> usize {
            self.max_bytes
        }

        #[allow(dead_code)]
        pub(crate) fn setup_ipc(
            comm: &cudarc::nccl::Comm,
            device: &Device,
        ) -> Result<Option<Self>> {
            Self::setup_ipc_with_topology(comm, device, None)
        }

        pub(crate) fn setup_ipc_with_topology(
            comm: &cudarc::nccl::Comm,
            device: &Device,
            discovered: Option<&crate::v100::topology::DiscoveredTopology>,
        ) -> Result<Option<Self>> {
            #[cfg(unix)]
            {
                ipc_unix::setup_ipc_with_topology(comm, device, discovered)
            }
            #[cfg(not(unix))]
            {
                let _ = (
                    comm,
                    device,
                    discovered,
                    super::ENABLE_ENV,
                    super::IPC_ENABLE_ENV,
                    island_ipc_env_enabled,
                );
                Ok(None)
            }
        }

        #[allow(dead_code)]
        pub(crate) fn setup_in_process(
            comm: &cudarc::nccl::Comm,
            device: &Device,
        ) -> Result<Option<Self>> {
            Self::setup_in_process_with_topology(comm, device, None)
        }

        pub(crate) fn setup_in_process_with_topology(
            comm: &cudarc::nccl::Comm,
            device: &Device,
            discovered: Option<&crate::v100::topology::DiscoveredTopology>,
        ) -> Result<Option<Self>> {
            let (rank, world) = (comm.rank(), comm.world_size());
            let (
                topo,
                island,
                lane,
                clique_ranks,
                peer_ordinals,
                allow_pcie_p2p,
                partner_rank,
                cross_cum_weights,
                is_quad,
            ) = if let Some(d) = discovered {
                if matches!(
                    d.topology.kind(),
                    crate::v100::topology::V100TopologyKind::FullNvSwitch { .. }
                        | crate::v100::topology::V100TopologyKind::FlatHostBridge { .. }
                ) {
                    return Ok(None);
                }
                let Some(t) = IslandTopology::for_world_and_clique(world, d.topology.clique_size())
                else {
                    return Ok(None);
                };
                let isl = d.topology.island_of(rank);
                let ln = d.topology.lane_of(rank);
                let cr = d.topology.clique_peers_physical(rank);
                let pr = d.topology.partner_of(rank);
                let cw = d.topology.cross_cum_weights();
                let quad = matches!(
                    d.topology.kind(),
                    crate::v100::topology::V100TopologyKind::QuadPciePairs { .. }
                );
                (
                    t,
                    isl,
                    ln,
                    cr,
                    d.rank_ordinals.clone(),
                    d.allow_pcie_p2p,
                    pr,
                    cw,
                    quad,
                )
            } else {
                let Some(t) = IslandTopology::for_world(world) else {
                    return Ok(None);
                };
                let isl = t.island(rank);
                let ln = t.lane(rank);
                let start = t.clique_start(isl);
                let cr: Vec<usize> = (start..start + t.clique_size).collect();
                (
                    t,
                    isl,
                    ln,
                    cr,
                    (0..world).collect(),
                    host_iommu_allows_shm_devicemap(),
                    None,
                    None,
                    false,
                )
            };
            let is_hybrid = partner_rank.is_some();
            let context = device.as_cuda_device()?.cuda_stream().context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let ordinal = context.ordinal();

            let clique_p2p_ok = clique_ranks
                .iter()
                .filter(|&&pr| pr != rank)
                .all(|&pr| can_access_peer(ordinal, peer_ordinals[pr], allow_pcie_p2p));
            let partner_nvlink_ok = partner_rank.is_none_or(|pr| {
                crate::v100::topology::query_peer_link(ordinal as i32, peer_ordinals[pr] as i32)
                    .native_atomic
            });
            let eligible =
                island_env_enabled() && sm70(device) && clique_p2p_ok && partner_nvlink_ok;

            let mut own_buf: Option<Arc<InProcPeerBuffer>> = None;
            let mut rank0_bridge: Option<Arc<InProcHostBridge>> = None;
            let mut offer = [0u8; 32];
            if eligible {
                if let Ok(buf) = InProcPeerBuffer::alloc(&context) {
                    let bridge_ok = if !is_hybrid && rank == 0 {
                        let bridge_bytes = unsafe { ffi::mistralrs_v100_island_ar_bridge_bytes() };
                        match InProcHostBridge::alloc(bridge_bytes, &context) {
                            Ok(b) => {
                                let id = b.id;
                                rank0_bridge = Some(b);
                                Some(id)
                            }
                            Err(_) => None,
                        }
                    } else {
                        Some(0)
                    };
                    if let Some(bridge_id) = bridge_ok {
                        offer[0] = 1;
                        offer[1] = u8::from(buf.large_base != 0);
                        offer[4..8].copy_from_slice(&std::process::id().to_le_bytes());
                        offer[8..16].copy_from_slice(&process_nonce().to_le_bytes());
                        offer[16..24].copy_from_slice(&buf.base.to_le_bytes());
                        offer[24..32].copy_from_slice(&bridge_id.to_le_bytes());
                        own_buf = Some(buf);
                    }
                }
            }

            let offers = gather_bytes(comm, device, &offer)?;
            let pid0 = &offers[0][4..16];
            let all_ready = offers.iter().all(|r| r[0] == 1 && &r[4..16] == pid0);
            if !all_ready {
                return Ok(None);
            }
            let collective_large = offers.iter().all(|r| r[1] == 1);

            let mut peer_arcs = Vec::with_capacity(topo.clique_size + usize::from(is_hybrid));
            let mut island_bases = [0u64; MAX_CLIQUE];
            let mut large_bases = [0u64; MAX_CLIQUE];
            let mut mapped_ok = true;
            for (peer_lane, &peer_rank) in clique_ranks.iter().enumerate() {
                let peer_res = if peer_rank == rank {
                    own_buf.clone().ok_or(-1)
                } else {
                    let base = u64::from_le_bytes(offers[peer_rank][16..24].try_into().unwrap());
                    InProcPeerBuffer::find(base).ok_or(-1).and_then(|b| {
                        enable_peer_access(&context, &b.context)?;
                        Ok(b)
                    })
                };
                match peer_res {
                    Ok(b) => {
                        island_bases[peer_lane] = b.base;
                        if collective_large {
                            large_bases[peer_lane] = b.large_base;
                        }
                        peer_arcs.push(b);
                    }
                    Err(_) => {
                        mapped_ok = false;
                        break;
                    }
                }
            }

            let mut partner_base = 0u64;
            let mut partner_large_base = 0u64;
            if mapped_ok {
                if let Some(pr) = partner_rank {
                    let pbase_raw = u64::from_le_bytes(offers[pr][16..24].try_into().unwrap());
                    match InProcPeerBuffer::find(pbase_raw).ok_or(-1).and_then(|b| {
                        enable_peer_access(&context, &b.context)?;
                        Ok(b)
                    }) {
                        Ok(pb) => {
                            partner_base = pb.base;
                            if collective_large {
                                partner_large_base = pb.large_base;
                            }
                            peer_arcs.push(pb);
                        }
                        Err(_) => {
                            mapped_ok = false;
                        }
                    }
                }
            }

            let small_max = unsafe { ffi::mistralrs_v100_island_ar_max_bytes() } as usize;
            let raw_chunk_cap =
                unsafe { ffi::mistralrs_v100_island_ar_large_chunk_bytes() } as usize;

            if is_hybrid {
                let cross_stream = if mapped_ok && collective_large && partner_large_base != 0 {
                    OwnedCuStream::new(&context).ok().map(Mutex::new)
                } else {
                    None
                };
                let acks = gather_bytes(
                    comm,
                    device,
                    &[u8::from(
                        mapped_ok
                            && partner_base != 0
                            && (!collective_large || cross_stream.is_some()),
                    )],
                )?;
                if acks.iter().any(|r| r[0] != 1) {
                    return Ok(None);
                }
                let max_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    small_max
                };
                let (mut stage_local_ptr, mut stage_remote_ptr) = (0u64, 0u64);
                unsafe {
                    ffi::mistralrs_v100_island_ar_stage_ptrs(
                        island_bases[lane] as *mut c_void,
                        &mut stage_local_ptr,
                        &mut stage_remote_ptr,
                    );
                }
                let (
                    mut large_scatter_ptr,
                    mut large_local_ptr,
                    mut large_remote_ptr,
                    mut large_q_local_ptr,
                ) = (0u64, 0u64, 0u64, 0u64);
                let mut large_band_local = [0u64; 2];
                let mut large_band_remote = [0u64; 2];
                let mut large_band_q_local = [0u64; 2];
                let mut large_4band_local = [0u64; 4];
                let mut large_4band_remote = [0u64; 4];
                let mut large_4band_q_local = [0u64; 4];
                if collective_large {
                    unsafe {
                        ffi::mistralrs_v100_island_ar_large_scatter_ptr(
                            large_bases[lane] as *mut c_void,
                            &mut large_scatter_ptr,
                        );
                        ffi::mistralrs_v100_island_ar_large_ptrs(
                            large_bases[lane] as *mut c_void,
                            &mut large_local_ptr,
                            &mut large_remote_ptr,
                        );
                        ffi::mistralrs_v100_island_ar_large_q_ptrs(
                            large_bases[lane] as *mut c_void,
                            &mut large_q_local_ptr,
                        );
                        for s in 0..2 {
                            ffi::mistralrs_v100_island_ar_large_band_ptrs(
                                large_bases[lane] as *mut c_void,
                                s as i32,
                                &mut large_band_local[s],
                                &mut large_band_remote[s],
                                &mut large_band_q_local[s],
                            );
                        }
                        for s in 0..4 {
                            ffi::mistralrs_v100_island_ar_large_4band_ptrs(
                                large_bases[lane] as *mut c_void,
                                s as i32,
                                &mut large_4band_local[s],
                                &mut large_4band_remote[s],
                                &mut large_4band_q_local[s],
                            );
                        }
                    }
                }
                if rank == 0 {
                    tracing::info!(
                        "[v100] in-process hybrid cube-mesh {}x{} direct NVLink2 cross-island all-reduce enabled (cross_weights={:?}, max_mib={})",
                        topo.num_islands,
                        topo.clique_size,
                        cross_cum_weights,
                        max_bytes >> 20
                    );
                }
                return Ok(Some(Self {
                    island_bases,
                    large_bases,
                    partner_base,
                    partner_large_base,
                    cross_cum_weights,
                    bridge_dev_ptr: 0,
                    stage_local_ptr,
                    stage_remote_ptr,
                    large_scatter_ptr,
                    large_local_ptr,
                    large_remote_ptr,
                    large_q_local_ptr,
                    large_band_local,
                    large_band_remote,
                    large_band_q_local,
                    large_4band_local,
                    large_4band_remote,
                    large_4band_q_local,
                    topo,
                    rank,
                    island,
                    lane,
                    small_max_bytes: small_max,
                    large_chunk_cap: raw_chunk_cap,
                    max_bytes,
                    dma: None,
                    cross_stream,
                    ag_slot: AtomicUsize::new(0),
                    context,
                    #[cfg(unix)]
                    zc_proxy: None,
                    _backing: IslandBacking::InProc {
                        _peers: peer_arcs,
                        _bridge: None,
                    },
                }));
            }

            let bridge_id = u64::from_le_bytes(offers[0][24..32].try_into().unwrap());
            let bridge = if rank == 0 {
                rank0_bridge
            } else {
                InProcHostBridge::find(bridge_id)
            };

            let bridge_dev_ptr = bridge
                .as_ref()
                .filter(|_| mapped_ok)
                .and_then(|b| b.device_ptr_for(&context).ok());
            let dma_rt = bridge.as_ref().filter(|_| mapped_ok).and_then(|b| {
                DmaRuntime::new(
                    b.dma_ptr(),
                    false,
                    island,
                    topo.clique_size,
                    topo.num_islands,
                    lane,
                    &context,
                )
                .ok()
            });

            let acks = gather_bytes(
                comm,
                device,
                &[u8::from(bridge_dev_ptr.is_some() && dma_rt.is_some())],
            )?;
            if acks.iter().any(|r| r[0] != 1) {
                return Ok(None);
            }

            let bridge = bridge.expect("verified in-process bridge");
            let bridge_dev_ptr = bridge_dev_ptr.expect("verified bridge device ptr");
            let dma_rt = dma_rt.expect("verified in-process DMA runtime");
            let (small_max_bytes, large_chunk_cap, max_bytes) = if is_quad {
                let s_max = small_max.min(QUAD_SMALL_MAX_BYTES);
                let l_cap = raw_chunk_cap.min(LARGE_QUARTER_CHUNK_BYTES);
                let m_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    s_max
                };
                (s_max, l_cap, m_bytes)
            } else {
                let m_bytes = if collective_large {
                    LARGE_MAX_BYTES
                } else {
                    small_max
                };
                (small_max, raw_chunk_cap, m_bytes)
            };
            let (mut stage_local_ptr, mut stage_remote_ptr) = (0u64, 0u64);
            unsafe {
                ffi::mistralrs_v100_island_ar_stage_ptrs(
                    island_bases[lane] as *mut c_void,
                    &mut stage_local_ptr,
                    &mut stage_remote_ptr,
                );
            }
            let (
                mut large_scatter_ptr,
                mut large_local_ptr,
                mut large_remote_ptr,
                mut large_q_local_ptr,
            ) = (0u64, 0u64, 0u64, 0u64);
            let mut large_band_local = [0u64; 2];
            let mut large_band_remote = [0u64; 2];
            let mut large_band_q_local = [0u64; 2];
            let mut large_4band_local = [0u64; 4];
            let mut large_4band_remote = [0u64; 4];
            let mut large_4band_q_local = [0u64; 4];
            if collective_large {
                unsafe {
                    ffi::mistralrs_v100_island_ar_large_scatter_ptr(
                        large_bases[lane] as *mut c_void,
                        &mut large_scatter_ptr,
                    );
                    ffi::mistralrs_v100_island_ar_large_ptrs(
                        large_bases[lane] as *mut c_void,
                        &mut large_local_ptr,
                        &mut large_remote_ptr,
                    );
                    ffi::mistralrs_v100_island_ar_large_q_ptrs(
                        large_bases[lane] as *mut c_void,
                        &mut large_q_local_ptr,
                    );
                    for s in 0..2 {
                        ffi::mistralrs_v100_island_ar_large_band_ptrs(
                            large_bases[lane] as *mut c_void,
                            s as i32,
                            &mut large_band_local[s],
                            &mut large_band_remote[s],
                            &mut large_band_q_local[s],
                        );
                    }
                    for s in 0..4 {
                        ffi::mistralrs_v100_island_ar_large_4band_ptrs(
                            large_bases[lane] as *mut c_void,
                            s as i32,
                            &mut large_4band_local[s],
                            &mut large_4band_remote[s],
                            &mut large_4band_q_local[s],
                        );
                    }
                }
            }
            tracing::info!(
                "[v100] in-process multi-island {}x{} hierarchical all-reduce enabled for rank {rank} (island {island}, lane {lane}, compress_int8={}, max_mib={})",
                topo.num_islands,
                topo.clique_size,
                island_compress_enabled() && large_q_local_ptr != 0,
                max_bytes >> 20
            );
            Ok(Some(Self {
                island_bases,
                large_bases,
                partner_base: 0,
                partner_large_base: 0,
                cross_cum_weights: None,
                bridge_dev_ptr,
                stage_local_ptr,
                stage_remote_ptr,
                large_scatter_ptr,
                large_local_ptr,
                large_remote_ptr,
                large_q_local_ptr,
                large_band_local,
                large_band_remote,
                large_band_q_local,
                large_4band_local,
                large_4band_remote,
                large_4band_q_local,
                topo,
                rank,
                island,
                lane,
                small_max_bytes,
                large_chunk_cap,
                max_bytes,
                dma: Some(Mutex::new(dma_rt)),
                cross_stream: None,
                ag_slot: AtomicUsize::new(0),
                context,
                #[cfg(unix)]
                zc_proxy: None,
                _backing: IslandBacking::InProc {
                    _peers: peer_arcs,
                    _bridge: Some(bridge),
                },
            }))
        }

        unsafe fn exchange_nvlink_from_event(
            &self,
            stripe_bytes: usize,
            stripe_off_bytes: usize,
            wait_ev: sys::CUevent,
            done_ev: sys::CUevent,
        ) -> Result<bool> {
            let Some(mtx) = &self.cross_stream else {
                return Ok(false);
            };
            if self.partner_large_base == 0 || self.large_bases[self.lane] == 0 {
                return Ok(false);
            }
            self.context
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let cross_st = mtx
                .lock()
                .expect("island cross_stream mutex poisoned")
                .stream;
            if cross_st.is_null() {
                return Ok(false);
            }
            let st_w = sys::cuStreamWaitEvent(cross_st, wait_ev, 0);
            if st_w != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!(
                    "v100 island nvlink cuStreamWaitEvent failed with CUDA status {:?}",
                    st_w
                );
            }
            let st_k = ffi::mistralrs_v100_island_ar_large_nvlink_exchange_launch(
                stripe_bytes as i64,
                stripe_off_bytes as i64,
                self.large_bases[self.lane],
                self.partner_large_base,
                cross_st,
            );
            if st_k != 0 {
                candle_core::bail!(
                    "v100 island nvlink cross exchange failed with CUDA status {st_k}"
                );
            }
            let st_r = sys::cuEventRecord(done_ev, cross_st);
            if st_r != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!(
                    "v100 island nvlink cuEventRecord failed with CUDA status {:?}",
                    st_r
                );
            }
            Ok(true)
        }

        pub(crate) unsafe fn launch_raw(
            &self,
            in_ptr: *const c_void,
            out_ptr: *mut c_void,
            bytes: usize,
            element: IslandElement,
            out_element: IslandElement,
            stream: sys::CUstream,
        ) -> Result<bool> {
            if bytes == 0 || !bytes.is_multiple_of(PACK_BYTES) || bytes > self.max_bytes {
                return Ok(false);
            }
            let k = self.topo.clique_size;
            let num_islands = self.topo.num_islands;
            if bytes <= self.small_max_bytes {
                if self.partner_base != 0 {
                    let cw_ptr = self
                        .cross_cum_weights
                        .as_ref()
                        .map_or(std::ptr::null(), |w| w.as_ptr());
                    let status = ffi::mistralrs_v100_island_ar_nvlink_cross_launch(
                        in_ptr,
                        out_ptr,
                        bytes as i64,
                        element as i32,
                        out_element as i32,
                        self.island_bases.as_ptr(),
                        self.partner_base,
                        cw_ptr,
                        self.island as i32,
                        self.lane as i32,
                        stream,
                    );
                    if status != 0 {
                        candle_core::bail!(
                            "v100 island nvlink cross all-reduce failed with CUDA status {status}"
                        );
                    }
                    return Ok(true);
                }
                if self.bridge_dev_ptr != 0 {
                    let status = ffi::mistralrs_v100_island_ar_launch(
                        in_ptr,
                        out_ptr,
                        bytes as i64,
                        element as i32,
                        out_element as i32,
                        self.island_bases.as_ptr(),
                        self.bridge_dev_ptr,
                        self.island as i32,
                        self.lane as i32,
                        k as i32,
                        num_islands as i32,
                        stream,
                    );
                    if status != 0 {
                        candle_core::bail!(
                            "v100 island all-reduce failed with CUDA status {status}"
                        );
                    }
                    return Ok(true);
                }
                #[cfg(unix)]
                if let Some(zc) = &self.zc_proxy {
                    let use_int8 = i32::from(
                        super::island_zc_int8_enabled()
                            && element == IslandElement::F16
                            && out_element == IslandElement::F16
                            && bytes >= super::ZC_INT8_MIN_BYTES,
                    );
                    let status = ffi::mistralrs_v100_island_ar_zc_launch(
                        in_ptr,
                        out_ptr,
                        bytes as i64,
                        element as i32,
                        out_element as i32,
                        use_int8,
                        self.island_bases.as_ptr(),
                        zc.dev_ptr,
                        self.island as i32,
                        self.lane as i32,
                        k as i32,
                        stream,
                    );
                    if status != 0 {
                        candle_core::bail!(
                            "v100 island ZC proxy all-reduce failed with CUDA status {status}"
                        );
                    }
                    return Ok(true);
                }
                let s1 = ffi::mistralrs_v100_island_ar_stage1_launch(
                    in_ptr,
                    bytes as i64,
                    element as i32,
                    self.island_bases.as_ptr(),
                    self.lane as i32,
                    k as i32,
                    stream,
                );
                if s1 != 0 {
                    candle_core::bail!("v100 island stage1 RS failed with CUDA status {s1}");
                }
                let total_packs = bytes / PACK_BYTES;
                let ctas = total_packs.div_ceil(CTA_PACKS);
                let stripe_packs = CTA_PACKS / k;
                let stripe_vecs = match element {
                    IslandElement::F16 => stripe_packs * 2,
                    IslandElement::F32 => stripe_packs,
                };
                let dma_bytes = ctas * stripe_vecs * PACK_BYTES;
                let remote_stride_vecs = if num_islands > 2 {
                    ctas * stripe_vecs
                } else {
                    0
                };
                {
                    let dma_mtx = self
                        .dma
                        .as_ref()
                        .expect("non-nvlink island all-reduce requires DMA");
                    let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
                    let res = if num_islands > 2 {
                        dma.exchange_multi_bytes(
                            self.stage_local_ptr,
                            self.stage_remote_ptr,
                            dma_bytes,
                            dma_bytes,
                            stream,
                        )
                    } else {
                        dma.exchange_bytes(
                            self.stage_local_ptr,
                            self.stage_remote_ptr,
                            dma_bytes,
                            stream,
                        )
                    };
                    if let Err(st) = res {
                        candle_core::bail!("v100 island stage2 DMA failed with CUDA status {st}");
                    }
                }
                let s3 = ffi::mistralrs_v100_island_ar_stage3_launch(
                    out_ptr,
                    bytes as i64,
                    element as i32,
                    out_element as i32,
                    self.island_bases.as_ptr(),
                    self.island as i32,
                    self.lane as i32,
                    k as i32,
                    num_islands as i32,
                    remote_stride_vecs as i32,
                    stream,
                );
                if s3 != 0 {
                    candle_core::bail!("v100 island stage3 AG failed with CUDA status {s3}");
                }
                return Ok(true);
            }

            if self.large_bases[0] == 0 {
                return Ok(false);
            }
            let chunk_cap = self.large_chunk_cap;
            let out_scale_num = match (element, out_element) {
                (IslandElement::F32, IslandElement::F16) => 1usize,
                _ => 2usize,
            };
            let mut offset = 0usize;
            while offset < bytes {
                let chunk_bytes = (bytes - offset).min(chunk_cap);
                let in_chunk = (in_ptr as *const u8).add(offset).cast::<c_void>();
                let out_offset = (offset * out_scale_num) / 2;
                let out_chunk = (out_ptr as *mut u8).add(out_offset).cast::<c_void>();
                if self.partner_large_base != 0 {
                    let cw_ptr = self
                        .cross_cum_weights
                        .as_ref()
                        .map_or(std::ptr::null(), |w| w.as_ptr());
                    let status = ffi::mistralrs_v100_island_ar_large_nvlink_launch(
                        in_chunk,
                        out_chunk,
                        chunk_bytes as i64,
                        element as i32,
                        out_element as i32,
                        self.large_bases.as_ptr(),
                        self.partner_large_base,
                        cw_ptr,
                        self.island as i32,
                        self.lane as i32,
                        stream,
                    );
                    if status != 0 {
                        candle_core::bail!(
                            "v100 island large nvlink all-reduce failed with CUDA status {status}"
                        );
                    }
                    offset += chunk_bytes;
                    continue;
                }
                let use_int8 = island_compress_enabled()
                    && element == IslandElement::F16
                    && out_element == IslandElement::F16
                    && chunk_bytes >= COMPRESS_MIN_BYTES
                    && self.large_q_local_ptr != 0;
                if use_int8 {
                    let s1 = ffi::mistralrs_v100_island_ar_large_stage1_int8_launch(
                        in_chunk,
                        chunk_bytes as i64,
                        self.large_bases.as_ptr(),
                        self.lane as i32,
                        k as i32,
                        stream,
                    );
                    if s1 != 0 {
                        candle_core::bail!(
                            "v100 island large stage1 INT8 RS failed with CUDA status {s1}"
                        );
                    }
                    let stripe_packs = (chunk_bytes / PACK_BYTES).div_ceil(k);
                    let q_packs = stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT8_SB_OUT_PACKS;
                    let q_bytes = q_packs * PACK_BYTES;
                    let remote_stride_packs = if num_islands > 2 { q_packs } else { 0 };
                    {
                        let dma_mtx = self
                            .dma
                            .as_ref()
                            .expect("non-nvlink island large INT8 requires DMA");
                        let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
                        let res = if num_islands > 2 {
                            dma.exchange_multi_bytes(
                                self.large_q_local_ptr,
                                self.large_remote_ptr,
                                q_bytes,
                                q_bytes,
                                stream,
                            )
                        } else {
                            dma.exchange_bytes(
                                self.large_q_local_ptr,
                                self.large_remote_ptr,
                                q_bytes,
                                stream,
                            )
                        };
                        if let Err(st) = res {
                            candle_core::bail!(
                                "v100 island large stage2 INT8 DMA failed with CUDA status {st}"
                            );
                        }
                    }
                    let s3 = ffi::mistralrs_v100_island_ar_large_stage3_int8_launch(
                        out_chunk,
                        chunk_bytes as i64,
                        self.large_bases.as_ptr(),
                        self.island as i32,
                        self.lane as i32,
                        k as i32,
                        num_islands as i32,
                        remote_stride_packs as i32,
                        stream,
                    );
                    if s3 != 0 {
                        candle_core::bail!(
                            "v100 island large stage3 INT8 AG failed with CUDA status {s3}"
                        );
                    }
                } else {
                    let s1 = ffi::mistralrs_v100_island_ar_large_stage1_launch(
                        in_chunk,
                        chunk_bytes as i64,
                        element as i32,
                        self.large_bases.as_ptr(),
                        self.lane as i32,
                        k as i32,
                        stream,
                    );
                    if s1 != 0 {
                        candle_core::bail!(
                            "v100 island large stage1 RS failed with CUDA status {s1}"
                        );
                    }
                    let stripe_packs = (chunk_bytes / PACK_BYTES).div_ceil(k);
                    let stripe_bytes = stripe_packs * PACK_BYTES;
                    let remote_stride_packs = if num_islands > 2 { stripe_packs } else { 0 };
                    {
                        let dma_mtx = self
                            .dma
                            .as_ref()
                            .expect("non-nvlink island large requires DMA");
                        let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
                        let res = if num_islands > 2 {
                            dma.exchange_multi_bytes(
                                self.large_local_ptr,
                                self.large_remote_ptr,
                                stripe_bytes,
                                stripe_bytes,
                                stream,
                            )
                        } else {
                            dma.exchange_bytes(
                                self.large_local_ptr,
                                self.large_remote_ptr,
                                stripe_bytes,
                                stream,
                            )
                        };
                        if let Err(st) = res {
                            candle_core::bail!(
                                "v100 island large stage2 DMA failed with CUDA status {st}"
                            );
                        }
                    }
                    let s3 = ffi::mistralrs_v100_island_ar_large_stage3_launch(
                        out_chunk,
                        chunk_bytes as i64,
                        element as i32,
                        out_element as i32,
                        self.large_bases.as_ptr(),
                        self.island as i32,
                        self.lane as i32,
                        k as i32,
                        num_islands as i32,
                        remote_stride_packs as i32,
                        stream,
                    );
                    if s3 != 0 {
                        candle_core::bail!(
                            "v100 island large stage3 AG failed with CUDA status {s3}"
                        );
                    }
                }
                offset += chunk_bytes;
            }
            Ok(true)
        }

        #[allow(dead_code)]
        pub(crate) fn all_reduce(&self, xs: &Tensor) -> Result<Option<Tensor>> {
            self.all_reduce_to(xs, xs.dtype())
        }

        pub(crate) fn all_reduce_to(
            &self,
            xs: &Tensor,
            out_dtype: DType,
        ) -> Result<Option<Tensor>> {
            let bytes = xs.elem_count() * xs.dtype().size_in_bytes();
            let elems = IslandElement::pair(xs.dtype(), out_dtype).filter(|_| {
                bytes > 0 && bytes.is_multiple_of(PACK_BYTES) && bytes <= self.max_bytes
            });
            let Some((element, out_element)) = elems else {
                let rows = xs.dims().iter().rev().skip(1).product::<usize>();
                warn_fallback_once("island all-reduce", rows, || {
                    format!(
                        "NCCL instead (dtype={:?} out={out_dtype:?} bytes={bytes} max={})",
                        xs.dtype(),
                        self.max_bytes
                    )
                });
                return Ok(None);
            };
            let Device::Cuda(dev) = xs.device() else {
                return Ok(None);
            };
            let in_ptr = |t: &Tensor| match element {
                IslandElement::F16 => device_ptr::<f16>(t),
                IslandElement::F32 => device_ptr::<f32>(t),
            };
            let mut xs = xs.contiguous()?;
            if !in_ptr(&xs)?.is_multiple_of(PACK_BYTES as u64) {
                xs = xs.copy()?;
            }
            // Safety: the kernel writes every output element.
            let out = unsafe { Tensor::empty(xs.shape(), out_dtype, xs.device())? };
            let out_ptr = match out_element {
                IslandElement::F16 => device_ptr::<f16>(&out)?,
                IslandElement::F32 => device_ptr::<f32>(&out)?,
            };
            let launched = unsafe {
                self.launch_raw(
                    in_ptr(&xs)? as *const c_void,
                    out_ptr as *mut c_void,
                    bytes,
                    element,
                    out_element,
                    dev.cuda_stream().cu_stream(),
                )?
            };
            if !launched {
                return Ok(None);
            }
            crate::v100::gguf::runtime::retain_graph_tensors([&xs, &out])?;
            Ok(Some(out))
        }
    }

    impl Drop for IslandAllReduce {
        fn drop(&mut self) {
            let _ = self.context.synchronize();
            drop(self.cross_stream.take());
        }
    }

    /// Independent stream-bound dual-island communicator for 2-band comm/compute overlap.
    #[derive(Debug)]
    pub struct DualIslandStreamComm {
        inner: Arc<IslandAllReduce>,
    }

    impl DualIslandStreamComm {
        pub fn for_comm(comm: &crate::Comm, device: &Device) -> Result<Option<Self>> {
            let crate::Comm::Nccl(nccl) = comm else {
                return Ok(None);
            };
            if let Some(topo) = nccl.v100_topology() {
                if topo.num_islands() != 2 || topo.clique_size() != MAX_CLIQUE {
                    return Ok(None);
                }
            }
            if let Some(existing) = nccl.v100_island_ar() {
                return Ok(Some(Self { inner: existing }));
            }
            let inner = if nccl.is_in_process() {
                IslandAllReduce::setup_in_process_with_topology(
                    nccl.inner(),
                    device,
                    nccl.v100_discovered(),
                )?
            } else {
                IslandAllReduce::setup_ipc_with_topology(
                    nccl.inner(),
                    device,
                    nccl.v100_discovered(),
                )?
            };
            Ok(inner.map(|inner| Self {
                inner: Arc::new(inner),
            }))
        }

        pub fn existing_for_comm(comm: &crate::Comm) -> Option<Self> {
            let crate::Comm::Nccl(nccl) = comm else {
                return None;
            };
            nccl.v100_island_ar().map(|inner| Self { inner })
        }

        pub fn max_bytes(&self) -> usize {
            self.inner.max_bytes()
        }

        pub fn rank(&self) -> usize {
            self.inner.rank
        }

        pub fn lane(&self) -> usize {
            self.inner.lane
        }

        pub fn stripe_local_ptr(&self) -> u64 {
            if self.inner.large_local_ptr == 0 {
                return 0;
            }
            let slot = self.inner.ag_slot.load(Ordering::Acquire) & 1;
            self.inner.large_local_ptr + (slot * LARGE_HALF_STRIPE_PACKS * PACK_BYTES) as u64
        }

        pub fn is_local_rs_slice(
            &self,
            total_rows: usize,
            row_start: usize,
            row_len: usize,
        ) -> bool {
            let k = self.inner.topo.clique_size;
            matches!(k, 2 | 4)
                && total_rows > 0
                && total_rows.is_multiple_of(k)
                && row_len == total_rows / k
                && row_start == self.inner.lane * row_len
        }

        pub fn scatter_data_ptr(&self, pack_offset: usize) -> Option<u64> {
            (self.inner.large_scatter_ptr != 0 && pack_offset <= LARGE_SCATTER_PACKS)
                .then(|| self.inner.large_scatter_ptr + (pack_offset * PACK_BYTES) as u64)
        }

        pub fn band_scatter_ptr(&self, band_slot: usize) -> Option<u64> {
            (band_slot < 2 && self.inner.large_bases[0] != 0 && self.inner.large_local_ptr != 0)
                .then(|| self.scatter_data_ptr(band_slot * LARGE_HALF_SCATTER_PACKS))
                .flatten()
        }

        pub fn band4_scatter_ptr(&self, band_slot: usize) -> Option<u64> {
            (band_slot < 4 && self.inner.large_bases[0] != 0 && self.inner.large_local_ptr != 0)
                .then(|| self.scatter_data_ptr(band_slot * LARGE_QUARTER_SCATTER_PACKS))
                .flatten()
        }

        /// Plans non-overlapping `(scatter_offs, stripe_offs, q_offs)` in 16B packs for 4 variable-size bands.
        pub fn plan_flex_4band(
            &self,
            band_bytes: [usize; 4],
        ) -> Option<([usize; 4], [usize; 4], [usize; 4])> {
            if self.inner.large_bases[0] == 0 || self.inner.large_scatter_ptr == 0 {
                return None;
            }
            let k = self.inner.topo.clique_size;
            let mut scatter_offs = [0usize; 4];
            let mut stripe_offs = [0usize; 4];
            let mut q_offs = [0usize; 4];
            let mut sc = 0usize;
            let mut st = 0usize;
            let mut q = 0usize;
            for (b, &bytes) in band_bytes.iter().enumerate() {
                if bytes == 0 || !bytes.is_multiple_of(PACK_BYTES) {
                    return None;
                }
                let packs = bytes / PACK_BYTES;
                let stripe_packs = packs.div_ceil(k);
                let q_packs = stripe_packs.div_ceil(INT8_SB_IN_PACKS) * INT8_SB_OUT_PACKS;
                let stripe_step = stripe_packs.max(q_packs);
                if sc + packs > LARGE_SCATTER_PACKS
                    || st + stripe_step > LARGE_STRIPE_PACKS
                    || q + q_packs > LARGE_STRIPE_Q_PACKS
                {
                    return None;
                }
                scatter_offs[b] = sc;
                stripe_offs[b] = st;
                q_offs[b] = q;
                sc += packs;
                st += stripe_step;
                q += q_packs;
            }
            Some((scatter_offs, stripe_offs, q_offs))
        }

        pub fn supports_p2p_ag_bytes(&self, local_bytes: usize) -> bool {
            let k = self.inner.topo.clique_size;
            let chunk_cap = unsafe { ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize };
            self.inner.large_bases[0] != 0
                && self.inner.large_local_ptr != 0
                && k > 1
                && local_bytes >= P2P_LARGE_AG_MIN_BYTES
                && local_bytes <= LARGE_QUARTER_CHUNK_BYTES
                && local_bytes.saturating_mul(k) <= chunk_cap
                && local_bytes.is_multiple_of(PACK_BYTES)
        }

        pub fn use_int8_for_bytes(&self, bytes: usize) -> bool {
            self.inner.partner_large_base == 0
                && island_prefill_compress_mode() != COMPRESS_NONE
                && bytes >= COMPRESS_MIN_BYTES
                && self.inner.large_q_local_ptr != 0
        }

        fn effective_compress_mode(&self, use_int8: bool) -> i32 {
            if self.inner.partner_large_base == 0 && use_int8 && self.inner.large_q_local_ptr != 0 {
                island_prefill_compress_mode()
            } else {
                COMPRESS_NONE
            }
        }

        pub fn supports_band_bytes(&self, bytes: usize) -> bool {
            self.inner.large_bases[0] != 0
                && bytes > 0
                && bytes.is_multiple_of(PACK_BYTES)
                && bytes <= LARGE_HALF_CHUNK_BYTES
        }

        pub fn supports_4band_bytes(&self, bytes: usize) -> bool {
            self.inner.large_bases[0] != 0
                && bytes > 0
                && bytes.is_multiple_of(PACK_BYTES)
                && bytes <= LARGE_QUARTER_CHUNK_BYTES
        }

        fn band4_comm_ptrs_and_bytes(
            &self,
            bytes: usize,
            slot: usize,
            use_int8: bool,
        ) -> (u64, u64, usize) {
            let k = self.inner.topo.clique_size;
            let stripe_packs = (bytes / PACK_BYTES).div_ceil(k);
            let mode = self.effective_compress_mode(use_int8);
            if mode != COMPRESS_NONE {
                let q_bytes = compress_comm_bytes(stripe_packs, mode);
                (
                    self.inner.large_4band_q_local[slot],
                    self.inner.large_4band_remote[slot],
                    q_bytes,
                )
            } else {
                (
                    self.inner.large_4band_local[slot],
                    self.inner.large_4band_remote[slot],
                    stripe_packs * PACK_BYTES,
                )
            }
        }

        fn band_comm_ptrs_and_bytes(
            &self,
            bytes: usize,
            slot: usize,
            use_int8: bool,
        ) -> (u64, u64, usize) {
            let k = self.inner.topo.clique_size;
            let stripe_packs = (bytes / PACK_BYTES).div_ceil(k);
            let mode = self.effective_compress_mode(use_int8);
            if mode != COMPRESS_NONE {
                let q_bytes = compress_comm_bytes(stripe_packs, mode);
                (
                    self.inner.large_band_q_local[slot],
                    self.inner.large_band_remote[slot],
                    q_bytes,
                )
            } else {
                (
                    self.inner.large_band_local[slot],
                    self.inner.large_band_remote[slot],
                    stripe_packs * PACK_BYTES,
                )
            }
        }

        /// Safety: `in_ptr` must address `bytes` valid aligned `f16` bytes on `compute_stream`'s device.
        pub unsafe fn stage1_band_f16_raw(
            &self,
            in_ptr: u64,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let max_slot = if band_slot == 0 {
                ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize
            } else {
                LARGE_HALF_CHUNK_BYTES
            };
            if self.inner.large_bases[0] == 0
                || !(0..=1).contains(&band_slot)
                || bytes == 0
                || bytes > max_slot
                || !bytes.is_multiple_of(PACK_BYTES)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_stage1_band_launch(
                in_ptr as *const c_void,
                bytes as i64,
                band_slot,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island band stage1 RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `wait_ev` and `done_ev` must belong to this communicator's CUDA context.
        pub unsafe fn exchange_band_dma_raw(
            &self,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            wait_ev: sys::CUevent,
            done_ev: sys::CUevent,
        ) -> Result<bool> {
            let max_slot = if band_slot == 0 {
                ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize
            } else {
                LARGE_HALF_CHUNK_BYTES
            };
            if self.inner.large_bases[0] == 0
                || !(0..=1).contains(&band_slot)
                || bytes == 0
                || bytes > max_slot
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let slot = band_slot as usize;
            let (src_dev, dst_dev, comm_bytes) = self.band_comm_ptrs_and_bytes(
                bytes,
                slot,
                use_int8 && self.inner.large_q_local_ptr != 0,
            );
            if self.inner.partner_large_base != 0 {
                let stripe_off_bytes = src_dev.saturating_sub(self.inner.large_local_ptr) as usize;
                return self.inner.exchange_nvlink_from_event(
                    comm_bytes,
                    stripe_off_bytes,
                    wait_ev,
                    done_ev,
                );
            }
            let dma_mtx = self
                .inner
                .dma
                .as_ref()
                .expect("non-nvlink band DMA requires DMA runtime");
            let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
            if let Err(st) =
                dma.exchange_bytes_from_event(src_dev, dst_dev, comm_bytes, wait_ev, done_ev)
            {
                candle_core::bail!("v100 island band DMA exchange failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `compute_stream` must have already waited for the corresponding DMA completion event.
        pub unsafe fn add_band_f16_raw(
            &self,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let max_slot = if band_slot == 0 {
                ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize
            } else {
                LARGE_HALF_CHUNK_BYTES
            };
            if self.inner.large_bases[0] == 0
                || !(0..=1).contains(&band_slot)
                || bytes == 0
                || bytes > max_slot
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_add_band_launch(
                bytes as i64,
                band_slot,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.island as i32,
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island band add failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `bytes` aligned `f16` bytes on `compute_stream`'s device after `add_band_f16_raw`.
        pub unsafe fn ag_band_f16_raw(
            &self,
            out_ptr: u64,
            bytes: usize,
            band_slot: i32,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let max_slot = if band_slot == 0 {
                ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize
            } else {
                LARGE_HALF_CHUNK_BYTES
            };
            if self.inner.large_bases[0] == 0
                || !(0..=1).contains(&band_slot)
                || bytes == 0
                || bytes > max_slot
                || !bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_ag_band_launch(
                out_ptr as *mut c_void,
                bytes as i64,
                band_slot,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island band AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `out_row_len * hidden` aligned `f16` elements on `compute_stream`'s device.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn repack_2band_rs_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            out_row_start: usize,
            out_row_len: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_2band_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                out_row_start as i32,
                out_row_len as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 2band repack RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `total_rows * hidden` aligned `f16` elements on `compute_stream`'s device.
        pub unsafe fn repack_2band_ag_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_2band_ag_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 2band repack AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `in_ptr` must address `bytes` aligned `f16` bytes on `compute_stream`'s device.
        pub unsafe fn stage1_4band_f16_raw(
            &self,
            in_ptr: u64,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0
                || !(0..=3).contains(&band_slot)
                || bytes == 0
                || bytes > LARGE_QUARTER_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_stage1_4band_launch(
                in_ptr as *const c_void,
                bytes as i64,
                band_slot,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band stage1 RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `wait_ev` and `done_ev` must belong to this communicator's CUDA context.
        pub unsafe fn exchange_4band_dma_raw(
            &self,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            wait_ev: sys::CUevent,
            done_ev: sys::CUevent,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0
                || !(0..=3).contains(&band_slot)
                || bytes == 0
                || bytes > LARGE_QUARTER_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let (src_dev, dst_dev, comm_bytes) = self.band4_comm_ptrs_and_bytes(
                bytes,
                band_slot as usize,
                use_int8 && self.inner.large_q_local_ptr != 0,
            );
            if self.inner.partner_large_base != 0 {
                let stripe_off_bytes = src_dev.saturating_sub(self.inner.large_local_ptr) as usize;
                return self.inner.exchange_nvlink_from_event(
                    comm_bytes,
                    stripe_off_bytes,
                    wait_ev,
                    done_ev,
                );
            }
            let dma_mtx = self
                .inner
                .dma
                .as_ref()
                .expect("non-nvlink 4band DMA requires DMA runtime");
            let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
            if let Err(st) =
                dma.exchange_bytes_from_event(src_dev, dst_dev, comm_bytes, wait_ev, done_ev)
            {
                candle_core::bail!("v100 island 4band DMA exchange failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `compute_stream` must have waited on `done_ev` for `band_slot`.
        pub unsafe fn add_4band_f16_raw(
            &self,
            bytes: usize,
            band_slot: i32,
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0
                || !(0..=3).contains(&band_slot)
                || bytes == 0
                || bytes > LARGE_QUARTER_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_add_4band_launch(
                bytes as i64,
                band_slot,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.island as i32,
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band add failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `out_row_len * (4 * band_cols)` aligned `f16` elements on `compute_stream`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn repack_4band_col_rs_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            band_cols: usize,
            out_row_start: usize,
            out_row_len: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let band_row_bytes = band_cols * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || band_cols == 0
                || !band_row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let band_row_packs = band_row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_4band_col_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                band_row_packs as i32,
                out_row_start as i32,
                out_row_len as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band col repack RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `total_rows * (4 * band_cols)` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_col_ag_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            band_cols: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let band_row_bytes = band_cols * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || band_cols == 0
                || !band_row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let band_row_packs = band_row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_4band_col_ag_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                band_row_packs as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band col repack AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `out_row_len * hidden` aligned `f16` elements on `compute_stream`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn repack_4band_row_rs_f16_raw(
            &self,
            out_ptr: u64,
            band_rows: [usize; 4],
            hidden: usize,
            out_row_start: usize,
            out_row_len: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_4band_row_repack_rs_launch(
                out_ptr as *mut c_void,
                band_rows[0] as i32,
                band_rows[1] as i32,
                band_rows[2] as i32,
                band_rows[3] as i32,
                row_packs as i32,
                out_row_start as i32,
                out_row_len as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band row repack RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `sum(band_rows) * hidden` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_row_ag_f16_raw(
            &self,
            out_ptr: u64,
            band_rows: [usize; 4],
            hidden: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_4band_row_ag_launch(
                out_ptr as *mut c_void,
                band_rows[0] as i32,
                band_rows[1] as i32,
                band_rows[2] as i32,
                band_rows[3] as i32,
                row_packs as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 4band row repack AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `in_ptr` must address `bytes` aligned `f16` bytes on `compute_stream`; may alias `scatter_data + scatter_off`.
        pub unsafe fn stage1_flex_f16_raw(
            &self,
            in_ptr: u64,
            bytes: usize,
            offsets: (usize, usize, usize),
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let (scatter_off, stripe_off, q_off) = offsets;
            if self.inner.large_bases[0] == 0
                || bytes == 0
                || bytes > LARGE_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_stage1_flex_launch(
                in_ptr as *const c_void,
                bytes as i64,
                scatter_off as i32,
                stripe_off as i32,
                q_off as i32,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island flex stage1 RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `wait_ev` and `done_ev` must belong to this communicator's CUDA context.
        pub unsafe fn exchange_flex_dma_raw(
            &self,
            bytes: usize,
            stripe_off: usize,
            q_off: usize,
            use_int8: bool,
            wait_ev: sys::CUevent,
            done_ev: sys::CUevent,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0
                || bytes == 0
                || bytes > LARGE_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let k = self.inner.topo.clique_size;
            let stripe_packs = (bytes / PACK_BYTES).div_ceil(k);
            let mode = self.effective_compress_mode(use_int8);
            if self.inner.partner_large_base != 0 {
                return self.inner.exchange_nvlink_from_event(
                    stripe_packs * PACK_BYTES,
                    stripe_off * PACK_BYTES,
                    wait_ev,
                    done_ev,
                );
            }
            let (src_dev, comm_bytes) = if mode != COMPRESS_NONE {
                let q_bytes = compress_comm_bytes(stripe_packs, mode);
                (
                    self.inner.large_q_local_ptr + (q_off * PACK_BYTES) as u64,
                    q_bytes,
                )
            } else {
                (
                    self.inner.large_local_ptr + (stripe_off * PACK_BYTES) as u64,
                    stripe_packs * PACK_BYTES,
                )
            };
            let dst_dev = self.inner.large_remote_ptr + (stripe_off * PACK_BYTES) as u64;
            let dma_mtx = self
                .inner
                .dma
                .as_ref()
                .expect("non-nvlink flex DMA requires DMA runtime");
            let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
            if let Err(st) =
                dma.exchange_bytes_from_event(src_dev, dst_dev, comm_bytes, wait_ev, done_ev)
            {
                candle_core::bail!("v100 island flex DMA exchange failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `compute_stream` must have waited on `done_ev` for this band.
        pub unsafe fn add_flex_f16_raw(
            &self,
            bytes: usize,
            stripe_off: usize,
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0
                || bytes == 0
                || bytes > LARGE_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_add_flex_launch(
                bytes as i64,
                stripe_off as i32,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.island as i32,
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island flex add failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `compute_stream` must have waited on `done_ev` and `dst_ptr` must hold the local RS slice.
        pub unsafe fn add_flex_scatter_f16_raw(
            &self,
            dst_ptr: u64,
            bytes: usize,
            stripe_off: usize,
            col_layout: (usize, usize, usize),
            use_int8: bool,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let (band_cols, dst_cols, dst_col_off) = col_layout;
            let k = self.inner.topo.clique_size;
            let band_bytes = band_cols * std::mem::size_of::<f16>();
            let dst_row_bytes = dst_cols * std::mem::size_of::<f16>();
            let col_off_bytes = dst_col_off * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || !matches!(k, 2 | 4)
                || bytes == 0
                || bytes > LARGE_CHUNK_BYTES
                || !bytes.is_multiple_of(PACK_BYTES)
                || !dst_ptr.is_multiple_of(PACK_BYTES as u64)
                || band_cols == 0
                || band_cols > dst_cols
                || dst_col_off > dst_cols - band_cols
                || !band_bytes.is_multiple_of(PACK_BYTES)
                || !dst_row_bytes.is_multiple_of(PACK_BYTES)
                || !col_off_bytes.is_multiple_of(PACK_BYTES)
            {
                return Ok(false);
            }
            let band_row_packs = band_bytes / PACK_BYTES;
            if !(bytes / PACK_BYTES).is_multiple_of(k * band_row_packs) {
                return Ok(false);
            }
            let st = ffi::mistralrs_v100_island_ar_large_add_flex_scatter_launch(
                dst_ptr as *mut c_void,
                bytes as i64,
                stripe_off as i32,
                band_row_packs as i32,
                (dst_row_bytes / PACK_BYTES) as i32,
                (col_off_bytes / PACK_BYTES) as i32,
                self.effective_compress_mode(use_int8),
                self.inner.large_bases.as_ptr(),
                self.inner.island as i32,
                self.inner.lane as i32,
                k as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island flex scatter add failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: all bridge and SHM pointers must remain valid until `unregister_aux_zc_proxy` returns.
        #[cfg(unix)]
        #[allow(clippy::type_complexity)]
        pub unsafe fn register_aux_zc_proxy(
            &self,
            bridge_ptrs: (*mut u32, *mut u32, *mut u32, *const u8, *mut u8, usize),
            shm_slots: ([*mut u32; 4], [*const u32; 4], [*mut u8; 4], [*const u8; 4]),
        ) -> bool {
            let Some(zc) = self.inner.zc_proxy.as_ref() else {
                return false;
            };
            let (tx_seq, tx_bytes, rx_seq, tx_data, rx_data, slot_stride) = bridge_ptrs;
            if tx_seq.is_null()
                || tx_bytes.is_null()
                || rx_seq.is_null()
                || tx_data.is_null()
                || rx_data.is_null()
                || slot_stride == 0
            {
                return false;
            }
            let (my_tags, rem_tags, my_payloads, rem_payloads) = shm_slots;
            if my_tags.iter().any(|p| p.is_null())
                || rem_tags.iter().any(|p| p.is_null())
                || my_payloads.iter().any(|p| p.is_null())
                || rem_payloads.iter().any(|p| p.is_null())
            {
                return false;
            }
            zc.register_aux(AuxZcChannel {
                tx_seq: tx_seq as usize,
                tx_bytes: tx_bytes as usize,
                rx_seq: rx_seq as usize,
                tx_data: tx_data as usize,
                rx_data: rx_data as usize,
                slot_stride,
                my_tags: my_tags.map(|p| p as usize),
                rem_tags: rem_tags.map(|p| p as usize),
                my_payloads: my_payloads.map(|p| p as usize),
                rem_payloads: rem_payloads.map(|p| p as usize),
                expected: next_nonzero_seq(0),
            })
        }

        #[cfg(unix)]
        pub fn unregister_aux_zc_proxy(&self) {
            if let Some(zc) = self.inner.zc_proxy.as_ref() {
                zc.unregister_aux();
            }
        }

        /// Safety: `out_ptr` must address `row_slice.1 * sum(band_cols)` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_col_flex_rs_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            band_cols: [usize; 4],
            stripe_offs: [usize; 4],
            row_slice: (usize, usize),
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0 || !out_ptr.is_multiple_of(PACK_BYTES as u64) {
                return Ok(false);
            }
            let mut band_row_packs = [0i32; 4];
            for (b, &cols) in band_cols.iter().enumerate() {
                let bytes = cols * std::mem::size_of::<f16>();
                if cols == 0 || !bytes.is_multiple_of(PACK_BYTES) {
                    return Ok(false);
                }
                band_row_packs[b] = (bytes / PACK_BYTES) as i32;
            }
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let st = ffi::mistralrs_v100_island_ar_large_4band_col_flex_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                band_row_packs.as_ptr(),
                offs_i32.as_ptr(),
                row_slice.0 as i32,
                row_slice.1 as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 4band col flex repack RS failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `total_rows * sum(band_cols)` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_col_flex_ag_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            band_cols: [usize; 4],
            stripe_offs: [usize; 4],
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if self.inner.large_bases[0] == 0 || !out_ptr.is_multiple_of(PACK_BYTES as u64) {
                return Ok(false);
            }
            let mut band_row_packs = [0i32; 4];
            for (b, &cols) in band_cols.iter().enumerate() {
                let bytes = cols * std::mem::size_of::<f16>();
                if cols == 0 || !bytes.is_multiple_of(PACK_BYTES) {
                    return Ok(false);
                }
                band_row_packs[b] = (bytes / PACK_BYTES) as i32;
            }
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let st = ffi::mistralrs_v100_island_ar_large_4band_col_flex_ag_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                band_row_packs.as_ptr(),
                offs_i32.as_ptr(),
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 4band col flex repack AG failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `row_slice.1 * hidden` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_row_flex_rs_f16_raw(
            &self,
            out_ptr: u64,
            band_rows: [usize; 4],
            stripe_offs: [usize; 4],
            hidden: usize,
            row_slice: (usize, usize),
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let rows_i32 = band_rows.map(|r| r as i32);
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let row_packs = (row_bytes / PACK_BYTES) as i32;
            let st = ffi::mistralrs_v100_island_ar_large_4band_row_flex_repack_rs_launch(
                out_ptr as *mut c_void,
                rows_i32.as_ptr(),
                offs_i32.as_ptr(),
                row_packs,
                row_slice.0 as i32,
                row_slice.1 as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 4band row flex repack RS failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `sum(band_rows) * hidden` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_4band_row_flex_ag_f16_raw(
            &self,
            out_ptr: u64,
            band_rows: [usize; 4],
            stripe_offs: [usize; 4],
            hidden: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let rows_i32 = band_rows.map(|r| r as i32);
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let row_packs = (row_bytes / PACK_BYTES) as i32;
            let st = ffi::mistralrs_v100_island_ar_large_4band_row_flex_ag_launch(
                out_ptr as *mut c_void,
                rows_i32.as_ptr(),
                offs_i32.as_ptr(),
                row_packs,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 4band row flex repack AG failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `out_row_len * hidden` aligned `f16` elements on `compute_stream`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn repack_2half_2col_rs_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            out_row_start: usize,
            out_row_len: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES * 2)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_2half_2col_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                out_row_start as i32,
                out_row_len as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 2half 2col repack RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `total_rows * hidden` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_2half_2col_ag_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES * 2)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_2half_2col_ag_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island 2half 2col repack AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `row_slice.1 * hidden` aligned `f16` elements on `compute_stream`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn repack_2half_2col_flex_rs_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            stripe_offs: [usize; 4],
            row_slice: (usize, usize),
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES * 2)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let st = ffi::mistralrs_v100_island_ar_large_2half_2col_flex_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                offs_i32.as_ptr(),
                row_slice.0 as i32,
                row_slice.1 as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 2half 2col flex repack RS failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `out_ptr` must address `total_rows * hidden` aligned `f16` elements on `compute_stream`.
        pub unsafe fn repack_2half_2col_flex_ag_f16_raw(
            &self,
            out_ptr: u64,
            total_rows: usize,
            half_rows: usize,
            hidden: usize,
            stripe_offs: [usize; 4],
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            if self.inner.large_bases[0] == 0
                || hidden == 0
                || !row_bytes.is_multiple_of(PACK_BYTES * 2)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let offs_i32 = stripe_offs.map(|o| o as i32);
            let st = ffi::mistralrs_v100_island_ar_large_2half_2col_flex_ag_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                half_rows as i32,
                row_packs as i32,
                offs_i32.as_ptr(),
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!(
                    "v100 island 2half 2col flex repack AG failed with CUDA status {st}"
                );
            }
            Ok(true)
        }

        /// Safety: `in_ptr` and `out_ptr` must address aligned `f16` buffers of `total_rows * hidden` and `out_row_len * hidden`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn reduce_scatter_single_f16_raw(
            &self,
            in_ptr: u64,
            out_ptr: u64,
            total_rows: usize,
            hidden: usize,
            out_row_start: usize,
            out_row_len: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            let row_bytes = hidden * std::mem::size_of::<f16>();
            let bytes = total_rows * row_bytes;
            let chunk_cap = ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize;
            if self.inner.large_bases[0] == 0
                || bytes == 0
                || bytes > chunk_cap
                || !row_bytes.is_multiple_of(PACK_BYTES)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let use_int8 = self.use_int8_for_bytes(bytes);
            if !self.stage1_band_f16_raw(in_ptr, bytes, 0, use_int8, compute_stream)? {
                return Ok(false);
            }
            let (src_dev, dst_dev, comm_bytes) = self.band_comm_ptrs_and_bytes(bytes, 0, use_int8);
            if self.inner.partner_large_base != 0 {
                let st = ffi::mistralrs_v100_island_ar_large_nvlink_exchange_launch(
                    comm_bytes as i64,
                    0,
                    self.inner.large_bases[self.inner.lane],
                    self.inner.partner_large_base,
                    compute_stream,
                );
                if st != 0 {
                    candle_core::bail!(
                        "v100 island single RS nvlink exchange failed with CUDA status {st}"
                    );
                }
            } else {
                let dma_mtx = self
                    .inner
                    .dma
                    .as_ref()
                    .expect("non-nvlink single RS DMA requires DMA runtime");
                let mut dma = dma_mtx.lock().expect("island DMA mutex poisoned");
                if let Err(st) = dma.exchange_bytes(src_dev, dst_dev, comm_bytes, compute_stream) {
                    candle_core::bail!("v100 island single RS DMA failed with CUDA status {st}");
                }
            }
            if !self.add_band_f16_raw(bytes, 0, use_int8, compute_stream)? {
                return Ok(false);
            }
            let row_packs = row_bytes / PACK_BYTES;
            let st = ffi::mistralrs_v100_island_ar_large_single_repack_rs_launch(
                out_ptr as *mut c_void,
                total_rows as i32,
                row_packs as i32,
                out_row_start as i32,
                out_row_len as i32,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island single repack RS failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `in_ptr` must address `local_bytes` and `out_ptr` must address `local_bytes * clique_size` aligned f16 bytes.
        pub unsafe fn p2p_ag_f16_raw(
            &self,
            in_ptr: u64,
            out_ptr: u64,
            local_bytes: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if !self.supports_p2p_ag_bytes(local_bytes)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let slot = (self.inner.ag_slot.fetch_xor(1, Ordering::AcqRel) & 1) as i32;
            let st = ffi::mistralrs_v100_p2p_ag_f16_slot_launch(
                in_ptr as *const c_void,
                out_ptr as *mut c_void,
                local_bytes as i64,
                slot,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island P2P AG failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: caller must have already populated `stripe_local_ptr()` with `local_bytes` on `compute_stream`.
        pub unsafe fn p2p_ag_from_stripe_local_f16_raw(
            &self,
            out_ptr: u64,
            local_bytes: usize,
            compute_stream: sys::CUstream,
        ) -> Result<bool> {
            if !self.supports_p2p_ag_bytes(local_bytes)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let slot = (self.inner.ag_slot.fetch_xor(1, Ordering::AcqRel) & 1) as i32;
            let st = ffi::mistralrs_v100_p2p_ag_f16_in_place_slot_launch(
                out_ptr as *mut c_void,
                local_bytes as i64,
                slot,
                self.inner.large_bases.as_ptr(),
                self.inner.lane as i32,
                self.inner.topo.clique_size as i32,
                compute_stream,
            );
            if st != 0 {
                candle_core::bail!("v100 island P2P AG in-place failed with CUDA status {st}");
            }
            Ok(true)
        }

        /// Safety: `in_ptr` and `out_ptr` must address `elems` valid aligned `f16` elements on `stream`'s device.
        pub unsafe fn all_reduce_f16_raw(
            &self,
            in_ptr: u64,
            out_ptr: u64,
            elems: usize,
            stream: sys::CUstream,
        ) -> Result<bool> {
            let bytes = elems * std::mem::size_of::<f16>();
            if !in_ptr.is_multiple_of(PACK_BYTES as u64)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            self.inner.launch_raw(
                in_ptr as *const c_void,
                out_ptr as *mut c_void,
                bytes,
                IslandElement::F16,
                IslandElement::F16,
                stream,
            )
        }

        /// Safety: `ptr` must address `elems` valid aligned `f16` elements on `stream`'s device.
        pub unsafe fn all_reduce_f16_inplace_raw(
            &self,
            ptr: u64,
            elems: usize,
            stream: sys::CUstream,
        ) -> Result<bool> {
            self.all_reduce_f16_raw(ptr, ptr, elems, stream)
        }

        /// Safety: `in_ptr` and `out_ptr` must address `bytes` aligned `f16` bytes on `stream`'s device.
        pub unsafe fn p2p_all_reduce_f16_raw(
            &self,
            in_ptr: u64,
            out_ptr: u64,
            bytes: usize,
            stream: sys::CUstream,
        ) -> Result<bool> {
            let k = self.inner.topo.clique_size;
            let align = k.saturating_mul(PACK_BYTES);
            if self.inner.large_bases[0] == 0
                || self.inner.large_local_ptr == 0
                || !matches!(k, 2 | 4 | 8)
                || bytes == 0
                || !bytes.is_multiple_of(align)
                || !in_ptr.is_multiple_of(PACK_BYTES as u64)
                || !out_ptr.is_multiple_of(PACK_BYTES as u64)
            {
                return Ok(false);
            }
            let raw_cap =
                (ffi::mistralrs_v100_island_ar_large_chunk_bytes() as usize).min(LARGE_CHUNK_BYTES);
            let chunk_cap = (raw_cap / align) * align;
            if chunk_cap == 0 {
                return Ok(false);
            }
            let mut off = 0usize;
            while off < bytes {
                let chunk_bytes = (bytes - off).min(chunk_cap);
                let st_rs = ffi::mistralrs_v100_p2p_rs_f16_launch(
                    (in_ptr + off as u64) as *const c_void,
                    self.inner.large_local_ptr as *mut c_void,
                    chunk_bytes as i64,
                    self.inner.large_bases.as_ptr(),
                    self.inner.lane as i32,
                    k as i32,
                    stream,
                );
                if st_rs != 0 {
                    candle_core::bail!("v100 island P2P RS failed with CUDA status {st_rs}");
                }
                let local_bytes = chunk_bytes / k;
                let st_ag = ffi::mistralrs_v100_p2p_ag_f16_in_place_launch(
                    (out_ptr + off as u64) as *mut c_void,
                    local_bytes as i64,
                    self.inner.large_bases.as_ptr(),
                    self.inner.lane as i32,
                    k as i32,
                    stream,
                );
                if st_ag != 0 {
                    candle_core::bail!("v100 island P2P AG failed with CUDA status {st_ag}");
                }
                off += chunk_bytes;
            }
            Ok(true)
        }
    }

    #[cfg(test)]
    pub(super) fn run_int4_scatter_gpu_roundtrip(
        dev: &Device,
        host_in: &[f16],
        rows: usize,
        band_cols: usize,
        dst_cols: usize,
        dst_col_off: usize,
        q_bytes: usize,
    ) -> Result<Vec<f16>> {
        use candle_core::cuda::cudarc::driver::DevicePtr;
        use candle_core::Storage;

        let cuda_dev = dev.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let raw_stream = stream.cu_stream();

        let mut own_buf: *mut c_void = std::ptr::null_mut();
        let alloc_st = unsafe { ffi::mistralrs_v100_island_ar_large_alloc(&mut own_buf) };
        if alloc_st != 0 || own_buf.is_null() {
            candle_core::bail!("large_alloc failed with CUDA status {alloc_st}");
        }
        struct LargeBufGuard(*mut c_void);
        impl Drop for LargeBufGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = ffi::mistralrs_v100_island_ar_free(self.0);
                }
            }
        }
        let _guard = LargeBufGuard(own_buf);

        let mut local_ptr = 0u64;
        let mut remote_ptr = 0u64;
        let mut q_local_ptr = 0u64;
        let mut scatter_ptr = 0u64;
        unsafe {
            ffi::mistralrs_v100_island_ar_large_ptrs(own_buf, &mut local_ptr, &mut remote_ptr);
            ffi::mistralrs_v100_island_ar_large_q_ptrs(own_buf, &mut q_local_ptr);
            ffi::mistralrs_v100_island_ar_large_scatter_ptr(own_buf, &mut scatter_ptr);
        }

        let total_bytes = host_in.len() * std::mem::size_of::<f16>();
        let local_rows = rows / 2;
        let dst = Tensor::zeros((local_rows, dst_cols), DType::F16, dev)?;
        let dst_ptr = {
            let (st, lay) = dst.storage_and_layout();
            let Storage::Cuda(cs) = &*st else {
                candle_core::bail!("expected CUDA storage");
            };
            let slice = cs.as_cuda_slice::<f16>()?;
            let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
            ptr
        };
        let bases = [own_buf as u64, own_buf as u64];
        unsafe {
            let st_in = sys::cuMemcpyHtoDAsync_v2(
                scatter_ptr,
                host_in.as_ptr().cast(),
                total_bytes,
                raw_stream,
            );
            if st_in != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!("cuMemcpyHtoDAsync_v2 failed: {st_in:?}");
            }
            let st1 = ffi::mistralrs_v100_island_ar_large_stage1_flex_launch(
                scatter_ptr as *const c_void,
                total_bytes as i64,
                0,
                0,
                0,
                super::COMPRESS_INT4,
                bases.as_ptr(),
                0,
                2,
                raw_stream,
            );
            if st1 != 0 {
                candle_core::bail!("stage1_flex INT4 failed with CUDA status {st1}");
            }
            let st_cp = sys::cuMemcpyDtoDAsync_v2(remote_ptr, q_local_ptr, q_bytes, raw_stream);
            if st_cp != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!("cuMemcpyDtoDAsync_v2 failed: {st_cp:?}");
            }
            let st2 = ffi::mistralrs_v100_island_ar_large_add_flex_scatter_launch(
                dst_ptr as *mut c_void,
                total_bytes as i64,
                0,
                (band_cols / 8) as i32,
                (dst_cols / 8) as i32,
                (dst_col_off / 8) as i32,
                super::COMPRESS_INT4,
                bases.as_ptr(),
                0,
                0,
                2,
                raw_stream,
            );
            if st2 != 0 {
                candle_core::bail!("add_flex_scatter INT4 failed with CUDA status {st2}");
            }
            let st_sync = sys::cuStreamSynchronize(raw_stream);
            if st_sync != sys::CUresult::CUDA_SUCCESS {
                candle_core::bail!("cuStreamSynchronize failed: {st_sync:?}");
            }
        }
        dst.flatten_all()?.to_vec1::<f16>()
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
pub(crate) use gpu::IslandAllReduce;
#[cfg(all(feature = "v100", feature = "nccl"))]
pub use gpu::{pin_thread_for_rank, DualIslandStreamComm};

/// Host-side bit-exact simulator of the 3-phase 4-slot sequence-ring dual-island kernel.
#[cfg(test)]
struct IslandRingSimulator {
    topo: IslandTopology,
    local_cta_seq: Vec<Vec<u32>>,
    scatter_tag: Vec<[[u32; MAX_SIM_CTAS]; RING_SLOTS]>,
    gather_tag: Vec<[[u32; MAX_SIM_CTAS]; RING_SLOTS]>,
    bridge_tag: [[[Vec<u32>; MAX_CLIQUE]; MAX_ISLANDS]; RING_SLOTS],
    scatter_bytes: Vec<Vec<[u8; CTA_PACKS * PACK_BYTES]>>,
    gather_bytes: Vec<Vec<[u8; (CTA_PACKS / 2) * PACK_BYTES]>>,
    bridge_f32: Vec<[f32; CTA_PACKS * 8]>,
}

#[cfg(test)]
const MAX_SIM_CTAS: usize = 64;

#[cfg(test)]
impl IslandRingSimulator {
    fn new(topo: IslandTopology) -> Self {
        let world = topo.world;
        let bridge_tag = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| vec![0u32; MAX_SIM_CTAS]))
        });
        Self {
            topo,
            local_cta_seq: vec![vec![0u32; MAX_SIM_CTAS]; world],
            scatter_tag: vec![[[0u32; MAX_SIM_CTAS]; RING_SLOTS]; world],
            gather_tag: vec![[[0u32; MAX_SIM_CTAS]; RING_SLOTS]; world],
            bridge_tag,
            scatter_bytes: vec![
                vec![[0u8; CTA_PACKS * PACK_BYTES]; MAX_SIM_CTAS];
                RING_SLOTS * world
            ],
            gather_bytes: vec![
                vec![[0u8; (CTA_PACKS / 2) * PACK_BYTES]; MAX_SIM_CTAS];
                RING_SLOTS * world
            ],
            bridge_f32: vec![[0.0f32; CTA_PACKS * 8]; RING_SLOTS * MAX_ISLANDS * MAX_SIM_CTAS],
        }
    }

    fn step_raw(
        &mut self,
        rank_inputs: &[Vec<u8>],
        in_elem: IslandElement,
        out_elem: IslandElement,
    ) -> Vec<Vec<u8>> {
        let world = self.topo.world;
        let k = self.topo.clique_size;
        let num_islands = self.topo.num_islands;
        assert_eq!(rank_inputs.len(), world);
        let bytes = rank_inputs[0].len();
        assert!(bytes > 0 && bytes.is_multiple_of(PACK_BYTES));
        let total_packs = bytes / PACK_BYTES;
        let ctas = total_packs.div_ceil(CTA_PACKS);
        assert!(ctas <= MAX_SIM_CTAS);
        let stripe_packs = CTA_PACKS / k;
        let out_pack_bytes = match (in_elem, out_elem) {
            (IslandElement::F32, IslandElement::F16) => 8,
            _ => PACK_BYTES,
        };
        let mut rank_outputs = vec![vec![0u8; total_packs * out_pack_bytes]; world];

        for cta in 0..ctas {
            let mut seqs = vec![0u32; world];
            for r in 0..world {
                let next = next_nonzero_seq(self.local_cta_seq[r][cta]);
                self.local_cta_seq[r][cta] = next;
                seqs[r] = next;
            }
            let seq = seqs[0];
            assert!(seqs.iter().all(|&s| s == seq));
            let slot = (seq & RING_MASK) as usize;

            // Phase 1a: each rank writes its CTA packs into its own scatter slot and publishes seq.
            for (r, input) in rank_inputs.iter().enumerate() {
                assert_ne!(self.scatter_tag[r][slot][cta], seq);
                let dst = &mut self.scatter_bytes[slot * world + r][cta];
                dst.fill(0);
                let byte_start = cta * CTA_PACKS * PACK_BYTES;
                let copy_len = (bytes - byte_start).min(CTA_PACKS * PACK_BYTES);
                dst[..copy_len].copy_from_slice(&input[byte_start..byte_start + copy_len]);
                self.scatter_tag[r][slot][cta] = seq;
            }

            // Phase 1b + 2a: each rank reduces only its 1/K stripe across its own island in FP32 and writes bridge.
            for r in 0..world {
                let island = self.topo.island(r);
                let lane = self.topo.lane(r);
                let clique_start = self.topo.clique_start(island);
                for peer in clique_start..clique_start + k {
                    assert_eq!(self.scatter_tag[peer][slot][cta], seq);
                }
                let bridge_idx = (slot * MAX_ISLANDS + island) * MAX_SIM_CTAS + cta;
                match in_elem {
                    IslandElement::F16 => {
                        let stripe_scalars = stripe_packs * 8;
                        let base_scalar = lane * stripe_scalars;
                        for i in 0..stripe_scalars {
                            let byte_off = (base_scalar + i) * 2;
                            let mut sum = 0.0f32;
                            for p in 0..k {
                                let peer = clique_start + p;
                                let src = &self.scatter_bytes[slot * world + peer][cta];
                                let bits = u16::from_le_bytes([src[byte_off], src[byte_off + 1]]);
                                sum += f16::from_bits(bits).to_f32();
                            }
                            self.bridge_f32[bridge_idx][base_scalar + i] = sum;
                        }
                    }
                    IslandElement::F32 => {
                        let stripe_scalars = stripe_packs * 4;
                        let base_scalar = lane * stripe_scalars;
                        for i in 0..stripe_scalars {
                            let byte_off = (base_scalar + i) * 4;
                            let mut sum = 0.0f32;
                            for p in 0..k {
                                let peer = clique_start + p;
                                let src = &self.scatter_bytes[slot * world + peer][cta];
                                let val = f32::from_le_bytes(
                                    src[byte_off..byte_off + 4].try_into().unwrap(),
                                );
                                sum += val;
                            }
                            self.bridge_f32[bridge_idx][base_scalar + i] = sum;
                        }
                    }
                }
                assert_ne!(self.bridge_tag[slot][island][lane][cta], seq);
                self.bridge_tag[slot][island][lane][cta] = seq;
            }

            // Phase 2b + 3a: cross-island lane exchange + single cast into intra-island gather slot.
            for r in 0..world {
                let lane = self.topo.lane(r);
                for isl in 0..num_islands {
                    assert_eq!(self.bridge_tag[slot][isl][lane][cta], seq);
                }
                let gather_dst = &mut self.gather_bytes[slot * world + r][cta];
                let scalars_per_pack = match in_elem {
                    IslandElement::F16 => 8,
                    IslandElement::F32 => 4,
                };
                let stripe_scalars = stripe_packs * scalars_per_pack;
                let base_scalar = lane * stripe_scalars;
                for i in 0..stripe_scalars {
                    let first_idx = (slot * MAX_ISLANDS) * MAX_SIM_CTAS + cta;
                    let mut total = self.bridge_f32[first_idx][base_scalar + i];
                    for isl in 1..num_islands {
                        let isl_idx = (slot * MAX_ISLANDS + isl) * MAX_SIM_CTAS + cta;
                        total += self.bridge_f32[isl_idx][base_scalar + i];
                    }
                    match out_elem {
                        IslandElement::F16 => {
                            let h = f16::from_f32(total).to_bits().to_le_bytes();
                            gather_dst[i * 2..i * 2 + 2].copy_from_slice(&h);
                        }
                        IslandElement::F32 => {
                            gather_dst[i * 4..i * 4 + 4].copy_from_slice(&total.to_le_bytes());
                        }
                    }
                }
                assert_ne!(self.gather_tag[r][slot][cta], seq);
                self.gather_tag[r][slot][cta] = seq;
            }

            // Phase 3b: intra-island NVLink gather across all K lanes into output tensor.
            for (r, out_buf) in rank_outputs.iter_mut().enumerate() {
                let island = self.topo.island(r);
                let clique_start = self.topo.clique_start(island);
                for p in 0..k {
                    assert_eq!(self.gather_tag[clique_start + p][slot][cta], seq);
                }
                for t in 0..CTA_PACKS {
                    let global_pack = cta * CTA_PACKS + t;
                    if global_pack >= total_packs {
                        continue;
                    }
                    let src_lane = t / stripe_packs;
                    let src_idx = t % stripe_packs;
                    let src_peer = clique_start + src_lane;
                    let src = &self.gather_bytes[slot * world + src_peer][cta];
                    let src_off = src_idx * out_pack_bytes;
                    let dst_off = global_pack * out_pack_bytes;
                    out_buf[dst_off..dst_off + out_pack_bytes]
                        .copy_from_slice(&src[src_off..src_off + out_pack_bytes]);
                }
            }
        }
        rank_outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn dual_island_matrix(world: usize, clique: usize) -> Vec<Vec<bool>> {
        (0..world)
            .map(|r| {
                (0..world)
                    .map(|p| r == p || (r / clique == p / clique))
                    .collect()
            })
            .collect()
    }

    fn reference_island_sum_f32(rank_vals: &[Vec<f32>], clique: usize) -> Vec<f32> {
        let elems = rank_vals[0].len();
        let num_islands = rank_vals.len() / clique;
        (0..elems)
            .map(|i| {
                let mut total = 0.0f32;
                for isl in 0..num_islands {
                    let mut island_sum = 0.0f32;
                    for r in isl * clique..(isl + 1) * clique {
                        island_sum += rank_vals[r][i];
                    }
                    total += island_sum;
                }
                total
            })
            .collect()
    }

    #[test]
    fn topology_accepts_2x4_and_2x2_cliques_and_rejects_broken_links() {
        let m8 = dual_island_matrix(8, 4);
        let topo8 = IslandTopology::validate_peer_matrix(8, &m8).expect("valid 2x4 topology");
        assert_eq!((topo8.world, topo8.clique_size), (8, 4));
        assert_eq!((topo8.island(3), topo8.lane(3)), (0, 3));
        assert_eq!((topo8.island(4), topo8.lane(4)), (1, 0));
        assert_eq!((topo8.island(7), topo8.lane(7)), (1, 3));

        let m4 = dual_island_matrix(4, 2);
        let topo4 = IslandTopology::validate_peer_matrix(4, &m4).expect("valid 2x2 topology");
        assert_eq!((topo4.world, topo4.clique_size), (4, 2));

        assert!(IslandTopology::for_world(2).is_none());
        assert!(IslandTopology::for_world(6).is_none());

        let mut broken = m8;
        broken[5][7] = false;
        assert!(IslandTopology::validate_peer_matrix(8, &broken).is_none());

        assert!(env_flag_enabled(None));
        assert!(env_flag_enabled(Some("auto")));
        assert!(env_flag_enabled(Some("1")));
        assert!(!env_flag_enabled(Some("0")));
        assert!(!env_flag_enabled(Some("false")));
        assert!(!env_flag_enabled(Some("OFF")));
        assert!(!env_opt_in_enabled(None));
        assert!(!env_opt_in_enabled(Some("0")));
        assert!(!env_opt_in_enabled(Some("auto")));
        assert!(env_opt_in_enabled(Some("1")));
        assert!(env_opt_in_enabled(Some("true")));
        assert!(env_opt_in_enabled(Some("ON")));
        assert!(env_opt_in_enabled(Some("force")));
        assert!(!env_force_enabled(Some("1")));
        assert!(env_force_enabled(Some("FORCE")));
        assert!(!resolve_island_ipc_enabled(None, None, None));
        assert!(resolve_island_ipc_enabled(Some("1"), None, None));
        assert!(!resolve_island_ipc_enabled(Some("1"), None, Some("0")));
        assert!(resolve_island_ipc_enabled(None, None, Some("1")));
        assert!(resolve_island_ipc_enabled(None, Some("1"), Some("0")));
        assert!(!resolve_island_ipc_enabled(Some("0"), Some("1"), Some("1")));
        assert!(resolve_island_ipc_with_htp8(None, None, None, Some("1")));
        assert!(!resolve_island_ipc_with_htp8(
            Some("0"),
            None,
            None,
            Some("1")
        ));
        assert!(!resolve_island_ipc_with_htp8(
            None,
            Some("0"),
            None,
            Some("1")
        ));
        assert!(!resolve_island_ipc_forced(Some("1"), Some("1"), None));
        assert!(resolve_island_ipc_forced(Some("1"), Some("force"), None));
        assert!(resolve_island_ipc_forced(None, None, Some("force")));
        assert!(!resolve_island_ipc_forced(Some("0"), Some("force"), None));
        assert!(!iommu_allows_shm_devicemap_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz-7.0.0-43-generic ro quiet splash vt.handoff=7",
            false
        ));
        assert!(iommu_allows_shm_devicemap_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz ro intel_iommu=on iommu=pt quiet",
            false
        ));
        assert!(iommu_allows_shm_devicemap_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz ro intel_iommu=off quiet",
            false
        ));
        assert!(iommu_allows_shm_devicemap_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz ro quiet",
            true
        ));
        assert!(iommu_allows_shm_devicemap_parts(
            false,
            "BOOT_IMAGE=/boot/vmlinuz ro quiet",
            false
        ));
        assert_eq!(MAX_BYTES, 512 * 1024);
        assert_eq!(
            IslandElement::pair(DType::F16, DType::F16),
            Some((IslandElement::F16, IslandElement::F16))
        );
        assert_eq!(
            IslandElement::pair(DType::F32, DType::F32),
            Some((IslandElement::F32, IslandElement::F32))
        );
        assert_eq!(
            IslandElement::pair(DType::F32, DType::F16),
            Some((IslandElement::F32, IslandElement::F16))
        );
        assert_eq!(IslandElement::pair(DType::F16, DType::F32), None);
        assert_eq!(IslandElement::pair(DType::BF16, DType::BF16), None);
    }

    #[test]
    fn f16_f32_and_fused_f32_to_f16_match_single_process_reference_for_2x4_and_2x2() {
        for (world, clique) in [(8usize, 4usize), (4usize, 2usize)] {
            let topo = IslandTopology::for_world(world).unwrap();
            let mut sim = IslandRingSimulator::new(topo);

            // Test non-power-of-two pack counts including partial tail CTAs (1, 17, and 259 packs).
            for packs in [1usize, 17, 64, 259] {
                let f16_elems = packs * 8;
                let mut f16_inputs_raw = Vec::with_capacity(world);
                let mut f16_as_f32 = Vec::with_capacity(world);
                for r in 0..world {
                    let mut raw = Vec::with_capacity(f16_elems * 2);
                    let mut vals = Vec::with_capacity(f16_elems);
                    for i in 0..f16_elems {
                        let bits = mix64(((r * 997 + i) as u64) ^ (packs as u64 * 31));
                        let v = ((bits & 0xfff) as f32 - 2048.0) * (1.0 / 512.0);
                        let h = f16::from_f32(v);
                        raw.extend_from_slice(&h.to_bits().to_le_bytes());
                        vals.push(h.to_f32());
                    }
                    f16_inputs_raw.push(raw);
                    f16_as_f32.push(vals);
                }

                let want_f16: Vec<u16> = reference_island_sum_f32(&f16_as_f32, clique)
                    .into_iter()
                    .map(|v| f16::from_f32(v).to_bits())
                    .collect();
                let got_f16 = sim.step_raw(&f16_inputs_raw, IslandElement::F16, IslandElement::F16);
                for (r, out) in got_f16.iter().enumerate() {
                    let got_bits: Vec<u16> = out
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    assert_eq!(got_bits, want_f16, "F16 mismatch world={world} rank={r}");
                }

                let f32_elems = packs * 4;
                let mut f32_inputs_raw = Vec::with_capacity(world);
                let mut f32_vals = Vec::with_capacity(world);
                for r in 0..world {
                    let mut raw = Vec::with_capacity(f32_elems * 4);
                    let mut vals = Vec::with_capacity(f32_elems);
                    for i in 0..f32_elems {
                        // Exercise exact 16-bit/17-bit integer limbs (used by MLA indexer & drafter top-k)
                        // on half the lanes and fractional activations on the rest.
                        let v = if i % 2 == 0 {
                            if i % world == r {
                                (65_535u32 + (i as u32 % 65_537)) as f32
                            } else {
                                0.0f32
                            }
                        } else {
                            let bits = mix64(((r * 1337 + i) as u64) ^ 0x55aa);
                            ((bits & 0x3fff) as f32 - 8192.0) * (1.0 / 1024.0)
                        };
                        raw.extend_from_slice(&v.to_le_bytes());
                        vals.push(v);
                    }
                    f32_inputs_raw.push(raw);
                    f32_vals.push(vals);
                }

                let want_f32 = reference_island_sum_f32(&f32_vals, clique);
                let got_f32 = sim.step_raw(&f32_inputs_raw, IslandElement::F32, IslandElement::F32);
                let want_f32_bits: Vec<u32> = want_f32.iter().map(|v| v.to_bits()).collect();
                for (r, out) in got_f32.iter().enumerate() {
                    let got_bits: Vec<u32> = out
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    assert_eq!(
                        got_bits, want_f32_bits,
                        "F32 mismatch world={world} rank={r}"
                    );
                }

                let want_narrowed: Vec<u16> = want_f32
                    .iter()
                    .map(|&v| f16::from_f32(v).to_bits())
                    .collect();
                let got_narrowed =
                    sim.step_raw(&f32_inputs_raw, IslandElement::F32, IslandElement::F16);
                for (r, out) in got_narrowed.iter().enumerate() {
                    let got_bits: Vec<u16> = out
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    assert_eq!(
                        got_bits, want_narrowed,
                        "F32->F16 mismatch world={world} rank={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn four_slot_monotonic_sequence_ring_wraps_cleanly_across_64_consecutive_replays() {
        let topo = IslandTopology::for_world(8).unwrap();
        let mut sim = IslandRingSimulator::new(topo);
        let packs = 128; // 2 CTAs (2 KiB F16 / 4 KiB F32)
        let elems = packs * 4;

        // Run 64 consecutive steps (16 full wraps of the 4-slot ring) and verify monotonic seq tags
        // and bit-exact outputs across all 8 ranks on every replay.
        for step in 0..64u64 {
            let mut rank_raw = Vec::with_capacity(8);
            let mut rank_f32 = Vec::with_capacity(8);
            for r in 0..8usize {
                let mut raw = Vec::with_capacity(elems * 4);
                let mut vals = Vec::with_capacity(elems);
                for i in 0..elems {
                    let h = mix64((step << 20) ^ ((r as u64) << 12) ^ (i as u64));
                    let v = ((h & 0x7fff) as f32 - 16384.0) * (1.0 / 256.0);
                    raw.extend_from_slice(&v.to_le_bytes());
                    vals.push(v);
                }
                rank_raw.push(raw);
                rank_f32.push(vals);
            }

            let want = reference_island_sum_f32(&rank_f32, 4);
            let outs = sim.step_raw(&rank_raw, IslandElement::F32, IslandElement::F32);
            let expected_seq = (step + 1) as u32;
            let slot = (expected_seq & RING_MASK) as usize;
            for r in 0..8 {
                assert_eq!(sim.local_cta_seq[r][0], expected_seq);
                assert_eq!(sim.local_cta_seq[r][1], expected_seq);
                assert_eq!(sim.scatter_tag[r][slot][0], expected_seq);
                assert_eq!(sim.gather_tag[r][slot][0], expected_seq);
                let got: Vec<u32> = outs[r]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want_bits, "replay step {step} rank {r}");
            }
        }
    }

    #[test]
    fn u32_max_sequence_wrap_with_mixed_cta_counts_never_collides() {
        let topo = IslandTopology::for_world(8).unwrap();
        let mut sim = IslandRingSimulator::new(topo);
        for r in 0..8 {
            sim.local_cta_seq[r][0] = u32::MAX - 5;
        }
        for step in 0..12u64 {
            let packs = if step == 6 { 128 } else { 64 };
            let elems = packs * 8;
            let mut rank_raw = Vec::with_capacity(8);
            let mut rank_f32 = Vec::with_capacity(8);
            for r in 0..8usize {
                let mut raw = Vec::with_capacity(elems * 2);
                let mut vals = Vec::with_capacity(elems);
                for i in 0..elems {
                    let h = f16::from_f32(((r + i + step as usize) % 13) as f32 * 0.25);
                    raw.extend_from_slice(&h.to_bits().to_le_bytes());
                    vals.push(h.to_f32());
                }
                rank_raw.push(raw);
                rank_f32.push(vals);
            }
            let want: Vec<u16> = reference_island_sum_f32(&rank_f32, 4)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let outs = sim.step_raw(&rank_raw, IslandElement::F16, IslandElement::F16);
            assert_ne!(sim.local_cta_seq[0][0], 0);
            for (r, out) in outs.iter().enumerate() {
                let got: Vec<u16> = out
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                assert_eq!(got, want, "wrap step {step} rank {r}");
            }
        }
        assert_eq!(sim.local_cta_seq[0][0], 10);
        assert_eq!(sim.local_cta_seq[0][1], 1);
    }

    #[test]
    fn bridge_half_ranges_covers_entire_buffer_without_overlap() {
        for (total, split) in [
            (0usize, 0usize),
            (4096, 2048),
            (65536, 20480),
            (1000, 333),
            (100, 500),
        ] {
            let (h0, h1) = bridge_half_ranges(total, split);
            assert_eq!(h0.0, 0);
            assert_eq!(h0.1, h1.0);
            assert_eq!(h1.1, total);
            assert!(h0.0 <= h0.1 && h1.0 <= h1.1);
            assert_eq!((h0.1 - h0.0) + (h1.1 - h1.0), total);
        }
    }

    #[test]
    fn linux_cpulist_parser_and_numa_core_assignment() {
        let node0 = parse_linux_cpulist("0-25,52-77\n").expect("valid node0 cpulist");
        assert_eq!(node0.len(), 52);
        assert_eq!(node0[0], 0);
        assert_eq!(node0[25], 25);
        assert_eq!(node0[26], 52);
        assert_eq!(node0[51], 77);

        let irregular = parse_linux_cpulist(" 10-10, 3 , 1-2 ").expect("unsorted cpulist");
        assert_eq!(irregular, vec![1, 2, 3, 10]);
        assert!(parse_linux_cpulist("").is_none());
        assert!(parse_linux_cpulist("10-5").is_none());

        let allowed_all: Vec<usize> = (0..104).collect();
        let node1 = parse_linux_cpulist("26-51,78-103").unwrap();
        let mut picked_n0 = Vec::new();
        let mut picked_n1 = Vec::new();
        for lidx in 0..4 {
            picked_n0
                .push(select_numa_core_for_rank(&allowed_all, Some(&node0), lidx, 4, 0).unwrap());
            picked_n1
                .push(select_numa_core_for_rank(&allowed_all, Some(&node1), lidx, 4, 0).unwrap());
        }
        assert!(picked_n0.iter().all(|c| node0.contains(c)));
        assert!(picked_n1.iter().all(|c| node1.contains(c)));
        picked_n0.sort_unstable();
        picked_n0.dedup();
        assert_eq!(picked_n0.len(), 4);

        // Smaller host core counts (< 48) still distribute across distinct cores on each node.
        let small_n0 = parse_linux_cpulist("0-7").unwrap();
        let small_allowed: Vec<usize> = (0..16).collect();
        let small_picks: Vec<usize> = (0..4)
            .map(|lidx| {
                select_numa_core_for_rank(&small_allowed, Some(&small_n0), lidx, 4, 0).unwrap()
            })
            .collect();
        assert_eq!(small_picks, vec![0, 2, 4, 6]);
    }

    #[test]
    fn island_topology_for_world_and_clique_covers_2x4_2x2_4x2() {
        let t2x4 = IslandTopology::for_world_and_clique(8, 4).unwrap();
        assert_eq!((t2x4.world, t2x4.clique_size, t2x4.num_islands), (8, 4, 2));

        let t4x2 = IslandTopology::for_world_and_clique(8, 2).unwrap();
        assert_eq!((t4x2.world, t4x2.clique_size, t4x2.num_islands), (8, 2, 4));
        assert_eq!(
            (t4x2.island(5), t4x2.lane(5), t4x2.clique_start(2)),
            (2, 1, 4)
        );
        assert!(t4x2.rank_locally_eligible(5, |peer| peer == 4));
        assert!(!t4x2.rank_locally_eligible(5, |_| false));

        let t2x2 = IslandTopology::for_world_and_clique(4, 2).unwrap();
        assert_eq!((t2x2.world, t2x2.clique_size, t2x2.num_islands), (4, 2, 2));

        assert!(IslandTopology::for_world_and_clique(8, 8).is_none());
        assert!(IslandTopology::for_world_and_clique(8, 1).is_none());
        assert!(IslandTopology::for_world_and_clique(6, 2).is_none());
    }

    #[test]
    fn quad_pcie_pairs_4x2_ring_simulator_matches_reference() {
        let topo = IslandTopology::for_world_and_clique(8, 2).unwrap();
        let mut sim = IslandRingSimulator::new(topo);
        for packs in [1usize, 17, 64, 128] {
            let f16_elems = packs * 8;
            let mut f16_inputs_raw = Vec::with_capacity(8);
            let mut f16_vals = Vec::with_capacity(8);
            for r in 0..8usize {
                let mut raw = Vec::with_capacity(f16_elems * 2);
                let mut vals = Vec::with_capacity(f16_elems);
                for i in 0..f16_elems {
                    let bits = mix64(((r * 613 + i) as u64) ^ (packs as u64 * 17));
                    let v = ((bits & 0x7ff) as f32 - 1024.0) * (1.0 / 512.0);
                    let h = f16::from_f32(v);
                    raw.extend_from_slice(&h.to_bits().to_le_bytes());
                    vals.push(h.to_f32());
                }
                f16_inputs_raw.push(raw);
                f16_vals.push(vals);
            }
            let want_f16: Vec<u16> = reference_island_sum_f32(&f16_vals, 2)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let got_f16 = sim.step_raw(&f16_inputs_raw, IslandElement::F16, IslandElement::F16);
            for (r, out) in got_f16.iter().enumerate() {
                let got_bits: Vec<u16> = out
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                assert_eq!(got_bits, want_f16, "4x2 F16 mismatch rank={r}");
            }

            let f32_elems = packs * 4;
            let mut f32_inputs_raw = Vec::with_capacity(8);
            let mut f32_vals = Vec::with_capacity(8);
            for r in 0..8usize {
                let mut raw = Vec::with_capacity(f32_elems * 4);
                let mut vals = Vec::with_capacity(f32_elems);
                for i in 0..f32_elems {
                    let bits = mix64(((r * 991 + i) as u64) ^ 0xaa55);
                    let v = ((bits & 0x1fff) as f32 - 4096.0) * (1.0 / 256.0);
                    raw.extend_from_slice(&v.to_le_bytes());
                    vals.push(v);
                }
                f32_inputs_raw.push(raw);
                f32_vals.push(vals);
            }
            let want_f32 = reference_island_sum_f32(&f32_vals, 2);
            let got_f32 = sim.step_raw(&f32_inputs_raw, IslandElement::F32, IslandElement::F32);
            let want_f32_bits: Vec<u32> = want_f32.iter().map(|v| v.to_bits()).collect();
            for (r, out) in got_f32.iter().enumerate() {
                let got_bits: Vec<u32> = out
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(got_bits, want_f32_bits, "4x2 F32 mismatch rank={r}");
            }

            let want_narrowed: Vec<u16> = want_f32
                .iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect();
            let got_narrowed =
                sim.step_raw(&f32_inputs_raw, IslandElement::F32, IslandElement::F16);
            for (r, out) in got_narrowed.iter().enumerate() {
                let got_bits: Vec<u16> = out
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                assert_eq!(got_bits, want_narrowed, "4x2 F32->F16 mismatch rank={r}");
            }
        }
    }

    #[test]
    fn large_band_scatter_pack_budgets_partition_chunk() {
        assert_eq!(LARGE_HALF_SCATTER_PACKS * 2, LARGE_SCATTER_PACKS);
        assert_eq!(
            LARGE_HALF_SCATTER_PACKS * PACK_BYTES,
            LARGE_HALF_CHUNK_BYTES
        );
        assert_eq!(LARGE_QUARTER_SCATTER_PACKS * 4, LARGE_SCATTER_PACKS);
        assert_eq!(
            LARGE_QUARTER_SCATTER_PACKS * PACK_BYTES,
            LARGE_QUARTER_CHUNK_BYTES
        );
        assert_eq!(LARGE_HALF_STRIPE_PACKS * 2, LARGE_STRIPE_PACKS);
        assert_eq!(
            LARGE_HALF_STRIPE_PACKS * PACK_BYTES,
            LARGE_QUARTER_CHUNK_BYTES
        );
    }

    #[test]
    fn adaptive_dma_slice_sizing_uses_512k_main_and_256k_tail() {
        assert_eq!(dma_slice_bytes(0), DMA_TAIL_SLICE_BYTES);
        assert_eq!(dma_slice_bytes(256 * 1024), DMA_TAIL_SLICE_BYTES);
        let tail_band = 768 * 1024;
        assert_eq!(dma_slice_bytes(tail_band), DMA_TAIL_SLICE_BYTES);
        assert_eq!(tail_band.div_ceil(dma_slice_bytes(tail_band)), 3);
        assert_eq!(
            dma_slice_bytes(DMA_LARGE_SLICE_MIN_BYTES - 1),
            DMA_TAIL_SLICE_BYTES
        );
        assert_eq!(dma_slice_bytes(DMA_LARGE_SLICE_MIN_BYTES), DMA_SLOT_BYTES);
        assert_eq!(
            DMA_LARGE_SLICE_MIN_BYTES.div_ceil(dma_slice_bytes(DMA_LARGE_SLICE_MIN_BYTES)),
            3
        );
        let main_band = 1920 * 1024;
        assert_eq!(dma_slice_bytes(main_band), DMA_SLOT_BYTES);
        assert_eq!(main_band.div_ceil(dma_slice_bytes(main_band)), 4);
        assert_eq!(dma_slice_bytes(4 * 1024 * 1024), DMA_SLOT_BYTES);
    }

    #[test]
    fn fused_add_scatter_local_rs_matches_repack_layout() {
        let band_packs = [160usize, 160, 128, 64];
        let full_packs: usize = band_packs.iter().sum();
        let local_rows = 8usize;
        let mut scattered = vec![u32::MAX; local_rows * full_packs];
        let mut col_off = 0usize;
        for (b, &c_b) in band_packs.iter().enumerate() {
            for pack_idx in 0..(local_rows * c_b) {
                let row = pack_idx / c_b;
                let col = pack_idx - row * c_b;
                let dst_idx = row * full_packs + col_off + col;
                scattered[dst_idx] = ((b as u32) << 24) | (pack_idx as u32);
            }
            col_off += c_b;
        }
        let p1 = band_packs[0];
        let p2 = p1 + band_packs[1];
        let p3 = p2 + band_packs[2];
        for idx in 0..(local_rows * full_packs) {
            let local_row = idx / full_packs;
            let col = idx % full_packs;
            let (want_b, want_pack) = if col < p1 {
                (0u32, local_row * band_packs[0] + col)
            } else if col < p2 {
                (1u32, local_row * band_packs[1] + (col - p1))
            } else if col < p3 {
                (2u32, local_row * band_packs[2] + (col - p2))
            } else {
                (3u32, local_row * band_packs[3] + (col - p3))
            };
            assert_eq!(scattered[idx], (want_b << 24) | (want_pack as u32));
        }
    }

    fn int4g16_quant_pack_group(vals: &[f32; 16]) -> (u32, u32, u16) {
        let mut max_abs = 0.0f32;
        for &v in vals {
            max_abs = max_abs.max(v.abs());
        }
        let scale_h = f16::from_f32(max_abs * (1.0f32 / 7.0f32));
        let scale_f = scale_h.to_f32();
        let inv = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };
        let q = |v: f32| -> u32 {
            let qi = (v * inv).round_ties_even().clamp(-7.0, 7.0) as i32;
            (qi + 7) as u32
        };
        let mut w0 = 0u32;
        let mut w1 = 0u32;
        for i in 0..8 {
            w0 |= q(vals[i]) << (i * 4);
            w1 |= q(vals[8 + i]) << (i * 4);
        }
        (w0, w1, scale_h.to_bits())
    }

    fn int4g16_dequant_group(w0: u32, w1: u32, scale_bits: u16) -> [f32; 16] {
        let scale = f16::from_bits(scale_bits).to_f32();
        let mut out = [0.0f32; 16];
        for i in 0..8 {
            let u0 = ((w0 >> (i * 4)) & 0xf) as i32;
            let u1 = ((w1 >> (i * 4)) & 0xf) as i32;
            out[i] = (u0 - 7) as f32 * scale;
            out[8 + i] = (u1 - 7) as f32 * scale;
        }
        out
    }

    #[test]
    fn int4g16_parse_comm_bytes_and_pack_roundtrip() {
        assert_eq!(parse_prefill_compress_mode(Some("4")), COMPRESS_INT4);
        assert_eq!(parse_prefill_compress_mode(Some(" 4 ")), COMPRESS_INT4);
        assert_eq!(parse_prefill_compress_mode(None), COMPRESS_INT5);
        assert_eq!(parse_prefill_compress_mode(Some("5")), COMPRESS_INT5);
        assert_eq!(parse_prefill_compress_mode(Some("6")), COMPRESS_INT6);
        assert_eq!(parse_prefill_compress_mode(Some("8")), COMPRESS_INT8);
        assert_eq!(parse_prefill_compress_mode(Some("0")), COMPRESS_NONE);

        // 8K chunk band 0 (1280 cols, k=4 -> 327680 stripe packs = 5 MiB F16):
        // INT5 = 1920 KiB (0.375x), INT4 = 1600 KiB (0.3125x, exact -16.67% vs INT5).
        let b0_packs = 2048 * 1280 * 2 / PACK_BYTES;
        assert_eq!(compress_comm_bytes(b0_packs, COMPRESS_INT5), 1920 * 1024);
        assert_eq!(compress_comm_bytes(b0_packs, COMPRESS_INT4), 1600 * 1024);
        let b3_packs = 2048 * 512 * 2 / PACK_BYTES;
        assert_eq!(compress_comm_bytes(b3_packs, COMPRESS_INT5), 768 * 1024);
        assert_eq!(compress_comm_bytes(b3_packs, COMPRESS_INT4), 640 * 1024);

        let mut sb_words = [0u32; 20];
        let mut sb_scales = [0u16; 8];
        for g in 0..8usize {
            let mut vals = [0.0f32; 16];
            for i in 0..16usize {
                vals[i] = if g == 0 && i == 0 {
                    0.0
                } else {
                    ((g * 16 + i) as f32 - 63.5) * 0.0625
                };
            }
            let (w0, w1, s_bits) = int4g16_quant_pack_group(&vals);
            sb_words[g] = w0;
            sb_words[8 + g] = w1;
            sb_scales[g] = s_bits;
            let rec = int4g16_dequant_group(w0, w1, s_bits);
            let scale = f16::from_bits(s_bits).to_f32();
            if g == 0 {
                assert_eq!(rec[0], 0.0);
            }
            for i in 0..16 {
                assert!(
                    (rec[i] - vals[i]).abs() <= scale * 0.55 + 1e-5,
                    "g={g} i={i} vals={} rec={} scale={scale}",
                    vals[i],
                    rec[i]
                );
            }
        }
        for w in 0..4 {
            sb_words[16 + w] = (sb_scales[w * 2] as u32) | ((sb_scales[w * 2 + 1] as u32) << 16);
        }
        assert_eq!(std::mem::size_of_val(&sb_words), INT4_SB_OUT_BYTES);
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    #[test]
    fn int4g16_cuda_stage1_and_add_scatter_match_reference() {
        use candle_core::Device;

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        // 12 rows x 32 cols, k=2 -> 6 local rows x 4 packs/row = 24 stripe packs (1 full + 1 tail SB).
        let rows = 12usize;
        let band_cols = 32usize;
        let dst_cols = 64usize;
        let dst_col_off = 16usize;
        let local_rows = rows / 2;
        let total_elems = rows * band_cols;
        let total_bytes = total_elems * std::mem::size_of::<f16>();
        let stripe_packs = total_bytes / (2 * PACK_BYTES);
        let q_bytes = compress_comm_bytes(stripe_packs, COMPRESS_INT4);

        let mut host_in = vec![f16::ZERO; total_elems];
        for (i, v) in host_in.iter_mut().enumerate() {
            let x = ((i % 29) as f32 - 14.0) * 0.125;
            *v = f16::from_f32(x);
        }
        let host_out = gpu::run_int4_scatter_gpu_roundtrip(
            &dev,
            &host_in,
            rows,
            band_cols,
            dst_cols,
            dst_col_off,
            q_bytes,
        )
        .expect("GPU INT4G16 stage1 + add_scatter roundtrip failed");

        let band_packs = band_cols / 8;
        let dst_packs = dst_cols / 8;
        let col_off_packs = dst_col_off / 8;
        let mut local_sum = vec![0.0f32; local_rows * band_cols];
        for i in 0..local_sum.len() {
            let x = host_in[i].to_f32();
            local_sum[i] = x + x;
        }
        let n_sbs = stripe_packs.div_ceil(INT8_SB_IN_PACKS);
        let mut expected = vec![0u16; local_rows * dst_cols];
        for sb in 0..n_sbs {
            for g in 0..8usize {
                let p0 = sb * INT8_SB_IN_PACKS + g;
                let p1 = p0 + 8;
                let mut grp = [0.0f32; 16];
                if p0 < stripe_packs {
                    for e in 0..8 {
                        grp[e] = local_sum[p0 * 8 + e];
                    }
                }
                if p1 < stripe_packs {
                    for e in 0..8 {
                        grp[8 + e] = local_sum[p1 * 8 + e];
                    }
                }
                let (w0, w1, s_bits) = int4g16_quant_pack_group(&grp);
                let rem = int4g16_dequant_group(w0, w1, s_bits);
                if p0 < stripe_packs {
                    let row = p0 / band_packs;
                    let col = p0 % band_packs;
                    let dst_pack = row * dst_packs + col_off_packs + col;
                    for e in 0..8 {
                        let loc_h = f16::from_f32(local_sum[p0 * 8 + e]).to_f32();
                        expected[dst_pack * 8 + e] = f16::from_f32(loc_h + rem[e]).to_bits();
                    }
                }
                if p1 < stripe_packs {
                    let row = p1 / band_packs;
                    let col = p1 % band_packs;
                    let dst_pack = row * dst_packs + col_off_packs + col;
                    for e in 0..8 {
                        let loc_h = f16::from_f32(local_sum[p1 * 8 + e]).to_f32();
                        expected[dst_pack * 8 + e] = f16::from_f32(loc_h + rem[8 + e]).to_bits();
                    }
                }
            }
        }
        let got_bits: Vec<u16> = host_out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, expected);
    }
}
