#![cfg_attr(not(feature = "nccl"), allow(dead_code))]

use std::ffi::CStr;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "nccl")]
use candle_core::{Device, Result};

const MAX_PROBE_GPUS: usize = 16;
const DISCOVER_REC_BYTES: usize = 224;
const PCI_BDF_BYTES: usize = 24;
const PERF_RANK_UNKNOWN: u8 = u8::MAX;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeerLink {
    pub can_access: bool,
    pub native_atomic: bool,
    pub perf_rank: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V100TopologyKind {
    FullNvSwitch {
        world: usize,
    },
    HybridCubeMesh {
        cliques: [[usize; 4]; 2],
        cross_links: [(usize, usize, u8); 4],
    },
    DualIslands {
        cliques: [[usize; 4]; 2],
        intra_nvlink: bool,
    },
    QuadPciePairs {
        cliques: [[usize; 2]; 4],
    },
    FlatHostBridge {
        world: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V100Topology {
    kind: V100TopologyKind,
    world: usize,
    logical_to_physical: Vec<usize>,
    physical_to_logical: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct DiscoveredTopology {
    pub topology: V100Topology,
    pub rank_ordinals: Vec<usize>,
    pub allow_pcie_p2p: bool,
}

#[derive(Clone, Debug)]
struct NumaWorldSnapshot {
    numa_nodes: Vec<Option<u32>>,
    same_host: Vec<bool>,
}

static WORLD_NUMA: OnceLock<Mutex<Option<NumaWorldSnapshot>>> = OnceLock::new();

extern "C" {
    fn mistralrs_v100_query_peer_link(
        device: i32,
        peer: i32,
        can_access: *mut i32,
        native_atomic: *mut i32,
        perf_rank: *mut i32,
    ) -> i32;
    fn mistralrs_v100_device_pci_bus_id(device: i32, buf: *mut std::ffi::c_char, len: i32) -> i32;
}

pub(crate) fn query_peer_link(device: i32, peer: i32) -> PeerLink {
    if device == peer {
        return PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 0,
        };
    }
    let mut can_access = 0i32;
    let mut native_atomic = 0i32;
    let mut perf_rank = 255i32;
    let status = unsafe {
        mistralrs_v100_query_peer_link(
            device,
            peer,
            &mut can_access,
            &mut native_atomic,
            &mut perf_rank,
        )
    };
    if status != 0 || can_access == 0 {
        return PeerLink {
            can_access: false,
            native_atomic: false,
            perf_rank: PERF_RANK_UNKNOWN,
        };
    }
    PeerLink {
        can_access: true,
        native_atomic: native_atomic != 0,
        perf_rank: perf_rank.clamp(0, i32::from(PERF_RANK_UNKNOWN)) as u8,
    }
}

pub(crate) fn query_device_pci_bus_id(device: i32) -> Option<String> {
    let mut buf = [0 as std::ffi::c_char; 32];
    let status =
        unsafe { mistralrs_v100_device_pci_bus_id(device, buf.as_mut_ptr(), buf.len() as i32) };
    if status != 0 {
        return None;
    }
    let raw = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_ascii_lowercase())
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn read_pci_numa_node(bdf: &str) -> Option<u32> {
    let path = format!(
        "/sys/bus/pci/devices/{}/numa_node",
        bdf.to_ascii_lowercase()
    );
    let text = std::fs::read_to_string(path).ok()?;
    let parsed: i32 = text.trim().parse().ok()?;
    (parsed >= 0).then_some(parsed as u32)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn read_pci_numa_node(_bdf: &str) -> Option<u32> {
    None
}

pub(crate) fn lookup_rank_numa_peers(rank: usize) -> Option<(u32, usize, usize)> {
    let guard = WORLD_NUMA.get()?.lock().ok()?;
    let snap = guard.as_ref()?;
    if rank >= snap.numa_nodes.len() || !snap.same_host.get(rank).copied().unwrap_or(false) {
        return None;
    }
    let node = snap.numa_nodes[rank]?;
    let mut local_idx = 0usize;
    let mut peers_on_node = 0usize;
    for (r, (&r_node, &on_host)) in snap
        .numa_nodes
        .iter()
        .zip(snap.same_host.iter())
        .enumerate()
    {
        if on_host && r_node == Some(node) {
            if r < rank {
                local_idx += 1;
            }
            peers_on_node += 1;
        }
    }
    (peers_on_node > 0).then_some((node, local_idx, peers_on_node))
}

fn register_world_numa(numa_nodes: Vec<Option<u32>>, same_host: Vec<bool>) {
    let cell = WORLD_NUMA.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        if guard
            .as_ref()
            .is_none_or(|prev| numa_nodes.len() >= prev.numa_nodes.len())
        {
            *guard = Some(NumaWorldSnapshot {
                numa_nodes,
                same_host,
            });
        }
    }
}

fn invert_perm(l2p: &[usize]) -> Vec<usize> {
    let mut p2l = vec![0usize; l2p.len()];
    for (logical, &physical) in l2p.iter().enumerate() {
        p2l[physical] = logical;
    }
    p2l
}

fn make_topology(kind: V100TopologyKind, l2p: Vec<usize>) -> V100Topology {
    let world = l2p.len();
    let p2l = invert_perm(&l2p);
    V100Topology {
        kind,
        world,
        logical_to_physical: l2p,
        physical_to_logical: p2l,
    }
}

fn is_k4(adj: &[[bool; 8]; 8], g: &[usize; 4]) -> bool {
    for i in 0..4 {
        for j in (i + 1)..4 {
            if !adj[g[i]][g[j]] {
                return false;
            }
        }
    }
    true
}

fn all_two_k4_splits(adj: &[[bool; 8]; 8]) -> Vec<([usize; 4], [usize; 4])> {
    let mut splits = Vec::new();
    for a in 1..8usize {
        for b in (a + 1)..8usize {
            for c in (b + 1)..8usize {
                let g0 = [0, a, b, c];
                if !is_k4(adj, &g0) {
                    continue;
                }
                let mut g1 = [0usize; 4];
                let mut idx = 0usize;
                for v in 1..8usize {
                    if v != a && v != b && v != c {
                        g1[idx] = v;
                        idx += 1;
                    }
                }
                if is_k4(adj, &g1) {
                    splits.push((g0, g1));
                }
            }
        }
    }
    splits
}

const PERMS4: [[usize; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

fn find_cross_matching(
    c0: [usize; 4],
    c1: [usize; 4],
    nv_adj: &[[bool; 8]; 8],
    links: &[Vec<PeerLink>],
) -> Option<([usize; 4], [(usize, usize, u8); 4])> {
    let mut best: Option<(u32, [usize; 4], [(usize, usize, u8); 4])> = None;
    for perm in PERMS4 {
        let mut valid = true;
        let mut rank_sum = 0u32;
        let mut ordered_c1 = [0usize; 4];
        let mut cross = [(0usize, 0usize, 0u8); 4];
        for lane in 0..4 {
            let u = c0[lane];
            let v = c1[perm[lane]];
            if !nv_adj[u][v] {
                valid = false;
                break;
            }
            let rank = links[u][v].perf_rank.max(links[v][u].perf_rank);
            rank_sum += u32::from(rank);
            ordered_c1[lane] = v;
            cross[lane] = (u, v, rank);
        }
        if valid && best.as_ref().is_none_or(|b| rank_sum < b.0) {
            best = Some((rank_sum, ordered_c1, cross));
        }
    }
    best.map(|(_, c1_ord, cross)| (c1_ord, cross))
}

fn find_four_k2(adj: &[[bool; 8]; 8], used: &mut [bool; 8], pairs: &mut Vec<[usize; 2]>) -> bool {
    let Some(first) = (0..8usize).find(|&i| !used[i]) else {
        return true;
    };
    used[first] = true;
    for second in (first + 1)..8usize {
        if !used[second] && adj[first][second] {
            used[second] = true;
            pairs.push([first, second]);
            if find_four_k2(adj, used, pairs) {
                return true;
            }
            pairs.pop();
            used[second] = false;
        }
    }
    used[first] = false;
    false
}

pub fn classify_topology(
    world: usize,
    links: &[Vec<PeerLink>],
    allow_pcie_p2p: bool,
) -> V100Topology {
    let identity: Vec<usize> = (0..world).collect();
    if world <= 1 || links.len() != world || links.iter().any(|row| row.len() != world) {
        return make_topology(V100TopologyKind::FlatHostBridge { world }, identity);
    }

    let nv_ok = |a: usize, b: usize| links[a][b].native_atomic && links[b][a].native_atomic;
    let p2p_ok = |a: usize, b: usize| {
        let ab = links[a][b];
        let ba = links[b][a];
        (ab.native_atomic || (ab.can_access && allow_pcie_p2p))
            && (ba.native_atomic || (ba.can_access && allow_pcie_p2p))
    };

    let mut all_nv = true;
    'outer: for a in 0..world {
        for b in (a + 1)..world {
            if !nv_ok(a, b) {
                all_nv = false;
                break 'outer;
            }
        }
    }
    if all_nv {
        return make_topology(V100TopologyKind::FullNvSwitch { world }, identity);
    }

    if world == 8 {
        let mut nv_adj = [[false; 8]; 8];
        let mut p2p_adj = [[false; 8]; 8];
        for a in 0..8 {
            for b in (a + 1)..8 {
                let nv = nv_ok(a, b);
                let p2p = p2p_ok(a, b);
                nv_adj[a][b] = nv;
                nv_adj[b][a] = nv;
                p2p_adj[a][b] = p2p;
                p2p_adj[b][a] = p2p;
            }
        }

        let nv_splits = all_two_k4_splits(&nv_adj);
        for &(c0, c1) in &nv_splits {
            if let Some((c1_ord, cross)) = find_cross_matching(c0, c1, &nv_adj, links) {
                let mut l2p = Vec::with_capacity(8);
                l2p.extend_from_slice(&c0);
                l2p.extend_from_slice(&c1_ord);
                return make_topology(
                    V100TopologyKind::HybridCubeMesh {
                        cliques: [c0, c1_ord],
                        cross_links: cross,
                    },
                    l2p,
                );
            }
        }
        if let Some(&(c0, c1)) = nv_splits.first() {
            let mut l2p = Vec::with_capacity(8);
            l2p.extend_from_slice(&c0);
            l2p.extend_from_slice(&c1);
            return make_topology(
                V100TopologyKind::DualIslands {
                    cliques: [c0, c1],
                    intra_nvlink: true,
                },
                l2p,
            );
        }

        let p2p_splits = all_two_k4_splits(&p2p_adj);
        if let Some(&(c0, c1)) = p2p_splits.first() {
            let mut l2p = Vec::with_capacity(8);
            l2p.extend_from_slice(&c0);
            l2p.extend_from_slice(&c1);
            return make_topology(
                V100TopologyKind::DualIslands {
                    cliques: [c0, c1],
                    intra_nvlink: false,
                },
                l2p,
            );
        }

        let mut used = [false; 8];
        let mut pairs = Vec::with_capacity(4);
        if find_four_k2(&p2p_adj, &mut used, &mut pairs) && pairs.len() == 4 {
            let cliques = [pairs[0], pairs[1], pairs[2], pairs[3]];
            let mut l2p = Vec::with_capacity(8);
            for p in cliques {
                l2p.extend_from_slice(&p);
            }
            return make_topology(V100TopologyKind::QuadPciePairs { cliques }, l2p);
        }
    }

    make_topology(V100TopologyKind::FlatHostBridge { world }, identity)
}

impl V100Topology {
    pub fn kind(&self) -> &V100TopologyKind {
        &self.kind
    }

    pub fn world(&self) -> usize {
        self.world
    }

    pub fn logical_to_physical(&self) -> &[usize] {
        &self.logical_to_physical
    }

    pub fn physical_to_logical(&self) -> &[usize] {
        &self.physical_to_logical
    }

    pub fn is_identity_order(&self) -> bool {
        self.logical_to_physical
            .iter()
            .enumerate()
            .all(|(l, &p)| l == p)
    }

    pub fn clique_size(&self) -> usize {
        match &self.kind {
            V100TopologyKind::FullNvSwitch { world } => *world,
            V100TopologyKind::HybridCubeMesh { .. } | V100TopologyKind::DualIslands { .. } => 4,
            V100TopologyKind::QuadPciePairs { .. } => 2,
            V100TopologyKind::FlatHostBridge { .. } => 1,
        }
    }

    pub fn num_islands(&self) -> usize {
        match &self.kind {
            V100TopologyKind::FullNvSwitch { .. } => 1,
            V100TopologyKind::HybridCubeMesh { .. } | V100TopologyKind::DualIslands { .. } => 2,
            V100TopologyKind::QuadPciePairs { .. } => 4,
            V100TopologyKind::FlatHostBridge { world } => *world,
        }
    }

    pub fn island_of(&self, rank: usize) -> usize {
        let logical = self.physical_to_logical[rank];
        logical / self.clique_size().max(1)
    }

    pub fn lane_of(&self, rank: usize) -> usize {
        let logical = self.physical_to_logical[rank];
        logical % self.clique_size().max(1)
    }

    pub fn clique_peers_physical(&self, rank: usize) -> Vec<usize> {
        let k = self.clique_size().max(1);
        let base = self.island_of(rank) * k;
        self.logical_to_physical[base..base + k].to_vec()
    }

    pub fn partner_of(&self, rank: usize) -> Option<usize> {
        let V100TopologyKind::HybridCubeMesh { cross_links, .. } = &self.kind else {
            return None;
        };
        for &(a, b, _) in cross_links {
            if a == rank {
                return Some(b);
            }
            if b == rank {
                return Some(a);
            }
        }
        None
    }

    pub fn cross_cum_weights(&self) -> Option<[i32; 5]> {
        let V100TopologyKind::HybridCubeMesh { cross_links, .. } = &self.kind else {
            return None;
        };
        let min_rank = cross_links.iter().map(|&(_, _, r)| r).min().unwrap_or(0);
        let mut cum = [0i32; 5];
        for (i, &(_, _, r)) in cross_links.iter().enumerate() {
            let w = if r == min_rank { 2 } else { 1 };
            cum[i + 1] = cum[i] + w;
        }
        let uniform = cross_links.iter().all(|&(_, _, r)| r == min_rank);
        if uniform {
            return Some([0, 1, 2, 3, 4]);
        }
        Some(cum)
    }

    pub fn supports_dual_island_all_gather(&self) -> bool {
        matches!(
            self.kind,
            V100TopologyKind::HybridCubeMesh { .. } | V100TopologyKind::DualIslands { .. }
        ) && self.is_identity_order()
    }

    pub fn split_island_assignment(&self, rank: usize) -> (usize, usize) {
        match &self.kind {
            V100TopologyKind::HybridCubeMesh { .. } | V100TopologyKind::DualIslands { .. } => {
                (self.island_of(rank), self.lane_of(rank))
            }
            V100TopologyKind::QuadPciePairs { .. } => {
                let isl = self.island_of(rank);
                (isl / 2, (isl % 2) * 2 + self.lane_of(rank))
            }
            V100TopologyKind::FullNvSwitch { .. } | V100TopologyKind::FlatHostBridge { .. } => {
                (rank / 4, rank % 4)
            }
        }
    }

    pub fn summary_line(&self) -> String {
        match &self.kind {
            V100TopologyKind::FullNvSwitch { world } => {
                format!("FullNvSwitch(world={world})")
            }
            V100TopologyKind::HybridCubeMesh {
                cliques,
                cross_links,
            } => {
                let min_r = cross_links.iter().map(|&(_, _, r)| r).min().unwrap_or(0);
                let weights: Vec<i32> = cross_links
                    .iter()
                    .map(|&(_, _, r)| {
                        if cross_links.iter().all(|&(_, _, x)| x == min_r) {
                            1
                        } else if r == min_r {
                            2
                        } else {
                            1
                        }
                    })
                    .collect();
                format!(
                    "HybridCubeMesh(cliques={cliques:?}, cross={cross_links:?}, weights={weights:?}, identity={})",
                    self.is_identity_order()
                )
            }
            V100TopologyKind::DualIslands {
                cliques,
                intra_nvlink,
            } => {
                format!(
                    "DualIslands(cliques={cliques:?}, intra_nvlink={intra_nvlink}, identity={})",
                    self.is_identity_order()
                )
            }
            V100TopologyKind::QuadPciePairs { cliques } => {
                format!(
                    "QuadPciePairs(cliques={cliques:?}, identity={})",
                    self.is_identity_order()
                )
            }
            V100TopologyKind::FlatHostBridge { world } => {
                format!("FlatHostBridge(world={world})")
            }
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3u64);
    }
    h
}

fn current_host_hash() -> u64 {
    #[cfg(unix)]
    {
        let mut buf = [0 as std::ffi::c_char; 128];
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr(), buf.len()) };
        if rc == 0 {
            let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_bytes();
            return fnv1a64(s);
        }
    }
    0
}

fn encode_bdf_bytes(bdf: Option<&str>) -> [u8; PCI_BDF_BYTES] {
    let mut out = [0u8; PCI_BDF_BYTES];
    if let Some(s) = bdf {
        let norm = s.to_ascii_lowercase();
        let bytes = norm.as_bytes();
        let n = bytes.len().min(PCI_BDF_BYTES - 1);
        out[..n].copy_from_slice(&bytes[..n]);
    }
    out
}

fn decode_bdf_slice(raw: &[u8]) -> Option<String> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    std::str::from_utf8(&raw[..end])
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
}

#[cfg(feature = "nccl")]
pub(crate) fn discover_topology(
    comm: &candle_core::cuda::cudarc::nccl::Comm,
    dev: &Device,
    allow_pcie_p2p: bool,
) -> Result<DiscoveredTopology> {
    let world = comm.world_size();
    let rank = comm.rank();
    let cuda_dev = match dev {
        Device::Cuda(c) => c,
        _ => candle_core::bail!("V100 topology discovery requires CUDA device"),
    };
    let stream = cuda_dev.cuda_stream();
    let my_ord = stream.context().ordinal();
    let my_bdf = query_device_pci_bus_id(my_ord as i32);
    let numa_node = my_bdf
        .as_deref()
        .and_then(read_pci_numa_node)
        .map(|n| n as i32)
        .unwrap_or(-1);
    let host_hash = current_host_hash();

    let mut local_count = 0i32;
    unsafe {
        let _ = candle_core::cuda::cudarc::driver::sys::cuDeviceGetCount(&mut local_count);
    }
    let count = (local_count.max(0) as usize).min(MAX_PROBE_GPUS);

    let mut send_rec = [0u8; DISCOVER_REC_BYTES];
    send_rec[0..4].copy_from_slice(&(my_ord as u32).to_le_bytes());
    send_rec[4..8].copy_from_slice(&numa_node.to_le_bytes());
    send_rec[8..16].copy_from_slice(&host_hash.to_le_bytes());
    send_rec[16..40].copy_from_slice(&encode_bdf_bytes(my_bdf.as_deref()));
    send_rec[40..44].copy_from_slice(&(count as u32).to_le_bytes());

    for peer_ord in 0..count {
        let hash = query_device_pci_bus_id(peer_ord as i32)
            .map(|s| fnv1a64(s.as_bytes()))
            .unwrap_or(0);
        let h_off = 48 + peer_ord * 8;
        send_rec[h_off..h_off + 8].copy_from_slice(&hash.to_le_bytes());

        let link = query_peer_link(my_ord as i32, peer_ord as i32);
        let l_off = 176 + peer_ord * 3;
        send_rec[l_off] = u8::from(link.can_access);
        send_rec[l_off + 1] = u8::from(link.native_atomic);
        send_rec[l_off + 2] = link.perf_rank;
    }

    let send_dev = stream
        .clone_htod(&send_rec)
        .map_err(candle_core::Error::wrap)?;
    let mut recv_dev = stream
        .alloc_zeros::<u8>(world * DISCOVER_REC_BYTES)
        .map_err(candle_core::Error::wrap)?;
    comm.all_gather(&send_dev, &mut recv_dev)
        .map_err(|e| candle_core::Error::debug(e.0))?;
    let recv_host = stream
        .clone_dtoh(&recv_dev)
        .map_err(candle_core::Error::wrap)?;

    let mut rank_ordinals = vec![0usize; world];
    let mut rank_numa = vec![None; world];
    let mut rank_host = vec![0u64; world];
    let mut rank_bdf_hashes = vec![0u64; world];

    for r in 0..world {
        let base = r * DISCOVER_REC_BYTES;
        let rec = &recv_host[base..base + DISCOVER_REC_BYTES];
        rank_ordinals[r] = u32::from_le_bytes(rec[0..4].try_into().unwrap()) as usize;
        let numa_i = i32::from_le_bytes(rec[4..8].try_into().unwrap());
        rank_numa[r] = (numa_i >= 0).then_some(numa_i as u32);
        rank_host[r] = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        rank_bdf_hashes[r] = decode_bdf_slice(&rec[16..40])
            .map(|s| fnv1a64(s.as_bytes()))
            .unwrap_or(0);
    }

    let my_host = rank_host[rank];
    let same_host: Vec<bool> = rank_host.iter().map(|&h| h == my_host).collect();
    register_world_numa(rank_numa, same_host);

    let mut links = vec![vec![PeerLink::default(); world]; world];
    for r in 0..world {
        let base = r * DISCOVER_REC_BYTES;
        let rec = &recv_host[base..base + DISCOVER_REC_BYTES];
        let r_count =
            (u32::from_le_bytes(rec[40..44].try_into().unwrap()) as usize).min(MAX_PROBE_GPUS);
        for p in 0..world {
            if r == p {
                links[r][p] = PeerLink {
                    can_access: true,
                    native_atomic: true,
                    perf_rank: 0,
                };
                continue;
            }
            if rank_host[r] != rank_host[p] {
                continue;
            }
            let target_hash = rank_bdf_hashes[p];
            if target_hash != 0 {
                let mut matched = None;
                for loc in 0..r_count {
                    let h_off = 48 + loc * 8;
                    let h = u64::from_le_bytes(rec[h_off..h_off + 8].try_into().unwrap());
                    if h == target_hash {
                        matched = Some(loc);
                        break;
                    }
                }
                if let Some(loc) = matched {
                    let l_off = 176 + loc * 3;
                    links[r][p] = PeerLink {
                        can_access: rec[l_off] != 0,
                        native_atomic: rec[l_off + 1] != 0,
                        perf_rank: rec[l_off + 2],
                    };
                    continue;
                }
            }
            // Single-device visibility falls back to local ordinal lookup when distinct ordinals share one process space.
            let p_ord = rank_ordinals[p];
            if p_ord < r_count && p_ord != rank_ordinals[r] {
                let l_off = 176 + p_ord * 3;
                links[r][p] = PeerLink {
                    can_access: rec[l_off] != 0,
                    native_atomic: rec[l_off + 1] != 0,
                    perf_rank: rec[l_off + 2],
                };
            }
        }
    }

    let topology = classify_topology(world, &links, allow_pcie_p2p);
    Ok(DiscoveredTopology {
        topology,
        rank_ordinals,
        allow_pcie_p2p,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_links(n: usize) -> Vec<Vec<PeerLink>> {
        let mut m = vec![vec![PeerLink::default(); n]; n];
        for i in 0..n {
            m[i][i] = PeerLink {
                can_access: true,
                native_atomic: true,
                perf_rank: 0,
            };
        }
        m
    }

    fn set_bidir(m: &mut [Vec<PeerLink>], a: usize, b: usize, link: PeerLink) {
        m[a][b] = link;
        m[b][a] = link;
    }

    #[test]
    fn classify_full_nvswitch_8() {
        let mut m = blank_links(8);
        let nv = PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 0,
        };
        for a in 0..8 {
            for b in (a + 1)..8 {
                set_bidir(&mut m, a, b, nv);
            }
        }
        let topo = classify_topology(8, &m, false);
        assert_eq!(topo.kind(), &V100TopologyKind::FullNvSwitch { world: 8 });
        assert_eq!(topo.clique_size(), 8);
        assert_eq!(topo.num_islands(), 1);
        assert!(topo.is_identity_order());
        assert!(!topo.supports_dual_island_all_gather());
        assert_eq!(topo.clique_peers_physical(3), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn classify_dgx1_hybrid_cube_mesh_symmetric_and_asymmetric() {
        let mut m = blank_links(8);
        let nv0 = PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 0,
        };
        for isl in [0usize, 4] {
            for a in isl..isl + 4 {
                for b in (a + 1)..isl + 4 {
                    set_bidir(&mut m, a, b, nv0);
                }
            }
        }
        for lane in 0..4 {
            set_bidir(&mut m, lane, lane + 4, nv0);
        }
        let sym = classify_topology(8, &m, false);
        assert_eq!(
            sym.kind(),
            &V100TopologyKind::HybridCubeMesh {
                cliques: [[0, 1, 2, 3], [4, 5, 6, 7]],
                cross_links: [(0, 4, 0), (1, 5, 0), (2, 6, 0), (3, 7, 0)],
            }
        );
        assert!(sym.is_identity_order());
        assert!(sym.supports_dual_island_all_gather());
        assert_eq!(sym.partner_of(2), Some(6));
        assert_eq!(sym.partner_of(6), Some(2));
        assert_eq!(sym.cross_cum_weights(), Some([0, 1, 2, 3, 4]));

        let nv_slow = PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 1,
        };
        set_bidir(&mut m, 0, 4, nv_slow);
        set_bidir(&mut m, 2, 6, nv_slow);
        let asym = classify_topology(8, &m, false);
        assert_eq!(
            asym.kind(),
            &V100TopologyKind::HybridCubeMesh {
                cliques: [[0, 1, 2, 3], [4, 5, 6, 7]],
                cross_links: [(0, 4, 1), (1, 5, 0), (2, 6, 1), (3, 7, 0)],
            }
        );
        assert_eq!(asym.cross_cum_weights(), Some([0, 1, 3, 4, 6]));
    }

    #[test]
    fn classify_dual_nvlink_islands() {
        let mut m = blank_links(8);
        let nv = PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 0,
        };
        for isl in [0usize, 4] {
            for a in isl..isl + 4 {
                for b in (a + 1)..isl + 4 {
                    set_bidir(&mut m, a, b, nv);
                }
            }
        }
        let topo = classify_topology(8, &m, true);
        assert_eq!(
            topo.kind(),
            &V100TopologyKind::DualIslands {
                cliques: [[0, 1, 2, 3], [4, 5, 6, 7]],
                intra_nvlink: true,
            }
        );
        assert_eq!(topo.clique_size(), 4);
        assert_eq!(topo.num_islands(), 2);
        assert!(topo.is_identity_order());
        assert!(topo.supports_dual_island_all_gather());
        assert_eq!(topo.partner_of(0), None);
    }

    #[test]
    fn classify_dual_pcie_plx_respects_iommu_gate() {
        let mut m = blank_links(8);
        let pcie = PeerLink {
            can_access: true,
            native_atomic: false,
            perf_rank: 1,
        };
        for isl in [0usize, 4] {
            for a in isl..isl + 4 {
                for b in (a + 1)..isl + 4 {
                    set_bidir(&mut m, a, b, pcie);
                }
            }
        }
        let allowed = classify_topology(8, &m, true);
        assert_eq!(
            allowed.kind(),
            &V100TopologyKind::DualIslands {
                cliques: [[0, 1, 2, 3], [4, 5, 6, 7]],
                intra_nvlink: false,
            }
        );
        assert!(allowed.supports_dual_island_all_gather());

        let strict = classify_topology(8, &m, false);
        assert_eq!(
            strict.kind(),
            &V100TopologyKind::FlatHostBridge { world: 8 }
        );
        assert_eq!(strict.clique_size(), 1);
        assert!(!strict.supports_dual_island_all_gather());
    }

    #[test]
    fn classify_quad_pcie_pairs_and_flat_fallback() {
        let mut m = blank_links(8);
        let pcie = PeerLink {
            can_access: true,
            native_atomic: false,
            perf_rank: 1,
        };
        for pair in [[0, 1], [2, 3], [4, 5], [6, 7]] {
            set_bidir(&mut m, pair[0], pair[1], pcie);
        }
        let quad = classify_topology(8, &m, true);
        assert_eq!(
            quad.kind(),
            &V100TopologyKind::QuadPciePairs {
                cliques: [[0, 1], [2, 3], [4, 5], [6, 7]],
            }
        );
        assert_eq!(quad.clique_size(), 2);
        assert_eq!(quad.num_islands(), 4);
        assert!(!quad.supports_dual_island_all_gather());
        assert_eq!(quad.island_of(5), 2);
        assert_eq!(quad.lane_of(5), 1);
        assert_eq!(quad.clique_peers_physical(5), vec![4, 5]);
        assert_eq!(quad.split_island_assignment(5), (1, 1));

        let flat = classify_topology(8, &m, false);
        assert_eq!(flat.kind(), &V100TopologyKind::FlatHostBridge { world: 8 });
        assert_eq!(flat.clique_size(), 1);
        assert_eq!(flat.num_islands(), 8);
    }

    #[test]
    fn classify_non_contiguous_even_odd_cliques() {
        let mut m = blank_links(8);
        let nv = PeerLink {
            can_access: true,
            native_atomic: true,
            perf_rank: 0,
        };
        let even = [0, 2, 4, 6];
        let odd = [1, 3, 5, 7];
        for grp in [even, odd] {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    set_bidir(&mut m, grp[i], grp[j], nv);
                }
            }
        }
        let dual_perm = classify_topology(8, &m, false);
        assert_eq!(
            dual_perm.kind(),
            &V100TopologyKind::DualIslands {
                cliques: [[0, 2, 4, 6], [1, 3, 5, 7]],
                intra_nvlink: true,
            }
        );
        assert!(!dual_perm.is_identity_order());
        assert!(!dual_perm.supports_dual_island_all_gather());
        assert_eq!(dual_perm.logical_to_physical(), &[0, 2, 4, 6, 1, 3, 5, 7]);
        assert_eq!(dual_perm.island_of(4), 0);
        assert_eq!(dual_perm.lane_of(4), 2);
        assert_eq!(dual_perm.island_of(3), 1);
        assert_eq!(dual_perm.lane_of(3), 1);
        assert_eq!(dual_perm.clique_peers_physical(4), vec![0, 2, 4, 6]);
        assert_eq!(dual_perm.split_island_assignment(4), (0, 2));
        assert_eq!(dual_perm.split_island_assignment(3), (1, 1));

        // Add twisted cross-links (0-7, 2-5, 4-3, 6-1) to verify partner alignment across cliques.
        set_bidir(&mut m, 0, 7, nv);
        set_bidir(&mut m, 2, 5, nv);
        set_bidir(&mut m, 4, 3, nv);
        set_bidir(&mut m, 6, 1, nv);
        let hybrid_perm = classify_topology(8, &m, false);
        assert_eq!(
            hybrid_perm.kind(),
            &V100TopologyKind::HybridCubeMesh {
                cliques: [[0, 2, 4, 6], [7, 5, 3, 1]],
                cross_links: [(0, 7, 0), (2, 5, 0), (4, 3, 0), (6, 1, 0)],
            }
        );
        assert!(!hybrid_perm.is_identity_order());
        assert!(!hybrid_perm.supports_dual_island_all_gather());
        assert_eq!(hybrid_perm.partner_of(2), Some(5));
        assert_eq!(hybrid_perm.island_of(5), 1);
        assert_eq!(hybrid_perm.lane_of(5), 1);
        assert_eq!(hybrid_perm.lane_of(2), 1);
    }
}
