use std::{fmt::Debug, fs::File, sync::Barrier};

use candle_core::Result;
pub mod layers;
pub mod socket;

#[cfg(all(feature = "v100", feature = "nccl"))]
pub use nccl_ops::SumReduceScatter;

use serde::{Deserialize, Serialize};

const MISTRALRS_NO_NCCL: &str = "MISTRALRS_NO_NCCL";
#[cfg(all(feature = "cuda", feature = "nccl"))]
const MIN_NCCL_WORLD_SIZE: usize = 2;
#[cfg(all(feature = "cuda", feature = "nccl"))]
const MISTRALRS_MN_GLOBAL_WORLD_SIZE: &str = "MISTRALRS_MN_GLOBAL_WORLD_SIZE";
#[cfg(all(feature = "cuda", feature = "nccl"))]
const MISTRALRS_MN_LOCAL_WORLD_SIZE: &str = "MISTRALRS_MN_LOCAL_WORLD_SIZE";
const AR_F16_FUSE_ENV: &str = "MISTRALRS_W4_AR_F16_FUSE";

/// Default on: narrow a row-parallel f32 partial sum to f16 inside the push all-reduce instead of a
/// following cast kernel. `MISTRALRS_W4_AR_F16_FUSE=0` restores the separate cast kernel.
#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(crate) fn ar_f16_fuse_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(AR_F16_FUSE_ENV).map_or(true, |value| value != "0"))
}

#[derive(Debug, Deserialize, Serialize)]
pub struct RingConfig {
    master_ip: Option<String>,
    pub master_port: u16,
    pub port: u16,
    pub right_port: u16,
    right_ip: Option<String>,
    pub rank: usize,
    pub world_size: usize,
}

impl RingConfig {
    /// Loads the ring backend config from a path at `RING_CONFIG`
    pub fn load() -> Self {
        let config_json = std::env::var("RING_CONFIG").expect("RING_CONFIG must be set");
        let config: RingConfig = serde_json::from_reader(
            &File::open(config_json).expect("Could not access Ring config JSON"),
        )
        .expect("Invalid JSON config");

        if config.master_ip.is_none() && !config.is_master_rank() {
            panic!("Invalid Ring config. Non-master ranks (rank != 0) must specify master_ip.");
        }
        config
    }

    pub fn is_master_rank(&self) -> bool {
        self.rank == 0
    }

    pub fn master_ip(&self) -> String {
        self.master_ip.clone().unwrap_or("0.0.0.0".to_string())
    }

    pub fn right_ip(&self) -> String {
        self.right_ip.clone().unwrap_or("0.0.0.0".to_string())
    }
}

pub trait BarrierLike: Debug + Send + Sync {
    fn wait(&self) -> Result<()>;
}

impl BarrierLike for Barrier {
    fn wait(&self) -> Result<()> {
        Barrier::wait(self);
        Ok(())
    }
}

pub fn get_global_tp_size_from_devices() -> Result<usize> {
    #[cfg(all(feature = "cuda", feature = "ring"))]
    {
        let config = RingConfig::load();
        Ok(config.world_size)
    }
    #[cfg(all(not(feature = "cuda"), feature = "ring"))]
    {
        let config = RingConfig::load();
        Ok(config.world_size)
    }

    #[cfg(all(feature = "cuda", feature = "nccl"))]
    {
        // In case we have manual set of TP size
        if let Ok(x) = std::env::var(MISTRALRS_MN_LOCAL_WORLD_SIZE) {
            use std::str::FromStr;
            Ok(usize::from_str(&x).expect("Not a number for MISTRALRS_MN_LOCAL_WORLD_SIZE!"))
        } else {
            use candle_core::cuda::WrapErr;
            candle_core::cuda::cudarc::driver::result::device::get_count()
                .w()
                .map(|x| x as usize)
        }
    }

    #[cfg(all(not(feature = "ring"), not(feature = "nccl")))]
    Ok(1)
}

pub fn use_nccl() -> bool {
    if std::env::var(MISTRALRS_NO_NCCL).is_ok_and(|x| x == "1") {
        return false;
    }

    #[cfg(all(feature = "cuda", feature = "nccl"))]
    {
        nccl_world_size().is_some_and(|world_size| world_size >= MIN_NCCL_WORLD_SIZE)
    }

    #[cfg(not(all(feature = "cuda", feature = "nccl")))]
    false
}

#[cfg(all(feature = "cuda", feature = "nccl"))]
fn nccl_world_size() -> Option<usize> {
    if let Some(global_world_size) = parse_env_usize(MISTRALRS_MN_GLOBAL_WORLD_SIZE) {
        return Some(global_world_size);
    }
    if let Some(local_world_size) = parse_env_usize(MISTRALRS_MN_LOCAL_WORLD_SIZE) {
        return Some(local_world_size);
    }
    // get_count fails before cuInit, which made daemons miss NCCL and open a context on device 0 in init_device.
    candle_core::cuda::cudarc::driver::result::init().ok()?;
    candle_core::cuda::cudarc::driver::result::device::get_count()
        .ok()
        .map(|count| count as usize)
}

#[cfg(all(feature = "cuda", feature = "nccl"))]
fn parse_env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().map(|value| {
        value
            .parse()
            .unwrap_or_else(|_| panic!("Not a number for {name}!"))
    })
}

pub fn use_ring() -> bool {
    cfg!(feature = "ring") && std::env::var("RING_CONFIG").is_ok()
}

/// Whether the ranks of a [`Comm::from_device_in_process`] communicator may push small all-reduces to each other.
#[cfg(all(feature = "v100", feature = "nccl"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InProcessPush {
    On,
    Off,
}

// Unified Comm enum
#[derive(Debug)]
pub enum Comm {
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    Nccl(nccl::NcclComm),
    #[cfg(feature = "ring")]
    Ring(ring::RingComm),
    Dummy(dummy::DummyComm),
}

impl Comm {
    pub fn from_device(
        id: Id,
        dev: &candle_core::Device,
        rank: usize,
        world_size: usize,
    ) -> Result<Self> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if use_nccl() {
            return Ok(Self::Nccl(nccl::NcclComm::from_device(
                id, dev, rank, world_size,
            )?));
        }

        #[cfg(feature = "ring")]
        {
            return Ok(Self::Ring(ring::RingComm::from_device(
                id, dev, rank, world_size,
            )?));
        }

        #[allow(unreachable_code)]
        Ok(Self::Dummy(dummy::DummyComm::from_device(
            id, dev, rank, world_size,
        )?))
    }

    /// As [`Self::from_device`] for ranks that are all threads of this process, which may then all-reduce small
    /// payloads through peer-access pushes.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub fn from_device_in_process(
        id: Id,
        dev: &candle_core::Device,
        rank: usize,
        world_size: usize,
        mode: InProcessPush,
    ) -> Result<Self> {
        Ok(Self::Nccl(nccl::NcclComm::from_device_in_process(
            id, dev, rank, world_size, mode,
        )?))
    }

    pub fn rank(&self) -> usize {
        match self {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Self::Nccl(comm) => comm.rank(),
            #[cfg(feature = "ring")]
            Self::Ring(comm) => comm.rank(),
            Self::Dummy(comm) => comm.rank(),
        }
    }

    pub fn world_size(&self) -> usize {
        match self {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Self::Nccl(comm) => comm.world_size(),
            #[cfg(feature = "ring")]
            Self::Ring(comm) => comm.world_size(),
            Self::Dummy(comm) => comm.world_size(),
        }
    }

    /// Peers for all-gathers fused into SM70 kernels, when the NVLink push all-reduce is set up on every rank.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub fn v100_gather_peers(&self) -> Option<crate::V100GatherPeers> {
        match self {
            Self::Nccl(comm) => comm.v100_gather_peers(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Splits a dual-island TP=8 communicator into two intra-island 4-GPU NVLink2 communicators (ranks 0..3 and 4..7).
    pub fn split_island(&self, dev: &candle_core::Device) -> Result<Option<std::sync::Arc<Self>>> {
        match self {
            #[cfg(all(feature = "v100", feature = "nccl"))]
            Self::Nccl(comm) => comm.split_island(dev),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = dev;
                Ok(None)
            }
        }
    }

    /// Intra-island 4-GPU NVLink2 gather peers once [`Self::split_island`] has initialized the island sub-communicator.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub fn v100_island_gather_peers(&self) -> Option<crate::V100GatherPeers> {
        match self {
            Self::Nccl(comm) => {
                if comm.world_size() == 4 {
                    comm.v100_gather_peers()
                } else {
                    comm.cached_island_comm()
                        .and_then(|island| island.v100_gather_peers())
                }
            }
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
    /// Fused intra-island 4-GPU NVLink2 ReduceScatter + Hyper-Connection combine + optional next norm.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    #[allow(clippy::too_many_arguments)]
    pub fn v100_p2p_rs_hc_combine_norm_f16(
        &self,
        partial_out: &candle_core::Tensor,
        res: &candle_core::Tensor,
        inject: &candle_core::Tensor,
        next_weight: Option<&candle_core::Tensor>,
        total_tokens: usize,
        row_start: usize,
        row_len: usize,
        hc: usize,
        hidden: usize,
        eps: f64,
    ) -> Result<Option<(candle_core::Tensor, Option<candle_core::Tensor>)>> {
        match self {
            Self::Nccl(comm) => match comm.v100_push() {
                Some(push) => push.p2p_rs_hc_combine_norm_f16(
                    partial_out,
                    res,
                    inject,
                    next_weight,
                    total_tokens,
                    row_start,
                    row_len,
                    hc,
                    hidden,
                    eps,
                ),
                None => Ok(None),
            },
            #[allow(unreachable_patterns)]
            _ => Ok(None),
        }
    }

    /// Broadcasts rank 0's fixed-length byte payload to every rank in this communicator.
    pub fn broadcast_bytes_from_rank0(
        &self,
        dev: &candle_core::Device,
        bytes: &[u8],
    ) -> Result<Vec<u8>> {
        if self.world_size() <= 1 || bytes.is_empty() {
            return Ok(bytes.to_vec());
        }
        match self {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Self::Nccl(comm) => comm.broadcast_bytes_from_rank0(dev, bytes),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = dev;
                Ok(bytes.to_vec())
            }
        }
    }
}

// Unified Id enum
#[derive(Debug, Clone, Copy)]
pub enum Id {
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    Nccl(cudarc::nccl::Id),
    Dummy,
}

impl Id {
    pub fn new() -> Self {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if use_nccl() {
            let id = cudarc::nccl::Id::new().expect("Failed to create `Id`.");
            return Self::Nccl(id);
        }
        Self::Dummy
    }

    pub fn uninit(_internal: [::core::ffi::c_char; 128usize]) -> Self {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if use_nccl() {
            return Self::Nccl(cudarc::nccl::Id::uninit(_internal));
        }
        Self::Dummy
    }

    pub fn internal(&self) -> &[::core::ffi::c_char; 128usize] {
        match self {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Self::Nccl(id) => id.internal(),
            Self::Dummy => {
                static ZEROED_ID: [::core::ffi::c_char; 128] = [0; 128];
                &ZEROED_ID
            }
        }
    }
}

impl Default for Id {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "cuda", feature = "nccl"))]
use candle_core::cuda::cudarc;

// NCCL backend implementation
#[cfg(all(feature = "cuda", feature = "nccl"))]
mod nccl {
    use candle_core::{cuda::cudarc, Device, Result};

    #[derive(Debug)]
    pub struct NcclComm {
        comm: cudarc::nccl::Comm,
        device_ordinal: usize,
        #[cfg(feature = "v100")]
        in_process_flag: bool,
        #[cfg(feature = "v100")]
        v100_discovered: Option<crate::v100::topology::DiscoveredTopology>,
        #[cfg(feature = "v100")]
        push: Option<crate::v100::push_allreduce::PushAllReduce>,
        #[cfg(feature = "v100")]
        in_process: Option<crate::v100::push_allreduce_inproc::InProcessAllReduce>,
        #[cfg(feature = "v100")]
        island_comm: std::sync::OnceLock<Option<std::sync::Arc<super::Comm>>>,
    }

    impl NcclComm {
        pub fn from_device(
            id: super::Id,
            dev: &Device,
            rank: usize,
            world_size: usize,
        ) -> Result<Self> {
            Self::from_device_inner(id, dev, rank, world_size, true, false)
        }

        fn from_device_inner(
            id: super::Id,
            dev: &Device,
            rank: usize,
            world_size: usize,
            ipc_push: bool,
            allow_subcomm: bool,
        ) -> Result<Self> {
            if !super::use_nccl() {
                candle_core::bail!("NCCL is disabled but NCCL Comm was requested");
            }
            let stream = dev.as_cuda_device()?.cuda_stream();
            let device_ordinal = stream.context().ordinal();
            let nccl_id = match id {
                super::Id::Nccl(id) => id,
                _ => candle_core::bail!("Expected NCCL Id variant for NCCL Comm initialization"),
            };
            tracing::info!(
                "Initializing NCCL communicator: rank={}, world_size={}, device={}",
                rank,
                world_size,
                device_ordinal
            );
            let comm = cudarc::nccl::Comm::from_rank(stream, rank, world_size, nccl_id)
                .map_err(|e| candle_core::Error::debug(e.0))?;
            #[cfg(feature = "v100")]
            let v100_discovered = if world_size > 1 && crate::v100::sm70(dev) {
                let allow_pcie_p2p =
                    crate::v100::island_allreduce::host_iommu_allows_shm_devicemap();
                let discovered =
                    crate::v100::topology::discover_topology(&comm, dev, allow_pcie_p2p)?;
                if rank == 0 && !allow_subcomm {
                    tracing::info!(
                        "[v100] topology discovered: {} (allow_pcie_p2p={})",
                        discovered.topology.summary_line(),
                        discovered.allow_pcie_p2p
                    );
                }
                Some(discovered)
            } else {
                None
            };
            #[cfg(feature = "v100")]
            let push = if ipc_push {
                crate::v100::push_allreduce::PushAllReduce::setup_with_discovery(
                    &comm,
                    dev,
                    v100_discovered.as_ref(),
                )?
            } else {
                None
            };
            #[cfg(not(feature = "v100"))]
            let _ = (ipc_push, allow_subcomm);
            Ok(Self {
                comm,
                device_ordinal,
                #[cfg(feature = "v100")]
                in_process_flag: false,
                #[cfg(feature = "v100")]
                v100_discovered,
                #[cfg(feature = "v100")]
                push,
                #[cfg(feature = "v100")]
                in_process: None,
                #[cfg(feature = "v100")]
                island_comm: std::sync::OnceLock::new(),
            })
        }

        #[cfg(feature = "v100")]
        pub fn from_device_in_process(
            id: super::Id,
            dev: &Device,
            rank: usize,
            world_size: usize,
            mode: super::InProcessPush,
        ) -> Result<Self> {
            Self::from_device_in_process_inner(id, dev, rank, world_size, mode, false)
        }

        #[cfg(feature = "v100")]
        fn from_device_in_process_inner(
            id: super::Id,
            dev: &Device,
            rank: usize,
            world_size: usize,
            mode: super::InProcessPush,
            allow_subcomm: bool,
        ) -> Result<Self> {
            let mut this =
                Self::from_device_inner(id, dev, rank, world_size, false, allow_subcomm)?;
            this.in_process_flag = true;
            this.in_process = crate::v100::push_allreduce_inproc::InProcessAllReduce::setup(
                &this.comm, dev, mode,
            )?;
            Ok(this)
        }

        pub fn device_ordinal(&self) -> usize {
            self.device_ordinal
        }

        #[cfg(feature = "v100")]
        pub(crate) fn is_in_process(&self) -> bool {
            self.in_process_flag
        }

        #[cfg(feature = "v100")]
        pub(crate) fn has_v100_push(&self) -> bool {
            self.push.is_some() || self.in_process.is_some()
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_topology(&self) -> Option<&crate::v100::topology::V100Topology> {
            self.v100_discovered.as_ref().map(|d| &d.topology)
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_discovered(&self) -> Option<&crate::v100::topology::DiscoveredTopology> {
            self.v100_discovered.as_ref()
        }

        #[cfg(feature = "v100")]
        pub(crate) fn supports_dual_island_all_gather(&self) -> bool {
            self.v100_topology()
                .is_some_and(|t| t.supports_dual_island_all_gather())
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_push(&self) -> Option<&crate::v100::push_allreduce::PushAllReduce> {
            self.push.as_ref()
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_island_ar(
            &self,
        ) -> Option<std::sync::Arc<crate::v100::island_allreduce::IslandAllReduce>> {
            self.push.as_ref().and_then(|p| p.island_ar())
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_gather_peers(&self) -> Option<crate::V100GatherPeers> {
            if let Some(peers) = self.push.as_ref().and_then(|p| p.gather_peers()) {
                return Some(peers);
            }
            self.in_process.as_ref().and_then(|p| p.gather_peers())
        }

        #[cfg(feature = "v100")]
        pub(crate) fn cached_island_comm(&self) -> Option<std::sync::Arc<super::Comm>> {
            self.island_comm.get().and_then(Clone::clone)
        }

        #[cfg(feature = "v100")]
        pub(crate) fn split_island(
            &self,
            dev: &Device,
        ) -> Result<Option<std::sync::Arc<super::Comm>>> {
            if let Some(cached) = self.island_comm.get() {
                return Ok(cached.clone());
            }
            if self.world_size() != 8 || !crate::v100::sm70(dev) {
                let _ = self.island_comm.set(None);
                return Ok(None);
            }
            let rank = self.rank();
            let (island, lane) = self
                .v100_topology()
                .map_or((rank / 4, rank % 4), |t| t.split_island_assignment(rank));
            let stream = dev.as_cuda_device()?.cuda_stream();
            const ID_RECORD_BYTES: usize = 144;
            let mut rec = [0u8; ID_RECORD_BYTES];
            rec[0] = 1;
            rec[1] = island as u8;
            rec[2] = lane as u8;
            if lane == 0 {
                let id = super::Id::new();
                for (dst, &c) in rec[4..132].iter_mut().zip(id.internal().iter()) {
                    *dst = c as u8;
                }
            }
            let send = stream.clone_htod(&rec).map_err(candle_core::Error::wrap)?;
            let mut recv = stream
                .alloc_zeros::<u8>(ID_RECORD_BYTES * self.world_size())
                .map_err(candle_core::Error::wrap)?;
            self.comm
                .all_gather(&send, &mut recv)
                .map_err(|e| candle_core::Error::debug(e.0))?;
            let gathered = stream.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
            let all_ok = gathered
                .chunks_exact(ID_RECORD_BYTES)
                .all(|chunk| chunk[0] == 1);
            let leader_rec = gathered
                .chunks_exact(ID_RECORD_BYTES)
                .find(|chunk| chunk[1] as usize == island && chunk[2] == 0);
            let (true, Some(leader_rec)) = (all_ok, leader_rec) else {
                let _ = self.island_comm.set(None);
                return Ok(None);
            };
            let mut raw_id = [0 as ::core::ffi::c_char; 128];
            for (dst, &b) in raw_id.iter_mut().zip(leader_rec[4..132].iter()) {
                *dst = b as ::core::ffi::c_char;
            }
            let split_id = super::Id::uninit(raw_id);
            let sub = if self.in_process_flag {
                Self::from_device_in_process_inner(
                    split_id,
                    dev,
                    lane,
                    4,
                    super::InProcessPush::On,
                    true,
                )?
            } else {
                Self::from_device_inner(split_id, dev, lane, 4, true, true)?
            };
            let arc = std::sync::Arc::new(super::Comm::Nccl(sub));
            let _ = self.island_comm.set(Some(arc.clone()));
            Ok(Some(arc))
        }

        #[cfg(all(feature = "v100", test))]
        pub(crate) fn v100_in_process_all_reduce(
            &self,
            xs: &candle_core::Tensor,
        ) -> Result<Option<candle_core::Tensor>> {
            self.v100_in_process_all_reduce_to(xs, xs.dtype())
        }

        #[cfg(feature = "v100")]
        pub(crate) fn v100_in_process_all_reduce_to(
            &self,
            xs: &candle_core::Tensor,
            dtype: candle_core::DType,
        ) -> Result<Option<candle_core::Tensor>> {
            self.in_process
                .as_ref()
                .map(|push| push.all_reduce_to(xs, dtype))
                .transpose()
                .map(Option::flatten)
        }

        pub fn rank(&self) -> usize {
            self.comm.rank()
        }

        pub fn world_size(&self) -> usize {
            self.comm.world_size()
        }

        pub fn broadcast_bytes_from_rank0(&self, dev: &Device, bytes: &[u8]) -> Result<Vec<u8>> {
            const PAD_ALIGN: usize = 16;
            let stream = dev.as_cuda_device()?.cuda_stream();
            let padded_len = bytes.len().next_multiple_of(PAD_ALIGN);
            let mut padded = vec![0u8; padded_len];
            padded[..bytes.len()].copy_from_slice(bytes);
            let send = stream
                .clone_htod(&padded)
                .map_err(candle_core::Error::wrap)?;
            let mut recv = stream
                .alloc_zeros::<u8>(padded_len * self.comm.world_size())
                .map_err(candle_core::Error::wrap)?;
            self.comm
                .all_gather(&send, &mut recv)
                .map_err(|e| candle_core::Error::debug(e.0))?;
            let rank0 = recv.slice(0..padded_len);
            let host = stream
                .clone_dtoh(&rank0)
                .map_err(candle_core::Error::wrap)?;
            Ok(host[..bytes.len()].to_vec())
        }

        pub fn inner(&self) -> &cudarc::nccl::Comm {
            &self.comm
        }
    }

    /// This is actually not safe: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/threadsafety.html
    unsafe impl Sync for NcclComm {}
    unsafe impl Send for NcclComm {}
}

// Ring backend implementation
#[cfg(feature = "ring")]
mod ring {
    use super::RingConfig;
    use candle_core::{Device, Result};

    #[derive(Debug)]
    pub struct RingComm {
        config: RingConfig,
    }

    impl RingComm {
        pub fn from_device(
            _id: super::Id,
            _dev: &Device,
            _rank: usize,
            _world_size: usize,
        ) -> Result<Self> {
            let config = RingConfig::load();
            // Validate ring configuration
            if config.world_size < 2 {
                candle_core::bail!(
                    "Ring backend requires world_size >= 2, got {}",
                    config.world_size
                );
            }
            if config.rank >= config.world_size {
                candle_core::bail!(
                    "Ring backend invalid config: rank {} >= world_size {}",
                    config.rank,
                    config.world_size
                );
            }
            if !config.world_size.is_power_of_two() {
                candle_core::bail!(
                    "Ring backend requires world_size to be a power of 2, got {}",
                    config.world_size
                );
            }
            Ok(Self { config })
        }

        pub fn rank(&self) -> usize {
            self.config.rank
        }

        pub fn world_size(&self) -> usize {
            self.config.world_size
        }

        pub fn config(&self) -> &RingConfig {
            &self.config
        }
    }
}

// Dummy backend implementation
mod dummy {
    use candle_core::{Device, Result};

    #[derive(Debug)]
    pub struct DummyComm;

    impl DummyComm {
        pub fn from_device(
            _id: super::Id,
            _dev: &Device,
            _rank: usize,
            _world_size: usize,
        ) -> Result<Self> {
            Ok(Self)
        }

        pub fn rank(&self) -> usize {
            0
        }

        pub fn world_size(&self) -> usize {
            1
        }
    }
}

// Unified operations that work with the Comm enum
#[derive(Clone, Debug)]
pub struct SumAllReduce {
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    nccl: Option<nccl_ops::SumAllReduce>,
    #[cfg(feature = "ring")]
    ring: Option<ring_ops::SumAllReduce>,
    dummy: Option<dummy_ops::SumAllReduce>,
    world_size: usize,
}

impl SumAllReduce {
    pub fn new(comm: &std::sync::Arc<Comm>) -> Self {
        let world_size = comm.world_size();
        match &**comm {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Comm::Nccl(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: Some(nccl_ops::SumAllReduce::new(comm)),
                #[cfg(feature = "ring")]
                ring: None,
                dummy: None,
                world_size,
            },
            #[cfg(feature = "ring")]
            Comm::Ring(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: None,
                #[cfg(feature = "ring")]
                ring: Some(ring_ops::SumAllReduce::new(comm)),
                dummy: None,
                world_size,
            },
            Comm::Dummy(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: None,
                #[cfg(feature = "ring")]
                ring: None,
                dummy: Some(dummy_ops::SumAllReduce::new(comm)),
                world_size,
            },
        }
    }

    pub fn is_noop(&self) -> bool {
        self.world_size == 1
    }

    pub fn has_v100_push(&self) -> bool {
        #[cfg(all(feature = "cuda", feature = "nccl", feature = "v100"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.has_v100_push();
        }
        false
    }

    pub fn sum_all_reduce(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        self.sum_all_reduce_to(xs, xs.dtype())
    }

    /// Sum across ranks and return `dtype`; a f32 input may be narrowed to f16 inside the push kernel instead of by
    /// a separate cast, which is the same value (the f32 sum is rounded once either way).
    pub fn sum_all_reduce_to(
        &self,
        xs: &candle_core::Tensor,
        dtype: candle_core::DType,
    ) -> Result<candle_core::Tensor> {
        if self.is_noop() {
            return if xs.dtype() == dtype {
                Ok(xs.clone())
            } else {
                xs.to_dtype(dtype)
            };
        }
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.sum_all_reduce_to(xs, dtype);
        }
        #[cfg(feature = "ring")]
        if let Some(ref ring) = self.ring {
            if xs.dtype() == dtype {
                return ring.sum_all_reduce(xs);
            }
            return ring.sum_all_reduce(xs)?.to_dtype(dtype);
        }
        if let Some(ref dummy) = self.dummy {
            if xs.dtype() == dtype {
                return dummy.sum_all_reduce(xs);
            }
            return dummy.sum_all_reduce(xs)?.to_dtype(dtype);
        }
        candle_core::bail!("No valid SumAllReduce implementation available")
    }
}

#[derive(Clone, Debug)]
pub struct AllGather {
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    nccl: Option<nccl_ops::AllGather>,
    #[cfg(feature = "ring")]
    ring: Option<ring_ops::AllGather>,
    dummy: Option<dummy_ops::AllGather>,
}

impl AllGather {
    pub fn new(comm: &std::sync::Arc<Comm>, dim: usize) -> Self {
        match &**comm {
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Comm::Nccl(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: Some(nccl_ops::AllGather::new(comm, dim)),
                #[cfg(feature = "ring")]
                ring: None,
                dummy: None,
            },
            #[cfg(feature = "ring")]
            Comm::Ring(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: None,
                #[cfg(feature = "ring")]
                ring: Some(ring_ops::AllGather::new(comm, dim)),
                dummy: None,
            },
            Comm::Dummy(_) => Self {
                #[cfg(all(feature = "cuda", feature = "nccl"))]
                nccl: None,
                #[cfg(feature = "ring")]
                ring: None,
                dummy: Some(dummy_ops::AllGather::new(comm, dim)),
            },
        }
    }

    pub fn all_gather(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.all_gather(xs);
        }
        #[cfg(feature = "ring")]
        if let Some(ref ring) = self.ring {
            return ring.all_gather(xs);
        }
        if let Some(ref dummy) = self.dummy {
            return dummy.all_gather(xs);
        }
        candle_core::bail!("No valid AllGather implementation available")
    }

    pub fn all_gather_local_rows(
        &self,
        packet: &candle_core::Tensor,
        packet_offset: usize,
        local_rows: usize,
    ) -> Result<candle_core::Tensor> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.all_gather_local_rows(packet, packet_offset, local_rows);
        }
        #[cfg(feature = "ring")]
        if let Some(ref ring) = self.ring {
            return ring.all_gather_local_rows(packet, packet_offset, local_rows);
        }
        if let Some(ref dummy) = self.dummy {
            return dummy.all_gather_local_rows(packet, packet_offset, local_rows);
        }
        candle_core::bail!("No valid AllGather implementation available")
    }

    pub fn all_gather_dim0_triple(
        &self,
        a: &candle_core::Tensor,
        b: &candle_core::Tensor,
        c: &candle_core::Tensor,
    ) -> Result<(
        candle_core::Tensor,
        candle_core::Tensor,
        candle_core::Tensor,
    )> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.all_gather_dim0_triple(a, b, c);
        }
        Ok((
            self.all_gather(a)?,
            self.all_gather(b)?,
            self.all_gather(c)?,
        ))
    }

    pub fn all_gather_dim1_pair(
        &self,
        a: &candle_core::Tensor,
        b: &candle_core::Tensor,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor)> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.all_gather_dim1_pair(a, b);
        }
        Ok((self.all_gather(a)?, self.all_gather(b)?))
    }

    pub fn all_gather_dim0_pair(
        &self,
        a: &candle_core::Tensor,
        b: &candle_core::Tensor,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor)> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if let Some(ref nccl) = self.nccl {
            return nccl.all_gather_dim0_pair(a, b);
        }
        Ok((self.all_gather(a)?, self.all_gather(b)?))
    }
}

// Implementation modules for each backend
#[cfg(all(feature = "cuda", feature = "nccl"))]
mod nccl_ops {
    use std::{fmt::Debug, sync::Arc};

    use candle_core::{
        backend::BackendStorage, cuda::cudarc, CpuStorage, CustomOp1, DType, Layout, Result, Shape,
        Tensor,
    };

    #[derive(Clone, Debug)]
    pub struct SumAllReduce {
        comm: Arc<super::Comm>,
    }

    impl SumAllReduce {
        pub fn new(comm: &Arc<super::Comm>) -> Self {
            Self { comm: comm.clone() }
        }
    }

    impl SumAllReduce {
        #[cfg(feature = "v100")]
        pub fn has_v100_push(&self) -> bool {
            matches!(self.comm.as_ref(), super::Comm::Nccl(nccl) if nccl.has_v100_push())
        }

        pub fn sum_all_reduce(&self, xs: &Tensor) -> Result<Tensor> {
            self.sum_all_reduce_to(xs, xs.dtype())
        }

        pub fn sum_all_reduce_to(&self, xs: &Tensor, dtype: DType) -> Result<Tensor> {
            #[cfg(feature = "v100")]
            if let super::Comm::Nccl(nccl) = self.comm.as_ref() {
                if let Some(out) = nccl.v100_in_process_all_reduce_to(xs, dtype)? {
                    return if out.dtype() == dtype {
                        Ok(out)
                    } else {
                        out.to_dtype(dtype)
                    };
                }
            }
            #[cfg(feature = "v100")]
            if let super::Comm::Nccl(nccl) = self.comm.as_ref() {
                if let Some(out) = nccl
                    .v100_push()
                    .map(|push| push.all_reduce_to(xs, dtype))
                    .transpose()?
                    .flatten()
                {
                    return if out.dtype() == dtype {
                        Ok(out)
                    } else {
                        out.to_dtype(dtype)
                    };
                }
            }
            let out = xs.apply_op1_no_bwd(self)?;
            if out.dtype() == dtype {
                Ok(out)
            } else {
                out.to_dtype(dtype)
            }
        }
    }

    impl CustomOp1 for SumAllReduce {
        fn name(&self) -> &'static str {
            "SumAllReduce"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("SumAllReduce is never used on cpu")
        }

        fn cuda_fwd(
            &self,
            s: &candle_core::CudaStorage,
            l: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use cudarc::nccl::ReduceOp;
            use half::{bf16, f16};

            let elem_count = l.shape().elem_count();
            let dev = s.device().clone();
            let (o1, o2) = l
                .contiguous_offsets()
                .ok_or_else(|| candle_core::Error::Msg("input has to be contiguous".into()))?;

            match self.comm.as_ref() {
                super::Comm::Nccl(nccl_comm) => {
                    let dst = match s.dtype() {
                        DType::BF16 => {
                            let s = s.as_cuda_slice::<bf16>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_reduce: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            tracing::debug!(
                                "NCCL all_reduce (BF16): rank={}, device={}, elem_count={}",
                                nccl_comm.rank(),
                                device_ordinal,
                                elem_count
                            );
                            let mut dst = unsafe { dev.alloc::<bf16>(elem_count) }?;
                            nccl_comm
                                .inner()
                                .all_reduce(&s, &mut dst, &ReduceOp::Sum)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::F16 => {
                            let s = s.as_cuda_slice::<f16>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_reduce: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            tracing::debug!(
                                "NCCL all_reduce (F16): rank={}, device={}, elem_count={}",
                                nccl_comm.rank(),
                                device_ordinal,
                                elem_count
                            );
                            let mut dst = unsafe { dev.alloc::<f16>(elem_count) }?;
                            nccl_comm
                                .inner()
                                .all_reduce(&s, &mut dst, &ReduceOp::Sum)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::F32 => {
                            let s = s.as_cuda_slice::<f32>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_reduce: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            tracing::debug!(
                                "NCCL all_reduce (F32): rank={}, device={}, elem_count={}",
                                nccl_comm.rank(),
                                device_ordinal,
                                elem_count
                            );
                            let mut dst = unsafe { dev.alloc::<f32>(elem_count) }?;
                            nccl_comm
                                .inner()
                                .all_reduce(&s, &mut dst, &ReduceOp::Sum)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        dtype => candle_core::bail!("unsupported dtype {dtype:?}"),
                    };
                    Ok((dst, l.shape().clone()))
                }
                _ => candle_core::bail!("SumAllReduce requires NCCL backend"),
            }
        }
    }

    #[cfg(feature = "v100")]
    const P2P_RS_MAX_BYTES: usize = 64 * 1024 * 1024;
    #[cfg(feature = "v100")]
    const P2P_RS_PACK_BYTES: usize = 16;
    #[cfg(feature = "v100")]
    const P2P_RS_WORLD_2: usize = 2;
    #[cfg(feature = "v100")]
    const P2P_RS_WORLD_4: usize = 4;
    #[cfg(feature = "v100")]
    const P2P_RS_WORLD_8: usize = 8;

    /// Sum over the ranks of f16/f32 `[world * rows, cols]`, keeping each rank's `[rows, cols]` share.
    #[cfg(feature = "v100")]
    #[derive(Clone, Debug)]
    pub struct SumReduceScatter {
        comm: Arc<super::Comm>,
    }

    #[cfg(feature = "v100")]
    impl SumReduceScatter {
        pub fn new(comm: &Arc<super::Comm>) -> Self {
            Self { comm: comm.clone() }
        }

        pub fn reduce_scatter(&self, xs: &Tensor) -> Result<Tensor> {
            xs.apply_op1_no_bwd(self)
        }

        pub fn p2p_scatter_ptr(&self, total_bytes: usize) -> Option<u64> {
            if !crate::v100::enabled() {
                return None;
            }
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                return None;
            };
            let world = nccl_comm.world_size();
            if !(world == P2P_RS_WORLD_2 || world == P2P_RS_WORLD_4 || world == P2P_RS_WORLD_8)
                || total_bytes == 0
                || total_bytes > P2P_RS_MAX_BYTES
                || !total_bytes.is_multiple_of(world * P2P_RS_PACK_BYTES)
            {
                return None;
            }
            nccl_comm.v100_push()?.p2p_large_scatter_ptr()
        }

        /// Safety: caller must have populated `p2p_scatter_ptr(total_rows * cols * 2)` on `device`'s stream.
        pub unsafe fn reduce_scatter_from_scatter_f16(
            &self,
            total_rows: usize,
            cols: usize,
            device: &candle_core::Device,
        ) -> Result<Option<Tensor>> {
            use candle_core::cuda::cudarc::driver::DevicePtr;
            use candle_core::Storage;
            use half::f16;

            let Some(total_bytes) = total_rows
                .checked_mul(cols)
                .and_then(|e| e.checked_mul(std::mem::size_of::<f16>()))
            else {
                return Ok(None);
            };
            let Some(src_ptr) = self.p2p_scatter_ptr(total_bytes) else {
                return Ok(None);
            };
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                return Ok(None);
            };
            let world = nccl_comm.world_size();
            if total_rows == 0 || !total_rows.is_multiple_of(world) || cols == 0 {
                return Ok(None);
            }
            let Some(push) = nccl_comm.v100_push() else {
                return Ok(None);
            };
            let candle_core::Device::Cuda(cuda_dev) = device else {
                return Ok(None);
            };
            let stream = cuda_dev.cuda_stream();
            if stream.context().ordinal() != nccl_comm.device_ordinal() {
                return Ok(None);
            }
            stream
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let local_rows = total_rows / world;
            let out = Tensor::empty((local_rows, cols), DType::F16, device)?;
            let dst_ptr = {
                let (st, lay) = out.storage_and_layout();
                let Storage::Cuda(cs) = &*st else {
                    return Ok(None);
                };
                let slice = cs.as_cuda_slice::<f16>()?;
                let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
                ptr
            };
            let ok =
                push.p2p_reduce_scatter_f16(src_ptr, dst_ptr, total_bytes, stream.cu_stream())?;
            if ok {
                crate::v100::gguf::runtime::retain_graph_tensors([&out])?;
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
    }

    #[cfg(feature = "v100")]
    impl CustomOp1 for SumReduceScatter {
        fn name(&self) -> &'static str {
            "SumReduceScatter"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("SumReduceScatter is never used on cpu")
        }

        fn cuda_fwd(
            &self,
            s: &candle_core::CudaStorage,
            l: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use cudarc::nccl::ReduceOp;
            use half::f16;

            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                candle_core::bail!("SumReduceScatter requires NCCL backend");
            };
            let world = nccl_comm.world_size();
            let mut dims = l.shape().dims().to_vec();
            if dims.is_empty() || dims[0] % world != 0 {
                candle_core::bail!("reduce-scatter needs a leading dim divisible by {world}");
            }
            dims[0] /= world;
            let out_shape = Shape::from(dims);
            let (o1, o2) = l
                .contiguous_offsets()
                .ok_or_else(|| candle_core::Error::Msg("input has to be contiguous".into()))?;
            let dev = s.device().clone();
            let dst = match s.dtype() {
                DType::F16 => {
                    let src = s.as_cuda_slice::<f16>()?.slice(o1..o2);
                    let mut dst = unsafe { dev.alloc::<f16>(out_shape.elem_count()) }?;
                    #[cfg(feature = "v100")]
                    let used_p2p = if (world == P2P_RS_WORLD_2
                        || world == P2P_RS_WORLD_4
                        || world == P2P_RS_WORLD_8)
                        && o2 > o1
                        && crate::v100::enabled()
                    {
                        if let Some(push) = nccl_comm.v100_push() {
                            use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};
                            let stream = dev.cuda_stream();
                            let (src_ptr, _sg) = src.device_ptr(&stream);
                            let (dst_ptr, _dg) = dst.device_ptr_mut(&stream);
                            unsafe {
                                push.p2p_reduce_scatter_f16(
                                    src_ptr,
                                    dst_ptr,
                                    (o2 - o1) * std::mem::size_of::<f16>(),
                                    stream.cu_stream(),
                                )?
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    #[cfg(not(feature = "v100"))]
                    let used_p2p = false;
                    if !used_p2p {
                        nccl_comm
                            .inner()
                            .reduce_scatter(&src, &mut dst, &ReduceOp::Sum)
                            .map_err(candle_core::Error::debug)?;
                    }
                    candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                }
                DType::F32 => {
                    let src = s.as_cuda_slice::<f32>()?.slice(o1..o2);
                    let mut dst = unsafe { dev.alloc::<f32>(out_shape.elem_count()) }?;
                    nccl_comm
                        .inner()
                        .reduce_scatter(&src, &mut dst, &ReduceOp::Sum)
                        .map_err(candle_core::Error::debug)?;
                    candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                }
                dtype => candle_core::bail!("unsupported reduce-scatter dtype {dtype:?}"),
            };
            Ok((dst, out_shape))
        }
    }

    const ALL_GATHER_CAT_MIN_ROWS: usize = 64;
    #[cfg(feature = "v100")]
    const DUAL_ISLAND_WORLD: usize = 8;
    #[cfg(feature = "v100")]
    const ISLAND_RANKS: usize = 4;
    #[cfg(feature = "v100")]
    const DUAL_ISLAND_MIN_LOCAL_ELEMS: usize = 512;

    #[cfg(feature = "v100")]
    macro_rules! bind_island_views {
        ($slice:expr, $rank:expr, $count:expr, $part:ident, $self_peers:ident, $remote_peers:ident) => {
            let (first_half, second_half) = $slice.split_at_mut(ISLAND_RANKS * ($count));
            let (mut self_half, mut remote_half) = if ($rank) < ISLAND_RANKS {
                (first_half, second_half)
            } else {
                (second_half, first_half)
            };
            let (s0, mut s_rest1) = self_half.split_at_mut($count);
            let (s1, mut s_rest2) = s_rest1.split_at_mut($count);
            let (s2, s3) = s_rest2.split_at_mut($count);
            let (r0, mut r_rest1) = remote_half.split_at_mut($count);
            let (r1, mut r_rest2) = r_rest1.split_at_mut($count);
            let (r2, r3) = r_rest2.split_at_mut($count);
            let island_idx = ($rank) & 3;
            let mut $self_peers = [Some(s0), Some(s1), Some(s2), Some(s3)];
            $self_peers[island_idx] = None;
            let mut $remote_peers = [Some(r0), Some(r1), Some(r2), Some(r3)];
            let mut $part = $remote_peers[island_idx].take().unwrap();
        };
    }

    #[cfg(feature = "v100")]
    fn all_gather_dual_island_1<T>(
        dev: &candle_core::cuda::CudaDevice,
        nccl_comm: &super::nccl::NcclComm,
        src: &candle_core::cuda::cudarc::driver::CudaView<'_, T>,
        dst: &mut candle_core::cuda::cudarc::driver::CudaSlice<T>,
        count: usize,
    ) -> Result<()>
    where
        T: candle_core::cuda_backend::CudaDType + candle_core::cuda::cudarc::nccl::NcclType,
    {
        let rank = nccl_comm.rank();
        let island_base = rank & !3;
        let partner = rank ^ 4;
        dev.memcpy_dtod(src, &mut dst.slice_mut(rank * count..(rank + 1) * count))?;
        bind_island_views!(dst, rank, count, part, self_peers, remote_peers);
        {
            let mut group = nccl_comm.inner().group();
            group
                .send(src.slice(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
            group
                .recv(part.slice_mut(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
        }
        {
            let mut group = nccl_comm.inner().group();
            for (i, (s_opt, r_opt)) in self_peers
                .iter_mut()
                .zip(remote_peers.iter_mut())
                .enumerate()
            {
                if let (Some(s_dst), Some(r_dst)) = (s_opt, r_opt) {
                    let peer = island_base + i;
                    group
                        .send(src.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(s_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .send(part.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(r_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn all_gather_dual_island_2<T>(
        dev: &candle_core::cuda::CudaDevice,
        nccl_comm: &super::nccl::NcclComm,
        src_a: &candle_core::cuda::cudarc::driver::CudaView<'_, T>,
        dst_a: &mut candle_core::cuda::cudarc::driver::CudaSlice<T>,
        count_a: usize,
        src_b: &candle_core::cuda::cudarc::driver::CudaView<'_, T>,
        dst_b: &mut candle_core::cuda::cudarc::driver::CudaSlice<T>,
        count_b: usize,
    ) -> Result<()>
    where
        T: candle_core::cuda_backend::CudaDType + candle_core::cuda::cudarc::nccl::NcclType,
    {
        let rank = nccl_comm.rank();
        let island_base = rank & !3;
        let partner = rank ^ 4;
        dev.memcpy_dtod(
            src_a,
            &mut dst_a.slice_mut(rank * count_a..(rank + 1) * count_a),
        )?;
        dev.memcpy_dtod(
            src_b,
            &mut dst_b.slice_mut(rank * count_b..(rank + 1) * count_b),
        )?;
        bind_island_views!(dst_a, rank, count_a, part_a, self_a, remote_a);
        bind_island_views!(dst_b, rank, count_b, part_b, self_b, remote_b);
        {
            let mut group = nccl_comm.inner().group();
            group
                .send(src_a.slice(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
            group
                .recv(part_a.slice_mut(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
            group
                .send(src_b.slice(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
            group
                .recv(part_b.slice_mut(..), partner as i32)
                .map_err(candle_core::Error::debug)?;
        }
        {
            let mut group = nccl_comm.inner().group();
            for (i, (((sa_opt, ra_opt), sb_opt), rb_opt)) in self_a
                .iter_mut()
                .zip(remote_a.iter_mut())
                .zip(self_b.iter_mut())
                .zip(remote_b.iter_mut())
                .enumerate()
            {
                if let (Some(sa_dst), Some(ra_dst), Some(sb_dst), Some(rb_dst)) =
                    (sa_opt, ra_opt, sb_opt, rb_opt)
                {
                    let peer = island_base + i;
                    group
                        .send(src_a.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(sa_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .send(part_a.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(ra_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .send(src_b.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(sb_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .send(part_b.slice(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(rb_dst.slice_mut(..), peer as i32)
                        .map_err(candle_core::Error::debug)?;
                }
            }
        }
        Ok(())
    }

    #[derive(Clone, Debug)]
    pub struct AllGather {
        comm: Arc<super::Comm>,
        dim: usize,
    }

    impl AllGather {
        pub fn new(comm: &Arc<super::Comm>, dim: usize) -> Self {
            Self {
                comm: comm.clone(),
                dim,
            }
        }
    }

    impl AllGather {
        pub fn all_gather(&self, xs: &Tensor) -> Result<Tensor> {
            let dims = xs.dims().to_vec();
            let mut out = dims.clone();
            out[self.dim] *= self.comm.world_size();
            // NCCL lays the ranks' buffers end to end, a new leading axis that only lines up with `dim` when every
            // axis before it has extent 1.
            let stacked = xs.contiguous()?.apply_op1_no_bwd(self)?;
            if dims[..self.dim].iter().all(|&d| d == 1) {
                return stacked.reshape(out);
            }
            #[cfg(feature = "v100")]
            if self.dim == 1 && dims.len() == 2 {
                let [rows, cols] = [dims[0], dims[1]];
                let world = self.comm.world_size();
                if let Some(transposed) =
                    crate::v100::transpose_wrc_16b(&stacked, world, rows, cols)?
                {
                    return Ok(transposed);
                }
            }
            if self.dim == 1 && dims.len() == 2 && dims[0] > ALL_GATHER_CAT_MIN_ROWS {
                let [rows, cols] = [dims[0], dims[1]];
                let world = self.comm.world_size();
                let parts = (0..world)
                    .map(|rank| stacked.narrow(0, rank, 1)?.reshape((rows, cols)))
                    .collect::<Result<Vec<_>>>()?;
                return Tensor::cat(&parts, 1);
            }
            let mut order = (1..=self.dim).collect::<Vec<_>>();
            order.push(0);
            order.extend(self.dim + 1..=dims.len());
            stacked.permute(order)?.contiguous()?.reshape(out)
        }

        pub fn all_gather_local_rows(
            &self,
            packet: &Tensor,
            packet_offset: usize,
            local_rows: usize,
        ) -> Result<Tensor> {
            use half::f16;

            let world = self.comm.world_size();
            if world == 1 {
                return packet.narrow(0, packet_offset, local_rows);
            }
            let &[total_rows, cols] = packet.dims() else {
                candle_core::bail!("all_gather_local_rows expects a 2D packet");
            };
            let packet_rows = total_rows / world;
            if self.dim != 1 || total_rows != packet_rows * world || packet.dtype() != DType::F16 {
                return self.all_gather(packet)?.narrow(
                    0,
                    self.comm.rank() * packet_rows + packet_offset,
                    local_rows,
                );
            }
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                candle_core::bail!("AllGather requires NCCL backend");
            };
            let packet = packet.contiguous()?;
            let count = packet_rows * cols;
            let rank = nccl_comm.rank();
            let dev = packet.device().as_cuda_device()?;
            #[cfg(feature = "v100")]
            if let Some(gathered) = self.all_gather_local_rows_tp8(
                nccl_comm,
                &packet,
                packet_rows,
                packet_offset,
                local_rows,
                cols,
            )? {
                return Ok(gathered);
            }
            if count > 0 {
                let mut received = (0..world)
                    .map(|peer| {
                        (peer != rank)
                            .then(|| unsafe { dev.alloc::<f16>(count) })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                {
                    let (storage, layout) = packet.storage_and_layout();
                    let candle_core::Storage::Cuda(storage) = &*storage else {
                        unreachable!();
                    };
                    let (offset, _) = layout.contiguous_offsets().unwrap();
                    let storage = storage.as_cuda_slice::<f16>()?;
                    let mut group = nccl_comm.inner().group();
                    for (peer, recv) in received.iter_mut().enumerate() {
                        if let Some(recv) = recv {
                            let begin = offset + peer * count;
                            group
                                .send(storage.slice(begin..begin + count), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                            group
                                .recv(recv.slice_mut(..), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                        }
                    }
                }
                if local_rows == 0 {
                    return Tensor::zeros((0, cols * world), DType::F16, packet.device());
                }
                let own = packet.narrow(0, rank * packet_rows, packet_rows)?;
                #[cfg(feature = "v100")]
                if let Some(gathered) = crate::v100::gather_peers_wrc_16b(
                    &own,
                    &received,
                    world,
                    local_rows,
                    packet_offset,
                    cols,
                )? {
                    return Ok(gathered);
                }
                let parts = received
                    .into_iter()
                    .map(|source| {
                        let contribution = match source {
                            Some(data) => Tensor::from((
                                candle_core::Storage::Cuda(
                                    candle_core::CudaStorage::wrap_cuda_slice(data, dev.clone()),
                                ),
                                Shape::from((packet_rows, cols)),
                            )),
                            None => own.clone(),
                        };
                        contribution.narrow(0, packet_offset, local_rows)
                    })
                    .collect::<Result<Vec<_>>>()?;
                return Tensor::cat(&parts, 1);
            }
            Tensor::zeros((0, cols * world), DType::F16, packet.device())
        }

        pub fn all_gather_dim0_triple(
            &self,
            a: &Tensor,
            b: &Tensor,
            c: &Tensor,
        ) -> Result<(Tensor, Tensor, Tensor)> {
            use half::f16;

            let world = self.comm.world_size();
            if world == 1
                || self.dim != 0
                || a.dtype() != DType::F16
                || b.dtype() != DType::U32
                || c.dtype() != DType::F32
            {
                return Ok((
                    self.all_gather(a)?,
                    self.all_gather(b)?,
                    self.all_gather(c)?,
                ));
            }
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                return Ok((
                    self.all_gather(a)?,
                    self.all_gather(b)?,
                    self.all_gather(c)?,
                ));
            };
            let a = a.contiguous()?;
            let b = b.contiguous()?;
            let c = c.contiguous()?;
            let mut shape_a = a.dims().to_vec();
            let mut shape_b = b.dims().to_vec();
            let mut shape_c = c.dims().to_vec();
            shape_a[0] *= world;
            shape_b[0] *= world;
            shape_c[0] *= world;
            let count_a = shape_a.iter().product::<usize>();
            let count_b = shape_b.iter().product::<usize>();
            let count_c = shape_c.iter().product::<usize>();
            if count_a == 0 || count_b == 0 || count_c == 0 {
                return Ok((
                    self.all_gather(&a)?,
                    self.all_gather(&b)?,
                    self.all_gather(&c)?,
                ));
            }
            let dev = a.device().as_cuda_device()?;
            let mut dst_a = unsafe { dev.alloc::<f16>(count_a)? };
            let mut dst_b = unsafe { dev.alloc::<u32>(count_b)? };
            let mut dst_c = unsafe { dev.alloc::<f32>(count_c)? };
            {
                let (sa, la) = a.storage_and_layout();
                let (sb, lb) = b.storage_and_layout();
                let (sc, lc) = c.storage_and_layout();
                let (
                    candle_core::Storage::Cuda(sa),
                    candle_core::Storage::Cuda(sb),
                    candle_core::Storage::Cuda(sc),
                ) = (&*sa, &*sb, &*sc)
                else {
                    unreachable!();
                };
                let (oa1, oa2) = la.contiguous_offsets().unwrap();
                let (ob1, ob2) = lb.contiguous_offsets().unwrap();
                let (oc1, oc2) = lc.contiguous_offsets().unwrap();
                let sa = sa.as_cuda_slice::<f16>()?;
                let sb = sb.as_cuda_slice::<u32>()?;
                let sc = sc.as_cuda_slice::<f32>()?;
                let src_a = sa.slice(oa1..oa2);
                let src_b = sb.slice(ob1..ob2);
                let src_c = sc.slice(oc1..oc2);
                #[cfg(feature = "v100")]
                let used_dual_island = if world == DUAL_ISLAND_WORLD
                    && (oa2 - oa1) >= DUAL_ISLAND_MIN_LOCAL_ELEMS
                    && crate::v100::enabled()
                    && nccl_comm.supports_dual_island_all_gather()
                {
                    let rank = nccl_comm.rank();
                    let island_base = rank & !3;
                    let partner = rank ^ 4;
                    let la_cnt = oa2 - oa1;
                    let lb_cnt = ob2 - ob1;
                    let lc_cnt = oc2 - oc1;
                    dev.memcpy_dtod(
                        &src_a,
                        &mut dst_a.slice_mut(rank * la_cnt..(rank + 1) * la_cnt),
                    )?;
                    dev.memcpy_dtod(
                        &src_b,
                        &mut dst_b.slice_mut(rank * lb_cnt..(rank + 1) * lb_cnt),
                    )?;
                    dev.memcpy_dtod(
                        &src_c,
                        &mut dst_c.slice_mut(rank * lc_cnt..(rank + 1) * lc_cnt),
                    )?;
                    bind_island_views!(dst_a, rank, la_cnt, part_a, self_a, remote_a);
                    bind_island_views!(dst_b, rank, lb_cnt, part_b, self_b, remote_b);
                    bind_island_views!(dst_c, rank, lc_cnt, part_c, self_c, remote_c);
                    {
                        let mut group = nccl_comm.inner().group();
                        group
                            .send(src_a.slice(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(part_a.slice_mut(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .send(src_b.slice(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(part_b.slice_mut(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .send(src_c.slice(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(part_c.slice_mut(..), partner as i32)
                            .map_err(candle_core::Error::debug)?;
                    }
                    {
                        let mut group = nccl_comm.inner().group();
                        for (i, (((((sa_o, ra_o), sb_o), rb_o), sc_o), rc_o)) in self_a
                            .iter_mut()
                            .zip(remote_a.iter_mut())
                            .zip(self_b.iter_mut())
                            .zip(remote_b.iter_mut())
                            .zip(self_c.iter_mut())
                            .zip(remote_c.iter_mut())
                            .enumerate()
                        {
                            if let (
                                Some(sa_d),
                                Some(ra_d),
                                Some(sb_d),
                                Some(rb_d),
                                Some(sc_d),
                                Some(rc_d),
                            ) = (sa_o, ra_o, sb_o, rb_o, sc_o, rc_o)
                            {
                                let peer = island_base + i;
                                group
                                    .send(src_a.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(sa_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .send(part_a.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(ra_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .send(src_b.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(sb_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .send(part_b.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(rb_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .send(src_c.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(sc_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .send(part_c.slice(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                                group
                                    .recv(rc_d.slice_mut(..), peer as i32)
                                    .map_err(candle_core::Error::debug)?;
                            }
                        }
                    }
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "v100"))]
                let used_dual_island = false;
                if !used_dual_island {
                    let mut group = nccl_comm.inner().group();
                    group
                        .all_gather(src_a, dst_a.slice_mut(..))
                        .map_err(candle_core::Error::debug)?;
                    group
                        .all_gather(src_b, dst_b.slice_mut(..))
                        .map_err(candle_core::Error::debug)?;
                    group
                        .all_gather(src_c, dst_c.slice_mut(..))
                        .map_err(candle_core::Error::debug)?;
                }
            }
            let out_a = Tensor::from((
                candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                    dst_a,
                    dev.clone(),
                )),
                Shape::from(shape_a),
            ));
            let out_b = Tensor::from((
                candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                    dst_b,
                    dev.clone(),
                )),
                Shape::from(shape_b),
            ));
            let out_c = Tensor::from((
                candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                    dst_c,
                    dev.clone(),
                )),
                Shape::from(shape_c),
            ));
            Ok((out_a, out_b, out_c))
        }

        #[cfg(feature = "v100")]
        fn all_gather_local_rows_tp8(
            &self,
            nccl_comm: &super::nccl::NcclComm,
            packet: &Tensor,
            packet_rows: usize,
            packet_offset: usize,
            local_rows: usize,
            cols: usize,
        ) -> Result<Option<Tensor>> {
            use candle_core::cuda::cudarc::driver::DevicePtr;
            use half::f16;

            let world = nccl_comm.world_size();
            let count = packet_rows * cols;
            if world != DUAL_ISLAND_WORLD
                || count == 0
                || (cols * std::mem::size_of::<f16>()) % 16 != 0
                || !crate::v100::enabled()
                || !nccl_comm.supports_dual_island_all_gather()
            {
                return Ok(None);
            }
            let dev = packet.device().as_cuda_device()?;
            let rank = nccl_comm.rank();
            let island_base = rank & !3;
            let island_idx = rank & 3;
            let partner = rank ^ 4;
            let packet_base_ptr = crate::v100::device_ptr::<f16>(packet)?;
            let count_bytes = (count * std::mem::size_of::<f16>()) as u64;
            let mut recv_self = (0..ISLAND_RANKS)
                .map(|i| {
                    (i != island_idx)
                        .then(|| unsafe { dev.alloc::<f16>(count) })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let mut send_remote_pack = unsafe { dev.alloc::<f16>(ISLAND_RANKS * count)? };
            let mut recv_remote_pack = unsafe { dev.alloc::<f16>(ISLAND_RANKS * count)? };
            {
                let (storage, layout) = packet.storage_and_layout();
                let candle_core::Storage::Cuda(storage) = &*storage else {
                    unreachable!();
                };
                let (offset, _) = layout.contiguous_offsets().unwrap();
                let storage = storage.as_cuda_slice::<f16>()?;
                let begin_own_part = offset + partner * count;
                dev.memcpy_dtod(
                    &storage.slice(begin_own_part..begin_own_part + count),
                    &mut send_remote_pack.slice_mut(island_idx * count..(island_idx + 1) * count),
                )?;
                {
                    let (p0, mut rest) = send_remote_pack.split_at_mut(count);
                    let (p1, mut rest) = rest.split_at_mut(count);
                    let (p2, p3) = rest.split_at_mut(count);
                    let mut recv_part = [p0, p1, p2, p3];
                    let mut group = nccl_comm.inner().group();
                    for (i, (r_self, r_part)) in
                        recv_self.iter_mut().zip(recv_part.iter_mut()).enumerate()
                    {
                        if let Some(r_self) = r_self {
                            let peer = island_base + i;
                            let peer_partner = peer ^ 4;
                            let begin_self = offset + peer * count;
                            let begin_part = offset + peer_partner * count;
                            group
                                .send(storage.slice(begin_self..begin_self + count), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                            group
                                .recv(r_self.slice_mut(..), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                            group
                                .send(storage.slice(begin_part..begin_part + count), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                            group
                                .recv(r_part.slice_mut(..), peer as i32)
                                .map_err(candle_core::Error::debug)?;
                        }
                    }
                }
                {
                    let mut group = nccl_comm.inner().group();
                    group
                        .send(send_remote_pack.slice(..), partner as i32)
                        .map_err(candle_core::Error::debug)?;
                    group
                        .recv(recv_remote_pack.slice_mut(..), partner as i32)
                        .map_err(candle_core::Error::debug)?;
                }
            }
            drop(send_remote_pack);
            if local_rows == 0 {
                return Tensor::zeros((0, cols * world), DType::F16, packet.device()).map(Some);
            }
            let recv_remote_base_ptr = {
                let (ptr, _guard) = recv_remote_pack.device_ptr(recv_remote_pack.stream());
                ptr
            };
            let mut ptrs = [0u64; DUAL_ISLAND_WORLD];
            for w in 0..DUAL_ISLAND_WORLD {
                let i = w & 3;
                ptrs[w] = if (w & !3) == island_base {
                    match &recv_self[i] {
                        Some(s) => {
                            let (ptr, _guard) = s.device_ptr(s.stream());
                            ptr
                        }
                        None => packet_base_ptr + (rank as u64) * count_bytes,
                    }
                } else {
                    recv_remote_base_ptr + (i as u64) * count_bytes
                };
            }
            crate::v100::gather_peers_wrc_16b_ptrs::<f16>(
                packet,
                &ptrs,
                local_rows,
                packet_offset,
                cols,
            )
        }

        pub fn all_gather_dim1_pair(&self, a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
            use half::f16;

            let world = self.comm.world_size();
            if world == 1
                || self.dim != 1
                || a.dtype() != DType::F16
                || b.dtype() != DType::F16
                || a.dims().len() != 2
                || b.dims().len() != 2
            {
                return Ok((self.all_gather(a)?, self.all_gather(b)?));
            }
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                return Ok((self.all_gather(a)?, self.all_gather(b)?));
            };
            let (rows_a, cols) = a.dims2()?;
            let (rows_b, cols_b) = b.dims2()?;
            if cols != cols_b || rows_a == 0 || rows_b == 0 || cols == 0 {
                return Ok((self.all_gather(a)?, self.all_gather(b)?));
            }
            let a = a.contiguous()?;
            let b = b.contiguous()?;
            let count_a = rows_a * cols;
            let count_b = rows_b * cols;
            let dev = a.device().as_cuda_device()?;
            let mut dst_a = unsafe { dev.alloc::<f16>(world * count_a)? };
            let mut dst_b = unsafe { dev.alloc::<f16>(world * count_b)? };
            {
                let (sa, la) = a.storage_and_layout();
                let (sb, lb) = b.storage_and_layout();
                let (candle_core::Storage::Cuda(sa), candle_core::Storage::Cuda(sb)) = (&*sa, &*sb)
                else {
                    unreachable!();
                };
                let (oa1, oa2) = la.contiguous_offsets().unwrap();
                let (ob1, ob2) = lb.contiguous_offsets().unwrap();
                let sa = sa.as_cuda_slice::<f16>()?;
                let sb = sb.as_cuda_slice::<f16>()?;
                let src_a = sa.slice(oa1..oa2);
                let src_b = sb.slice(ob1..ob2);
                #[cfg(feature = "v100")]
                let used_dual_island = if world == DUAL_ISLAND_WORLD
                    && count_a >= DUAL_ISLAND_MIN_LOCAL_ELEMS
                    && crate::v100::enabled()
                    && nccl_comm.supports_dual_island_all_gather()
                {
                    all_gather_dual_island_2(
                        &dev, nccl_comm, &src_a, &mut dst_a, count_a, &src_b, &mut dst_b, count_b,
                    )?;
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "v100"))]
                let used_dual_island = false;
                if !used_dual_island {
                    let mut group = nccl_comm.inner().group();
                    group
                        .all_gather(src_a, dst_a.slice_mut(..))
                        .map_err(candle_core::Error::debug)?;
                    group
                        .all_gather(src_b, dst_b.slice_mut(..))
                        .map_err(candle_core::Error::debug)?;
                }
            }
            let stacked_a = Tensor::from((
                candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                    dst_a,
                    dev.clone(),
                )),
                Shape::from((world, rows_a, cols)),
            ));
            let stacked_b = Tensor::from((
                candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                    dst_b,
                    dev.clone(),
                )),
                Shape::from((world, rows_b, cols)),
            ));
            #[cfg(feature = "v100")]
            if let (Some(ta), Some(tb)) = (
                crate::v100::transpose_wrc_16b(&stacked_a, world, rows_a, cols)?,
                crate::v100::transpose_wrc_16b(&stacked_b, world, rows_b, cols)?,
            ) {
                return Ok((ta, tb));
            }
            Ok((
                stacked_a
                    .permute((1, 0, 2))?
                    .contiguous()?
                    .reshape((rows_a, world * cols))?,
                stacked_b
                    .permute((1, 0, 2))?
                    .contiguous()?
                    .reshape((rows_b, world * cols))?,
            ))
        }

        pub fn all_gather_dim0_pair(&self, a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
            use half::f16;

            let world = self.comm.world_size();
            if world == 1 || self.dim != 0 || a.dtype() != b.dtype() {
                return Ok((self.all_gather(a)?, self.all_gather(b)?));
            }
            let super::Comm::Nccl(nccl_comm) = self.comm.as_ref() else {
                return Ok((self.all_gather(a)?, self.all_gather(b)?));
            };
            let a = a.contiguous()?;
            let b = b.contiguous()?;
            let mut shape_a = a.dims().to_vec();
            let mut shape_b = b.dims().to_vec();
            shape_a[0] *= world;
            shape_b[0] *= world;
            let count_a = shape_a.iter().product::<usize>();
            let count_b = shape_b.iter().product::<usize>();
            if count_a == 0 || count_b == 0 {
                return Ok((self.all_gather(&a)?, self.all_gather(&b)?));
            }
            let dev = a.device().as_cuda_device()?;
            match a.dtype() {
                DType::F16 => {
                    let mut dst_a = unsafe { dev.alloc::<f16>(count_a)? };
                    let mut dst_b = unsafe { dev.alloc::<f16>(count_b)? };
                    {
                        let (sa, la) = a.storage_and_layout();
                        let (sb, lb) = b.storage_and_layout();
                        let (candle_core::Storage::Cuda(sa), candle_core::Storage::Cuda(sb)) =
                            (&*sa, &*sb)
                        else {
                            unreachable!();
                        };
                        let (oa1, oa2) = la.contiguous_offsets().unwrap();
                        let (ob1, ob2) = lb.contiguous_offsets().unwrap();
                        let sa = sa.as_cuda_slice::<f16>()?;
                        let sb = sb.as_cuda_slice::<f16>()?;
                        let src_a = sa.slice(oa1..oa2);
                        let src_b = sb.slice(ob1..ob2);
                        #[cfg(feature = "v100")]
                        let used_dual_island = if world == DUAL_ISLAND_WORLD
                            && (oa2 - oa1) >= DUAL_ISLAND_MIN_LOCAL_ELEMS
                            && crate::v100::enabled()
                            && nccl_comm.supports_dual_island_all_gather()
                        {
                            all_gather_dual_island_2(
                                &dev,
                                nccl_comm,
                                &src_a,
                                &mut dst_a,
                                oa2 - oa1,
                                &src_b,
                                &mut dst_b,
                                ob2 - ob1,
                            )?;
                            true
                        } else {
                            false
                        };
                        #[cfg(not(feature = "v100"))]
                        let used_dual_island = false;
                        if !used_dual_island {
                            let mut group = nccl_comm.inner().group();
                            group
                                .all_gather(src_a, dst_a.slice_mut(..))
                                .map_err(candle_core::Error::debug)?;
                            group
                                .all_gather(src_b, dst_b.slice_mut(..))
                                .map_err(candle_core::Error::debug)?;
                        }
                    }
                    Ok((
                        Tensor::from((
                            candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                                dst_a,
                                dev.clone(),
                            )),
                            Shape::from(shape_a),
                        )),
                        Tensor::from((
                            candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                                dst_b,
                                dev.clone(),
                            )),
                            Shape::from(shape_b),
                        )),
                    ))
                }
                DType::F32 => {
                    let mut dst_a = unsafe { dev.alloc::<f32>(count_a)? };
                    let mut dst_b = unsafe { dev.alloc::<f32>(count_b)? };
                    {
                        let (sa, la) = a.storage_and_layout();
                        let (sb, lb) = b.storage_and_layout();
                        let (candle_core::Storage::Cuda(sa), candle_core::Storage::Cuda(sb)) =
                            (&*sa, &*sb)
                        else {
                            unreachable!();
                        };
                        let (oa1, oa2) = la.contiguous_offsets().unwrap();
                        let (ob1, ob2) = lb.contiguous_offsets().unwrap();
                        let sa = sa.as_cuda_slice::<f32>()?;
                        let sb = sb.as_cuda_slice::<f32>()?;
                        let src_a = sa.slice(oa1..oa2);
                        let src_b = sb.slice(ob1..ob2);
                        #[cfg(feature = "v100")]
                        let used_dual_island = if world == DUAL_ISLAND_WORLD
                            && (oa2 - oa1) >= DUAL_ISLAND_MIN_LOCAL_ELEMS
                            && crate::v100::enabled()
                            && nccl_comm.supports_dual_island_all_gather()
                        {
                            all_gather_dual_island_2(
                                &dev,
                                nccl_comm,
                                &src_a,
                                &mut dst_a,
                                oa2 - oa1,
                                &src_b,
                                &mut dst_b,
                                ob2 - ob1,
                            )?;
                            true
                        } else {
                            false
                        };
                        #[cfg(not(feature = "v100"))]
                        let used_dual_island = false;
                        if !used_dual_island {
                            let mut group = nccl_comm.inner().group();
                            group
                                .all_gather(src_a, dst_a.slice_mut(..))
                                .map_err(candle_core::Error::debug)?;
                            group
                                .all_gather(src_b, dst_b.slice_mut(..))
                                .map_err(candle_core::Error::debug)?;
                        }
                    }
                    Ok((
                        Tensor::from((
                            candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                                dst_a,
                                dev.clone(),
                            )),
                            Shape::from(shape_a),
                        )),
                        Tensor::from((
                            candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                                dst_b,
                                dev.clone(),
                            )),
                            Shape::from(shape_b),
                        )),
                    ))
                }
                _ => Ok((self.all_gather(&a)?, self.all_gather(&b)?)),
            }
        }
    }

    impl CustomOp1 for AllGather {
        fn name(&self) -> &'static str {
            "AllGather"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("AllGather is never used on cpu")
        }

        fn cuda_fwd(
            &self,
            s: &candle_core::CudaStorage,
            l: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use half::{bf16, f16};

            let world = self.comm.world_size();
            let mut out_shape = vec![world];
            out_shape.extend_from_slice(l.shape().dims());
            let out_shape = Shape::from(out_shape);

            let elem_count = out_shape.elem_count();
            let dev = s.device().clone();
            let (o1, o2) = l
                .contiguous_offsets()
                .ok_or_else(|| candle_core::Error::Msg("input has to be contiguous".into()))?;
            let local_count = o2 - o1;
            match self.comm.as_ref() {
                super::Comm::Nccl(nccl_comm) => {
                    #[cfg(feature = "v100")]
                    let use_dual_island = world == DUAL_ISLAND_WORLD
                        && local_count >= DUAL_ISLAND_MIN_LOCAL_ELEMS
                        && crate::v100::enabled()
                        && nccl_comm.supports_dual_island_all_gather();
                    let dst = match s.dtype() {
                        DType::BF16 => {
                            let s = s.as_cuda_slice::<bf16>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_gather: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            let mut dst = unsafe { dev.alloc::<bf16>(elem_count) }?;
                            #[cfg(feature = "v100")]
                            if use_dual_island {
                                all_gather_dual_island_1(
                                    &dev,
                                    nccl_comm,
                                    &s,
                                    &mut dst,
                                    local_count,
                                )?;
                            } else {
                                nccl_comm
                                    .inner()
                                    .all_gather(&s, &mut dst)
                                    .map_err(candle_core::Error::debug)?;
                            }
                            #[cfg(not(feature = "v100"))]
                            nccl_comm
                                .inner()
                                .all_gather(&s, &mut dst)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::F16 => {
                            let s = s.as_cuda_slice::<f16>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_gather: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            let mut dst = unsafe { dev.alloc::<f16>(elem_count) }?;
                            #[cfg(feature = "v100")]
                            let used_p2p = if (world == P2P_RS_WORLD_2
                                || world == P2P_RS_WORLD_4
                                || world == P2P_RS_WORLD_8)
                                && local_count > 0
                                && crate::v100::enabled()
                            {
                                if let Some(push) = nccl_comm.v100_push() {
                                    use candle_core::cuda::cudarc::driver::{
                                        DevicePtr, DevicePtrMut,
                                    };
                                    let stream = dev.cuda_stream();
                                    let (src_ptr, _sg) = s.device_ptr(&stream);
                                    let (dst_ptr, _dg) = dst.device_ptr_mut(&stream);
                                    unsafe {
                                        push.p2p_all_gather_f16(
                                            src_ptr,
                                            dst_ptr,
                                            local_count * std::mem::size_of::<f16>(),
                                            stream.cu_stream(),
                                        )?
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            #[cfg(not(feature = "v100"))]
                            let used_p2p = false;
                            #[cfg(feature = "v100")]
                            if !used_p2p {
                                if use_dual_island {
                                    all_gather_dual_island_1(
                                        &dev,
                                        nccl_comm,
                                        &s,
                                        &mut dst,
                                        local_count,
                                    )?;
                                } else {
                                    nccl_comm
                                        .inner()
                                        .all_gather(&s, &mut dst)
                                        .map_err(candle_core::Error::debug)?;
                                }
                            }
                            #[cfg(not(feature = "v100"))]
                            let _ = used_p2p;
                            #[cfg(not(feature = "v100"))]
                            nccl_comm
                                .inner()
                                .all_gather(&s, &mut dst)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::F32 => {
                            let s = s.as_cuda_slice::<f32>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_gather: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            let mut dst = unsafe { dev.alloc::<f32>(elem_count) }?;
                            #[cfg(feature = "v100")]
                            if use_dual_island {
                                all_gather_dual_island_1(
                                    &dev,
                                    nccl_comm,
                                    &s,
                                    &mut dst,
                                    local_count,
                                )?;
                            } else {
                                nccl_comm
                                    .inner()
                                    .all_gather(&s, &mut dst)
                                    .map_err(candle_core::Error::debug)?;
                            }
                            #[cfg(not(feature = "v100"))]
                            nccl_comm
                                .inner()
                                .all_gather(&s, &mut dst)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::I32 => {
                            let s = s.as_cuda_slice::<i32>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_gather: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            let mut dst = unsafe { dev.alloc::<i32>(elem_count) }?;
                            #[cfg(feature = "v100")]
                            if use_dual_island {
                                all_gather_dual_island_1(
                                    &dev,
                                    nccl_comm,
                                    &s,
                                    &mut dst,
                                    local_count,
                                )?;
                            } else {
                                nccl_comm
                                    .inner()
                                    .all_gather(&s, &mut dst)
                                    .map_err(candle_core::Error::debug)?;
                            }
                            #[cfg(not(feature = "v100"))]
                            nccl_comm
                                .inner()
                                .all_gather(&s, &mut dst)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        DType::U32 => {
                            let s = s.as_cuda_slice::<u32>()?.slice(o1..o2);
                            if elem_count == 0 {
                                candle_core::bail!("NCCL all_gather: elem_count must be > 0");
                            }
                            let device_ordinal = dev.cuda_stream().context().ordinal();
                            if device_ordinal != nccl_comm.device_ordinal() {
                                candle_core::bail!(
                                    "NCCL device mismatch: tensor on device {} but NCCL expected device {}. \
                                     Ensure each rank uses the correct GPU.",
                                    device_ordinal,
                                    nccl_comm.device_ordinal()
                                );
                            }
                            let mut dst = unsafe { dev.alloc::<u32>(elem_count) }?;
                            #[cfg(feature = "v100")]
                            if use_dual_island {
                                all_gather_dual_island_1(
                                    &dev,
                                    nccl_comm,
                                    &s,
                                    &mut dst,
                                    local_count,
                                )?;
                            } else {
                                nccl_comm
                                    .inner()
                                    .all_gather(&s, &mut dst)
                                    .map_err(candle_core::Error::debug)?;
                            }
                            #[cfg(not(feature = "v100"))]
                            nccl_comm
                                .inner()
                                .all_gather(&s, &mut dst)
                                .map_err(candle_core::Error::debug)?;
                            candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
                        }
                        dtype => candle_core::bail!("unsupported dtype {dtype:?}"),
                    };
                    Ok((dst, out_shape))
                }
                _ => candle_core::bail!("AllGather requires NCCL backend"),
            }
        }
    }
}

// Ring operations
#[cfg(feature = "ring")]
mod ring_ops {
    use std::{
        collections::HashMap,
        sync::{Arc, Mutex, OnceLock},
        time::{Duration, Instant},
    };

    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Friendly aliases to tame type complexity.
    type SharedTcpStream = Arc<Mutex<TcpStream>>;
    type LeftRight = (SharedTcpStream, SharedTcpStream);

    use candle_core::{
        backend::BackendStorage, CpuStorage, Device, Result, Storage, Tensor, WithDType,
    };

    use super::RingConfig;

    // Lazily–initialized pair of TCP streams shared by every ring‑based collective op
    static LEFT_RIGHT_STREAMS: OnceLock<LeftRight> = OnceLock::new();

    fn get_ring_streams(config: &RingConfig) -> LeftRight {
        LEFT_RIGHT_STREAMS
            .get_or_init(|| {
                let cur_port = config.port;

                let right_ip = config.right_ip();
                let right_port = config.right_port;

                let left_listener =
                    TcpListener::bind(format!("0.0.0.0:{cur_port}")).expect("bind left");

                let start = Instant::now();
                // Connect to the right neighbor using the provided IP
                let right = loop {
                    match TcpStream::connect(format!("{}:{}", right_ip, right_port)) {
                        Ok(s) => break s,
                        Err(_) if start.elapsed() > Duration::from_secs(10) => {
                            panic!("Failed to connect to right node due to 10-second timeout");
                        }
                        Err(_) => continue,
                    }
                };

                // Accept connection from the left neighbour
                let (left, _) = left_listener.accept().expect("accept left neighbour");

                left.set_nodelay(true).unwrap();
                left.set_nonblocking(false).unwrap();
                right.set_nodelay(true).unwrap();
                right.set_nonblocking(false).unwrap();

                (Arc::new(Mutex::new(left)), Arc::new(Mutex::new(right)))
            })
            .clone()
    }

    #[derive(Clone, Debug)]
    pub struct SumAllReduce {
        left: SharedTcpStream,
        right: SharedTcpStream,
        buffers: Arc<Mutex<HashMap<usize, Vec<u8>>>>,
    }

    impl SumAllReduce {
        pub fn new(comm: &Arc<super::Comm>) -> Self {
            match &**comm {
                super::Comm::Ring(ring_comm) => {
                    let (left, right) = get_ring_streams(ring_comm.config());
                    Self {
                        left,
                        right,
                        buffers: Arc::new(Mutex::new(HashMap::new())),
                    }
                }
                _ => panic!("SumAllReduce requires Ring backend"),
            }
        }

        fn run<T: WithDType + Copy>(
            &self,
            x: &[T],
            dims: &[usize],
            device: &Device,
        ) -> Result<Tensor> {
            let nbytes = x.len() * std::mem::size_of_val(x);

            // --- ping‑pong to overlap latency ---------------------------------------
            // Clone the Arc references
            let right = self.right.clone();
            let left = self.left.clone();

            // View the local slice as bytes that can be written on the wire.
            let data_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, nbytes) };

            // Re‑use (or allocate) a receive buffer of identical size.
            let mut buffers_guard = self.buffers.lock().map_err(|e| {
                candle_core::Error::msg(format!("Failed to lock buffers mutex: {:?}", e))
            })?;
            let recv_buf = buffers_guard
                .entry(nbytes)
                .or_insert_with(|| vec![0u8; nbytes]);

            // Lock both sockets once to avoid per-call mutex overhead.
            let mut right_guard = right.lock().map_err(|e| {
                candle_core::Error::msg(format!("Failed to lock right stream mutex: {:?}", e))
            })?;
            let mut left_guard = left.lock().map_err(|e| {
                candle_core::Error::msg(format!("Failed to lock left stream mutex: {:?}", e))
            })?;

            // For the typical tensor size we see (~ 6 KiB) a single
            // write/read pair is faster than chunking because the extra
            // system‑call and loop overhead dominates.  Only fall back to the
            // chunked "ping‑pong" pipeline for larger transfers.
            if nbytes <= 8 * 1024 {
                // --- fast path: one shot ------------------------------------
                right_guard
                    .write_all(data_bytes)
                    .map_err(|e| candle_core::Error::msg(format!("write error: {:?}", e)))?;

                left_guard
                    .read_exact(recv_buf)
                    .map_err(|e| candle_core::Error::msg(format!("read error: {:?}", e)))?;
            } else {
                // --- slow path: chunked ping‑pong ---------------------------
                const CHUNK_SIZE: usize = 64 * 1024; // 64 KiB
                let mut offset = 0;

                while offset < nbytes {
                    let len = std::cmp::min(CHUNK_SIZE, nbytes - offset);

                    // send this chunk to the right neighbour
                    right_guard
                        .write_all(&data_bytes[offset..offset + len])
                        .map_err(|e| candle_core::Error::msg(format!("write error: {:?}", e)))?;

                    // receive the matching chunk from the left neighbour
                    left_guard
                        .read_exact(&mut recv_buf[offset..offset + len])
                        .map_err(|e| candle_core::Error::msg(format!("read error: {:?}", e)))?;

                    offset += len;
                }
            }

            drop(left_guard);
            drop(right_guard);

            // -------------------------------------------------------------------------
            // Interpret the received bytes as a slice of T and add element‑wise into x
            let received: &[T] =
                unsafe { std::slice::from_raw_parts(recv_buf.as_ptr() as *const T, x.len()) };

            Tensor::from_slice(received, dims, device)
        }

        pub fn sum_all_reduce(&self, xs: &Tensor) -> Result<Tensor> {
            let storage = xs.storage_and_layout().0;
            let cpu_storage = match &*storage {
                Storage::Cpu(storage) => storage,
                Storage::Cuda(storage) => &storage.to_cpu_storage()?,
                Storage::Metal(storage) => &storage.to_cpu_storage()?,
            };

            let delta = match cpu_storage {
                CpuStorage::BF16(x) => self.run(x.as_slice(), xs.dims(), xs.device())?,
                CpuStorage::F32(x) => self.run(x.as_slice(), xs.dims(), xs.device())?,
                CpuStorage::F16(x) => self.run(x.as_slice(), xs.dims(), xs.device())?,
                _ => candle_core::bail!("Unsupported dtype for ring backend"),
            };

            xs + delta
        }
    }

    #[derive(Clone, Debug)]
    pub struct AllGather {
        left: SharedTcpStream,
        right: SharedTcpStream,
        buffers: Arc<Mutex<HashMap<usize, Vec<u8>>>>,
        dim: usize,
        world_size: usize,
        rank: usize,
    }

    impl AllGather {
        pub fn new(comm: &Arc<super::Comm>, dim: usize) -> Self {
            match &**comm {
                super::Comm::Ring(ring_comm) => {
                    let (left, right) = get_ring_streams(ring_comm.config());
                    Self {
                        left,
                        right,
                        buffers: Arc::new(Mutex::new(HashMap::new())),
                        dim,
                        world_size: ring_comm.world_size(),
                        rank: ring_comm.rank(),
                    }
                }
                _ => panic!("AllGather requires Ring backend"),
            }
        }

        fn run<T: WithDType + Copy + Default>(
            &self,
            x: &[T],
            dims: &[usize],
            device: &Device,
        ) -> Result<Tensor> {
            // Validate gather dimension
            if self.dim >= dims.len() {
                candle_core::bail!(
                    "AllGather: invalid dimension {} for tensor of rank {}",
                    self.dim,
                    dims.len()
                );
            }
            let elem_cnt = x.len();
            let nbytes = elem_cnt * std::mem::size_of_val(x);

            // Prepare output buffer that will hold slices from every rank.
            let mut out: Vec<T> = vec![T::default(); elem_cnt * self.world_size];

            // Copy this rank's slice into its final slot.
            let start = self.rank * elem_cnt;
            out[start..start + elem_cnt].copy_from_slice(x);

            let right = self.right.clone();
            let left = self.left.clone();
            let mut send_piece: &[T] = x;

            for step in 0..(self.world_size - 1) {
                // ---------- send to the right ----------
                let bytes =
                    unsafe { std::slice::from_raw_parts(send_piece.as_ptr() as *const u8, nbytes) };
                {
                    let mut rg = right.lock().map_err(|e| {
                        candle_core::Error::msg(format!(
                            "Failed to lock right stream mutex: {:?}",
                            e
                        ))
                    })?;
                    rg.write_all(bytes)
                        .map_err(|e| candle_core::Error::msg(format!("write error: {:?}", e)))?;
                }

                // ---------- receive from the left ----------
                let mut bg = self.buffers.lock().map_err(|e| {
                    candle_core::Error::msg(format!("Failed to lock buffers mutex: {:?}", e))
                })?;
                let buf = bg.entry(nbytes).or_insert_with(|| vec![0u8; nbytes]);
                {
                    let mut lg = left.lock().map_err(|e| {
                        candle_core::Error::msg(format!(
                            "Failed to lock left stream mutex: {:?}",
                            e
                        ))
                    })?;
                    lg.read_exact(buf)
                        .map_err(|e| candle_core::Error::msg(format!("read error: {:?}", e)))?;
                }
                let recv_piece: &[T] =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const T, elem_cnt) };

                // Determine which global rank the received slice came from.
                let src_rank = (self.rank + self.world_size - step - 1) % self.world_size;
                let dst = src_rank * elem_cnt;
                out[dst..dst + elem_cnt].copy_from_slice(recv_piece);

                // Forward that slice in the next iteration.
                send_piece = recv_piece;
            }

            let mut out_dims = dims.to_vec();
            out_dims[self.dim] *= self.world_size;
            Tensor::from_slice(&out, out_dims, device)
        }

        pub fn all_gather(&self, xs: &Tensor) -> Result<Tensor> {
            let storage = xs.storage_and_layout().0;
            let cpu_storage = match &*storage {
                Storage::Cpu(s) => s,
                Storage::Cuda(s) => &s.to_cpu_storage()?,
                Storage::Metal(s) => &s.to_cpu_storage()?,
            };

            match cpu_storage {
                CpuStorage::BF16(x) => self.run(x.as_slice(), xs.dims(), xs.device()),
                CpuStorage::F32(x) => self.run(x.as_slice(), xs.dims(), xs.device()),
                CpuStorage::F16(x) => self.run(x.as_slice(), xs.dims(), xs.device()),
                _ => candle_core::bail!("Unsupported dtype for ring backend"),
            }
        }

        pub fn all_gather_local_rows(
            &self,
            packet: &Tensor,
            packet_offset: usize,
            local_rows: usize,
        ) -> Result<Tensor> {
            let packet_rows = packet.dim(0)? / self.world_size;
            self.all_gather(packet)?
                .narrow(0, self.rank * packet_rows + packet_offset, local_rows)
        }
    }
}

// Dummy operations
mod dummy_ops {
    use candle_core::{Result, Tensor};
    use std::sync::Arc;

    #[derive(Clone, Debug)]
    pub struct SumAllReduce;

    impl SumAllReduce {
        pub fn new(_comm: &Arc<super::Comm>) -> Self {
            Self
        }

        pub fn sum_all_reduce(&self, xs: &Tensor) -> Result<Tensor> {
            Ok(xs.clone())
        }
    }

    #[derive(Clone, Debug)]
    pub struct AllGather;

    impl AllGather {
        pub fn new(_comm: &Arc<super::Comm>, _dim: usize) -> Self {
            Self
        }

        pub fn all_gather(&self, xs: &Tensor) -> Result<Tensor> {
            Ok(xs.clone())
        }

        pub fn all_gather_local_rows(
            &self,
            packet: &Tensor,
            packet_offset: usize,
            local_rows: usize,
        ) -> Result<Tensor> {
            packet.narrow(0, packet_offset, local_rows)
        }
    }
}
