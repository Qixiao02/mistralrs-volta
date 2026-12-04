//! Small f16 and f32 all-reduces across NVLink peers on SM70 without NCCL; see
//! `kernels/v100/v100_push_allreduce.cu`.

use std::ffi::c_void;
use std::sync::Arc;

use candle_core::cuda::cudarc;
use candle_core::cuda::cudarc::driver::sys::CUstream;
use candle_core::cuda::cudarc::driver::CudaContext;
use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use super::device_ptr;

/// Set to `0` to keep every all-reduce on NCCL.
const ENABLE_ENV: &str = "MISTRALRS_V100_PUSH_ALLREDUCE";
const P2P_RS_AG_ENV: &str = "MISTRALRS_V100_P2P_RS_AG";
const P2P_RS_HC_COMBINE_ENV: &str = "MISTRALRS_V100_P2P_RS_HC_COMBINE";
const PACK_BYTES: usize = 16;
const P2P_WORLD_2: usize = 2;
const P2P_WORLD_4: usize = 4;
const P2P_WORLD_8: usize = 8;
const NVSWITCH_1SHOT_MAX_BYTES: usize = 64 * 1024;
const P2P_LARGE_MAX_BYTES: usize = 64 * 1024 * 1024;
const P2P_LARGE_AG_MIN_BYTES: usize = 16 * 1024;
const P2P_LARGE_AG_MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum P2pRsAgSetting {
    Auto,
    On,
    Off,
}

fn is_p2p_world_eligible(world: usize, is_full_nvswitch: bool) -> bool {
    world == P2P_WORLD_2 || world == P2P_WORLD_4 || (world == P2P_WORLD_8 && is_full_nvswitch)
}

fn p2p_rs_ag_setting() -> P2pRsAgSetting {
    static SETTING: std::sync::OnceLock<P2pRsAgSetting> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| match std::env::var(P2P_RS_AG_ENV).ok().as_deref() {
        Some("1") => P2pRsAgSetting::On,
        Some("0") => P2pRsAgSetting::Off,
        _ => P2pRsAgSetting::Auto,
    })
}

fn p2p_rs_ag_enabled(world: usize, is_full_nvswitch: bool) -> bool {
    match p2p_rs_ag_setting() {
        P2pRsAgSetting::On => true,
        P2pRsAgSetting::Off => false,
        P2pRsAgSetting::Auto => is_p2p_world_eligible(world, is_full_nvswitch),
    }
}

fn p2p_rs_hc_combine_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(P2P_RS_HC_COMBINE_ENV).is_ok_and(|v| v == "1"))
}

/// Element types the push kernel sums; the codes match `ELEMENT_*` in the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum PushElement {
    F16 = 0,
    F32 = 1,
}

impl PushElement {
    fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::F32 => Some(Self::F32),
            _ => None,
        }
    }
}

mod ffi {
    use std::ffi::c_void;

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    extern "C" {
        pub(super) fn mistralrs_v100_push_ar_max_bytes() -> i32;
        pub(super) fn mistralrs_v100_push_gather_layout(
            world: i32,
            layout: *mut super::GatherLayout,
        );
        pub(super) fn mistralrs_v100_push_ar_max_ranks() -> i32;
        pub(super) fn mistralrs_v100_push_ar_handle_bytes() -> i32;
        pub(super) fn mistralrs_v100_can_access_peer(
            device: i32,
            peer: i32,
            allow_pcie_p2p: i32,
            can: *mut i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_push_ar_alloc(
            world: i32,
            buffer: *mut *mut c_void,
            handle: *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_push_ar_open(
            handle: *const c_void,
            buffer: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_push_ar_close(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_push_ar_free(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_push_ar(
            input: *const c_void,
            out: *mut c_void,
            bytes: i64,
            element: i32,
            out_element: i32,
            bases: *const u64,
            rank: i32,
            world: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_island_ar_large_alloc_ipc(
            buffer: *mut *mut c_void,
            handle: *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_island_ar_open_ipc(
            handle: *const c_void,
            buffer: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_island_ar_close_ipc(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_island_ar_free(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_p2p_rs_f16_launch(
            input: *const c_void,
            out_stripe: *mut c_void,
            total_bytes: i64,
            large_bases: *const u64,
            lane: i32,
            clique_size: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_p2p_rs_hc_combine_norm_f16_launch(
            partial_out: *const c_void,
            res: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            total_tokens: i32,
            row_start: i32,
            row_len: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            large_bases: *const u64,
            lane: i32,
            clique_size: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_p2p_ag_f16_launch(
            in_stripe: *const c_void,
            out_full: *mut c_void,
            local_bytes: i64,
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
        pub(super) fn mistralrs_v100_island_ar_large_ptrs(
            own_large_buf: *mut c_void,
            local_out: *mut u64,
            remote_out: *mut u64,
        );
        pub(super) fn mistralrs_v100_island_ar_large_scatter_ptr(
            own_large_buf: *mut c_void,
            scatter_out: *mut u64,
        );
    }
}

use super::{V100GatherPeers, MAX_GATHER_RANKS};

/// Byte offsets of a push buffer's gather areas from its base, and their capacities.
#[repr(C)]
#[derive(Default)]
struct GatherLayout {
    counters: i64,
    globals: i64,
    packets: i64,
    wide: i64,
    slot_elems: i32,
    wide_elems: i32,
    max_ctas: i32,
    max_globals: i32,
}

/// This rank's view of every rank's push buffer; built collectively, so all ranks agree on whether it exists.
pub(crate) struct PushAllReduce {
    bases: Vec<u64>,
    p2p_large_bases: Option<Vec<u64>>,
    is_full_nvswitch: bool,
    rank: usize,
    max_bytes: usize,
    context: Arc<CudaContext>,
    island: Option<Arc<super::island_allreduce::IslandAllReduce>>,
}

impl std::fmt::Debug for PushAllReduce {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PushAllReduce")
            .field("rank", &self.rank)
            .field("world", &self.bases.len())
            .field("is_full_nvswitch", &self.is_full_nvswitch)
            .field("island", &self.island)
            .finish()
    }
}

fn locally_eligible(
    device: &Device,
    ordinal: usize,
    rank: usize,
    world: usize,
    peer_ordinals: &[usize],
    allow_pcie_p2p: bool,
) -> bool {
    let max_ranks = unsafe { ffi::mistralrs_v100_push_ar_max_ranks() } as usize;
    if std::env::var(ENABLE_ENV).is_ok_and(|v| v == "0")
        || !super::sm70(device)
        || world > max_ranks
        || peer_ordinals.len() != world
    {
        return false;
    }
    (0..world).filter(|&peer| peer != rank).all(|peer| {
        let peer_ord = peer_ordinals[peer];
        if peer_ord == ordinal {
            return false;
        }
        let mut can = 0;
        let status = unsafe {
            ffi::mistralrs_v100_can_access_peer(
                ordinal as i32,
                peer_ord as i32,
                i32::from(allow_pcie_p2p),
                &mut can,
            )
        };
        status == 0 && can == 1
    })
}

/// Every rank's `[flag, payload..]` record, gathered over NCCL.
fn gather_records(
    comm: &cudarc::nccl::Comm,
    device: &Device,
    record: &[u8],
) -> Result<Vec<Vec<u8>>> {
    let stream = device.as_cuda_device()?.cuda_stream();
    // NCCL LL reads full words at the tail of byte records.
    let padded_len = record.len().next_multiple_of(PACK_BYTES);
    let mut padded = vec![0; padded_len];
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

impl PushAllReduce {
    /// Collective: every rank calls this at the same point. `None` on every rank unless all of them have direct
    /// peer access to each other and could share their buffers.
    #[allow(dead_code)]
    pub(crate) fn setup(comm: &cudarc::nccl::Comm, device: &Device) -> Result<Option<Self>> {
        Self::setup_with_discovery(comm, device, None)
    }

    pub(crate) fn setup_with_discovery(
        comm: &cudarc::nccl::Comm,
        device: &Device,
        discovered: Option<&super::topology::DiscoveredTopology>,
    ) -> Result<Option<Self>> {
        let (rank, world) = (comm.rank(), comm.world_size());
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let handle_bytes = unsafe { ffi::mistralrs_v100_push_ar_handle_bytes() } as usize;
        let fallback_ords: Vec<usize> = (0..world).collect();
        let peer_ordinals = discovered
            .map(|d| d.rank_ordinals.as_slice())
            .unwrap_or(&fallback_ords);
        let allow_pcie_p2p = discovered
            .map(|d| d.allow_pcie_p2p)
            .unwrap_or_else(super::island_allreduce::host_iommu_allows_shm_devicemap);
        let is_full_nvswitch = match discovered {
            Some(d) => matches!(
                d.topology.kind(),
                super::topology::V100TopologyKind::FullNvSwitch { world: w } if *w == world
            ),
            None => {
                world == P2P_WORLD_8
                    && (0..world).all(|p| {
                        peer_ordinals[p] == context.ordinal()
                            || super::topology::query_peer_link(
                                context.ordinal() as i32,
                                peer_ordinals[p] as i32,
                            )
                            .native_atomic
                    })
            }
        };

        let mut own: *mut c_void = std::ptr::null_mut();
        let mut record = vec![0u8; 1 + handle_bytes];
        if locally_eligible(
            device,
            context.ordinal(),
            rank,
            world,
            peer_ordinals,
            allow_pcie_p2p,
        ) {
            let status = unsafe {
                ffi::mistralrs_v100_push_ar_alloc(
                    world as i32,
                    &mut own,
                    record[1..].as_mut_ptr().cast(),
                )
            };
            record[0] = u8::from(status == 0);
        }
        let mut this = Self {
            bases: vec![0; world],
            p2p_large_bases: None,
            is_full_nvswitch,
            rank,
            max_bytes: unsafe { ffi::mistralrs_v100_push_ar_max_bytes() } as usize,
            context: context.clone(),
            island: None,
        };
        if record[0] == 1 {
            this.bases[rank] = own as u64;
        }
        let fallback_island = || -> Result<Option<Self>> {
            Ok(
                super::island_allreduce::IslandAllReduce::setup_ipc_with_topology(
                    comm, device, discovered,
                )?
                .map(|island| {
                    let max_bytes = island.max_bytes();
                    Self {
                        bases: Vec::new(),
                        p2p_large_bases: None,
                        is_full_nvswitch: false,
                        rank,
                        max_bytes,
                        context: context.clone(),
                        island: Some(Arc::new(island)),
                    }
                }),
            )
        };
        let records = gather_records(comm, device, &record)?;
        if records.iter().any(|r| r[0] != 1) {
            drop(this);
            return fallback_island();
        }

        let mut opened = true;
        for (peer, r) in records.iter().enumerate().filter(|&(peer, _)| peer != rank) {
            let mut base: *mut c_void = std::ptr::null_mut();
            let status =
                unsafe { ffi::mistralrs_v100_push_ar_open(r[1..].as_ptr().cast(), &mut base) };
            opened &= status == 0;
            this.bases[peer] = base as u64;
        }
        let records = gather_records(comm, device, &[u8::from(opened)])?;
        if records.iter().any(|r| r[0] != 1) {
            drop(this);
            return fallback_island();
        }
        let want_large_p2p = is_p2p_world_eligible(world, is_full_nvswitch)
            && (p2p_rs_ag_enabled(world, is_full_nvswitch) || p2p_rs_hc_combine_enabled());
        if want_large_p2p {
            let mut large_rec = vec![0u8; 1 + handle_bytes];
            let mut own_large: *mut c_void = std::ptr::null_mut();
            let st = unsafe {
                ffi::mistralrs_v100_island_ar_large_alloc_ipc(
                    &mut own_large,
                    large_rec[1..].as_mut_ptr().cast(),
                )
            };
            large_rec[0] = u8::from(st == 0 && !own_large.is_null());
            let large_recs = gather_records(comm, device, &large_rec)?;
            if large_recs.iter().all(|r| r[0] == 1) {
                let mut lbases = vec![0u64; world];
                lbases[rank] = own_large as u64;
                let mut ok = true;
                for (peer, r) in large_recs.iter().enumerate().filter(|&(p, _)| p != rank) {
                    let mut peer_ptr: *mut c_void = std::ptr::null_mut();
                    let ost = unsafe {
                        ffi::mistralrs_v100_island_ar_open_ipc(
                            r[1..].as_ptr().cast(),
                            &mut peer_ptr,
                        )
                    };
                    if ost == 0 && !peer_ptr.is_null() {
                        lbases[peer] = peer_ptr as u64;
                    } else {
                        ok = false;
                    }
                }
                let ack = gather_records(comm, device, &[u8::from(ok)])?;
                if ack.iter().all(|r| r[0] == 1) {
                    this.p2p_large_bases = Some(lbases);
                    if rank == 0 {
                        tracing::info!(
                            "[v100] NVLink2 P2P large RS/AG enabled for world={world} nvswitch={is_full_nvswitch}"
                        );
                    }
                } else {
                    for (peer, &ptr_u) in lbases.iter().enumerate() {
                        let ptr = ptr_u as *mut c_void;
                        if ptr.is_null() {
                            continue;
                        }
                        unsafe {
                            if peer == rank {
                                let _ = ffi::mistralrs_v100_island_ar_free(ptr);
                            } else {
                                let _ = ffi::mistralrs_v100_island_ar_close_ipc(ptr);
                            }
                        }
                    }
                }
            } else if !own_large.is_null() {
                unsafe {
                    let _ = ffi::mistralrs_v100_island_ar_free(own_large);
                }
            }
        }
        tracing::info!("[v100] NVLink push all-reduce enabled for rank {rank} of {world}");
        Ok(Some(this))
    }

    pub(crate) fn island_ar(&self) -> Option<Arc<super::island_allreduce::IslandAllReduce>> {
        self.island.clone()
    }

    fn p2p_world_eligible(&self) -> bool {
        is_p2p_world_eligible(self.bases.len(), self.is_full_nvswitch)
    }

    /// Safety: `src_ptr` and `dst_ptr` must address aligned `f16` buffers of `total_bytes` and `total_bytes / world` on `stream`'s device.
    pub(crate) unsafe fn p2p_reduce_scatter_f16(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        total_bytes: usize,
        stream: CUstream,
    ) -> Result<bool> {
        let world = self.bases.len();
        if !self.p2p_world_eligible() || !p2p_rs_ag_enabled(world, self.is_full_nvswitch) {
            return Ok(false);
        }
        let Some(lbases) = &self.p2p_large_bases else {
            return Ok(false);
        };
        if total_bytes == 0
            || total_bytes > P2P_LARGE_MAX_BYTES
            || !total_bytes.is_multiple_of(world * PACK_BYTES)
            || !src_ptr.is_multiple_of(PACK_BYTES as u64)
            || !dst_ptr.is_multiple_of(PACK_BYTES as u64)
        {
            return Ok(false);
        }
        let st = ffi::mistralrs_v100_p2p_rs_f16_launch(
            src_ptr as *const c_void,
            dst_ptr as *mut c_void,
            total_bytes as i64,
            lbases.as_ptr(),
            self.rank as i32,
            world as i32,
            stream,
        );
        if st != 0 {
            candle_core::bail!("v100 P2P reduce_scatter_f16 failed with CUDA status {st}");
        }
        Ok(true)
    }

    /// Safety: `src_ptr` and `dst_ptr` must address aligned `f16` buffers of `local_bytes` and `local_bytes * world` on `stream`'s device.
    pub(crate) unsafe fn p2p_all_gather_f16(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        local_bytes: usize,
        stream: CUstream,
    ) -> Result<bool> {
        let world = self.bases.len();
        let Some(lbases) = &self.p2p_large_bases else {
            return Ok(false);
        };
        if !self.p2p_world_eligible() || !p2p_rs_ag_enabled(world, self.is_full_nvswitch) {
            return Ok(false);
        }
        let max_local = P2P_LARGE_AG_MAX_BYTES.min(P2P_LARGE_MAX_BYTES / world);
        if !(P2P_LARGE_AG_MIN_BYTES..=max_local).contains(&local_bytes)
            || !local_bytes.is_multiple_of(PACK_BYTES)
            || !src_ptr.is_multiple_of(PACK_BYTES as u64)
            || !dst_ptr.is_multiple_of(PACK_BYTES as u64)
        {
            return Ok(false);
        }
        let st = ffi::mistralrs_v100_p2p_ag_f16_launch(
            src_ptr as *const c_void,
            dst_ptr as *mut c_void,
            local_bytes as i64,
            lbases.as_ptr(),
            self.rank as i32,
            world as i32,
            stream,
        );
        if st != 0 {
            candle_core::bail!("v100 P2P all_gather_f16 failed with CUDA status {st}");
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn p2p_rs_hc_combine_norm_f16(
        &self,
        partial_out: &Tensor,
        res: &Tensor,
        inject: &Tensor,
        next_weight: Option<&Tensor>,
        total_tokens: usize,
        row_start: usize,
        row_len: usize,
        hc: usize,
        hidden: usize,
        eps: f64,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let world = self.bases.len();
        if !p2p_rs_hc_combine_enabled() || !self.p2p_world_eligible() {
            return Ok(None);
        }
        let Some(lbases) = &self.p2p_large_bases else {
            return Ok(None);
        };
        let total_bytes = total_tokens * hidden * DType::F16.size_in_bytes();
        if total_tokens == 0
            || row_len == 0
            || row_start + row_len > total_tokens
            || !(1..=4).contains(&hc)
            || hidden == 0
            || hidden > 4096
            || !hidden.is_multiple_of(256)
            || total_bytes > P2P_LARGE_MAX_BYTES
            || [partial_out, res, inject]
                .iter()
                .any(|t| t.dtype() != DType::F16)
            || next_weight.is_some_and(|w| w.dtype() != DType::F32)
        {
            return Ok(None);
        }
        let Device::Cuda(dev) = res.device() else {
            return Ok(None);
        };
        let mut partial_out = partial_out.contiguous()?;
        if !device_ptr::<f16>(&partial_out)?.is_multiple_of(PACK_BYTES as u64) {
            partial_out = partial_out.copy()?;
        }
        let mut res = res.contiguous()?;
        if !device_ptr::<f16>(&res)?.is_multiple_of(PACK_BYTES as u64) {
            res = res.copy()?;
        }
        let inject = inject.contiguous()?;
        let next_weight = match next_weight {
            Some(w) => {
                let mut wc = w.contiguous()?;
                if !device_ptr::<f32>(&wc)?.is_multiple_of(PACK_BYTES as u64) {
                    wc = wc.copy()?;
                }
                Some(wc)
            }
            None => None,
        };
        let res_out = unsafe { Tensor::empty(res.dims(), DType::F16, res.device())? };
        let xn_out = next_weight
            .as_ref()
            .map(|_| unsafe { Tensor::empty(res.dims(), DType::F16, res.device()) })
            .transpose()?;
        super::gguf::runtime::retain_graph_tensors([&partial_out, &res, &inject, &res_out])?;
        if let Some(w) = &next_weight {
            super::gguf::runtime::retain_graph_tensors([w])?;
        }
        if let Some(x) = &xn_out {
            super::gguf::runtime::retain_graph_tensors([x])?;
        }
        let nw_ptr = match &next_weight {
            Some(w) => device_ptr::<f32>(w)? as *const f32,
            None => std::ptr::null(),
        };
        let xn_ptr = match &xn_out {
            Some(x) => device_ptr::<f16>(x)? as *mut c_void,
            None => std::ptr::null_mut(),
        };
        let st = unsafe {
            ffi::mistralrs_v100_p2p_rs_hc_combine_norm_f16_launch(
                device_ptr::<f16>(&partial_out)? as *const c_void,
                device_ptr::<f16>(&res)? as *const c_void,
                device_ptr::<f16>(&inject)? as *const c_void,
                device_ptr::<f16>(&res_out)? as *mut c_void,
                nw_ptr,
                xn_ptr,
                total_tokens as i32,
                row_start as i32,
                row_len as i32,
                hc as i32,
                hidden as i32,
                eps as f32,
                lbases.as_ptr(),
                self.rank as i32,
                world as i32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if st != 0 {
            candle_core::bail!("v100 P2P RS HC combine failed with CUDA status {st}");
        }
        Ok(Some((res_out, xn_out)))
    }

    /// Sum of `xs` across ranks, or `None` (identically on every rank) when the payload is not small f16 or f32.
    #[allow(dead_code)]
    pub(crate) fn all_reduce(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        self.all_reduce_to(xs, xs.dtype())
    }

    pub(crate) fn p2p_large_scatter_ptr(&self) -> Option<u64> {
        let world = self.bases.len();
        if !self.p2p_world_eligible() || !p2p_rs_ag_enabled(world, self.is_full_nvswitch) {
            return None;
        }
        let lbases = self.p2p_large_bases.as_ref()?;
        let mut scatter_ptr = 0u64;
        unsafe {
            ffi::mistralrs_v100_island_ar_large_scatter_ptr(
                lbases[self.rank] as *mut c_void,
                &mut scatter_ptr,
            );
        }
        (scatter_ptr != 0).then_some(scatter_ptr)
    }

    fn all_reduce_p2p_large(&self, xs: &Tensor, bytes: usize) -> Result<Option<Tensor>> {
        let world = self.bases.len();
        let Some(lbases) = &self.p2p_large_bases else {
            return Ok(None);
        };
        let align = world * PACK_BYTES;
        if !self.p2p_world_eligible()
            || !p2p_rs_ag_enabled(world, self.is_full_nvswitch)
            || !bytes.is_multiple_of(align)
        {
            return Ok(None);
        }
        let chunk_cap = (P2P_LARGE_MAX_BYTES / align) * align;
        if chunk_cap == 0 {
            return Ok(None);
        }
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let mut xs = xs.contiguous()?;
        if !device_ptr::<f16>(&xs)?.is_multiple_of(PACK_BYTES as u64) {
            xs = xs.copy()?;
        }
        let out = unsafe { Tensor::empty(xs.shape(), DType::F16, xs.device())? };
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        let mut stripe_local = 0u64;
        let mut stripe_remote = 0u64;
        unsafe {
            ffi::mistralrs_v100_island_ar_large_ptrs(
                lbases[self.rank] as *mut c_void,
                &mut stripe_local,
                &mut stripe_remote,
            );
        }
        let in_base = device_ptr::<f16>(&xs)?;
        let out_base = device_ptr::<f16>(&out)?;
        let stream = dev.cuda_stream().cu_stream();
        let mut off = 0usize;
        while off < bytes {
            let chunk_bytes = (bytes - off).min(chunk_cap);
            let st_rs = unsafe {
                ffi::mistralrs_v100_p2p_rs_f16_launch(
                    (in_base + off as u64) as *const c_void,
                    stripe_local as *mut c_void,
                    chunk_bytes as i64,
                    lbases.as_ptr(),
                    self.rank as i32,
                    world as i32,
                    stream,
                )
            };
            if st_rs != 0 {
                candle_core::bail!("v100 P2P large RS failed with CUDA status {st_rs}");
            }
            let st_ag = unsafe {
                ffi::mistralrs_v100_p2p_ag_f16_in_place_launch(
                    (out_base + off as u64) as *mut c_void,
                    (chunk_bytes / world) as i64,
                    lbases.as_ptr(),
                    self.rank as i32,
                    world as i32,
                    stream,
                )
            };
            if st_ag != 0 {
                candle_core::bail!("v100 P2P large AG failed with CUDA status {st_ag}");
            }
            off += chunk_bytes;
        }
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        Ok(Some(out))
    }

    /// As [`Self::all_reduce`], but a f32 payload may be narrowed to f16 in the kernel epilogue: the sum stays
    /// f32 and is rounded once on the way out, the same value a following cast kernel would produce.
    pub(crate) fn all_reduce_to(&self, xs: &Tensor, out_dtype: DType) -> Result<Option<Tensor>> {
        if let Some(island) = &self.island {
            return island.all_reduce_to(xs, out_dtype);
        }
        let world = self.bases.len();
        let bytes = xs.elem_count() * xs.dtype().size_in_bytes();
        if self.is_full_nvswitch && world == P2P_WORLD_8 && bytes > NVSWITCH_1SHOT_MAX_BYTES {
            if xs.dtype() == DType::F16 && out_dtype == DType::F16 {
                return self.all_reduce_p2p_large(xs, bytes);
            }
            return Ok(None);
        }
        if (world == P2P_WORLD_2 || world == P2P_WORLD_4) && bytes > self.max_bytes {
            if xs.dtype() == DType::F16 && out_dtype == DType::F16 {
                if let Some(out) = self.all_reduce_p2p_large(xs, bytes)? {
                    return Ok(Some(out));
                }
            }
        }
        let push_cap = if self.is_full_nvswitch && world == P2P_WORLD_8 {
            self.max_bytes.min(NVSWITCH_1SHOT_MAX_BYTES)
        } else {
            self.max_bytes
        };
        let element = PushElement::of(xs.dtype())
            .filter(|_| bytes > 0 && bytes.is_multiple_of(PACK_BYTES) && bytes <= push_cap);
        let out_element = match (xs.dtype(), out_dtype) {
            (input, output) if input == output => PushElement::of(output),
            (DType::F32, DType::F16) => Some(PushElement::F16),
            _ => None,
        };
        let (Some(element), Some(out_element)) = (element, out_element) else {
            let rows = xs.dims().iter().rev().skip(1).product::<usize>();
            super::warn_fallback_once("push all-reduce", rows, || {
                format!(
                    "NCCL instead (dtype={:?} out={out_dtype:?} bytes={bytes} max={push_cap})",
                    xs.dtype()
                )
            });
            return Ok(None);
        };
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let pointer = |t: &Tensor| match element {
            PushElement::F16 => device_ptr::<f16>(t),
            PushElement::F32 => device_ptr::<f32>(t),
        };
        let mut xs = xs.contiguous()?;
        // Ranks must not diverge on alignment, so an unaligned view is copied rather than sent to NCCL.
        if !pointer(&xs)?.is_multiple_of(PACK_BYTES as u64) {
            xs = xs.copy()?;
        }
        // Safety: the kernel writes every element.
        let out = unsafe { Tensor::empty(xs.shape(), out_dtype, xs.device())? };
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        // The kernel writes the narrowed payload, so the output pointer follows the output dtype.
        let out_pointer = match out_element {
            PushElement::F16 => device_ptr::<f16>(&out)?,
            PushElement::F32 => device_ptr::<f32>(&out)?,
        };
        let status = unsafe {
            ffi::mistralrs_v100_push_ar(
                pointer(&xs)? as *const c_void,
                out_pointer as *mut c_void,
                bytes as i64,
                element as i32,
                out_element as i32,
                self.bases.as_ptr(),
                self.rank as i32,
                self.bases.len() as i32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            candle_core::bail!("v100 push all-reduce failed with CUDA status {status}");
        }
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        Ok(Some(out))
    }

    pub(crate) fn gather_peers(&self) -> Option<V100GatherPeers> {
        if self.island.is_some() {
            return None;
        }
        let world = self.bases.len();
        let mut layout = GatherLayout::default();
        unsafe { ffi::mistralrs_v100_push_gather_layout(world as i32, &mut layout) };
        let own = self.bases[self.rank];
        let mut peers = V100GatherPeers {
            packets: [0; MAX_GATHER_RANKS],
            wide: [0; MAX_GATHER_RANKS],
            counters: own + layout.counters as u64,
            globals: own + layout.globals as u64,
            rank: self.rank as i32,
            world: world as i32,
            slot_elems: layout.slot_elems,
            wide_elems: layout.wide_elems,
            max_ctas: layout.max_ctas,
            max_globals: layout.max_globals,
        };
        for (rank, &base) in self.bases.iter().enumerate() {
            peers.packets[rank] = base + layout.packets as u64;
            peers.wide[rank] = base + layout.wide as u64;
        }
        Some(peers)
    }
}

impl Drop for PushAllReduce {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        if let Some(lbases) = self.p2p_large_bases.take() {
            for (peer, &base_u) in lbases.iter().enumerate() {
                let base = base_u as *mut c_void;
                if base.is_null() {
                    continue;
                }
                unsafe {
                    if peer == self.rank {
                        let _ = ffi::mistralrs_v100_island_ar_free(base);
                    } else {
                        let _ = ffi::mistralrs_v100_island_ar_close_ipc(base);
                    }
                }
            }
        }
        // Nothing useful can be done if the driver refuses during teardown.
        for (peer, &base) in self.bases.iter().enumerate() {
            let base = base as *mut c_void;
            if base.is_null() {
                continue;
            }
            unsafe {
                if peer == self.rank {
                    ffi::mistralrs_v100_push_ar_free(base);
                } else {
                    ffi::mistralrs_v100_push_ar_close(base);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_p2p_world_eligible;

    #[test]
    fn p2p_world_eligible_unlocks_tp2_tp4_and_nvswitch_tp8() {
        assert!(is_p2p_world_eligible(2, false));
        assert!(is_p2p_world_eligible(4, false));
        assert!(!is_p2p_world_eligible(8, false));
        assert!(is_p2p_world_eligible(8, true));
        assert!(!is_p2p_world_eligible(1, false));
        assert!(!is_p2p_world_eligible(3, false));
    }
}
