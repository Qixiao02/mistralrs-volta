//! Small f16 and f32 all-reduces across NVLink peers on SM70 for ranks that are threads of one process; see
//! `kernels/v100/v100_push_allreduce_inproc.cu`. CUDA refuses to open an IPC handle that the same process exported, so
//! peers share raw device pointers with peer access enabled instead. Only reachable through
//! `Comm::from_device_in_process`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use candle_core::cuda::cudarc;
use candle_core::cuda::cudarc::driver::{result, sys, CudaContext};
use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use super::device_ptr;
use crate::distributed::InProcessPush;

const PACK_BYTES: usize = 16;

/// Element types the kernel sums; the codes match `ELEMENT_*` in the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum Element {
    F16 = 0,
    F32 = 1,
}

impl Element {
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
        pub(super) fn mistralrs_v100_push_inproc_max_bytes() -> i32;
        pub(super) fn mistralrs_v100_push_inproc_max_ranks() -> i32;
        pub(super) fn mistralrs_v100_push_inproc_can_access_peer(
            device: i32,
            peer: i32,
            can: *mut i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_push_inproc_alloc(world: i32, buffer: *mut *mut c_void)
            -> i32;
        pub(super) fn mistralrs_v100_push_inproc_free(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_push_ar_alloc(
            world: i32,
            buffer: *mut *mut c_void,
            handle: *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_push_ar_free(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_push_gather_layout(
            world: i32,
            layout: *mut super::InProcGatherLayout,
        );
        pub(super) fn mistralrs_v100_push_inproc_launch(
            input: *const c_void,
            out: *mut c_void,
            bytes: i64,
            element: i32,
            bases: *const u64,
            rank: i32,
            world: i32,
            stream: CUstream,
        ) -> i32;
    }
}

/// What a rank reports during setup; every rank sees every rank's report, so all of them decide alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Status {
    Ready,
    Off,
    NotSm70,
    TooManyRanks,
    NoPeerAccess,
    AllocFailed,
    PeerMapFailed,
}

impl Status {
    const ALL: [Self; 7] = [
        Self::Ready,
        Self::Off,
        Self::NotSm70,
        Self::TooManyRanks,
        Self::NoPeerAccess,
        Self::AllocFailed,
        Self::PeerMapFailed,
    ];

    fn from_code(code: u8) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|status| *status as u8 == code)
            .ok_or_else(|| candle_core::Error::msg(format!("bad push all-reduce status {code}")))
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ready => "ready",
            Self::Off => "switched off",
            Self::NotSm70 => "not an SM70 device or V100 paths off",
            Self::TooManyRanks => "more ranks than the kernel supports",
            Self::NoPeerAccess => "no peer access to the other ranks' devices",
            Self::AllocFailed => "buffer allocation failed",
            Self::PeerMapFailed => "peer access to a peer's buffer failed",
        })
    }
}

/// One rank's setup message. Offers use `pid`, `nonce` and `buffer`; outcomes use `peer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    status: Status,
    cuda: i32,
    peer: u32,
    pid: u32,
    nonce: u64,
    buffer: u64,
}

fn take<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (head, tail) = bytes.split_at(N);
    *bytes = tail;
    head.try_into().expect("split_at yields N bytes")
}

impl Record {
    fn new(status: Status) -> Self {
        Self {
            status,
            cuda: 0,
            peer: 0,
            pid: 0,
            nonce: 0,
            buffer: 0,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        [
            &[self.status as u8][..],
            &self.cuda.to_le_bytes(),
            &self.peer.to_le_bytes(),
            &self.pid.to_le_bytes(),
            &self.nonce.to_le_bytes(),
            &self.buffer.to_le_bytes(),
        ]
        .concat()
    }

    fn from_bytes(mut bytes: &[u8]) -> Result<Self> {
        let [code] = take::<1>(&mut bytes);
        Ok(Self {
            status: Status::from_code(code)?,
            cuda: i32::from_le_bytes(take(&mut bytes)),
            peer: u32::from_le_bytes(take(&mut bytes)),
            pid: u32::from_le_bytes(take(&mut bytes)),
            nonce: u64::from_le_bytes(take(&mut bytes)),
            buffer: u64::from_le_bytes(take(&mut bytes)),
        })
    }

    fn describe(&self, rank: usize) -> String {
        let mut text = format!("rank {rank}: {}", self.status);
        if self.cuda != 0 {
            text += &format!(", CUDA status {}", self.cuda);
        }
        if self.status == Status::PeerMapFailed {
            text += &format!(", peer {}", self.peer);
        }
        text
    }
}

/// Why the ranks stay on NCCL; a deliberate switch-off is not worth a warning.
#[derive(Debug, PartialEq, Eq)]
struct Refusal {
    deliberate: bool,
    text: String,
}

/// `None` when every rank is ready and all of them are threads of one process.
fn refusal(records: &[Record]) -> Option<Refusal> {
    let refused = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.status != Status::Ready)
        .collect::<Vec<_>>();
    if !refused.is_empty() {
        return Some(Refusal {
            deliberate: refused
                .iter()
                .all(|(_, record)| record.status == Status::Off),
            text: refused
                .iter()
                .map(|(rank, record)| record.describe(*rank))
                .collect::<Vec<_>>()
                .join("; "),
        });
    }
    let same = records
        .iter()
        .all(|r| (r.pid, r.nonce) == (records[0].pid, records[0].nonce));
    (!same).then(|| Refusal {
        deliberate: false,
        text: "the ranks are not all threads of one process".into(),
    })
}

fn report_refusal(rank: usize, records: &[Record]) -> bool {
    let Some(refusal) = refusal(records) else {
        return false;
    };
    if rank == 0 {
        if refusal.deliberate {
            tracing::info!(
                "[v100] in-process push all-reduce not set up, NCCL instead: {}",
                refusal.text
            );
        } else {
            tracing::warn!(
                "[v100] in-process push all-reduce not set up, NCCL instead: {}",
                refusal.text
            );
        }
    }
    true
}

/// Random per process, so ranks that were forked or live in other namespaces never look like threads of this one.
fn process_nonce() -> u64 {
    static NONCE: OnceLock<u64> = OnceLock::new();
    *NONCE.get_or_init(|| {
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    })
}

fn live_buffers() -> &'static Mutex<HashMap<u64, Weak<Buffer>>> {
    static LIVE: OnceLock<Mutex<HashMap<u64, Weak<Buffer>>>> = OnceLock::new();
    LIVE.get_or_init(Default::default)
}

/// Makes a context current on this thread until dropped, then restores the one that was.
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
        // Nothing useful can be done if the driver refuses during teardown.
        let _ = unsafe { result::ctx::set_current(self.0.unwrap_or(std::ptr::null_mut())) };
    }
}

#[repr(C)]
#[derive(Default)]
struct InProcGatherLayout {
    counters: i64,
    globals: i64,
    packets: i64,
    wide: i64,
    slot_elems: i32,
    wide_elems: i32,
    max_ctas: i32,
    max_globals: i32,
}

/// A push buffer allocated by this process; the last rank that maps it frees it.
struct Buffer {
    base: u64,
    gather_base: u64,
    context: Arc<CudaContext>,
}

impl Buffer {
    fn alloc(context: &Arc<CudaContext>, world: usize) -> std::result::Result<Arc<Self>, i32> {
        let mut base = std::ptr::null_mut();
        let status = unsafe { ffi::mistralrs_v100_push_inproc_alloc(world as i32, &mut base) };
        if status != 0 {
            return Err(status);
        }
        let mut gather_ptr = std::ptr::null_mut();
        let mut dummy_handle = [0u8; 128];
        let g_status = unsafe {
            ffi::mistralrs_v100_push_ar_alloc(
                world as i32,
                &mut gather_ptr,
                dummy_handle.as_mut_ptr().cast(),
            )
        };
        let gather_base = if g_status == 0 { gather_ptr as u64 } else { 0 };
        let buffer = Arc::new(Self {
            base: base as u64,
            gather_base,
            context: context.clone(),
        });
        live_buffers()
            .lock()
            .unwrap()
            .insert(buffer.base, Arc::downgrade(&buffer));
        Ok(buffer)
    }

    fn find(base: u64) -> Option<Arc<Self>> {
        live_buffers().lock().unwrap().get(&base)?.upgrade()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Ok(mut live) = live_buffers().lock() {
            live.remove(&self.base);
        }
        let _current = Current::bind(&self.context);
        unsafe {
            if self.gather_base != 0 {
                ffi::mistralrs_v100_push_ar_free(self.gather_base as *mut c_void);
            }
            ffi::mistralrs_v100_push_inproc_free(self.base as *mut c_void);
        }
    }
}

/// Lets the device of `from` touch memory of the device of `to`; `Err` is the driver status.
fn enable_peer_access(from: &CudaContext, to: &CudaContext) -> std::result::Result<(), i32> {
    from.bind_to_thread().map_err(|error| error.0 as i32)?;
    match unsafe { sys::cuCtxEnablePeerAccess(to.cu_ctx(), 0) } {
        sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
            Ok(())
        }
        status => Err(status as i32),
    }
}

/// Stands in for a CUDA status when a peer's buffer is not one this process allocated.
const NOT_IN_PROCESS: i32 = -1;

fn map_peer(context: &CudaContext, offer: &Record) -> std::result::Result<Arc<Buffer>, i32> {
    let buffer = Buffer::find(offer.buffer).ok_or(NOT_IN_PROCESS)?;
    enable_peer_access(context, &buffer.context)?;
    Ok(buffer)
}

fn eligibility(
    mode: InProcessPush,
    device: &Device,
    ordinal: usize,
    rank: usize,
    world: usize,
) -> Status {
    if mode == InProcessPush::Off {
        return Status::Off;
    }
    if !super::sm70(device) {
        return Status::NotSm70;
    }
    let max_ranks = unsafe { ffi::mistralrs_v100_push_inproc_max_ranks() } as usize;
    if world > max_ranks {
        return Status::TooManyRanks;
    }
    let Some(base_ordinal) = ordinal.checked_sub(rank) else {
        return Status::NoPeerAccess;
    };
    let reachable = (0..world).filter(|&peer| peer != rank).all(|peer| {
        let mut can = 0;
        let peer_ord = base_ordinal + peer;
        let status = unsafe {
            ffi::mistralrs_v100_push_inproc_can_access_peer(
                ordinal as i32,
                peer_ord as i32,
                &mut can,
            )
        };
        status == 0 && can == 1
    });
    if reachable {
        Status::Ready
    } else {
        Status::NoPeerAccess
    }
}

/// Every rank's record, gathered over NCCL.
fn gather_records(
    comm: &cudarc::nccl::Comm,
    device: &Device,
    record: &Record,
) -> Result<Vec<Record>> {
    let stream = device.as_cuda_device()?.cuda_stream();
    let bytes = record.to_bytes();
    // NCCL LL reads full words at the tail of byte records.
    let padded_len = bytes.len().next_multiple_of(PACK_BYTES);
    let mut padded = vec![0; padded_len];
    padded[..bytes.len()].copy_from_slice(&bytes);
    let send = stream
        .clone_htod(&padded)
        .map_err(candle_core::Error::wrap)?;
    let mut recv = stream
        .alloc_zeros::<u8>(padded_len * comm.world_size())
        .map_err(candle_core::Error::wrap)?;
    comm.all_gather(&send, &mut recv)
        .map_err(|e| candle_core::Error::debug(e.0))?;
    let all = stream.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
    all.chunks(padded_len)
        .map(|chunk| Record::from_bytes(&chunk[..bytes.len()]))
        .collect()
}

/// One launch of the kernel; every rank must issue the same sequence of them.
struct Call {
    input: u64,
    output: u64,
    bytes: usize,
    element: Element,
}

/// This rank's view of every rank's push buffer; built collectively, so all ranks agree on whether it exists.
pub(crate) struct InProcessAllReduce {
    bases: Vec<u64>,
    rank: usize,
    max_bytes: usize,
    context: Arc<CudaContext>,
    _buffers: Vec<Arc<Buffer>>,
    island: Option<super::island_allreduce::IslandAllReduce>,
}

impl fmt::Debug for InProcessAllReduce {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InProcessAllReduce")
            .field("rank", &self.rank)
            .field("world", &self.bases.len())
            .field("island", &self.island)
            .finish()
    }
}

impl InProcessAllReduce {
    /// Collective: every rank calls this at the same point. `None` on every rank unless all of them are threads of
    /// this process and could share their buffers; rank 0 logs why.
    pub(crate) fn setup(
        comm: &cudarc::nccl::Comm,
        device: &Device,
        mode: InProcessPush,
    ) -> Result<Option<Self>> {
        let (rank, world) = (comm.rank(), comm.world_size());
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;

        let mut offer = Record::new(eligibility(mode, device, context.ordinal(), rank, world));
        let mut own = None;
        if offer.status == Status::Ready {
            match Buffer::alloc(&context, world) {
                Ok(buffer) => {
                    offer.pid = std::process::id();
                    offer.nonce = process_nonce();
                    offer.buffer = buffer.base;
                    own = Some(buffer);
                }
                Err(cuda) => {
                    offer.status = Status::AllocFailed;
                    offer.cuda = cuda;
                }
            }
        }
        let offers = gather_records(comm, device, &offer)?;
        if mode == InProcessPush::On
            && offers.iter().any(|r| r.status == Status::NoPeerAccess)
            && offers
                .iter()
                .all(|r| matches!(r.status, Status::Ready | Status::NoPeerAccess))
        {
            drop(own);
            if let Some(island) =
                super::island_allreduce::IslandAllReduce::setup_in_process(comm, device)?
            {
                let max_bytes = island.max_bytes();
                return Ok(Some(Self {
                    bases: Vec::new(),
                    rank,
                    max_bytes,
                    context,
                    _buffers: Vec::new(),
                    island: Some(island),
                }));
            }
            let _ = report_refusal(rank, &offers);
            return Ok(None);
        }
        if report_refusal(rank, &offers) {
            return Ok(None);
        }
        let own = own.expect("a ready rank allocated its buffer");

        let mut buffers = Vec::with_capacity(world);
        let mut outcome = Record::new(Status::Ready);
        for (peer, offer) in offers.iter().enumerate() {
            let buffer = if peer == rank {
                Ok(own.clone())
            } else {
                map_peer(&context, offer)
            };
            match buffer {
                Ok(buffer) => buffers.push(buffer),
                Err(cuda) => {
                    outcome.status = Status::PeerMapFailed;
                    outcome.cuda = cuda;
                    outcome.peer = peer as u32;
                    break;
                }
            }
        }
        let outcomes = gather_records(comm, device, &outcome)?;
        if report_refusal(rank, &outcomes) {
            return Ok(None);
        }
        tracing::info!("[v100] in-process push all-reduce enabled for rank {rank} of {world}");
        Ok(Some(Self {
            bases: buffers.iter().map(|buffer| buffer.base).collect(),
            rank,
            max_bytes: unsafe { ffi::mistralrs_v100_push_inproc_max_bytes() } as usize,
            context,
            _buffers: buffers,
            island: None,
        }))
    }

    /// Sum of `xs` across ranks, or `None` (identically on every rank) when the payload is not small f16 or f32.
    pub(crate) fn all_reduce(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        if let Some(island) = &self.island {
            return island.all_reduce(xs);
        }
        let bytes = xs.elem_count() * xs.dtype().size_in_bytes();
        let element = Element::of(xs.dtype())
            .filter(|_| bytes > 0 && bytes.is_multiple_of(PACK_BYTES) && bytes <= self.max_bytes);
        let Some(element) = element else {
            let rows = xs.dims().iter().rev().skip(1).product::<usize>();
            super::warn_fallback_once("in-process push all-reduce", rows, || {
                format!(
                    "NCCL instead (dtype={:?} bytes={bytes} max={})",
                    xs.dtype(),
                    self.max_bytes
                )
            });
            return Ok(None);
        };
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let pointer = |t: &Tensor| match element {
            Element::F16 => device_ptr::<f16>(t),
            Element::F32 => device_ptr::<f32>(t),
        };
        let mut xs = xs.contiguous()?;
        // Ranks must not diverge on alignment, so an unaligned view is copied rather than sent to NCCL.
        if !pointer(&xs)?.is_multiple_of(PACK_BYTES as u64) {
            xs = xs.copy()?;
        }
        // Safety: the kernel writes every element.
        let out = unsafe { Tensor::empty(xs.shape(), xs.dtype(), xs.device())? };
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        let call = Call {
            input: pointer(&xs)?,
            output: pointer(&out)?,
            bytes,
            element,
        };
        self.launch(&call, dev.cuda_stream().cu_stream())?;
        super::gguf::runtime::retain_graph_tensors([&xs, &out])?;
        Ok(Some(out))
    }

    pub(crate) fn all_reduce_to(&self, xs: &Tensor, out_dtype: DType) -> Result<Option<Tensor>> {
        if let Some(island) = &self.island {
            return island.all_reduce_to(xs, out_dtype);
        }
        let Some(out) = self.all_reduce(xs)? else {
            return Ok(None);
        };
        if out.dtype() == out_dtype {
            Ok(Some(out))
        } else {
            out.to_dtype(out_dtype).map(Some)
        }
    }

    fn launch(&self, call: &Call, stream: sys::CUstream) -> Result<()> {
        let status = unsafe {
            ffi::mistralrs_v100_push_inproc_launch(
                call.input as *const c_void,
                call.output as *mut c_void,
                call.bytes as i64,
                call.element as i32,
                self.bases.as_ptr(),
                self.rank as i32,
                self.bases.len() as i32,
                stream,
            )
        };
        if status != 0 {
            candle_core::bail!("v100 in-process push all-reduce failed with CUDA status {status}");
        }
        Ok(())
    }

    pub(crate) fn gather_peers(&self) -> Option<super::V100GatherPeers> {
        if self.island.is_some() || self._buffers.is_empty() {
            return None;
        }
        if self._buffers.iter().any(|b| b.gather_base == 0) {
            return None;
        }
        let world = self._buffers.len();
        let mut layout = InProcGatherLayout::default();
        unsafe { ffi::mistralrs_v100_push_gather_layout(world as i32, &mut layout) };
        let own = self._buffers[self.rank].gather_base;
        let mut peers = super::V100GatherPeers {
            packets: [0; super::MAX_GATHER_RANKS],
            wide: [0; super::MAX_GATHER_RANKS],
            counters: own + layout.counters as u64,
            globals: own + layout.globals as u64,
            rank: self.rank as i32,
            world: world as i32,
            slot_elems: layout.slot_elems,
            wide_elems: layout.wide_elems,
            max_ctas: layout.max_ctas,
            max_globals: layout.max_globals,
        };
        for (rank, buf) in self._buffers.iter().enumerate() {
            peers.packets[rank] = buf.gather_base + layout.packets as u64;
            peers.wide[rank] = buf.gather_base + layout.wide as u64;
        }
        Some(peers)
    }
}

impl Drop for InProcessAllReduce {
    fn drop(&mut self) {
        // Kernels of this rank may still be pushing into peer buffers, which stay alive until the fields drop.
        let _ = self.context.synchronize();
    }
}

#[cfg(test)]
#[path = "push_allreduce_inproc_tests.rs"]
mod tests;
