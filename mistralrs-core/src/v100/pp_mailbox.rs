//! Pipeline-stage link on CUDA IPC mailboxes and a shared-memory token ring; see `cuda/v100/pp_mailbox.cu`.
#![allow(clippy::cast_possible_truncation)]

use std::ffi::c_void;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::bail;
use candle_core::cuda::cudarc::driver::sys::CUstream;
use candle_core::cuda::cudarc::driver::{result, sys, CudaContext, DriverError};
use candle_core::{Device, Result, Tensor};

use crate::cuda::qwen4_exp::dev_ptr;
use crate::pipeline_parallel::handoff::MailboxLayout;
use crate::pipeline_parallel::link::{endpoint_name, Endpoint};
use crate::pipeline_parallel::rendezvous::{fetch_payload, serve_payload};
use crate::pipeline_parallel::shm::{create_ring, open_ring, pid_alive, RingFile};
use crate::pipeline_parallel::token::{RingGeometry, TokenRecord, TokenRing};
use crate::pipeline_parallel::{
    HandoffSpec, PipelineStage, StageLink, StageTicket, HIDDEN_WAIT_TIMEOUT, TOKEN_WAIT_TIMEOUT,
};

const UNIT_BYTES: u64 = 16;
const SUMMARY_BYTES: usize = 24;
const STATUS_OK: u32 = 0;
const P2P_PIPELINE_MIN_DEPTH: usize = 2;
const P2P_STREAM_MIN_ROWS: usize = 64;
const P2P_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const P2P_DRAIN_POLL: Duration = Duration::from_millis(1);
const WAIT_EVENT_DEFAULT: sys::CUevent_wait_flags = sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT;
const MAX_CODEC_TAPS: usize = 4;

#[repr(C)]
pub(crate) struct Glm5PpPackDesc {
    pub streams_f32: *const f32,
    pub tap_in: [*const c_void; MAX_CODEC_TAPS],
    pub packed_out: *mut u32,
    pub total_rows: i32,
    pub row_start: i32,
    pub out_rows: i32,
    pub front_taps: i32,
}

#[repr(C)]
pub(crate) struct Glm5PpUnpackDesc {
    pub packed_in: *const u32,
    pub streams_out: *mut f32,
    pub tap_out: [*mut c_void; MAX_CODEC_TAPS],
    pub rows: i32,
    pub front_taps: i32,
    pub emit_taps: i32,
    pub pad: i32,
}

#[repr(C)]
struct PpSlotWaitDesc {
    local_slot: *mut c_void,
    status: *mut c_void,
    expected_seq: u64,
    timeout_ns: u64,
    rows: u32,
    fields: u32,
}

mod ffi {
    use std::ffi::c_void;

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    use super::{Glm5PpPackDesc, Glm5PpUnpackDesc, PpSlotWaitDesc};

    extern "C" {
        pub(super) fn mistralrs_v100_pp_handle_bytes() -> i32;
        pub(super) fn mistralrs_v100_pp_max_fields() -> i32;
        pub(super) fn mistralrs_v100_pp_alloc(
            bytes: u64,
            buffer: *mut *mut c_void,
            handle: *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_alloc_local(bytes: u64, buffer: *mut *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_pp_free(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_pp_open(
            handle: *const c_void,
            buffer: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_close(buffer: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_pp_send(
            src: *const *const c_void,
            bytes: *const u32,
            nfields: i32,
            remote_slot: *mut c_void,
            done: *mut u32,
            seq: u64,
            rows: u32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_recv(
            dst: *const *mut c_void,
            bytes: *const u32,
            nfields: i32,
            local_slot: *mut c_void,
            status: *mut c_void,
            expected_seq: u64,
            rows: u32,
            timeout_ns: u64,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_read_status(
            status: *const c_void,
            stream: CUstream,
            code: *mut u32,
            rows: *mut u32,
            observed_seq: *mut u64,
            waited_ns: *mut u64,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_post_header(
            remote_slot: *mut c_void,
            seq: u64,
            rows: u32,
            fields: u32,
            bytes: u64,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_pp_wait_slot(
            desc: *const PpSlotWaitDesc,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_pp_pack_scaled_f16(
            desc: *const Glm5PpPackDesc,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_pp_unpack_scaled_f16(
            desc: *const Glm5PpUnpackDesc,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_pp_unpack_f32_tapped(
            desc: *const Glm5PpUnpackDesc,
            stream: CUstream,
        ) -> i32;
    }
}

fn cuda_check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("pipeline mailbox {what} failed with CUDA status {status}");
    }
    Ok(())
}

fn check_cu(res: sys::CUresult) -> Result<()> {
    res.result().map_err(candle_core::Error::wrap)
}

fn wrap_drv(res: std::result::Result<(), DriverError>) -> Result<()> {
    res.map_err(candle_core::Error::wrap)
}

/// True only when all `(r, r + tp_size)` GPU pairs are visible here and report symmetric CUDA peer access.
pub(crate) fn probe_stage_peer_access(tp_size: usize) -> bool {
    if tp_size == 0 || result::init().is_err() {
        return false;
    }
    let Ok(count) = result::device::get_count() else {
        return false;
    };
    if (count as usize) < 2 * tp_size {
        return false;
    }
    for r in 0..tp_size {
        let (Ok(dev_a), Ok(dev_b)) = (
            result::device::get(r as i32),
            result::device::get((r + tp_size) as i32),
        ) else {
            return false;
        };
        let (mut fwd, mut rev) = (0i32, 0i32);
        let ok = unsafe {
            sys::cuDeviceCanAccessPeer(&mut fwd, dev_a, dev_b) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceCanAccessPeer(&mut rev, dev_b, dev_a) == sys::CUresult::CUDA_SUCCESS
        };
        if !ok || fwd != 1 || rev != 1 {
            return false;
        }
    }
    true
}

pub(crate) unsafe fn launch_pack_scaled_f16(desc: &Glm5PpPackDesc, stream: CUstream) -> Result<()> {
    cuda_check(
        ffi::mistralrs_v100_glm5_pp_pack_scaled_f16(desc, stream),
        "pack_scaled_f16",
    )
}

pub(crate) unsafe fn launch_unpack_scaled_f16(
    desc: &Glm5PpUnpackDesc,
    stream: CUstream,
) -> Result<()> {
    cuda_check(
        ffi::mistralrs_v100_glm5_pp_unpack_scaled_f16(desc, stream),
        "unpack_scaled_f16",
    )
}

pub(crate) unsafe fn launch_unpack_f32_tapped(
    desc: &Glm5PpUnpackDesc,
    stream: CUstream,
) -> Result<()> {
    cuda_check(
        ffi::mistralrs_v100_glm5_pp_unpack_f32_tapped(desc, stream),
        "unpack_f32_tapped",
    )
}

struct P2pSendLane {
    stream: sys::CUstream,
    ready: sys::CUevent,
    held: Mutex<Vec<Option<Vec<Tensor>>>>,
}

impl P2pSendLane {
    fn new(depth: usize) -> anyhow::Result<Self> {
        let stream = result::stream::create(result::stream::StreamKind::NonBlocking)?;
        let ready = match result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING) {
            Ok(ev) => ev,
            Err(err) => {
                unsafe {
                    let _ = result::stream::destroy(stream);
                }
                return Err(err.into());
            }
        };
        Ok(Self {
            stream,
            ready,
            held: Mutex::new((0..depth).map(|_| None).collect()),
        })
    }

    fn hold(&self, slot: usize, tensors: Vec<Tensor>) {
        self.held
            .lock()
            .expect("the P2P send lane lock is never poisoned")[slot] = Some(tensors);
    }

    fn drained(&self) -> bool {
        let start = Instant::now();
        loop {
            match unsafe { sys::cuStreamQuery(self.stream) } {
                sys::CUresult::CUDA_SUCCESS => return true,
                sys::CUresult::CUDA_ERROR_NOT_READY if start.elapsed() < P2P_DRAIN_TIMEOUT => {
                    std::thread::sleep(P2P_DRAIN_POLL);
                }
                _ => return false,
            }
        }
    }

    fn destroy(self) {
        unsafe {
            let _ = result::event::destroy(self.ready);
            let _ = result::stream::destroy(self.stream);
        }
    }
}

struct P2pRecvState {
    in_flight: Option<(StageTicket, usize, usize)>,
    pending_prev: Option<usize>,
    next_parity: usize,
}

struct P2pRecvLane {
    stream: sys::CUstream,
    device: sys::CUdeviceptr,
    uploaded: [sys::CUevent; 2],
    consumed: [sys::CUevent; 2],
    prev_compute: [sys::CUevent; 2],
    state: Mutex<P2pRecvState>,
}

impl P2pRecvLane {
    fn new(payload_bytes: usize) -> anyhow::Result<Self> {
        let new_ev = || result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let stream = result::stream::create(result::stream::StreamKind::NonBlocking)?;
        let uploaded = [new_ev()?, new_ev()?];
        let consumed = [new_ev()?, new_ev()?];
        let prev_compute = [new_ev()?, new_ev()?];
        let mut device: sys::CUdeviceptr = 0;
        if payload_bytes > 0 {
            if let Err(err) = unsafe { sys::cuMemAlloc_v2(&mut device, payload_bytes) }.result() {
                unsafe {
                    for ev in uploaded.into_iter().chain(consumed).chain(prev_compute) {
                        let _ = result::event::destroy(ev);
                    }
                    let _ = result::stream::destroy(stream);
                }
                return Err(err.into());
            }
        }
        Ok(Self {
            stream,
            device,
            uploaded,
            consumed,
            prev_compute,
            state: Mutex::new(P2pRecvState {
                in_flight: None,
                pending_prev: None,
                next_parity: 0,
            }),
        })
    }

    fn drained(&self) -> bool {
        let start = Instant::now();
        loop {
            let queries = unsafe {
                [
                    sys::cuStreamQuery(self.stream),
                    sys::cuEventQuery(self.consumed[0]),
                    sys::cuEventQuery(self.consumed[1]),
                    sys::cuEventQuery(self.prev_compute[0]),
                    sys::cuEventQuery(self.prev_compute[1]),
                ]
            };
            if queries.iter().all(|&q| q == sys::CUresult::CUDA_SUCCESS) {
                return true;
            }
            if queries.iter().all(|&q| {
                q == sys::CUresult::CUDA_SUCCESS || q == sys::CUresult::CUDA_ERROR_NOT_READY
            }) && start.elapsed() < P2P_DRAIN_TIMEOUT
            {
                std::thread::sleep(P2P_DRAIN_POLL);
            } else {
                return false;
            }
        }
    }

    fn destroy(self) {
        unsafe {
            for ev in self
                .uploaded
                .into_iter()
                .chain(self.consumed)
                .chain(self.prev_compute)
            {
                let _ = result::event::destroy(ev);
            }
            let _ = result::stream::destroy(self.stream);
            if self.device != 0 {
                let _ = sys::cuMemFree_v2(self.device);
            }
        }
    }
}

/// This rank's receive buffer from the previous stage.
struct ReceiveSide {
    buffer: *mut c_void,
    _server: JoinHandle<()>,
}

/// This rank's open view of the next stage's receive buffer, and the counter its send kernel finishes with.
struct SendSide {
    remote: *mut c_void,
    done: *mut u32,
}

pub(crate) struct CudaStageLink {
    spec: HandoffSpec,
    layout: MailboxLayout,
    receive: Option<ReceiveSide>,
    send: Option<SendSide>,
    send_lane: Option<P2pSendLane>,
    recv_lane: Option<P2pRecvLane>,
    ring: TokenRing,
    _ring_file: Option<RingFile>,
    context: Arc<CudaContext>,
}

// Safety: raw device pointers and driver streams/events stay valid until `drop` and are accessed under the CUDA driver.
unsafe impl Send for CudaStageLink {}
unsafe impl Sync for CudaStageLink {}

fn layout_summary(layout: &MailboxLayout) -> [u8; SUMMARY_BYTES] {
    let mut out = [0u8; SUMMARY_BYTES];
    out[0..8].copy_from_slice(&(layout.total_bytes() as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(layout.depth as u64).to_le_bytes());
    out[16..24].copy_from_slice(&(layout.max_rows as u64).to_le_bytes());
    out
}

fn stream_of(device: &Device) -> Result<CUstream> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
}

fn contiguous_aligned(t: &Tensor) -> Result<Tensor> {
    let t = t.contiguous()?;
    if dev_ptr(&t)? % UNIT_BYTES == 0 {
        Ok(t)
    } else {
        t.copy()
    }
}

unsafe fn copy_peer_or_uva(
    dst: sys::CUdeviceptr,
    src: sys::CUdeviceptr,
    bytes: usize,
    ctx: sys::CUcontext,
    stream: sys::CUstream,
) -> Result<()> {
    let res = sys::cuMemcpyPeerAsync(dst, ctx, src, ctx, bytes, stream);
    if res == sys::CUresult::CUDA_ERROR_INVALID_VALUE {
        return check_cu(sys::cuMemcpyAsync(dst, src, bytes, stream));
    }
    check_cu(res)
}

impl CudaStageLink {
    /// Sets up this rank's side of both boundaries and of the token ring; blocks until the peers are up.
    pub(crate) fn connect(
        stage: &PipelineStage,
        spec: &HandoffSpec,
        max_rows: usize,
        depth: NonZeroUsize,
        rank: usize,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread()?;
        let fields = unsafe { ffi::mistralrs_v100_pp_max_fields() } as usize;
        if spec.fields().len() > fields {
            bail!(
                "a handoff of {} fields exceeds the mailbox limit of {fields}",
                spec.fields().len()
            );
        }
        let layout = MailboxLayout::new(spec, max_rows, depth);
        let session = stage.session();

        let (ring, ring_file) = if stage.is_last() && rank == 0 {
            let (ring, file) = create_ring(session, RingGeometry::standard())?;
            (ring, Some(file))
        } else {
            (open_ring(session)?, None)
        };

        let handle_bytes = unsafe { ffi::mistralrs_v100_pp_handle_bytes() } as usize;
        let receive = if stage.is_first() {
            None
        } else {
            let mut buffer = std::ptr::null_mut();
            let mut payload = vec![0u8; handle_bytes + SUMMARY_BYTES];
            let status = unsafe {
                ffi::mistralrs_v100_pp_alloc(
                    layout.total_bytes() as u64,
                    &mut buffer,
                    payload.as_mut_ptr().cast(),
                )
            };
            if status != 0 {
                bail!(
                    "cannot allocate a {} byte pipeline mailbox: CUDA status {status}",
                    layout.total_bytes()
                );
            }
            payload[handle_bytes..].copy_from_slice(&layout_summary(&layout));
            let name = endpoint_name(session, Endpoint::Mailbox, stage.index(), Some(rank));
            Some(ReceiveSide {
                buffer,
                _server: serve_payload(&name, payload)?,
            })
        };

        let send = match stage.downstream() {
            None => None,
            Some(next) => {
                let name = endpoint_name(session, Endpoint::Mailbox, next, Some(rank));
                let payload = fetch_payload(&name, handle_bytes + SUMMARY_BYTES)?;
                if payload[handle_bytes..] != layout_summary(&layout) {
                    bail!(
                        "stage {next} rank {rank} sized its mailbox differently (same model code, rows and depth are required)"
                    );
                }
                let mut remote = std::ptr::null_mut();
                let status =
                    unsafe { ffi::mistralrs_v100_pp_open(payload.as_ptr().cast(), &mut remote) };
                if status != 0 {
                    bail!(
                        "cannot open the next stage's mailbox (CUDA status {status}); the two GPUs need peer access"
                    );
                }
                let mut done = std::ptr::null_mut();
                let status = unsafe {
                    ffi::mistralrs_v100_pp_alloc_local(size_of::<u32>() as u64, &mut done)
                };
                if status != 0 {
                    bail!("cannot allocate the send counter: CUDA status {status}");
                }
                Some(SendSide {
                    remote,
                    done: done.cast(),
                })
            }
        };
        let send_lane = if send.is_some() && layout.depth >= P2P_PIPELINE_MIN_DEPTH {
            Some(P2pSendLane::new(layout.depth)?)
        } else {
            None
        };
        let recv_lane = if receive.is_some()
            && spec.fields().len() == 1
            && layout.depth >= P2P_PIPELINE_MIN_DEPTH
        {
            Some(P2pRecvLane::new(spec.fields()[0].bytes(max_rows))?)
        } else {
            None
        };
        tracing::info!(
            "[pp] stage {} rank {rank} mailbox ready: {} slots of up to {} rows",
            stage.index(),
            layout.depth,
            layout.max_rows
        );
        Ok(Self {
            spec: spec.clone(),
            layout,
            receive,
            send,
            send_lane,
            recv_lane,
            ring,
            _ring_file: ring_file,
            context,
        })
    }

    fn bind(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)
    }

    fn read_slot_status(
        &self,
        receive: &ReceiveSide,
        slot: usize,
        stream: CUstream,
        ticket: StageTicket,
    ) -> Result<()> {
        let status_ptr = unsafe {
            receive
                .buffer
                .cast::<u8>()
                .add(self.layout.status_offset(slot))
        };
        let (mut code, mut rows, mut observed, mut waited) = (0u32, 0u32, 0u64, 0u64);
        let status = unsafe {
            ffi::mistralrs_v100_pp_read_status(
                status_ptr.cast(),
                stream,
                &mut code,
                &mut rows,
                &mut observed,
                &mut waited,
            )
        };
        cuda_check(status, "status read")?;
        if code != STATUS_OK {
            candle_core::bail!(
                "pipeline handoff for forward {} failed: code {code}, saw sequence {observed} with {rows} rows after {waited} ns",
                ticket.forward
            );
        }
        Ok(())
    }
}

impl Drop for CudaStageLink {
    fn drop(&mut self) {
        let bound = self.context.bind_to_thread().is_ok();
        if let Some(lane) = self.send_lane.take() {
            if bound && lane.drained() {
                lane.destroy();
            } else {
                std::mem::forget(lane);
                std::mem::forget(self.send.take());
            }
        }
        if let Some(lane) = self.recv_lane.take() {
            if bound && lane.drained() {
                lane.destroy();
            } else {
                std::mem::forget(lane);
                std::mem::forget(self.receive.take());
            }
        }
        if !bound {
            return;
        }
        unsafe {
            if let Some(send) = &self.send {
                ffi::mistralrs_v100_pp_close(send.remote);
                ffi::mistralrs_v100_pp_free(send.done.cast());
            }
            if let Some(receive) = &self.receive {
                ffi::mistralrs_v100_pp_free(receive.buffer);
            }
        }
    }
}

impl StageLink for CudaStageLink {
    fn send_hidden(&self, ticket: StageTicket, rows: usize, fields: &[&Tensor]) -> Result<()> {
        let Some(send) = &self.send else {
            candle_core::bail!("the last stage has no next stage to send to");
        };
        self.layout
            .check_rows(rows)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        self.bind()?;
        let slot = self.layout.slot_of(ticket);
        let remote_slot = unsafe {
            send.remote
                .cast::<u8>()
                .add(self.layout.header_offset(slot))
        };
        if rows >= P2P_STREAM_MIN_ROWS {
            if let Some(lane) = &self.send_lane {
                let compact = crate::models::glm5_next::pp_scaled::take_compact_send();
                let owned = fields
                    .iter()
                    .map(|t| {
                        if compact {
                            t.contiguous()
                        } else {
                            t.force_contiguous()
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let compute_stream = stream_of(owned[0].device())?;
                let remote_payload = unsafe {
                    send.remote
                        .cast::<u8>()
                        .add(self.layout.payload_offset(slot))
                } as sys::CUdeviceptr;
                let cu_ctx = self.context.cu_ctx();
                let mut offset = 0usize;
                unsafe {
                    wrap_drv(result::event::record(lane.ready, compute_stream))?;
                    wrap_drv(result::stream::wait_event(
                        lane.stream,
                        lane.ready,
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    for (tensor, field) in owned.iter().zip(self.spec.fields()) {
                        let field_bytes = field.bytes(rows);
                        copy_peer_or_uva(
                            remote_payload + offset as sys::CUdeviceptr,
                            dev_ptr(tensor)? as sys::CUdeviceptr,
                            field_bytes,
                            cu_ctx,
                            lane.stream,
                        )?;
                        offset += field_bytes;
                    }
                    let status = ffi::mistralrs_v100_pp_post_header(
                        remote_slot.cast(),
                        ticket.forward + 1,
                        rows as u32,
                        owned.len() as u32,
                        offset as u64,
                        lane.stream,
                    );
                    cuda_check(status, "post_header")?;
                }
                lane.hold(slot, owned);
                return Ok(());
            }
        }
        let _ = crate::models::glm5_next::pp_scaled::take_compact_send();
        let tensors = fields
            .iter()
            .map(|t| contiguous_aligned(t))
            .collect::<Result<Vec<_>>>()?;
        let pointers = tensors
            .iter()
            .map(|t| dev_ptr(t).map(|p| p as *const c_void))
            .collect::<Result<Vec<_>>>()?;
        let bytes = self
            .spec
            .fields()
            .iter()
            .map(|f| f.bytes(rows) as u32)
            .collect::<Vec<_>>();
        let stream = stream_of(tensors[0].device())?;
        let status = unsafe {
            ffi::mistralrs_v100_pp_send(
                pointers.as_ptr(),
                bytes.as_ptr(),
                pointers.len() as i32,
                remote_slot.cast(),
                send.done,
                ticket.forward + 1,
                rows as u32,
                stream,
            )
        };
        cuda_check(status, "send")
    }

    fn recv_hidden(
        &self,
        ticket: StageTicket,
        rows: usize,
        device: &Device,
    ) -> Result<Vec<Tensor>> {
        let Some(receive) = &self.receive else {
            candle_core::bail!("the first stage has no previous stage to receive from");
        };
        self.layout
            .check_rows(rows)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        self.bind()?;
        let slot = self.layout.slot_of(ticket);
        let base = receive.buffer.cast::<u8>();
        let (local_slot, status_ptr) = unsafe {
            (
                base.add(self.layout.header_offset(slot)),
                base.add(self.layout.status_offset(slot)),
            )
        };
        if rows >= P2P_STREAM_MIN_ROWS {
            if let Some(lane) = &self.recv_lane {
                let field = self.spec.fields()[0];
                let bytes = field.bytes(rows);
                let compute_stream = stream_of(device)?;
                let mut state = lane
                    .state
                    .lock()
                    .expect("the P2P receive lane lock is never poisoned");
                if state.in_flight.is_some() {
                    candle_core::bail!(
                        "a second streamed P2P handoff started before the previous one finished"
                    );
                }
                let parity = state.next_parity;
                let other = parity ^ 1;
                let payload_ptr =
                    unsafe { base.add(self.layout.payload_offset(slot)) } as sys::CUdeviceptr;
                let wait_desc = PpSlotWaitDesc {
                    local_slot: local_slot.cast(),
                    status: status_ptr.cast(),
                    expected_seq: ticket.forward + 1,
                    timeout_ns: HIDDEN_WAIT_TIMEOUT.as_nanos() as u64,
                    rows: rows as u32,
                    fields: 1,
                };
                unsafe {
                    wrap_drv(result::stream::wait_event(
                        lane.stream,
                        lane.consumed[other],
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    cuda_check(
                        ffi::mistralrs_v100_pp_wait_slot(&wait_desc, lane.stream),
                        "wait_slot",
                    )?;
                    wrap_drv(result::memcpy_dtod_async(
                        lane.device,
                        payload_ptr,
                        bytes,
                        lane.stream,
                    ))?;
                    wrap_drv(result::event::record(lane.uploaded[parity], lane.stream))?;
                    if let Some(comm_stream) =
                        crate::models::glm5_next::pp_scaled::take_armed_recv_stream()
                    {
                        wrap_drv(result::stream::wait_event(
                            comm_stream as sys::CUstream,
                            lane.uploaded[parity],
                            WAIT_EVENT_DEFAULT,
                        ))?;
                        crate::models::glm5_next::pp_scaled::deliver_recv_lease(
                            lane.device as u64,
                            lane.consumed[parity] as usize,
                        );
                        state.in_flight = Some((ticket, slot, parity));
                        state.next_parity = other;
                        return Ok(Vec::new());
                    }
                    let out = Tensor::empty((rows, field.row_elems), field.dtype, device)?;
                    wrap_drv(result::stream::wait_event(
                        compute_stream,
                        lane.uploaded[parity],
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    wrap_drv(result::memcpy_dtod_async(
                        dev_ptr(&out)?,
                        lane.device,
                        bytes,
                        compute_stream,
                    ))?;
                    wrap_drv(result::event::record(lane.consumed[parity], compute_stream))?;
                    state.in_flight = Some((ticket, slot, parity));
                    state.next_parity = other;
                    return Ok(vec![out]);
                }
            }
        }
        let outputs = self
            .spec
            .fields()
            .iter()
            .map(|f| unsafe { Tensor::empty((rows, f.row_elems), f.dtype, device) })
            .collect::<Result<Vec<_>>>()?;
        let pointers = outputs
            .iter()
            .map(|t| dev_ptr(t).map(|p| p as *mut c_void))
            .collect::<Result<Vec<_>>>()?;
        let bytes = self
            .spec
            .fields()
            .iter()
            .map(|f| f.bytes(rows) as u32)
            .collect::<Vec<_>>();
        let status = unsafe {
            ffi::mistralrs_v100_pp_recv(
                pointers.as_ptr(),
                bytes.as_ptr(),
                pointers.len() as i32,
                local_slot.cast(),
                status_ptr.cast(),
                ticket.forward + 1,
                rows as u32,
                HIDDEN_WAIT_TIMEOUT.as_nanos() as u64,
                stream_of(device)?,
            )
        };
        cuda_check(status, "receive")?;
        Ok(outputs)
    }

    fn check_hidden(&self, ticket: StageTicket, device: &Device) -> Result<()> {
        let Some(receive) = &self.receive else {
            return Ok(());
        };
        self.bind()?;
        let compute_stream = stream_of(device)?;
        crate::models::glm5_next::pp_scaled::on_check_hidden(compute_stream as usize)?;
        let streamed = self.recv_lane.as_ref().and_then(|lane| {
            let mut state = lane
                .state
                .lock()
                .expect("the P2P receive lane lock is never poisoned");
            match state.in_flight {
                Some((in_flight, slot, parity)) if in_flight == ticket => {
                    state.in_flight = None;
                    let prev = state.pending_prev.replace(parity);
                    Some((lane, slot, parity, prev))
                }
                _ => None,
            }
        });
        if let Some((lane, slot, parity, prev)) = streamed {
            unsafe {
                wrap_drv(result::event::record(
                    lane.prev_compute[parity],
                    compute_stream,
                ))?;
                wrap_drv(result::event::synchronize(lane.uploaded[parity]))?;
                if let Some(prev_idx) = prev {
                    wrap_drv(result::event::synchronize(lane.prev_compute[prev_idx]))?;
                }
            }
            return self.read_slot_status(receive, slot, lane.stream, ticket);
        }
        if let Some(lane) = &self.recv_lane {
            check_cu(unsafe { sys::cuStreamSynchronize(lane.stream) })?;
            let mut state = lane
                .state
                .lock()
                .expect("the P2P receive lane lock is never poisoned");
            state.in_flight = None;
            state.pending_prev = None;
        }
        let slot = self.layout.slot_of(ticket);
        self.read_slot_status(receive, slot, compute_stream, ticket)
    }

    fn publish_tokens(&self, record: &TokenRecord) -> Result<()> {
        let payload = record.encode().map_err(candle_core::Error::wrap)?;
        self.ring
            .publish(record.sample, &payload)
            .map_err(candle_core::Error::wrap)
    }

    fn receive_tokens(&self, sample: u64, rows: usize) -> Result<TokenRecord> {
        let writer = self.ring.writer_pid();
        let payload = self
            .ring
            .wait(sample, TOKEN_WAIT_TIMEOUT, || pid_alive(writer))
            .map_err(candle_core::Error::wrap)?;
        let record = TokenRecord::decode(&payload).map_err(candle_core::Error::wrap)?;
        if record.rows.len() != rows {
            candle_core::bail!(
                "token record {sample} has {} rows where this stage scheduled {rows}",
                record.rows.len()
            );
        }
        Ok(record)
    }
}
