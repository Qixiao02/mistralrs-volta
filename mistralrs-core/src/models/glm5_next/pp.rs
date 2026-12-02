//! PP2xTP4 driver: stage processes linked through the pipeline_parallel module, with the two-process real-weight tests.
//!
//! Each stage is a process of four tensor-parallel ranks. Rank r of stage 0 hands the replicated residual streams to rank r
//! of stage 1 (in quarters of the rows when they are long, which the receiving group gathers over NVLink), through CUDA IPC
//! mailboxes or pinned host memory, and the last stage samples and returns the tokens through the token ring, so every rank
//! of every stage runs the same sequence of passes.

use std::{
    collections::VecDeque, num::NonZeroUsize, ops::Range, str::FromStr, sync::Arc, time::Instant,
};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{
    cuda_backend::cudarc::driver::{sys::CUevent_flags, CudaEvent},
    DType, Device, Tensor, D,
};
use mistralrs_quant::distributed::AllGather;

use super::{
    chunk_policy::{ChunkPolicy, PassBudget},
    config::Glm5NextKvFormat,
    model::{prefill_chunk_rows, Glm5NextCache, Glm5NextModel, STAGED_PREFILL_CHUNK_ROWS},
    pass_route::PassKind,
    prefill_probe::{PassSample, Phase},
    stage::{stage_layers, Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec},
    tuning::{glm5_next_tuning, Glm5NextTuning},
};
use crate::{
    pipeline_parallel::{
        link::{with_links, StageHello},
        HandoffField, HandoffSpec, LayerSplit, PipelineSchedule, PipelineStage, RowOutcome,
        SessionName, StageForward, StageLink, StageRuntime, PIPELINE_PROTOCOL_VERSION,
    },
    sampler::Logprobs,
    v100::pp_mailbox::CudaStageLink,
};

pub const STAGES: usize = 2;
pub const STAGE_TP_WORLD: usize = 4;
pub const STREAMS_FIELD: &str = "streams";
pub const MODEL_NAME: &str = "glm5_next";
pub const PP_SESSION: &str = "glm5pp";
pub const TRANSPORT_ENV: &str = "GLM5_PP_TRANSPORT";
pub const DEFAULT_MAILBOX_DEPTH: usize = 2;
// One PP2xTP4 prefill pass is at most STAGED_PREFILL_CHUNK_ROWS rows, keeping mailbox buffers at 256 MiB.
pub const MAILBOX_ROWS: usize = STAGED_PREFILL_CHUNK_ROWS;
pub const TAIL_MIN_ROWS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageIndex {
    First,
    Last,
}

impl StageIndex {
    pub const fn index(self) -> usize {
        match self {
            Self::First => 0,
            Self::Last => STAGES - 1,
        }
    }
}

impl FromStr for StageIndex {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "0" | "first" => Ok(Self::First),
            "1" | "last" => Ok(Self::Last),
            other => Err(format!("pipeline stage {other:?} must be 0 or 1")),
        }
    }
}

/// How the residual streams cross between stages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Transport {
    #[default]
    Auto,
    /// CUDA IPC mailboxes written by the sending GPU; needs fast peer access between the two GPUs.
    Ipc,
    /// Pinned host memory shared by the two processes, moved by the copy engines.
    Host,
}

impl Transport {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ipc => "ipc",
            Self::Host => "host",
        }
    }

    pub const fn resolve(self, p2p_ok: bool) -> Self {
        match self {
            Self::Auto => {
                if p2p_ok {
                    Self::Ipc
                } else {
                    Self::Host
                }
            }
            other => other,
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var(TRANSPORT_ENV) {
            Ok(raw) => raw
                .parse::<Self>()
                .map_err(|e| anyhow::anyhow!("{TRANSPORT_ENV}={raw:?}: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(e) => Err(e.into()),
        }
    }
}

impl FromStr for Transport {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ipc" | "p2p" => Ok(Self::Ipc),
            "host" | "pcie" => Ok(Self::Host),
            other => Err(format!("transport {other:?} must be auto, ipc, or host")),
        }
    }
}

/// Whether a long pass is handed over whole by every rank, or in one quarter of its rows per rank and gathered again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffMode {
    Whole,
    Sliced,
}

impl HandoffMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Sliced => "sliced",
        }
    }
}

impl FromStr for HandoffMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "whole" => Ok(Self::Whole),
            "sliced" => Ok(Self::Sliced),
            other => Err(format!("handoff mode {other:?} must be whole or sliced")),
        }
    }
}

/// Passes with fewer rows than this are always handed over whole.
pub const SLICE_MIN_ROWS: usize = 4;

/// Rows each rank hands over for a pass of `rows` rows, when it hands over a slice.
pub fn slice_rows(mode: HandoffMode, rows: usize, tp_size: usize) -> Option<usize> {
    (mode == HandoffMode::Sliced && tp_size > 1 && rows >= SLICE_MIN_ROWS)
        .then(|| rows.div_ceil(tp_size))
}

/// Rows a mailbox slot must hold for passes of up to `pass_rows` rows.
pub fn mailbox_rows(mode: HandoffMode, pass_rows: usize, tp_size: usize) -> usize {
    match mode {
        HandoffMode::Whole => pass_rows,
        HandoffMode::Sliced => pass_rows.div_ceil(tp_size).max(SLICE_MIN_ROWS),
    }
}

/// What one stage process runs: its layers, its role and its place in the pipeline.
#[derive(Clone, Debug)]
pub struct StagePlan {
    pub index: StageIndex,
    pub spec: Glm5NextStageSpec,
    pub pipeline: PipelineStage,
}

/// The plan of one stage; `boundary` is the first layer of stage 1, by default where the model splits its routed layers evenly.
pub fn stage_plan(
    index: StageIndex,
    num_layers: usize,
    boundary: Option<usize>,
    session: SessionName,
) -> Result<StagePlan> {
    let split = boundary.unwrap_or_else(|| stage_layers(num_layers, STAGES, 0).end);
    ensure!(
        (1..num_layers).contains(&split),
        "the pipeline boundary {split} is outside 1..{num_layers}"
    );
    let layers = match index {
        StageIndex::First => 0..split,
        StageIndex::Last => split..num_layers,
    };
    let pipeline = PipelineStage::new(
        index.index(),
        STAGES,
        LayerSplit::Boundaries(vec![split]),
        session,
    )?;
    ensure!(
        pipeline.layers(num_layers)? == layers,
        "the pipeline split {:?} disagrees with the stage layers {layers:?}",
        pipeline.layers(num_layers)?
    );
    let spec = Glm5NextStageSpec {
        layers,
        embed: pipeline.is_first(),
        head: pipeline.is_last(),
    };
    Ok(StagePlan {
        index,
        spec,
        pipeline,
    })
}

/// The residual streams of every row: `streams * hidden` elements, replicated on all ranks of the stage.
pub fn handoff_spec(row_elems: usize, dtype: DType) -> Result<HandoffSpec> {
    Ok(HandoffSpec::new(vec![HandoffField {
        name: STREAMS_FIELD,
        dtype,
        row_elems,
    }])?)
}

/// Token ranges of the passes that prefill `len` tokens of each of `batch` sequences: the model's own chunking, with a
/// pass taking at most `pass_rows` rows.
pub fn chunk_plan(
    batch: usize,
    len: usize,
    cache_tokens: usize,
    pass_rows: usize,
) -> Vec<Range<usize>> {
    let rows = prefill_chunk_rows(batch, cache_tokens).min(pass_rows);
    let step = (rows / batch.max(1)).max(1);
    (0..len)
        .step_by(step)
        .map(|start| start..(start + step).min(len))
        .collect()
}

/// Pipelined prefill ranges for `batch` sequences of `len` tokens, using a ramp-up head chunk and clean tail drain.
pub fn pipelined_chunk_plan(batch: usize, len: usize, max_rows: usize) -> Vec<Range<usize>> {
    let b = batch.max(1);
    let limit = (max_rows / b).max(1);
    if len == 0 {
        return Vec::new();
    }
    if b == 1 {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < len {
            let step =
                crate::pipeline::glm5_next_hf::plan::next_pipelined_chunk(pos, len - pos, limit);
            out.push(pos..pos + step);
            pos += step;
        }
        return out;
    }
    let min_tok = (TAIL_MIN_ROWS / b).max(1);
    let sliver_tok = (SLICE_MIN_ROWS / b).max(1);
    if limit <= min_tok || len <= min_tok {
        return (0..len)
            .step_by(limit)
            .map(|start| start..(start + limit).min(len))
            .collect();
    }
    let half = (limit / 2).max(min_tok);
    let drain = if len < 2 * half { min_tok } else { half };
    let body = if len <= 2 * limit { drain } else { limit };
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < len {
        let rem = len - pos;
        let step = if rem <= limit && rem < drain + sliver_tok {
            rem
        } else if rem < 2 * drain {
            drain.min(rem.saturating_sub(sliver_tok).max(1)).min(limit)
        } else {
            body.min(rem - drain).min(limit)
        };
        out.push(pos..pos + step);
        pos += step;
    }
    out
}

/// Handoffs a stage has sent whose consumption the next stage has not yet reported; bounded by the mailbox depth.
#[derive(Debug)]
pub struct AckWindow {
    depth: usize,
    pending: VecDeque<usize>,
}

impl AckWindow {
    pub fn new(depth: NonZeroUsize) -> Self {
        Self {
            depth: depth.get(),
            pending: VecDeque::new(),
        }
    }

    /// Whether every mailbox slot still holds a handoff nobody confirmed.
    pub fn must_wait(&self) -> bool {
        self.pending.len() >= self.depth
    }

    /// Records a send whose answer carries `record_rows` rows.
    pub fn sent(&mut self, record_rows: usize) {
        self.pending.push_back(record_rows);
    }

    /// The row count of the oldest unconfirmed handoff's answer, now taken as confirmed.
    pub fn acked(&mut self) -> Option<usize> {
        self.pending.pop_front()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn depth(&self) -> usize {
        self.depth
    }
}

pub fn sampled_outcome(token: u32) -> RowOutcome {
    RowOutcome::Sampled(Logprobs {
        token,
        logprob: 0.0,
        bytes: None,
        top_logprobs: None,
    })
}

pub fn tokens_of(outcomes: &[RowOutcome]) -> Result<Vec<u32>> {
    outcomes
        .iter()
        .map(|outcome| match outcome {
            RowOutcome::Sampled(logprobs) => Ok(logprobs.token),
            RowOutcome::Failed(reason) => bail!("the last stage failed to sample: {reason}"),
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Comparison {
    Same,
    Diverged {
        step: usize,
        got: u32,
        expected: u32,
    },
    Length {
        got: usize,
        expected: usize,
    },
}

pub fn compare_ids(got: &[u32], expected: &[u32]) -> Comparison {
    match got.iter().zip(expected).position(|(a, b)| a != b) {
        Some(step) => Comparison::Diverged {
            step,
            got: got[step],
            expected: expected[step],
        },
        None if got.len() != expected.len() => Comparison::Length {
            got: got.len(),
            expected: expected.len(),
        },
        None => Comparison::Same,
    }
}

/// The best and second-best logit of a vocabulary row, with the index of the best.
pub fn top_two(row: &[f32]) -> (usize, f32, f32) {
    let (mut best, mut first, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > first {
            second = first;
            (best, first) = (i, v);
        } else if v > second {
            second = v;
        }
    }
    (best, first, second)
}

/// Everything one rank needs to join the pipeline once its model is loaded.
pub struct LinkSetup<'a> {
    pub plan: &'a StagePlan,
    pub num_layers: usize,
    pub spec: HandoffSpec,
    pub max_rows: usize,
    pub depth: NonZeroUsize,
    pub rank: usize,
    pub tp_size: usize,
    pub transport: Transport,
    pub handoff: HandoffMode,
    pub device: &'a Device,
}

/// Checks that both stages describe the same pipeline (rank 0 only), then opens this rank's mailboxes and the token ring.
/// The link follows the switches declared for the process.
pub fn connect_stage(setup: LinkSetup<'_>) -> Result<StageRuntime> {
    connect_stage_tuned(setup, glm5_next_tuning())
}

/// [`connect_stage`] under explicit switches. Both stages must hold the same ones, since each cuts prompts into passes
/// by them; the first exchange between the stage masters checks it.
pub fn connect_stage_tuned(setup: LinkSetup<'_>, tuning: Glm5NextTuning) -> Result<StageRuntime> {
    connect_stage_serving(setup, tuning, "")
}

/// [`connect_stage_tuned`] for a server: `serving` names the switches that decide which passes a stage runs when, so
/// both stages must give the same text.
pub fn connect_stage_serving(
    setup: LinkSetup<'_>,
    tuning: Glm5NextTuning,
    serving: &str,
) -> Result<StageRuntime> {
    connect_stage_serving_dynamic(setup, tuning, serving).map(|(runtime, _)| runtime)
}

pub(crate) fn connect_stage_serving_dynamic(
    setup: LinkSetup<'_>,
    tuning: Glm5NextTuning,
    serving: &str,
) -> Result<(
    StageRuntime,
    Option<Arc<dyn crate::pipeline::glm5_next_hf::plan::DynamicStageLink>>,
)> {
    let LinkSetup {
        plan,
        num_layers,
        spec,
        max_rows,
        depth,
        rank,
        tp_size,
        transport,
        handoff,
        device,
    } = setup;
    let stage = &plan.pipeline;
    let transport = transport.resolve(super::pp_scaled::probe_local_stage_p2p(tp_size));
    if rank == 0 {
        let layer_ranges = (0..STAGES)
            .map(|s| stage.layers_of(s, num_layers).map(|r| (r.start, r.end)))
            .collect::<Result<Vec<_>, _>>()?;
        let hello = StageHello {
            protocol: PIPELINE_PROTOCOL_VERSION,
            session: stage.session().to_string(),
            count: STAGES,
            num_layers,
            layer_ranges,
            tp_size,
            handoff: spec
                .fields()
                .iter()
                .map(|f| (f.name.to_string(), format!("{:?}", f.dtype), f.row_elems))
                .collect(),
            max_rows,
            model: format!(
                "{MODEL_NAME}/{}/{}/{depth}/{tuning}/{serving}",
                transport.label(),
                handoff.label()
            ),
        };
        with_links(|links| links.hello(&hello))?;
    }
    let schedule = if depth.get() == 1 {
        PipelineSchedule::Lockstep
    } else {
        PipelineSchedule::Interleaved { depth }
    };
    let (link, dynamic): (
        Arc<dyn StageLink>,
        Option<Arc<dyn crate::pipeline::glm5_next_hf::plan::DynamicStageLink>>,
    ) = match transport {
        Transport::Ipc => (
            Arc::new(CudaStageLink::connect(
                stage,
                &spec,
                max_rows,
                schedule.depth(),
                rank,
                device,
            )?),
            None,
        ),
        #[cfg(unix)]
        Transport::Host | Transport::Auto => {
            let host = Arc::new(host_link::HostStageLink::connect(
                host_link::HostLinkSetup {
                    stage,
                    spec: &spec,
                    max_rows,
                    depth: schedule.depth(),
                    rank,
                    device,
                    copy: tuning.handoff_copy,
                },
            )?);
            let dyn_link: Arc<dyn crate::pipeline::glm5_next_hf::plan::DynamicStageLink> =
                host.clone();
            (host, Some(dyn_link))
        }
        #[cfg(not(unix))]
        Transport::Host | Transport::Auto => {
            bail!("host shared-memory stage transport requires unix")
        }
    };
    let runtime = StageRuntime::new(
        stage.clone(),
        num_layers,
        spec,
        schedule,
        link,
        device.clone(),
        rank,
    )?;
    Ok((runtime, dynamic))
}

/// Hand-off through pinned host memory shared by the two stage processes: a stream-ordered copy of the payload to the
/// shared file and a stream memory write of the flag on the sending GPU, a stream memory wait on the flag and a copy back on
/// the receiving one. Needed when the stages sit on different NVLink cliques, where CUDA peer access crawls.
#[cfg(unix)]
pub mod host_link {
    use std::{
        ffi::c_void,
        fs::{File, OpenOptions},
        num::NonZeroUsize,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicU64, Ordering},
            Arc, Mutex,
        },
        time::{Duration, Instant},
    };

    use anyhow::{bail, ensure, Result};
    use candle_core::{
        cuda_backend::cudarc::driver::{result, sys, CudaContext, DriverError},
        Device, Tensor,
    };
    use memmap2::MmapMut;

    use crate::{
        cuda::qwen4_exp::dev_ptr,
        models::glm5_next::{
            pass_route::{handoff_route, CopyRoute},
            tuning::HandoffCopy,
        },
        pipeline_parallel::{
            handoff::MailboxLayout,
            shm::{create_ring, open_ring, pid_alive, ring_path, RingFile},
            token::{RingGeometry, TokenRecord, TokenRing},
            HandoffSpec, PipelineStage, SessionName, StageLink, StageTicket, RENDEZVOUS_TIMEOUT,
            TOKEN_WAIT_TIMEOUT,
        },
    };

    const PAGE_BYTES: usize = 4096;
    const REGISTER_PORTABLE_DEVICEMAP: u32 = 0x1 | 0x2;
    const WAIT_VALUE_GEQ: u32 = 0;
    const WRITE_VALUE_DEFAULT: u32 = 0;
    const FILE_RETRY: Duration = Duration::from_millis(50);
    const WAIT_EVENT_DEFAULT: sys::CUevent_wait_flags =
        sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT;
    // How long a link going away gives a copy that is under way; one pass's copy takes some 20 ms.
    const COPY_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
    const COPY_DRAIN_POLL: Duration = Duration::from_millis(1);
    const RECV_PIPELINE_MIN_DEPTH: usize = 2;

    fn check(result: sys::CUresult) -> candle_core::Result<()> {
        result.result().map_err(candle_core::Error::wrap)
    }

    fn wrap(result: std::result::Result<(), DriverError>) -> candle_core::Result<()> {
        result.map_err(candle_core::Error::wrap)
    }

    fn stream_of(device: &Device) -> candle_core::Result<sys::CUstream> {
        Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
    }

    /// A shared file mapped into this process and registered with CUDA, so DMA and stream memory operations reach it.
    struct Pinned {
        _map: MmapMut,
        base: *mut u8,
        context: Arc<CudaContext>,
    }

    impl Pinned {
        fn new(file: &File, context: &Arc<CudaContext>) -> Result<Self> {
            // Safety: the file is private to this deployment and only touched by DMA, stream memory operations and atomics.
            let mut map = unsafe { MmapMut::map_mut(file)? };
            let (base, len) = (map.as_mut_ptr(), map.len());
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(base.cast(), len, libc::MADV_NOHUGEPAGE);
            }
            context.bind_to_thread()?;
            // Safety: the mapping outlives the registration, which `drop` removes first.
            let registered =
                unsafe { sys::cuMemHostRegister_v2(base.cast(), len, REGISTER_PORTABLE_DEVICEMAP) };
            registered.result()?;
            Ok(Self {
                _map: map,
                base,
                context: context.clone(),
            })
        }

        fn device_ptr(&self, offset: usize) -> Result<sys::CUdeviceptr> {
            let mut ptr = 0;
            // Safety: `offset` is inside the registered mapping.
            let status = unsafe {
                sys::cuMemHostGetDevicePointer_v2(&mut ptr, self.base.add(offset).cast(), 0)
            };
            status.result()?;
            Ok(ptr)
        }
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            if self.context.bind_to_thread().is_ok() {
                // Nothing useful can be done if the driver refuses during teardown.
                let _ = unsafe { sys::cuMemHostUnregister(self.base.cast()) };
            }
        }
    }

    /// One end of a slot ring: the mapping, the device address of every slot's flag, and the file when this end made it.
    struct Side {
        pinned: Pinned,
        flags: Vec<sys::CUdeviceptr>,
        owned: Option<PathBuf>,
    }

    impl Side {
        fn new(
            file: &File,
            layout: &MailboxLayout,
            context: &Arc<CudaContext>,
            owned: Option<PathBuf>,
        ) -> Result<Self> {
            let pinned = Pinned::new(file, context)?;
            let flags = (0..layout.depth)
                .map(|slot| pinned.device_ptr(layout.header_offset(slot)))
                .collect::<Result<_>>()?;
            Ok(Self {
                pinned,
                flags,
                owned,
            })
        }

        fn payload(&self, layout: &MailboxLayout, ticket: StageTicket) -> *mut u8 {
            // Safety: the offset stays inside the mapping.
            unsafe {
                self.pinned
                    .base
                    .add(layout.payload_offset(layout.slot_of(ticket)))
            }
        }
    }

    impl Drop for Side {
        fn drop(&mut self) {
            if let Some(path) = &self.owned {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    fn host_path(session: &SessionName, stage: usize, rank: usize) -> PathBuf {
        ring_path(session).with_file_name(format!("mistralrs_pp.{session}.host.{stage}.{rank}"))
    }

    // The receiver creates, zero-fills, maps and registers the file before it appears under its name.
    fn create_side(
        path: &Path,
        total: usize,
        layout: &MailboxLayout,
        context: &Arc<CudaContext>,
    ) -> Result<Side> {
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        for stale in [tmp.as_path(), path] {
            match std::fs::remove_file(stale) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => bail!("cannot replace {}: {err}", stale.display()),
            }
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.set_len(total as u64)?;
        let side = Side::new(&file, layout, context, Some(path.to_path_buf()))?;
        std::fs::rename(&tmp, path)?;
        Ok(side)
    }

    fn open_side(
        path: &Path,
        total: usize,
        layout: &MailboxLayout,
        context: &Arc<CudaContext>,
    ) -> Result<Side> {
        let start = Instant::now();
        loop {
            if let Ok(file) = OpenOptions::new().read(true).write(true).open(path) {
                ensure!(
                    file.metadata()?.len() == total as u64,
                    "the next stage sized its host mailbox differently (same model code, rows and depth are required)"
                );
                return Side::new(&file, layout, context, None);
            }
            ensure!(
                start.elapsed() < RENDEZVOUS_TIMEOUT,
                "no host mailbox appeared at {} within {RENDEZVOUS_TIMEOUT:?}",
                path.display()
            );
            std::thread::sleep(FILE_RETRY);
        }
    }

    /// A stream of its own for the sender's payload copies, so that the next pass starts behind this pass's layers
    /// and not behind its copy to the host.
    struct CopyLane {
        stream: sys::CUstream,
        // Recorded on the compute stream once a payload is complete there; the copy stream waits for it.
        ready: sys::CUevent,
        // The payload each mailbox slot was last filled from. A slot is refilled only after the next stage confirmed
        // the handoff before it, which it does once it has read the slot, so the copy of a tensor replaced here is over.
        held: Mutex<Vec<Option<Tensor>>>,
    }

    impl CopyLane {
        fn new(depth: usize) -> Result<Self> {
            let ready = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?;
            // A raw stream: one made through the context would switch every tensor of the device to event tracking.
            let stream = result::stream::create(result::stream::StreamKind::NonBlocking)?;
            Ok(Self {
                stream,
                ready,
                held: Mutex::new(vec![None; depth]),
            })
        }

        fn hold(&self, slot: usize, payload: Tensor) {
            self.held
                .lock()
                .expect("the copy lane lock is never poisoned")[slot] = Some(payload);
        }

        // Whether every copy queued here has run; one that is under way gets the time to finish.
        fn drained(&self) -> bool {
            let start = Instant::now();
            loop {
                // Safety: a plain query of a stream this lane owns.
                match unsafe { sys::cuStreamQuery(self.stream) } {
                    sys::CUresult::CUDA_SUCCESS => return true,
                    sys::CUresult::CUDA_ERROR_NOT_READY if start.elapsed() < COPY_DRAIN_TIMEOUT => {
                        std::thread::sleep(COPY_DRAIN_POLL);
                    }
                    _ => return false,
                }
            }
        }

        fn destroy(self) {
            // Safety: both were made in `new` and are destroyed once; nothing useful can be done if the driver refuses.
            unsafe {
                let _ = result::event::destroy(self.ready);
                let _ = result::stream::destroy(self.stream);
            }
        }
    }

    struct RecvState {
        in_flight: Option<(StageTicket, usize)>,
        pending_prev: Option<usize>,
        next_parity: usize,
    }

    // Stages incoming host-mailbox payloads beside the compute stream and bounds compute lookahead to one pass.
    struct RecvLane {
        stream: sys::CUstream,
        device: sys::CUdeviceptr,
        uploaded: [sys::CUevent; 2],
        consumed: [sys::CUevent; 2],
        prev_compute: [sys::CUevent; 2],
        state: Mutex<RecvState>,
    }

    impl RecvLane {
        fn new(payload_bytes: usize) -> Result<Self> {
            let new_ev = || result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
            let stream = result::stream::create(result::stream::StreamKind::NonBlocking)?;
            let uploaded = [new_ev()?, new_ev()?];
            let consumed = [new_ev()?, new_ev()?];
            let prev_compute = [new_ev()?, new_ev()?];
            let mut device: sys::CUdeviceptr = 0;
            // Safety: a fresh allocation of `payload_bytes`, owned by this lane until `destroy`.
            if let Err(err) = unsafe { sys::cuMemAlloc_v2(&mut device, payload_bytes) }.result() {
                unsafe {
                    for ev in uploaded.into_iter().chain(consumed).chain(prev_compute) {
                        let _ = result::event::destroy(ev);
                    }
                    let _ = result::stream::destroy(stream);
                }
                return Err(err.into());
            }
            Ok(Self {
                stream,
                device,
                uploaded,
                consumed,
                prev_compute,
                state: Mutex::new(RecvState {
                    in_flight: None,
                    pending_prev: None,
                    next_parity: 0,
                }),
            })
        }

        fn drained(&self) -> bool {
            let start = Instant::now();
            loop {
                // Safety: plain queries on the stream and events owned by this lane.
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
                }) && start.elapsed() < COPY_DRAIN_TIMEOUT
                {
                    std::thread::sleep(COPY_DRAIN_POLL);
                } else {
                    return false;
                }
            }
        }

        fn destroy(self) {
            // Safety: all made in `new` and destroyed once after `drained` reported idle.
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
                let _ = sys::cuMemFree_v2(self.device);
            }
        }
    }

    /// What one rank's host link is built from.
    pub(crate) struct HostLinkSetup<'a> {
        pub stage: &'a PipelineStage,
        pub spec: &'a HandoffSpec,
        pub max_rows: usize,
        pub depth: NonZeroUsize,
        pub rank: usize,
        pub device: &'a Device,
        pub copy: HandoffCopy,
    }

    pub(crate) struct HostStageLink {
        spec: HandoffSpec,
        layout: MailboxLayout,
        receive: Option<Side>,
        send: Option<Side>,
        copy: HandoffCopy,
        lane: Option<CopyLane>,
        recv_lane: Option<RecvLane>,
        ring: TokenRing,
        _ring_file: Option<RingFile>,
        context: Arc<CudaContext>,
    }

    // Safety: the raw pointers name shared host memory that stays mapped until `drop` and a stream and an event this
    // link owns, and every use goes through the CUDA driver.
    unsafe impl Send for HostStageLink {}
    unsafe impl Sync for HostStageLink {}

    impl Drop for HostStageLink {
        fn drop(&mut self) {
            let bound = self.context.bind_to_thread().is_ok();
            if let Some(lane) = self.lane.take() {
                if bound && lane.drained() {
                    lane.destroy();
                } else {
                    // A copy that has not run still reads the held tensors and writes the mapping, so both outlive it.
                    std::mem::forget(lane);
                    std::mem::forget(self.send.take());
                }
            }
            if let Some(recv) = self.recv_lane.take() {
                if bound && recv.drained() {
                    recv.destroy();
                } else {
                    std::mem::forget(recv);
                    std::mem::forget(self.receive.take());
                }
            }
        }
    }

    impl HostStageLink {
        /// Sets up this rank's side of both boundaries and of the token ring; blocks until the peers are up.
        pub(crate) fn connect(setup: HostLinkSetup<'_>) -> Result<Self> {
            let HostLinkSetup {
                stage,
                spec,
                max_rows,
                depth,
                rank,
                device,
                copy,
            } = setup;
            ensure!(
                spec.fields().len() == 1,
                "the host mailbox carries exactly one field"
            );
            let context = device.as_cuda_device()?.cuda_stream().context().clone();
            context.bind_to_thread()?;
            let layout = MailboxLayout::new(spec, max_rows, depth);
            let total = layout.total_bytes().next_multiple_of(PAGE_BYTES);
            let session = stage.session();
            let (ring, ring_file) = if stage.is_last() && rank == 0 {
                let (ring, file) = create_ring(session, RingGeometry::standard())?;
                (ring, Some(file))
            } else {
                (open_ring(session)?, None)
            };
            let receive = if stage.is_first() {
                None
            } else {
                let path = host_path(session, stage.index(), rank);
                Some(create_side(&path, total, &layout, &context)?)
            };
            let send = match stage.downstream() {
                None => None,
                Some(next) => {
                    let path = host_path(session, next, rank);
                    Some(open_side(&path, total, &layout, &context)?)
                }
            };
            let lane = match (&send, copy) {
                (Some(_), HandoffCopy::Stream) => Some(CopyLane::new(layout.depth)?),
                _ => None,
            };
            let recv_lane = match (&receive, copy) {
                (Some(_), HandoffCopy::Stream) if layout.depth >= RECV_PIPELINE_MIN_DEPTH => {
                    Some(RecvLane::new(spec.fields()[0].bytes(max_rows))?)
                }
                _ => None,
            };
            Ok(Self {
                spec: spec.clone(),
                layout,
                receive,
                send,
                copy,
                lane,
                recv_lane,
                ring,
                _ring_file: ring_file,
                context,
            })
        }

        fn bind(&self) -> candle_core::Result<()> {
            self.context
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)
        }

        pub(crate) fn send_hidden_elems(
            &self,
            ticket: StageTicket,
            rows: usize,
            field: &Tensor,
        ) -> candle_core::Result<()> {
            let Some(send) = &self.send else {
                candle_core::bail!("the last stage has no next stage to send to");
            };
            self.layout
                .check_rows(rows)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            let spec_field = self.spec.fields()[0];
            if field.dtype() != spec_field.dtype {
                candle_core::bail!(
                    "host mailbox field is {:?} where the spec expects {:?}",
                    field.dtype(),
                    spec_field.dtype
                );
            }
            let tensor = field.contiguous()?;
            let bytes = tensor.elem_count() * tensor.dtype().size_in_bytes();
            let max_bytes = spec_field.bytes(rows);
            if bytes > max_bytes || (rows > 0 && !tensor.elem_count().is_multiple_of(rows)) {
                candle_core::bail!(
                    "host mailbox send of {bytes} B across {rows} rows exceeds slot capacity {max_bytes} B"
                );
            }
            let stream = stream_of(tensor.device())?;
            self.bind()?;
            let slot = self.layout.slot_of(ticket);
            let payload = send.payload(&self.layout, ticket).cast();
            let (flag, seq) = (send.flags[slot], ticket.forward + 1);
            if let (Some(lane), CopyRoute::Stream) = (&self.lane, handoff_route(self.copy, rows)) {
                let owned = if super::super::pp_scaled::take_compact_send() {
                    tensor
                } else {
                    tensor.force_contiguous()?
                };
                unsafe {
                    wrap(result::event::record(lane.ready, stream))?;
                    wrap(result::stream::wait_event(
                        lane.stream,
                        lane.ready,
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    check(sys::cuMemcpyDtoHAsync_v2(
                        payload,
                        dev_ptr(&owned)?,
                        bytes,
                        lane.stream,
                    ))?;
                    check(sys::cuStreamWriteValue64_v2(
                        lane.stream,
                        flag,
                        seq,
                        WRITE_VALUE_DEFAULT,
                    ))?;
                }
                lane.hold(slot, owned);
                return Ok(());
            }
            let _ = super::super::pp_scaled::take_compact_send();
            unsafe {
                check(sys::cuMemcpyDtoHAsync_v2(
                    payload,
                    dev_ptr(&tensor)?,
                    bytes,
                    stream,
                ))?;
                check(sys::cuStreamWriteValue64_v2(
                    stream,
                    flag,
                    seq,
                    WRITE_VALUE_DEFAULT,
                ))
            }
        }

        pub(crate) fn recv_hidden_elems(
            &self,
            ticket: StageTicket,
            rows: usize,
            row_elems: usize,
            device: &Device,
        ) -> candle_core::Result<Tensor> {
            self.recv_hidden_elems_opt(ticket, rows, row_elems, device)?
                .ok_or_else(|| {
                    candle_core::Error::Msg(
                        "unexpected leased recv_hidden_elems without tensor".into(),
                    )
                })
        }

        fn recv_hidden_elems_opt(
            &self,
            ticket: StageTicket,
            rows: usize,
            row_elems: usize,
            device: &Device,
        ) -> candle_core::Result<Option<Tensor>> {
            let Some(receive) = &self.receive else {
                candle_core::bail!("the first stage has no previous stage to receive from");
            };
            self.layout
                .check_rows(rows)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            let field = self.spec.fields()[0];
            if row_elems > field.row_elems {
                candle_core::bail!(
                    "host mailbox recv requested {row_elems} row elements above spec limit {}",
                    field.row_elems
                );
            }
            self.bind()?;
            let stream = stream_of(device)?;
            let slot = self.layout.slot_of(ticket);
            let bytes = rows * row_elems * field.dtype.size_in_bytes();
            if let (Some(lane), CopyRoute::Stream) =
                (&self.recv_lane, handoff_route(self.copy, rows))
            {
                let mut state = lane
                    .state
                    .lock()
                    .expect("the receive lane lock is never poisoned");
                if state.in_flight.is_some() {
                    candle_core::bail!(
                        "a second streamed handoff started before the previous one finished"
                    );
                }
                let parity = state.next_parity;
                let other = parity ^ 1;
                let out = unsafe {
                    wrap(result::stream::wait_event(
                        lane.stream,
                        lane.consumed[other],
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    check(sys::cuStreamWaitValue64_v2(
                        lane.stream,
                        receive.flags[slot],
                        ticket.forward + 1,
                        WAIT_VALUE_GEQ,
                    ))?;
                    check(sys::cuMemcpyHtoDAsync_v2(
                        lane.device,
                        receive.payload(&self.layout, ticket) as *const c_void,
                        bytes,
                        lane.stream,
                    ))?;
                    wrap(result::event::record(lane.uploaded[parity], lane.stream))?;
                    if let Some(comm_stream) = super::super::pp_scaled::take_armed_recv_stream() {
                        wrap(result::stream::wait_event(
                            comm_stream as sys::CUstream,
                            lane.uploaded[parity],
                            WAIT_EVENT_DEFAULT,
                        ))?;
                        super::super::pp_scaled::deliver_recv_lease(
                            lane.device as u64,
                            lane.consumed[parity] as usize,
                        );
                        state.in_flight = Some((ticket, parity));
                        state.next_parity = other;
                        return Ok(None);
                    }
                    let out = Tensor::empty((rows, row_elems), field.dtype, device)?;
                    wrap(result::stream::wait_event(
                        stream,
                        lane.uploaded[parity],
                        WAIT_EVENT_DEFAULT,
                    ))?;
                    wrap(result::memcpy_dtod_async(
                        dev_ptr(&out)?,
                        lane.device,
                        bytes,
                        stream,
                    ))?;
                    wrap(result::event::record(lane.consumed[parity], stream))?;
                    out
                };
                state.in_flight = Some((ticket, parity));
                state.next_parity = other;
                return Ok(Some(out));
            }
            let out = unsafe { Tensor::empty((rows, row_elems), field.dtype, device)? };
            unsafe {
                check(sys::cuStreamWaitValue64_v2(
                    stream,
                    receive.flags[slot],
                    ticket.forward + 1,
                    WAIT_VALUE_GEQ,
                ))?;
                check(sys::cuMemcpyHtoDAsync_v2(
                    dev_ptr(&out)?,
                    receive.payload(&self.layout, ticket) as *const c_void,
                    bytes,
                    stream,
                ))?;
            }
            Ok(Some(out))
        }
    }

    impl crate::pipeline::glm5_next_hf::plan::DynamicStageLink for HostStageLink {
        fn send_hidden_elems(
            &self,
            ticket: StageTicket,
            rows: usize,
            field: &Tensor,
        ) -> candle_core::Result<()> {
            HostStageLink::send_hidden_elems(self, ticket, rows, field)
        }

        fn recv_hidden_elems(
            &self,
            ticket: StageTicket,
            rows: usize,
            row_elems: usize,
            device: &Device,
        ) -> candle_core::Result<Tensor> {
            HostStageLink::recv_hidden_elems(self, ticket, rows, row_elems, device)
        }

        fn recv_hidden_elems_opt(
            &self,
            ticket: StageTicket,
            rows: usize,
            row_elems: usize,
            device: &Device,
        ) -> candle_core::Result<Option<Tensor>> {
            HostStageLink::recv_hidden_elems_opt(self, ticket, rows, row_elems, device)
        }
    }

    impl StageLink for HostStageLink {
        fn send_hidden(
            &self,
            ticket: StageTicket,
            rows: usize,
            fields: &[&Tensor],
        ) -> candle_core::Result<()> {
            let [field] = fields else {
                candle_core::bail!("the host mailbox carries one field, not {}", fields.len());
            };
            self.send_hidden_elems(ticket, rows, field)
        }

        fn recv_hidden(
            &self,
            ticket: StageTicket,
            rows: usize,
            device: &Device,
        ) -> candle_core::Result<Vec<Tensor>> {
            Ok(self
                .recv_hidden_elems_opt(ticket, rows, self.spec.fields()[0].row_elems, device)?
                .into_iter()
                .collect())
        }

        fn check_hidden(&self, ticket: StageTicket, device: &Device) -> candle_core::Result<()> {
            let Some(receive) = &self.receive else {
                return Ok(());
            };
            self.bind()?;
            let stream = stream_of(device)?;
            super::super::pp_scaled::on_check_hidden(stream as usize)?;
            let streamed = self.recv_lane.as_ref().and_then(|lane| {
                let mut state = lane
                    .state
                    .lock()
                    .expect("the receive lane lock is never poisoned");
                match state.in_flight {
                    Some((in_flight, parity)) if in_flight == ticket => {
                        state.in_flight = None;
                        let prev = state.pending_prev.replace(parity);
                        Some((lane, parity, prev))
                    }
                    _ => None,
                }
            });
            if let Some((lane, parity, prev)) = streamed {
                // Safety: `uploaded[parity]` confirms the host slot was read into `lane.device`, and waiting on
                // `prev_compute` keeps at most one unretired pass of activations on `stream`.
                unsafe {
                    wrap(result::event::record(lane.prev_compute[parity], stream))?;
                    wrap(result::event::synchronize(lane.uploaded[parity]))?;
                    if let Some(prev_idx) = prev {
                        wrap(result::event::synchronize(lane.prev_compute[prev_idx]))?;
                    }
                }
            } else {
                // Safety: plain stream synchronization.
                check(unsafe { sys::cuStreamSynchronize(stream) })?;
                if let Some(lane) = &self.recv_lane {
                    check(unsafe { sys::cuStreamSynchronize(lane.stream) })?;
                    let mut state = lane
                        .state
                        .lock()
                        .expect("the receive lane lock is never poisoned");
                    state.in_flight = None;
                    state.pending_prev = None;
                }
            }
            let slot = self.layout.slot_of(ticket);
            // Safety: the header sits inside this rank's mapping and only the sending GPU writes it, as one aligned word.
            let seen = unsafe {
                &*(receive.pinned.base.add(self.layout.header_offset(slot)) as *const AtomicU64)
            }
            .load(Ordering::Acquire);
            if seen <= ticket.forward {
                candle_core::bail!(
                    "pipeline handoff for forward {} left the host mailbox at sequence {seen}",
                    ticket.forward
                );
            }
            Ok(())
        }

        fn publish_tokens(&self, record: &TokenRecord) -> candle_core::Result<()> {
            let payload = record.encode().map_err(candle_core::Error::wrap)?;
            self.ring
                .publish(record.sample, &payload)
                .map_err(candle_core::Error::wrap)
        }

        fn receive_tokens(&self, sample: u64, rows: usize) -> candle_core::Result<TokenRecord> {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassMode {
    Eager,
    Graph,
}

/// GPU-side milliseconds of one pass: the stage's layers, and its handoff (send on the first stage, wait on the last).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassTimes {
    pub compute_ms: f64,
    pub io_ms: f64,
}

struct Marks {
    begin: CudaEvent,
    middle: CudaEvent,
    end: CudaEvent,
}

fn record(device: &Device) -> Result<CudaEvent> {
    Ok(device
        .as_cuda_device()?
        .cuda_stream()
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle_core::Error::wrap)?)
}

fn elapsed(from: &CudaEvent, to: &CudaEvent) -> Result<f64> {
    Ok(f64::from(
        from.elapsed_ms(to).map_err(candle_core::Error::wrap)?,
    ))
}

fn greedy_rows(logits: &Tensor) -> Result<Vec<u32>> {
    let rows = logits.dim(0)?;
    Ok(logits
        .reshape((rows, ()))?
        .to_dtype(DType::F32)?
        .argmax(D::Minus1)?
        .to_vec1::<u32>()?)
}

pub struct DriverSetup<'a> {
    pub model: &'a Glm5NextModel,
    pub runtime: &'a StageRuntime,
    pub cache_tokens: usize,
    pub pass_rows: usize,
    pub format: Glm5NextKvFormat,
    pub depth: NonZeroUsize,
    pub handoff: HandoffMode,
    pub rank: usize,
    pub tp_size: usize,
    pub gather: Option<AllGather>,
}

/// One rank's passes through its stage: prefill in pipelined chunks, then single-token decode steps.
pub struct StageDriver<'a> {
    model: &'a Glm5NextModel,
    runtime: &'a StageRuntime,
    spec: Glm5NextStageSpec,
    cache: Glm5NextCache,
    cache_tokens: usize,
    pass_rows: usize,
    handoff: HandoffMode,
    rank: usize,
    tp_size: usize,
    gather: Option<AllGather>,
    window: AckWindow,
    streams: usize,
    hidden: usize,
    timing: bool,
    marks: Vec<Marks>,
    keep_logits: bool,
    logit_log: Vec<Vec<f32>>,
    head: Glm5NextHeadMode,
    bridge: Option<Arc<super::pp_scaled::StageHandoffBridge>>,
}

impl<'a> StageDriver<'a> {
    pub fn new(setup: DriverSetup<'a>) -> Result<Self> {
        let DriverSetup {
            model,
            runtime,
            cache_tokens,
            pass_rows,
            format,
            depth,
            handoff,
            rank,
            tp_size,
            gather,
        } = setup;
        let spec = model.stage_spec().clone();
        let stage = runtime.stage();
        ensure!(
            stage.count() == STAGES,
            "the driver pipelines exactly {STAGES} stages, not {}",
            stage.count()
        );
        ensure!(
            runtime.layers() == spec.layers
                && spec.embed == stage.is_first()
                && spec.head == stage.is_last(),
            "the pipeline gives this stage {:?} but the model loaded {spec:?}",
            runtime.layers()
        );
        let cfg = model.config();
        Ok(Self {
            model,
            runtime,
            cache: model.new_stage_cache(cache_tokens, format)?,
            cache_tokens,
            pass_rows,
            handoff,
            rank,
            tp_size,
            gather,
            window: AckWindow::new(depth),
            streams: cfg.mhc_expansion_rate,
            hidden: cfg.hidden_size,
            timing: false,
            marks: Vec::new(),
            keep_logits: false,
            logit_log: Vec::new(),
            head: Glm5NextHeadMode::Logits,
            bridge: None,
            spec,
        })
    }

    pub fn with_handoff_bridge(
        mut self,
        bridge: Option<Arc<super::pp_scaled::StageHandoffBridge>>,
    ) -> Self {
        self.bridge = bridge;
        self
    }

    /// Records CUDA events around every pass; read them back with [`Self::pass_times`] once the run is over.
    pub fn set_timing(&mut self, on: bool) {
        self.timing = on;
    }

    /// What the last stage computes for a sampled decode pass; passes that keep logits always compute them.
    pub fn set_head(&mut self, head: Glm5NextHeadMode) {
        self.head = head;
    }

    /// Keeps the first row's logits of every sampled pass (last stage only).
    pub fn set_keep_logits(&mut self, on: bool) {
        self.keep_logits = on && self.spec.head;
    }

    pub fn take_logit_log(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.logit_log)
    }

    /// Bounds this driver's prefill passes by `budget`; every rank of both stages must set the same one.
    pub fn set_pass_budget(&mut self, budget: PassBudget) {
        self.cache
            .set_chunk_policy(self.model.chunk_policy_for(budget));
    }

    pub fn chunk_policy(&self) -> ChunkPolicy {
        self.cache.chunk_policy()
    }

    pub fn cache_tokens(&self) -> usize {
        self.cache_tokens
    }

    /// Most rows of one prefill pass over `batch` sequences.
    pub fn pass_rows(&self, batch: usize) -> usize {
        self.cache.chunk_rows(batch).min(self.pass_rows)
    }

    pub fn chunks(&self, batch: usize, len: usize) -> Vec<Range<usize>> {
        pipelined_chunk_plan(batch, len, self.pass_rows(batch))
    }

    pub fn seqlen(&self) -> usize {
        self.cache.seqlen
    }

    pub fn reset(&mut self) {
        self.cache.reset();
    }

    fn stamp(&self) -> Result<Option<CudaEvent>> {
        self.timing.then(|| record(self.model.device())).transpose()
    }

    fn note(&mut self, marks: [Option<CudaEvent>; 3]) {
        if let [Some(begin), Some(middle), Some(end)] = marks {
            self.marks.push(Marks { begin, middle, end });
        }
    }

    /// The GPU times of every pass since the last call, in pass order. Blocks until the stream has run them.
    pub fn pass_times(&mut self) -> Result<Vec<PassTimes>> {
        let first = self.spec.embed;
        std::mem::take(&mut self.marks)
            .iter()
            .map(|m| {
                let a = elapsed(&m.begin, &m.middle)?;
                let b = elapsed(&m.middle, &m.end)?;
                Ok(if first {
                    PassTimes {
                        compute_ms: a,
                        io_ms: b,
                    }
                } else {
                    PassTimes {
                        compute_ms: b,
                        io_ms: a,
                    }
                })
            })
            .collect()
    }

    fn run(
        &mut self,
        input: Glm5NextStageIn<'_>,
        mode: PassMode,
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        Ok(match mode {
            PassMode::Eager => self
                .model
                .forward_stage_head(input, &mut self.cache, head)?,
            PassMode::Graph => self
                .model
                .forward_stage_graph_head(input, &mut self.cache, head)?,
        })
    }

    /// Waits for the answer to the oldest unconfirmed handoff.
    fn collect(&mut self) -> Result<Vec<RowOutcome>> {
        let rows = self.window.acked().context("no handoff is in flight")?;
        Ok(self.runtime.exchange_outcomes(rows, Vec::new)?)
    }

    fn drain(&mut self) -> Result<Vec<RowOutcome>> {
        let mut last = Vec::new();
        while !self.window.is_empty() {
            last = self.collect()?;
        }
        Ok(last)
    }

    // Hands the streams of `rows` rows on: whole, or this rank's quarter of them with the tail padded to equal quarters.
    fn hand_off(&self, forward: &StageForward<'_>, streams: &Tensor, rows: usize) -> Result<()> {
        if let Some(bridge) = &self.bridge {
            return bridge.hand_off(forward, streams, None, rows);
        }
        let Some(per_rank) = slice_rows(self.handoff, rows, self.tp_size) else {
            return Ok(forward.hand_off(rows, &[streams])?);
        };
        let row_elems = self.streams * self.hidden;
        let flat = streams.reshape((rows, row_elems))?;
        let padded_rows = per_rank * self.tp_size;
        let padded = if padded_rows == rows {
            flat
        } else {
            let pad = Tensor::zeros((padded_rows - rows, row_elems), flat.dtype(), flat.device())?;
            Tensor::cat(&[&flat, &pad], 0)?
        };
        let mine = padded.narrow(0, self.rank * per_rank, per_rank)?;
        Ok(forward.hand_off(per_rank, &[&mine])?)
    }

    // The streams of `batch` x `tokens` rows the previous stage handed over, gathered from the ranks' quarters if sliced.
    fn receive_streams(
        &self,
        forward: &StageForward<'_>,
        batch: usize,
        tokens: usize,
    ) -> Result<Tensor> {
        let rows = batch * tokens;
        if let Some(bridge) = &self.bridge {
            return Ok(bridge.receive(forward, rows, false)?.0.reshape((
                batch,
                tokens,
                self.streams,
                self.hidden,
            ))?);
        }
        let incoming = match slice_rows(self.handoff, rows, self.tp_size) {
            None => forward.receive(rows)?.pop(),
            Some(per_rank) => {
                let gather = self
                    .gather
                    .as_ref()
                    .context("a sliced handoff needs the stage's all-gather")?;
                match forward.receive(per_rank)?.pop() {
                    Some(mine) => Some(gather.all_gather(&mine)?.narrow(0, 0, rows)?),
                    None => None,
                }
            }
        };
        Ok(incoming
            .context("the handoff carried no streams")?
            .reshape((batch, tokens, self.streams, self.hidden))?)
    }

    // Marks what the driver does around the model's pass in the probed pass the model opened, if it opened one.
    fn probe_mark(&self, phase: Phase) {
        if let Some(probe) = self.model.probe() {
            probe.mark(phase);
        }
    }

    /// The probed prefill passes of this driver's model since the last call; waits for the device to finish them.
    pub fn drain_probe(&self) -> Result<Vec<PassSample>> {
        match self.model.probe() {
            Some(probe) => probe.drain().map_err(anyhow::Error::msg),
            None => Ok(Vec::new()),
        }
    }

    /// Embeds `ids`, runs this stage and hands the streams on; the answer to the handoff is collected later.
    fn first_pass(
        &mut self,
        ids: &Tensor,
        batch: usize,
        record_rows: usize,
        mode: PassMode,
    ) -> Result<()> {
        let runtime = self.runtime;
        let tokens = ids.dim(1)?;
        let forward = runtime.begin_forward();
        let begin = self.stamp()?;
        let Glm5NextStageOut::Streams(streams) =
            self.run(Glm5NextStageIn::Ids(ids), mode, Glm5NextHeadMode::Logits)?
        else {
            bail!("the first stage returned logits");
        };
        let middle = self.stamp()?;
        while self.window.must_wait() {
            let early = self.collect()?;
            ensure!(
                early.is_empty(),
                "a sampled record arrived before the last chunk was sent"
            );
        }
        self.probe_mark(Phase::AckWait);
        self.hand_off(&forward, &streams, batch * tokens)?;
        self.probe_mark(Phase::Send);
        let end = self.stamp()?;
        self.window.sent(record_rows);
        self.note([begin, middle, end]);
        Ok(())
    }

    /// Receives the streams, runs this stage and, when `sampled`, picks the greedy tokens and publishes them.
    fn last_pass(
        &mut self,
        batch: usize,
        tokens: usize,
        sampled: bool,
        mode: PassMode,
    ) -> Result<Option<Vec<u32>>> {
        let runtime = self.runtime;
        let forward = runtime.begin_forward();
        let begin = self.stamp()?;
        let incoming = self.receive_streams(&forward, batch, tokens)?;
        let middle = self.stamp()?;
        let head = if sampled && tokens == 1 && !self.keep_logits {
            self.head
        } else {
            Glm5NextHeadMode::Logits
        };
        let out = self.run(Glm5NextStageIn::Streams(&incoming), mode, head)?;
        self.probe_mark(Phase::Head);
        let end = self.stamp()?;
        self.note([begin, middle, end]);
        if !sampled {
            forward.finish()?;
            runtime.exchange_outcomes(0, Vec::new)?;
            return Ok(None);
        }
        let picked = match &out {
            Glm5NextStageOut::Logits(logits) => {
                if self.keep_logits {
                    let row = logits.reshape((batch, ()))?.narrow(0, 0, 1)?;
                    self.logit_log
                        .push(row.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
                }
                greedy_rows(logits)?
            }
            Glm5NextStageOut::Tokens(ids) => ids.read()?,
            Glm5NextStageOut::Streams(_) => bail!("the last stage returned streams"),
        };
        let outcomes = runtime.exchange_outcomes(batch, || {
            picked.iter().map(|&t| sampled_outcome(t)).collect()
        })?;
        forward.finish()?;
        Ok(Some(tokens_of(&outcomes)?))
    }

    // The ids of one chunk where the model reads them from. A chunk that changes place is compacted first: a view
    // would carry its whole prompt along.
    fn chunk_ids(&self, prompt: &Tensor, range: &Range<usize>, batch: usize) -> Result<Tensor> {
        let ids = prompt.narrow(1, range.start, range.len())?;
        let home = self
            .model
            .token_device(PassKind::Prefill, batch * range.len());
        if ids.device().same_device(&home) {
            return Ok(ids);
        }
        Ok(ids.force_contiguous()?.to_device(&home)?)
    }

    /// Prefills `len` tokens of each of `batch` sequences (`prompt` is `[batch, len]` ids on the first stage, on the
    /// host or the device) and returns the first generated token of every sequence, on every stage.
    pub fn prefill(
        &mut self,
        prompt: Option<&Tensor>,
        batch: usize,
        len: usize,
    ) -> Result<Vec<u32>> {
        ensure!(batch > 0 && len > 0, "an empty prefill");
        let chunks = self.chunks(batch, len);
        let last = chunks.len() - 1;
        let mut first = None;
        for (k, range) in chunks.iter().enumerate() {
            let record_rows = if k == last { batch } else { 0 };
            if self.spec.embed {
                let prompt = prompt.context("the first stage needs the prompt ids")?;
                let ids = self.chunk_ids(prompt, range, batch)?;
                self.first_pass(&ids, batch, record_rows, PassMode::Eager)?;
            } else {
                first = self.last_pass(batch, range.len(), k == last, PassMode::Eager)?;
            }
        }
        if self.spec.embed {
            return tokens_of(&self.drain()?);
        }
        first.context("the last chunk produced no token")
    }

    /// First stage: runs one decode step for `previous` and hands it on; [`Self::decode_collect`] returns its tokens.
    pub fn decode_send(&mut self, previous: &[u32], mode: PassMode) -> Result<()> {
        ensure!(self.spec.embed, "only the first stage sends a decode step");
        let batch = previous.len();
        let ids = Tensor::from_slice(previous, (batch, 1), self.model.device())?;
        self.first_pass(&ids, batch, batch, mode)
    }

    /// First stage: the tokens answering the oldest step that [`Self::decode_send`] handed on.
    pub fn decode_collect(&mut self) -> Result<Vec<u32>> {
        ensure!(
            self.spec.embed,
            "only the first stage collects decode tokens"
        );
        tokens_of(&self.drain()?)
    }

    /// One token per sequence after `previous`, the tokens every stage received last; returns the next ones.
    pub fn decode_step(&mut self, previous: &[u32], mode: PassMode) -> Result<Vec<u32>> {
        if self.spec.embed {
            self.decode_send(previous, mode)?;
            return self.decode_collect();
        }
        self.last_pass(previous.len(), 1, true, mode)?
            .context("a decode step produced no token")
    }
}

pub struct GenerationPlan<'p> {
    pub batch: usize,
    pub prompt_len: usize,
    pub max_new: usize,
    pub stop: &'p [u32],
    pub mode: PassMode,
}

pub struct Generation {
    pub rows: Vec<Vec<u32>>,
    pub prefill_ms: f64,
    pub step_ms: Vec<f64>,
}

/// Greedy generation on every rank of every stage; ends when every sequence's newest token is a stop token or each
/// has `max_new` tokens.
pub fn generate(
    driver: &mut StageDriver<'_>,
    prompt: Option<&Tensor>,
    plan: &GenerationPlan<'_>,
) -> Result<Generation> {
    let begin = Instant::now();
    let mut last = driver.prefill(prompt, plan.batch, plan.prompt_len)?;
    let prefill_ms = begin.elapsed().as_secs_f64() * 1e3;
    let mut rows: Vec<Vec<u32>> = last.iter().map(|&t| vec![t]).collect();
    let mut step_ms = Vec::with_capacity(plan.max_new);
    while rows[0].len() < plan.max_new && !last.iter().all(|t| plan.stop.contains(t)) {
        let step = Instant::now();
        let next = driver.decode_step(&last, plan.mode)?;
        step_ms.push(step.elapsed().as_secs_f64() * 1e3);
        for (row, &token) in rows.iter_mut().zip(&next) {
            row.push(token);
        }
        last = next;
    }
    Ok(Generation {
        rows,
        prefill_ms,
        step_ms,
    })
}

/// Greedy generation over several groups of sequences, each with its own driver and cache, kept in flight together:
/// while the last stage runs one group's step the first stage runs the next group's, so both stages stay busy. Every
/// stage visits the groups in the same order; `plan.batch` is the batch of one group and `plan.stop` must be empty.
pub fn generate_micro(
    drivers: &mut [StageDriver<'_>],
    prompts: &[Option<&Tensor>],
    plan: &GenerationPlan<'_>,
) -> Result<Generation> {
    ensure!(
        plan.stop.is_empty() && !drivers.is_empty() && drivers.len() == prompts.len(),
        "micro-batch generation needs one prompt per driver and no stop tokens"
    );
    let begin = Instant::now();
    let mut last = Vec::with_capacity(drivers.len());
    for (driver, prompt) in drivers.iter_mut().zip(prompts) {
        last.push(driver.prefill(*prompt, plan.batch, plan.prompt_len)?);
    }
    let prefill_ms = begin.elapsed().as_secs_f64() * 1e3;
    let mut rows: Vec<Vec<u32>> = last.iter().flatten().map(|&t| vec![t]).collect();
    let (groups, steps) = (drivers.len(), plan.max_new.saturating_sub(1));
    let first_stage = drivers[0].spec.embed;
    // Steps handed on and not yet answered never exceed the mailbox slots, nor the groups (a step needs its group's last token).
    let in_flight = drivers[0].window.depth().min(groups);
    let total = groups * steps;
    let mut step_ms = Vec::with_capacity(steps);
    let mut round = Instant::now();
    let (mut sent, mut collected) = (0, 0);
    while collected < total {
        let g = collected % groups;
        let next = if first_stage {
            while sent < total && sent - collected < in_flight {
                let s = sent % groups;
                drivers[s].decode_send(&last[s], plan.mode)?;
                sent += 1;
            }
            drivers[g].decode_collect()?
        } else {
            drivers[g].decode_step(&last[g], plan.mode)?
        };
        for (row, &token) in rows[g * plan.batch..].iter_mut().zip(&next) {
            row.push(token);
        }
        last[g] = next;
        collected += 1;
        if collected % groups == 0 {
            step_ms.push(round.elapsed().as_secs_f64() * 1e3);
            round = Instant::now();
        }
    }
    Ok(Generation {
        rows,
        prefill_ms,
        step_ms,
    })
}

#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod tests {
    use std::{
        fmt::Display,
        path::{Path, PathBuf},
        process::{Child, Command},
        sync::{
            atomic::{AtomicU64, Ordering},
            Barrier,
        },
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    use mistralrs_quant::{Comm, Id};
    use tokenizers::Tokenizer;

    use super::*;
    use crate::{
        models::glm5_next::{
            config::{Glm5NextHfConfig, Glm5NextLayerType},
            hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX},
            model::prefill_chunk_rows_for,
            moe_nvfp4::{Glm5NextMoeNvfp4, Glm5NextTpRank},
            prefill_probe::skew_lines,
            stage::STREAM_DTYPE,
            tuning::{set_glm5_next_tuning, ChunkRows, Glm5NextTuning},
        },
        pipeline_parallel::{set_pipeline_stage, stop_group},
    };

    const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
    const STAGE_ENV: &str = "GLM5_PP_STAGE";
    const SESSION_ENV: &str = "GLM5_PP_SESSION";
    const DEPTH_ENV: &str = "GLM5_PP_DEPTH";
    const RANKS_ENV: &str = "GLM5_PP_RANKS";
    const PHASES_ENV: &str = "GLM5_PP_PHASES";
    const CONFIGS_ENV: &str = "GLM5_PP_CONFIGS";
    const POWER_STEPS_ENV: &str = "GLM5_PP_POWER_STEPS";
    const PROFILE_ENV: &str = "GLM5_PP_PROFILE";
    const TRACE_ENV: &str = "GLM5_PP_TRACE";
    const DECODE_STEPS_ENV: &str = "GLM5_PP_DECODE_STEPS";
    const PASS_ROWS_ENV: &str = "GLM5_PP_PASS_ROWS";
    const BOUNDARY_ENV: &str = "GLM5_PP_BOUNDARY";
    const KV_ENV: &str = "GLM5_PP_KV";
    const HANDOFF_ENV: &str = "GLM5_PP_HANDOFF";
    const HEADS_ENV: &str = "GLM5_PP_HEADS";
    const PROMPT_DIR_ENV: &str = "GLM5_BENCH_PROMPT_DIR";
    const GIB: f64 = (1u64 << 30) as f64;

    const NUM_LAYERS: usize = 45;
    const STREAM_ROW_ELEMS: usize = 4 * 4096;
    const TRANSPORT_TEST: &str = "glm5_next_pp_transport";
    const TRANSPORT_TIMEOUT: Duration = Duration::from_secs(600);
    const POLL: Duration = Duration::from_millis(50);
    const RECORD_ROWS: usize = 2;

    const MAX_NEW_TOKENS: usize = 32;
    const CORRECTNESS_CACHE_TOKENS: usize = 16_384;
    const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
    const LONG_HEAD: &str =
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
    const LONG_TAIL: &str = ". Ignore the list. What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
    const SWITCH_PROMPT_TOKENS: usize = 2036;
    const LONG_PROMPT_TOKENS: usize = 8192;
    const MAX_FILLER_NUMBERS: usize = 16_384;
    // Greedy ids of the TP8 smoke (agents/dsv41-glm5/out/run-tp8-smoke.log).
    const SHORT_REFERENCE: [u32; 7] = [59190, 1959, 279, 9725, 48202, 13, 154827];
    const K2_REFERENCE: [u32; 32] = [
        59190, 1959, 279, 9725, 48202, 13, 154827, 3838, 374, 279, 6722, 315, 9621, 30, 3776, 3409,
        25, 12089, 13, 4695, 829, 264, 11240, 23904, 1052, 25, 279, 9725, 48202, 13, 154842, 59190,
    ];
    const K8_REFERENCE: [u32; 32] = [
        59190, 1959, 279, 9725, 48202, 13, 154827, 785, 1196, 6801, 752, 311, 4226, 448, 825, 3409,
        369, 279, 6722, 11, 1221, 829, 264, 11240, 23904, 13, 154842, 59190, 1959, 279, 9725,
        48202,
    ];
    // A near-tie below this logit gap explains a late divergence from the TP8 reduction order.
    const NEAR_TIE_GAP: f32 = 0.25;

    const BENCH_DECODE_STEPS: usize = 24;
    const BENCH_GRAPH_WARM_STEPS: usize = 2;
    const BENCH_CACHE_ROOM: usize = 64;
    const SCORE_BYTES_MAX: usize = 128 << 20;
    // Activations, top-k work, graph pools and the receive and send copies of one chunk stay under this.
    const BENCH_HEADROOM_BYTES: u64 = 768 << 20;
    // Profile windows, each bracketed by cuProfilerStart/Stop with every rank idle; the decode steps start past the graph
    // recaptures that follow the first steps.
    const PROFILE_WARM_STEPS: usize = 8;
    const PROFILE_STEPS: usize = 16;
    const PROFILE_GAP: Duration = Duration::from_millis(400);
    const DEFAULT_PROFILE_WINDOWS: [ProfileWindow; 4] = [
        ProfileWindow::Decode {
            ctx: 8 << 10,
            batch: 1,
        },
        ProfileWindow::Decode {
            ctx: 8 << 10,
            batch: 4,
        },
        ProfileWindow::Prefill {
            tokens: 8 << 10,
            batch: 1,
            tail: 8 << 10,
        },
        ProfileWindow::Prefill {
            tokens: 32 << 10,
            batch: 1,
            tail: 32 << 10,
        },
    ];
    const POWER_CONTEXT: usize = 8 << 10;
    const POWER_BATCHES: [usize; 2] = [1, 4];
    const DEFAULT_POWER_STEPS: usize = 800;

    fn env_value<T>(name: &str) -> Result<Option<T>>
    where
        T: FromStr,
        T::Err: Display,
    {
        match std::env::var(name) {
            Ok(raw) => raw
                .parse::<T>()
                .map(Some)
                .map_err(|e| anyhow::anyhow!("{name}={raw:?}: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Phases {
        correct: bool,
        bench: bool,
        power: bool,
        profile: bool,
    }

    impl FromStr for Phases {
        type Err = String;

        fn from_str(raw: &str) -> Result<Self, Self::Err> {
            let mut phases = Self {
                correct: false,
                bench: false,
                power: false,
                profile: false,
            };
            for item in raw.split(',').map(str::trim) {
                match item {
                    "all" => {
                        phases = Self {
                            correct: true,
                            bench: true,
                            power: true,
                            profile: false,
                        }
                    }
                    "correct" => phases.correct = true,
                    "bench" => phases.bench = true,
                    "power" => phases.power = true,
                    "profile" => phases.profile = true,
                    other => return Err(format!("unknown phase {other:?}")),
                }
            }
            Ok(phases)
        }
    }

    // One capture window: graph decode steps of `batch` sequences at `ctx` tokens, or the last `tail` tokens of a
    // prefill of `batch` sequences of `tokens` tokens (all of them when `tail` is `tokens`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ProfileWindow {
        Decode {
            ctx: usize,
            batch: usize,
        },
        Prefill {
            tokens: usize,
            batch: usize,
            tail: usize,
        },
    }

    impl ProfileWindow {
        fn name(&self) -> String {
            match *self {
                Self::Decode { ctx, batch } => format!("profile-decode-{}k-b{batch}", ctx >> 10),
                Self::Prefill {
                    tokens,
                    batch,
                    tail,
                } => {
                    let mut name = format!("profile-prefill-{}k", tokens >> 10);
                    if batch > 1 {
                        name.push_str(&format!("-b{batch}"));
                    }
                    if tail < tokens {
                        name.push_str(&format!("-t{}k", tail >> 10));
                    }
                    name
                }
            }
        }
    }

    // `decode-8k-b4`, `prefill-32k`, or `prefill-256k-b4-t8k` for the last 8K tokens of four 256K prompts; sizes are in
    // units of 1024 tokens.
    impl FromStr for ProfileWindow {
        type Err = String;

        fn from_str(raw: &str) -> Result<Self, Self::Err> {
            let bad = || {
                format!("{raw:?} is not decode-<N>k-b<BATCH> or prefill-<N>k[-b<BATCH>][-t<TAIL>k]")
            };
            let tokens = |text: &str| -> Result<usize, String> {
                let k: usize = text
                    .strip_suffix('k')
                    .ok_or_else(bad)?
                    .parse()
                    .map_err(|_| bad())?;
                Ok(k << 10)
            };
            let parts: Vec<&str> = raw.trim().split('-').collect();
            match parts[..] {
                ["decode", ctx, batch] => Ok(Self::Decode {
                    ctx: tokens(ctx)?,
                    batch: batch
                        .strip_prefix('b')
                        .ok_or_else(bad)?
                        .parse()
                        .map_err(|_| bad())?,
                }),
                ["prefill", len, ref options @ ..] => {
                    let tokens_all = tokens(len)?;
                    let (mut batch, mut tail) = (1, tokens_all);
                    for option in options {
                        if let Some(count) = option.strip_prefix('b') {
                            batch = count.parse().map_err(|_| bad())?;
                        } else if let Some(size) = option.strip_prefix('t') {
                            tail = tokens(size)?;
                        } else {
                            return Err(bad());
                        }
                    }
                    if batch == 0 || tail == 0 || tail > tokens_all {
                        return Err(bad());
                    }
                    Ok(Self::Prefill {
                        tokens: tokens_all,
                        batch,
                        tail,
                    })
                }
                _ => Err(bad()),
            }
        }
    }

    fn parse_windows(raw: &str) -> Result<Vec<ProfileWindow>> {
        raw.split(',')
            .map(|item| item.parse().map_err(anyhow::Error::msg))
            .collect()
    }

    // One benchmark configuration: context, batch, the micro-batch groups the batch is split into, and the MLA cache format.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BenchConfig {
        ctx: usize,
        batch: usize,
        groups: usize,
        kv: Glm5NextKvFormat,
    }

    impl BenchConfig {
        fn label(&self) -> String {
            let groups = if self.groups > 1 {
                format!("m{}", self.groups)
            } else {
                String::new()
            };
            format!("{}x{}{groups}-{:?}", self.ctx, self.batch, self.kv)
        }
    }

    // CONTEXTxBATCH items, comma separated, each with an optional mGROUPS suffix and an optional :FORMAT.
    fn parse_configs(raw: &str, default_kv: Glm5NextKvFormat) -> Result<Vec<BenchConfig>> {
        raw.split(',')
            .map(|item| {
                let (shape, kv) = match item.trim().split_once(':') {
                    Some((shape, kv)) => (shape, kv.parse().map_err(anyhow::Error::msg)?),
                    None => (item.trim(), default_kv),
                };
                let (ctx, rest) = shape
                    .split_once('x')
                    .with_context(|| format!("{item:?} is not CONTEXTxBATCH[mGROUPS][:FORMAT]"))?;
                let (batch, groups) = match rest.split_once('m') {
                    Some((batch, groups)) => (batch.parse()?, groups.parse()?),
                    None => (rest.parse()?, 1),
                };
                ensure!(
                    groups > 0 && batch % groups == 0,
                    "{item:?}: {batch} rows do not split into {groups} groups"
                );
                Ok(BenchConfig {
                    ctx: ctx.parse()?,
                    batch,
                    groups,
                    kv,
                })
            })
            .collect()
    }

    // Single-sequence contexts and 8K x 4 in both cache formats, the micro-batch and larger-batch shapes, then the longest
    // caches, in `primary`.
    fn default_configs(primary: Glm5NextKvFormat, other: Glm5NextKvFormat) -> Vec<BenchConfig> {
        let at = |ctx, batch, groups, kv| BenchConfig {
            ctx,
            batch,
            groups,
            kv,
        };
        let mut configs = Vec::new();
        for (ctx, batch) in [
            (1 << 10, 1),
            (8 << 10, 1),
            (32 << 10, 1),
            (128 << 10, 1),
            (8 << 10, 4),
        ] {
            configs.push(at(ctx, batch, 1, primary));
            configs.push(at(ctx, batch, 1, other));
        }
        for (ctx, batch, groups) in [
            (1 << 10, 4, 1),
            (1 << 10, 4, 2),
            (8 << 10, 4, 2),
            (8 << 10, 8, 1),
            (8 << 10, 8, 2),
        ] {
            configs.push(at(ctx, batch, groups, primary));
        }
        configs.push(at(256 << 10, 1, 1, primary));
        configs.push(at(256 << 10, 4, 1, primary));
        configs
    }

    // The format the run is not about, for the A/B legs.
    fn other_format(kv: Glm5NextKvFormat) -> Glm5NextKvFormat {
        match kv {
            Glm5NextKvFormat::F16 => Glm5NextKvFormat::I8G64,
            Glm5NextKvFormat::I8G64 => Glm5NextKvFormat::F16,
        }
    }

    struct RunEnv {
        stage: StageIndex,
        session: SessionName,
        depth: NonZeroUsize,
        phases: Phases,
        kv: Glm5NextKvFormat,
        configs: Vec<BenchConfig>,
        boundary: Option<usize>,
        profile_windows: Vec<ProfileWindow>,
        trace: Option<tracing::Level>,
        decode_steps: usize,
        power_steps: usize,
        pass_rows: usize,
        transport: Transport,
        handoff: HandoffMode,
        heads: Vec<Glm5NextHeadMode>,
        tuning: Glm5NextTuning,
    }

    impl RunEnv {
        fn from_env() -> Result<Option<Self>> {
            let Some(stage) = env_value::<StageIndex>(STAGE_ENV)? else {
                return Ok(None);
            };
            // I8G64 is the cache format of the deployment; f16 stays selectable for A/B legs.
            let kv = env_value(KV_ENV)?.unwrap_or(Glm5NextKvFormat::I8G64);
            Ok(Some(Self {
                stage,
                session: env_value(SESSION_ENV)?.unwrap_or_else(|| PP_SESSION.parse().unwrap()),
                depth: env_value(DEPTH_ENV)?
                    .unwrap_or_else(|| NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap()),
                phases: env_value(PHASES_ENV)?.unwrap_or(Phases {
                    correct: true,
                    bench: true,
                    power: true,
                    profile: false,
                }),
                kv,
                configs: match std::env::var(CONFIGS_ENV) {
                    Ok(raw) => parse_configs(&raw, kv)?,
                    Err(_) => default_configs(kv, other_format(kv)),
                },
                boundary: env_value(BOUNDARY_ENV)?,
                profile_windows: match std::env::var(PROFILE_ENV) {
                    Ok(raw) => parse_windows(&raw)?,
                    Err(_) => DEFAULT_PROFILE_WINDOWS.to_vec(),
                },
                trace: env_value(TRACE_ENV)?,
                decode_steps: env_value(DECODE_STEPS_ENV)?.unwrap_or(BENCH_DECODE_STEPS),
                power_steps: env_value(POWER_STEPS_ENV)?.unwrap_or(DEFAULT_POWER_STEPS),
                pass_rows: env_value(PASS_ROWS_ENV)?
                    .unwrap_or(MAILBOX_ROWS)
                    .min(MAILBOX_ROWS),
                transport: env_value(TRANSPORT_ENV)?.unwrap_or(Transport::Auto),
                handoff: env_value(HANDOFF_ENV)?.unwrap_or(HandoffMode::Sliced),
                heads: match std::env::var(HEADS_ENV) {
                    Ok(raw) => raw
                        .split(',')
                        .map(|item| item.parse().map_err(anyhow::Error::msg))
                        .collect::<Result<Vec<Glm5NextHeadMode>>>()?,
                    Err(_) => vec![Glm5NextHeadMode::Greedy],
                },
                tuning: Glm5NextTuning::from_env().map_err(anyhow::Error::msg)?,
            }))
        }
    }

    fn unix_secs() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    }

    fn median(values: &[f64]) -> f64 {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    }

    fn rounded(values: &[f64]) -> Vec<f64> {
        values.iter().map(|t| (t * 100.0).round() / 100.0).collect()
    }

    fn fnv(values: &[f32]) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        values.iter().fold(OFFSET, |hash, v| {
            let bits = v.to_bits();
            let hash = (hash ^ u64::from(bits & 0xffff)).wrapping_mul(PRIME);
            (hash ^ u64::from(bits >> 16)).wrapping_mul(PRIME)
        })
    }

    fn pattern(seed: u64, n: usize) -> Vec<f32> {
        const MOD: u64 = 2039;
        (0..n as u64)
            .map(|i| {
                let v = (i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) % MOD;
                v as f32 * 0.25 - 250.0
            })
            .collect()
    }

    fn split_checksum(sum: u64) -> Vec<RowOutcome> {
        vec![
            sampled_outcome((sum & 0xffff_ffff) as u32),
            sampled_outcome((sum >> 32) as u32),
        ]
    }

    fn join_checksum(outcomes: &[RowOutcome]) -> Result<u64> {
        let tokens = tokens_of(outcomes)?;
        ensure!(
            tokens.len() == RECORD_ROWS,
            "{} checksum words",
            tokens.len()
        );
        Ok(u64::from(tokens[0]) | (u64::from(tokens[1]) << 32))
    }

    #[test]
    fn stage_index_parses_typed_values() {
        assert_eq!("0".parse::<StageIndex>(), Ok(StageIndex::First));
        assert_eq!("last".parse::<StageIndex>(), Ok(StageIndex::Last));
        assert_eq!(StageIndex::Last.index(), STAGES - 1);
        assert!("2".parse::<StageIndex>().is_err());
    }

    #[test]
    fn phases_and_configs_parse() {
        let p: Phases = "correct,power".parse().unwrap();
        assert!(p.correct && p.power && !p.bench && !p.profile);
        assert!("all".parse::<Phases>().unwrap().bench);
        let profile: Phases = "profile".parse().unwrap();
        assert!(profile.profile && !profile.correct && !profile.bench);
        assert!(!"all".parse::<Phases>().unwrap().profile);
        assert!("fast".parse::<Phases>().is_err());
        let at = |ctx, batch, groups, kv| BenchConfig {
            ctx,
            batch,
            groups,
            kv,
        };
        assert_eq!(
            parse_configs("1024x1, 8192x4m2:f16", Glm5NextKvFormat::I8G64).unwrap(),
            vec![
                at(1024, 1, 1, Glm5NextKvFormat::I8G64),
                at(8192, 4, 2, Glm5NextKvFormat::F16)
            ]
        );
        assert!(parse_configs("1024", Glm5NextKvFormat::F16).is_err());
        assert!(parse_configs("1024x3m2", Glm5NextKvFormat::F16).is_err());
        assert!(parse_configs("1024x1:fp8", Glm5NextKvFormat::F16).is_err());
        let all = default_configs(Glm5NextKvFormat::I8G64, Glm5NextKvFormat::F16);
        assert!(all.iter().any(|c| c.ctx == 256 << 10 && c.batch == 4));
        assert!(all.iter().all(|c| c.batch % c.groups == 0));
    }

    #[test]
    fn chunks_cover_the_prompt_like_the_model_does() {
        let single = chunk_plan(1, 10_000, 16_384, MAILBOX_ROWS);
        assert_eq!(single, vec![0..4096, 4096..8192, 8192..10_000]);
        let batched = chunk_plan(4, 600, 65_536, MAILBOX_ROWS);
        assert_eq!(batched, vec![0..256, 256..512, 512..600]);
        assert_eq!(chunk_plan(1, 1, 16_384, MAILBOX_ROWS), vec![0..1]);
        assert_eq!(
            chunk_plan(1, 5_000, 16_384, 2048),
            vec![0..2048, 2048..4096, 4096..5000]
        );
        for (batch, len, cache) in [(1, 131_072, 131_136), (4, 8_192, 8_256), (2, 5, 64)] {
            let chunks = chunk_plan(batch, len, cache, MAILBOX_ROWS);
            assert_eq!(chunks.first().unwrap().start, 0);
            assert_eq!(chunks.last().unwrap().end, len);
            assert!(chunks.windows(2).all(|w| w[0].end == w[1].start));
            assert!(chunks.iter().all(|c| batch * c.len() <= MAILBOX_ROWS));
        }
    }

    #[test]
    fn pipelined_chunks_converge_to_tile_sweet_spots() {
        let lens = |b, n| {
            pipelined_chunk_plan(b, n, MAILBOX_ROWS)
                .into_iter()
                .map(|r| r.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(lens(1, 2036), vec![1024, 1012]);
        assert_eq!(lens(1, 4096), vec![2048, 2048]);
        assert_eq!(lens(1, 8192), vec![2048; 4]);
        let mut exp_32k = vec![4096; 7];
        exp_32k.extend([2048, 2048]);
        assert_eq!(lens(1, 32_768), exp_32k);
        let mut exp_128k = vec![4096; 31];
        exp_128k.extend([2048, 2048]);
        assert_eq!(lens(1, 131_072), exp_128k);
        assert_eq!(lens(4, 1024), vec![512, 512]);
        let mut exp_b4_8k = vec![1024; 7];
        exp_b4_8k.extend([512, 512]);
        assert_eq!(lens(4, 8192), exp_b4_8k);
        let mut exp_b4_256k = vec![1024; 255];
        exp_b4_256k.extend([512, 512]);
        assert_eq!(lens(4, 262_144), exp_b4_256k);
    }

    #[test]
    fn ack_window_holds_back_the_send_that_would_reuse_a_slot() {
        let mut lockstep = AckWindow::new(NonZeroUsize::MIN);
        assert!(!lockstep.must_wait());
        lockstep.sent(0);
        assert!(lockstep.must_wait());
        assert_eq!(lockstep.acked(), Some(0));
        assert!(lockstep.is_empty());

        let mut two = AckWindow::new(NonZeroUsize::new(2).unwrap());
        two.sent(0);
        assert!(!two.must_wait());
        two.sent(3);
        assert!(two.must_wait());
        assert_eq!(two.acked(), Some(0));
        assert!(!two.must_wait());
        assert_eq!(two.acked(), Some(3));
        assert_eq!(two.acked(), None);
    }

    #[test]
    fn comparison_names_the_first_difference() {
        assert_eq!(compare_ids(&[1, 2, 3], &[1, 2, 3]), Comparison::Same);
        assert_eq!(
            compare_ids(&[1, 9, 3], &[1, 2, 3]),
            Comparison::Diverged {
                step: 1,
                got: 9,
                expected: 2
            }
        );
        assert_eq!(
            compare_ids(&[1, 2], &[1, 2, 3]),
            Comparison::Length {
                got: 2,
                expected: 3
            }
        );
        assert_eq!(top_two(&[0.5, 3.0, 2.5, -1.0]), (1, 3.0, 2.5));
    }

    #[test]
    fn slicing_follows_the_pass_length_and_the_mode() {
        assert_eq!(slice_rows(HandoffMode::Whole, 4096, 4), None);
        assert_eq!(slice_rows(HandoffMode::Sliced, SLICE_MIN_ROWS - 1, 4), None);
        assert_eq!(slice_rows(HandoffMode::Sliced, 4096, 4), Some(1024));
        assert_eq!(slice_rows(HandoffMode::Sliced, 1001, 4), Some(251));
        assert_eq!(slice_rows(HandoffMode::Sliced, 4096, 1), None);
        for rows in [256, 257, 1001, 2047, 4096] {
            let per_rank = slice_rows(HandoffMode::Sliced, rows, 4).unwrap();
            assert!(per_rank * 4 >= rows && per_rank * 4 < rows + 4);
            assert!(per_rank <= mailbox_rows(HandoffMode::Sliced, 4096, 4));
        }
        assert_eq!(mailbox_rows(HandoffMode::Whole, 4096, 4), 4096);
        assert_eq!(mailbox_rows(HandoffMode::Sliced, 4096, 4), 1024);
        assert_eq!(mailbox_rows(HandoffMode::Sliced, 512, 4), SLICE_MIN_ROWS);
    }

    #[test]
    fn profile_windows_parse() {
        assert_eq!(
            parse_windows("decode-8k-b4, prefill-32k,decode-256k-b1").unwrap(),
            vec![
                ProfileWindow::Decode {
                    ctx: 8 << 10,
                    batch: 4
                },
                ProfileWindow::Prefill {
                    tokens: 32 << 10,
                    batch: 1,
                    tail: 32 << 10
                },
                ProfileWindow::Decode {
                    ctx: 256 << 10,
                    batch: 1
                },
            ]
        );
        assert_eq!(
            ProfileWindow::Decode {
                ctx: 1 << 10,
                batch: 1
            }
            .name(),
            "profile-decode-1k-b1"
        );
        let tail = ProfileWindow::Prefill {
            tokens: 256 << 10,
            batch: 4,
            tail: 8 << 10,
        };
        for spec in ["prefill-256k-b4-t8k", "prefill-256k-t8k-b4"] {
            assert_eq!(parse_windows(spec).unwrap(), vec![tail]);
        }
        assert_eq!(tail.name(), "profile-prefill-256k-b4-t8k");
        let whole = parse_windows("prefill-8k-b1").unwrap()[0];
        assert_eq!(whole.name(), "profile-prefill-8k");
        for bad in [
            "decode-8k",
            "decode-8-b1",
            "prefill-8k-4",
            "prefill-8k-b0",
            "prefill-8k-t16k",
            "prefill-8k-t0k",
            "decode-8k-4",
            "train-8k",
        ] {
            assert!(parse_windows(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn transport_and_handoff_parse_typed_values() {
        assert_eq!("auto".parse::<Transport>(), Ok(Transport::Auto));
        assert_eq!("host".parse::<Transport>(), Ok(Transport::Host));
        assert_eq!("ipc".parse::<Transport>(), Ok(Transport::Ipc));
        assert_eq!(Transport::Auto.resolve(true), Transport::Ipc);
        assert_eq!(Transport::Auto.resolve(false), Transport::Host);
        assert!("nvlink".parse::<Transport>().is_err());
        assert_eq!("sliced".parse::<HandoffMode>(), Ok(HandoffMode::Sliced));
        assert_eq!("whole".parse::<HandoffMode>(), Ok(HandoffMode::Whole));
        assert!("half".parse::<HandoffMode>().is_err());
    }

    #[test]
    fn the_handoff_is_one_aligned_field_of_streams() {
        let spec = handoff_spec(STREAM_ROW_ELEMS, STREAM_DTYPE).unwrap();
        assert_eq!(spec.fields().len(), 1);
        assert_eq!(spec.fields()[0].row_bytes(), 64 * 1024);
        assert_eq!(spec.payload_bytes(MAILBOX_ROWS), 256 << 20);
    }

    #[test]
    fn stage_plans_tile_the_model() {
        let session: SessionName = "plan".parse().unwrap();
        let first = stage_plan(StageIndex::First, NUM_LAYERS, None, session.clone()).unwrap();
        let last = stage_plan(StageIndex::Last, NUM_LAYERS, None, session.clone()).unwrap();
        assert_eq!(first.spec.layers.start, 0);
        assert_eq!(first.spec.layers.end, last.spec.layers.start);
        assert_eq!(last.spec.layers.end, NUM_LAYERS);
        assert!(first.spec.embed && !first.spec.head);
        assert!(!last.spec.embed && last.spec.head);
        assert_eq!(
            first.pipeline.layers(NUM_LAYERS).unwrap(),
            first.spec.layers
        );
        let moved = stage_plan(StageIndex::Last, NUM_LAYERS, Some(23), session.clone()).unwrap();
        assert_eq!(moved.spec.layers, 23..NUM_LAYERS);
        assert!(stage_plan(StageIndex::Last, NUM_LAYERS, Some(NUM_LAYERS), session).is_err());
    }

    fn spawn_stage(stage: StageIndex, session: &SessionName, ranks: usize) -> Result<Child> {
        let name = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        Ok(Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                &format!("{name}::{TRANSPORT_TEST}"),
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(STAGE_ENV, stage.index().to_string())
            .env(SESSION_ENV, session.as_str())
            .env(RANKS_ENV, ranks.to_string())
            .spawn()?)
    }

    // Both children must finish well; a child that dies leaves the other waiting forever, so it is killed.
    fn wait_for_both(children: &mut [Child]) -> Result<()> {
        let start = Instant::now();
        let mut status = vec![None; children.len()];
        while status.iter().any(Option::is_none) {
            for (child, slot) in children.iter_mut().zip(&mut status) {
                if slot.is_none() {
                    *slot = child.try_wait()?;
                }
            }
            let failed = status.iter().flatten().any(|s| !s.success());
            if failed || start.elapsed() > TRANSPORT_TIMEOUT {
                for child in children.iter_mut() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                bail!("a transport stage failed or timed out: {status:?}");
            }
            std::thread::sleep(POLL);
        }
        Ok(())
    }

    struct TransportCase {
        rows: usize,
        verify_rounds: usize,
        timed_rounds: usize,
    }

    const TRANSPORT_CASES: [TransportCase; 5] = [
        TransportCase {
            rows: 1,
            verify_rounds: 3,
            timed_rounds: 400,
        },
        TransportCase {
            rows: 4,
            verify_rounds: 3,
            timed_rounds: 400,
        },
        TransportCase {
            rows: 64,
            verify_rounds: 3,
            timed_rounds: 200,
        },
        TransportCase {
            rows: 1024,
            verify_rounds: 2,
            timed_rounds: 30,
        },
        TransportCase {
            rows: 4096,
            verify_rounds: 2,
            timed_rounds: 12,
        },
    ];

    fn transport_rank(
        plan: &StagePlan,
        transport: Transport,
        depth: NonZeroUsize,
        rank: usize,
        ranks: usize,
        barrier: &Barrier,
    ) -> Result<()> {
        let device = Device::new_cuda(rank)?;
        device
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let runtime = connect_stage(LinkSetup {
            plan,
            num_layers: NUM_LAYERS,
            spec: handoff_spec(STREAM_ROW_ELEMS, STREAM_DTYPE)?,
            max_rows: MAILBOX_ROWS,
            depth,
            rank,
            tp_size: ranks,
            transport,
            handoff: HandoffMode::Whole,
            device: &device,
        })?;
        let first = plan.index == StageIndex::First;
        let mut base_us = 0.0;
        for case in &TRANSPORT_CASES {
            let rows = case.rows;
            let n = rows * STREAM_ROW_ELEMS;
            barrier.wait();
            for round in 0..case.verify_rounds {
                let seed = ((rows as u64) << 32) | round as u64;
                let forward = runtime.begin_forward();
                if first {
                    let host = pattern(seed, n);
                    let expect = fnv(&host);
                    let tensor = Tensor::from_vec(host, (rows, STREAM_ROW_ELEMS), &device)?;
                    device.synchronize()?;
                    forward.hand_off(rows, &[&tensor])?;
                    let got = join_checksum(&runtime.exchange_outcomes(RECORD_ROWS, Vec::new)?)?;
                    ensure!(
                        got == expect,
                        "rank {rank}: {rows} rows round {round}: checksum {got:#x}, expected {expect:#x}"
                    );
                } else {
                    let tensor = forward.receive(rows)?.pop().context("no field")?;
                    let host = tensor.flatten_all()?.to_vec1::<f32>()?;
                    let sum = fnv(&host);
                    ensure!(
                        sum == fnv(&pattern(seed, n)),
                        "rank {rank}: {rows} rows round {round}: payload differs"
                    );
                    runtime.exchange_outcomes(RECORD_ROWS, || split_checksum(sum))?;
                    forward.finish()?;
                }
            }
            let mut rtt_us = Vec::with_capacity(case.timed_rounds);
            let held = if first {
                let t = Tensor::from_vec(pattern(7, n), (rows, STREAM_ROW_ELEMS), &device)?;
                device.synchronize()?;
                Some(t)
            } else {
                None
            };
            barrier.wait();
            for _ in 0..case.timed_rounds {
                let begin = Instant::now();
                let forward = runtime.begin_forward();
                if let Some(tensor) = &held {
                    forward.hand_off(rows, &[tensor])?;
                    runtime.exchange_outcomes(RECORD_ROWS, Vec::new)?;
                    rtt_us.push(begin.elapsed().as_secs_f64() * 1e6);
                } else {
                    let tensor = forward.receive(rows)?.pop().context("no field")?;
                    tensor.device().synchronize()?;
                    runtime.exchange_outcomes(RECORD_ROWS, || split_checksum(0))?;
                    forward.finish()?;
                }
            }
            if first {
                let bytes = rows * STREAM_ROW_ELEMS * STREAM_DTYPE.size_in_bytes();
                let med = median(&rtt_us);
                if rows == 1 {
                    base_us = med;
                }
                let min = rtt_us.iter().copied().fold(f64::INFINITY, f64::min);
                let max = rtt_us.iter().copied().fold(0.0, f64::max);
                let gbps = bytes as f64 / ((med - base_us).max(1.0) * 1e3);
                println!(
                    "PPTRANSPORT rank={rank} rows={rows} bytes={bytes} rtt_us median={med:.1} min={min:.1} max={max:.1} payload_gb_s={gbps:.2}"
                );
            }
        }
        Ok(())
    }

    fn transport_child(stage: StageIndex, session: SessionName, ranks: usize) -> Result<()> {
        let depth = env_value(DEPTH_ENV)?
            .unwrap_or_else(|| NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap());
        let transport = env_value(TRANSPORT_ENV)?.unwrap_or(Transport::Auto);
        let tuning = Glm5NextTuning::from_env().map_err(anyhow::Error::msg)?;
        set_glm5_next_tuning(tuning)
            .map_err(|_| anyhow::anyhow!("the process already declared other GLM-5.3 switches"))?;
        println!("PPTUNING {tuning}");
        let plan = stage_plan(stage, NUM_LAYERS, None, session)?;
        set_pipeline_stage(plan.pipeline.clone())
            .map_err(|_| anyhow::anyhow!("the process already has another pipeline stage"))?;
        let p2p_ok = with_links(|links| {
            links.all_min(u64::from(
                crate::models::glm5_next::pp_scaled::probe_local_stage_p2p(ranks),
            ))
        })? == 1;
        let transport = transport.resolve(p2p_ok);
        let barrier = Barrier::new(ranks);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..ranks)
                .map(|rank| {
                    let (plan, barrier) = (&plan, &barrier);
                    s.spawn(move || {
                        let result = transport_rank(plan, transport, depth, rank, ranks, barrier);
                        if let Err(e) = &result {
                            eprintln!("transport rank {rank} failed: {e:?}");
                            std::process::exit(1);
                        }
                        result
                    })
                })
                .collect();
            handles
                .into_iter()
                .try_for_each(|h| h.join().expect("transport rank panicked"))
        })
    }

    // Hands [rows, 4 * 4096] f32 streams from a first-stage process to a last-stage process through the real mailboxes and
    // token ring (two processes, so CUDA IPC works), checks every element by checksum and times the round trips.
    #[test]
    #[ignore]
    fn glm5_next_pp_transport() -> Result<()> {
        let ranks = env_value::<usize>(RANKS_ENV)?.unwrap_or(1);
        match env_value::<StageIndex>(STAGE_ENV)? {
            Some(stage) => {
                let session =
                    env_value(SESSION_ENV)?.unwrap_or_else(|| PP_SESSION.parse().unwrap());
                transport_child(stage, session, ranks)
            }
            None => {
                let session: SessionName = format!("tr{}", std::process::id()).parse().unwrap();
                let mut children = [
                    spawn_stage(StageIndex::First, &session, ranks)?,
                    spawn_stage(StageIndex::Last, &session, ranks)?,
                ];
                wait_for_both(&mut children)
            }
        }
    }

    fn tokenizer() -> Result<Tokenizer> {
        Tokenizer::from_file(Path::new(HF_DIR).join("tokenizer.json")).map_err(anyhow::Error::msg)
    }

    fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec())
    }

    // The shortest number list that makes the long prompt at least `tokens` tokens.
    fn long_prompt_ids(tokenizer: &Tokenizer, tokens: usize) -> Result<Vec<u32>> {
        let ids = |n: usize| {
            let list = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>();
            encode(
                tokenizer,
                &format!("{LONG_HEAD}{}{LONG_TAIL}", list.join(", ")),
            )
        };
        let (mut lo, mut hi) = (0, MAX_FILLER_NUMBERS);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if ids(mid)?.len() >= tokens {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        ids(lo)
    }

    // Every file of the prompt directory, tokenized, in name order.
    fn bench_texts(tokenizer: &Tokenizer) -> Result<Vec<Vec<u32>>> {
        let dir = std::env::var_os(PROMPT_DIR_ENV)
            .with_context(|| format!("set {PROMPT_DIR_ENV} to a directory of prompt texts"))?;
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<_, _>>()?;
        paths.sort();
        let mut texts = Vec::with_capacity(paths.len());
        for path in paths {
            // The texts are byte-truncated, so the last character may be cut.
            let ids = encode(tokenizer, &String::from_utf8_lossy(&std::fs::read(&path)?))?;
            ensure!(!ids.is_empty(), "{} has no tokens", path.display());
            texts.push(ids);
        }
        ensure!(!texts.is_empty(), "the bench prompt directory is empty");
        Ok(texts)
    }

    // `batch` rows of `ctx` tokens; row i reads the texts from the i-th one on, cycling.
    fn bench_rows(texts: &[Vec<u32>], batch: usize, ctx: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(batch * ctx);
        for row in 0..batch {
            let (mut left, mut k) = (ctx, row);
            while left > 0 {
                let text = &texts[k % texts.len()];
                let take = left.min(text.len());
                out.extend_from_slice(&text[..take]);
                left -= take;
                k += 1;
            }
        }
        out
    }

    struct Agree {
        stage_min: AtomicU64,
        result: AtomicU64,
        // The probed passes of every rank of the stage, until rank 0 has summed them up.
        probed: std::sync::Mutex<Vec<PassSample>>,
    }

    struct RankCtx<'a> {
        rank: usize,
        dev: Device,
        model: Glm5NextModel,
        runtime: StageRuntime,
        plan: &'a StagePlan,
        barrier: &'a Barrier,
        agree: &'a Agree,
        env: &'a RunEnv,
        hf: &'a Glm5NextHfConfig,
        gather: AllGather,
        bridge: Option<Arc<crate::models::glm5_next::pp_scaled::StageHandoffBridge>>,
    }

    impl RankCtx<'_> {
        // A driver of `batch` sequences in one cache, its passes bounded by what that cache leaves on every rank.
        fn driver(
            &self,
            batch: usize,
            cache_tokens: usize,
            kv: Glm5NextKvFormat,
        ) -> Result<StageDriver<'_>> {
            let budget = self.pass_budget(batch, cache_tokens, kv)?;
            self.driver_with(cache_tokens, kv, budget)
        }

        fn driver_with(
            &self,
            cache_tokens: usize,
            kv: Glm5NextKvFormat,
            budget: Option<PassBudget>,
        ) -> Result<StageDriver<'_>> {
            let mut driver = StageDriver::new(DriverSetup {
                model: &self.model,
                runtime: &self.runtime,
                cache_tokens,
                pass_rows: self.env.pass_rows,
                format: kv,
                depth: self.env.depth,
                handoff: self.env.handoff,
                rank: self.rank,
                tp_size: STAGE_TP_WORLD,
                gather: Some(self.gather.clone()),
            })?
            .with_handoff_bridge(self.bridge.clone());
            if let Some(budget) = budget {
                driver.set_pass_budget(budget);
            }
            Ok(driver)
        }

        // What the tightest rank of either stage keeps for a pass beside the caches of `batch` sequences, which are
        // not allocated yet. The cache-token rule takes no budget, so it agrees on none.
        fn pass_budget(
            &self,
            batch: usize,
            cache_tokens: usize,
            kv: Glm5NextKvFormat,
        ) -> Result<Option<PassBudget>> {
            if self.env.tuning.chunk_rows == ChunkRows::Legacy {
                return Ok(None);
            }
            let held = (mla_layers(self) * batch * cache_tokens * kv.token_bytes()) as u64;
            let spare = self.agree_min(self.free_bytes()?.saturating_sub(held), true)?;
            Ok(Some(PassBudget::for_driver(spare)))
        }

        // Smallest `local` over the ranks of this stage, and over the other stage too when `across` is set.
        fn agree_min(&self, local: u64, across: bool) -> Result<u64> {
            self.agree.stage_min.fetch_min(local, Ordering::SeqCst);
            self.barrier.wait();
            if self.rank == 0 {
                let mut min = self.agree.stage_min.swap(u64::MAX, Ordering::SeqCst);
                if across {
                    min = with_links(|links| links.all_min(min))?;
                }
                self.agree.result.store(min, Ordering::SeqCst);
            }
            self.barrier.wait();
            Ok(self.agree.result.load(Ordering::SeqCst))
        }

        fn log(&self) -> bool {
            self.rank == 0
        }

        fn tag(&self) -> &'static str {
            match self.plan.index {
                StageIndex::First => "S0",
                StageIndex::Last => "S1",
            }
        }

        fn phase(&self, name: &str, edge: &str) {
            if self.log() {
                println!(
                    "PPPHASE {} {name} {edge} unix={:.3}",
                    self.tag(),
                    unix_secs()
                );
            }
        }

        fn free_bytes(&self) -> Result<u64> {
            let (free, _) = self
                .dev
                .as_cuda_device()?
                .cuda_stream()
                .context()
                .mem_get_info()
                .map_err(candle_core::Error::wrap)?;
            Ok(free as u64)
        }

        // Drops the probed passes of whatever ran before a measured run.
        fn reset_probe(&self) -> Result<()> {
            if let Some(probe) = self.model.probe() {
                probe.drain().map_err(anyhow::Error::msg)?;
            }
            Ok(())
        }

        // Prints this rank's probed prefill passes since the last reset, and on rank 0 how the ranks of the stage
        // differ over them. Every rank calls it at the same point; a stage without a probe prints nothing.
        fn report_probe(&self, label: &str) -> Result<()> {
            let Some(probe) = self.model.probe() else {
                return Ok(());
            };
            let samples = probe.drain().map_err(anyhow::Error::msg)?;
            for sample in &samples {
                println!("{}", sample.line());
            }
            let pool = || {
                self.agree
                    .probed
                    .lock()
                    .expect("the probe pool lock is never poisoned")
            };
            pool().extend(samples);
            self.barrier.wait();
            if self.log() {
                let all = std::mem::take(&mut *pool());
                for line in skew_lines(&format!("{} {label}", self.tag()), &all) {
                    println!("{line}");
                }
            }
            self.barrier.wait();
            Ok(())
        }

        // Where this rank keeps a prompt: where its model reads the ids of a whole pass from.
        fn prompt_device(&self) -> Device {
            self.model.token_device(
                PassKind::Prefill,
                crate::models::glm5_next::model::PREFILL_CHUNK_ROWS,
            )
        }
    }

    // Loads this stage's layers on the visible GPUs, one thread per rank, joins the pipeline and runs `work` on every rank.
    fn run_stage<F>(env: &RunEnv, work: F) -> Result<()>
    where
        F: Fn(&RankCtx<'_>) -> Result<()> + Sync,
    {
        let dir = Path::new(HF_DIR);
        ensure!(
            dir.join(HF_INDEX_FILE).exists(),
            "no checkpoint at {HF_DIR}"
        );
        mistralrs_quant::v100_set_enabled(true);
        if let Some(level) = env.trace {
            let _ = tracing_subscriber::fmt()
                .with_max_level(level)
                .with_writer(std::io::stderr)
                .try_init();
        }
        let ckpt = Glm5NextHfCheckpoint::open(dir)?;
        let hf = ckpt.config()?;
        let plan = stage_plan(
            env.stage,
            hf.model.num_hidden_layers,
            env.boundary,
            env.session.clone(),
        )?;
        set_pipeline_stage(plan.pipeline.clone())
            .map_err(|_| anyhow::anyhow!("the process already has another pipeline stage"))?;
        let nccl_id = Id::new();
        let barrier = Barrier::new(STAGE_TP_WORLD);
        let agree = Agree {
            stage_min: AtomicU64::new(u64::MAX),
            result: AtomicU64::new(0),
            probed: std::sync::Mutex::new(Vec::new()),
        };
        std::thread::scope(|s| {
            let handles: Vec<_> =
                (0..STAGE_TP_WORLD)
                    .map(|rank| {
                        let (ckpt, hf, plan, barrier, agree, work) =
                            (&ckpt, &hf, &plan, &barrier, &agree, &work);
                        s.spawn(move || {
                            let body =
                                || -> Result<()> {
                                    let dev = Device::new_cuda(rank)?;
                                    dev.as_cuda_device()?
                                        .cuda_stream()
                                        .context()
                                        .bind_to_thread()
                                        .map_err(candle_core::Error::wrap)?;
                                    let comm = Arc::new(Comm::from_device_in_process(
                                        nccl_id,
                                        &dev,
                                        rank,
                                        STAGE_TP_WORLD,
                                        mistralrs_quant::distributed::InProcessPush::On,
                                    )?);
                                    let begin = Instant::now();
                                    let (vb, experts) =
                                        crate::models::glm5_next::test_load::TestLoad::from_env()
                                            .weights(&ckpt, &hf, DType::F16, &dev)?;
                                    let mut model = Glm5NextModel::new_stage(
                                        &hf.model,
                                        vb,
                                        &comm,
                                        DType::F16,
                                        &experts,
                                        &plan.spec,
                                    )?;
                                    if plan.spec.embed {
                                        model.move_embedding_to_host()?;
                                    }
                                    crate::pipeline::cuda_graph::trim_cuda_graph_memory(
                                        &dev.as_cuda_device()?.cuda_stream(),
                                    )?;
                                    dev.synchronize()?;
                                    if rank == 0 {
                                        println!("load {:.1} s", begin.elapsed().as_secs_f64());
                                    }
                                    barrier.wait();
                                    if rank == 0 {
                                        let local = u64::from(
                                    crate::models::glm5_next::pp_scaled::probe_local_stage_p2p(
                                        STAGE_TP_WORLD,
                                    ),
                                );
                                        let agreed = with_links(|links| links.all_min(local))?;
                                        agree.result.store(agreed, Ordering::SeqCst);
                                    }
                                    barrier.wait();
                                    let transport = env
                                        .transport
                                        .resolve(agree.result.load(Ordering::SeqCst) == 1);
                                    let codec =
                                        crate::models::glm5_next::pp_scaled::PpCodec::from_env()?
                                            .resolve(transport == Transport::Host);
                                    let gather = AllGather::new(&comm, 0);
                                    let bridge = Arc::new(
                                crate::models::glm5_next::pp_scaled::StageHandoffBridge::new(
                                    crate::models::glm5_next::pp_scaled::BridgeSetup {
                                        codec,
                                        handoff: env.handoff,
                                        rank,
                                        tp_size: STAGE_TP_WORLD,
                                        max_pass_rows: env.pass_rows,
                                        front_taps: 0,
                                        is_receiver: !plan.spec.embed,
                                        device: &dev,
                                        comm: Some(&comm),
                                        gather: Some(Arc::new(gather.clone())),
                                    },
                                )?,
                            );
                                    let runtime = connect_stage(LinkSetup {
                                plan,
                                num_layers: hf.model.num_hidden_layers,
                                spec: crate::models::glm5_next::pp_scaled::handoff_spec_for_codec(
                                    codec,
                                    hf.model.mhc_expansion_rate * hf.model.hidden_size,
                                    0,
                                )?,
                                max_rows: mailbox_rows(env.handoff, env.pass_rows, STAGE_TP_WORLD),
                                depth: env.depth,
                                rank,
                                tp_size: STAGE_TP_WORLD,
                                transport,
                                handoff: env.handoff,
                                device: &dev,
                            })?;
                                    work(&RankCtx {
                                        rank,
                                        dev,
                                        model,
                                        runtime,
                                        plan,
                                        barrier,
                                        agree,
                                        env,
                                        hf,
                                        gather,
                                        bridge: Some(bridge),
                                    })
                                };
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => {
                                    eprintln!("rank {rank} failed: {e:?}");
                                    stop_group(&format!("rank {rank} failed"));
                                }
                                Err(_) => stop_group(&format!("rank {rank} panicked")),
                            }
                        })
                    })
                    .collect();
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
        Ok(())
    }

    struct Prompt {
        name: &'static str,
        ids: Vec<u32>,
        stop_at_eos: bool,
        exact: bool,
        reference: Vec<u32>,
    }

    fn describe(
        r: &RankCtx<'_>,
        name: &str,
        mode: &str,
        got: &[u32],
        reference: &[u32],
        logits: &[Vec<f32>],
    ) {
        let compared = compare_ids(got, &reference[..reference.len().min(got.len())]);
        let gap = |step: usize| {
            logits.get(step).map(|row| {
                let (_, top, second) = top_two(row);
                (top - second, top)
            })
        };
        match compared {
            Comparison::Same if got.len() == reference.len() => {
                println!(
                    "PPCHECK {} {name} {mode}: all {} ids equal the TP8 reference",
                    r.tag(),
                    got.len()
                );
            }
            Comparison::Same | Comparison::Length { .. } => {
                println!(
                    "PPCHECK {} {name} {mode}: {} ids, the TP8 reference has {}; the common prefix is equal",
                    r.tag(),
                    got.len(),
                    reference.len()
                );
            }
            Comparison::Diverged {
                step,
                got: g,
                expected,
            } => {
                let detail = logits.get(step).map(|row| {
                    format!(
                        "logit of the chosen id {:.4}, of the TP8 id {:.4}, gap {:.4}",
                        row[g as usize],
                        row[expected as usize],
                        row[g as usize] - row[expected as usize]
                    )
                });
                println!(
                    "PPDIVERGE {} {name} {mode}: step {step} chose {g}, TP8 chose {expected}; {}",
                    r.tag(),
                    detail.unwrap_or_else(|| "no logits on this stage".into())
                );
            }
        }
        let tightest = (0..got.len())
            .filter_map(|s| gap(s).map(|(g, _)| (s, g)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((step, g)) = tightest {
            println!(
                "PPGAP {} {name} {mode}: tightest top1-top2 logit gap {g:.4} at step {step} (near tie below {NEAR_TIE_GAP})",
                r.tag()
            );
        }
    }

    fn correctness_phase(r: &RankCtx<'_>, prompts: &[Prompt]) -> Result<()> {
        r.phase("correct", "start");
        for kv in [r.env.kv, other_format(r.env.kv)] {
            correctness_pass(r, prompts, kv)?;
        }
        r.phase("correct", "end");
        Ok(())
    }

    // Greedy ids of every prompt with the MLA cache stored as `kv`; only f16 must equal the TP8 ids, I8G64 reports where
    // it parts from them.
    fn correctness_pass(r: &RankCtx<'_>, prompts: &[Prompt], kv: Glm5NextKvFormat) -> Result<()> {
        let mut driver = r.driver(1, CORRECTNESS_CACHE_TOKENS, kv)?;
        driver.set_keep_logits(r.log());
        driver.set_timing(true);
        for prompt in prompts {
            let ids = Tensor::new(prompt.ids.as_slice(), &r.prompt_device())?.unsqueeze(0)?;
            let tensor = r.plan.spec.embed.then_some(&ids);
            let stop: &[u32] = if prompt.stop_at_eos {
                &r.hf.eos_token_ids
            } else {
                &[]
            };
            let mut runs = Vec::new();
            for (mode, mode_label) in [(PassMode::Eager, "eager"), (PassMode::Graph, "graph")] {
                let label = format!("{kv:?} {mode_label}");
                driver.reset();
                let g = generate(
                    &mut driver,
                    tensor,
                    &GenerationPlan {
                        batch: 1,
                        prompt_len: prompt.ids.len(),
                        max_new: MAX_NEW_TOKENS,
                        stop,
                        mode,
                    },
                )?;
                let logits = driver.take_logit_log();
                let times = driver.pass_times()?;
                if r.log() {
                    println!(
                        "PPRUN {} {} {label}: prefill {} tokens {:.1} ms, {} steps, median {:.2} ms/token",
                        r.tag(),
                        prompt.name,
                        prompt.ids.len(),
                        g.prefill_ms,
                        g.step_ms.len(),
                        median(&g.step_ms)
                    );
                    println!(
                        "PPRUN {} {} {label}: step ms {:?}",
                        r.tag(),
                        prompt.name,
                        rounded(&g.step_ms)
                    );
                    let chunks = driver.chunks(1, prompt.ids.len()).len();
                    let (prefill, decode) = times.split_at(chunks.min(times.len()));
                    let sum =
                        |t: &[PassTimes], f: fn(&PassTimes) -> f64| t.iter().map(f).sum::<f64>();
                    println!(
                        "PPGPU {} {} {label}: prefill compute {:.1} ms io {:.1} ms; decode median compute {:.2} ms io {:.2} ms",
                        r.tag(),
                        prompt.name,
                        sum(prefill, |t| t.compute_ms),
                        sum(prefill, |t| t.io_ms),
                        median(&decode.iter().map(|t| t.compute_ms).collect::<Vec<_>>()),
                        median(&decode.iter().map(|t| t.io_ms).collect::<Vec<_>>())
                    );
                    describe(
                        r,
                        prompt.name,
                        &label,
                        &g.rows[0],
                        &prompt.reference,
                        &logits,
                    );
                }
                runs.push(g.rows.into_iter().next().unwrap_or_default());
            }
            ensure!(
                runs[0] == runs[1],
                "{}: graph decode picked other tokens than eager",
                prompt.name
            );
            for head in [Glm5NextHeadMode::Greedy, Glm5NextHeadMode::GreedyHost] {
                driver.reset();
                driver.set_keep_logits(false);
                driver.set_head(head);
                let g = generate(
                    &mut driver,
                    tensor,
                    &GenerationPlan {
                        batch: 1,
                        prompt_len: prompt.ids.len(),
                        max_new: MAX_NEW_TOKENS,
                        stop,
                        mode: PassMode::Graph,
                    },
                )?;
                driver.set_head(Glm5NextHeadMode::Logits);
                driver.set_keep_logits(r.log());
                driver.take_logit_log();
                driver.pass_times()?;
                let same = g.rows[0] == runs[1];
                if r.log() {
                    println!(
                        "PPHEADCHECK {} {} {kv:?} {head:?}: {} ids, {}",
                        r.tag(),
                        prompt.name,
                        g.rows[0].len(),
                        if same {
                            "identical to the logits path"
                        } else {
                            "DIFFERENT"
                        }
                    );
                }
                ensure!(
                    same,
                    "{}: the {head:?} head picked other tokens than the logits path: {:?} vs {:?}",
                    prompt.name,
                    g.rows[0],
                    runs[1]
                );
            }
            if prompt.exact && kv == Glm5NextKvFormat::F16 {
                ensure!(
                    runs[1] == prompt.reference,
                    "{}: ids {:?} differ from the TP8 reference {:?}",
                    prompt.name,
                    runs[1],
                    prompt.reference
                );
            }
            r.barrier.wait();
        }
        Ok(())
    }

    fn mla_layers(r: &RankCtx<'_>) -> usize {
        r.hf.model.layer_types[r.plan.spec.layers.clone()]
            .iter()
            .filter(|&&t| t == Glm5NextLayerType::MlaAttention)
            .count()
    }

    // What one rank allocates for a config beyond the weights: this stage's MLA caches, a prefill chunk's indexer scores
    // and a fixed allowance for activations and graph pools.
    fn stage_need(
        mla_layers: usize,
        config: &BenchConfig,
        pass_rows: usize,
        decode_steps: usize,
    ) -> u64 {
        let (batch, ctx) = (config.batch, config.ctx);
        let cache_tokens = ctx + decode_steps + BENCH_CACHE_ROOM;
        let cache = mla_layers * batch * cache_tokens * config.kv.token_bytes();
        let rows = prefill_chunk_rows_for(true, config.kv, batch, cache_tokens).min(pass_rows);
        let scores = (rows * ctx).min(SCORE_BYTES_MAX);
        (cache + scores) as u64 + BENCH_HEADROOM_BYTES
    }

    // What one request of `config` costs on this stage: the wall time of its prefill and of the decode steps that follow,
    // and the MLA cache it holds against the memory this stage had free after loading.
    struct RequestRecord<'a> {
        config: &'a BenchConfig,
        mla_layers: usize,
        free_after_load: u64,
        decode_steps: usize,
        prefill_ms: f64,
        step_ms: &'a [f64],
        memory_delta: Option<u64>,
    }

    fn print_request(r: &RankCtx<'_>, rec: &RequestRecord<'_>) {
        let BenchConfig { ctx, batch, kv, .. } = *rec.config;
        let decode_ms: f64 = rec.step_ms.iter().sum();
        let median_ms = median(&rec.step_ms[BENCH_GRAPH_WARM_STEPS.min(rec.step_ms.len())..]);
        let token_bytes = rec.mla_layers * kv.token_bytes();
        let held_tokens = batch * (ctx + rec.decode_steps);
        let capacity_tokens =
            rec.free_after_load.saturating_sub(BENCH_HEADROOM_BYTES) as usize / token_bytes.max(1);
        println!(
            "PPREQ {} {}: batch={batch} ctx={ctx} kv={kv:?} steps={} prefill_ms={:.1} decode_ms={decode_ms:.1} decode_median_ms={median_ms:.2} request_ms={:.1} kv_layers={} kv_tokens={held_tokens} kv_gib={:.3} kv_capacity_tokens={capacity_tokens} kv_capacity_gib={:.3} kv_pct={:.1} free_after_load_gib={:.2} mem_delta_gib={:.3}",
            r.tag(),
            rec.config.label(),
            rec.decode_steps,
            rec.prefill_ms,
            rec.prefill_ms + decode_ms,
            rec.mla_layers,
            (held_tokens * token_bytes) as f64 / GIB,
            (capacity_tokens * token_bytes) as f64 / GIB,
            100.0 * held_tokens as f64 / capacity_tokens.max(1) as f64,
            rec.free_after_load as f64 / GIB,
            rec.memory_delta.map_or(-1.0, |b| b as f64 / GIB),
        );
    }

    fn bench_prompt(
        r: &RankCtx<'_>,
        texts: Option<&[Vec<u32>]>,
        batch: usize,
        ctx: usize,
    ) -> Result<Option<Tensor>> {
        let Some(texts) = texts else {
            return Ok(None);
        };
        Ok(Some(Tensor::from_vec(
            bench_rows(texts, batch, ctx),
            (batch, ctx),
            &r.prompt_device(),
        )?))
    }

    fn bench_phase(r: &RankCtx<'_>, texts: Option<&[Vec<u32>]>) -> Result<()> {
        let free = r.agree_min(r.free_bytes()?, false)?;
        let overall = r.agree_min(free, true)?;
        if r.log() {
            println!(
                "PPMEM {} smallest free after load and connect {:.2} GiB (both stages {:.2} GiB)",
                r.tag(),
                free as f64 / GIB,
                overall as f64 / GIB
            );
            println!("| context | batch | kv | prefill ms | prefill tok/s | decode ms (median) | tok/s total | free GiB |");
        }
        let mla = mla_layers(r);
        for config in &r.env.configs {
            let BenchConfig {
                ctx,
                batch,
                groups,
                kv,
            } = *config;
            let label = config.label();
            let need = stage_need(mla, config, r.env.pass_rows, r.env.decode_steps);
            let fits = r.agree_min(u64::from(need <= free), true)?;
            if fits == 0 {
                if r.log() {
                    println!(
                        "| {ctx} | {batch} | {kv:?} | skipped: this stage needs about {:.1} GiB of {:.1} | | | | |",
                        need as f64 / GIB,
                        free as f64 / GIB
                    );
                }
                continue;
            }
            r.phase(&format!("bench-{label}"), "start");
            if groups > 1 {
                for &head in &r.env.heads {
                    let g = bench_micro(r, texts, config, head)?;
                    let decode_ms =
                        median(&g.step_ms[BENCH_GRAPH_WARM_STEPS.min(g.step_ms.len())..]);
                    if r.log() {
                        println!(
                            "| {ctx} | {batch} in {groups} groups | {kv:?} | {:.0} | {:.0} | {decode_ms:.2} | {:.1} | {:.2} |",
                            g.prefill_ms,
                            (batch * ctx) as f64 / (g.prefill_ms / 1e3),
                            batch as f64 * 1e3 / decode_ms,
                            r.free_bytes()? as f64 / GIB
                        );
                        println!("PPHEAD {} {label} head={head:?}", r.tag());
                        println!("  steps ms {:?}", rounded(&g.step_ms));
                        print_request(
                            r,
                            &RequestRecord {
                                config,
                                mla_layers: mla,
                                free_after_load: free,
                                decode_steps: r.env.decode_steps,
                                prefill_ms: g.prefill_ms,
                                step_ms: &g.step_ms,
                                memory_delta: None,
                            },
                        );
                    }
                    r.agree_min(0, true)?;
                }
                r.phase(&format!("bench-{label}"), "end");
                continue;
            }
            for &head in &r.env.heads {
                let prompt = bench_prompt(r, texts, batch, ctx)?;
                let free_before = r.free_bytes()?;
                let mut driver =
                    r.driver(batch, ctx + r.env.decode_steps + BENCH_CACHE_ROOM, kv)?;
                driver.set_timing(true);
                driver.set_head(head);
                r.agree_min(0, true)?;
                r.reset_probe()?;
                let g = generate(
                    &mut driver,
                    prompt.as_ref(),
                    &GenerationPlan {
                        batch,
                        prompt_len: ctx,
                        max_new: 1 + r.env.decode_steps,
                        stop: &[],
                        mode: PassMode::Graph,
                    },
                )?;
                r.dev.synchronize()?;
                let times = driver.pass_times()?;
                r.report_probe(&label)?;
                let free_after = r.free_bytes()?;
                if r.log() {
                    let chunks = driver.chunks(batch, ctx).len();
                    let (prefill, decode) = times.split_at(chunks.min(times.len()));
                    let decode_ms =
                        median(&g.step_ms[BENCH_GRAPH_WARM_STEPS.min(g.step_ms.len())..]);
                    let compute = median(&decode.iter().map(|t| t.compute_ms).collect::<Vec<_>>());
                    let io = median(&decode.iter().map(|t| t.io_ms).collect::<Vec<_>>());
                    let prefill_compute: f64 = prefill.iter().map(|t| t.compute_ms).sum();
                    let prefill_io: f64 = prefill.iter().map(|t| t.io_ms).sum();
                    println!(
                        "| {ctx} | {batch} | {kv:?} | {:.0} | {:.0} | {decode_ms:.2} | {:.1} | {:.2} |",
                        g.prefill_ms,
                        (batch * ctx) as f64 / (g.prefill_ms / 1e3),
                        batch as f64 * 1e3 / decode_ms,
                        free_after as f64 / GIB
                    );
                    println!("PPHEAD {} {label} head={head:?}", r.tag());
                    println!(
                        "PPPLAN {} {label}: policy={:?} pass_rows={} chunks={chunks}",
                        r.tag(),
                        driver.chunk_policy(),
                        driver.pass_rows(batch)
                    );
                    println!(
                        "PPSTAGE {} {label}: prefill {chunks} chunks gpu compute {prefill_compute:.0} ms io {prefill_io:.0} ms; decode median compute {compute:.2} ms io {io:.2} ms",
                        r.tag()
                    );
                    println!("  steps ms {:?}", rounded(&g.step_ms));
                    print_request(
                        r,
                        &RequestRecord {
                            config,
                            mla_layers: mla,
                            free_after_load: free,
                            decode_steps: r.env.decode_steps,
                            prefill_ms: g.prefill_ms,
                            step_ms: &g.step_ms,
                            memory_delta: Some(free_before.saturating_sub(free_after)),
                        },
                    );
                }
                drop(driver);
                r.dev.synchronize()?;
                r.agree_min(0, true)?;
            }
            r.phase(&format!("bench-{label}"), "end");
        }
        Ok(())
    }

    // `batch` rows split into `groups` micro-batches, each with its own cache, decoded in an interleaved round.
    fn bench_micro(
        r: &RankCtx<'_>,
        texts: Option<&[Vec<u32>]>,
        config: &BenchConfig,
        head: Glm5NextHeadMode,
    ) -> Result<Generation> {
        let BenchConfig {
            ctx,
            batch,
            groups,
            kv,
        } = *config;
        let per = batch / groups;
        let full = bench_prompt(r, texts, batch, ctx)?;
        let prompts = (0..groups)
            .map(|g| full.as_ref().map(|t| t.narrow(0, g * per, per)).transpose())
            .collect::<candle_core::Result<Vec<_>>>()?;
        let cache_tokens = ctx + r.env.decode_steps + BENCH_CACHE_ROOM;
        let budget = r.pass_budget(batch, cache_tokens, kv)?;
        let mut drivers = (0..groups)
            .map(|_| r.driver_with(cache_tokens, kv, budget))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<Option<&Tensor>> = prompts.iter().map(Option::as_ref).collect();
        drivers.iter_mut().for_each(|driver| driver.set_head(head));
        r.agree_min(0, true)?;
        let g = generate_micro(
            &mut drivers,
            &refs,
            &GenerationPlan {
                batch: per,
                prompt_len: ctx,
                max_new: 1 + r.env.decode_steps,
                stop: &[],
                mode: PassMode::Graph,
            },
        )?;
        r.dev.synchronize()?;
        drop(drivers);
        r.dev.synchronize()?;
        r.agree_min(0, true)?;
        Ok(g)
    }

    // Long decode windows of 1 and 4 rows, so that `nvidia-smi dmon` sees the cards' power and utilization.
    fn power_phase(r: &RankCtx<'_>, texts: Option<&[Vec<u32>]>) -> Result<()> {
        for batch in POWER_BATCHES {
            let prompt = bench_prompt(r, texts, batch, POWER_CONTEXT)?;
            let mut driver = r.driver(
                batch,
                POWER_CONTEXT + r.env.power_steps + BENCH_CACHE_ROOM,
                r.env.kv,
            )?;
            let plan = GenerationPlan {
                batch,
                prompt_len: POWER_CONTEXT,
                max_new: 1,
                stop: &[],
                mode: PassMode::Graph,
            };
            let mut last = generate(&mut driver, prompt.as_ref(), &plan)?
                .rows
                .into_iter()
                .map(|row| row[0])
                .collect::<Vec<_>>();
            let warm = BENCH_GRAPH_WARM_STEPS;
            for _ in 0..warm {
                last = driver.decode_step(&last, PassMode::Graph)?;
            }
            r.agree_min(0, true)?;
            let name = format!("power-b{batch}");
            r.phase(&name, "start");
            let begin = Instant::now();
            for _ in 0..r.env.power_steps {
                last = driver.decode_step(&last, PassMode::Graph)?;
            }
            let secs = begin.elapsed().as_secs_f64();
            r.phase(&name, "end");
            if r.log() {
                println!(
                    "PPPOWER {} batch {batch}: {} steps in {secs:.2} s, {:.2} ms/step",
                    r.tag(),
                    r.env.power_steps,
                    secs * 1e3 / r.env.power_steps as f64
                );
            }
            drop(driver);
            r.dev.synchronize()?;
            r.agree_min(0, true)?;
        }
        Ok(())
    }

    fn profiler(on: bool) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        // Safety: called with this rank's context current, while its stream is idle.
        let result = unsafe {
            if on {
                sys::cuProfilerStart()
            } else {
                sys::cuProfilerStop()
            }
        };
        result.result().map_err(candle_core::Error::wrap)?;
        Ok(())
    }

    // Starts a capture window once every rank of both stages is idle; `nsys --capture-range=cudaProfilerApi
    // --capture-range-end=repeat` writes one report per window.
    fn profile_open(r: &RankCtx<'_>, name: &str) -> Result<()> {
        r.dev.synchronize()?;
        r.agree_min(0, true)?;
        std::thread::sleep(PROFILE_GAP);
        r.barrier.wait();
        profiler(true)?;
        r.barrier.wait();
        r.phase(name, "start");
        Ok(())
    }

    // Stops the window only when every rank of this stage has finished its GPU work.
    fn profile_close(r: &RankCtx<'_>, name: &str) -> Result<()> {
        r.dev.synchronize()?;
        r.barrier.wait();
        r.phase(name, "end");
        profiler(false)?;
        r.barrier.wait();
        Ok(())
    }

    // Capture windows in the order of `env.profile_windows`, each prefill warmed once outside its window. Both stages run the
    // same sequence, so window k of one stage meets window k of the other.
    fn profile_phase(r: &RankCtx<'_>, texts: Option<&[Vec<u32>]>) -> Result<()> {
        for window in &r.env.profile_windows {
            let name = window.name();
            match *window {
                ProfileWindow::Decode { ctx, batch } => {
                    let prompt = bench_prompt(r, texts, batch, ctx)?;
                    let mut driver = r.driver(
                        batch,
                        ctx + PROFILE_WARM_STEPS + PROFILE_STEPS + BENCH_CACHE_ROOM,
                        r.env.kv,
                    )?;
                    let plan = GenerationPlan {
                        batch,
                        prompt_len: ctx,
                        max_new: 1,
                        stop: &[],
                        mode: PassMode::Graph,
                    };
                    let mut last = generate(&mut driver, prompt.as_ref(), &plan)?
                        .rows
                        .into_iter()
                        .map(|row| row[0])
                        .collect::<Vec<_>>();
                    for _ in 0..PROFILE_WARM_STEPS {
                        last = driver.decode_step(&last, PassMode::Graph)?;
                    }
                    profile_open(r, &name)?;
                    for _ in 0..PROFILE_STEPS {
                        last = driver.decode_step(&last, PassMode::Graph)?;
                    }
                    profile_close(r, &name)?;
                }
                ProfileWindow::Prefill {
                    tokens,
                    batch,
                    tail,
                } => {
                    let prompt = bench_prompt(r, texts, batch, tokens)?;
                    let mut driver = r.driver(batch, tokens + BENCH_CACHE_ROOM, r.env.kv)?;
                    let lead = tokens - tail;
                    let part = |start: usize, len: usize| {
                        prompt
                            .as_ref()
                            .map(|ids| ids.narrow(1, start, len))
                            .transpose()
                    };
                    // The tokens before a tail warm the kernels of its passes; a whole prompt is run once for that.
                    if lead == 0 {
                        driver.prefill(prompt.as_ref(), batch, tokens)?;
                        driver.reset();
                    } else {
                        driver.prefill(part(0, lead)?.as_ref(), batch, lead)?;
                    }
                    let rest = part(lead, tail)?;
                    r.reset_probe()?;
                    profile_open(r, &name)?;
                    driver.prefill(rest.as_ref(), batch, tail)?;
                    profile_close(r, &name)?;
                    r.report_probe(&name)?;
                }
            }
            r.dev.synchronize()?;
        }
        Ok(())
    }

    // Layer 3's routed block at TP4 rank 0 on one GPU with prefill-sized inputs, for `ncu`: the grouped NVFP4 GEMM of a
    // 4096-row pass, which no module test runs.
    #[test]
    #[ignore]
    fn glm5_next_pp_moe_prefill_probe() -> Result<()> {
        const PROBE_LAYER: usize = 3;
        const PROBE_ROWS: [usize; 2] = [1024, 4096];
        const PROBE_WARM: usize = 2;
        const PROBE_ITERS: usize = 4;
        let dir = Path::new(HF_DIR);
        ensure!(
            dir.join(HF_INDEX_FILE).exists(),
            "no checkpoint at {HF_DIR}"
        );
        mistralrs_quant::v100_set_enabled(true);
        let dev = Device::new_cuda(0)?;
        let ckpt = Glm5NextHfCheckpoint::open(dir)?;
        let hf = ckpt.config()?;
        let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{PROBE_LAYER}.mlp.")]);
        let vb = ckpt
            .var_builder_from(&files, &hf.model, DType::F16, &dev)?
            .pp(format!("model.layers.{PROBE_LAYER}.mlp"));
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let quant = hf.quantization.clone().context("ModelOpt config")?;
        let tp = Glm5NextTpRank {
            rank: 0,
            world_size: STAGE_TP_WORLD,
        };
        let moe = Glm5NextMoeNvfp4::load_rank(vb, &hf.model, &comm, &quant, tp)?;
        for rows in PROBE_ROWS {
            let x = Tensor::randn(0f32, 1.0, (rows, hf.model.hidden_size), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(&dev)?;
            for _ in 0..PROBE_WARM {
                moe.forward_routed(&x)?;
            }
            dev.synchronize()?;
            let begin = Instant::now();
            for _ in 0..PROBE_ITERS {
                moe.forward_routed(&x)?;
            }
            dev.synchronize()?;
            println!(
                "PPPROBE moe layer {PROBE_LAYER} TP{STAGE_TP_WORLD} rank 0, {rows} rows: {:.0} us per routed block",
                begin.elapsed().as_secs_f64() * 1e6 / PROBE_ITERS as f64
            );
        }
        Ok(())
    }

    // No weights: kernels of a few sizes in the same four windows, to check under nsys that every window becomes its own
    // report and that the breakdown script reads it.
    #[test]
    #[ignore]
    fn glm5_next_pp_profile_smoke() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.as_cuda_device()?
            .cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let a = Tensor::ones((2048, 2048), DType::F16, &dev)?;
        let names = ["decode-b1", "decode-b4", "prefill-8k", "prefill-32k"];
        for (k, name) in names.iter().enumerate() {
            let work = (k + 1) * 8;
            let warm = a.matmul(&a)?;
            dev.synchronize()?;
            drop(warm);
            std::thread::sleep(PROFILE_GAP);
            profiler(true)?;
            println!("PPPHASE S0 profile-{name} start unix={:.3}", unix_secs());
            for _ in 0..work {
                let _ = a.matmul(&a)?.sum_all()?;
            }
            dev.synchronize()?;
            println!("PPPHASE S0 profile-{name} end unix={:.3}", unix_secs());
            profiler(false)?;
        }
        Ok(())
    }

    // The two-process PP2xTP4 run: this process is stage $GLM5_PP_STAGE (0 or 1) of a pipeline whose other stage runs the
    // same test with the other value, each on its own four GPUs. Greedy generation is compared with the TP8 ids, then
    // prefill and decode are measured.
    #[test]
    #[ignore]
    fn glm5_next_pp2x4_run() -> Result<()> {
        let Some(env) = RunEnv::from_env()? else {
            println!("set {STAGE_ENV}=0|1 (and run the other stage in a second process)");
            return Ok(());
        };
        set_glm5_next_tuning(env.tuning)
            .map_err(|_| anyhow::anyhow!("the process already declared other GLM-5.3 switches"))?;
        println!("PPTUNING {}", env.tuning);
        let tokenizer = tokenizer()?;
        let prompts = vec![
            Prompt {
                name: "short",
                ids: encode(&tokenizer, PROMPT)?,
                stop_at_eos: true,
                exact: true,
                reference: SHORT_REFERENCE.to_vec(),
            },
            Prompt {
                name: "2k",
                ids: long_prompt_ids(&tokenizer, SWITCH_PROMPT_TOKENS)?,
                stop_at_eos: false,
                exact: false,
                reference: K2_REFERENCE.to_vec(),
            },
            Prompt {
                name: "8k",
                ids: long_prompt_ids(&tokenizer, LONG_PROMPT_TOKENS)?,
                stop_at_eos: false,
                exact: false,
                reference: K8_REFERENCE.to_vec(),
            },
        ];
        let texts = (env.stage == StageIndex::First
            && (env.phases.bench || env.phases.power || env.phases.profile))
            .then(|| bench_texts(&tokenizer))
            .transpose()?;
        run_stage(&env, |r| {
            r.agree_min(0, true)?;
            if env.phases.correct {
                correctness_phase(r, &prompts)?;
            }
            if env.phases.bench {
                bench_phase(r, texts.as_deref())?;
            }
            if env.phases.power {
                power_phase(r, texts.as_deref())?;
            }
            if env.phases.profile {
                profile_phase(r, texts.as_deref())?;
            }
            r.agree_min(0, true)?;
            Ok(())
        })
    }
}
