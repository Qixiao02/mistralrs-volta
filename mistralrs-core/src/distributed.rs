use anyhow::Context;
use candle_core::{DType, Device};
use core::ffi::c_char;
use interprocess::local_socket::traits::{Listener, Stream};
use interprocess::local_socket::{GenericNamespaced, Name, ToNsName};
use interprocess::local_socket::{ListenerOptions, SendHalf, Stream as LocalStream};
pub use mistralrs_quant::distributed::{use_nccl, use_ring};
use mistralrs_quant::{RingConfig, ShardedVarBuilder};
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;
use std::collections::VecDeque;
use std::env;
use std::future::Future;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::TcpStream;
use std::process::Command;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::mpsc::{Sender, UnboundedSender};
use tracing::info;

use crate::device_map::DeviceMapper;
use crate::paged_attention::ModelConfigLike;
use crate::pipeline::{DeviceMappedModelLoader, IsqModelLoader};
use crate::pipeline_parallel::link::with_links;
use crate::pipeline_parallel::pipeline_stage;
use crate::pipeline_parallel::step_ring::{
    StepEvent, StepMemoryOp, StepRingReader, StepRingWriter, STEP_RING_MAX_CANCELLED,
};
use crate::pipeline_parallel::StageVoteRing;
use crate::utils::varbuilder_utils::{self, DeviceForLoadTensor};
use crate::{DeviceMapSetting, IsqOrganization, ModelPaths, Request};

pub(crate) const IS_DAEMON_FLAG: &str = "__MISTRALRS_DAEMON_INTERNAL";
const MISTRALRS_MN_GLOBAL_WORLD_SIZE: &str = "MISTRALRS_MN_GLOBAL_WORLD_SIZE";
const MISTRALRS_MN_LOCAL_WORLD_SIZE: &str = "MISTRALRS_MN_LOCAL_WORLD_SIZE";
const WORKER_READY_CONNECT_ATTEMPTS: usize = 200;
const WORKER_READY_CONNECT_SLEEP_MS: u64 = 50;
const REPLICA_RECONNECT_SLEEP_MS: u64 = 50;
const TP_GRAPH_RECLAIM_ENV: &str = "MISTRALRS_V100_TP_GRAPH_RECLAIM";
const TP_GRAPH_RECLAIM_ON: &str = "1";
const MISTRALRS_TP_VOTE_SESSION: &str = "MISTRALRS_TP_VOTE_SESSION";
const MISTRALRS_TP_STEP_SESSION: &str = "MISTRALRS_TP_STEP_SESSION";
const MISTRALRS_TP_WORLD_SIZE: &str = "MISTRALRS_TP_WORLD_SIZE";
const MISTRALRS_SHM_VOTE_ENV: &str = "MISTRALRS_SHM_VOTE";
const MISTRALRS_SHM_STEP_RING_ENV: &str = "MISTRALRS_SHM_STEP_RING";
const STEP_RING_SPIN_ITERS: u32 = 512;
const STEP_RING_YIELD_ITERS: u32 = 64;
const STEP_RING_IDLE_SLEEP: Duration = Duration::from_micros(50);
const STEP_RING_LIVENESS_POLLS: u32 = 200;
/// EX_SOFTWARE: a supervisor restarts the group on it.
pub const GROUP_FAIL_STOP_EXIT_CODE: i32 = 70;
const FAIL_STOP_RESPONSE_GRACE_MS: u64 = 500;
/// A stage master relays the shutdown to its own workers through its engine before it exits.
const STAGE_SHUTDOWN_GRACE_MS: u64 = 3000;
const DEVICE_FAILURE_MARKERS: &[&str] = &[
    "cuda_error_",
    "cudaerror",
    "cublas_status_",
    "out of memory",
    "outofmemory",
    "nccl",
];

static TP_SESSION: OnceLock<Mutex<TensorParallelSession>> = OnceLock::new();
static GROUP_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static LOCAL_TP_VOTE_RING: OnceLock<Option<Arc<StageVoteRing>>> = OnceLock::new();
static LOCAL_TP_STEP_SESSION: OnceLock<Option<String>> = OnceLock::new();

fn shm_flag_enabled(env_name: &str) -> bool {
    env::var(env_name).ok().as_deref().map(str::trim) != Some("0")
}

pub(crate) fn local_tp_vote_ring() -> Option<&'static Arc<StageVoteRing>> {
    LOCAL_TP_VOTE_RING.get().and_then(Option::as_ref)
}

impl From<ClusterMemoryOp> for StepMemoryOp {
    fn from(op: ClusterMemoryOp) -> Self {
        match op {
            ClusterMemoryOp::Probe => Self::Probe,
            ClusterMemoryOp::Wash => Self::Wash,
        }
    }
}

impl From<StepMemoryOp> for ClusterMemoryOp {
    fn from(op: StepMemoryOp) -> Self {
        match op {
            StepMemoryOp::Probe => Self::Probe,
            StepMemoryOp::Wash => Self::Wash,
        }
    }
}

struct TensorParallelSession {
    ids: Vec<mistralrs_quant::Id>,
    next_model_index: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct TensorParallelism {
    world_size: Option<usize>,
}

impl TensorParallelism {
    pub(crate) fn disabled() -> Self {
        Self { world_size: None }
    }

    pub(crate) fn enabled(world_size: usize) -> Self {
        Self {
            world_size: Some(world_size),
        }
    }

    pub(crate) fn is_enabled(self) -> bool {
        self.world_size.is_some_and(|world_size| world_size > 1)
    }

    pub(crate) fn world_size(self) -> Option<usize> {
        self.world_size
    }
}

pub(crate) fn resolve_tensor_parallelism(
    model_config: &dyn ModelConfigLike,
    use_nccl: bool,
    write_uqff: bool,
) -> anyhow::Result<TensorParallelism> {
    if write_uqff {
        return Ok(TensorParallelism::disabled());
    }

    let use_ring = use_ring();
    if !use_nccl && !use_ring {
        return Ok(TensorParallelism::disabled());
    }

    let Some(requested_world_size) = requested_tensor_parallel_size(use_nccl, use_ring)? else {
        return Ok(TensorParallelism::disabled());
    };
    if requested_world_size <= 1 {
        return Ok(TensorParallelism::disabled());
    }

    if tensor_parallel_size_is_explicit(use_ring) {
        validate_model_tensor_parallelism(model_config, requested_world_size).with_context(
            || {
                format!(
                    "Explicit tensor parallel size {requested_world_size} is incompatible with this model"
                )
            },
        )?;
        return Ok(TensorParallelism::enabled(requested_world_size));
    }

    match select_compatible_tensor_parallel_size(model_config, requested_world_size)? {
        Some(world_size) if world_size == requested_world_size => {
            Ok(TensorParallelism::enabled(world_size))
        }
        Some(world_size) => {
            info!(
                "Auto tensor parallel size {requested_world_size} is incompatible with this model; using tensor parallel size {world_size}."
            );
            Ok(TensorParallelism::enabled(world_size))
        }
        None => {
            info!(
                "Auto tensor parallel size {requested_world_size} is incompatible with this model; disabling tensor parallelism."
            );
            Ok(TensorParallelism::disabled())
        }
    }
}

fn requested_tensor_parallel_size(use_nccl: bool, use_ring: bool) -> anyhow::Result<Option<usize>> {
    if use_ring {
        return Ok(Some(RingConfig::load().world_size));
    }
    if use_nccl {
        return Ok(Some(
            mistralrs_quant::distributed::get_global_tp_size_from_devices()?,
        ));
    }
    Ok(None)
}

fn tensor_parallel_size_is_explicit(use_ring: bool) -> bool {
    use_ring
        || env::var(MISTRALRS_MN_GLOBAL_WORLD_SIZE).is_ok()
        || env::var(MISTRALRS_MN_LOCAL_WORLD_SIZE).is_ok()
}

fn validate_model_tensor_parallelism(
    model_config: &dyn ModelConfigLike,
    world_size: usize,
) -> anyhow::Result<()> {
    for layer_idx in 0..model_config.num_layers() {
        let spec = model_config.attention_layer_spec(layer_idx);
        mistralrs_quant::validate_tp_head_layout(spec.q_heads, spec.kv_heads, world_size)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("Layer {layer_idx}"))?;
    }
    Ok(())
}

fn select_compatible_tensor_parallel_size(
    model_config: &dyn ModelConfigLike,
    requested_world_size: usize,
) -> anyhow::Result<Option<usize>> {
    if requested_world_size <= 1 {
        return Ok(None);
    }
    for world_size in (2..=requested_world_size).rev() {
        if validate_model_tensor_parallelism(model_config, world_size).is_ok() {
            return Ok(Some(world_size));
        }
    }
    Ok(None)
}

pub fn is_daemon() -> bool {
    if cfg!(feature = "cuda") && !cfg!(feature = "ring") {
        std::env::var(IS_DAEMON_FLAG).is_ok()
    } else if use_ring() {
        !RingConfig::load().is_master_rank()
    } else {
        false
    }
}

/// Whether this process takes its requests and step decisions from a replica stream instead of from clients: a
/// tensor-parallel worker, or the master of any pipeline stage after the first.
pub fn follows_replica_stream() -> bool {
    is_daemon() || pipeline_stage().is_some_and(|stage| !stage.is_first())
}

/// Who this process exchanges replica frames with; fixed for the process's lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplicaRole {
    /// Takes requests and step decisions from a replica stream.
    pub(crate) follows: bool,
    /// Tensor-parallel workers this process writes frames to.
    pub(crate) workers: usize,
    /// Whether the next pipeline stage's master gets the request and step frames too.
    pub(crate) downstream: bool,
}

impl ReplicaRole {
    /// Computed once: it only depends on how this process was launched.
    pub(crate) fn current() -> Self {
        static ROLE: OnceLock<ReplicaRole> = OnceLock::new();
        *ROLE.get_or_init(Self::resolve)
    }

    fn resolve() -> Self {
        let master_of_group = !is_daemon();
        Self {
            follows: follows_replica_stream(),
            workers: if master_of_group && use_nccl() {
                mistralrs_quant::distributed::get_global_tp_size_from_devices()
                    .map_or(0, |size| size.saturating_sub(1))
            } else {
                0
            },
            downstream: master_of_group && pipeline_stage().is_some_and(|stage| !stage.is_last()),
        }
    }

    /// Whether any other process follows this one.
    pub(crate) fn leads(&self) -> bool {
        self.workers > 0 || self.downstream
    }
}

/// This process's tensor-parallel rank inside its group; 0 for a group's master.
pub(crate) fn tensor_parallel_rank() -> usize {
    env::var(IS_DAEMON_FLAG)
        .ok()
        .and_then(|payload| serde_json::from_str::<WorkerTransferData>(&payload).ok())
        .map_or(0, |WorkerTransferData::Init { worker_rank, .. }| {
            worker_rank + 1
        })
}

/// How many ranks this process's tensor-parallel group has.
pub(crate) fn tensor_parallel_size() -> usize {
    if use_nccl() {
        mistralrs_quant::distributed::get_global_tp_size_from_devices().unwrap_or(1)
    } else {
        1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveRamCommand {
    pub operation: u64,
    pub seq_id: usize,
    pub generation: u64,
    pub position: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActiveRamTransition {
    Park(ActiveRamCommand),
    Resume(ActiveRamCommand),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterMemoryOp {
    Probe,
    Wash,
}

/// What the master decides for one iteration; every daemon applies it verbatim.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepFrame {
    /// Master iteration counter starting at 1; a daemon that sees any other value stops the group.
    pub seq: u64,
    /// Whether the decode continuation released by this step may run one token ahead.
    pub lookahead: bool,
    /// Sequences the master cancelled this iteration; daemons cancel exactly these ids.
    pub cancelled: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_ram: Option<ActiveRamTransition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_op: Option<ClusterMemoryOp>,
}

/// A request's prompt as its leader rendered and tokenized it; a follower takes it instead of tokenizing again.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptFrame {
    /// Id of the request the prompt belongs to.
    pub id: usize,
    pub tokens: Vec<u32>,
    pub text: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) enum ReplicaFrame {
    Request(Request),
    Prompt(PromptFrame),
    Step(StepFrame),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    PromptMemory(PromptMemoryFrame),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    GraphReclaim {
        entries: usize,
    },
}

impl ReplicaFrame {
    fn kind(&self) -> &'static str {
        match self {
            Self::Request(_) => "Request",
            Self::Prompt(_) => "Prompt",
            Self::Step(_) => "Step",
            Self::PromptMemory(_) => "PromptMemory",
            Self::GraphReclaim { .. } => "GraphReclaim",
        }
    }
}

/// A group whose ranks stop agreeing on the next iteration cannot recover; stop everything but the log.
pub(crate) fn replica_fatal(reason: &str) -> ! {
    tracing::error!("[v100] replica protocol violation: {reason}");
    let _ = std::io::stderr().flush();
    std::process::abort()
}

/// Skips atexit hooks: CUDA teardown blocks behind a collective that will never complete.
fn exit_now(code: i32) -> ! {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// One rank lost its place in the collective sequence: every rank exits so a supervisor restarts the group.
pub(crate) fn group_fail_stop(reason: &str) -> ! {
    tracing::error!("[v100] tensor parallel group stopping: {reason}");
    exit_now(GROUP_FAIL_STOP_EXIT_CODE)
}

/// Every startup capture runs an eager warmup with collectives: a rank that stops capturing early strands the others in
/// their next warmup, so under NCCL tensor parallelism the group stops instead of falling back to lazy capture.
#[cfg(feature = "cuda")]
pub(crate) fn stop_group_on_precapture_failure(what: &str, err: &dyn std::fmt::Display) {
    if use_nccl() {
        group_fail_stop(&format!("{what} precapture failed: {err}"));
    }
}

/// Device faults hit one rank at a time, so the others would wait in the next collective forever.
pub(crate) fn is_device_failure(rendered_error: &str) -> bool {
    if crate::utils::cuda_oom_ctx::is_sticky_device_rendered(rendered_error) {
        return true;
    }
    if rendered_error.contains(crate::utils::cuda_oom_ctx::LOCKSTEP_ABORTED_TAG)
        || (!use_nccl() && rendered_error.contains(crate::utils::cuda_oom_ctx::RECOVERABLE_OOM_TAG))
    {
        return false;
    }
    let rendered = rendered_error.to_ascii_lowercase();
    DEVICE_FAILURE_MARKERS
        .iter()
        .any(|marker| rendered.contains(marker))
}

pub(crate) fn is_recoverable_oom_failure(rendered_error: &str) -> bool {
    let safe_scope =
        !use_nccl() || rendered_error.contains(crate::utils::cuda_oom_ctx::LOCKSTEP_ABORTED_TAG);
    safe_scope
        && crate::utils::cuda_oom_ctx::is_recoverable_oom_rendered(rendered_error)
        && crate::utils::cuda_oom_ctx::cuda_context_is_healthy()
}

/// The rendered error when a device fault on this rank must stop the whole group; other errors stay per request.
pub(crate) fn group_stopping_device_error(err: &dyn std::fmt::Debug) -> Option<String> {
    if !use_nccl() {
        return None;
    }
    let rendered = format!("{err:?}");
    is_device_failure(&rendered).then_some(rendered)
}

/// Called once this rank's error responses are queued; never returns.
pub(crate) async fn fail_stop_after_responses(stage: &str, rendered_error: &str) {
    if !is_daemon() {
        // let the HTTP side flush the error responses
        tokio::time::sleep(Duration::from_millis(FAIL_STOP_RESPONSE_GRACE_MS)).await;
    }
    group_fail_stop(&format!(
        "{stage} hit a device error on this rank: {rendered_error}"
    ))
}

pub(crate) async fn fail_stop_on_device_error(stage: &str, err: &dyn std::fmt::Debug) {
    let rendered = format!("{err:?}");
    if is_recoverable_oom_failure(&rendered) {
        tracing::warn!(
            "[v100] {stage} hit recoverable CUDA OOM; failing request without stopping group: {rendered}"
        );
        return;
    }
    if let Some(rendered) = group_stopping_device_error(err) {
        fail_stop_after_responses(stage, &rendered).await;
    }
}

/// Held by an engine thread: a rank whose engine unwinds leaves the other ranks waiting in a collective.
pub(crate) struct EnginePanicGuard;

impl Drop for EnginePanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() && use_nccl() {
            group_fail_stop("the engine thread panicked");
        }
    }
}

/// The master is about to stop the daemons on purpose; worker exits after this are not failures.
fn mark_group_shutdown() {
    GROUP_SHUTDOWN.store(true, Ordering::Release);
}

/// A daemon runs exactly one iteration per master iteration, so step numbers must advance by one.
fn accept_step_seq(expected: u64, frame: &StepFrame) -> Result<u64, String> {
    if frame.seq != expected {
        return Err(format!(
            "step frame seq {} arrived where seq {expected} was due",
            frame.seq
        ));
    }
    Ok(expected + 1)
}

/// The memory decision a master takes at a prompt admission point; daemons apply it instead of their own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptMemoryFrame {
    pub(crate) graph_pressure: bool,
    pub(crate) transient_pressure: bool,
    pub(crate) insufficient_total_capacity: bool,
    pub(crate) maintenance_failed: bool,
}

/// What a daemon's engine receives, in master order: a step's requests and decisions, or a memory decision inside a step.
#[derive(Debug)]
pub enum ReplicaMessage {
    Step(StepMessage),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    PromptMemory(PromptMemoryFrame),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    GraphReclaim {
        entries: usize,
    },
}

/// One master iteration as its daemons must run it.
#[derive(Debug, Default)]
pub struct StepMessage {
    pub requests: Vec<Request>,
    /// Prompts the leader sent for requests of this step.
    pub prompts: Vec<PromptFrame>,
    pub seq: u64,
    pub lookahead: bool,
    pub cancelled: Vec<usize>,
    pub active_ram: Option<ActiveRamTransition>,
    pub memory_op: Option<ClusterMemoryOp>,
}

impl StepMessage {
    /// The daemon ran out of replicator; it can only follow the master into shutdown.
    pub(crate) fn terminate() -> Self {
        Self {
            requests: vec![Request::Terminate],
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphReclaimOrigin {
    LocalPressure,
    MasterFrame,
}

/// Which rank decides decode graph eviction, so every TP rank keeps the same graph cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphReclaimPolicy {
    Local,
    Disabled,
    MasterDecides,
    FollowMaster,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl GraphReclaimPolicy {
    pub(crate) fn resolve(tensor_parallel: bool, master_decides: bool, daemon: bool) -> Self {
        match (tensor_parallel, master_decides, daemon) {
            (false, _, _) => Self::Local,
            (true, false, _) => Self::Disabled,
            (true, true, false) => Self::MasterDecides,
            (true, true, true) => Self::FollowMaster,
        }
    }

    pub(crate) fn current() -> Self {
        Self::resolve(use_nccl(), tp_graph_reclaim_enabled(), is_daemon())
    }

    pub(crate) fn permits(self, origin: GraphReclaimOrigin) -> bool {
        matches!(
            (self, origin),
            (
                Self::Local | Self::MasterDecides,
                GraphReclaimOrigin::LocalPressure
            ) | (Self::FollowMaster, GraphReclaimOrigin::MasterFrame)
        )
    }

    /// Master and daemons swap exactly one `GraphReclaim` frame at every step and prompt reclaim point.
    pub(crate) fn exchanges_frames(self) -> bool {
        matches!(self, Self::MasterDecides | Self::FollowMaster)
    }
}

fn parse_tp_graph_reclaim(value: Option<&str>) -> bool {
    value == Some(TP_GRAPH_RECLAIM_ON)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn tp_graph_reclaim_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_tp_graph_reclaim(env::var(TP_GRAPH_RECLAIM_ENV).ok().as_deref()))
}

/// How a broadcast must react when it cannot reach every daemon.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameDelivery {
    /// A partial delivery leaves the ranks on different iterations: stop the group.
    Fatal,
    /// Shutdown frames race a daemon that is already exiting; losing one is not a divergence.
    BestEffort,
}

pub(crate) struct ReplicaWriters {
    writers: Vec<BufWriter<LocalStream>>,
    stage: Option<BufWriter<SendHalf>>,
    next_step_seq: u64,
    step_ring: Option<StepRingWriter>,
    pending_uds_for_next_step: bool,
    has_pp_stage: bool,
}

impl Drop for ReplicaWriters {
    fn drop(&mut self) {
        self.step_ring.take();
        #[cfg(unix)]
        if !self.writers.is_empty() && !is_daemon() {
            if let Some(ring) = local_tp_vote_ring() {
                if let Some(path) = ring.shm_path() {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
    }
}

fn deliver<W: Write>(
    writer: &mut W,
    line: &[u8],
    kind: &str,
    reached: usize,
    total: usize,
    delivery: FrameDelivery,
) -> anyhow::Result<()> {
    if let Err(err) = writer.write_all(line).and_then(|()| writer.flush()) {
        let reason =
            format!("replica frame {kind} reached {reached}/{total} daemons before failing: {err}");
        match delivery {
            FrameDelivery::Fatal => replica_fatal(&reason),
            FrameDelivery::BestEffort => return Err(anyhow::anyhow!(reason)),
        }
    }
    Ok(())
}

impl ReplicaWriters {
    /// Accepts `num_workers` tensor-parallel workers, and takes over the link to the next stage if there is one.
    pub(crate) fn connect(num_workers: usize, downstream: bool) -> anyhow::Result<Self> {
        let has_pp_stage = pipeline_stage().is_some();
        let step_ring = if !has_pp_stage
            && !downstream
            && num_workers > 0
            && shm_flag_enabled(MISTRALRS_SHM_STEP_RING_ENV)
        {
            LOCAL_TP_STEP_SESSION
                .get()
                .and_then(Option::as_deref)
                .and_then(
                    |session| match StepRingWriter::create(session, num_workers) {
                        Ok(ring) => Some(ring),
                        Err(err) => {
                            tracing::warn!(
                                "Failed to create local TP step ring '{session}': {err}"
                            );
                            None
                        }
                    },
                )
        } else {
            None
        };
        let mut writers = Vec::with_capacity(num_workers);
        if num_workers > 0 {
            let listener = ListenerOptions::new().name(ipc_name()?).create_sync()?;
            for _ in 0..num_workers {
                writers.push(BufWriter::new(listener.accept()?));
            }
        }
        let stage = if downstream {
            let (writer, watch) = with_links(|links| {
                links
                    .take_downstream()
                    .context("the link to the next stage was already taken")
            })?;
            watch_downstream(watch);
            Some(writer)
        } else {
            None
        };
        Ok(Self {
            writers,
            stage,
            next_step_seq: 1,
            step_ring,
            pending_uds_for_next_step: false,
            has_pp_stage,
        })
    }

    fn broadcast(&mut self, frame: &ReplicaFrame, delivery: FrameDelivery) -> anyhow::Result<()> {
        let kind = frame.kind();
        let mut line = serde_json::to_string(frame)?;
        line.push('\n');
        let total = self.writers.len() + usize::from(self.stage.is_some());
        for (index, writer) in self.writers.iter_mut().enumerate() {
            deliver(writer, line.as_bytes(), kind, index, total, delivery)?;
        }
        // Graph caches are a group's own business; the next stage keeps its own.
        if !matches!(frame, ReplicaFrame::GraphReclaim { .. }) {
            if let Some(stage) = self.stage.as_mut() {
                deliver(
                    stage,
                    line.as_bytes(),
                    kind,
                    self.writers.len(),
                    total,
                    delivery,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn replicate_request(&mut self, request: &Request) -> anyhow::Result<()> {
        self.pending_uds_for_next_step = true;
        self.broadcast(
            &ReplicaFrame::Request(request.clone()),
            FrameDelivery::Fatal,
        )
    }

    pub(crate) fn replicate_prompt(&mut self, prompt: PromptFrame) -> anyhow::Result<()> {
        self.pending_uds_for_next_step = true;
        self.broadcast(&ReplicaFrame::Prompt(prompt), FrameDelivery::Fatal)
    }

    pub(crate) fn replicate_step(
        &mut self,
        cancelled: &[usize],
        lookahead: bool,
    ) -> anyhow::Result<()> {
        self.replicate_step_full(cancelled, lookahead, None, None)
    }

    pub(crate) fn replicate_step_full(
        &mut self,
        cancelled: &[usize],
        lookahead: bool,
        active_ram: Option<ActiveRamTransition>,
        memory_op: Option<ClusterMemoryOp>,
    ) -> anyhow::Result<()> {
        self.replicate_step_with(
            cancelled,
            lookahead,
            active_ram,
            memory_op,
            FrameDelivery::Fatal,
        )
    }

    /// The master stops without finishing the iteration, so the shutdown carries its own step.
    pub(crate) fn replicate_shutdown_step(&mut self) -> anyhow::Result<()> {
        mark_group_shutdown();
        self.replicate_step_with(&[], false, None, None, FrameDelivery::BestEffort)
    }

    fn replicate_step_with(
        &mut self,
        cancelled: &[usize],
        lookahead: bool,
        active_ram: Option<ActiveRamTransition>,
        memory_op: Option<ClusterMemoryOp>,
        delivery: FrameDelivery,
    ) -> anyhow::Result<()> {
        let seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.saturating_add(1);
        let can_fast = self.step_ring.as_ref().is_some_and(|ring| {
            !self.pending_uds_for_next_step
                && cancelled.len() <= STEP_RING_MAX_CANCELLED
                && active_ram.is_none()
                && !self.has_pp_stage
                && self.stage.is_none()
                && delivery == FrameDelivery::Fatal
                && ring.all_readers_attached()
        });
        if can_fast {
            let mem_op = memory_op.map(StepMemoryOp::from);
            if let Some(ring) = self.step_ring.as_mut() {
                if let Err(err) = ring.publish_fast_step(seq, lookahead, cancelled, mem_op) {
                    replica_fatal(&format!("failed to publish fast step {seq}: {err}"));
                }
                return Ok(());
            }
        }
        let frame = ReplicaFrame::Step(StepFrame {
            seq,
            lookahead,
            cancelled: cancelled.to_vec(),
            active_ram,
            memory_op,
        });
        self.broadcast(&frame, delivery)?;
        self.pending_uds_for_next_step = false;
        if let Some(ring) = self.step_ring.as_mut() {
            if let Err(err) = ring.publish_uds_fence(seq) {
                if delivery == FrameDelivery::Fatal {
                    replica_fatal(&format!("failed to publish step fence {seq}: {err}"));
                }
            }
        }
        Ok(())
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn replicate_prompt_memory(
        &mut self,
        frame: PromptMemoryFrame,
    ) -> anyhow::Result<()> {
        self.pending_uds_for_next_step = true;
        self.broadcast(&ReplicaFrame::PromptMemory(frame), FrameDelivery::Fatal)
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn replicate_graph_reclaim(&mut self, entries: usize) -> anyhow::Result<()> {
        self.pending_uds_for_next_step = true;
        self.broadcast(
            &ReplicaFrame::GraphReclaim { entries },
            FrameDelivery::Fatal,
        )
    }
}

/// A killed stage cannot say so; its link closes, and a stage whose neighbour is gone can only wait forever for tokens.
fn watch_downstream(mut link: impl std::io::Read + Send + 'static) {
    std::thread::spawn(move || {
        let mut byte = [0u8; 1];
        while matches!(link.read(&mut byte), Ok(n) if n > 0) {}
        if !GROUP_SHUTDOWN.load(Ordering::Acquire) {
            group_fail_stop("the next pipeline stage closed its link");
        }
    });
}

/// A replicated request with its response channel swapped for one this daemon drains.
fn daemon_request(req: Request) -> Request {
    match req {
        Request::Detokenize(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.response = sender;
            tokio::spawn(async move {
                match receiver.recv().await {
                    Some(Err(e)) => tracing::error!("Detokenize response error: {e}"),
                    Some(Ok(_)) => {}
                    None => tracing::error!("Detokenize response channel closed"),
                }
            });
            Request::Detokenize(x)
        }
        Request::Tokenize(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.response = sender;
            tokio::spawn(async move {
                match receiver.recv().await {
                    Some(Err(e)) => tracing::error!("Tokenize response error: {e}"),
                    Some(Ok(_)) => {}
                    None => tracing::error!("Tokenize response channel closed"),
                }
            });
            Request::Tokenize(x)
        }
        Request::Normal(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.is_streaming = false;
            x.response = sender;
            tokio::spawn(async move {
                loop {
                    match receiver.recv().await {
                        Some(crate::Response::AgenticToolCallProgress { .. })
                        | Some(crate::Response::BlockDenoisingProgress(_))
                        | Some(crate::Response::File(_)) => continue,
                        Some(resp) => {
                            if let Err(e) = resp.as_result() {
                                tracing::error!("Normal response error: {e}");
                            }
                            break;
                        }
                        None => {
                            tracing::warn!(
                                "replica sequence ended without a final response (normally a master-side cancel)"
                            );
                            break;
                        }
                    }
                }
            });
            Request::Normal(x)
        }
        req => req,
    }
}

fn open_daemon_step_ring() -> Option<StepRingReader> {
    if pipeline_stage().is_some() || !shm_flag_enabled(MISTRALRS_SHM_STEP_RING_ENV) {
        return None;
    }
    let session = env::var(MISTRALRS_TP_STEP_SESSION).ok()?;
    let session = session.trim();
    if session.is_empty() {
        return None;
    }
    match StepRingReader::try_open(session) {
        Ok(Some(reader)) => Some(reader),
        Ok(None) => None,
        Err(err) => {
            tracing::warn!("Failed to open local TP step ring '{session}': {err}");
            None
        }
    }
}

enum UdsStreamError {
    Io(String),
    Decode(String),
}

enum UdsEvent {
    Frame(ReplicaFrame),
    Eof,
    Error(UdsStreamError),
}

struct UdsInbox {
    queue: Mutex<VecDeque<UdsEvent>>,
    cv: Condvar,
    has_non_step: AtomicBool,
    closed: AtomicBool,
}

impl UdsInbox {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            has_non_step: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        }
    }

    fn refresh_has_non_step_locked(&self, q: &VecDeque<UdsEvent>) {
        let ready =
            !q.is_empty() && !matches!(q.front(), Some(UdsEvent::Frame(ReplicaFrame::Step(_))));
        self.has_non_step.store(ready, Ordering::Release);
    }

    fn push_event(&self, ev: UdsEvent) {
        let is_closed = matches!(ev, UdsEvent::Eof | UdsEvent::Error(_));
        let mut q = self.queue.lock().unwrap();
        q.push_back(ev);
        self.refresh_has_non_step_locked(&q);
        if is_closed {
            self.closed.store(true, Ordering::Release);
        }
        self.cv.notify_all();
    }
}

fn spawn_uds_reader(mut reader: impl BufRead + Send + 'static) -> Arc<UdsInbox> {
    let inbox = Arc::new(UdsInbox::new());
    let tx = Arc::clone(&inbox);
    std::thread::Builder::new()
        .name("replica-uds-reader".to_string())
        .spawn(move || loop {
            let mut buf = String::new();
            match reader.read_line(&mut buf) {
                Ok(0) => {
                    tx.push_event(UdsEvent::Eof);
                    break;
                }
                Ok(_) => match serde_json::from_str::<ReplicaFrame>(&buf) {
                    Ok(frame) => tx.push_event(UdsEvent::Frame(frame)),
                    Err(e) => {
                        tx.push_event(UdsEvent::Error(UdsStreamError::Decode(format!(
                            "unreadable replica frame {:?}: {e}",
                            buf.trim_end()
                        ))));
                        break;
                    }
                },
                Err(e) => {
                    tx.push_event(UdsEvent::Error(UdsStreamError::Io(e.to_string())));
                    break;
                }
            }
        })
        .expect("spawn replica-uds-reader");
    inbox
}

#[derive(Debug, PartialEq, Eq)]
enum RingPumpExit {
    Shutdown,
    FailStop(String),
    Fatal(String),
}

fn error_to_pump_exit(err: UdsStreamError, shutdown_seen: bool) -> RingPumpExit {
    match err {
        UdsStreamError::Io(msg) if shutdown_seen => {
            tracing::info!("replica stream closed during shutdown: {msg}");
            RingPumpExit::Shutdown
        }
        UdsStreamError::Io(msg) => {
            RingPumpExit::FailStop(format!("lost the master's replica stream: {msg}"))
        }
        UdsStreamError::Decode(msg) => RingPumpExit::Fatal(msg),
    }
}

fn drain_uds_through_fence(
    fence_seq: u64,
    inbox: &UdsInbox,
    step: &mut OpenStep,
    prepare: &mut impl FnMut(Request) -> Request,
    expected_step_seq: &mut u64,
    shutdown_seen: &mut bool,
    steps: &UnboundedSender<ReplicaMessage>,
) -> Option<RingPumpExit> {
    let mut q = inbox.queue.lock().unwrap();
    loop {
        while q.is_empty() {
            q = inbox.cv.wait(q).unwrap();
        }
        let ev = q.pop_front().unwrap();
        match ev {
            UdsEvent::Frame(frame) => {
                let step_seq = match &frame {
                    ReplicaFrame::Step(s) => Some(s.seq),
                    _ => None,
                };
                *shutdown_seen |= matches!(frame, ReplicaFrame::Request(Request::Terminate));
                match route_replica_frame(frame, step, |r| prepare(r), expected_step_seq) {
                    Ok(Some(msg)) => {
                        if steps.send(msg).is_err() {
                            tracing::error!("Replica step channel closed");
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        inbox.refresh_has_non_step_locked(&q);
                        return Some(RingPumpExit::Fatal(err));
                    }
                }
                if let Some(s_seq) = step_seq {
                    inbox.refresh_has_non_step_locked(&q);
                    if s_seq != fence_seq {
                        return Some(RingPumpExit::Fatal(format!(
                            "step fence mismatch: UDS step {s_seq} vs ring fence {fence_seq}"
                        )));
                    }
                    return None;
                }
            }
            UdsEvent::Eof => {
                inbox.refresh_has_non_step_locked(&q);
                return Some(if *shutdown_seen {
                    RingPumpExit::Shutdown
                } else {
                    RingPumpExit::FailStop(
                        "the master closed the replica stream without a shutdown".to_string(),
                    )
                });
            }
            UdsEvent::Error(err) => {
                inbox.refresh_has_non_step_locked(&q);
                return Some(error_to_pump_exit(err, *shutdown_seen));
            }
        }
    }
}

fn drain_stranded_uds_on_close(
    q: &mut VecDeque<UdsEvent>,
    inbox: &UdsInbox,
    step: &mut OpenStep,
    prepare: &mut impl FnMut(Request) -> Request,
    expected_step_seq: &mut u64,
    shutdown_seen: &mut bool,
    steps: &UnboundedSender<ReplicaMessage>,
) -> Option<RingPumpExit> {
    while let Some(ev) = q.pop_front() {
        match ev {
            UdsEvent::Frame(frame) => {
                *shutdown_seen |= matches!(frame, ReplicaFrame::Request(Request::Terminate));
                match route_replica_frame(frame, step, |r| prepare(r), expected_step_seq) {
                    Ok(Some(msg)) => {
                        if steps.send(msg).is_err() {
                            tracing::error!("Replica step channel closed");
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        inbox.refresh_has_non_step_locked(q);
                        return Some(RingPumpExit::Fatal(err));
                    }
                }
            }
            UdsEvent::Eof => {
                inbox.refresh_has_non_step_locked(q);
                return Some(if *shutdown_seen {
                    RingPumpExit::Shutdown
                } else {
                    RingPumpExit::FailStop(
                        "the master closed the replica stream without a shutdown".to_string(),
                    )
                });
            }
            UdsEvent::Error(err) => {
                inbox.refresh_has_non_step_locked(q);
                return Some(error_to_pump_exit(err, *shutdown_seen));
            }
        }
    }
    inbox.refresh_has_non_step_locked(q);
    None
}

fn run_ring_pump(
    inbox: &UdsInbox,
    mut ring: StepRingReader,
    steps: &UnboundedSender<ReplicaMessage>,
    mut prepare: impl FnMut(Request) -> Request,
) -> RingPumpExit {
    let mut step = OpenStep::default();
    let mut expected_step_seq = 1u64;
    let mut shutdown_seen = false;
    let mut spins: u32 = 0;
    let mut sleep_polls: u32 = 0;

    loop {
        let mut progressed = false;

        loop {
            match ring.try_recv() {
                Ok(Some(StepEvent::FastStep {
                    seq,
                    lookahead,
                    cancelled,
                    memory_op,
                })) => {
                    progressed = true;
                    let frame = ReplicaFrame::Step(StepFrame {
                        seq,
                        lookahead,
                        cancelled,
                        active_ram: None,
                        memory_op: memory_op.map(Into::into),
                    });
                    match route_replica_frame(
                        frame,
                        &mut step,
                        &mut prepare,
                        &mut expected_step_seq,
                    ) {
                        Ok(Some(msg)) => {
                            if steps.send(msg).is_err() {
                                tracing::error!("Replica step channel closed");
                            }
                        }
                        Ok(None) => {}
                        Err(err) => return RingPumpExit::Fatal(err),
                    }
                }
                Ok(Some(StepEvent::UdsFence { seq })) => {
                    progressed = true;
                    if let Some(exit) = drain_uds_through_fence(
                        seq,
                        inbox,
                        &mut step,
                        &mut prepare,
                        &mut expected_step_seq,
                        &mut shutdown_seen,
                        steps,
                    ) {
                        return exit;
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    return RingPumpExit::FailStop(format!("step ring failed: {err}"));
                }
            }
        }

        if inbox.has_non_step.load(Ordering::Acquire) {
            let mut q = inbox.queue.lock().unwrap();
            while let Some(front) = q.front() {
                if ring.has_ready() || matches!(front, UdsEvent::Frame(ReplicaFrame::Step(_))) {
                    break;
                }
                let ev = q.pop_front().unwrap();
                progressed = true;
                match ev {
                    UdsEvent::Frame(frame) => {
                        shutdown_seen |= matches!(frame, ReplicaFrame::Request(Request::Terminate));
                        match route_replica_frame(
                            frame,
                            &mut step,
                            &mut prepare,
                            &mut expected_step_seq,
                        ) {
                            Ok(Some(msg)) => {
                                if steps.send(msg).is_err() {
                                    tracing::error!("Replica step channel closed");
                                }
                            }
                            Ok(None) => {}
                            Err(err) => {
                                inbox.refresh_has_non_step_locked(&q);
                                return RingPumpExit::Fatal(err);
                            }
                        }
                    }
                    UdsEvent::Eof => {
                        inbox.refresh_has_non_step_locked(&q);
                        return if shutdown_seen {
                            RingPumpExit::Shutdown
                        } else {
                            RingPumpExit::FailStop(
                                "the master closed the replica stream without a shutdown"
                                    .to_string(),
                            )
                        };
                    }
                    UdsEvent::Error(err) => {
                        inbox.refresh_has_non_step_locked(&q);
                        return error_to_pump_exit(err, shutdown_seen);
                    }
                }
            }
            inbox.refresh_has_non_step_locked(&q);
        }

        if inbox.closed.load(Ordering::Acquire) && !ring.has_ready() {
            let mut q = inbox.queue.lock().unwrap();
            if matches!(q.back(), Some(UdsEvent::Eof | UdsEvent::Error(_))) && !ring.has_ready() {
                if let Some(exit) = drain_stranded_uds_on_close(
                    &mut q,
                    inbox,
                    &mut step,
                    &mut prepare,
                    &mut expected_step_seq,
                    &mut shutdown_seen,
                    steps,
                ) {
                    return exit;
                }
            }
        }

        if progressed {
            spins = 0;
            sleep_polls = 0;
            continue;
        }

        if spins < STEP_RING_SPIN_ITERS {
            std::hint::spin_loop();
            spins += 1;
        } else if spins < STEP_RING_SPIN_ITERS + STEP_RING_YIELD_ITERS {
            std::thread::yield_now();
            spins += 1;
        } else {
            std::thread::sleep(STEP_RING_IDLE_SLEEP);
            sleep_polls = sleep_polls.wrapping_add(1);
            if sleep_polls % STEP_RING_LIVENESS_POLLS == 0
                && !ring.creator_alive()
                && !ring.has_ready()
                && !inbox.closed.load(Ordering::Acquire)
            {
                return RingPumpExit::FailStop(
                    "the master exited without closing the replica stream cleanly".to_string(),
                );
            }
        }
    }
}

fn pump_replica_frames_with_ring(
    reader: impl BufRead + Send + 'static,
    ring: StepRingReader,
    steps: UnboundedSender<ReplicaMessage>,
) {
    let inbox = spawn_uds_reader(reader);
    match run_ring_pump(&inbox, ring, &steps, daemon_request) {
        RingPumpExit::Shutdown => {
            tracing::info!("master shut the group down; daemon exiting");
            exit_now(0)
        }
        RingPumpExit::FailStop(reason) => group_fail_stop(&reason),
        RingPumpExit::Fatal(reason) => replica_fatal(&reason),
    }
}

/// Hands the daemon's engine, per `Step` frame, exactly the requests the master dispatched in that iteration, so both
/// admit the same requests no matter how their loops are timed.
fn read_replica_frames(steps: UnboundedSender<ReplicaMessage>) {
    // The master opens the replica listener on its first request, so wait for it; there is only ever one connection.
    let stream = loop {
        let name = match ipc_name() {
            Ok(name) => name,
            Err(e) => {
                tracing::error!("Failed to get IPC name in daemon: {e}");
                continue;
            }
        };
        match LocalStream::connect(name) {
            Ok(stream) => break stream,
            Err(_) => std::thread::sleep(Duration::from_millis(REPLICA_RECONNECT_SLEEP_MS)),
        }
    };
    let reader = BufReader::new(stream);
    if let Some(ring) = open_daemon_step_ring() {
        pump_replica_frames_with_ring(reader, ring, steps);
    } else {
        pump_replica_frames(reader, steps, false);
    }
}

/// A stage master reads the same frames from the previous stage's master over the established link.
fn read_stage_frames(steps: UnboundedSender<ReplicaMessage>) {
    let reader = with_links(|links| {
        links
            .take_frame_reader()
            .context("the link to the previous stage was already taken")
    });
    match reader {
        Ok(reader) => pump_replica_frames(reader, steps, true),
        Err(err) => group_fail_stop(&format!("no link to the previous pipeline stage: {err:#}")),
    }
}

fn pump_replica_frames(
    mut reader: impl BufRead,
    steps: UnboundedSender<ReplicaMessage>,
    stage_master: bool,
) {
    let mut step = OpenStep::default();
    let mut expected_step_seq = 1;
    let mut shutdown_seen = false;
    loop {
        let mut buf = String::new();
        match reader.read_line(&mut buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) if shutdown_seen => {
                tracing::info!("replica stream closed during shutdown: {e}");
                break;
            }
            Err(e) => group_fail_stop(&format!("lost the master's replica stream: {e}")),
        }
        match serde_json::from_str::<ReplicaFrame>(&buf) {
            Ok(frame) => {
                shutdown_seen |= matches!(frame, ReplicaFrame::Request(Request::Terminate));
                match route_replica_frame(frame, &mut step, daemon_request, &mut expected_step_seq)
                {
                    Ok(Some(message)) => {
                        if steps.send(message).is_err() {
                            tracing::error!("Replica step channel closed");
                        }
                    }
                    Ok(None) => {}
                    Err(err) => replica_fatal(&err),
                }
            }
            // Skipping a frame would run this rank on a different iteration than the master.
            Err(e) => replica_fatal(&format!(
                "unreadable replica frame {:?}: {e}",
                buf.trim_end()
            )),
        }
    }
    if !shutdown_seen {
        group_fail_stop("the master closed the replica stream without a shutdown");
    }
    tracing::info!("master shut the group down; daemon exiting");
    if stage_master {
        // the engine still has to relay the shutdown to this stage's own workers
        std::thread::sleep(Duration::from_millis(STAGE_SHUTDOWN_GRACE_MS));
    }
    exit_now(0)
}

/// What a daemon holds of the master's iteration until its step frame arrives.
#[derive(Default)]
struct OpenStep {
    requests: Vec<Request>,
    prompts: Vec<PromptFrame>,
}

/// Buffers a request or a prompt into the open step, or turns any other frame into the message the engine consumes next.
fn route_replica_frame(
    frame: ReplicaFrame,
    step: &mut OpenStep,
    prepare: impl FnOnce(Request) -> Request,
    expected_step_seq: &mut u64,
) -> Result<Option<ReplicaMessage>, String> {
    match frame {
        ReplicaFrame::Request(req) => {
            step.requests.push(prepare(req));
            Ok(None)
        }
        ReplicaFrame::Prompt(prompt) => {
            step.prompts.push(prompt);
            Ok(None)
        }
        ReplicaFrame::Step(frame) => {
            *expected_step_seq = accept_step_seq(*expected_step_seq, &frame)?;
            let open = std::mem::take(step);
            Ok(Some(ReplicaMessage::Step(StepMessage {
                requests: open.requests,
                prompts: open.prompts,
                seq: frame.seq,
                lookahead: frame.lookahead,
                cancelled: frame.cancelled,
                active_ram: frame.active_ram,
                memory_op: frame.memory_op,
            })))
        }
        ReplicaFrame::PromptMemory(frame) => Ok(Some(ReplicaMessage::PromptMemory(frame))),
        ReplicaFrame::GraphReclaim { entries } => {
            Ok(Some(ReplicaMessage::GraphReclaim { entries }))
        }
    }
}

pub fn nccl_daemon_replicator(steps: UnboundedSender<ReplicaMessage>) {
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let _ = tokio::task::spawn_blocking(move || read_replica_frames(steps)).await;
            });
    });
}

pub fn stage_daemon_replicator(steps: UnboundedSender<ReplicaMessage>) {
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let _ = tokio::task::spawn_blocking(move || read_stage_frames(steps)).await;
            });
    });
}

/// Starts the thread that feeds this process's engine from its replica stream.
pub fn spawn_replicator(steps: UnboundedSender<ReplicaMessage>) {
    if is_daemon() {
        nccl_daemon_replicator(steps);
    } else {
        stage_daemon_replicator(steps);
    }
}

pub fn ring_daemon_replicator(request_sender: Sender<Request>) {
    let ring_config = RingConfig::load();

    let master_ip = ring_config.master_ip();
    let master_port = ring_config.master_port;
    std::thread::spawn(move || {
        let rt = Runtime::new().unwrap();
        rt.block_on(async move {
            let dispatch = move |req| {
                let request_sender = request_sender.clone();
                async move {
                    request_sender
                        .send(req)
                        .await
                        .map_err(|_| "daemon channel closed".to_string())
                }
            };

            loop {
                if let Ok(stream) = TcpStream::connect(format!("{master_ip}:{master_port}")) {
                    let mut reader = BufReader::new(stream);
                    let mut buf = String::new();
                    if let Err(e) = reader.read_line(&mut buf) {
                        tracing::error!("Failed to read line from ring stream: {e}");
                        continue;
                    }
                    let req: Request = match serde_json::from_str(&buf) {
                        Ok(req) => req,
                        Err(e) => {
                            tracing::error!("Failed to parse request JSON: {e}");
                            continue;
                        }
                    };
                    handle_daemon_request(req, &dispatch).await;
                }
            }
        });
    });
}

pub fn ring_daemon_replicator_mistralrs(mistralrs: Arc<crate::MistralRs>) {
    let ring_config = RingConfig::load();

    let master_ip = ring_config.master_ip();
    let master_port = ring_config.master_port;
    std::thread::spawn(move || {
        let rt = Runtime::new().unwrap();
        rt.block_on(async move {
            let dispatch = move |req| {
                let mistralrs = mistralrs.clone();
                async move {
                    mistralrs
                        .send_request_async(req)
                        .await
                        .map_err(|err| format!("{err:?}"))
                }
            };

            loop {
                if let Ok(stream) = TcpStream::connect(format!("{master_ip}:{master_port}")) {
                    let mut reader = BufReader::new(stream);
                    let mut buf = String::new();
                    if let Err(e) = reader.read_line(&mut buf) {
                        tracing::error!("Failed to read line from ring stream: {e}");
                        continue;
                    }
                    let req: Request = match serde_json::from_str(&buf) {
                        Ok(req) => req,
                        Err(e) => {
                            tracing::error!("Failed to parse request JSON: {e}");
                            continue;
                        }
                    };
                    handle_daemon_request(req, &dispatch).await;
                }
            }
        });
    });
}

async fn handle_daemon_request<F, Fut>(req: Request, dispatch: &F)
where
    F: Fn(Request) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    match req {
        Request::Detokenize(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.response = sender;
            if let Err(e) = dispatch(Request::Detokenize(x)).await {
                tracing::error!("Daemon dispatch failed for Detokenize request: {e}");
                return;
            }
            match receiver.recv().await {
                Some(resp) => {
                    if let Err(e) = resp {
                        tracing::error!("Detokenize response error: {e}");
                    }
                }
                None => tracing::error!("Detokenize response channel closed"),
            }
        }
        Request::Tokenize(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.response = sender;
            if let Err(e) = dispatch(Request::Tokenize(x)).await {
                tracing::error!("Daemon dispatch failed for Tokenize request: {e}");
                return;
            }
            match receiver.recv().await {
                Some(resp) => {
                    if let Err(e) = resp {
                        tracing::error!("Tokenize response error: {e}");
                    }
                }
                None => tracing::error!("Tokenize response channel closed"),
            }
        }
        Request::Normal(mut x) => {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            x.is_streaming = false;
            x.response = sender;
            if let Err(e) = dispatch(Request::Normal(x)).await {
                tracing::error!("Daemon dispatch failed for Normal request: {e}");
                return;
            }
            loop {
                match receiver.recv().await {
                    Some(crate::Response::AgenticToolCallProgress { .. })
                    | Some(crate::Response::BlockDenoisingProgress(_))
                    | Some(crate::Response::File(_)) => continue,
                    Some(resp) => {
                        if let Err(e) = resp.as_result() {
                            tracing::error!("Normal response error: {e}");
                        }
                        break;
                    }
                    None => {
                        tracing::warn!(
                            "replica sequence ended without a final response (normally a master-side cancel)"
                        );
                        break;
                    }
                }
            }
        }
        req => {
            if let Err(e) = dispatch(req).await {
                tracing::error!("Daemon dispatch failed for request: {e}");
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(transparent)]
pub(crate) struct BigCCharArray(#[serde(with = "BigArray")] pub(crate) [c_char; 128]);

#[derive(Serialize, Deserialize, Debug)]
pub(crate) enum WorkerTransferData {
    Init {
        id: BigCCharArray,
        ids: Option<Vec<BigCCharArray>>,
        worker_rank: usize,
    },
}

pub fn begin_tensor_parallel_session(model_slots: usize) -> anyhow::Result<()> {
    if model_slots == 0 || is_daemon() || !mistralrs_quant::distributed::use_nccl() {
        return Ok(());
    }
    if TP_SESSION.get().is_some() {
        return Ok(());
    }

    let ids = (0..model_slots)
        .map(|_| mistralrs_quant::Id::new())
        .collect::<Vec<_>>();
    spawn_tensor_parallel_workers(&ids)?;
    let _ = TP_SESSION.set(Mutex::new(TensorParallelSession {
        ids,
        next_model_index: 0,
    }));
    Ok(())
}

struct LocalTpSessions {
    vote_session: Option<String>,
    step_session: Option<String>,
    world_size: usize,
}

fn init_local_tp_master_sessions(global_world_size: usize) -> LocalTpSessions {
    let vote_session = if shm_flag_enabled(MISTRALRS_SHM_VOTE_ENV) && global_world_size > 1 {
        let candidate = format!("tp_vote_{}", std::process::id());
        let mut opened_ok = false;
        let ring = LOCAL_TP_VOTE_RING.get_or_init(|| {
            match StageVoteRing::open(&candidate, global_world_size, 0) {
                Ok(ring) => {
                    opened_ok = true;
                    Some(Arc::new(ring))
                }
                Err(err) => {
                    tracing::warn!("Failed to create local TP vote ring '{candidate}': {err}");
                    None
                }
            }
        });
        (opened_ok || ring.is_some()).then_some(candidate)
    } else {
        None
    };
    let step_session = if shm_flag_enabled(MISTRALRS_SHM_STEP_RING_ENV)
        && global_world_size > 1
        && pipeline_stage().is_none()
    {
        let candidate = format!("tp_step_{}", std::process::id());
        LOCAL_TP_STEP_SESSION
            .get_or_init(|| Some(candidate.clone()))
            .clone()
    } else {
        None
    };
    LocalTpSessions {
        vote_session,
        step_session,
        world_size: global_world_size,
    }
}

fn init_local_tp_worker_vote_ring(global_world_size: usize, local_rank: usize) {
    LOCAL_TP_VOTE_RING.get_or_init(|| {
        if !shm_flag_enabled(MISTRALRS_SHM_VOTE_ENV) {
            return None;
        }
        let session = env::var(MISTRALRS_TP_VOTE_SESSION).ok()?;
        let session = session.trim();
        if session.is_empty() {
            return None;
        }
        let world_size = env::var(MISTRALRS_TP_WORLD_SIZE)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&w| w > 1)
            .unwrap_or(global_world_size);
        match StageVoteRing::open(session, world_size, local_rank) {
            Ok(ring) => Some(Arc::new(ring)),
            Err(err) => {
                tracing::warn!("Failed to open local TP vote ring '{session}': {err}");
                None
            }
        }
    });
}

fn apply_local_tp_worker_env(cmd: &mut Command, sessions: &LocalTpSessions) {
    cmd.env(MISTRALRS_TP_WORLD_SIZE, sessions.world_size.to_string());
    if let Some(ref vote_session) = sessions.vote_session {
        cmd.env(MISTRALRS_TP_VOTE_SESSION, vote_session);
    }
    if let Some(ref step_session) = sessions.step_session {
        cmd.env(MISTRALRS_TP_STEP_SESSION, step_session);
    }
}

fn spawn_tensor_parallel_workers(ids: &[mistralrs_quant::Id]) -> anyhow::Result<()> {
    let global_world_size = mistralrs_quant::distributed::get_global_tp_size_from_devices()?;
    let num_workers = global_world_size - 1;
    if num_workers == 0 {
        return Ok(());
    }
    let use_multi_node = env::var(MISTRALRS_MN_GLOBAL_WORLD_SIZE).is_ok();
    let local_sessions = (!use_multi_node && !cfg!(feature = "ring"))
        .then(|| init_local_tp_master_sessions(global_world_size));

    let payload_ids = ids.iter().map(id_to_payload).collect::<Vec<_>>();
    for worker_rank in 0..num_workers {
        let exe_path = env::current_exe().expect("Failed to get current exe");
        let args = env::args().collect::<Vec<_>>();
        let mut cmd = Command::new(exe_path);
        cmd.args(&args[1..]);
        let data = WorkerTransferData::Init {
            id: payload_ids[0].clone(),
            ids: Some(payload_ids.clone()),
            worker_rank,
        };

        cmd.env(IS_DAEMON_FLAG, serde_json::to_string(&data)?);
        if let Some(ref sessions) = local_sessions {
            apply_local_tp_worker_env(&mut cmd, sessions);
        }
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::null());
        cmd.stdin(std::process::Stdio::null());
        #[cfg(feature = "v100")]
        crate::v100::redirect_worker_logs(&mut cmd, worker_rank);
        spawn_worker_and_reap(&mut cmd, worker_rank)?;
    }

    Ok(())
}

/// A worker that exits before the master shuts the group down leaves the master waiting in a collective.
fn spawn_worker_and_reap(cmd: &mut Command, worker_rank: usize) -> anyhow::Result<()> {
    let mut child = cmd.spawn().context("Failed to spawn process")?;
    std::thread::spawn(move || {
        let status = child.wait();
        if GROUP_SHUTDOWN.load(Ordering::Acquire) {
            return;
        }
        group_fail_stop(&match status {
            Ok(status) => format!("worker rank {} exited ({status})", worker_rank + 1),
            Err(e) => format!("lost worker rank {}: {e}", worker_rank + 1),
        })
    });
    Ok(())
}

fn id_to_payload(id: &mistralrs_quant::Id) -> BigCCharArray {
    BigCCharArray(*id.internal())
}

fn ensure_worker_session(ids: Option<&[BigCCharArray]>) {
    let Some(ids) = ids else {
        return;
    };
    if TP_SESSION.get().is_some() {
        return;
    }
    let ids = ids
        .iter()
        .map(|id| mistralrs_quant::Id::uninit(id.0))
        .collect::<Vec<_>>();
    let _ = TP_SESSION.set(Mutex::new(TensorParallelSession {
        ids,
        next_model_index: 0,
    }));
}

fn next_tensor_parallel_id() -> anyhow::Result<Option<mistralrs_quant::Id>> {
    let Some(session) = TP_SESSION.get() else {
        return Ok(None);
    };
    let mut session = session
        .lock()
        .map_err(|_| anyhow::anyhow!("Tensor parallel session lock poisoned"))?;
    let id = session
        .ids
        .get(session.next_model_index)
        .copied()
        .with_context(|| {
            format!(
                "Tensor parallel session has no communicator id for model index {}",
                session.next_model_index
            )
        })?;
    session.next_model_index += 1;
    Ok(Some(id))
}

fn send_worker_ready() -> anyhow::Result<()> {
    for _ in 0..WORKER_READY_CONNECT_ATTEMPTS {
        if let Ok(mut stream) = LocalStream::connect(ipc_name()?) {
            stream.write_all(b"ready\n")?;
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(WORKER_READY_CONNECT_SLEEP_MS));
    }

    let mut stream = LocalStream::connect(ipc_name()?)?;
    stream.write_all(b"ready\n")?;
    Ok(())
}

pub(crate) fn ipc_name() -> anyhow::Result<Name<'static>> {
    // Two tensor-parallel groups on one host need two names.
    let printname = match pipeline_stage() {
        Some(stage) => format!(
            "mistralrs_daemon.{}.{}.sock",
            stage.session(),
            stage.index()
        ),
        None => "mistralrs_daemon.sock".to_string(),
    };
    Ok(printname.to_ns_name::<GenericNamespaced>()?)
}

pub(crate) enum DistributedWeightSource<'a> {
    Paths(&'a dyn ModelPaths),
    Prepared(ShardedVarBuilder),
}

pub(crate) struct DistributedMapperConfig<'a, T: ?Sized> {
    pub dtype: DType,
    pub device: &'a Device,
    pub available_devices: &'a [Device],
    pub global_world_size_override: Option<usize>,
    pub silent: bool,
    pub config: &'a str,
    pub loading_isq: bool,
    pub from_uqff: bool,
    pub write_uqff: bool,
    pub organization: IsqOrganization,
    pub model: &'a T,
    pub weights: DistributedWeightSource<'a>,
}

pub(crate) fn prepare_distributed_mapper<T: DeviceMappedModelLoader + IsqModelLoader + ?Sized>(
    args: DistributedMapperConfig<'_, T>,
) -> anyhow::Result<(Box<dyn DeviceMapper + Send + Sync>, ShardedVarBuilder)> {
    let DistributedMapperConfig {
        dtype,
        device,
        available_devices,
        global_world_size_override,
        silent,
        config,
        loading_isq,
        from_uqff,
        write_uqff,
        organization,
        model,
        weights,
    } = args;
    if !(cfg!(feature = "cuda") || cfg!(feature = "ring")) {
        tracing::warn!(
            "Distributed support was not included in the build, be sure to build with `--features nccl`."
        );
    }

    // NCCL case!

    let local_world_size = available_devices.len();
    let global_world_size = if let Some(world_size) = global_world_size_override {
        world_size
    } else if let Ok(x) = std::env::var(MISTRALRS_MN_GLOBAL_WORLD_SIZE) {
        usize::from_str(&x).context("MISTRALRS_MN_GLOBAL_WORLD_SIZE")?
    } else {
        // global world size is always >= local world size
        std::cmp::max(
            mistralrs_quant::distributed::get_global_tp_size_from_devices()?,
            local_world_size,
        )
    };

    let use_multi_node = std::env::var(MISTRALRS_MN_GLOBAL_WORLD_SIZE).is_ok();
    if use_multi_node {
        info!("MISTRALRS_MN_GLOBAL_WORLD_SIZE is set, entering multi-node.");
    }

    if global_world_size < local_world_size || global_world_size % local_world_size != 0 {
        anyhow::bail!("Global world size {global_world_size} must both be at least and divide the local world size {local_world_size}");
    }

    // Sharded layers would serialize as rank-local slices.
    if write_uqff && global_world_size > 1 {
        anyhow::bail!(
            "Writing UQFF requires a single rank (got world size {global_world_size}); disable tensor parallelism."
        );
    }

    info!("Local tensor parallel world size is {local_world_size}");
    info!("Global tensor parallel world size is {global_world_size}");

    let comm = establish_tensor_parallel_comm(
        device,
        local_world_size,
        global_world_size,
        use_multi_node,
    )?;

    let make_dummy_regexes = if loading_isq && from_uqff {
        // Dummy weights for the layers which will be overwritten...
        Some(std::sync::Arc::new(
            if matches!(organization, IsqOrganization::MoeExpertsOnly) {
                model.isq_layer_regexes_moqe(config)?
            } else {
                model.isq_layer_regexes(config)?
            },
        ))
    } else {
        None
    };

    let sharded_vb = match weights {
        DistributedWeightSource::Paths(paths) => varbuilder_utils::from_mmaped_safetensors(
            paths.get_weight_filenames().to_vec(),
            vec![],
            Some(dtype),
            &Device::Cpu,
            vec![],
            silent,
            make_dummy_regexes,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?,
        DistributedWeightSource::Prepared(vb) => vb.set_dtype(dtype),
    };

    info!("Loading all ranks.");
    // The mapper is specific to this pipeline
    let mapper = DeviceMapSetting::Nccl {
        nm_device: available_devices[0].clone(),
        comm: Arc::new(comm),
    }
    .into_mapper(model.num_layers(config)?, device, None, available_devices)?;

    let sharded_vb = if !loading_isq {
        sharded_vb.clone().set_device(device.clone())
    } else {
        sharded_vb.clone()
    };

    Ok((mapper, sharded_vb))
}

/// Joins this rank to its tensor-parallel group: the master spawns the workers and waits until they are ready, a worker
/// reports in; every rank gets its own communicator for `device`.
pub(crate) fn establish_tensor_parallel_comm(
    device: &Device,
    local_world_size: usize,
    global_world_size: usize,
    use_multi_node: bool,
) -> anyhow::Result<mistralrs_quant::Comm> {
    let name = ipc_name()?;
    let mut id;
    let local_rank = if let Ok(payload) = env::var(IS_DAEMON_FLAG) {
        let payload: WorkerTransferData = serde_json::from_str(&payload)?;
        let WorkerTransferData::Init {
            id: new_id,
            ids,
            worker_rank,
        } = payload;
        ensure_worker_session(ids.as_deref());
        id = next_tensor_parallel_id()?.unwrap_or_else(|| mistralrs_quant::Id::uninit(new_id.0));

        send_worker_ready()?;
        let local_rank = worker_rank + 1;
        if !use_multi_node && !cfg!(feature = "ring") && global_world_size > 1 {
            init_local_tp_worker_vote_ring(global_world_size, local_rank);
        }
        local_rank
    } else if cfg!(feature = "ring") {
        id = mistralrs_quant::Id::new();

        let config = RingConfig::load();

        config.rank
    } else if let Some(session_id) = next_tensor_parallel_id()? {
        id = session_id;
        let num_workers = global_world_size - 1;
        let listener = ListenerOptions::new().name(name).create_sync()?;
        let mut ready_count = 0;

        while ready_count < num_workers {
            let stream = listener.accept()?;
            let mut reader = BufReader::new(stream);
            let mut message = String::new();
            reader.read_line(&mut message)?;
            if message.trim() == "ready" {
                ready_count += 1;
            }
        }
        info!("All workers have received the ids!");

        0
    } else {
        id = mistralrs_quant::Id::new();
        let num_workers = global_world_size - 1;
        let local_sessions = (!use_multi_node && !cfg!(feature = "ring") && global_world_size > 1)
            .then(|| init_local_tp_master_sessions(global_world_size));
        for worker_rank in 0..num_workers {
            let exe_path = env::current_exe().expect("Failed to get current exe");

            let args: Vec<String> = env::args().collect();

            let mut cmd = Command::new(exe_path);
            cmd.args(&args[1..]);

            let data = WorkerTransferData::Init {
                id: BigCCharArray(*id.internal()),
                ids: None,
                worker_rank,
            };

            cmd.env(IS_DAEMON_FLAG, serde_json::to_string(&data)?);
            if let Some(ref sessions) = local_sessions {
                apply_local_tp_worker_env(&mut cmd, sessions);
            }

            cmd.stdout(std::process::Stdio::null());
            cmd.stderr(std::process::Stdio::null());
            cmd.stdin(std::process::Stdio::null());
            #[cfg(feature = "v100")]
            crate::v100::redirect_worker_logs(&mut cmd, worker_rank);

            spawn_worker_and_reap(&mut cmd, worker_rank)?;
        }

        let listener = ListenerOptions::new().name(name).create_sync()?;
        let mut ready_count = 0;

        while ready_count < num_workers {
            let stream = listener.accept()?;
            let mut reader = BufReader::new(stream);
            let mut message = String::new();
            reader.read_line(&mut message)?;
            if message.trim() == "ready" {
                ready_count += 1;
            }
        }
        info!("All workers have received the ids!");

        0
    };

    if use_multi_node {
        if let Ok(n_nodes) = env::var("MISTRALRS_MN_HEAD_NUM_WORKERS") {
            let n_nodes = usize::from_str(&n_nodes).context("MISTRALRS_MN_HEAD_NUM_WORKERS")?;
            info!("Head node managing {n_nodes} workers.");
            let Ok(port) = env::var("MISTRALRS_MN_HEAD_PORT") else {
                anyhow::bail!("Got MISTRALRS_MN_HEAD_NUM_WORKERS, expected MISTRALRS_MN_HEAD_PORT");
            };
            info!("Head node initializing connection on {port}.");
            let server = mistralrs_quant::Server::new(
                &format!("0.0.0.0:{port}"),
                n_nodes,
                local_world_size,
            )?;

            server.broadcast_id(&id)?;
        } else if let Ok(addr) = env::var("MISTRALRS_MN_WORKER_SERVER_ADDR") {
            info!("Worker node connecting to {addr}.");
            let client = mistralrs_quant::Client::new(addr.parse()?, local_world_size)?;

            id = client.receive_id()?;
        }
    }

    let rank_offset = if env::var("MISTRALRS_MN_WORKER_SERVER_ADDR").is_ok() {
        let Ok(node_id) = env::var("MISTRALRS_MN_WORKER_ID") else {
            anyhow::bail!("Got MISTRALRS_MN_WORKER_SERVER_ADDR, expected MISTRALRS_MN_WORKER_ID");
        };
        let node_id = usize::from_str(&node_id).context("MISTRALRS_MN_WORKER_ID")?;
        info!("Worker ID is {node_id}.");
        (node_id + 1) * local_world_size
    } else {
        0
    };

    // They each block on each other
    // https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html?ncclcomminitrank#ncclcomminitrank
    let comm = mistralrs_quant::Comm::from_device(
        id,
        device,
        local_rank + rank_offset,
        global_world_size,
    )?;
    Ok(comm)
}

#[cfg(test)]
mod tests {
    use super::{
        accept_step_seq, is_device_failure, is_recoverable_oom_failure, parse_tp_graph_reclaim,
        route_replica_frame, select_compatible_tensor_parallel_size, ActiveRamCommand,
        ActiveRamTransition, ClusterMemoryOp, GraphReclaimOrigin, GraphReclaimPolicy, OpenStep,
        PromptFrame, PromptMemoryFrame, ReplicaFrame, ReplicaMessage, StepFrame, StepMessage,
    };
    use crate::paged_attention::{KvCacheLayout, ModelConfigMetadata};
    use crate::pipeline_parallel::step_ring::{StepRingReader, StepRingWriter};
    use crate::Request;

    #[test]
    fn device_faults_stop_the_group_and_request_errors_do_not() {
        for fault in [
            r#"Cuda(Cuda(DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")))"#,
            "Cuda(Cublas(CublasError(CUBLAS_STATUS_EXECUTION_FAILED)))",
            r#"Msg("DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")")"#,
            "Msg(\"v100 gate_up launch failed: cudaErrorMemoryAllocation\")",
            "NcclError(ncclUnhandledCudaError)",
            "Msg(\"CUDA out of memory while growing the recurrent state pool\")",
        ] {
            assert!(is_device_failure(fault), "{fault}");
        }
        for request_error in [
            "Msg(\"prompt is 300000 tokens but the context is 262144\")",
            "ShapeMismatchBinaryOp { lhs: [1, 4], rhs: [1, 5], op: \"add\" }",
            "Msg(\"no free recurrent state slot\")",
            "Msg(\"grammar rejected every token\")",
            "Msg(\"[recoverable_oom] site=mla_ring gpu=0 req_mib=128.00: CUDA_ERROR_OUT_OF_MEMORY\")",
        ] {
            assert!(!is_device_failure(request_error), "{request_error}");
        }
    }

    #[test]
    fn recoverable_oom_does_not_fail_stop_while_sticky_faults_do() {
        for recoverable in [
            "Msg(\"[recoverable_oom] site=mla_ring gpu=0 req_mib=128.00: out of memory\")",
            r#"Cuda(Cuda(DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")))"#,
            "Msg(\"cudaErrorMemoryAllocation\")",
        ] {
            assert!(is_recoverable_oom_failure(recoverable), "{recoverable}");
        }
        for sticky in [
            r#"Msg("DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")")"#,
            "Msg(\"hardware stack error\")",
            "Msg(\"ECC uncorrected error\")",
            "Msg(\"device-side assert triggered\")",
            "NcclError(ncclUnhandledCudaError)",
            "Cuda(Cublas(CublasError(CUBLAS_STATUS_EXECUTION_FAILED)))",
            "Msg(\"[recoverable_oom] poisoned by ncclUnhandledCudaError\")",
        ] {
            assert!(!is_recoverable_oom_failure(sticky), "{sticky}");
            assert!(is_device_failure(sticky), "{sticky}");
        }
    }

    fn route(
        pending: &mut OpenStep,
        expected_seq: &mut u64,
        frame: ReplicaFrame,
    ) -> Result<Option<ReplicaMessage>, String> {
        route_replica_frame(frame, pending, |r| r, expected_seq)
    }

    fn step(seq: u64) -> ReplicaFrame {
        ReplicaFrame::Step(StepFrame {
            seq,
            lookahead: false,
            cancelled: Vec::new(),
            active_ram: None,
            memory_op: None,
        })
    }

    fn config(num_attn_heads: usize, num_kv_heads: usize) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: 1024,
            num_layers: 1,
            hidden_size: num_attn_heads * 64,
            num_kv_heads,
            num_attn_heads,
            sliding_window: None,
            k_head_dim: 64,
            v_head_dim: 64,
            kv_cache_layout: KvCacheLayout::Standard,
        }
    }

    #[test]
    fn auto_tp_keeps_compatible_size() {
        let cfg = config(12, 4);
        assert_eq!(
            select_compatible_tensor_parallel_size(&cfg, 4).unwrap(),
            Some(4)
        );
    }

    #[test]
    fn auto_tp_steps_down_to_compatible_size() {
        let cfg = config(9, 3);
        assert_eq!(
            select_compatible_tensor_parallel_size(&cfg, 4).unwrap(),
            Some(3)
        );
    }

    #[test]
    fn auto_tp_disables_when_no_compatible_distributed_size_exists() {
        let cfg = config(3, 1);
        assert_eq!(
            select_compatible_tensor_parallel_size(&cfg, 2).unwrap(),
            None
        );
    }

    fn encode(frame: &ReplicaFrame) -> String {
        let mut line = serde_json::to_string(frame).unwrap();
        line.push('\n');
        line
    }

    fn pressure_frame() -> PromptMemoryFrame {
        PromptMemoryFrame {
            graph_pressure: true,
            transient_pressure: true,
            insufficient_total_capacity: false,
            maintenance_failed: true,
        }
    }

    #[test]
    fn prompt_memory_frame_roundtrips_every_flag_combination() {
        for bits in 0u8..16 {
            let frame = PromptMemoryFrame {
                graph_pressure: bits & 1 != 0,
                transient_pressure: bits & 2 != 0,
                insufficient_total_capacity: bits & 4 != 0,
                maintenance_failed: bits & 8 != 0,
            };
            let json = serde_json::to_string(&frame).unwrap();
            assert_eq!(
                serde_json::from_str::<PromptMemoryFrame>(&json).unwrap(),
                frame
            );
        }
    }

    #[test]
    fn replica_frames_roundtrip_as_single_lines() {
        let line = encode(&ReplicaFrame::PromptMemory(pressure_frame()));
        assert_eq!(line.matches('\n').count(), 1);
        assert!(line.ends_with('\n'));
        match serde_json::from_str::<ReplicaFrame>(&line).unwrap() {
            ReplicaFrame::PromptMemory(frame) => assert_eq!(frame, pressure_frame()),
            _ => panic!("expected PromptMemory"),
        }

        let expected_step = StepFrame {
            seq: 7,
            lookahead: true,
            cancelled: vec![3, 11],
            active_ram: None,
            memory_op: None,
        };
        let line = encode(&ReplicaFrame::Step(expected_step.clone()));
        assert_eq!(line.matches('\n').count(), 1);
        match serde_json::from_str::<ReplicaFrame>(&line).unwrap() {
            ReplicaFrame::Step(frame) => assert_eq!(frame, expected_step),
            _ => panic!("step frame decoded as another frame"),
        }

        let line = encode(&ReplicaFrame::Request(Request::TerminateAllSeqsNextStep));
        assert!(matches!(
            serde_json::from_str::<ReplicaFrame>(&line).unwrap(),
            ReplicaFrame::Request(Request::TerminateAllSeqsNextStep)
        ));
    }

    #[test]
    fn unknown_frame_fails_to_parse() {
        assert!(serde_json::from_str::<ReplicaFrame>("{\"Nope\":null}\n").is_err());
    }

    #[test]
    fn requests_accumulate_until_step() {
        let mut pending = OpenStep::default();
        let mut expected = 1;
        assert!(route(
            &mut pending,
            &mut expected,
            ReplicaFrame::Request(Request::TerminateAllSeqsNextStep)
        )
        .unwrap()
        .is_none());
        assert!(route(
            &mut pending,
            &mut expected,
            ReplicaFrame::Request(Request::Terminate)
        )
        .unwrap()
        .is_none());
        assert_eq!(pending.requests.len(), 2);

        match route(&mut pending, &mut expected, step(1)).unwrap() {
            Some(ReplicaMessage::Step(message)) => {
                assert_eq!(message.requests.len(), 2);
                assert!(matches!(
                    message.requests[0],
                    Request::TerminateAllSeqsNextStep
                ));
                assert!(matches!(message.requests[1], Request::Terminate));
            }
            other => panic!("expected Step, got {other:?}"),
        }
        assert!(pending.requests.is_empty());

        match route(&mut pending, &mut expected, step(2)).unwrap() {
            Some(ReplicaMessage::Step(message)) => assert!(message.requests.is_empty()),
            other => panic!("expected empty Step, got {other:?}"),
        }
    }

    #[test]
    fn prompts_ride_with_the_step_that_admits_their_requests() {
        let prompt = PromptFrame {
            id: 7,
            tokens: vec![1, 2, u32::MAX],
            text: "a \"quoted\" line\nand a second".to_string(),
        };
        // A frame is one line whatever the prompt holds.
        let line = encode(&ReplicaFrame::Prompt(prompt.clone()));
        assert_eq!(line.matches('\n').count(), 1);
        let mut pending = OpenStep::default();
        let mut expected = 1;
        assert!(route(
            &mut pending,
            &mut expected,
            ReplicaFrame::Request(Request::TerminateAllSeqsNextStep)
        )
        .unwrap()
        .is_none());
        let decoded = serde_json::from_str(&line).unwrap();
        assert!(route(&mut pending, &mut expected, decoded)
            .unwrap()
            .is_none());
        // A memory decision in between leaves the open step as it is.
        assert!(route(
            &mut pending,
            &mut expected,
            ReplicaFrame::GraphReclaim { entries: 1 }
        )
        .unwrap()
        .is_some());
        assert_eq!(pending.prompts, [prompt.clone()]);

        match route(&mut pending, &mut expected, step(1)).unwrap() {
            Some(ReplicaMessage::Step(message)) => {
                assert_eq!(message.requests.len(), 1);
                assert_eq!(message.prompts, [prompt]);
            }
            other => panic!("expected Step, got {other:?}"),
        }
        assert!(pending.requests.is_empty() && pending.prompts.is_empty());
        match route(&mut pending, &mut expected, step(2)).unwrap() {
            Some(ReplicaMessage::Step(message)) => assert!(message.prompts.is_empty()),
            other => panic!("expected empty Step, got {other:?}"),
        }
    }

    #[test]
    fn prompt_memory_passes_through_without_flushing_requests() {
        let mut pending = OpenStep::default();
        let mut expected = 1;
        route(
            &mut pending,
            &mut expected,
            ReplicaFrame::Request(Request::Terminate),
        )
        .unwrap();

        match route(
            &mut pending,
            &mut expected,
            ReplicaFrame::PromptMemory(pressure_frame()),
        )
        .unwrap()
        {
            Some(ReplicaMessage::PromptMemory(frame)) => assert_eq!(frame, pressure_frame()),
            other => panic!("expected PromptMemory, got {other:?}"),
        }
        assert_eq!(pending.requests.len(), 1);

        match route(&mut pending, &mut expected, step(1)).unwrap() {
            Some(ReplicaMessage::Step(message)) => assert_eq!(message.requests.len(), 1),
            other => panic!("expected Step, got {other:?}"),
        }
    }

    #[test]
    fn step_frame_carries_master_decisions_to_the_daemon() {
        let mut pending = OpenStep::default();
        let mut expected = 1;
        let frame = StepFrame {
            seq: 1,
            lookahead: true,
            cancelled: vec![4, 9],
            active_ram: None,
            memory_op: Some(ClusterMemoryOp::Wash),
        };
        match route(&mut pending, &mut expected, ReplicaFrame::Step(frame)).unwrap() {
            Some(ReplicaMessage::Step(message)) => {
                assert_eq!(message.seq, 1);
                assert!(message.lookahead);
                assert_eq!(message.cancelled, vec![4, 9]);
                assert_eq!(message.active_ram, None);
                assert_eq!(message.memory_op, Some(ClusterMemoryOp::Wash));
                assert!(message.requests.is_empty());
            }
            other => panic!("expected Step, got {other:?}"),
        }
    }

    #[test]
    fn old_step_and_shutdown_have_no_active_ram_transition() {
        let legacy = "{\"Step\":{\"seq\":1,\"lookahead\":false,\"cancelled\":[]}}\n";
        assert_eq!(encode(&step(1)), legacy);
        let mut requests = OpenStep::default();
        let mut expected = 1;
        let frame = serde_json::from_str(legacy).unwrap();
        let Some(ReplicaMessage::Step(message)) =
            route(&mut requests, &mut expected, frame).unwrap()
        else {
            panic!("expected a legacy Step");
        };
        assert_eq!(message.active_ram, None);
        assert_eq!(message.memory_op, None);
        assert_eq!(StepMessage::terminate().active_ram, None);
        assert_eq!(StepMessage::terminate().memory_op, None);
    }

    #[test]
    fn active_ram_commands_roundtrip_exactly_and_apply_only_to_their_step() {
        const PARK_OPERATION: u64 = (1 << 55) + 7;
        let park = ActiveRamCommand {
            operation: PARK_OPERATION,
            seq_id: usize::MAX - 1,
            generation: PARK_OPERATION,
            position: usize::MAX - 2,
        };
        let resume = ActiveRamCommand {
            operation: park.operation + 1,
            ..park
        };
        let mut pending = OpenStep::default();
        let mut expected = 1;
        for (seq, active_ram) in (1..).zip([
            Some(ActiveRamTransition::Park(park)),
            Some(ActiveRamTransition::Resume(resume)),
            None,
        ]) {
            let frame = StepFrame {
                seq,
                lookahead: false,
                cancelled: vec![17],
                active_ram,
                memory_op: None,
            };
            let line = encode(&ReplicaFrame::Step(frame));
            let decoded = serde_json::from_str(&line).unwrap();
            let Some(ReplicaMessage::Step(message)) =
                route(&mut pending, &mut expected, decoded).unwrap()
            else {
                panic!("expected an ordered Step");
            };
            assert_eq!(message.seq, seq);
            assert_eq!(message.cancelled, [17]);
            assert_eq!(message.active_ram, active_ram);
        }
        assert_eq!(expected, 4);
    }

    #[test]
    fn step_sequence_must_advance_by_one() {
        let frame = |seq| StepFrame {
            seq,
            lookahead: false,
            cancelled: Vec::new(),
            active_ram: None,
            memory_op: None,
        };
        assert_eq!(accept_step_seq(1, &frame(1)).unwrap(), 2);
        assert_eq!(accept_step_seq(2, &frame(2)).unwrap(), 3);
        // A skipped step means a frame was lost even though its requests may have arrived.
        assert!(accept_step_seq(2, &frame(3)).is_err());
        // A replayed step would run an iteration twice.
        assert!(accept_step_seq(2, &frame(1)).is_err());
    }

    #[test]
    fn step_frame_with_a_skipped_seq_is_rejected_before_it_consumes_requests() {
        let mut pending = OpenStep::default();
        let mut expected = 3;
        route(
            &mut pending,
            &mut expected,
            ReplicaFrame::Request(Request::Terminate),
        )
        .unwrap();
        let frame = StepFrame {
            seq: 4,
            lookahead: false,
            cancelled: Vec::new(),
            active_ram: Some(ActiveRamTransition::Park(ActiveRamCommand {
                operation: 4,
                seq_id: 3,
                generation: 4,
                position: 1,
            })),
            memory_op: None,
        };
        let err = route(&mut pending, &mut expected, ReplicaFrame::Step(frame)).unwrap_err();
        assert!(err.contains("seq 4"), "{err}");
        assert_eq!(expected, 3);
        // The buffered request must survive: a rejected step must not run a partial iteration.
        assert_eq!(pending.requests.len(), 1);
    }

    #[test]
    fn graph_reclaim_frame_round_trips_through_json() {
        for entries in [0, 16, usize::MAX] {
            let line = serde_json::to_string(&ReplicaFrame::GraphReclaim { entries }).unwrap();
            match serde_json::from_str::<ReplicaFrame>(&line).unwrap() {
                ReplicaFrame::GraphReclaim { entries: decoded } => assert_eq!(decoded, entries),
                _ => panic!("graph reclaim frame decoded as another frame"),
            }
        }
    }

    #[test]
    fn graph_reclaim_routes_without_closing_the_open_step() {
        let mut buffered = OpenStep::default();
        let mut expected = 1;
        assert!(route_replica_frame(
            ReplicaFrame::Request(Request::Terminate),
            &mut buffered,
            |r| r,
            &mut expected
        )
        .unwrap()
        .is_none());
        assert!(matches!(
            route_replica_frame(
                ReplicaFrame::GraphReclaim { entries: 0 },
                &mut buffered,
                |r| r,
                &mut expected
            )
            .unwrap(),
            Some(ReplicaMessage::GraphReclaim { entries: 0 })
        ));
        assert_eq!(buffered.requests.len(), 1);
        match route_replica_frame(step(1), &mut buffered, |r| r, &mut expected).unwrap() {
            Some(ReplicaMessage::Step(message)) => {
                assert!(matches!(message.requests.as_slice(), [Request::Terminate]))
            }
            other => panic!("step frame routed to {other:?}"),
        }
        assert!(buffered.requests.is_empty());
        assert!(matches!(
            route_replica_frame(
                ReplicaFrame::GraphReclaim { entries: 5 },
                &mut buffered,
                |r| r,
                &mut expected
            )
            .unwrap(),
            Some(ReplicaMessage::GraphReclaim { entries: 5 })
        ));
    }

    #[test]
    fn tp_graph_reclaim_only_turns_on_for_one() {
        assert!(parse_tp_graph_reclaim(Some("1")));
        assert!(!parse_tp_graph_reclaim(Some("0")));
        assert!(!parse_tp_graph_reclaim(Some("true")));
        assert!(!parse_tp_graph_reclaim(None));
    }

    #[test]
    fn tp_graph_reclaim_policy_keeps_daemons_on_master_decisions() {
        use GraphReclaimOrigin::{LocalPressure, MasterFrame};
        let local = GraphReclaimPolicy::resolve(false, true, true);
        assert_eq!(local, GraphReclaimPolicy::Local);
        assert!(local.permits(LocalPressure) && !local.exchanges_frames());

        let disabled = GraphReclaimPolicy::resolve(true, false, false);
        assert_eq!(disabled, GraphReclaimPolicy::Disabled);
        assert_eq!(GraphReclaimPolicy::resolve(true, false, true), disabled);
        assert!(!disabled.permits(LocalPressure) && !disabled.permits(MasterFrame));
        assert!(!disabled.exchanges_frames());

        let master = GraphReclaimPolicy::resolve(true, true, false);
        assert_eq!(master, GraphReclaimPolicy::MasterDecides);
        assert!(master.permits(LocalPressure) && !master.permits(MasterFrame));
        assert!(master.exchanges_frames());

        let daemon = GraphReclaimPolicy::resolve(true, true, true);
        assert_eq!(daemon, GraphReclaimPolicy::FollowMaster);
        assert!(!daemon.permits(LocalPressure) && daemon.permits(MasterFrame));
        assert!(daemon.exchanges_frames());
    }

    #[test]
    fn step_ring_pump_orders_fast_steps_fences_and_immediate_memory_frames() {
        use std::sync::atomic::AtomicU64;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let session = format!(
            "dist_pump_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let mut writer = StepRingWriter::create(&session, 1).unwrap();
        let reader = StepRingReader::open(&session).unwrap();
        let inbox = std::sync::Arc::new(super::UdsInbox::new());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        // 1) FastStep(1) then immediate PromptMemory over UDS, then Request+Step(2)+UdsFence(2), then Terminate+Step(3)+UdsFence(3)+Eof.
        writer.publish_fast_step(1, true, &[7], None).unwrap();
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::PromptMemory(
            pressure_frame(),
        )));
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Request(
            Request::TerminateAllSeqsNextStep,
        )));
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Step(StepFrame {
            seq: 2,
            lookahead: false,
            cancelled: vec![],
            active_ram: None,
            memory_op: Some(ClusterMemoryOp::Probe),
        })));
        writer.publish_uds_fence(2).unwrap();
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Request(
            Request::Terminate,
        )));
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Step(StepFrame {
            seq: 3,
            lookahead: false,
            cancelled: vec![],
            active_ram: None,
            memory_op: None,
        })));
        writer.publish_uds_fence(3).unwrap();
        inbox.push_event(super::UdsEvent::Eof);

        let exit = super::run_ring_pump(&inbox, reader, &tx, |r| r);
        assert_eq!(exit, super::RingPumpExit::Shutdown);

        let m1 = rx.try_recv().unwrap();
        assert!(
            matches!(m1, ReplicaMessage::Step(ref s) if s.seq == 1 && s.lookahead && s.cancelled == [7])
        );
        let m2 = rx.try_recv().unwrap();
        assert!(matches!(m2, ReplicaMessage::PromptMemory(f) if f == pressure_frame()));
        let m3 = rx.try_recv().unwrap();
        match m3 {
            ReplicaMessage::Step(s) => {
                assert_eq!(s.seq, 2);
                assert_eq!(s.memory_op, Some(ClusterMemoryOp::Probe));
                assert!(matches!(
                    s.requests.as_slice(),
                    [Request::TerminateAllSeqsNextStep]
                ));
            }
            other => panic!("expected Step 2, got {other:?}"),
        }
        let m4 = rx.try_recv().unwrap();
        match m4 {
            ReplicaMessage::Step(s) => {
                assert_eq!(s.seq, 3);
                assert!(matches!(s.requests.as_slice(), [Request::Terminate]));
            }
            other => panic!("expected Step 3, got {other:?}"),
        }
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn step_ring_pump_detects_unclean_eof_without_shutdown() {
        use std::sync::atomic::AtomicU64;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let session = format!(
            "dist_eof_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let _writer = StepRingWriter::create(&session, 1).unwrap();
        let reader = StepRingReader::open(&session).unwrap();
        let inbox = std::sync::Arc::new(super::UdsInbox::new());
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        inbox.push_event(super::UdsEvent::Eof);
        let exit = super::run_ring_pump(&inbox, reader, &tx, |r| r);
        assert!(matches!(exit, super::RingPumpExit::FailStop(_)));
    }

    #[test]
    fn step_ring_pump_drains_ready_fast_step_before_later_uds_request() {
        use std::sync::atomic::AtomicU64;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let session = format!(
            "dist_prio_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let mut writer = StepRingWriter::create(&session, 1).unwrap();
        let reader = StepRingReader::open(&session).unwrap();
        let inbox = std::sync::Arc::new(super::UdsInbox::new());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        // Both FastStep(1) and a later UDS Request+Step(2)+Terminate are queued before polling.
        writer.publish_fast_step(1, false, &[], None).unwrap();
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Request(
            Request::TerminateAllSeqsNextStep,
        )));
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Step(StepFrame {
            seq: 2,
            lookahead: false,
            cancelled: vec![],
            active_ram: None,
            memory_op: None,
        })));
        writer.publish_uds_fence(2).unwrap();
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Request(
            Request::Terminate,
        )));
        inbox.push_event(super::UdsEvent::Frame(ReplicaFrame::Step(StepFrame {
            seq: 3,
            lookahead: false,
            cancelled: vec![],
            active_ram: None,
            memory_op: None,
        })));
        writer.publish_uds_fence(3).unwrap();
        inbox.push_event(super::UdsEvent::Eof);

        let exit = super::run_ring_pump(&inbox, reader, &tx, |r| r);
        assert_eq!(exit, super::RingPumpExit::Shutdown);

        let m1 = rx.try_recv().unwrap();
        assert!(matches!(m1, ReplicaMessage::Step(ref s) if s.seq == 1 && s.requests.is_empty()));
        let m2 = rx.try_recv().unwrap();
        assert!(matches!(
            m2,
            ReplicaMessage::Step(ref s)
                if s.seq == 2 && matches!(s.requests.as_slice(), [Request::TerminateAllSeqsNextStep])
        ));
        let m3 = rx.try_recv().unwrap();
        assert!(matches!(
            m3,
            ReplicaMessage::Step(ref s)
                if s.seq == 3 && matches!(s.requests.as_slice(), [Request::Terminate])
        ));
    }
}
