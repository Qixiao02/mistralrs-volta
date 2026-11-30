//! Pipeline parallelism across independent tensor-parallel groups.
//!
//! Every process of every stage runs the same deterministic engine. A stage owns a contiguous range of layers, passes
//! the hidden states of each forward to the same-ordinal rank of the next stage, and the last stage samples and sends
//! the outcome back so that all engines keep identical sequences.

pub mod agree;
pub mod config;
pub mod handoff;
pub mod link;
pub mod rendezvous;
pub mod runtime;
#[cfg(unix)]
pub mod shm;
pub mod stage;
pub mod step_ring;
pub mod token;
pub mod vote;

use std::sync::OnceLock;
use std::time::Duration;

pub use config::StagedModelConfig;
pub use handoff::{
    HandoffError, HandoffField, HandoffSpec, MailboxHeader, MailboxLayout, PipelineSchedule,
    StageTicket,
};
pub use runtime::{LoopbackLink, SamplingRole, StageForward, StageLink, StageRuntime};
pub use stage::{
    LayerSplit, PipelineStage, SessionName, SplitError, StageParseError, DEFAULT_SESSION,
};
pub use step_ring::{
    StepEvent, StepKind, StepMemoryOp, StepRingReader, StepRingWriter, MAX_STEP_READERS,
    STEP_RING_MAX_CANCELLED, STEP_RING_SLOTS,
};
pub use token::{RowOutcome, TokenRecord, TokenRing};
pub use vote::{StageVoteRing, MAX_VOTE_RANKS, MAX_VOTE_WORDS};

/// Both neighbours must speak the same version of the link and mailbox protocol.
pub const PIPELINE_PROTOCOL_VERSION: u32 = 1;
/// How long a stage waits for its neighbours to start before it gives up; model loads take minutes.
pub const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(3600);
/// The longest a stage waits for a handoff before the group stops; far above any single forward.
pub const HIDDEN_WAIT_TIMEOUT: Duration = Duration::from_secs(600);
/// The longest a stage waits for the last stage's sampled tokens before the group stops.
pub const TOKEN_WAIT_TIMEOUT: Duration = Duration::from_secs(600);

/// Same code as a tensor-parallel group failure: a supervisor restarts every stage together.
pub const PIPELINE_FAIL_STOP_EXIT_CODE: i32 = crate::distributed::GROUP_FAIL_STOP_EXIT_CODE;

static STAGE: OnceLock<PipelineStage> = OnceLock::new();

/// Everything a rank needs to link itself into the pipeline.
#[cfg_attr(not(all(feature = "v100", unix)), allow(dead_code))]
pub(crate) struct ConnectArgs<'a> {
    pub(crate) stage: &'a PipelineStage,
    pub(crate) num_layers: usize,
    pub(crate) spec: HandoffSpec,
    pub(crate) max_rows: usize,
    pub(crate) rank: usize,
    pub(crate) tp_size: usize,
    pub(crate) device: candle_core::Device,
    pub(crate) model: String,
}

/// Checks that every stage master describes the same pipeline, then opens this rank's mailboxes and token ring.
#[cfg(all(feature = "v100", unix))]
pub(crate) fn connect_runtime(args: ConnectArgs<'_>) -> anyhow::Result<StageRuntime> {
    let ConnectArgs {
        stage,
        num_layers,
        spec,
        max_rows,
        rank,
        tp_size,
        device,
        model,
    } = args;
    if rank == 0 {
        let layer_ranges = (0..stage.count())
            .map(|s| stage.layers_of(s, num_layers).map(|r| (r.start, r.end)))
            .collect::<Result<Vec<_>, _>>()?;
        let hello = link::StageHello {
            protocol: PIPELINE_PROTOCOL_VERSION,
            session: stage.session().to_string(),
            count: stage.count(),
            num_layers,
            layer_ranges,
            tp_size,
            handoff: spec
                .fields()
                .iter()
                .map(|f| (f.name.to_string(), format!("{:?}", f.dtype), f.row_elems))
                .collect(),
            max_rows,
            model,
        };
        link::with_links(|links| links.hello(&hello))?;
    }
    let schedule = PipelineSchedule::Lockstep;
    let link = crate::v100::pp_mailbox::CudaStageLink::connect(
        stage,
        &spec,
        max_rows,
        schedule.depth(),
        rank,
        &device,
    )?;
    StageRuntime::new(
        stage.clone(),
        num_layers,
        spec,
        schedule,
        std::sync::Arc::new(link),
        device,
        rank,
    )
}

#[cfg(not(all(feature = "v100", unix)))]
pub(crate) fn connect_runtime(_args: ConnectArgs<'_>) -> anyhow::Result<StageRuntime> {
    anyhow::bail!("pipeline parallelism needs a Linux build with the v100 feature")
}

/// A failed exchange with another stage leaves the stages in different states; stop every one of them.
pub(crate) fn stop_group(reason: &str) -> ! {
    crate::distributed::group_fail_stop(&format!("pipeline: {reason}"))
}

/// Declares this process's stage; call once at startup, before any model loads. Workers re-run the same arguments.
pub fn set_pipeline_stage(stage: PipelineStage) -> Result<(), PipelineStage> {
    match STAGE.set(stage) {
        Ok(()) => Ok(()),
        Err(rejected) if STAGE.get() == Some(&rejected) => Ok(()),
        Err(rejected) => Err(rejected),
    }
}

/// This process's stage, or `None` when the model runs in a single group.
pub fn pipeline_stage() -> Option<&'static PipelineStage> {
    STAGE.get()
}
