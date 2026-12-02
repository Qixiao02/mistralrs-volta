//! Per-phase timings of prefill passes for the stage-0 slowdown at four long sequences.
//!
//! A probe stamps the compute stream and the host clock wherever a phase of a pass ends. Each pass becomes one `PPPASS`
//! record that a script reads back, and the records of a stage's ranks give the skew between them.

use std::{
    collections::VecDeque,
    fmt::Write as _,
    ops::Range,
    str::FromStr,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub const PASS_TAG: &str = "PPPASS";
pub const SKEW_TAG: &str = "PPSKEW";
/// Log target of the records a server writes as its passes complete.
pub const PROBE_TARGET: &str = "glm5_next::prefill_probe";

// Resolved passes kept for whoever drains them: 4 x 256K in 1024-row passes is 1024 of them.
const READY_CAP: usize = 4096;
#[cfg(feature = "v100")]
const EVENT_POOL_CAP: usize = 2048;
const TOKENS_PER_K: f64 = 1024.0;
const US_PER_MS: f64 = 1000.0;
const MS_PER_S: f64 = 1000.0;

/// What ends where a probe is marked. A block's phase includes its all-reduce unless the block marks that apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// The embedding rows and the initial streams, or the cast of the streams a later stage received.
    Embed,
    Kda,
    /// An MLA block less what the layer's own marks below took: its all-reduce, when it makes all four.
    Mla,
    /// An MLA step's input projection and finish: norms, cache appends, pooled keys.
    MlaFinish,
    /// An MLA step's q projection, index scores, top-k and, with a shared index, its collective.
    MlaIndex,
    MlaAttend,
    /// An MLA step's unabsorb and output projection.
    MlaOutput,
    /// An mHC boundary: the combine and the collapse that follows it.
    Mix,
    Dense,
    Moe,
    Reduce,
    /// The final norm and the output head.
    Head,
    /// The wait for the next stage to confirm an earlier handoff; the host waits, the stream may run on.
    AckWait,
    /// The stage handoff as the compute stream sees it.
    Send,
}

pub const PHASES: [Phase; 14] = [
    Phase::Embed,
    Phase::Kda,
    Phase::Mla,
    Phase::MlaFinish,
    Phase::MlaIndex,
    Phase::MlaAttend,
    Phase::MlaOutput,
    Phase::Mix,
    Phase::Dense,
    Phase::Moe,
    Phase::Reduce,
    Phase::Head,
    Phase::AckWait,
    Phase::Send,
];

impl Phase {
    pub const COUNT: usize = PHASES.len();

    pub const fn label(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Kda => "kda",
            Self::Mla => "mla",
            Self::MlaFinish => "mla_finish",
            Self::MlaIndex => "mla_index",
            Self::MlaAttend => "mla_attend",
            Self::MlaOutput => "mla_output",
            Self::Mix => "mix",
            Self::Dense => "dense",
            Self::Moe => "moe",
            Self::Reduce => "reduce",
            Self::Head => "head",
            Self::AckWait => "ack_wait",
            Self::Send => "send",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Whether a rank runs the phase without waiting for the others, so that its time is the rank's own speed.
    pub const fn local(self) -> bool {
        matches!(
            self,
            Self::Embed | Self::MlaFinish | Self::MlaAttend | Self::MlaOutput | Self::Mix
        )
    }
}

impl FromStr for Phase {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        PHASES
            .into_iter()
            .find(|phase| phase.label() == raw)
            .ok_or_else(|| format!("unknown probe phase `{raw}`"))
    }
}

/// What a model part reports to the probe of the pass it runs in. The MLA layer's observer maps onto it: its pass
/// gives the steps, its marks the `Mla*` phases.
pub trait PhaseSink {
    /// `phase` ended here on the compute stream.
    fn mark(&self, phase: Phase);
    /// An MLA layer ran the pass's rows in this many steps.
    fn mla_steps(&self, steps: u32);
}

/// Time between two marks on the device's clock and on the host's, over `marks` marks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTime {
    pub gpu_ms: f64,
    pub host_ms: f64,
    pub marks: u32,
}

impl PhaseTime {
    fn add(&mut self, gpu_ms: f64, host_ms: f64) {
        self.gpu_ms += gpu_ms;
        self.host_ms += host_ms;
        self.marks += 1;
    }

    fn merge(&mut self, other: &Self) {
        self.gpu_ms += other.gpu_ms;
        self.host_ms += other.host_ms;
        self.marks += other.marks;
    }
}

/// The rows of a pass, the sequences they belong to and the tokens each sequence held before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassShape {
    pub rows: usize,
    pub batch: usize,
    pub past: usize,
}

/// One mark of a pass as its offsets from the pass's start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub phase: Phase,
    pub gpu_ms: f64,
    pub host_ms: f64,
}

/// One prefill pass of one rank.
#[derive(Clone, Debug, PartialEq)]
pub struct PassSample {
    /// The layers of the rank's stage.
    pub layers: Range<usize>,
    pub rank: usize,
    /// Counts the probed passes of the rank; the ranks of a stage number the same pass alike.
    pub pass: u64,
    pub shape: PassShape,
    /// Host wall clock at the start of the pass.
    pub unix_ms: u64,
    /// From the last mark of the pass before to the start of this one: the handoff and the waits nobody marked.
    pub lead: PhaseTime,
    pub phases: [PhaseTime; Phase::COUNT],
    /// Free device memory at the start of the pass, and the least seen where a block ended.
    pub free_begin_mib: u32,
    pub free_min_mib: u32,
    pub mla_steps: u32,
}

impl PassSample {
    pub fn new(layers: Range<usize>, rank: usize, pass: u64, shape: PassShape) -> Self {
        Self {
            layers,
            rank,
            pass,
            shape,
            unix_ms: 0,
            lead: PhaseTime::default(),
            phases: [PhaseTime::default(); Phase::COUNT],
            free_begin_mib: 0,
            free_min_mib: 0,
            mla_steps: 0,
        }
    }

    /// Adds the marks of the pass, in the order they were made: each phase takes the time since the mark before it.
    pub fn fold(&mut self, marks: &[Mark]) {
        let (mut gpu, mut host) = (0.0, 0.0);
        for mark in marks {
            self.phases[mark.phase.index()].add(mark.gpu_ms - gpu, mark.host_ms - host);
            (gpu, host) = (mark.gpu_ms, mark.host_ms);
        }
    }

    pub fn phase(&self, phase: Phase) -> &PhaseTime {
        &self.phases[phase.index()]
    }

    /// Device time from the start of the pass to its last mark.
    pub fn gpu_ms(&self) -> f64 {
        self.phases.iter().map(|phase| phase.gpu_ms).sum()
    }

    pub fn host_ms(&self) -> f64 {
        self.phases.iter().map(|phase| phase.host_ms).sum()
    }

    /// Device time of the phases a rank runs alone.
    pub fn local_gpu_ms(&self) -> f64 {
        PHASES
            .into_iter()
            .filter(|phase| phase.local())
            .map(|phase| self.phase(phase).gpu_ms)
            .sum()
    }

    /// The record of the pass: `key=value` fields, a phase as `device ms/host ms/marks`.
    pub fn line(&self) -> String {
        let mut line = format!(
            "{PASS_TAG} layers={}..{} rank={} pass={} rows={} batch={} past={} unix_ms={} gpu_ms={:.3} host_ms={:.3} lead={:.3}/{:.3} free_mib={}/{} mla_steps={}",
            self.layers.start,
            self.layers.end,
            self.rank,
            self.pass,
            self.shape.rows,
            self.shape.batch,
            self.shape.past,
            self.unix_ms,
            self.gpu_ms(),
            self.host_ms(),
            self.lead.gpu_ms,
            self.lead.host_ms,
            self.free_begin_mib,
            self.free_min_mib,
            self.mla_steps
        );
        for phase in PHASES {
            let time = self.phase(phase);
            if time.marks > 0 {
                let _ = write!(
                    line,
                    " {}={:.3}/{:.3}/{}",
                    phase.label(),
                    time.gpu_ms,
                    time.host_ms,
                    time.marks
                );
            }
        }
        line
    }
}

fn number<T: FromStr>(key: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("probe field `{key}` has an unreadable value `{value}`"))
}

fn pair<'a>(key: &str, value: &'a str, separator: &str) -> Result<(&'a str, &'a str), String> {
    value
        .split_once(separator)
        .ok_or_else(|| format!("probe field `{key}` is not two values around `{separator}`"))
}

impl FromStr for PassSample {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, Self::Err> {
        let mut fields = line.split_whitespace();
        if fields.next() != Some(PASS_TAG) {
            return Err(format!("not a {PASS_TAG} record"));
        }
        let mut sample = Self::new(0..0, 0, 0, PassShape::default());
        for field in fields {
            let (key, value) = field
                .split_once('=')
                .ok_or_else(|| format!("probe field `{field}` is not KEY=VALUE"))?;
            match key {
                "layers" => {
                    let (start, end) = pair(key, value, "..")?;
                    sample.layers = number(key, start)?..number(key, end)?;
                }
                "rank" => sample.rank = number(key, value)?,
                "pass" => sample.pass = number(key, value)?,
                "rows" => sample.shape.rows = number(key, value)?,
                "batch" => sample.shape.batch = number(key, value)?,
                "past" => sample.shape.past = number(key, value)?,
                "unix_ms" => sample.unix_ms = number(key, value)?,
                // Sums of the phase fields, written for readers only.
                "gpu_ms" | "host_ms" => {}
                "lead" => {
                    let (gpu, host) = pair(key, value, "/")?;
                    sample.lead.gpu_ms = number(key, gpu)?;
                    sample.lead.host_ms = number(key, host)?;
                }
                "free_mib" => {
                    let (begin, min) = pair(key, value, "/")?;
                    sample.free_begin_mib = number(key, begin)?;
                    sample.free_min_mib = number(key, min)?;
                }
                "mla_steps" => sample.mla_steps = number(key, value)?,
                label => {
                    let phase: Phase = label.parse()?;
                    let (gpu, rest) = pair(key, value, "/")?;
                    let (host, marks) = pair(key, rest, "/")?;
                    sample.phases[phase.index()] = PhaseTime {
                        gpu_ms: number(key, gpu)?,
                        host_ms: number(key, host)?,
                        marks: number(key, marks)?,
                    };
                }
            }
        }
        Ok(sample)
    }
}

#[cfg(feature = "v100")]
mod device {
    use candle_core::{
        cuda_backend::cudarc::driver::{sys::CUevent_flags, CudaEvent},
        Device,
    };

    const MIB: usize = 1 << 20;

    /// The compute stream of the calling rank and the memory of its device.
    pub(super) struct DeviceClock {
        device: Device,
    }

    impl DeviceClock {
        pub(super) fn new(device: &Device) -> Self {
            Self {
                device: device.clone(),
            }
        }

        // Re-record a pooled event when available to avoid ~500 cuEventCreate/Destroy calls per chunk.
        pub(super) fn event(&self, pool: &mut Vec<CudaEvent>) -> Result<CudaEvent, String> {
            let stream = self
                .device
                .as_cuda_device()
                .map_err(|error| error.to_string())?
                .cuda_stream();
            if let Some(ev) = pool.pop() {
                ev.record(&stream).map_err(|error| error.to_string())?;
                return Ok(ev);
            }
            stream
                .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(|error| error.to_string())
        }

        pub(super) fn free_mib(&self) -> Result<u32, String> {
            let (free, _total) = self
                .device
                .as_cuda_device()
                .map_err(|error| error.to_string())?
                .cuda_stream()
                .context()
                .mem_get_info()
                .map_err(|error| error.to_string())?;
            Ok((free / MIB) as u32)
        }
    }
}

// A point of a pass on the host clock and, with a device, at the end of what its stream held then.
struct Stamp {
    host: Instant,
    #[cfg(feature = "v100")]
    event: Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>,
}

impl Stamp {
    // Whether the device has reached the stamp; reading its time before would block.
    fn reached(&self) -> bool {
        #[cfg(feature = "v100")]
        if let Some(event) = &self.event {
            // an event that fails its query is read at once, where the failure is reported
            return event.try_is_complete().unwrap_or(true);
        }
        true
    }
}

struct OpenPass {
    sample: PassSample,
    begin: Stamp,
    marks: Vec<(Phase, Stamp)>,
}

impl OpenPass {
    fn end(&self) -> &Stamp {
        self.marks.last().map_or(&self.begin, |(_, stamp)| stamp)
    }
}

#[derive(Default)]
struct ProbeState {
    passes: u64,
    open: Option<OpenPass>,
    // Passes whose marks the device may not have reached yet, oldest first.
    closed: VecDeque<OpenPass>,
    // The last stamp of the newest resolved pass, from which the next pass's lead is measured.
    tail: Option<Stamp>,
    #[cfg(feature = "v100")]
    event_pool: Vec<candle_core::cuda_backend::cudarc::driver::CudaEvent>,
    ready: VecDeque<PassSample>,
    error: Option<String>,
    #[cfg(test)]
    free_queries: u64,
}

impl ProbeState {
    fn recycle_stamp(&mut self, stamp: Stamp) {
        #[cfg(feature = "v100")]
        if let Some(ev) = stamp.event {
            if self.event_pool.len() < EVENT_POOL_CAP {
                self.event_pool.push(ev);
            }
        }
        #[cfg(not(feature = "v100"))]
        let _ = stamp;
    }
}

/// The probe of one rank's stage. `begin` opens a pass and closes the one before; marks outside a pass are ignored,
/// so decode steps cost one check.
pub struct PassProbe {
    layers: Range<usize>,
    rank: usize,
    #[cfg(feature = "v100")]
    device: Option<device::DeviceClock>,
    state: Mutex<ProbeState>,
}

impl PassProbe {
    /// A probe on the host clock alone, whose device times repeat the host times.
    pub fn on_host(layers: Range<usize>, rank: usize) -> Self {
        Self {
            layers,
            rank,
            #[cfg(feature = "v100")]
            device: None,
            state: Mutex::default(),
        }
    }

    /// A probe of the calling rank's compute stream on `device`. Every call must come from that rank's thread, whose
    /// stream the events are recorded on, and none while the stream is being captured into a graph.
    #[cfg(feature = "v100")]
    pub fn on_device(layers: Range<usize>, rank: usize, device: &candle_core::Device) -> Self {
        Self {
            layers,
            rank,
            device: Some(device::DeviceClock::new(device)),
            state: Mutex::default(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, ProbeState> {
        self.state.lock().expect("the probe lock is never poisoned")
    }

    fn stamp(&self, state: &mut ProbeState) -> Stamp {
        #[cfg(not(feature = "v100"))]
        let _ = state;
        Stamp {
            host: Instant::now(),
            #[cfg(feature = "v100")]
            event: self.device.as_ref().and_then(|clock| {
                clock
                    .event(&mut state.event_pool)
                    .map_err(|failure| state.error.get_or_insert(failure).clone())
                    .ok()
            }),
        }
    }

    fn free_mib(&self, state: &mut ProbeState) -> u32 {
        #[cfg(test)]
        {
            state.free_queries += 1;
        }
        #[cfg(not(feature = "v100"))]
        let _ = state;
        #[cfg(feature = "v100")]
        if let Some(clock) = &self.device {
            return clock.free_mib().unwrap_or_else(|failure| {
                state.error.get_or_insert(failure);
                0
            });
        }
        0
    }

    // Milliseconds from `from` to `to` on the device and on the host; blocks until the device reached both.
    fn elapsed(&self, from: &Stamp, to: &Stamp, error: &mut Option<String>) -> (f64, f64) {
        let _ = &error;
        let host_ms = to.host.duration_since(from.host).as_secs_f64() * MS_PER_S;
        #[cfg(feature = "v100")]
        if let (Some(begin), Some(end)) = (&from.event, &to.event) {
            match begin.elapsed_ms(end) {
                Ok(gpu_ms) => return (f64::from(gpu_ms), host_ms),
                Err(failure) => {
                    error.get_or_insert(failure.to_string());
                }
            }
        }
        (host_ms, host_ms)
    }

    /// Ends the open pass at its last mark, so that marks made from here on belong to no pass.
    pub fn close(&self) {
        let mut state = self.state();
        if let Some(mut open) = state.open.take() {
            let end_free = self.free_mib(&mut state);
            open.sample.free_min_mib = open.sample.free_min_mib.min(end_free);
            state.closed.push_back(open);
        }
    }

    /// Opens the next pass; the pass before it ends at its last mark.
    pub fn begin(&self, shape: PassShape) {
        let mut state = self.state();
        let state = &mut *state;
        // Share one cuMemGetInfo across consecutive pass end/begin boundaries instead of polling per block.
        let free_now = self.free_mib(state);
        if let Some(mut prev) = state.open.take() {
            prev.sample.free_min_mib = prev.sample.free_min_mib.min(free_now);
            state.closed.push_back(prev);
        }
        let mut sample = PassSample::new(self.layers.clone(), self.rank, state.passes, shape);
        state.passes += 1;
        sample.unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as u64);
        sample.free_begin_mib = free_now;
        sample.free_min_mib = free_now;
        let begin = self.stamp(state);
        state.open = Some(OpenPass {
            sample,
            begin,
            marks: Vec::new(),
        });
    }

    fn resolve(&self, pass: OpenPass, state: &mut ProbeState) {
        let OpenPass {
            mut sample,
            begin,
            mut marks,
        } = pass;
        if let Some(tail) = &state.tail {
            let (gpu_ms, host_ms) = self.elapsed(tail, &begin, &mut state.error);
            sample.lead.add(gpu_ms, host_ms);
        }
        let offsets: Vec<Mark> = marks
            .iter()
            .map(|(phase, stamp)| {
                let (gpu_ms, host_ms) = self.elapsed(&begin, stamp, &mut state.error);
                Mark {
                    phase: *phase,
                    gpu_ms,
                    host_ms,
                }
            })
            .collect();
        sample.fold(&offsets);
        if let Some(old_tail) = state.tail.take() {
            state.recycle_stamp(old_tail);
        }
        let new_tail = match marks.pop() {
            Some((_, last)) => {
                state.recycle_stamp(begin);
                for (_, stamp) in marks {
                    state.recycle_stamp(stamp);
                }
                last
            }
            None => begin,
        };
        state.tail = Some(new_tail);
        if state.ready.len() == READY_CAP {
            state.ready.pop_front();
        }
        state.ready.push_back(sample);
    }

    /// Resolves the closed passes the device has finished, without waiting, and shows each to `emit` once.
    pub fn resolve_ready(&self, mut emit: impl FnMut(&PassSample)) {
        let mut state = self.state();
        let state = &mut *state;
        while state
            .closed
            .front()
            .is_some_and(|pass| pass.end().reached())
        {
            let pass = state.closed.pop_front().expect("checked to be there");
            self.resolve(pass, state);
            emit(state.ready.back().expect("just pushed"));
        }
    }

    /// Closes the open pass, waits for the device to reach every mark and hands over the passes not drained yet.
    /// The first failure of a stamp since the last drain comes back instead.
    pub fn drain(&self) -> Result<Vec<PassSample>, String> {
        self.close();
        let mut state = self.state();
        let state = &mut *state;
        while let Some(pass) = state.closed.pop_front() {
            self.resolve(pass, state);
        }
        if let Some(tail) = state.tail.take() {
            state.recycle_stamp(tail);
        }
        let samples = state.ready.drain(..).collect();
        match state.error.take() {
            Some(error) => Err(error),
            None => Ok(samples),
        }
    }

    /// `phase` ended here in the open pass; without one the call does nothing.
    pub fn mark(&self, phase: Phase) {
        let mut state = self.state();
        if state.open.is_none() {
            return;
        }
        let stamp = self.stamp(&mut state);
        if let Some(open) = &mut state.open {
            open.marks.push((phase, stamp));
        }
    }

    /// An MLA layer ran the open pass's rows in `steps` steps.
    pub fn mla_steps(&self, steps: u32) {
        if let Some(open) = &mut self.state().open {
            open.sample.mla_steps += steps;
        }
    }
}

impl PhaseSink for PassProbe {
    fn mark(&self, phase: Phase) {
        PassProbe::mark(self, phase);
    }

    fn mla_steps(&self, steps: u32) {
        PassProbe::mla_steps(self, steps);
    }
}

/// The passes of one rank summed.
#[derive(Clone, Debug, PartialEq)]
pub struct RankTotals {
    pub layers: Range<usize>,
    pub rank: usize,
    pub passes: usize,
    pub rows: usize,
    pub lead: PhaseTime,
    pub phases: [PhaseTime; Phase::COUNT],
    pub free_min_mib: u32,
    pub mla_steps: u64,
}

impl RankTotals {
    pub fn gpu_ms(&self) -> f64 {
        self.phases.iter().map(|phase| phase.gpu_ms).sum()
    }

    pub fn host_ms(&self) -> f64 {
        self.phases.iter().map(|phase| phase.host_ms).sum()
    }
}

/// One total per stage and rank, by first layer and then rank.
pub fn rank_totals(samples: &[PassSample]) -> Vec<RankTotals> {
    let mut totals: Vec<RankTotals> = Vec::new();
    for sample in samples {
        let at = match totals
            .iter()
            .position(|total| total.layers == sample.layers && total.rank == sample.rank)
        {
            Some(at) => at,
            None => {
                totals.push(RankTotals {
                    layers: sample.layers.clone(),
                    rank: sample.rank,
                    passes: 0,
                    rows: 0,
                    lead: PhaseTime::default(),
                    phases: [PhaseTime::default(); Phase::COUNT],
                    free_min_mib: u32::MAX,
                    mla_steps: 0,
                });
                totals.len() - 1
            }
        };
        let total = &mut totals[at];
        total.passes += 1;
        total.rows += sample.shape.rows;
        total.lead.merge(&sample.lead);
        for (sum, phase) in total.phases.iter_mut().zip(&sample.phases) {
            sum.merge(phase);
        }
        total.free_min_mib = total.free_min_mib.min(sample.free_min_mib);
        total.mla_steps += u64::from(sample.mla_steps);
    }
    totals.sort_by_key(|total| (total.layers.start, total.rank));
    totals
}

/// How the ranks of one stage differ in a phase, from their totals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSkew {
    pub phase: Phase,
    pub ranks: usize,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub slowest: usize,
    pub fastest: usize,
    /// Mean host time the ranks spent queueing the phase.
    pub host_ms: f64,
}

impl PhaseSkew {
    /// The gap between the slowest and the fastest rank as a share of the mean.
    pub fn spread_pct(&self) -> f64 {
        if self.mean_ms > 0.0 {
            100.0 * (self.max_ms - self.min_ms) / self.mean_ms
        } else {
            0.0
        }
    }
}

/// The skew of every phase the ranks marked; `totals` are the ranks of one stage.
pub fn phase_skews(totals: &[RankTotals]) -> Vec<PhaseSkew> {
    PHASES
        .into_iter()
        .filter_map(|phase| {
            let times: Vec<(usize, &PhaseTime)> = totals
                .iter()
                .map(|total| (total.rank, &total.phases[phase.index()]))
                .filter(|(_, time)| time.marks > 0)
                .collect();
            let (slowest, max) = times
                .iter()
                .max_by(|a, b| a.1.gpu_ms.total_cmp(&b.1.gpu_ms))?;
            let (fastest, min) = times
                .iter()
                .min_by(|a, b| a.1.gpu_ms.total_cmp(&b.1.gpu_ms))?;
            let ranks = times.len() as f64;
            Some(PhaseSkew {
                phase,
                ranks: times.len(),
                mean_ms: times.iter().map(|(_, time)| time.gpu_ms).sum::<f64>() / ranks,
                min_ms: min.gpu_ms,
                max_ms: max.gpu_ms,
                slowest: *slowest,
                fastest: *fastest,
                host_ms: times.iter().map(|(_, time)| time.host_ms).sum::<f64>() / ranks,
            })
        })
        .collect()
}

/// For every pass that more than one rank recorded, the rank that took longest in the phases a rank runs alone;
/// the passes each rank lost, by rank. One rank losing most of them is slow, an even spread is noise.
pub fn stragglers(samples: &[PassSample]) -> Vec<(usize, usize)> {
    let mut passes: Vec<u64> = samples.iter().map(|sample| sample.pass).collect();
    passes.sort_unstable();
    passes.dedup();
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for pass in passes {
        let of_pass: Vec<&PassSample> = samples.iter().filter(|s| s.pass == pass).collect();
        if of_pass.len() < 2 {
            continue;
        }
        let slowest = of_pass
            .iter()
            .max_by(|a, b| a.local_gpu_ms().total_cmp(&b.local_gpu_ms()))
            .expect("at least two ranks")
            .rank;
        match counts.iter_mut().find(|(rank, _)| *rank == slowest) {
            Some((_, count)) => *count += 1,
            None => counts.push((slowest, 1)),
        }
    }
    counts.sort_unstable();
    counts
}

/// Least-squares growth of a phase's device time per row with the tokens a sequence held before the pass, in
/// microseconds per row per 1024 tokens. `None` when the passes do not differ in context.
pub fn context_slope(samples: &[PassSample], phase: Phase) -> Option<f64> {
    let points: Vec<(f64, f64)> = samples
        .iter()
        .filter(|sample| sample.shape.rows > 0 && sample.phase(phase).marks > 0)
        .map(|sample| {
            (
                sample.shape.past as f64 / TOKENS_PER_K,
                sample.phase(phase).gpu_ms * US_PER_MS / sample.shape.rows as f64,
            )
        })
        .collect();
    let n = points.len() as f64;
    let mean_x = points.iter().map(|(x, _)| x).sum::<f64>() / n;
    let mean_y = points.iter().map(|(_, y)| y).sum::<f64>() / n;
    let spread: f64 = points.iter().map(|(x, _)| (x - mean_x).powi(2)).sum();
    (points.len() > 1 && spread > 0.0).then(|| {
        points
            .iter()
            .map(|(x, y)| (x - mean_x) * (y - mean_y))
            .sum::<f64>()
            / spread
    })
}

/// The summary of the passes of one stage's ranks under `label`: a line per rank, a line per phase and the stragglers.
pub fn skew_lines(label: &str, samples: &[PassSample]) -> Vec<String> {
    let totals = rank_totals(samples);
    let Some(first) = totals.first() else {
        return Vec::new();
    };
    let head = format!(
        "{SKEW_TAG} {label} layers={}..{}",
        first.layers.start, first.layers.end
    );
    let mut lines: Vec<String> = totals
        .iter()
        .map(|total| {
            format!(
                "{head} rank={} passes={} rows={} gpu_ms={:.1} host_ms={:.1} lead_ms={:.1}/{:.1} free_min_mib={} mla_steps={}",
                total.rank,
                total.passes,
                total.rows,
                total.gpu_ms(),
                total.host_ms(),
                total.lead.gpu_ms,
                total.lead.host_ms,
                total.free_min_mib,
                total.mla_steps
            )
        })
        .collect();
    for skew in phase_skews(&totals) {
        let slope = context_slope(samples, skew.phase)
            .map_or_else(|| "-".to_string(), |slope| format!("{slope:.4}"));
        lines.push(format!(
            "{head} phase={} ranks={} mean_ms={:.1} min_ms={:.1} max_ms={:.1} spread_pct={:.1} slowest={} fastest={} host_ms={:.1} slope_us_per_row_per_k={slope}",
            skew.phase.label(),
            skew.ranks,
            skew.mean_ms,
            skew.min_ms,
            skew.max_ms,
            skew.spread_pct(),
            skew.slowest,
            skew.fastest,
            skew.host_ms
        ));
    }
    let lost = stragglers(samples)
        .into_iter()
        .map(|(rank, count)| format!("{rank}:{count}"))
        .collect::<Vec<_>>()
        .join(",");
    lines.push(format!("{head} local_stragglers={lost}"));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAGE0: Range<usize> = 0..24;

    fn shape(rows: usize, past: usize) -> PassShape {
        PassShape {
            rows,
            batch: 1,
            past,
        }
    }

    // A pass in which every local phase took `local_ms` and the MoE block `moe_ms`.
    fn sample(rank: usize, pass: u64, past: usize, local_ms: f64, moe_ms: f64) -> PassSample {
        let mut sample = PassSample::new(STAGE0, rank, pass, shape(4096, past));
        sample.fold(&[
            Mark {
                phase: Phase::Embed,
                gpu_ms: local_ms,
                host_ms: 0.25,
            },
            Mark {
                phase: Phase::Mix,
                gpu_ms: 2.0 * local_ms,
                host_ms: 0.5,
            },
            Mark {
                phase: Phase::Moe,
                gpu_ms: 2.0 * local_ms + moe_ms,
                host_ms: 0.75,
            },
        ]);
        sample.free_begin_mib = 2000;
        sample.free_min_mib = 1500 - rank as u32;
        sample
    }

    #[test]
    fn phase_labels_are_distinct_and_parse_back() {
        for (index, phase) in PHASES.into_iter().enumerate() {
            assert_eq!(phase.index(), index);
            assert_eq!(phase.label().parse::<Phase>(), Ok(phase));
            assert!(PHASES
                .into_iter()
                .all(|other| other == phase || other.label() != phase.label()));
        }
        assert!("attention".parse::<Phase>().is_err());
        assert!(Phase::Mix.local() && Phase::Embed.local());
        assert!(!Phase::Moe.local() && !Phase::Kda.local() && !Phase::Send.local());
    }

    #[test]
    fn a_phase_takes_the_time_since_the_mark_before_it() {
        let mut sample = PassSample::new(STAGE0, 2, 7, shape(4096, 65_536));
        sample.fold(&[
            Mark {
                phase: Phase::Embed,
                gpu_ms: 16.0,
                host_ms: 0.5,
            },
            Mark {
                phase: Phase::Mix,
                gpu_ms: 17.5,
                host_ms: 0.75,
            },
            Mark {
                phase: Phase::Kda,
                gpu_ms: 23.0,
                host_ms: 1.0,
            },
            Mark {
                phase: Phase::Mix,
                gpu_ms: 25.0,
                host_ms: 1.5,
            },
        ]);
        assert_eq!(
            *sample.phase(Phase::Embed),
            PhaseTime {
                gpu_ms: 16.0,
                host_ms: 0.5,
                marks: 1
            }
        );
        assert_eq!(
            *sample.phase(Phase::Mix),
            PhaseTime {
                gpu_ms: 3.5,
                host_ms: 0.75,
                marks: 2
            }
        );
        assert_eq!(sample.phase(Phase::Kda).gpu_ms, 5.5);
        assert_eq!(sample.phase(Phase::Moe).marks, 0);
        assert_eq!(sample.gpu_ms(), 25.0);
        assert_eq!(sample.host_ms(), 1.5);
        assert_eq!(sample.local_gpu_ms(), 19.5);
    }

    #[test]
    fn a_record_reads_back_as_the_pass_it_was_written_from() {
        let mut written = sample(3, 41, 131_072, 1.5, 12.25);
        written.unix_ms = 1_794_000_000_123;
        written.lead = PhaseTime {
            gpu_ms: 20.5,
            host_ms: 0.125,
            marks: 0,
        };
        written.mla_steps = 48;
        let line = written.line();
        assert!(
            line.starts_with("PPPASS layers=0..24 rank=3 pass=41 rows=4096 batch=1 past=131072 ")
        );
        assert!(line.contains(" gpu_ms=15.250 host_ms=0.750 lead=20.500/0.125 free_mib=2000/1497 "));
        assert!(
            line.contains(" mla_steps=48 embed=1.500/0.250/1 mix=1.500/0.250/1 moe=12.250/0.250/1")
        );
        assert!(!line.contains("kda="));
        assert_eq!(line.parse::<PassSample>(), Ok(written));
    }

    #[test]
    fn unreadable_records_are_named() {
        assert_eq!(
            "PPREQ rank=1".parse::<PassSample>(),
            Err("not a PPPASS record".to_string())
        );
        assert_eq!(
            "PPPASS rank".parse::<PassSample>(),
            Err("probe field `rank` is not KEY=VALUE".to_string())
        );
        assert_eq!(
            "PPPASS rank=two".parse::<PassSample>(),
            Err("probe field `rank` has an unreadable value `two`".to_string())
        );
        assert_eq!(
            "PPPASS attention=1/2/3".parse::<PassSample>(),
            Err("unknown probe phase `attention`".to_string())
        );
        assert_eq!(
            "PPPASS mix=1.0/2".parse::<PassSample>(),
            Err("probe field `mix` is not two values around `/`".to_string())
        );
        assert!("PPPASS layers=0-24".parse::<PassSample>().is_err());
    }

    #[test]
    fn a_probe_numbers_its_passes_and_ignores_marks_outside_them() {
        let probe = PassProbe::on_host(STAGE0, 1);
        probe.mark(Phase::Send);
        probe.mla_steps(3);
        assert_eq!(probe.drain(), Ok(Vec::new()));

        probe.begin(shape(4096, 0));
        for phase in [Phase::Embed, Phase::Mix, Phase::Kda, Phase::Mix, Phase::Moe] {
            probe.mark(phase);
        }
        probe.mla_steps(2);
        probe.mla_steps(5);
        probe.begin(shape(2048, 4096));
        probe.mark(Phase::Embed);
        probe.mark(Phase::Send);
        let samples = probe.drain().unwrap();
        assert_eq!(samples.len(), 2);
        let (first, second) = (&samples[0], &samples[1]);
        assert_eq!((first.pass, second.pass), (0, 1));
        assert_eq!((first.rank, first.layers.clone()), (1, STAGE0));
        assert_eq!(first.shape, shape(4096, 0));
        assert_eq!(second.shape, shape(2048, 4096));
        assert_eq!(first.phase(Phase::Mix).marks, 2);
        assert_eq!(first.phase(Phase::Moe).marks, 1);
        assert_eq!(first.phase(Phase::Send).marks, 0);
        assert_eq!(second.phase(Phase::Send).marks, 1);
        assert_eq!((first.mla_steps, second.mla_steps), (7, 0));
        assert_eq!(first.lead.marks, 0);
        assert_eq!(second.lead.marks, 1);
        assert!(first.unix_ms > 0);
        for sample in &samples {
            assert!(sample.gpu_ms() >= 0.0 && sample.host_ms() >= 0.0);
            assert!(sample
                .phases
                .iter()
                .all(|phase| phase.gpu_ms >= 0.0 && phase.host_ms >= 0.0));
        }

        // A drained probe starts over: the next pass has no pass before it to lead from, but keeps counting.
        probe.begin(shape(1024, 8192));
        probe.mark(Phase::Embed);
        let later = probe.drain().unwrap();
        assert_eq!(later.len(), 1);
        assert_eq!((later[0].pass, later[0].lead.marks), (2, 0));
        assert_eq!(probe.drain(), Ok(Vec::new()));
    }

    #[test]
    fn closed_passes_are_shown_once_and_stay_for_the_drain() {
        let probe = PassProbe::on_host(STAGE0, 0);
        let mut shown = Vec::new();
        probe.begin(shape(4096, 0));
        probe.mark(Phase::Embed);
        probe.resolve_ready(|sample| shown.push(sample.pass));
        assert!(shown.is_empty(), "an open pass is not shown");
        probe.begin(shape(4096, 4096));
        probe.resolve_ready(|sample| shown.push(sample.pass));
        probe.resolve_ready(|sample| shown.push(sample.pass));
        assert_eq!(shown, vec![0]);
        probe.begin(shape(4096, 8192));
        probe.resolve_ready(|sample| shown.push(sample.pass));
        assert_eq!(shown, vec![0, 1]);
        let passes: Vec<u64> = probe.drain().unwrap().iter().map(|s| s.pass).collect();
        assert_eq!(passes, vec![0, 1, 2]);
    }

    #[test]
    fn a_probe_keeps_the_newest_passes_when_nobody_drains_it() {
        let probe = PassProbe::on_host(STAGE0, 0);
        for pass in 0..READY_CAP + 3 {
            probe.begin(shape(1024, 1024 * pass));
            probe.resolve_ready(|_| {});
        }
        let samples = probe.drain().unwrap();
        assert_eq!(samples.len(), READY_CAP);
        assert_eq!(samples[0].pass, 3);
        assert_eq!(samples[READY_CAP - 1].pass, (READY_CAP + 2) as u64);
    }

    #[test]
    fn totals_add_up_per_rank_and_keep_the_least_free_memory() {
        let samples = vec![
            sample(1, 0, 0, 2.0, 10.0),
            sample(0, 0, 0, 1.0, 11.0),
            sample(0, 1, 4096, 1.0, 13.0),
            sample(1, 1, 4096, 2.0, 12.0),
        ];
        let totals = rank_totals(&samples);
        assert_eq!(totals.len(), 2);
        assert_eq!((totals[0].rank, totals[1].rank), (0, 1));
        assert_eq!((totals[0].passes, totals[0].rows), (2, 8192));
        assert_eq!(totals[0].phases[Phase::Moe.index()].gpu_ms, 24.0);
        assert_eq!(totals[0].phases[Phase::Mix.index()].marks, 2);
        assert_eq!(totals[1].phases[Phase::Embed.index()].gpu_ms, 4.0);
        assert_eq!(
            (totals[0].free_min_mib, totals[1].free_min_mib),
            (1500, 1499)
        );
        assert_eq!(totals[0].gpu_ms(), 28.0);
        assert_eq!(totals[1].host_ms(), 1.5);
        assert!(rank_totals(&[]).is_empty());
    }

    #[test]
    fn skew_names_the_slowest_and_the_fastest_rank_of_a_phase() {
        let samples: Vec<PassSample> = (0..4)
            .map(|rank| sample(rank, 0, 0, [1.0, 1.5, 1.0, 1.25][rank], 10.0))
            .collect();
        let skews = phase_skews(&rank_totals(&samples));
        let labels: Vec<&str> = skews.iter().map(|skew| skew.phase.label()).collect();
        assert_eq!(labels, vec!["embed", "mix", "moe"]);
        let mix = skews[1];
        assert_eq!((mix.ranks, mix.slowest), (4, 1));
        assert!(mix.fastest == 0 || mix.fastest == 2);
        assert_eq!((mix.min_ms, mix.max_ms, mix.mean_ms), (1.0, 1.5, 1.1875));
        assert!((mix.spread_pct() - 100.0 * 0.5 / 1.1875).abs() < 1e-9);
        assert_eq!(mix.host_ms, 0.25);
        assert_eq!(skews[2].spread_pct(), 0.0);
        assert!(phase_skews(&[]).is_empty());
    }

    #[test]
    fn stragglers_count_the_passes_each_rank_was_last_in_its_own_work() {
        let mut samples = Vec::new();
        for pass in 0..10u64 {
            for rank in 0..4 {
                let local = if rank == 3 && pass != 4 { 2.0 } else { 1.0 };
                let local = if rank == 1 && pass == 4 { 3.0 } else { local };
                samples.push(sample(rank, pass, 0, local, 10.0));
            }
        }
        // A pass only one rank recorded says nothing about skew.
        samples.push(sample(2, 10, 0, 9.0, 10.0));
        assert_eq!(stragglers(&samples), vec![(1, 1), (3, 9)]);
        assert!(stragglers(&samples[..1]).is_empty());
    }

    #[test]
    fn the_context_slope_is_the_growth_per_row_per_k_of_context() {
        // 4096 rows, MoE flat at 8 ms, the local phases growing 0.5 us per row per K: 2.048 ms per K.
        let samples: Vec<PassSample> = (0..8)
            .map(|pass| {
                let past = 4096 * pass as usize;
                let k = past as f64 / 1024.0;
                sample(0, pass, past, 1.0 + 0.5 * k * 4096.0 / 1000.0, 8.0)
            })
            .collect();
        let slope = context_slope(&samples, Phase::Mix).unwrap();
        assert!((slope - 0.5).abs() < 1e-9, "{slope}");
        assert!(context_slope(&samples, Phase::Moe).unwrap().abs() < 1e-9);
        assert_eq!(context_slope(&samples, Phase::Kda), None);
        assert_eq!(context_slope(&samples[..1], Phase::Mix), None);
        let flat: Vec<PassSample> = (0..3).map(|pass| sample(0, pass, 4096, 1.0, 8.0)).collect();
        assert_eq!(context_slope(&flat, Phase::Mix), None);
    }

    #[test]
    fn the_summary_has_a_line_per_rank_per_phase_and_the_stragglers() {
        let samples: Vec<PassSample> = (0..2u64)
            .flat_map(|pass| {
                (0..4).map(move |rank| {
                    sample(rank, pass, 4096 * pass as usize, 1.0 + rank as f64, 10.0)
                })
            })
            .collect();
        let lines = skew_lines("S0 4x8192", &samples);
        assert_eq!(lines.len(), 4 + 3 + 1);
        assert!(lines
            .iter()
            .all(|line| line.starts_with("PPSKEW S0 4x8192 layers=0..24 ")));
        assert!(lines[0].contains(" rank=0 passes=2 rows=8192 gpu_ms=24.0 host_ms=1.5 "));
        assert!(lines[0].contains(" free_min_mib=1500 mla_steps=0"));
        assert!(lines[5].contains(" phase=mix ranks=4 mean_ms=5.0 min_ms=2.0 max_ms=8.0 spread_pct=120.0 slowest=3 fastest=0 "));
        assert!(lines[6].contains(" phase=moe ") && lines[6].contains(" spread_pct=0.0 "));
        assert_eq!(
            lines[7],
            "PPSKEW S0 4x8192 layers=0..24 local_stragglers=3:2"
        );
        assert!(skew_lines("S0", &[]).is_empty());
    }

    #[test]
    fn free_memory_is_queried_only_at_pass_boundaries_not_per_block_mark() {
        let probe = PassProbe::on_host(STAGE0, 0);
        probe.begin(shape(8192, 0));
        assert_eq!(probe.state().free_queries, 1);
        for _ in 0..45 {
            probe.mark(Phase::Kda);
            probe.mark(Phase::Mla);
            probe.mark(Phase::Dense);
            probe.mark(Phase::Moe);
        }
        assert_eq!(probe.state().free_queries, 1);
        probe.begin(shape(8192, 8192));
        assert_eq!(probe.state().free_queries, 2);
        probe.mark(Phase::Moe);
        assert_eq!(probe.state().free_queries, 2);
        probe.close();
        assert_eq!(probe.state().free_queries, 3);
        let samples = probe.drain().unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(probe.state().free_queries, 3);
    }
}
