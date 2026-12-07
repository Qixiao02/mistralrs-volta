//! Speculative decoding on the GLM-5.3 pipeline: the verify round of one sequence and its drafts.
//!
//! A round starts with `p` committed tokens and the newest emitted token `t_last`, not yet in the cache. The rows
//! `[t_last, d_1..d_k]` run as one pass; row i's greedy id `g_i` predicts position `p + i + 1`. The round accepts the
//! longest prefix with `d_j == g_{j-1}`, emits `g_0..g_m` and keeps `m + 1` rows in every cache.

use std::{fmt, str::FromStr};

/// Most rows (the last committed token plus its drafts) of one verify pass.
pub const MAX_VERIFY_ROWS: usize = 8;
/// Most drafts of one round.
pub const MAX_BLOCK: usize = MAX_VERIFY_ROWS - 1;
// Rounds of one `mean:` cycle; large enough that every mean on a 0.01 grid is hit exactly for k up to 7.
const MEAN_CYCLE_ROUNDS: usize = 100;
const MEAN_BISECT_STEPS: usize = 64;
pub const GRAPH_CAPTURE_OOM_COOLDOWN_STEPS: u32 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GraphCaptureCooldown {
    remaining: u32,
}

impl GraphCaptureCooldown {
    pub(crate) fn note_oom(&mut self) {
        self.remaining = GRAPH_CAPTURE_OOM_COOLDOWN_STEPS;
    }

    pub(crate) fn tick(&mut self) -> bool {
        if self.remaining > 0 {
            self.remaining -= 1;
            return true;
        }
        false
    }

    pub(crate) fn reset(&mut self) {
        self.remaining = 0;
    }
}

/// How a round decides which drafts it keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcceptRule {
    /// A draft is kept while it equals the argmax of the row before it.
    #[default]
    Greedy,
}

impl FromStr for AcceptRule {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "greedy" => Ok(Self::Greedy),
            other => Err(format!("accept rule {other:?} must be greedy")),
        }
    }
}

/// The block size `k` of a speculative run (`k` drafts, `k + 1` rows per pass) and its accept rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecConfig {
    block: usize,
    rule: AcceptRule,
}

impl SpecConfig {
    pub fn new(block: usize, rule: AcceptRule) -> Result<Self, String> {
        if !(1..=MAX_BLOCK).contains(&block) {
            return Err(format!("block size {block} is outside 1..={MAX_BLOCK}"));
        }
        Ok(Self { block, rule })
    }

    pub fn block(&self) -> usize {
        self.block
    }

    pub fn rows(&self) -> usize {
        self.block + 1
    }

    pub fn rule(&self) -> AcceptRule {
        self.rule
    }
}

impl FromStr for SpecConfig {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let block = raw
            .trim()
            .parse()
            .map_err(|_| format!("block size {raw:?} is not a number"))?;
        Self::new(block, AcceptRule::Greedy)
    }
}

/// Accepted drafts of a greedy round: the longest prefix of `drafts` where `drafts[j] == argmax_rows[j]`. `argmax_rows`
/// holds one id per row, so it is one longer than `drafts`.
pub fn accept_prefix(drafts: &[u32], argmax_rows: &[u32]) -> usize {
    drafts
        .iter()
        .zip(argmax_rows)
        .take_while(|(d, g)| d == g)
        .count()
}

/// How oracle drafts are spoiled: the number of true drafts each round starts with.
#[derive(Clone, Debug, PartialEq)]
pub enum Corruption {
    /// Every draft is the true token.
    None,
    /// Exactly this many true drafts per round.
    Fixed(usize),
    /// True drafts per round, repeating.
    Cycle(Vec<usize>),
    /// A deterministic cycle whose mean acceptance length (accepted drafts plus the bonus) is this value.
    Mean(f64),
}

impl FromStr for Corruption {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let raw = raw.trim();
        let bad = || format!("corruption {raw:?} must be none, fixed:M, cycle:M1,M2,.. or mean:A");
        if raw == "none" {
            return Ok(Self::None);
        }
        let (kind, value) = raw.split_once(':').ok_or_else(bad)?;
        match kind {
            "fixed" => Ok(Self::Fixed(value.parse().map_err(|_| bad())?)),
            "cycle" => {
                let targets = value
                    .split(',')
                    .map(|v| v.trim().parse().map_err(|_| bad()))
                    .collect::<Result<Vec<usize>, _>>()?;
                if targets.is_empty() {
                    return Err(bad());
                }
                Ok(Self::Cycle(targets))
            }
            "mean" => {
                let mean: f64 = value.parse().map_err(|_| bad())?;
                if !mean.is_finite() || mean < 1.0 {
                    return Err(bad());
                }
                Ok(Self::Mean(mean))
            }
            _ => Err(bad()),
        }
    }
}

impl fmt::Display for Corruption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::Fixed(m) => write!(f, "fixed:{m}"),
            Self::Cycle(t) => {
                let list = t.iter().map(usize::to_string).collect::<Vec<_>>();
                write!(f, "cycle:{}", list.join(","))
            }
            Self::Mean(a) => write!(f, "mean:{a}"),
        }
    }
}

impl Corruption {
    /// The cycle of true drafts per round for block size `block`.
    pub fn targets(&self, block: usize) -> Result<Vec<usize>, String> {
        let check = |targets: Vec<usize>| {
            if let Some(t) = targets.iter().find(|&&t| t > block) {
                return Err(format!("{self} asks for {t} true drafts of {block}"));
            }
            Ok(targets)
        };
        match self {
            Self::None => Ok(vec![block]),
            Self::Fixed(m) => check(vec![*m]),
            Self::Cycle(t) => check(t.clone()),
            Self::Mean(mean) => mean_cycle(*mean, block),
        }
    }
}

// Survival q^j of a truncated geometric: P(m >= j) = q^j for j = 1..=block, with E[m] = mean - 1.
fn survival_ratio(mean: f64, block: usize) -> f64 {
    let expected = |q: f64| (1..=block).map(|j| q.powi(j as i32)).sum::<f64>();
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..MEAN_BISECT_STEPS {
        let mid = 0.5 * (lo + hi);
        if expected(mid) < mean - 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn mean_cycle(mean: f64, block: usize) -> Result<Vec<usize>, String> {
    let most = (block + 1) as f64;
    if !(1.0..=most).contains(&mean) {
        return Err(format!(
            "mean acceptance length {mean} is outside 1..={most} for block {block}"
        ));
    }
    let q = survival_ratio(mean, block);
    let probs = (0..=block)
        .map(|m| {
            let at_least = q.powi(m as i32);
            if m == block {
                at_least
            } else {
                at_least - q.powi(m as i32 + 1)
            }
        })
        .collect::<Vec<_>>();
    let n = MEAN_CYCLE_ROUNDS;
    let ideal = probs.iter().map(|p| p * n as f64).collect::<Vec<_>>();
    let mut counts = ideal.iter().map(|v| v.floor() as usize).collect::<Vec<_>>();
    let mut order = (0..=block).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        let (ra, rb) = (ideal[a] - ideal[a].floor(), ideal[b] - ideal[b].floor());
        rb.total_cmp(&ra).then(a.cmp(&b))
    });
    let short = n - counts.iter().sum::<usize>();
    for &m in order.iter().take(short) {
        counts[m] += 1;
    }
    let goal = ((mean - 1.0) * n as f64).round() as usize;
    loop {
        let total = counts.iter().enumerate().map(|(m, c)| m * c).sum::<usize>();
        if total == goal {
            break;
        }
        if total < goal {
            let m = (0..block)
                .find(|&m| counts[m] > 0)
                .ok_or("mean cycle cannot grow")?;
            counts[m] -= 1;
            counts[m + 1] += 1;
        } else {
            let m = (1..=block)
                .rev()
                .find(|&m| counts[m] > 0)
                .ok_or("mean cycle cannot shrink")?;
            counts[m] -= 1;
            counts[m - 1] += 1;
        }
    }
    // Smooth weighted round robin spreads every target evenly over the cycle.
    let mut credit = vec![0i64; block + 1];
    let mut cycle = Vec::with_capacity(n);
    for _ in 0..n {
        for (c, &w) in credit.iter_mut().zip(&counts) {
            *c += w as i64;
        }
        let pick = (0..=block)
            .max_by(|&a, &b| credit[a].cmp(&credit[b]).then(b.cmp(&a)))
            .unwrap_or(0);
        credit[pick] -= n as i64;
        cycle.push(pick);
    }
    Ok(cycle)
}

/// Drafts taken from a recorded non-speculative greedy stream `s_0, s_1, ..`, spoiled per round by a [`Corruption`].
/// A round that starts after `n` emitted tokens drafts `d_j = s_{n + j - 1}`; the first spoiled draft is
/// `(s + 1) % vocab`, so it never equals the true token, and the drafts after it are the true tokens again.
#[derive(Clone, Debug)]
pub struct OracleDrafts {
    stream: Vec<u32>,
    vocab: u32,
    block: usize,
    targets: Vec<usize>,
    round: usize,
}

impl OracleDrafts {
    pub fn new(
        stream: Vec<u32>,
        vocab: u32,
        block: usize,
        corruption: &Corruption,
    ) -> Result<Self, String> {
        SpecConfig::new(block, AcceptRule::Greedy)?;
        Ok(Self {
            stream,
            vocab,
            block,
            targets: corruption.targets(block)?,
            round: 0,
        })
    }

    pub fn block(&self) -> usize {
        self.block
    }

    /// True drafts the next round starts with.
    pub fn next_target(&self) -> usize {
        self.targets[self.round % self.targets.len()]
    }

    /// The drafts of the round after `emitted` tokens; advances to the next round.
    pub fn drafts(&mut self, emitted: usize) -> Result<Vec<u32>, String> {
        if emitted == 0 || emitted + self.block > self.stream.len() {
            return Err(format!(
                "the recorded stream of {} tokens cannot draft {} tokens after {emitted}",
                self.stream.len(),
                self.block
            ));
        }
        let keep = self.next_target();
        self.round += 1;
        Ok((0..self.block)
            .map(|j| {
                let truth = self.stream[emitted + j];
                if j == keep {
                    (truth + 1) % self.vocab
                } else {
                    truth
                }
            })
            .collect())
    }
}

/// The tokens one speculative sequence emitted; the newest is the next round's `t_last`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTokens {
    emitted: Vec<u32>,
}

impl SpecTokens {
    /// After the prefill, which emitted `first`.
    pub fn new(first: u32) -> Self {
        Self {
            emitted: vec![first],
        }
    }

    pub fn emitted(&self) -> &[u32] {
        &self.emitted
    }

    pub fn len(&self) -> usize {
        self.emitted.len()
    }

    pub fn is_empty(&self) -> bool {
        self.emitted.is_empty()
    }

    /// The pass rows of a round: `[t_last, d_1..d_k]`.
    pub fn round_ids(&self, drafts: &[u32]) -> Vec<u32> {
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.extend(self.emitted.last());
        ids.extend_from_slice(drafts);
        ids
    }

    /// Accepts the round's drafts against its rows' greedy ids and emits `g_0..g_m`; returns `m`.
    pub fn accept(&mut self, drafts: &[u32], argmax_rows: &[u32]) -> Result<usize, String> {
        if argmax_rows.len() != drafts.len() + 1 {
            return Err(format!(
                "{} greedy ids for a round of {} drafts",
                argmax_rows.len(),
                drafts.len()
            ));
        }
        let m = accept_prefix(drafts, argmax_rows);
        self.emitted.extend_from_slice(&argmax_rows[..=m]);
        Ok(m)
    }
}

/// Acceptance of a speculative run: rounds by accepted drafts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecMetrics {
    accepted: Vec<usize>,
}

impl SpecMetrics {
    pub fn new(block: usize) -> Self {
        Self {
            accepted: vec![0; block + 1],
        }
    }

    pub fn record(&mut self, accepted: usize) {
        if accepted >= self.accepted.len() {
            self.accepted.resize(accepted + 1, 0);
        }
        self.accepted[accepted] += 1;
    }

    /// Rounds by accepted drafts, index = drafts.
    pub fn histogram(&self) -> &[usize] {
        &self.accepted
    }

    pub fn rounds(&self) -> usize {
        self.accepted.iter().sum()
    }

    /// Tokens emitted by the rounds, the bonus of each included.
    pub fn tokens(&self) -> usize {
        self.accepted
            .iter()
            .enumerate()
            .map(|(m, c)| (m + 1) * c)
            .sum()
    }

    /// Mean acceptance length (accepted drafts plus the bonus) per round.
    pub fn mean_length(&self) -> f64 {
        self.tokens() as f64 / self.rounds().max(1) as f64
    }
}

/// What the attention of a verify pass runs: the verify entry points with rollback, or the existing multi-token
/// (prefill) path, which cannot roll back and so only fits rounds that keep every row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyAttention {
    #[default]
    Verify,
    Prefill,
}

impl FromStr for VerifyAttention {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "verify" => Ok(Self::Verify),
            "prefill" => Ok(Self::Prefill),
            other => Err(format!(
                "verify attention {other:?} must be verify or prefill"
            )),
        }
    }
}

/// What the head stage's verify pass returns for its rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyHead {
    /// Every row's logits; the caller picks the ids.
    #[default]
    Logits,
    /// Every row's greedy id from the kernels of the single-token greedy head, so equal logits break ties as a
    /// single-token step does and no logits cross the ranks.
    Greedy,
}

impl VerifyHead {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Logits => "logits",
            Self::Greedy => "greedy",
        }
    }
}

impl FromStr for VerifyHead {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "logits" => Ok(Self::Logits),
            "greedy" => Ok(Self::Greedy),
            other => Err(format!("verify head {other:?} must be logits or greedy")),
        }
    }
}

/// Which per-layer path `Glm5NextModel::forward_stage_taps` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapPath {
    /// The multi-token prefill layers, eager.
    Prefill,
    /// The single-token decode layers, eager.
    Decode,
    /// The verify layers, eager.
    Verify,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TapHeadOut {
    None,
    #[default]
    Logits,
    Greedy,
}

#[cfg(feature = "v100")]
pub use driver::*;

#[cfg(feature = "v100")]
mod driver {
    //! The two-process round loop: both stages run the same rounds, the last stage picks the rows' greedy ids and
    //! returns them through the token ring, and both derive the accepted prefix from the same ids.

    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::Instant,
    };

    use anyhow::{bail, ensure, Context, Result};
    use candle_core::{
        cuda_backend::cudarc::driver::{
            sys::{self, CUevent_flags},
            CudaContext, CudaEvent,
        },
        DType, Device, Tensor, D,
    };
    use mistralrs_quant::distributed::AllGather;

    use super::{
        OracleDrafts, SpecMetrics, SpecTokens, VerifyAttention, VerifyHead, MAX_VERIFY_ROWS,
    };
    use crate::{
        cuda::qwen4_exp::dev_ptr,
        models::glm5_next::{
            config::Glm5NextKvFormat,
            model::{Glm5NextCache, Glm5NextModel},
            pp::{
                pipelined_chunk_plan, sampled_outcome, slice_rows, tokens_of, HandoffMode, PassMode,
            },
            stage::{Glm5NextStageIn, Glm5NextStageOut},
        },
        pipeline::cuda_graph::CudaGraphHandle,
        pipeline_parallel::{StageForward, StageRuntime},
        v100::{
            glm5_kda_verify::{KdaVerifyBuffers, KdaVerifyMode},
            glm5_mla::DecodeBucket,
        },
    };

    const PAST_RING_SLOTS: usize = 16;

    pub(crate) struct PinnedPastRing {
        host: *mut i32,
        cursor: AtomicUsize,
        stream: sys::CUstream,
        context: Arc<CudaContext>,
    }

    // Safety: each async upload writes to its own ring slot on one CUDA stream.
    unsafe impl Send for PinnedPastRing {}
    unsafe impl Sync for PinnedPastRing {}

    impl PinnedPastRing {
        pub(crate) fn new(device: &Device) -> candle_core::Result<Self> {
            let cuda = device.as_cuda_device()?;
            let stream = cuda.cuda_stream();
            let context = stream.context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let bytes = PAST_RING_SLOTS * std::mem::size_of::<i32>();
            let mut host = std::ptr::null_mut();
            unsafe { sys::cuMemHostAlloc(&mut host, bytes, 0) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            unsafe { std::ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
            Ok(Self {
                host: host.cast(),
                cursor: AtomicUsize::new(0),
                stream: stream.cu_stream(),
                context,
            })
        }

        pub(crate) fn upload(&self, val: i32, dst: &Tensor) -> candle_core::Result<()> {
            let slot = self.cursor.fetch_add(1, Ordering::Relaxed) % PAST_RING_SLOTS;
            let stream = dst.device().as_cuda_device()?.cuda_stream().cu_stream();
            unsafe {
                let src = self.host.add(slot);
                std::ptr::write_volatile(src, val);
                sys::cuMemcpyHtoDAsync_v2(
                    dev_ptr(dst)?,
                    src.cast(),
                    std::mem::size_of::<i32>(),
                    stream,
                )
                .result()
                .map_err(candle_core::Error::wrap)
            }
        }
    }

    impl Drop for PinnedPastRing {
        fn drop(&mut self) {
            if self.context.bind_to_thread().is_err() {
                return;
            }
            if unsafe { sys::cuStreamSynchronize(self.stream) } != sys::CUresult::CUDA_SUCCESS {
                return;
            }
            unsafe {
                let _ = sys::cuMemFreeHost(self.host.cast());
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct VerifyKey {
        pub(crate) rows: usize,
        pub(crate) mla: DecodeBucket,
    }

    pub(crate) struct VerifyGraph {
        pub(crate) key: VerifyKey,
        pub(crate) handle: CudaGraphHandle,
        pub(crate) input: Tensor,
        pub(crate) output: Glm5NextStageOut,
        pub(crate) taps: Vec<Tensor>,
        pub(crate) kda_verify: Vec<Option<KdaVerifyBuffers>>,
    }

    pub(crate) struct SparseVerifyGraph {
        pub(crate) key: VerifyKey,
        pub(crate) handle: CudaGraphHandle,
        pub(crate) input: Tensor,
        pub(crate) output: crate::models::glm5_next::spec_multi::SparseTopKVerifyOut,
        pub(crate) taps: Vec<Tensor>,
        pub(crate) kda_verify: Vec<Option<KdaVerifyBuffers>>,
    }

    /// The verify-graph state of one cache, owned by its driver: the i32 `[1]` past bound to every MLA layer, and one
    /// warmed key + captured graph slot per verify row count (`1..=MAX_VERIFY_ROWS`).
    #[derive(Default)]
    pub struct Glm5NextVerifyGraphs {
        pub(crate) past: Option<Tensor>,
        pub(crate) past_ring: Option<PinnedPastRing>,
        pub(crate) warm: [Option<VerifyKey>; MAX_VERIFY_ROWS + 1],
        pub(crate) graphs: [Option<VerifyGraph>; MAX_VERIFY_ROWS + 1],
        pub(crate) sparse_warm: [Option<VerifyKey>; MAX_VERIFY_ROWS + 1],
        pub(crate) sparse_graphs: [Option<SparseVerifyGraph>; MAX_VERIFY_ROWS + 1],
        pub(crate) tree: Option<crate::models::glm5_next::spec_multi::TreeVerifyGraphs>,
        pub(crate) tap_layers: Vec<usize>,
        pub(crate) taps: Vec<Tensor>,
        pub(crate) head: VerifyHead,
        pub(crate) cooldown: super::GraphCaptureCooldown,
    }

    impl Glm5NextVerifyGraphs {
        /// What the head stage's passes of these graphs return; a change drops the graphs.
        pub fn set_head(&mut self, head: VerifyHead) {
            if self.head != head {
                self.head = head;
                self.clear();
            }
        }

        pub fn head(&self) -> VerifyHead {
            self.head
        }

        /// Drops all captured graphs, whose state pointers a cache reset invalidates; the device past stays bound.
        pub fn clear(&mut self) {
            self.warm = [None; MAX_VERIFY_ROWS + 1];
            self.graphs = std::array::from_fn(|_| None);
            self.sparse_warm = [None; MAX_VERIFY_ROWS + 1];
            self.sparse_graphs = std::array::from_fn(|_| None);
            self.tree = None;
        }

        pub fn reset_cooldown(&mut self) {
            self.cooldown.reset();
        }

        pub fn has_graph(&self) -> bool {
            self.graphs.iter().any(Option::is_some)
                || self.sparse_graphs.iter().any(Option::is_some)
                || self.tree.as_ref().is_some_and(|t| t.has_graph())
        }

        pub fn has_graph_for_rows(&self, rows: usize) -> bool {
            self.graphs.get(rows).and_then(Option::as_ref).is_some()
        }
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

    /// Greedy id of every row of `[.., vocab]` logits as u32 `[rows]` on the device, as the single-token decode picks them.
    pub fn greedy_device(logits: &Tensor) -> Result<Tensor> {
        let vocab = logits.dim(D::Minus1)?;
        let rows = logits.elem_count() / vocab;
        Ok(mistralrs_quant::v100_argmax_last_dim(
            &logits.reshape((rows, vocab))?,
        )?)
    }

    pub fn greedy_ids(logits: &Tensor) -> Result<Vec<u32>> {
        Ok(greedy_device(logits)?.to_vec1::<u32>()?)
    }

    /// GPU milliseconds of one round on this stage: the pass, its handoff (send on the first stage, the wait for the
    /// streams on the last) and the commit.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct RoundTimes {
        pub compute_ms: f64,
        pub io_ms: f64,
        /// The rows' argmax on the last stage, 0 on the others.
        pub argmax_ms: f64,
        /// From the argmax (or the handoff) to the end of the commit, the token exchange included.
        pub commit_ms: f64,
    }

    struct Marks {
        begin: CudaEvent,
        middle: CudaEvent,
        end: CudaEvent,
        picked: Option<CudaEvent>,
        committed: CudaEvent,
    }

    struct Pending {
        begin: CudaEvent,
        middle: CudaEvent,
        end: CudaEvent,
        picked: Option<CudaEvent>,
    }

    pub struct SpecSetup<'a> {
        pub model: &'a Glm5NextModel,
        pub runtime: &'a StageRuntime,
        pub cache_tokens: usize,
        pub pass_rows: usize,
        pub format: Glm5NextKvFormat,
        pub handoff: HandoffMode,
        pub rank: usize,
        pub tp_size: usize,
        pub gather: Option<AllGather>,
    }

    /// One round's result on this stage: every row's greedy id, and on the last stage the rows' logits when kept.
    pub struct RoundOut {
        pub argmax: Vec<u32>,
        pub logits: Option<Tensor>,
    }

    /// One rank's passes of a speculative sequence: a lockstep prefill, then verify rounds on its own cache.
    pub struct SpecDriver<'a> {
        model: &'a Glm5NextModel,
        runtime: &'a StageRuntime,
        cache: Glm5NextCache,
        graphs: Glm5NextVerifyGraphs,
        pass_rows: usize,
        handoff: HandoffMode,
        rank: usize,
        tp_size: usize,
        gather: Option<AllGather>,
        streams: usize,
        hidden: usize,
        first: bool,
        timing: bool,
        marks: Vec<Marks>,
        pending: Option<Pending>,
        commit_host_ms: Vec<f64>,
    }

    impl<'a> SpecDriver<'a> {
        pub fn new(setup: SpecSetup<'a>) -> Result<Self> {
            let SpecSetup {
                model,
                runtime,
                cache_tokens,
                pass_rows,
                format,
                handoff,
                rank,
                tp_size,
                gather,
            } = setup;
            let spec = model.stage_spec();
            ensure!(
                runtime.layers() == spec.layers,
                "the pipeline gives this stage {:?} but the model loaded {:?}",
                runtime.layers(),
                spec.layers
            );
            let cfg = model.config();
            Ok(Self {
                model,
                runtime,
                cache: model.new_stage_cache(cache_tokens, format)?,
                graphs: Glm5NextVerifyGraphs::default(),
                pass_rows,
                handoff,
                rank,
                tp_size,
                gather,
                streams: cfg.mhc_expansion_rate,
                hidden: cfg.hidden_size,
                first: spec.embed,
                timing: false,
                marks: Vec::new(),
                pending: None,
                commit_host_ms: Vec::new(),
            })
        }

        pub fn set_timing(&mut self, on: bool) {
            self.timing = on;
        }

        pub fn seqlen(&self) -> usize {
            self.cache.seqlen
        }

        pub fn reset(&mut self) {
            self.cache.reset();
            self.graphs.clear();
            self.marks.clear();
            self.pending = None;
            self.commit_host_ms.clear();
        }

        fn stamp(&self) -> Result<Option<CudaEvent>> {
            self.timing.then(|| record(self.model.device())).transpose()
        }

        /// GPU times of every round since the last call, and the host time of each commit. Blocks on the stream.
        pub fn round_times(&mut self) -> Result<(Vec<RoundTimes>, Vec<f64>)> {
            self.model.device().synchronize()?;
            let first = self.first;
            let times = std::mem::take(&mut self.marks)
                .iter()
                .map(|m| {
                    let a = elapsed(&m.begin, &m.middle)?;
                    let b = elapsed(&m.middle, &m.end)?;
                    let (argmax_ms, from) = match &m.picked {
                        Some(p) => (elapsed(&m.end, p)?, p),
                        None => (0.0, &m.end),
                    };
                    let commit_ms = elapsed(from, &m.committed)?;
                    let (compute_ms, io_ms) = if first { (a, b) } else { (b, a) };
                    Ok(RoundTimes {
                        compute_ms,
                        io_ms,
                        argmax_ms,
                        commit_ms,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((times, std::mem::take(&mut self.commit_host_ms)))
        }

        // Whole, or this rank's quarter of the rows with the tail padded to equal quarters.
        fn hand_off(
            &self,
            forward: &StageForward<'_>,
            streams: &Tensor,
            rows: usize,
        ) -> Result<()> {
            let Some(per_rank) = slice_rows(self.handoff, rows, self.tp_size) else {
                return Ok(forward.hand_off(rows, &[streams])?);
            };
            let row_elems = self.streams * self.hidden;
            let flat = streams.reshape((rows, row_elems))?;
            let padded_rows = per_rank * self.tp_size;
            let padded = if padded_rows == rows {
                flat
            } else {
                let pad =
                    Tensor::zeros((padded_rows - rows, row_elems), flat.dtype(), flat.device())?;
                Tensor::cat(&[&flat, &pad], 0)?
            };
            let mine = padded.narrow(0, self.rank * per_rank, per_rank)?;
            Ok(forward.hand_off(per_rank, &[&mine])?)
        }

        fn receive_streams(&self, forward: &StageForward<'_>, rows: usize) -> Result<Tensor> {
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
                .reshape((1, rows, self.streams, self.hidden))?)
        }

        /// Prefills the prompt (`[1, len]` ids on the first stage) chunk by chunk in lockstep and returns the first
        /// generated token on every stage. The chunks are a `StageDriver`'s, so both leave the same state.
        pub fn prefill(&mut self, prompt: Option<&Tensor>, len: usize) -> Result<u32> {
            ensure!(len > 0, "an empty prefill");
            let pass_rows = self.cache.chunk_rows(1).min(self.pass_rows);
            let chunks = pipelined_chunk_plan(1, len, pass_rows);
            let last = chunks.len() - 1;
            let mut token = None;
            for (k, range) in chunks.iter().enumerate() {
                let rows = range.len();
                let sampled = k == last;
                let runtime = self.runtime;
                let forward = runtime.begin_forward();
                if self.first {
                    let prompt = prompt.context("the first stage needs the prompt ids")?;
                    let ids = prompt.narrow(1, range.start, rows)?;
                    let Glm5NextStageOut::Streams(streams) = self
                        .model
                        .forward_stage(Glm5NextStageIn::Ids(&ids), &mut self.cache)?
                    else {
                        bail!("the first stage returned no streams");
                    };
                    self.hand_off(&forward, &streams, rows)?;
                    let outcomes = runtime.exchange_outcomes(usize::from(sampled), Vec::new)?;
                    if sampled {
                        token = tokens_of(&outcomes)?.first().copied();
                    }
                } else {
                    let incoming = self.receive_streams(&forward, rows)?;
                    if !sampled {
                        self.model.advance_stage_prefill(
                            Glm5NextStageIn::Streams(&incoming),
                            &mut self.cache,
                        )?;
                        forward.finish()?;
                        runtime.exchange_outcomes(0, Vec::new)?;
                        continue;
                    }
                    let picked = match self.model.forward_stage_last_greedy(
                        Glm5NextStageIn::Streams(&incoming),
                        &mut self.cache,
                    )? {
                        Glm5NextStageOut::Tokens(tokens) => tokens.read()?,
                        Glm5NextStageOut::Logits(logits) => greedy_ids(&logits)?,
                        Glm5NextStageOut::Streams(_) => {
                            bail!("the last stage returned no head output")
                        }
                    };
                    let outcomes = runtime.exchange_outcomes(1, || {
                        picked.iter().map(|&t| sampled_outcome(t)).collect()
                    })?;
                    forward.finish()?;
                    token = tokens_of(&outcomes)?.first().copied();
                }
            }
            token.context("the prefill produced no token")
        }

        fn pass(
            &mut self,
            input: Glm5NextStageIn<'_>,
            mode: PassMode,
            attention: VerifyAttention,
        ) -> Result<Glm5NextStageOut> {
            Ok(match (attention, mode) {
                (VerifyAttention::Prefill, _) => {
                    self.model.forward_stage_rows(input, &mut self.cache)?
                }
                (VerifyAttention::Verify, PassMode::Eager) => {
                    self.model.sync_verify_past(&self.cache, &self.graphs)?;
                    self.model.forward_stage_verify_head(
                        input,
                        &mut self.cache,
                        self.graphs.head(),
                    )?
                }
                (VerifyAttention::Verify, PassMode::Graph) => self
                    .model
                    .forward_stage_verify_graph(input, &mut self.cache, &mut self.graphs)?,
            })
        }

        /// One verify pass over `ids` (`[t_last, d_1..d_k]`) on every stage; returns every row's greedy id, which the
        /// last stage publishes. `keep_logits` keeps the rows' logits on the last stage.
        pub fn round(
            &mut self,
            ids: &[u32],
            mode: PassMode,
            attention: VerifyAttention,
            keep_logits: bool,
        ) -> Result<RoundOut> {
            let rows = ids.len();
            let runtime = self.runtime;
            let forward = runtime.begin_forward();
            if self.first {
                let input = Tensor::from_slice(ids, (1, rows), self.model.device())?;
                let begin = self.stamp()?;
                let Glm5NextStageOut::Streams(streams) =
                    self.pass(Glm5NextStageIn::Ids(&input), mode, attention)?
                else {
                    bail!("the first stage returned no streams");
                };
                let middle = self.stamp()?;
                self.hand_off(&forward, &streams, rows)?;
                let end = self.stamp()?;
                self.hold(begin, middle, end, None);
                let outcomes = runtime.exchange_outcomes(rows, Vec::new)?;
                return Ok(RoundOut {
                    argmax: tokens_of(&outcomes)?,
                    logits: None,
                });
            }
            let begin = self.stamp()?;
            let incoming = self.receive_streams(&forward, rows)?;
            let middle = self.stamp()?;
            let out = self.pass(Glm5NextStageIn::Streams(&incoming), mode, attention)?;
            let end = self.stamp()?;
            let (picked, logits) = match &out {
                Glm5NextStageOut::Logits(logits) => (greedy_ids(logits)?, Some(logits)),
                Glm5NextStageOut::Tokens(tokens) => (tokens.read()?, None),
                Glm5NextStageOut::Streams(_) => bail!("the last stage returned no head output"),
            };
            let picked_at = self.stamp()?;
            self.hold(begin, middle, end, picked_at);
            let outcomes = runtime.exchange_outcomes(rows, || {
                picked.iter().map(|&t| sampled_outcome(t)).collect()
            })?;
            forward.finish()?;
            Ok(RoundOut {
                argmax: tokens_of(&outcomes)?,
                logits: logits
                    .filter(|_| keep_logits)
                    .map(Tensor::copy)
                    .transpose()?,
            })
        }

        /// What the head stage's rounds return: logits, or greedy ids from the single-token head kernels (no logits
        /// are kept then). Drops the verify graph on a change.
        pub fn set_head(&mut self, head: VerifyHead) {
            self.graphs.set_head(head);
        }

        fn hold(
            &mut self,
            begin: Option<CudaEvent>,
            middle: Option<CudaEvent>,
            end: Option<CudaEvent>,
            picked: Option<CudaEvent>,
        ) {
            if let (Some(begin), Some(middle), Some(end)) = (begin, middle, end) {
                self.pending = Some(Pending {
                    begin,
                    middle,
                    end,
                    picked,
                });
            }
        }

        /// The stage cache, for probes that run the model on it directly.
        pub fn cache_mut(&mut self) -> &mut Glm5NextCache {
            &mut self.cache
        }

        /// How this stage's KDA layers keep their verify states; drops the verify graphs, whose buffers change.
        pub fn set_kda_mode(&mut self, mode: KdaVerifyMode) {
            self.cache.set_kda_verify_mode(mode);
            self.graphs.clear();
        }

        /// Keeps the first `accepted_rows` rows of the last round in every cache of this stage.
        pub fn commit(
            &mut self,
            accepted_rows: usize,
            rows: usize,
            attention: VerifyAttention,
        ) -> Result<()> {
            let begin = Instant::now();
            match attention {
                VerifyAttention::Verify => self.cache.commit_verified(accepted_rows)?,
                VerifyAttention::Prefill => ensure!(
                    accepted_rows == rows,
                    "a prefill-path round kept {accepted_rows} of {rows} rows and cannot roll back"
                ),
            }
            self.commit_host_ms
                .push(begin.elapsed().as_secs_f64() * 1e3);
            if let Some(Pending {
                begin,
                middle,
                end,
                picked,
            }) = self.pending.take()
            {
                let committed = record(self.model.device())?;
                self.marks.push(Marks {
                    begin,
                    middle,
                    end,
                    picked,
                    committed,
                });
            }
            Ok(())
        }
    }

    /// What one speculative run should do: its mode, its attention path, when to stop (`tokens` emitted in all, or
    /// `rounds` rounds), and whether to keep the logits of the first round that leaves `reference`.
    pub struct SpecPlan<'r> {
        pub mode: PassMode,
        pub attention: VerifyAttention,
        pub tokens: usize,
        pub rounds: Option<usize>,
        pub reference: Option<&'r [u32]>,
    }

    /// The first round whose emitted tokens leave the reference, on the last stage: its first step and the rows' logits.
    pub struct Divergence {
        pub step: usize,
        pub got: u32,
        pub expected: u32,
        pub round_start: usize,
        pub logits: Option<Vec<Vec<f32>>>,
    }

    pub struct SpecRounds {
        pub metrics: SpecMetrics,
        /// Wall time from each round's start to the next one's.
        pub round_ms: Vec<f64>,
        pub divergence: Option<Divergence>,
        /// A prefill-path round that kept fewer rows than it ran ends the run: the emitted count it started from.
        pub stopped: Option<usize>,
        /// The first round that kept fewer drafts than the oracle meant to be true: (round, emitted before it, kept).
        pub first_short: Option<(usize, usize, usize)>,
    }

    /// Verify rounds with oracle drafts after `tokens`, on every rank of every stage, until the plan stops them.
    pub fn run_rounds(
        driver: &mut SpecDriver<'_>,
        tokens: &mut SpecTokens,
        oracle: &mut OracleDrafts,
        plan: &SpecPlan<'_>,
    ) -> Result<SpecRounds> {
        let mut metrics = SpecMetrics::new(oracle.block);
        let mut round_ms = Vec::new();
        let mut divergence = None;
        let mut stopped = None;
        let mut first_short = None;
        let mut start = Instant::now();
        while tokens.len() < plan.tokens && plan.rounds.map_or(true, |r| metrics.rounds() < r) {
            let emitted = tokens.len();
            let target = oracle.next_target();
            let drafts = oracle.drafts(emitted).map_err(anyhow::Error::msg)?;
            let ids = tokens.round_ids(&drafts);
            let keep = plan.reference.is_some() && divergence.is_none();
            let out = driver
                .round(&ids, plan.mode, plan.attention, keep)
                .with_context(|| {
                    format!("verify round of {} rows after {emitted} tokens", ids.len())
                })?;
            let m = tokens
                .accept(&drafts, &out.argmax)
                .map_err(anyhow::Error::msg)?;
            if m < target && first_short.is_none() {
                first_short = Some((metrics.rounds(), emitted, m));
            }
            metrics.record(m);
            if let (Some(reference), None) = (plan.reference, &divergence) {
                let new = &tokens.emitted()[emitted..];
                let off = new
                    .iter()
                    .zip(reference.get(emitted..).unwrap_or_default())
                    .position(|(a, b)| a != b);
                if let Some(i) = off {
                    let logits = out
                        .logits
                        .map(|l| -> Result<Vec<Vec<f32>>> {
                            Ok(l.squeeze(0)?.to_dtype(DType::F32)?.to_vec2::<f32>()?)
                        })
                        .transpose()?;
                    divergence = Some(Divergence {
                        step: emitted + i,
                        got: new[i],
                        expected: reference[emitted + i],
                        round_start: emitted,
                        logits,
                    });
                }
            }
            if plan.attention == VerifyAttention::Prefill && m + 1 < ids.len() {
                stopped = Some(emitted);
                break;
            }
            driver
                .commit(m + 1, ids.len(), plan.attention)
                .with_context(|| {
                    format!(
                        "commit of {} of {} rows after {emitted} tokens",
                        m + 1,
                        ids.len()
                    )
                })?;
            let now = Instant::now();
            round_ms.push((now - start).as_secs_f64() * 1e3);
            start = now;
        }
        Ok(SpecRounds {
            metrics,
            round_ms,
            divergence,
            stopped,
            first_short,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: u32 = 1000;

    fn stream(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 37 + 11) % VOCAB).collect()
    }

    // A model whose greedy id at row i is the true next token while the round's drafts before it were true.
    fn simulated_argmax(truth: &[u32], emitted: usize, drafts: &[u32]) -> Vec<u32> {
        let mut good = true;
        (0..=drafts.len())
            .map(|i| {
                if i > 0 {
                    good &= drafts[i - 1] == truth[emitted + i - 1];
                }
                let t = truth[emitted + i];
                if good {
                    t
                } else {
                    (t + 7) % VOCAB
                }
            })
            .collect()
    }

    #[test]
    fn accept_prefix_stops_at_the_first_mismatch() {
        assert_eq!(accept_prefix(&[1, 2, 3], &[1, 2, 3, 4]), 3);
        assert_eq!(accept_prefix(&[1, 9, 3], &[1, 2, 3, 4]), 1);
        assert_eq!(accept_prefix(&[9, 2, 3], &[1, 2, 3, 4]), 0);
        assert_eq!(accept_prefix(&[], &[5]), 0);
    }

    #[test]
    fn spec_config_and_patterns_parse() {
        assert_eq!("7".parse::<SpecConfig>().unwrap().rows(), 8);
        assert!("0".parse::<SpecConfig>().is_err());
        assert!("8".parse::<SpecConfig>().is_err());
        assert_eq!("greedy".parse::<AcceptRule>(), Ok(AcceptRule::Greedy));
        assert_eq!("none".parse::<Corruption>(), Ok(Corruption::None));
        assert_eq!("fixed:2".parse::<Corruption>(), Ok(Corruption::Fixed(2)));
        assert_eq!(
            "cycle:0,3,1".parse::<Corruption>(),
            Ok(Corruption::Cycle(vec![0, 3, 1]))
        );
        assert_eq!("mean:3.3".parse::<Corruption>(), Ok(Corruption::Mean(3.3)));
        for bad in ["", "fixed", "cycle:", "mean:0.5", "mean:x", "half:1"] {
            assert!(bad.parse::<Corruption>().is_err(), "{bad}");
        }
        assert!(Corruption::Fixed(4).targets(3).is_err());
        assert!(Corruption::Mean(4.5).targets(3).is_err());
        assert_eq!(
            "prefill".parse::<VerifyAttention>(),
            Ok(VerifyAttention::Prefill)
        );
        let shown = Corruption::Cycle(vec![0, 2]).to_string();
        assert_eq!(
            shown.parse::<Corruption>(),
            Ok(Corruption::Cycle(vec![0, 2]))
        );
    }

    #[test]
    fn verify_head_labels_round_trip() {
        for head in [VerifyHead::Logits, VerifyHead::Greedy] {
            assert_eq!(head.label().parse::<VerifyHead>(), Ok(head));
        }
        assert_eq!(VerifyHead::default(), VerifyHead::Logits);
        assert!("argmax".parse::<VerifyHead>().is_err());
    }

    #[test]
    fn mean_cycles_hit_their_mean_and_spread_the_targets() {
        for block in [3, 5, 7] {
            for mean in [1.0, 2.7, 3.3, 4.5, 5.5, 8.0] {
                if mean > (block + 1) as f64 {
                    assert!(Corruption::Mean(mean).targets(block).is_err());
                    continue;
                }
                let cycle = Corruption::Mean(mean).targets(block).unwrap();
                assert_eq!(cycle.len(), MEAN_CYCLE_ROUNDS);
                assert!(cycle.iter().all(|&m| m <= block));
                let got = 1.0 + cycle.iter().sum::<usize>() as f64 / cycle.len() as f64;
                assert!((got - mean).abs() < 1e-9, "k={block} mean {mean}: {got}");
                // Any window of a quarter cycle stays near the mean.
                let w = MEAN_CYCLE_ROUNDS / 4;
                for start in 0..=cycle.len() - w {
                    let local =
                        1.0 + cycle[start..start + w].iter().sum::<usize>() as f64 / w as f64;
                    assert!(
                        (local - mean).abs() < 0.75,
                        "k={block} mean {mean} window {start}: {local}"
                    );
                }
            }
        }
        // The survival profile is monotone: more rounds accept at least j drafts than j + 1.
        let cycle = Corruption::Mean(3.3).targets(7).unwrap();
        let at_least = |j: usize| cycle.iter().filter(|&&m| m >= j).count();
        for j in 1..7 {
            assert!(at_least(j) >= at_least(j + 1));
        }
    }

    #[test]
    fn spoiled_drafts_differ_from_the_truth_at_the_target() {
        let truth = stream(64);
        let mut oracle = OracleDrafts::new(truth.clone(), VOCAB, 5, &Corruption::Fixed(2)).unwrap();
        let d = oracle.drafts(10).unwrap();
        assert_eq!(&d[..2], &truth[10..12]);
        assert_ne!(d[2], truth[12]);
        assert_eq!(d[2], (truth[12] + 1) % VOCAB);
        assert_eq!(&d[3..], &truth[13..15]);
        assert!(oracle.drafts(60).is_err());
        assert!(oracle.drafts(0).is_err());
    }

    #[test]
    fn rounds_reproduce_the_greedy_stream_under_every_pattern() {
        let truth = stream(400);
        for block in [1, 3, 5, 7] {
            let all = (0..=block)
                .map(|m| m.to_string())
                .collect::<Vec<_>>()
                .join(",");
            for pattern in [
                "none".to_string(),
                "fixed:0".into(),
                format!("fixed:{block}"),
                format!("cycle:{all}"),
                "mean:2.7".into(),
                "mean:1.5".into(),
            ] {
                let corruption: Corruption = pattern.parse().unwrap();
                let Ok(targets) = corruption.targets(block) else {
                    continue;
                };
                let mut oracle =
                    OracleDrafts::new(truth.clone(), VOCAB, block, &corruption).unwrap();
                let mut tokens = SpecTokens::new(truth[0]);
                let mut metrics = SpecMetrics::new(block);
                let mut round = 0;
                while tokens.len() < 160 {
                    let n = tokens.len();
                    let drafts = oracle.drafts(n).unwrap();
                    let ids = tokens.round_ids(&drafts);
                    assert_eq!(ids.len(), block + 1);
                    assert_eq!(ids[0], truth[n - 1]);
                    let g = simulated_argmax(&truth, n, &drafts);
                    let m = tokens.accept(&drafts, &g).unwrap();
                    assert_eq!(m, targets[round % targets.len()], "k={block} {pattern}");
                    metrics.record(m);
                    round += 1;
                }
                assert_eq!(
                    tokens.emitted(),
                    &truth[..tokens.len()],
                    "k={block} {pattern}"
                );
                assert_eq!(metrics.tokens() + 1, tokens.len());
                assert_eq!(metrics.rounds(), round);
            }
        }
    }

    #[test]
    fn metrics_count_the_bonus() {
        let mut metrics = SpecMetrics::new(3);
        for m in [0, 3, 1, 3] {
            metrics.record(m);
        }
        assert_eq!(metrics.histogram(), &[1, 1, 0, 2]);
        assert_eq!(metrics.tokens(), 1 + 4 + 2 + 4);
        assert!((metrics.mean_length() - 2.75).abs() < 1e-12);
    }
}
