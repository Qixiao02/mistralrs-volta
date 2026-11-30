//! An optional observer of MLA passes on the V100 kernels, for timing a prefill by phase. A layer without one makes no
//! call.

/// Who scored the index of a step on this rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlaIndexWork {
    /// No row selects.
    Dense,
    /// This rank scored every row over every pool.
    Replicated,
    /// This rank scored `rows` of the step's rows and gathered the other ranks' selections.
    RowShare { rows: usize },
    /// This rank scored its run of the single row's pools and merged every rank's candidates.
    PoolShard,
}

/// The launches a mark follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlaPhase {
    /// The input projection and its finish: norms, cache appends, pooled keys.
    Finish,
    /// The q projection, the absorb, the index scores, the top-k and the collective of a shared index.
    Index(MlaIndexWork),
    /// The attention over the selected pools.
    Attention,
    /// The unabsorb and the output projection.
    Output,
}

/// A pass about to enqueue its first launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaPass {
    pub batch: usize,
    pub tokens: usize,
    pub past: usize,
    /// Steps the pass is cut into; each scores its rows once.
    pub steps: usize,
}

/// Every launch of `phase` of the step of `tokens` tokens per sequence after `past` is enqueued; nothing was waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaMark {
    pub phase: MlaPhase,
    pub batch: usize,
    pub tokens: usize,
    pub past: usize,
}

/// Marks arrive on the rank's thread in launch order. An implementation that wants device times synchronizes the stream
/// itself.
pub trait MlaProbe: Send + Sync {
    fn pass(&self, pass: MlaPass);
    fn mark(&self, mark: MlaMark);
}
