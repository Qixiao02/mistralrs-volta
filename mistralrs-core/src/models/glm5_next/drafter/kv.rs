use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Result, Tensor};

use super::{config::LAYERS, DrafterExec, BLOCK_ROWS, MAX_CONTEXT_ROWS, TAP_WIDTH, WINDOW};

static NEXT_DRAFTER_STATE_ID: AtomicU64 = AtomicU64::new(1);

// Extra block of slots so unused rows of a fixed 8-row graph append alias positions outside every block row's window.
pub(super) const RING_ROWS: usize = WINDOW + BLOCK_ROWS;

pub(super) const APPEND_FIRST: usize = 0;
pub(super) const BLOCK_FIRST: usize = 1;
pub(super) const CTX_LEN: usize = 2;
pub(super) const ROUND_SCALARS: usize = 3;

/// One layer's context K (normed, roped) and V, the row of position p at slot `p % RING_ROWS`.
pub(in crate::models::glm5_next) struct LayerRing {
    /// `[RING_ROWS, kv_width]`
    pub k: Tensor,
    pub v: Tensor,
}

impl LayerRing {
    /// Writes `rows` (`[n, kv_width]`, ring dtype, contiguous) for the positions from `first`, wrapping at the end.
    pub fn write(&self, k: &Tensor, v: &Tensor, first: usize) -> Result<()> {
        let n = k.dim(0)?;
        let start = first % RING_ROWS;
        let head = n.min(RING_ROWS - start);
        self.k
            .slice_set(&k.narrow(0, 0, head)?.contiguous()?, 0, start)?;
        self.v
            .slice_set(&v.narrow(0, 0, head)?.contiguous()?, 0, start)?;
        if head < n {
            self.k
                .slice_set(&k.narrow(0, head, n - head)?.contiguous()?, 0, 0)?;
            self.v
                .slice_set(&v.narrow(0, head, n - head)?.contiguous()?, 0, 0)?;
        }
        Ok(())
    }
}

/// Draft KV window of one sequence: up to `WINDOW` visible context rows ending at `next_pos - 1`.
pub struct DrafterState {
    state_id: u64,
    rings: Vec<LayerRing>,
    next_pos: usize,
    filled: usize,
    exec: DrafterExec,
    #[cfg(feature = "v100")]
    pub(super) graph: Option<super::graph::DrafterGraph>,
}

impl DrafterState {
    pub(super) fn new(
        dtype: DType,
        kv_width: usize,
        device: &Device,
        exec: DrafterExec,
    ) -> Result<Self> {
        let rings = (0..LAYERS)
            .map(|_| {
                // zeros, not garbage: masked slots must not carry NaN into the scores
                Ok(LayerRing {
                    k: Tensor::zeros((RING_ROWS, kv_width), dtype, device)?,
                    v: Tensor::zeros((RING_ROWS, kv_width), dtype, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            state_id: NEXT_DRAFTER_STATE_ID.fetch_add(1, Ordering::Relaxed),
            rings,
            next_pos: 0,
            filled: 0,
            exec,
            #[cfg(feature = "v100")]
            graph: None,
        })
    }

    #[cfg(feature = "v100")]
    pub(in crate::models::glm5_next) fn state_id(&self) -> u64 {
        self.state_id
    }

    pub(in crate::models::glm5_next) fn rings(&self) -> &[LayerRing] {
        &self.rings
    }

    pub fn exec(&self) -> DrafterExec {
        self.exec
    }

    /// Context rows held in the ring (at most `RING_ROWS`).
    pub fn filled(&self) -> usize {
        self.filled
    }

    /// The position the next context row must have.
    pub fn next_pos(&self) -> usize {
        self.next_pos
    }

    pub fn reset(&mut self) {
        self.filled = 0;
        self.next_pos = 0;
        self.clear_graphs();
    }

    pub fn clear_graphs(&mut self) {
        #[cfg(feature = "v100")]
        {
            self.graph = None;
        }
    }

    /// The ring slot of the newest context row.
    pub(super) fn head_slot(&self) -> usize {
        (self.next_pos + RING_ROWS - 1) % RING_ROWS
    }

    pub fn bytes(&self) -> usize {
        self.rings
            .iter()
            .map(|r| 2 * r.k.elem_count() * r.k.dtype().size_in_bytes())
            .sum()
    }

    pub(super) fn check_append_rows(&self, rows: usize, first: usize) -> Result<()> {
        if rows == 0 || rows > MAX_CONTEXT_ROWS {
            candle_core::bail!("drafter context takes 1..={MAX_CONTEXT_ROWS} rows, got {rows}");
        }
        if self.filled > 0 && first != self.next_pos {
            candle_core::bail!(
                "drafter context rows must be contiguous: next position is {}, got {first}",
                self.next_pos
            );
        }
        Ok(())
    }

    pub(in crate::models::glm5_next) fn check_append(
        &self,
        taps: &Tensor,
        first: usize,
    ) -> Result<usize> {
        let (rows, width) = taps.dims2()?;
        if width != TAP_WIDTH || taps.dtype() != DType::F16 || rows == 0 || rows > MAX_CONTEXT_ROWS
        {
            candle_core::bail!(
                "drafter context takes f16 taps [1..={MAX_CONTEXT_ROWS}, {TAP_WIDTH}], got {:?} {:?}",
                taps.dtype(),
                taps.dims()
            );
        }
        self.check_append_rows(rows, first)?;
        Ok(rows)
    }

    /// The context rows held after appending `rows` more.
    pub(super) fn filled_after(&self, rows: usize) -> usize {
        (self.filled + rows).min(RING_ROWS)
    }

    pub(in crate::models::glm5_next) fn commit_append(&mut self, first: usize, rows: usize) {
        self.filled = self.filled_after(rows);
        self.next_pos = first + rows;
    }

    /// Device scalars `[append_first, block_first, ctx_len]` for a graph round appending `rows` at `first`.
    pub(super) fn round_scalars(&self, first: usize, rows: usize) -> [usize; ROUND_SCALARS] {
        let mut scalars = [0; ROUND_SCALARS];
        scalars[APPEND_FIRST] = first;
        scalars[BLOCK_FIRST] = first + rows;
        scalars[CTX_LEN] = self.filled_after(rows);
        scalars
    }

    pub(in crate::models::glm5_next) fn check_block(&self, last_pos: usize) -> Result<()> {
        if self.filled == 0 || last_pos + 1 != self.next_pos {
            candle_core::bail!(
                "drafter block after position {last_pos} needs the context up to it, the state holds {} rows before {}",
                self.filled,
                self.next_pos
            );
        }
        Ok(())
    }
}

/// Additive f32 attention mask `[rows, capacity]` over the ring slots for block rows at `head position + 1 + i`: slot s
/// holds the position `newest - d(s)` with `d(s) = (head - s) mod capacity`; it is visible to row i iff it is filled
/// (`d < filled`) and in that row's window (`i + 1 + d < window`). Built from affine/relu ops only, so the per-call
/// values travel as kernel arguments, not as host-to-device copies.
pub(super) fn ring_mask(
    slots: &Tensor,
    rows_plus_one: &Tensor,
    capacity: usize,
    window: usize,
    filled: usize,
    head: usize,
    masked: f64,
) -> Result<Tensor> {
    let w = window as f64;
    let x = slots.affine(-1.0, head as f64)?;
    let wrapped = (x.neg()?.relu()? - x.affine(-1.0, -1.0)?.relu()?)?;
    let d = (x + wrapped.affine(capacity as f64, 0.0)?)?;
    let thr = (rows_plus_one + rows_plus_one.affine(-1.0, w - filled as f64)?.relu()?)?;
    let sum = d.broadcast_add(&thr)?;
    let visible = (sum.affine(-1.0, w)?.relu()? - sum.affine(-1.0, w - 1.0)?.relu()?)?;
    visible.affine(masked, -masked)
}
