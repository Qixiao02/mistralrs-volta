//! Rows of one prefill pass from the device memory the KV state leaves.
//!
//! Every rank of both pipeline stages must cut a prompt into the same passes, so the rule takes only what all of them
//! hold alike: the model's shape, the declared switches and a spare-byte figure they agreed on. A model nobody gave
//! such a figure keeps the cache-token rule.

use std::sync::OnceLock;

use super::{
    config::{Glm5NextConfig, Glm5NextTpPlan},
    moe_nvfp4::prefill_plan::{
        band_blocks, fused_pass_bytes, grouped_pass_bytes, PrefillPlan, PrefillShape,
    },
    tuning::{glm5_next_tuning, ChunkRows, MoePrefill},
};

/// Pass sizes the memory rule picks from, largest first. Routed rows per expert sit near whole 64-row tiles at each.
pub const ROW_TIERS: [usize; 4] = [8192, 4096, 2048, 1024];
/// The cache-token rule never goes below this either, so a tight budget costs no more memory than it did.
pub const MIN_ROWS: usize = ROW_TIERS[ROW_TIERS.len() - 1];

const MIB: u64 = 1 << 20;
const STREAM_ELEM_BYTES: u64 = 4;
const ACT_ELEM_BYTES: u64 = 2;
// Stream buffers alive while a layer's FFN runs: the layer input and the mixed streams.
const FFN_STREAM_COPIES: u64 = 2;
// The FFN boundary updates the mixed streams in place after dropping the layer input.
const MIX_STREAM_COPIES: u64 = 2;
// Hidden-wide activation rows alive beside the routed experts: attention output, layer entry, FFN input, shared expert.
const FFN_HIDDEN_ROWS: u64 = 4;
// At the FFN boundary the FFN output and the next layer's entry replace the shared expert's row.
const MIX_HIDDEN_ROWS: u64 = 5;
// f32 indexer scores of one sub-tiled MLA prefill step.
const SCORE_SCRATCH_BYTES: u64 = 64 * MIB;
/// Per-band routed down scratch cap matching the 64 MiB sub-tiled MoE prefill plan.
pub const DOWN_SCRATCH_BYTES: usize = 64 << 20;
/// Fixed per-rank reserve for KDA states, KDA verify buffers, DFlash2 state/graphs, and NCCL/cuBLASLt workspaces.
pub const RUNTIME_GRAPH_RESERVE_MIB: usize = 1792;
/// Kept back for the decode graphs of a server's sequences when budgeting from an unpartitioned spare figure.
pub const SERVE_RESERVE_BYTES: u64 = 1024 * MIB;
/// Kept back by a test driver for the decode graph it captures after the prefill, as its fit check does.
pub const DRIVER_RESERVE_BYTES: u64 = 768 * MIB;

/// What the buffers of a pass scale with on one rank; `routed_inner` is the rank's slice of the expert width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassDims {
    pub hidden: usize,
    pub streams: usize,
    pub routes: usize,
    pub experts: usize,
    pub routed_inner: usize,
}

/// Device bytes a prefill pass takes at its peak beside the KV state, by rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassCost {
    dims: PassDims,
    moe: MoePrefill,
}

impl PassCost {
    pub const fn new(dims: PassDims, moe: MoePrefill) -> Self {
        Self { dims, moe }
    }

    pub fn for_tp(cfg: &Glm5NextConfig, tp: &Glm5NextTpPlan) -> Self {
        let tuning = glm5_next_tuning();
        Self::new(
            PassDims {
                hidden: cfg.hidden_size,
                streams: cfg.mhc_expansion_rate,
                routes: cfg.num_experts_per_tok,
                experts: cfg.n_routed_experts,
                routed_inner: tp.local_routed_expert_intermediate_size,
            },
            tuning.moe_prefill,
        )
    }

    fn routed_bytes(&self, rows: usize) -> u64 {
        let shape = PrefillShape {
            tokens: rows,
            topk: self.dims.routes,
            experts: self.dims.experts,
            hidden: self.dims.hidden,
            inter: self.dims.routed_inner,
        };
        // A shape the fused kernels refuse runs the grouped gathers whatever the switch says.
        let bytes = match self.moe {
            MoePrefill::Fused if shape.supported() => {
                let plan = PrefillPlan::new(&shape).with_band_blocks(band_blocks(
                    shape.routes(),
                    shape.hidden,
                    DOWN_SCRATCH_BYTES,
                ));
                fused_pass_bytes(&shape, &plan)
            }
            MoePrefill::Fused | MoePrefill::Grouped => grouped_pass_bytes(&shape),
        };
        bytes as u64
    }

    /// The larger of the two peaks of a layer: its routed experts, and the boundary that follows them.
    pub fn bytes(&self, rows: usize) -> u64 {
        let rows_u64 = rows as u64;
        let stream_row = (self.dims.streams * self.dims.hidden) as u64 * STREAM_ELEM_BYTES;
        let hidden_row = self.dims.hidden as u64 * ACT_ELEM_BYTES;
        let ffn = rows_u64 * (FFN_STREAM_COPIES * stream_row + FFN_HIDDEN_ROWS * hidden_row)
            + self.routed_bytes(rows);
        let mix = rows_u64 * (MIX_STREAM_COPIES * stream_row + MIX_HIDDEN_ROWS * hidden_row);
        SCORE_SCRATCH_BYTES + ffn.max(mix)
    }
}

/// Device bytes a prefill pass may take: what the tightest rank of any stage has left beside a full KV state, less
/// what the caller keeps back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassBudget {
    bytes: u64,
}

impl PassBudget {
    pub const fn new(spare_bytes: u64, reserve_bytes: u64) -> Self {
        Self {
            bytes: spare_bytes.saturating_sub(reserve_bytes),
        }
    }

    /// Dedicated pass budget when runtime and graph reserves were already carved out separately.
    pub const fn from_bytes(bytes: u64) -> Self {
        Self { bytes }
    }

    /// Dedicated pass budget in whole MiB when runtime and graph reserves were already carved out separately.
    pub const fn from_mib(mib: usize) -> Self {
        Self {
            bytes: (mib as u64) * MIB,
        }
    }

    /// The budget of a server whose ranks agreed on `spare_mib` beside the whole KV pool.
    pub const fn for_server(spare_mib: usize) -> Self {
        Self::new(spare_mib as u64 * MIB, SERVE_RESERVE_BYTES)
    }

    /// The budget of a test driver whose ranks agreed on `spare_bytes` beside the caches of its run.
    pub const fn for_driver(spare_bytes: u64) -> Self {
        Self::new(spare_bytes, DRIVER_RESERVE_BYTES)
    }

    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// MiB a rank keeps once its KV state holds `positions` positions of `position_bytes` each. Whole MiB stay exact in
/// the f32 the ranks exchange minimums in.
pub fn spare_mib(free_bytes: u64, positions: usize, position_bytes: usize) -> usize {
    let held = (positions as u64).saturating_mul(position_bytes as u64);
    usize::try_from(free_bytes.saturating_sub(held) / MIB).unwrap_or(usize::MAX)
}

/// The largest tier whose pass fits `budget`, or the smallest tier when none does.
pub fn memory_rows(budget: PassBudget, cost: &PassCost) -> usize {
    ROW_TIERS
        .into_iter()
        .find(|&rows| cost.bytes(rows) <= budget.bytes())
        .unwrap_or(MIN_ROWS)
}

/// What bounds the rows of one cache's prefill passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkPolicy {
    /// The model's cache-token rule.
    #[default]
    Legacy,
    /// This many rows, whatever the cache holds.
    Memory(usize),
}

impl ChunkPolicy {
    /// The memory rule needs a budget every rank agreed on; without one the cache-token rule stays.
    pub fn resolve(mode: ChunkRows, budget: Option<PassBudget>, cost: &PassCost) -> Self {
        match (mode, budget) {
            (ChunkRows::Memory, Some(budget)) => Self::Memory(memory_rows(budget, cost)),
            (ChunkRows::Memory, None) | (ChunkRows::Legacy, _) => Self::Legacy,
        }
    }

    pub fn resolve_env(
        env_policy: Option<&str>,
        budget: Option<PassBudget>,
        cost: &PassCost,
    ) -> Result<Self, String> {
        let mode = ChunkRows::from_env_value(env_policy)?;
        Ok(Self::resolve(mode, budget, cost))
    }

    pub fn for_budget(budget: Option<PassBudget>, cost: &PassCost) -> Self {
        let mode = ChunkRows::from_env().unwrap_or_default();
        Self::resolve(mode, budget, cost)
    }
}

/// A model's side of the rule: the declared switch, the pass cost of its shape, and the budget once it is agreed.
#[derive(Debug)]
pub struct ChunkPlanner {
    mode: ChunkRows,
    cost: PassCost,
    budget: OnceLock<PassBudget>,
}

impl ChunkPlanner {
    pub fn new(mode: ChunkRows, cost: PassCost) -> Self {
        Self {
            mode,
            cost,
            budget: OnceLock::new(),
        }
    }

    pub fn from_env(cost: PassCost) -> Result<Self, String> {
        Ok(Self::new(ChunkRows::from_env()?, cost))
    }

    /// Declares the agreed budget once; a second declaration must repeat the first.
    pub fn declare(&self, budget: PassBudget) -> Result<(), PassBudget> {
        match self.budget.set(budget) {
            Ok(()) => Ok(()),
            Err(rejected) if self.budget.get() == Some(&rejected) => Ok(()),
            Err(rejected) => Err(rejected),
        }
    }

    pub fn cost(&self) -> &PassCost {
        &self.cost
    }

    /// The policy of a cache built now.
    pub fn policy(&self) -> ChunkPolicy {
        ChunkPolicy::resolve(self.mode, self.budget.get().copied(), &self.cost)
    }

    /// The policy of a cache whose caller agreed on a budget of its own.
    pub fn policy_for(&self, budget: PassBudget) -> ChunkPolicy {
        ChunkPolicy::resolve(self.mode, Some(budget), &self.cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM_TP4: PassDims = PassDims {
        hidden: 4096,
        streams: 4,
        routes: 8,
        experts: 288,
        routed_inner: 512,
    };
    const GIB: u64 = 1 << 30;
    // Smallest free memory of a stage-0 card after load, and the bytes a position takes on each stage.
    const FREE_AFTER_LOAD: u64 = 5600 * MIB;
    const I8_POSITION: [usize; 2] = [6 * 592, 5 * 592];
    const F16_POSITION: [usize; 2] = [6 * 1088, 5 * 1088];
    const DRIVER_ROOM: usize = 24 + 64;

    fn cost(moe: MoePrefill) -> PassCost {
        PassCost::new(GLM_TP4, moe)
    }

    // What both stages of a test driver agree on for `batch` sequences of `ctx` tokens: the smaller spare of the two.
    fn driver_rows(moe: MoePrefill, position: [usize; 2], batch: usize, ctx: usize) -> usize {
        let spare = position
            .into_iter()
            .map(|bytes| {
                let held = (batch * (ctx + DRIVER_ROOM) * bytes) as u64;
                FREE_AFTER_LOAD.saturating_sub(held)
            })
            .min()
            .unwrap();
        memory_rows(PassBudget::for_driver(spare), &cost(moe))
    }

    #[test]
    fn a_grouped_pass_costs_what_its_buffers_add_up_to() {
        let grouped = cost(MoePrefill::Grouped);
        let stream_row = 4 * 4096 * 4;
        let per_row = 2 * stream_row + 4 * 8192 + 98_368;
        let dispatch = 2 * (288 + 1) * 4;
        for rows in ROW_TIERS {
            assert_eq!(
                grouped.bytes(rows),
                SCORE_SCRATCH_BYTES + (rows * per_row + dispatch) as u64,
                "{rows} rows"
            );
        }
        assert_eq!(grouped.bytes(4096) / MIB, 1088);
        assert_eq!(grouped.bytes(8192) / MIB, 2112);
    }

    #[test]
    fn a_fused_pass_peaks_in_the_experts_below_grouped() {
        let (fused, grouped) = (cost(MoePrefill::Fused), cost(MoePrefill::Grouped));
        let mix_row = (2 * 4 * 4096 * 4 + 5 * 8192) as u64;
        for rows in ROW_TIERS {
            assert!(
                fused.bytes(rows) > SCORE_SCRATCH_BYTES + rows as u64 * mix_row,
                "{rows} rows"
            );
            assert!(fused.bytes(rows) < grouped.bytes(rows), "{rows} rows");
        }
        assert_eq!(fused.bytes(4096) / MIB, 832);
        assert_eq!(fused.bytes(8192) / MIB, 1536);
    }

    #[test]
    fn a_shape_the_fused_kernels_refuse_is_costed_as_grouped() {
        let odd = PassDims {
            routed_inner: 500,
            ..GLM_TP4
        };
        assert_eq!(
            PassCost::new(odd, MoePrefill::Fused).bytes(4096),
            PassCost::new(odd, MoePrefill::Grouped).bytes(4096)
        );
    }

    #[test]
    fn a_server_gets_whole_passes_at_the_default_headroom_and_fewer_rows_below_it() {
        for (headroom_mib, fused, grouped) in [
            (3200, 8192, 8192),
            (2624, 8192, 4096),
            (2560, 4096, 4096),
            (2112, 4096, 2048),
            (1856, 2048, 2048),
            (1616, 2048, 2048),
            (1520, 2048, 1024),
            (1024, 1024, 1024),
            (512, 1024, 1024),
            (0, 1024, 1024),
        ] {
            let budget = PassBudget::for_server(headroom_mib);
            assert_eq!(
                memory_rows(budget, &cost(MoePrefill::Fused)),
                fused,
                "fused, {headroom_mib} MiB"
            );
            assert_eq!(
                memory_rows(budget, &cost(MoePrefill::Grouped)),
                grouped,
                "grouped, {headroom_mib} MiB"
            );
        }
    }

    #[test]
    fn rows_never_grow_when_the_budget_shrinks() {
        for moe in [MoePrefill::Fused, MoePrefill::Grouped] {
            let mut last = ROW_TIERS[0];
            for spare_mib in (0..=4096).rev().step_by(16) {
                let rows = memory_rows(PassBudget::for_server(spare_mib), &cost(moe));
                assert!(ROW_TIERS.contains(&rows));
                assert!(rows <= last, "{spare_mib} MiB");
                last = rows;
            }
            assert_eq!(last, MIN_ROWS);
        }
    }

    #[test]
    fn a_driver_takes_whole_passes_until_the_caches_crowd_the_card() {
        let fused = MoePrefill::Fused;
        for ctx in [8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10] {
            assert_eq!(driver_rows(fused, I8_POSITION, 1, ctx), 8192, "1 x {ctx}");
            assert_eq!(driver_rows(fused, F16_POSITION, 1, ctx), 8192, "1 x {ctx}");
        }
        for ctx in [8 << 10, 64 << 10, 128 << 10] {
            assert_eq!(driver_rows(fused, I8_POSITION, 4, ctx), 8192, "4 x {ctx}");
        }
        assert_eq!(driver_rows(fused, I8_POSITION, 4, 256 << 10), 4096);
        assert_eq!(driver_rows(fused, F16_POSITION, 4, 64 << 10), 8192);
        assert_eq!(driver_rows(fused, F16_POSITION, 4, 128 << 10), 8192);
        assert_eq!(
            driver_rows(MoePrefill::Grouped, F16_POSITION, 4, 128 << 10),
            4096
        );
        // 4 x 256K of f16 latents is more than the card has free: the floor, as the cache-token rule gives.
        assert_eq!(driver_rows(fused, F16_POSITION, 4, 256 << 10), MIN_ROWS);
    }

    #[test]
    fn the_same_inputs_give_every_rank_the_same_rows() {
        let spares = [5 * GIB, 2 * GIB + 7, 2 * GIB, GIB, 0];
        for moe in [MoePrefill::Fused, MoePrefill::Grouped] {
            for spare in spares {
                let rows: Vec<usize> = (0..8)
                    .map(|_| memory_rows(PassBudget::for_driver(spare), &cost(moe)))
                    .collect();
                assert!(rows.windows(2).all(|pair| pair[0] == pair[1]));
            }
        }
        // Stages hold different KV bytes per position, so each computes its own spare and both take the minimum.
        let positions = 964_146;
        let agreed = I8_POSITION
            .into_iter()
            .map(|bytes| spare_mib(FREE_AFTER_LOAD + 300 * MIB, positions, bytes))
            .min()
            .unwrap();
        assert_eq!(
            agreed,
            spare_mib(FREE_AFTER_LOAD + 300 * MIB, positions, I8_POSITION[0])
        );
        assert_eq!(agreed, 2634);
    }

    #[test]
    fn spare_mib_rounds_down_and_saturates() {
        assert_eq!(spare_mib(10 * MIB, 0, 3552), 10);
        assert_eq!(spare_mib(10 * MIB + 5, 1, 4), 10);
        assert_eq!(spare_mib(10 * MIB, 1, 1), 9);
        assert_eq!(spare_mib(MIB, 2, MIB as usize), 0);
        assert_eq!(spare_mib(0, usize::MAX, usize::MAX), 0);
        assert_eq!(PassBudget::new(5, 9).bytes(), 0);
        assert_eq!(
            PassBudget::for_server(2560).bytes(),
            2560 * MIB - SERVE_RESERVE_BYTES
        );
    }

    #[test]
    fn the_memory_rule_needs_a_budget_and_the_legacy_switch_ignores_one() {
        let cost = cost(MoePrefill::Fused);
        let budget = PassBudget::for_server(2560);
        assert_eq!(
            ChunkPolicy::resolve(ChunkRows::Memory, Some(budget), &cost),
            ChunkPolicy::Memory(4096)
        );
        assert_eq!(
            ChunkPolicy::resolve(ChunkRows::Memory, None, &cost),
            ChunkPolicy::Legacy
        );
        assert_eq!(
            ChunkPolicy::resolve(ChunkRows::Legacy, Some(budget), &cost),
            ChunkPolicy::Legacy
        );
        assert_eq!(ChunkPolicy::default(), ChunkPolicy::Legacy);
    }

    #[test]
    fn a_planner_holds_one_budget_and_only_its_repeat_is_accepted() {
        let planner = ChunkPlanner::new(ChunkRows::Memory, cost(MoePrefill::Fused));
        assert_eq!(planner.policy(), ChunkPolicy::Legacy);
        let budget = PassBudget::for_server(1600);
        assert_eq!(planner.declare(budget), Ok(()));
        assert_eq!(planner.declare(budget), Ok(()));
        let other = PassBudget::for_server(2560);
        assert_eq!(planner.declare(other), Err(other));
        assert_eq!(planner.policy(), ChunkPolicy::Memory(2048));
        assert_eq!(planner.policy_for(other), ChunkPolicy::Memory(4096));

        let legacy = ChunkPlanner::new(ChunkRows::Legacy, cost(MoePrefill::Fused));
        legacy.declare(other).unwrap();
        assert_eq!(legacy.policy(), ChunkPolicy::Legacy);
        assert_eq!(legacy.policy_for(other), ChunkPolicy::Legacy);
    }

    #[test]
    fn unset_env_defaults_to_memory_on_4x128k_and_falls_back_only_without_budget_or_when_legacy() {
        let fused_cost = cost(MoePrefill::Fused);
        let spare_4x128k = F16_POSITION
            .into_iter()
            .map(|bytes| {
                let held = (4 * ((128 << 10) + DRIVER_ROOM) * bytes) as u64;
                FREE_AFTER_LOAD.saturating_sub(held)
            })
            .min()
            .unwrap();
        let budget_4x128k = PassBudget::for_driver(spare_4x128k);

        assert_eq!(
            ChunkPolicy::resolve_env(None, Some(budget_4x128k), &fused_cost),
            Ok(ChunkPolicy::Memory(8192))
        );
        assert_eq!(
            ChunkPolicy::resolve_env(Some(""), Some(budget_4x128k), &fused_cost),
            Ok(ChunkPolicy::Memory(8192))
        );
        assert_eq!(
            ChunkPolicy::resolve_env(None, None, &fused_cost),
            Ok(ChunkPolicy::Legacy)
        );
        assert_eq!(
            ChunkPolicy::resolve_env(Some("legacy"), Some(budget_4x128k), &fused_cost),
            Ok(ChunkPolicy::Legacy)
        );
        assert_eq!(
            ChunkPolicy::resolve_env(Some("memory"), Some(budget_4x128k), &fused_cost),
            Ok(ChunkPolicy::Memory(8192))
        );
    }

    #[test]
    fn row_tiers_start_at_8192_and_adaptively_downshift() {
        assert_eq!(ROW_TIERS, [8192, 4096, 2048, 1024]);
        let fused = cost(MoePrefill::Fused);
        assert_eq!(memory_rows(PassBudget::from_mib(1600), &fused), 8192);
        assert_eq!(memory_rows(PassBudget::from_mib(1500), &fused), 4096);
        assert_eq!(memory_rows(PassBudget::from_mib(800), &fused), 2048);
        assert_eq!(memory_rows(PassBudget::from_mib(400), &fused), 1024);
    }
}
