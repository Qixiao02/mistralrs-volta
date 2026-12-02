//! Shapes and schedules of the fused NVFP4 routed-expert prefill: tile heights, grid splits, the column bands of the
//! down projection and the device memory a pass takes. Pure arithmetic the SM70 launches and their host checks share.

use std::{fmt, str::FromStr, sync::OnceLock};

/// Routed rows one mma.m8n8k4 sub-block multiplies; blocks past `tile.rows` are skipped.
pub const ROW_BLOCK: usize = 8;
/// Default gate/up tile height: 32 rows keep 4 CTAs (16 warps/SM) resident at low route density.
pub const GATE_UP_BLOCK_ROWS: usize = 32;
pub const DOWN_BLOCK_ROWS_SMALL: usize = 32;
pub const DOWN_BLOCK_ROWS_LARGE: usize = 64;
/// Average routed rows per expert above which gate/up switches to 64-row co-op B-exchange tiles.
pub const DOWN_LARGE_MIN_ROWS_PER_EXPERT: usize = 24;
/// Average routed rows per expert above which W2 preload switches to 64-row 2-pass epilogue tiles.
pub const DOWN_W2_LARGE_MIN_ROWS_PER_EXPERT: usize = 40;
const GATE_UP_BLOCK_ROWS_ENV: &str = "GLM5_MOE_GATE_UP_BLOCK_ROWS";
const DOWN_BLOCK_ROWS_ENV: &str = "GLM5_MOE_DOWN_BLOCK_ROWS";
/// Output columns of one block: four warps across N, each on one 32-row lane-major weight tile.
pub const BLOCK_COLS: usize = 128;
/// Output columns of the 3-warp gate/up CTA used when `inter` divides 96 but not 128 (e.g. TP8 inter=192).
pub const GATE_UP_WN3_COLS: usize = 3 * TILE_ALIGN;
/// Output columns of one atomic-free W2 CTA: eight warps across N.
pub const DOWN_ATOMIC_FREE_SLICE_COLS: usize = 256;
/// Target 256-col slices per atomic-free W2 pass (1280 cols covers tapered 4-band flex slices in one launch).
pub const DOWN_ATOMIC_FREE_TARGET_SLICES: usize = 5;
/// Base F16 scratch budget for atomic-free W2 (64 MiB covers 4096 rows x 8 routes x 1024 cols).
pub const DOWN_ATOMIC_FREE_BASE_SCRATCH_BYTES: usize = 64 << 20;
/// Hard F16 scratch cap for atomic-free W2 (160 MiB covers 8192 rows x 8 routes x 1280 cols).
pub const DOWN_ATOMIC_FREE_MAX_SCRATCH_BYTES: usize = 160 << 20;
/// Expert rows and reduction widths come in multiples of the lane-major tile.
pub const TILE_ALIGN: usize = 32;
/// CUDA's cap on gridDim.y, which carries the tiles.
pub const MAX_GRID_TILES: usize = 65_535;
/// Bytes the per-route down outputs of one column band may take; 0 when down accumulates directly into `out`.
pub const DOWN_SCRATCH_BYTES: usize = 0;
/// u32 tables of one dispatch per expert (counts, cursors, bounds, two tile prefixes) and their three end entries.
pub const DISPATCH_TABLES_PER_EXPERT: usize = 5;
pub const DISPATCH_TABLE_ENDS: usize = 3;

const F16_BYTES: usize = 2;
const U32_BYTES: usize = 4;
const GROUPED_PROJECTION_COPIES: usize = 3;

/// One prefill call of a rank's routed experts: `inter` is the rank's slice of the intermediate size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillShape {
    pub tokens: usize,
    pub topk: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
}

impl PrefillShape {
    pub const fn routes(&self) -> usize {
        self.tokens * self.topk
    }

    /// Whether the fused kernels take the shape: whole lane-major tiles on both sides and i32 route ids.
    pub fn supported(&self) -> bool {
        let tiled = |n: usize| n >= TILE_ALIGN && n.is_multiple_of(TILE_ALIGN);
        self.tokens > 0
            && self.topk > 0
            && self.experts > 0
            && tiled(self.hidden)
            && tiled(self.inter)
            && self
                .tokens
                .checked_mul(self.topk)
                .is_some_and(|routes| routes <= i32::MAX as usize)
    }
}

/// Routed rows a down tile holds at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DownBlockRows {
    Small,
    Large,
}

impl DownBlockRows {
    pub const fn rows(self) -> usize {
        match self {
            Self::Small => DOWN_BLOCK_ROWS_SMALL,
            Self::Large => DOWN_BLOCK_ROWS_LARGE,
        }
    }

    pub const fn for_gate_up_routes(routes: usize, experts: usize) -> Self {
        if experts > 0 && routes >= DOWN_LARGE_MIN_ROWS_PER_EXPERT.saturating_mul(experts) {
            Self::Large
        } else {
            Self::Small
        }
    }

    pub const fn for_routes(routes: usize, experts: usize) -> Self {
        if experts > 0 && routes >= DOWN_W2_LARGE_MIN_ROWS_PER_EXPERT.saturating_mul(experts) {
            Self::Large
        } else {
            Self::Small
        }
    }
}

fn parse_block_rows_override(raw: Option<&str>) -> Option<DownBlockRows> {
    raw.and_then(|s| s.parse::<DownBlockRows>().ok())
}

fn gate_up_block_rows_override() -> Option<DownBlockRows> {
    static OVERRIDE: OnceLock<Option<DownBlockRows>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        parse_block_rows_override(std::env::var(GATE_UP_BLOCK_ROWS_ENV).ok().as_deref())
    })
}

fn down_block_rows_override() -> Option<DownBlockRows> {
    static OVERRIDE: OnceLock<Option<DownBlockRows>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        parse_block_rows_override(std::env::var(DOWN_BLOCK_ROWS_ENV).ok().as_deref())
    })
}

impl FromStr for DownBlockRows {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().parse::<usize>() {
            Ok(DOWN_BLOCK_ROWS_SMALL) => Ok(Self::Small),
            Ok(DOWN_BLOCK_ROWS_LARGE) => Ok(Self::Large),
            _ => Err(format!(
                "down tile rows take {DOWN_BLOCK_ROWS_SMALL} or {DOWN_BLOCK_ROWS_LARGE}, got `{raw}`"
            )),
        }
    }
}

impl fmt::Display for DownBlockRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.rows())
    }
}

/// A run of hidden columns the down projection writes and the route sum then folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Band {
    pub col0: usize,
    pub cols: usize,
}

/// How one call runs: the gate/up and down tile heights and how many column blocks a down band spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub gate_up_block_rows: DownBlockRows,
    pub down_block_rows: DownBlockRows,
    band_blocks: usize,
    down_scratch: bool,
}

impl PrefillPlan {
    pub fn new(shape: &PrefillShape) -> Self {
        Self::new_with_overrides(
            shape,
            gate_up_block_rows_override(),
            down_block_rows_override(),
        )
    }

    pub fn new_with_overrides(
        shape: &PrefillShape,
        gate_up_override: Option<DownBlockRows>,
        down_override: Option<DownBlockRows>,
    ) -> Self {
        let routes = shape.routes();
        let gate_up_block_rows = gate_up_override
            .unwrap_or_else(|| DownBlockRows::for_gate_up_routes(routes, shape.experts));
        let down_block_rows =
            down_override.unwrap_or_else(|| DownBlockRows::for_routes(routes, shape.experts));
        Self {
            gate_up_block_rows,
            down_block_rows,
            band_blocks: band_blocks(routes, shape.hidden, DOWN_SCRATCH_BYTES),
            down_scratch: DOWN_SCRATCH_BYTES != 0,
        }
    }

    pub fn with_gate_up_block_rows(mut self, rows: DownBlockRows) -> Self {
        self.gate_up_block_rows = rows;
        self
    }

    pub fn with_down_block_rows(mut self, rows: DownBlockRows) -> Self {
        self.down_block_rows = rows;
        self
    }

    pub fn with_band_blocks(mut self, blocks: usize) -> Self {
        self.band_blocks = blocks.max(1);
        self.down_scratch = true;
        self
    }

    /// Columns of the hidden output one band spans.
    pub const fn band_cols(&self) -> usize {
        self.band_blocks * BLOCK_COLS
    }

    pub fn bands(&self, hidden: usize) -> impl Iterator<Item = Band> {
        let band = self.band_cols();
        (0..hidden).step_by(band).map(move |col0| Band {
            col0,
            cols: band.min(hidden - col0),
        })
    }
}

/// Column blocks per down band: as many as `scratch_bytes` of per-route f16 rows hold, evened out over the bands.
pub fn band_blocks(routes: usize, hidden: usize, scratch_bytes: usize) -> usize {
    let total = column_blocks(hidden).max(1);
    if scratch_bytes == 0 {
        return total;
    }
    let fit = (scratch_bytes / (routes.max(1) * F16_BYTES * BLOCK_COLS)).clamp(1, total);
    total.div_ceil(total.div_ceil(fit))
}

pub const fn column_blocks(cols: usize) -> usize {
    cols.div_ceil(BLOCK_COLS)
}

/// F16 elements of per-slot W2 output scratch for atomic-free 256-col down passes.
pub fn down_atomic_free_scratch_halves(routes: usize, hidden: usize) -> usize {
    let total_slices = hidden.div_ceil(DOWN_ATOMIC_FREE_SLICE_COLS).max(1);
    let per_slice_halves = routes.max(1).saturating_mul(DOWN_ATOMIC_FREE_SLICE_COLS);
    let base_cap_halves = DOWN_ATOMIC_FREE_BASE_SCRATCH_BYTES / F16_BYTES;
    let max_cap_halves = DOWN_ATOMIC_FREE_MAX_SCRATCH_BYTES / F16_BYTES;
    let target_halves =
        per_slice_halves.saturating_mul(DOWN_ATOMIC_FREE_TARGET_SLICES.min(total_slices));
    let cap_halves = base_cap_halves.max(target_halves).min(max_cap_halves);
    let pass_slices = (cap_halves / per_slice_halves).clamp(1, total_slices);
    per_slice_halves.saturating_mul(pass_slices)
}

/// Upper bound on the tiles of `routes` rows over `experts`: each expert adds at most one partial tile.
pub const fn max_tiles(routes: usize, experts: usize, block_rows: usize) -> usize {
    routes.div_ceil(block_rows) + experts
}

/// `(first tile, tiles)` of each launch that covers `tiles` grid rows.
pub fn grid_splits(tiles: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..tiles)
        .step_by(MAX_GRID_TILES)
        .map(move |tile0| (tile0, MAX_GRID_TILES.min(tiles - tile0)))
}

pub const fn dispatch_table_len(experts: usize) -> usize {
    DISPATCH_TABLES_PER_EXPERT * experts + DISPATCH_TABLE_ENDS
}

pub const fn dispatch_scratch_len(routes: usize, experts: usize) -> usize {
    dispatch_table_len(experts) + 2 * max_tiles(routes, experts, DOWN_BLOCK_ROWS_SMALL)
}

/// Where the tables of one dispatch sit in its u32 scratch of [`dispatch_table_len`] entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchTables {
    pub counts: usize,
    pub bounds: usize,
    pub gate_up_tiles: usize,
    pub down_tiles: usize,
}

impl DispatchTables {
    /// Counts and cursors take `experts` entries each, then bounds and the two tile prefixes `experts + 1`.
    pub const fn new(experts: usize) -> Self {
        let bounds = 2 * experts;
        Self {
            counts: 0,
            bounds,
            gate_up_tiles: bounds + experts + 1,
            down_tiles: bounds + 2 * (experts + 1),
        }
    }
}

/// Routes sorted by expert: `sorted[bounds[e]..bounds[e + 1]]` are the flat route indices of expert `e`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDispatch {
    pub bounds: Vec<u32>,
    pub sorted: Vec<u32>,
}

/// The dispatch of flat `ids` in route order; the device builds the same bounds and the same route set per expert.
pub fn host_dispatch(ids: &[u32], experts: usize) -> HostDispatch {
    let mut bounds = vec![0u32; experts + 1];
    for &e in ids {
        bounds[e as usize + 1] += 1;
    }
    for e in 0..experts {
        bounds[e + 1] += bounds[e];
    }
    let mut cursors = bounds.clone();
    let mut sorted = vec![0u32; ids.len()];
    for (route, &e) in ids.iter().enumerate() {
        let slot = &mut cursors[e as usize];
        sorted[*slot as usize] = route as u32;
        *slot += 1;
    }
    HostDispatch { bounds, sorted }
}

/// `offsets[e]` = tiles of `block_rows` rows the experts before `e` take; the last entry is the total.
pub fn tile_offsets(bounds: &[u32], block_rows: usize) -> Vec<u32> {
    let mut offsets = Vec::with_capacity(bounds.len());
    let mut tiles = 0u32;
    offsets.push(tiles);
    for pair in bounds.windows(2) {
        tiles += (pair[1] - pair[0]).div_ceil(block_rows as u32);
        offsets.push(tiles);
    }
    offsets
}

/// The expert that owns `tile`, as the kernels search it: the last one whose first tile is at or before it.
pub fn tile_expert(offsets: &[u32], tile: usize) -> usize {
    let (mut lo, mut hi) = (0, offsets.len() - 2);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if offsets[mid] as usize <= tile {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Routed rows the kernels multiply for these bounds: every tile's rows rounded up to whole row blocks.
pub fn executed_rows(bounds: &[u32], block_rows: usize) -> usize {
    bounds
        .windows(2)
        .map(|pair| {
            let rows = (pair[1] - pair[0]) as usize;
            let full = rows / block_rows * block_rows;
            full + (rows - full).next_multiple_of(ROW_BLOCK)
        })
        .sum()
}

/// Rows a kernel that always multiplies whole `block_rows` tiles runs for these bounds.
pub fn padded_rows(bounds: &[u32], block_rows: usize) -> usize {
    bounds
        .windows(2)
        .map(|pair| ((pair[1] - pair[0]) as usize).next_multiple_of(block_rows))
        .sum()
}

/// Device bytes a fused pass allocates: the activation, optional per-route band scratch, the output and the dispatch.
pub fn fused_pass_bytes(shape: &PrefillShape, plan: &PrefillPlan) -> usize {
    let routes = shape.routes();
    let down_bytes = if plan.down_scratch {
        routes * plan.band_cols() * F16_BYTES
    } else {
        0
    };
    routes * shape.inter * F16_BYTES
        + down_bytes
        + shape.tokens * shape.hidden * F16_BYTES
        + (routes + dispatch_table_len(shape.experts)) * U32_BYTES
}

/// Device bytes the grouped path holds at its route sum: gate, up and activation rows, every per-route down row, the
/// output and one dispatch (bounds, tile prefix, sorted routes and their tokens).
pub fn grouped_pass_bytes(shape: &PrefillShape) -> usize {
    let routes = shape.routes();
    GROUPED_PROJECTION_COPIES * routes * shape.inter * F16_BYTES
        + routes * shape.hidden * F16_BYTES
        + shape.tokens * shape.hidden * F16_BYTES
        + 2 * (routes + shape.experts + 1) * U32_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM_EXPERTS: usize = 288;
    const GLM_TOPK: usize = 8;
    const GLM_HIDDEN: usize = 4096;
    const GLM_INTER: usize = 2048;
    const TP4: usize = 4;
    const SEED: u64 = 0x6c6d_3500_2026_1111;
    const ROW_COUNTS: [usize; 6] = [1, 26, 500, 1024, 2048, 4096];

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    fn glm(tokens: usize, world: usize) -> PrefillShape {
        PrefillShape {
            tokens,
            topk: GLM_TOPK,
            experts: GLM_EXPERTS,
            hidden: GLM_HIDDEN,
            inter: GLM_INTER / world,
        }
    }

    /// `topk` distinct experts per token, uniformly.
    fn uniform_routes(tokens: usize, topk: usize, experts: usize, rng: &mut Lcg) -> Vec<u32> {
        let mut ids = Vec::with_capacity(tokens * topk);
        for _ in 0..tokens {
            let start = ids.len();
            while ids.len() < start + topk {
                let e = rng.next() % experts as u32;
                if !ids[start..].contains(&e) {
                    ids.push(e);
                }
            }
        }
        ids
    }

    #[test]
    fn shapes_need_whole_tiles_and_routes() {
        assert!(glm(4096, TP4).supported());
        assert!(glm(1, 8).supported());
        assert!(!glm(0, TP4).supported());
        for (hidden, inter) in [(4096, 80), (4100, 512), (16, 512), (4096, 0)] {
            let shape = PrefillShape {
                hidden,
                inter,
                ..glm(64, TP4)
            };
            assert!(!shape.supported(), "{shape:?}");
        }
        assert!(!PrefillShape {
            topk: 0,
            ..glm(64, TP4)
        }
        .supported());
        assert!(!PrefillShape {
            experts: 0,
            ..glm(64, TP4)
        }
        .supported());
        assert!(!glm(usize::MAX / 4, TP4).supported());
    }

    #[test]
    fn block_row_heuristics_select_m64_at_prefill_density() {
        let gu_edge = DOWN_LARGE_MIN_ROWS_PER_EXPERT * GLM_EXPERTS / GLM_TOPK;
        let dn_edge = DOWN_W2_LARGE_MIN_ROWS_PER_EXPERT * GLM_EXPERTS / GLM_TOPK;
        for tokens in [33, gu_edge - 1, gu_edge, dn_edge - 1, dn_edge, 4096, 8192] {
            let plan = PrefillPlan::new_with_overrides(&glm(tokens, TP4), None, None);
            let expected_gu = if tokens >= gu_edge {
                DownBlockRows::Large
            } else {
                DownBlockRows::Small
            };
            let expected_dn = if tokens >= dn_edge {
                DownBlockRows::Large
            } else {
                DownBlockRows::Small
            };
            assert_eq!(
                plan.gate_up_block_rows, expected_gu,
                "{tokens} tokens gate/up (inter=512)"
            );
            assert_eq!(plan.down_block_rows, expected_dn, "{tokens} tokens down");
            let wide_plan = PrefillPlan::new_with_overrides(&glm(tokens, 2), None, None);
            assert_eq!(
                wide_plan.gate_up_block_rows, expected_gu,
                "{tokens} tokens gate/up (inter=1024)"
            );
        }
    }

    #[test]
    fn gate_up_wn3_inter_uses_m64_when_dense_and_respects_overrides() {
        let tp8_glm53 = PrefillShape {
            inter: 192,
            ..glm(8192, TP4)
        };
        let dense = PrefillPlan::new_with_overrides(&tp8_glm53, None, None);
        assert_eq!(dense.gate_up_block_rows, DownBlockRows::Large);
        assert_eq!(dense.down_block_rows, DownBlockRows::Large);
        let forced = PrefillPlan::new_with_overrides(
            &tp8_glm53,
            parse_block_rows_override(Some("32")),
            parse_block_rows_override(Some("32")),
        );
        assert_eq!(forced.gate_up_block_rows, DownBlockRows::Small);
        assert_eq!(forced.down_block_rows, DownBlockRows::Small);
        let sparse_tp8 = PrefillShape {
            inter: 192,
            ..glm(128, TP4)
        };
        assert_eq!(
            PrefillPlan::new_with_overrides(&sparse_tp8, None, None).gate_up_block_rows,
            DownBlockRows::Small
        );
    }

    #[test]
    fn down_tile_rows_parse_and_print() {
        for rows in [DownBlockRows::Small, DownBlockRows::Large] {
            assert_eq!(rows.to_string().parse::<DownBlockRows>(), Ok(rows));
        }
        assert_eq!(" 64 ".parse::<DownBlockRows>(), Ok(DownBlockRows::Large));
        assert_eq!(
            "48".parse::<DownBlockRows>(),
            Err("down tile rows take 32 or 64, got `48`".to_string())
        );
        assert!("wide".parse::<DownBlockRows>().is_err());
    }

    #[test]
    fn bands_cover_the_hidden_columns_within_the_scratch() {
        const TEST_SCRATCH_BYTES: usize = 256 << 20;
        for (tokens, want_cols) in [
            (33, 4096),
            (1024, 4096),
            (2048, 4096),
            (4096, 4096),
            (8192, 2048),
            (16_384, 1024),
            (262_144, 128),
        ] {
            let shape = glm(tokens, TP4);
            let default_plan = PrefillPlan::new(&shape);
            assert_eq!(default_plan.band_cols(), shape.hidden, "{tokens} tokens");
            let plan = default_plan.with_band_blocks(band_blocks(
                shape.routes(),
                shape.hidden,
                TEST_SCRATCH_BYTES,
            ));
            assert_eq!(plan.band_cols(), want_cols, "{tokens} tokens");
            let bands: Vec<Band> = plan.bands(shape.hidden).collect();
            assert_eq!(bands[0].col0, 0);
            for pair in bands.windows(2) {
                assert_eq!(pair[0].col0 + pair[0].cols, pair[1].col0);
            }
            let last = bands.last().unwrap();
            assert_eq!(last.col0 + last.cols, shape.hidden);
            assert!(bands.iter().all(|b| b.cols <= plan.band_cols()));
            let scratch = shape.routes() * plan.band_cols() * F16_BYTES;
            assert!(scratch <= TEST_SCRATCH_BYTES || plan.band_cols() == BLOCK_COLS);
        }
    }

    #[test]
    fn bands_are_evened_and_a_ragged_width_ends_short() {
        const TEST_SCRATCH_BYTES: usize = 256 << 20;
        // 32 blocks at 12 a band would run 12, 12, 8; three bands of 11 hold less scratch.
        let routes = TEST_SCRATCH_BYTES / (12 * BLOCK_COLS * F16_BYTES);
        assert_eq!(band_blocks(routes, GLM_HIDDEN, TEST_SCRATCH_BYTES), 11);
        let plan = PrefillPlan::new(&glm(64, TP4)).with_band_blocks(2);
        let bands: Vec<Band> = plan.bands(608).collect();
        assert_eq!(
            bands,
            [
                Band { col0: 0, cols: 256 },
                Band {
                    col0: 256,
                    cols: 256
                },
                Band {
                    col0: 512,
                    cols: 96
                },
            ]
        );
        assert_eq!(plan.with_band_blocks(0).band_cols(), BLOCK_COLS);
    }

    #[test]
    fn grid_splits_cover_every_tile_once() {
        for tiles in [
            0,
            1,
            MAX_GRID_TILES - 1,
            MAX_GRID_TILES,
            MAX_GRID_TILES + 1,
            200_000,
        ] {
            let splits: Vec<_> = grid_splits(tiles).collect();
            let mut next = 0;
            for &(tile0, count) in &splits {
                assert_eq!(tile0, next);
                assert!((1..=MAX_GRID_TILES).contains(&count));
                next += count;
            }
            assert_eq!(next, tiles);
            assert_eq!(splits.len(), tiles.div_ceil(MAX_GRID_TILES));
        }
    }

    #[test]
    fn dispatch_sorts_routes_by_expert_in_route_order() {
        let ids = [3, 1, 3, 0, 1, 3, 3, 1];
        let d = host_dispatch(&ids, 5);
        assert_eq!(d.bounds, [0, 1, 4, 4, 8, 8]);
        assert_eq!(d.sorted, [3, 1, 4, 7, 0, 2, 5, 6]);
    }

    #[test]
    fn dispatch_is_a_permutation_grouped_by_expert() {
        let mut rng = Lcg(SEED);
        for tokens in ROW_COUNTS {
            let ids = uniform_routes(tokens, GLM_TOPK, GLM_EXPERTS, &mut rng);
            let d = host_dispatch(&ids, GLM_EXPERTS);
            assert_eq!(d.bounds[GLM_EXPERTS] as usize, ids.len());
            let mut seen = vec![false; ids.len()];
            for e in 0..GLM_EXPERTS {
                let segment = &d.sorted[d.bounds[e] as usize..d.bounds[e + 1] as usize];
                assert!(segment.windows(2).all(|w| w[0] < w[1]));
                for &route in segment {
                    assert_eq!(ids[route as usize] as usize, e);
                    assert!(!std::mem::replace(&mut seen[route as usize], true));
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    #[test]
    fn every_tile_finds_its_expert_and_the_bound_holds() {
        let mut rng = Lcg(SEED);
        for tokens in ROW_COUNTS {
            let ids = uniform_routes(tokens, GLM_TOPK, GLM_EXPERTS, &mut rng);
            let d = host_dispatch(&ids, GLM_EXPERTS);
            for block_rows in [
                GATE_UP_BLOCK_ROWS,
                DOWN_BLOCK_ROWS_SMALL,
                DOWN_BLOCK_ROWS_LARGE,
            ] {
                let offsets = tile_offsets(&d.bounds, block_rows);
                let tiles = offsets[GLM_EXPERTS] as usize;
                assert!(tiles <= max_tiles(ids.len(), GLM_EXPERTS, block_rows));
                let mut rows = 0;
                for tile in 0..tiles {
                    let e = tile_expert(&offsets, tile);
                    let first = (tile - offsets[e] as usize) * block_rows;
                    let left = (d.bounds[e + 1] - d.bounds[e]) as usize - first;
                    assert!(left > 0, "tile {tile} of expert {e} is empty");
                    rows += left.min(block_rows);
                }
                assert_eq!(rows, ids.len());
            }
        }
    }

    #[test]
    fn empty_experts_own_no_tiles() {
        let bounds = [0, 0, 70, 70, 70, 71, 71];
        let offsets = tile_offsets(&bounds, DOWN_BLOCK_ROWS_LARGE);
        assert_eq!(offsets, [0, 0, 2, 2, 2, 3, 3]);
        assert_eq!(tile_expert(&offsets, 0), 1);
        assert_eq!(tile_expert(&offsets, 1), 1);
        assert_eq!(tile_expert(&offsets, 2), 4);
        assert_eq!(executed_rows(&bounds, DOWN_BLOCK_ROWS_LARGE), 64 + 8 + 8);
        assert_eq!(padded_rows(&bounds, DOWN_BLOCK_ROWS_LARGE), 128 + 64);
        assert_eq!(executed_rows(&bounds, GATE_UP_BLOCK_ROWS), 64 + 8 + 8);
    }

    #[test]
    fn row_blocks_cut_the_tile_padding_of_small_passes() {
        let mut rng = Lcg(SEED);
        // (tokens, whole-64-row-tile padding at least, row-block padding at most)
        for (tokens, padded_min, executed_max) in
            [(1024, 2.0, 1.35), (2048, 1.25, 1.18), (4096, 1.12, 1.10)]
        {
            let ids = uniform_routes(tokens, GLM_TOPK, GLM_EXPERTS, &mut rng);
            let d = host_dispatch(&ids, GLM_EXPERTS);
            let useful = ids.len() as f64;
            let padded = padded_rows(&d.bounds, DOWN_BLOCK_ROWS_LARGE) as f64 / useful;
            for block_rows in [GATE_UP_BLOCK_ROWS, DOWN_BLOCK_ROWS_LARGE] {
                let executed = executed_rows(&d.bounds, block_rows) as f64 / useful;
                assert!(
                    padded >= padded_min && executed <= executed_max && executed >= 1.0,
                    "{tokens} tokens, {block_rows}-row tiles: padded {padded:.3}, executed {executed:.3}"
                );
            }
        }
    }

    #[test]
    fn dispatch_tables_do_not_overlap() {
        let t = DispatchTables::new(GLM_EXPERTS);
        assert_eq!(t.counts, 0);
        assert_eq!(t.bounds, 2 * GLM_EXPERTS);
        assert_eq!(t.gate_up_tiles, t.bounds + GLM_EXPERTS + 1);
        assert_eq!(t.down_tiles, t.gate_up_tiles + GLM_EXPERTS + 1);
        assert_eq!(
            t.down_tiles + GLM_EXPERTS + 1,
            dispatch_table_len(GLM_EXPERTS)
        );
    }

    #[test]
    fn a_fused_pass_runs_one_full_down_band_below_grouped_bytes_at_4096_rows() {
        let shape = glm(4096, TP4);
        let plan = PrefillPlan::new(&shape);
        let routes = shape.routes();
        assert_eq!(plan.band_cols(), GLM_HIDDEN);
        assert_eq!(routes * shape.inter * F16_BYTES, 32 << 20);
        let fused = fused_pass_bytes(&shape, &plan);
        let grouped = grouped_pass_bytes(&shape);
        assert_eq!(
            fused,
            (64 << 20) + (routes + dispatch_table_len(GLM_EXPERTS)) * U32_BYTES
        );
        assert_eq!(
            grouped,
            (384 << 20) + 2 * (routes + GLM_EXPERTS + 1) * U32_BYTES
        );
        assert!(fused + (319 << 20) < grouped);
    }

    #[test]
    fn a_fused_pass_never_holds_more_than_the_grouped_one() {
        for world in [1, 2, 4, 8] {
            for tokens in [1, 26, 100, 864, 1024, 2048, 4096, 8192, 16_384] {
                let shape = glm(tokens, world);
                let fused = fused_pass_bytes(&shape, &PrefillPlan::new(&shape));
                assert!(
                    fused <= grouped_pass_bytes(&shape),
                    "TP{world}, {tokens} tokens"
                );
            }
        }
    }

    #[test]
    fn atomic_free_w2_scratch_sizes_up_to_8192_rows() {
        for (tokens, want_slices) in [
            (33usize, 16usize),
            (1024, 16),
            (2048, 8),
            (4096, 5),
            (8192, 5),
            (16_384, 2),
        ] {
            let routes = tokens * GLM_TOPK;
            let halves = down_atomic_free_scratch_halves(routes, GLM_HIDDEN);
            assert_eq!(
                halves,
                routes * want_slices * DOWN_ATOMIC_FREE_SLICE_COLS,
                "{tokens} tokens"
            );
            assert!(halves * F16_BYTES <= DOWN_ATOMIC_FREE_MAX_SCRATCH_BYTES);
        }
        let tiny_routes = 33 * GLM_TOPK;
        assert_eq!(
            down_atomic_free_scratch_halves(tiny_routes, 64),
            tiny_routes * DOWN_ATOMIC_FREE_SLICE_COLS
        );
    }
}
