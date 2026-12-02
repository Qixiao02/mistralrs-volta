//! Which tensor-parallel rank scores which part of an MLA index step. The indexer is replicated on every rank, so the
//! ranks can share its work; they all evaluate these functions on the same inputs and so agree on every step's launches
//! and collectives.

use std::ops::Range;

use super::super::tuning::{IndexDecode, IndexShard};

pub(crate) const KPOOL: usize = 4;
pub(crate) const TOPK_POOLS: usize = 512;
pub(crate) const INDEX_SUBTILE_ROWS: usize = 128;
const SCORE_BYTES: usize = std::mem::size_of::<f32>();
const SCORE_STRIDE_ALIGN: usize = 4;
/// Rows share their index once they see this many pools; below it the gather of the selections costs more than it saves.
pub(crate) const ROW_SHARE_MIN_POOLS: usize = 1024;
/// On 8-way TP, 8x scoring speedup amortizes selection gather as soon as indexing goes sparse.
pub(crate) const ROW_SHARE_MIN_POOLS_WORLD8: usize = TOPK_POOLS + 1;
const ROW_SHARE_WIDE_WORLD: usize = 8;
/// Steps of fewer rows are scored by every rank.
pub(crate) const ROW_SHARE_MIN_ROWS: usize = 64;
/// A single-row step splits its pools once its scores need this many slots, which is a context past 131,072 tokens;
/// below it the exchange of the candidates costs about what a quarter of the key read saves.
pub(crate) const POOL_SHARD_MIN_STRIDE: usize = 65_536;
/// A rank's run of pools starts on a multiple of the pools a score block covers per pass, so a pool keeps its tile slot.
pub(crate) const POOL_SHARD_ALIGN: usize = 64;
/// Scores one top-k block selects from.
pub(crate) const TOPK_CHUNK: usize = 8192;
/// Most candidate chunks the merge block takes.
pub(crate) const MERGE_MAX_CHUNKS: usize = 16;
/// f32 fields of a candidate: the two halves of its order key and its pool + 1, zero for none.
pub(crate) const CANDIDATE_FIELDS: usize = 3;
pub(crate) const INDEX_DECODE_ISLAND_TP4_ENV: &str = "GLM5_INDEX_DECODE_ISLAND_TP4";
pub(crate) const DUAL_ISLAND_WORLD: usize = 8;

pub(crate) fn index_decode_island_tp4_enabled_from(raw: Option<&str>, world: usize) -> bool {
    if world != DUAL_ISLAND_WORLD {
        return false;
    }
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => false,
        Some(s) if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") => false,
        Some("1") => true,
        Some(s) if s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") => true,
        _ => true,
    }
}

#[cfg(all(feature = "cuda", feature = "nccl", feature = "v100"))]
pub(crate) fn index_decode_island_tp4_enabled(world: usize) -> bool {
    index_decode_island_tp4_enabled_from(
        std::env::var(INDEX_DECODE_ISLAND_TP4_ENV).ok().as_deref(),
        world,
    )
}

pub(crate) fn sharded_kpool_local_pools(
    global_pools: usize,
    shard_world: usize,
    shard_rank: usize,
) -> usize {
    if shard_world <= 1 {
        global_pools
    } else if global_pools > shard_rank {
        (global_pools - 1 - shard_rank) / shard_world + 1
    } else {
        0
    }
}

pub(crate) fn sharded_kpool_global_pool(
    local_pool: usize,
    shard_world: usize,
    shard_rank: usize,
) -> usize {
    if shard_world <= 1 {
        local_pool
    } else {
        local_pool * shard_world + shard_rank
    }
}

/// The indexer's place in its tensor-parallel group and the switches that may split its work over the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndexSharding {
    pub rank: usize,
    pub world: usize,
    pub decode_rank: usize,
    pub decode_world: usize,
    pub rows: IndexShard,
    pub decode: IndexDecode,
    pub gpu_id: Option<usize>,
}

/// What sizes the steps of a prefill pass: its sequences, the pools its last row sees, the score scratch a rank may take
/// and the most rows of a step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrefillPass {
    pub batch: usize,
    pub pools: usize,
    pub score_bytes: usize,
    pub max_rows: usize,
}

/// One step: `tokens` new tokens of each of `batch` sequences that hold `past` tokens; `verify` marks a verify pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexStep {
    pub batch: usize,
    pub tokens: usize,
    pub past: usize,
    pub verify: bool,
}

impl IndexStep {
    fn rows(self) -> usize {
        self.batch * self.tokens
    }

    fn pools(self) -> usize {
        (self.past + self.tokens) / KPOOL
    }
}

/// Who scores a step's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexRoute {
    /// No row sees more pools than the top-k keeps.
    Dense,
    /// Every rank scores every row over every pool.
    Replicated,
    /// Each rank scores a share of the rows; the selections are gathered.
    RowShares(RowShares),
    /// Each rank scores a run of the single row's pools; the candidates are exchanged and merged.
    PoolShards(PoolShards),
}

impl IndexSharding {
    pub(crate) fn new(rank: usize, world: usize, rows: IndexShard, decode: IndexDecode) -> Self {
        Self {
            rank,
            world,
            decode_rank: rank,
            decode_world: world,
            rows,
            decode,
            gpu_id: None,
        }
    }

    // Dual-island HTP8 keeps kpool replicated so single-row decode shards within the 4-GPU NVLink2 island.
    pub(crate) fn with_decode_group(mut self, decode_rank: usize, decode_world: usize) -> Self {
        self.decode_rank = decode_rank;
        self.decode_world = decode_world;
        self
    }

    #[cfg(feature = "v100")]
    pub(crate) fn with_gpu_id(mut self, gpu_id: Option<usize>) -> Self {
        self.gpu_id = gpu_id;
        self
    }

    fn configured_kpool_shard_world(self) -> usize {
        #[cfg(feature = "v100")]
        if let Some(gpu_id) = self.gpu_id {
            return super::cold_tier::configured_kpool_shard_world_for_gpu(gpu_id);
        }
        1
    }

    fn shares_rows(self, pools: usize) -> bool {
        let min_pools = if self.world >= ROW_SHARE_WIDE_WORLD {
            ROW_SHARE_MIN_POOLS_WORLD8
        } else {
            ROW_SHARE_MIN_POOLS
        };
        self.world > 1 && self.rows == IndexShard::Rows && pools >= min_pools
    }

    /// Tokens per sequence of each step of `pass`. Sub-tiled scoring caps live score rows at `INDEX_SUBTILE_ROWS`.
    pub(crate) fn prefill_step_tokens(self, pass: PrefillPass) -> usize {
        let aligned_pools = pass.pools.max(1).next_multiple_of(SCORE_STRIDE_ALIGN);
        let fit = pass.score_bytes / (SCORE_BYTES * aligned_pools);
        let rows = if fit >= INDEX_SUBTILE_ROWS {
            pass.max_rows
        } else if self.shares_rows(pass.pools) && fit >= ROW_SHARE_MIN_ROWS {
            self.world * (fit & !3)
        } else {
            fit
        };
        (pass.max_rows.min(rows) / pass.batch).max(1)
    }

    pub(crate) fn route(self, step: IndexStep) -> IndexRoute {
        let pools = step.pools();
        if pools <= TOPK_POOLS {
            return IndexRoute::Dense;
        }
        if step.verify {
            return IndexRoute::Replicated;
        }
        let kpool_world = self.configured_kpool_shard_world();
        let shards = match step.rows() {
            1 if kpool_world > 1 => Some(IndexRoute::PoolShards(PoolShards {
                world: kpool_world,
                capacity: pools.div_ceil(kpool_world).max(1),
                chunks: 1,
            })),
            1 => self
                .pool_shards(pools.next_power_of_two())
                .map(IndexRoute::PoolShards),
            rows if step.tokens > 1 && rows >= ROW_SHARE_MIN_ROWS && self.shares_rows(pools) => {
                Some(IndexRoute::RowShares(RowShares::new(
                    rows,
                    step.tokens,
                    self.world,
                )))
            }
            _ => None,
        };
        shards.unwrap_or(IndexRoute::Replicated)
    }

    /// The split of a single row's pools whose scores take `stride` slots, when the ranks split them.
    pub(crate) fn pool_shards(self, stride: usize) -> Option<PoolShards> {
        let world = self.decode_world;
        if world < 2
            || self.decode != IndexDecode::Sharded
            || stride < POOL_SHARD_MIN_STRIDE
            || !stride.is_multiple_of(world * POOL_SHARD_ALIGN)
        {
            return None;
        }
        let capacity = stride / world;
        let chunks = capacity.div_ceil(TOPK_CHUNK);
        (world * chunks <= MERGE_MAX_CHUNKS).then_some(PoolShards {
            world,
            capacity,
            chunks,
        })
    }
}

/// Symmetric folded shares of a step's rows so every rank sees the same causal pool sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowShares {
    rows: usize,
    half: usize,
    world: usize,
}

impl RowShares {
    /// The shares of the `rows` rows of a step of `tokens` tokens per sequence over `world` ranks.
    pub(crate) fn new(rows: usize, tokens: usize, world: usize) -> Self {
        let half = rows.div_ceil(2 * world);
        let half = if tokens.is_multiple_of(2) {
            half.next_multiple_of(2)
        } else {
            half
        };
        Self { rows, half, world }
    }

    pub(crate) fn rows(self) -> usize {
        self.rows
    }

    pub(crate) fn half(self) -> usize {
        self.half
    }

    pub(crate) fn world(self) -> usize {
        self.world
    }

    pub(crate) fn share(self) -> usize {
        2 * self.half
    }

    pub(crate) fn halves_of_rank(self, rank: usize) -> (Range<usize>, Range<usize>) {
        let block = |b: usize| {
            let start = (b * self.half).min(self.rows);
            start..((b + 1) * self.half).min(self.rows)
        };
        (block(rank), block(2 * self.world - 1 - rank))
    }

    pub(crate) fn scored_of_rank(self, rank: usize) -> usize {
        let (front, back) = self.halves_of_rank(rank);
        front.len() + back.len()
    }

    pub(crate) fn unfold_source_row(self, row: usize) -> usize {
        let b = row / self.half;
        let in_half = row % self.half;
        let src_half = if b < self.world {
            2 * b
        } else {
            2 * (2 * self.world - 1 - b) + 1
        };
        src_half * self.half + in_half
    }
}

/// The part of a share inside one sequence: `tokens` rows from row `row` of the step, the step's tokens from `first` of
/// sequence `seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowWindow {
    pub seq: usize,
    pub first: usize,
    pub tokens: usize,
    pub row: usize,
}

/// `rows` of a step whose rows are sequence-major with `tokens` per sequence, cut at the sequence boundaries.
pub(crate) fn sequence_windows(rows: Range<usize>, tokens: usize) -> Vec<RowWindow> {
    let mut windows = Vec::new();
    let mut row = rows.start;
    while row < rows.end {
        let (seq, first) = (row / tokens, row % tokens);
        let len = (tokens - first).min(rows.end - row);
        windows.push(RowWindow {
            seq,
            first,
            tokens: len,
            row,
        });
        row += len;
    }
    windows
}

/// The split of a single row's pooled keys over the ranks. Each rank scores one run of pools, sized on the device from
/// the pools the row sees, into a scratch of `capacity` slots and selects its candidates in `chunks` chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolShards {
    pub world: usize,
    pub capacity: usize,
    pub chunks: usize,
}

impl PoolShards {
    /// Candidate chunks of all ranks, in pool order.
    pub(crate) fn slots(self) -> usize {
        self.world * self.chunks
    }

    /// f32 elements of the candidates of all ranks.
    pub(crate) fn candidate_elems(self) -> usize {
        self.slots() * CANDIDATE_FIELDS * TOPK_POOLS
    }

    /// The pools `rank` scores of a row that sees `visible`; the kernels compute the same run from the device past.
    pub(crate) fn run(self, rank: usize, visible: usize) -> Range<usize> {
        let share = visible
            .div_ceil(self.world)
            .next_multiple_of(POOL_SHARD_ALIGN)
            .min(self.capacity);
        let start = (rank * share).min(visible);
        start..(start + share).min(visible)
    }
}

/// Minimum tokens in a prefill score pass before dispatching the SM70 key-stationary indexer kernel.
pub(crate) const KS_PREFILL_MIN_TOKENS: usize = 16;
pub(crate) const KS_SINGLE_VERIFY_MIN_TOKENS: usize = 3;
pub(crate) const KS_SINGLE_VERIFY_MAX_TOKENS: usize = 260;

pub(crate) const fn should_use_ks_prefill_score(
    tokens: usize,
    has_device_past: bool,
    tree_mode: bool,
) -> bool {
    !has_device_past && !tree_mode && tokens >= KS_PREFILL_MIN_TOKENS
}

#[cfg(test)]
pub(crate) const fn should_use_ks_single_verify_score(batch: usize, tokens: usize) -> bool {
    batch == 1 && tokens >= KS_SINGLE_VERIFY_MIN_TOKENS && tokens <= KS_SINGLE_VERIFY_MAX_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCORE_BYTES_WIDE: usize = 128 << 20;
    const SCORE_BYTES_TIGHT: usize = 32 << 20;
    const MAX_ROWS: usize = 4096;
    const SIGN_BIT: u32 = 0x8000_0000;
    const KEY_HALF_BITS: u32 = 16;
    const KEY_HALF_MASK: u32 = 0xffff;

    fn tp(world: usize) -> IndexSharding {
        IndexSharding::new(0, world, IndexShard::Rows, IndexDecode::Sharded)
    }

    fn solo() -> IndexSharding {
        tp(1)
    }

    fn off(world: usize) -> IndexSharding {
        IndexSharding::new(0, world, IndexShard::Off, IndexDecode::Replicated)
    }

    fn step(batch: usize, tokens: usize, past: usize) -> IndexStep {
        IndexStep {
            batch,
            tokens,
            past,
            verify: false,
        }
    }

    fn shared_rows(route: IndexRoute) -> Option<usize> {
        match route {
            IndexRoute::RowShares(shares) => Some(shares.rows()),
            _ => None,
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: usize) -> usize {
            self.next() as usize % n
        }
    }

    #[test]
    fn ks_prefill_score_dispatch_bounds_and_modes() {
        assert!(!should_use_ks_prefill_score(1, false, false));
        assert!(!should_use_ks_prefill_score(
            KS_PREFILL_MIN_TOKENS - 1,
            false,
            false
        ));
        assert!(should_use_ks_prefill_score(
            KS_PREFILL_MIN_TOKENS,
            false,
            false
        ));
        assert!(should_use_ks_prefill_score(512, false, false));
        assert!(!should_use_ks_prefill_score(512, true, false));
        assert!(!should_use_ks_prefill_score(512, false, true));

        // Under Hierarchical-TP8 MLA DCP=2 (island_world = 4), prefill RowShare windows of >= 64 rows hit KS.
        let island_idx = tp(4);
        let route = island_idx.route(step(1, 512, 8192));
        let IndexRoute::RowShares(shares) = route else {
            panic!("expected RowShares for 512-row prefill at past=8192");
        };
        for rank in 0..4 {
            let (front, back) = shares.halves_of_rank(rank);
            for range in [front, back] {
                for w in sequence_windows(range, 512) {
                    assert!(should_use_ks_prefill_score(w.tokens, false, false));
                }
            }
        }
    }

    #[test]
    fn row_shares_cover_every_row_once_symmetrically() {
        for world in [2, 4, 8] {
            for tokens in [2, 3, 7, 64, 255, 256, 1000, 4096] {
                for batch in [1, 2, 3, 4, 8] {
                    let rows = batch * tokens;
                    let shares = RowShares::new(rows, tokens, world);
                    let mut gathered = vec![usize::MAX; world * shares.share()];
                    let mut seen = vec![0usize; rows];
                    for rank in 0..world {
                        let (front, back) = shares.halves_of_rank(rank);
                        assert!(front.end <= back.start, "{world} {batch}x{tokens}");
                        assert!(front.len() <= shares.half() && back.len() <= shares.half());
                        let base = rank * shares.share();
                        for (i, r) in front.enumerate() {
                            seen[r] += 1;
                            gathered[base + i] = r;
                        }
                        for (i, r) in back.enumerate() {
                            seen[r] += 1;
                            gathered[base + shares.half() + i] = r;
                        }
                    }
                    assert!(seen.iter().all(|&c| c == 1), "{world} {batch}x{tokens}");
                    for row in 0..rows {
                        assert_eq!(gathered[shares.unfold_source_row(row)], row);
                    }
                }
            }
        }
        let balanced = RowShares::new(4096, 4096, 4);
        let sums: Vec<usize> = (0..4)
            .map(|r| {
                let (f, b) = balanced.halves_of_rank(r);
                f.sum::<usize>() + b.sum::<usize>()
            })
            .collect();
        assert!(sums.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn even_steps_keep_token_pairs_whole() {
        for world in [2, 4, 8] {
            for tokens in [2, 6, 64, 250, 4096] {
                for batch in [1, 3, 4] {
                    let shares = RowShares::new(batch * tokens, tokens, world);
                    for rank in 0..world {
                        let (front, back) = shares.halves_of_rank(rank);
                        for half_range in [front, back] {
                            for window in sequence_windows(half_range, tokens) {
                                assert_eq!(
                                    window.first % 2,
                                    0,
                                    "{world} {batch}x{tokens} {window:?}"
                                );
                                assert_eq!(
                                    window.tokens % 2,
                                    0,
                                    "{world} {batch}x{tokens} {window:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn windows_stay_inside_one_sequence_and_tile_the_share() {
        for (rows, tokens) in [
            (0..10, 4),
            (3..17, 5),
            (8..8, 4),
            (5..6, 1),
            (0..4096, 1024),
        ] {
            let windows = sequence_windows(rows.clone(), tokens);
            let mut row = rows.start;
            for window in &windows {
                assert_eq!(window.row, row);
                assert_eq!(window.seq * tokens + window.first, row);
                assert!(window.tokens > 0 && window.first + window.tokens <= tokens);
                row += window.tokens;
            }
            assert_eq!(row, rows.end.max(rows.start));
        }
        assert_eq!(
            sequence_windows(3..9, 4),
            vec![
                RowWindow {
                    seq: 0,
                    first: 3,
                    tokens: 1,
                    row: 3
                },
                RowWindow {
                    seq: 1,
                    first: 0,
                    tokens: 4,
                    row: 4
                },
                RowWindow {
                    seq: 2,
                    first: 0,
                    tokens: 1,
                    row: 8
                },
            ]
        );
    }

    #[test]
    fn routes_follow_the_step_shape() {
        let four = tp(4);
        assert_eq!(four.route(step(1, 2051, 0)), IndexRoute::Dense);
        assert_eq!(four.route(step(1, 1, 2050)), IndexRoute::Dense);
        assert_eq!(four.route(step(1, 1, 2051)), IndexRoute::Replicated);
        assert_eq!(four.route(step(1, 4092, 0)), IndexRoute::Replicated);
        assert_eq!(shared_rows(four.route(step(1, 4096, 0))), Some(4096));
        assert_eq!(four.route(step(1, 63, 9000)), IndexRoute::Replicated);
        assert_eq!(four.route(step(8, 1, 140_000)), IndexRoute::Replicated);
        assert_eq!(shared_rows(four.route(step(1, 4096, 4096))), Some(4096));
        assert_eq!(shared_rows(four.route(step(4, 16, 100_000))), Some(64));
        assert_eq!(shared_rows(four.route(step(4, 16, 4000))), None);
        assert_eq!(shared_rows(four.route(step(4, 16, 8000))), Some(64));
        assert_eq!(four.route(step(1, 1, 131_074)), IndexRoute::Replicated);
        assert_eq!(
            four.route(step(1, 1, 131_075)),
            IndexRoute::PoolShards(PoolShards {
                world: 4,
                capacity: 16_384,
                chunks: 2
            })
        );
        let verify = IndexStep {
            verify: true,
            ..step(1, 1, 140_000)
        };
        assert_eq!(four.route(verify), IndexRoute::Replicated);
        let verify_rows = IndexStep {
            verify: true,
            ..step(1, 8, 140_000)
        };
        assert_eq!(four.route(verify_rows), IndexRoute::Replicated);
        for sharding in [solo(), off(4)] {
            for s in [
                step(1, 4096, 8192),
                step(1, 1, 140_000),
                step(4, 256, 262_144),
            ] {
                assert_eq!(
                    sharding.route(s),
                    IndexRoute::Replicated,
                    "{sharding:?} {s:?}"
                );
            }
        }
    }

    #[test]
    fn switches_act_alone() {
        let rows_only = IndexSharding::new(0, 4, IndexShard::Rows, IndexDecode::Replicated);
        let decode_only = IndexSharding::new(0, 4, IndexShard::Off, IndexDecode::Sharded);
        assert_eq!(rows_only.route(step(1, 1, 140_000)), IndexRoute::Replicated);
        assert!(matches!(
            rows_only.route(step(1, 4096, 8192)),
            IndexRoute::RowShares(_)
        ));
        assert_eq!(
            decode_only.route(step(1, 4096, 8192)),
            IndexRoute::Replicated
        );
        assert!(matches!(
            decode_only.route(step(1, 1, 140_000)),
            IndexRoute::PoolShards(_)
        ));
    }

    #[test]
    fn subtile_rule_keeps_4096_row_steps_past_128k() {
        for sharding in [solo(), off(4)] {
            for batch in [1usize, 3, 4, 8] {
                for pools in [0usize, 1, 500, 2048, 16_384, 35_840, 65_536, 300_000] {
                    for score_bytes in [SCORE_BYTES_TIGHT, SCORE_BYTES_WIDE] {
                        let aligned = pools.max(1).next_multiple_of(SCORE_STRIDE_ALIGN);
                        let fit = score_bytes / (SCORE_BYTES * aligned);
                        let rows = if fit >= INDEX_SUBTILE_ROWS {
                            MAX_ROWS
                        } else {
                            MAX_ROWS.min(fit)
                        };
                        let pass = PrefillPass {
                            batch,
                            pools,
                            score_bytes,
                            max_rows: MAX_ROWS,
                        };
                        assert_eq!(sharding.prefill_step_tokens(pass), (rows / batch).max(1));
                    }
                }
            }
        }
    }

    #[test]
    fn shared_passes_avoid_128k_split_cliff_and_bound_extreme_contexts() {
        let four = tp(4);
        let pass = |batch, tokens: usize, score_bytes| PrefillPass {
            batch,
            pools: tokens / KPOOL,
            score_bytes,
            max_rows: MAX_ROWS,
        };
        assert_eq!(
            four.prefill_step_tokens(pass(1, 143_360, SCORE_BYTES_TIGHT)),
            4096
        );
        assert_eq!(
            four.prefill_step_tokens(pass(1, 262_144, SCORE_BYTES_TIGHT)),
            4096
        );
        assert_eq!(
            four.prefill_step_tokens(pass(1, 1_048_576, SCORE_BYTES_WIDE)),
            4096
        );
        assert_eq!(
            off(4).prefill_step_tokens(pass(4, 524_288, SCORE_BYTES_TIGHT)),
            16
        );
        assert_eq!(
            four.prefill_step_tokens(pass(4, 524_288, SCORE_BYTES_TIGHT)),
            64
        );
        assert_eq!(
            four.prefill_step_tokens(pass(1, 1 << 22, SCORE_BYTES_TIGHT)),
            8
        );
    }

    fn worst_scratch(
        sharding: IndexSharding,
        batch: usize,
        past: usize,
        tokens: usize,
        bytes: usize,
    ) -> usize {
        let pass = PrefillPass {
            batch,
            pools: (past + tokens) / KPOOL,
            score_bytes: bytes,
            max_rows: MAX_ROWS,
        };
        let step_tokens = sharding.prefill_step_tokens(pass);
        let (mut done, mut worst) = (0, 0);
        while done < tokens {
            let len = step_tokens.min(tokens - done);
            let s = step(batch, len, past + done);
            let stride = s.pools().max(1).next_multiple_of(SCORE_STRIDE_ALIGN);
            let slots = match sharding.route(s) {
                IndexRoute::Dense => 0,
                IndexRoute::RowShares(shares) => {
                    assert_eq!(shares.rows(), batch * len);
                    shares.share().min(INDEX_SUBTILE_ROWS) * stride
                }
                IndexRoute::Replicated if len == 1 => 0,
                IndexRoute::Replicated => (batch * len).min(INDEX_SUBTILE_ROWS) * stride,
                IndexRoute::PoolShards(shards) => {
                    assert_eq!(batch * len, 1);
                    shards.capacity
                }
            };
            worst = worst.max(slots * SCORE_BYTES);
            done += len;
        }
        worst
    }

    #[test]
    fn no_step_outgrows_the_score_scratch() {
        for sharding in [tp(2), tp(4), tp(8), off(4), solo()] {
            for batch in [1, 2, 4, 8] {
                for past in [
                    0, 1900, 2040, 8000, 8190, 65_536, 261_600, 1_000_000, 3_000_000,
                ] {
                    for tokens in [1, 2, 3, 63, 64, 65, 250, 256, 1000, 4096, 5001, 10_000] {
                        for bytes in [SCORE_BYTES_TIGHT, SCORE_BYTES_WIDE] {
                            let worst = worst_scratch(sharding, batch, past, tokens, bytes);
                            assert!(
                                worst <= bytes,
                                "{sharding:?} {batch}x{tokens} after {past}: {worst} of {bytes} bytes"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pool_shards_exist_for_long_single_rows_only() {
        let shards = |world, stride| tp(world).pool_shards(stride);
        assert_eq!(shards(4, 32_768), None);
        assert_eq!(
            shards(4, 65_536),
            Some(PoolShards {
                world: 4,
                capacity: 16_384,
                chunks: 2
            })
        );
        assert_eq!(
            shards(4, 131_072).map(|s| (s.capacity, s.chunks)),
            Some((32_768, 4))
        );
        assert_eq!(shards(4, 262_144), None);
        assert_eq!(
            shards(8, 65_536).map(|s| (s.capacity, s.chunks)),
            Some((8192, 1))
        );
        assert_eq!(
            shards(8, 131_072).map(|s| (s.capacity, s.chunks)),
            Some((16_384, 2))
        );
        assert_eq!(shards(8, 262_144), None);
        assert_eq!(
            shards(2, 65_536).map(|s| (s.capacity, s.chunks)),
            Some((32_768, 4))
        );
        assert_eq!(
            shards(2, 131_072).map(|s| (s.capacity, s.chunks)),
            Some((65_536, 8))
        );
        assert_eq!(shards(3, 65_536), None);
        assert_eq!(shards(1, 65_536), None);
        assert_eq!(off(4).pool_shards(65_536), None);
        for world in [2, 4, 8] {
            for stride in [32_768, 65_536, 131_072] {
                let Some(s) = shards(world, stride) else {
                    continue;
                };
                assert_eq!(s.capacity % POOL_SHARD_ALIGN, 0);
                assert!(s.capacity <= s.chunks * TOPK_CHUNK && s.slots() <= MERGE_MAX_CHUNKS);
                assert_eq!(s.candidate_elems() * SCORE_BYTES % 16, 0);
            }
        }
    }

    #[test]
    fn pool_runs_tile_the_visible_pools() {
        for world in [2, 4, 8] {
            for stride in [32_768, 65_536, 131_072] {
                let Some(shards) = tp(world).pool_shards(stride) else {
                    continue;
                };
                for visible in [
                    0,
                    1,
                    63,
                    64,
                    65,
                    stride / 2 + 1,
                    stride / 2 + 4097,
                    stride - 1,
                    stride,
                ] {
                    let mut next = 0;
                    let mut longest = 0;
                    for rank in 0..world {
                        let run = shards.run(rank, visible);
                        assert_eq!(run.start, next.min(visible));
                        assert!(
                            run.is_empty() || run.start.is_multiple_of(POOL_SHARD_ALIGN),
                            "a pool must keep its tile slot"
                        );
                        assert!(run.len() <= shards.capacity);
                        longest = longest.max(run.len());
                        next = run.end.max(next);
                    }
                    assert_eq!(
                        next, visible,
                        "world {world} stride {stride} visible {visible}"
                    );
                    assert!(longest <= visible.div_ceil(world) + POOL_SHARD_ALIGN);
                }
            }
        }
    }

    // The kernels' total order of f32 scores as unsigned keys; -0 and +0 share a key.
    fn order_key(value: f32) -> u32 {
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        if bits & SIGN_BIT != 0 {
            !bits
        } else {
            bits | SIGN_BIT
        }
    }

    // The best `keep` of (key, position) by key descending, then position ascending, in position order.
    fn best(keys: &[u32], keep: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
        order.truncate(keep);
        order.sort_unstable();
        order
    }

    // What the ranks compute: each rank's candidates per chunk as f32 fields in a buffer that is zero elsewhere, the sum
    // of the buffers, and the merge of the summed candidates.
    fn sharded_select(shards: PoolShards, keys: &[u32]) -> Vec<u32> {
        let slot_elems = CANDIDATE_FIELDS * TOPK_POOLS;
        let mut summed = vec![0f32; shards.candidate_elems()];
        for rank in 0..shards.world {
            let run = shards.run(rank, keys.len());
            let mut mine = vec![0f32; shards.candidate_elems()];
            for chunk in 0..shards.chunks {
                let begin = (run.start + chunk * TOPK_CHUNK).min(run.end);
                let end = (begin + TOPK_CHUNK).min(run.end);
                let slot = &mut mine[(rank * shards.chunks + chunk) * slot_elems..][..slot_elems];
                for (j, i) in best(&keys[begin..end], TOPK_POOLS).into_iter().enumerate() {
                    let key = keys[begin + i];
                    slot[j] = (key >> KEY_HALF_BITS) as f32;
                    slot[TOPK_POOLS + j] = (key & KEY_HALF_MASK) as f32;
                    slot[2 * TOPK_POOLS + j] = (begin + i + 1) as f32;
                }
            }
            for (sum, value) in summed.iter_mut().zip(&mine) {
                *sum += value;
            }
        }
        let field = |entry: usize, f: usize| {
            summed[entry / TOPK_POOLS * slot_elems + f * TOPK_POOLS + entry % TOPK_POOLS]
        };
        let entries = shards.slots() * TOPK_POOLS;
        let live: Vec<usize> = (0..entries).filter(|&e| field(e, 2) > 0.0).collect();
        let merged: Vec<u32> = live
            .iter()
            .map(|&e| (field(e, 0) as u32) << KEY_HALF_BITS | field(e, 1) as u32)
            .collect();
        best(&merged, TOPK_POOLS)
            .into_iter()
            .map(|i| field(live[i], 2) as u32 - 1)
            .collect()
    }

    fn scores(rng: &mut Lcg, len: usize, distinct: usize) -> Vec<f32> {
        let palette = [
            -3.5f32,
            -0.0,
            0.0,
            0.25,
            0.25,
            1.0,
            7.5,
            f32::MIN_POSITIVE,
            -1e-30,
            2.0,
        ];
        (0..len)
            .map(|_| match distinct {
                0 => f32::from_bits((rng.next() << 1) | (rng.next() & 1)).clamp(-1e30, 1e30),
                n => palette[rng.below(n.min(palette.len()))],
            })
            .map(|v| if v.is_nan() { 0.0 } else { v })
            .collect()
    }

    #[test]
    fn sharded_selection_equals_the_whole_top_k_with_ties() {
        let mut rng = Lcg(0x1d5a_c0de);
        let mut cases = 0;
        for world in [2, 4, 8] {
            for stride in [32_768, 65_536, 131_072] {
                let Some(shards) = tp(world).pool_shards(stride) else {
                    continue;
                };
                for visible in [stride / 2 + 1, stride / 2 + 4097, stride - 3, stride] {
                    for distinct in [0, 1, 2, 3, 10] {
                        let keys: Vec<u32> = scores(&mut rng, visible, distinct)
                            .into_iter()
                            .map(order_key)
                            .collect();
                        let whole: Vec<u32> = best(&keys, TOPK_POOLS)
                            .into_iter()
                            .map(|i| i as u32)
                            .collect();
                        assert_eq!(
                            sharded_select(shards, &keys),
                            whole,
                            "world {world} stride {stride} visible {visible} distinct {distinct}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases >= 100);
    }

    #[test]
    fn sharded_selection_handles_ordered_scores_and_few_pools() {
        let shards = tp(4).pool_shards(POOL_SHARD_MIN_STRIDE).unwrap();
        let rising: Vec<u32> = (0..20_000).map(|i| order_key(i as f32)).collect();
        let falling: Vec<u32> = (0..20_000).map(|i| order_key(-(i as f32))).collect();
        assert_eq!(
            sharded_select(shards, &rising),
            (19_488..20_000).collect::<Vec<u32>>()
        );
        assert_eq!(
            sharded_select(shards, &falling),
            (0..512).collect::<Vec<u32>>()
        );
        for visible in [0, 1, 300, 512, 513, 2049] {
            let keys: Vec<u32> = (0..visible).map(|i| order_key((i % 7) as f32)).collect();
            let whole: Vec<u32> = best(&keys, TOPK_POOLS)
                .into_iter()
                .map(|i| i as u32)
                .collect();
            assert_eq!(sharded_select(shards, &keys), whole, "visible {visible}");
        }
    }

    #[test]
    fn candidate_fields_are_exact_in_f32() {
        for key in [
            0u32,
            1,
            0xffff,
            0x1_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x1234_abcd,
        ] {
            let (hi, lo) = ((key >> KEY_HALF_BITS) as f32, (key & KEY_HALF_MASK) as f32);
            let back =
                ((hi + 0.0 + 0.0 + 0.0) as u32) << KEY_HALF_BITS | (0.0 + lo + 0.0 + 0.0) as u32;
            assert_eq!(back, key);
        }
        let last_pool = MERGE_MAX_CHUNKS * TOPK_CHUNK;
        assert_eq!((last_pool as f32 + 0.0) as usize, last_pool);
        assert!(last_pool < 1 << f32::MANTISSA_DIGITS);
    }

    #[test]
    fn row_share_engages_at_4k_and_8k_rows() {
        let four = tp(4);
        assert_eq!(four.route(step(1, 4092, 0)), IndexRoute::Replicated);
        let eight = tp(8);
        assert_eq!(eight.route(step(1, 2048, 0)), IndexRoute::Dense);
        assert_eq!(shared_rows(eight.route(step(1, 2052, 0))), Some(2052));
        assert_eq!(shared_rows(eight.route(step(1, 4096, 0))), Some(4096));
        assert_eq!(shared_rows(eight.route(step(1, 8192, 0))), Some(8192));
        let pass = PrefillPass {
            batch: 1,
            pools: 16_384,
            score_bytes: SCORE_BYTES_TIGHT,
            max_rows: 8192,
        };
        assert_eq!(eight.prefill_step_tokens(pass), 8192);
        assert!(worst_scratch(eight, 1, 0, 8192, SCORE_BYTES_TIGHT) <= SCORE_BYTES_TIGHT);
    }

    #[test]
    fn order_keys_sort_like_the_scores() {
        let values = [
            f32::NEG_INFINITY,
            -2.0,
            -1e-30,
            0.0,
            1e-30,
            0.5,
            3.0,
            f32::INFINITY,
        ];
        for pair in values.windows(2) {
            assert!(order_key(pair[0]) < order_key(pair[1]), "{pair:?}");
        }
        assert_eq!(order_key(-0.0), order_key(0.0));
    }

    #[test]
    fn island_tp4_decode_sharding_env_and_routing() {
        assert!(index_decode_island_tp4_enabled_from(None, 8));
        assert!(index_decode_island_tp4_enabled_from(Some("1"), 8));
        assert!(index_decode_island_tp4_enabled_from(Some("true"), 8));
        assert!(!index_decode_island_tp4_enabled_from(Some("0"), 8));
        assert!(!index_decode_island_tp4_enabled_from(Some("off"), 8));
        assert!(!index_decode_island_tp4_enabled_from(Some("false"), 8));
        assert!(!index_decode_island_tp4_enabled_from(None, 4));
        assert!(!index_decode_island_tp4_enabled_from(Some("1"), 4));

        // Dual-island HTP8 keeps 8-way RowShares for prefill while sharding decode within the 4-GPU island.
        let htp8 = IndexSharding::new(5, 8, IndexShard::Rows, IndexDecode::Sharded)
            .with_decode_group(1, 4);
        assert_eq!(htp8.rank, 5);
        assert_eq!(htp8.world, 8);
        assert_eq!(htp8.decode_rank, 1);
        assert_eq!(htp8.decode_world, 4);
        assert_eq!(
            htp8.route(step(1, 1, 140_000)),
            IndexRoute::PoolShards(PoolShards {
                world: 4,
                capacity: 16_384,
                chunks: 2,
            })
        );
        let IndexRoute::RowShares(prefill) = htp8.route(step(1, 4096, 8192)) else {
            panic!("expected 8-way RowShares for prefill");
        };
        assert_eq!(prefill.world(), 8);

        assert!(!should_use_ks_single_verify_score(1, 1));
        assert!(!should_use_ks_single_verify_score(1, 2));
        assert!(should_use_ks_single_verify_score(1, 3));
        assert!(should_use_ks_single_verify_score(1, 8));
        assert!(should_use_ks_single_verify_score(1, 16));
        assert!(!should_use_ks_single_verify_score(2, 8));
    }

    #[test]
    fn sharded_kpool_bijection_covers_all_global_pools_without_overlap() {
        for &world in &[1usize, 4usize] {
            for global_pools in [0usize, 1, 2, 3, 4, 5, 6, 7, 512, 513, 2051, 2052] {
                let mut seen = Vec::new();
                for rank in 0..world {
                    let local = sharded_kpool_local_pools(global_pools, world, rank);
                    for lp in 0..local {
                        seen.push(sharded_kpool_global_pool(lp, world, rank));
                    }
                }
                seen.sort_unstable();
                let expected: Vec<usize> = (0..global_pools).collect();
                assert_eq!(seen, expected, "world={world} global_pools={global_pools}");
            }
        }
    }
}
