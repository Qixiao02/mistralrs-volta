//! Which kernels run the QSA indexer, sparse attention and later prompt chunks on SM70: enums read once from the
//! environment, where an unset or unknown value means the V100 default and V100-off processes keep upstream's.

use std::str::FromStr;
use std::sync::OnceLock;

use candle_core::{Result as CandleResult, Tensor};

use super::qsa_grouped::GroupedQsaArgs;
use crate::cuda::qwen4_exp::QsaAttentionArgs;
use crate::paged_attention::QsaPagedChunkRead;

/// `per-query`, `tc` (V100 default) or `gemm`.
const INDEXER_ENV: &str = "MISTRALRS_V100_QSA_INDEXER";
/// `per-query`, `warp-block` (V100 default) or `splitk`.
const ATTN_ENV: &str = "MISTRALRS_V100_QSA_ATTN";
/// `auto`, `flash`, `scalar`, `grouped` or `page4` (V100 default).
const CHUNK_ROUTE_ENV: &str = "MISTRALRS_V100_QSA_CHUNK_ROUTE";
/// `dequant` or `direct` (V100 default).
const CHUNK_READ_ENV: &str = "MISTRALRS_V100_QSA_I8_CHUNK_READ";
/// `rows` (V100 default) or `replicated`.
const INDEXER_SPLIT_ENV: &str = "MISTRALRS_V100_QSA_INDEXER_SPLIT";
/// `2k` (V100 default), `8k`, `16k` or `64k`.
const SPLIT_FLOOR_ENV: &str = "MISTRALRS_V100_QSA_INDEXER_SPLIT_FLOOR";

/// The kernels that score and select each prompt token's QSA blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexerBackend {
    /// One CUDA-core score kernel and a radix top-k per query.
    PerQuery,
    /// WMMA scores over query sub-blocks and a deterministic top-k (`qsa_indexer`).
    TensorCore,
    /// 1Cat's cuBLAS scores and lexicographic top-k (`qsa_indexer_gemm`).
    Gemm,
}

/// The kernel behind `qsa_attention` for decode rows and per-query prompt rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttnBackend {
    PerQuery,
    /// One warp per selected 4-key block, the q heads of a kv head sharing its K/V (`qsa_decode_attn`).
    WarpBlock,
    /// 1Cat's split-K kernel and merge (`qsa_splitk`).
    SplitK,
}

/// The kernel a later prompt chunk's sparse attention runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkRoute {
    /// Flash or the per-query kernel, whichever [`ChunkCosts`] says is cheaper.
    Auto,
    Flash,
    Scalar,
    /// The grouped sparse kernel (`qsa_grouped`) where it applies, else as [`ChunkRoute::Auto`].
    Grouped,
    /// 1Cat's grouped page4 kernel (`qsa_page4`) where it applies, else as [`ChunkRoute::Auto`].
    Page4,
}

/// How the tensor-core indexer of a prompt chunk spreads over the tensor-parallel ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexerSplit {
    /// Each rank scores a share of the rows and the shares are all-gathered (`qsa_indexer::RowShare`).
    Rows,
    /// Every rank scores every row.
    Replicated,
}

/// The fewest keys a prompt chunk sees before [`IndexerSplit::Rows`] splits it; goes once an A/B settles the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitFloor {
    Keys2K,
    Keys8K,
    Keys16K,
    Keys64K,
}

fn unknown(env: &str, raw: &str, expected: &str) -> String {
    format!("unknown {env}={raw:?}, expected {expected}")
}

impl FromStr for IndexerBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "per-query" => Ok(Self::PerQuery),
            "tc" => Ok(Self::TensorCore),
            "gemm" => Ok(Self::Gemm),
            other => Err(unknown(INDEXER_ENV, other, "per-query|tc|gemm")),
        }
    }
}

impl FromStr for AttnBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "per-query" => Ok(Self::PerQuery),
            "warp-block" => Ok(Self::WarpBlock),
            "splitk" => Ok(Self::SplitK),
            other => Err(unknown(ATTN_ENV, other, "per-query|warp-block|splitk")),
        }
    }
}

impl FromStr for ChunkRoute {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "flash" => Ok(Self::Flash),
            "scalar" => Ok(Self::Scalar),
            "grouped" => Ok(Self::Grouped),
            "page4" => Ok(Self::Page4),
            other => Err(unknown(
                CHUNK_ROUTE_ENV,
                other,
                "auto|flash|scalar|grouped|page4",
            )),
        }
    }
}

impl FromStr for IndexerSplit {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "rows" => Ok(Self::Rows),
            "replicated" => Ok(Self::Replicated),
            other => Err(unknown(INDEXER_SPLIT_ENV, other, "rows|replicated")),
        }
    }
}

impl FromStr for SplitFloor {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "2k" => Ok(Self::Keys2K),
            "8k" => Ok(Self::Keys8K),
            "16k" => Ok(Self::Keys16K),
            "64k" => Ok(Self::Keys64K),
            other => Err(unknown(SPLIT_FLOOR_ENV, other, "2k|8k|16k|64k")),
        }
    }
}

impl FromStr for QsaPagedChunkRead {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dequant" => Ok(Self::Dequant),
            "direct" => Ok(Self::Direct),
            other => Err(unknown(CHUNK_READ_ENV, other, "dequant|direct")),
        }
    }
}

/// A kernel switch with its environment variable, the upstream choice and the V100 default.
trait Switch: FromStr<Err = String> + Copy {
    const ENV: &'static str;
    /// What every process runs with the V100 paths off.
    const UPSTREAM: Self;
    /// What V100 processes run unless the variable names another choice.
    const V100: Self;
}

impl Switch for IndexerBackend {
    const ENV: &'static str = INDEXER_ENV;
    const UPSTREAM: Self = Self::PerQuery;
    const V100: Self = Self::TensorCore;
}

impl Switch for AttnBackend {
    const ENV: &'static str = ATTN_ENV;
    const UPSTREAM: Self = Self::PerQuery;
    const V100: Self = Self::WarpBlock;
}

impl Switch for ChunkRoute {
    const ENV: &'static str = CHUNK_ROUTE_ENV;
    const UPSTREAM: Self = Self::Auto;
    const V100: Self = Self::Grouped;
}

impl Switch for QsaPagedChunkRead {
    const ENV: &'static str = CHUNK_READ_ENV;
    const UPSTREAM: Self = Self::Direct;
    const V100: Self = Self::Dequant;
}

impl Switch for IndexerSplit {
    const ENV: &'static str = INDEXER_SPLIT_ENV;
    const UPSTREAM: Self = Self::Replicated;
    const V100: Self = Self::Rows;
}

impl Switch for SplitFloor {
    const ENV: &'static str = SPLIT_FLOOR_ENV;
    // Moot: upstream never splits.
    const UPSTREAM: Self = Self::Keys64K;
    const V100: Self = Self::Keys2K;
}

fn read_switch<T: Switch>() -> T {
    if !super::enabled() {
        return T::UPSTREAM;
    }
    match std::env::var(T::ENV) {
        Ok(raw) => raw.parse().unwrap_or_else(|err: String| {
            tracing::warn!("[v100] {err}");
            T::V100
        }),
        Err(_) => T::V100,
    }
}

impl IndexerBackend {
    pub(crate) fn from_env() -> Self {
        static BACKEND: OnceLock<IndexerBackend> = OnceLock::new();
        *BACKEND.get_or_init(read_switch)
    }
}

impl AttnBackend {
    pub(crate) fn from_env() -> Self {
        static BACKEND: OnceLock<AttnBackend> = OnceLock::new();
        *BACKEND.get_or_init(read_switch)
    }

    /// This backend's sparse attention, or `None` for the per-query kernel and when the backend declines.
    pub(crate) fn attention(self, args: &QsaAttentionArgs<'_>) -> CandleResult<Option<Tensor>> {
        match self {
            Self::PerQuery => Ok(None),
            Self::WarpBlock => super::qsa_decode_attn::attention(args),
            Self::SplitK => super::qsa_splitk::attention(args),
        }
    }
}

impl ChunkRoute {
    pub(crate) fn from_env() -> Self {
        static ROUTE: OnceLock<ChunkRoute> = OnceLock::new();
        *ROUTE.get_or_init(read_switch)
    }

    pub(crate) fn prefers_flash(
        self,
        costs: ChunkCosts,
        rows: usize,
        kv_len: usize,
        heads: usize,
    ) -> bool {
        match self {
            Self::Flash => true,
            Self::Scalar => false,
            Self::Auto | Self::Grouped | Self::Page4 => costs.prefers_flash(rows, kv_len, heads),
        }
    }

    /// Whether the route tries a grouped sparse kernel before the flash and per-query pair.
    pub(crate) fn is_grouped(self) -> bool {
        matches!(self, Self::Grouped | Self::Page4)
    }

    /// The grouped sparse kernel's output, or `None` for the other routes and when the kernel declines the chunk.
    // The staged rows are borrowed for the call only, so naming this lifetime adds nothing.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn grouped_attention(
        self,
        args: &GroupedQsaArgs<'_>,
    ) -> CandleResult<Option<Tensor>> {
        match self {
            Self::Grouped => super::qsa_grouped::attention(args),
            Self::Page4 => super::qsa_page4::attention(args),
            Self::Auto | Self::Flash | Self::Scalar => Ok(None),
        }
    }

    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn grouped_attention_dense(
        self,
        args: &GroupedQsaArgs<'_>,
        dense_k: &Tensor,
        dense_v: &Tensor,
    ) -> CandleResult<Option<Tensor>> {
        match self {
            Self::Grouped => super::qsa_grouped::attention_dense(args, dense_k, dense_v),
            Self::Page4 => super::qsa_page4::attention(args),
            Self::Auto | Self::Flash | Self::Scalar => Ok(None),
        }
    }
}

impl QsaPagedChunkRead {
    pub(crate) fn from_env() -> Self {
        static READ: OnceLock<QsaPagedChunkRead> = OnceLock::new();
        *READ.get_or_init(read_switch)
    }
}

impl IndexerSplit {
    // Only RowShare reads it, and only NCCL builds construct one.
    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    pub(crate) fn from_env() -> Self {
        static SPLIT: OnceLock<IndexerSplit> = OnceLock::new();
        *SPLIT.get_or_init(read_switch)
    }
}

impl SplitFloor {
    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    pub(crate) fn from_env() -> Self {
        static FLOOR: OnceLock<SplitFloor> = OnceLock::new();
        *FLOOR.get_or_init(read_switch)
    }
}

/// What the dense-scan flash and the per-query kernel cost a later prompt chunk on one GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkCosts {
    /// Flash pays this per 64-key tile per CTA wave, selected or not.
    flash_us_per_tile_wave: f64,
    /// The per-query kernel pays this per row for its ~2K selected keys.
    scalar_us_per_row: f64,
    sms: usize,
}

impl ChunkCosts {
    // flash_prefill.cu's D=256 query and key tiles; one CTA fits an SM.
    const FLASH_BLOCK_M: usize = 32;
    const FLASH_BLOCK_N: usize = 64;
    /// V100: the 8K-64K prefill fit and 128K window for flash, the 3041 prefill profile for the per-query kernel.
    pub(crate) const SM70: Self = Self {
        flash_us_per_tile_wave: 13.7,
        scalar_us_per_row: 36.5,
        sms: 80,
    };

    /// Flash scans every key tile, so it loses past ~70K keys and on chunks too short to fill the SMs.
    pub(crate) fn prefers_flash(self, rows: usize, kv_len: usize, heads: usize) -> bool {
        let waves = (rows.div_ceil(Self::FLASH_BLOCK_M) * heads).div_ceil(self.sms);
        let flash_us =
            (waves * kv_len.div_ceil(Self::FLASH_BLOCK_N)) as f64 * self.flash_us_per_tile_wave;
        flash_us <= rows as f64 * self.scalar_us_per_row
    }
}

pub(crate) const QSA_PAIRFAST_MIN_ROWS: usize = 64;
const QSA_PAIRFAST_RATIO: usize = 4;
const QSA_PAIRFAST_HEAD_DIM: usize = 256;
const QSA_PAIRFAST_GROUP_4: usize = 4;
const QSA_PAIRFAST_GROUP_6: usize = 6;
const QSA_PAIRFAST_GROUP_8: usize = 8;
const QSA_PAIRFAST_MAX_TOPK: usize = 513;
const QSA_PAIRFAST_F16_VEC: usize = 8;

mod pairfast_ffi {
    use core::ffi::c_void;

    #[repr(C)]
    pub(super) struct Plan {
        pub selected: *const i32,
        pub n_selected: *const i32,
        pub pages: *mut i32,
        pub token_masks: *mut u32,
        pub seq_lens: *mut i32,
        pub tokens: i32,
        pub kv_len: i32,
        pub topk: i32,
        pub width: i32,
    }

    #[repr(C)]
    pub(super) struct PairFastI8Args {
        pub q: *const c_void,
        pub k_i8: *const c_void,
        pub v_i8: *const c_void,
        pub kv_page_table: *const i32,
        pub pages: *const i32,
        pub token_masks: *const u32,
        pub seq_lens: *const i32,
        pub out: *mut c_void,
        pub lse_out: *mut f32,
        pub width: i32,
        pub tokens: i32,
        pub kv_heads: i32,
        pub scale: f32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_page4_groups_for_group(tokens: i32, group: i32) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_plan_width_for_group(topk: i32, group: i32) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_plan_dcp_group(
            args: *const Plan,
            group: i32,
            dcp_parity: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_pairfast384_i8g64_group(
            args: *const PairFastI8Args,
            group: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Register-direct 2-CTAs/SM I8G64 QSA prefill (`PairFast`, group 4, 6 or 8) eliminating `qsa_i8g64_dequant`
/// scratch, with optional `dcp_parity` (`0` = even blocks, `1` = odd blocks) and `(max, sum)` LSE output.
pub(crate) fn pairfast384_i8g64(
    args: &GroupedQsaArgs<'_>,
    dcp_parity: Option<usize>,
) -> CandleResult<Option<(Tensor, Option<Tensor>)>> {
    use crate::cuda::qwen4_exp::dev_ptr;
    use candle_core::DType;

    let (tokens, q_heads, head_dim) = args.q.dims3()?;
    let &[_, kv_heads, block_size, row_bytes] = args.key_cache.dims() else {
        return Ok(None);
    };
    let (_, topk) = args.selected.dims2()?;
    let group = if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Ok(None);
    } else {
        q_heads / kv_heads
    };
    if (dcp_parity.is_none() && group != QSA_PAIRFAST_GROUP_8)
        || args.q.dtype() != DType::F16
        || args.key_cache.dtype() != DType::U8
        || args.value_cache.dtype() != DType::U8
        || args.selected.dtype() != DType::I32
        || args.n_selected.dtype() != DType::I32
        || !matches!(args.block_table.dtype(), DType::U32 | DType::I32)
        || !args.q.device().is_cuda()
        || tokens < QSA_PAIRFAST_MIN_ROWS
        || args.kv_len < tokens
        || args.ratio != QSA_PAIRFAST_RATIO
        || head_dim != QSA_PAIRFAST_HEAD_DIM
        || !matches!(
            group,
            QSA_PAIRFAST_GROUP_4 | QSA_PAIRFAST_GROUP_6 | QSA_PAIRFAST_GROUP_8
        )
        || topk == 0
        || topk > QSA_PAIRFAST_MAX_TOPK
        || block_size != 32
        || row_bytes != 264
    {
        return Ok(None);
    }
    let device = args.q.device();
    let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let tokens_i32 = tokens as i32;
    let topk_i32 = topk as i32;
    let group_i32 = group as i32;
    let groups =
        unsafe { pairfast_ffi::mistralrs_v100_qsa_page4_groups_for_group(tokens_i32, group_i32) }
            as usize;
    let width =
        unsafe { pairfast_ffi::mistralrs_v100_qsa_page4_plan_width_for_group(topk_i32, group_i32) }
            as usize;
    let selected = args.selected.contiguous()?;
    let n_selected = args.n_selected.contiguous()?;
    let block_table = args.block_table.contiguous()?;
    let (pages, token_masks, seq_lens) = unsafe {
        (
            Tensor::empty((groups, width), DType::I32, device)?,
            Tensor::empty((groups, width), DType::U32, device)?,
            Tensor::empty(groups, DType::I32, device)?,
        )
    };
    let plan = pairfast_ffi::Plan {
        selected: dev_ptr(&selected)? as *const i32,
        n_selected: dev_ptr(&n_selected)? as *const i32,
        pages: dev_ptr(&pages)? as *mut i32,
        token_masks: dev_ptr(&token_masks)? as *mut u32,
        seq_lens: dev_ptr(&seq_lens)? as *mut i32,
        tokens: tokens_i32,
        kv_len: args.kv_len as i32,
        topk: topk_i32,
        width: width as i32,
    };
    let parity = dcp_parity.map_or(-1, |p| p as i32);
    let plan_st = unsafe {
        pairfast_ffi::mistralrs_v100_qsa_page4_plan_dcp_group(&plan, group_i32, parity, stream)
    };
    if plan_st != 0 {
        candle_core::bail!("v100 PairFast384 QSA plan failed with CUDA status {plan_st}");
    }
    let q = args.q.contiguous()?;
    let q = if q
        .layout()
        .start_offset()
        .is_multiple_of(QSA_PAIRFAST_F16_VEC)
    {
        q
    } else {
        q.copy()?
    };
    let (out, lse) = unsafe {
        (
            Tensor::empty(q.dims(), DType::F16, device)?,
            dcp_parity
                .is_some()
                .then(|| Tensor::empty((tokens, q_heads, 2), DType::F32, device))
                .transpose()?,
        )
    };
    let call = pairfast_ffi::PairFastI8Args {
        q: dev_ptr(&q)? as *const _,
        k_i8: dev_ptr(args.key_cache)? as *const _,
        v_i8: dev_ptr(args.value_cache)? as *const _,
        kv_page_table: dev_ptr(&block_table)? as *const i32,
        pages: dev_ptr(&pages)? as *const i32,
        token_masks: dev_ptr(&token_masks)? as *const u32,
        seq_lens: dev_ptr(&seq_lens)? as *const i32,
        out: dev_ptr(&out)? as *mut _,
        lse_out: lse.as_ref().map_or(Ok(0), dev_ptr)? as *mut f32,
        width: width as i32,
        tokens: tokens_i32,
        kv_heads: kv_heads as i32,
        scale: args.scale,
    };
    let st = unsafe {
        pairfast_ffi::mistralrs_v100_qsa_page4_pairfast384_i8g64_group(&call, group_i32, stream)
    };
    if st != 0 {
        candle_core::bail!("v100 PairFast384 I8G64 attention failed with CUDA status {st}");
    }
    Ok(Some((out, lse)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse_known_names_and_reject_typos() {
        assert_eq!("splitk".parse::<AttnBackend>(), Ok(AttnBackend::SplitK));
        assert_eq!("gemm".parse::<IndexerBackend>(), Ok(IndexerBackend::Gemm));
        assert_eq!(
            "tc".parse::<IndexerBackend>(),
            Ok(IndexerBackend::TensorCore)
        );
        assert_eq!(
            "warp-block".parse::<AttnBackend>(),
            Ok(AttnBackend::WarpBlock)
        );
        assert_eq!("grouped".parse::<ChunkRoute>(), Ok(ChunkRoute::Grouped));
        assert_eq!("page4".parse::<ChunkRoute>(), Ok(ChunkRoute::Page4));
        assert_eq!(
            "dequant".parse::<QsaPagedChunkRead>(),
            Ok(QsaPagedChunkRead::Dequant)
        );
        assert_eq!(
            "direct".parse::<QsaPagedChunkRead>(),
            Ok(QsaPagedChunkRead::Direct)
        );
        assert!("v2".parse::<AttnBackend>().is_err());
        assert!("flsh".parse::<ChunkRoute>().is_err());
        assert!("dequantize".parse::<QsaPagedChunkRead>().is_err());
        assert_eq!("rows".parse::<IndexerSplit>(), Ok(IndexerSplit::Rows));
        assert_eq!(
            "replicated".parse::<IndexerSplit>(),
            Ok(IndexerSplit::Replicated)
        );
        assert!("row".parse::<IndexerSplit>().is_err());
        assert_eq!("2k".parse::<SplitFloor>(), Ok(SplitFloor::Keys2K));
        assert_eq!("8k".parse::<SplitFloor>(), Ok(SplitFloor::Keys8K));
        assert_eq!("16k".parse::<SplitFloor>(), Ok(SplitFloor::Keys16K));
        assert_eq!("64k".parse::<SplitFloor>(), Ok(SplitFloor::Keys64K));
        assert!("16384".parse::<SplitFloor>().is_err());
    }

    #[test]
    fn later_chunks_leave_flash_past_the_tile_cost_crossover() {
        const HEADS: usize = 6;
        // full chunks: flash up to 64K keys, per-query kernel at 128K
        assert!(ChunkCosts::SM70.prefers_flash(3968, 8143, HEADS));
        assert!(ChunkCosts::SM70.prefers_flash(4096, 65_536, HEADS));
        assert!(!ChunkCosts::SM70.prefers_flash(4096, 131_072, HEADS));
        // prompt tails fill few CTAs but still scan every tile
        assert!(!ChunkCosts::SM70.prefers_flash(88, 32_543, HEADS));
        assert!(!ChunkCosts::SM70.prefers_flash(81, 126_993, HEADS));
        assert!(ChunkCosts::SM70.prefers_flash(256, 32_768, HEADS));
    }

    #[test]
    fn pinned_routes_ignore_costs() {
        let (rows, kv_len, heads) = (81, 126_993, 6);
        assert!(ChunkRoute::Flash.prefers_flash(ChunkCosts::SM70, rows, kv_len, heads));
        assert!(!ChunkRoute::Auto.prefers_flash(ChunkCosts::SM70, rows, kv_len, heads));
        assert!(!ChunkRoute::Scalar.prefers_flash(ChunkCosts::SM70, 4096, 8143, heads));
    }
}
