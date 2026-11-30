use std::str::FromStr;

use candle_core::{Error, Result};

use super::{archive::GgufDType, codecs::iq, host_pages::HostPages};

pub const Q8_SMALL_MAX_ROWS: usize = 8;
pub const Q8_DEFAULT_DEQUANT_BYTES: usize = 4 * 1024 * 1024;
const Q8_QUALIFIED_ROWS: [usize; 4] = [1, 2, 4, 8];
const Q8_QUALIFIED_SHAPES: [(usize, usize); 2] = [(2560, 160), (2560, 640)];
// DeepSeek-V4.1 attn_q_a and attn_kv: K is a multiple of 128 (the kernel's scale vector) and every row count up to
// Q8_SMALL_MAX_ROWS is exact against the f64 dot, so they take the warp-split kernel at any M.
const Q8_WIDE_SHAPES: [(usize, usize); 2] = [(1280, 5120), (512, 5120)];
pub const IQ_PROFILE_ENV: &str = "MISTRALRS_V100_GGUF_IQ";
pub const IQ_TYPES_ENV: &str = "MISTRALRS_V100_GGUF_IQ_TYPES";
pub const IQ_REFERENCE_BANK_ENV: &str = "MISTRALRS_V100_GGUF_IQ_BENCH_DUAL";
pub const IQ_DENSE_DEQUANT_ENV: &str = "MISTRALRS_V100_GGUF_DENSE_DEQUANT_FROM";
pub const IQ_PREFILL_ENV: &str = "MISTRALRS_V100_GGUF_PREFILL";
pub const IQ_TILE_ROUTED_ENV: &str = "MISTRALRS_V100_GGUF_TILE_ROUTED_FROM";
pub const IQ_EXPERT_F16_ENV: &str = "MISTRALRS_V100_GGUF_EXPERT_F16_FROM";
pub const IQ_EXPERT_COPY_ENV: &str = "MISTRALRS_V100_GGUF_EXPERT_COPY";
pub const IQ_MOE_SCHEDULE_ENV: &str = "MISTRALRS_V100_GGUF_MOE_SCHEDULE";
pub const IQ_EXPERT_SLAB_ENV: &str = "MISTRALRS_V100_GGUF_EXPERT_SLAB";
pub const IQ_DENSE_KERNEL_ENV: &str = "MISTRALRS_V100_GGUF_DENSE_KERNEL";
const HEAD_SOURCE: &str = "output.weight";
const TOKEN_EMBEDDING_SOURCE: &str = "token_embd.weight";
const EXPERT_DOWN_SUFFIX: &str = ".ffn_down_exps.weight";
const PROFILE_HEAD_TYPE: GgufDType = GgufDType::Q6_K;
const PROFILE_DOWN_TYPES: [GgufDType; 2] = [GgufDType::IQ4_NL, GgufDType::Q2_0];
const EXPERT_GEMV_TYPES: [GgufDType; 7] = [
    GgufDType::IQ2_XXS,
    GgufDType::IQ2_XS,
    GgufDType::IQ2_S,
    GgufDType::IQ3_XXS,
    GgufDType::IQ3_S,
    GgufDType::IQ4_XS,
    GgufDType::IQ1_M,
];
// Expert-down formats served by the per-route expert GEMV below the routed-prefill threshold, as the gate and up formats are:
// DeepSeek-V4.1's down tensors, whose per-route kernel is also what the fused decode sums like.
const EXPERT_DOWN_GEMV_TYPES: [GgufDType; 3] =
    [GgufDType::IQ2_XXS, GgufDType::IQ2_XS, GgufDType::IQ1_M];
const DENSE_GEMV_TYPES: [GgufDType; 12] = [
    GgufDType::Q4_K,
    GgufDType::Q5_K,
    GgufDType::Q6_K,
    GgufDType::IQ2_XXS,
    GgufDType::IQ2_XS,
    GgufDType::IQ3_XXS,
    GgufDType::IQ1_S,
    GgufDType::IQ4_NL,
    GgufDType::IQ3_S,
    GgufDType::IQ2_S,
    GgufDType::IQ4_XS,
    GgufDType::IQ1_M,
];
// The formats the tile GEMM decodes: the ones with a Format decoder in the kernel file.
const TILE_GEMM_TYPES: [GgufDType; 13] = [
    GgufDType::Q4_K,
    GgufDType::Q5_K,
    GgufDType::Q6_K,
    GgufDType::IQ2_XXS,
    GgufDType::IQ2_XS,
    GgufDType::IQ3_XXS,
    GgufDType::IQ1_S,
    GgufDType::IQ4_NL,
    GgufDType::IQ3_S,
    GgufDType::IQ2_S,
    GgufDType::IQ4_XS,
    GgufDType::IQ1_M,
    GgufDType::Q2_0,
];
// The formats the DeepSeek-V4.1 dense kernels decode (Q8_0 goes through the Q8 planes, not the IQ policy).
const DSV41_DENSE_TYPES: [GgufDType; 1] = [GgufDType::Q5_K];
pub const DENSE_GEMV_MAX_TOKENS: usize = 8;
// Run 8 break-even of grouped vs per-route experts, weighted by the IQ3_S checkpoint's layer formats.
const EXPERT_GROUP_MIN_TOKENS: usize = 384;
// Dense calls past the decode GEMV's batch decode the whole weight once to F16 and multiply on tensor cores.
pub const DENSE_PREFILL_MIN_TOKENS: usize = DENSE_GEMV_MAX_TOKENS + 1;
// Dense calls decode the whole weight to F16 for cuBLAS from this many tokens up. On the IQ3_S checkpoint's dense
// tensors that beat the tile GEMM at every count from 9 (4.4x against the FP32 slab SGEMM, the tile GEMM 1.5x), so the
// tile window of a dense weight is empty unless a policy opens it.
const DENSE_DEQUANT_FROM: usize = DENSE_PREFILL_MIN_TOKENS;
// Tokens routed to experts reach the tile GEMM from this count; below it the fused decode and the per-route kernels
// are faster (the tile GEMM measured 0.6x at 9 tokens, 0.9x at 64, 1.2x at 96 and 3x at 256 on the same checkpoint).
const ROUTED_TILE_FROM: usize = 96;
// From this count the routed experts go through an F16 copy (decoded once per call, multiplied on tensor cores); the
// decode tile GEMM serves the counts below it that the formats without a decode kernel still need.
const ROUTED_F16_FROM: usize = ROUTED_TILE_FROM;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8Backend {
    Auto,
    TensorCore,
    Reference,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8Route {
    TensorCore,
    Reference,
    Wide,
}

pub fn q8_route(m: usize, n: usize, k: usize, backend: Q8Backend) -> Result<Q8Route> {
    if m == 0
        || n == 0
        || k == 0
        || [m, n, k].iter().any(|&dim| dim > i32::MAX as usize)
        || !k.is_multiple_of(GgufDType::new(8).block_size().unwrap())
    {
        candle_core::bail!("invalid SM70 Q8 shape M={m}, N={n}, K={k}");
    }
    match backend {
        Q8Backend::TensorCore if m > Q8_SMALL_MAX_ROWS => {
            candle_core::bail!(
                "SM70 Q8 Tensor Core route requires M <= {Q8_SMALL_MAX_ROWS}, got {m}"
            )
        }
        Q8Backend::TensorCore => Ok(Q8Route::TensorCore),
        Q8Backend::Auto
            if Q8_QUALIFIED_ROWS.contains(&m) && Q8_QUALIFIED_SHAPES.contains(&(n, k)) =>
        {
            Ok(Q8Route::TensorCore)
        }
        Q8Backend::Auto
            if (1..=Q8_SMALL_MAX_ROWS).contains(&m) && Q8_WIDE_SHAPES.contains(&(n, k)) =>
        {
            Ok(Q8Route::Wide)
        }
        Q8Backend::Reference | Q8Backend::Auto => Ok(Q8Route::Reference),
    }
}

pub fn q8_slab_rows(n: usize, k: usize, budget: usize) -> Result<usize> {
    q8_route(1, n, k, Q8Backend::Reference)?;
    let row_bytes = k
        .checked_mul(std::mem::size_of::<half::f16>())
        .ok_or_else(|| candle_core::Error::msg("Q8 dequantized row byte count overflow"))?;
    let rows = n.min(budget / row_bytes);
    if rows == 0 {
        candle_core::bail!(
            "Q8 dequantization budget {budget} is smaller than one {row_bytes}-byte row"
        );
    }
    Ok(rows)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IqProfile {
    #[default]
    Reference,
    TensorCore,
    TensorCoreDense,
    TensorCoreExperts,
    TensorCoreDownHead,
    TensorCoreDecode,
    TensorCoreDecodeWide,
    TensorCoreDecodeGemv,
    TensorCoreDecodeGemvExperts,
    TensorCoreGemvAll,
    TensorCoreDecodeSplitK,
    TensorCoreAudit,
}

impl FromStr for IqProfile {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "reference" => Self::Reference,
            "tensorcore" => Self::TensorCore,
            "tensorcore-dense" => Self::TensorCoreDense,
            "tensorcore-experts" => Self::TensorCoreExperts,
            "tensorcore-down-head" => Self::TensorCoreDownHead,
            "tensorcore-decode" => Self::TensorCoreDecode,
            "tensorcore-decode-wide" => Self::TensorCoreDecodeWide,
            "tensorcore-decode-gemv" => Self::TensorCoreDecodeGemv,
            "tensorcore-decode-gemv-experts" => Self::TensorCoreDecodeGemvExperts,
            "tensorcore-gemv-all" => Self::TensorCoreGemvAll,
            "tensorcore-decode-splitk" => Self::TensorCoreDecodeSplitK,
            "tensorcore-audit" => Self::TensorCoreAudit,
            other => candle_core::bail!("invalid {IQ_PROFILE_ENV} setting {other:?}"),
        })
    }
}

impl IqProfile {
    const fn named_roles_only(self) -> bool {
        matches!(
            self,
            Self::TensorCoreDownHead
                | Self::TensorCoreDecode
                | Self::TensorCoreDecodeWide
                | Self::TensorCoreDecodeGemv
                | Self::TensorCoreDecodeGemvExperts
                | Self::TensorCoreGemvAll
                | Self::TensorCoreDecodeSplitK
        )
    }

    const fn dense_gemv(self) -> Option<DenseGemv> {
        match self {
            Self::TensorCoreDecodeGemv | Self::TensorCoreDecodeGemvExperts => {
                Some(DenseGemv::SingleToken)
            }
            Self::TensorCoreGemvAll => Some(DenseGemv::Batched),
            _ => None,
        }
    }

    const fn expert_gemv(self) -> bool {
        matches!(
            self,
            Self::TensorCoreDecodeGemvExperts | Self::TensorCoreGemvAll
        )
    }

    const fn tile_gemm(self) -> bool {
        matches!(self, Self::TensorCoreGemvAll)
    }

    const fn dense_prefill(self) -> Option<DensePrefill> {
        match self {
            Self::TensorCoreGemvAll => Some(DensePrefill::TensorCore),
            _ => None,
        }
    }

    const fn dense_replay(self) -> Option<IqReplay> {
        match self {
            Self::TensorCoreDecode
            | Self::TensorCoreDecodeGemv
            | Self::TensorCoreDecodeGemvExperts
            | Self::TensorCoreGemvAll => Some(IqReplay::Strict),
            Self::TensorCoreDecodeWide => Some(IqReplay::Wide),
            Self::TensorCoreDecodeSplitK => Some(IqReplay::SplitK),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqRole {
    Dense,
    Embedding,
    OutputHead,
    Experts,
    ExpertDown,
}

impl IqRole {
    pub fn of(rank: usize, source_name: Option<&str>) -> Self {
        match (rank == 3, source_name) {
            (false, Some(HEAD_SOURCE)) => Self::OutputHead,
            (false, Some(TOKEN_EMBEDDING_SOURCE)) => Self::Embedding,
            (false, _) => Self::Dense,
            (true, Some(name)) if name.ends_with(EXPERT_DOWN_SUFFIX) => Self::ExpertDown,
            (true, _) => Self::Experts,
        }
    }

    const fn experts(self) -> bool {
        matches!(self, Self::Experts | Self::ExpertDown)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqReplay {
    Strict,
    Wide,
    SplitK,
}

// Which dense calls the format-specialized GEMV takes; the rest keep the strict replay. Weights with few row tiles
// spread each tile's K over CTAs in the kernel, so every row count qualifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseGemv {
    SingleToken,
    Batched,
}

impl DenseGemv {
    pub fn covers(self, tokens: usize, partial: bool) -> bool {
        match self {
            Self::SingleToken => tokens == 1 && !partial,
            Self::Batched => (1..=DENSE_GEMV_MAX_TOKENS).contains(&tokens),
        }
    }
}

// F16 operand() weights through an FP32-accumulating HGEMM instead of FP32 slabs through an SGEMM: only the summation
// order differs, and calls below DENSE_PREFILL_MIN_TOKENS keep their decode routes and graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePrefill {
    TensorCore,
}

impl DensePrefill {
    pub fn covers(self, tokens: usize) -> bool {
        match self {
            Self::TensorCore => tokens >= DENSE_PREFILL_MIN_TOKENS,
        }
    }
}

// The tensor-core tile GEMM: 64 rows (routed rows of one expert, or tokens) against 64 weight rows decoded once into
// an F16 tile. Dense calls take it between `min_tokens` and `dequant_from`, where DensePrefill is cheaper; routed
// calls from `min_tokens` up, which is 1 for formats the fused decode and the expert GEMV do not cover, and from
// `f16_from` up through an F16 copy of the experts instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGemm {
    min_tokens: usize,
    dequant_from: usize,
    f16_from: usize,
    copy: ExpertCopy,
    schedule: MoeSchedule,
    slab: ExpertSlab,
}

impl TileGemm {
    fn dense(dequant_from: usize) -> Self {
        Self {
            min_tokens: DENSE_PREFILL_MIN_TOKENS,
            dequant_from,
            f16_from: usize::MAX,
            copy: ExpertCopy::default(),
            schedule: MoeSchedule::default(),
            slab: ExpertSlab::default(),
        }
    }

    fn routed(min_tokens: usize, f16_from: usize, prefill: ExpertPrefill) -> Self {
        Self {
            min_tokens,
            dequant_from: usize::MAX,
            f16_from,
            copy: prefill.copy,
            schedule: prefill.schedule,
            slab: prefill.slab,
        }
    }

    pub fn covers_dense(self, tokens: usize) -> bool {
        (self.min_tokens..self.dequant_from).contains(&tokens)
    }

    pub fn covers_routed(self, tokens: usize) -> bool {
        tokens >= self.min_tokens
    }

    /// Whether a routed call of this many tokens goes through the F16 copy of the experts.
    pub fn routed_f16(self, tokens: usize) -> bool {
        tokens >= self.min_tokens.max(self.f16_from)
    }

    /// The copy those calls go through.
    pub fn expert_copy(self) -> ExpertCopy {
        self.copy
    }

    /// How a fused routed MoE call through the copies schedules its decodes and GEMMs.
    pub fn moe_schedule(self) -> MoeSchedule {
        self.schedule
    }

    /// The prefill slab this stack reserves for its copies.
    pub fn expert_slab(self) -> ExpertSlab {
        self.slab
    }
}

// The routed prefill knobs a policy hands every expert stack's TileGemm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExpertPrefill {
    copy: ExpertCopy,
    schedule: MoeSchedule,
    slab: ExpertSlab,
}

// A fused routed MoE prefill call (gate and up through the GLU GEMM, then down, under one expert sort). Serial decodes
// and multiplies one group of experts after another on the call's stream, as the separate calls do; Pipelined splits
// the slab into two or three regions and runs the GEMMs on a stream of their own, so that the next groups decode while
// the current one multiplies. Both are bit for bit the separate calls; Pipelined hides the decodes in the model's
// prefill but slows the GEMMs they share SMs with, and measured 3.8% slower and less steady than Serial at 128K tokens.
// Discriminants are the kernel's kMoe values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum MoeSchedule {
    #[default]
    Serial = 0,
    Pipelined = 1,
}

impl FromStr for MoeSchedule {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "serial" => Self::Serial,
            "pipelined" => Self::Pipelined,
            other => candle_core::bail!("invalid {IQ_MOE_SCHEDULE_ENV} setting {other:?}"),
        })
    }
}

// The lane's prefill slab for expert copies: Single holds the F16 copy of one whole stack (capped at the prefill
// budget), Double twice that, which lets a pipelined call keep fewer, larger groups in flight (measured 0% for the I8
// copy and about 0.6% for the F16 one at 8192 tokens, for 400 MiB more per lane on the Flash-Next TP4 slice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertSlab {
    #[default]
    Single,
    Double,
}

impl ExpertSlab {
    /// Multiples of the single slab this one reserves.
    pub fn multiple(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Double => 2,
        }
    }
}

impl FromStr for ExpertSlab {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "single" => Self::Single,
            "double" => Self::Double,
            other => candle_core::bail!("invalid {IQ_EXPERT_SLAB_ENV} setting {other:?}"),
        })
    }
}

// The copy of the experts that routed prefill calls go through. I8 keeps a code per value and a half2 {L, d} record per
// 32 values for the formats whose decode is d * (L * k) with L * k exact in f16, which the GEMM rebuilds into the F16
// operands bit for bit from a little over half the bytes; the kernel falls back to F16 for the other formats.
// Discriminants are the kernel's kExpertCopy values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum ExpertCopy {
    F16 = 0,
    #[default]
    I8 = 1,
}

impl FromStr for ExpertCopy {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "i8" => Self::I8,
            "f16" => Self::F16,
            other => candle_core::bail!("invalid {IQ_EXPERT_COPY_ENV} setting {other:?}"),
        })
    }
}

// Which kernels take the calls past the decode GEMVs. Legacy drops the tile GEMM and the F16 prefill route: dense
// weights keep the FP32 slab SGEMM, experts the grouped or per-route kernels, and K-quants load as before. The decode
// GEMV coverage (more formats, heads, tied embeddings, the 320-tile split) does not depend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillGemm {
    #[default]
    Tile,
    Legacy,
}

impl FromStr for PrefillGemm {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "tile" => Self::Tile,
            "legacy" => Self::Legacy,
            other => candle_core::bail!("invalid {IQ_PREFILL_ENV} setting {other:?}"),
        })
    }
}

// Which kernels the dense decode GEMV of the formats in DSV41_DENSE_TYPES runs. Generic keeps iq_dense_gemv (and with it the
// bits of every checkpoint qualified on it); Dsv41 takes the kernels of v100_gguf_dsv41_dense.cu, which sum in another order
// and cover the narrow shapes (shared experts, 512-row projections) the generic tensor-core GEMV leaves to the strict path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseKernel {
    #[default]
    Generic,
    Dsv41,
}

impl FromStr for DenseKernel {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "generic" => Self::Generic,
            "dsv41" => Self::Dsv41,
            other => candle_core::bail!("invalid {IQ_DENSE_KERNEL_ENV} setting {other:?}"),
        })
    }
}

// Routed gate/up kernel choice; both kernels sum every route in the same order, so this only moves time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertSchedule {
    #[default]
    Auto,
    PerRoute,
    Grouped,
}

impl ExpertSchedule {
    pub fn grouped(self, tokens: usize) -> bool {
        match self {
            Self::Auto => tokens >= EXPERT_GROUP_MIN_TOKENS,
            Self::PerRoute => false,
            Self::Grouped => true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IqRoute {
    pub tensor_core: bool,
    pub audit: bool,
    pub head_gemv: bool,
    pub dense_gemv: Option<DenseGemv>,
    pub dense_kernel: DenseKernel,
    pub dense_prefill: Option<DensePrefill>,
    pub tile_gemm: Option<TileGemm>,
    pub expert_gemv: Option<ExpertSchedule>,
    pub replay: Option<IqReplay>,
    pub reference_bank: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IqPolicy {
    profile: IqProfile,
    types: Option<Vec<GgufDType>>,
    reference_bank: bool,
    expert_schedule: ExpertSchedule,
    dense_dequant_from: Option<usize>,
    routed_tile_from: Option<usize>,
    routed_f16_from: Option<usize>,
    expert: ExpertPrefill,
    prefill: PrefillGemm,
    dense_kernel: DenseKernel,
    compact_memory: bool,
    host_pages: HostPages,
}

impl IqPolicy {
    pub fn new(profile: IqProfile) -> Self {
        Self {
            profile,
            ..Self::default()
        }
    }

    // Restricts optimized routes to these storage formats; others stay on reference.
    pub fn with_types(mut self, types: Vec<GgufDType>) -> Self {
        self.types = Some(types);
        self
    }

    // Benchmark-only: also keep a reference bank for each optimized weight.
    pub fn with_reference_bank(mut self, enabled: bool) -> Self {
        self.reference_bank = enabled;
        self
    }

    // Benchmark-only: pins the routed expert kernel instead of choosing by token count.
    pub fn with_expert_schedule(mut self, schedule: ExpertSchedule) -> Self {
        self.expert_schedule = schedule;
        self
    }

    // Dense calls of at least this many tokens decode the whole weight to F16 for cuBLAS instead of the tile GEMM.
    pub fn with_dense_dequant_from(mut self, tokens: usize) -> Self {
        self.dense_dequant_from = Some(tokens);
        self
    }

    // Tokens routed to experts take the tile GEMM from this count; formats without a decode kernel always do.
    pub fn with_routed_tile_from(mut self, tokens: usize) -> Self {
        self.routed_tile_from = Some(tokens);
        self
    }

    // Routed calls of at least this many tokens go through an F16 copy of the experts instead of the decode tile GEMM.
    pub fn with_routed_f16_from(mut self, tokens: usize) -> Self {
        self.routed_f16_from = Some(tokens);
        self
    }

    pub fn with_expert_copy(mut self, copy: ExpertCopy) -> Self {
        self.expert.copy = copy;
        self
    }

    pub fn with_moe_schedule(mut self, schedule: MoeSchedule) -> Self {
        self.expert.schedule = schedule;
        self
    }

    pub fn with_expert_slab(mut self, slab: ExpertSlab) -> Self {
        self.expert.slab = slab;
        self
    }

    pub fn with_prefill(mut self, prefill: PrefillGemm) -> Self {
        self.prefill = prefill;
        self
    }

    pub fn with_compact_memory(mut self, enabled: bool) -> Self {
        self.compact_memory = enabled;
        self
    }

    #[cfg(any(test, feature = "v100"))]
    pub(crate) fn compact_memory(&self) -> bool {
        self.compact_memory
    }

    pub fn with_host_pages(mut self, pages: HostPages) -> Self {
        self.host_pages = pages;
        self
    }

    #[cfg(feature = "v100")]
    pub(crate) fn host_pages(&self) -> HostPages {
        self.host_pages
    }

    pub fn with_dense_kernel(mut self, kernel: DenseKernel) -> Self {
        self.dense_kernel = kernel;
        self
    }

    pub fn from_env() -> Result<Self> {
        let profile = match std::env::var(IQ_PROFILE_ENV) {
            Err(std::env::VarError::NotPresent) => IqProfile::default(),
            value => value.map_err(Error::wrap)?.parse()?,
        };
        let mut policy = Self::new(profile).with_reference_bank(
            std::env::var(IQ_REFERENCE_BANK_ENV).is_ok_and(|value| value == "1"),
        );
        if let Ok(types) = std::env::var(IQ_TYPES_ENV) {
            policy = policy.with_types(parse_iq_types(&types)?);
        }
        if let Ok(tokens) = std::env::var(IQ_DENSE_DEQUANT_ENV) {
            let tokens = tokens.parse().map_err(|_| {
                Error::msg(format!("invalid {IQ_DENSE_DEQUANT_ENV} setting {tokens:?}"))
            })?;
            policy = policy.with_dense_dequant_from(tokens);
        }
        if let Ok(tokens) = std::env::var(IQ_TILE_ROUTED_ENV) {
            let tokens = tokens.parse().map_err(|_| {
                Error::msg(format!("invalid {IQ_TILE_ROUTED_ENV} setting {tokens:?}"))
            })?;
            policy = policy.with_routed_tile_from(tokens);
        }
        if let Ok(tokens) = std::env::var(IQ_EXPERT_F16_ENV) {
            let tokens = tokens.parse().map_err(|_| {
                Error::msg(format!("invalid {IQ_EXPERT_F16_ENV} setting {tokens:?}"))
            })?;
            policy = policy.with_routed_f16_from(tokens);
        }
        if let Ok(copy) = std::env::var(IQ_EXPERT_COPY_ENV) {
            policy = policy.with_expert_copy(copy.parse()?);
        }
        if let Ok(schedule) = std::env::var(IQ_MOE_SCHEDULE_ENV) {
            policy = policy.with_moe_schedule(schedule.parse()?);
        }
        if let Ok(slab) = std::env::var(IQ_EXPERT_SLAB_ENV) {
            policy = policy.with_expert_slab(slab.parse()?);
        }
        if let Ok(prefill) = std::env::var(IQ_PREFILL_ENV) {
            policy = policy.with_prefill(prefill.parse()?);
        }
        if let Ok(kernel) = std::env::var(IQ_DENSE_KERNEL_ENV) {
            policy = policy.with_dense_kernel(kernel.parse()?);
        }
        Ok(policy)
    }

    pub fn profile(&self) -> IqProfile {
        self.profile
    }

    /// Whether this profile runs the K-quants through the packed kernels (dense GEMV, heads, prefill), which makes
    /// loading them packed pay off in archives without any IQ tensor.
    pub fn packs_k_quants(&self) -> bool {
        self.profile.dense_gemv() == Some(DenseGemv::Batched) && self.prefill == PrefillGemm::Tile
    }

    /// Whether a routed prefill call of `tokens` tokens decodes a copy of the experts (once per call), which a wider
    /// prompt chunk spreads over more tokens.
    pub fn decodes_expert_copies(&self, tokens: usize) -> bool {
        EXPERT_GEMV_TYPES.iter().any(|&dtype| {
            self.route(dtype, IqRole::Experts)
                .tile_gemm
                .is_some_and(|tile| tile.routed_f16(tokens))
        })
    }

    pub fn route(&self, dtype: GgufDType, role: IqRole) -> IqRoute {
        let named = match role {
            IqRole::OutputHead => dtype == PROFILE_HEAD_TYPE,
            IqRole::ExpertDown => PROFILE_DOWN_TYPES.contains(&dtype),
            IqRole::Dense | IqRole::Embedding | IqRole::Experts => false,
        };
        let (tensor_core, audit) = match self.profile {
            IqProfile::Reference => (false, false),
            IqProfile::TensorCore => (true, false),
            IqProfile::TensorCoreDense => (!role.experts(), false),
            IqProfile::TensorCoreExperts => (role.experts(), false),
            IqProfile::TensorCoreDownHead
            | IqProfile::TensorCoreDecode
            | IqProfile::TensorCoreDecodeWide
            | IqProfile::TensorCoreDecodeGemv
            | IqProfile::TensorCoreDecodeGemvExperts
            | IqProfile::TensorCoreGemvAll
            | IqProfile::TensorCoreDecodeSplitK => (named, false),
            IqProfile::TensorCoreAudit => (true, true),
        };
        let admitted = self
            .types
            .as_ref()
            .is_none_or(|types| types.contains(&dtype));
        let tensor_core = tensor_core && admitted;
        let audit = audit && admitted;
        let replay = self
            .profile
            .dense_replay()
            .filter(|_| !tensor_core && !role.experts());
        let expert_gemv = (self.profile.expert_gemv()
            && admitted
            && match role {
                IqRole::Experts => EXPERT_GEMV_TYPES.contains(&dtype),
                IqRole::ExpertDown => EXPERT_DOWN_GEMV_TYPES.contains(&dtype),
                IqRole::Dense | IqRole::OutputHead | IqRole::Embedding => false,
            })
        .then_some(self.expert_schedule);
        let tiled = self.prefill == PrefillGemm::Tile && admitted;
        let routed_from = self.routed_tile_from.unwrap_or(ROUTED_TILE_FROM);
        let f16_from = self.routed_f16_from.unwrap_or(ROUTED_F16_FROM);
        let tile_gemm = (self.profile.tile_gemm() && tiled && TILE_GEMM_TYPES.contains(&dtype))
            .then(|| match role {
                IqRole::Dense | IqRole::OutputHead | IqRole::Embedding => {
                    TileGemm::dense(self.dense_dequant_from.unwrap_or(DENSE_DEQUANT_FROM))
                }
                IqRole::Experts if expert_gemv.is_some() => {
                    TileGemm::routed(routed_from, f16_from, self.expert)
                }
                IqRole::ExpertDown if named || expert_gemv.is_some() => {
                    TileGemm::routed(routed_from, f16_from, self.expert)
                }
                IqRole::Experts | IqRole::ExpertDown => TileGemm::routed(1, f16_from, self.expert),
            });
        let dense_gemv = self.profile.dense_gemv().filter(|&gemv| {
            admitted
                && DENSE_GEMV_TYPES.contains(&dtype)
                && match role {
                    IqRole::Dense => true,
                    // Heads (tied ones are the embedding table) take the batched GEMV; Q6_K heads keep the
                    // named single-token kernel.
                    IqRole::OutputHead => gemv == DenseGemv::Batched && !named,
                    IqRole::Embedding => gemv == DenseGemv::Batched,
                    IqRole::Experts | IqRole::ExpertDown => false,
                }
        });
        // Dense projections and heads, and the grouped output projection (a small rank-3 stack read as groups, not routed
        // experts); a lookup table keeps the generic kernel since the chunk copy would only cost memory.
        let dense_kernel = if DSV41_DENSE_TYPES.contains(&dtype)
            && ((dense_gemv.is_some() && role != IqRole::Embedding)
                || (role == IqRole::Experts && tile_gemm.is_some()))
        {
            self.dense_kernel
        } else {
            DenseKernel::Generic
        };
        IqRoute {
            tensor_core,
            audit,
            head_gemv: tensor_core && role == IqRole::OutputHead && self.profile.named_roles_only(),
            dense_gemv,
            dense_kernel,
            dense_prefill: self.profile.dense_prefill().filter(|_| {
                tiled && matches!(role, IqRole::Dense | IqRole::OutputHead | IqRole::Embedding)
            }),
            tile_gemm,
            expert_gemv,
            replay,
            reference_bank: self.reference_bank
                && !audit
                && (tensor_core || replay.is_some() || expert_gemv.is_some()),
        }
    }
}

pub fn parse_iq_types(list: &str) -> Result<Vec<GgufDType>> {
    list.split(',')
        .map(str::trim)
        .map(|name| {
            (0..=u32::from(u8::MAX))
                .map(GgufDType::new)
                .find(|&dtype| iq::supported(dtype) && dtype.name() == name)
                .ok_or_else(|| Error::msg(format!("unsupported {IQ_TYPES_ENV} format {name:?}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_precision_contract_does_not_select_legacy_activation_quantization() -> Result<()> {
        for m in [1, 2, 3, 4, 5, 7, 8, 9, 16, 20, 32, 128, 512, 2048, 4096] {
            for k in [160, 640] {
                assert_eq!(
                    q8_route(m, 2560, k, Q8Backend::Auto)?,
                    if Q8_QUALIFIED_ROWS.contains(&m) {
                        Q8Route::TensorCore
                    } else {
                        Q8Route::Reference
                    }
                );
            }
            for (n, k) in [(35, 160), (2559, 640), (2560, 128)] {
                assert_eq!(q8_route(m, n, k, Q8Backend::Auto)?, Q8Route::Reference);
            }
            assert_eq!(
                q8_route(m, 2560, 640, Q8Backend::Reference)?,
                Q8Route::Reference
            );
            assert_eq!(
                q8_route(m, 35, 160, Q8Backend::TensorCore).is_ok(),
                m <= Q8_SMALL_MAX_ROWS
            );
        }
        for (m, n, k) in [
            (0, 32, 32),
            (1, 0, 32),
            (1, 32, 0),
            (1, 32, 33),
            (usize::MAX, 32, 32),
        ] {
            assert!(q8_route(m, n, k, Q8Backend::Auto).is_err());
        }
        Ok(())
    }

    #[test]
    fn q8_workspace_budget_is_a_hard_bound() -> Result<()> {
        assert_eq!(q8_slab_rows(2560, 640, Q8_DEFAULT_DEQUANT_BYTES)?, 2560);
        assert_eq!(q8_slab_rows(2560, 640, 1280 * 7)?, 7);
        assert!(q8_slab_rows(2560, 640, 1279).is_err());
        assert!(q8_slab_rows(2560, 33, Q8_DEFAULT_DEQUANT_BYTES).is_err());
        Ok(())
    }

    const IQ3_S: GgufDType = GgufDType::new(21);
    const Q2_K: GgufDType = GgufDType::new(10);

    fn route(profile: IqProfile, dtype: GgufDType, role: IqRole) -> IqRoute {
        IqPolicy::new(profile).route(dtype, role)
    }

    #[test]
    fn iq_profile_parses_every_documented_name() -> Result<()> {
        for (name, profile) in [
            ("reference", IqProfile::Reference),
            ("tensorcore", IqProfile::TensorCore),
            ("tensorcore-dense", IqProfile::TensorCoreDense),
            ("tensorcore-experts", IqProfile::TensorCoreExperts),
            ("tensorcore-down-head", IqProfile::TensorCoreDownHead),
            ("tensorcore-decode", IqProfile::TensorCoreDecode),
            ("tensorcore-decode-wide", IqProfile::TensorCoreDecodeWide),
            ("tensorcore-decode-gemv", IqProfile::TensorCoreDecodeGemv),
            (
                "tensorcore-decode-gemv-experts",
                IqProfile::TensorCoreDecodeGemvExperts,
            ),
            ("tensorcore-gemv-all", IqProfile::TensorCoreGemvAll),
            (
                "tensorcore-decode-splitk",
                IqProfile::TensorCoreDecodeSplitK,
            ),
            ("tensorcore-audit", IqProfile::TensorCoreAudit),
        ] {
            assert_eq!(name.parse::<IqProfile>()?, profile);
        }
        for name in ["", "Reference", "tensorcore-decode ", "legacy"] {
            assert!(name.parse::<IqProfile>().is_err());
        }
        Ok(())
    }

    #[test]
    fn iq_roles_come_from_rank_and_source_name() {
        assert_eq!(IqRole::of(2, Some("output.weight")), IqRole::OutputHead);
        assert_eq!(IqRole::of(2, Some("blk.0.attn_qkv.weight")), IqRole::Dense);
        assert_eq!(IqRole::of(2, None), IqRole::Dense);
        assert_eq!(IqRole::of(2, Some("token_embd.weight")), IqRole::Embedding);
        assert_eq!(IqRole::of(3, Some("output.weight")), IqRole::Experts);
        assert_eq!(
            IqRole::of(3, Some("blk.7.ffn_down_exps.weight")),
            IqRole::ExpertDown
        );
        assert_eq!(
            IqRole::of(3, Some("blk.7.ffn_gate_exps.weight")),
            IqRole::Experts
        );
        assert_eq!(
            IqRole::of(2, Some("blk.7.ffn_down_exps.weight")),
            IqRole::Dense
        );
    }

    #[test]
    fn iq_broad_profiles_split_only_by_dense_or_experts() {
        for role in [
            IqRole::Dense,
            IqRole::Embedding,
            IqRole::OutputHead,
            IqRole::Experts,
            IqRole::ExpertDown,
        ] {
            assert_eq!(
                route(IqProfile::Reference, GgufDType::Q6_K, role),
                IqRoute::default()
            );
            let all = route(IqProfile::TensorCore, GgufDType::Q6_K, role);
            assert!(all.tensor_core && !all.audit && !all.head_gemv && all.replay.is_none());
            assert_eq!(
                route(IqProfile::TensorCoreDense, IQ3_S, role).tensor_core,
                !role.experts()
            );
            assert_eq!(
                route(IqProfile::TensorCoreExperts, IQ3_S, role).tensor_core,
                role.experts()
            );
            let audit = route(IqProfile::TensorCoreAudit, IQ3_S, role);
            assert!(audit.tensor_core && audit.audit && audit.replay.is_none());
        }
    }

    #[test]
    fn iq_named_profiles_select_only_the_qualified_roles() {
        for profile in [
            IqProfile::TensorCoreDownHead,
            IqProfile::TensorCoreDecode,
            IqProfile::TensorCoreDecodeWide,
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreDecodeGemvExperts,
            IqProfile::TensorCoreGemvAll,
            IqProfile::TensorCoreDecodeSplitK,
        ] {
            let head = route(profile, GgufDType::Q6_K, IqRole::OutputHead);
            assert!(head.tensor_core && head.head_gemv && head.replay.is_none());
            for dtype in [GgufDType::IQ4_NL, GgufDType::Q2_0] {
                let down = route(profile, dtype, IqRole::ExpertDown);
                assert!(down.tensor_core && !down.head_gemv && down.replay.is_none());
            }
            for (dtype, role) in [
                (GgufDType::IQ4_XS, IqRole::OutputHead),
                (GgufDType::Q6_K, IqRole::Dense),
                (IQ3_S, IqRole::ExpertDown),
                (GgufDType::IQ4_NL, IqRole::Experts),
            ] {
                let other = route(profile, dtype, role);
                assert!(!other.tensor_core && !other.head_gemv);
                let replay = profile.dense_replay().filter(|_| !role.experts());
                assert_eq!(other.replay, replay);
            }
        }
        assert_eq!(
            route(IqProfile::TensorCoreDecode, GgufDType::Q6_K, IqRole::Dense).replay,
            Some(IqReplay::Strict)
        );
        assert_eq!(
            route(
                IqProfile::TensorCoreDecodeWide,
                GgufDType::Q5_K,
                IqRole::Dense
            )
            .replay,
            Some(IqReplay::Wide)
        );
        assert_eq!(
            route(
                IqProfile::TensorCoreDownHead,
                GgufDType::Q6_K,
                IqRole::Dense
            )
            .replay,
            None
        );
        let split = route(
            IqProfile::TensorCoreDecodeSplitK,
            GgufDType::Q4_K,
            IqRole::Dense,
        );
        assert_eq!(split.replay, Some(IqReplay::SplitK));
        assert!(!split.tensor_core && split.dense_gemv.is_none());
    }

    #[test]
    fn iq_types_and_reference_bank_narrow_the_selected_routes() {
        let policy = IqPolicy::new(IqProfile::TensorCoreDecode).with_types(vec![GgufDType::IQ4_NL]);
        let head = policy.route(GgufDType::Q6_K, IqRole::OutputHead);
        assert!(!head.tensor_core && !head.head_gemv);
        assert_eq!(head.replay, Some(IqReplay::Strict));
        assert!(
            !policy
                .route(GgufDType::Q2_0, IqRole::ExpertDown)
                .tensor_core
        );
        assert!(
            policy
                .route(GgufDType::IQ4_NL, IqRole::ExpertDown)
                .tensor_core
        );
        let audit = IqPolicy::new(IqProfile::TensorCoreAudit)
            .with_types(vec![GgufDType::IQ4_NL])
            .with_reference_bank(true);
        assert_eq!(audit.route(IQ3_S, IqRole::Dense), IqRoute::default());
        assert!(!audit.route(GgufDType::IQ4_NL, IqRole::Dense).reference_bank);

        let bank = IqPolicy::new(IqProfile::TensorCoreDecode).with_reference_bank(true);
        assert!(
            bank.route(GgufDType::Q6_K, IqRole::OutputHead)
                .reference_bank
        );
        assert!(bank.route(GgufDType::Q4_K, IqRole::Dense).reference_bank);
        assert!(!bank.route(IQ3_S, IqRole::Experts).reference_bank);
        assert!(
            !IqPolicy::new(IqProfile::TensorCoreDecode)
                .route(GgufDType::Q6_K, IqRole::OutputHead)
                .reference_bank
        );
    }

    #[test]
    fn iq_decode_gemv_adds_only_dense_projections_in_supported_formats() {
        let profile = IqProfile::TensorCoreDecodeGemv;
        for dtype in DENSE_GEMV_TYPES {
            let dense = route(profile, dtype, IqRole::Dense);
            assert_eq!(dense.dense_gemv, Some(DenseGemv::SingleToken));
            assert!(!dense.tensor_core && !dense.head_gemv);
            assert_eq!(dense.replay, Some(IqReplay::Strict));
        }
        assert!(route(profile, Q2_K, IqRole::Dense).dense_gemv.is_none());
        let embedding = route(profile, GgufDType::Q6_K, IqRole::Embedding);
        assert!(embedding.dense_gemv.is_none() && !embedding.tensor_core);
        assert_eq!(embedding.replay, Some(IqReplay::Strict));
        let head = route(profile, GgufDType::Q6_K, IqRole::OutputHead);
        assert!(head.head_gemv && head.dense_gemv.is_none());
        for role in [IqRole::Experts, IqRole::ExpertDown] {
            assert!(route(profile, GgufDType::IQ4_NL, role).dense_gemv.is_none());
        }
        for other in [
            IqProfile::TensorCore,
            IqProfile::TensorCoreDense,
            IqProfile::TensorCoreDecode,
            IqProfile::TensorCoreAudit,
        ] {
            assert!(route(other, GgufDType::Q6_K, IqRole::Dense)
                .dense_gemv
                .is_none());
        }
        let filtered = IqPolicy::new(profile)
            .with_types(vec![GgufDType::Q6_K])
            .with_reference_bank(true);
        assert!(filtered
            .route(GgufDType::Q6_K, IqRole::Dense)
            .dense_gemv
            .is_some());
        assert!(filtered
            .route(GgufDType::Q4_K, IqRole::Dense)
            .dense_gemv
            .is_none());
        assert!(
            filtered
                .route(GgufDType::Q6_K, IqRole::Dense)
                .reference_bank
        );
    }

    #[test]
    fn iq_expert_gemv_adds_only_routed_gate_and_up_projections_and_the_v41_down_formats() {
        let profile = IqProfile::TensorCoreDecodeGemvExperts;
        for dtype in EXPERT_GEMV_TYPES {
            let experts = route(profile, dtype, IqRole::Experts);
            assert_eq!(experts.expert_gemv, Some(ExpertSchedule::Auto));
            assert!(!experts.tensor_core && experts.dense_gemv.is_none());
            assert_eq!(experts.replay, None);
            assert_eq!(
                route(profile, dtype, IqRole::ExpertDown)
                    .expert_gemv
                    .is_some(),
                EXPERT_DOWN_GEMV_TYPES.contains(&dtype)
            );
            assert!(route(profile, dtype, IqRole::Dense).expert_gemv.is_none());
        }
        assert!(route(profile, GgufDType::Q6_K, IqRole::Dense)
            .dense_gemv
            .is_some());
        let down = route(profile, GgufDType::IQ4_NL, IqRole::ExpertDown);
        assert!(down.tensor_core && down.expert_gemv.is_none());
        assert!(route(profile, GgufDType::Q6_K, IqRole::Experts)
            .expert_gemv
            .is_none());
        for other in [
            IqProfile::TensorCoreDecode,
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreExperts,
        ] {
            assert!(route(other, GgufDType::IQ3_S, IqRole::Experts)
                .expert_gemv
                .is_none());
        }
        let bank = IqPolicy::new(profile)
            .with_types(vec![GgufDType::IQ3_S])
            .with_reference_bank(true);
        assert!(bank.route(GgufDType::IQ3_S, IqRole::Experts).reference_bank);
        assert!(bank
            .route(GgufDType::IQ2_S, IqRole::Experts)
            .expert_gemv
            .is_none());
        assert!(!bank.route(GgufDType::IQ2_S, IqRole::Experts).reference_bank);
    }

    #[test]
    fn iq_gemv_all_batches_dense_calls_and_carries_the_expert_schedule() {
        let profile = IqProfile::TensorCoreGemvAll;
        for dtype in DENSE_GEMV_TYPES {
            let dense = route(profile, dtype, IqRole::Dense);
            assert_eq!(dense.dense_gemv, Some(DenseGemv::Batched));
            assert_eq!(dense.replay, Some(IqReplay::Strict));
        }
        for dtype in EXPERT_GEMV_TYPES {
            assert_eq!(
                route(profile, dtype, IqRole::Experts).expert_gemv,
                Some(ExpertSchedule::Auto)
            );
            assert_eq!(
                IqPolicy::new(profile)
                    .with_expert_schedule(ExpertSchedule::Grouped)
                    .route(dtype, IqRole::Experts)
                    .expert_gemv,
                Some(ExpertSchedule::Grouped)
            );
        }
        let head = route(profile, GgufDType::Q6_K, IqRole::OutputHead);
        assert!(head.tensor_core && head.head_gemv && head.dense_gemv.is_none());
    }

    #[test]
    fn only_the_batched_profile_packs_k_quants_in_archives_without_iq_tensors() {
        for profile in [
            IqProfile::Reference,
            IqProfile::TensorCore,
            IqProfile::TensorCoreDense,
            IqProfile::TensorCoreExperts,
            IqProfile::TensorCoreDownHead,
            IqProfile::TensorCoreDecode,
            IqProfile::TensorCoreDecodeWide,
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreDecodeGemvExperts,
            IqProfile::TensorCoreDecodeSplitK,
            IqProfile::TensorCoreAudit,
        ] {
            assert!(!IqPolicy::new(profile).packs_k_quants(), "{profile:?}");
        }
        assert!(IqPolicy::new(IqProfile::TensorCoreGemvAll).packs_k_quants());
    }

    #[test]
    fn iq_gemv_all_routes_heads_and_tied_embeddings_through_the_batched_gemv() {
        let profile = IqProfile::TensorCoreGemvAll;
        for dtype in [GgufDType::Q4_K, GgufDType::Q5_K, IQ3_S, GgufDType::IQ4_XS] {
            let head = route(profile, dtype, IqRole::OutputHead);
            assert_eq!(head.dense_gemv, Some(DenseGemv::Batched));
            assert!(!head.tensor_core && !head.head_gemv);
        }
        for dtype in DENSE_GEMV_TYPES {
            let embedding = route(profile, dtype, IqRole::Embedding);
            assert_eq!(embedding.dense_gemv, Some(DenseGemv::Batched));
            assert!(!embedding.tensor_core && !embedding.head_gemv);
        }
        let q6_head = route(profile, GgufDType::Q6_K, IqRole::OutputHead);
        assert!(q6_head.head_gemv && q6_head.dense_gemv.is_none());
        assert!(route(profile, Q2_K, IqRole::OutputHead)
            .dense_gemv
            .is_none());
        assert!(route(profile, Q2_K, IqRole::Embedding).dense_gemv.is_none());
        for single in [
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreDecodeGemvExperts,
        ] {
            assert!(route(single, GgufDType::Q4_K, IqRole::OutputHead)
                .dense_gemv
                .is_none());
            assert!(route(single, GgufDType::Q4_K, IqRole::Embedding)
                .dense_gemv
                .is_none());
        }
        let filtered = IqPolicy::new(profile).with_types(vec![GgufDType::Q6_K]);
        assert!(filtered
            .route(GgufDType::Q4_K, IqRole::Embedding)
            .dense_gemv
            .is_none());
    }

    #[test]
    fn iq_gemv_all_sends_large_dense_calls_of_every_format_to_the_tensor_core_prefill() {
        let profile = IqProfile::TensorCoreGemvAll;
        for role in [IqRole::Dense, IqRole::OutputHead, IqRole::Embedding] {
            for dtype in DENSE_GEMV_TYPES.into_iter().chain([Q2_K, GgufDType::Q2_0]) {
                let route = route(profile, dtype, role);
                assert_eq!(route.dense_prefill, Some(DensePrefill::TensorCore));
            }
        }
        for role in [IqRole::Experts, IqRole::ExpertDown] {
            assert!(route(profile, GgufDType::Q6_K, role)
                .dense_prefill
                .is_none());
        }
        for other in [
            IqProfile::Reference,
            IqProfile::TensorCore,
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreDecodeGemvExperts,
            IqProfile::TensorCoreAudit,
        ] {
            assert!(route(other, GgufDType::Q4_K, IqRole::Dense)
                .dense_prefill
                .is_none());
        }
        let filtered = IqPolicy::new(profile).with_types(vec![GgufDType::Q6_K]);
        assert!(filtered
            .route(GgufDType::Q4_K, IqRole::Dense)
            .dense_prefill
            .is_none());
        assert!(!DensePrefill::TensorCore.covers(DENSE_GEMV_MAX_TOKENS));
        assert!(DensePrefill::TensorCore.covers(DENSE_PREFILL_MIN_TOKENS));
        assert!(DensePrefill::TensorCore.covers(8192));
    }

    #[test]
    fn iq_gemv_all_dequantizes_dense_calls_past_the_gemv_and_a_policy_opens_the_tile_window() {
        let profile = IqProfile::TensorCoreGemvAll;
        for role in [IqRole::Dense, IqRole::OutputHead, IqRole::Embedding] {
            for dtype in TILE_GEMM_TYPES {
                let found = route(profile, dtype, role);
                let tile = found.tile_gemm.unwrap();
                for tokens in [DENSE_GEMV_MAX_TOKENS, DENSE_PREFILL_MIN_TOKENS, 512, 8192] {
                    assert!(!tile.covers_dense(tokens));
                }
                let prefill = found.dense_prefill.unwrap();
                assert!(!prefill.covers(DENSE_GEMV_MAX_TOKENS));
                assert!(prefill.covers(DENSE_PREFILL_MIN_TOKENS) && prefill.covers(8192));
            }
            assert!(route(profile, Q2_K, role).tile_gemm.is_none());
        }
        let tuned = IqPolicy::new(profile).with_dense_dequant_from(2048);
        let tile = tuned
            .route(GgufDType::Q4_K, IqRole::Dense)
            .tile_gemm
            .unwrap();
        assert!(!tile.covers_dense(DENSE_GEMV_MAX_TOKENS));
        assert!(tile.covers_dense(DENSE_PREFILL_MIN_TOKENS) && tile.covers_dense(2047));
        assert!(!tile.covers_dense(2048));
    }

    #[test]
    fn iq_gemv_all_sends_routed_experts_through_the_f16_copy_from_the_policy_threshold() {
        let profile = IqProfile::TensorCoreGemvAll;
        for (dtype, role) in [
            (IQ3_S, IqRole::Experts),
            (GgufDType::IQ4_NL, IqRole::ExpertDown),
            (GgufDType::Q4_K, IqRole::Experts),
            (GgufDType::Q6_K, IqRole::ExpertDown),
        ] {
            let tile = route(profile, dtype, role).tile_gemm.unwrap();
            assert!(!tile.routed_f16(ROUTED_F16_FROM - 1));
            assert!(tile.routed_f16(ROUTED_F16_FROM) && tile.routed_f16(100_000));
        }
        // K-quant experts have no fused decode: the decode tile GEMM takes them from one token, the F16 copy from the threshold.
        let k_quant = route(profile, GgufDType::Q4_K, IqRole::Experts)
            .tile_gemm
            .unwrap();
        assert!(k_quant.covers_routed(1) && !k_quant.routed_f16(1));
        let decode_only = IqPolicy::new(profile)
            .with_routed_tile_from(DENSE_PREFILL_MIN_TOKENS)
            .with_routed_f16_from(usize::MAX);
        let tile = decode_only.route(IQ3_S, IqRole::Experts).tile_gemm.unwrap();
        assert!(tile.covers_routed(DENSE_PREFILL_MIN_TOKENS) && !tile.routed_f16(100_000));
        let early = IqPolicy::new(profile)
            .with_routed_tile_from(DENSE_PREFILL_MIN_TOKENS)
            .with_routed_f16_from(DENSE_PREFILL_MIN_TOKENS);
        let tile = early.route(IQ3_S, IqRole::Experts).tile_gemm.unwrap();
        assert!(
            !tile.routed_f16(DENSE_GEMV_MAX_TOKENS) && tile.routed_f16(DENSE_PREFILL_MIN_TOKENS)
        );
        for dtype in TILE_GEMM_TYPES {
            let dense = route(profile, dtype, IqRole::Dense).tile_gemm.unwrap();
            assert!(!dense.routed_f16(100_000));
        }
    }

    #[test]
    fn routed_experts_take_the_i8_copy_unless_the_policy_names_f16() -> Result<()> {
        let profile = IqProfile::TensorCoreGemvAll;
        for role in [IqRole::Experts, IqRole::ExpertDown] {
            let tile = route(profile, GgufDType::IQ4_NL, role).tile_gemm.unwrap();
            assert_eq!(tile.expert_copy(), ExpertCopy::I8);
            let f16 = IqPolicy::new(profile).with_expert_copy(ExpertCopy::F16);
            let tile = f16.route(GgufDType::IQ4_NL, role).tile_gemm.unwrap();
            assert_eq!(tile.expert_copy(), ExpertCopy::F16);
        }
        assert_eq!("i8".parse::<ExpertCopy>()?, ExpertCopy::I8);
        assert_eq!("f16".parse::<ExpertCopy>()?, ExpertCopy::F16);
        assert!("int8".parse::<ExpertCopy>().is_err());
        Ok(())
    }

    #[test]
    fn expert_copies_are_decoded_only_by_the_tile_profiles_with_the_tile_prefill() {
        const CHUNK: usize = 16_384;
        for profile in [IqProfile::Reference, IqProfile::TensorCoreDecode] {
            assert!(!IqPolicy::new(profile).decodes_expert_copies(CHUNK));
        }
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll);
        assert!(policy.decodes_expert_copies(CHUNK));
        assert!(!policy.decodes_expert_copies(ROUTED_F16_FROM - 1));
        assert!(!policy
            .clone()
            .with_prefill(PrefillGemm::Legacy)
            .decodes_expert_copies(CHUNK));
        assert!(!policy
            .clone()
            .with_routed_f16_from(usize::MAX)
            .decodes_expert_copies(CHUNK));
        assert!(!policy
            .clone()
            .with_types(vec![GgufDType::IQ4_NL, GgufDType::Q2_0])
            .decodes_expert_copies(CHUNK));
        assert!(policy
            .with_types(vec![GgufDType::IQ3_S])
            .decodes_expert_copies(CHUNK));
    }

    #[test]
    fn routed_experts_run_the_fused_moe_serially_in_the_single_slab_unless_the_policy_says_otherwise(
    ) -> Result<()> {
        let profile = IqProfile::TensorCoreGemvAll;
        for role in [IqRole::Experts, IqRole::ExpertDown] {
            let tile = route(profile, GgufDType::IQ3_S, role).tile_gemm.unwrap();
            assert_eq!(tile.moe_schedule(), MoeSchedule::Serial);
            assert_eq!(tile.expert_slab(), ExpertSlab::Single);
            let pipelined = IqPolicy::new(profile)
                .with_moe_schedule(MoeSchedule::Pipelined)
                .with_expert_slab(ExpertSlab::Double);
            let tile = pipelined.route(GgufDType::IQ3_S, role).tile_gemm.unwrap();
            assert_eq!(tile.moe_schedule(), MoeSchedule::Pipelined);
            assert_eq!(tile.expert_slab(), ExpertSlab::Double);
        }
        assert_eq!("serial".parse::<MoeSchedule>()?, MoeSchedule::Serial);
        assert_eq!("pipelined".parse::<MoeSchedule>()?, MoeSchedule::Pipelined);
        assert!("overlap".parse::<MoeSchedule>().is_err());
        assert_eq!("single".parse::<ExpertSlab>()?, ExpertSlab::Single);
        assert_eq!("double".parse::<ExpertSlab>()?, ExpertSlab::Double);
        assert!("2".parse::<ExpertSlab>().is_err());
        assert_eq!(
            ExpertSlab::Double.multiple(),
            2 * ExpertSlab::Single.multiple()
        );
        Ok(())
    }

    #[test]
    fn iq_gemv_all_tiles_routed_experts_past_the_fused_decode_and_covers_k_quant_experts() {
        let profile = IqProfile::TensorCoreGemvAll;
        for dtype in EXPERT_GEMV_TYPES {
            let tile = route(profile, dtype, IqRole::Experts).tile_gemm.unwrap();
            assert!(!tile.covers_routed(DENSE_PREFILL_MIN_TOKENS));
            assert!(!tile.covers_routed(ROUTED_TILE_FROM - 1));
            assert!(tile.covers_routed(ROUTED_TILE_FROM) && tile.covers_routed(100_000));
        }
        let down = route(profile, GgufDType::IQ4_NL, IqRole::ExpertDown);
        assert!(down.tensor_core);
        let tile = down.tile_gemm.unwrap();
        assert!(!tile.covers_routed(ROUTED_TILE_FROM - 1));
        assert!(tile.covers_routed(ROUTED_TILE_FROM));
        let q2_0 = route(profile, GgufDType::Q2_0, IqRole::ExpertDown)
            .tile_gemm
            .unwrap();
        assert!(!q2_0.covers_routed(ROUTED_TILE_FROM - 1) && q2_0.covers_routed(ROUTED_TILE_FROM));
        let early = IqPolicy::new(profile).with_routed_tile_from(DENSE_PREFILL_MIN_TOKENS);
        for (dtype, role) in [
            (IQ3_S, IqRole::Experts),
            (GgufDType::IQ4_NL, IqRole::ExpertDown),
            (GgufDType::Q2_0, IqRole::ExpertDown),
        ] {
            let tile = early.route(dtype, role).tile_gemm.unwrap();
            assert!(!tile.covers_routed(DENSE_GEMV_MAX_TOKENS));
            assert!(tile.covers_routed(DENSE_PREFILL_MIN_TOKENS));
        }
        // Q2_K has no tile decoder; Q4_K, Q5_K and Q6_K experts have no decode kernel, so the tile GEMM serves one token.
        assert!(route(profile, Q2_K, IqRole::ExpertDown).tile_gemm.is_none());
        for role in [IqRole::Experts, IqRole::ExpertDown] {
            for dtype in [GgufDType::Q4_K, GgufDType::Q5_K, GgufDType::Q6_K] {
                assert!(route(profile, dtype, role)
                    .tile_gemm
                    .unwrap()
                    .covers_routed(1));
            }
        }
        for other in [
            IqProfile::Reference,
            IqProfile::TensorCore,
            IqProfile::TensorCoreDecode,
            IqProfile::TensorCoreDecodeGemv,
            IqProfile::TensorCoreDecodeGemvExperts,
            IqProfile::TensorCoreAudit,
        ] {
            assert!(route(other, IQ3_S, IqRole::Experts).tile_gemm.is_none());
            assert!(route(other, GgufDType::Q4_K, IqRole::Dense)
                .tile_gemm
                .is_none());
        }
        let filtered = IqPolicy::new(profile).with_types(vec![IQ3_S]);
        assert!(filtered.route(IQ3_S, IqRole::Experts).tile_gemm.is_some());
        assert!(filtered
            .route(GgufDType::IQ2_S, IqRole::Experts)
            .tile_gemm
            .is_none());
    }

    #[test]
    fn legacy_prefill_drops_only_the_tile_routes_and_the_k_quant_packing() -> Result<()> {
        let profile = IqProfile::TensorCoreGemvAll;
        let legacy = IqPolicy::new(profile).with_prefill(PrefillGemm::Legacy);
        assert!(!legacy.packs_k_quants());
        assert!(IqPolicy::new(profile).packs_k_quants());
        for role in [
            IqRole::Dense,
            IqRole::OutputHead,
            IqRole::Embedding,
            IqRole::Experts,
            IqRole::ExpertDown,
        ] {
            for dtype in DENSE_GEMV_TYPES {
                let route = legacy.route(dtype, role);
                assert!(route.tile_gemm.is_none() && route.dense_prefill.is_none());
                let tile = IqPolicy::new(profile).route(dtype, role);
                assert_eq!(route.dense_gemv, tile.dense_gemv);
                assert_eq!(route.expert_gemv, tile.expert_gemv);
                assert_eq!(route.tensor_core, tile.tensor_core);
            }
        }
        assert_eq!("tile".parse::<PrefillGemm>()?, PrefillGemm::Tile);
        assert_eq!("legacy".parse::<PrefillGemm>()?, PrefillGemm::Legacy);
        assert!("Tile".parse::<PrefillGemm>().is_err());
        Ok(())
    }

    #[test]
    fn dense_gemv_coverage_depends_on_tokens_and_partial_outputs() {
        assert!(DenseGemv::SingleToken.covers(1, false));
        for (tokens, partial) in [(1, true), (2, false), (8, false)] {
            assert!(!DenseGemv::SingleToken.covers(tokens, partial));
        }
        for tokens in 1..=DENSE_GEMV_MAX_TOKENS {
            assert!(DenseGemv::Batched.covers(tokens, false));
            assert!(DenseGemv::Batched.covers(tokens, true));
        }
        assert!(!DenseGemv::Batched.covers(DENSE_GEMV_MAX_TOKENS + 1, false));
        assert!(!DenseGemv::Batched.covers(0, false));
    }

    #[test]
    fn expert_schedule_groups_large_calls_unless_pinned() {
        assert!(!ExpertSchedule::Auto.grouped(EXPERT_GROUP_MIN_TOKENS - 1));
        assert!(ExpertSchedule::Auto.grouped(EXPERT_GROUP_MIN_TOKENS));
        for tokens in [1, EXPERT_GROUP_MIN_TOKENS, 4096] {
            assert!(!ExpertSchedule::PerRoute.grouped(tokens));
            assert!(ExpertSchedule::Grouped.grouped(tokens));
        }
    }

    #[test]
    fn iq_types_accept_only_packed_format_names() -> Result<()> {
        assert_eq!(
            parse_iq_types("IQ4_NL, Q2_0,Q6_K")?,
            [GgufDType::IQ4_NL, GgufDType::Q2_0, GgufDType::Q6_K]
        );
        for list in ["", "Q8_0", "IQ4_NL,", "iq4_nl", "UNKNOWN"] {
            assert!(parse_iq_types(list).is_err(), "{list:?}");
        }
        Ok(())
    }

    #[test]
    fn q8_wide_shapes_take_the_warp_split_kernel_at_every_decode_row_count() -> Result<()> {
        for (n, k) in Q8_WIDE_SHAPES {
            for m in 1..=Q8_SMALL_MAX_ROWS {
                assert_eq!(q8_route(m, n, k, Q8Backend::Auto)?, Q8Route::Wide);
            }
            assert_eq!(
                q8_route(Q8_SMALL_MAX_ROWS + 1, n, k, Q8Backend::Auto)?,
                Q8Route::Reference
            );
            assert_eq!(q8_route(1, n, k, Q8Backend::Reference)?, Q8Route::Reference);
            assert_eq!(
                q8_route(1, n, k, Q8Backend::TensorCore)?,
                Q8Route::TensorCore
            );
        }
        assert_eq!(
            q8_route(1, 1281, 5120, Q8Backend::Auto)?,
            Q8Route::Reference
        );
        assert_eq!(
            q8_route(1, 1280, 5088, Q8Backend::Auto)?,
            Q8Route::Reference
        );
        Ok(())
    }

    #[test]
    fn compact_memory_keeps_the_same_arithmetic_routes() {
        let resident =
            IqPolicy::new(IqProfile::TensorCoreGemvAll).with_dense_kernel(DenseKernel::Dsv41);
        let compact = resident.clone().with_compact_memory(true);
        assert!(!resident.compact_memory());
        assert!(compact.compact_memory());
        for dtype in [
            GgufDType::Q5_K,
            GgufDType::IQ2_XXS,
            GgufDType::IQ2_XS,
            GgufDType::IQ1_M,
        ] {
            for role in [IqRole::Dense, IqRole::Experts, IqRole::ExpertDown] {
                assert_eq!(resident.route(dtype, role), compact.route(dtype, role));
            }
        }
    }

    #[test]
    fn the_dsv41_dense_kernel_is_opt_in_and_covers_only_its_formats() -> Result<()> {
        let profile = IqProfile::TensorCoreGemvAll;
        let dsv41 = IqPolicy::new(profile).with_dense_kernel(DenseKernel::Dsv41);
        for dtype in DENSE_GEMV_TYPES {
            assert_eq!(
                route(profile, dtype, IqRole::Dense).dense_kernel,
                DenseKernel::Generic
            );
            assert_eq!(
                dsv41.route(dtype, IqRole::Dense).dense_kernel == DenseKernel::Dsv41,
                DSV41_DENSE_TYPES.contains(&dtype),
                "{}",
                dtype.name()
            );
        }
        let q5k = |role| dsv41.route(GgufDType::Q5_K, role).dense_kernel;
        assert_eq!(q5k(IqRole::Dense), DenseKernel::Dsv41);
        assert_eq!(q5k(IqRole::OutputHead), DenseKernel::Dsv41);
        assert_eq!(q5k(IqRole::Embedding), DenseKernel::Generic);
        assert_eq!(q5k(IqRole::Experts), DenseKernel::Dsv41);
        assert_eq!(q5k(IqRole::ExpertDown), DenseKernel::Generic);
        assert_eq!(
            dsv41.route(GgufDType::IQ3_S, IqRole::Experts).dense_kernel,
            DenseKernel::Generic
        );
        // Profiles without a dense GEMV route keep the strict path whatever the kernel setting.
        let decode =
            IqPolicy::new(IqProfile::TensorCoreDecode).with_dense_kernel(DenseKernel::Dsv41);
        assert_eq!(
            decode.route(GgufDType::Q5_K, IqRole::Dense).dense_kernel,
            DenseKernel::Generic
        );
        let narrowed = dsv41.clone().with_types(vec![GgufDType::Q4_K]);
        assert_eq!(
            narrowed.route(GgufDType::Q5_K, IqRole::Dense).dense_kernel,
            DenseKernel::Generic
        );
        assert_eq!("generic".parse::<DenseKernel>()?, DenseKernel::Generic);
        assert_eq!("dsv41".parse::<DenseKernel>()?, DenseKernel::Dsv41);
        assert!("Dsv41".parse::<DenseKernel>().is_err());
        Ok(())
    }
}
