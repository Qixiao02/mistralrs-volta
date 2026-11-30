//! Typed switches of the GLM-5.3 model code, declared once per process before a model loads.

use std::{fmt, str::FromStr, sync::OnceLock};

/// Test drivers read the `key=value,...` spec from this variable, once, through [`Glm5NextTuning::from_env`].
pub const TUNING_ENV: &str = "GLM5_TUNING";
pub const CHUNK_POLICY_ENV: &str = "GLM5_CHUNK_POLICY";
pub const HIERARCHICAL_TP8_ENV: &str = "GLM5_HIERARCHICAL_TP8";
pub const TP8_MOE_MODE_ENV: &str = "GLM5_TP8_MOE_MODE";
pub const MLA_DCP2_ENV: &str = "GLM5_MLA_DCP2";
pub const ATTN_ISLAND_TP4_ENV: &str = "GLM5_ATTN_ISLAND_TP4";
pub const DRAFTER_ISLAND_TP4_ENV: &str = "GLM5_DRAFTER_ISLAND_TP4";
pub const DRAFTER_ISLAND_HEAD_ENV: &str = "GLM5_DRAFTER_ISLAND_HEAD";
pub const DENSE_W8_ENV: &str = "GLM5_DENSE_W8";

const PAIR_SEPARATOR: char = ',';
const VALUE_SEPARATOR: char = '=';

pub const PRESET_KEY: &str = "opt";
pub const MOE_PREFILL_KEY: &str = "moe_prefill";
pub const CHUNK_ROWS_KEY: &str = "chunk_rows";
pub const INDEX_SHARD_KEY: &str = "index_shard";
pub const INDEX_DECODE_KEY: &str = "index_decode";
pub const HANDOFF_COPY_KEY: &str = "handoff_copy";
pub const EMBED_KEY: &str = "embed";
pub const DENSE_W8_KEY: &str = "dense_w8";
pub const ROWS_KEY: &str = "rows";
pub const KDA_STEP_KEY: &str = "kda_step";
pub const KDA_STATE_KEY: &str = "kda_state";
pub const KDA_CKPT_KEY: &str = "kda_ckpt";
pub const PROBE_KEY: &str = "probe";

pub const TUNING_KEYS: [&str; 13] = [
    PRESET_KEY,
    MOE_PREFILL_KEY,
    CHUNK_ROWS_KEY,
    INDEX_SHARD_KEY,
    INDEX_DECODE_KEY,
    HANDOFF_COPY_KEY,
    EMBED_KEY,
    DENSE_W8_KEY,
    ROWS_KEY,
    KDA_STEP_KEY,
    KDA_STATE_KEY,
    KDA_CKPT_KEY,
    PROBE_KEY,
];

macro_rules! tuning_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $key:expr, default $default:ident,
        { $( $(#[$vmeta:meta])* $variant:ident => $label:literal ),+ $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
        }

        impl $name {
            pub const fn label(self) -> &'static str {
                match self {
                    $( Self::$variant => $label, )+
                }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::$default
            }
        }

        impl FromStr for $name {
            type Err = String;

            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                match raw.trim() {
                    $( $label => Ok(Self::$variant), )+
                    other => Err(format!(
                        "GLM-5.3 option `{}` takes {}, got `{other}`",
                        $key,
                        [$( $label ),+].join(" or ")
                    )),
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.label())
            }
        }
    };
}

tuning_enum!(
    /// How a prefill pass runs the routed experts.
    MoePrefill, MOE_PREFILL_KEY, default Fused,
    {
        /// One fused gate/up launch with the clamped SwiGLU, then down with the route sum and the shared expert folded in.
        Fused => "fused",
        /// Three grouped gathers, the activation and the route sum as separate launches.
        Grouped => "grouped",
    }
);

tuning_enum!(
    /// What bounds the rows of one prefill pass.
    ChunkRows, CHUNK_ROWS_KEY, default Memory,
    {
        /// The device memory the KV state leaves, agreed over all ranks and stages.
        Memory => "memory",
        /// The cache-token rule tuned for one tensor-parallel group of eight.
        Legacy => "legacy",
    }
);

impl ChunkRows {
    pub fn from_env_value(raw: Option<&str>) -> Result<Self, String> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Memory);
        };
        if trimmed.eq_ignore_ascii_case(Self::Memory.label()) {
            Ok(Self::Memory)
        } else if trimmed.eq_ignore_ascii_case(Self::Legacy.label()) {
            Ok(Self::Legacy)
        } else {
            Err(format!(
                "{CHUNK_POLICY_ENV} takes memory or legacy, got `{trimmed}`"
            ))
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var(CHUNK_POLICY_ENV) {
            Ok(raw) => Self::from_env_value(Some(&raw)),
            Err(std::env::VarError::NotPresent) => Ok(Self::Memory),
            Err(error) => Err(format!("{CHUNK_POLICY_ENV}: {error}")),
        }
    }
}

tuning_enum!(
    /// Who scores the MLA index of a prefill pass.
    IndexShard, INDEX_SHARD_KEY, default Rows,
    {
        /// Each tensor-parallel rank scores its share of the rows and the selections are gathered: the same selection,
        /// in wider steps over a long context.
        Rows => "rows",
        /// Every rank scores every row.
        Off => "off",
    }
);

tuning_enum!(
    /// Who scores the MLA index of a decode step over a long context.
    IndexDecode, INDEX_DECODE_KEY, default Replicated,
    {
        /// Each rank scores its share of the pooled keys and the candidates are merged.
        Sharded => "sharded",
        /// Every rank scores every pooled key.
        Replicated => "replicated",
    }
);

tuning_enum!(
    /// Which stream carries the stage handoff copy.
    HandoffCopy, HANDOFF_COPY_KEY, default Stream,
    {
        /// A copy stream of its own, so the next pass starts behind the layers and not behind the copy.
        Stream => "stream",
        /// The compute stream.
        Inline => "inline",
    }
);

tuning_enum!(
    /// How the first stage reads token embeddings from the host table.
    EmbedGather, EMBED_KEY, default Staged,
    {
        /// The rows are collected on the host into pinned staging and uploaded in one copy.
        Staged => "staged",
        /// A device kernel reads the mapped host table row by row.
        Mapped => "mapped",
    }
);

tuning_enum!(
    /// Which dense weights the decode path reads as 8-bit integers.
    DenseW8, DENSE_W8_KEY, default All,
    {
        Off => "off",
        /// The output head only.
        Head => "head",
        /// Every dense projection of the decode path, except the rows that feed MLA index selection.
        All => "all",
    }
);

impl DenseW8 {
    pub fn from_env_value(raw: Option<&str>) -> Result<Self, String> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::default());
        };
        if trimmed.eq_ignore_ascii_case(Self::Off.label()) || trimmed == "0" {
            Ok(Self::Off)
        } else if trimmed.eq_ignore_ascii_case(Self::Head.label()) {
            Ok(Self::Head)
        } else if trimmed.eq_ignore_ascii_case(Self::All.label()) || trimmed == "1" {
            Ok(Self::All)
        } else {
            Err(format!(
                "{DENSE_W8_ENV} takes off, head or all, got `{trimmed}`"
            ))
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var(DENSE_W8_ENV) {
            Ok(raw) => Self::from_env_value(Some(&raw)),
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(error) => Err(format!("{DENSE_W8_ENV}: {error}")),
        }
    }
}

tuning_enum!(
    /// How passes of two to eight rows (batched decode, speculative verification) compute.
    DecodeRows, ROWS_KEY, default Fast,
    {
        /// Every row with the arithmetic of a single-row step, so its result is bit-identical to that step.
        Exact => "exact",
        /// The tensor-core paths, which round differently from a single-row step.
        Fast => "fast",
    }
);

tuning_enum!(
    /// Which kernels run a KDA layer's token recurrence.
    KdaStep, KDA_STEP_KEY, default Legacy,
    {
        /// The decode kernel written with plain float operators, which nvcc associates per kernel body: a multi-row
        /// kernel matches it only by per-row launches.
        Legacy => "legacy",
        /// The round-to-nearest kernels: a single-token step and a row of a verify pass compute the same bits, which
        /// differ from the legacy kernel's by float ulps.
        Pinned => "pinned",
    }
);

tuning_enum!(
    /// Representation of live KDA recurrent states during decode and speculative verification.
    KdaStateCodec, KDA_STATE_KEY, default Leapquant,
    {
        /// In-place Rank-4 + smoothed INT8 checkpoint with speculative-safe 32-slot ring window.
        Leapquant => "leapquant",
        /// Uncompressed FP32 recurrent state.
        F32 => "f32",
    }
);

tuning_enum!(
    /// Representation of KDA recurrent state checkpoints in prefix cache and host-RAM swap.
    KdaCkptCodec, KDA_CKPT_KEY, default R4i8,
    {
        /// Rank-4 FP16 Compensator Tokens + smoothed INT8 residual (19,456 bytes/head, 3.37x compression).
        R4i8 => "r4i8",
        /// Uncompressed FP32 recurrent checkpoint (65,536 bytes/head).
        F32 => "f32",
    }
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tp8MoeMode {
    HybridEp2,
    FlatTp8,
}

pub fn env_opt_in(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("auto")
    )
}

pub fn env_not_disabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no")
    )
}

pub fn hierarchical_tp8_enabled_from(raw: Option<&str>) -> bool {
    env_opt_in(raw)
}

pub fn hierarchical_tp8_enabled() -> bool {
    hierarchical_tp8_enabled_from(std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref())
}

pub fn resolve_tp8_moe_mode(moe_raw: Option<&str>, htp8_raw: Option<&str>) -> Tp8MoeMode {
    match moe_raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v)
            if v.eq_ignore_ascii_case("hybrid_ep2")
                || v.eq_ignore_ascii_case("ep2")
                || v.eq_ignore_ascii_case("island") =>
        {
            Tp8MoeMode::HybridEp2
        }
        Some(v)
            if v.eq_ignore_ascii_case("tp8")
                || v.eq_ignore_ascii_case("flat")
                || v == "0"
                || v.eq_ignore_ascii_case("off") =>
        {
            Tp8MoeMode::FlatTp8
        }
        _ if hierarchical_tp8_enabled_from(htp8_raw) => Tp8MoeMode::HybridEp2,
        _ => Tp8MoeMode::FlatTp8,
    }
}

pub fn tp8_moe_mode() -> Tp8MoeMode {
    resolve_tp8_moe_mode(
        std::env::var(TP8_MOE_MODE_ENV).ok().as_deref(),
        std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref(),
    )
}

pub fn resolve_mla_dcp2_enabled(dcp_raw: Option<&str>, _htp8_raw: Option<&str>) -> bool {
    if !env_not_disabled(dcp_raw) {
        return false;
    }
    // DCP=2 is explicit opt-in; DCP=1 saves prefill sync and VRAM while still fitting >1M I8G64 tokens on HTP8.
    env_opt_in(dcp_raw)
}

pub fn mla_dcp2_enabled() -> bool {
    resolve_mla_dcp2_enabled(
        std::env::var(MLA_DCP2_ENV).ok().as_deref(),
        std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref(),
    )
}

pub fn resolve_attn_island_tp4_enabled(
    attn_raw: Option<&str>,
    dcp_raw: Option<&str>,
    htp8_raw: Option<&str>,
) -> bool {
    if !env_not_disabled(attn_raw) || resolve_mla_dcp2_enabled(dcp_raw, htp8_raw) {
        return false;
    }
    env_opt_in(attn_raw)
}

pub fn attn_island_tp4_enabled() -> bool {
    resolve_attn_island_tp4_enabled(
        std::env::var(ATTN_ISLAND_TP4_ENV).ok().as_deref(),
        std::env::var(MLA_DCP2_ENV).ok().as_deref(),
        std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref(),
    )
}

pub fn resolve_drafter_island_tp4_enabled(draft_raw: Option<&str>, htp8_raw: Option<&str>) -> bool {
    if !env_not_disabled(draft_raw) {
        return false;
    }
    env_opt_in(draft_raw) || hierarchical_tp8_enabled_from(htp8_raw)
}

pub fn drafter_island_tp4_enabled() -> bool {
    resolve_drafter_island_tp4_enabled(
        std::env::var(DRAFTER_ISLAND_TP4_ENV).ok().as_deref(),
        std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref(),
    )
}

pub fn drafter_island_head_enabled() -> bool {
    env_not_disabled(std::env::var(DRAFTER_ISLAND_HEAD_ENV).ok().as_deref())
}

tuning_enum!(
    /// Whether prefill passes record the per-phase timings of the stage-0 investigation.
    PrefillProbe, PROBE_KEY, default Off,
    {
        Off => "off",
        On => "on",
    }
);

tuning_enum!(
    /// A starting point for the other keys of a spec.
    TuningPreset, PRESET_KEY, default Default,
    {
        Default => "default",
        /// The paths the model ran before the switches existed, for same-binary comparisons.
        Baseline => "baseline",
    }
);

/// The switches of one process. Every tensor-parallel rank and both pipeline stages must hold the same value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Glm5NextTuning {
    pub moe_prefill: MoePrefill,
    pub chunk_rows: ChunkRows,
    pub index_shard: IndexShard,
    pub index_decode: IndexDecode,
    pub handoff_copy: HandoffCopy,
    pub embed: EmbedGather,
    pub dense_w8: DenseW8,
    pub rows: DecodeRows,
    pub kda_step: KdaStep,
    pub kda_state: KdaStateCodec,
    pub kda_ckpt: KdaCkptCodec,
    pub probe: PrefillProbe,
}

impl Glm5NextTuning {
    pub const BASELINE: Self = Self {
        moe_prefill: MoePrefill::Grouped,
        chunk_rows: ChunkRows::Legacy,
        index_shard: IndexShard::Off,
        index_decode: IndexDecode::Replicated,
        handoff_copy: HandoffCopy::Inline,
        embed: EmbedGather::Mapped,
        dense_w8: DenseW8::Off,
        rows: DecodeRows::Fast,
        kda_step: KdaStep::Legacy,
        kda_state: KdaStateCodec::F32,
        kda_ckpt: KdaCkptCodec::F32,
        probe: PrefillProbe::Off,
    };

    /// The canonical name of `key` if it is one of the tuning keys.
    pub fn key(key: &str) -> Option<&'static str> {
        TUNING_KEYS.into_iter().find(|known| *known == key)
    }

    /// Sets the switch `key`; `opt` replaces every switch, so it belongs before the keys it should not override.
    pub fn apply(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            PRESET_KEY => {
                *self = match value.parse()? {
                    TuningPreset::Default => Self::default(),
                    TuningPreset::Baseline => Self::BASELINE,
                }
            }
            MOE_PREFILL_KEY => self.moe_prefill = value.parse()?,
            CHUNK_ROWS_KEY => self.chunk_rows = value.parse()?,
            INDEX_SHARD_KEY => self.index_shard = value.parse()?,
            INDEX_DECODE_KEY => self.index_decode = value.parse()?,
            HANDOFF_COPY_KEY => self.handoff_copy = value.parse()?,
            EMBED_KEY => self.embed = value.parse()?,
            DENSE_W8_KEY => self.dense_w8 = value.parse()?,
            ROWS_KEY => self.rows = value.parse()?,
            KDA_STEP_KEY => self.kda_step = value.parse()?,
            KDA_STATE_KEY => self.kda_state = value.parse()?,
            KDA_CKPT_KEY => self.kda_ckpt = value.parse()?,
            PROBE_KEY => self.probe = value.parse()?,
            other => return Err(format!("unknown GLM-5.3 tuning key `{other}`")),
        }
        Ok(())
    }

    fn apply_spec(&mut self, spec: &str) -> Result<(), String> {
        let mut seen: Vec<&'static str> = Vec::new();
        for pair in spec.split(PAIR_SEPARATOR).filter(|pair| !pair.is_empty()) {
            let (key, value) = pair
                .split_once(VALUE_SEPARATOR)
                .ok_or_else(|| format!("`{pair}` is not KEY=VALUE"))?;
            let key =
                Self::key(key).ok_or_else(|| format!("unknown GLM-5.3 tuning key `{key}`"))?;
            if seen.contains(&key) {
                return Err(format!("GLM-5.3 option `{key}` is given twice"));
            }
            seen.push(key);
            self.apply(key, value)?;
        }
        Ok(())
    }

    /// The value [`TUNING_ENV`] names, or the default when it is unset; test drivers call this once.
    pub fn from_env() -> Result<Self, String> {
        let mut tuning = Self::default();
        if let Ok(raw) = std::env::var(DENSE_W8_ENV) {
            if !raw.trim().is_empty() {
                tuning.dense_w8 = DenseW8::from_env_value(Some(&raw))?;
            }
        }
        match std::env::var(TUNING_ENV) {
            Ok(spec) => tuning.apply_spec(&spec)?,
            Err(std::env::VarError::NotPresent) => {}
            Err(error) => return Err(format!("{TUNING_ENV}: {error}")),
        }
        if let Ok(raw) = std::env::var(CHUNK_POLICY_ENV) {
            if !raw.trim().is_empty() {
                tuning.chunk_rows = ChunkRows::from_env_value(Some(&raw))?;
            }
        }
        Ok(tuning)
    }
}

impl FromStr for Glm5NextTuning {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let mut tuning = Self::default();
        tuning.apply_spec(spec)?;
        Ok(tuning)
    }
}

impl fmt::Display for Glm5NextTuning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{MOE_PREFILL_KEY}={},{CHUNK_ROWS_KEY}={},{INDEX_SHARD_KEY}={},{INDEX_DECODE_KEY}={},{HANDOFF_COPY_KEY}={},{EMBED_KEY}={},{DENSE_W8_KEY}={},{ROWS_KEY}={},{KDA_STEP_KEY}={},{KDA_STATE_KEY}={},{KDA_CKPT_KEY}={},{PROBE_KEY}={}",
            self.moe_prefill,
            self.chunk_rows,
            self.index_shard,
            self.index_decode,
            self.handoff_copy,
            self.embed,
            self.dense_w8,
            self.rows,
            self.kda_step,
            self.kda_state,
            self.kda_ckpt,
            self.probe
        )
    }
}

static TUNING: OnceLock<Glm5NextTuning> = OnceLock::new();

fn declare(cell: &OnceLock<Glm5NextTuning>, tuning: Glm5NextTuning) -> Result<(), Glm5NextTuning> {
    match cell.set(tuning) {
        Ok(()) => Ok(()),
        Err(rejected) if cell.get() == Some(&rejected) => Ok(()),
        Err(rejected) => Err(rejected),
    }
}

/// Declares the switches once, before any model loads; a second declaration must repeat the first.
pub fn set_glm5_next_tuning(tuning: Glm5NextTuning) -> Result<(), Glm5NextTuning> {
    declare(&TUNING, tuning)
}

#[cfg(test)]
std::thread_local! {
    static TEST_DECODE_ROWS: std::cell::Cell<Option<DecodeRows>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_decode_rows_override<T>(rows: DecodeRows, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<DecodeRows>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_DECODE_ROWS.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_DECODE_ROWS.with(|c| c.replace(Some(rows)));
    let _reset = Reset(prev);
    f()
}

/// The declared switches, or the defaults when nothing declared them. Read it where a model part is built and keep the
/// value in that part, so the forward paths take no global.
pub fn glm5_next_tuning() -> Glm5NextTuning {
    let declared = TUNING.get().copied();
    let mut t = declared.unwrap_or_else(|| Glm5NextTuning::from_env().unwrap_or_default());
    // Apply GLM5_DENSE_W8 only when the declared tuning left dense_w8 at default, so explicit CLI overrides win.
    if declared.is_some() && t.dense_w8 == DenseW8::default() {
        if let Ok(raw) = std::env::var(DENSE_W8_ENV) {
            if !raw.trim().is_empty() {
                if let Ok(dense_w8) = DenseW8::from_env_value(Some(&raw)) {
                    t.dense_w8 = dense_w8;
                }
            }
        }
    }
    if let Ok(raw) = std::env::var(CHUNK_POLICY_ENV) {
        if !raw.trim().is_empty() {
            if let Ok(chunk_rows) = ChunkRows::from_env_value(Some(&raw)) {
                t.chunk_rows = chunk_rows;
            }
        }
    }
    #[cfg(test)]
    if let Some(rows) = TEST_DECODE_ROWS.with(|c| c.get()) {
        t.rows = rows;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_spec_gives_the_defaults() {
        let tuning: Glm5NextTuning = "".parse().unwrap();
        assert_eq!(tuning, Glm5NextTuning::default());
        assert_eq!(tuning.moe_prefill, MoePrefill::Fused);
        assert_eq!(tuning.chunk_rows, ChunkRows::Memory);
        assert_eq!(tuning.index_shard, IndexShard::Rows);
        assert_eq!(tuning.index_decode, IndexDecode::Replicated);
        assert_eq!(tuning.handoff_copy, HandoffCopy::Stream);
        assert_eq!(tuning.embed, EmbedGather::Staged);
        assert_eq!(tuning.dense_w8, DenseW8::All);
        assert_eq!(tuning.rows, DecodeRows::Fast);
        assert_eq!(tuning.kda_step, KdaStep::Legacy);
        assert_eq!(tuning.kda_state, KdaStateCodec::Leapquant);
        assert_eq!(tuning.kda_ckpt, KdaCkptCodec::R4i8);
        assert_eq!(tuning.probe, PrefillProbe::Off);
    }

    #[test]
    fn default_and_baseline_numeric_switches_match_policy() {
        assert_eq!(Glm5NextTuning::default().dense_w8, DenseW8::All);
        assert_eq!(Glm5NextTuning::BASELINE.dense_w8, DenseW8::Off);
        assert_eq!(Glm5NextTuning::default().kda_step, KdaStep::Legacy);
        assert_eq!(Glm5NextTuning::BASELINE.kda_step, KdaStep::Legacy);
        assert_eq!(Glm5NextTuning::BASELINE.kda_state, KdaStateCodec::F32);
        assert_eq!(Glm5NextTuning::BASELINE.kda_ckpt, KdaCkptCodec::F32);
    }

    #[test]
    fn dense_w8_env_defaults_to_all_and_honors_overrides() {
        assert_eq!(DenseW8::from_env_value(None), Ok(DenseW8::All));
        assert_eq!(DenseW8::from_env_value(Some("")), Ok(DenseW8::All));
        assert_eq!(DenseW8::from_env_value(Some("all")), Ok(DenseW8::All));
        assert_eq!(DenseW8::from_env_value(Some("ALL")), Ok(DenseW8::All));
        assert_eq!(DenseW8::from_env_value(Some("1")), Ok(DenseW8::All));
        assert_eq!(DenseW8::from_env_value(Some("head")), Ok(DenseW8::Head));
        assert_eq!(DenseW8::from_env_value(Some("off")), Ok(DenseW8::Off));
        assert_eq!(DenseW8::from_env_value(Some("0")), Ok(DenseW8::Off));
        assert_eq!(
            DenseW8::from_env_value(Some("int4")),
            Err("GLM5_DENSE_W8 takes off, head or all, got `int4`".to_string())
        );
    }

    #[test]
    fn every_key_parses_and_the_spec_round_trips() {
        let spec = "moe_prefill=grouped,chunk_rows=legacy,index_shard=off,index_decode=replicated,handoff_copy=inline,embed=mapped,dense_w8=all,rows=exact,kda_step=pinned,kda_state=f32,kda_ckpt=f32,probe=on";
        let tuning: Glm5NextTuning = spec.parse().unwrap();
        assert_eq!(
            tuning,
            Glm5NextTuning {
                dense_w8: DenseW8::All,
                rows: DecodeRows::Exact,
                kda_step: KdaStep::Pinned,
                probe: PrefillProbe::On,
                ..Glm5NextTuning::BASELINE
            }
        );
        assert_eq!(tuning.to_string(), spec);
        for value in [Glm5NextTuning::default(), Glm5NextTuning::BASELINE, tuning] {
            assert_eq!(value.to_string().parse::<Glm5NextTuning>(), Ok(value));
        }
        assert_eq!(
            "dense_w8=head".parse::<Glm5NextTuning>().unwrap().dense_w8,
            DenseW8::Head
        );
    }

    #[test]
    fn the_baseline_preset_resets_and_later_keys_override_it() {
        assert_eq!(
            "opt=baseline".parse::<Glm5NextTuning>(),
            Ok(Glm5NextTuning::BASELINE)
        );
        assert_eq!(
            "opt=baseline,rows=exact".parse::<Glm5NextTuning>(),
            Ok(Glm5NextTuning {
                rows: DecodeRows::Exact,
                ..Glm5NextTuning::BASELINE
            })
        );
        assert_eq!(
            "rows=exact,opt=default".parse::<Glm5NextTuning>(),
            Ok(Glm5NextTuning::default())
        );
    }

    #[test]
    fn bad_specs_are_named() {
        assert_eq!(
            "rows".parse::<Glm5NextTuning>(),
            Err("`rows` is not KEY=VALUE".to_string())
        );
        assert_eq!(
            "kv=f16".parse::<Glm5NextTuning>(),
            Err("unknown GLM-5.3 tuning key `kv`".to_string())
        );
        assert_eq!(
            "rows=exact,rows=fast".parse::<Glm5NextTuning>(),
            Err("GLM-5.3 option `rows` is given twice".to_string())
        );
        assert_eq!(
            "dense_w8=int4".parse::<Glm5NextTuning>(),
            Err("GLM-5.3 option `dense_w8` takes off or head or all, got `int4`".to_string())
        );
        assert_eq!(
            "moe_prefill=wide".parse::<Glm5NextTuning>(),
            Err("GLM-5.3 option `moe_prefill` takes fused or grouped, got `wide`".to_string())
        );
    }

    #[test]
    fn keys_are_recognized_by_name() {
        for key in TUNING_KEYS {
            assert_eq!(Glm5NextTuning::key(key), Some(key));
        }
        assert_eq!(Glm5NextTuning::key("depth"), None);
    }

    #[test]
    fn a_declaration_holds_and_only_its_repeat_is_accepted() {
        let cell = OnceLock::new();
        let declared = Glm5NextTuning::BASELINE;
        assert!(declare(&cell, declared).is_ok());
        assert!(declare(&cell, declared).is_ok());
        assert_eq!(
            declare(&cell, Glm5NextTuning::default()),
            Err(Glm5NextTuning::default())
        );
        assert_eq!(cell.get(), Some(&declared));
    }

    #[test]
    fn chunk_policy_env_defaults_to_memory_and_honors_legacy_override() {
        assert_eq!(ChunkRows::from_env_value(None), Ok(ChunkRows::Memory));
        assert_eq!(ChunkRows::from_env_value(Some("")), Ok(ChunkRows::Memory));
        assert_eq!(ChunkRows::from_env_value(Some("  ")), Ok(ChunkRows::Memory));
        assert_eq!(
            ChunkRows::from_env_value(Some("memory")),
            Ok(ChunkRows::Memory)
        );
        assert_eq!(
            ChunkRows::from_env_value(Some("MEMORY")),
            Ok(ChunkRows::Memory)
        );
        assert_eq!(
            ChunkRows::from_env_value(Some("legacy")),
            Ok(ChunkRows::Legacy)
        );
        assert_eq!(
            ChunkRows::from_env_value(Some("Legacy")),
            Ok(ChunkRows::Legacy)
        );
        assert_eq!(
            ChunkRows::from_env_value(Some("auto")),
            Err("GLM5_CHUNK_POLICY takes memory or legacy, got `auto`".to_string())
        );
    }

    #[test]
    fn hierarchical_tp8_switches_resolve_master_and_overrides() {
        assert!(!hierarchical_tp8_enabled_from(None));
        assert!(hierarchical_tp8_enabled_from(Some("1")));
        assert!(hierarchical_tp8_enabled_from(Some("auto")));
        assert!(!hierarchical_tp8_enabled_from(Some("0")));

        assert_eq!(resolve_tp8_moe_mode(None, None), Tp8MoeMode::FlatTp8);
        assert_eq!(resolve_tp8_moe_mode(None, Some("1")), Tp8MoeMode::HybridEp2);
        assert_eq!(
            resolve_tp8_moe_mode(Some("hybrid_ep2"), None),
            Tp8MoeMode::HybridEp2
        );
        assert_eq!(
            resolve_tp8_moe_mode(Some("flat"), Some("1")),
            Tp8MoeMode::FlatTp8
        );

        assert!(!resolve_mla_dcp2_enabled(None, None));
        assert!(!resolve_mla_dcp2_enabled(None, Some("1")));
        assert!(!resolve_mla_dcp2_enabled(Some("0"), Some("1")));
        assert!(resolve_mla_dcp2_enabled(Some("1"), None));
        assert!(resolve_mla_dcp2_enabled(Some("1"), Some("1")));

        assert!(!resolve_drafter_island_tp4_enabled(None, None));
        assert!(resolve_drafter_island_tp4_enabled(None, Some("1")));
        assert!(!resolve_drafter_island_tp4_enabled(Some("off"), Some("1")));
        assert!(resolve_drafter_island_tp4_enabled(Some("on"), None));

        assert!(!resolve_attn_island_tp4_enabled(None, None, None));
        assert!(!resolve_attn_island_tp4_enabled(None, None, Some("1")));
        assert!(!resolve_attn_island_tp4_enabled(Some("0"), None, Some("1")));
        assert!(!resolve_attn_island_tp4_enabled(
            Some("off"),
            None,
            Some("1")
        ));
        assert!(resolve_attn_island_tp4_enabled(Some("1"), None, None));
        assert!(!resolve_attn_island_tp4_enabled(None, Some("1"), Some("1")));
        assert!(!resolve_attn_island_tp4_enabled(
            Some("1"),
            Some("1"),
            Some("1")
        ));
        assert!(resolve_attn_island_tp4_enabled(Some("1"), Some("0"), None));
    }

    #[test]
    fn hierarchical_tp8_full_plan_and_comm_overlap_admission() {
        use crate::models::glm5_next::config::glm53_flash_config;
        use crate::v100::comm_overlap::{
            admits_overlap, resolve_comm_overlap_mode, CommOverlapMode,
        };

        let htp_env = Some("1");
        assert!(hierarchical_tp8_enabled_from(htp_env));
        assert_eq!(resolve_tp8_moe_mode(None, htp_env), Tp8MoeMode::HybridEp2);
        assert!(!resolve_mla_dcp2_enabled(None, htp_env));
        assert!(resolve_mla_dcp2_enabled(Some("1"), htp_env));
        assert!(!resolve_attn_island_tp4_enabled(None, None, htp_env));
        assert!(resolve_attn_island_tp4_enabled(Some("1"), None, htp_env));
        assert!(!resolve_attn_island_tp4_enabled(None, Some("1"), htp_env));
        assert!(resolve_drafter_island_tp4_enabled(None, htp_env));
        assert_eq!(
            resolve_comm_overlap_mode(None, htp_env),
            CommOverlapMode::Auto
        );

        let cfg = glm53_flash_config();
        let default_plan = cfg.hierarchical_tp_plan(8, false, true).unwrap();
        assert_eq!(default_plan.dcp_size, 1);
        assert_eq!(default_plan.mla_tp_world, 8);
        assert_eq!(default_plan.kda_tp_world, 8);
        assert_eq!(default_plan.local_attention_heads, 8);
        assert_eq!(default_plan.local_kda_heads, 8);
        assert_eq!(default_plan.moe_ep_islands, 2);
        assert_eq!(default_plan.moe_tp_world, 4);

        let mirrored_plan = cfg.hierarchical_tp_plan_with(8, false, true, true).unwrap();
        assert_eq!(mirrored_plan.dcp_size, 1);
        assert_eq!(mirrored_plan.mla_tp_world, 4);
        assert_eq!(mirrored_plan.kda_tp_world, 4);
        assert_eq!(mirrored_plan.local_attention_heads, 16);
        assert_eq!(mirrored_plan.local_kda_heads, 16);
        assert_eq!(mirrored_plan.local_kda_conv_dim, 2048);
        assert_eq!(mirrored_plan.moe_ep_islands, 2);
        assert_eq!(mirrored_plan.moe_tp_world, 4);

        let plan = cfg.hierarchical_tp_plan(8, true, true).unwrap();
        assert_eq!(plan.dcp_size, 2);
        assert_eq!(plan.mla_tp_world, 4);
        assert_eq!(plan.local_attention_heads, 16);
        assert_eq!(plan.moe_ep_islands, 2);
        assert_eq!(plan.moe_tp_world, 4);
        assert_eq!(plan.local_routed_experts, 144);
        assert_eq!(plan.local_routed_expert_intermediate_size, 512);
        assert_eq!(plan.local_kda_heads, 8);
        for rank in 0..8usize {
            let island = rank / plan.moe_tp_world;
            let expert_base = island * plan.local_routed_experts;
            assert_eq!(expert_base, if rank < 4 { 0 } else { 144 });
        }

        let mode = resolve_comm_overlap_mode(None, htp_env);
        assert!(!admits_overlap(mode, 8, 1, cfg.hidden_size));
        assert!(!admits_overlap(mode, 8, 256, cfg.hidden_size));
        assert!(admits_overlap(mode, 8, 512, cfg.hidden_size));
        assert!(admits_overlap(mode, 8, 2048, cfg.hidden_size));
        assert!(admits_overlap(mode, 8, 4096, cfg.hidden_size));
    }
}
