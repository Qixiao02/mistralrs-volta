//! Loader options of the DeepSeek-V4.1 pipeline, parsed once from a `key=value,...` spec.

use std::{fmt, num::NonZeroUsize, path::PathBuf, str::FromStr, sync::OnceLock};

use thiserror::Error;

pub use crate::models::deepseek41::fast::{
    DecodeMode as Deepseek41Decode, HostCacheBackend as Deepseek41HostCache,
    MemoryMode as Deepseek41Memory,
};
use crate::vision_models::deepseek41_vit::VitPrecision;
pub use mistralrs_quant::GgufHostPages as Deepseek41HostPages;

pub const DEFAULT_PREFILL_CHUNK: usize = 512;
pub const MAX_PREFILL_CHUNK: usize = 10240;

const LAYERS_KEY: &str = "layers";
const CHUNK_KEY: &str = "chunk";
const VISION_KEY: &str = "vision";
const VISION_DISABLED: &str = "none";
const ATTENTION_KEY: &str = "attention";
const FFN_KEY: &str = "ffn";
const MEMORY_KEY: &str = "memory";
const DECODE_KEY: &str = "decode";
const DEVICE_CACHE_MIN_SLOTS: usize = 48;
const HOST_CACHE_BACKEND_KEY: &str = "host-cache";
const HOST_CACHE_KEY: &str = "host-cache-slots";
const HOST_EXPERTS_KEY: &str = "host-experts-from";
const HOST_PAGES_KEY: &str = "host-pages";
const DSPARK_KEY: &str = "dspark";
const DSPARK_TOKENS_KEY: &str = "dspark-tokens";
pub const DEFAULT_DSPARK_TOKENS: usize = 5;
const PAIR_SEPARATOR: char = ',';
const VALUE_SEPARATOR: char = '=';

#[derive(Debug, Error, PartialEq, Eq)]
pub enum OptionsParseError {
    #[error("`{0}` is not KEY=VALUE")]
    Shape(String),
    #[error(
        "unknown DeepSeek-V4.1 option `{0}`, expected layers, chunk, vision, attention, ffn, decode, memory, host-experts-from, host-cache, host-cache-slots, host-pages, dspark or dspark-tokens"
    )]
    Key(String),
    #[error("DeepSeek-V4.1 option `{0}` is given twice")]
    Duplicate(&'static str),
    #[error("DeepSeek-V4.1 option `{key}` takes a positive integer, got `{value}`")]
    Number { key: &'static str, value: String },
    #[error("a prefill chunk of {0} tokens is outside 1..={MAX_PREFILL_CHUNK}")]
    Chunk(usize),
    #[error("{0}")]
    Vision(String),
    #[error("DeepSeek-V4.1 option `{key}` takes reference or fast, got `{value}`")]
    Backend { key: &'static str, value: String },
    #[error(
        "DeepSeek-V4.1 option `host-experts-from` takes a non-negative layer index, got `{0}`"
    )]
    HostLayer(String),
    #[error("DeepSeek-V4.1 option `host-pages` takes base or huge, got `{0}`")]
    HostPages(String),
    #[error("{0}")]
    Decode(String),
    #[error("{0}")]
    Memory(String),
    #[error("graph decode needs attention=fast and ffn=fast")]
    GraphBackends,
    #[error("staged host experts need host-experts-from and ffn=fast; CPU-managed caches need decode=eager")]
    StagedBackends,
    #[error("device-managed host experts need host-cache-slots >= {DEVICE_CACHE_MIN_SLOTS}")]
    DeviceCacheSlots,
    #[error("compact memory needs attention=fast and ffn=fast")]
    CompactBackends,
    #[error("host-pages=huge needs host-experts-from and attention=fast or ffn=fast")]
    HugePagesBackends,
    #[error("dspark-tokens must be 1, 3 or 5")]
    DsparkTokens,
    #[error("dspark needs a checkpoint path, attention=fast, ffn=fast and decode=eager")]
    DsparkBackends,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Deepseek41Backend {
    #[default]
    Reference,
    Fast,
}

impl fmt::Display for Deepseek41Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reference => "reference",
            Self::Fast => "fast",
        })
    }
}

fn backend(key: &'static str, value: &str) -> Result<Deepseek41Backend, OptionsParseError> {
    match value {
        "reference" => Ok(Deepseek41Backend::Reference),
        "fast" => Ok(Deepseek41Backend::Fast),
        _ => Err(OptionsParseError::Backend {
            key,
            value: value.to_string(),
        }),
    }
}

/// What the loader may be told about a DeepSeek-V4.1 model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deepseek41Options {
    /// Load only the first `layers` layers; the model then has the shape of the full one but gives noise.
    pub layers: Option<NonZeroUsize>,
    /// Tokens per prefill forward; the state is carried from chunk to chunk.
    pub prefill_chunk: NonZeroUsize,
    pub vision: Option<VitPrecision>,
    pub attention: Deepseek41Backend,
    pub ffn: Deepseek41Backend,
    pub decode: Deepseek41Decode,
    pub memory: Deepseek41Memory,
    pub host_experts_from: Option<usize>,
    pub host_cache_slots: Option<NonZeroUsize>,
    pub host_cache_backend: Deepseek41HostCache,
    pub host_pages: Deepseek41HostPages,
    pub dspark: Option<PathBuf>,
    pub dspark_tokens: usize,
}

impl Default for Deepseek41Options {
    fn default() -> Self {
        Self {
            layers: None,
            prefill_chunk: NonZeroUsize::new(DEFAULT_PREFILL_CHUNK)
                .expect("the default chunk is positive"),
            vision: Some(VitPrecision::F16),
            attention: Deepseek41Backend::Reference,
            ffn: Deepseek41Backend::Reference,
            decode: Deepseek41Decode::Eager,
            memory: Deepseek41Memory::Standard,
            host_experts_from: None,
            host_cache_slots: None,
            host_cache_backend: Deepseek41HostCache::Cpu,
            host_pages: Deepseek41HostPages::Base,
            dspark: None,
            dspark_tokens: DEFAULT_DSPARK_TOKENS,
        }
    }
}

fn number(key: &'static str, value: &str) -> Result<usize, OptionsParseError> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&number| number > 0)
        .ok_or_else(|| OptionsParseError::Number {
            key,
            value: value.to_string(),
        })
}

impl FromStr for Deepseek41Options {
    type Err = OptionsParseError;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let mut options = Self::default();
        let (mut layers, mut chunk, mut vision) = (false, false, false);
        let (mut attention, mut ffn) = (false, false);
        let mut host_experts = false;
        let mut decode = false;
        let mut memory = false;
        let mut host_cache = false;
        let mut host_cache_backend = false;
        let mut host_pages = false;
        let mut dspark = false;
        let mut dspark_tokens = false;
        for pair in spec.split(PAIR_SEPARATOR).filter(|pair| !pair.is_empty()) {
            let (key, value) = pair
                .split_once(VALUE_SEPARATOR)
                .ok_or_else(|| OptionsParseError::Shape(pair.to_string()))?;
            match key {
                LAYERS_KEY => {
                    if std::mem::replace(&mut layers, true) {
                        return Err(OptionsParseError::Duplicate(LAYERS_KEY));
                    }
                    options.layers = NonZeroUsize::new(number(LAYERS_KEY, value)?);
                }
                CHUNK_KEY => {
                    if std::mem::replace(&mut chunk, true) {
                        return Err(OptionsParseError::Duplicate(CHUNK_KEY));
                    }
                    let tokens = number(CHUNK_KEY, value)?;
                    if tokens > MAX_PREFILL_CHUNK {
                        return Err(OptionsParseError::Chunk(tokens));
                    }
                    options.prefill_chunk = NonZeroUsize::new(tokens).expect("checked positive");
                }
                VISION_KEY => {
                    if std::mem::replace(&mut vision, true) {
                        return Err(OptionsParseError::Duplicate(VISION_KEY));
                    }
                    options.vision = if value == VISION_DISABLED {
                        None
                    } else {
                        Some(value.parse().map_err(|_: candle_core::Error| {
                            OptionsParseError::Vision(format!(
                                "unknown vision mode `{value}`, expected none, f16 or f32"
                            ))
                        })?)
                    };
                }
                ATTENTION_KEY => {
                    if std::mem::replace(&mut attention, true) {
                        return Err(OptionsParseError::Duplicate(ATTENTION_KEY));
                    }
                    options.attention = backend(ATTENTION_KEY, value)?;
                }
                FFN_KEY => {
                    if std::mem::replace(&mut ffn, true) {
                        return Err(OptionsParseError::Duplicate(FFN_KEY));
                    }
                    options.ffn = backend(FFN_KEY, value)?;
                }
                MEMORY_KEY => {
                    if std::mem::replace(&mut memory, true) {
                        return Err(OptionsParseError::Duplicate(MEMORY_KEY));
                    }
                    options.memory = value
                        .parse()
                        .map_err(|e: anyhow::Error| OptionsParseError::Memory(e.to_string()))?;
                }
                DECODE_KEY => {
                    if std::mem::replace(&mut decode, true) {
                        return Err(OptionsParseError::Duplicate(DECODE_KEY));
                    }
                    options.decode = value
                        .parse()
                        .map_err(|e: anyhow::Error| OptionsParseError::Decode(e.to_string()))?;
                }
                HOST_CACHE_BACKEND_KEY => {
                    if std::mem::replace(&mut host_cache_backend, true) {
                        return Err(OptionsParseError::Duplicate(HOST_CACHE_BACKEND_KEY));
                    }
                    options.host_cache_backend = value
                        .parse()
                        .map_err(|e: anyhow::Error| OptionsParseError::Memory(e.to_string()))?;
                }
                HOST_CACHE_KEY => {
                    if std::mem::replace(&mut host_cache, true) {
                        return Err(OptionsParseError::Duplicate(HOST_CACHE_KEY));
                    }
                    options.host_cache_slots = NonZeroUsize::new(number(HOST_CACHE_KEY, value)?);
                }
                HOST_EXPERTS_KEY => {
                    if std::mem::replace(&mut host_experts, true) {
                        return Err(OptionsParseError::Duplicate(HOST_EXPERTS_KEY));
                    }
                    options.host_experts_from = Some(
                        value
                            .parse()
                            .map_err(|_| OptionsParseError::HostLayer(value.to_string()))?,
                    );
                }
                HOST_PAGES_KEY => {
                    if std::mem::replace(&mut host_pages, true) {
                        return Err(OptionsParseError::Duplicate(HOST_PAGES_KEY));
                    }
                    options.host_pages = value
                        .parse()
                        .map_err(|_| OptionsParseError::HostPages(value.to_string()))?;
                }
                DSPARK_KEY => {
                    if std::mem::replace(&mut dspark, true) {
                        return Err(OptionsParseError::Duplicate(DSPARK_KEY));
                    }
                    if value.is_empty() {
                        return Err(OptionsParseError::DsparkBackends);
                    }
                    options.dspark = (value != "off").then(|| PathBuf::from(value));
                }
                DSPARK_TOKENS_KEY => {
                    if std::mem::replace(&mut dspark_tokens, true) {
                        return Err(OptionsParseError::Duplicate(DSPARK_TOKENS_KEY));
                    }
                    options.dspark_tokens =
                        value.parse().map_err(|_| OptionsParseError::DsparkTokens)?;
                    if ![1, 3, 5].contains(&options.dspark_tokens) {
                        return Err(OptionsParseError::DsparkTokens);
                    }
                }
                other => return Err(OptionsParseError::Key(other.to_string())),
            }
        }
        if options.decode == Deepseek41Decode::Graph
            && (options.attention != Deepseek41Backend::Fast
                || options.ffn != Deepseek41Backend::Fast)
        {
            return Err(OptionsParseError::GraphBackends);
        }
        if options.host_cache_slots.is_some()
            && (options.host_experts_from.is_none()
                || options.ffn != Deepseek41Backend::Fast
                || (options.host_cache_backend == Deepseek41HostCache::Cpu
                    && options.decode != Deepseek41Decode::Eager))
        {
            return Err(OptionsParseError::StagedBackends);
        }
        if options.host_cache_backend == Deepseek41HostCache::Device
            && options
                .host_cache_slots
                .is_none_or(|slots| slots.get() < DEVICE_CACHE_MIN_SLOTS)
        {
            return Err(OptionsParseError::DeviceCacheSlots);
        }
        if options.memory == Deepseek41Memory::Compact
            && (options.attention != Deepseek41Backend::Fast
                || options.ffn != Deepseek41Backend::Fast)
        {
            return Err(OptionsParseError::CompactBackends);
        }
        if options.host_pages == Deepseek41HostPages::Huge
            && (options.host_experts_from.is_none()
                || (options.attention != Deepseek41Backend::Fast
                    && options.ffn != Deepseek41Backend::Fast))
        {
            return Err(OptionsParseError::HugePagesBackends);
        }
        if options.dspark.is_some()
            && (options.attention != Deepseek41Backend::Fast
                || options.ffn != Deepseek41Backend::Fast
                || options.decode != Deepseek41Decode::Eager)
        {
            return Err(OptionsParseError::DsparkBackends);
        }
        Ok(options)
    }
}

impl fmt::Display for Deepseek41Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(path) = &self.dspark {
            write!(f, "{DSPARK_KEY}={},", path.display())?;
        }
        if self.dspark_tokens != DEFAULT_DSPARK_TOKENS {
            write!(f, "{DSPARK_TOKENS_KEY}={},", self.dspark_tokens)?;
        }
        if let Some(layers) = self.layers {
            write!(f, "{LAYERS_KEY}={layers},")?;
        }
        if let Some(slots) = self.host_cache_slots {
            write!(
                f,
                "{HOST_CACHE_KEY}={slots},{HOST_CACHE_BACKEND_KEY}={},",
                self.host_cache_backend
            )?;
        }
        if let Some(first) = self.host_experts_from {
            write!(f, "{HOST_EXPERTS_KEY}={first},")?;
        }
        if self.host_pages != Deepseek41HostPages::default() {
            write!(f, "{HOST_PAGES_KEY}={},", self.host_pages)?;
        }
        write!(f, "{CHUNK_KEY}={},{VISION_KEY}=", self.prefill_chunk)?;
        match self.vision {
            Some(precision) => precision.fmt(f),
            None => f.write_str(VISION_DISABLED),
        }?;
        write!(
            f,
            ",{ATTENTION_KEY}={},{FFN_KEY}={},{DECODE_KEY}={},{MEMORY_KEY}={}",
            self.attention, self.ffn, self.decode, self.memory
        )
    }
}

static OPTIONS: OnceLock<Deepseek41Options> = OnceLock::new();

/// Declares the options once at startup, before any model loads; workers re-run the same arguments.
pub fn set_deepseek41_options(options: Deepseek41Options) -> Result<(), Deepseek41Options> {
    match OPTIONS.set(options) {
        Ok(()) => Ok(()),
        Err(rejected) if OPTIONS.get() == Some(&rejected) => Ok(()),
        Err(rejected) => Err(rejected),
    }
}

pub fn deepseek41_options() -> Deepseek41Options {
    OPTIONS.get().cloned().unwrap_or_default()
}

pub(crate) fn deepseek41_options_configured() -> bool {
    OPTIONS.get().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_dspark_is_explicit_and_round_trips_its_verification_budget() {
        assert_eq!(
            "dspark=off".parse::<Deepseek41Options>().unwrap(),
            Deepseek41Options::default()
        );
        for tokens in [1, 3, 5] {
            let options: Deepseek41Options =
                format!("attention=fast,ffn=fast,dspark=/models/1017,dspark-tokens={tokens}")
                    .parse()
                    .unwrap();
            assert_eq!(options.dspark, Some(PathBuf::from("/models/1017")));
            assert_eq!(options.dspark_tokens, tokens);
            assert_eq!(
                options.to_string().parse::<Deepseek41Options>().unwrap(),
                options
            );
        }
        for spec in [
            "dspark=/models/1017",
            "attention=fast,dspark=/models/1017",
            "attention=fast,ffn=fast,dspark=",
            "attention=fast,ffn=fast,decode=graph,dspark=/models/1017",
            "dspark-tokens=0",
            "dspark-tokens=2",
            "dspark-tokens=6",
            "dspark-tokens=3,dspark-tokens=3",
            "dspark=off,dspark=off",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn an_empty_spec_is_the_default() {
        assert_eq!(
            "".parse::<Deepseek41Options>().unwrap(),
            Deepseek41Options::default()
        );
        assert_eq!(Deepseek41Options::default().layers, None);
        assert_eq!(Deepseek41Options::default().vision, Some(VitPrecision::F16));
        assert_eq!(
            Deepseek41Options::default().prefill_chunk.get(),
            DEFAULT_PREFILL_CHUNK
        );
    }

    #[test]
    fn every_key_parses_and_the_display_round_trips() {
        let options: Deepseek41Options = "layers=4,chunk=256,vision=f32".parse().unwrap();
        assert_eq!(options.layers.map(NonZeroUsize::get), Some(4));
        assert_eq!(options.prefill_chunk.get(), 256);
        assert_eq!(options.vision, Some(VitPrecision::F32));
        assert_eq!(
            options.to_string().parse::<Deepseek41Options>().unwrap(),
            options
        );
        let defaults = Deepseek41Options::default();
        assert_eq!(
            defaults.to_string().parse::<Deepseek41Options>().unwrap(),
            defaults
        );
    }

    #[test]
    fn vision_can_be_explicitly_disabled_without_changing_compute_defaults() {
        for (value, expected) in [
            ("none", None),
            ("f16", Some(VitPrecision::F16)),
            ("f32", Some(VitPrecision::F32)),
        ] {
            let options: Deepseek41Options = format!("vision={value}").parse().unwrap();
            assert_eq!(options.vision, expected);
            let mut defaults = Deepseek41Options::default();
            defaults.vision = expected;
            assert_eq!(options, defaults);
            assert_eq!(
                options.to_string().parse::<Deepseek41Options>().unwrap(),
                options
            );
        }
        for spec in ["vision=none,vision=f16", "vision=f32,vision=none"] {
            assert_eq!(
                spec.parse::<Deepseek41Options>().unwrap_err(),
                OptionsParseError::Duplicate(VISION_KEY)
            );
        }
        for spec in [
            "vision=cpu",
            "vision=lazy",
            "vision=off",
            "vision=None",
            "vision=",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn bad_specs_are_rejected_with_the_offending_part() {
        let err = |spec: &str| spec.parse::<Deepseek41Options>().unwrap_err();
        assert_eq!(err("layers"), OptionsParseError::Shape("layers".into()));
        assert_eq!(err("depth=4"), OptionsParseError::Key("depth".into()));
        assert_eq!(
            err("layers=4,layers=5"),
            OptionsParseError::Duplicate(LAYERS_KEY)
        );
        assert_eq!(
            err("layers=0"),
            OptionsParseError::Number {
                key: LAYERS_KEY,
                value: "0".into()
            }
        );
        assert_eq!(
            err("chunk=-1"),
            OptionsParseError::Number {
                key: CHUNK_KEY,
                value: "-1".into()
            }
        );
        assert_eq!(err("chunk=10241"), OptionsParseError::Chunk(10241));
        assert!(matches!(err("vision=bf16"), OptionsParseError::Vision(_)));
    }

    #[test]
    fn large_prefill_chunks_round_trip_up_to_the_capacity() {
        for tokens in [8192, 8193, 8570, 8576, 10240] {
            let options: Deepseek41Options = format!("chunk={tokens}").parse().unwrap();
            assert_eq!(options.prefill_chunk.get(), tokens);
            assert_eq!(
                options.to_string().parse::<Deepseek41Options>().unwrap(),
                options
            );
        }
    }

    #[test]
    fn attention_and_ffn_backends_are_independent_and_round_trip() {
        for attention in ["reference", "fast"] {
            for ffn in ["reference", "fast"] {
                let spec = format!("attention={attention},ffn={ffn}");
                let options: Deepseek41Options = spec.parse().unwrap();
                assert_eq!(options.attention.to_string(), attention);
                assert_eq!(options.ffn.to_string(), ffn);
                assert_eq!(
                    options.to_string().parse::<Deepseek41Options>().unwrap(),
                    options
                );
            }
        }
        for spec in [
            "attention=Fast",
            "ffn=auto",
            "ffn=fast,ffn=reference",
            "attention=fast,attention=fast",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn graph_decode_requires_both_fast_backends_and_round_trips() {
        let options: Deepseek41Options = "attention=fast,ffn=fast,decode=graph".parse().unwrap();
        assert_eq!(options.decode, Deepseek41Decode::Graph);
        assert_eq!(
            options.to_string().parse::<Deepseek41Options>().unwrap(),
            options
        );
        for spec in [
            "decode=graph",
            "ffn=fast,decode=graph",
            "attention=fast,decode=graph",
            "decode=other",
            "decode=eager,decode=eager",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn the_declared_options_can_be_repeated_but_not_changed() {
        let declared: Deepseek41Options = "chunk=128".parse().unwrap();
        let other: Deepseek41Options = "chunk=64".parse().unwrap();
        assert!(set_deepseek41_options(declared.clone()).is_ok());
        assert!(set_deepseek41_options(declared.clone()).is_ok());
        assert_eq!(set_deepseek41_options(other.clone()), Err(other));
        assert_eq!(deepseek41_options(), declared);
    }

    #[test]
    fn compact_memory_requires_the_fast_backends_and_round_trips() {
        let options: Deepseek41Options = "attention=fast,ffn=fast,memory=compact".parse().unwrap();
        assert_eq!(options.memory, Deepseek41Memory::Compact);
        assert_eq!(
            options.to_string().parse::<Deepseek41Options>().unwrap(),
            options
        );
        for spec in [
            "memory=compact",
            "ffn=fast,memory=compact",
            "memory=other",
            "memory=standard,memory=standard",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn device_cache_requires_capacity_and_roundtrips_with_graph() {
        let spec = "host-experts-from=0,host-cache-slots=320,host-cache=device,attention=fast,ffn=fast,decode=graph";
        let options: Deepseek41Options = spec.parse().unwrap();
        assert_eq!(options.host_cache_backend, Deepseek41HostCache::Device);
        assert_eq!(
            options.to_string().parse::<Deepseek41Options>().unwrap(),
            options
        );
        for invalid in [
            "host-cache=device",
            "host-experts-from=0,ffn=fast,host-cache=device,host-cache-slots=47",
            "host-experts-from=0,ffn=fast,host-cache=device,host-cache-slots=64,host-cache=device",
            "host-experts-from=0,ffn=fast,host-cache=other,host-cache-slots=64",
        ] {
            assert!(invalid.parse::<Deepseek41Options>().is_err(), "{invalid}");
        }
    }

    #[test]
    fn staged_experts_are_explicit_and_exclude_graph_decode() {
        let options: Deepseek41Options = "host-experts-from=28,ffn=fast,host-cache-slots=64"
            .parse()
            .unwrap();
        assert_eq!(options.host_cache_slots.unwrap().get(), 64);
        assert_eq!(
            options.to_string().parse::<Deepseek41Options>().unwrap(),
            options
        );
        for spec in [
            "host-cache-slots=64",
            "host-experts-from=28,host-cache-slots=64",
            "host-experts-from=28,ffn=fast,host-cache-slots=0",
            "host-experts-from=28,ffn=fast,host-cache-slots=64,host-cache-slots=32",
            "host-experts-from=28,ffn=fast,attention=fast,decode=graph,host-cache-slots=64",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }

    #[test]
    fn huge_host_pages_need_host_experts_and_a_fast_backend() {
        assert_eq!(
            Deepseek41Options::default().host_pages,
            Deepseek41HostPages::Base
        );
        assert_eq!(
            "host-pages=base".parse::<Deepseek41Options>().unwrap(),
            Deepseek41Options::default()
        );
        for spec in [
            "layers=40,attention=fast,ffn=fast,decode=graph,memory=compact,host-experts-from=1,host-cache=device,host-cache-slots=304,chunk=64,vision=f16,host-pages=huge",
            "host-experts-from=0,ffn=fast,host-pages=huge",
            "host-experts-from=20,attention=fast,host-pages=huge",
        ] {
            let options: Deepseek41Options = spec.parse().unwrap();
            assert_eq!(options.host_pages, Deepseek41HostPages::Huge, "{spec}");
            assert_eq!(
                options.to_string().parse::<Deepseek41Options>().unwrap(),
                options
            );
        }
        let err = |spec: &str| spec.parse::<Deepseek41Options>().unwrap_err();
        assert_eq!(
            err("host-pages=2m"),
            OptionsParseError::HostPages("2m".into())
        );
        assert_eq!(
            err("host-experts-from=0,ffn=fast,host-pages=huge,host-pages=base"),
            OptionsParseError::Duplicate(HOST_PAGES_KEY)
        );
        for spec in [
            "host-pages=huge",
            "host-experts-from=0,host-pages=huge",
            "attention=fast,ffn=fast,host-pages=huge",
            "attention=fast,ffn=fast,memory=compact,host-pages=huge",
        ] {
            assert_eq!(err(spec), OptionsParseError::HugePagesBackends, "{spec}");
        }
    }

    #[test]
    fn host_residency_accepts_zero_and_rejects_invalid_or_duplicate_layers() {
        for first in [0, 20, 40] {
            let options: Deepseek41Options = format!("host-experts-from={first}").parse().unwrap();
            assert_eq!(options.host_experts_from, Some(first));
            assert_eq!(
                options.to_string().parse::<Deepseek41Options>().unwrap(),
                options
            );
        }
        for spec in [
            "host-experts-from=-1",
            "host-experts-from=x",
            "host-experts-from=0,host-experts-from=20",
        ] {
            assert!(spec.parse::<Deepseek41Options>().is_err(), "{spec}");
        }
    }
}
