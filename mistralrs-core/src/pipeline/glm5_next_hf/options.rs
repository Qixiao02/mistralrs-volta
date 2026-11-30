//! Loader options of the GLM-5.3 NVFP4 pipeline, parsed once from a `key=value,...` spec.

use std::{fmt, num::NonZeroUsize, path::PathBuf, str::FromStr, sync::OnceLock};

use thiserror::Error;

use super::serve_tuning::Glm5NextServeTuning;
pub use crate::models::glm5_next::prefix_cache::RamCacheCap;
use crate::models::glm5_next::{
    drafter::DRAFTS,
    prefix_cache::DEFAULT_HOST_RAM_MIB,
    tuning::{set_glm5_next_tuning, Glm5NextTuning, PRESET_KEY},
    Glm5NextKvFormat,
};

pub const DEFAULT_MAILBOX_DEPTH: usize = 2;
pub const DEFAULT_PASS_ROWS: usize = 8192;
/// Device memory kept free of KV state for activations, graph pools and the copies of one prefill pass.
pub const DEFAULT_HEADROOM_MIB: usize = 2560;
/// Rows of a prefill chunk while other sequences are live: the decoding ones wait for one chunk to cross both stages.
pub const DEFAULT_SHARED_ROWS: usize = 1024;
pub const DEFAULT_RAM_CACHE_MIB: usize = DEFAULT_HOST_RAM_MIB;
pub const DEFAULT_SPEC_K: usize = DRAFTS;
pub const MAX_SPEC_K: usize = DRAFTS;
/// The model never takes more rows than this in one pass.
pub const MAX_PASS_ROWS: usize = 8192;

const KV_KEY: &str = "kv";
const HANDOFF_KEY: &str = "handoff";
const DEPTH_KEY: &str = "depth";
const CHUNK_KEY: &str = "chunk";
const CHUNK_SHARED_KEY: &str = "chunk_shared";
const HEAD_KEY: &str = "head";
const DECODE_KEY: &str = "decode";
const MICROBATCHES_KEY: &str = "microbatches";
const KV_TOKENS_KEY: &str = "kv_tokens";
const HEADROOM_KEY: &str = "headroom";
const GPU_CACHE_KEY: &str = "gpu_cache";
const RAM_CACHE_KEY: &str = "ram_cache";
const LOAD_KEY: &str = "load";
const DIGEST_KEY: &str = "digest";
const DIGEST_OFF: &str = "off";
const DRAFTER_KEY: &str = "drafter";
const SPEC_K_KEY: &str = "spec_k";
const DRAFTER_EXEC_KEY: &str = "drafter_exec";
const PAIR_SEPARATOR: char = ',';
const VALUE_SEPARATOR: char = '=';

#[derive(Debug, Error, PartialEq, Eq)]
pub enum Glm5NextOptionsError {
    #[error("`{0}` is not KEY=VALUE")]
    Shape(String),
    #[error("unknown GLM-5.3 option `{0}`, expected kv, handoff, depth, chunk, chunk_shared, head, decode, microbatches, kv_tokens, headroom, gpu_cache, ram_cache, load, digest, drafter, spec_k, drafter_exec, a tuning key or a serving key")]
    Key(String),
    #[error("{0}")]
    Tuning(String),
    #[error("GLM-5.3 option `{0}` is given twice")]
    Duplicate(&'static str),
    #[error("GLM-5.3 option `{key}` takes a positive integer, got `{value}`")]
    Number { key: &'static str, value: String },
    #[error("a prefill pass of {0} rows is outside 1..={MAX_PASS_ROWS}")]
    PassRows(usize),
    #[error("{0}")]
    Kv(String),
    #[error("GLM-5.3 option `handoff` takes sliced or whole, got `{0}`")]
    Handoff(String),
    #[error("GLM-5.3 option `head` takes auto or logits, got `{0}`")]
    Head(String),
    #[error("GLM-5.3 option `decode` takes graph or eager, got `{0}`")]
    Decode(String),
    #[error("GLM-5.3 option `microbatches` takes auto, 1 or 2, got `{0}`")]
    Microbatches(String),
    #[error("GLM-5.3 option `kv_tokens` takes auto or a positive number of positions, got `{0}`")]
    KvTokens(String),
    #[error("GLM-5.3 option `headroom` takes a non-negative MiB integer, got `{0}`")]
    Headroom(String),
    #[error("GLM-5.3 option `gpu_cache` takes auto or a non-negative MiB integer, got `{0}`")]
    GpuCache(String),
    #[error("GLM-5.3 option `ram_cache` takes auto or a non-negative MiB integer, got `{0}`")]
    RamCache(String),
    #[error("GLM-5.3 option `load` takes direct or reference, got `{0}`")]
    Load(String),
    #[error("GLM-5.3 option `drafter` takes none or a model directory path, got `{0}`")]
    Drafter(String),
    #[error("speculative draft block {0} is outside 1..={MAX_SPEC_K}")]
    SpecK(usize),
    #[error("GLM-5.3 option `drafter_exec` takes eager or graph, got `{0}`")]
    DrafterExec(String),
}

/// How a long pass crosses between stages: every rank sends all rows, or one share of the rows and the receiving group
/// gathers them again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextHandoff {
    #[default]
    Sliced,
    Whole,
}

impl fmt::Display for Glm5NextHandoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sliced => "sliced",
            Self::Whole => "whole",
        })
    }
}

/// What the last stage computes for a decode step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextHead {
    /// Greedy token ids picked on the device when every sequence of the step samples greedily, logits otherwise.
    #[default]
    Auto,
    /// Always the full logits.
    Logits,
}

impl fmt::Display for Glm5NextHead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Logits => "logits",
        })
    }
}

/// How the loader reads the checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextLoadPath {
    /// Positioned reads of this rank's slices into reused staging buffers, copied straight to the device.
    #[default]
    Direct,
    /// Memory-mapped whole tensors converted on the host; the definition of what the loaded tensors are.
    Reference,
}

impl fmt::Display for Glm5NextLoadPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Direct => "direct",
            Self::Reference => "reference",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextDecode {
    #[default]
    Graph,
    Eager,
}

impl fmt::Display for Glm5NextDecode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Graph => "graph",
            Self::Eager => "eager",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextMicrobatches {
    #[default]
    Auto,
    One,
    Two,
}

impl fmt::Display for Glm5NextMicrobatches {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::One => "1",
            Self::Two => "2",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextDrafterExec {
    Eager,
    #[default]
    Graph,
}

impl fmt::Display for Glm5NextDrafterExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Eager => "eager",
            Self::Graph => "graph",
        })
    }
}

/// What the loader may be told about the GLM-5.3 model; the layer split comes from `--pipeline-stage`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm5NextOptions {
    pub kv: Glm5NextKvFormat,
    pub handoff: Glm5NextHandoff,
    /// Mailbox slots between two stages.
    pub depth: NonZeroUsize,
    /// Most rows of one prefill pass; also sizes the mailbox slots.
    pub pass_rows: NonZeroUsize,
    /// Most rows of one prefill pass while other sequences are live.
    pub shared_rows: NonZeroUsize,
    pub head: Glm5NextHead,
    pub decode: Glm5NextDecode,
    pub microbatches: Glm5NextMicrobatches,
    /// Most KV positions all live sequences may reserve together; `None` takes what the devices have left.
    pub kv_tokens: Option<NonZeroUsize>,
    /// MiB of device memory the KV pool leaves free.
    pub headroom_mib: usize,
    /// Tier-1 GPU prefix cache pool in MiB (`None` uses the agreed KV pool budget, `Some(0)` disables Tier-1 GPU caching).
    pub gpu_cache_mib: Option<usize>,
    /// Tier-2 Host RAM offload cache cap (`Auto` sizes from host MemAvailable, `Mib(n)` sets an explicit budget).
    pub ram_cache: RamCacheCap,
    /// Tier-2 Host RAM offload cache budget in MiB per rank (`0` disables Host RAM offload).
    pub ram_cache_mib: usize,
    pub load: Glm5NextLoadPath,
    /// Directory the load writes the hashes of its dense and expert tensors to, one file per rank, for comparing two
    /// loaders; `None` writes nothing.
    pub digest_dir: Option<PathBuf>,
    /// Optional DFlash2 drafter checkpoint directory loaded on the head stage.
    pub drafter: Option<PathBuf>,
    /// Draft tokens verified per speculative step (`1..=7`).
    pub spec_k: usize,
    /// Execution mode of the DFlash2 drafter on the head stage.
    pub drafter_exec: Glm5NextDrafterExec,
    /// Switches of the model code.
    pub tuning: Glm5NextTuning,
    /// Switches of the serving path.
    pub serve: Glm5NextServeTuning,
}

impl Default for Glm5NextOptions {
    fn default() -> Self {
        Self {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::default(),
            depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).expect("the default depth is positive"),
            pass_rows: NonZeroUsize::new(DEFAULT_PASS_ROWS).expect("the default pass is positive"),
            shared_rows: NonZeroUsize::new(DEFAULT_SHARED_ROWS)
                .expect("the default pass is positive"),
            head: Glm5NextHead::default(),
            decode: Glm5NextDecode::default(),
            microbatches: Glm5NextMicrobatches::default(),
            kv_tokens: None,
            headroom_mib: DEFAULT_HEADROOM_MIB,
            gpu_cache_mib: None,
            ram_cache: RamCacheCap::default(),
            ram_cache_mib: DEFAULT_RAM_CACHE_MIB,
            load: Glm5NextLoadPath::default(),
            digest_dir: None,
            drafter: None,
            spec_k: DEFAULT_SPEC_K,
            drafter_exec: Glm5NextDrafterExec::default(),
            tuning: Glm5NextTuning::default(),
            serve: Glm5NextServeTuning::default(),
        }
    }
}

fn extension_key(key: &str) -> Option<&'static str> {
    Glm5NextTuning::key(key).or_else(|| Glm5NextServeTuning::key(key))
}

impl Glm5NextOptions {
    // `opt` resets the model and the serving switches alike.
    fn apply_extension(&mut self, key: &'static str, value: &str) -> Result<(), String> {
        if key == PRESET_KEY {
            self.serve = Glm5NextServeTuning::preset(value.parse()?);
        }
        if Glm5NextServeTuning::key(key).is_some() {
            return self.serve.apply(key, value);
        }
        self.tuning.apply(key, value)
    }
}

fn kv_label(kv: Glm5NextKvFormat) -> &'static str {
    match kv {
        Glm5NextKvFormat::F16 => "f16",
        Glm5NextKvFormat::I8G64 => "i8g64",
    }
}

fn number(key: &'static str, value: &str) -> Result<usize, Glm5NextOptionsError> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&number| number > 0)
        .ok_or_else(|| Glm5NextOptionsError::Number {
            key,
            value: value.to_string(),
        })
}

impl FromStr for Glm5NextOptions {
    type Err = Glm5NextOptionsError;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let mut options = Self::default();
        let mut seen: Vec<&'static str> = Vec::new();
        for pair in spec.split(PAIR_SEPARATOR).filter(|pair| !pair.is_empty()) {
            let (key, value) = pair
                .split_once(VALUE_SEPARATOR)
                .ok_or_else(|| Glm5NextOptionsError::Shape(pair.to_string()))?;
            if let Some(known) = extension_key(key) {
                if seen.contains(&known) {
                    return Err(Glm5NextOptionsError::Duplicate(known));
                }
                seen.push(known);
                options
                    .apply_extension(known, value)
                    .map_err(Glm5NextOptionsError::Tuning)?;
                continue;
            }
            let key: &'static str = match key {
                KV_KEY => KV_KEY,
                HANDOFF_KEY => HANDOFF_KEY,
                DEPTH_KEY => DEPTH_KEY,
                CHUNK_KEY => CHUNK_KEY,
                CHUNK_SHARED_KEY => CHUNK_SHARED_KEY,
                HEAD_KEY => HEAD_KEY,
                DECODE_KEY => DECODE_KEY,
                MICROBATCHES_KEY => MICROBATCHES_KEY,
                KV_TOKENS_KEY => KV_TOKENS_KEY,
                HEADROOM_KEY => HEADROOM_KEY,
                GPU_CACHE_KEY => GPU_CACHE_KEY,
                RAM_CACHE_KEY => RAM_CACHE_KEY,
                LOAD_KEY => LOAD_KEY,
                DIGEST_KEY => DIGEST_KEY,
                DRAFTER_KEY => DRAFTER_KEY,
                SPEC_K_KEY => SPEC_K_KEY,
                DRAFTER_EXEC_KEY => DRAFTER_EXEC_KEY,
                other => return Err(Glm5NextOptionsError::Key(other.to_string())),
            };
            if seen.contains(&key) {
                return Err(Glm5NextOptionsError::Duplicate(key));
            }
            seen.push(key);
            match key {
                KV_KEY => options.kv = value.parse().map_err(Glm5NextOptionsError::Kv)?,
                HANDOFF_KEY => {
                    options.handoff = match value {
                        "sliced" => Glm5NextHandoff::Sliced,
                        "whole" => Glm5NextHandoff::Whole,
                        other => return Err(Glm5NextOptionsError::Handoff(other.to_string())),
                    }
                }
                DEPTH_KEY => {
                    options.depth =
                        NonZeroUsize::new(number(DEPTH_KEY, value)?).expect("checked positive");
                }
                CHUNK_KEY => {
                    let rows = number(CHUNK_KEY, value)?;
                    if rows > MAX_PASS_ROWS {
                        return Err(Glm5NextOptionsError::PassRows(rows));
                    }
                    options.pass_rows = NonZeroUsize::new(rows).expect("checked positive");
                }
                CHUNK_SHARED_KEY => {
                    let rows = number(CHUNK_SHARED_KEY, value)?;
                    if rows > MAX_PASS_ROWS {
                        return Err(Glm5NextOptionsError::PassRows(rows));
                    }
                    options.shared_rows = NonZeroUsize::new(rows).expect("checked positive");
                }
                HEAD_KEY => {
                    options.head = match value {
                        "auto" => Glm5NextHead::Auto,
                        "logits" => Glm5NextHead::Logits,
                        other => return Err(Glm5NextOptionsError::Head(other.to_string())),
                    }
                }
                MICROBATCHES_KEY => {
                    options.microbatches = match value {
                        "auto" => Glm5NextMicrobatches::Auto,
                        "1" => Glm5NextMicrobatches::One,
                        "2" => Glm5NextMicrobatches::Two,
                        other => return Err(Glm5NextOptionsError::Microbatches(other.to_string())),
                    }
                }
                KV_TOKENS_KEY => {
                    options.kv_tokens = match value {
                        "auto" => None,
                        _ => Some(
                            value
                                .parse::<usize>()
                                .ok()
                                .and_then(NonZeroUsize::new)
                                .ok_or_else(|| Glm5NextOptionsError::KvTokens(value.to_string()))?,
                        ),
                    };
                }
                HEADROOM_KEY => {
                    options.headroom_mib = value
                        .parse::<usize>()
                        .map_err(|_| Glm5NextOptionsError::Headroom(value.to_string()))?;
                }
                GPU_CACHE_KEY => {
                    options.gpu_cache_mib = match value {
                        "auto" => None,
                        _ => Some(
                            value
                                .parse::<usize>()
                                .map_err(|_| Glm5NextOptionsError::GpuCache(value.to_string()))?,
                        ),
                    };
                }
                RAM_CACHE_KEY => match value {
                    "auto" => {
                        options.ram_cache = RamCacheCap::Auto;
                        options.ram_cache_mib = DEFAULT_RAM_CACHE_MIB;
                    }
                    _ => {
                        let mib = value
                            .parse::<usize>()
                            .map_err(|_| Glm5NextOptionsError::RamCache(value.to_string()))?;
                        options.ram_cache = RamCacheCap::Mib(mib);
                        options.ram_cache_mib = mib;
                    }
                },
                DIGEST_KEY => {
                    options.digest_dir = (value != DIGEST_OFF).then(|| PathBuf::from(value));
                }
                LOAD_KEY => {
                    options.load = match value {
                        "direct" => Glm5NextLoadPath::Direct,
                        "reference" => Glm5NextLoadPath::Reference,
                        other => return Err(Glm5NextOptionsError::Load(other.to_string())),
                    };
                }
                DRAFTER_KEY => {
                    options.drafter = match value {
                        "none" => None,
                        "" => return Err(Glm5NextOptionsError::Drafter(String::new())),
                        path => Some(PathBuf::from(path)),
                    };
                }
                SPEC_K_KEY => {
                    let k = number(SPEC_K_KEY, value)?;
                    if k > MAX_SPEC_K {
                        return Err(Glm5NextOptionsError::SpecK(k));
                    }
                    options.spec_k = k;
                }
                DRAFTER_EXEC_KEY => {
                    options.drafter_exec = match value {
                        "eager" => Glm5NextDrafterExec::Eager,
                        "graph" => Glm5NextDrafterExec::Graph,
                        other => return Err(Glm5NextOptionsError::DrafterExec(other.to_string())),
                    };
                }
                _ => {
                    options.decode = match value {
                        "graph" => Glm5NextDecode::Graph,
                        "eager" => Glm5NextDecode::Eager,
                        other => return Err(Glm5NextOptionsError::Decode(other.to_string())),
                    }
                }
            }
        }
        Ok(options)
    }
}

impl fmt::Display for Glm5NextOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{KV_KEY}={},{HANDOFF_KEY}={},{DEPTH_KEY}={},{CHUNK_KEY}={},{CHUNK_SHARED_KEY}={},{HEAD_KEY}={},{DECODE_KEY}={},{MICROBATCHES_KEY}={},{KV_TOKENS_KEY}=",
            kv_label(self.kv),
            self.handoff,
            self.depth,
            self.pass_rows,
            self.shared_rows,
            self.head,
            self.decode,
            self.microbatches,
        )?;
        match self.kv_tokens {
            Some(tokens) => write!(f, "{tokens}")?,
            None => f.write_str("auto")?,
        }
        write!(f, ",{HEADROOM_KEY}={},", self.headroom_mib)?;
        match self.gpu_cache_mib {
            Some(mib) => write!(f, "{GPU_CACHE_KEY}={mib}")?,
            None => write!(f, "{GPU_CACHE_KEY}=auto")?,
        }
        write!(f, ",{RAM_CACHE_KEY}={}", self.ram_cache)?;
        write!(f, ",{LOAD_KEY}={}", self.load)?;
        match &self.digest_dir {
            Some(dir) => write!(f, ",{DIGEST_KEY}={}", dir.display())?,
            None => write!(f, ",{DIGEST_KEY}={DIGEST_OFF}")?,
        }
        match &self.drafter {
            Some(path) => write!(f, ",{DRAFTER_KEY}={}", path.display())?,
            None => write!(f, ",{DRAFTER_KEY}=none")?,
        }
        write!(
            f,
            ",{SPEC_K_KEY}={},{DRAFTER_EXEC_KEY}={},{},{}",
            self.spec_k, self.drafter_exec, self.tuning, self.serve
        )
    }
}

static OPTIONS: OnceLock<Glm5NextOptions> = OnceLock::new();

/// Declares the options once at startup, before any model loads; workers re-run the same arguments.
pub fn set_glm5_next_options(options: Glm5NextOptions) -> Result<(), Glm5NextOptions> {
    match OPTIONS.set(options) {
        Ok(()) => {}
        Err(rejected) if OPTIONS.get() == Some(&rejected) => {}
        Err(rejected) => return Err(rejected),
    }
    let declared = glm5_next_options();
    set_glm5_next_tuning(declared.tuning).map_err(|_| declared)
}

pub fn glm5_next_options() -> Glm5NextOptions {
    OPTIONS.get().cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_spec_gives_the_defaults() {
        let options: Glm5NextOptions = "".parse().unwrap();
        assert_eq!(options, Glm5NextOptions::default());
        assert_eq!(options.kv, Glm5NextKvFormat::I8G64);
        assert_eq!(options.handoff, Glm5NextHandoff::Sliced);
        assert_eq!(options.depth.get(), 2);
        assert_eq!(options.pass_rows.get(), 8192);
        assert_eq!(options.shared_rows.get(), DEFAULT_SHARED_ROWS);
        assert_eq!(options.head, Glm5NextHead::Auto);
        assert_eq!(options.decode, Glm5NextDecode::Graph);
        assert_eq!(options.microbatches, Glm5NextMicrobatches::Auto);
        assert_eq!(options.kv_tokens, None);
        assert_eq!(options.headroom_mib, DEFAULT_HEADROOM_MIB);
        assert_eq!(options.gpu_cache_mib, None);
        assert_eq!(options.ram_cache_mib, DEFAULT_RAM_CACHE_MIB);
        assert_eq!(options.load, Glm5NextLoadPath::Direct);
        assert_eq!(options.digest_dir, None);
        assert_eq!(options.drafter, None);
        assert_eq!(options.spec_k, DEFAULT_SPEC_K);
        assert_eq!(options.drafter_exec, Glm5NextDrafterExec::Graph);
    }

    #[test]
    fn every_key_parses_and_the_spec_round_trips() {
        let options: Glm5NextOptions =
            "kv=f16,handoff=whole,depth=3,chunk=1024,chunk_shared=512,head=logits,decode=eager,microbatches=2,kv_tokens=65536,headroom=512,gpu_cache=3072,ram_cache=8192,load=reference,digest=/tmp/digests,drafter=/mnt/models/dflash2,spec_k=5,drafter_exec=eager"
                .parse()
                .unwrap();
        assert_eq!(options.kv_tokens.map(NonZeroUsize::get), Some(65536));
        assert_eq!(options.headroom_mib, 512);
        assert_eq!(options.shared_rows.get(), 512);
        assert_eq!(options.gpu_cache_mib, Some(3072));
        assert_eq!(options.ram_cache_mib, 8192);
        assert_eq!(options.load, Glm5NextLoadPath::Reference);
        assert_eq!(options.digest_dir, Some(PathBuf::from("/tmp/digests")));
        assert_eq!(options.kv, Glm5NextKvFormat::F16);
        assert_eq!(options.handoff, Glm5NextHandoff::Whole);
        assert_eq!(options.depth.get(), 3);
        assert_eq!(options.pass_rows.get(), 1024);
        assert_eq!(options.head, Glm5NextHead::Logits);
        assert_eq!(options.decode, Glm5NextDecode::Eager);
        assert_eq!(options.microbatches, Glm5NextMicrobatches::Two);
        assert_eq!(options.drafter, Some(PathBuf::from("/mnt/models/dflash2")));
        assert_eq!(options.spec_k, 5);
        assert_eq!(options.drafter_exec, Glm5NextDrafterExec::Eager);
        assert_eq!(
            options.to_string().parse::<Glm5NextOptions>().unwrap(),
            options
        );
        let default = Glm5NextOptions::default();
        assert_eq!(
            default.to_string().parse::<Glm5NextOptions>().unwrap(),
            default
        );
    }

    #[test]
    fn bad_specs_are_named() {
        assert_eq!(
            "kv".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Shape("kv".into()))
        );
        assert_eq!(
            "layers=4".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Key("layers".into()))
        );
        assert_eq!(
            "depth=2,depth=3".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Duplicate("depth"))
        );
        assert_eq!(
            "depth=0".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Number {
                key: "depth",
                value: "0".into()
            })
        );
        assert_eq!(
            "chunk=8192"
                .parse::<Glm5NextOptions>()
                .unwrap()
                .pass_rows
                .get(),
            8192
        );
        assert_eq!(
            "chunk=8193".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::PassRows(8193))
        );
        assert_eq!(
            "chunk_shared=8193".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::PassRows(8193))
        );
        assert!(matches!(
            "kv=fp8".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Kv(_))
        ));
        assert_eq!(
            "handoff=half".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Handoff("half".into()))
        );
        assert_eq!(
            "head=greedy".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Head("greedy".into()))
        );
        assert_eq!(
            "decode=lazy".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Decode("lazy".into()))
        );
        assert_eq!(
            "microbatches=3".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Microbatches("3".into()))
        );
        assert_eq!(
            "kv_tokens=0".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::KvTokens("0".into()))
        );
        assert_eq!(
            "headroom=-1".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Headroom("-1".into()))
        );
        assert_eq!(
            "kv_tokens=auto"
                .parse::<Glm5NextOptions>()
                .unwrap()
                .kv_tokens,
            None
        );
        assert_eq!(
            "gpu_cache=bad".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::GpuCache("bad".into()))
        );
        assert_eq!(
            "gpu_cache=auto"
                .parse::<Glm5NextOptions>()
                .unwrap()
                .gpu_cache_mib,
            None
        );
        assert_eq!(
            "ram_cache=-1".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::RamCache("-1".into()))
        );
        let auto_ram: Glm5NextOptions = "gpu_cache=0,ram_cache=auto".parse().unwrap();
        assert_eq!(auto_ram.gpu_cache_mib, Some(0));
        assert_eq!(auto_ram.ram_cache, RamCacheCap::Auto);
        assert_eq!(
            auto_ram.to_string().parse::<Glm5NextOptions>().unwrap(),
            auto_ram
        );
        assert_eq!(
            "load=mmap".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Load("mmap".into()))
        );
        assert_eq!(
            "drafter=".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Drafter(String::new()))
        );
        assert_eq!(
            "spec_k=8".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::SpecK(8))
        );
        assert_eq!(
            "drafter_exec=fast".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::DrafterExec("fast".into()))
        );
    }

    #[test]
    fn tuning_and_serving_keys_share_the_spec_and_round_trip() {
        use crate::models::glm5_next::tuning::{DecodeRows, DenseW8, MoePrefill};
        use crate::pipeline::glm5_next_hf::serve_tuning::{Glm5NextReserve, Glm5NextSwitch};

        let options: Glm5NextOptions =
            "depth=3,dense_w8=head,moe_prefill=grouped,lookahead=off,reserve=8192"
                .parse()
                .unwrap();
        assert_eq!(options.depth.get(), 3);
        assert_eq!(options.tuning.dense_w8, DenseW8::Head);
        assert_eq!(options.tuning.moe_prefill, MoePrefill::Grouped);
        assert_eq!(options.tuning.rows, DecodeRows::Fast);
        assert_eq!(options.serve.lookahead, Glm5NextSwitch::Off);
        assert_eq!(
            options.serve.reserve,
            Glm5NextReserve::Tokens(NonZeroUsize::new(8192).unwrap())
        );
        assert!(options.serve.state_reuse.is_on());
        assert_eq!(
            options.to_string().parse::<Glm5NextOptions>().unwrap(),
            options
        );
    }

    #[test]
    fn the_baseline_preset_covers_both_switch_sets_and_later_keys_override_it() {
        let options: Glm5NextOptions = "opt=baseline,grow=on,rows=exact".parse().unwrap();
        assert_eq!(
            options.tuning,
            Glm5NextTuning {
                rows: crate::models::glm5_next::tuning::DecodeRows::Exact,
                ..Glm5NextTuning::BASELINE
            }
        );
        assert_eq!(
            options.serve,
            Glm5NextServeTuning {
                grow: crate::pipeline::glm5_next_hf::serve_tuning::Glm5NextSwitch::On,
                ..Glm5NextServeTuning::BASELINE
            }
        );
        assert_eq!(
            options.to_string().parse::<Glm5NextOptions>().unwrap(),
            options
        );
    }

    #[test]
    fn bad_tuning_and_serving_values_are_named() {
        assert_eq!(
            "dense_w8=int4".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Tuning(
                "GLM-5.3 option `dense_w8` takes off or head or all, got `int4`".into()
            ))
        );
        assert_eq!(
            "lookahead=maybe".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Tuning(
                "GLM-5.3 option `lookahead` takes on or off, got `maybe`".into()
            ))
        );
        assert_eq!(
            "rows=exact,rows=fast".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Duplicate("rows"))
        );
        assert_eq!(
            "opt=fastest".parse::<Glm5NextOptions>(),
            Err(Glm5NextOptionsError::Tuning(
                "GLM-5.3 option `opt` takes default or baseline, got `fastest`".into()
            ))
        );
    }

    #[test]
    fn the_declared_options_are_set_once() {
        let declared: Glm5NextOptions = "depth=3".parse().unwrap();
        let other: Glm5NextOptions = "depth=4".parse().unwrap();
        assert!(set_glm5_next_options(declared.clone()).is_ok());
        assert!(set_glm5_next_options(declared.clone()).is_ok());
        assert_eq!(set_glm5_next_options(other.clone()), Err(other));
        assert_eq!(glm5_next_options(), declared);
    }
}
