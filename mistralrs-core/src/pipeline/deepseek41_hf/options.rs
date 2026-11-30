use std::{fmt, path::PathBuf, str::FromStr, sync::OnceLock};

use thiserror::Error;

use crate::models::deepseek41::prefix_cache::{DEFAULT_L1_GPU_MIB, DEFAULT_L2_HOST_MIB};

pub const DEFAULT_PP_SPLIT_LAYER: usize = 20;
pub const DSV41_HF_OPTIONS_ENV: &str = "DSV41_HF_OPTIONS";

const KV_L1_MIB_KEY: &str = "kv_l1_mib";
const KV_L2_MIB_KEY: &str = "kv_l2_mib";
const KV_L3_DISK_DIR_KEY: &str = "kv_l3_disk_dir";
const HOT_EXPERTS_PER_LAYER_KEY: &str = "hot_experts_per_layer";
const TP_SHARD_L2_KEY: &str = "tp_shard_l2";
const PP_SPLIT_LAYER_KEY: &str = "pp_split_layer";
const DSPARK_KEY: &str = "dspark";
const HIERARCHICAL_TP8_KEY: &str = "hierarchical_tp8";
const AUTO_VALUE: &str = "auto";
const NONE_VALUE: &str = "none";
const PAIR_SEPARATOR: char = ',';
const VALUE_SEPARATOR: char = '=';

#[derive(Debug, Error, PartialEq, Eq)]
pub enum Deepseek41HfOptionsError {
    #[error("`{0}` is not KEY=VALUE")]
    Shape(String),
    #[error(
        "unknown DeepSeek-V4.1 HF option `{0}`, expected kv_l1_mib, kv_l2_mib, kv_l3_disk_dir, hot_experts_per_layer, tp_shard_l2, pp_split_layer, dspark or hierarchical_tp8"
    )]
    Key(String),
    #[error("DeepSeek-V4.1 HF option `{0}` is given twice")]
    Duplicate(&'static str),
    #[error("DeepSeek-V4.1 HF option `{key}` takes a non-negative integer, got `{value}`")]
    NonNegativeUsize { key: &'static str, value: String },
    #[error("DeepSeek-V4.1 HF option `{key}` takes a positive integer, got `{value}`")]
    PositiveUsize { key: &'static str, value: String },
    #[error("DeepSeek-V4.1 HF option `{key}` takes true or false, got `{value}`")]
    Bool { key: &'static str, value: String },
    #[error(
        "DeepSeek-V4.1 HF option `kv_l3_disk_dir` takes none or a non-empty directory path, got `{0}`"
    )]
    DiskDir(String),
    #[error(
        "DeepSeek-V4.1 HF option `hot_experts_per_layer` takes auto or a non-negative integer, got `{0}`"
    )]
    HotExperts(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deepseek41HfOptions {
    pub kv_l1_mib: usize,
    pub kv_l2_mib: usize,
    pub kv_l3_disk_dir: Option<PathBuf>,
    pub hot_experts_per_layer: Option<usize>,
    pub tp_shard_l2: bool,
    pub pp_split_layer: usize,
    pub dspark: bool,
    pub hierarchical_tp8: bool,
}

impl Default for Deepseek41HfOptions {
    fn default() -> Self {
        Self {
            kv_l1_mib: DEFAULT_L1_GPU_MIB,
            kv_l2_mib: DEFAULT_L2_HOST_MIB,
            kv_l3_disk_dir: None,
            hot_experts_per_layer: None,
            tp_shard_l2: false,
            pp_split_layer: DEFAULT_PP_SPLIT_LAYER,
            dspark: false,
            hierarchical_tp8: false,
        }
    }
}

fn parse_non_negative_usize(
    key: &'static str,
    value: &str,
) -> Result<usize, Deepseek41HfOptionsError> {
    value
        .parse::<usize>()
        .map_err(|_| Deepseek41HfOptionsError::NonNegativeUsize {
            key,
            value: value.to_string(),
        })
}

fn parse_positive_usize(key: &'static str, value: &str) -> Result<usize, Deepseek41HfOptionsError> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| Deepseek41HfOptionsError::PositiveUsize {
            key,
            value: value.to_string(),
        })
}

fn parse_bool(key: &'static str, value: &str) -> Result<bool, Deepseek41HfOptionsError> {
    value
        .parse::<bool>()
        .map_err(|_| Deepseek41HfOptionsError::Bool {
            key,
            value: value.to_string(),
        })
}

impl FromStr for Deepseek41HfOptions {
    type Err = Deepseek41HfOptionsError;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let mut options = Self::default();
        let mut seen: Vec<&'static str> = Vec::new();
        for pair in spec.split(PAIR_SEPARATOR).filter(|pair| !pair.is_empty()) {
            let (key, value) = pair
                .split_once(VALUE_SEPARATOR)
                .ok_or_else(|| Deepseek41HfOptionsError::Shape(pair.to_string()))?;
            let key: &'static str = match key {
                KV_L1_MIB_KEY => KV_L1_MIB_KEY,
                KV_L2_MIB_KEY => KV_L2_MIB_KEY,
                KV_L3_DISK_DIR_KEY => KV_L3_DISK_DIR_KEY,
                HOT_EXPERTS_PER_LAYER_KEY => HOT_EXPERTS_PER_LAYER_KEY,
                TP_SHARD_L2_KEY => TP_SHARD_L2_KEY,
                PP_SPLIT_LAYER_KEY => PP_SPLIT_LAYER_KEY,
                DSPARK_KEY => DSPARK_KEY,
                HIERARCHICAL_TP8_KEY => HIERARCHICAL_TP8_KEY,
                other => return Err(Deepseek41HfOptionsError::Key(other.to_string())),
            };
            if seen.contains(&key) {
                return Err(Deepseek41HfOptionsError::Duplicate(key));
            }
            seen.push(key);
            match key {
                KV_L1_MIB_KEY => {
                    options.kv_l1_mib = parse_non_negative_usize(KV_L1_MIB_KEY, value)?;
                }
                KV_L2_MIB_KEY => {
                    options.kv_l2_mib = parse_non_negative_usize(KV_L2_MIB_KEY, value)?;
                }
                KV_L3_DISK_DIR_KEY => {
                    options.kv_l3_disk_dir = match value {
                        NONE_VALUE => None,
                        "" => return Err(Deepseek41HfOptionsError::DiskDir(String::new())),
                        path => Some(PathBuf::from(path)),
                    };
                }
                HOT_EXPERTS_PER_LAYER_KEY => {
                    options.hot_experts_per_layer = match value {
                        AUTO_VALUE => None,
                        _ => Some(
                            value
                                .parse::<usize>()
                                .map_err(|_| Deepseek41HfOptionsError::HotExperts(value.into()))?,
                        ),
                    };
                }
                TP_SHARD_L2_KEY => {
                    options.tp_shard_l2 = parse_bool(TP_SHARD_L2_KEY, value)?;
                }
                PP_SPLIT_LAYER_KEY => {
                    options.pp_split_layer = parse_positive_usize(PP_SPLIT_LAYER_KEY, value)?;
                }
                DSPARK_KEY => {
                    options.dspark = parse_bool(DSPARK_KEY, value)?;
                }
                _ => {
                    options.hierarchical_tp8 = parse_bool(HIERARCHICAL_TP8_KEY, value)?;
                }
            }
        }
        Ok(options)
    }
}

impl fmt::Display for Deepseek41HfOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{KV_L1_MIB_KEY}={},{KV_L2_MIB_KEY}={},{KV_L3_DISK_DIR_KEY}=",
            self.kv_l1_mib, self.kv_l2_mib,
        )?;
        match &self.kv_l3_disk_dir {
            Some(path) => write!(f, "{}", path.display())?,
            None => f.write_str(NONE_VALUE)?,
        }
        write!(f, ",{HOT_EXPERTS_PER_LAYER_KEY}=")?;
        match self.hot_experts_per_layer {
            Some(count) => write!(f, "{count}")?,
            None => f.write_str(AUTO_VALUE)?,
        }
        write!(
            f,
            ",{TP_SHARD_L2_KEY}={},{PP_SPLIT_LAYER_KEY}={},{DSPARK_KEY}={},{HIERARCHICAL_TP8_KEY}={}",
            self.tp_shard_l2, self.pp_split_layer, self.dspark, self.hierarchical_tp8
        )
    }
}

static OPTIONS: OnceLock<Deepseek41HfOptions> = OnceLock::new();

pub fn set_deepseek41_hf_options(options: Deepseek41HfOptions) -> Result<(), Deepseek41HfOptions> {
    match OPTIONS.set(options) {
        Ok(()) => Ok(()),
        Err(rejected) if OPTIONS.get() == Some(&rejected) => Ok(()),
        Err(rejected) => Err(rejected),
    }
}

pub fn try_deepseek41_hf_options() -> Result<Deepseek41HfOptions, Deepseek41HfOptionsError> {
    if let Some(options) = OPTIONS.get() {
        return Ok(options.clone());
    }
    if let Ok(raw) = std::env::var(DSV41_HF_OPTIONS_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.parse();
        }
    }
    Ok(Deepseek41HfOptions::default())
}

pub fn deepseek41_hf_options() -> Deepseek41HfOptions {
    try_deepseek41_hf_options().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_spec_uses_expected_defaults() {
        let options: Deepseek41HfOptions = "".parse().unwrap();
        assert_eq!(options, Deepseek41HfOptions::default());
        assert_eq!(options.kv_l1_mib, 1536);
        assert_eq!(options.kv_l2_mib, 16_384);
        assert_eq!(options.kv_l3_disk_dir, None);
        assert_eq!(options.hot_experts_per_layer, None);
        assert!(!options.tp_shard_l2);
        assert_eq!(options.pp_split_layer, 20);
        assert!(!options.dspark);
    }

    #[test]
    fn every_key_parses_and_display_round_trips() {
        let spec = "kv_l1_mib=2048,kv_l2_mib=32768,kv_l3_disk_dir=/mnt/nvme/kv,hot_experts_per_layer=279,tp_shard_l2=true,pp_split_layer=14,dspark=true";
        let options: Deepseek41HfOptions = spec.parse().unwrap();
        assert_eq!(options.kv_l1_mib, 2048);
        assert_eq!(options.kv_l2_mib, 32_768);
        assert_eq!(options.kv_l3_disk_dir, Some(PathBuf::from("/mnt/nvme/kv")));
        assert_eq!(options.hot_experts_per_layer, Some(279));
        assert!(options.tp_shard_l2);
        assert_eq!(options.pp_split_layer, 14);
        assert!(options.dspark);
        assert_eq!(
            options.to_string().parse::<Deepseek41HfOptions>().unwrap(),
            options
        );

        let default = Deepseek41HfOptions::default();
        assert_eq!(
            default.to_string().parse::<Deepseek41HfOptions>().unwrap(),
            default
        );

        let zeroed: Deepseek41HfOptions =
            "kv_l1_mib=0,kv_l2_mib=0,kv_l3_disk_dir=none,hot_experts_per_layer=auto"
                .parse()
                .unwrap();
        assert_eq!(zeroed.kv_l1_mib, 0);
        assert_eq!(zeroed.kv_l2_mib, 0);
        assert_eq!(zeroed.kv_l3_disk_dir, None);
        assert_eq!(zeroed.hot_experts_per_layer, None);
        assert_eq!(
            zeroed.to_string().parse::<Deepseek41HfOptions>().unwrap(),
            zeroed
        );

        let all_cold: Deepseek41HfOptions = "hot_experts_per_layer=0".parse().unwrap();
        assert_eq!(all_cold.hot_experts_per_layer, Some(0));
        assert_eq!(
            all_cold.to_string().parse::<Deepseek41HfOptions>().unwrap(),
            all_cold
        );
    }

    #[test]
    fn invalid_specs_and_lossy_quant_keys_are_rejected() {
        assert_eq!(
            "kv_l2_mib".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Shape("kv_l2_mib".into()))
        );
        assert_eq!(
            "unknown=1".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Key("unknown".into()))
        );
        assert_eq!(
            "iq2_xxs=true".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Key("iq2_xxs".into()))
        );
        assert_eq!(
            "kv_l2_mib=1024,kv_l2_mib=2048".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Duplicate("kv_l2_mib"))
        );
        assert_eq!(
            "kv_l1_mib=-1".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::NonNegativeUsize {
                key: "kv_l1_mib",
                value: "-1".into()
            })
        );
        assert_eq!(
            "kv_l2_mib=abc".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::NonNegativeUsize {
                key: "kv_l2_mib",
                value: "abc".into()
            })
        );
        assert_eq!(
            "kv_l3_disk_dir=".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::DiskDir(String::new()))
        );
        assert_eq!(
            "hot_experts_per_layer=none".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::HotExperts("none".into()))
        );
        assert_eq!(
            "hot_experts_per_layer=-5".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::HotExperts("-5".into()))
        );
        assert_eq!(
            "tp_shard_l2=1".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Bool {
                key: "tp_shard_l2",
                value: "1".into()
            })
        );
        assert_eq!(
            "dspark=yes".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::Bool {
                key: "dspark",
                value: "yes".into()
            })
        );
        assert_eq!(
            "pp_split_layer=0".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::PositiveUsize {
                key: "pp_split_layer",
                value: "0".into()
            })
        );
        assert_eq!(
            "pp_split_layer=-1".parse::<Deepseek41HfOptions>(),
            Err(Deepseek41HfOptionsError::PositiveUsize {
                key: "pp_split_layer",
                value: "-1".into()
            })
        );
    }

    #[test]
    fn declared_options_are_set_once_and_idempotent() {
        let declared: Deepseek41HfOptions = "kv_l2_mib=32768,tp_shard_l2=true".parse().unwrap();
        let other: Deepseek41HfOptions = "kv_l2_mib=8192".parse().unwrap();
        assert!(set_deepseek41_hf_options(declared.clone()).is_ok());
        assert!(set_deepseek41_hf_options(declared.clone()).is_ok());
        assert_eq!(set_deepseek41_hf_options(other.clone()), Err(other));
        assert_eq!(deepseek41_hf_options(), declared);
    }

    #[test]
    fn hierarchical_tp8_option_parses_and_round_trips() {
        let opts: Deepseek41HfOptions = "hierarchical_tp8=true,dspark=true".parse().unwrap();
        assert!(opts.hierarchical_tp8);
        assert!(opts.dspark);
        assert_eq!(
            opts.to_string().parse::<Deepseek41HfOptions>().unwrap(),
            opts
        );
    }
}
