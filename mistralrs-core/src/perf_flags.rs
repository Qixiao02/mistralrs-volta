use std::sync::OnceLock;

const CUDA_GRAPHS_ENV: &str = "MISTRALRS_CUDA_GRAPHS";
const FLASHINFER_DECODE_ENV: &str = "MISTRALRS_FLASHINFER_DECODE";
const FORCE_GREEDY_ENV: &str = "MISTRALRS_FORCE_GREEDY";
const RECURRENT_POOL_EXACT_CAPACITY_ENV: &str = "MISTRALRS_RECURRENT_POOL_EXACT_CAPACITY";
pub const MAX_THINK_TOKENS_ENV: &str = "MISTRALRS_MAX_THINK_TOKENS";
pub const DEFAULT_GREEDY_MAX_THINK_TOKENS: usize = 2048;
pub const ADAPTIVE_SPEC_K_ENV: &str = "MISTRALRS_ADAPTIVE_SPEC_K";
#[cfg(feature = "cuda")]
const W7_GPU_SAMPLE_ENV: &str = "MISTRALRS_W7_GPU_SAMPLE";
#[cfg(feature = "cuda")]
#[allow(dead_code)] // read once S2b wires the eager launch into a pipeline
const W7_LAUNCH_AHEAD_ENV: &str = "MISTRALRS_W7_LAUNCH_AHEAD";

static CUDA_GRAPHS_ENABLED: OnceLock<bool> = OnceLock::new();
static FLASHINFER_DECODE_ENABLED: OnceLock<bool> = OnceLock::new();
static FORCE_GREEDY_ENABLED: OnceLock<bool> = OnceLock::new();
static RECURRENT_POOL_EXACT_CAPACITY: OnceLock<bool> = OnceLock::new();
static MAX_THINK_TOKENS: OnceLock<Option<usize>> = OnceLock::new();
static THINK_LOOP_BREAKER_ENABLED: OnceLock<bool> = OnceLock::new();
static ADAPTIVE_SPEC_K_ENABLED: OnceLock<bool> = OnceLock::new();
#[cfg(feature = "cuda")]
static W7_GPU_SAMPLE_ENABLED: OnceLock<bool> = OnceLock::new();
#[cfg(feature = "cuda")]
#[allow(dead_code)] // read once S2b wires the eager launch into a pipeline
static W7_LAUNCH_AHEAD_ENABLED: OnceLock<bool> = OnceLock::new();

fn parse_env_flag(value: Option<&str>, default: bool) -> bool {
    match value {
        Some("1" | "true" | "TRUE" | "yes" | "on") => true,
        Some("0" | "false" | "FALSE" | "no" | "off") => false,
        Some(_) => default,
        None => default,
    }
}

fn env_flag(name: &str, default: bool) -> bool {
    parse_env_flag(std::env::var(name).ok().as_deref(), default)
}

fn is_explicit_off(value: Option<&str>) -> bool {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("none")
        || raw.eq_ignore_ascii_case("false")
        || raw.parse::<usize>() == Ok(0)
}

fn parse_max_think_tokens(value: Option<&str>, force_greedy: bool) -> Option<usize> {
    let fallback = force_greedy.then_some(DEFAULT_GREEDY_MAX_THINK_TOKENS);
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return fallback;
    };
    if is_explicit_off(Some(raw)) {
        return None;
    }
    match raw.parse::<usize>() {
        Ok(0) => None,
        Ok(n) => Some(n),
        Err(_) => fallback,
    }
}

pub(crate) fn cuda_graphs_enabled() -> bool {
    *CUDA_GRAPHS_ENABLED.get_or_init(|| env_flag(CUDA_GRAPHS_ENV, true))
}

pub(crate) fn flashinfer_decode_enabled() -> bool {
    *FLASHINFER_DECODE_ENABLED.get_or_init(|| env_flag(FLASHINFER_DECODE_ENV, true))
}

pub(crate) fn force_greedy_enabled() -> bool {
    *FORCE_GREEDY_ENABLED.get_or_init(|| env_flag(FORCE_GREEDY_ENV, false))
}

pub(crate) fn recurrent_pool_exact_capacity() -> bool {
    *RECURRENT_POOL_EXACT_CAPACITY
        .get_or_init(|| env_flag(RECURRENT_POOL_EXACT_CAPACITY_ENV, false))
}

pub fn max_think_tokens() -> Option<usize> {
    *MAX_THINK_TOKENS.get_or_init(|| {
        parse_max_think_tokens(
            std::env::var(MAX_THINK_TOKENS_ENV).ok().as_deref(),
            force_greedy_enabled(),
        )
    })
}

pub fn think_loop_breaker_enabled() -> bool {
    *THINK_LOOP_BREAKER_ENABLED
        .get_or_init(|| !is_explicit_off(std::env::var(MAX_THINK_TOKENS_ENV).ok().as_deref()))
}

pub fn adaptive_spec_k_enabled() -> bool {
    *ADAPTIVE_SPEC_K_ENABLED.get_or_init(|| env_flag(ADAPTIVE_SPEC_K_ENV, true))
}

#[cfg(feature = "cuda")]
pub(crate) fn w7_gpu_sample_enabled() -> bool {
    *W7_GPU_SAMPLE_ENABLED.get_or_init(|| env_flag(W7_GPU_SAMPLE_ENV, true))
}

/// One-step eager lookahead: sample on device and dispatch the next decode step before the previous
/// token's device-to-host copy is awaited. Requires `MISTRALRS_W7_GPU_SAMPLE`.
#[cfg(feature = "cuda")]
#[allow(dead_code)] // read once S2b wires the eager launch into a pipeline
pub(crate) fn w7_launch_ahead_enabled() -> bool {
    *W7_LAUNCH_AHEAD_ENABLED
        .get_or_init(|| env_flag(W7_LAUNCH_AHEAD_ENV, false) && w7_gpu_sample_enabled())
}

#[cfg(test)]
mod tests {
    use super::{parse_env_flag, parse_max_think_tokens, DEFAULT_GREEDY_MAX_THINK_TOKENS};

    #[test]
    fn env_flag_spellings_and_defaults() {
        for enabled in ["1", "true", "TRUE", "yes", "on"] {
            assert!(parse_env_flag(Some(enabled), false), "{enabled}");
            assert!(parse_env_flag(Some(enabled), true), "{enabled}");
        }
        for disabled in ["0", "false", "FALSE", "no", "off"] {
            assert!(!parse_env_flag(Some(disabled), true), "{disabled}");
            assert!(!parse_env_flag(Some(disabled), false), "{disabled}");
        }
        assert!(parse_env_flag(None, true));
        assert!(!parse_env_flag(None, false));
        assert!(parse_env_flag(Some("maybe"), true));
        assert!(!parse_env_flag(Some("maybe"), false));
    }

    #[test]
    fn max_think_tokens_parsing_and_greedy_default() {
        assert_eq!(parse_max_think_tokens(None, false), None);
        assert_eq!(
            parse_max_think_tokens(None, true),
            Some(DEFAULT_GREEDY_MAX_THINK_TOKENS)
        );
        for off in ["0", "off", "OFF", "none", "None", "false", " 0 "] {
            assert_eq!(parse_max_think_tokens(Some(off), false), None, "{off}");
            assert_eq!(parse_max_think_tokens(Some(off), true), None, "{off}");
        }
        assert_eq!(parse_max_think_tokens(Some("512"), false), Some(512));
        assert_eq!(parse_max_think_tokens(Some(" 4096 "), true), Some(4096));
        assert_eq!(parse_max_think_tokens(Some("invalid"), false), None);
        assert_eq!(
            parse_max_think_tokens(Some("invalid"), true),
            Some(DEFAULT_GREEDY_MAX_THINK_TOKENS)
        );
    }
}
