//! Runtime CUDA compute capability detection.
//!
//! The build script already pins one capability at compile time, but the running
//! device can differ from the build host, so dispatch decisions need a runtime
//! answer as well.

use std::sync::OnceLock;

/// Lowest CUDA compute capability across all visible devices, encoded as
/// `major * 100 + minor * 10` (V100 -> 700).
///
/// Returns `None` when the value cannot be determined. Callers must treat `None`
/// as "unknown" and keep their existing behavior.
pub fn min_compute_capability() -> Option<u32> {
    static CACHE: OnceLock<Option<u32>> = OnceLock::new();
    *CACHE.get_or_init(probe_min_compute_capability)
}

#[cfg(feature = "cuda")]
fn probe_min_compute_capability() -> Option<u32> {
    use std::process::Command;

    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    parse_min_compute_capability(&stdout)
}

#[cfg(not(feature = "cuda"))]
fn probe_min_compute_capability() -> Option<u32> {
    None
}

/// Parse `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` output and
/// return the lowest capability. Blank and unparsable lines are skipped.
#[cfg(any(feature = "cuda", test))]
fn parse_min_compute_capability(raw: &str) -> Option<u32> {
    raw.lines()
        .filter_map(|line| parse_compute_capability(line.trim()))
        .min()
}

/// Parse a single `major.minor` capability string, e.g. `7.0` -> `700`.
///
/// The encoding is `major * 100 + minor * 10`, matching the `cc * 100` convention
/// already used for dtype selection, so `7.5` -> `750` and `8.6` -> `860`.
#[cfg(any(feature = "cuda", test))]
fn parse_compute_capability(line: &str) -> Option<u32> {
    let (major, minor) = line.split_once('.')?;
    let major: u32 = major.trim().parse().ok()?;
    let minor: u32 = minor.trim().parse().ok()?;
    if minor >= 10 {
        return None;
    }
    Some(major * 100 + minor * 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_device() {
        assert_eq!(parse_compute_capability("7.0"), Some(700));
        assert_eq!(parse_min_compute_capability("7.0\n"), Some(700));
    }

    #[test]
    fn uses_the_same_encoding_as_dtype_selection() {
        // utils/normal.rs computes `(cc_f32 * 100.) as usize`, e.g. 7.5 -> 750.
        assert_eq!(parse_compute_capability("7.5"), Some(750));
        assert_eq!(parse_compute_capability("8.6"), Some(860));
        assert_eq!(parse_compute_capability("9.0"), Some(900));
    }

    #[test]
    fn takes_lowest_across_devices() {
        assert_eq!(parse_min_compute_capability("8.0\n7.0\n9.0\n"), Some(700));
        assert_eq!(parse_min_compute_capability("9.0\n8.6\n"), Some(860));
    }

    #[test]
    fn skips_blank_and_unparsable_lines() {
        assert_eq!(parse_min_compute_capability("\n7.5\nn/a\n"), Some(750));
        assert_eq!(parse_min_compute_capability(""), None);
        assert_eq!(parse_min_compute_capability("n/a\n"), None);
    }

    #[test]
    fn orders_two_digit_major_above_all_single_digit_majors() {
        assert_eq!(parse_min_compute_capability("10.3\n"), Some(1030));
        assert_eq!(parse_min_compute_capability("10.3\n7.2\n"), Some(720));
    }

    #[test]
    fn rejects_out_of_range_minor() {
        assert_eq!(parse_compute_capability("7.100"), None);
    }
}
