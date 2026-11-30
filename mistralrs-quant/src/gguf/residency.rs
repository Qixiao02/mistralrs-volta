use std::{fmt, str::FromStr};

use candle_core::{Error, Result};

/// Where a GGUF weight lives while the model runs; only routed-expert stacks can stay in host memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertResidency {
    /// A device plane; the encoded bytes also stay in host memory for a CPU forward, a dequantization or a move.
    #[default]
    Device,
    /// A device plane only: the host copy goes once the plane is uploaded.
    DeviceOnly,
    /// A plane in page-locked host memory that the kernels read over PCIe through UVA; no device bytes, no host copy.
    HostPinned,
    /// Read-only encoded GGUF rows that need a tiled device cache.
    HostMappedRows,
}

impl ExpertResidency {
    pub const fn on_host(self) -> bool {
        matches!(self, Self::HostPinned | Self::HostMappedRows)
    }

    /// Whether the weight keeps its encoded bytes in ordinary host memory after loading.
    pub const fn keeps_host_copy(self) -> bool {
        matches!(self, Self::Device)
    }
}

impl FromStr for ExpertResidency {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "device" => Self::Device,
            "device-only" => Self::DeviceOnly,
            "host-pinned" => Self::HostPinned,
            "host-mapped-rows" => Self::HostMappedRows,
            other => candle_core::bail!("invalid expert residency {other:?}"),
        })
    }
}

impl fmt::Display for ExpertResidency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Device => "device",
            Self::DeviceOnly => "device-only",
            Self::HostPinned => "host-pinned",
            Self::HostMappedRows => "host-mapped-rows",
        })
    }
}

const MEMINFO_PATH: &str = "/proc/meminfo";
const MEM_AVAILABLE_KEY: &str = "MemAvailable:";
const KIB: u64 = 1024;
const GIB: f64 = (1u64 << 30) as f64;
/// Host memory left unpinned: the processes' own heaps and the other tenants' working sets live in it.
pub const HOST_PIN_RESERVE_BYTES: u64 = 24 << 30;

/// `MemAvailable` of a `/proc/meminfo` text, in bytes.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix(MEM_AVAILABLE_KEY))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .map(|kib| kib * KIB)
}

/// Whether `ranks` processes can each pin `bytes_per_rank` and leave `HOST_PIN_RESERVE_BYTES` of `available` free.
pub fn host_pin_budget(available: u64, bytes_per_rank: u64, ranks: usize) -> Result<()> {
    let needed = bytes_per_rank.saturating_mul(ranks as u64);
    if needed.saturating_add(HOST_PIN_RESERVE_BYTES) > available {
        candle_core::bail!(
            "pinning {:.1} GiB of routed experts for each of {ranks} ranks needs {:.1} GiB of free host memory plus a {:.0} GiB reserve, but MemAvailable is {:.1} GiB; keep fewer layers' experts on the host or free memory",
            bytes_per_rank as f64 / GIB,
            needed as f64 / GIB,
            HOST_PIN_RESERVE_BYTES as f64 / GIB,
            available as f64 / GIB,
        );
    }
    Ok(())
}

/// Whether one process may pin `bytes` under its locked-memory `limit` (`None` when it has none).
pub fn host_pin_limit(limit: Option<u64>, bytes: u64) -> Result<()> {
    match limit {
        Some(limit) if bytes > limit => candle_core::bail!(
            "pinning {:.1} GiB of routed experts in one process exceeds its locked-memory limit of {:.1} GiB (ulimit -l); keep fewer layers' experts on the host",
            bytes as f64 / GIB,
            limit as f64 / GIB,
        ),
        _ => Ok(()),
    }
}

/// The locked-memory limit of this process in bytes, `None` when it is unlimited.
#[cfg(unix)]
pub fn memlock_limit_bytes() -> Option<u64> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // Safety: getrlimit writes one rlimit struct.
    let status = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) };
    (status == 0 && limit.rlim_cur != libc::RLIM_INFINITY).then_some(limit.rlim_cur as u64)
}

#[cfg(not(unix))]
pub fn memlock_limit_bytes() -> Option<u64> {
    None
}

/// `host_pin_budget` and `host_pin_limit` against the host's current `MemAvailable` and this process's locked-memory limit.
pub fn check_host_pin_budget(bytes_per_rank: u64, ranks: usize) -> Result<()> {
    host_pin_limit(memlock_limit_bytes(), bytes_per_rank)?;
    let meminfo = std::fs::read_to_string(MEMINFO_PATH).map_err(Error::wrap)?;
    let available = parse_mem_available(&meminfo)
        .ok_or_else(|| Error::msg(format!("no MemAvailable in {MEMINFO_PATH}")))?;
    host_pin_budget(available, bytes_per_rank, ranks)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str =
        "MemTotal:       262144000 kB\nMemFree:        53687091 kB\nMemAvailable:   165675008 kB\nBuffers:  1 kB\n";

    #[test]
    fn mem_available_is_read_in_bytes() {
        assert_eq!(parse_mem_available(MEMINFO), Some(165_675_008 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: lots kB\n"), None);
    }

    #[test]
    fn the_pin_budget_counts_every_rank_and_the_reserve() {
        let available = 158 << 30;
        assert!(host_pin_budget(available, 17 << 30, 4).is_ok());
        assert!(host_pin_budget(available, 17 << 30, 8).is_err());
        assert!(host_pin_budget(available, 36 << 30, 4).is_err());
        assert!(host_pin_budget(available, 0, 4).is_ok());
        assert!(host_pin_budget(HOST_PIN_RESERVE_BYTES, 1, 1).is_err());
        let message = host_pin_budget(available, 40 << 30, 4)
            .unwrap_err()
            .to_string();
        assert!(message.contains("40.0 GiB") && message.contains("MemAvailable"));
    }

    #[test]
    fn one_process_pins_no_more_than_its_locked_memory_limit() {
        assert!(host_pin_limit(None, u64::MAX).is_ok());
        assert!(host_pin_limit(Some(31 << 30), 17 << 30).is_ok());
        assert!(host_pin_limit(Some(31 << 30), 31 << 30).is_ok());
        let message = host_pin_limit(Some(31 << 30), 35 << 30)
            .unwrap_err()
            .to_string();
        assert!(message.contains("35.0 GiB") && message.contains("ulimit -l"));
    }

    #[test]
    fn residency_names_round_trip() -> Result<()> {
        for residency in [
            ExpertResidency::Device,
            ExpertResidency::DeviceOnly,
            ExpertResidency::HostPinned,
            ExpertResidency::HostMappedRows,
        ] {
            assert_eq!(residency.to_string().parse::<ExpertResidency>()?, residency);
        }
        for name in ["", "host", "Device", "host-pinned "] {
            assert!(name.parse::<ExpertResidency>().is_err());
        }
        Ok(())
    }

    #[test]
    fn only_the_default_keeps_the_host_copy_and_only_host_pinned_leaves_the_device() {
        assert_eq!(ExpertResidency::default(), ExpertResidency::Device);
        assert!(ExpertResidency::Device.keeps_host_copy());
        assert!(!ExpertResidency::DeviceOnly.keeps_host_copy());
        assert!(!ExpertResidency::HostPinned.keeps_host_copy());
        assert!(ExpertResidency::HostPinned.on_host());
        assert!(!ExpertResidency::DeviceOnly.on_host());
    }
}
