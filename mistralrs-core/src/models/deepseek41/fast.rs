//! Policy types of the device-resident FFN, mHC and Engram path.

use std::str::FromStr;

use anyhow::{bail, Result};

/// Which implementation runs the mHC boundaries, the routed experts and the shared expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FfnBackend {
    /// Candle operators with a host top-k: the oracle the fast path is checked against.
    #[default]
    Reference,
    /// Fused SM70 kernels with no host round trip in a sublayer.
    Fast,
}

impl FromStr for FfnBackend {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "reference" => Ok(Self::Reference),
            "fast" => Ok(Self::Fast),
            other => bail!("invalid DeepSeek-V4.1 FFN backend {other:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodeMode {
    #[default]
    Eager,
    Graph,
}

impl FromStr for DecodeMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "eager" => Ok(Self::Eager),
            "graph" => Ok(Self::Graph),
            other => bail!("invalid DeepSeek-V4.1 decode mode {other:?}"),
        }
    }
}

impl std::fmt::Display for DecodeMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Eager => "eager",
            Self::Graph => "graph",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryMode {
    #[default]
    Standard,
    Compact,
}

impl FromStr for MemoryMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "standard" => Ok(Self::Standard),
            "compact" => Ok(Self::Compact),
            other => bail!("invalid DeepSeek-V4.1 memory mode {other:?}"),
        }
    }
}

impl std::fmt::Display for MemoryMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Standard => "standard",
            Self::Compact => "compact",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HostCacheBackend {
    #[default]
    Cpu,
    Device,
}

impl FromStr for HostCacheBackend {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "device" => Ok(Self::Device),
            other => bail!("invalid DeepSeek-V4.1 host cache backend {other:?}"),
        }
    }
}

impl std::fmt::Display for HostCacheBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cpu => "cpu",
            Self::Device => "device",
        })
    }
}

/// What a fast forward hands to the observer and the probes of a run; each level costs extra kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Observe {
    /// Neither callback is called: the production setting.
    #[default]
    Off,
    /// The observer gets each layer's settled streams and the probes get the tensors a block already holds.
    Layers,
    /// Also the mixing coefficients and the residual updates, which each take a kernel to expand.
    Full,
}

impl FromStr for Observe {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "layers" => Ok(Self::Layers),
            "full" => Ok(Self::Full),
            other => bail!("invalid DeepSeek-V4.1 observe level {other:?}"),
        }
    }
}

/// Calls `run(start, rows)` over `tokens` rows in pieces of at most `max` rows.
pub fn for_row_chunks<E>(
    tokens: usize,
    max: usize,
    mut run: impl FnMut(usize, usize) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    let mut start = 0;
    while start < tokens {
        let rows = max.min(tokens - start);
        run(start, rows)?;
        start += rows;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policies_parse_once_and_reject_nonsense() {
        assert_eq!("fast".parse::<FfnBackend>().unwrap(), FfnBackend::Fast);
        assert_eq!(
            "reference".parse::<FfnBackend>().unwrap(),
            FfnBackend::Reference
        );
        assert_eq!(FfnBackend::default(), FfnBackend::Reference);
        assert!("Fast".parse::<FfnBackend>().is_err());
        assert_eq!("layers".parse::<Observe>().unwrap(), Observe::Layers);
        assert!(Observe::Off < Observe::Layers && Observe::Layers < Observe::Full);
        assert!("all".parse::<Observe>().is_err());
    }

    #[test]
    fn row_chunks_cover_every_row_once_in_order() {
        let mut seen = Vec::new();
        for_row_chunks::<()>(10, 4, |start, rows| {
            seen.push((start, rows));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(0, 4), (4, 4), (8, 2)]);
        for_row_chunks::<()>(0, 4, |_, _| panic!("no rows")).unwrap();
        let err = for_row_chunks(
            5,
            2,
            |start, _| if start == 2 { Err("stop") } else { Ok(()) },
        );
        assert_eq!(err, Err("stop"));
    }
}
