//! How the real-weight tests read a checkpoint: the serving loader unless `GLM5_TEST_LOAD=reference` asks for the host path.

use std::str::FromStr;

use candle_core::{DType, Device};
use mistralrs_quant::ShardedVarBuilder;

use super::{
    config::Glm5NextHfConfig, hf_weights::Glm5NextHfCheckpoint, layer::Glm5NextRoutedExperts,
};

pub(crate) const TEST_LOAD_ENV: &str = "GLM5_TEST_LOAD";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TestLoad {
    #[default]
    Direct,
    Reference,
}

impl FromStr for TestLoad {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "direct" => Ok(Self::Direct),
            "reference" => Ok(Self::Reference),
            other => Err(format!(
                "{TEST_LOAD_ENV} must be direct or reference, got {other:?}"
            )),
        }
    }
}

impl TestLoad {
    pub(crate) fn from_env() -> Self {
        match std::env::var(TEST_LOAD_ENV) {
            Ok(value) => value.parse().unwrap_or_else(|err: String| panic!("{err}")),
            Err(_) => Self::default(),
        }
    }

    /// One rank's var builder and routed experts, chosen the way the serving loader chooses them.
    pub(crate) fn weights(
        self,
        ckpt: &Glm5NextHfCheckpoint,
        hf: &Glm5NextHfConfig,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<(ShardedVarBuilder, Glm5NextRoutedExperts)> {
        let quant = hf.quantization.clone().expect("ModelOpt config");
        match self {
            Self::Direct if cfg!(feature = "v100") && device.is_cuda() => {
                let (vb, loader) = ckpt.direct_var_builder(&hf.model, dtype, device)?;
                Ok((
                    vb,
                    Glm5NextRoutedExperts::ModelOptNvfp4Direct { quant, loader },
                ))
            }
            _ => Ok((
                ckpt.var_builder(&hf.model, dtype, device)?,
                Glm5NextRoutedExperts::ModelOptNvfp4(quant),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_path_parsing() {
        assert_eq!("direct".parse(), Ok(TestLoad::Direct));
        assert_eq!("reference".parse(), Ok(TestLoad::Reference));
        assert!("fast".parse::<TestLoad>().is_err());
        assert_eq!(TestLoad::default(), TestLoad::Direct);
    }
}
