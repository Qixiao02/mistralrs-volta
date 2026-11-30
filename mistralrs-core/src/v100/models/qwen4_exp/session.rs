use std::{any::Any, sync::atomic::Ordering};

use candle_core::Result;

use super::Qwen4ExpModel;
use crate::paged_attention::session_snapshot::{
    qsa::HostQsaLayerSnapshot, HostSessionAuxiliaryOwner, HostSessionAuxiliaryState,
    HostSessionContext,
};

pub(super) struct Qwen4HostSessionState {
    pub(super) layers: Vec<(usize, HostQsaLayerSnapshot)>,
}

impl HostSessionAuxiliaryState for Qwen4HostSessionState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(|(_, state)| state.bytes()).sum()
    }
}

impl Qwen4ExpModel {
    fn validate_host_session_mtp(&self) -> Result<()> {
        if self.mtp_n_predict.load(Ordering::Relaxed) != 0 {
            candle_core::bail!("Qwen4-Exp host session snapshots do not support active MTP");
        }
        Ok(())
    }
}

impl HostSessionAuxiliaryOwner for Qwen4ExpModel {
    #[cfg(feature = "host-session-validation")]
    fn host_session_validation_tensors(
        &self,
        context: &HostSessionContext,
    ) -> Result<Vec<crate::paged_attention::session_snapshot::validation::ValidationTensor>> {
        self.validate_host_session_mtp()?;
        self.text.host_session_validation_tensors(context)
    }

    #[cfg(feature = "host-session-validation")]
    fn host_session_validation_metadata(
        &self,
        context: &HostSessionContext,
    ) -> Result<serde_json::Value> {
        self.validate_host_session_mtp()?;
        self.text.host_session_validation_metadata(context)
    }

    fn capture_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
    ) -> Result<Box<dyn HostSessionAuxiliaryState>> {
        self.validate_host_session_mtp()?;
        Ok(Box::new(self.text.capture_host_session_auxiliary(context)?))
    }

    fn validate_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()> {
        self.validate_host_session_mtp()?;
        let state = state
            .as_any()
            .downcast_ref::<Qwen4HostSessionState>()
            .ok_or_else(|| {
                candle_core::Error::msg("foreign Qwen4-Exp host session auxiliary state")
            })?;
        self.text.validate_host_session_auxiliary(context, state)
    }

    fn restore_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()> {
        self.validate_host_session_mtp()?;
        let state = state
            .as_any()
            .downcast_ref::<Qwen4HostSessionState>()
            .ok_or_else(|| {
                candle_core::Error::msg("foreign Qwen4-Exp host session auxiliary state")
            })?;
        self.text.restore_host_session_auxiliary(context, state)
    }
}
