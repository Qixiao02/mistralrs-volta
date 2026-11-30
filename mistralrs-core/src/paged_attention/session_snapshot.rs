use std::sync::MutexGuard;

#[cfg(any(test, feature = "v100"))]
use std::any::Any;

#[cfg(any(test, feature = "v100", feature = "host-session-validation"))]
use candle_core::Device;
use candle_core::{Result, Tensor};

use super::{CacheEngine, HostKvSessionSnapshot, KVCacheManager, KvSessionPlan};
use crate::{
    kv_cache::{HybridCache, RecurrentStateSnapshot},
    sequence::{Sequence, SequenceState},
};

#[cfg(any(test, feature = "v100", feature = "host-session-validation"))]
pub(crate) mod qsa;

#[cfg(test)]
mod tests;

#[cfg(feature = "host-session-validation")]
pub(crate) mod validation;

#[cfg(feature = "host-session-validation")]
pub(crate) mod operator_validation;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSessionContext {
    pub sequence_id: usize,
    pub slot_idx: usize,
    pub kv: KvSessionPlan,
}

pub trait HostSessionAuxiliaryState: Send + Sync {
    #[cfg(any(test, feature = "v100"))]
    fn as_any(&self) -> &dyn Any;
    fn bytes(&self) -> usize;
}

pub trait HostSessionAuxiliaryOwner: Send + Sync {
    #[cfg(feature = "host-session-validation")]
    fn host_session_validation_tensors(
        &self,
        _context: &HostSessionContext,
    ) -> Result<Vec<validation::ValidationTensor>> {
        candle_core::bail!("auxiliary owner has no validation instrumentation");
    }

    #[cfg(feature = "host-session-validation")]
    fn host_session_validation_metadata(
        &self,
        _context: &HostSessionContext,
    ) -> Result<serde_json::Value> {
        candle_core::bail!("auxiliary owner has no validation metadata");
    }

    fn capture_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
    ) -> Result<Box<dyn HostSessionAuxiliaryState>>;

    fn validate_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()>;

    fn restore_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()>;
}

pub(crate) struct HostSessionPauseInputs<'a> {
    pub sequence: &'a mut Sequence,
    pub context: HostSessionContext,
    pub kv_cache: &'a CacheEngine,
    pub kv_manager: &'a KVCacheManager,
    pub recurrent: MutexGuard<'a, HybridCache>,
    pub auxiliary: &'a dyn HostSessionAuxiliaryOwner,
}

struct HostSessionSnapshot {
    kv: HostKvSessionSnapshot,
    recurrent: Vec<RecurrentStateSnapshot>,
    auxiliary: Box<dyn HostSessionAuxiliaryState>,
}

// The lease keeps the original RNG, parser, stream buffers, model, and slot map alive and exclusive.
pub struct PausedHostSession<'a> {
    inputs: HostSessionPauseInputs<'a>,
    snapshot: HostSessionSnapshot,
    resumed: bool,
}

#[cfg(any(test, feature = "v100", feature = "host-session-validation"))]
pub(crate) fn host_tensor_copy(tensor: &Tensor) -> Result<Tensor> {
    tensor.detach().force_contiguous()?.to_device(&Device::Cpu)
}

pub(crate) fn tensor_bytes(tensor: &Tensor) -> usize {
    tensor.elem_count() * tensor.dtype().size_in_bytes()
}

pub(crate) fn validate_synchronous_pause(cuda: bool, graphs_enabled: bool) -> Result<()> {
    if cuda && graphs_enabled {
        candle_core::bail!("host session pause requires CUDA graphs disabled at startup; a decode continuation may already have advanced model state");
    }
    Ok(())
}

impl<'a> PausedHostSession<'a> {
    #[cfg(feature = "host-session-validation")]
    pub(crate) fn validation_tensors(&self) -> Result<Vec<validation::ValidationTensor>> {
        validation::collect_validation_tensors(
            &self.inputs.context,
            self.inputs.kv_cache,
            &self.inputs.recurrent,
            self.inputs.auxiliary,
        )
    }

    #[cfg(feature = "host-session-validation")]
    pub(crate) fn validation_cpu_state(&self) -> Result<Vec<u8>> {
        self.inputs
            .sequence
            .host_session_validation_witness()
            .map_err(candle_core::Error::msg)
    }

    #[cfg(feature = "host-session-validation")]
    pub(crate) fn validation_metadata(&self) -> Result<serde_json::Value> {
        self.inputs
            .auxiliary
            .host_session_validation_metadata(&self.inputs.context)
    }

    pub(crate) fn capture(inputs: HostSessionPauseInputs<'a>) -> Result<Self> {
        inputs.sequence.validate_host_session_pause()?;
        Self::validate_context(&inputs)?;
        Self::synchronize(&inputs)?;
        let recurrent = inputs
            .recurrent
            .snapshot_host_recurrent_state(inputs.context.sequence_id, inputs.context.slot_idx)?;
        let kv = inputs.kv_cache.capture_host_session(&inputs.context.kv)?;
        let auxiliary = inputs
            .auxiliary
            .capture_host_session_auxiliary(&inputs.context)?;
        let paused = Self {
            inputs,
            snapshot: HostSessionSnapshot {
                kv,
                recurrent,
                auxiliary,
            },
            resumed: false,
        };
        paused.validate_restore()?;
        Ok(paused)
    }

    fn validate_context(inputs: &HostSessionPauseInputs<'_>) -> Result<()> {
        let context = &inputs.context;
        if context.sequence_id != *inputs.sequence.id()
            || inputs.sequence.recurrent_state_idx() != Some(context.slot_idx)
            || inputs.sequence.num_computed_tokens() != context.kv.computed_tokens
            || inputs.kv_manager.block_size() != context.kv.block_size
            || !inputs
                .kv_manager
                .has_single_session_request(context.sequence_id)
        {
            candle_core::bail!("host session identity or single-stream allocation mismatch");
        }
        let blocks = inputs
            .kv_manager
            .get_block_ids(context.sequence_id)
            .ok_or_else(|| candle_core::Error::msg("host session has no physical KV pages"))?;
        if blocks.get(..context.kv.block_ids.len()) != Some(context.kv.block_ids.as_slice())
            || context
                .kv
                .block_ids
                .contains(&inputs.kv_manager.null_block_id())
        {
            candle_core::bail!("host session physical page lease changed");
        }
        Ok(())
    }

    fn synchronize(inputs: &HostSessionPauseInputs<'_>) -> Result<()> {
        for (key, value) in inputs.kv_cache.get_kv_cache().iter() {
            key.device().synchronize()?;
            value.device().synchronize()?;
        }
        for device in inputs.recurrent.recurrent_devices() {
            device.synchronize()?;
        }
        Ok(())
    }

    fn validate_restore(&self) -> Result<()> {
        self.inputs.sequence.validate_host_session_pause()?;
        Self::validate_context(&self.inputs)?;
        self.inputs
            .kv_cache
            .validate_host_session_restore(&self.inputs.context.kv, &self.snapshot.kv)?;
        self.inputs.recurrent.validate_host_recurrent_state(
            self.inputs.context.sequence_id,
            self.inputs.context.slot_idx,
            &self.snapshot.recurrent,
        )?;
        self.inputs
            .auxiliary
            .validate_host_session_auxiliary(&self.inputs.context, self.snapshot.auxiliary.as_ref())
    }

    pub fn bytes(&self) -> usize {
        self.snapshot.kv.bytes()
            + self
                .snapshot
                .recurrent
                .iter()
                .map(|state| tensor_bytes(&state.conv_state) + tensor_bytes(&state.recurrent_state))
                .sum::<usize>()
            + self.snapshot.auxiliary.bytes()
    }

    pub fn context(&self) -> &HostSessionContext {
        &self.inputs.context
    }

    pub fn resume(mut self) -> Result<()> {
        let restored = (|| {
            self.validate_restore()?;
            self.inputs
                .kv_cache
                .restore_host_session_in_place(&self.inputs.context.kv, &self.snapshot.kv)?;
            self.inputs
                .recurrent
                .restore_host_recurrent_state_in_place(
                    self.inputs.context.sequence_id,
                    self.inputs.context.slot_idx,
                    &self.snapshot.recurrent,
                )?;
            self.inputs.auxiliary.restore_host_session_auxiliary(
                &self.inputs.context,
                self.snapshot.auxiliary.as_ref(),
            )?;
            Self::synchronize(&self.inputs)
        })();
        if restored.is_err() {
            self.inputs.sequence.set_state(SequenceState::Error);
        } else {
            self.resumed = true;
        }
        restored
    }
}

impl Drop for PausedHostSession<'_> {
    fn drop(&mut self) {
        if !self.resumed && self.inputs.sequence.getstate() != SequenceState::Error {
            self.inputs.sequence.set_state(SequenceState::Error);
        }
    }
}
