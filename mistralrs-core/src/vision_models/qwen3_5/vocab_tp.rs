//! Vocabulary-parallel LM head of the dense Qwen3.5 text model under V100 tensor parallelism: every rank holds a vocab
//! shard of the head and the logits are gathered, instead of every rank reading the whole head each step.

#[cfg(any(all(feature = "v100", feature = "nccl"), test))]
use candle_core::DType;

#[cfg(all(feature = "v100", feature = "nccl"))]
use std::sync::Arc;

#[cfg(all(feature = "v100", feature = "nccl"))]
use candle_core::Device;
#[cfg(all(feature = "v100", feature = "nccl"))]
use mistralrs_quant::{ColumnParallelLayer, QuantMethod, Shard, ShardedVarBuilder};

#[cfg(all(feature = "v100", feature = "nccl"))]
use super::config::TextConfig;

/// Set to `1` to shard the untied head; off by default because DFlash drafting needs the full head on every rank.
pub(super) const ENABLE_ENV: &str = "MISTRALRS_V100_QWEN35_DENSE_VOCAB_TP";
/// Logits are `[batch, rows, vocab]`.
#[cfg(all(feature = "v100", feature = "nccl"))]
pub(super) const LOGITS_VOCAB_DIM: usize = 2;
#[cfg(all(feature = "v100", feature = "nccl"))]
const SM70: (i32, i32) = (7, 0);

/// Everything that decides whether the head shards over the vocabulary.
#[cfg(any(all(feature = "v100", feature = "nccl"), test))]
pub(super) struct HeadQualification {
    pub(super) enabled: bool,
    pub(super) sm70: bool,
    pub(super) dtype: DType,
    pub(super) world_size: usize,
    pub(super) loading_isq: bool,
    pub(super) lora: bool,
    pub(super) tied: bool,
    /// The MTP proposer applies the head to its own hidden states and needs every logit locally.
    pub(super) mtp: bool,
}

#[cfg(any(all(feature = "v100", feature = "nccl"), test))]
impl HeadQualification {
    pub(super) fn vocab_parallel(&self, vocab_size: usize) -> bool {
        self.enabled
            && self.sm70
            && self.dtype == DType::F16
            && self.world_size > 1
            && !self.loading_isq
            && !self.lora
            && !self.tied
            && !self.mtp
            && vocab_size.is_multiple_of(self.world_size)
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::v100::enabled() && std::env::var(ENABLE_ENV).as_deref() == Ok("1"))
}

#[cfg(all(feature = "v100", feature = "nccl"))]
pub(super) fn qualify(
    vb: &ShardedVarBuilder,
    comm: &Arc<mistralrs_quant::Comm>,
    loading_isq: bool,
    tied: bool,
    mtp: bool,
) -> HeadQualification {
    use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;

    let sm70 = if let Device::Cuda(device) = vb.device() {
        let stream = device.cuda_stream();
        let context = stream.context();
        let major =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        matches!((major, minor), (Ok(major), Ok(minor)) if (major, minor) == SM70)
    } else {
        false
    };
    HeadQualification {
        enabled: enabled() && matches!(comm.as_ref(), mistralrs_quant::Comm::Nccl(_)),
        sm70,
        dtype: vb.dtype(),
        world_size: comm.world_size(),
        loading_isq: loading_isq || mistralrs_quant::get_immediate_isq().is_some(),
        lora: vb.lora_registry().is_some(),
        tied,
        mtp,
    }
}

/// This rank's rows of the head, `[vocab / world, hidden]`.
#[cfg(all(feature = "v100", feature = "nccl"))]
pub(super) fn load_vocab_shard(
    cfg: &TextConfig,
    vb: ShardedVarBuilder,
    comm: &Arc<mistralrs_quant::Comm>,
) -> candle_core::Result<Arc<dyn QuantMethod>> {
    ColumnParallelLayer::new_with_shard(
        cfg.hidden_size,
        cfg.vocab_size,
        &cfg.quantization_config,
        false,
        comm,
        Shard::Simple {
            dim: 0,
            rank: comm.rank(),
            world_size: comm.world_size(),
        },
        vb,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eligible() -> HeadQualification {
        HeadQualification {
            enabled: true,
            sm70: true,
            dtype: DType::F16,
            world_size: 4,
            loading_isq: false,
            lora: false,
            tied: false,
            mtp: false,
        }
    }

    #[test]
    fn the_head_shards_only_for_untied_f16_nccl_groups_without_isq_lora_or_mtp() {
        const VOCAB: usize = 248_320;
        assert!(eligible().vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            enabled: false,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            sm70: false,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            dtype: DType::BF16,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            world_size: 1,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            loading_isq: true,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            lora: true,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            tied: true,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!HeadQualification {
            mtp: true,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
        assert!(!eligible().vocab_parallel(VOCAB + 1));
        assert!(HeadQualification {
            world_size: 2,
            ..eligible()
        }
        .vocab_parallel(VOCAB));
    }
}
