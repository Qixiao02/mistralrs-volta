//! ModelOpt NVFP4 experts split over the intermediate dimension for SM70 tensor parallelism.

use std::sync::Arc;

use candle_core::Result;

use super::{CheckpointExpertLoad, PreQuantizedExperts};
use crate::{distributed::Comm, QuantMethod, QuantizedConfig, Shard, ShardedVarBuilder};

impl CheckpointExpertLoad<'_> {
    /// Per-expert NVFP4 projection with every expert loaded through the same tensor-parallel shard.
    fn nvfp4_projection_sharded(
        &self,
        in_dim: usize,
        out_dim: usize,
        name: &str,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let layers = (0..self.num_experts)
            .map(|expert| {
                let vb = self.experts_vb.pp(expert).pp(name);
                let Some(crate::fp8_config::CheckpointLinearSpec::Nvfp4(spec)) =
                    self.config.resolve_checkpoint(&vb.prefix())?
                else {
                    candle_core::bail!(
                        "tensor-parallel checkpoint experts at `{}` must be NVFP4",
                        vb.prefix()
                    );
                };
                crate::nvfp4::Nvfp4Layer::load(in_dim, out_dim, spec, false, shard, vb)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(crate::nvfp4::Nvfp4Layer::stack(layers)?))
    }
}

impl PreQuantizedExperts {
    /// ModelOpt NVFP4 experts split over the intermediate dimension: gate/up by output rows and down by
    /// input columns, so each rank's down projection yields a partial sum.
    pub fn new_tp_nvfp4(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        quantization_config: &QuantizedConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
    ) -> Result<Self> {
        let experts_vb = vb.pp("experts");
        let loader = CheckpointExpertLoad {
            config: quantization_config,
            experts_vb: &experts_vb,
            num_experts,
        };
        let (rank, world_size) = (comm.rank(), comm.world_size());
        let rows = Shard::Simple {
            dim: 0,
            rank,
            world_size,
        };
        let cols = Shard::Simple {
            dim: 1,
            rank,
            world_size,
        };
        Ok(Self {
            fused_gate_proj: loader.nvfp4_projection_sharded(
                hidden_size,
                moe_intermediate_size,
                "gate_proj",
                rows,
            )?,
            fused_up_proj: loader.nvfp4_projection_sharded(
                hidden_size,
                moe_intermediate_size,
                "up_proj",
                rows,
            )?,
            fused_down_proj: loader.nvfp4_projection_sharded(
                moe_intermediate_size,
                hidden_size,
                "down_proj",
                cols,
            )?,
        })
    }
}
