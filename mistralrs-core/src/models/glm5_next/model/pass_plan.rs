//! The model's side of pass planning: the pass budget its ranks agreed on, the policy its caches cut prompts by,
//! where the ids of a pass are built, and the probe of its prefill passes.

use std::ops::Range;

use candle_core::{Device, Result};

use super::{Glm5NextCache, Glm5NextModel, PREFILL_CHUNK_ROWS};
use crate::models::glm5_next::{
    chunk_policy::{ChunkPlanner, ChunkPolicy, PassBudget, PassCost, PassDims, ROW_TIERS},
    config::{Glm5NextConfig, Glm5NextTpPlan},
    mla::probe::{MlaMark, MlaPass, MlaPhase, MlaProbe},
    pass_route::{PassKind, STAGED_MAX_ROWS},
    prefill_probe::{PassProbe, PassShape, Phase, PROBE_TARGET},
    stage::Glm5NextStageIn,
    tuning::{glm5_next_tuning, PrefillProbe},
};

const _: () = assert!(ROW_TIERS[0] == PREFILL_CHUNK_ROWS);
const _: () = assert!(STAGED_MAX_ROWS == PREFILL_CHUNK_ROWS);

/// The probe of a stage whose process declared `probe=on`: on the compute stream of a CUDA device, else on the host
/// clock.
pub(super) fn stage_probe(
    layers: &Range<usize>,
    rank: usize,
    device: &Device,
) -> Option<PassProbe> {
    if glm5_next_tuning().probe == PrefillProbe::Off {
        return None;
    }
    #[cfg(feature = "v100")]
    if device.is_cuda() {
        return Some(PassProbe::on_device(layers.clone(), rank, device));
    }
    let _ = device;
    Some(PassProbe::on_host(layers.clone(), rank))
}

// The MLA layer's marks split its block of the open pass; its pass gives the steps the rows were scored in.
impl MlaProbe for PassProbe {
    fn pass(&self, pass: MlaPass) {
        self.mla_steps(u32::try_from(pass.steps).unwrap_or(u32::MAX));
    }

    fn mark(&self, mark: MlaMark) {
        PassProbe::mark(
            self,
            match mark.phase {
                MlaPhase::Finish => Phase::MlaFinish,
                MlaPhase::Index(_) => Phase::MlaIndex,
                MlaPhase::Attention => Phase::MlaAttend,
                MlaPhase::Output => Phase::MlaOutput,
            },
        );
    }
}

/// Marks `phase` in the pass `probe` has open; nothing without a probe.
#[inline]
pub(super) fn mark(probe: Option<&PassProbe>, phase: Phase) {
    if let Some(probe) = probe {
        probe.mark(phase);
    }
}

/// The planner of a model of this shape under the switches declared for the process.
pub(super) fn chunk_planner(cfg: &Glm5NextConfig, tp: &Glm5NextTpPlan) -> ChunkPlanner {
    let tuning = glm5_next_tuning();
    let dims = PassDims {
        hidden: cfg.hidden_size,
        streams: cfg.mhc_expansion_rate,
        routes: cfg.num_experts_per_tok,
        experts: cfg.n_routed_experts,
        routed_inner: tp.local_routed_expert_intermediate_size,
    };
    ChunkPlanner::new(tuning.chunk_rows, PassCost::new(dims, tuning.moe_prefill))
}

impl Glm5NextCache {
    /// Replaces what bounds this cache's prefill passes. Every rank of every stage must set the same policy.
    pub fn set_chunk_policy(&mut self, policy: ChunkPolicy) {
        self.chunk = policy;
    }

    pub fn chunk_policy(&self) -> ChunkPolicy {
        self.chunk
    }
}

impl Glm5NextModel {
    /// Declares the bytes every rank of every stage agreed to leave a prefill pass; caches built later follow it.
    pub fn declare_pass_budget(&self, budget: PassBudget) -> Result<()> {
        self.chunk.declare(budget).map_err(|rejected| {
            candle_core::Error::Msg(format!(
                "GLM5-Next pass budget {rejected:?} differs from the one already declared"
            ))
        })
    }

    /// The policy of a cache whose caller agreed on `budget` for that cache alone.
    pub fn chunk_policy_for(&self, budget: PassBudget) -> ChunkPolicy {
        self.chunk.policy_for(budget)
    }

    /// Where the ids of a pass of `rows` rows belong: the host when this stage's embedding collects their rows there,
    /// else the model's device. A pass runs with ids on either; the place only decides how its rows are read.
    pub fn token_device(&self, kind: PassKind, rows: usize) -> Device {
        #[cfg(feature = "v100")]
        if let Some(super::Glm5NextEmbedding::Host(embed)) = &self.embed_tokens {
            if embed.route(kind, rows) == crate::models::glm5_next::pass_route::EmbedRoute::Staged {
                return Device::Cpu;
            }
        }
        let _ = (kind, rows);
        self.device.clone()
    }

    /// The probe of this stage's prefill passes, when the process declared one.
    pub fn probe(&self) -> Option<&PassProbe> {
        self.probe.as_deref()
    }

    // Opens a probed pass for an input of more than one token a sequence, and logs the passes the device finished
    // meanwhile. A single-token step may be captured into a graph, where nothing can be stamped: it only ends the
    // open pass.
    pub(super) fn probe_pass(
        &self,
        input: &Glm5NextStageIn<'_>,
        past: usize,
    ) -> Option<&PassProbe> {
        let probe = self.probe.as_deref()?;
        let (Glm5NextStageIn::Ids(tensor)
        | Glm5NextStageIn::Embeds(tensor)
        | Glm5NextStageIn::Streams(tensor)) = input;
        let (batch, tokens) = match tensor.dims() {
            &[tokens] => (1, tokens),
            &[batch, tokens, ..] => (batch, tokens),
            _ => (0, 0),
        };
        if tokens < 2 {
            probe.close();
            return None;
        }
        probe.resolve_ready(|sample| tracing::info!(target: PROBE_TARGET, "{}", sample.line()));
        probe.begin(PassShape {
            rows: batch * tokens,
            batch,
            past,
        });
        Some(probe)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;
    use crate::models::glm5_next::{
        chunk_policy::MIN_ROWS,
        config::{Glm5NextKvFormat, Glm5NextLayerType},
        model::{
            prefill_chunk_rows_for,
            tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        },
        tuning::{ChunkRows, MoePrefill},
    };

    const CACHE_TOKENS: usize = 300_000;
    const ROOMY_MIB: usize = 1 << 20;
    const PROBED_BATCH: usize = 2;
    const PROBED_TOKENS: usize = 5;

    // The KDA + dense layer and the MLA + routed layer of the tiny model: a mark behind the embedding and the first
    // collapse, then attention, boundary, FFN, boundary of each layer.
    #[test]
    fn a_probed_pass_marks_every_phase_and_changes_no_bit() -> Result<()> {
        let (mut plain, mut probed) = (tiny_model()?, tiny_model()?);
        plain.probe = None;
        probed.probe = Some(std::sync::Arc::new(PassProbe::on_host(0..2, 0)));
        let ids: Vec<u32> = (0..PROBED_BATCH * PROBED_TOKENS)
            .map(|i| i as u32 % 32)
            .collect();
        let ids = candle_core::Tensor::from_vec(ids, (PROBED_BATCH, PROBED_TOKENS), &Device::Cpu)?;
        let step = ids.narrow(1, 0, 1)?;
        let bits = |t: &candle_core::Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let (mut plain_cache, mut probed_cache) = (plain.new_cache()?, probed.new_cache()?);
        assert_eq!(
            bits(&probed.forward(&ids, &mut probed_cache)?)?,
            bits(&plain.forward(&ids, &mut plain_cache)?)?
        );
        // A single-token step ends the open pass and opens none: the marks of a driver around it belong to no pass.
        assert_eq!(
            bits(&probed.forward(&step, &mut probed_cache)?)?,
            bits(&plain.forward(&step, &mut plain_cache)?)?
        );
        let probe = probed.probe().expect("set above");
        probe.mark(Phase::Send);
        let samples = probe.drain().map_err(candle_core::Error::msg)?;
        assert_eq!(samples.len(), 1);
        let sample = &samples[0];
        assert_eq!(
            sample.shape,
            PassShape {
                rows: PROBED_BATCH * PROBED_TOKENS,
                batch: PROBED_BATCH,
                past: 0
            }
        );
        let marks = |phase: Phase| sample.phase(phase).marks;
        assert_eq!(marks(Phase::Embed), 1);
        assert_eq!(marks(Phase::Mix), 5);
        assert_eq!((marks(Phase::Kda), marks(Phase::Dense)), (1, 1));
        assert_eq!((marks(Phase::Mla), marks(Phase::Moe)), (1, 1));
        assert_eq!(marks(Phase::Send), 0);
        assert!(plain.probe().is_none());
        assert!(plain
            .token_device(PassKind::Prefill, PREFILL_CHUNK_ROWS)
            .is_cpu());
        Ok(())
    }

    fn tiny_model() -> Result<Glm5NextModel> {
        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Uniform)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        Glm5NextModel::new(&cfg, vb, &tiny_comm(&dev)?, DType::F32)
    }

    #[test]
    fn a_cache_keeps_the_cache_token_rule_until_a_budget_is_set() -> Result<()> {
        let model = tiny_model()?;
        let format = Glm5NextKvFormat::F16;
        let mut cache = model.new_stage_cache(CACHE_TOKENS, format)?;
        assert_eq!(cache.chunk_policy(), ChunkPolicy::Legacy);
        for batch in [1, 4] {
            assert_eq!(
                cache.chunk_rows(batch),
                prefill_chunk_rows_for(false, format, batch, CACHE_TOKENS)
            );
        }
        cache.set_chunk_policy(ChunkPolicy::Memory(2048));
        assert_eq!((cache.chunk_rows(1), cache.chunk_rows(4)), (2048, 2048));
        assert_eq!(cache.clone().chunk_policy(), ChunkPolicy::Memory(2048));
        Ok(())
    }

    #[test]
    fn caches_built_after_the_declaration_follow_the_budget() -> Result<()> {
        let mut model = tiny_model()?;
        let cost = *model.chunk.cost();
        model.chunk = ChunkPlanner::new(ChunkRows::Memory, cost);
        let before = model.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::I8G64)?;
        assert_eq!(before.chunk_policy(), ChunkPolicy::Legacy);
        model.declare_pass_budget(PassBudget::for_server(ROOMY_MIB))?;
        model.declare_pass_budget(PassBudget::for_server(ROOMY_MIB))?;
        assert!(model
            .declare_pass_budget(PassBudget::for_server(0))
            .is_err());
        let after = model.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::I8G64)?;
        assert_eq!(
            after.chunk_policy(),
            ChunkPolicy::Memory(PREFILL_CHUNK_ROWS)
        );
        assert_eq!(after.chunk_rows(4), PREFILL_CHUNK_ROWS);
        assert_eq!(
            model.chunk_policy_for(PassBudget::for_server(0)),
            ChunkPolicy::Memory(MIN_ROWS)
        );

        model.chunk = ChunkPlanner::new(ChunkRows::Legacy, cost);
        model.declare_pass_budget(PassBudget::for_server(ROOMY_MIB))?;
        let legacy = model.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::I8G64)?;
        assert_eq!(legacy.chunk_policy(), ChunkPolicy::Legacy);
        Ok(())
    }

    #[test]
    fn the_planner_costs_the_tiny_model_by_its_own_shape() -> Result<()> {
        let model = tiny_model()?;
        let dims = PassDims {
            hidden: 8,
            streams: 4,
            routes: 2,
            experts: 8,
            routed_inner: 4,
        };
        // 8-wide rows are no lane-major tile, so the fused switch is costed as the grouped gathers.
        assert_eq!(
            model.chunk.cost().bytes(1024),
            PassCost::new(dims, MoePrefill::Grouped).bytes(1024)
        );
        Ok(())
    }
}
