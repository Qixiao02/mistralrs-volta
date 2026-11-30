//! A layer's forward with the prefill probe marked where the attention, each mHC boundary and the FFN end.

use candle_core::{DType, Result, Tensor};

use super::{
    Glm5NextAttnBlock, Glm5NextDecoderLayer, Glm5NextFfnBlock, Glm5NextLayerCache,
    Glm5NextLayerEntry,
};
use crate::models::glm5_next::{
    hc::Glm5NextBoundaryTarget,
    prefill_probe::{PassProbe, Phase},
};

/// A layer that reports the phases of its forward to a probe.
pub struct ProbedLayer<'a> {
    layer: &'a Glm5NextDecoderLayer,
    probe: &'a PassProbe,
}

impl Glm5NextDecoderLayer {
    pub fn probed<'a>(&'a self, probe: &'a PassProbe) -> ProbedLayer<'a> {
        ProbedLayer { layer: self, probe }
    }
}

impl ProbedLayer<'_> {
    /// [`Glm5NextDecoderLayer::forward_entered`]: the same calls in the same order, with a mark behind each.
    pub fn forward_entered(
        &self,
        streams: &Tensor,
        entry: Glm5NextLayerEntry,
        cache: &mut Glm5NextLayerCache,
        act_dtype: DType,
        next: Option<&Glm5NextDecoderLayer>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        let layer = self.layer;
        let attn_out = layer.attn.forward(&entry.x, cache)?;
        self.probe.mark(match layer.attn {
            Glm5NextAttnBlock::Kda(_) => Phase::Kda,
            Glm5NextAttnBlock::Mla(_) => Phase::Mla,
        });
        let (streams_mid, ffn_in, ffn_state) = layer.hc_attn.combine_and_pre_collapse(
            streams,
            &attn_out,
            &entry.state,
            Glm5NextBoundaryTarget {
                next_hc: &layer.hc_ffn,
                next_norm_weight: &layer.post_attention_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        self.probe.mark(Phase::Mix);
        let ffn_out = layer.ffn.forward(&ffn_in)?;
        self.probe.mark(match layer.ffn {
            Glm5NextFfnBlock::Dense(_) => Phase::Dense,
            Glm5NextFfnBlock::Moe(_) | Glm5NextFfnBlock::MoeNvfp4(_) => Phase::Moe,
        });
        let Some(next) = next else {
            let streams = layer.hc_ffn.combine(&streams_mid, &ffn_out, &ffn_state)?;
            self.probe.mark(Phase::Mix);
            return Ok((streams, None));
        };
        let (streams, x, state) = layer.hc_ffn.combine_and_pre_collapse(
            &streams_mid,
            &ffn_out,
            &ffn_state,
            Glm5NextBoundaryTarget {
                next_hc: &next.hc_attn,
                next_norm_weight: &next.input_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        self.probe.mark(Phase::Mix);
        Ok((streams, Some(Glm5NextLayerEntry { x, state })))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::models::glm5_next::{
        config::Glm5NextLayerType,
        model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        prefill_probe::PassShape,
    };

    const TOKENS: usize = 5;
    const BATCH: usize = 2;

    // Layer 0 is KDA with a dense MLP, layer 1 MLA with routed experts.
    #[test]
    fn the_probed_forward_gives_the_same_bits_and_marks_every_phase() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let comm = tiny_comm(&dev)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let layers = (0..cfg.num_hidden_layers)
            .map(|idx| {
                Glm5NextDecoderLayer::load(vb.pp("model").pp("layers").pp(idx), &cfg, idx, &comm)
            })
            .collect::<Result<Vec<_>>>()?;
        let streams = Tensor::randn(0f32, 1.0, (BATCH, TOKENS, 4, cfg.hidden_size), &dev)?;
        let probe = PassProbe::on_host(0..cfg.num_hidden_layers, 0);
        for (idx, layer) in layers.iter().enumerate() {
            let next = layers.get(idx + 1);
            let kind = cfg.layer_type(idx);
            let mut plain_cache = Glm5NextLayerCache::new(kind, None, Default::default());
            let mut probed_cache = Glm5NextLayerCache::new(kind, None, Default::default());
            let (want, want_entry) = layer.forward_entered(
                &streams,
                layer.enter(&streams, DType::F32)?,
                &mut plain_cache,
                DType::F32,
                next,
            )?;
            probe.begin(PassShape {
                rows: BATCH * TOKENS,
                batch: BATCH,
                past: 0,
            });
            let (got, got_entry) = layer.probed(&probe).forward_entered(
                &streams,
                layer.enter(&streams, DType::F32)?,
                &mut probed_cache,
                DType::F32,
                next,
            )?;
            let bits = |t: &Tensor| -> Result<Vec<u32>> {
                Ok(t.flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            assert_eq!(bits(&got)?, bits(&want)?, "layer {idx} streams");
            assert_eq!(got_entry.is_some(), want_entry.is_some());
            if let (Some(got), Some(want)) = (got_entry, want_entry) {
                assert_eq!(bits(&got.x)?, bits(&want.x)?, "layer {idx} entry");
            }
            let sample = probe.drain().map_err(candle_core::Error::msg)?.remove(0);
            let marks = |phase: Phase| sample.phase(phase).marks;
            assert_eq!(marks(Phase::Mix), 2, "layer {idx}");
            let (attn, ffn) = if idx == 0 {
                (Phase::Kda, Phase::Dense)
            } else {
                (Phase::Mla, Phase::Moe)
            };
            assert_eq!((marks(attn), marks(ffn)), (1, 1), "layer {idx}");
            let total: u32 = sample.phases.iter().map(|phase| phase.marks).sum();
            assert_eq!(total, 4, "layer {idx}");
        }
        Ok(())
    }
}
