use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};

use super::{DraftBlock, DsparkModel, HcParams, HcSettings, BLOCK_SIZE};
use crate::{
    models::deepseek41::{hc::hc_pre, rope::RopeFrame},
    v100::dsv41_mhc::{
        hc_boundary, hc_state_split, hc_update, BoundaryArgs, BoundaryKind, HcMixWeights,
        HcNumerics, HcOut, HcTail, HcWorkspace, PreSource, HC_STATE_FLOATS, HC_STREAMS,
    },
};

const METADATA_CACHE_ENV: &str = "MISTRALRS_V100_DSV41_DSPARK_METADATA_CACHE";
const FUSED_HC_ENV: &str = "MISTRALRS_V100_DSV41_DSPARK_FUSED_HC";
const HIDDEN_SLICE: usize = 64;

#[derive(Default)]
pub(super) struct DraftFast {
    pub metadata_cache: bool,
    pub hc: Option<FusedHc>,
}

impl DraftFast {
    pub fn new(
        blocks: &[DraftBlock],
        hidden: usize,
        settings: HcSettings,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let metadata_cache = std::env::var(METADATA_CACHE_ENV).as_deref() == Ok("1");
        let hc = if std::env::var(FUSED_HC_ENV).as_deref() == Ok("1") {
            ensure!(device.is_cuda(), "fused DSpark mHC requires CUDA");
            ensure!(
                settings.streams == HC_STREAMS && hidden.is_multiple_of(HIDDEN_SLICE),
                "fused DSpark mHC requires four streams and aligned hidden size"
            );
            ensure!(
                settings.norm_eps as f32 == eps as f32,
                "fused DSpark mHC requires matching mixer and input normalization epsilon"
            );
            Some(FusedHc::new(
                blocks
                    .iter()
                    .flat_map(|block| [&block.attn_hc, &block.ffn_hc]),
                hidden,
                settings,
                device,
            )?)
        } else {
            None
        };
        Ok(Self { metadata_cache, hc })
    }
}

struct Mixer {
    function: Tensor,
    scale: Tensor,
    base: Tensor,
}

impl Mixer {
    fn new(params: &HcParams, device: &Device) -> candle_core::Result<Self> {
        Ok(Self {
            function: params.fn_.contiguous()?,
            scale: Tensor::from_slice(&params.scale, params.scale.len(), device)?,
            base: params.base.contiguous()?,
        })
    }

    fn weights(&self) -> HcMixWeights<'_> {
        HcMixWeights {
            hc_fn: &self.function,
            scale: &self.scale,
            base: &self.base,
        }
    }
}

pub(super) struct FusedHc {
    workspace: HcWorkspace,
    mixers: Vec<Mixer>,
    state: Tensor,
    input: Tensor,
    coefficients: Tensor,
    numerics: HcNumerics,
}

impl FusedHc {
    fn new<'a>(
        mixers: impl Iterator<Item = &'a HcParams>,
        hidden: usize,
        settings: HcSettings,
        device: &Device,
    ) -> candle_core::Result<Self> {
        Ok(Self {
            workspace: HcWorkspace::new(BLOCK_SIZE, hidden, device)?,
            mixers: mixers
                .map(|mixer| Mixer::new(mixer, device))
                .collect::<candle_core::Result<Vec<_>>>()?,
            state: scratch((BLOCK_SIZE, HC_STATE_FLOATS), DType::F32, device)?,
            input: scratch((BLOCK_SIZE, hidden), DType::F16, device)?,
            coefficients: scratch((BLOCK_SIZE, HC_STATE_FLOATS), DType::F32, device)?,
            numerics: HcNumerics {
                norm_eps: settings.norm_eps as f32,
                hc_eps: settings.eps as f32,
                sinkhorn_iters: settings.sinkhorn_iters as i32,
            },
        })
    }

    fn input(
        &self,
        h: &Tensor,
        out: Option<&Tensor>,
        mixer: usize,
        norm: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let mix = self.mixers[mixer].weights();
        let kind = match out {
            Some(out) => BoundaryKind::Full {
                out: HcOut::F32(out),
                mix,
            },
            None => BoundaryKind::MixOnly {
                pre: PreSource::Identity,
                mix,
            },
        };
        // The kernel reads the predecessor state before its final CTA overwrites the state.
        hc_boundary(
            &BoundaryArgs {
                kind,
                h_prev: h,
                h_new: out.map(|_| h),
                state: &self.state,
                x: &self.input,
                norm_weight: norm,
                numerics: self.numerics,
                tail: HcTail::Auto,
            },
            &self.workspace,
        )?;
        self.input.to_dtype(DType::F32)
    }

    fn finish(&self, h: &Tensor, out: &Tensor) -> candle_core::Result<Tensor> {
        hc_update(h, h, HcOut::F32(out), &self.state, self.numerics)?;
        hc_state_split(&self.state, &self.coefficients, self.numerics)?;
        // Confidence consumes the unnormalized f32 collapse rather than the fused final norm.
        hc_pre(h, &self.coefficients.narrow(1, 0, HC_STREAMS)?)
    }

    pub fn collapse(
        &self,
        model: &DsparkModel,
        h: &Tensor,
        windows: &[Tensor],
        rope: &RopeFrame,
    ) -> candle_core::Result<Tensor> {
        let mut pending = None;
        for (stage, (block, window)) in model.blocks.iter().zip(windows).enumerate() {
            let x = self.input(h, pending.as_ref(), stage * 2, &block.attn_norm)?;
            let partial = block.attn.forward(&x, window, rope, model.eps)?;
            let attention = model.reduce.sum(&partial)?.contiguous()?;
            let x = self.input(h, Some(&attention), stage * 2 + 1, &block.ffn_norm)?;
            pending = Some(model.reduce.sum(&block.moe.forward(&x)?)?.contiguous()?);
        }
        self.finish(h, pending.as_ref().unwrap())
    }
}

fn scratch(
    shape: impl Into<candle_core::Shape>,
    dtype: DType,
    device: &Device,
) -> candle_core::Result<Tensor> {
    // Each scratch tensor is fully written before its first consumer on the model's CUDA stream.
    unsafe { Tensor::empty(shape, dtype, device) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::{
        hc::{hc_mixes, hc_post, identity_pre_mix},
        ops::rms_norm,
    };

    const HIDDEN: usize = 5120;
    const SUBLAYERS: usize = 6;
    const EPS: f64 = 1e-20;
    const RELATIVE_TOLERANCE: f64 = 3e-5;
    const INPUT_TOLERANCE: f32 = 0.004;

    fn pattern(count: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 17 + seed * 31) % 127) as f32 * scale - 63.0 * scale)
            .collect()
    }

    #[test]
    #[ignore = "requires a V100 selected with CUDA_VISIBLE_DEVICES"]
    fn fused_chain_matches_delayed_reference_across_reused_rounds() -> Result<()> {
        let gpu = Device::new_cuda(0)?;
        let cpu = &Device::Cpu;
        let settings = HcSettings {
            streams: HC_STREAMS,
            sinkhorn_iters: 20,
            norm_eps: EPS,
            eps: 1e-6,
        };
        let mixers = (0..SUBLAYERS)
            .map(|stage| {
                HcParams::new(
                    Tensor::from_vec(
                        pattern(HC_STATE_FLOATS * HC_STREAMS * HIDDEN, stage, 0.0003),
                        (HC_STATE_FLOATS, HC_STREAMS * HIDDEN),
                        cpu,
                    )?,
                    Tensor::from_vec(pattern(HC_STATE_FLOATS, stage, 0.01), HC_STATE_FLOATS, cpu)?,
                    &Tensor::from_vec(vec![0.7f32, 0.4, 0.9], 3, cpu)?,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let gpu_mixers = mixers
            .iter()
            .map(|mixer| {
                HcParams::new(
                    mixer.fn_.to_device(&gpu)?,
                    mixer.base.to_device(&gpu)?,
                    &Tensor::from_slice(&mixer.scale, mixer.scale.len(), &gpu)?,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let fused = FusedHc::new(gpu_mixers.iter(), HIDDEN, settings, &gpu)?;
        let norm = Tensor::from_vec(
            pattern(HIDDEN, 5, 0.003)
                .into_iter()
                .map(|value| value + 1.0)
                .collect::<Vec<_>>(),
            HIDDEN,
            cpu,
        )?;
        let gpu_norm = norm.to_device(&gpu)?;
        for round in 0..2 {
            let mut h = Tensor::from_vec(
                pattern(BLOCK_SIZE * HC_STREAMS * HIDDEN, round + 3, 0.02),
                (BLOCK_SIZE, HC_STREAMS, HIDDEN),
                cpu,
            )?;
            let gpu_h = h.to_device(&gpu)?;
            let mut pre = identity_pre_mix(BLOCK_SIZE, HC_STREAMS, cpu)?;
            let mut pending = None;
            for (stage, mixer) in mixers.iter().enumerate() {
                let coefficients = hc_mixes(&h, mixer, settings)?;
                let expected = rms_norm(&hc_pre(&h, &pre)?, &norm, EPS)?
                    .to_dtype(DType::F16)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let actual = fused
                    .input(&gpu_h, pending.as_ref(), stage, &gpu_norm)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!((actual - expected).abs() <= INPUT_TOLERANCE);
                }
                let out = Tensor::from_vec(
                    pattern(BLOCK_SIZE * HIDDEN, stage + 11 + round, 0.07),
                    (BLOCK_SIZE, HIDDEN),
                    cpu,
                )?;
                h = hc_post(&out, &h, &coefficients.post, &coefficients.comb)?;
                pre = coefficients.pre;
                pending = Some(out.to_device(&gpu)?);
            }
            let actual = fused.finish(&gpu_h, pending.as_ref().unwrap())?;
            assert_eq!(actual.dtype(), DType::F32);
            let expected = hc_pre(&h, &pre)?.flatten_all()?.to_vec1::<f32>()?;
            let actual = actual.flatten_all()?.to_vec1::<f32>()?;
            let mut difference = 0.0f64;
            let mut magnitude = 0.0f64;
            for (actual, expected) in actual.iter().zip(expected) {
                difference += (*actual as f64 - expected as f64).powi(2);
                magnitude += (expected as f64).powi(2);
            }
            assert!((difference / magnitude).sqrt() <= RELATIVE_TOLERANCE);
        }
        Ok(())
    }
}
