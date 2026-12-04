//! SM70 W4A16 path of the NVFP4 layer: expert stacks repacked lane-major for the v100 MoE kernels, and their
//! gather forward.

use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;

use super::Nvfp4Layer;
use crate::v100::gemv::{w8_enabled, V100W8Linear};
use crate::v100::nvfp4::{lane_major, pad_to_tile, ExpertTensors};
use crate::{PackedLinear, QuantMethod, QuantMethodConfig, UnquantLinear};

const W8_VEC_HALVES: usize = 8;

/// SM70 runs NVFP4 experts weight-only (W4A16), ignoring any activation calibration, as 1Cat-vLLM does.
pub(super) fn w4a16(device: &Device) -> bool {
    crate::v100::sm70(device)
}

fn dense_w8_eligible(weight: &Tensor) -> bool {
    w8_enabled()
        && crate::v100::sm70(weight.device())
        && weight
            .dims2()
            .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(W8_VEC_HALVES))
}

impl Nvfp4Layer {
    pub(super) fn into_v100_dense(self) -> Result<Arc<dyn QuantMethod>> {
        let weight = self.dequantize_f16()?;
        let bias = self
            .parts
            .bias
            .map(|bias| bias.to_dtype(DType::F16))
            .transpose()?;
        if dense_w8_eligible(&weight) {
            return Ok(Arc::new(V100W8Linear::from_weight(&weight, bias)?));
        }
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
        )?))
    }

    pub(super) fn into_v100_dense_group(self, rows_per_rank: Vec<usize>) -> Result<PackedLinear> {
        let weight = self.dequantize_f16()?;
        if dense_w8_eligible(&weight) {
            let w8 = V100W8Linear::from_weight(&weight, None)?;
            let mut constituents = Vec::with_capacity(rows_per_rank.len());
            let mut offset = 0;
            for &rows in &rows_per_rank {
                constituents.push(Arc::new(w8.narrow_rows(offset, rows)?) as Arc<dyn QuantMethod>);
                offset += rows;
            }
            return Ok(PackedLinear {
                packed: Arc::new(w8),
                constituents,
                rows_per_rank,
            });
        }
        let mut constituents = Vec::with_capacity(rows_per_rank.len());
        let mut offset = 0;
        for &rows in &rows_per_rank {
            constituents.push(Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight.narrow(0, offset, rows)?, None),
            ))?) as Arc<dyn QuantMethod>);
            offset += rows;
        }
        Ok(PackedLinear {
            packed: Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, None),
            ))?),
            constituents,
            rows_per_rank,
        })
    }

    /// Expert stacks on SM70 move to the lane-major layout of the v100 MoE kernels, zero-padded to their tile where
    /// a tensor-parallel shard misses it; only those kernels read them afterwards.
    pub(super) fn into_v100_layout(mut self) -> Result<Self> {
        if self.parts.weight.rank() == 3 && w4a16(self.parts.weight.device()) {
            let padded = pad_to_tile(ExpertTensors {
                weight: self.parts.weight.clone(),
                scales: self.parts.scales.clone(),
                global_scales: self.parts.global_scales.clone(),
                bias: self.parts.bias.clone(),
            })?;
            (self.parts.weight, self.parts.scales) = lane_major(&padded.weight, &padded.scales)?;
            self.parts.global_scales = padded.global_scales;
            self.parts.bias = padded.bias;
            self.v100_lane_major = true;
        }
        Ok(self)
    }

    /// `x: [tokens, routes, k]` through the experts at `indices: [tokens, topk]`, plus their biases.
    pub(super) fn v100_gather_forward(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let output = crate::v100::nvfp4::moe_gather(
            x,
            indices,
            &crate::v100::nvfp4::Experts {
                weight: &self.parts.weight,
                scales: &self.parts.scales,
                global_scales: &self.parts.global_scales,
            },
        )?;
        match &self.parts.bias {
            Some(bias) => output.broadcast_add(
                &bias
                    .index_select(&indices.flatten_all()?, 0)?
                    .reshape(output.shape())?,
            ),
            None => Ok(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::Nvfp4Layer;
    use crate::nvfp4::{Nvfp4ActivationMode, Nvfp4LayerParts};
    use crate::QuantMethod;

    const EXPERTS: usize = 3;
    const BLOCK: usize = 16;

    fn expert(rows: usize, k: usize, dev: &Device) -> Result<Nvfp4Layer> {
        Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::full(0x22u8, (rows, k / 2), &Device::Cpu)?.to_device(dev)?,
            scales: Tensor::ones((rows, k / BLOCK), DType::F8E4M3, &Device::Cpu)?.to_device(dev)?,
            global_scales: Tensor::ones(rows, DType::F32, &Device::Cpu)?.to_device(dev)?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: DType::F16,
        })
    }

    // One rank of Swift at 8-way tensor parallelism: gate and up are [80, hidden], down is [hidden, 80].
    #[test]
    fn tp8_expert_stacks_are_padded_to_the_kernel_tile() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (rows, k, padded_rows, padded_k) in [(80, 256, 96, 256), (256, 80, 256, 96)] {
            let layers = (0..EXPERTS)
                .map(|_| expert(rows, k, &dev))
                .collect::<Result<Vec<_>>>()?;
            let stack = Nvfp4Layer::stack(layers)?;
            let (weight, scales, global) = stack
                .v100_nvfp4_experts()
                .expect("expert stacks are lane-major on SM70");
            assert_eq!(weight.dims(), &[EXPERTS, padded_rows, padded_k / 2]);
            assert_eq!(scales.dims(), &[EXPERTS, padded_rows, padded_k / BLOCK]);
            assert_eq!(global.dims(), &[EXPERTS, padded_rows]);
        }
        Ok(())
    }

    #[test]
    fn dense_nvfp4_quantizes_to_w8_on_sm70() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        const ROWS: usize = 64;
        const K: usize = 256;
        let layer = expert(ROWS, K, &dev)?;
        let w_ref = layer.dequantize_f16()?.to_dtype(DType::F32)?;
        let dense = layer.into_v100_dense()?;
        assert_eq!(
            dense.v100_w8_linear().is_some(),
            crate::v100::gemv::w8_enabled()
        );
        let x = Tensor::randn(0f32, 0.5, (8, K), &dev)?.to_dtype(DType::F16)?;
        let got = dense.forward(&x)?.to_dtype(DType::F32)?;
        let want = x.to_dtype(DType::F32)?.matmul(&w_ref.t()?)?;
        let err = ((got - &want)?.abs()? / (want.abs()? + 1.0)?)?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(err < 5e-2, "dense_nvfp4 W8 max_rel_err={err}");

        let group_layer = expert(ROWS, K, &dev)?;
        let group = group_layer.into_v100_dense_group(vec![40, 24])?;
        assert_eq!(
            group.packed.v100_w8_linear().is_some(),
            crate::v100::gemv::w8_enabled()
        );
        assert_eq!(group.constituents.len(), 2);
        let packed_out = group.packed.forward(&x)?.to_dtype(DType::F32)?;
        let c0 = group.constituents[0].forward(&x)?.to_dtype(DType::F32)?;
        let c1 = group.constituents[1].forward(&x)?.to_dtype(DType::F32)?;
        let cat = Tensor::cat(&[&c0, &c1], 1)?;
        let diff = (packed_out - cat)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            diff < 2e-2,
            "dense_group packed vs constituents diff={diff}"
        );
        Ok(())
    }
}
