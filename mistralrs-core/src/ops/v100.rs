//! SM70 helpers on the shared ops: merged projections built straight from an already concatenated weight.

use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};

use super::MergedDenseProjection;

const W8_VEC_HALVES: usize = 8;

impl MergedDenseProjection {
    /// Merged projection over `weight`, quantized online to per-channel `W8A16` on SM70 when enabled;
    /// constituents are row views of the merged weight.
    pub(crate) fn from_weight(weight: Tensor, output_dims: Vec<usize>) -> Result<Self> {
        let can_w8 = mistralrs_quant::v100_w8_enabled()
            && mistralrs_quant::v100_sm70(weight.device())
            && matches!(weight.dtype(), DType::F16 | DType::BF16)
            && weight
                .dims2()
                .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(W8_VEC_HALVES));
        if can_w8 {
            let w8 = mistralrs_quant::V100W8Linear::from_weight(&weight, None)?;
            let mut offset = 0;
            let mut originals = Vec::with_capacity(output_dims.len());
            for &rows in &output_dims {
                originals.push(Arc::new(w8.narrow_rows(offset, rows)?)
                    as Arc<dyn mistralrs_quant::QuantMethod>);
                offset += rows;
            }
            return Ok(Self {
                proj: Arc::new(w8),
                originals,
                output_dims,
            });
        }

        let linear = |w: Tensor| -> Result<Arc<dyn mistralrs_quant::QuantMethod>> {
            Ok(Arc::new(
                <mistralrs_quant::UnquantLinear as mistralrs_quant::QuantMethod>::new(
                    mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                        w, None,
                    )),
                )?,
            ))
        };
        let mut offset = 0;
        let mut originals = Vec::with_capacity(output_dims.len());
        for &rows in &output_dims {
            originals.push(linear(weight.narrow(0, offset, rows)?)?);
            offset += rows;
        }
        Ok(Self {
            proj: linear(weight)?,
            originals,
            output_dims,
        })
    }

    pub(crate) fn constituent(&self, index: usize) -> Arc<dyn mistralrs_quant::QuantMethod> {
        self.originals[index].clone()
    }

    /// [`Self::forward`] with row blocks cut at `dims`, returning contiguous tensors on SM70 decode/verify batches.
    pub(crate) fn forward_split(&self, xs: &Tensor, dims: &[usize]) -> Result<Vec<Tensor>> {
        if !self
            .originals
            .iter()
            .any(|proj| proj.is_dynamic_lora_active())
        {
            if let Some(w8) = self.proj.v100_w8_linear() {
                if let Some(parts) = w8.forward_split_w8(xs, dims)? {
                    return Ok(parts);
                }
            }
            if let Some((weight, bias)) = self.proj.unquant_weight_bias() {
                if let Some(parts) =
                    mistralrs_quant::v100_dense_gemv_split(xs, &weight, bias.as_ref(), dims)?
                {
                    return Ok(parts);
                }
            }
        }
        let packed = match self.forward_packed(xs)? {
            Some(packed) => packed,
            None => {
                let outputs = self
                    .originals
                    .iter()
                    .map(|proj| proj.forward(xs))
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&outputs, D::Minus1)?
            }
        };
        let mut parts = Vec::with_capacity(dims.len());
        let mut offset = 0;
        for &dim in dims {
            parts.push(packed.narrow(D::Minus1, offset, dim)?);
            offset += dim;
        }
        Ok(parts)
    }
}
