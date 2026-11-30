//! Softmax top-k MoE routing for f16 logits on SM70; the kernel is `v100_router_topk.cuh` in `mistralrs-quant`.

use candle_core::{Result, Tensor};

use crate::ops::{
    MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig, TopKOutput,
};

/// [`softmax_topk`] for a plain softmax router (no selection bias, expert scale, logit clip or weight floor);
/// `None` for any other router or when the kernel doesn't apply.
pub(crate) fn router_topk(
    logits: &Tensor,
    config: &MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<Option<TopKOutput>> {
    if selection_bias.is_some()
        || expert_scale.is_some()
        || config.logit_clip.is_some()
        || config.norm_min != 0.0
        || !matches!(config.score_function, MoeRouterScoreFunction::Softmax)
        || !matches!(config.selected_weight, MoeRouterSelectedWeight::Score)
    {
        return Ok(None);
    }
    softmax_topk(
        logits,
        config.top_k,
        config.renormalize,
        config.output_scale,
    )
}

/// Top-k experts by softmax score and their weights (`renormalize`d over the selection), or `None` when the
/// logits are not f16 on an SM70 device or the shape is out of the kernel's range.
fn softmax_topk(
    logits: &Tensor,
    top_k: usize,
    renormalize: bool,
    output_scale: f32,
) -> Result<Option<TopKOutput>> {
    Ok(
        mistralrs_quant::v100_router_topk_softmax(logits, top_k, renormalize, output_scale)?
            .map(|(values, indices)| TopKOutput { values, indices }),
    )
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::softmax_topk;
    use crate::ops::{MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig};

    const EXPERTS: usize = 512;
    const TOP_K: usize = 10;
    const ROWS: usize = 5;

    #[test]
    fn router_topk_matches_generic_router() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let logits = Tensor::randn(0f32, 2.0, (ROWS, EXPERTS), &device)?.to_dtype(DType::F16)?;
        for renormalize in [true, false] {
            let config = MoeRouterTopKConfig {
                top_k: TOP_K,
                score_function: MoeRouterScoreFunction::Softmax,
                selected_weight: MoeRouterSelectedWeight::Score,
                renormalize,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            };
            let want = crate::ops::cuda_moe_router_topk(&logits, config, None, None)?;
            let got = softmax_topk(&logits, TOP_K, renormalize, 1.0)?.expect("supported");
            assert_eq!(
                got.indices.to_vec2::<u32>()?,
                want.indices.to_vec2::<u32>()?,
                "renormalize={renormalize}"
            );
            let diff = (got.values - want.values)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-5, "renormalize={renormalize}: {diff}");
        }
        Ok(())
    }
}
