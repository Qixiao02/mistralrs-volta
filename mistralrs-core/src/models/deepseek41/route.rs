//! Expert routing: scores, biased selection, unbiased normalized weights. Runs on the host in f32
//! so that every rank picks the same experts.

use candle_core::{DType, Device, Result, Tensor};

use super::config::ScoreFunc;

const SOFTPLUS_LINEAR_FROM: f32 = 20.0;
const NORM_EPS: f32 = 1e-20;

#[derive(Debug, Clone, Copy)]
pub struct RouteSettings {
    pub experts: usize,
    pub topk: usize,
    pub score_func: ScoreFunc,
    pub norm_topk: bool,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// `[tokens, topk]`, best first.
    pub ids: Vec<u32>,
    /// Unbiased scores of the chosen experts, normalized and scaled.
    pub weights: Vec<f32>,
}

pub struct RouteReplay {
    pub ids: Tensor,
    pub weights: Tensor,
}

impl RouteReplay {
    pub fn rows(&self, start: usize, tokens: usize) -> Result<(Tensor, Tensor)> {
        Ok((
            self.ids.narrow(0, start, tokens)?.contiguous()?,
            self.weights.narrow(0, start, tokens)?.contiguous()?,
        ))
    }
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_LINEAR_FROM {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn scores_of(logits: &[f32], func: ScoreFunc, scores: &mut [f32]) {
    match func {
        ScoreFunc::SqrtSoftplus => {
            for (score, &logit) in scores.iter_mut().zip(logits) {
                *score = softplus(logit).sqrt();
            }
        }
        ScoreFunc::Sigmoid => {
            for (score, &logit) in scores.iter_mut().zip(logits) {
                *score = 1.0 / (1.0 + (-logit).exp());
            }
        }
        ScoreFunc::Softmax => {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for (score, &logit) in scores.iter_mut().zip(logits) {
                *score = (logit - max).exp();
                sum += *score;
            }
            for score in scores.iter_mut() {
                *score /= sum;
            }
        }
    }
}

#[cfg(test)]
pub(super) fn selection_scores(logits: &[f32], bias: &[f32], settings: RouteSettings) -> Vec<f32> {
    let mut out = vec![0.0; logits.len()];
    for (row, scores) in logits
        .chunks_exact(settings.experts)
        .zip(out.chunks_exact_mut(settings.experts))
    {
        scores_of(row, settings.score_func, scores);
        for (score, offset) in scores.iter_mut().zip(bias) {
            *score += offset;
        }
    }
    out
}

/// `logits` is `[tokens, experts]`; `bias` steers the selection only.
pub fn route(logits: &[f32], bias: &[f32], settings: RouteSettings) -> Routing {
    let RouteSettings {
        experts,
        topk,
        score_func,
        norm_topk,
        scale,
    } = settings;
    let tokens = logits.len() / experts;
    let mut ids = Vec::with_capacity(tokens * topk);
    let mut weights = Vec::with_capacity(tokens * topk);
    let mut scores = vec![0f32; experts];
    let mut chosen = vec![false; experts];
    for row in logits.chunks_exact(experts) {
        scores_of(row, score_func, &mut scores);
        chosen.fill(false);
        let start = weights.len();
        for _ in 0..topk {
            let mut best = usize::MAX;
            let mut best_value = f32::NEG_INFINITY;
            for expert in 0..experts {
                let value = scores[expert] + bias[expert];
                if !chosen[expert] && (best == usize::MAX || value > best_value) {
                    best = expert;
                    best_value = value;
                }
            }
            chosen[best] = true;
            ids.push(best as u32);
            weights.push(scores[best]);
        }
        let row_weights = &mut weights[start..];
        if norm_topk && topk > 1 {
            let sum = row_weights.iter().sum::<f32>() + NORM_EPS;
            for weight in row_weights.iter_mut() {
                *weight /= sum;
            }
        }
        for weight in row_weights.iter_mut() {
            *weight *= scale;
        }
    }
    Routing { ids, weights }
}

/// Routes `logits` (`[tokens, experts]`) and returns `(ids u32, weights f32)` of shape `[tokens, topk]`
/// on the device of the logits.
pub fn route_tensor(
    logits: &Tensor,
    bias: &[f32],
    settings: RouteSettings,
) -> Result<(Tensor, Tensor)> {
    let tokens = logits.dim(0)?;
    let values = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let routing = route(&values, bias, settings);
    let shape = (tokens, settings.topk);
    Ok((
        Tensor::from_vec(routing.ids, shape, logits.device())?,
        Tensor::from_vec(routing.weights, shape, logits.device())?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(experts: usize, topk: usize) -> RouteSettings {
        RouteSettings {
            experts,
            topk,
            score_func: ScoreFunc::SqrtSoftplus,
            norm_topk: true,
            scale: 1.5,
        }
    }

    #[test]
    fn softplus_switches_to_the_identity_above_the_threshold() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        assert_eq!(softplus(25.0), 25.0);
        assert!((softplus(-30.0) - 9.357623e-14).abs() < 1e-18);
    }

    #[test]
    fn the_bias_picks_experts_but_the_weights_stay_unbiased() {
        let logits = [0.0f32, 1.0, 2.0, 3.0];
        let bias = [10.0f32, 0.0, 0.0, 0.0];
        let routing = route(&logits, &bias, settings(4, 2));
        assert_eq!(routing.ids, [0, 3]);
        let scores: Vec<f32> = logits.iter().map(|&l| softplus(l).sqrt()).collect();
        let sum = scores[0] + scores[3];
        assert!((routing.weights[0] - 1.5 * scores[0] / sum).abs() < 1e-6);
        assert!((routing.weights[1] - 1.5 * scores[3] / sum).abs() < 1e-6);
        assert!((routing.weights.iter().sum::<f32>() - 1.5).abs() < 1e-5);
    }

    #[test]
    fn ties_go_to_the_lower_expert_and_rows_are_independent() {
        let logits = [1.0f32, 1.0, 1.0, 1.0, 5.0, 0.0, 5.0, 0.0];
        let routing = route(&logits, &[0.0; 4], settings(4, 2));
        assert_eq!(routing.ids, [0, 1, 0, 2]);
    }

    #[test]
    fn single_expert_rows_skip_the_normalization() {
        let routing = route(
            &[0.3, 0.1],
            &[0.0, 0.0],
            RouteSettings {
                topk: 1,
                ..settings(2, 1)
            },
        );
        let score = softplus(0.3).sqrt();
        assert!((routing.weights[0] - 1.5 * score).abs() < 1e-6);
    }

    #[test]
    fn softmax_and_sigmoid_scores_are_supported() {
        let softmax = route(
            &[0.0, 1.0, 2.0],
            &[0.0; 3],
            RouteSettings {
                score_func: ScoreFunc::Softmax,
                norm_topk: false,
                scale: 1.0,
                ..settings(3, 2)
            },
        );
        let denominator: f32 = [0.0f32, 1.0, 2.0].iter().map(|v| v.exp()).sum();
        assert_eq!(softmax.ids, [2, 1]);
        assert!((softmax.weights[0] - 2f32.exp() / denominator).abs() < 1e-6);
        let sigmoid = route(
            &[0.0, 1.0],
            &[0.0; 2],
            RouteSettings {
                score_func: ScoreFunc::Sigmoid,
                norm_topk: false,
                scale: 1.0,
                ..settings(2, 1)
            },
        );
        assert!((sigmoid.weights[0] - 1.0 / (1.0 + (-1f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn tensor_wrapper_returns_ids_and_weights_on_the_logit_device() -> Result<()> {
        let logits = Tensor::from_vec(
            vec![0.0f32, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0],
            (2, 4),
            &Device::Cpu,
        )?;
        let (ids, weights) = route_tensor(&logits, &[0.0; 4], settings(4, 2))?;
        assert_eq!(ids.dtype(), DType::U32);
        assert_eq!(ids.to_vec2::<u32>()?, [[3, 2], [0, 1]]);
        assert_eq!(weights.dims(), &[2, 2]);
        Ok(())
    }
}
