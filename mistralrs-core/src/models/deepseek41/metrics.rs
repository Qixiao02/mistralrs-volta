//! Comparison metrics of the validation gates: hidden states (G1) and next-token distributions (G2).

pub const G1_REL_L2: f64 = 2e-3;
pub const G1_COSINE: f64 = 0.9999;
/// Next-token KL that reduction order alone produces on this stack; G2 allows twice this much.
pub const KL_NOISE_FLOOR: f64 = 3.3e-3;
pub const G2_NOISE_FACTOR: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorMetrics {
    pub rel_l2: f64,
    pub cosine: f64,
    pub max_abs_error: f64,
    pub max_abs_reference: f64,
}

impl VectorMetrics {
    pub fn passes_g1(&self) -> bool {
        self.rel_l2 <= G1_REL_L2 && self.cosine >= G1_COSINE
    }
}

pub fn vector_metrics(actual: &[f32], reference: &[f32]) -> VectorMetrics {
    assert_eq!(actual.len(), reference.len(), "vectors differ in length");
    let (mut diff, mut norm_ref, mut norm_act, mut dot) = (0f64, 0f64, 0f64, 0f64);
    let (mut max_error, mut max_reference) = (0f64, 0f64);
    for (&a, &r) in actual.iter().zip(reference) {
        let (a, r) = (f64::from(a), f64::from(r));
        diff += (a - r).powi(2);
        norm_ref += r * r;
        norm_act += a * a;
        dot += a * r;
        max_error = max_error.max((a - r).abs());
        max_reference = max_reference.max(r.abs());
    }
    VectorMetrics {
        rel_l2: (diff / norm_ref.max(f64::MIN_POSITIVE)).sqrt(),
        cosine: dot / (norm_act.sqrt() * norm_ref.sqrt()).max(f64::MIN_POSITIVE),
        max_abs_error: max_error,
        max_abs_reference: max_reference,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitMetrics {
    /// Mean over rows of KL(reference || actual).
    pub mean_kl: f64,
    pub top1_agreement: f64,
    pub rel_l2: f64,
}

impl LogitMetrics {
    pub fn passes_g2(&self) -> bool {
        self.mean_kl <= G2_NOISE_FACTOR * KL_NOISE_FLOOR
    }
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    let log_sum = max + sum.ln();
    row.iter().map(|&v| f64::from(v) - log_sum).collect()
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// `actual` and `reference` are `[rows, vocab]`.
pub fn logit_metrics(actual: &[f32], reference: &[f32], vocab: usize) -> LogitMetrics {
    assert_eq!(actual.len(), reference.len(), "logits differ in length");
    let rows = actual.len() / vocab;
    let (mut kl, mut agree) = (0f64, 0usize);
    for (a, r) in actual
        .chunks_exact(vocab)
        .zip(reference.chunks_exact(vocab))
    {
        let (la, lr) = (log_softmax(a), log_softmax(r));
        kl += lr
            .iter()
            .zip(&la)
            .map(|(&lr, &la)| lr.exp() * (lr - la))
            .sum::<f64>();
        agree += usize::from(argmax(a) == argmax(r));
    }
    LogitMetrics {
        mean_kl: kl / rows.max(1) as f64,
        top1_agreement: agree as f64 / rows.max(1) as f64,
        rel_l2: vector_metrics(actual, reference).rel_l2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_vectors_have_no_error_and_unit_cosine() {
        let v = [0.5f32, -2.0, 3.0];
        let m = vector_metrics(&v, &v);
        assert_eq!((m.rel_l2, m.max_abs_error), (0.0, 0.0));
        assert!((m.cosine - 1.0).abs() < 1e-12);
        assert!(m.passes_g1());
        assert_eq!(m.max_abs_reference, 3.0);
    }

    #[test]
    fn a_small_perturbation_is_measured_exactly() {
        let reference = [3.0f32, 4.0];
        let actual = [3.0f32, 4.02];
        let m = vector_metrics(&actual, &reference);
        assert!((m.rel_l2 - 0.02 / 5.0).abs() < 1e-7);
        assert!(!m.passes_g1());
        assert!(m.cosine < 1.0);
    }

    #[test]
    fn kl_of_equal_logits_is_zero_and_grows_with_the_shift() {
        let reference = [0.0f32, 1.0, 2.0, 0.5, 0.0, -1.0];
        let same = logit_metrics(&reference, &reference, 3);
        assert_eq!((same.mean_kl, same.top1_agreement), (0.0, 1.0));
        assert!(same.passes_g2());
        let shifted: Vec<f32> = reference.iter().map(|v| v + 7.0).collect();
        assert!(logit_metrics(&shifted, &reference, 3).mean_kl < 1e-12);
        let wrong = [2.0f32, 1.0, 0.0, 0.5, 0.0, -1.0];
        let m = logit_metrics(&wrong, &reference, 3);
        assert!(m.mean_kl > 0.1 && !m.passes_g2());
        assert_eq!(m.top1_agreement, 0.5);
    }

    #[test]
    fn kl_matches_a_hand_computed_value() {
        // reference softmax (0.5, 0.5), actual softmax (e/(1+e), 1/(1+e))
        let m = logit_metrics(&[1.0, 0.0], &[0.0, 0.0], 2);
        let p = 1.0 / (1.0 + std::f64::consts::E);
        let expected = 0.5 * (0.5f64 / (1.0 - p)).ln() + 0.5 * (0.5f64 / p).ln();
        assert!((m.mean_kl - expected).abs() < 1e-12);
    }
}
