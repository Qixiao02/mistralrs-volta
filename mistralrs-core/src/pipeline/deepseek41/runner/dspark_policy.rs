pub(super) const PROFILE_SCHEMA: &str = "dsv41_dspark_greedy_current_round_v1";
pub(super) const PROFILE_ENV: &str = "DSV41_DSPARK_PROFILE";
pub(super) const PROFILE_DIGEST_BYTES: usize = 32;
const MAX_DRAFTS: usize = 5;
const PLAN_VOTE_LANES: usize = 8;
pub(super) const READY_VOTE_LANE: usize = PLAN_VOTE_LANES - 1;
const PREFIXES: [usize; 3] = [1, 3, 5];
const ANCHOR_ROWS: usize = 1;
const LOGIT_LIMIT: f64 = 60.0;

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "v100", derive(serde::Deserialize))]
#[cfg_attr(feature = "v100", serde(deny_unknown_fields))]
pub(super) struct MeasuredCosts {
    pub draft5_ms: f64,
    pub verify_rows_2_4_6_ms: [f64; PREFIXES.len()],
    pub commit_ms: f64,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "v100", derive(serde::Deserialize))]
#[cfg_attr(feature = "v100", serde(deny_unknown_fields))]
pub(super) struct ContextRange {
    pub min_tokens: usize,
    pub max_tokens: usize,
}

impl ContextRange {
    fn contains(self, position: usize) -> bool {
        (self.min_tokens..=self.max_tokens).contains(&position)
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "v100", derive(serde::Deserialize))]
#[cfg_attr(feature = "v100", serde(deny_unknown_fields))]
pub(super) struct ProfileProvenance {
    pub calibration_source: String,
    pub calibration_sha256: String,
    pub cost_source: String,
    pub cost_sha256: String,
    pub measurement_binary_sha256: String,
    pub source_manifest_sha256: String,
    pub runtime_configuration: String,
    pub draft5_includes_confidence: bool,
}

impl ProfileProvenance {
    fn validate(&self) -> Result<(), PolicyError> {
        for (name, value) in [
            ("calibration_source", &self.calibration_source),
            ("cost_source", &self.cost_source),
            ("runtime_configuration", &self.runtime_configuration),
        ] {
            if value.trim().is_empty() {
                return Err(PolicyError::InvalidProvenance(name));
            }
        }
        for (name, value) in [
            ("calibration_sha256", &self.calibration_sha256),
            ("cost_sha256", &self.cost_sha256),
            ("measurement_binary_sha256", &self.measurement_binary_sha256),
            ("source_manifest_sha256", &self.source_manifest_sha256),
        ] {
            if value.len() != PROFILE_DIGEST_BYTES * 2
                || !value.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(PolicyError::InvalidProvenance(name));
            }
        }
        if !self.draft5_includes_confidence {
            return Err(PolicyError::InvalidProvenance("draft5_includes_confidence"));
        }
        Ok(())
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "v100", derive(serde::Deserialize))]
#[cfg_attr(feature = "v100", serde(deny_unknown_fields))]
pub(super) struct ProfileDocument {
    pub schema: String,
    pub fallback_prefix: usize,
    pub temperatures: [f64; MAX_DRAFTS],
    pub costs: MeasuredCosts,
    pub context_range: ContextRange,
    pub provenance: ProfileProvenance,
}

impl ProfileDocument {
    pub(super) fn policy(
        &self,
        configured_prefix: usize,
    ) -> Result<GreedyCurrentRoundPolicy, PolicyError> {
        if configured_prefix != MAX_DRAFTS {
            return Err(PolicyError::AdaptiveRequiresFive);
        }
        self.provenance.validate()?;
        let profile = GreedyCurrentRoundProfile::new(
            &self.schema,
            self.temperatures,
            self.costs,
            self.context_range,
        )?;
        GreedyCurrentRoundPolicy::new(self.fallback_prefix, Some(profile))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GreedyCurrentRoundProfile {
    temperatures: [f64; MAX_DRAFTS],
    round_costs_ms: [f64; PREFIXES.len()],
    context_range: ContextRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PolicyError {
    InvalidFixedPrefix(usize),
    AdaptiveRequiresFive,
    InvalidContextRange,
    InvalidProvenance(&'static str),
    InvalidVerificationPrefix(usize),
    UnsupportedSchema,
    InvalidTemperature(usize),
    InvalidDraftCost,
    InvalidVerifyCost(usize),
    InvalidCommitCost,
    InvalidRoundCost(usize),
    IncompleteConfidence(usize),
    NonFiniteConfidence(usize),
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidFixedPrefix(prefix) => {
                write!(f, "fixed prefix must be 1..=5, got {prefix}")
            }
            Self::AdaptiveRequiresFive => {
                write!(f, "adaptive profile requires configured DSpark prefix 5")
            }
            Self::InvalidContextRange => write!(f, "profile context minimum exceeds maximum"),
            Self::InvalidProvenance(field) => write!(f, "invalid profile provenance field {field}"),
            Self::InvalidVerificationPrefix(prefix) => {
                write!(f, "invalid broadcast verification prefix {prefix}")
            }
            Self::UnsupportedSchema => write!(f, "expected profile schema {PROFILE_SCHEMA}"),
            Self::InvalidTemperature(position) => {
                write!(f, "invalid confidence temperature at position {position}")
            }
            Self::InvalidDraftCost => write!(f, "invalid measured five-token draft cost"),
            Self::InvalidVerifyCost(rows) => {
                write!(f, "invalid measured verification cost for {rows} rows")
            }
            Self::InvalidCommitCost => write!(f, "invalid measured commit cost"),
            Self::InvalidRoundCost(rows) => write!(f, "invalid total round cost for {rows} rows"),
            Self::IncompleteConfidence(count) => {
                write!(
                    f,
                    "expected {MAX_DRAFTS} current-round confidence values, got {count}"
                )
            }
            Self::NonFiniteConfidence(position) => {
                write!(
                    f,
                    "non-finite current-round confidence at position {position}"
                )
            }
        }
    }
}

impl std::error::Error for PolicyError {}

impl GreedyCurrentRoundProfile {
    pub(super) fn new(
        schema: &str,
        temperatures: [f64; MAX_DRAFTS],
        costs: MeasuredCosts,
        context_range: ContextRange,
    ) -> Result<Self, PolicyError> {
        if schema != PROFILE_SCHEMA {
            return Err(PolicyError::UnsupportedSchema);
        }
        if context_range.min_tokens > context_range.max_tokens {
            return Err(PolicyError::InvalidContextRange);
        }
        for (position, temperature) in temperatures.iter().enumerate() {
            if !temperature.is_finite() || *temperature <= 0.0 {
                return Err(PolicyError::InvalidTemperature(position + 1));
            }
        }
        if !costs.draft5_ms.is_finite() || costs.draft5_ms < 0.0 {
            return Err(PolicyError::InvalidDraftCost);
        }
        if !costs.commit_ms.is_finite() || costs.commit_ms < 0.0 {
            return Err(PolicyError::InvalidCommitCost);
        }
        let mut round_costs_ms = [0.0; PREFIXES.len()];
        for (index, &prefix) in PREFIXES.iter().enumerate() {
            let rows = prefix + ANCHOR_ROWS;
            let verify_ms = costs.verify_rows_2_4_6_ms[index];
            if !verify_ms.is_finite() || verify_ms <= 0.0 {
                return Err(PolicyError::InvalidVerifyCost(rows));
            }
            let total = costs.draft5_ms + verify_ms + costs.commit_ms;
            if !total.is_finite() || !((MAX_DRAFTS + ANCHOR_ROWS) as f64 / total).is_finite() {
                return Err(PolicyError::InvalidRoundCost(rows));
            }
            round_costs_ms[index] = total;
        }
        Ok(Self {
            temperatures,
            round_costs_ms,
            context_range,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DraftLimits {
    pub remaining_draft_budget: usize,
    pub position: usize,
    pub context_capacity: usize,
}

impl DraftLimits {
    fn available(self) -> usize {
        self.remaining_draft_budget
            .min(
                self.context_capacity
                    .saturating_sub(self.position.saturating_add(ANCHOR_ROWS)),
            )
            .min(MAX_DRAFTS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProposalPlan {
    Fixed { prefix: usize },
    GenerateFive,
}

impl ProposalPlan {
    pub(super) fn generated_k(self) -> usize {
        match self {
            Self::Fixed { prefix } => prefix,
            Self::GenerateFive => MAX_DRAFTS,
        }
    }

    pub(super) fn collect_confidence(self) -> bool {
        self == Self::GenerateFive
    }

    pub(super) fn rank_vote(self) -> (usize, [f32; PLAN_VOTE_LANES]) {
        let bin = match self {
            Self::Fixed { prefix } => prefix,
            Self::GenerateFive => MAX_DRAFTS + 1,
        };
        // Keep the F32 packet a multiple of the V100 push all-reduce's 16-byte pack.
        let mut vote = [0.; PLAN_VOTE_LANES];
        vote[bin] = 1.;
        (bin, vote)
    }

    pub(super) fn validate_verification(self, verified_k: usize) -> Result<(), PolicyError> {
        let valid = match self {
            Self::Fixed { prefix } => verified_k == prefix,
            Self::GenerateFive => PREFIXES.contains(&verified_k),
        };
        if !valid {
            return Err(PolicyError::InvalidVerificationPrefix(verified_k));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Estimate {
    pub expected_outputs: f64,
    pub round_ms: f64,
    pub outputs_per_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VerificationChoice {
    pub generated_k: usize,
    pub verified_k: usize,
    pub estimate: Option<Estimate>,
}

pub(super) struct GreedyCurrentRoundPolicy {
    fixed_prefix: usize,
    profile: Option<GreedyCurrentRoundProfile>,
}

impl GreedyCurrentRoundPolicy {
    pub(super) fn new(
        fixed_prefix: usize,
        profile: Option<GreedyCurrentRoundProfile>,
    ) -> Result<Self, PolicyError> {
        if !(1..=MAX_DRAFTS).contains(&fixed_prefix) {
            return Err(PolicyError::InvalidFixedPrefix(fixed_prefix));
        }
        Ok(Self {
            fixed_prefix,
            profile,
        })
    }

    pub(super) fn proposal_plan(&self, limits: DraftLimits) -> ProposalPlan {
        let available = limits.available();
        if self
            .profile
            .is_some_and(|profile| profile.context_range.contains(limits.position))
            && available == MAX_DRAFTS
        {
            ProposalPlan::GenerateFive
        } else {
            ProposalPlan::Fixed {
                prefix: available.min(self.fixed_prefix),
            }
        }
    }

    pub(super) fn mode(&self, plan: ProposalPlan) -> &'static str {
        match (plan, self.profile.is_some()) {
            (ProposalPlan::GenerateFive, _) => "greedy_current_round",
            (_, true) => "fixed_profile_fallback",
            (_, false) => "fixed_prefix",
        }
    }

    pub(super) fn choose_verification(
        &self,
        limits: DraftLimits,
        current_logits: &[f32],
    ) -> Result<VerificationChoice, PolicyError> {
        if let ProposalPlan::Fixed { prefix } = self.proposal_plan(limits) {
            return Ok(VerificationChoice {
                generated_k: prefix,
                verified_k: prefix,
                estimate: None,
            });
        }
        if current_logits.len() != MAX_DRAFTS {
            return Err(PolicyError::IncompleteConfidence(current_logits.len()));
        }
        let profile = self
            .profile
            .as_ref()
            .expect("adaptive proposal requires profile");
        let mut expected = [ANCHOR_ROWS as f64; MAX_DRAFTS];
        let mut survival = 1.0;
        let mut outputs = ANCHOR_ROWS as f64;
        for (position, (&raw, &temperature)) in
            current_logits.iter().zip(&profile.temperatures).enumerate()
        {
            if !raw.is_finite() {
                return Err(PolicyError::NonFiniteConfidence(position + 1));
            }
            let logit = (f64::from(raw) / temperature).clamp(-LOGIT_LIMIT, LOGIT_LIMIT);
            survival *= 1.0 / (1.0 + (-logit).exp());
            outputs += survival;
            expected[position] = outputs;
        }
        let mut best: Option<VerificationChoice> = None;
        for (index, &prefix) in PREFIXES.iter().enumerate() {
            let estimate = Estimate {
                expected_outputs: expected[prefix - 1],
                round_ms: profile.round_costs_ms[index],
                outputs_per_ms: expected[prefix - 1] / profile.round_costs_ms[index],
            };
            if best.is_none_or(|choice| {
                estimate.outputs_per_ms > choice.estimate.unwrap().outputs_per_ms
            }) {
                best = Some(VerificationChoice {
                    generated_k: MAX_DRAFTS,
                    verified_k: prefix,
                    estimate: Some(estimate),
                });
            }
        }
        Ok(best.expect("at least one supported prefix"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POSITION: usize = 128;
    const FIXED_PREFIX: usize = 3;
    const CONTEXT_RANGE: ContextRange = ContextRange {
        min_tokens: 100,
        max_tokens: 200,
    };
    const TEMPERATURES: [f64; MAX_DRAFTS] = [1.0; MAX_DRAFTS];
    const COSTS: MeasuredCosts = MeasuredCosts {
        draft5_ms: 1.0,
        verify_rows_2_4_6_ms: [2.75, 3.5, 4.75],
        commit_ms: 0.25,
    };

    fn limits(output: usize, context: usize) -> DraftLimits {
        DraftLimits {
            remaining_draft_budget: output,
            position: POSITION,
            context_capacity: POSITION + ANCHOR_ROWS + context,
        }
    }

    fn policy() -> GreedyCurrentRoundPolicy {
        GreedyCurrentRoundPolicy::new(
            FIXED_PREFIX,
            Some(
                GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, COSTS, CONTEXT_RANGE)
                    .unwrap(),
            ),
        )
        .unwrap()
    }

    fn document() -> ProfileDocument {
        ProfileDocument {
            schema: PROFILE_SCHEMA.to_owned(),
            fallback_prefix: FIXED_PREFIX,
            temperatures: TEMPERATURES,
            costs: COSTS,
            context_range: CONTEXT_RANGE,
            provenance: ProfileProvenance {
                calibration_source: "synthetic calibration fixture".to_owned(),
                calibration_sha256: "a".repeat(PROFILE_DIGEST_BYTES * 2),
                cost_source: "synthetic cost fixture".to_owned(),
                cost_sha256: "b".repeat(PROFILE_DIGEST_BYTES * 2),
                measurement_binary_sha256: "c".repeat(PROFILE_DIGEST_BYTES * 2),
                source_manifest_sha256: "d".repeat(PROFILE_DIGEST_BYTES * 2),
                runtime_configuration: "synthetic test configuration".to_owned(),
                draft5_includes_confidence: true,
            },
        }
    }

    #[test]
    fn adaptive_profile_requires_five_and_an_explicit_fallback() {
        let mut document = document();
        for configured in [1, 2, 3, 4] {
            assert!(matches!(
                document.policy(configured),
                Err(PolicyError::AdaptiveRequiresFive)
            ));
        }
        document.fallback_prefix = 0;
        assert!(matches!(
            document.policy(MAX_DRAFTS),
            Err(PolicyError::InvalidFixedPrefix(0))
        ));
        document.fallback_prefix = FIXED_PREFIX;
        assert_eq!(
            document
                .policy(MAX_DRAFTS)
                .unwrap()
                .proposal_plan(limits(5, 5)),
            ProposalPlan::GenerateFive
        );
    }

    #[test]
    fn profile_provenance_must_identify_reviewable_confidence_inclusive_costs() {
        let mut bad = document();
        bad.provenance.calibration_source = "  ".to_owned();
        assert!(matches!(
            bad.policy(MAX_DRAFTS),
            Err(PolicyError::InvalidProvenance("calibration_source"))
        ));
        let mut bad = document();
        bad.provenance.cost_sha256 = "not a digest".to_owned();
        assert!(matches!(
            bad.policy(MAX_DRAFTS),
            Err(PolicyError::InvalidProvenance("cost_sha256"))
        ));
        let mut bad = document();
        bad.provenance.draft5_includes_confidence = false;
        assert!(matches!(
            bad.policy(MAX_DRAFTS),
            Err(PolicyError::InvalidProvenance("draft5_includes_confidence"))
        ));
    }

    #[test]
    fn profile_context_range_is_inclusive_and_never_extrapolated() {
        let mut document = document();
        document.context_range.min_tokens = CONTEXT_RANGE.max_tokens + 1;
        assert!(matches!(
            document.policy(MAX_DRAFTS),
            Err(PolicyError::InvalidContextRange)
        ));
        document.context_range = CONTEXT_RANGE;
        let policy = document.policy(MAX_DRAFTS).unwrap();
        for position in [CONTEXT_RANGE.min_tokens, CONTEXT_RANGE.max_tokens] {
            let budget = DraftLimits {
                position,
                context_capacity: position + ANCHOR_ROWS + MAX_DRAFTS,
                remaining_draft_budget: MAX_DRAFTS,
            };
            let plan = policy.proposal_plan(budget);
            assert_eq!(plan, ProposalPlan::GenerateFive);
            assert_eq!(policy.mode(plan), "greedy_current_round");
        }
        for position in [CONTEXT_RANGE.min_tokens - 1, CONTEXT_RANGE.max_tokens + 1] {
            let budget = DraftLimits {
                position,
                context_capacity: position + ANCHOR_ROWS + MAX_DRAFTS,
                remaining_draft_budget: MAX_DRAFTS,
            };
            let plan = policy.proposal_plan(budget);
            assert_eq!(
                plan,
                ProposalPlan::Fixed {
                    prefix: FIXED_PREFIX
                }
            );
            assert_eq!(policy.mode(plan), "fixed_profile_fallback");
            assert_eq!(
                policy.choose_verification(budget, &[]).unwrap().estimate,
                None
            );
        }
    }

    #[test]
    fn broadcast_verification_stays_inside_the_agreed_plan() {
        for prefix in PREFIXES {
            assert_eq!(
                ProposalPlan::GenerateFive.validate_verification(prefix),
                Ok(())
            );
        }
        for prefix in [0, 2, 4, MAX_DRAFTS + 1] {
            assert_eq!(
                ProposalPlan::GenerateFive.validate_verification(prefix),
                Err(PolicyError::InvalidVerificationPrefix(prefix))
            );
        }
        for prefix in 0..=MAX_DRAFTS {
            let plan = ProposalPlan::Fixed { prefix };
            assert_eq!(plan.validate_verification(prefix), Ok(()));
            assert_eq!(
                plan.validate_verification(prefix + 1),
                Err(PolicyError::InvalidVerificationPrefix(prefix + 1))
            );
        }
    }

    #[cfg(feature = "v100")]
    fn profile_json() -> serde_json::Value {
        let document = document();
        serde_json::json!({
            "schema": document.schema,
            "fallback_prefix": document.fallback_prefix,
            "temperatures": document.temperatures,
            "costs": {
                "draft5_ms": document.costs.draft5_ms,
                "verify_rows_2_4_6_ms": document.costs.verify_rows_2_4_6_ms,
                "commit_ms": document.costs.commit_ms
            },
            "context_range": {
                "min_tokens": document.context_range.min_tokens,
                "max_tokens": document.context_range.max_tokens
            },
            "provenance": {
                "calibration_source": document.provenance.calibration_source,
                "calibration_sha256": document.provenance.calibration_sha256,
                "cost_source": document.provenance.cost_source,
                "cost_sha256": document.provenance.cost_sha256,
                "measurement_binary_sha256": document.provenance.measurement_binary_sha256,
                "source_manifest_sha256": document.provenance.source_manifest_sha256,
                "runtime_configuration": document.provenance.runtime_configuration,
                "draft5_includes_confidence": document.provenance.draft5_includes_confidence
            }
        })
    }

    #[cfg(feature = "v100")]
    #[test]
    fn profile_json_requires_fields_and_rejects_unknown_cost_keys() {
        let value = profile_json();
        let document: ProfileDocument = serde_json::from_value(value.clone()).unwrap();
        assert!(document.policy(MAX_DRAFTS).is_ok());
        for field in [
            "fallback_prefix",
            "temperatures",
            "costs",
            "context_range",
            "provenance",
        ] {
            let mut value = value.clone();
            value.as_object_mut().unwrap().remove(field);
            assert!(serde_json::from_value::<ProfileDocument>(value).is_err());
        }
        let mut bad = value.clone();
        bad["costs"]["draft_ms"] = serde_json::json!(1.0);
        assert!(serde_json::from_value::<ProfileDocument>(bad).is_err());
        let mut bad = value;
        bad["temperatures"] = serde_json::json!([1.0, 1.0, 1.0]);
        assert!(serde_json::from_value::<ProfileDocument>(bad).is_err());
    }

    #[test]
    fn fixed_prefix_requires_an_explicit_supported_value() {
        for prefix in [0, MAX_DRAFTS + 1, usize::MAX] {
            assert!(matches!(
                GreedyCurrentRoundPolicy::new(prefix, None),
                Err(PolicyError::InvalidFixedPrefix(value)) if value == prefix
            ));
        }
    }

    #[test]
    fn explicit_profiles_reject_wrong_schema_and_invalid_temperatures() {
        assert!(matches!(
            GreedyCurrentRoundProfile::new("previous_round", TEMPERATURES, COSTS, CONTEXT_RANGE),
            Err(PolicyError::UnsupportedSchema)
        ));
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut temperatures = TEMPERATURES;
            temperatures[2] = invalid;
            assert!(matches!(
                GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, temperatures, COSTS, CONTEXT_RANGE),
                Err(PolicyError::InvalidTemperature(3))
            ));
        }
    }

    #[test]
    fn all_cost_components_and_total_must_be_valid() {
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            let costs = MeasuredCosts {
                draft5_ms: invalid,
                ..COSTS
            };
            assert!(matches!(
                GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE),
                Err(PolicyError::InvalidDraftCost)
            ));
            let costs = MeasuredCosts {
                commit_ms: invalid,
                ..COSTS
            };
            assert!(matches!(
                GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE),
                Err(PolicyError::InvalidCommitCost)
            ));
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut costs = COSTS;
            costs.verify_rows_2_4_6_ms[1] = invalid;
            assert!(matches!(
                GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE),
                Err(PolicyError::InvalidVerifyCost(4))
            ));
        }
        let costs = MeasuredCosts {
            draft5_ms: f64::MAX,
            commit_ms: f64::MAX,
            ..COSTS
        };
        assert!(matches!(
            GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE),
            Err(PolicyError::InvalidRoundCost(2))
        ));
        let costs = MeasuredCosts {
            draft5_ms: 0.0,
            verify_rows_2_4_6_ms: [f64::from_bits(1); PREFIXES.len()],
            commit_ms: 0.0,
        };
        assert!(matches!(
            GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE),
            Err(PolicyError::InvalidRoundCost(2))
        ));
    }

    #[test]
    fn absent_profile_preserves_configured_prefix_without_reading_confidence() {
        for prefix in 1..=MAX_DRAFTS {
            let policy = GreedyCurrentRoundPolicy::new(prefix, None).unwrap();
            let budget = limits(MAX_DRAFTS, MAX_DRAFTS);
            let plan = policy.proposal_plan(budget);
            assert_eq!(plan.generated_k(), prefix);
            assert!(!plan.collect_confidence());
            let choice = policy.choose_verification(budget, &[f32::NAN]).unwrap();
            assert_eq!(choice.generated_k, prefix);
            assert_eq!(choice.verified_k, prefix);
            assert_eq!(choice.estimate, None);
        }
    }

    #[test]
    fn tails_obey_output_and_context_limits_without_cost_extrapolation() {
        let profile =
            GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, COSTS, CONTEXT_RANGE)
                .unwrap();
        for fixed_prefix in 1..=MAX_DRAFTS {
            let policy = GreedyCurrentRoundPolicy::new(fixed_prefix, Some(profile)).unwrap();
            for available in 0..MAX_DRAFTS {
                for budget in [limits(available, MAX_DRAFTS), limits(MAX_DRAFTS, available)] {
                    let expected = available.min(fixed_prefix);
                    let plan = policy.proposal_plan(budget);
                    assert_eq!(plan, ProposalPlan::Fixed { prefix: expected });
                    assert!(!plan.collect_confidence());
                    let choice = policy.choose_verification(budget, &[]).unwrap();
                    assert_eq!(choice.generated_k, expected);
                    assert_eq!(choice.verified_k, expected);
                    assert_eq!(choice.estimate, None);
                }
            }
        }
        let exhausted = DraftLimits {
            remaining_draft_budget: usize::MAX,
            position: usize::MAX,
            context_capacity: usize::MAX,
        };
        assert_eq!(
            policy().proposal_plan(exhausted),
            ProposalPlan::Fixed { prefix: 0 }
        );
    }

    #[test]
    fn proposal_vote_distinguishes_all_fixed_and_adaptive_plans() {
        const TP_RANKS: f32 = 4.;
        let plans = (0..=MAX_DRAFTS)
            .map(|prefix| ProposalPlan::Fixed { prefix })
            .chain([ProposalPlan::GenerateFive]);
        for (index, plan) in plans.clone().enumerate() {
            let (bin, vote) = plan.rank_vote();
            assert_eq!(bin, index);
            assert!(bin < READY_VOTE_LANE);
            assert_eq!(vote[READY_VOTE_LANE], 0.);
            assert_eq!(vote.iter().sum::<f32>(), 1.);
            assert_eq!(std::mem::size_of_val(&vote) % 16, 0);
            for other in plans.clone() {
                let (other_bin, other_vote) = other.rank_vote();
                let count = |lane| (TP_RANKS - 1.) * vote[lane] + other_vote[lane];
                assert_eq!(count(bin) == TP_RANKS, plan == other);
                assert_eq!(count(other_bin) == TP_RANKS, plan == other);
            }
        }
    }

    #[test]
    fn current_round_confidence_selects_each_supported_prefix() {
        let policy = policy();
        let budget = limits(MAX_DRAFTS, MAX_DRAFTS);
        assert_eq!(policy.proposal_plan(budget), ProposalPlan::GenerateFive);
        assert!(policy.proposal_plan(budget).collect_confidence());
        for (logit, prefix) in [(-60.0, 1), (3.0f32.ln(), 3), (60.0, 5)] {
            let choice = policy
                .choose_verification(budget, &[logit; MAX_DRAFTS])
                .unwrap();
            assert_eq!(choice.generated_k, MAX_DRAFTS);
            assert_eq!(choice.verified_k, prefix);
            let estimate = choice.estimate.unwrap();
            assert!((1.0..=(prefix + ANCHOR_ROWS) as f64).contains(&estimate.expected_outputs));
            assert!(estimate.outputs_per_ms.is_finite());
        }
    }

    #[test]
    fn equal_expected_rates_choose_the_shorter_prefix() {
        let costs = MeasuredCosts {
            draft5_ms: 1.0,
            verify_rows_2_4_6_ms: [4.0, 5.5, 5.875],
            commit_ms: 1.0,
        };
        let profile =
            GreedyCurrentRoundProfile::new(PROFILE_SCHEMA, TEMPERATURES, costs, CONTEXT_RANGE)
                .unwrap();
        let policy = GreedyCurrentRoundPolicy::new(FIXED_PREFIX, Some(profile)).unwrap();
        let choice = policy
            .choose_verification(limits(5, 5), &[0.0; MAX_DRAFTS])
            .unwrap();
        assert_eq!(choice.verified_k, 1);
        assert_eq!(
            choice.estimate.unwrap(),
            Estimate {
                expected_outputs: 1.5,
                round_ms: 6.0,
                outputs_per_ms: 0.25,
            }
        );
    }

    #[test]
    fn score_includes_five_drafts_and_commit_even_for_short_verification() {
        let policy = policy();
        let choice = policy
            .choose_verification(limits(5, 5), &[-60.0; MAX_DRAFTS])
            .unwrap();
        assert_eq!(choice.generated_k, 5);
        assert_eq!(choice.verified_k, 1);
        assert_eq!(
            choice.estimate.unwrap().round_ms,
            COSTS.draft5_ms + COSTS.verify_rows_2_4_6_ms[0] + COSTS.commit_ms
        );
    }

    #[test]
    fn partial_confidence_never_becomes_implied_suffix_rejection() {
        let policy = policy();
        for count in [0, 1, 2, 3, 4, 6] {
            assert_eq!(
                policy.choose_verification(limits(5, 5), &vec![0.0; count]),
                Err(PolicyError::IncompleteConfidence(count))
            );
        }
        for position in 0..MAX_DRAFTS {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut logits = [0.0; MAX_DRAFTS];
                logits[position] = invalid;
                assert_eq!(
                    policy.choose_verification(limits(5, 5), &logits),
                    Err(PolicyError::NonFiniteConfidence(position + 1))
                );
            }
        }
    }

    #[test]
    fn supplied_temperatures_control_the_probability_estimate() {
        let cold = GreedyCurrentRoundProfile::new(
            PROFILE_SCHEMA,
            [0.25; MAX_DRAFTS],
            COSTS,
            CONTEXT_RANGE,
        )
        .unwrap();
        let warm = GreedyCurrentRoundProfile::new(
            PROFILE_SCHEMA,
            [1000.0; MAX_DRAFTS],
            COSTS,
            CONTEXT_RANGE,
        )
        .unwrap();
        let logits = [1.0; MAX_DRAFTS];
        let cold = GreedyCurrentRoundPolicy::new(FIXED_PREFIX, Some(cold)).unwrap();
        let warm = GreedyCurrentRoundPolicy::new(FIXED_PREFIX, Some(warm)).unwrap();
        assert_eq!(
            cold.choose_verification(limits(5, 5), &logits)
                .unwrap()
                .verified_k,
            5
        );
        assert_eq!(
            warm.choose_verification(limits(5, 5), &logits)
                .unwrap()
                .verified_k,
            3
        );
    }

    #[test]
    fn finite_extreme_logits_keep_probabilities_and_rates_bounded() {
        let profile = GreedyCurrentRoundProfile::new(
            PROFILE_SCHEMA,
            [f64::MIN_POSITIVE; MAX_DRAFTS],
            COSTS,
            CONTEXT_RANGE,
        )
        .unwrap();
        let policy = GreedyCurrentRoundPolicy::new(FIXED_PREFIX, Some(profile)).unwrap();
        for raw in [f32::MIN, f32::MAX] {
            let choice = policy
                .choose_verification(limits(5, 5), &[raw; MAX_DRAFTS])
                .unwrap();
            let estimate = choice.estimate.unwrap();
            assert!((1.0..=(choice.verified_k + ANCHOR_ROWS) as f64)
                .contains(&estimate.expected_outputs));
            assert!(estimate.outputs_per_ms.is_finite());
        }
    }

    #[test]
    fn prior_requests_do_not_change_current_round_decisions() {
        let reused = policy();
        reused
            .choose_verification(limits(5, 5), &[60.0; MAX_DRAFTS])
            .unwrap();
        let current = [-60.0; MAX_DRAFTS];
        assert_eq!(
            reused.choose_verification(limits(5, 5), &current),
            policy().choose_verification(limits(5, 5), &current)
        );
    }
}
