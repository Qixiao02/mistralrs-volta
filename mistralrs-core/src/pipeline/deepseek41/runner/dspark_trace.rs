#[cfg(feature = "v100")]
use std::env;

use serde::Serialize;

#[cfg(feature = "v100")]
const TRACE_ENV: &str = "DSV41_DSPARK_TRACE";
#[cfg(feature = "v100")]
const CAPTURE_ENV: &str = "DSV41_PERF_CAPTURE_ID";
const TRACE_SCHEMA: &str = "dsv41_dspark_round_v1";

pub(super) struct RoundTracer {
    capture_id: Option<String>,
}

#[derive(Serialize)]
pub(super) struct RoundTrace<'a> {
    pub seq_id: usize,
    pub round: usize,
    pub start: usize,
    pub configured_k: usize,
    pub verification_policy: &'a str,
    pub profile_sha256: Option<&'a str>,
    pub generated_k: usize,
    pub verified_k: usize,
    pub raw_confidence: &'a [f32],
    pub accepted_count: usize,
    pub remaining_budget: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub round_ms: f64,
    pub synchronized_timing: bool,
}

#[derive(Serialize)]
struct Record<'a> {
    schema: &'static str,
    capture_id: &'a str,
    timing_scope: &'static str,
    budget_scope: &'static str,
    #[serde(flatten)]
    round: RoundTrace<'a>,
}

impl RoundTracer {
    #[cfg(feature = "v100")]
    pub(super) fn from_env(rank: usize) -> Self {
        let enabled = env::var(TRACE_ENV).ok();
        let capture = env::var(CAPTURE_ENV).ok();
        let tracer = Self::parse(enabled.as_deref(), capture.as_deref(), rank);
        if enabled.as_deref() == Some("1") && rank == 0 && tracer.capture_id.is_none() {
            tracing::warn!(target: "dsv41_dspark_trace", "DSV41_DSPARK_TRACE needs a nonempty DSV41_PERF_CAPTURE_ID");
        }
        tracer
    }

    fn parse(enabled: Option<&str>, capture: Option<&str>, rank: usize) -> Self {
        Self {
            capture_id: (enabled == Some("1") && rank == 0)
                .then(|| {
                    capture
                        .filter(|value| !value.trim().is_empty())
                        .map(str::to_owned)
                })
                .flatten(),
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.capture_id.is_some()
    }

    #[cfg(feature = "v100")]
    pub(super) fn emit(&self, round: RoundTrace<'_>) {
        let Some(capture_id) = self.capture_id.as_deref() else {
            return;
        };
        match Self::encode(capture_id, round) {
            Ok(json) => tracing::info!(target: "dsv41_dspark_trace", "DSV41_DSPARK_ROUND {json}"),
            Err(error) => {
                tracing::warn!(target: "dsv41_dspark_trace", %error, "DSpark round trace serialization failed")
            }
        }
    }

    fn encode(capture_id: &str, round: RoundTrace<'_>) -> serde_json::Result<String> {
        serde_json::to_string(&Record {
            schema: TRACE_SCHEMA,
            capture_id,
            timing_scope: "host_elapsed",
            budget_scope: "configured_cap_and_remaining_output_minus_one",
            round,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracing_requires_explicit_enable_rank_zero_and_capture_binding() {
        for (enabled, capture, rank) in [
            (None, Some("capture"), 0),
            (Some("0"), Some("capture"), 0),
            (Some("true"), Some("capture"), 0),
            (Some("1"), None, 0),
            (Some("1"), Some("  "), 0),
            (Some("1"), Some("capture"), 1),
        ] {
            assert!(!RoundTracer::parse(enabled, capture, rank).enabled());
        }
        assert!(RoundTracer::parse(Some("1"), Some("capture"), 0).enabled());
        assert_eq!(
            RoundTracer::parse(Some("1"), Some("capture"), 0)
                .capture_id
                .as_deref(),
            Some("capture")
        );
    }

    #[test]
    fn round_schema_preserves_raw_logits_and_censored_prefix() -> serde_json::Result<()> {
        const CONFIGURED: usize = 5;
        const GENERATED: usize = 3;
        const ACCEPTED: usize = 1;
        const RAW: [f32; GENERATED] = [-2.5, 0.0, 3.25];
        let capture_id = "capture\"with\nnewline";
        let json = RoundTracer::encode(
            capture_id,
            RoundTrace {
                seq_id: 7,
                round: 23,
                start: 8199,
                configured_k: CONFIGURED,
                verification_policy: "fixed_prefix",
                profile_sha256: None,
                generated_k: GENERATED,
                verified_k: GENERATED,
                raw_confidence: &RAW,
                accepted_count: ACCEPTED,
                remaining_budget: GENERATED,
                draft_ms: 9.25,
                verify_ms: 105.5,
                commit_ms: 1.25,
                round_ms: 117.0,
                synchronized_timing: false,
            },
        )?;
        assert!(!json.contains('\n'));
        let value: serde_json::Value = serde_json::from_str(&json)?;
        assert_eq!(value["schema"], TRACE_SCHEMA);
        assert_eq!(value["capture_id"], capture_id);
        assert_eq!(value["timing_scope"], "host_elapsed");
        assert_eq!(
            value["budget_scope"],
            "configured_cap_and_remaining_output_minus_one"
        );
        assert_eq!(value["configured_k"], CONFIGURED);
        assert_eq!(value["verification_policy"], "fixed_prefix");
        assert_eq!(value["profile_sha256"], serde_json::Value::Null);
        assert_eq!(value["generated_k"], GENERATED);
        assert_eq!(value["verified_k"], GENERATED);
        assert_eq!(value["raw_confidence"], serde_json::json!(RAW));
        assert_eq!(value["accepted_count"], ACCEPTED);
        assert_eq!(value["remaining_budget"], GENERATED);
        assert_eq!(value["seq_id"], 7);
        assert_eq!(value["round"], 23);
        assert_eq!(value["start"], 8199);
        assert_eq!(value["draft_ms"], 9.25);
        assert_eq!(value["verify_ms"], 105.5);
        assert_eq!(value["commit_ms"], 1.25);
        assert_eq!(value["round_ms"], 117.0);
        assert_eq!(value["synchronized_timing"], false);
        Ok(())
    }

    #[test]
    fn adaptive_round_keeps_generated_and_verified_counts_distinct() -> serde_json::Result<()> {
        const GENERATED: usize = 5;
        const VERIFIED: usize = 1;
        const RAW: [f32; GENERATED] = [-2.5, 0.0, 3.25, -1.0, 1.0];
        let digest = "0123456789abcdef".repeat(4);
        let json = RoundTracer::encode(
            "adaptive-capture",
            RoundTrace {
                seq_id: 1,
                round: 1,
                start: 8192,
                configured_k: GENERATED,
                verification_policy: "greedy_current_round",
                profile_sha256: Some(&digest),
                generated_k: GENERATED,
                verified_k: VERIFIED,
                raw_confidence: &RAW,
                accepted_count: VERIFIED,
                remaining_budget: GENERATED,
                draft_ms: 1.0,
                verify_ms: 2.0,
                commit_ms: 1.0,
                round_ms: 4.0,
                synchronized_timing: false,
            },
        )?;
        let value: serde_json::Value = serde_json::from_str(&json)?;
        assert_eq!(value["verification_policy"], "greedy_current_round");
        assert_eq!(value["profile_sha256"], digest);
        assert_eq!(value["generated_k"], GENERATED);
        assert_eq!(value["verified_k"], VERIFIED);
        assert_eq!(value["raw_confidence"], serde_json::json!(RAW));
        Ok(())
    }
}
