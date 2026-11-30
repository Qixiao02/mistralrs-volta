use std::collections::{btree_map::Entry, BTreeMap};

use serde_json::{json, Value};

use super::Deepseek41Model;

const ENV: &str = "DSV41_PERF_OBSERVE";
const CAPTURE_ENV: &str = "DSV41_PERF_CAPTURE_ID";
const SCHEMA: &str = "dsv41_expert_counter_boundaries_v1";

#[derive(Default)]
struct Sequence {
    epoch: u64,
    overlapping: bool,
    missing_prefill: bool,
    forward_failed: bool,
    observation_failed: bool,
}

impl Sequence {
    fn attributable(&self) -> bool {
        !self.overlapping
            && !self.missing_prefill
            && !self.forward_failed
            && !self.observation_failed
    }
}

#[derive(Default)]
struct Active {
    sequences: BTreeMap<usize, Sequence>,
    next_epoch: u64,
}

impl Active {
    fn begin_step(&mut self, rows: impl IntoIterator<Item = (usize, bool)>) {
        for (id, prompt) in rows {
            match self.sequences.entry(id) {
                Entry::Vacant(entry) => {
                    entry.insert(Sequence {
                        epoch: self.next_epoch,
                        missing_prefill: !prompt,
                        ..Sequence::default()
                    });
                    self.next_epoch += 1;
                }
                Entry::Occupied(mut entry) if prompt => {
                    entry.get_mut().missing_prefill = true;
                }
                Entry::Occupied(_) => {}
            }
        }
        if self.sequences.len() > 1 {
            for sequence in self.sequences.values_mut() {
                sequence.overlapping = true;
            }
        }
    }
}

pub(super) struct Observer {
    capture_id: String,
    active: Active,
    event_index: u64,
}

impl Observer {
    pub(super) fn from_env() -> Option<Self> {
        if std::env::var(ENV).ok().as_deref() != Some("1") {
            return None;
        }
        let capture = std::env::var(CAPTURE_ENV).ok();
        let observer = Self::configured(Some("1"), capture.as_deref());
        if observer.is_none() {
            tracing::warn!(target: "dsv41_perf", "DSV41_PERF_OBSERVE needs a nonempty DSV41_PERF_CAPTURE_ID");
        }
        observer
    }

    fn configured(enabled: Option<&str>, capture: Option<&str>) -> Option<Self> {
        if enabled != Some("1") {
            return None;
        }
        let capture_id = capture.filter(|id| !id.trim().is_empty())?.to_owned();
        Some(Self {
            capture_id,
            active: Active::default(),
            event_index: 0,
        })
    }

    pub(super) fn begin_step(&mut self, rows: impl IntoIterator<Item = (usize, bool)>) {
        self.active.begin_step(rows);
    }

    pub(super) fn prefill_boundary(&mut self, model: &Deepseek41Model, id: usize, after: bool) {
        let counters = collect(model);
        self.record_snapshot_status(id, &counters);
        self.emit(
            model,
            if after {
                "after_prefill"
            } else {
                "before_prefill"
            },
            id,
            counters,
        );
    }

    pub(super) fn release(&mut self, model: &Deepseek41Model, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let counters = if self.active.sequences.values().any(|s| s.forward_failed) {
            unavailable("not_read_after_forward_error")
        } else if ids.iter().any(|id| self.active.sequences.contains_key(id)) {
            collect(model)
        } else {
            unavailable("no_observed_sequence")
        };
        for id in ids {
            self.record_snapshot_status(*id, &counters);
            self.emit(model, "release_unknown_completion", *id, counters.clone());
        }
        for id in ids {
            self.active.sequences.remove(id);
        }
    }

    pub(super) fn forward_error(
        &mut self,
        model: &Deepseek41Model,
        ids: impl IntoIterator<Item = usize>,
    ) {
        for id in ids {
            if let Some(sequence) = self.active.sequences.get_mut(&id) {
                sequence.forward_failed = true;
            }
            self.emit(
                model,
                "forward_error",
                id,
                unavailable("not_read_after_forward_error"),
            );
        }
    }

    fn record_snapshot_status(&mut self, id: usize, counters: &Value) {
        if counters["status"] != "available" {
            if let Some(sequence) = self.active.sequences.get_mut(&id) {
                sequence.observation_failed = true;
            }
        }
    }

    fn emit(&mut self, model: &Deepseek41Model, phase: &str, id: usize, counters: Value) {
        let sequence = self.active.sequences.get(&id);
        let exclusive = sequence.is_some_and(Sequence::attributable);
        let final_boundary = phase == "release_unknown_completion";
        let record = json!({
            "schema": SCHEMA,
            "capture_id": self.capture_id,
            "event_index": self.event_index,
            "rank": model.tp.rank,
            "world": model.tp.world,
            "layer_range": [model.spec.layer_start, model.spec.layer_end],
            "sequence_id": id,
            "sequence_epoch": sequence.map(|s| s.epoch),
            "phase": phase,
            "observation_run": true,
            "counter_scope": "model_global_cumulative",
            "identity_binding": "external_capture_manifest_required",
            "active_sequence_ids": self.active.sequences.keys().collect::<Vec<_>>(),
            "overlapping_sequences_seen": sequence.map(|s| s.overlapping),
            "forward_error_seen": sequence.map(|s| s.forward_failed),
            "missing_prefill_boundary": sequence.map(|s| s.missing_prefill),
            "observation_failed": sequence.map(|s| s.observation_failed),
            "request_attribution": if !exclusive { "unavailable" } else if final_boundary { "exclusive_model_work_observed" } else { "pending_until_release" },
            "normal_completion_proven": false,
            "counters": counters,
            "engram_rows": engram_rows(model),
            "prefill_dma": prefill_dma(model),
        });
        self.event_index += 1;
        tracing::info!(target: "dsv41_perf", "DSV41_PERF {record}");
    }
}

fn prefill_dma(model: &Deepseek41Model) -> Value {
    let mut available = false;
    let layers = model
        .blocks
        .iter()
        .map(|block| {
            let counter = match block.moe.expert_prefill_dma_stats() {
                Some((groups, cold_experts, h2d_bytes, d2d_bytes)) => {
                    available = true;
                    json!({
                        "status": "available", "groups": groups, "cold_experts": cold_experts,
                        "h2d_bytes": h2d_bytes, "d2d_bytes": d2d_bytes,
                    })
                }
                None => json!({"status": "unavailable", "reason": "dma_prefill_not_enabled"}),
            };
            json!({"layer": block.plan.index, "counter": counter})
        })
        .collect::<Vec<_>>();
    json!({
        "status": if available { "available" } else { "unavailable" }, "layers": layers,
        "read_scope": "completed_prefill_dma_commands_cpu_counters",
        "decode_cache_fills_included": false,
    })
}

fn engram_rows(model: &Deepseek41Model) -> Value {
    let Some(stats) = model
        .engram
        .as_ref()
        .and_then(|assets| assets.rows.cache_stats())
    else {
        return json!({"status": "unavailable"});
    };
    json!({
        "status": "available",
        "hits": stats.hits,
        "misses": stats.misses,
        "unique_misses": stats.unique_misses,
        "read_ops": stats.read_ops,
        "read_bytes": stats.read_bytes,
        "rows": stats.rows,
        "capacity": stats.capacity,
        "allocated_bytes": stats.allocated_bytes,
    })
}

fn unavailable(reason: &str) -> Value {
    json!({"status": "unavailable", "reason": reason, "layers": null})
}

fn collect(model: &Deepseek41Model) -> Value {
    let mut layers = Vec::with_capacity(model.blocks.len());
    let mut available = false;
    let mut failed = false;
    for block in &model.blocks {
        let value = match block.moe.expert_cache_stats() {
            Ok(Some((routes, fills, bytes))) => {
                available = true;
                json!({"status": "available", "routes": routes, "fills": fills, "bytes": bytes})
            }
            Ok(None) => json!({"status": "unavailable", "reason": "no_staged_cache_counter"}),
            Err(_) => {
                failed = true;
                json!({"status": "unavailable", "reason": "counter_read_failed"})
            }
        };
        layers.push(json!({"layer": block.plan.index, "counter": value}));
    }
    json!({
        "status": if failed { "partial" } else if available { "available" } else { "unavailable" },
        "layers": layers,
        "startup_bank_upload_included": false,
        "read_scope": "diagnostic_boundary_d2h",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_or_missing_capture_never_creates_an_observer() {
        for enabled in [None, Some("0"), Some("true"), Some("")] {
            assert!(Observer::configured(enabled, Some("capture")).is_none());
        }
        for capture in [None, Some(""), Some("  ")] {
            assert!(Observer::configured(Some("1"), capture).is_none());
        }
        assert!(Observer::configured(Some("1"), Some("capture")).is_some());
    }

    #[test]
    fn one_sequence_remains_exclusive_during_decode() {
        let mut active = Active::default();
        active.begin_step([(1, true)]);
        active.begin_step([(1, false)]);
        assert!(active.sequences[&1].attributable());
        assert_eq!(active.next_epoch, 1);
    }

    #[test]
    fn sequentially_arriving_sequences_taint_both_until_release() {
        let mut active = Active::default();
        active.begin_step([(1, true)]);
        active.begin_step([(2, true)]);
        assert!(!active.sequences[&1].attributable());
        assert!(!active.sequences[&2].attributable());
        active.sequences.remove(&2);
        active.begin_step([(1, false)]);
        assert!(!active.sequences[&1].attributable());
    }

    #[test]
    fn batched_prompts_are_not_attributable_even_before_the_second_runs() {
        let mut active = Active::default();
        active.begin_step([(1, true), (2, true)]);
        assert!(active.sequences.values().all(|s| s.overlapping));
    }

    #[test]
    fn reused_sequence_id_gets_a_new_epoch() {
        let mut active = Active::default();
        active.begin_step([(1, true)]);
        let first = active.sequences.remove(&1).unwrap().epoch;
        active.begin_step([(1, true)]);
        assert!(active.sequences[&1].epoch > first);
        assert!(active.sequences[&1].attributable());
    }

    #[test]
    fn missing_or_repeated_prefill_invalidates_attribution() {
        let mut active = Active::default();
        active.begin_step([(1, false)]);
        assert!(!active.sequences[&1].attributable());
        let mut active = Active::default();
        active.begin_step([(1, true)]);
        active.begin_step([(1, true)]);
        assert!(!active.sequences[&1].attributable());
    }

    #[test]
    fn failed_observation_or_forward_cannot_be_attributed() {
        let mut observer = Observer::configured(Some("1"), Some("capture")).unwrap();
        observer.begin_step([(1, true)]);
        observer.record_snapshot_status(1, &unavailable("no_counter"));
        assert!(!observer.active.sequences[&1].attributable());
        let failed = Sequence {
            forward_failed: true,
            ..Sequence::default()
        };
        assert!(!failed.attributable());
    }
}
