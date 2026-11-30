use std::{sync::Arc, time::Instant};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor};
use mistralrs_quant::Comm;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::super::Deepseek41Runner;
use super::{ActiveCommand, TP_RANKS};
use crate::{
    models::deepseek41::dspark::WINDOW,
    ops::{cuda_top1_logits_f32_packed_batched_cached, CudaTop1LogitsWorkspace},
    pipeline::deepseek41::{pipeline::Deepseek41Pipeline, StepRow},
    sampler::{Logprobs, Sampler},
    sequence::{SeqStepType, Sequence, SequenceGroup, SequenceRecognizer, SequenceState},
    utils::memory_usage::MemoryUsage,
};

const RESIDENT_ID: usize = 1;
const RESTORED_ID: usize = 2;
const REJECTING_RANK: usize = TP_RANKS - 1;
const REJECT_PARK: u64 = 1;
const PARK: u64 = 2;
const REJECT_RESTORE: u64 = 3;
const RESTORE: u64 = 4;

#[derive(Default)]
struct Emissions {
    tokens: Vec<u32>,
    bits: Vec<u32>,
    rows_per_step: Vec<usize>,
    native_steps: usize,
}

impl Emissions {
    fn capture(
        &mut self,
        seq: &mut Sequence,
        logits: &Tensor,
        top1: &mut Option<CudaTop1LogitsWorkspace>,
    ) -> Result<()> {
        let logits = logits.to_dtype(DType::F32)?;
        let values = logits.flatten_all()?.to_vec1::<f32>()?;
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
        self.bits.extend(values.into_iter().map(f32::to_bits));
        let tokens = cuda_top1_logits_f32_packed_batched_cached(&logits, top1)?;
        self.rows_per_step.push(tokens.len());
        for packed in tokens {
            let token = Sampler::cuda_top1_token(packed)?;
            self.tokens.push(token);
            ensure!(
                seq.add_token(
                    Logprobs {
                        token,
                        logprob: 0.,
                        bytes: None,
                        top_logprobs: None,
                    },
                    Vec::new(),
                    None,
                )
                .is_none(),
                "diagnostic emission unexpectedly stopped"
            );
        }
        Ok(())
    }

    fn compare(&self, actual: &Self, stage: &str) -> Result<()> {
        ensure!(
            self.tokens == actual.tokens
                && self.rows_per_step == actual.rows_per_step
                && self.native_steps == actual.native_steps,
            "{stage}: token IDs or native emission boundaries differ"
        );
        ensure!(
            self.bits.len() == actual.bits.len(),
            "{stage}: logit extent differs"
        );
        ensure!(
            self.bits == actual.bits,
            "{stage}: first different float at {:?}",
            self.bits.iter().zip(&actual.bits).position(|(a, b)| a != b)
        );
        Ok(())
    }
}

fn sequence(id: usize, prompt: &[u32]) -> Result<Sequence> {
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    let sampler = Sampler::new(
        None,
        0,
        None,
        None,
        None,
        None,
        None,
        1,
        1.,
        0.,
        Default::default(),
        vec![],
    )?;
    let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
        1, false, true, None,
    )));
    Ok(Sequence::new_waiting(
        prompt.to_vec(),
        String::new(),
        id,
        0,
        0,
        tx,
        sampler,
        vec![],
        vec![],
        None,
        false,
        false,
        group,
        0,
        0,
        SequenceRecognizer::None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        SeqStepType::PromptAndDecode,
        None,
        None,
        None,
        false,
        true,
        vec![],
        None,
    ))
}

fn step(
    runner: &mut Deepseek41Runner,
    seq: &mut Sequence,
    remaining: usize,
    trace: &mut Emissions,
    top1: &mut Option<CudaTop1LogitsWorkspace>,
) -> Result<()> {
    let seq_id = *seq.id();
    let start = seq.get_toks().len() - 1;
    let row = StepRow {
        seq_id,
        prompt: false,
        start,
        tokens: vec![seq.get_toks()[start]],
        capacity: 0,
        images: None,
    };
    let logits = runner.run_with_speculation(&[row], &[remaining - 1])?;
    let (logits, native) = match runner.take_dspark_emission() {
        Some(emission) => {
            ensure!(
                emission.seq_id == seq_id,
                "DSpark emission belongs to another sequence"
            );
            (emission.logits, true)
        }
        None => (logits, false),
    };
    let emitted = logits.dim(0)?;
    ensure!(
        (1..=remaining).contains(&emitted),
        "invalid emission extent"
    );
    trace.capture(seq, &logits, top1)?;
    if native {
        trace.native_steps += 1;
        runner.record_dspark_emitted(emitted);
        runner.agree_dspark_emitted(emitted)?;
    }
    ensure!(
        seq.get_toks().len() == start + emitted + 1,
        "emission did not commit"
    );
    Ok(())
}

fn prefill_and_commit(
    runner: &mut Deepseek41Runner,
    id: usize,
    prompt: &[u32],
    capacity: usize,
    draft_prefix: usize,
    top1: &mut Option<CudaTop1LogitsWorkspace>,
) -> Result<(Sequence, Emissions)> {
    let mut seq = sequence(id, prompt)?;
    let mut trace = Emissions::default();
    let logits = runner.run_with_speculation(
        &[StepRow {
            seq_id: id,
            prompt: true,
            start: 0,
            tokens: prompt.to_vec(),
            capacity,
            images: None,
        }],
        &[0],
    )?;
    trace.capture(&mut seq, &logits, top1)?;
    seq.set_state(SequenceState::RunningCompletion);
    step(runner, &mut seq, draft_prefix + 1, &mut trace, top1)?;
    ensure!(
        trace.native_steps == 1,
        "warm-up did not commit a native DSpark step"
    );
    Ok((seq, trace))
}

fn continuation(
    runner: &mut Deepseek41Runner,
    seq: &mut Sequence,
    outputs: usize,
    top1: &mut Option<CudaTop1LogitsWorkspace>,
) -> Result<Emissions> {
    let mut trace = Emissions::default();
    while trace.tokens.len() < outputs {
        let remaining = outputs - trace.tokens.len();
        step(runner, seq, remaining, &mut trace, top1)?;
    }
    ensure!(
        trace.native_steps > 0,
        "no native DSpark continuation executed"
    );
    Ok(trace)
}

fn resident(runner: &Deepseek41Runner, command: ActiveCommand) -> Result<(usize, usize)> {
    let target = &runner
        .states
        .resident(command.seq_id)
        .context("missing resident target")?
        .state;
    let window = runner.model().config.window_size;
    ensure!(
        target.position == command.position
            && !target.windows.is_empty()
            && target
                .windows
                .values()
                .all(|ring| ring.seen() == command.position && ring.valid() == window),
        "target did not commit a wrapped window"
    );
    let (_, draft) = runner
        .dspark
        .as_ref()
        .context("missing DSpark runtime")?
        .active_committed(command.seq_id, command.position)?
        .context("missing committed resident draft")?;
    Ok((
        target.kv_allocation_bytes(),
        draft.memory().restored_window_bytes,
    ))
}

fn parked(runner: &Deepseek41Runner, id: usize) -> bool {
    runner
        .active_ram
        .as_ref()
        .is_some_and(|active| active.is_parked(id))
        && !runner.states.contains(id)
        && runner
            .dspark
            .as_ref()
            .is_some_and(|draft| draft.active_has_vacancy(id))
}

fn charges(runner: &Deepseek41Runner) -> Result<(usize, usize)> {
    Ok(runner
        .snapshots
        .as_ref()
        .context("missing RAM snapshot store")?
        .active_ram_store()
        .active_ram_test_charges())
}

fn device_free(runner: &Deepseek41Runner) -> Result<Option<usize>> {
    let device = &runner.model().device;
    device.synchronize()?;
    Ok(MemoryUsage
        .query(device)
        .ok()
        .map(|usage| usage.available()))
}

fn hash_words(words: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in words {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

pub(crate) fn run_active_ram_diagnostic(
    pipeline: &mut Deepseek41Pipeline,
    comm: Arc<Comm>,
    prompt: &[u32],
    capacity: usize,
    outputs: usize,
    draft_prefix: usize,
) -> Result<Value> {
    let runner = &mut pipeline.runner;
    let rank = runner.model().tp.rank;
    ensure!(
        prompt.len() > WINDOW.max(runner.model().config.window_size),
        "the prompt must wrap the target and draft rings"
    );
    runner.setup_active_ram_experiment(comm)?;
    runner.warm_active_ram_experiment()?;
    let mut top1 = None;
    let (mut control, control_warm) = prefill_and_commit(
        runner,
        RESIDENT_ID,
        prompt,
        capacity,
        draft_prefix,
        &mut top1,
    )?;
    let control_trace = continuation(runner, &mut control, outputs, &mut top1)?;
    runner.release(&[RESIDENT_ID]);
    let (mut trial, trial_warm) = prefill_and_commit(
        runner,
        RESTORED_ID,
        prompt,
        capacity,
        draft_prefix,
        &mut top1,
    )?;
    control_warm.compare(&trial_warm, "before park")?;
    let position = trial.get_toks().len() - 1;
    let before_park = device_free(runner)?;
    let reject_seq = if rank == REJECTING_RANK {
        &control
    } else {
        &trial
    };
    let rejected_park = ActiveCommand {
        operation: REJECT_PARK,
        seq_id: RESTORED_ID,
        generation: REJECT_PARK,
        position,
    };
    let resident_bytes = resident(runner, rejected_park)?;
    let idle_slots = runner.states.free();
    let idle_charge = charges(runner)?;
    ensure!(
        idle_charge == (0, 0),
        "test begins with charged host snapshots"
    );
    ensure!(
        !runner.park_active_ram_after_step(Some(reject_seq), rejected_park)?,
        "one rank rejected park but the vote published it"
    );
    ensure!(
        resident(runner, rejected_park)? == resident_bytes && charges(runner)? == idle_charge,
        "rejected park changed resident target/draft or retained a charge"
    );
    let accepted_park = ActiveCommand {
        operation: PARK,
        generation: PARK,
        ..rejected_park
    };
    let started = Instant::now();
    let published = runner.park_active_ram_after_step(Some(&trial), accepted_park)?;
    let accepted_park_wall_ms = started.elapsed().as_secs_f64() * 1000.;
    ensure!(published, "unanimous park failed");
    let lease_charge = charges(runner)?;
    ensure!(
        parked(runner, RESTORED_ID)
            && runner.states.free() == idle_slots
            && lease_charge.0 > 0
            && lease_charge.1 > 0,
        "park did not release resident target/draft and retain the payload and restore staging"
    );
    let while_parked = device_free(runner)?;
    let rejected_restore = ActiveCommand {
        operation: REJECT_RESTORE,
        ..accepted_park
    };
    ensure!(
        !runner.resume_active_ram(Some(reject_seq), rejected_restore)?,
        "one rank rejected restore but the vote published it"
    );
    ensure!(
        parked(runner, RESTORED_ID) && charges(runner)? == lease_charge,
        "rejected restore lost the recovery lease or retained staging"
    );
    let accepted_restore = ActiveCommand {
        operation: RESTORE,
        ..accepted_park
    };
    let started = Instant::now();
    let published = runner.resume_active_ram(Some(&trial), accepted_restore)?;
    let accepted_restore_wall_ms = started.elapsed().as_secs_f64() * 1000.;
    ensure!(published, "retry could not restore");
    let restored_bytes = resident(runner, accepted_restore)?;
    ensure!(
        !runner.active_ram.as_ref().unwrap().is_parked(RESTORED_ID)
            && charges(runner)? == idle_charge,
        "successful retry left a charged lease"
    );
    let after_restore = device_free(runner)?;
    let trial_trace = continuation(runner, &mut trial, outputs, &mut top1)?;
    control_trace.compare(&trial_trace, "after restore")?;
    runner.release(&[RESTORED_ID]);
    let hashes = [
        hash_words(&trial_warm.bits),
        hash_words(&trial_trace.bits),
        hash_words(&trial_trace.tokens),
    ];
    Ok(json!({
        "rank": rank,
        "world": TP_RANKS,
        "layers": runner.model().spec.layers().len(),
        "prompt_tokens": prompt.len(),
        "park_position": position,
        "rejected_rank": REJECTING_RANK,
        "checks": {
            "warm_vote": true,
            "rejected_park_preserved_target_and_draft": true,
            "unanimous_park_dropped_target_and_draft": true,
            "rejected_restore_preserved_lease": true,
            "retry_restored_target_and_draft": true,
            "continuation_logits_and_token_ids_bit_exact": true,
        },
        "resident_target_bytes": resident_bytes.0,
        "resident_draft_bytes": resident_bytes.1,
        "parked_host_payload_bytes": lease_charge.0,
        "parked_host_restore_staging_bytes": lease_charge.1,
        "accepted_park_wall_ms": accepted_park_wall_ms,
        "accepted_restore_wall_ms": accepted_restore_wall_ms,
        "restored_target_bytes": restored_bytes.0,
        "restored_draft_bytes": restored_bytes.1,
        "device_free_bytes_observed": {
            "before_park": before_park,
            "parked": while_parked,
            "restored": after_restore,
        },
        "continuation_tokens": trial_trace.tokens,
        "continuation_logit_values": trial_trace.bits.len(),
        "native_emission_rows": trial_trace.rows_per_step,
        "native_steps": trial_trace.native_steps,
        "hashes": hashes,
    }))
}
