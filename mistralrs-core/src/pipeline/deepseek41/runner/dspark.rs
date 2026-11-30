use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor};
use mistralrs_quant::Comm;
use sha2::{Digest, Sha256};

use super::{
    dspark_policy::{
        DraftLimits, GreedyCurrentRoundPolicy, ProfileDocument, ProposalPlan, PROFILE_DIGEST_BYTES,
        PROFILE_ENV, READY_VOTE_LANE,
    },
    dspark_trace::{RoundTrace, RoundTracer},
    kv_observe, Deepseek41Runner, StepRow,
};
use crate::models::deepseek41::{
    dspark::{
        DsparkModel, DsparkProposalOptions, DsparkState, BLOCK_SIZE, PROPOSAL_STATUS_BASE, WINDOW,
    },
    model::{Deepseek41Model, LogitRows, SegmentInput},
    state::{SeqState, VerifyTxn},
};
use crate::{
    ops::{cuda_top1_logits_f32_packed_batched_cached, CudaTop1LogitsWorkspace},
    sampler::Sampler,
};

const TIMING_ENV: &str = "DSV41_DSPARK_TIMING";
const DEVICE_PROPOSAL_ENV: &str = "MISTRALRS_V100_DSV41_DSPARK_DEVICE_PROPOSAL";
const DEVICE_PROPOSAL_FLAG: u32 = 1 << 1;
const DEVICE_UNSUPPORTED_FLAG: u32 = 1 << 2;

struct LoadedProfile {
    path: PathBuf,
    document: ProfileDocument,
    digest: [u8; PROFILE_DIGEST_BYTES],
    sha256: String,
}

fn load_policy(
    configured_prefix: usize,
    path: Option<&Path>,
) -> Result<(GreedyCurrentRoundPolicy, Option<LoadedProfile>)> {
    let Some(path) = path else {
        return Ok((
            GreedyCurrentRoundPolicy::new(configured_prefix, None)?,
            None,
        ));
    };
    ensure!(
        !path.as_os_str().is_empty(),
        "{PROFILE_ENV} must name a profile file"
    );
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading DSpark profile {}", path.display()))?;
    let document: ProfileDocument = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing DSpark profile {}", path.display()))?;
    let policy = document
        .policy(configured_prefix)
        .with_context(|| format!("validating DSpark profile {}", path.display()))?;
    let digest = Sha256::digest(&bytes);
    let sha256 = format!("{digest:x}");
    Ok((
        policy,
        Some(LoadedProfile {
            path: path.to_owned(),
            document,
            digest: digest.into(),
            sha256,
        }),
    ))
}

pub(super) struct DsparkRuntime {
    draft: DsparkModel,
    states: HashMap<usize, DsparkState>,
    tokens: usize,
    policy: GreedyCurrentRoundPolicy,
    profile_sha256: Option<String>,
    pending: Mutex<Option<Emission>>,
    discard: Mutex<HashSet<usize>>,
    stats: Statistics,
    timing: bool,
    device_continuation: bool,
    trace: RoundTracer,
    emitted: AtomicUsize,
    top1: Option<CudaTop1LogitsWorkspace>,
}

pub(crate) struct Emission {
    pub seq_id: usize,
    pub logits: Tensor,
}

#[derive(Default)]
struct Statistics {
    rounds: usize,
    accepted: [usize; BLOCK_SIZE + 1],
    emitted: usize,
    drafted: usize,
    verified: usize,
    generated_prefixes: [usize; BLOCK_SIZE + 1],
    verified_prefixes: [usize; BLOCK_SIZE + 1],
    round: Duration,
    draft: Duration,
    verify: Duration,
    commit: Duration,
}

impl DsparkRuntime {
    #[cfg(feature = "nccl")]
    pub(super) fn active_committed(
        &self,
        id: usize,
        position: usize,
    ) -> Result<
        Option<(
            &DsparkState,
            crate::models::deepseek41::dspark::state_snapshot::DsparkSnapshotLayout,
        )>,
    > {
        if self
            .pending
            .lock()
            .expect("DSpark emission mutex poisoned")
            .is_some()
            || self
                .discard
                .lock()
                .expect("DSpark release mutex poisoned")
                .contains(&id)
        {
            return Ok(None);
        }
        let Some(state) = self
            .states
            .get(&id)
            .filter(|state| state.end() == Some(position))
        else {
            return Ok(None);
        };
        Ok(Some((state, self.draft.snapshot_layout(Some(position))?)))
    }

    #[cfg(feature = "nccl")]
    pub(super) fn active_has_vacancy(&self, id: usize) -> bool {
        !self.states.contains_key(&id) && self.states.len() < self.states.capacity()
    }

    #[cfg(feature = "nccl")]
    pub(super) fn publish_active_draft(&mut self, id: usize, draft: DsparkState) {
        debug_assert!(self.active_has_vacancy(id));
        self.states.insert(id, draft);
    }

    pub(super) fn release(&mut self, ids: &[usize]) -> Vec<usize> {
        let mut discard = self.discard.lock().expect("DSpark release mutex poisoned");
        let discarded = ids
            .iter()
            .copied()
            .filter(|id| discard.remove(id))
            .collect();
        for id in ids {
            self.states.remove(id);
        }
        if !ids.is_empty() && self.stats.rounds > 0 {
            tracing::info!(
                target: "dsv41_dspark",
                rounds = self.stats.rounds,
                accepted = ?self.stats.accepted,
                committed_output_tokens = self.stats.emitted,
                emitted_tokens = self.emitted.load(Ordering::Relaxed),
                drafted_tokens = self.stats.drafted,
                generated_prefixes = ?self.stats.generated_prefixes,
                draft_query_rows = self.stats.rounds * BLOCK_SIZE,
                verified_rows = self.stats.verified,
                verified_prefixes = ?self.stats.verified_prefixes,
                round_ms = self.stats.round.as_secs_f64() * 1000.,
                draft_ms = self.stats.draft.as_secs_f64() * 1000.,
                verify_ms = self.stats.verify.as_secs_f64() * 1000.,
                commit_ms = self.stats.commit.as_secs_f64() * 1000.,
                synchronized_timing = self.timing,
                "DeepSeek-V4.1 DSpark cumulative decode statistics"
            );
        }
        discarded
    }
}

impl Deepseek41Runner {
    pub(in crate::pipeline::deepseek41) fn dspark_profile_requested() -> bool {
        std::env::var_os(PROFILE_ENV).is_some()
    }

    pub(in crate::pipeline::deepseek41) fn configure_dspark(
        &mut self,
        path: &Path,
        tokens: usize,
        comm: &Arc<Comm>,
    ) -> Result<()> {
        ensure!(
            [1, 3, 5].contains(&tokens),
            "DSpark prefix must be 1, 3 or 5"
        );
        ensure!(
            self.stage.is_none(),
            "DSpark requires a complete target segment"
        );
        let profile_path = std::env::var_os(PROFILE_ENV).map(PathBuf::from);
        let (policy, profile) = load_policy(tokens, profile_path.as_deref())?;
        let device_continuation = std::env::var(DEVICE_PROPOSAL_ENV).as_deref() == Ok("1");
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let supported = matches!(comm.as_ref(), Comm::Nccl(nccl)
            if self.model.device.as_cuda_device().is_ok_and(|device|
                Arc::ptr_eq(&nccl.inner().stream(), &device.cuda_stream())))
            && matches!(self.model.tp.world, 4 | 8)
            && self.model.config.vocab_size < PROPOSAL_STATUS_BASE as usize;
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        let supported = false;
        let flags = u32::from(profile.is_some())
            | (u32::from(device_continuation) * DEVICE_PROPOSAL_FLAG)
            | (u32::from(device_continuation && !supported) * DEVICE_UNSUPPORTED_FLAG);
        let mut identity = vec![tokens as u32, flags];
        identity.extend(
            profile
                .as_ref()
                .map(|profile| profile.digest)
                .unwrap_or([0; PROFILE_DIGEST_BYTES])
                .map(u32::from),
        );
        let root_identity = root_tokens(&self.model, &identity)?;
        ensure!(
            all_ranks_ready(&self.model, identity == root_identity)?,
            "DSpark policy configuration differs across tensor parallel ranks"
        );
        ensure!(
            !device_continuation || supported,
            "DSpark device continuation requires V100 NCCL TP4 and the bounded vocabulary"
        );
        let profile_sha256 = profile.as_ref().map(|profile| profile.sha256.clone());
        if let Some(profile) = &profile {
            tracing::info!(
                target: "dsv41_dspark",
                verification_policy = "greedy_current_round",
                profile_path = %profile.path.display(),
                profile_sha256 = %profile.sha256,
                fallback_prefix = profile.document.fallback_prefix,
                context_min_tokens = profile.document.context_range.min_tokens,
                context_max_tokens = profile.document.context_range.max_tokens,
                temperatures = ?profile.document.temperatures,
                measured_costs = ?profile.document.costs,
                provenance = ?profile.document.provenance,
                "DeepSeek-V4.1 adaptive verification profile loaded"
            );
        }
        if self.kv_observe {
            kv_observe::emit(&self.states, &self.model, "before_draft_load", &[]);
        }
        let draft = DsparkModel::load(path, &self.model, comm)?;
        self.dspark = Some(DsparkRuntime {
            draft,
            states: HashMap::new(),
            tokens,
            policy,
            profile_sha256,
            pending: Mutex::new(None),
            discard: Mutex::new(HashSet::new()),
            stats: Statistics::default(),
            timing: std::env::var(TIMING_ENV).as_deref() == Ok("1"),
            device_continuation,
            trace: RoundTracer::from_env(self.model.tp.rank),
            emitted: AtomicUsize::new(0),
            top1: None,
        });
        if self.kv_observe {
            kv_observe::emit(&self.states, &self.model, "after_draft_load", &[]);
        }
        if device_continuation {
            tracing::info!(
                target: "dsv41_dspark",
                "DeepSeek-V4.1 DSpark device proposal continuation enabled"
            );
        }
        tracing::info!(
            checkpoint = %path.display(),
            verification_prefix = tokens,
            verification_policy = if profile.is_some() { "greedy_current_round" } else { "fixed_prefix" },
            "DeepSeek-V4.1 native DSpark enabled"
        );
        Ok(())
    }

    pub(super) fn seed_dspark(&mut self, seq_id: usize, target: &SeqState) -> Result<()> {
        let Some(runtime) = &mut self.dspark else {
            return Ok(());
        };
        let Some(taps) = &target.dspark_taps else {
            runtime.states.remove(&seq_id);
            return Ok(());
        };
        let end = runtime.states.get(&seq_id).and_then(DsparkState::end);
        let (start, hidden) = match end {
            Some(end) if end == target.position => return Ok(()),
            Some(end) if end < target.position => (end, taps.range(end, target.position)?),
            _ => {
                runtime.states.remove(&seq_id);
                let Some((start, hidden)) = taps.tail()? else {
                    return Ok(());
                };
                if start > target.position.saturating_sub(WINDOW)
                    || start + hidden.dim(0)? != target.position
                {
                    return Ok(());
                }
                (start, hidden)
            }
        };
        runtime
            .draft
            .seed(runtime.states.entry(seq_id).or_default(), &hidden, start)?;
        Ok(())
    }

    pub(super) fn run_dspark(&mut self, row: &StepRow, budget: usize) -> Result<Option<Tensor>> {
        let Some(runtime) = &mut self.dspark else {
            return Ok(None);
        };
        let round_started = Instant::now();
        let ready = budget > 0
            && row.tokens.len() == 1
            && runtime.states.get(&row.seq_id).and_then(DsparkState::end) == Some(row.start);
        let (limits, plan) = if ready {
            let slot = self.states.resident(row.seq_id).with_context(|| {
                format!(
                    "sequence {} has no model state: it was freed or never prefilled",
                    row.seq_id
                )
            })?;
            if slot.state.position != row.start {
                runtime.states.remove(&row.seq_id);
                anyhow::bail!("DSpark target position mismatch");
            }
            let limits = DraftLimits {
                remaining_draft_budget: budget,
                position: row.start,
                context_capacity: slot.capacity,
            };
            (limits, runtime.policy.proposal_plan(limits))
        } else {
            (
                DraftLimits {
                    remaining_draft_budget: 0,
                    position: row.start,
                    context_capacity: 0,
                },
                ProposalPlan::Fixed { prefix: 0 },
            )
        };
        if !agree_dspark_round(&self.model, ready, plan)? {
            return Ok(None);
        }
        let generated_k = plan.generated_k();
        if generated_k == 0 {
            return Ok(None);
        }
        let mut slot = self.states.checkout(row.seq_id)?;
        let result = (|| {
            let state = runtime
                .states
                .get(&row.seq_id)
                .context("DSpark state missing")?;
            ensure!(
                state.end() == Some(row.start),
                "DSpark draft context is not committed"
            );
            let started = Instant::now();
            let proposal = runtime.draft.propose_with_continuation(
                state,
                DsparkProposalOptions {
                    anchor: row.tokens[0],
                    position: row.start,
                    max_tokens: generated_k,
                    collect_confidence: runtime.trace.enabled()
                        || (self.model.tp.rank == 0 && plan.collect_confidence()),
                },
                &self.model,
                runtime.device_continuation,
            )?;
            ensure!(
                proposal.tokens.len() == generated_k,
                "DSpark returned too few draft tokens"
            );
            let gathered_head = self
                .model
                .head
                .as_ref()
                .is_some_and(|head| head.gather.is_some());
            let mut proposal_error = proposal.device_error.map(anyhow::Error::msg);
            let (prefix, proposed) = if plan.collect_confidence() {
                let local_choice = if self.model.tp.rank == 0 && proposal_error.is_none() {
                    match runtime
                        .policy
                        .choose_verification(limits, &proposal.confidence)
                    {
                        Ok(choice) => choice.verified_k,
                        Err(error) if runtime.device_continuation => {
                            proposal_error = Some(error.into());
                            0
                        }
                        Err(error) => return Err(error.into()),
                    }
                } else {
                    0
                };
                let mut local_proposal = Vec::with_capacity(generated_k + 1);
                local_proposal.push(local_choice as u32);
                local_proposal.extend_from_slice(&proposal.tokens);
                let root_proposal = proposal_tokens(
                    &self.model,
                    &local_proposal,
                    runtime.device_continuation,
                    proposal_error,
                )?;
                let root_choice = root_proposal[0] as usize;
                plan.validate_verification(root_choice)?;
                (root_choice, root_proposal[1..=root_choice].to_vec())
            } else if !runtime.device_continuation && gathered_head {
                if let Some(error) = proposal_error {
                    return Err(error);
                }
                (generated_k, proposal.tokens[..generated_k].to_vec())
            } else {
                (
                    generated_k,
                    proposal_tokens(
                        &self.model,
                        &proposal.tokens[..generated_k],
                        runtime.device_continuation,
                        proposal_error,
                    )?,
                )
            };
            let draft_time = started.elapsed();
            let mut ids = Vec::with_capacity(prefix + 1);
            ids.push(row.tokens[0]);
            ids.extend_from_slice(&proposed);
            let started = Instant::now();
            let mut txn = VerifyTxn::begin(&mut slot.state, ids.len())?;
            let logits = self
                .model
                .forward(
                    SegmentInput {
                        start: row.start,
                        tokens: Some(&ids),
                        stream: None,
                    },
                    LogitRows::All,
                    txn.state(),
                )?
                .logits
                .context("DSpark verification produced no logits")?;
            let target_tokens = greedy_tokens(&logits, &mut runtime.top1)?;
            ensure!(
                target_tokens.len() == ids.len(),
                "DSpark verification row count mismatch"
            );
            let target_tokens = if gathered_head {
                target_tokens
            } else {
                root_tokens(&self.model, &target_tokens)?
            };
            let accepted = proposed
                .iter()
                .zip(&target_tokens)
                .take_while(|(draft, target)| draft == target)
                .count();
            let keep_rows = accepted + 1;
            let verify_time = started.elapsed();
            let started = Instant::now();
            txn.commit(keep_rows)?;
            let taps = slot
                .state
                .dspark_taps
                .as_ref()
                .context("DSpark target taps disappeared")?;
            runtime.draft.seed(
                runtime
                    .states
                    .get_mut(&row.seq_id)
                    .context("DSpark state missing")?,
                &taps.range(row.start, slot.state.position)?,
                row.start,
            )?;
            if runtime.timing {
                self.model.device.synchronize()?;
            }
            let commit_time = started.elapsed();
            let committed_logits = logits.narrow(0, 0, keep_rows)?.contiguous()?;
            *runtime
                .pending
                .lock()
                .expect("DSpark emission mutex poisoned") = Some(Emission {
                seq_id: row.seq_id,
                logits: committed_logits,
            });
            runtime.stats.rounds += 1;
            runtime.stats.accepted[accepted] += 1;
            runtime.stats.emitted += keep_rows;
            runtime.stats.drafted += proposal.tokens.len();
            runtime.stats.verified += ids.len();
            runtime.stats.generated_prefixes[proposal.tokens.len()] += 1;
            runtime.stats.verified_prefixes[prefix] += 1;
            let round_time = round_started.elapsed();
            runtime.stats.round += round_time;
            runtime.stats.draft += draft_time;
            runtime.stats.verify += verify_time;
            runtime.stats.commit += commit_time;
            runtime.trace.emit(RoundTrace {
                seq_id: row.seq_id,
                round: runtime.stats.rounds,
                start: row.start,
                configured_k: runtime.tokens,
                verification_policy: runtime.policy.mode(plan),
                profile_sha256: runtime.profile_sha256.as_deref(),
                generated_k: proposal.tokens.len(),
                verified_k: prefix,
                raw_confidence: &proposal.confidence,
                accepted_count: accepted,
                remaining_budget: budget,
                draft_ms: draft_time.as_secs_f64() * 1000.,
                verify_ms: verify_time.as_secs_f64() * 1000.,
                commit_ms: commit_time.as_secs_f64() * 1000.,
                round_ms: round_time.as_secs_f64() * 1000.,
                synchronized_timing: runtime.timing,
            });
            Ok(Some(logits.narrow(0, 0, 1)?))
        })();
        if result.is_ok() {
            self.states.put_back(row.seq_id, slot);
        } else {
            runtime.states.remove(&row.seq_id);
        }
        result
    }

    pub(in crate::pipeline::deepseek41) fn take_dspark_emission(&self) -> Option<Emission> {
        self.dspark
            .as_ref()?
            .pending
            .lock()
            .expect("DSpark emission mutex poisoned")
            .take()
    }

    pub(in crate::pipeline::deepseek41) fn discard_dspark_tail(&self, seq_id: usize) {
        if let Some(runtime) = &self.dspark {
            runtime
                .discard
                .lock()
                .expect("DSpark release mutex poisoned")
                .insert(seq_id);
        }
    }

    pub(in crate::pipeline::deepseek41) fn record_dspark_emitted(&self, count: usize) {
        if let Some(runtime) = &self.dspark {
            runtime.emitted.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(in crate::pipeline::deepseek41) fn agree_dspark_emitted(&self, count: usize) -> Result<()> {
        let root = root_tokens(&self.model, &[count as u32])?;
        ensure!(
            all_ranks_ready(&self.model, root == [count as u32])?,
            "DSpark output consumption differs across tensor parallel ranks"
        );
        Ok(())
    }

    pub(super) fn reset_dspark(&mut self, seq_id: usize) {
        if let Some(runtime) = &mut self.dspark {
            runtime.states.remove(&seq_id);
        }
    }
}

fn greedy_tokens(
    logits: &Tensor,
    workspace: &mut Option<CudaTop1LogitsWorkspace>,
) -> candle_core::Result<Vec<u32>> {
    cuda_top1_logits_f32_packed_batched_cached(logits, workspace)?
        .into_iter()
        .map(Sampler::cuda_top1_token)
        .collect()
}

fn all_ranks_ready(model: &Deepseek41Model, ready: bool) -> Result<bool> {
    if model.tp.world == 1 {
        return Ok(ready);
    }
    let flag = Tensor::from_slice(&[f32::from(u8::from(ready))], 1, &model.device)?;
    Ok(model.reduce.sum(&flag)?.to_vec1::<f32>()?[0] == model.tp.world as f32)
}

fn agree_dspark_round(model: &Deepseek41Model, ready: bool, plan: ProposalPlan) -> Result<bool> {
    if model.tp.world == 1 {
        return Ok(ready);
    }
    let (bin, mut vote) = plan.rank_vote();
    if ready {
        vote[READY_VOTE_LANE] = 1.;
    }
    let vote = Tensor::from_slice(&vote, vote.len(), &model.device)?;
    let reduced = model.reduce.sum(&vote)?.to_vec1::<f32>()?;
    let world = model.tp.world as f32;
    if reduced[READY_VOTE_LANE] != world {
        return Ok(false);
    }
    ensure!(
        reduced[bin] == world,
        "DSpark proposal plans differ across tensor parallel ranks"
    );
    Ok(true)
}

fn root_tokens(model: &Deepseek41Model, values: &[u32]) -> Result<Vec<u32>> {
    if model.tp.world == 1 {
        return Ok(values.to_vec());
    }
    Ok(root_token_packet(model, values, 0.)?
        .into_iter()
        .map(|value| value as u32)
        .collect())
}

fn proposal_tokens(
    model: &Deepseek41Model,
    values: &[u32],
    device_continuation: bool,
    error: Option<anyhow::Error>,
) -> Result<Vec<u32>> {
    if !device_continuation {
        return root_tokens(model, values);
    }
    // Four status votes plus a vocabulary ID fit exactly in the existing F32 word.
    let status = PROPOSAL_STATUS_BASE as f32;
    let local_status = if error.is_some() { status } else { 0. };
    let packet = root_token_packet(model, values, local_status)?;
    if packet[0] >= status {
        return Err(error.unwrap_or_else(|| {
            anyhow::anyhow!("DSpark device proposal failed on a tensor parallel rank")
        }));
    }
    Ok(packet.into_iter().map(|value| value as u32).collect())
}

fn root_token_packet(model: &Deepseek41Model, values: &[u32], status: f32) -> Result<Vec<f32>> {
    let mut local = values
        .iter()
        .map(|&token| if model.tp.rank == 0 { token as f32 } else { 0. })
        .collect::<Vec<_>>();
    if status != 0. {
        local[0] += status;
    }
    Ok(model
        .reduce
        .sum(&Tensor::from_vec(local, values.len(), &model.device)?)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?)
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    const TEST_VOCAB: usize = 4097;

    #[test]
    #[ignore = "requires CUDA"]
    fn verification_greedy_matches_sampler_ties_across_rows_and_reuse() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let maxima = [
            (1, 1024),
            (2047, 2048),
            (31, 3072),
            (0, 4096),
            (127, 256),
            (4096, 4096),
        ];
        let rows = maxima
            .iter()
            .map(|&(first, second)| {
                let mut row = vec![-10.0f32; TEST_VOCAB];
                row[first] = 5.0;
                row[second] = 5.0;
                row
            })
            .collect::<Vec<_>>();
        let mut workspace = None;
        for count in [6, 4, 2, 1, 6] {
            let logits = Tensor::from_vec(rows[..count].concat(), (count, TEST_VOCAB), &device)?;
            let tokens = greedy_tokens(&logits, &mut workspace)?;
            assert_eq!(
                tokens,
                maxima[..count]
                    .iter()
                    .map(|&(first, _)| first as u32)
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn verification_greedy_rejects_invalid_logits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut workspace = None;
        for row in [
            [1.0f32, f32::NAN, 3.0],
            [1.0, f32::INFINITY, 3.0],
            [f32::NEG_INFINITY; 3],
        ] {
            let logits = Tensor::from_vec(row.to_vec(), (1, row.len()), &device)?;
            assert!(greedy_tokens(&logits, &mut workspace).is_err());
        }
        Ok(())
    }
}
