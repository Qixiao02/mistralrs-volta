use super::{
    tests::{test_sequence_with_receiver, INACTIVE_LOGGER_INTERVAL},
    DefaultScheduler, DefaultSchedulerMethod, IntervalLogger, Scheduler, Sequence, SequenceState,
};
use crate::sampler::Logprobs;
use std::{collections::VecDeque, num::NonZeroUsize};

const VICTIM: usize = 10;
const GUEST: usize = 20;
const WAITER: usize = 30;
const PROMPT_LEN: usize = 4;
const TOKEN: u32 = 7;
const OUTPUT: &[u8] = b"token";
const RECURRENT_SLOT: usize = 3;

fn scheduler() -> DefaultScheduler<VecDeque<Sequence>> {
    let mut scheduler = DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::MIN));
    scheduler.set_supports_ragged_default_decode(true);
    scheduler
}

fn committed(seq: &mut Sequence) {
    seq.set_num_computed_tokens(PROMPT_LEN);
    seq.add_token(
        Logprobs {
            token: TOKEN,
            logprob: -0.25,
            bytes: None,
            top_logprobs: None,
        },
        OUTPUT.to_vec(),
        None,
    );
}

#[test]
fn parked_request_keeps_logical_admission_and_resumes_before_the_next_waiter() -> anyhow::Result<()>
{
    let mut scheduler = scheduler();
    let bridge: &mut dyn Scheduler = &mut scheduler;
    assert!(bridge.enable_active_ram());
    let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
    let (mut victim, _victim_rx) = test_sequence_with_receiver(VICTIM, PROMPT_LEN, None);
    committed(&mut victim);
    let responder = victim.responder();
    scheduler.add_seq(victim);
    assert_eq!(scheduler.active_ram_park_candidate(), None);
    for id in [GUEST, WAITER] {
        let (seq, _) = test_sequence_with_receiver(id, PROMPT_LEN, None);
        seq.set_state(SequenceState::Waiting);
        scheduler.add_seq(seq);
    }

    let bridge: &mut dyn Scheduler = &mut scheduler;
    assert_eq!(
        bridge.active_ram_park_candidate(),
        Some((VICTIM, PROMPT_LEN))
    );
    assert!(bridge.park_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);
    assert_eq!(bridge.active_ram_park_candidate(), None);
    assert_eq!(scheduler.logical_sequence_len(), 3);
    assert_eq!(scheduler.running_len(), 0);
    assert_eq!(scheduler.waiting_len(), 2);

    let guest = scheduler.schedule(&logger);
    assert!(guest.completion.is_empty());
    assert_eq!(guest.prompt.len(), 1);
    assert_eq!(*guest.prompt[0].id(), GUEST);
    assert_eq!(scheduler.active_ram_resume_candidate(), None);
    assert_eq!(scheduler.active_ram_parked_id(), Some(VICTIM));
    assert!(!scheduler.resume_active_ram(VICTIM, &mut |seq| {
        assert!(seq.is_none());
        Ok(false)
    })?);
    assert!(scheduler.cancel_sequence_ids(&[GUEST]).is_empty());
    scheduler.free_finished_sequence_groups();

    assert_eq!(scheduler.active_ram_resume_candidate(), Some(VICTIM));
    let bridge: &mut dyn Scheduler = &mut scheduler;
    assert!(bridge.resume_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);
    assert_eq!(bridge.active_ram_parked_id(), None);
    assert_eq!(scheduler.logical_sequence_len(), 2);
    assert_eq!(scheduler.waiting_len(), 1);
    let resumed = scheduler.schedule(&logger);
    assert!(resumed.prompt.is_empty());
    assert_eq!(resumed.completion.len(), 1);
    let seq = &resumed.completion[0];
    assert_eq!(*seq.id(), VICTIM);
    assert_eq!(seq.get_toks(), &[1, 1, 1, 1, TOKEN]);
    assert_eq!(seq.generated_len(), 1);
    assert_eq!(seq.num_computed_tokens(), PROMPT_LEN);
    assert_eq!(seq.completion_bytes(), OUTPUT);
    assert_eq!(seq.logprobs()[0].token, TOKEN);
    assert!(responder.same_channel(&seq.responder()));
    assert!(!seq.response_is_closed());
    Ok(())
}

#[test]
fn park_candidate_requires_a_sole_committed_completion_with_waiters() {
    let mut scheduler =
        DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(2).unwrap()));
    let (mut victim, _victim_rx) = test_sequence_with_receiver(VICTIM, PROMPT_LEN, None);
    committed(&mut victim);
    scheduler.add_seq(victim);
    let (waiter, _waiter_rx) = test_sequence_with_receiver(WAITER, PROMPT_LEN, None);
    waiter.set_state(SequenceState::Waiting);
    scheduler.add_seq(waiter);
    assert_eq!(scheduler.active_ram_park_candidate(), None);
    assert!(scheduler.enable_active_ram());
    let (guest, _guest_rx) = test_sequence_with_receiver(GUEST, PROMPT_LEN, None);
    scheduler.add_seq(guest);
    assert_eq!(scheduler.active_ram_park_candidate(), None);
    assert!(scheduler.cancel_sequence_ids(&[GUEST]).is_empty());
    scheduler.free_finished_sequence_groups();
    assert_eq!(
        scheduler.active_ram_park_candidate(),
        Some((VICTIM, PROMPT_LEN))
    );
    scheduler.running[0].return_raw_logits = true;
    assert_eq!(scheduler.active_ram_park_candidate(), None);
}

#[test]
fn active_ram_is_opt_in_and_a_negative_vote_keeps_the_current_queue() -> anyhow::Result<()> {
    let mut scheduler = scheduler();
    let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
    let (mut victim, _rx) = test_sequence_with_receiver(VICTIM, PROMPT_LEN, None);
    committed(&mut victim);
    scheduler.add_seq(victim);

    assert!(!scheduler.park_active_ram(VICTIM, &mut |seq| {
        assert!(seq.is_none());
        Ok(false)
    })?);
    assert!(scheduler.enable_active_ram());
    scheduler.running[0].set_state(SequenceState::RunningPrompt);
    assert!(!scheduler.park_active_ram(VICTIM, &mut |seq| {
        assert!(seq.is_none());
        Ok(false)
    })?);
    scheduler.running[0].set_state(SequenceState::RunningCompletion);

    assert!(!scheduler.park_active_ram(VICTIM, &mut |seq| {
        assert!(seq.is_some());
        Ok(false)
    })?);
    assert_eq!(scheduler.running_len(), 1);
    assert!(scheduler.park_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);
    let empty = scheduler.schedule(&logger);
    assert!(empty.completion.is_empty() && empty.prompt.is_empty());
    assert_eq!(scheduler.logical_sequence_len(), 1);
    assert_eq!(scheduler.active_ram_resume_candidate(), Some(VICTIM));

    assert!(!scheduler.resume_active_ram(GUEST, &mut |seq| {
        assert!(seq.is_none());
        Ok(false)
    })?);
    assert!(scheduler
        .resume_active_ram(VICTIM, &mut |seq| {
            assert!(seq.is_some());
            anyhow::bail!("restore rejected")
        })
        .is_err());
    assert_eq!(scheduler.running_len(), 0);
    assert_eq!(scheduler.active_ram_resume_candidate(), Some(VICTIM));
    assert!(scheduler.resume_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);
    assert_eq!(scheduler.active_ram_resume_candidate(), None);
    assert_eq!(scheduler.running_len(), 1);
    Ok(())
}

#[test]
fn cancelled_parked_requests_are_visible_to_the_existing_release_path_once() -> anyhow::Result<()> {
    for closed_response in [false, true] {
        let mut scheduler = scheduler();
        assert!(scheduler.enable_active_ram());
        let (mut victim, rx) = test_sequence_with_receiver(VICTIM, PROMPT_LEN, None);
        committed(&mut victim);
        victim.set_recurrent_state_idx(Some(RECURRENT_SLOT));
        scheduler.add_seq(victim);
        assert!(scheduler.park_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);

        if closed_response {
            drop(rx);
            assert_eq!(scheduler.cancel_closed_response_groups(), [VICTIM]);
            assert!(scheduler.cancel_closed_response_groups().is_empty());
        } else {
            assert_eq!(scheduler.cancel_sequence_ids(&[VICTIM, GUEST]), [GUEST]);
        }
        assert_eq!(scheduler.active_ram_resume_candidate(), None);
        assert_eq!(scheduler.get_finished_sequence_ids(), [VICTIM]);
        assert_eq!(
            scheduler.get_finished_recurrent_slots(),
            [(VICTIM, RECURRENT_SLOT)]
        );
        scheduler.free_finished_sequence_groups();
        assert_eq!(scheduler.logical_sequence_len(), 0);
        assert_eq!(scheduler.active_ram_parked_id(), None);
        assert!(scheduler.get_finished_sequence_ids().is_empty());
        assert!(scheduler.get_finished_recurrent_slots().is_empty());
    }
    Ok(())
}

#[test]
fn terminate_all_returns_exact_live_ids_in_all_active_ram_queues() -> anyhow::Result<()> {
    let mut scheduler = scheduler();
    let (mut victim, _victim_rx) = test_sequence_with_receiver(VICTIM, PROMPT_LEN, None);
    committed(&mut victim);
    scheduler.add_seq(victim);
    let (waiter, _waiter_rx) = test_sequence_with_receiver(WAITER, PROMPT_LEN, None);
    waiter.set_state(SequenceState::Waiting);
    scheduler.add_seq(waiter);

    let bridge: &mut dyn Scheduler = &mut scheduler;
    assert!(bridge.cancel_all_active_ram_sequences().is_empty());
    assert!(bridge.enable_active_ram());
    assert!(bridge.park_active_ram(VICTIM, &mut |seq| Ok(seq.is_some()))?);
    let (guest, _guest_rx) = test_sequence_with_receiver(GUEST, PROMPT_LEN, None);
    bridge.add_seq(guest);
    assert_eq!(
        bridge.cancel_all_active_ram_sequences(),
        [VICTIM, GUEST, WAITER]
    );
    assert!(bridge.cancel_all_active_ram_sequences().is_empty());
    assert_eq!(bridge.get_finished_sequence_ids().len(), 3);
    bridge.free_finished_sequence_groups();
    assert_eq!(bridge.logical_sequence_len(), 0);
    Ok(())
}
