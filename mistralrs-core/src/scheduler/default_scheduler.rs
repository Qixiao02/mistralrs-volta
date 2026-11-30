use std::{
    collections::{BTreeMap, VecDeque},
    num::NonZeroUsize,
    sync::{atomic::Ordering, Arc},
};

use crate::{
    engine::{IntervalLogger, TERMINATE_ALL_NEXT_STEP},
    paged_attention::KVCacheManager,
    scheduler::modality_signature,
    sequence::{Sequence, SequenceState, StopReason},
};

use super::{Scheduler, SchedulerOutput};

pub trait FcfsBacker: Default {
    fn new() -> Self;
    fn add(&mut self, item: Sequence);
    fn into_iter(self) -> impl Iterator<Item = Sequence>;
    fn len(&self) -> usize;
    fn sort_ascending_ids(&mut self);
}

impl FcfsBacker for VecDeque<Sequence> {
    fn new() -> Self {
        Self::new()
    }
    fn add(&mut self, item: Sequence) {
        self.push_back(item)
    }
    fn into_iter(self) -> impl Iterator<Item = Sequence> {
        <Self as IntoIterator>::into_iter(self)
    }
    fn sort_ascending_ids(&mut self) {
        let slice = self.make_contiguous();
        slice.sort_by_key(|seq| *seq.id());
    }
    fn len(&self) -> usize {
        VecDeque::len(self)
    }
}

pub struct DefaultSchedulerOutput<'a> {
    pub completion: Box<[&'a mut Sequence]>,
    pub prompt: Box<[&'a mut Sequence]>,
}

/// The scheduler method controld how sequences are scheduled during each
/// step of the engine. For each scheduling step, the scheduler method is used if there
/// are not only running, only waiting sequences, or none. If is it used, then it
/// is used to allow waiting sequences to run.
#[derive(Clone)]
pub enum DefaultSchedulerMethod {
    Fixed(NonZeroUsize),
}

pub struct BucketedSeqs<Backer: FcfsBacker> {
    running: Vec<Sequence>,
    waiting: Backer,
}

pub trait BucketingManager<Backer: FcfsBacker>: Send + Sync {
    /// Bucket and waitlist running input sequences, returning the newly running sequences.
    fn bucket_and_waitlist_seqs_waiting(
        &mut self,
        running: Vec<Sequence>,
        waiting: Backer,
        discrete: bool,
        batching: DefaultBatching,
    ) -> BucketedSeqs<Backer>;
}

#[derive(Clone, Copy, Default)]
pub struct DefaultBatching {
    requires_uniform_media_batch: bool,
    ragged_decode: bool,
    prefill_quantum: bool,
}

// (cache length, media bucket, sequence offset, raw request, separate completion)
type BucketKey = (usize, u8, usize, Option<usize>, bool);

#[derive(Default)]
struct Bucket {
    sequences: Vec<Sequence>,
    priority: f64,
}

struct FixedBucketingManager;

impl<Backer: FcfsBacker> BucketingManager<Backer> for FixedBucketingManager {
    /// Move the sequences into buckets, and run the ones with the shortest lengths.
    /// The others are moved to the waiting list (retaining high priority due to start time),
    /// without a state modification.
    fn bucket_and_waitlist_seqs_waiting(
        &mut self,
        mut running: Vec<Sequence>,
        mut waiting: Backer,
        discrete: bool,
        batching: DefaultBatching,
    ) -> BucketedSeqs<Backer> {
        if batching.prefill_quantum {
            running.sort_by_key(|seq| *seq.id());
            return BucketedSeqs { running, waiting };
        }
        let mut buckets = BTreeMap::<BucketKey, Bucket>::new();
        if batching.ragged_decode {
            running.sort_by_key(|seq| *seq.id());
        }
        for seq in running {
            let separate_completion = batching.ragged_decode && seq.is_completion();
            let ragged = separate_completion && !seq.return_raw_logits;
            let media = if batching.requires_uniform_media_batch {
                modality_signature(&seq)
            } else {
                u8::from(seq.images().is_some() && seq.is_prompt())
            };
            let key = (
                if ragged { 0 } else { seq.len() },
                media,
                if ragged { 0 } else { seq.token_offset() },
                seq.return_raw_logits.then_some(*seq.id()),
                separate_completion,
            );
            let bucket = buckets.entry(key).or_default();
            if !discrete {
                bucket.priority += seq.compute_priority();
            }
            bucket.sequences.push(seq);
        }

        let mut running = Vec::new();
        let mut take_best = |completion: Option<bool>| {
            let best = buckets
                .iter()
                .filter(|(key, _)| completion.is_none_or(|is_completion| key.4 == is_completion))
                .min_by(|(a_key, a), (b_key, b)| {
                    b.priority
                        .total_cmp(&a.priority)
                        .then_with(|| a_key.cmp(b_key))
                })
                .map(|(key, _)| *key);
            if let Some(key) = best {
                running.extend(
                    buckets
                        .remove(&key)
                        .unwrap()
                        .sequences
                        .into_iter()
                        .map(Sequence::reset_urgency),
                );
            }
        };
        if batching.ragged_decode {
            take_best(Some(true));
            take_best(Some(false));
        } else {
            take_best(None);
        }
        for bucket in buckets.into_values() {
            for seq in bucket.sequences {
                waiting.add(seq.add_urgency());
            }
        }
        BucketedSeqs { running, waiting }
    }
}

pub struct DefaultScheduler<Backer: FcfsBacker> {
    waiting: Backer,
    running: Vec<Sequence>,
    parked: Option<Sequence>,
    active_ram_enabled: bool,
    method: DefaultSchedulerMethod,
    bucketing_manager: Box<dyn BucketingManager<Backer>>,
    batching: DefaultBatching,
}

impl<Backer: FcfsBacker> DefaultScheduler<Backer> {
    pub fn new(method: DefaultSchedulerMethod) -> Self {
        let bucketing_manager: Box<dyn BucketingManager<_>> = match method {
            DefaultSchedulerMethod::Fixed(_) => Box::new(FixedBucketingManager),
        };
        Self {
            running: Vec::new(),
            waiting: Backer::new(),
            parked: None,
            active_ram_enabled: false,
            method,
            bucketing_manager,
            batching: DefaultBatching::default(),
        }
    }

    /// Move the sequences into buckets, and run the ones with the shortest lengths.
    /// The others are moved to the waiting list (retaining high priority due to start time),
    /// without a state modification.
    fn bucket_and_waitlist_seqs(&mut self, running: Vec<Sequence>) -> Vec<Sequence> {
        let waiting = std::mem::take(&mut self.waiting);
        let BucketedSeqs { running, waiting } = self
            .bucketing_manager
            .bucket_and_waitlist_seqs_waiting(running, waiting, true, self.batching);
        self.waiting = waiting;
        running
    }

    /// Schedule all sequences based on their state and the available space.
    pub fn schedule(&mut self, logger: &IntervalLogger) -> DefaultSchedulerOutput<'_> {
        // Filter out all done sequences
        let running = std::mem::take(&mut self.running);
        let mut waiting = std::mem::take(&mut self.waiting);
        let mut running = running
            .into_iter()
            .filter(|seq| seq.is_running())
            .collect::<Vec<_>>();

        let mut canceled = false;
        match (waiting.len(), running.len()) {
            (0, 0) => self.running = running,
            (_, 0) => {
                for seq in waiting.into_iter() {
                    if (self.batching.prefill_quantum || self.active_ram_enabled)
                        && !self.has_resident_slot(running.len())
                    {
                        self.waiting.add(seq);
                        continue;
                    }
                    if !seq.is_completion() {
                        seq.set_state(SequenceState::RunningPrompt);
                    }
                    running.push(seq);
                }
                self.running = self.bucket_and_waitlist_seqs(running);
            }
            (0, _) => {
                self.running = self.bucket_and_waitlist_seqs(running);
                if !self.active_ram_enabled && TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
                    self.running
                        .iter_mut()
                        .for_each(|seq| seq.set_state(SequenceState::Done(StopReason::Canceled)));
                    TERMINATE_ALL_NEXT_STEP.store(false, Ordering::SeqCst);
                    canceled = true;
                }
            }
            _ => {
                waiting.sort_ascending_ids();
                let mut new_waiting = Backer::new();
                for seq in waiting.into_iter() {
                    if self.has_resident_slot(running.len()) {
                        if seq.is_waiting() {
                            seq.set_state(SequenceState::RunningPrompt);
                        }
                        running.push(seq);
                    } else {
                        new_waiting.add(seq);
                    }
                }

                let BucketedSeqs { running, waiting } = self
                    .bucketing_manager
                    .bucket_and_waitlist_seqs_waiting(running, new_waiting, false, self.batching);
                self.running = running;
                self.waiting = waiting;
            }
        }

        logger.set_num_running(self.running.len());
        logger.set_num_waiting(self.waiting.len());

        let mut completion = Vec::new();
        let mut prompt = Vec::new();
        for seq in &mut self.running {
            if canceled && self.batching.prefill_quantum {
                continue;
            }
            if canceled || seq.is_completion() {
                completion.push(seq);
            } else {
                prompt.push(seq);
            }
        }
        if self.batching.prefill_quantum {
            for batch in [&mut completion, &mut prompt] {
                if let Some(index) = batch.iter().position(|seq| seq.return_raw_logits) {
                    batch.swap(0, index);
                    batch.truncate(1);
                }
            }
        }

        DefaultSchedulerOutput {
            completion: completion.into(),
            prompt: prompt.into(),
        }
    }

    fn has_resident_slot(&self, running: usize) -> bool {
        match self.method {
            DefaultSchedulerMethod::Fixed(n) => running < n.get(),
        }
    }
}

impl DefaultScheduler<VecDeque<Sequence>> {
    fn active_ram_park_position(seq: &Sequence) -> Option<usize> {
        if !seq.is_completion()
            || seq.generated_len() == 0
            || !seq.mm_features().is_empty()
            || seq.return_raw_logits
        {
            return None;
        }
        seq.get_toks().len().checked_sub(1).filter(|&pos| pos > 0)
    }

    fn sequences(&self) -> impl Iterator<Item = &Sequence> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.parked.iter())
    }
}

impl Scheduler for DefaultScheduler<VecDeque<Sequence>> {
    fn enable_active_ram(&mut self) -> bool {
        self.active_ram_enabled = true;
        true
    }

    fn logical_sequence_len(&self) -> usize {
        self.running.len() + self.waiting.len() + usize::from(self.parked.is_some())
    }

    fn active_ram_park_candidate(&self) -> Option<(usize, usize)> {
        if !self.active_ram_enabled || self.parked.is_some() || self.waiting.is_empty() {
            return None;
        }
        let [seq] = self.running.as_slice() else {
            return None;
        };
        Self::active_ram_park_position(seq).map(|position| (*seq.id(), position))
    }

    fn active_ram_parked_id(&self) -> Option<usize> {
        self.parked.as_ref().map(|seq| *seq.id())
    }

    fn cancel_all_active_ram_sequences(&mut self) -> Vec<usize> {
        if !self.active_ram_enabled {
            return Vec::new();
        }
        let mut ids: Vec<_> = self
            .sequences()
            .filter(|seq| !seq.is_finished_paged_attn())
            .map(|seq| *seq.id())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        self.cancel_sequence_ids(&ids);
        ids
    }

    fn active_ram_resume_candidate(&self) -> Option<usize> {
        self.parked
            .as_ref()
            .filter(|seq| seq.is_completion() && self.has_resident_slot(self.running.len()))
            .map(|seq| *seq.id())
    }

    fn park_active_ram(
        &mut self,
        id: usize,
        vote: &mut dyn FnMut(Option<&Sequence>) -> anyhow::Result<bool>,
    ) -> anyhow::Result<bool> {
        let index = if self.active_ram_enabled && self.parked.is_none() {
            self.running
                .iter()
                .position(|seq| *seq.id() == id && Self::active_ram_park_position(seq).is_some())
        } else {
            None
        };
        if !vote(index.map(|index| &self.running[index]))? {
            return Ok(false);
        }
        self.parked = Some(
            self.running
                .remove(index.expect("unanimous active RAM park")),
        );
        Ok(true)
    }

    fn resume_active_ram(
        &mut self,
        id: usize,
        vote: &mut dyn FnMut(Option<&Sequence>) -> anyhow::Result<bool>,
    ) -> anyhow::Result<bool> {
        // Publication must fit without allocating after the vote.
        let ready =
            self.active_ram_resume_candidate() == Some(id) && self.running.try_reserve(1).is_ok();
        if !vote(self.parked.as_ref().filter(|_| ready))? {
            return Ok(false);
        }
        assert!(ready, "unanimous active RAM resume");
        self.running.push(self.parked.take().unwrap());
        Ok(true)
    }

    fn schedule(
        &mut self,
        logger: &IntervalLogger,
        _prefix_validator: Option<&mut dyn crate::scheduler::PagedPrefixCacheValidator>,
    ) -> SchedulerOutput<'_> {
        SchedulerOutput::DefaultScheduler {
            output: self.schedule(logger),
        }
    }
    fn waiting_len(&self) -> usize {
        self.waiting.len()
    }
    fn running_len(&self) -> usize {
        self.running.len()
    }
    fn add_seq(&mut self, seq: Sequence) {
        if seq.is_running()
            && (!self.active_ram_enabled || self.has_resident_slot(self.running.len()))
        {
            // prefill case
            self.running.push(seq);
        } else {
            self.waiting.add(seq);
        }
    }
    fn cancel_closed_response_groups(&mut self) -> Vec<usize> {
        self.sequences()
            .filter(|seq| seq.response_is_closed() && !seq.is_finished_paged_attn())
            .map(|seq| {
                seq.set_state(SequenceState::Done(StopReason::Canceled));
                *seq.id()
            })
            .collect()
    }
    fn cancel_sequence_ids(&mut self, sequence_ids: &[usize]) -> Vec<usize> {
        let mut missing = Vec::new();
        for sequence_id in sequence_ids {
            let sequence = self.sequences().find(|seq| seq.id() == sequence_id);
            match sequence {
                Some(seq) => {
                    if !seq.is_finished_paged_attn() {
                        seq.set_state(SequenceState::Done(StopReason::Canceled));
                    }
                }
                None => missing.push(*sequence_id),
            }
        }
        missing
    }
    fn block_size(&self) -> Option<usize> {
        None
    }
    fn free_finished_sequence_groups(&mut self) {
        self.running.retain(|seq| !seq.is_finished_paged_attn());
        self.waiting.retain(|seq| !seq.is_finished_paged_attn());
        if self
            .parked
            .as_ref()
            .is_some_and(Sequence::is_finished_paged_attn)
        {
            self.parked = None;
        }
    }
    fn get_finished_recurrent_slots(&self) -> Vec<(usize, usize)> {
        self.sequences()
            .filter(|seq| seq.is_finished_paged_attn())
            .filter_map(|seq| seq.recurrent_state_idx().map(|slot| (*seq.id(), slot)))
            .collect()
    }
    fn get_finished_sequence_ids(&self) -> Vec<usize> {
        self.sequences()
            .filter(|seq| seq.is_finished_paged_attn())
            .map(|seq| *seq.id())
            .collect()
    }
    fn kv_cache_manager(&self) -> Option<Arc<tokio::sync::Mutex<KVCacheManager>>> {
        None
    }
    fn set_prefix_caching_enabled(&mut self, _enabled: bool) {
        // DefaultScheduler doesn't use PagedAttention prefix caching
    }
    fn set_requires_uniform_media_batch(&mut self, required: bool) {
        self.batching.requires_uniform_media_batch = required;
    }
    fn set_supports_ragged_default_decode(&mut self, supported: bool) {
        self.batching.ragged_decode = supported;
    }

    fn set_supports_default_prefill_quantum(&mut self, supported: bool) {
        self.batching.prefill_quantum = supported && self.batching.ragged_decode;
    }
}

#[cfg(test)]
#[path = "default_scheduler/active_ram_tests.rs"]
mod active_ram_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        paged_attention::block_hash::{
            MultiModalFeature, MultimodalAttentionPolicy, MultimodalKind,
        },
        sampler::Sampler,
        sequence::{SeqStepType, SequenceGroup, SequenceRecognizer},
    };
    use std::{collections::HashMap, time::Duration};
    use tokio::sync::{mpsc::channel, Mutex as TokioMutex};

    pub(super) const INACTIVE_LOGGER_INTERVAL: Duration = Duration::from_secs(3600);

    fn test_sequence(id: usize, input_images: Option<Vec<image::DynamicImage>>) -> Sequence {
        test_sequence_with_len(id, 4, input_images)
    }

    fn test_sequence_with_len(
        id: usize,
        len: usize,
        input_images: Option<Vec<image::DynamicImage>>,
    ) -> Sequence {
        test_sequence_with_receiver(id, len, input_images).0
    }

    pub(super) fn test_sequence_with_receiver(
        id: usize,
        len: usize,
        input_images: Option<Vec<image::DynamicImage>>,
    ) -> (
        Sequence,
        tokio::sync::mpsc::Receiver<crate::response::Response>,
    ) {
        let (tx, rx) = channel(1);
        let sampler = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            32,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let group = Arc::new(TokioMutex::new(SequenceGroup::new(1, false, true, None)));
        let seq = Sequence::new_waiting(
            vec![1; len],
            "prompt".to_string(),
            id,
            id as u128,
            1,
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
            input_images,
            None,
            None,
            Some(8),
            None,
            None,
            SeqStepType::PromptAndDecode,
            None,
            None,
            None,
            false,
            false,
            vec![],
            None,
        );
        seq.set_state(SequenceState::RunningCompletion);
        (seq, rx)
    }

    fn persistent_image_sequence(id: usize) -> Sequence {
        let mut seq = test_sequence(id, Some(vec![image::DynamicImage::new_rgb8(1, 1)]));
        seq.set_mm_features(vec![MultiModalFeature {
            kind: MultimodalKind::Image,
            item_range: 0..1,
            hashes: vec![1],
            offset: 0,
            length: 1,
            attention_policy: MultimodalAttentionPolicy::Causal,
            splittable: false,
        }]);
        seq.multimodal.has_changed_prompt = true;
        assert_eq!(seq.take_images().unwrap().len(), 1);
        assert!(!seq.has_images());
        seq
    }

    #[test]
    fn uniform_media_gate_uses_persistent_features() {
        let mut manager = FixedBucketingManager;
        let bucketed = manager.bucket_and_waitlist_seqs_waiting(
            vec![test_sequence(0, None), persistent_image_sequence(1)],
            VecDeque::new(),
            true,
            DefaultBatching {
                requires_uniform_media_batch: true,
                ..DefaultBatching::default()
            },
        );

        assert_eq!(bucketed.running.len(), 1);
        assert_eq!(bucketed.waiting.len(), 1);
    }

    #[test]
    fn mixed_media_batches_can_share_a_completion_bucket() {
        let mut manager = FixedBucketingManager;
        let bucketed = manager.bucket_and_waitlist_seqs_waiting(
            vec![test_sequence(0, None), persistent_image_sequence(1)],
            VecDeque::new(),
            true,
            DefaultBatching::default(),
        );

        assert_eq!(bucketed.running.len(), 2);
        assert_eq!(bucketed.waiting.len(), 0);
    }

    #[test]
    fn raw_logits_requests_do_not_share_default_buckets() {
        let mut manager = FixedBucketingManager;
        let normal = test_sequence(0, None);
        let mut raw = test_sequence(1, None);
        raw.return_raw_logits = true;
        let bucketed = manager.bucket_and_waitlist_seqs_waiting(
            vec![normal, raw],
            VecDeque::new(),
            true,
            DefaultBatching::default(),
        );

        assert_eq!(bucketed.running.len(), 1);
        assert_eq!(bucketed.waiting.len(), 1);
    }

    #[test]
    fn raw_logits_requests_are_singleton_default_buckets() {
        let mut manager = FixedBucketingManager;
        let mut first = test_sequence(0, None);
        first.return_raw_logits = true;
        let mut second = test_sequence(1, None);
        second.return_raw_logits = true;
        let bucketed = manager.bucket_and_waitlist_seqs_waiting(
            vec![first, second],
            VecDeque::new(),
            true,
            DefaultBatching::default(),
        );

        assert_eq!(bucketed.running.len(), 1);
        assert_eq!(bucketed.waiting.len(), 1);
    }

    #[test]
    fn waitlisted_completion_resumes_after_running_prompt_finishes() {
        let mut scheduler =
            DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(2).unwrap()));
        let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
        let prompt = test_sequence(10, None);
        prompt.set_state(SequenceState::RunningPrompt);
        scheduler.add_seq(prompt);
        scheduler.add_seq(test_sequence_with_len(20, 6, None));

        let scheduled = scheduler.schedule(&logger);
        assert!(scheduled.completion.is_empty());
        assert_eq!(*scheduled.prompt[0].id(), 10);
        scheduled.prompt[0].set_state(SequenceState::Done(StopReason::Canceled));

        let scheduled = scheduler.schedule(&logger);
        assert!(scheduled.prompt.is_empty());
        assert_eq!(*scheduled.completion[0].id(), 20);
        assert!(scheduled.completion[0].is_completion());
        assert_eq!(scheduled.completion[0].get_toks(), &[1; 6]);
    }

    #[test]
    fn cached_prompt_from_empty_running_queue_keeps_its_suffix() {
        let mut scheduler =
            DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(1).unwrap()));
        let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
        scheduler.add_seq(test_sequence(10, None).prefill_v2_normal(vec![], vec![2, 3], 2));

        let scheduled = scheduler.schedule(&logger);
        assert!(scheduled.completion.is_empty());
        assert!(scheduled.prompt[0].is_prompt());
        assert_eq!(scheduled.prompt[0].token_offset(), 2);
        assert_eq!(scheduled.prompt[0].get_toks(), &[2, 3]);
    }

    #[test]
    fn ragged_decode_batches_staggered_requests_in_id_order() {
        let mut scheduler =
            DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(4).unwrap()));
        let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
        scheduler.set_supports_ragged_default_decode(true);
        scheduler.add_seq(test_sequence_with_len(40, 8, None));

        for (id, len) in [(10, 5), (30, 7), (20, 6)] {
            let prompt = test_sequence_with_len(id, len, None);
            prompt.set_state(SequenceState::Waiting);
            scheduler.add_seq(prompt);
            let scheduled = scheduler.schedule(&logger);
            assert!(!scheduled.completion.is_empty());
            assert_eq!(scheduled.prompt.len(), 1);
            assert_eq!(*scheduled.prompt[0].id(), id);
            scheduled.prompt[0].set_state(SequenceState::RunningCompletion);
        }

        let scheduled = scheduler.schedule(&logger);
        assert!(scheduled.prompt.is_empty());
        let rows: Vec<_> = scheduled
            .completion
            .iter()
            .map(|seq| (*seq.id(), seq.get_toks().len()))
            .collect();
        assert_eq!(rows, vec![(10, 5), (20, 6), (30, 7), (40, 8)]);
    }

    #[test]
    fn partial_private_prompt_keeps_its_slot_while_decode_and_waiters_advance() {
        let mut scheduler =
            DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(2).unwrap()));
        let logger = IntervalLogger::new(INACTIVE_LOGGER_INTERVAL, None);
        scheduler.set_supports_ragged_default_decode(true);
        scheduler.set_supports_default_prefill_quantum(true);
        let long = test_sequence_with_len(10, 32, None);
        long.set_state(SequenceState::Waiting);
        scheduler.add_seq(long);
        scheduler.add_seq(test_sequence_with_len(20, 8, None));
        for (id, len) in [(30, 4), (40, 6)] {
            let short = test_sequence_with_len(id, len, None);
            short.set_state(SequenceState::Waiting);
            scheduler.add_seq(short);
        }

        let scheduled = scheduler.schedule(&logger);
        assert_eq!((scheduled.prompt.len(), scheduled.completion.len()), (1, 1));
        assert_eq!(*scheduled.prompt[0].id(), 10);
        assert_eq!(*scheduled.completion[0].id(), 20);
        scheduled.prompt[0].advance_num_computed_tokens(12);
        assert_eq!(scheduler.waiting_len(), 2);

        let scheduled = scheduler.schedule(&logger);
        assert_eq!(*scheduled.prompt[0].id(), 10);
        assert_eq!(scheduled.prompt[0].num_computed_tokens(), 12);
        scheduled.completion[0].set_state(SequenceState::Done(StopReason::Canceled));

        let scheduled = scheduler.schedule(&logger);
        assert!(scheduled.completion.is_empty());
        let prompts: Vec<_> = scheduled
            .prompt
            .iter()
            .map(|seq| (*seq.id(), seq.num_computed_tokens()))
            .collect();
        assert_eq!(prompts, [(10, 12), (30, 0)]);
        assert_eq!(scheduler.waiting_len(), 1);
    }

    #[test]
    fn ragged_decode_keeps_raw_and_uniform_media_guards() {
        let mut manager = FixedBucketingManager;
        let mut raw = test_sequence_with_len(3, 6, None);
        raw.return_raw_logits = true;
        let bucketed = manager.bucket_and_waitlist_seqs_waiting(
            vec![test_sequence(0, None), persistent_image_sequence(1), raw],
            VecDeque::new(),
            true,
            DefaultBatching {
                requires_uniform_media_batch: true,
                ragged_decode: true,
                ..DefaultBatching::default()
            },
        );

        assert_eq!(bucketed.running.len(), 1);
        assert_eq!(bucketed.waiting.len(), 2);
    }

    #[test]
    fn closed_responses_are_removed_from_both_default_queues() {
        let mut scheduler =
            DefaultScheduler::new(DefaultSchedulerMethod::Fixed(NonZeroUsize::new(2).unwrap()));
        let running = test_sequence(10, None);
        let waiting = test_sequence(20, None);
        waiting.set_state(SequenceState::Waiting);
        scheduler.add_seq(running);
        scheduler.add_seq(waiting);

        Scheduler::cancel_closed_response_groups(&mut scheduler);
        assert_eq!(
            Scheduler::get_finished_sequence_ids(&scheduler),
            vec![10, 20]
        );

        scheduler.free_finished_sequence_groups();
        assert!(scheduler.running.is_empty());
        assert!(scheduler.waiting.is_empty());
    }
}
