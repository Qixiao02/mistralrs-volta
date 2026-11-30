use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_core::{Device, Result, Tensor};

use super::handoff::{HandoffError, HandoffSpec, PipelineSchedule, StageTicket};
use super::stage::PipelineStage;
use super::token::{RowOutcome, TokenRecord};

/// Moves hidden states down the pipeline and sampled tokens back up, between this rank and its same-ordinal
/// peers; one implementation per transport (CUDA IPC mailbox, in-process queue for tests).
pub trait StageLink: Send + Sync {
    /// Posts one forward's handoff to the next stage; returns once the copy is queued, not once it is delivered.
    fn send_hidden(&self, ticket: StageTicket, rows: usize, fields: &[&Tensor]) -> Result<()>;

    /// Queues work that fills fresh tensors with the previous stage's handoff for `ticket`, on `device`'s stream.
    fn recv_hidden(&self, ticket: StageTicket, rows: usize, device: &Device)
        -> Result<Vec<Tensor>>;

    /// Fails the stage group when the last transfer into this rank reported a protocol or timeout error.
    fn check_hidden(&self, ticket: StageTicket, device: &Device) -> Result<()>;

    /// Last stage only: makes one sampling step's outcomes visible to every earlier stage.
    fn publish_tokens(&self, record: &TokenRecord) -> Result<()>;

    /// Earlier stages: blocks until the last stage published sampling step `sample`.
    fn receive_tokens(&self, sample: u64, rows: usize) -> Result<TokenRecord>;
}

/// What a rank does with the logits its forward produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingRole {
    /// The last stage's rank 0 samples from real logits and publishes the outcome to everyone else.
    Publish,
    /// The last stage's other ranks sample too, then check their tokens against the published ones.
    Verify,
    /// Earlier stages have no logits; they take the outcome the last stage published.
    Mirror,
}

/// A rank's view of the pipeline: its stage, what it hands over, and the link that carries it.
pub struct StageRuntime {
    stage: PipelineStage,
    spec: HandoffSpec,
    layers: Range<usize>,
    schedule: PipelineSchedule,
    link: Arc<dyn StageLink>,
    device: Device,
    rank: usize,
    forwards: AtomicU64,
    samples: AtomicU64,
}

impl StageRuntime {
    /// `rank` is this process's tensor-parallel rank inside its stage.
    pub fn new(
        stage: PipelineStage,
        num_layers: usize,
        spec: HandoffSpec,
        schedule: PipelineSchedule,
        link: Arc<dyn StageLink>,
        device: Device,
        rank: usize,
    ) -> anyhow::Result<Self> {
        let layers = stage.layers(num_layers)?;
        Ok(Self {
            stage,
            spec,
            layers,
            schedule,
            link,
            device,
            rank,
            forwards: AtomicU64::new(0),
            samples: AtomicU64::new(0),
        })
    }

    pub fn stage(&self) -> &PipelineStage {
        &self.stage
    }

    pub fn spec(&self) -> &HandoffSpec {
        &self.spec
    }

    pub fn schedule(&self) -> PipelineSchedule {
        self.schedule
    }

    pub fn sampling_role(&self) -> SamplingRole {
        match (self.stage.is_last(), self.rank) {
            (true, 0) => SamplingRole::Publish,
            (true, _) => SamplingRole::Verify,
            (false, _) => SamplingRole::Mirror,
        }
    }

    /// Whether this rank takes sampled tokens from the last stage instead of sampling itself.
    pub fn mirrors(&self) -> bool {
        self.sampling_role() == SamplingRole::Mirror
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// Starts the next model forward; every stage numbers its forwards identically.
    pub fn begin_forward(&self) -> StageForward<'_> {
        let forward = self.forwards.fetch_add(1, Ordering::Relaxed);
        StageForward {
            runtime: self,
            ticket: StageTicket { forward },
        }
    }

    /// The outcome of one sampling step. Earlier stages ignore `local` and wait for the published rows; the last stage
    /// computes `local`, rank 0 publishes it and the other ranks check it against what rank 0 published. Every rank
    /// calls this once per sampling step, in the same order.
    pub fn exchange_outcomes(
        &self,
        rows: usize,
        local: impl FnOnce() -> Vec<RowOutcome>,
    ) -> Result<Vec<RowOutcome>> {
        let sample = self.samples.fetch_add(1, Ordering::Relaxed);
        match self.sampling_role() {
            SamplingRole::Publish => {
                let record = TokenRecord {
                    sample,
                    rows: local(),
                };
                self.link.publish_tokens(&record)?;
                Ok(record.rows)
            }
            SamplingRole::Verify => {
                let mine = local();
                let published = self.link.receive_tokens(sample, rows)?;
                if mine.len() != published.rows.len() {
                    candle_core::bail!(
                        "tensor-parallel ranks of the last stage sampled {} rows vs {} at step {sample}",
                        mine.len(),
                        published.rows.len()
                    );
                }
                if let Some(row) = first_status_disagreement(&mine, &published.rows) {
                    candle_core::bail!(
                        "tensor-parallel ranks of the last stage sampled differently at step {sample}, row {row}"
                    );
                }
                if let Some(row) = first_token_disagreement(&mine, &published.rows) {
                    tracing::warn!(
                        step = sample,
                        row,
                        "tensor-parallel last-stage verify rank adopted rank 0 token after argmax tie"
                    );
                    return Ok(published.rows);
                }
                Ok(mine)
            }
            SamplingRole::Mirror => Ok(self.link.receive_tokens(sample, rows)?.rows),
        }
    }
}

fn first_status_disagreement(mine: &[RowOutcome], theirs: &[RowOutcome]) -> Option<usize> {
    mine.iter().zip(theirs).position(|pair| {
        !matches!(
            pair,
            (RowOutcome::Sampled(_), RowOutcome::Sampled(_))
                | (RowOutcome::Failed(_), RowOutcome::Failed(_))
        )
    })
}

fn first_token_disagreement(mine: &[RowOutcome], theirs: &[RowOutcome]) -> Option<usize> {
    mine.iter().zip(theirs).position(|pair| match pair {
        (RowOutcome::Sampled(a), RowOutcome::Sampled(b)) => a.token != b.token,
        _ => false,
    })
}

fn handoff_error(err: HandoffError) -> candle_core::Error {
    candle_core::Error::Msg(err.to_string())
}

/// The model-facing side of one forward: which layers to run and where its inputs and outputs travel.
pub struct StageForward<'a> {
    runtime: &'a StageRuntime,
    ticket: StageTicket,
}

impl StageForward<'_> {
    pub fn ticket(&self) -> StageTicket {
        self.ticket
    }

    pub fn device(&self) -> &Device {
        &self.runtime.device
    }

    /// The layers this stage runs, in global layer numbering.
    pub fn layers(&self) -> Range<usize> {
        self.runtime.layers.clone()
    }

    pub fn owns_layer(&self, layer: usize) -> bool {
        self.runtime.layers.contains(&layer)
    }

    /// True on the first stage: it embeds the token ids itself.
    pub fn embeds(&self) -> bool {
        self.runtime.stage.is_first()
    }

    /// True on the last stage: it runs the final norm and the output head.
    pub fn produces_logits(&self) -> bool {
        self.runtime.stage.is_last()
    }

    /// Non-first stages: the previous stage's output for this forward, one fresh tensor per spec field.
    pub fn receive(&self, rows: usize) -> Result<Vec<Tensor>> {
        self.runtime
            .link
            .recv_hidden(self.ticket, rows, &self.runtime.device)
    }

    /// Non-last stages: sends the output of the last owned layer, one tensor per spec field in spec order.
    pub fn hand_off(&self, rows: usize, fields: &[&Tensor]) -> Result<()> {
        let spec = &self.runtime.spec;
        if fields.len() != spec.fields().len() {
            return Err(handoff_error(HandoffError::FieldCount {
                expected: spec.fields().len(),
                got: fields.len(),
            }));
        }
        for (field, tensor) in spec.fields().iter().zip(fields) {
            if tensor.dtype() != field.dtype {
                return Err(candle_core::Error::Msg(format!(
                    "handoff field `{}` is {:?} where the spec says {:?}",
                    field.name,
                    tensor.dtype(),
                    field.dtype
                )));
            }
        }
        let bytes = spec
            .fields()
            .iter()
            .zip(fields)
            .map(|(field, tensor)| tensor.elem_count() * field.dtype.size_in_bytes())
            .collect::<Vec<_>>();
        spec.check_field_bytes(rows, &bytes)
            .map_err(handoff_error)?;
        self.runtime.link.send_hidden(self.ticket, rows, fields)
    }

    /// Call after the forward's results are needed on the host; raises transfer errors that were queued on the stream.
    pub fn finish(&self) -> Result<()> {
        if self.runtime.stage.is_first() {
            return Ok(());
        }
        self.runtime
            .link
            .check_hidden(self.ticket, &self.runtime.device)
    }
}

type HiddenQueue = (
    std::sync::Mutex<std::collections::VecDeque<(StageTicket, Vec<Tensor>)>>,
    std::sync::Condvar,
);

/// In-process link for tests: tensors travel through a queue, token records through a real ring.
pub struct LoopbackLink {
    hidden: Arc<HiddenQueue>,
    ring: Arc<super::token::TokenRing>,
    writer: bool,
}

impl LoopbackLink {
    /// The (first stage, last stage) ends of one boundary.
    pub fn pair() -> (Arc<dyn StageLink>, Arc<dyn StageLink>) {
        let hidden = Arc::new((
            std::sync::Mutex::new(std::collections::VecDeque::new()),
            std::sync::Condvar::new(),
        ));
        let geometry = super::token::RingGeometry {
            slots: 4,
            slot_payload: 4096,
        };
        let region = Arc::new(super::token::HeapRegion::new(geometry.total_bytes()));
        let tail = Arc::new(
            super::token::TokenRing::create(Box::new(region.clone()), geometry, 0)
                .expect("test ring fits its region"),
        );
        let head = Arc::new(
            super::token::TokenRing::open(Box::new(region)).expect("test ring was just created"),
        );
        (
            Arc::new(Self {
                hidden: hidden.clone(),
                ring: head,
                writer: false,
            }),
            Arc::new(Self {
                hidden,
                ring: tail,
                writer: true,
            }),
        )
    }
}

impl StageLink for LoopbackLink {
    fn send_hidden(&self, ticket: StageTicket, _rows: usize, fields: &[&Tensor]) -> Result<()> {
        let (queue, ready) = &*self.hidden;
        let copies = fields.iter().map(|t| (*t).clone()).collect();
        queue
            .lock()
            .expect("loopback queue poisoned")
            .push_back((ticket, copies));
        ready.notify_all();
        Ok(())
    }

    fn recv_hidden(
        &self,
        ticket: StageTicket,
        _rows: usize,
        _device: &Device,
    ) -> Result<Vec<Tensor>> {
        let (queue, ready) = &*self.hidden;
        let mut queue = queue.lock().expect("loopback queue poisoned");
        loop {
            if let Some((sent, tensors)) = queue.pop_front() {
                if sent != ticket {
                    candle_core::bail!(
                        "handoff for forward {} arrived at forward {}",
                        sent.forward,
                        ticket.forward
                    );
                }
                return Ok(tensors);
            }
            queue = ready.wait(queue).expect("loopback queue poisoned");
        }
    }

    fn check_hidden(&self, _ticket: StageTicket, _device: &Device) -> Result<()> {
        Ok(())
    }

    fn publish_tokens(&self, record: &TokenRecord) -> Result<()> {
        assert!(self.writer, "only the last stage publishes tokens");
        let payload = record.encode().map_err(candle_core::Error::wrap)?;
        self.ring
            .publish(record.sample, &payload)
            .map_err(candle_core::Error::wrap)
    }

    fn receive_tokens(&self, sample: u64, rows: usize) -> Result<TokenRecord> {
        let payload = self
            .ring
            .wait(sample, std::time::Duration::from_secs(5), || true)
            .map_err(candle_core::Error::wrap)?;
        let record = TokenRecord::decode(&payload).map_err(candle_core::Error::wrap)?;
        if record.rows.len() != rows {
            candle_core::bail!(
                "token record {sample} has {} rows where this stage scheduled {rows}",
                record.rows.len()
            );
        }
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::DType;

    use super::*;
    use crate::sampler::Logprobs;

    const LAYERS: usize = 6;
    const WIDTH: usize = 4;

    fn stage(index: usize) -> PipelineStage {
        format!("{index}/2:2@test").parse().unwrap()
    }

    fn runtime_of_rank(index: usize, link: Arc<dyn StageLink>, rank: usize) -> StageRuntime {
        StageRuntime::new(
            stage(index),
            LAYERS,
            HandoffSpec::hidden(DType::F32, WIDTH).unwrap(),
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            rank,
        )
        .unwrap()
    }

    fn runtime(index: usize, link: Arc<dyn StageLink>) -> StageRuntime {
        runtime_of_rank(index, link, 0)
    }

    fn sampled(token: u32) -> RowOutcome {
        RowOutcome::Sampled(Logprobs {
            token,
            logprob: 0.0,
            bytes: None,
            top_logprobs: None,
        })
    }

    fn token_of(outcome: &RowOutcome) -> u32 {
        match outcome {
            RowOutcome::Sampled(logprobs) => logprobs.token,
            RowOutcome::Failed(reason) => panic!("unexpected failure {reason}"),
        }
    }

    #[test]
    fn stages_split_the_layers_and_pick_their_sampling_role() {
        let (head_link, tail_link) = LoopbackLink::pair();
        let head = runtime(0, head_link);
        let tail = runtime(1, tail_link);
        let (head_forward, tail_forward) = (head.begin_forward(), tail.begin_forward());
        assert_eq!(head_forward.layers(), 0..2);
        assert_eq!(tail_forward.layers(), 2..6);
        assert!(head_forward.owns_layer(1) && !head_forward.owns_layer(2));
        assert!(head_forward.embeds() && !head_forward.produces_logits());
        assert!(!tail_forward.embeds() && tail_forward.produces_logits());
        assert_eq!(head.sampling_role(), SamplingRole::Mirror);
        assert!(head.mirrors() && !tail.mirrors());
        assert_eq!(tail.sampling_role(), SamplingRole::Publish);
        let (reader, _) = LoopbackLink::pair();
        assert_eq!(
            runtime_of_rank(1, reader.clone(), 1).sampling_role(),
            SamplingRole::Verify
        );
        assert_eq!(
            runtime_of_rank(0, reader, 3).sampling_role(),
            SamplingRole::Mirror
        );
    }

    #[test]
    fn a_last_stage_worker_accepts_matching_tokens_and_rejects_others() {
        let (reader, writer) = LoopbackLink::pair();
        let master = runtime_of_rank(1, writer, 0);
        let worker = runtime_of_rank(1, reader, 1);
        master
            .exchange_outcomes(2, || vec![sampled(5), sampled(6)])
            .unwrap();
        let ok = worker
            .exchange_outcomes(2, || vec![sampled(5), sampled(6)])
            .unwrap();
        assert_eq!(ok.iter().map(token_of).collect::<Vec<_>>(), vec![5, 6]);

        master
            .exchange_outcomes(2, || vec![sampled(7), sampled(8)])
            .unwrap();
        let adopted = worker
            .exchange_outcomes(2, || vec![sampled(7), sampled(9)])
            .unwrap();
        assert_eq!(adopted.iter().map(token_of).collect::<Vec<_>>(), vec![7, 8]);

        master
            .exchange_outcomes(2, || vec![sampled(10), RowOutcome::Failed("err".into())])
            .unwrap();
        let err = worker
            .exchange_outcomes(2, || vec![sampled(10), sampled(11)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("step 2, row 1"), "{err}");

        master
            .exchange_outcomes(2, || vec![sampled(12), sampled(13)])
            .unwrap();
        let row_err = worker
            .exchange_outcomes(2, || vec![sampled(12)])
            .unwrap_err()
            .to_string();
        assert!(row_err.contains("step 3"), "{row_err}");
    }

    #[test]
    fn hidden_states_and_tokens_flow_for_several_forwards() {
        let (head_link, tail_link) = LoopbackLink::pair();
        let head = runtime(0, head_link);
        let tail = runtime(1, tail_link);

        let tail_thread = std::thread::spawn(move || {
            for step in 0..5u8 {
                let forward = tail.begin_forward();
                let received = forward.receive(2).unwrap();
                assert_eq!(received.len(), 1);
                let values = received[0].flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert_eq!(values[0], f32::from(step));
                forward.finish().unwrap();
                let outcomes = tail
                    .exchange_outcomes(2, || {
                        vec![
                            sampled(100 + u32::from(step)),
                            sampled(200 + u32::from(step)),
                        ]
                    })
                    .unwrap();
                assert_eq!(outcomes.len(), 2);
            }
        });

        for step in 0..5u8 {
            let forward = head.begin_forward();
            let hidden = Tensor::full(f32::from(step), (2, WIDTH), &Device::Cpu).unwrap();
            forward.hand_off(2, &[&hidden]).unwrap();
            forward.finish().unwrap();
            let outcomes = head
                .exchange_outcomes(2, || panic!("a mirror never samples"))
                .unwrap();
            assert_eq!(
                outcomes.iter().map(token_of).collect::<Vec<_>>(),
                vec![100 + u32::from(step), 200 + u32::from(step)]
            );
        }
        tail_thread.join().unwrap();
    }

    #[test]
    fn hand_off_checks_the_spec_before_sending() {
        let (head_link, _tail_link) = LoopbackLink::pair();
        let head = runtime(0, head_link);
        let forward = head.begin_forward();

        let wrong_dtype = Tensor::zeros((2, WIDTH), DType::F16, &Device::Cpu).unwrap();
        assert!(forward.hand_off(2, &[&wrong_dtype]).is_err());

        let wrong_rows = Tensor::zeros((3, WIDTH), DType::F32, &Device::Cpu).unwrap();
        let err = forward.hand_off(2, &[&wrong_rows]).unwrap_err().to_string();
        assert!(err.contains("hidden"), "{err}");

        let good = Tensor::zeros((2, WIDTH), DType::F32, &Device::Cpu).unwrap();
        assert!(forward.hand_off(2, &[&good, &good]).is_err());
        assert!(forward.hand_off(2, &[&good]).is_ok());
    }

    #[test]
    fn a_mirror_rejects_a_record_for_another_batch_size() {
        let (head_link, tail_link) = LoopbackLink::pair();
        let head = runtime(0, head_link);
        let tail = runtime(1, tail_link);
        tail.exchange_outcomes(1, || vec![sampled(1)]).unwrap();
        let err = head.exchange_outcomes(2, Vec::new).unwrap_err().to_string();
        assert!(err.contains("1 rows where this stage scheduled 2"), "{err}");
    }

    #[test]
    fn the_runtime_rejects_a_model_with_fewer_layers_than_stages() {
        let (link, _) = LoopbackLink::pair();
        let result = StageRuntime::new(
            "0/4@test".parse().unwrap(),
            3,
            HandoffSpec::hidden(DType::F32, WIDTH).unwrap(),
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        );
        assert!(result.is_err());
    }
}
