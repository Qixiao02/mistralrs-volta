//! End-to-end speculative decoding on the GLM-5.3 pipeline: the drafter on the last stage, taps handed on with the streams.
//!
//! A pass's handoff row is the residual streams followed by the first stage's taps (layers 5 and 14) widened to f32,
//! which is exact; the host mailbox carries one field. The last stage verifies `[t_last, d_1..d_k]`, keeps the accepted
//! rows, appends their taps to the drafter context, drafts from the bonus token and publishes one token record of
//! `rows + DRAFTS` ids: every row's greedy id, then the next drafts.

use std::{num::NonZeroUsize, time::Instant};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{
    cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUevent_flags, CudaEvent},
    DType, Device, Tensor,
};
use mistralrs_quant::distributed::AllGather;

use super::{
    config::Glm5NextKvFormat,
    drafter::{
        first_stage_taps_for_split as drafter_first_stage_taps_for_split, Drafter,
        DrafterEmbedding, DrafterExec, DrafterState, DRAFTS, HIDDEN, MAX_CONTEXT_ROWS, TAP_LAYERS,
        TAP_WIDTH, WINDOW,
    },
    model::{Glm5NextCache, Glm5NextModel},
    pass_route::PassKind,
    pp::{
        pipelined_chunk_plan, sampled_outcome, slice_rows, tokens_of, AckWindow, HandoffMode,
        PassMode, DEFAULT_MAILBOX_DEPTH,
    },
    spec::{
        accept_prefix, greedy_device, Glm5NextVerifyGraphs, SpecConfig, SpecMetrics, TapHeadOut,
        TapPath, VerifyHead, MAX_VERIFY_ROWS,
    },
    stage::{Glm5NextStageIn, Glm5NextStageOut, STREAM_DTYPE},
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    pipeline_parallel::{HandoffField, HandoffSpec, StageForward, StageRuntime},
    v100::glm5_kda_verify::KdaVerifyMode,
};

pub const HANDOFF_FIELD: &str = "streams_taps";
/// Default tap count of a 24/24 stage split (`TAP_LAYERS[..2] = [5, 14]`).
pub const FIRST_STAGE_TAPS: usize = 2;
pub const TAP_F32_PACK: usize = 2;
pub const TAP_F32_ELEMS: usize = HIDDEN / TAP_F32_PACK;
const TAP_DTYPE: DType = DType::F16;
// The target lm_head runs in f16; an f32 reference drafter's block hidden is narrowed to it.
const HEAD_DTYPE: DType = DType::F16;

pub fn first_stage_taps_for_split(split_layer: usize) -> usize {
    drafter_first_stage_taps_for_split(split_layer)
}

pub fn packed_row_elems_for_taps(stream_elems: usize, front_taps: usize) -> usize {
    stream_elems + front_taps * TAP_F32_ELEMS
}

/// Elements of one handoff row: `stream_elems` stream values, then the first stage's taps.
pub fn packed_row_elems(stream_elems: usize) -> usize {
    packed_row_elems_for_taps(stream_elems, FIRST_STAGE_TAPS)
}

pub fn e2e_handoff_spec_for_taps(stream_elems: usize, front_taps: usize) -> Result<HandoffSpec> {
    ensure!(
        front_taps <= TAP_LAYERS.len(),
        "{front_taps} first-stage taps exceeds TAP_LAYERS ({})",
        TAP_LAYERS.len()
    );
    Ok(HandoffSpec::new(vec![HandoffField {
        name: HANDOFF_FIELD,
        dtype: STREAM_DTYPE,
        row_elems: packed_row_elems_for_taps(stream_elems, front_taps),
    }])?)
}

pub fn e2e_handoff_spec(stream_elems: usize) -> Result<HandoffSpec> {
    e2e_handoff_spec_for_taps(stream_elems, FIRST_STAGE_TAPS)
}

fn bitcast_tap_to_f32(tap: &Tensor, rows: usize) -> Result<Tensor> {
    let tap = tap
        .reshape((rows, HIDDEN))?
        .to_dtype(TAP_DTYPE)?
        .contiguous()?;
    if tap.device().is_cuda() {
        // Safety: async device copy writes all `rows * TAP_F32_ELEMS` f32 lanes on the same stream.
        let out = unsafe { Tensor::empty((rows, TAP_F32_ELEMS), STREAM_DTYPE, tap.device())? };
        let bytes = rows * TAP_F32_ELEMS * STREAM_DTYPE.size_in_bytes();
        let stream = tap.device().as_cuda_device()?.cuda_stream();
        unsafe {
            memcpy_dtod_async(dev_ptr(&out)?, dev_ptr(&tap)?, bytes, stream.cu_stream())
                .map_err(candle_core::Error::wrap)?;
        }
        return Ok(out);
    }
    let halves = tap.flatten_all()?.to_vec1::<half::f16>()?;
    let words: Vec<f32> = halves
        .chunks_exact(TAP_F32_PACK)
        .map(|pair| {
            let bits = u32::from(pair[0].to_bits()) | (u32::from(pair[1].to_bits()) << 16);
            f32::from_bits(bits)
        })
        .collect();
    Ok(Tensor::from_vec(
        words,
        (rows, TAP_F32_ELEMS),
        tap.device(),
    )?)
}

fn bitcast_f32_to_tap(slice: &Tensor, rows: usize) -> Result<Tensor> {
    let slice = slice.contiguous()?;
    if slice.device().is_cuda() {
        // Safety: async device copy writes all `rows * HIDDEN` f16 elements on the same stream.
        let out = unsafe { Tensor::empty((rows, HIDDEN), TAP_DTYPE, slice.device())? };
        let bytes = rows * HIDDEN * TAP_DTYPE.size_in_bytes();
        let stream = slice.device().as_cuda_device()?.cuda_stream();
        unsafe {
            memcpy_dtod_async(dev_ptr(&out)?, dev_ptr(&slice)?, bytes, stream.cu_stream())
                .map_err(candle_core::Error::wrap)?;
        }
        return Ok(out);
    }
    let words = slice.flatten_all()?.to_vec1::<f32>()?;
    let mut halves = Vec::with_capacity(rows * HIDDEN);
    for word in words {
        let bits = word.to_bits();
        halves.push(half::f16::from_bits(bits as u16));
        halves.push(half::f16::from_bits((bits >> 16) as u16));
    }
    Ok(Tensor::from_vec(halves, (rows, HIDDEN), slice.device())?)
}

pub fn pack_rows_with_taps(
    streams: &Tensor,
    taps: Option<&[Tensor]>,
    rows: usize,
    front_taps: usize,
) -> Result<Tensor> {
    ensure!(
        front_taps <= TAP_LAYERS.len(),
        "{front_taps} first-stage taps exceeds TAP_LAYERS ({})",
        TAP_LAYERS.len()
    );
    let flat = streams.to_dtype(STREAM_DTYPE)?.reshape((rows, ()))?;
    if front_taps == 0 {
        if let Some(taps) = taps {
            ensure!(
                taps.is_empty(),
                "{} taps where the handoff carries 0",
                taps.len()
            );
        }
        return Ok(flat);
    }
    if rows == 0 {
        let cols = packed_row_elems_for_taps(flat.dim(1)?, front_taps);
        return Ok(Tensor::zeros((0, cols), STREAM_DTYPE, streams.device())?);
    }
    let mut parts = vec![flat];
    match taps {
        Some(taps) => {
            ensure!(
                taps.len() == front_taps,
                "{} taps where the handoff carries {front_taps}",
                taps.len()
            );
            for t in taps {
                parts.push(bitcast_tap_to_f32(t, rows)?);
            }
        }
        None => parts.push(Tensor::zeros(
            (rows, front_taps * TAP_F32_ELEMS),
            STREAM_DTYPE,
            streams.device(),
        )?),
    }
    Ok(Tensor::cat(&parts, 1)?)
}

pub fn pack_sliced_rows_with_taps(
    streams: &Tensor,
    taps: Option<&[Tensor]>,
    rows: usize,
    front_taps: usize,
    rank: usize,
    per_rank: usize,
) -> Result<Tensor> {
    let stream_elems = streams.elem_count().checked_div(rows).unwrap_or(0);
    let packed_cols = packed_row_elems_for_taps(stream_elems, front_taps);
    let row_start = (rank * per_rank).min(rows);
    let my_rows = rows.saturating_sub(row_start).min(per_rank);
    if my_rows == 0 {
        return Ok(Tensor::zeros(
            (per_rank, packed_cols),
            STREAM_DTYPE,
            streams.device(),
        )?);
    }
    let my_streams = streams.narrow(1, row_start, my_rows)?;
    let my_taps = taps
        .map(|slice| {
            slice
                .iter()
                .map(|t| Ok(t.reshape((rows, HIDDEN))?.narrow(0, row_start, my_rows)?))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let packed = pack_rows_with_taps(&my_streams, my_taps.as_deref(), my_rows, front_taps)?;
    if my_rows == per_rank {
        return Ok(packed);
    }
    let pad = Tensor::zeros(
        (per_rank - my_rows, packed_cols),
        STREAM_DTYPE,
        streams.device(),
    )?;
    Ok(Tensor::cat(&[&packed, &pad], 0)?)
}

/// One handoff payload `[rows, packed_row_elems]`: `streams` `[1, rows, n, hidden]`, then `taps` (`FIRST_STAGE_TAPS`
/// f16 `[rows, HIDDEN]` bitcast two halves per f32), or zeros where the pass computed none.
pub fn pack_rows(streams: &Tensor, taps: Option<&[Tensor]>, rows: usize) -> Result<Tensor> {
    pack_rows_with_taps(streams, taps, rows, FIRST_STAGE_TAPS)
}

pub fn unpack_rows_with_taps(
    packed: &Tensor,
    rows: usize,
    streams: usize,
    hidden: usize,
    front_taps: usize,
) -> Result<(Tensor, Vec<Tensor>)> {
    ensure!(
        front_taps <= TAP_LAYERS.len(),
        "{front_taps} first-stage taps exceeds TAP_LAYERS ({})",
        TAP_LAYERS.len()
    );
    let stream_elems = streams * hidden;
    ensure!(
        packed.dims() == [rows, packed_row_elems_for_taps(stream_elems, front_taps)],
        "a handoff of {:?} for {rows} rows ({front_taps} taps)",
        packed.dims()
    );
    let s = if front_taps == 0 {
        packed.contiguous()?.reshape((1, rows, streams, hidden))?
    } else {
        packed
            .narrow(1, 0, stream_elems)?
            .contiguous()?
            .reshape((1, rows, streams, hidden))?
    };
    let taps = (0..front_taps)
        .map(|i| {
            let slice = packed.narrow(1, stream_elems + i * TAP_F32_ELEMS, TAP_F32_ELEMS)?;
            bitcast_f32_to_tap(&slice, rows)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((s, taps))
}

/// The inverse of [`pack_rows`]: streams `[1, rows, n, hidden]` and the first stage's f16 taps `[rows, HIDDEN]`.
pub fn unpack_rows(
    packed: &Tensor,
    rows: usize,
    streams: usize,
    hidden: usize,
) -> Result<(Tensor, Vec<Tensor>)> {
    unpack_rows_with_taps(packed, rows, streams, hidden, FIRST_STAGE_TAPS)
}

/// Rows `start..start + len` of the drafter context `[len, TAP_WIDTH]` in `TAP_LAYERS` order: the first stage's taps,
/// then this stage's.
pub fn assemble_taps(front: &[Tensor], own: &[Tensor], start: usize, len: usize) -> Result<Tensor> {
    ensure!(
        front.len() + own.len() == TAP_LAYERS.len(),
        "{} + {} taps where the drafter reads {}",
        front.len(),
        own.len(),
        TAP_LAYERS.len()
    );
    let parts = front
        .iter()
        .chain(own)
        .map(|t| {
            let rows = t.elem_count() / HIDDEN;
            Ok(t.reshape((rows, HIDDEN))?
                .narrow(0, start, len)?
                .to_dtype(TAP_DTYPE)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let taps = Tensor::cat(&parts, 1)?;
    ensure!(taps.dims() == [len, TAP_WIDTH], "taps of {:?}", taps.dims());
    Ok(taps)
}

/// What a round's accepted prefix is measured against.
#[derive(Clone, Copy, Debug)]
pub enum AcceptSource<'r> {
    /// The target's greedy ids of the round's rows: speculative decoding.
    Target,
    /// A recorded greedy stream `s_0, s_1, ..`: the round after `n` emitted tokens keeps drafts while they equal
    /// `s_n..`, emits the stream and so stays on it (teacher forcing).
    Forced(&'r [u32]),
}

/// Accepted drafts and emitted tokens of a round after `n` emitted tokens, from the rows' greedy ids `argmax`.
pub fn decide(
    drafts: &[u32],
    argmax: &[u32],
    n: usize,
    accept: AcceptSource<'_>,
) -> Result<(usize, Vec<u32>)> {
    ensure!(
        argmax.len() == drafts.len() + 1,
        "{} greedy ids for {} drafts",
        argmax.len(),
        drafts.len()
    );
    Ok(match accept {
        AcceptSource::Target => {
            let m = accept_prefix(drafts, argmax);
            (m, argmax[..=m].to_vec())
        }
        AcceptSource::Forced(stream) => {
            let truth = stream
                .get(n..=n + drafts.len())
                .context("the forced stream ends before the round")?;
            let m = accept_prefix(drafts, truth);
            (m, truth[..=m].to_vec())
        }
    })
}

/// The drafter of the last stage: weights replicated on this rank and the embedding rows it starts blocks from.
#[derive(Clone, Copy)]
pub struct DraftSide<'a> {
    pub drafter: &'a Drafter,
    pub embedding: &'a DrafterEmbedding,
}

struct DraftCtx<'a> {
    side: DraftSide<'a>,
    state: DrafterState,
}

pub struct E2eSetup<'a> {
    pub model: &'a Glm5NextModel,
    pub runtime: &'a StageRuntime,
    pub cache_tokens: usize,
    pub pass_rows: usize,
    pub format: Glm5NextKvFormat,
    pub handoff: HandoffMode,
    pub rank: usize,
    pub tp_size: usize,
    pub gather: Option<AllGather>,
    pub kda: KdaVerifyMode,
    /// The last stage's drafter; none on the first stage.
    pub draft: Option<DraftSide<'a>>,
    pub exec: DrafterExec,
}

/// Timings of one round on this stage. GPU times come from CUDA events, host times from wall clocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoundStat {
    pub accepted: usize,
    /// From the round's start to the next one's.
    pub wall_ms: f64,
    /// The stage's verify pass (with the rows' argmax on the last stage).
    pub compute_ms: f64,
    /// The send on the first stage, the wait for the streams on the last.
    pub io_ms: f64,
    /// Host time of the drafter calls (context append, block, head candidates, select), last stage only.
    pub drafter_ms: f64,
    /// The anchor's embedding row.
    pub embed_ms: f64,
    /// The context append; zero in graph mode, whose replay `block_ms` covers both.
    pub ctx_ms: f64,
    pub block_ms: f64,
    /// The head candidates: lm_head shard, all-gather and top 16, also split below.
    pub cands_ms: f64,
    pub lm_head_ms: f64,
    pub gather_ms: f64,
    pub topk_ms: f64,
    pub select_ms: f64,
    /// `drafter_ms` the GPU parts above do not cover: launches, host syncs, waits.
    pub draft_host_ms: f64,
    /// Host time in the token exchange: the wait for the last stage on the first, the publish on the last.
    pub exchange_ms: f64,
}

// Reads the head's step times once the stream has passed them: lm_head, all-gather, top 16.
type HeadTimer = Box<dyn FnOnce() -> candle_core::Result<[f64; 3]>>;

struct DraftMarks {
    start: CudaEvent,
    embed: CudaEvent,
    ctx: CudaEvent,
    block: CudaEvent,
    cands: CudaEvent,
    done: CudaEvent,
    head: HeadTimer,
}

struct Marks {
    begin: CudaEvent,
    middle: CudaEvent,
    end: CudaEvent,
    draft: Option<DraftMarks>,
    stat: RoundStat,
}

/// The prefill's result on every stage: the first generated token and the drafts of the first round.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillOut {
    pub first: u32,
    pub drafts: Vec<u32>,
    pub wall_ms: f64,
    pub drafter_ms: f64,
}

/// One round's result on this stage.
pub struct RoundOut {
    pub argmax: Vec<u32>,
    pub accepted: usize,
    pub emitted: Vec<u32>,
    pub next: Vec<u32>,
}

fn record(device: &Device) -> Result<CudaEvent> {
    Ok(device
        .as_cuda_device()?
        .cuda_stream()
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle_core::Error::wrap)?)
}

fn elapsed(from: &CudaEvent, to: &CudaEvent) -> Result<f64> {
    Ok(f64::from(
        from.elapsed_ms(to).map_err(candle_core::Error::wrap)?,
    ))
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

struct E2ePld {
    state: super::pld::PldState,
    committed: Vec<u32>,
    stop: Vec<u32>,
}

/// One rank's passes of an end-to-end speculative sequence: a pipelined prefill with taps, then verify rounds whose
/// drafts the last stage's drafter proposes.
pub struct E2eDriver<'a> {
    model: &'a Glm5NextModel,
    runtime: &'a StageRuntime,
    cache: Glm5NextCache,
    graphs: Glm5NextVerifyGraphs,
    window: AckWindow,
    pass_rows: usize,
    handoff: HandoffMode,
    rank: usize,
    tp_size: usize,
    gather: Option<AllGather>,
    streams: usize,
    hidden: usize,
    first: bool,
    front_taps: usize,
    taps: Vec<usize>,
    draft_count: usize,
    draft: Option<DraftCtx<'a>>,
    pld: Option<E2ePld>,
    marks: Vec<Marks>,
}

impl<'a> E2eDriver<'a> {
    pub fn new(setup: E2eSetup<'a>) -> Result<Self> {
        let E2eSetup {
            model,
            runtime,
            cache_tokens,
            pass_rows,
            format,
            handoff,
            rank,
            tp_size,
            gather,
            kda,
            draft,
            exec,
        } = setup;
        let spec = model.stage_spec();
        ensure!(
            runtime.layers() == spec.layers,
            "the pipeline gives this stage {:?} but the model loaded {:?}",
            runtime.layers(),
            spec.layers
        );
        ensure!(
            spec.head == draft.is_some(),
            "the drafter runs on the stage with the head, and only there"
        );
        let split_layer = if spec.embed {
            spec.layers.end
        } else {
            spec.layers.start
        };
        let front_taps = first_stage_taps_for_split(split_layer);
        let taps = model.tap_layers();
        let expected = if spec.embed {
            &TAP_LAYERS[..front_taps]
        } else {
            &TAP_LAYERS[front_taps..]
        };
        ensure!(
            taps == expected,
            "this stage owns the tap layers {taps:?}, the handoff expects {expected:?}"
        );
        let cfg = model.config();
        let mut cache = model.new_stage_cache(cache_tokens, format)?;
        cache.set_kda_verify_mode(kda);
        let mut graphs = Glm5NextVerifyGraphs::default();
        graphs.set_taps(&taps);
        let draft = draft
            .map(|side| -> Result<DraftCtx<'a>> {
                Ok(DraftCtx {
                    side,
                    state: side.drafter.new_state_exec(exec)?,
                })
            })
            .transpose()?;
        Ok(Self {
            model,
            runtime,
            cache,
            graphs,
            window: AckWindow::new(NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap()),
            pass_rows,
            handoff,
            rank,
            tp_size,
            gather,
            streams: cfg.mhc_expansion_rate,
            hidden: cfg.hidden_size,
            first: spec.embed,
            front_taps,
            taps,
            draft_count: DRAFTS,
            draft,
            pld: None,
            marks: Vec::new(),
        })
    }

    pub fn enable_pld(&mut self, prompt_ids: &[u32], stop: &[u32]) {
        self.pld = Some(E2ePld {
            state: super::pld::PldState::new(),
            committed: prompt_ids.to_vec(),
            stop: stop.to_vec(),
        });
    }

    pub fn seqlen(&self) -> usize {
        self.cache.seqlen
    }

    /// Forgets the sequence: the target caches, the verify graphs and the drafter context.
    pub fn reset(&mut self) -> Result<()> {
        self.cache.reset();
        self.graphs.clear();
        self.graphs.set_taps(&self.taps);
        self.window = AckWindow::new(NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap());
        self.marks.clear();
        if let Some(ctx) = &mut self.draft {
            ctx.state = ctx.side.drafter.new_state_exec(ctx.state.exec())?;
        }
        if let Some(pld) = &mut self.pld {
            pld.state.reset();
        }
        Ok(())
    }

    /// How the drafter runs from the next sequence on; a no-op on the first stage.
    pub fn set_exec(&mut self, exec: DrafterExec) -> Result<()> {
        if let Some(ctx) = &mut self.draft {
            ctx.state = ctx.side.drafter.new_state_exec(exec)?;
        }
        Ok(())
    }

    pub fn set_kda_mode(&mut self, mode: KdaVerifyMode) {
        self.cache.set_kda_verify_mode(mode);
        self.graphs.clear();
        self.graphs.set_taps(&self.taps);
    }

    /// What the last stage's graph rounds end in: every row's logits, or every row's greedy id from the kernels of
    /// the single-token greedy head (no logits cross the ranks). Eager rounds take logits only.
    pub fn set_head(&mut self, head: VerifyHead) {
        self.graphs.set_head(head);
    }

    pub fn set_draft_count(&mut self, count: usize) -> Result<()> {
        ensure!(
            (1..=DRAFTS).contains(&count),
            "draft count {count} is outside 1..={DRAFTS}"
        );
        self.draft_count = count;
        Ok(())
    }

    fn hand_off_tapped(
        &self,
        forward: &StageForward<'_>,
        streams: &Tensor,
        taps: Option<&[Tensor]>,
        rows: usize,
    ) -> Result<()> {
        let Some(per_rank) = slice_rows(self.handoff, rows, self.tp_size) else {
            let packed = pack_rows_with_taps(streams, taps, rows, self.front_taps)?;
            return Ok(forward.hand_off(rows, &[&packed])?);
        };
        let mine =
            pack_sliced_rows_with_taps(streams, taps, rows, self.front_taps, self.rank, per_rank)?;
        Ok(forward.hand_off(per_rank, &[&mine])?)
    }

    fn receive(&self, forward: &StageForward<'_>, rows: usize) -> Result<(Tensor, Vec<Tensor>)> {
        let incoming = match slice_rows(self.handoff, rows, self.tp_size) {
            None => forward.receive(rows)?.pop(),
            Some(per_rank) => {
                let gather = self
                    .gather
                    .as_ref()
                    .context("a sliced handoff needs the stage's all-gather")?;
                match forward.receive(per_rank)?.pop() {
                    Some(mine) => Some(gather.all_gather(&mine)?.narrow(0, 0, rows)?),
                    None => None,
                }
            }
        };
        let packed = incoming.context("the handoff carried no rows")?;
        unpack_rows_with_taps(&packed, rows, self.streams, self.hidden, self.front_taps)
    }

    // Appends `taps` `[rows, TAP_WIDTH]` of the target positions from `first_pos` to the drafter context.
    fn append_context(&mut self, taps: &Tensor, first_pos: usize) -> Result<()> {
        let ctx = self
            .draft
            .as_mut()
            .context("only the last stage keeps a drafter context")?;
        let rows = taps.dim(0)?;
        for start in (0..rows).step_by(MAX_CONTEXT_ROWS) {
            let len = MAX_CONTEXT_ROWS.min(rows - start);
            let part = taps.narrow(0, start, len)?.contiguous()?;
            ctx.side
                .drafter
                .append_context(&mut ctx.state, &part, first_pos + start)?;
        }
        Ok(())
    }

    fn try_pld(
        &mut self,
        append: Option<(&Tensor, usize)>,
        anchor: u32,
    ) -> Result<Option<Vec<u32>>> {
        let vocab_size = self.model.config().vocab_size as u32;
        let drafted = match &mut self.pld {
            Some(pld) => pld.state.propose(super::pld::PldQuery {
                committed: &pld.committed,
                anchor,
                max_drafts: DRAFTS,
                stop_tokens: &pld.stop,
                vocab_size,
                pad_to_max: true,
            }),
            None => None,
        };
        if drafted.is_some() {
            if let Some((taps, first_pos)) = append {
                self.append_context(taps, first_pos)?;
            }
        }
        Ok(drafted)
    }

    // The block `[anchor, MASK x 7]` after the context row at `last_pos`: its `DRAFTS` drafts.
    // Appends `append` (the round's accepted taps and their first position) when given, then drafts the block
    // `[anchor, MASK x 7]` after the context row at `last_pos`: its `DRAFTS` drafts.
    fn propose(
        &mut self,
        append: Option<(&Tensor, usize)>,
        anchor: u32,
        last_pos: usize,
    ) -> Result<(Vec<u32>, DraftMarks)> {
        let device = self.model.device();
        let ctx = self.draft.as_mut().context("only the last stage drafts")?;
        let start = record(device)?;
        let anchor_embed = ctx.side.embedding.rows(&[anchor])?;
        let mask_embed = ctx.side.embedding.mask_embed();
        let embed = record(device)?;
        let (ctx_at, hidden) = match (append, ctx.state.exec()) {
            (Some((taps, first_pos)), DrafterExec::Graph) => {
                let at = record(device)?;
                let hidden = ctx.side.drafter.round_hidden(
                    &mut ctx.state,
                    taps,
                    first_pos,
                    &anchor_embed,
                    mask_embed,
                )?;
                ensure!(
                    ctx.state.next_pos() == last_pos + 1,
                    "the drafter context ends at {}, not after {last_pos}",
                    ctx.state.next_pos()
                );
                (at, hidden)
            }
            (append, _) => {
                if let Some((taps, first_pos)) = append {
                    ctx.side
                        .drafter
                        .append_context(&mut ctx.state, taps, first_pos)?;
                }
                let at = record(device)?;
                let hidden = ctx.side.drafter.block_hidden(
                    &mut ctx.state,
                    &anchor_embed,
                    mask_embed,
                    last_pos,
                )?;
                (at, hidden)
            }
        };
        let count = self.draft_count;
        let block = record(device)?;
        let (cands, head) = self.model.head_candidates_timed(
            &hidden
                .narrow(0, 1, count)?
                .to_dtype(HEAD_DTYPE)?
                .contiguous()?,
        )?;
        let cands_at = record(device)?;
        let drafts = ctx.side.drafter.select_n(&hidden, &cands, anchor, count)?;
        let done = record(device)?;
        ensure!(
            drafts.len() == count,
            "the drafter proposed {} drafts, not {count}",
            drafts.len()
        );
        let head: HeadTimer =
            Box::new(move || head.times().map(|t| [t.lm_head_ms, t.gather_ms, t.topk_ms]));
        Ok((
            drafts,
            DraftMarks {
                start,
                embed,
                ctx: ctx_at,
                block,
                cands: cands_at,
                done,
                head,
            },
        ))
    }

    /// Prefills the prompt (`[1, len]` ids on the first stage) in pipelined chunks. The last stage appends the taps of
    /// the last `WINDOW` prompt rows to the drafter context and drafts after the first generated token; every stage
    /// returns that token and the drafts.
    pub fn prefill(&mut self, prompt: Option<&Tensor>, len: usize) -> Result<PrefillOut> {
        ensure!(len > 0, "an empty prefill");
        let begin = Instant::now();
        let limit = self.cache.chunk_rows(1).min(self.pass_rows);
        let chunks = pipelined_chunk_plan(1, len, limit);
        let last = chunks.len() - 1;
        let window_start = len.saturating_sub(WINDOW);
        let runtime = self.runtime;
        let mut drafter_ms = 0.0;
        let mut result = None;
        for (c, range) in chunks.iter().enumerate() {
            let rows = range.len();
            let sampled = c == last;
            let record_rows = if sampled { 1 + self.draft_count } else { 0 };
            let need_taps = range.end > window_start;
            let forward = runtime.begin_forward();
            if self.first {
                let prompt = prompt.context("the first stage needs the prompt ids")?;
                let raw_ids = prompt.narrow(1, range.start, rows)?;
                let home = self.model.token_device(PassKind::Prefill, rows);
                let ids = if raw_ids.device().same_device(&home) {
                    raw_ids
                } else {
                    raw_ids.force_contiguous()?.to_device(&home)?
                };
                let input = Glm5NextStageIn::Ids(&ids);
                let (out, taps) = if need_taps {
                    let (out, taps) = self.model.forward_stage_taps(
                        input,
                        &mut self.cache,
                        &self.taps,
                        TapPath::Prefill,
                    )?;
                    (out, Some(taps))
                } else {
                    (self.model.forward_stage(input, &mut self.cache)?, None)
                };
                let Glm5NextStageOut::Streams(streams) = out else {
                    bail!("the first stage returned no streams");
                };
                while self.window.must_wait() {
                    let ack_rows = self.window.acked().context("no handoff is in flight")?;
                    let early = runtime.exchange_outcomes(ack_rows, Vec::new)?;
                    ensure!(
                        early.is_empty(),
                        "a sampled record arrived before the last chunk was sent"
                    );
                }
                self.hand_off_tapped(&forward, &streams, taps.as_deref(), rows)?;
                self.window.sent(record_rows);
                continue;
            }
            let (incoming, front) = self.receive(&forward, rows)?;
            let input = Glm5NextStageIn::Streams(&incoming);
            let out = if need_taps {
                let head_out = if sampled {
                    match self.graphs.head() {
                        VerifyHead::Greedy => TapHeadOut::Greedy,
                        VerifyHead::Logits => TapHeadOut::Logits,
                    }
                } else {
                    TapHeadOut::None
                };
                let (out, own) = self.model.forward_stage_taps_opts(
                    input,
                    &mut self.cache,
                    &self.taps,
                    TapPath::Prefill,
                    head_out,
                )?;
                let ctx_start = range.start.max(window_start);
                let taps =
                    assemble_taps(&front, &own, ctx_start - range.start, range.end - ctx_start)?;
                let t = Instant::now();
                self.append_context(&taps, ctx_start)?;
                drafter_ms += ms_since(t);
                Some(out)
            } else if sampled {
                Some(self.model.forward_stage(input, &mut self.cache)?)
            } else {
                self.model.advance_stage_prefill(input, &mut self.cache)?;
                None
            };
            if !sampled {
                forward.finish()?;
                runtime.exchange_outcomes(0, Vec::new)?;
                continue;
            }
            let first = match out.context("the sampled prefill chunk produced no output")? {
                Glm5NextStageOut::Tokens(tokens) => *tokens
                    .read()?
                    .last()
                    .context("the prefill produced no tokens")?,
                Glm5NextStageOut::Logits(logits) => *greedy_device(&logits)?
                    .to_vec1::<u32>()?
                    .last()
                    .context("the prefill produced no logits")?,
                Glm5NextStageOut::Streams(_) => bail!("the last stage returned no head output"),
            };
            let t = Instant::now();
            let drafts = match self.try_pld(None, first)? {
                Some(d) => d,
                None => self.propose(None, first, len - 1)?.0,
            };
            drafter_ms += ms_since(t);
            let mut published = vec![first];
            published.extend_from_slice(&drafts);
            let outcomes = runtime.exchange_outcomes(record_rows, || {
                published.iter().map(|&t| sampled_outcome(t)).collect()
            })?;
            forward.finish()?;
            let tokens = tokens_of(&outcomes)?;
            result = Some((tokens[0], tokens[1..].to_vec()));
        }
        if self.first {
            let mut outcomes = Vec::new();
            while !self.window.is_empty() {
                let ack_rows = self.window.acked().context("no handoff is in flight")?;
                outcomes = runtime.exchange_outcomes(ack_rows, Vec::new)?;
            }
            let tokens = tokens_of(&outcomes)?;
            ensure!(
                tokens.len() == 1 + self.draft_count,
                "a short prefill record"
            );
            result = Some((tokens[0], tokens[1..].to_vec()));
        }
        let (first, drafts) = result.context("the prefill produced no token")?;
        Ok(PrefillOut {
            first,
            drafts,
            wall_ms: ms_since(begin),
            drafter_ms,
        })
    }

    fn verify_pass(
        &mut self,
        input: Glm5NextStageIn<'_>,
        mode: PassMode,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        Ok(match mode {
            PassMode::Eager => {
                self.model.sync_verify_past(&self.cache, &self.graphs)?;
                let head_out = match self.graphs.head() {
                    VerifyHead::Greedy => TapHeadOut::Greedy,
                    VerifyHead::Logits => TapHeadOut::Logits,
                };
                self.model.forward_stage_taps_opts(
                    input,
                    &mut self.cache,
                    &self.taps,
                    TapPath::Verify,
                    head_out,
                )?
            }
            PassMode::Graph => {
                let out = self.model.forward_stage_verify_graph(
                    input,
                    &mut self.cache,
                    &mut self.graphs,
                )?;
                (out, self.graphs.tap_outputs().to_vec())
            }
        })
    }

    /// One verify round over `ids` (`[t_last, d_1..d_k]`) after `n` emitted tokens on every stage: commits the
    /// accepted rows, and on the last stage appends their taps and drafts the next round.
    pub fn round(
        &mut self,
        ids: &[u32],
        n: usize,
        accept: AcceptSource<'_>,
        mode: PassMode,
    ) -> Result<RoundOut> {
        let rows = ids.len();
        ensure!(
            (2..=MAX_VERIFY_ROWS).contains(&rows),
            "a round verifies 2..={MAX_VERIFY_ROWS} rows, not {rows}"
        );
        let drafts = &ids[1..];
        let record_rows = rows + self.draft_count;
        let device = self.model.device().clone();
        let runtime = self.runtime;
        let forward = runtime.begin_forward();
        if self.first {
            let input = Tensor::from_slice(ids, (1, rows), &device)?;
            let begin = record(&device)?;
            let (out, taps) = self.verify_pass(Glm5NextStageIn::Ids(&input), mode)?;
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("the first stage returned no streams");
            };
            let middle = record(&device)?;
            self.hand_off_tapped(&forward, &streams, Some(taps.as_slice()), rows)?;
            let end = record(&device)?;
            let wait = Instant::now();
            let outcomes = runtime.exchange_outcomes(record_rows, Vec::new)?;
            let exchange_ms = ms_since(wait);
            let tokens = tokens_of(&outcomes)?;
            ensure!(tokens.len() == record_rows, "a short round record");
            let (argmax, next) = tokens.split_at(rows);
            let (m, emitted) = decide(drafts, argmax, n, accept)?;
            self.cache.commit_verified(m + 1)?;
            self.marks.push(Marks {
                begin,
                middle,
                end,
                draft: None,
                stat: RoundStat {
                    accepted: m,
                    exchange_ms,
                    ..RoundStat::default()
                },
            });
            return Ok(RoundOut {
                argmax: argmax.to_vec(),
                accepted: m,
                emitted,
                next: next.to_vec(),
            });
        }
        let begin = record(&device)?;
        let (incoming, front) = self.receive(&forward, rows)?;
        let middle = record(&device)?;
        let (out, own) = self.verify_pass(Glm5NextStageIn::Streams(&incoming), mode)?;
        let argmax = match &out {
            Glm5NextStageOut::Logits(logits) => greedy_device(logits)?.to_vec1::<u32>()?,
            Glm5NextStageOut::Tokens(tokens) => tokens.read()?,
            Glm5NextStageOut::Streams(_) => bail!("the last stage returned no head output"),
        };
        let end = record(&device)?;
        let (m, emitted) = decide(drafts, &argmax, n, accept)?;
        if let Some(pld) = &mut self.pld {
            pld.state.record_round_outcome(m);
            pld.committed.extend_from_slice(&ids[..m + 1]);
        }
        let draft_start = Instant::now();
        let taps = assemble_taps(&front, &own, 0, m + 1)?;
        self.cache.commit_verified(m + 1)?;
        let first_pos = self.cache.seqlen - (m + 1);
        let anchor = *emitted.last().context("a round emitted nothing")?;
        let (next, draft) = match self.try_pld(Some((&taps, first_pos)), anchor)? {
            Some(d) => (d, None),
            None => {
                let (d, marks) = self.propose(Some((&taps, first_pos)), anchor, first_pos + m)?;
                (d, Some(marks))
            }
        };
        let drafter_ms = ms_since(draft_start);
        let mut published = argmax.clone();
        published.extend_from_slice(&next);
        let publish = Instant::now();
        let outcomes = runtime.exchange_outcomes(record_rows, || {
            published.iter().map(|&t| sampled_outcome(t)).collect()
        })?;
        forward.finish()?;
        let exchange_ms = ms_since(publish);
        let tokens = tokens_of(&outcomes)?;
        ensure!(tokens == published, "the published round record changed");
        self.marks.push(Marks {
            begin,
            middle,
            end,
            draft,
            stat: RoundStat {
                accepted: m,
                drafter_ms,
                exchange_ms,
                ..RoundStat::default()
            },
        });
        Ok(RoundOut {
            argmax,
            accepted: m,
            emitted,
            next,
        })
    }

    /// Every round's times since the last call. Blocks on the stream.
    pub fn take_stats(&mut self) -> Result<Vec<RoundStat>> {
        self.model.device().synchronize()?;
        let first = self.first;
        std::mem::take(&mut self.marks)
            .into_iter()
            .map(|m| {
                let a = elapsed(&m.begin, &m.middle)?;
                let b = elapsed(&m.middle, &m.end)?;
                let (compute_ms, io_ms) = if first { (a, b) } else { (b, a) };
                let mut stat = RoundStat {
                    compute_ms,
                    io_ms,
                    ..m.stat
                };
                if let Some(d) = m.draft {
                    stat.embed_ms = elapsed(&d.start, &d.embed)?;
                    stat.ctx_ms = elapsed(&d.embed, &d.ctx)?;
                    stat.block_ms = elapsed(&d.ctx, &d.block)?;
                    stat.cands_ms = elapsed(&d.block, &d.cands)?;
                    stat.select_ms = elapsed(&d.cands, &d.done)?;
                    [stat.lm_head_ms, stat.gather_ms, stat.topk_ms] = (d.head)()?;
                    let gpu = stat.ctx_ms
                        + stat.embed_ms
                        + stat.block_ms
                        + stat.cands_ms
                        + stat.select_ms;
                    stat.draft_host_ms = (stat.drafter_ms - gpu).max(0.0);
                }
                Ok(stat)
            })
            .collect()
    }
}

/// What one end-to-end run does: block size, pass mode, at most `tokens` emitted tokens (the prefill's included),
/// stop ids, and what the drafts are accepted against.
pub struct E2ePlan<'r> {
    pub config: SpecConfig,
    pub mode: PassMode,
    pub tokens: usize,
    pub stop: &'r [u32],
    pub accept: AcceptSource<'r>,
}

/// Teacher-forced agreement of a run along a recorded stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForcedStats {
    /// Whether the prefill's token was the stream's first; the run has no rounds otherwise.
    pub first_equal: bool,
    /// Rounds whose draft j equals the stream at its position, per j.
    pub draft_match: Vec<usize>,
    pub draft_rounds: usize,
    /// Rows of the kept prefixes whose target greedy id equals the stream.
    pub argmax_equal: usize,
    pub argmax_rows: usize,
}

pub struct E2eRun {
    pub emitted: Vec<u32>,
    pub rounds: Vec<RoundStat>,
    pub metrics: SpecMetrics,
    pub prefill: PrefillOut,
    pub forced: Option<ForcedStats>,
}

/// One sequence on every rank of every stage: reset, prefill, then rounds until `plan.tokens` tokens or a stop id.
pub fn run_e2e(
    driver: &mut E2eDriver<'_>,
    prompt: Option<&Tensor>,
    prompt_len: usize,
    plan: &E2ePlan<'_>,
) -> Result<E2eRun> {
    let k = plan.config.block();
    driver.set_draft_count(k)?;
    driver.reset()?;
    let prefill = driver.prefill(prompt, prompt_len)?;
    let mut emitted = vec![prefill.first];
    let mut drafts = prefill.drafts.clone();
    let mut metrics = SpecMetrics::new(k);
    let mut forced = match plan.accept {
        AcceptSource::Target => None,
        AcceptSource::Forced(stream) => Some(ForcedStats {
            first_equal: stream.first() == Some(&prefill.first),
            draft_match: vec![0; k],
            ..ForcedStats::default()
        }),
    };
    let mut walls = Vec::new();
    let mut start = Instant::now();
    loop {
        let n = emitted.len();
        let last = emitted[n - 1];
        if n >= plan.tokens || plan.stop.contains(&last) {
            break;
        }
        if let (AcceptSource::Forced(stream), Some(f)) = (plan.accept, &forced) {
            if !f.first_equal || n + k >= stream.len() {
                break;
            }
        }
        let mut ids = Vec::with_capacity(k + 1);
        ids.push(last);
        ids.extend_from_slice(&drafts[..k]);
        let out = driver
            .round(&ids, n, plan.accept, plan.mode)
            .with_context(|| format!("round of {} rows after {n} tokens", ids.len()))?;
        if let (AcceptSource::Forced(stream), Some(f)) = (plan.accept, &mut forced) {
            f.draft_rounds += 1;
            for (j, d) in ids[1..].iter().enumerate() {
                f.draft_match[j] += usize::from(stream[n + j] == *d);
            }
            for i in 0..=out.accepted {
                f.argmax_rows += 1;
                f.argmax_equal += usize::from(out.argmax[i] == stream[n + i]);
            }
        }
        metrics.record(out.accepted);
        emitted.extend_from_slice(&out.emitted);
        drafts = out.next;
        let now = Instant::now();
        walls.push((now - start).as_secs_f64() * 1e3);
        start = now;
        // A stop id inside the round ends the sequence even when tokens follow it.
        if out.emitted.iter().any(|t| plan.stop.contains(t)) {
            break;
        }
    }
    if let Some(stop) = emitted.iter().position(|t| plan.stop.contains(t)) {
        emitted.truncate(stop + 1);
    }
    emitted.truncate(plan.tokens);
    let mut rounds = driver.take_stats()?;
    for (stat, wall) in rounds.iter_mut().zip(walls) {
        stat.wall_ms = wall;
    }
    Ok(E2eRun {
        emitted,
        rounds,
        metrics,
        prefill,
        forced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const STREAMS: usize = 4;
    const SMALL_HIDDEN: usize = 8;

    #[test]
    fn decide_follows_the_target_or_the_forced_stream() {
        let (m, e) = decide(&[5, 6, 9], &[5, 6, 7, 8], 3, AcceptSource::Target).unwrap();
        assert_eq!((m, e), (2, vec![5, 6, 7]));
        let stream = [0, 1, 2, 5, 6, 7, 8, 9];
        let (m, e) = decide(&[5, 6, 9], &[1, 1, 1, 1], 3, AcceptSource::Forced(&stream)).unwrap();
        assert_eq!((m, e), (2, vec![5, 6, 7]));
        let (m, e) = decide(&[5, 6, 7], &[0; 4], 3, AcceptSource::Forced(&stream)).unwrap();
        assert_eq!((m, e), (3, vec![5, 6, 7, 8]));
        assert!(decide(&[5, 6, 7], &[0; 4], 5, AcceptSource::Forced(&stream)).is_err());
        assert!(decide(&[5], &[5], 0, AcceptSource::Target).is_err());
    }

    #[test]
    fn packed_rows_round_trip() {
        let dev = Device::Cpu;
        let rows = 3;
        let hidden = SMALL_HIDDEN;
        let streams = Tensor::randn(0f32, 1.0, (1, rows, STREAMS, hidden), &dev).unwrap();
        let taps = (0..FIRST_STAGE_TAPS)
            .map(|_| {
                Tensor::randn(0f32, 1.0, (rows, HIDDEN), &dev)
                    .unwrap()
                    .to_dtype(TAP_DTYPE)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let packed = pack_rows(&streams, Some(taps.as_slice()), rows).unwrap();
        assert_eq!(packed.dims(), [rows, packed_row_elems(STREAMS * hidden)]);
        let (s, t) = unpack_rows(&packed, rows, STREAMS, hidden).unwrap();
        let flat = |x: &Tensor| {
            x.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(flat(&s), flat(&streams));
        for (a, b) in t.iter().zip(&taps) {
            assert_eq!(a.dtype(), TAP_DTYPE);
            assert_eq!(flat(a), flat(b));
        }
        let zeros = pack_rows(&streams, None, rows).unwrap();
        let (_, t) = unpack_rows(&zeros, rows, STREAMS, hidden).unwrap();
        assert!(flat(&t[0]).iter().all(|&v| v == 0.0));
        let own = (FIRST_STAGE_TAPS..TAP_LAYERS.len())
            .map(|i| Tensor::full(i as f32, (rows, HIDDEN), &dev).unwrap())
            .collect::<Vec<_>>();
        let ctx = assemble_taps(&taps, &own, 1, 2).unwrap();
        assert_eq!(ctx.dims(), [2, TAP_WIDTH]);
        let row = ctx.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(row[0][TAP_WIDTH - 1], (TAP_LAYERS.len() - 1) as f32);
        assert_eq!(
            row[1][..HIDDEN],
            flat(&taps[0].narrow(0, 2, 1).unwrap())[..]
        );
    }

    #[test]
    fn custom_split_taps_round_trip() {
        let dev = Device::Cpu;
        let rows = 2;
        let hidden = SMALL_HIDDEN;
        let streams = Tensor::randn(0f32, 1.0, (1, rows, STREAMS, hidden), &dev).unwrap();

        let front_26_22 = first_stage_taps_for_split(26);
        assert_eq!(front_26_22, 3);
        let taps3 = (0..front_26_22)
            .map(|i| {
                Tensor::full((i + 1) as f32, (rows, HIDDEN), &dev)
                    .unwrap()
                    .to_dtype(TAP_DTYPE)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let packed3 = pack_rows_with_taps(&streams, Some(&taps3), rows, front_26_22).unwrap();
        assert_eq!(
            packed3.dims(),
            [
                rows,
                packed_row_elems_for_taps(STREAMS * hidden, front_26_22)
            ]
        );
        let (s3, unpacked3) =
            unpack_rows_with_taps(&packed3, rows, STREAMS, hidden, front_26_22).unwrap();
        assert_eq!(s3.dims(), [1, rows, STREAMS, hidden]);
        assert_eq!(unpacked3.len(), 3);
        let own2 = (front_26_22..TAP_LAYERS.len())
            .map(|i| Tensor::full((i + 1) as f32, (rows, HIDDEN), &dev).unwrap())
            .collect::<Vec<_>>();
        let ctx = assemble_taps(&unpacked3, &own2, 0, rows).unwrap();
        assert_eq!(ctx.dims(), [rows, TAP_WIDTH]);

        let front_zero = first_stage_taps_for_split(5);
        assert_eq!(front_zero, 0);
        let packed0 = pack_rows_with_taps(&streams, None, rows, front_zero).unwrap();
        assert_eq!(packed0.dims(), [rows, STREAMS * hidden]);
        let (_, unpacked0) =
            unpack_rows_with_taps(&packed0, rows, STREAMS, hidden, front_zero).unwrap();
        assert!(unpacked0.is_empty());
    }

    #[test]
    fn bitcast_taps_preserve_arbitrary_bits_and_sliced_packing_matches_whole() {
        let dev = Device::Cpu;
        let rows = 5;
        let hidden = SMALL_HIDDEN;
        let streams = Tensor::randn(0f32, 1.0, (1, rows, STREAMS, hidden), &dev).unwrap();
        let raw_halves: Vec<half::f16> = (0..rows * HIDDEN)
            .map(|i| half::f16::from_bits(0x7c01u16.wrapping_add(i as u16 * 13)))
            .collect();
        let tap0 = Tensor::from_vec(raw_halves.clone(), (rows, HIDDEN), &dev).unwrap();
        let tap1 = Tensor::from_vec(
            raw_halves.iter().rev().copied().collect::<Vec<_>>(),
            (rows, HIDDEN),
            &dev,
        )
        .unwrap();
        let taps = [tap0, tap1];
        let whole = pack_rows_with_taps(&streams, Some(&taps), rows, FIRST_STAGE_TAPS).unwrap();
        assert_eq!(
            whole.dims(),
            [rows, STREAMS * hidden + FIRST_STAGE_TAPS * TAP_F32_ELEMS]
        );
        let per_rank = 2;
        let mut pieces = Vec::new();
        for rank in 0..4 {
            pieces.push(
                pack_sliced_rows_with_taps(
                    &streams,
                    Some(&taps),
                    rows,
                    FIRST_STAGE_TAPS,
                    rank,
                    per_rank,
                )
                .unwrap(),
            );
        }
        let gathered = Tensor::cat(&pieces.iter().collect::<Vec<_>>(), 0)
            .unwrap()
            .narrow(0, 0, rows)
            .unwrap();
        let (_, unpacked) =
            unpack_rows_with_taps(&gathered, rows, STREAMS, hidden, FIRST_STAGE_TAPS).unwrap();
        let got0 = unpacked[0]
            .flatten_all()
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap();
        let got1 = unpacked[1]
            .flatten_all()
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap();
        for (a, b) in got0.iter().zip(&raw_halves) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in got1.iter().zip(raw_halves.iter().rev()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
