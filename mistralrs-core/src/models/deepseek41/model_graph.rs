use std::sync::Mutex;

use anyhow::{ensure, Context, Result};
use candle_core::{cuda_backend::cudarc::driver::sys::CUstreamCaptureMode, Tensor};

use super::{
    attn::AttnEngine,
    attn_fast::upload_step,
    engram_fast::StagedRows,
    hc_fast::Residual,
    layer::Stream,
    model::{Deepseek41Model, LogitRows, SegmentInput, SegmentOutput},
    model_fast::{staged_feed, FastStep, RouteSink},
    state::{Frame, SeqState, StepMeta},
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        CudaGraphMemoryPoolGuard,
    },
};

const ENGRAM_GRAPH_RING: usize = 0;
const GRAPH_ROWS: usize = 1;

#[derive(Default)]
pub(super) struct DecodeState {
    warm: Option<(usize, LogitRows)>,
    graph: Option<Mutex<DecodeGraph>>,
    #[cfg(test)]
    executed: bool,
}

#[cfg(test)]
impl DecodeState {
    pub(super) fn has_graph(&self) -> bool {
        self.graph.is_some()
    }

    pub(super) fn executed_graph(&self) -> bool {
        self.executed
    }

    pub(super) fn write_debug_dot(&self, path: &std::path::Path) -> Result<()> {
        if let Some(graph) = &self.graph {
            graph
                .lock()
                .expect("decode graph")
                .handle
                .write_debug_dot(path)?;
        }
        Ok(())
    }
}

impl DecodeState {
    // Cache buffers keep their addresses across sequence resets.
    pub(super) fn begin_sequence(&mut self) {
        #[cfg(test)]
        {
            self.executed = false;
        }
    }

    pub(super) fn clear_graph(&mut self) {
        self.graph = None;
    }
}

struct DecodeGraph {
    handle: CudaGraphHandle,
    input: GraphInput,
    steps: Vec<(usize, StepMeta)>,
    output: SegmentOutput,
    /// Captured route-id buffers, kept only while a route trace runs; read after each replay.
    routes: Vec<(usize, Tensor)>,
    _frame: Frame,
    _staged: Option<StagedRows>,
    _pool: CudaGraphMemoryPoolGuard,
}

enum GraphInput {
    Fresh(Tensor),
    Settled(Stream),
}

impl GraphInput {
    fn residual(&self) -> Residual {
        match self {
            Self::Fresh(h) => Residual::Fresh { h: h.clone() },
            Self::Settled(stream) => Residual::Settled(stream.clone()),
        }
    }

    fn overwrite(&self, incoming: &Self) -> Result<()> {
        match (self, incoming) {
            (Self::Fresh(dst), Self::Fresh(src)) => overwrite(dst, src)?,
            (Self::Settled(dst), Self::Settled(src)) => {
                overwrite(&dst.h, &src.h)?;
                overwrite(&dst.pre_mix, &src.pre_mix)?;
            }
            _ => anyhow::bail!("the graph's segment input changed kind"),
        }
        Ok(())
    }
}

fn overwrite(dst: &Tensor, src: &Tensor) -> candle_core::Result<()> {
    if dst.dims() != src.dims() || dst.dtype() != src.dtype() {
        candle_core::bail!("graph input shape or dtype changed");
    }
    if dev_ptr(dst)? == dev_ptr(src)? {
        return Ok(());
    }
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    // Safety: both contiguous allocations remain live for this stream-ordered copy.
    unsafe {
        candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async(
            dev_ptr(dst)?,
            dev_ptr(src)?,
            dst.elem_count() * dst.dtype().size_in_bytes(),
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

impl Deepseek41Model {
    fn graph_input(&self, input: &SegmentInput<'_>) -> Result<GraphInput> {
        match (&self.embed, &input.stream) {
            (Some(embed), None) => {
                let ids = input.tokens.context("the embedding needs token ids")?;
                let x = embed.forward(ids, &self.device)?;
                Ok(GraphInput::Fresh(
                    x.unsqueeze(1)?
                        .broadcast_as((ids.len(), self.config.hc_mult, self.config.hidden_size))?
                        .contiguous()?,
                ))
            }
            (None, Some(stream)) => Ok(GraphInput::Settled(stream.clone())),
            _ => anyhow::bail!("invalid graph segment input"),
        }
    }

    pub(super) fn forward_graph(
        &self,
        input: SegmentInput<'_>,
        rows: LogitRows,
        state: &mut SeqState,
    ) -> Result<SegmentOutput> {
        ensure!(
            input.start == state.position,
            "decode starts at {} but the state is at {}",
            input.start,
            state.position
        );
        let n = input
            .tokens
            .map(<[u32]>::len)
            .or_else(|| input.stream.as_ref().map(|s| s.h.dims()[0]))
            .context("decode has no input")?;
        let key = (n, rows);
        #[cfg(test)]
        {
            state.decode.executed = false;
        }
        if n != GRAPH_ROWS || input.start == 0 || state.verifying() {
            return self.forward_observed(input, rows, state, &mut |_, _| Ok(()));
        }
        if state.decode.warm != Some(key) {
            state.decode.graph = None;
            state.decode.warm = Some(key);
            let _metadata = self.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            return self.forward_observed(input, rows, state, &mut |_, _| Ok(()));
        }
        for block in &self.blocks {
            if let AttnEngine::Fast(attn) = &block.attn.engine {
                attn.check_range(input.start, n)?;
            }
        }
        ensure!(
            state
                .sources
                .values()
                .all(|source| source.pushed == input.start),
            "decode compressor positions differ from the sequence"
        );
        match (&self.embed, &input.stream) {
            (Some(_), None) => {
                input.tokens.context("the embedding needs token ids")?;
            }
            (None, Some(_)) => {}
            _ => anyhow::bail!("invalid graph segment input"),
        }
        let feeds = self.engram_feeds(
            input.tokens,
            input.start,
            state,
            None,
            Some(ENGRAM_GRAPH_RING),
        )?;
        let incoming = self.graph_input(&input)?;
        if let Some(graph) = state.decode.graph.take() {
            let result = {
                let mut graph = graph.lock().expect("decode graph");
                graph.input.overwrite(&incoming)?;
                for (layer, step) in &mut graph.steps {
                    let fresh =
                        upload_step(input.start, n, state.windows[layer].valid(), &self.device)?;
                    overwrite(&step.pos, &fresh.pos)?;
                    overwrite(&step.rows, &fresh.rows)?;
                }
                // The token's row reads ran behind the uploads above.
                if let Some(staged) = staged_feed(&feeds) {
                    staged.wait()?;
                    staged.upload_to_device(&self.device)?;
                }
                state.account_device_step(n)?;
                graph.handle.launch()?;
                if let Some(sink) = self.route_sink() {
                    sink.extend(&graph.routes);
                }
                if let Some(staged) = staged_feed(&feeds) {
                    if staged.uses_device_map() {
                        staged.note_reads(&self.device)?;
                    }
                }
                graph.output.clone()
            };
            state.decode.graph = Some(graph);
            #[cfg(test)]
            {
                state.decode.executed = true;
            }
            return Ok(result);
        }
        if let Some(staged) = staged_feed(&feeds) {
            staged.wait()?;
            staged.upload_to_device(&self.device)?;
        }
        let mut frame = Frame::default();
        let mut steps = Vec::new();
        for block in &self.blocks {
            let layer = block.plan.index;
            let valid = state.windows[&layer].valid();
            if frame.fast.steps.iter().all(|step| step.ring_valid != valid) {
                let meta = upload_step(input.start, n, valid, &self.device)?;
                frame.fast.steps.push(meta.clone());
                steps.push((layer, meta));
            }
        }
        let routes_mark = self.route_sink().map_or(0, RouteSink::len);
        self.device.synchronize()?;
        let stream = self.device.as_cuda_device()?.cuda_stream();
        let pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _metadata = self.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        if let Err(error) =
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(error).into());
        }
        let output = self.run_fast_layers(
            FastStep {
                residual: incoming.residual(),
                engram: &feeds,
                start: input.start,
                rows,
                state,
                frame: &mut frame,
                prefill: false,
                row_plan: None,
            },
            &mut |_, _| Ok(()),
            &mut |_, _, _| Ok(()),
        );
        let handle = if output.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (output, handle) = (
            output?,
            handle?.context("the decode capture produced no graph")?,
        );
        let routes = self
            .route_sink()
            .map(|sink| sink.since(routes_mark))
            .unwrap_or_default();
        drop(scope);
        handle.upload()?;
        handle.launch()?;
        if let Some(staged) = staged_feed(&feeds) {
            if staged.uses_device_map() {
                staged.note_reads(&self.device)?;
            }
        }
        let result = output.clone();
        state.decode.graph = Some(Mutex::new(DecodeGraph {
            handle,
            input: incoming,
            steps,
            output,
            routes,
            _frame: frame,
            _staged: staged_feed(&feeds).cloned(),
            _pool: pool,
        }));
        #[cfg(test)]
        {
            state.decode.executed = true;
        }
        Ok(result)
    }
}
