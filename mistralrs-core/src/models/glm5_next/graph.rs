//! Single-token decode steps of [`Glm5NextModel`], or of one of its pipeline stages, replayed from captured CUDA graphs.
//! A cache's graph is keyed by the batch, the MLA launch bucket and the head mode; the first step of a key runs eagerly,
//! the second is captured, later ones replay. The graph's input buffer holds the token ids of the stage that owns the
//! embedding and the incoming streams of the others; its output buffer holds the logits or the greedy token ids of the
//! stage that owns the head and the streams of the others.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard},
};

use candle_core::{
    cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstreamCaptureMode},
    DType, Device, Result, Tensor,
};

use super::{
    config::Glm5NextKvFormat,
    mla::decode_graph_bucket,
    model::{
        token_rows, verify::compact_copy, Glm5NextCache, Glm5NextModel, RaggedForward, RaggedTables,
    },
    stage::{Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, STREAM_DTYPE},
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    },
    v100::glm5_mla::DecodeBucket,
};

const MAX_CACHED_RAGGED_GRAPHS: usize = 16;
const MAX_WARMED_RAGGED_KEYS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GraphKey {
    batch: usize,
    mla: DecodeBucket,
    head: Glm5NextHeadMode,
    has_cold: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RaggedGraphKey {
    batch: usize,
    mla: DecodeBucket,
    format: Glm5NextKvFormat,
    kda_leapquant: bool,
    head: Glm5NextHeadMode,
}

struct RaggedGraphState {
    handle: CudaGraphHandle,
    input: Tensor,
    mla_table: Tensor,
    kda_table: Tensor,
    output: Glm5NextStageOut,
}

struct RaggedDecodeGraph {
    state: Mutex<RaggedGraphState>,
}

impl RaggedDecodeGraph {
    fn state(&self) -> Result<MutexGuard<'_, RaggedGraphState>> {
        self.state.lock().map_err(|_| {
            candle_core::Error::Msg("the GLM5 ragged decode graph state is poisoned".into())
        })
    }
}

enum RaggedCaptureOut {
    Cached(RaggedDecodeGraph),
    Uncached(Glm5NextStageOut),
}

#[derive(Default)]
pub(super) struct Glm5NextRaggedDecodeGraphs {
    warm: VecDeque<RaggedGraphKey>,
    graphs: VecDeque<(RaggedGraphKey, Arc<RaggedDecodeGraph>)>,
    pub(super) cooldown: super::spec::GraphCaptureCooldown,
}

impl Glm5NextRaggedDecodeGraphs {
    fn get_lru(&mut self, key: &RaggedGraphKey) -> Option<Arc<RaggedDecodeGraph>> {
        let pos = self.graphs.iter().position(|(k, _)| k == key)?;
        let entry = self.graphs.remove(pos)?;
        let arc = entry.1.clone();
        self.graphs.push_back(entry);
        Some(arc)
    }

    fn mark_warm(&mut self, key: RaggedGraphKey) -> bool {
        if self.warm.contains(&key) {
            return true;
        }
        if self.warm.len() >= MAX_WARMED_RAGGED_KEYS {
            self.warm.pop_front();
        }
        self.warm.push_back(key);
        false
    }

    fn take_evicted_for_capture(&mut self, key: &RaggedGraphKey) -> Vec<Arc<RaggedDecodeGraph>> {
        let mut evicted = Vec::new();
        let mut kept = VecDeque::with_capacity(self.graphs.len());
        while let Some((k, g)) = self.graphs.pop_front() {
            if k == *key {
                evicted.push(g);
            } else {
                kept.push_back((k, g));
            }
        }
        while kept.len() >= MAX_CACHED_RAGGED_GRAPHS {
            if let Some((_, g)) = kept.pop_front() {
                evicted.push(g);
            }
        }
        self.graphs = kept;
        evicted
    }

    fn insert_lru(&mut self, key: RaggedGraphKey, graph: Arc<RaggedDecodeGraph>) {
        if let Some(pos) = self.graphs.iter().position(|(k, _)| *k == key) {
            self.graphs.remove(pos);
        } else if self.graphs.len() >= MAX_CACHED_RAGGED_GRAPHS {
            self.graphs.pop_front();
        }
        self.graphs.push_back((key, graph));
        self.cooldown.reset();
    }

    fn note_capture_oom(&mut self) {
        self.warm.clear();
        self.cooldown.note_oom();
    }

    fn take_all(&mut self) -> Vec<Arc<RaggedDecodeGraph>> {
        self.warm.clear();
        self.graphs.drain(..).map(|(_, g)| g).collect()
    }
}

struct GraphState {
    handle: CudaGraphHandle,
    input: Tensor,
    output: Glm5NextStageOut,
}

// Raw graph handles are Send but not Sync, and cache clones share one graph, so replay state sits behind a mutex.
struct DecodeGraph {
    key: GraphKey,
    state: Mutex<GraphState>,
}

impl DecodeGraph {
    fn state(&self) -> Result<MutexGuard<'_, GraphState>> {
        self.state
            .lock()
            .map_err(|_| candle_core::Error::Msg("the GLM5 decode graph state is poisoned".into()))
    }
}

/// The decode-graph state of one cache: the i32 `[1]` past every MLA layer reads once bound, the key the last eager
/// step warmed and the graph captured for it. Clones share the graph, as cache clones share their buffers.
#[derive(Clone, Default)]
pub struct Glm5NextDecodeGraphs {
    past: Option<Tensor>,
    warm: Option<GraphKey>,
    graph: Option<Arc<DecodeGraph>>,
    pub(super) cooldown: super::spec::GraphCaptureCooldown,
}

impl std::fmt::Debug for Glm5NextDecodeGraphs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Glm5NextDecodeGraphs")
            .field("bound", &self.past.is_some())
            .field("warm", &self.warm)
            .field("graph", &self.graph.as_ref().map(|g| g.key))
            .finish()
    }
}

impl Glm5NextDecodeGraphs {
    /// Drops the graph, whose recurrent-state pointers a reset invalidates; the device past stays bound.
    pub fn clear(&mut self) {
        self.warm = None;
        self.graph = None;
    }

    pub fn reset_cooldown(&mut self) {
        self.cooldown.reset();
    }

    /// Writes `seqlen` into the bound device past; the MLA layers read it on every single-token step.
    pub fn sync_past(&self, seqlen: usize) -> Result<()> {
        let Some(past) = &self.past else {
            return Ok(());
        };
        let value = i32::try_from(seqlen).map_err(candle_core::Error::wrap)?;
        overwrite(past, &Tensor::new(&[value], past.device())?)
    }

    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }
}

fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
    if dst.dims() != src.dims()
        || dst.dtype() != src.dtype()
        || !dst.is_contiguous()
        || !src.is_contiguous()
    {
        candle_core::bail!(
            "GLM5 decode graph input {:?} {:?} does not match its buffer {:?} {:?}",
            src.dtype(),
            src.dims(),
            dst.dtype(),
            dst.dims()
        );
    }
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    // Safety: both contiguous buffers stay alive until this stream-ordered copy has run.
    unsafe {
        memcpy_dtod_async(
            dev_ptr(dst)?,
            dev_ptr(src)?,
            dst.elem_count() * dst.dtype().size_in_bytes(),
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

impl Glm5NextModel {
    /// [`Self::forward`], with single-token steps replayed from a captured CUDA graph on the V100 kernels. A replay's
    /// logits are the graph's output buffer, which the next step of this cache overwrites.
    pub fn forward_graph(&self, input_ids: &Tensor, cache: &mut Glm5NextCache) -> Result<Tensor> {
        let ids = token_rows(input_ids)?.contiguous()?;
        if ids.dim(1)? != 1 || !self.device().is_cuda() {
            return self.forward(&ids, cache);
        }
        match self.forward_stage_graph(Glm5NextStageIn::Ids(&ids), cache)? {
            Glm5NextStageOut::Logits(logits) => Ok(logits),
            Glm5NextStageOut::Streams(_) | Glm5NextStageOut::Tokens(_) => {
                candle_core::bail!("forward_graph needs a model that owns the head")
            }
        }
    }

    /// [`Self::forward_stage`], with single-token steps replayed from this stage's captured CUDA graph on the V100
    /// kernels. A replay's output is the graph's output buffer, which the next step of this cache overwrites.
    pub fn forward_stage_graph(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<Glm5NextStageOut> {
        self.forward_stage_graph_head(input, cache, Glm5NextHeadMode::Logits)
    }

    /// [`Self::forward_stage_graph`] with the head's output chosen by `head`. A greedy step's ids must be read before
    /// the next step of the cache runs.
    pub fn forward_stage_graph_head(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        let input = self.graph_input(input)?;
        let (batch, tokens) = (input.dim(0)?, input.dim(1)?);
        if tokens != 1 || !self.device().is_cuda() {
            return self.forward_stage_head(self.stage_in(&input), cache, head);
        }
        cache.wait_pending_restore_events(self.device())?;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.prepare_single_graph_cache(layer_cache, batch, self.device())?;
            if layer.supports_ragged() {
                if let super::layer::Glm5NextLayerCache::Mla(mla) = layer_cache {
                    let _ = mla.latent_store(batch, 1, self.device())?;
                }
            }
        }
        let has_cold = cache.has_evicted_cold_blocks();
        if has_cold && super::mla::cold_tier::cold_stage_dma_enabled() {
            cache.graphs.graph = None;
            cache.sync_past()?;
            return self.forward_stage_head(self.stage_in(&input), cache, head);
        }
        self.bind_device_past(cache)?;
        let key = GraphKey {
            batch,
            mla: decode_graph_bucket(batch, cache.seqlen),
            head,
            has_cold,
        };
        if let Some(graph) = cache.graphs.graph.clone().filter(|g| g.key == key) {
            cache.sync_past()?;
            let state = graph.state()?;
            overwrite(&state.input, &input)?;
            cache.check_advance(1)?;
            if head == Glm5NextHeadMode::GreedyHost {
                self.arm_token_cell();
            }
            state.handle.launch()?;
            cache.commit_advance(1);
            cache.finish_decode_graph_step()?;
            return Ok(state.output.clone());
        }
        cache.graphs.graph = None;
        cache.sync_past()?;
        if cache.graphs.cooldown.tick() {
            return self.forward_synced(self.stage_in(&input), cache, head);
        }
        if cache.graphs.warm != Some(key) {
            cache.graphs.warm = Some(key);
            // The eager step fills the host-upload cache the capture then reads from.
            let _htod = self
                .device()
                .as_cuda_device()?
                .enable_cuda_graph_htod_cache();
            return self.forward_synced(self.stage_in(&input), cache, head);
        }
        self.clear_ragged_decode_graphs();
        self.clear_multi_verify_graphs();
        // Map upcoming cold-tier blocks eagerly before stream capture disables prepare_window.
        cache.check_advance(1)?;
        let prev_seqlen = cache.seqlen;
        match self.capture_decode(key, compact_copy(&input)?, cache) {
            Ok(captured) => {
                let graph = Arc::new(captured);
                cache.graphs.graph = Some(graph.clone());
                cache.graphs.cooldown.reset();
                let output = graph.state()?.output.clone();
                Ok(output)
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                cache.rollback_seqlen(prev_seqlen);
                cache.graphs.clear();
                cache.graphs.cooldown.note_oom();
                self.clear_ragged_decode_graphs();
                self.clear_multi_verify_graphs();
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                tracing::warn!(
                    "GLM5 decode CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                self.forward_synced(self.stage_in(&input), cache, head)
            }
            Err(err) => {
                cache.rollback_seqlen(prev_seqlen);
                Err(err)
            }
        }
    }

    pub fn clear_ragged_decode_graphs(&self) {
        if let Ok(mut guard) = self.ragged_graphs.lock() {
            let dropped = guard.take_all();
            drop(guard);
            if !dropped.is_empty() {
                drop(dropped);
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
            }
        }
    }

    // The input as the contiguous buffer a graph reads: u32 ids `[b, s]`, or `[b, s, 4, hidden]` streams.
    fn graph_input(&self, input: Glm5NextStageIn<'_>) -> Result<Tensor> {
        match (input, self.stage_spec().embed) {
            (Glm5NextStageIn::Ids(ids), true) => token_rows(ids)?.contiguous(),
            (Glm5NextStageIn::Streams(streams), false) => {
                streams.dims4()?;
                streams.to_dtype(STREAM_DTYPE)?.contiguous()
            }
            _ => Err(self.input_mismatch()),
        }
    }

    fn stage_in<'a>(&self, input: &'a Tensor) -> Glm5NextStageIn<'a> {
        if self.stage_spec().embed {
            Glm5NextStageIn::Ids(input)
        } else {
            Glm5NextStageIn::Streams(input)
        }
    }

    pub(super) fn bind_device_past(&self, cache: &mut Glm5NextCache) -> Result<Tensor> {
        if let Some(past) = &cache.graphs.past {
            return Ok(past.clone());
        }
        let past = Tensor::zeros(1, DType::I32, self.device())?;
        for layer in &mut cache.layers {
            layer.bind_device_past(Some(&past));
        }
        cache.graphs.past = Some(past.clone());
        Ok(past)
    }

    // Captures one step from `input` and runs it once.
    fn capture_decode(
        &self,
        key: GraphKey,
        input: Tensor,
        cache: &mut Glm5NextCache,
    ) -> Result<DecodeGraph> {
        let device: &Device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let output = self.forward_synced(self.stage_in(&input), cache, key.head);
        let handle = if output.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let output = output?;
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 decode capture produced no graph".into())
        })?;
        drop(scope);
        handle.upload()?;
        handle.launch()?;
        cache.finish_decode_graph_step()?;
        Ok(DecodeGraph {
            key,
            state: Mutex::new(GraphState {
                handle,
                input,
                output,
            }),
        })
    }

    pub fn forward_stage_ragged_graph_head(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        if caches.is_empty() {
            candle_core::bail!("a ragged GLM5-Next pass needs at least 1 sequence");
        }
        let input = self.graph_input(input)?;
        let (batch, tokens) = (input.dim(0)?, input.dim(1)?);
        if batch != caches.len() || tokens != 1 {
            candle_core::bail!(
                "GLM5-Next ragged graph step got {:?} for {} caches",
                input.dims(),
                caches.len()
            );
        }
        if let [cache] = caches {
            return self.forward_stage_graph_head(self.stage_in(&input), cache, head);
        }
        if !self.supports_ragged_decode() {
            return self.forward_stage_ragged_fallback(self.stage_in(&input), caches, head);
        }
        for cache in caches.iter_mut() {
            cache.wait_pending_restore_events(self.device())?;
            for layer_cache in &mut cache.layers {
                if let super::layer::Glm5NextLayerCache::Mla(mla) = layer_cache {
                    let _ = mla.latent_store(1, 1, self.device())?;
                }
            }
        }
        if caches.iter().any(|c| c.uses_batched_cold_mla()) {
            return self.forward_stage_ragged_cold(self.stage_in(&input), caches, head);
        }
        let tables = self.build_ragged_tables(caches)?;
        if caches.iter().any(|c| c.uses_batched_cold_mla()) {
            return self.forward_stage_ragged_cold(self.stage_in(&input), caches, head);
        }
        let key = RaggedGraphKey {
            batch,
            mla: decode_graph_bucket(batch, tables.max_past),
            format: tables.format,
            kda_leapquant: tables.kda_leapquant,
            head,
        };
        let existing = self
            .ragged_graphs
            .lock()
            .map_err(|_| candle_core::Error::Msg("the GLM5 ragged graph map is poisoned".into()))?
            .get_lru(&key);
        if let Some(graph) = existing {
            let state = graph.state()?;
            overwrite(&state.input, &input)?;
            overwrite(&state.mla_table, &tables.mla_table)?;
            overwrite(&state.kda_table, &tables.kda_table)?;
            for cache in caches.iter() {
                cache.check_advance(1)?;
            }
            if caches.iter().any(|c| c.uses_batched_cold_mla()) {
                return self.forward_stage_ragged_cold(self.stage_in(&input), caches, head);
            }
            if head == Glm5NextHeadMode::GreedyHost {
                self.arm_token_cell();
            }
            state.handle.launch()?;
            for cache in caches.iter_mut() {
                cache.commit_advance(1);
                cache.finish_decode_graph_step()?;
            }
            return clone_graph_out(&state.output);
        }
        let (cooling, warmed) = {
            let mut guard = self.ragged_graphs.lock().map_err(|_| {
                candle_core::Error::Msg("the GLM5 ragged graph map is poisoned".into())
            })?;
            if guard.cooldown.tick() {
                (true, false)
            } else {
                (false, guard.mark_warm(key))
            }
        };
        if cooling || !warmed {
            let _htod = if !cooling {
                Some(
                    self.device()
                        .as_cuda_device()?
                        .enable_cuda_graph_htod_cache(),
                )
            } else {
                None
            };
            return self.forward_ragged_with_tables(
                RaggedForward {
                    input: self.stage_in(&input),
                    mla_table: &tables.mla_table,
                    kda_table: &tables.kda_table,
                    max_past: tables.max_past,
                    format: tables.format,
                    kda_leapquant: tables.kda_leapquant,
                    graph: true,
                    head,
                },
                caches,
            );
        }

        let evicted = self
            .ragged_graphs
            .lock()
            .map_err(|_| candle_core::Error::Msg("the GLM5 ragged graph map is poisoned".into()))?
            .take_evicted_for_capture(&key);
        if !evicted.is_empty() {
            drop(evicted);
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
        }
        for cache in caches.iter_mut() {
            cache.graphs.clear();
        }
        self.clear_multi_verify_graphs();

        let fallback_tables = RaggedTables {
            mla_table: tables.mla_table.clone(),
            kda_table: tables.kda_table.clone(),
            max_past: tables.max_past,
            format: tables.format,
            kda_leapquant: tables.kda_leapquant,
        };
        match self.capture_ragged_decode(key, compact_copy(&input)?, tables, caches) {
            Ok(RaggedCaptureOut::Cached(captured)) => {
                let graph = Arc::new(captured);
                self.ragged_graphs
                    .lock()
                    .map_err(|_| {
                        candle_core::Error::Msg("the GLM5 ragged graph map is poisoned".into())
                    })?
                    .insert_lru(key, graph.clone());
                let state = graph.state()?;
                clone_graph_out(&state.output)
            }
            Ok(RaggedCaptureOut::Uncached(out)) => {
                if let Ok(mut guard) = self.ragged_graphs.lock() {
                    guard.note_capture_oom();
                }
                Ok(out)
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                for cache in caches.iter_mut() {
                    cache.graphs.clear();
                }
                self.clear_ragged_decode_graphs();
                if let Ok(mut guard) = self.ragged_graphs.lock() {
                    guard.note_capture_oom();
                }
                self.clear_multi_verify_graphs();
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                tracing::warn!(
                    "GLM5 ragged decode CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                self.forward_ragged_with_tables(
                    RaggedForward {
                        input: self.stage_in(&input),
                        mla_table: &fallback_tables.mla_table,
                        kda_table: &fallback_tables.kda_table,
                        max_past: fallback_tables.max_past,
                        format: fallback_tables.format,
                        kda_leapquant: fallback_tables.kda_leapquant,
                        graph: true,
                        head,
                    },
                    caches,
                )
            }
            Err(err) => Err(err),
        }
    }

    fn capture_ragged_decode(
        &self,
        key: RaggedGraphKey,
        input: Tensor,
        tables: RaggedTables,
        caches: &mut [&mut Glm5NextCache],
    ) -> Result<RaggedCaptureOut> {
        let device: &Device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let output = self.forward_ragged_with_tables(
            RaggedForward {
                input: self.stage_in(&input),
                mla_table: &tables.mla_table,
                kda_table: &tables.kda_table,
                max_past: tables.max_past,
                format: tables.format,
                kda_leapquant: tables.kda_leapquant,
                graph: true,
                head: key.head,
            },
            caches,
        );
        let handle = if output.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let output = output?;
        drop(scope);
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 ragged decode capture produced no graph".into())
        })?;
        if let Err(upload_err) = handle.upload() {
            if crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{upload_err:?}")) {
                return Err(upload_err);
            }
            self.clear_ragged_decode_graphs();
            self.clear_multi_verify_graphs();
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
            tracing::warn!(
                "GLM5 ragged decode CUDA graph upload skipped under memory pressure ({upload_err}); launching once without caching"
            );
            if key.head == Glm5NextHeadMode::GreedyHost {
                self.arm_token_cell();
            }
            handle.launch()?;
            for cache in caches.iter_mut() {
                cache.finish_decode_graph_step()?;
            }
            let out = clone_graph_out(&output)?;
            device.synchronize()?;
            return Ok(RaggedCaptureOut::Uncached(out));
        }
        if key.head == Glm5NextHeadMode::GreedyHost {
            self.arm_token_cell();
        }
        handle.launch()?;
        for cache in caches.iter_mut() {
            cache.finish_decode_graph_step()?;
        }
        Ok(RaggedCaptureOut::Cached(RaggedDecodeGraph {
            state: Mutex::new(RaggedGraphState {
                handle,
                input,
                mla_table: tables.mla_table,
                kda_table: tables.kda_table,
                output,
            }),
        }))
    }
}

fn clone_graph_out(output: &Glm5NextStageOut) -> Result<Glm5NextStageOut> {
    Ok(match output {
        Glm5NextStageOut::Streams(streams) => Glm5NextStageOut::Streams(compact_copy(streams)?),
        Glm5NextStageOut::Logits(logits) => Glm5NextStageOut::Logits(compact_copy(logits)?),
        other => other.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::spec::GRAPH_CAPTURE_OOM_COOLDOWN_STEPS;

    #[test]
    fn ragged_and_decode_graph_cooldown_blocks_immediate_retry() {
        let mut ragged = Glm5NextRaggedDecodeGraphs::default();
        assert!(!ragged.cooldown.tick());
        ragged.note_capture_oom();
        for _ in 0..GRAPH_CAPTURE_OOM_COOLDOWN_STEPS {
            assert!(ragged.cooldown.tick());
        }
        assert!(!ragged.cooldown.tick());

        let mut decode = Glm5NextDecodeGraphs::default();
        assert!(!decode.cooldown.tick());
        decode.cooldown.note_oom();
        for _ in 0..GRAPH_CAPTURE_OOM_COOLDOWN_STEPS {
            assert!(decode.cooldown.tick());
        }
        assert!(!decode.cooldown.tick());
    }
}
