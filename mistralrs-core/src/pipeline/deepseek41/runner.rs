//! The model loop of one engine step: sequences one after another, each prefilled in chunks or decoded by one token,
//! with the stage handoffs of a pipeline of tensor-parallel groups in between.

use std::{
    collections::{HashMap, VecDeque},
    env,
    sync::Mutex,
};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Tensor};

use super::{
    inputs::StepRow,
    options::Deepseek41Options,
    plan::{
        check_spans, chunk_image_mask, chunk_image_slices, chunk_ranges, next_state_capacity,
        state_capacity,
    },
    states::{Slot, StateBook},
};
use crate::{
    models::deepseek41::{
        layer::Stream,
        model::{ChunkImages, Deepseek41Model, LogitRows, SegmentInput, SegmentOutput},
        pp_scaled::{pack_dsv41_scaled_f16, unpack_dsv41_scaled_f16},
        prefix_cache::{
            Csa2StageGeometry, TwoTierKvPrefixCache, DEFAULT_L2_HOST_MIB, PREFIX_BLOCK_TOKENS,
        },
        state::SeqState,
    },
    pipeline::{ClusterVramHealth, ClusterWashReport, VramAdmissionEstimate},
    pipeline_parallel::{stop_group, StageForward, StageRuntime},
    utils::cuda_oom_ctx::{
        cuda_context_is_healthy, is_recoverable_oom_rendered, is_sticky_device_rendered,
        LOCKSTEP_ABORTED_TAG, RECOVERABLE_OOM_TAG,
    },
    vision_models::deepseek41_vit::{DeepSeekVit, ImageSpan, PreparedImage},
};

#[cfg(feature = "v100")]
use crate::models::deepseek41::decode_probe;

#[allow(dead_code)]
pub(super) mod active_kv;
#[cfg(feature = "v100")]
pub(super) mod ced_prompt;
#[cfg(feature = "v100")]
mod dspark;
#[cfg(any(feature = "v100", test))]
mod dspark_policy;
#[cfg(any(feature = "v100", test))]
mod dspark_trace;
mod kv_observe;
mod kv_reclaim;
mod kv_snapshot;
mod kv_snapshot_store;
mod perf_observe;
mod route_trace;

const IMAGE_CACHE_ENTRIES: usize = 8;
const IDLE_KV_MIB: &str = "DSV41_KV_IDLE_MIB";
const PREFIX_CACHE_L1_MIB_ENV: &str = "DSV41_PREFIX_CACHE_L1_MIB";
const PREFIX_CACHE_L2_MIB_ENV: &str = "DSV41_PREFIX_CACHE_L2_MIB";
const PINNED_PARK_MIB_ENV: &str = "DSV41_PINNED_PARK_MIB";
const BYTES_PER_MIB: usize = 1 << 20;
const MIN_ADMISSION_PREFILL_SCRATCH_BYTES: usize = 256 * BYTES_PER_MIB;
const ADMISSION_MIN_PREFILL_CHUNK: usize = 256;
#[cfg(feature = "v100")]
const BATCHED_DECODE_ENV: &str = "MISTRALRS_V100_DSV41_BATCHED_DECODE";
#[cfg(feature = "v100")]
const RAGGED_DECODE_ENV: &str = "MISTRALRS_V100_DSV41_RAGGED_DECODE";
#[cfg(feature = "v100")]
const MAX_BATCH_DECODE_ROWS: usize = 8;

#[cfg(any(feature = "v100", test))]
fn parse_env_flag(value: Option<&std::ffi::OsStr>, default: bool) -> bool {
    match value {
        Some(value) => value == "1",
        None => default,
    }
}

struct ImageChunkCtx<'a> {
    spans: &'a [ImageSpan],
    absolute: &'a std::ops::Range<usize>,
    encoded: &'a HashMap<usize, Tensor>,
    prefill: bool,
}

/// Turns a prepared image into the full span of embeddings the language model reads: `[layout.n_tokens(), hidden]` f32.
pub trait SpanEncoder: Send + Sync {
    fn span_rows(&self, image: &PreparedImage) -> Result<Tensor>;
}

pub struct VitEncoder(pub DeepSeekVit);

impl SpanEncoder for VitEncoder {
    fn span_rows(&self, image: &PreparedImage) -> Result<Tensor> {
        let encoded = self.0.encode_prepared(image)?;
        Ok(self
            .0
            .image_span_embeddings(&encoded, image.layout, DType::F32)?)
    }
}

/// The last few encoded images by content hash, so an image repeated in later turns is encoded once.
#[derive(Default)]
struct ImageCache {
    entries: VecDeque<(u64, Tensor)>,
}

impl ImageCache {
    fn get(&self, hash: u64) -> Option<Tensor> {
        self.entries
            .iter()
            .find(|(key, _)| *key == hash)
            .map(|(_, rows)| rows.clone())
    }

    fn insert(&mut self, hash: u64, rows: Tensor) {
        if self.entries.len() == IMAGE_CACHE_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back((hash, rows));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

pub struct Deepseek41Runner {
    model: Deepseek41Model,
    encoder: Option<Box<dyn SpanEncoder>>,
    images: ImageCache,
    stage: Option<StageRuntime>,
    states: StateBook<SeqState>,
    chunk: usize,
    kv_observe: bool,
    snapshots: Option<kv_snapshot::SnapshotCache>,
    prefix_cache: Option<TwoTierKvPrefixCache>,
    prompt_cached_tokens: Mutex<HashMap<usize, usize>>,
    tp_comm: Option<std::sync::Arc<mistralrs_quant::Comm>>,
    pinned_park: Option<active_kv::StagePinnedPark>,
    perf_observe: Option<perf_observe::Observer>,
    route_trace: Option<route_trace::RouteTrace>,
    vram_probe: kv_reclaim::ClusterVramProbe,
    #[cfg(feature = "v100")]
    decode_probe: Option<decode_probe::Positions>,
    #[cfg(feature = "v100")]
    batch_decode: bool,
    #[cfg(feature = "v100")]
    batch_decode_steps: [usize; MAX_BATCH_DECODE_ROWS + 1],
    #[cfg(feature = "v100")]
    dspark: Option<dspark::DsparkRuntime>,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    active_ram: Option<active_kv::ActiveRam>,
}

impl Deepseek41Runner {
    pub fn new(
        mut model: Deepseek41Model,
        encoder: Option<Box<dyn SpanEncoder>>,
        chunk: usize,
    ) -> Self {
        let chunk = chunk.max(1);
        let route_trace = route_trace::RouteTrace::from_env(&mut model, chunk);
        #[cfg(feature = "v100")]
        let batch_decode = model.decode_batch_compatible()
            && std::env::var_os(route_trace::ENV).is_none_or(|dir| dir.is_empty())
            && parse_env_flag(std::env::var_os(BATCHED_DECODE_ENV).as_deref(), true);
        Self {
            model,
            encoder,
            images: ImageCache::default(),
            stage: None,
            states: StateBook::default(),
            chunk,
            kv_observe: kv_observe::enabled(),
            snapshots: None,
            prefix_cache: None,
            prompt_cached_tokens: Mutex::new(HashMap::new()),
            tp_comm: None,
            pinned_park: None,
            perf_observe: perf_observe::Observer::from_env(),
            route_trace,
            vram_probe: kv_reclaim::ClusterVramProbe::default(),
            #[cfg(feature = "v100")]
            decode_probe: decode_probe::Positions::from_env(),
            #[cfg(feature = "v100")]
            batch_decode,
            #[cfg(feature = "v100")]
            batch_decode_steps: [0; MAX_BATCH_DECODE_ROWS + 1],
            #[cfg(feature = "v100")]
            dspark: None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            active_ram: None,
        }
    }

    pub fn model(&self) -> &Deepseek41Model {
        &self.model
    }

    pub(super) fn configure_idle_kv(&mut self) -> Result<()> {
        if let Some(bytes) = mib_budget(IDLE_KV_MIB)? {
            self.states = StateBook::with_idle_budget(bytes, SeqState::kv_allocation_bytes);
        }
        let l1_env = mib_budget(PREFIX_CACHE_L1_MIB_ENV)?;
        let l2_env = mib_budget(PREFIX_CACHE_L2_MIB_ENV)?;
        if l1_env.is_some() || l2_env.is_some() {
            let geom = Csa2StageGeometry::for_segment(&self.model.config, self.model.spec)?;
            let l1 = l1_env.unwrap_or(0);
            let l2 = l2_env.unwrap_or(DEFAULT_L2_HOST_MIB * BYTES_PER_MIB);
            let cache = TwoTierKvPrefixCache::new(geom, l1, l2, self.model.tp.world)?;
            self.configure_prefix_cache(cache)?;
        }
        if let Some(park_bytes) = mib_budget(PINNED_PARK_MIB_ENV)? {
            self.configure_pinned_park(park_bytes)?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn configure_prefix_cache(
        &mut self,
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))] mut cache: TwoTierKvPrefixCache,
    ) -> Result<()> {
        let geom = cache.geometry();
        ensure!(
            (geom.layer_start..geom.layer_end) == self.model.spec.layers(),
            "prefix cache geometry {:?} does not match model layers {:?}",
            geom.layer_start..geom.layer_end,
            self.model.spec.layers()
        );
        #[cfg(feature = "cuda")]
        if self.model.device.is_cuda() {
            cache.attach_cuda_arena(&self.model.device)?;
        }
        self.prefix_cache = Some(cache);
        Ok(())
    }

    #[allow(dead_code)]
    pub fn configure_prefix_cache_with_comm(
        &mut self,
        cache: TwoTierKvPrefixCache,
        comm: std::sync::Arc<mistralrs_quant::Comm>,
    ) -> Result<()> {
        self.configure_prefix_cache(cache)?;
        self.tp_comm = Some(comm);
        Ok(())
    }

    #[allow(dead_code)]
    pub fn prefix_cache(&self) -> Option<&TwoTierKvPrefixCache> {
        self.prefix_cache.as_ref()
    }

    pub(super) fn record_prompt_cached_tokens(&self, seq_id: usize, cached_tokens: usize) {
        self.prompt_cached_tokens
            .lock()
            .expect("prompt_cached_tokens mutex poisoned")
            .insert(seq_id, cached_tokens);
    }

    pub(super) fn take_prompt_cached_tokens(&self, seq_id: usize) -> Option<usize> {
        self.prompt_cached_tokens
            .lock()
            .expect("prompt_cached_tokens mutex poisoned")
            .remove(&seq_id)
    }

    pub(super) fn clear_prompt_cached_tokens(&self, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let mut map = self
            .prompt_cached_tokens
            .lock()
            .expect("prompt_cached_tokens mutex poisoned");
        for id in ids {
            map.remove(id);
        }
    }

    pub(super) fn restore_prefix_cache(
        &mut self,
        tokens: &[u32],
        state: &mut SeqState,
    ) -> Result<usize> {
        let min_tail = self.model.config.window_size.max(1);
        let max_blocks = tokens.len().saturating_sub(min_tail) / PREFIX_BLOCK_TOKENS;
        if max_blocks == 0 {
            return Ok(0);
        }
        let Some(cache) = &mut self.prefix_cache else {
            return Ok(0);
        };
        let restored = cache.restore_prefix_to_state(
            &tokens[..max_blocks * PREFIX_BLOCK_TOKENS],
            state,
            &self.model.device,
            self.tp_comm.as_deref(),
        )?;
        if restored > 0 && self.model.blocks.iter().any(|block| block.engram.is_some()) {
            if let Some(assets) = &self.model.engram {
                state
                    .ngram_history
                    .extend(assets.hasher.compress(&tokens[..restored])?);
            }
        }
        Ok(restored)
    }

    pub(super) fn capture_prefix_cache(&mut self, tokens: &[u32], state: &SeqState) -> Result<()> {
        if tokens.len() >= PREFIX_BLOCK_TOKENS {
            if let Some(cache) = &mut self.prefix_cache {
                let _ = cache.capture_state_blocks(tokens, state, &self.model.device)?;
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn configure_pinned_park(&mut self, budget_bytes: usize) -> Result<()> {
        self.pinned_park = Some(active_kv::StagePinnedPark::new(budget_bytes));
        Ok(())
    }

    #[allow(dead_code)]
    pub fn is_state_parked(&self, seq_id: usize) -> bool {
        self.pinned_park
            .as_ref()
            .is_some_and(|park| park.is_parked(seq_id))
    }

    #[allow(dead_code)]
    pub fn park_state(&mut self, seq_id: usize) -> Result<bool> {
        if self.pinned_park.is_none() || !self.states.contains(seq_id) {
            return Ok(false);
        }
        let slot = self.states.checkout(seq_id)?;
        let park = self.pinned_park.as_mut().expect("checked pinned_park");
        match park.park(seq_id, slot.capacity, &slot.state, &self.model.device) {
            Ok(true) => {
                #[cfg(feature = "v100")]
                if self.dspark.is_some() {
                    self.reset_dspark(seq_id);
                }
                Ok(true)
            }
            Ok(false) => {
                self.states.put_back(seq_id, slot);
                Ok(false)
            }
            Err(err) => {
                self.states.put_back(seq_id, slot);
                Err(err)
            }
        }
    }

    #[allow(dead_code)]
    pub fn resume_state(&mut self, seq_id: usize) -> Result<bool> {
        let Some(capacity) = self
            .pinned_park
            .as_ref()
            .and_then(|park| park.parked_capacity(seq_id))
        else {
            return Ok(false);
        };
        if self.states.contains(seq_id) {
            return Ok(false);
        }
        let model = &self.model;
        let mut slot = self
            .states
            .begin(seq_id, capacity, SeqState::reset, |cap| {
                Ok(model.new_state(cap)?)
            })?;
        let park = self.pinned_park.as_mut().expect("checked pinned_park");
        let resumed = park.resume(seq_id, &mut slot.state, &self.model.device)?;
        if resumed {
            self.states.put_back(seq_id, slot);
        }
        Ok(resumed)
    }

    #[cfg(feature = "v100")]
    pub(super) fn ragged_decode_enabled(&self) -> bool {
        self.batch_decode
            && self.stage.is_none()
            && parse_env_flag(std::env::var_os(RAGGED_DECODE_ENV).as_deref(), true)
    }

    pub(super) fn configure_kv_offload(
        &mut self,
        options: &Deepseek41Options,
        files: &[std::path::PathBuf],
        model_id: &str,
        max_seq_len: usize,
    ) -> Result<()> {
        self.snapshots = kv_snapshot::SnapshotCache::from_env(
            &self.model,
            options,
            files,
            model_id,
            max_seq_len,
        )?;
        Ok(())
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    pub fn stage(&self) -> Option<&StageRuntime> {
        self.stage.as_ref()
    }

    pub(super) fn has_dspark(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.dspark.is_some()
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    #[cfg(test)]
    pub fn live_states(&self) -> usize {
        self.states.live()
    }

    pub fn attach_stage(&mut self, runtime: StageRuntime) -> Result<()> {
        #[cfg(feature = "v100")]
        ensure!(
            self.dspark.is_none(),
            "DSpark does not support pipeline parallelism"
        );
        ensure!(
            self.snapshots.is_none(),
            "DeepSeek-V4.1 KV offload does not support pipeline parallelism"
        );
        if let Some(cache) = &self.prefix_cache {
            let geom = cache.geometry();
            ensure!(
                (geom.layer_start..geom.layer_end) == runtime.layers(),
                "prefix cache geometry {:?} does not match stage layers {:?}",
                geom.layer_start..geom.layer_end,
                runtime.layers()
            );
        }
        ensure!(
            runtime.layers() == self.model.spec.layers(),
            "the pipeline gives this stage layers {:?} but the model loaded {:?}",
            runtime.layers(),
            self.model.spec.layers()
        );
        self.stage = Some(runtime);
        Ok(())
    }

    pub fn release(&mut self, ids: &[usize]) {
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let discard_idle = self.active_ram_ready();
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        let discard_idle = false;
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let Some(active) = &mut self.active_ram {
            active.release(ids);
        }
        if let Some(park) = &mut self.pinned_park {
            park.release(ids);
        }
        #[cfg(feature = "v100")]
        if let Some(dspark) = &mut self.dspark {
            for id in dspark.release(ids) {
                self.states.discard(id);
            }
        }
        if let Some(observer) = &mut self.perf_observe {
            observer.release(&self.model, ids);
        }
        self.clear_prompt_cached_tokens(ids);
        if let Some(snapshots) = &mut self.snapshots {
            for &id in ids {
                if snapshots.take_mark(id) || discard_idle {
                    self.states.discard(id);
                } else {
                    self.states.release(&[id]);
                }
            }
        } else {
            self.states.release(ids);
        }
        if self.kv_observe && !ids.is_empty() {
            kv_observe::emit(&self.states, &self.model, "release", ids);
        }
        #[cfg(feature = "v100")]
        if self.batch_decode && !ids.is_empty() {
            tracing::info!(
                target: "dsv41_batch",
                rank = self.model.tp.rank,
                batch_steps = ?&self.batch_decode_steps[2..],
                "DeepSeek-V4.1 batched decode steps by row count"
            );
        }
    }

    /// One logits row per input row, `[rows, vocab]` f32; a stage without the output head returns a placeholder.
    #[cfg(test)]
    pub fn run(&mut self, rows: &[StepRow]) -> Result<Tensor> {
        self.run_with_speculation(rows, &[])
    }

    pub(super) fn run_with_speculation(
        &mut self,
        rows: &[StepRow],
        speculative_prefixes: &[usize],
    ) -> Result<Tensor> {
        ensure!(!rows.is_empty(), "a step without sequences");
        ensure!(
            speculative_prefixes.is_empty() || speculative_prefixes.len() == rows.len(),
            "DSpark budgets must match the input sequences"
        );
        for row in rows {
            #[cfg(all(feature = "v100", feature = "nccl"))]
            ensure!(
                !self
                    .active_ram
                    .as_ref()
                    .is_some_and(|active| active.is_parked(row.seq_id)),
                "sequence {} is parked and must be resumed before forwarding",
                row.seq_id
            );
            ensure!(
                !self.is_state_parked(row.seq_id),
                "sequence {} is parked and must be resumed before forwarding",
                row.seq_id
            );
            ensure!(
                !row.tokens.is_empty(),
                "sequence {} feeds no tokens",
                row.seq_id
            );
            ensure!(
                row.prompt || self.states.contains(row.seq_id),
                "sequence {} has no model state: it was freed or never prefilled",
                row.seq_id
            );
        }
        if let Some(observer) = &mut self.perf_observe {
            observer.begin_step(rows.iter().map(|row| (row.seq_id, row.prompt)));
        }
        #[cfg(feature = "v100")]
        let result = match rows {
            [row] if !row.prompt && self.stage.is_none() => {
                let prefix = speculative_prefixes.first().copied().unwrap_or_default();
                match self.run_dspark(row, prefix) {
                    Ok(Some(logits)) => Ok(logits),
                    Ok(None) => self.run_rows(rows),
                    Err(error) if self.should_stop_group(&error, true) => {
                        crate::distributed::group_fail_stop(&format!(
                            "DSpark forward failed: {error:#}"
                        ))
                    }
                    Err(error) => Err(error),
                }
            }
            _ => self.run_rows(rows),
        };
        #[cfg(not(feature = "v100"))]
        let result = self.run_rows(rows);
        #[cfg(feature = "v100")]
        if let Err(error) = &result {
            if self.model.uses_mapped_host_experts() && self.should_stop_group(error, true) {
                crate::distributed::group_fail_stop(&format!(
                    "mapped expert forward failed: {error:#}"
                ));
            }
        }
        if result.is_err() {
            if let Some(observer) = &mut self.perf_observe {
                observer.forward_error(&self.model, rows.iter().map(|row| row.seq_id));
            }
        }
        match result {
            Err(error) if self.stage.is_some() && self.should_stop_group(&error, true) => {
                stop_group(&format!("forward failed: {error:#}"))
            }
            other => other,
        }
    }

    pub(super) fn should_stop_group(&self, error: &anyhow::Error, mid_pass: bool) -> bool {
        if self.stage.is_none() && self.model.tp.world <= 1 {
            return false;
        }
        let rendered = format!("{error:#}");
        if !cuda_context_is_healthy() || is_sticky_device_rendered(&rendered) {
            return true;
        }
        if rendered.contains(LOCKSTEP_ABORTED_TAG) {
            return false;
        }
        if is_recoverable_oom_rendered(&rendered) && rendered.contains(RECOVERABLE_OOM_TAG) {
            return false;
        }
        mid_pass
    }

    #[cfg(feature = "v100")]
    fn run_decode_batch_checked(&mut self, rows: &[StepRow]) -> Result<Tensor> {
        match self.run_decode_batch(rows) {
            Err(error) if self.should_stop_group(&error, true) => {
                crate::distributed::group_fail_stop(&format!(
                    "DeepSeek batched decode failed: {error:#}"
                ))
            }
            other => other,
        }
    }

    fn run_rows(&mut self, rows: &[StepRow]) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if self.batch_decode
            && self.stage.is_none()
            && rows.len() >= 2
            && rows.iter().all(|row| !row.prompt && row.tokens.len() == 1)
        {
            if rows.len() <= MAX_BATCH_DECODE_ROWS {
                return self.run_decode_batch_checked(rows);
            }
            let chunks = rows.chunks(MAX_BATCH_DECODE_ROWS);
            let num_chunks = chunks.len();
            let mut parts = Vec::with_capacity(num_chunks);
            for (index, chunk) in chunks.enumerate() {
                if chunk.len() >= 2 {
                    parts.push(self.run_decode_batch_checked(chunk)?);
                } else {
                    parts.push(self.run_row(&chunk[0], index + 1 == num_chunks)?);
                }
            }
            return Ok(Tensor::cat(&parts, 0)?);
        }
        let mut logits = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            logits.push(self.run_row(row, index + 1 == rows.len())?);
        }
        Ok(Tensor::cat(&logits, 0)?)
    }

    #[cfg(feature = "v100")]
    fn run_decode_batch(&mut self, rows: &[StepRow]) -> Result<Tensor> {
        let mut slots = Vec::with_capacity(rows.len());
        for row in rows {
            let mut slot = self.states.checkout(row.seq_id)?;
            ensure!(
                slot.state.position == row.start,
                "sequence {} is at position {} but the step starts at {}",
                row.seq_id,
                slot.state.position,
                row.start
            );
            self.ensure_decode_capacity(&mut slot, row.start + row.tokens.len())?;
            slots.push(slot);
        }
        let tokens = rows.iter().map(|row| row.tokens[0]).collect::<Vec<_>>();
        let mut states = slots
            .iter_mut()
            .map(|slot| &mut slot.state)
            .collect::<Vec<_>>();
        let _probe = self.capture_decode_probe(rows);
        let logits = self.model.forward_decode_batch(&tokens, &mut states)?;
        decode_probe::record(None, "logits", &logits)?;
        for (row, slot) in rows.iter().zip(slots) {
            if self.dspark.is_some() {
                // The next ordinary row can seed a fresh draft from the retained target taps.
                self.reset_dspark(row.seq_id);
            }
            self.states.put_back(row.seq_id, slot);
        }
        self.batch_decode_steps[rows.len()] += 1;
        Ok(logits)
    }

    #[cfg(feature = "v100")]
    fn capture_decode_probe(&self, rows: &[StepRow]) -> Option<decode_probe::Guard> {
        let positions = self.decode_probe.as_ref()?;
        if !rows.iter().all(|row| !row.prompt && row.tokens.len() == 1) {
            return None;
        }
        positions.capture(
            self.model.tp.rank,
            rows.iter().map(|row| decode_probe::Row {
                sequence_id: row.seq_id,
                absolute_start: row.start,
                input_token_id: row.tokens[0],
            }),
        )
    }

    pub(super) fn probe_cluster_vram_health(&mut self) -> Result<Option<ClusterVramHealth>> {
        self.vram_probe.query_health(
            &self.model.device,
            Some(self.model.reduce.comm().as_ref()),
            self.states.live_count(),
        )
    }

    pub(super) fn wash_idle_memory(&mut self) -> Result<ClusterWashReport> {
        self.states.clear_all_graphs(SeqState::clear_decode_graph);
        let cleared_free_states = self.states.clear_free();
        let orphans = self.states.drain_all_live();
        if !orphans.is_empty() {
            tracing::error!(
                target: "dsv41_memory",
                rank = self.model.tp.rank,
                ?orphans,
                "DeepSeek-V4.1 idle wash reaped orphan live states"
            );
        }
        let demoted_l1_blocks = self
            .prefix_cache
            .as_mut()
            .map_or(0, TwoTierKvPrefixCache::demote_all_l1_to_l2);
        self.images.clear();
        self.prompt_cached_tokens
            .lock()
            .expect("prompt_cached_tokens mutex poisoned")
            .clear();
        crate::v100::purge_all_v100_scratchpads(&self.model.device);
        let pool_trimmed = kv_reclaim::trim_pool_to_zero(&self.model.device, self.model.tp.rank)?;
        let health_after = self.probe_cluster_vram_health()?;
        Ok(ClusterWashReport {
            cleared_free_states,
            reaped_orphan_states: orphans.len(),
            demoted_l1_blocks,
            pool_trimmed,
            health_after,
        })
    }

    pub(super) fn estimate_request_vram(
        &self,
        prompt_tokens_est: usize,
        max_gen_tokens: usize,
        n_choices: usize,
        max_seq_len: usize,
    ) -> VramAdmissionEstimate {
        let capacity = state_capacity(prompt_tokens_est, max_gen_tokens, max_seq_len);
        let persistent_kv_bytes = self
            .model
            .estimate_state_bytes(capacity)
            .saturating_mul(n_choices.max(1));
        let chunk_rows = self.chunk.min(ADMISSION_MIN_PREFILL_CHUNK).max(1);
        let cfg = &self.model.config;
        let moe_scratch = chunk_rows
            .saturating_mul(cfg.n_activated_experts.max(1))
            .saturating_mul(cfg.moe_intermediate_size)
            .saturating_mul(6);
        let attn_scratch = chunk_rows
            .saturating_mul(cfg.hidden_size)
            .saturating_mul(64);
        let transient_prefill_bytes = moe_scratch
            .saturating_add(attn_scratch)
            .max(MIN_ADMISSION_PREFILL_SCRATCH_BYTES);
        VramAdmissionEstimate {
            persistent_kv_bytes,
            transient_prefill_bytes,
        }
    }

    pub(super) fn run_vram_rescue(&mut self) -> Result<(usize, usize, bool)> {
        self.states.clear_all_graphs(SeqState::clear_decode_graph);
        let cleared = self.states.clear_free();
        let demoted = self
            .prefix_cache
            .as_mut()
            .map_or(0, TwoTierKvPrefixCache::demote_all_l1_to_l2);
        crate::v100::purge_all_v100_scratchpads(&self.model.device);
        let trimmed = kv_reclaim::reclaim_aggressive(&self.model.device, self.model.tp.rank)?;
        Ok((cleared, demoted, trimmed))
    }

    fn ensure_decode_capacity(
        &self,
        slot: &mut Slot<SeqState>,
        needed_positions: usize,
    ) -> Result<()> {
        if needed_positions <= slot.capacity {
            return Ok(());
        }
        let target =
            next_state_capacity(slot.capacity, needed_positions, self.model.max_positions());
        if target > slot.capacity {
            self.model.grow_state(&mut slot.state, target)?;
            slot.update_capacity(target);
        }
        Ok(())
    }

    pub(super) fn prepare_prompt_vram(&mut self) -> Result<usize> {
        #[cfg(feature = "cuda")]
        kv_reclaim::before_prompt(&self.model.device, self.model.tp.rank)?;

        let policy = kv_reclaim::PressurePolicy::from_env();
        let mut probe = self.vram_probe.query_health_and_usable(
            &self.model.device,
            Some(self.model.reduce.comm().as_ref()),
            self.states.live_count(),
        )?;

        if let Some((health, _)) = probe {
            if health.min_available_bytes < policy.chunk_soft_bytes && self.states.free_count() > 0
            {
                self.states.clear_free();
                probe = self.vram_probe.query_health_and_usable(
                    &self.model.device,
                    Some(self.model.reduce.comm().as_ref()),
                    self.states.live_count(),
                )?;
            }
        }

        if let Some((health_before, _)) = probe {
            let avail_before = health_before.min_available_bytes;
            if kv_reclaim::needs_redline_rescue(avail_before, policy) {
                let (cleared_free_states, demoted_l1_blocks, pool_trimmed) =
                    self.run_vram_rescue()?;
                probe = self.vram_probe.query_health_and_usable(
                    &self.model.device,
                    Some(self.model.reduce.comm().as_ref()),
                    self.states.live_count(),
                )?;
                if self.model.tp.rank == 0 {
                    let avail_after = probe.map_or(avail_before, |(h, _)| h.min_available_bytes);
                    tracing::info!(
                        target: "dsv41_memory",
                        avail_before_mib = avail_before / BYTES_PER_MIB,
                        avail_after_mib = avail_after / BYTES_PER_MIB,
                        cleared_free_states,
                        demoted_l1_blocks,
                        pool_trimmed,
                        "DeepSeek-V4.1 VRAM redline self-rescue completed"
                    );
                }
            }
        }

        // PP stages lack a cross-stage vote and must keep identical handoff chunk sizes.
        let effective_chunk = match probe {
            Some((_, usable_avail)) if self.stage.is_none() => {
                kv_reclaim::adaptive_prefill_chunk_smooth(self.chunk, usable_avail, policy)
            }
            _ => self.chunk,
        };
        if effective_chunk < self.chunk && self.model.tp.rank == 0 {
            tracing::info!(
                target: "dsv41_memory",
                base_chunk = self.chunk,
                effective_chunk,
                cluster_avail_mib = probe.map_or(0, |(h, _)| h.min_available_bytes) / BYTES_PER_MIB,
                cluster_usable_mib = probe.map_or(0, |(_, u)| u) / BYTES_PER_MIB,
                "DeepSeek-V4.1 prefill chunk downgraded under VRAM pressure"
            );
        }
        Ok(effective_chunk)
    }

    pub(super) fn begin_prompt_state(
        &mut self,
        seq_id: usize,
        capacity: usize,
    ) -> Result<Slot<SeqState>> {
        let first = {
            let model = &self.model;
            self.states.begin(seq_id, capacity, SeqState::reset, |cap| {
                Ok(model.new_state(cap)?)
            })
        };
        let all_first_ok = self.vram_probe.vote_all_ok(
            &self.model.device,
            Some(self.model.reduce.comm().as_ref()),
            first.is_ok(),
        )?;
        if all_first_ok {
            return first;
        }
        if let Err(first_err) = &first {
            tracing::warn!(
                target: "dsv41_memory",
                rank = self.model.tp.rank,
                seq_id,
                capacity,
                error = %first_err,
                "DeepSeek-V4.1 prompt state allocation failed; retrying after lockstep VRAM rescue"
            );
        }
        drop(first);
        let (cleared_free_states, demoted_l1_blocks, pool_trimmed) = self.run_vram_rescue()?;
        tracing::info!(
            target: "dsv41_memory",
            rank = self.model.tp.rank,
            seq_id,
            capacity,
            cleared_free_states,
            demoted_l1_blocks,
            pool_trimmed,
            "DeepSeek-V4.1 prompt state OOM rescue finished"
        );
        let second = {
            let model = &self.model;
            self.states.begin(seq_id, capacity, SeqState::reset, |cap| {
                Ok(model.new_state(cap)?)
            })
        };
        let all_second_ok = self.vram_probe.vote_all_ok(
            &self.model.device,
            Some(self.model.reduce.comm().as_ref()),
            second.is_ok(),
        )?;
        if all_second_ok {
            return second;
        }
        let detail = match second {
            Ok(_) => "sibling rank failed prompt state allocation after VRAM rescue".to_string(),
            Err(err) => format!("{err:#}"),
        };
        bail!(
            "{LOCKSTEP_ABORTED_TAG} {RECOVERABLE_OOM_TAG} DeepSeek-V4.1 prompt state allocation aborted in lockstep (seq={seq_id}, cap={capacity}): {detail}"
        )
    }

    fn run_row(&mut self, row: &StepRow, last_row: bool) -> Result<Tensor> {
        let effective_chunk = if row.prompt {
            match self.prepare_prompt_vram() {
                Ok(chunk) => chunk,
                Err(error) => {
                    if self.stage.is_some() && self.should_stop_group(&error, false) {
                        stop_group(&format!(
                            "DeepSeek prompt memory maintenance failed: {error}"
                        ));
                    }
                    if self.should_stop_group(&error, false) {
                        crate::distributed::group_fail_stop(&format!(
                            "DeepSeek prompt memory maintenance failed: {error}"
                        ));
                    }
                    return Err(error);
                }
            }
        } else {
            self.chunk
        };
        if row.prompt {
            if let Some(observer) = &mut self.perf_observe {
                observer.prefill_boundary(&self.model, row.seq_id, false);
            }
        }
        let encoded = self.encode_images(row)?;
        let mut slot = if row.prompt {
            self.begin_prompt_state(row.seq_id, row.capacity)?
        } else {
            let mut slot = self.states.checkout(row.seq_id)?;
            self.ensure_decode_capacity(&mut slot, row.start + row.tokens.len())?;
            slot
        };
        #[cfg(feature = "v100")]
        if row.prompt && self.dspark.is_some() && row.images.is_none() {
            self.reset_dspark(row.seq_id);
            slot.state.dspark_taps = Some(Default::default());
        }
        ensure!(
            slot.state.position == row.start,
            "sequence {} is at position {} but the step starts at {}",
            row.seq_id,
            slot.state.position,
            row.start
        );
        let key = if row.prompt {
            self.snapshots.as_mut().and_then(|snapshots| {
                snapshots.take_mark(row.seq_id);
                if row.start == 0 && row.images.is_none() {
                    snapshots.key(&row.tokens)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let hit = match (key.as_ref(), &mut self.snapshots) {
            (Some(key), Some(snapshots)) => {
                snapshots.restore(key, &mut slot.state, &self.model, row.tokens.len())?
            }
            _ => None,
        };
        #[cfg(feature = "v100")]
        let _probe = self.capture_decode_probe(std::slice::from_ref(row));
        let (logits, prompt_cached_tokens) = if let Some(logits) = hit {
            if let Some(snapshots) = &mut self.snapshots {
                snapshots.mark(row.seq_id);
            }
            (logits, row.tokens.len())
        } else {
            #[cfg(feature = "v100")]
            if row.prompt && self.dspark.is_some() && row.images.is_none() {
                prepare_prompt_taps(&mut slot.state, true);
            }
            let restored_tokens = if row.prompt && row.start == 0 && row.images.is_none() {
                self.restore_prefix_cache(&row.tokens, &mut slot.state)?
            } else {
                0
            };
            let logits = if restored_tokens > 0 {
                let tail_row = StepRow {
                    seq_id: row.seq_id,
                    prompt: true,
                    start: restored_tokens,
                    tokens: row.tokens[restored_tokens..].to_vec(),
                    capacity: row.capacity,
                    images: None,
                };
                self.run_chunks(
                    &tail_row,
                    &mut slot.state,
                    &encoded,
                    effective_chunk,
                    last_row,
                )?
            } else {
                self.run_chunks(row, &mut slot.state, &encoded, effective_chunk, last_row)?
            };
            if row.prompt && row.start == 0 && row.images.is_none() {
                self.capture_prefix_cache(&row.tokens, &slot.state)?;
            }
            if let (Some(key), Some(snapshots)) = (key, &mut self.snapshots) {
                if snapshots.capture(key, &slot.state, &logits) {
                    snapshots.mark(row.seq_id);
                }
            }
            (logits, restored_tokens)
        };
        if row.prompt {
            self.record_prompt_cached_tokens(row.seq_id, prompt_cached_tokens);
        }
        #[cfg(feature = "v100")]
        decode_probe::record(None, "logits", &logits)?;
        #[cfg(feature = "v100")]
        if row.images.is_none() {
            self.seed_dspark(row.seq_id, &slot.state)?;
        }
        self.states.put_back(row.seq_id, slot);
        if row.prompt {
            if let Some(observer) = &mut self.perf_observe {
                observer.prefill_boundary(&self.model, row.seq_id, true);
            }
        }
        if self.kv_observe && row.prompt {
            kv_observe::emit(&self.states, &self.model, "prefill_done", &[row.seq_id]);
        }
        Ok(logits)
    }

    fn encode_images(&mut self, row: &StepRow) -> Result<HashMap<usize, Tensor>> {
        let mut encoded = HashMap::new();
        let Some(images) = row.images.as_ref().filter(|_| self.model.embed.is_some()) else {
            return Ok(encoded);
        };
        check_spans(&images.spans, row.start + row.tokens.len())?;
        for (index, prepared) in &images.images {
            let encoder = self
                .encoder
                .as_ref()
                .context("this model was loaded without its vision tower; pass --mmproj")?;
            let hash = images.hashes.get(*index).copied();
            let rows = match hash.and_then(|hash| self.images.get(hash)) {
                Some(rows) => rows,
                None => {
                    let rows = encoder.span_rows(prepared)?;
                    if let Some(hash) = hash {
                        self.images.insert(hash, rows.clone());
                    }
                    rows
                }
            };
            ensure!(
                rows.dims() == [prepared.layout.n_tokens(), self.model.config.hidden_size],
                "image {index} encoded to {:?}",
                rows.dims()
            );
            encoded.insert(*index, rows);
        }
        Ok(encoded)
    }

    pub(super) fn run_chunks(
        &self,
        row: &StepRow,
        state: &mut SeqState,
        encoded: &HashMap<usize, Tensor>,
        chunk: usize,
        last_row: bool,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if row.prompt
            && self.model.ced_enabled()?
            && row.images.is_none()
            && self.stage.is_none()
            && self.route_trace.is_none()
            && self.model.ced_supported()
            && (row.start == 0
                || row.tokens.len() >= crate::models::deepseek41::model_ced::CED_MIN_TAIL_TOKENS)
        {
            return Ok(self
                .model
                .prefill_head_only_from(row.start, &row.tokens, chunk, 1, state)?
                .logits);
        }
        let spans: &[ImageSpan] = row.images.as_ref().map_or(&[], |images| &images.spans);
        let ranges = chunk_ranges(row.tokens.len(), chunk);
        let mut logits = None;
        for (index, range) in ranges.iter().enumerate() {
            let last_chunk = index + 1 == ranges.len();
            let ids = &row.tokens[range.clone()];
            let absolute = row.start + range.start..row.start + range.end;
            let wanted = if last_chunk {
                LogitRows::Last
            } else {
                LogitRows::None
            };
            let forward = self.stage.as_ref().map(StageRuntime::begin_forward);
            let incoming = match &forward {
                Some(forward) if self.model.embed.is_none() => {
                    Some(self.receive(forward, ids.len())?)
                }
                _ => None,
            };
            let input = SegmentInput {
                start: absolute.start,
                tokens: Some(ids),
                stream: incoming,
            };
            if let Some(trace) = &self.route_trace {
                trace.begin_forward(&self.model);
            }
            let output = if spans.is_empty() {
                if row.prompt {
                    self.model.forward_prefill(input, None, wanted, state)?
                } else {
                    self.model.forward(input, wanted, state)?
                }
            } else {
                self.forward_with_images(
                    input,
                    wanted,
                    state,
                    ImageChunkCtx {
                        spans,
                        absolute: &absolute,
                        encoded,
                        prefill: row.prompt,
                    },
                )?
            };
            if let Some(forward) = &forward {
                self.exchange(forward, &output, ids.len())?;
            }
            if let Some(trace) = &self.route_trace {
                trace.record(
                    self.model.take_routes(),
                    row.seq_id,
                    route_trace::Phase::of(row.prompt),
                    absolute.start,
                    ids.len(),
                );
            }
            if last_chunk {
                logits = output.logits;
            }
            if let Some(runtime) = &self.stage {
                if !(last_row && last_chunk) {
                    runtime.exchange_outcomes(0, Vec::new)?;
                }
            }
        }
        match logits {
            Some(logits) => Ok(logits),
            None if self.model.head.is_none() => {
                Ok(Tensor::zeros((1, 1), DType::F32, &self.model.device)?)
            }
            None => bail!("the model produced no logits for sequence {}", row.seq_id),
        }
    }

    fn forward_with_images(
        &self,
        input: SegmentInput,
        wanted: LogitRows,
        state: &mut SeqState,
        ctx: ImageChunkCtx<'_>,
    ) -> Result<SegmentOutput> {
        let ImageChunkCtx {
            spans,
            absolute,
            encoded,
            prefill,
        } = ctx;
        let mut rows = Vec::new();
        if self.model.embed.is_some() {
            for slice in chunk_image_slices(spans, absolute) {
                let span = encoded
                    .get(&slice.image)
                    .with_context(|| format!("image {} was not encoded", slice.image))?;
                rows.push((
                    slice.offset,
                    span.narrow(0, slice.rows.start, slice.rows.len())?,
                ));
            }
        }
        let mask = chunk_image_mask(spans, absolute);
        let images = ChunkImages {
            rows: &rows,
            mask: &mask,
        };
        if prefill {
            self.model
                .forward_prefill(input, Some(&images), wanted, state)
        } else {
            self.model.forward_images(input, &images, wanted, state)
        }
    }

    fn receive(&self, forward: &StageForward<'_>, rows: usize) -> Result<Stream> {
        let hc = self.model.config.hc_mult;
        let hidden = self.model.config.hidden_size;
        let mut fields = forward.receive(rows)?;
        match fields.len() {
            1 => {
                let packed = fields.pop().context("the scaled handoff has no payload")?;
                unpack_dsv41_scaled_f16(&packed, rows, hc, hidden, &self.model.device)
            }
            2 => {
                let mix = fields.pop().context("the handoff has no mix")?;
                let streams = fields.pop().context("the handoff has no streams")?;
                Ok(Stream {
                    h: streams.reshape((rows, hc, hidden))?,
                    pre_mix: mix.reshape((rows, hc))?,
                })
            }
            other => bail!("a handoff of {other} fields"),
        }
    }

    fn exchange(
        &self,
        forward: &StageForward<'_>,
        output: &SegmentOutput,
        rows: usize,
    ) -> Result<()> {
        if self.model.head.is_none() {
            let hc = self.model.config.hc_mult;
            let hidden = self.model.config.hidden_size;
            let field_count = self.stage.as_ref().map_or(2, |rt| rt.spec().fields().len());
            if field_count == 1 {
                let packed = pack_dsv41_scaled_f16(&output.stream, hc, hidden)?;
                forward.hand_off(rows, &[&packed])?;
            } else {
                let streams = output.stream.h.reshape((rows, hc * hidden))?.contiguous()?;
                let mix = output.stream.pre_mix.contiguous()?;
                forward.hand_off(rows, &[&streams, &mix])?;
            }
        }
        if self.model.embed.is_none() {
            forward.finish()?;
        }
        Ok(())
    }
}

fn mib_budget(name: &str) -> Result<Option<usize>> {
    match env::var(name) {
        Ok(value) => Ok(Some(
            value
                .parse::<usize>()
                .with_context(|| format!("{name} must be a non-negative MiB value"))?
                .checked_mul(BYTES_PER_MIB)
                .with_context(|| format!("{name} is too large"))?,
        )),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(any(feature = "v100", test))]
fn prepare_prompt_taps(state: &mut SeqState, enabled: bool) {
    if enabled && state.dspark_taps.is_none() {
        state.dspark_taps = Some(Default::default());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use candle_core::Device;

    use super::*;
    use crate::{
        models::deepseek41::{
            config::SegmentSpec,
            dspark_taps::{DsparkTaps, DRAFT_WINDOW, TAP_LAYERS},
            engram::DEAD_TOKEN,
            tests::{flat, logits, model, relative_error, tokens, MATCH_TOLERANCE, SEQUENCE},
        },
        pipeline::deepseek41::plan::handoff_spec,
        pipeline_parallel::{
            LoopbackLink, PipelineSchedule, PipelineStage, RowOutcome, StageLink, StageRuntime,
        },
        sampler::Logprobs,
        vision_models::deepseek41_processor::Deepseek41SequenceImages,
        vision_models::deepseek41_vit::TokenLayout,
    };

    const SEED: u64 = 9;
    const VOCAB: usize = 64;
    const LAYERS: usize = 6;
    const BOUNDARY: usize = 3;

    fn whole() -> Deepseek41Model {
        model(SegmentSpec::whole(LAYERS), SEED)
    }

    fn prompt_row(seq_id: usize, ids: &[u32]) -> StepRow {
        StepRow {
            seq_id,
            prompt: true,
            start: 0,
            tokens: ids.to_vec(),
            capacity: 64,
            images: None,
        }
    }

    fn decode_row(seq_id: usize, position: usize, token: u32) -> StepRow {
        StepRow {
            seq_id,
            prompt: false,
            start: position,
            tokens: vec![token],
            capacity: 0,
            images: None,
        }
    }

    fn other_tokens() -> Vec<u32> {
        (0..u32::try_from(SEQUENCE).unwrap())
            .map(|i| (i * 11 + 5) % 64)
            .collect()
    }

    /// The last logits row of a one-shot prefill of `ids`.
    fn reference(ids: &[u32]) -> Vec<f32> {
        let all = logits(&whole(), ids, &[ids.len()]);
        all[all.len() - VOCAB..].to_vec()
    }

    fn assert_close(got: &Tensor, want: &[f32], what: &str) {
        let error = relative_error(&flat(got), want);
        assert!(error < MATCH_TOLERANCE, "{what}: relative error {error:e}");
    }

    #[test]
    fn a_chunked_prefill_matches_the_one_shot_prefill() {
        let ids = tokens();
        let want = reference(&ids);
        for chunk in [1, 4, 7, 100] {
            let mut runner = Deepseek41Runner::new(whole(), None, chunk);
            let out = runner.run(&[prompt_row(1, &ids)]).unwrap();
            assert_eq!(out.dims(), [1, VOCAB]);
            assert_close(&out, &want, &format!("chunk {chunk}"));
        }
    }

    #[test]
    fn a_decode_step_continues_the_prefill() {
        let ids = tokens();
        let mut runner = Deepseek41Runner::new(whole(), None, 8);
        runner.run(&[prompt_row(1, &ids[..SEQUENCE - 1])]).unwrap();
        let out = runner
            .run(&[decode_row(1, SEQUENCE - 1, ids[SEQUENCE - 1])])
            .unwrap();
        assert_close(&out, &reference(&ids), "decode");
    }

    #[test]
    fn an_offloaded_prompt_restores_logits_and_continues_after_release() -> Result<()> {
        let ids = tokens();
        let prompt = &ids[..SEQUENCE - 1];
        let next = ids[SEQUENCE - 1];
        let mut runner = Deepseek41Runner::new(whole(), None, 8);
        let store = kv_snapshot_store::SnapshotStore::new(1 << 20, None, 0)?;
        runner.snapshots = Some(kv_snapshot::SnapshotCache::for_test(store));

        let first = flat(&runner.run(&[prompt_row(1, prompt)])?);
        let next_first = flat(&runner.run(&[decode_row(1, prompt.len(), next)])?);
        runner.release(&[1]);
        assert_eq!(runner.states.free(), 0);

        let key = runner.snapshots.as_ref().unwrap().key(prompt).unwrap();
        let mut state = runner.model.new_state(128)?;
        let saved = runner
            .snapshots
            .as_mut()
            .unwrap()
            .restore(&key, &mut state, &runner.model, prompt.len())?
            .context("expected cached prompt")?;
        assert_eq!(flat(&saved), first);
        assert_eq!(flat(&runner.run(&[prompt_row(2, prompt)])?), first);
        assert_eq!(
            flat(&runner.run(&[decode_row(2, prompt.len(), next)])?),
            next_first
        );
        Ok(())
    }

    #[test]
    fn a_snapshot_miss_reinitializes_draft_capture() -> Result<()> {
        let model = whole();
        let store = kv_snapshot_store::SnapshotStore::new(1 << 20, None, 0)?;
        let mut cache = kv_snapshot::SnapshotCache::for_test(store);
        let mut state = model.new_state(128)?;
        prepare_prompt_taps(&mut state, true);
        assert!(state.dspark_taps.is_some());
        assert!(cache.restore(&[0; 32], &mut state, &model, 17)?.is_none());
        assert!(state.dspark_taps.is_none());
        prepare_prompt_taps(&mut state, true);
        assert!(state.dspark_taps.is_some());
        state.reset();
        prepare_prompt_taps(&mut state, false);
        assert!(state.dspark_taps.is_none());
        Ok(())
    }

    #[test]
    fn an_offloaded_prompt_restores_exact_draft_taps_and_rejects_missing_taps() -> Result<()> {
        let ids = tokens();
        let prompt = &ids[..SEQUENCE - 1];
        let mut runner = Deepseek41Runner::new(whole(), None, 8);
        let logits = runner.run(&[prompt_row(1, prompt)])?;
        let mut slot = runner.states.checkout(1)?;
        let position = slot.state.position;
        let hidden = runner.model.config.hidden_size;
        let values = Tensor::arange(
            0u32,
            (position.min(DRAFT_WINDOW) * hidden * TAP_LAYERS.len()) as u32,
            &Device::Cpu,
        )?
        .to_dtype(DType::F32)?
        .reshape((position.min(DRAFT_WINDOW), hidden * TAP_LAYERS.len()))?;
        slot.state.dspark_taps = Some(DsparkTaps::from_tail(position, hidden, &values)?);
        let store = kv_snapshot_store::SnapshotStore::new(1 << 20, None, 0)?;
        let mut cache = kv_snapshot::SnapshotCache::for_test(store);
        let key = [1; 32];
        assert!(cache.capture(key, &slot.state, &logits));
        let mut restored = runner.model.new_state(128)?;
        prepare_prompt_taps(&mut restored, true);
        let got = cache
            .restore(&key, &mut restored, &runner.model, position)?
            .context("expected snapshot with draft taps")?;
        assert_eq!(flat(&got), flat(&logits));
        let (start, restored_values) = restored.dspark_taps.as_ref().unwrap().tail()?.unwrap();
        assert_eq!(start + restored_values.dim(0)?, restored.position);
        assert_eq!(flat(&restored_values), flat(&values));
        slot.state.dspark_taps = None;
        let missing_key = [2; 32];
        assert!(cache.capture(missing_key, &slot.state, &logits));
        restored.reset();
        prepare_prompt_taps(&mut restored, true);
        assert!(cache
            .restore(&missing_key, &mut restored, &runner.model, position)?
            .is_none());
        assert_eq!(restored.position, 0);
        prepare_prompt_taps(&mut restored, true);
        assert!(restored.dspark_taps.is_some());
        Ok(())
    }

    #[test]
    fn sequences_of_one_step_keep_separate_states() {
        let (a, b) = (tokens(), other_tokens());
        let mut runner = Deepseek41Runner::new(whole(), None, 5);
        let out = runner
            .run(&[prompt_row(1, &a[..10]), prompt_row(2, &b[..12])])
            .unwrap();
        assert_eq!(out.dims(), [2, VOCAB]);
        assert_close(
            &out.narrow(0, 0, 1).unwrap(),
            &reference(&a[..10]),
            "a prompt",
        );
        assert_close(
            &out.narrow(0, 1, 1).unwrap(),
            &reference(&b[..12]),
            "b prompt",
        );
        assert_eq!(runner.live_states(), 2);
        let out = runner
            .run(&[decode_row(2, 12, b[12]), decode_row(1, 10, a[10])])
            .unwrap();
        assert_close(
            &out.narrow(0, 0, 1).unwrap(),
            &reference(&b[..13]),
            "b decode",
        );
        assert_close(
            &out.narrow(0, 1, 1).unwrap(),
            &reference(&a[..11]),
            "a decode",
        );
    }

    #[test]
    fn a_single_token_prefill_continues_when_the_first_compression_group_completes() {
        let ids = tokens();
        let mut runner = Deepseek41Runner::new(whole(), None, 1);
        let first = runner.run(&[prompt_row(1, &ids[..1])]).unwrap();
        assert_close(&first, &reference(&ids[..1]), "single token prefill");
        let second = runner.run(&[decode_row(1, 1, ids[1])]).unwrap();
        assert_close(&second, &reference(&ids[..2]), "first compressed entry");
    }

    #[test]
    fn a_freed_sequence_cannot_decode_and_its_state_serves_the_next_prompt() {
        let (a, b) = (tokens(), other_tokens());
        let mut runner = Deepseek41Runner::new(whole(), None, 6);
        runner.run(&[prompt_row(1, &a[..9])]).unwrap();
        runner.release(&[1]);
        assert_eq!(runner.live_states(), 0);
        assert!(runner.run(&[decode_row(1, 9, a[9])]).is_err());
        let out = runner.run(&[prompt_row(2, &b[..14])]).unwrap();
        assert_close(&out, &reference(&b[..14]), "a prompt on a recycled state");
        let out = runner.run(&[decode_row(2, 14, b[14])]).unwrap();
        assert_close(&out, &reference(&b[..15]), "its decode");
    }

    #[test]
    fn a_decode_that_skips_a_position_is_refused() {
        let ids = tokens();
        let mut runner = Deepseek41Runner::new(whole(), None, 6);
        runner.run(&[prompt_row(1, &ids[..9])]).unwrap();
        assert!(runner.run(&[decode_row(1, 11, ids[11])]).is_err());
    }

    struct FakeEncoder {
        hidden: usize,
        scale: f32,
        calls: Arc<AtomicUsize>,
    }

    impl SpanEncoder for FakeEncoder {
        fn span_rows(&self, image: &PreparedImage) -> Result<Tensor> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let rows = image.layout.n_tokens();
            let values: Vec<f32> = (0..rows * self.hidden)
                .map(|i| (f32::from(u16::try_from(i * 31 % 97).unwrap()) * self.scale).sin())
                .collect();
            Ok(Tensor::from_vec(values, (rows, self.hidden), &Device::Cpu)?)
        }
    }

    fn prepared(layout: TokenLayout) -> PreparedImage {
        PreparedImage {
            patches: Vec::new(),
            n_vit_h: 0,
            n_vit_w: 0,
            layout,
        }
    }

    const FIRST: TokenLayout = TokenLayout { rows: 1, cols: 2 };
    const SECOND: TokenLayout = TokenLayout { rows: 1, cols: 1 };
    const FIRST_AT: usize = 3;
    const SECOND_AT: usize = 11;

    fn image_prompt(seq_id: usize, hashes: [u64; 2]) -> StepRow {
        let spans = vec![
            ImageSpan {
                start: FIRST_AT,
                layout: FIRST,
            },
            ImageSpan {
                start: SECOND_AT,
                layout: SECOND,
            },
        ];
        let mut row = prompt_row(seq_id, &tokens());
        row.images = Some(Deepseek41SequenceImages {
            spans,
            hashes: hashes.to_vec(),
            query: 0..SEQUENCE,
            images: vec![(0, prepared(FIRST)), (1, prepared(SECOND))],
        });
        row
    }

    fn image_runner(scale: f32, chunk: usize, calls: &Arc<AtomicUsize>) -> Deepseek41Runner {
        let encoder = FakeEncoder {
            hidden: 32,
            scale,
            calls: calls.clone(),
        };
        Deepseek41Runner::new(whole(), Some(Box::new(encoder)), chunk)
    }

    #[test]
    fn image_spans_across_chunk_borders_give_the_one_shot_result() {
        let calls = Arc::new(AtomicUsize::new(0));
        let want = flat(
            &image_runner(0.3, 100, &calls)
                .run(&[image_prompt(1, [1, 2])])
                .unwrap(),
        );
        for chunk in [1, 2, 3, 4, 5, 7] {
            let out = image_runner(0.3, chunk, &calls)
                .run(&[image_prompt(1, [1, 2])])
                .unwrap();
            assert_close(&out, &want, &format!("chunk {chunk}"));
        }
    }

    #[test]
    fn image_rows_and_image_positions_change_the_output_and_stay_out_of_engram() {
        let calls = Arc::new(AtomicUsize::new(0));
        let a = flat(
            &image_runner(0.3, 100, &calls)
                .run(&[image_prompt(1, [1, 2])])
                .unwrap(),
        );
        let b = flat(
            &image_runner(0.7, 100, &calls)
                .run(&[image_prompt(1, [3, 4])])
                .unwrap(),
        );
        assert!(relative_error(&a, &b) > 1e-3, "other image rows must show");
        let plain = reference(&tokens());
        assert!(relative_error(&a, &plain) > 1e-3, "images must show");

        let mut runner = image_runner(0.3, 6, &calls);
        runner.run(&[image_prompt(1, [1, 2])]).unwrap();
        let slot = runner.states.checkout(1).unwrap();
        let history = &slot.state.ngram_history;
        assert_eq!(history.len(), SEQUENCE);
        for (position, id) in history.iter().enumerate() {
            let inside = (FIRST_AT..FIRST_AT + FIRST.n_tokens()).contains(&position)
                || (SECOND_AT..SECOND_AT + SECOND.n_tokens()).contains(&position);
            assert_eq!(*id == DEAD_TOKEN, inside, "position {position}");
        }
    }

    #[test]
    fn an_image_seen_before_is_not_encoded_again() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut runner = image_runner(0.3, 8, &calls);
        runner.run(&[image_prompt(1, [10, 20])]).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        runner.run(&[image_prompt(2, [10, 20])]).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        runner.run(&[image_prompt(3, [10, 21])]).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn images_need_the_vision_tower() {
        let mut runner = Deepseek41Runner::new(whole(), None, 8);
        assert!(runner.run(&[image_prompt(1, [1, 2])]).is_err());
    }

    fn sampled(token: u32) -> RowOutcome {
        RowOutcome::Sampled(Logprobs {
            token,
            logprob: 0.0,
            bytes: None,
            top_logprobs: None,
        })
    }

    fn stage_runner(index: usize, link: Arc<dyn StageLink>, chunk: usize) -> Deepseek41Runner {
        let spec = if index == 0 {
            SegmentSpec {
                layer_start: 0,
                layer_end: BOUNDARY,
                has_embed: true,
                has_head: false,
            }
        } else {
            SegmentSpec {
                layer_start: BOUNDARY,
                layer_end: LAYERS,
                has_embed: false,
                has_head: true,
            }
        };
        let mut runner = Deepseek41Runner::new(model(spec, SEED), None, chunk);
        let stage: PipelineStage = format!("{index}/2:{BOUNDARY}@test").parse().unwrap();
        let handoff = handoff_spec(&runner.model().config).unwrap();
        let runtime = StageRuntime::new(
            stage,
            LAYERS,
            handoff,
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        runner.attach_stage(runtime).unwrap();
        runner
    }

    /// Runs the same steps through two stages and returns what the last stage computed for each step, after the
    /// engine's sampling exchange.
    fn run_staged(chunk: usize, steps: Vec<Vec<StepRow>>) -> Vec<Tensor> {
        let (head_link, tail_link) = LoopbackLink::pair();
        let head_steps: Vec<Vec<StepRow>> = steps
            .iter()
            .map(|rows| {
                rows.iter()
                    .map(|row| StepRow {
                        seq_id: row.seq_id,
                        prompt: row.prompt,
                        start: row.start,
                        tokens: row.tokens.clone(),
                        capacity: row.capacity,
                        images: None,
                    })
                    .collect()
            })
            .collect();
        let head = std::thread::spawn(move || {
            let mut runner = stage_runner(0, head_link, chunk);
            for rows in head_steps {
                let placeholder = runner.run(&rows).unwrap();
                assert_eq!(placeholder.dims(), [rows.len(), 1]);
                runner
                    .stage()
                    .unwrap()
                    .exchange_outcomes(rows.len(), || panic!("an early stage never samples"))
                    .unwrap();
            }
        });
        let mut tail = stage_runner(1, tail_link, chunk);
        let mut out = Vec::new();
        for rows in &steps {
            out.push(tail.run(rows).unwrap());
            tail.stage()
                .unwrap()
                .exchange_outcomes(rows.len(), || vec![sampled(0); rows.len()])
                .unwrap();
        }
        head.join().unwrap();
        out
    }

    #[test]
    fn two_stages_give_the_whole_model_result_for_chunked_prefills_and_decodes() {
        let (a, b) = (tokens(), other_tokens());
        for chunk in [4, 100] {
            let out = run_staged(
                chunk,
                vec![
                    vec![prompt_row(1, &a[..13]), prompt_row(2, &b[..8])],
                    vec![decode_row(1, 13, a[13]), decode_row(2, 8, b[8])],
                    vec![decode_row(2, 9, b[9])],
                ],
            );
            assert_close(
                &out[0].narrow(0, 0, 1).unwrap(),
                &reference(&a[..13]),
                "a prefill",
            );
            assert_close(
                &out[0].narrow(0, 1, 1).unwrap(),
                &reference(&b[..8]),
                "b prefill",
            );
            assert_close(
                &out[1].narrow(0, 0, 1).unwrap(),
                &reference(&a[..14]),
                "a decode",
            );
            assert_close(
                &out[1].narrow(0, 1, 1).unwrap(),
                &reference(&b[..9]),
                "b decode",
            );
            assert_close(&out[2], &reference(&b[..10]), "b second decode");
        }
    }

    #[test]
    fn a_stage_that_does_not_own_the_layers_of_its_pipeline_is_refused() {
        let (link, _) = LoopbackLink::pair();
        let mut runner = Deepseek41Runner::new(whole(), None, 8);
        let stage: PipelineStage = format!("0/2:{BOUNDARY}@test").parse().unwrap();
        let handoff = handoff_spec(&runner.model().config).unwrap();
        let runtime = StageRuntime::new(
            stage,
            LAYERS,
            handoff,
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        assert!(runner.attach_stage(runtime).is_err());
    }

    fn four_layer_segment(spec: SegmentSpec) -> Deepseek41Model {
        let mut full = model(SegmentSpec::whole(LAYERS), SEED);
        let mut cfg = full.config.clone();
        cfg.num_hidden_layers = 4;
        cfg.swiglu_limit_exp.truncate(4);
        cfg.swiglu_limit_shexp.truncate(4);
        cfg.compress_ratios = vec![0, 2, 1, 1];
        cfg.kv_source_layers = vec![1, 2];
        cfg.index_source_layers = vec![1, 2, 3];
        cfg.candidate_source_layer = Some(2);
        cfg.engram = None;
        let plans = cfg.layer_plans().unwrap();

        let mut all_blocks = std::mem::take(&mut full.blocks);
        let b4 = all_blocks.remove(4);
        let b3 = all_blocks.remove(3);
        let b1 = all_blocks.remove(1);
        let b0 = all_blocks.remove(0);
        let mut four = vec![b0, b1, b3, b4];
        for (idx, block) in four.iter_mut().enumerate() {
            block.plan = plans[idx].clone();
            block.attn.plan = plans[idx].clone();
            block.engram = None;
        }
        let next_attn_norm = (spec.layer_end < 4).then(|| four[spec.layer_end].attn_norm.clone());
        let blocks = four
            .into_iter()
            .take(spec.layer_end)
            .skip(spec.layer_start)
            .collect();
        Deepseek41Model {
            config: cfg,
            plans,
            spec,
            tp: full.tp,
            embed: spec.has_embed.then_some(full.embed).flatten(),
            blocks,
            head: spec.has_head.then_some(full.head).flatten(),
            engram: None,
            next_attn_norm,
            device: full.device,
            reduce: full.reduce,
            fast: None,
        }
    }

    #[test]
    fn two_stages_scaled_f16_handoff_matches_single_stage_output() {
        use crate::models::deepseek41::pp_scaled::ResolvedPpCodec;
        use crate::pipeline::deepseek41::plan::handoff_spec_with_codec;

        const SCALED_STAGE_TOLERANCE: f64 = 2.5e-2;

        for (total_layers, split) in [(4usize, 2usize), (LAYERS, BOUNDARY)] {
            let build = |spec: SegmentSpec| {
                if total_layers == 4 {
                    four_layer_segment(spec)
                } else {
                    model(spec, SEED)
                }
            };
            let ref_model = build(SegmentSpec::whole(total_layers));
            let a = tokens();
            let b = other_tokens();
            let want_a13 = {
                let all = logits(&ref_model, &a[..13], &[13]);
                all[all.len() - VOCAB..].to_vec()
            };
            let want_b8 = {
                let all = logits(&ref_model, &b[..8], &[8]);
                all[all.len() - VOCAB..].to_vec()
            };
            let want_a14 = {
                let all = logits(&ref_model, &a[..14], &[14]);
                all[all.len() - VOCAB..].to_vec()
            };

            let (head_link, tail_link) = LoopbackLink::pair();
            let steps = vec![
                vec![prompt_row(1, &a[..13]), prompt_row(2, &b[..8])],
                vec![decode_row(1, 13, a[13])],
            ];
            let head_steps: Vec<Vec<StepRow>> = steps
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| StepRow {
                            seq_id: row.seq_id,
                            prompt: row.prompt,
                            start: row.start,
                            tokens: row.tokens.clone(),
                            capacity: row.capacity,
                            images: None,
                        })
                        .collect()
                })
                .collect();
            let head = std::thread::spawn(move || {
                let spec0 = SegmentSpec {
                    layer_start: 0,
                    layer_end: split,
                    has_embed: true,
                    has_head: false,
                };
                let seg0 = if total_layers == 4 {
                    four_layer_segment(spec0)
                } else {
                    model(spec0, SEED)
                };
                let mut runner = Deepseek41Runner::new(seg0, None, 4);
                let stage: PipelineStage = format!("0/2:{split}@test").parse().unwrap();
                let handoff =
                    handoff_spec_with_codec(&runner.model().config, ResolvedPpCodec::ScaledF16)
                        .unwrap();
                let rt = StageRuntime::new(
                    stage,
                    total_layers,
                    handoff,
                    PipelineSchedule::Lockstep,
                    head_link,
                    Device::Cpu,
                    0,
                )
                .unwrap();
                runner.attach_stage(rt).unwrap();
                for rows in head_steps {
                    let _ = runner.run(&rows).unwrap();
                    runner
                        .stage()
                        .unwrap()
                        .exchange_outcomes(rows.len(), || unreachable!())
                        .unwrap();
                }
            });

            let spec1 = SegmentSpec {
                layer_start: split,
                layer_end: total_layers,
                has_embed: false,
                has_head: true,
            };
            let mut tail = Deepseek41Runner::new(build(spec1), None, 4);
            let stage: PipelineStage = format!("1/2:{split}@test").parse().unwrap();
            let handoff =
                handoff_spec_with_codec(&tail.model().config, ResolvedPpCodec::ScaledF16).unwrap();
            let rt = StageRuntime::new(
                stage,
                total_layers,
                handoff,
                PipelineSchedule::Lockstep,
                tail_link,
                Device::Cpu,
                0,
            )
            .unwrap();
            tail.attach_stage(rt).unwrap();

            let mut out = Vec::new();
            for rows in &steps {
                out.push(tail.run(rows).unwrap());
                tail.stage()
                    .unwrap()
                    .exchange_outcomes(rows.len(), || vec![sampled(0); rows.len()])
                    .unwrap();
            }
            head.join().unwrap();

            let err_a13 = relative_error(&flat(&out[0].narrow(0, 0, 1).unwrap()), &want_a13);
            let err_b8 = relative_error(&flat(&out[0].narrow(0, 1, 1).unwrap()), &want_b8);
            let err_a14 = relative_error(&flat(&out[1]), &want_a14);
            assert!(
                err_a13 < SCALED_STAGE_TOLERANCE,
                "split {split}/{total_layers} a13 err {err_a13:e}"
            );
            assert!(
                err_b8 < SCALED_STAGE_TOLERANCE,
                "split {split}/{total_layers} b8 err {err_b8:e}"
            );
            assert!(
                err_a14 < SCALED_STAGE_TOLERANCE,
                "split {split}/{total_layers} a14 err {err_a14:e}"
            );
        }
    }

    #[test]
    fn staged_prefix_cache_attaches_and_restores_prefix_blocks() -> Result<()> {
        let long_a: Vec<u32> = (0..1040u32).map(|i| (i * 7 + 3) % 64).collect();
        let mut long_b = long_a[..PREFIX_BLOCK_TOKENS].to_vec();
        long_b.extend((0..18u32).map(|i| (i * 13 + 19) % 64));

        let mut single = Deepseek41Runner::new(whole(), None, 128);
        let want_b = flat(&single.run(&[StepRow {
            seq_id: 1,
            prompt: true,
            start: 0,
            tokens: long_b.clone(),
            capacity: 2048,
            images: None,
        }])?);

        let (head_link, tail_link) = LoopbackLink::pair();
        let long_a_head = long_a.clone();
        let long_b_head = long_b.clone();
        let head = std::thread::spawn(move || {
            let spec0 = SegmentSpec {
                layer_start: 0,
                layer_end: BOUNDARY,
                has_embed: true,
                has_head: false,
            };
            let mut runner = Deepseek41Runner::new(model(spec0, SEED), None, 128);
            let geom = Csa2StageGeometry::for_segment(&runner.model().config, spec0).unwrap();
            let cache =
                TwoTierKvPrefixCache::new(geom, 4 * BYTES_PER_MIB, 8 * BYTES_PER_MIB, 1).unwrap();
            runner.configure_prefix_cache(cache).unwrap();
            let stage: PipelineStage = format!("0/2:{BOUNDARY}@test").parse().unwrap();
            let handoff = handoff_spec(&runner.model().config).unwrap();
            let rt = StageRuntime::new(
                stage,
                LAYERS,
                handoff,
                PipelineSchedule::Lockstep,
                head_link,
                Device::Cpu,
                0,
            )
            .unwrap();
            runner.attach_stage(rt).unwrap();

            for (seq_id, toks) in [(1usize, long_a_head), (2usize, long_b_head)] {
                let _ = runner
                    .run(&[StepRow {
                        seq_id,
                        prompt: true,
                        start: 0,
                        tokens: toks,
                        capacity: 2048,
                        images: None,
                    }])
                    .unwrap();
                runner
                    .stage()
                    .unwrap()
                    .exchange_outcomes(1, || unreachable!())
                    .unwrap();
            }
            assert_eq!(runner.prefix_cache().unwrap().stats().l1_hits, 1);
            assert_eq!(
                runner.prefix_cache().unwrap().stats().saved_tokens,
                PREFIX_BLOCK_TOKENS as u64
            );
        });

        let spec1 = SegmentSpec {
            layer_start: BOUNDARY,
            layer_end: LAYERS,
            has_embed: false,
            has_head: true,
        };
        let mut tail = Deepseek41Runner::new(model(spec1, SEED), None, 128);
        let geom1 = Csa2StageGeometry::for_segment(&tail.model().config, spec1)?;
        let cache1 = TwoTierKvPrefixCache::new(geom1, 4 * BYTES_PER_MIB, 8 * BYTES_PER_MIB, 1)?;
        tail.configure_prefix_cache(cache1)?;
        let stage: PipelineStage = format!("1/2:{BOUNDARY}@test").parse().unwrap();
        let handoff = handoff_spec(&tail.model().config)?;
        let rt = StageRuntime::new(
            stage,
            LAYERS,
            handoff,
            PipelineSchedule::Lockstep,
            tail_link,
            Device::Cpu,
            0,
        )?;
        tail.attach_stage(rt)?;

        let _ = tail.run(&[StepRow {
            seq_id: 1,
            prompt: true,
            start: 0,
            tokens: long_a,
            capacity: 2048,
            images: None,
        }])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;

        let out_b = tail.run(&[StepRow {
            seq_id: 2,
            prompt: true,
            start: 0,
            tokens: long_b,
            capacity: 2048,
            images: None,
        }])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;
        head.join().unwrap();

        assert_eq!(tail.prefix_cache().unwrap().stats().l1_hits, 1);
        let err = relative_error(&flat(&out_b), &want_b);
        assert!(err < 5e-2, "staged prefix restore relative error {err:e}");
        Ok(())
    }

    #[test]
    fn staged_pinned_park_and_resume_continues_decode_without_dspark() -> Result<()> {
        let (a, b) = (tokens(), other_tokens());
        let (head_link, tail_link) = LoopbackLink::pair();
        let a_head = a.clone();
        let b_head = b.clone();

        let head = std::thread::spawn(move || {
            let mut runner = stage_runner(0, head_link, 5);
            runner.configure_pinned_park(4 * BYTES_PER_MIB).unwrap();

            let _ = runner.run(&[prompt_row(1, &a_head[..13])]).unwrap();
            runner
                .stage()
                .unwrap()
                .exchange_outcomes(1, || unreachable!())
                .unwrap();

            assert!(runner.park_state(1).unwrap());
            assert!(runner.is_state_parked(1));
            assert_eq!(runner.live_states(), 0);
            assert!(runner.run(&[decode_row(1, 13, a_head[13])]).is_err());

            let _ = runner.run(&[prompt_row(2, &b_head[..9])]).unwrap();
            runner
                .stage()
                .unwrap()
                .exchange_outcomes(1, || unreachable!())
                .unwrap();

            assert!(runner.resume_state(1).unwrap());
            assert!(!runner.is_state_parked(1));

            for pos in [13usize, 14] {
                let _ = runner.run(&[decode_row(1, pos, a_head[pos])]).unwrap();
                runner
                    .stage()
                    .unwrap()
                    .exchange_outcomes(1, || unreachable!())
                    .unwrap();
            }
        });

        let mut tail = stage_runner(1, tail_link, 5);
        tail.configure_pinned_park(4 * BYTES_PER_MIB)?;

        let _ = tail.run(&[prompt_row(1, &a[..13])])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;

        assert!(tail.park_state(1)?);
        assert!(tail.is_state_parked(1));
        assert_eq!(tail.live_states(), 0);
        assert!(tail.run(&[decode_row(1, 13, a[13])]).is_err());

        let out_b = tail.run(&[prompt_row(2, &b[..9])])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;
        assert_close(&out_b, &reference(&b[..9]), "other prompt while parked");

        assert!(tail.resume_state(1)?);
        let out_14 = tail.run(&[decode_row(1, 13, a[13])])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;
        let out_15 = tail.run(&[decode_row(1, 14, a[14])])?;
        tail.stage()
            .unwrap()
            .exchange_outcomes(1, || vec![sampled(0)])?;

        head.join().unwrap();
        assert_close(&out_14, &reference(&a[..14]), "resumed first decode");
        assert_close(&out_15, &reference(&a[..15]), "resumed second decode");
        Ok(())
    }

    #[test]
    fn vram_rescue_clears_free_states_and_demotes_l1_prefix_blocks_to_l2() -> Result<()> {
        let long_a: Vec<u32> = (0..1040u32).map(|i| (i * 7 + 3) % 64).collect();
        let mut runner = Deepseek41Runner::new(whole(), None, 128);
        let geom =
            Csa2StageGeometry::for_segment(&runner.model().config, SegmentSpec::whole(LAYERS))?;
        let cache = TwoTierKvPrefixCache::new(geom, 4 * BYTES_PER_MIB, 8 * BYTES_PER_MIB, 1)?;
        runner.configure_prefix_cache(cache)?;

        let _ = runner.run(&[StepRow {
            seq_id: 1,
            prompt: true,
            start: 0,
            tokens: long_a.clone(),
            capacity: 2048,
            images: None,
        }])?;
        let _ = runner.run(&[prompt_row(2, &tokens()[..8])])?;
        runner.release(&[2]);
        assert_eq!(runner.live_states(), 1);
        assert_eq!(runner.states.free_count(), 1);
        assert!(runner.prefix_cache().unwrap().stats().l1_bytes > 0);
        assert_eq!(runner.prefix_cache().unwrap().stats().l2_bytes, 0);

        let (cleared, demoted, trimmed) = runner.run_vram_rescue()?;
        assert_eq!(cleared, 1);
        assert_eq!(demoted, 1);
        assert!(!trimmed);
        assert_eq!(runner.live_states(), 1);
        assert_eq!(runner.states.free_count(), 0);
        assert_eq!(runner.prefix_cache().unwrap().stats().l1_bytes, 0);
        assert!(runner.prefix_cache().unwrap().stats().l2_bytes > 0);

        let _ = runner.run(&[StepRow {
            seq_id: 3,
            prompt: true,
            start: 0,
            tokens: long_a,
            capacity: 2048,
            images: None,
        }])?;
        assert!(runner.prefix_cache().unwrap().stats().l2_hits >= 1);

        let report = runner.wash_idle_memory()?;
        assert_eq!(report.reaped_orphan_states, 2);
        assert_eq!(runner.live_states(), 0);
        assert_eq!(runner.states.free_count(), 0);
        assert_eq!(runner.prefix_cache().unwrap().stats().l1_bytes, 0);
        assert!(
            runner
                .estimate_request_vram(1024, 512, 1, 32_768)
                .total_bytes()
                > 0
        );
        Ok(())
    }

    #[test]
    fn env_flag_defaults_and_preserves_explicit_values() {
        use std::ffi::OsStr;

        assert!(parse_env_flag(None, true));
        assert!(!parse_env_flag(None, false));
        assert!(parse_env_flag(Some(OsStr::new("1")), false));
        assert!(!parse_env_flag(Some(OsStr::new("0")), true));
        assert!(!parse_env_flag(Some(OsStr::new("")), true));
        let runner = Deepseek41Runner::new(whole(), None, 8);
        assert!(!runner.has_dspark());
    }

    #[test]
    fn prompt_cached_tokens_tracks_prefix_cache_and_snapshot_hits() -> Result<()> {
        let long_a: Vec<u32> = (0..1040u32).map(|i| (i * 7 + 3) % 64).collect();
        let mut long_b = long_a[..PREFIX_BLOCK_TOKENS].to_vec();
        long_b.extend((0..18u32).map(|i| (i * 13 + 19) % 64));

        let mut runner = Deepseek41Runner::new(whole(), None, 128);
        let geom =
            Csa2StageGeometry::for_segment(&runner.model().config, SegmentSpec::whole(LAYERS))?;
        let cache = TwoTierKvPrefixCache::new(geom, 4 * BYTES_PER_MIB, 8 * BYTES_PER_MIB, 1)?;
        runner.configure_prefix_cache(cache)?;
        let store = kv_snapshot_store::SnapshotStore::new(16 * BYTES_PER_MIB, None, 0)?;
        runner.snapshots = Some(kv_snapshot::SnapshotCache::for_test(store));

        let _ = runner.run(&[StepRow {
            seq_id: 1,
            prompt: true,
            start: 0,
            tokens: long_a.clone(),
            capacity: 2048,
            images: None,
        }])?;
        assert_eq!(runner.take_prompt_cached_tokens(1), Some(0));
        assert_eq!(runner.take_prompt_cached_tokens(1), None);

        // Same prefix block with different tail hits TwoTierKvPrefixCache.
        let _ = runner.run(&[StepRow {
            seq_id: 2,
            prompt: true,
            start: 0,
            tokens: long_b,
            capacity: 2048,
            images: None,
        }])?;
        assert_eq!(
            runner.take_prompt_cached_tokens(2),
            Some(PREFIX_BLOCK_TOKENS)
        );

        // Exact prompt repeat hits SnapshotCache for all tokens.
        let _ = runner.run(&[StepRow {
            seq_id: 3,
            prompt: true,
            start: 0,
            tokens: long_a.clone(),
            capacity: 2048,
            images: None,
        }])?;
        assert_eq!(runner.take_prompt_cached_tokens(3), Some(long_a.len()));
        Ok(())
    }
}
