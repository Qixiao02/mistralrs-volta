use std::{
    collections::BTreeSet,
    ffi::c_void,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, Once, OnceLock,
    },
};

use candle_core::{
    cuda::cudarc::driver::{
        result as driver, sys, CudaContext, CudaEvent, CudaStream, PinnedHostSlice,
    },
    DType, Error, Result, Tensor,
};
use serde_json::{json, Value};

use super::{prefill, ExpertCacheStats, HostBacking, StagedExperts};
use crate::{
    gguf::expert_copy::{assigned_copy_spans, ExpertCopySpan},
    v100::{device_ptr, gguf::runtime},
};

pub(super) const MAX_ROUTES: usize = 48;
pub(super) const MISSING: u32 = u32::MAX;
const COUNTERS: usize = 4;
const COUNTER_STEP: usize = 0;
const COUNTER_ROUTES: usize = 1;
const COUNTER_FILLS: usize = 2;
const COUNTER_BYTES: usize = 3;
const TRACE_STEPS_ENV: &str = "DSV41_DEVICE_CACHE_TRACE_STEPS";
const TRACE_LAYERS_ENV: &str = "DSV41_DEVICE_CACHE_TRACE_LAYERS";
const MAX_TRACE_STEPS: u64 = 4096;
const TRACE_LAYERS: std::ops::RangeInclusive<usize> = 33..=39;
const DECODE_DMA_ENV: &str = "MISTRALRS_V100_DSV41_DECODE_DMA";
const DECODE_CACHE_GAP_ENV: &str = "MISTRALRS_V100_DSV41_DECODE_CACHE_GAP";
const DMA_ROWS: std::ops::RangeInclusive<usize> = 2..=6;
const DMA_TOPK: usize = 6;
const GAP_EXPERTS: usize = 384;
const GAP_SLOTS: std::ops::RangeInclusive<usize> = MAX_ROUTES..=GAP_EXPERTS;
const GAP_HISTORY_WORDS: usize = 2;
const GAP_LUT_BYTES: usize = 256 * 2 * size_of::<u32>();
static DMA_REPORTED: Once = Once::new();

pub(super) fn gap_storage_bytes() -> Option<(usize, usize)> {
    std::env::var_os(DECODE_CACHE_GAP_ENV)
        .is_some_and(|value| value == "1")
        .then_some((
            GAP_EXPERTS * GAP_HISTORY_WORDS * size_of::<i64>(),
            GAP_LUT_BYTES,
        ))
}

pub(super) fn storage_bytes(experts: usize, slots: usize, planes: [usize; 3]) -> Option<usize> {
    let plane_bytes = planes.into_iter().try_fold(0usize, usize::checked_add)?;
    let banks = slots.checked_mul(plane_bytes)?;
    let expert_map = experts.checked_mul(size_of::<u32>())?;
    let slot_map = slots.checked_mul(size_of::<u32>() + size_of::<u64>())?;
    let fixed = COUNTERS * size_of::<i64>() + (1 + 2 * MAX_ROUTES) * size_of::<u32>();
    banks
        .checked_add(expert_map)?
        .checked_add(slot_map)?
        .checked_add(fixed)
}

#[derive(Clone, Copy, Default)]
pub(super) struct SplitDmaWait {
    pub gate_up: bool,
    pub down: bool,
}

struct AsyncDecodeDma {
    context: Arc<CudaContext>,
    stream: sys::CUstream,
    work_ready: CudaEvent,
    gate_up_ready: CudaEvent,
    down_ready: CudaEvent,
    work_host: Mutex<PinnedHostSlice<u32>>,
}

unsafe impl Send for AsyncDecodeDma {}
unsafe impl Sync for AsyncDecodeDma {}

impl AsyncDecodeDma {
    fn new(compute: &CudaStream) -> Result<Self> {
        let context = compute.context().clone();
        context.bind_to_thread().map_err(Error::wrap)?;
        let allocated = compute.record_event(None).map_err(Error::wrap)?;
        let stream =
            driver::stream::create(driver::stream::StreamKind::NonBlocking).map_err(Error::wrap)?;
        unsafe {
            driver::stream::wait_event(
                stream,
                allocated.cu_event(),
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        }
        .map_err(Error::wrap)?;
        let work_ready = context.new_event(None).map_err(Error::wrap)?;
        let gate_up_ready = context.new_event(None).map_err(Error::wrap)?;
        let down_ready = context.new_event(None).map_err(Error::wrap)?;
        let work_host =
            unsafe { context.alloc_pinned::<u32>(1 + 2 * MAX_ROUTES) }.map_err(Error::wrap)?;
        Ok(Self {
            context,
            stream,
            work_ready,
            gate_up_ready,
            down_ready,
            work_host: Mutex::new(work_host),
        })
    }
}

impl Drop for AsyncDecodeDma {
    fn drop(&mut self) {
        let destroyed = self
            .context
            .bind_to_thread()
            .and_then(|()| unsafe { driver::stream::destroy(self.stream) });
        if let Err(error) = destroyed {
            tracing::error!("decode DMA stream teardown failed: {error}");
        }
    }
}

#[derive(Default)]
struct DecodeDma {
    enabled: bool,
    async_dma: Option<AsyncDecodeDma>,
    poisoned: AtomicBool,
    steps: AtomicU64,
    fills: AtomicU64,
    copies: AtomicU64,
    bytes: AtomicU64,
}

struct TraceConfig {
    layers: BTreeSet<usize>,
    max_steps: u64,
}

impl TraceConfig {
    fn from_env() -> Option<Self> {
        let max_steps = std::env::var(TRACE_STEPS_ENV).ok()?;
        let layers = match std::env::var(TRACE_LAYERS_ENV) {
            Ok(value) => value
                .split(',')
                .map(|layer| layer.trim().parse())
                .collect::<std::result::Result<BTreeSet<usize>, _>>()
                .ok(),
            Err(std::env::VarError::NotPresent) => Some(TRACE_LAYERS.collect()),
            Err(_) => None,
        };
        match (max_steps.parse(), layers) {
            (Ok(max_steps), Some(layers)) if (1..=MAX_TRACE_STEPS).contains(&max_steps) => {
                Some(Self { layers, max_steps })
            }
            _ => {
                tracing::warn!(
                    target: "dsv41_device_cache",
                    "invalid {TRACE_STEPS_ENV} or {TRACE_LAYERS_ENV}"
                );
                None
            }
        }
    }
}

struct TraceState {
    next_step: Option<u64>,
    last_checkpoint: Option<u64>,
}

struct CacheTrace {
    rank: usize,
    layer: usize,
    slots: usize,
    experts: usize,
    expert_bytes: usize,
    max_steps: u64,
    gap: bool,
    state: Mutex<TraceState>,
}

struct TraceDispatch<'a> {
    ids: &'a Tensor,
    mapped: &'a Tensor,
    slot_expert: &'a Tensor,
    age: &'a Tensor,
    counters: &'a Tensor,
    stream: &'a CudaStream,
}

struct TraceSnapshot {
    expert_ids: Vec<u32>,
    mapped_slots: Vec<u32>,
    slot_experts: Vec<u32>,
    slot_age: Vec<i64>,
    counters: Vec<i64>,
}

impl CacheTrace {
    fn new(
        rank: usize,
        layer: usize,
        slots: usize,
        experts: usize,
        planes: [usize; 3],
        gap: bool,
    ) -> Option<Self> {
        static CONFIG: OnceLock<Option<TraceConfig>> = OnceLock::new();
        let config = CONFIG.get_or_init(TraceConfig::from_env).as_ref()?;
        if !config.layers.contains(&layer)
            || !tracing::enabled!(target: "dsv41_device_cache", tracing::Level::INFO)
        {
            return None;
        }
        let trace = Self {
            rank,
            layer,
            slots,
            experts,
            expert_bytes: planes.iter().sum(),
            max_steps: config.max_steps,
            gap,
            state: Mutex::new(TraceState {
                next_step: Some(1),
                last_checkpoint: None,
            }),
        };
        let mut event = trace.event("init", 0);
        event["initial_slot_experts"] = json!((0..slots).collect::<Vec<_>>());
        event["expert_plane_bytes"] = json!(planes);
        event["max_steps"] = json!(trace.max_steps);
        emit(event);
        Some(trace)
    }

    fn event(&self, phase: &str, step: u64) -> Value {
        let mut event = json!({
            "schema_version": if self.gap { 3 } else { 2 },
            "phase": phase,
            "rank": self.rank,
            "layer": self.layer,
            "step": step,
            "slots": self.slots,
            "experts": self.experts,
            "expert_bytes": self.expert_bytes,
        });
        if self.gap {
            event["eviction_policy"] = json!("gap_q4");
        }
        event
    }

    fn dispatch(&self, call: TraceDispatch<'_>) {
        let mut state = self.state.lock().expect("device cache trace");
        let Some(step) = state.next_step else { return };
        let TraceDispatch {
            ids,
            mapped,
            slot_expert,
            age,
            counters,
            stream,
        } = call;
        let readback = (|| {
            if step > self.max_steps {
                return Err("step_limit");
            }
            if ids.elem_count() > MAX_ROUTES {
                return Err("route_limit");
            }
            match stream.capture_status() {
                Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE) => {}
                Ok(_) => return Err("graph_capture"),
                Err(_) => return Err("capture_status_failed"),
            }
            let expert_ids = ids
                .flatten_all()
                .and_then(|flat| flat.to_vec1::<u32>())
                .map_err(|_| "route_readback_failed")?;
            let mapped_slots = mapped
                .flatten_all()
                .and_then(|flat| flat.to_vec1::<u32>())
                .map_err(|_| "assignment_readback_failed")?;
            let slot_experts = slot_expert
                .to_vec1::<u32>()
                .map_err(|_| "residency_readback_failed")?;
            let slot_age = age.to_vec1::<i64>().map_err(|_| "age_readback_failed")?;
            let counters = counters
                .to_vec1::<i64>()
                .map_err(|_| "counter_readback_failed")?;
            if counters[COUNTER_STEP] != step as i64 {
                return Err("dispatch_step_mismatch");
            }
            Ok(TraceSnapshot {
                expert_ids,
                mapped_slots,
                slot_experts,
                slot_age,
                counters,
            })
        })();
        match readback {
            Ok(snapshot) => {
                let mut event = self.event("dispatch", step);
                event["shape"] = json!(ids.dims());
                event["expert_ids"] = json!(snapshot.expert_ids);
                event["mapped_slots"] = json!(snapshot.mapped_slots);
                event["slot_experts"] = json!(snapshot.slot_experts);
                event["slot_age"] = json!(snapshot.slot_age);
                event["gpu_counters"] = json!(snapshot.counters);
                emit(event);
                state.next_step = Some(step + 1);
            }
            Err(reason) => {
                let mut event = self.event("incomplete", step);
                event["reason"] = json!(reason);
                emit(event);
                state.next_step = None;
            }
        }
    }

    fn checkpoint(&self, values: &[i64]) {
        let step = values[COUNTER_STEP] as u64;
        let mut state = self.state.lock().expect("device cache trace");
        if state.next_step.is_none() || state.last_checkpoint == Some(step) {
            return;
        }
        let mut event = self.event("checkpoint", step);
        event["routes"] = json!(values[COUNTER_ROUTES]);
        event["fills"] = json!(values[COUNTER_FILLS]);
        event["bytes"] = json!(values[COUNTER_BYTES]);
        emit(event);
        state.last_checkpoint = Some(step);
    }
}

fn emit(event: Value) {
    tracing::info!(target: "dsv41_device_cache", "DSV41_DEVICE_CACHE {event}");
}

#[repr(C)]
struct Args {
    ids: *const u32,
    mapped: *mut u32,
    expert_slot: *mut u32,
    slot_expert: *mut u32,
    age: *mut u64,
    counters: *mut u64,
    work: *mut u32,
    host: [*const u8; 3],
    bank: [*mut u8; 3],
    gate_bytes: u64,
    down_bytes: u64,
    routes: i32,
    experts: i32,
    slots: i32,
}

extern "C" {
    fn mistralrs_v100_dsv41_expert_cache(args: *const Args, stream: sys::CUstream) -> i32;
    fn mistralrs_v100_dsv41_expert_cache_assign(args: *const Args, stream: sys::CUstream) -> i32;
    fn mistralrs_v100_dsv41_expert_cache_gap(
        args: *const Args,
        history: *mut u64,
        stream: sys::CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_expert_cache_assign_gap(
        args: *const Args,
        history: *mut u64,
        stream: sys::CUstream,
    ) -> i32;
}

pub(super) struct DeviceCache {
    expert_slot: Tensor,
    slot_expert: Tensor,
    age: Tensor,
    counters: Tensor,
    work: Tensor,
    gap_history: Option<Tensor>,
    cached_residency: Mutex<Option<Vec<u32>>>,
    slots: usize,
    trace: Option<CacheTrace>,
    dma: DecodeDma,
    mapped_host: bool,
    plane_bytes: [usize; 3],
    label: Option<(usize, usize)>,
}

impl DeviceCache {
    pub(super) fn new(cache: &StagedExperts) -> Result<Self> {
        let slots = cache.bank[0].elem_count() / cache.expert_bytes[0];
        if slots < cache.experts.min(MAX_ROUTES) {
            candle_core::bail!(
                "the device expert cache needs at least {} slots",
                cache.experts.min(MAX_ROUTES)
            );
        }
        let device = cache.bank[0].device();
        let gap_history = if gap_storage_bytes().is_some() {
            if cache.experts != GAP_EXPERTS || !GAP_SLOTS.contains(&slots) {
                candle_core::bail!(
                    "{DECODE_CACHE_GAP_ENV} requires 384 experts and at least {MAX_ROUTES} slots"
                );
            }
            Some(Tensor::zeros(
                (cache.experts, GAP_HISTORY_WORDS),
                DType::I64,
                device,
            )?)
        } else {
            None
        };
        let stream = device.as_cuda_device()?.cuda_stream();
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        match &cache.host {
            HostBacking::Pinned(host) => {
                for (source, bank) in host.iter().zip(&cache.bank) {
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            device_ptr::<u8>(bank)?,
                            source.host_ptr()? as *const c_void,
                            bank.elem_count(),
                            stream.cu_stream(),
                        )
                    }
                    .result()
                    .map_err(Error::wrap)?;
                }
            }
            HostBacking::Mapped { .. } => {
                let [gate, up, down] = cache.bank.each_ref().map(device_ptr::<u8>);
                let destinations = [Some(gate?), Some(up?), Some(down?)];
                for start in (0..slots).step_by(MAX_ROUTES) {
                    let span = ExpertCopySpan {
                        expert: start,
                        slot: start,
                        count: (slots - start).min(MAX_ROUTES),
                    };
                    cache.host.submit_mapped(
                        destinations,
                        slots,
                        &[span],
                        stream.cu_stream(),
                        false,
                    )?;
                }
                // Model serving uses another OS thread's CUDA per-thread stream.
                stream.synchronize().map_err(Error::wrap)?;
            }
        }
        let initial_residency = (0..cache.experts)
            .map(|expert| {
                if expert < slots {
                    expert as u32
                } else {
                    MISSING
                }
            })
            .collect::<Vec<_>>();
        let mapped_host = cache.host.is_mapped();
        let dma_enabled = std::env::var(DECODE_DMA_ENV).as_deref() == Ok("1");
        let async_dma = if dma_enabled && !mapped_host {
            Some(AsyncDecodeDma::new(&stream)?)
        } else {
            None
        };
        Ok(Self {
            expert_slot: Tensor::from_slice(&initial_residency, cache.experts, device)?,
            slot_expert: Tensor::from_vec((0..slots as u32).collect::<Vec<_>>(), slots, device)?,
            age: Tensor::zeros(slots, DType::I64, device)?,
            counters: Tensor::zeros(COUNTERS, DType::I64, device)?,
            work: Tensor::zeros(1 + 2 * MAX_ROUTES, DType::U32, device)?,
            gap_history,
            cached_residency: Mutex::new(Some(initial_residency)),
            slots,
            trace: None,
            dma: DecodeDma {
                enabled: dma_enabled,
                async_dma,
                ..DecodeDma::default()
            },
            mapped_host,
            plane_bytes: cache.expert_bytes,
            label: None,
        })
    }

    pub(super) fn configure_trace(
        &mut self,
        rank: usize,
        layer: usize,
        experts: usize,
        planes: [usize; 3],
    ) {
        self.label = Some((rank, layer));
        let gap = self.gap_history.is_some();
        if gap {
            tracing::info!(
                target: "dsv41_device_cache",
                rank,
                layer,
                slots = self.slots,
                eviction_policy = "gap_q4",
                "DeepSeek-V4.1 gap decode cache enabled"
            );
        }
        self.trace = CacheTrace::new(rank, layer, self.slots, experts, planes, gap);
    }

    pub(super) fn stats(&self) -> Result<ExpertCacheStats> {
        let values = self.counters.to_vec1::<i64>()?;
        let dma_steps = self.dma.steps.load(Ordering::Relaxed);
        if dma_steps > 0 {
            tracing::info!(
                transport = self.dma_transport(),
                decode_dma_steps = dma_steps,
                decode_dma_fills = self.dma.fills.load(Ordering::Relaxed),
                decode_dma_copy_calls = self.dma.copies.load(Ordering::Relaxed),
                decode_dma_enqueued_bytes = self.dma.bytes.load(Ordering::Relaxed),
                cache_rank_layer = ?self.label,
                expert_plane_bytes = ?self.plane_bytes,
                descriptor_bytes_per_step = self.work.elem_count() * size_of::<u32>(),
                "DeepSeek-V4.1 decode DMA counters"
            );
        }
        if let Some(trace) = &self.trace {
            trace.checkpoint(&values);
        }
        Ok(ExpertCacheStats {
            routes: values[COUNTER_ROUTES] as u64,
            fills: values[COUNTER_FILLS] as u64,
            bytes: values[COUNTER_BYTES] as u64,
            ..Default::default()
        })
    }

    pub(super) fn residency(&self) -> Result<Vec<u32>> {
        let stream = self.expert_slot.device().as_cuda_device()?.cuda_stream();
        crate::v100::gguf::uncaptured(&stream)?;
        let mut cached = self.cached_residency.lock().expect("residency cache");
        if let Some(residency) = cached.as_ref() {
            return Ok(residency.clone());
        }
        let residency = self.expert_slot.to_vec1::<u32>()?;
        *cached = Some(residency.clone());
        Ok(residency)
    }

    pub(super) fn wait_gate_up_dma(&self, stream: &CudaStream) -> Result<()> {
        if let Some(async_dma) = &self.dma.async_dma {
            stream.wait(&async_dma.gate_up_ready).map_err(Error::wrap)?;
        }
        Ok(())
    }

    pub(super) fn wait_down_dma(&self, stream: &CudaStream) -> Result<()> {
        if let Some(async_dma) = &self.dma.async_dma {
            stream.wait(&async_dma.down_ready).map_err(Error::wrap)?;
        }
        Ok(())
    }

    fn dma_transport(&self) -> &'static str {
        if self.mapped_host {
            "mapped_raw_tile"
        } else {
            "cuda_memcpy_htod"
        }
    }

    pub(super) fn snapshot(&self, cache: &StagedExperts) -> Result<Vec<Tensor>> {
        let stream = self.expert_slot.device().as_cuda_device()?.cuda_stream();
        crate::v100::gguf::uncaptured(&stream)?;
        [
            &self.expert_slot,
            &self.slot_expert,
            &self.age,
            &self.counters,
            &self.work,
        ]
        .into_iter()
        .chain(cache.bank.iter())
        .chain(self.gap_history.iter())
        .map(Tensor::copy)
        .collect()
    }

    pub(super) fn forward(&self, cache: &StagedExperts, ids: &Tensor) -> Result<Tensor> {
        Ok(self.forward_inner(cache, ids, false, || Ok(()))?.0)
    }

    pub(super) fn forward_split_dma_with_shared<S>(
        &self,
        cache: &StagedExperts,
        ids: &Tensor,
        shared_fn: impl FnOnce() -> Result<S>,
    ) -> Result<(Tensor, SplitDmaWait, S)> {
        self.forward_inner(cache, ids, true, shared_fn)
    }

    fn forward_inner<S>(
        &self,
        cache: &StagedExperts,
        ids: &Tensor,
        split_dma: bool,
        shared_fn: impl FnOnce() -> Result<S>,
    ) -> Result<(Tensor, SplitDmaWait, S)> {
        if self.dma.poisoned.load(Ordering::Relaxed) {
            candle_core::bail!(
                "decode DMA expert cache is unusable after a failed assignment or fill"
            );
        }
        *self.cached_residency.lock().expect("residency cache") = None;
        let ids = ids.contiguous()?;
        let mapped = unsafe { Tensor::empty(ids.shape(), DType::U32, ids.device())? };
        let stream = ids.device().as_cuda_device()?.cuda_stream();
        let mapped_host = self.mapped_host;
        if mapped_host {
            crate::v100::gguf::uncaptured(&stream)?;
            if !matches!(ids.dims(), [rows, DMA_TOPK] if (1..=MAX_ROUTES / DMA_TOPK).contains(rows))
            {
                candle_core::bail!(
                    "mapped expert decode requires one to eight eager rows with top-6 routing"
                );
            }
        }
        for owner in &cache.owners {
            runtime::retain_iq(owner, &stream)?;
        }
        runtime::retain_graph_tensors(
            [
                &ids,
                &mapped,
                &self.expert_slot,
                &self.slot_expert,
                &self.age,
                &self.counters,
                &self.work,
            ]
            .into_iter()
            .chain(cache.bank.iter())
            .chain(self.gap_history.iter()),
        )?;
        let args = Args {
            ids: device_ptr::<u32>(&ids)? as *const u32,
            mapped: device_ptr::<u32>(&mapped)? as *mut u32,
            expert_slot: device_ptr::<u32>(&self.expert_slot)? as *mut u32,
            slot_expert: device_ptr::<u32>(&self.slot_expert)? as *mut u32,
            age: device_ptr::<i64>(&self.age)? as *mut u64,
            counters: device_ptr::<i64>(&self.counters)? as *mut u64,
            work: device_ptr::<u32>(&self.work)? as *mut u32,
            host: match &cache.host {
                HostBacking::Pinned(host) => host.each_ref().map(|plane| plane.ptr() as *const u8),
                HostBacking::Mapped { .. } => [std::ptr::null(); 3],
            },
            bank: [
                device_ptr::<u8>(&cache.bank[0])? as *mut u8,
                device_ptr::<u8>(&cache.bank[1])? as *mut u8,
                device_ptr::<u8>(&cache.bank[2])? as *mut u8,
            ],
            gate_bytes: cache.expert_bytes[0] as u64,
            down_bytes: cache.expert_bytes[2] as u64,
            routes: ids.elem_count() as i32,
            experts: cache.experts as i32,
            slots: self.slots as i32,
        };
        let dma = mapped_host
            || (self.dma.enabled
                && matches!(ids.dims(), [rows, DMA_TOPK] if DMA_ROWS.contains(rows))
                && stream.capture_status().map_err(Error::wrap)?
                    == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE);
        let history = self
            .gap_history
            .as_ref()
            .map(device_ptr::<i64>)
            .transpose()?
            .map(|ptr| ptr as *mut u64);
        let mut wait = SplitDmaWait::default();
        let mut shared_fn = Some(shared_fn);
        let mut shared_out = None;
        if dma {
            self.dma.poisoned.store(true, Ordering::Relaxed);
            wait = self
                .fill_dma(
                    cache,
                    &args,
                    &stream,
                    history,
                    split_dma && self.trace.is_none(),
                    &mut shared_fn,
                    &mut shared_out,
                )
                .map_err(|error| {
                    Error::msg(format!(
                        "decode DMA failed after cache assignment; cache is unusable: {error}"
                    ))
                })?;
            self.dma.poisoned.store(false, Ordering::Relaxed);
        } else {
            let status = unsafe {
                match history {
                    Some(history) => {
                        mistralrs_v100_dsv41_expert_cache_gap(&args, history, stream.cu_stream())
                    }
                    None => mistralrs_v100_dsv41_expert_cache(&args, stream.cu_stream()),
                }
            };
            if status != 0 {
                candle_core::bail!("device expert cache failed with CUDA status {status}");
            }
        }
        if let Some(trace) = &self.trace {
            trace.dispatch(TraceDispatch {
                ids: &ids,
                mapped: &mapped,
                slot_expert: &self.slot_expert,
                age: &self.age,
                counters: &self.counters,
                stream: &stream,
            });
        }
        let shared = match shared_out {
            Some(shared) => shared,
            None => (shared_fn.take().unwrap())()?,
        };
        Ok((mapped, wait, shared))
    }

    fn fill_dma<S>(
        &self,
        cache: &StagedExperts,
        args: &Args,
        stream: &CudaStream,
        history: Option<*mut u64>,
        split_dma: bool,
        shared_fn: &mut Option<impl FnOnce() -> Result<S>>,
        shared_out: &mut Option<S>,
    ) -> Result<SplitDmaWait> {
        let status = unsafe {
            match history {
                Some(history) => {
                    mistralrs_v100_dsv41_expert_cache_assign_gap(args, history, stream.cu_stream())
                }
                None => mistralrs_v100_dsv41_expert_cache_assign(args, stream.cu_stream()),
            }
        };
        if status != 0 {
            candle_core::bail!("device expert assignment failed with CUDA status {status}");
        }
        let spans = if let Some(async_dma) = &self.dma.async_dma {
            let mut work_host = async_dma.work_host.lock().expect("decode DMA work buffer");
            stream.context().bind_to_thread().map_err(Error::wrap)?;
            let dst = work_host.as_mut_ptr().map_err(Error::wrap)?;
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    dst as *mut c_void,
                    args.work as sys::CUdeviceptr,
                    (1 + 2 * MAX_ROUTES) * size_of::<u32>(),
                    stream.cu_stream(),
                )
            }
            .result()
            .map_err(Error::wrap)?;
            if split_dma {
                unsafe {
                    driver::event::record(async_dma.work_ready.cu_event(), stream.cu_stream())
                }
                .map_err(Error::wrap)?;
                if let Some(f) = shared_fn.take() {
                    *shared_out = Some(f()?);
                }
                async_dma.work_ready.synchronize().map_err(Error::wrap)?;
            } else {
                stream.synchronize().map_err(Error::wrap)?;
            }
            let work = work_host.as_slice().map_err(Error::wrap)?;
            assigned_copy_spans(work, args.routes as usize, cache.experts, self.slots)
                .ok_or_else(|| Error::msg("invalid GPU expert fill descriptors"))?
        } else {
            let work = self.work.to_vec1::<u32>()?;
            assigned_copy_spans(&work, args.routes as usize, cache.experts, self.slots)
                .ok_or_else(|| Error::msg("invalid GPU expert fill descriptors"))?
        };
        let [gate, up, down] = cache.bank.each_ref().map(device_ptr::<u8>);
        let bank = [gate?, up?, down?];
        let mut wait = SplitDmaWait::default();
        let (fills, copies, bytes) = match &cache.host {
            HostBacking::Pinned(host) => {
                let [gate, up, down] = host.each_ref().map(|plane| plane.host_ptr());
                let host = [gate?, up?, down?];
                if split_dma {
                    if let Some(async_dma) = &self.dma.async_dma {
                        if spans.is_empty() {
                            (0, 0, 0)
                        } else {
                            let gu = prefill::enqueue_host_spans_on_stream(
                                host,
                                bank,
                                cache.expert_bytes,
                                0..2,
                                &spans,
                                async_dma.stream,
                            )?;
                            unsafe {
                                driver::event::record(
                                    async_dma.gate_up_ready.cu_event(),
                                    async_dma.stream,
                                )
                            }
                            .map_err(Error::wrap)?;
                            let dn = prefill::enqueue_host_spans_on_stream(
                                host,
                                bank,
                                cache.expert_bytes,
                                2..3,
                                &spans,
                                async_dma.stream,
                            )?;
                            unsafe {
                                driver::event::record(
                                    async_dma.down_ready.cu_event(),
                                    async_dma.stream,
                                )
                            }
                            .map_err(Error::wrap)?;
                            wait = SplitDmaWait {
                                gate_up: true,
                                down: true,
                            };
                            (
                                gu.cold_experts,
                                gu.h2d_copies + dn.h2d_copies,
                                gu.h2d_bytes + dn.h2d_bytes,
                            )
                        }
                    } else {
                        let stats = prefill::enqueue_host_spans(
                            prefill::HostCopyPlanes {
                                host,
                                bank,
                                expert_bytes: cache.expert_bytes,
                                stream,
                            },
                            &spans,
                        )?;
                        (stats.cold_experts, stats.h2d_copies, stats.h2d_bytes)
                    }
                } else {
                    let stats = prefill::enqueue_host_spans(
                        prefill::HostCopyPlanes {
                            host,
                            bank,
                            expert_bytes: cache.expert_bytes,
                            stream,
                        },
                        &spans,
                    )?;
                    (stats.cold_experts, stats.h2d_copies, stats.h2d_bytes)
                }
            }
            HostBacking::Mapped { .. } => {
                let stats = cache.host.submit_mapped(
                    bank.map(Some),
                    self.slots,
                    &spans,
                    stream.cu_stream(),
                    false,
                )?;
                (stats.fills, stats.copies, stats.bytes)
            }
        };
        self.dma.steps.fetch_add(1, Ordering::Relaxed);
        self.dma.fills.fetch_add(fills, Ordering::Relaxed);
        self.dma.copies.fetch_add(copies, Ordering::Relaxed);
        self.dma.bytes.fetch_add(bytes, Ordering::Relaxed);
        DMA_REPORTED.call_once(|| {
            tracing::info!(
                transport = self.dma_transport(),
                min_rows = if self.mapped_host { 1 } else { *DMA_ROWS.start() },
                max_rows = if self.mapped_host { MAX_ROUTES / DMA_TOPK } else { *DMA_ROWS.end() },
                topk = DMA_TOPK,
                expert_plane_bytes = ?cache.expert_bytes,
                descriptor_bytes_per_step = self.work.elem_count() * size_of::<u32>(),
                "DeepSeek-V4.1 fill-only decode DMA enabled"
            );
        });
        Ok(wait)
    }
}

#[cfg(test)]
mod allocation_tests {
    use super::storage_bytes;

    #[test]
    fn storage_accounts_for_banks_and_every_cache_state_tensor() {
        let planes = [655_360, 655_360, 624_640];
        let banks = 60 * 1_935_360;
        let metadata = 2048 + 240 + 480 + 32 + 388;
        assert_eq!(storage_bytes(512, 60, planes), Some(banks + metadata));
        assert_eq!(
            storage_bytes(512, 61, planes),
            Some(banks + metadata + 1_935_372)
        );
    }

    #[test]
    fn storage_rejects_overflow_in_planes_banks_and_metadata() {
        assert!(storage_bytes(512, 60, [usize::MAX, 1, 1]).is_none());
        assert!(storage_bytes(512, usize::MAX, [1, 1, 1]).is_none());
        assert!(storage_bytes(usize::MAX, 60, [1, 1, 1]).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    const EXPERTS: usize = 384;
    const PLANE_BYTES: [usize; 3] = [16, 16, 32];
    const BATCHES: usize = 96;
    const SLOT_COUNTS: [usize; 5] = [48, 64, 288, 320, 384];
    const ROUTE_COUNTS: [usize; 4] = [48, 6, 1, 9];

    struct Serial {
        expert_slot: Vec<u32>,
        slot_expert: Vec<u32>,
        age: Vec<i64>,
        counters: Vec<i64>,
        work: Vec<u32>,
        mapped: Vec<u32>,
        host: Vec<Vec<u8>>,
        banks: Vec<Vec<u8>>,
    }

    impl Serial {
        fn new(slots: usize) -> Self {
            let host: Vec<Vec<u8>> = PLANE_BYTES
                .iter()
                .enumerate()
                .map(|(plane, &bytes)| {
                    (0..EXPERTS * bytes)
                        .map(|i| (i * 29 + (i >> 8) * 13 + plane * 53) as u8)
                        .collect()
                })
                .collect();
            let banks = host
                .iter()
                .zip(PLANE_BYTES)
                .map(|(data, bytes)| data[..slots * bytes].to_vec())
                .collect();
            Self {
                expert_slot: (0..EXPERTS)
                    .map(|e| if e < slots { e as u32 } else { MISSING })
                    .collect(),
                slot_expert: (0..slots as u32).collect(),
                age: vec![0; slots],
                counters: vec![0; COUNTERS],
                work: vec![0; 1 + 2 * MAX_ROUTES],
                mapped: vec![0; MAX_ROUTES],
                host,
                banks,
            }
        }

        fn step(&mut self, ids: &[u32]) {
            let mut protected = vec![false; self.age.len()];
            for &expert in ids {
                let slot = self.expert_slot[expert as usize];
                if slot != MISSING {
                    protected[slot as usize] = true;
                }
            }
            let now = self.counters[0] + 1;
            let mut fills = 0;
            for (i, &expert) in ids.iter().enumerate() {
                let mut slot = self.expert_slot[expert as usize];
                if slot == MISSING {
                    let mut oldest = i64::MAX;
                    for (candidate, (&age, &is_protected)) in
                        self.age.iter().zip(&protected).enumerate()
                    {
                        if !is_protected && age < oldest {
                            oldest = age;
                            slot = candidate as u32;
                        }
                    }
                    assert_ne!(slot, MISSING);
                    let previous = self.slot_expert[slot as usize];
                    if previous != MISSING {
                        self.expert_slot[previous as usize] = MISSING;
                    }
                    self.slot_expert[slot as usize] = expert;
                    self.expert_slot[expert as usize] = slot;
                    protected[slot as usize] = true;
                    self.work[1 + 2 * fills] = expert;
                    self.work[2 + 2 * fills] = slot;
                    fills += 1;
                    for (plane, bytes) in PLANE_BYTES.into_iter().enumerate() {
                        self.banks[plane][slot as usize * bytes..(slot as usize + 1) * bytes]
                            .copy_from_slice(
                                &self.host[plane]
                                    [expert as usize * bytes..(expert as usize + 1) * bytes],
                            );
                    }
                }
                self.age[slot as usize] = now;
                self.mapped[i] = slot;
            }
            self.work[0] = fills as u32;
            self.counters[0] = now;
            self.counters[COUNTER_ROUTES] += ids.len() as i64;
            self.counters[COUNTER_FILLS] += fills as i64;
            self.counters[COUNTER_BYTES] += (fills * PLANE_BYTES.iter().sum::<usize>()) as i64;
        }
    }

    struct DeviceState {
        expert_slot: Tensor,
        slot_expert: Tensor,
        age: Tensor,
        counters: Tensor,
        work: Tensor,
        mapped: Tensor,
        host: Vec<Tensor>,
        banks: Vec<Tensor>,
    }

    impl DeviceState {
        fn new(serial: &Serial, device: &Device) -> Result<Self> {
            Ok(Self {
                expert_slot: Tensor::from_slice(
                    &serial.expert_slot,
                    serial.expert_slot.len(),
                    device,
                )?,
                slot_expert: Tensor::from_slice(
                    &serial.slot_expert,
                    serial.slot_expert.len(),
                    device,
                )?,
                age: Tensor::from_slice(&serial.age, serial.age.len(), device)?,
                counters: Tensor::from_slice(&serial.counters, serial.counters.len(), device)?,
                work: Tensor::from_slice(&serial.work, serial.work.len(), device)?,
                mapped: Tensor::from_slice(&serial.mapped, serial.mapped.len(), device)?,
                host: serial
                    .host
                    .iter()
                    .map(|data| Tensor::from_slice(data, data.len(), device))
                    .collect::<Result<_>>()?,
                banks: serial
                    .banks
                    .iter()
                    .map(|data| Tensor::from_slice(data, data.len(), device))
                    .collect::<Result<_>>()?,
            })
        }

        fn step(&self, ids: &[u32]) -> Result<()> {
            let device = self.mapped.device();
            let route_ids = Tensor::from_slice(ids, ids.len(), device)?;
            let args = Args {
                ids: device_ptr::<u32>(&route_ids)? as *const u32,
                mapped: device_ptr::<u32>(&self.mapped)? as *mut u32,
                expert_slot: device_ptr::<u32>(&self.expert_slot)? as *mut u32,
                slot_expert: device_ptr::<u32>(&self.slot_expert)? as *mut u32,
                age: device_ptr::<i64>(&self.age)? as *mut u64,
                counters: device_ptr::<i64>(&self.counters)? as *mut u64,
                work: device_ptr::<u32>(&self.work)? as *mut u32,
                host: [
                    device_ptr::<u8>(&self.host[0])? as *const u8,
                    device_ptr::<u8>(&self.host[1])? as *const u8,
                    device_ptr::<u8>(&self.host[2])? as *const u8,
                ],
                bank: [
                    device_ptr::<u8>(&self.banks[0])? as *mut u8,
                    device_ptr::<u8>(&self.banks[1])? as *mut u8,
                    device_ptr::<u8>(&self.banks[2])? as *mut u8,
                ],
                gate_bytes: PLANE_BYTES[0] as u64,
                down_bytes: PLANE_BYTES[2] as u64,
                routes: ids.len() as i32,
                experts: EXPERTS as i32,
                slots: self.age.elem_count() as i32,
            };
            let stream = device.as_cuda_device()?.cuda_stream();
            assert_eq!(
                unsafe { mistralrs_v100_dsv41_expert_cache(&args, stream.cu_stream()) },
                0
            );
            Ok(())
        }

        fn check(&self, expected: &Serial) -> Result<()> {
            assert_eq!(self.expert_slot.to_vec1::<u32>()?, expected.expert_slot);
            assert_eq!(self.slot_expert.to_vec1::<u32>()?, expected.slot_expert);
            assert_eq!(self.age.to_vec1::<i64>()?, expected.age);
            assert_eq!(self.counters.to_vec1::<i64>()?, expected.counters);
            assert_eq!(self.work.to_vec1::<u32>()?, expected.work);
            assert_eq!(self.mapped.to_vec1::<u32>()?, expected.mapped);
            for (actual, expected) in self.banks.iter().zip(&expected.banks) {
                assert_eq!(actual.to_vec1::<u8>()?, *expected);
            }
            Ok(())
        }
    }

    #[test]
    fn assignment_preserves_serial_lru_and_plane_bytes() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for slots in SLOT_COUNTS {
            let mut expected = Serial::new(slots);
            let actual = DeviceState::new(&expected, &device)?;
            for phase in 0..BATCHES {
                let routes = ROUTE_COUNTS[phase % ROUTE_COUNTS.len()];
                let ids: Vec<u32> = (0..routes)
                    .map(|i| match phase % ROUTE_COUNTS.len() {
                        0 => (phase + i * 7) % slots,
                        1 => (phase * 37 + i * 7) % EXPERTS,
                        2 => (slots + phase * routes + i) % EXPERTS,
                        _ => (phase * 17 + (i / 3) * 7) % EXPERTS,
                    } as u32)
                    .collect();
                expected.step(&ids);
                actual.step(&ids)?;
                actual.check(&expected)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a selected V100 and no other GPU work"]
    fn dma_fill_matches_mapped_fill_for_quantized_planes_and_multirow_routes() -> Result<()> {
        use candle_core::cuda::cudarc::driver::PinnedHostSlice;

        const SLOTS: usize = 60;
        const TILE_ROWS: usize = 32;
        const QUANT_BLOCK_BYTES: [usize; 4] = [56, 66, 74, 176];
        const ROW_COUNTS: [usize; 3] = [2, 4, 6];
        const PHASES: usize = 6;
        const PIN_FLAGS: u32 = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        let device = Device::new_cuda(0)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        let context = stream.context();
        for (case, block_bytes) in QUANT_BLOCK_BYTES.into_iter().enumerate() {
            let gate_bytes = block_bytes * TILE_ROWS;
            let down_bytes = QUANT_BLOCK_BYTES[case.saturating_sub(1)] * TILE_ROWS;
            let planes = [gate_bytes, gate_bytes, down_bytes];
            let mut initial = Serial::new(SLOTS);
            initial.host = planes
                .iter()
                .enumerate()
                .map(|(plane, &bytes)| {
                    (0..EXPERTS * bytes)
                        .map(|i| (i * 29 + i / 137 + plane * 53) as u8)
                        .collect()
                })
                .collect();
            initial.banks = initial
                .host
                .iter()
                .zip(planes)
                .map(|(host, bytes)| host[..SLOTS * bytes].to_vec())
                .collect();
            let mut pinned: Vec<PinnedHostSlice<u8>> = Vec::with_capacity(planes.len());
            for host in &initial.host {
                let mut plane =
                    unsafe { context.alloc_pinned_with_flags::<u8>(host.len(), PIN_FLAGS) }
                        .map_err(Error::wrap)?;
                plane
                    .as_mut_slice()
                    .map_err(Error::wrap)?
                    .copy_from_slice(host);
                pinned.push(plane);
            }
            let host = [
                pinned[0].as_ptr().map_err(Error::wrap)?,
                pinned[1].as_ptr().map_err(Error::wrap)?,
                pinned[2].as_ptr().map_err(Error::wrap)?,
            ];
            let mut mapped_host = [0u64; 3];
            for plane in 0..host.len() {
                unsafe {
                    sys::cuMemHostGetDevicePointer_v2(
                        &mut mapped_host[plane],
                        host[plane] as *mut c_void,
                        0,
                    )
                }
                .result()
                .map_err(Error::wrap)?;
            }
            let legacy = DeviceState::new(&initial, &device)?;
            let dma = DeviceState::new(&initial, &device)?;
            let mut total_bytes = 0;
            for rows in ROW_COUNTS {
                for phase in 0..PHASES {
                    let ids = (0..rows * DMA_TOPK)
                        .map(|route| match phase {
                            0 => route % DMA_TOPK,
                            1 | 2 => 60 + (route / 2) % 36,
                            3 if route % 2 == 0 => 60 + (route / 2) % 36,
                            3 => 180 + (route / 2) % 36,
                            4 => EXPERTS - 1 - route,
                            _ => 120 + route % DMA_TOPK,
                        } as u32)
                        .collect::<Vec<_>>();
                    let ids = Tensor::from_vec(ids, (rows, DMA_TOPK), &device)?;
                    for (state, use_dma) in [(&legacy, false), (&dma, true)] {
                        let args = Args {
                            ids: device_ptr::<u32>(&ids)? as *const u32,
                            mapped: device_ptr::<u32>(&state.mapped)? as *mut u32,
                            expert_slot: device_ptr::<u32>(&state.expert_slot)? as *mut u32,
                            slot_expert: device_ptr::<u32>(&state.slot_expert)? as *mut u32,
                            age: device_ptr::<i64>(&state.age)? as *mut u64,
                            counters: device_ptr::<i64>(&state.counters)? as *mut u64,
                            work: device_ptr::<u32>(&state.work)? as *mut u32,
                            host: mapped_host.map(|ptr| ptr as *const u8),
                            bank: [
                                device_ptr::<u8>(&state.banks[0])? as *mut u8,
                                device_ptr::<u8>(&state.banks[1])? as *mut u8,
                                device_ptr::<u8>(&state.banks[2])? as *mut u8,
                            ],
                            gate_bytes: gate_bytes as u64,
                            down_bytes: down_bytes as u64,
                            routes: ids.elem_count() as i32,
                            experts: EXPERTS as i32,
                            slots: SLOTS as i32,
                        };
                        if use_dma {
                            assert_eq!(
                                unsafe {
                                    mistralrs_v100_dsv41_expert_cache_assign(
                                        &args,
                                        stream.cu_stream(),
                                    )
                                },
                                0
                            );
                            let work = state.work.to_vec1::<u32>()?;
                            let spans =
                                assigned_copy_spans(&work, ids.elem_count(), EXPERTS, SLOTS)
                                    .unwrap();
                            let stats = prefill::enqueue_host_spans(
                                prefill::HostCopyPlanes {
                                    host,
                                    bank: [
                                        device_ptr::<u8>(&state.banks[0])?,
                                        device_ptr::<u8>(&state.banks[1])?,
                                        device_ptr::<u8>(&state.banks[2])?,
                                    ],
                                    expert_bytes: planes,
                                    stream: &stream,
                                },
                                &spans,
                            )?;
                            assert_eq!(stats.h2d_copies, 3 * spans.len() as u64);
                            assert_eq!(
                                stats.h2d_bytes,
                                work[0] as u64 * planes.iter().sum::<usize>() as u64
                            );
                            total_bytes += stats.h2d_bytes;
                        } else {
                            assert_eq!(
                                unsafe {
                                    mistralrs_v100_dsv41_expert_cache(&args, stream.cu_stream())
                                },
                                0
                            );
                        }
                    }
                    for (old, new) in [
                        (&legacy.expert_slot, &dma.expert_slot),
                        (&legacy.slot_expert, &dma.slot_expert),
                        (&legacy.work, &dma.work),
                        (&legacy.mapped, &dma.mapped),
                    ] {
                        assert_eq!(old.to_vec1::<u32>()?, new.to_vec1::<u32>()?);
                    }
                    assert_eq!(legacy.age.to_vec1::<i64>()?, dma.age.to_vec1::<i64>()?);
                    assert_eq!(
                        legacy.counters.to_vec1::<i64>()?,
                        dma.counters.to_vec1::<i64>()?
                    );
                    for (old, new) in legacy.banks.iter().zip(&dma.banks) {
                        assert_eq!(old.to_vec1::<u8>()?, new.to_vec1::<u8>()?);
                    }
                }
            }
            assert_eq!(
                dma.counters.to_vec1::<i64>()?[COUNTER_BYTES] as u64,
                total_bytes
            );
        }
        Ok(())
    }
}
