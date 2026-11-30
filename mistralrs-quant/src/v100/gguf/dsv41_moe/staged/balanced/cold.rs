use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, MutexGuard,
    },
};

use candle_core::{
    cuda::cudarc::driver::{result as driver, sys, CudaEvent, CudaStream},
    DType, Error, Result, Tensor,
};

use super::super::{device::MISSING, hot_cold_routes, GroupedBatch, HotWindow};
use super::{BalancedGateUp, BalancedStagedExperts, CacheState, HostPrefillLease, Phase};
use crate::v100::{device_ptr, gguf::host_experts::HostPlane};

const EMPTY_SLOT: usize = usize::MAX;
const MIN_ALLOCATION_BYTES: usize = 1;
const MIN_DEPTH: usize = 1;
const MAX_DEPTH: usize = 2;

#[derive(Clone, Copy, Debug, Default)]
pub struct ColdRingStats {
    pub depth: usize,
    pub device_bytes: usize,
    pub layers: u64,
    pub cold_experts: u64,
    pub h2d_bytes: u64,
    pub h2d_copies: u64,
}

struct Lease<'a> {
    parent: &'a BalancedStagedExperts,
    state: Option<MutexGuard<'a, CacheState>>,
    residency: Vec<u32>,
    cold: Vec<u32>,
    cold_slots: Vec<u32>,
    query_rows: Option<usize>,
}

struct Entry<'a> {
    layer: usize,
    lease: Option<Lease<'a>>,
    queued: bool,
    taken: bool,
    copy_index: Option<usize>,
}

struct Source {
    _host: [HostPlane; 3],
    _banks: [Tensor; 3],
    host_ptrs: [*const u8; 3],
    expert_bytes: [usize; 3],
}

struct Slot {
    planes: [Tensor; 3],
    ptrs: [u64; 3],
    gate_ready: CudaEvent,
    down_ready: CudaEvent,
    consumed: CudaEvent,
    generation: AtomicUsize,
    released: AtomicBool,
}

struct Resources {
    slots: Vec<Slot>,
    sources: Vec<Source>,
    _allocated: CudaEvent,
}

struct Pool {
    compute: Arc<CudaStream>,
    copy: sys::CUstream,
    resources: Option<Resources>,
    drained: AtomicBool,
}

impl Pool {
    fn resources(&self) -> &Resources {
        self.resources.as_ref().unwrap()
    }

    fn slot(&self, index: usize) -> &Slot {
        &self.resources().slots[index]
    }

    fn finish(&self) -> Result<()> {
        if self.drained.load(Ordering::Acquire) {
            return Ok(());
        }
        let copied = self
            .compute
            .context()
            .bind_to_thread()
            .and_then(|()| unsafe { driver::stream::synchronize(self.copy) });
        let computed = self.compute.synchronize();
        copied.map_err(Error::wrap)?;
        computed.map_err(Error::wrap)?;
        self.drained.store(true, Ordering::Release);
        Ok(())
    }

    fn check(&self, slot: usize, generation: usize) -> Result<()> {
        if self.slot(slot).generation.load(Ordering::Acquire) != generation {
            candle_core::bail!("cold ring layer generation changed while in use");
        }
        Ok(())
    }

    fn enqueue(&self, index: usize, lease: &Lease<'_>) -> Result<ColdRingStats> {
        let slot_index = index % self.resources().slots.len();
        let slot = self.slot(slot_index);
        self.compute
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        if slot.generation.load(Ordering::Acquire) != EMPTY_SLOT {
            if !slot.released.load(Ordering::Acquire) {
                candle_core::bail!("cold ring slot still has a consumer");
            }
            unsafe {
                driver::stream::wait_event(
                    self.copy,
                    slot.consumed.cu_event(),
                    sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                )
            }
            .map_err(Error::wrap)?;
        }
        self.drained.store(false, Ordering::Release);
        slot.generation.store(index, Ordering::Release);
        slot.released.store(false, Ordering::Release);
        let source = &self.resources().sources[index];
        let mut stats = ColdRingStats {
            layers: 1,
            cold_experts: lease.cold.len() as u64,
            ..Default::default()
        };
        for plane in 0..source.expert_bytes.len() {
            let expert_bytes = source.expert_bytes[plane];
            let mut at = 0;
            while at < lease.cold.len() {
                let first = at;
                let expert = lease.cold[first] as usize;
                at += 1;
                while at < lease.cold.len() && lease.cold[at] as usize == expert + at - first {
                    at += 1;
                }
                let bytes = (at - first) * expert_bytes;
                let src = unsafe { source.host_ptrs[plane].add(expert * expert_bytes) };
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        slot.ptrs[plane] + (first * expert_bytes) as u64,
                        src as *const c_void,
                        bytes,
                        self.copy,
                    )
                }
                .result()
                .map_err(Error::wrap)?;
                stats.h2d_bytes += bytes as u64;
                stats.h2d_copies += 1;
            }
            if plane == 1 {
                unsafe { driver::event::record(slot.gate_ready.cu_event(), self.copy) }
                    .map_err(Error::wrap)?;
            }
        }
        unsafe { driver::event::record(slot.down_ready.cu_event(), self.copy) }
            .map_err(Error::wrap)?;
        Ok(stats)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if let Err(error) = self.finish() {
            tracing::error!("cold ring completion failed: {error}");
            if let Some(resources) = self.resources.take() {
                std::mem::forget(resources);
            }
        }
        if let Err(error) = self
            .compute
            .context()
            .bind_to_thread()
            .and_then(|()| unsafe { driver::stream::destroy(self.copy) })
        {
            tracing::error!("cold ring stream teardown failed: {error}");
        }
    }
}

pub struct ColdRing<'a> {
    pool: Option<Arc<Pool>>,
    entries: Vec<Entry<'a>>,
    queue: Vec<usize>,
    next: usize,
    stats: ColdRingStats,
}

impl<'a> ColdRing<'a> {
    /// The encoded-buffer upper bound when every expert is cold, excluding activation and allocator overhead.
    pub fn planned_device_bytes(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts)>,
        depth: usize,
    ) -> Result<usize> {
        Self::planned_prefill_bytes(
            layers
                .into_iter()
                .map(|(layer, parent)| (layer, parent, None)),
            depth,
        )
    }

    pub fn planned_device_bytes_for_prefill(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts, usize)>,
        depth: usize,
    ) -> Result<usize> {
        Self::planned_prefill_bytes(
            layers
                .into_iter()
                .map(|(layer, parent, rows)| (layer, parent, Some(rows))),
            depth,
        )
    }

    fn planned_prefill_bytes(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts, Option<usize>)>,
        depth: usize,
    ) -> Result<usize> {
        if !(MIN_DEPTH..=MAX_DEPTH).contains(&depth) {
            candle_core::bail!("cold ring depth must be 1 or 2");
        }
        let mut capacity = [MIN_ALLOCATION_BYTES; 3];
        let mut any = false;
        for (_, parent, query_rows) in layers {
            if query_rows == Some(0) {
                candle_core::bail!("cold ring prefill query rows must be nonzero");
            }
            if query_rows.is_some_and(|rows| rows <= super::DECODE_TOKENS) {
                continue;
            }
            let Some(cache) = &parent.cache else { continue };
            any = true;
            for (plane, cap) in capacity.iter_mut().enumerate() {
                *cap = (*cap).max(cache.experts * cache.expert_bytes[plane]);
            }
        }
        Ok(if any {
            capacity.iter().sum::<usize>() * depth
        } else {
            0
        })
    }

    pub fn new(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts)>,
        depth: usize,
    ) -> Result<Self> {
        Self::new_prefill(
            layers
                .into_iter()
                .map(|(layer, parent)| (layer, parent, None)),
            depth,
        )
    }

    pub fn new_for_prefill(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts, usize)>,
        depth: usize,
    ) -> Result<Self> {
        Self::new_prefill(
            layers
                .into_iter()
                .map(|(layer, parent, rows)| (layer, parent, Some(rows))),
            depth,
        )
    }

    fn new_prefill(
        layers: impl IntoIterator<Item = (usize, &'a BalancedStagedExperts, Option<usize>)>,
        depth: usize,
    ) -> Result<Self> {
        if !(MIN_DEPTH..=MAX_DEPTH).contains(&depth) {
            candle_core::bail!("cold ring depth must be 1 or 2");
        }
        let mut entries = Vec::new();
        let mut queue = Vec::new();
        let mut sources = Vec::new();
        let mut capacity = [MIN_ALLOCATION_BYTES; 3];
        for (layer, parent, query_rows) in layers {
            if query_rows == Some(0) {
                candle_core::bail!("cold ring prefill query rows must be nonzero");
            }
            let Some(cache) = &parent.cache else { continue };
            if entries
                .last()
                .is_some_and(|entry: &Entry<'_>| entry.layer >= layer)
            {
                candle_core::bail!("cold ring layers must be strictly increasing");
            }
            let state = cache.state.lock().expect("cold ring expert cache");
            let residency = cache.device_cache.as_ref().unwrap().residency()?;
            let selected = query_rows.is_some_and(|rows| rows <= super::DECODE_TOKENS);
            let (cold, cold_slots, copy_index) = if selected {
                (Vec::new(), Vec::new(), None)
            } else {
                let cold = residency
                    .iter()
                    .enumerate()
                    .filter_map(|(expert, &slot)| (slot == MISSING).then_some(expert as u32))
                    .collect::<Vec<_>>();
                let mut cold_slots = vec![MISSING; residency.len()];
                for (slot, &expert) in cold.iter().enumerate() {
                    cold_slots[expert as usize] = slot as u32;
                }
                for (plane, cap) in capacity.iter_mut().enumerate() {
                    *cap = (*cap).max(cold.len() * cache.expert_bytes[plane]);
                }
                sources.push(Source {
                    _host: cache.host.pinned()?.clone(),
                    _banks: cache.bank.clone(),
                    host_ptrs: [
                        cache.host.pinned()?[0].host_ptr()?,
                        cache.host.pinned()?[1].host_ptr()?,
                        cache.host.pinned()?[2].host_ptr()?,
                    ],
                    expert_bytes: cache.expert_bytes,
                });
                let ordinal = queue.len();
                queue.push(entries.len());
                (cold, cold_slots, Some(ordinal))
            };
            entries.push(Entry {
                layer,
                lease: Some(Lease {
                    parent,
                    state: Some(state),
                    residency,
                    cold,
                    cold_slots,
                    query_rows,
                }),
                queued: selected,
                taken: false,
                copy_index,
            });
        }
        let mut stats = ColdRingStats {
            depth,
            ..Default::default()
        };
        if queue.is_empty() {
            return Ok(Self {
                pool: None,
                entries,
                queue,
                next: 0,
                stats,
            });
        }
        stats.device_bytes = capacity.iter().sum::<usize>() * depth;
        let device = entries[0]
            .lease
            .as_ref()
            .unwrap()
            .parent
            .cache
            .as_ref()
            .unwrap()
            .bank[0]
            .device();
        let compute = device.as_cuda_device()?.cuda_stream();
        crate::v100::gguf::uncaptured(&compute)?;
        let mut slots = Vec::with_capacity(depth);
        for _ in 0..depth {
            let [g, u, d] =
                capacity.map(|bytes| unsafe { Tensor::empty(bytes, DType::U8, device) });
            let planes = [g?, u?, d?];
            let [g, u, d] = planes.each_ref().map(device_ptr::<u8>);
            slots.push(Slot {
                planes,
                ptrs: [g?, u?, d?],
                gate_ready: compute.context().new_event(None).map_err(Error::wrap)?,
                down_ready: compute.context().new_event(None).map_err(Error::wrap)?,
                consumed: compute.context().new_event(None).map_err(Error::wrap)?,
                generation: AtomicUsize::new(EMPTY_SLOT),
                released: AtomicBool::new(false),
            });
        }
        let allocated = compute.record_event(None).map_err(Error::wrap)?;
        compute.context().bind_to_thread().map_err(Error::wrap)?;
        let copy =
            driver::stream::create(driver::stream::StreamKind::NonBlocking).map_err(Error::wrap)?;
        let pool = Arc::new(Pool {
            compute,
            copy,
            resources: Some(Resources {
                slots,
                sources,
                _allocated: allocated,
            }),
            drained: AtomicBool::new(false),
        });
        unsafe {
            driver::stream::wait_event(
                copy,
                pool.resources()._allocated.cu_event(),
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        }
        .map_err(Error::wrap)?;
        let mut ring = Self {
            pool: Some(pool),
            entries,
            queue,
            next: 0,
            stats,
        };
        ring.advance()?;
        Ok(ring)
    }

    pub fn take(&mut self, layer: usize) -> Result<Option<ColdLayer<'a>>> {
        let Some(index) = self.entries.iter().position(|entry| entry.layer == layer) else {
            return Ok(None);
        };
        let entry = &mut self.entries[index];
        if !entry.queued || entry.taken {
            candle_core::bail!("cold ring layer is not queued or was already taken");
        }
        let lease = entry.lease.take().unwrap();
        entry.taken = true;
        Ok(Some(ColdLayer {
            lease: Some(lease),
            source: match entry.copy_index {
                Some(ordinal) => ColdSource::Superset {
                    pool: self.pool.as_ref().unwrap().clone(),
                    slot: ordinal % self.stats.depth,
                    generation: ordinal,
                },
                None => ColdSource::Selected,
            },
            transferred: false,
        }))
    }

    pub fn advance(&mut self) -> Result<()> {
        let Some(pool) = &self.pool else {
            return Ok(());
        };
        while self.next < self.queue.len() {
            let slot = pool.slot(self.next % self.stats.depth);
            if slot.generation.load(Ordering::Acquire) != EMPTY_SLOT
                && !slot.released.load(Ordering::Acquire)
            {
                break;
            }
            let entry = &mut self.entries[self.queue[self.next]];
            let stats = pool.enqueue(self.next, entry.lease.as_ref().unwrap())?;
            self.stats.layers += stats.layers;
            self.stats.cold_experts += stats.cold_experts;
            self.stats.h2d_bytes += stats.h2d_bytes;
            self.stats.h2d_copies += stats.h2d_copies;
            entry.queued = true;
            self.next += 1;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        self.pool.as_ref().map_or(Ok(()), |pool| pool.finish())
    }

    pub fn stats(&self) -> ColdRingStats {
        self.stats
    }

    pub fn actual_device_bytes(&self) -> usize {
        self.stats.device_bytes
    }
}

impl Drop for ColdRing<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.finish() {
            tracing::error!("cold ring scope completion failed: {error}");
        }
    }
}

enum ColdSource {
    Superset {
        pool: Arc<Pool>,
        slot: usize,
        generation: usize,
    },
    Selected,
}

pub struct ColdLayer<'a> {
    lease: Option<Lease<'a>>,
    source: ColdSource,
    transferred: bool,
}

struct AliasPlan {
    hot: Vec<HotWindow>,
    cold: Vec<HotWindow>,
}

pub(super) struct ColdPhase {
    pool: Arc<Pool>,
    slot: usize,
    generation: usize,
    plan: AliasPlan,
    cold_count: usize,
    bytes: [usize; 3],
}

struct GateCall<'a> {
    x: &'a Tensor,
    weights: &'a Tensor,
    canonical: &'a Tensor,
    topk: usize,
}
struct DownCall<'a> {
    input: &'a Tensor,
    canonical: &'a Tensor,
}

impl<'a> ColdLayer<'a> {
    pub fn gate_up(
        mut self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<BalancedGateUp<'a>> {
        let lease = self.lease.as_ref().unwrap();
        let parent = lease.parent;
        if matches!(&self.source, ColdSource::Selected) {
            let call = parent.prefill_call(x, ids, weights)?;
            if lease.query_rows != Some(call.tokens) {
                candle_core::bail!("cold ring query rows differ from its prefill plan");
            }
            let mut lease = self.lease.take().unwrap();
            self.transferred = true;
            return parent.host_gate_up_prefill(
                call,
                HostPrefillLease {
                    state: lease.state.take().unwrap(),
                    residency: lease.residency,
                },
            );
        }
        let ColdSource::Superset {
            pool,
            slot,
            generation,
        } = &self.source
        else {
            unreachable!()
        };
        let (tokens, input) = x.dims2()?;
        let (rows, topk) = ids.dims2()?;
        if tokens <= super::DECODE_TOKENS
            || lease.query_rows.is_some_and(|rows| rows != tokens)
            || input != parent.input
            || rows != tokens
            || topk == 0
            || ids.dtype() != DType::U32
            || weights.dims() != ids.dims()
            || x.dtype() != DType::F16
        {
            candle_core::bail!(
                "cold ring requires nonempty eager prefill rows and canonical routes"
            );
        }
        let stream = x.device().as_cuda_device()?.cuda_stream();
        crate::v100::gguf::uncaptured(&stream)?;
        if stream.cu_stream() != pool.compute.cu_stream() {
            candle_core::bail!("cold ring compute stream differs from its weights");
        }
        pool.check(*slot, *generation)?;
        pool.drained.store(false, Ordering::Release);
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let cache = parent.cache.as_ref().unwrap();
        let slots = cache.bank[0].elem_count() / cache.expert_bytes[0];
        let hot = hot_cold_routes(&routes, &lease.residency, slots)
            .ok_or_else(|| Error::msg("cold ring route outside expert stack"))?
            .hot;
        let cold = if lease.cold.is_empty() {
            Vec::new()
        } else {
            hot_cold_routes(&routes, &lease.cold_slots, lease.cold.len())
                .ok_or_else(|| Error::msg("cold ring sparse mapping is invalid"))?
                .hot
        };
        let phase = ColdPhase {
            pool: pool.clone(),
            slot: *slot,
            generation: *generation,
            plan: AliasPlan { hot, cold },
            cold_count: lease.cold.len(),
            bytes: cache.expert_bytes,
        };
        let canonical =
            unsafe { Tensor::empty((tokens * topk, parent.local_inter), DType::F16, x.device())? };
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let call = GateCall {
            x,
            weights: &weights,
            canonical: &canonical,
            topk,
        };
        for window in &phase.plan.hot {
            phase.gate_batch(parent, window, false, &call)?;
        }
        pool.compute
            .wait(&pool.slot(*slot).gate_ready)
            .map_err(Error::wrap)?;
        for window in &phase.plan.cold {
            phase.gate_batch(parent, window, true, &call)?;
        }
        let activation = canonical.reshape((tokens, topk, parent.local_inter))?;
        let mut lease = self.lease.take().unwrap();
        self.transferred = true;
        Ok(BalancedGateUp {
            parent,
            activation,
            phase: Phase::Cold(phase),
            state: lease.state.take(),
            tokens,
            topk,
        })
    }
}

impl Drop for ColdLayer<'_> {
    fn drop(&mut self) {
        if !self.transferred {
            if let ColdSource::Superset { pool, .. } = &self.source {
                if let Err(error) = pool.finish() {
                    tracing::error!("unused cold layer completion failed: {error}");
                }
            }
        }
    }
}

impl ColdPhase {
    fn packed(
        &self,
        parent: &BalancedStagedExperts,
        window: &HotWindow,
        cold: bool,
    ) -> Result<[Tensor; 3]> {
        let banks = if cold {
            &self.pool.slot(self.slot).planes
        } else {
            &parent.cache.as_ref().unwrap().bank
        };
        let [g, u, d] = std::array::from_fn::<_, 3, _>(|plane| {
            banks[plane]
                .narrow(
                    0,
                    window.first * self.bytes[plane],
                    window.count * self.bytes[plane],
                )?
                .reshape((window.count, self.bytes[plane]))
        });
        Ok([g?, u?, d?])
    }

    fn gate_batch(
        &self,
        parent: &BalancedStagedExperts,
        window: &HotWindow,
        cold: bool,
        call: &GateCall<'_>,
    ) -> Result<()> {
        let GroupedBatch {
            routes, indices, ..
        } = &window.batch;
        let count = routes.len();
        let rows = Tensor::from_vec(
            routes
                .iter()
                .map(|r| r / call.topk as u32)
                .collect::<Vec<_>>(),
            count,
            call.x.device(),
        )?;
        let routes = Tensor::from_slice(routes, count, call.x.device())?;
        let ids = Tensor::from_slice(indices, (count, 1), call.x.device())?;
        let input = call
            .x
            .index_select(&rows, 0)?
            .reshape((count, 1, parent.input))?;
        let weights = call.weights.index_select(&routes, 0)?.reshape((count, 1))?;
        let packed = self.packed(parent, window, cold)?;
        let gate = parent.owners[0].device_prefill(&packed[0], &input, &ids)?;
        let up = parent.owners[1].device_prefill(&packed[1], &input, &ids)?;
        let act = super::super::super::swiglu_tail(&gate, &up, &weights)?
            .ok_or_else(|| Error::msg("unsupported cold ring SwiGLU"))?;
        super::super::super::scatter_grouped_routes(
            call.canonical,
            &act.reshape((count, parent.local_inter))?,
            &routes,
        )
    }

    fn down_batch(
        &self,
        parent: &BalancedStagedExperts,
        window: &HotWindow,
        cold: bool,
        call: &DownCall<'_>,
    ) -> Result<()> {
        let count = window.batch.routes.len();
        let routes = Tensor::from_slice(&window.batch.routes, count, call.input.device())?;
        let ids = Tensor::from_slice(&window.batch.indices, (count, 1), call.input.device())?;
        let input = call
            .input
            .index_select(&routes, 0)?
            .reshape((count, 1, parent.full_inter))?;
        let packed = self.packed(parent, window, cold)?;
        let down = parent.owners[2]
            .device_prefill(&packed[2], &input, &ids)?
            .reshape((count, parent.output))?;
        super::super::super::scatter_grouped_routes(call.canonical, &down, &routes)
    }

    pub(super) fn down(
        &self,
        parent: &BalancedStagedExperts,
        gathered: &Tensor,
        shared: Option<&Tensor>,
        tokens: usize,
        topk: usize,
    ) -> Result<Tensor> {
        self.pool.check(self.slot, self.generation)?;
        self.pool.drained.store(false, Ordering::Release);
        let canonical = unsafe {
            Tensor::empty(
                (tokens * topk, parent.output),
                DType::F16,
                gathered.device(),
            )?
        };
        let input = gathered.reshape((tokens * topk, parent.full_inter))?;
        let call = DownCall {
            input: &input,
            canonical: &canonical,
        };
        for window in &self.plan.hot {
            self.down_batch(parent, window, false, &call)?;
        }
        self.pool
            .compute
            .wait(&self.pool.slot(self.slot).down_ready)
            .map_err(Error::wrap)?;
        for window in &self.plan.cold {
            self.down_batch(parent, window, true, &call)?;
        }
        let out = super::super::super::route_sum(
            &canonical.reshape((tokens, topk, parent.output))?,
            shared,
        )?
        .ok_or_else(|| Error::msg("unsupported cold ring route sum"))?;
        let slot = self.pool.slot(self.slot);
        slot.consumed
            .record(&self.pool.compute)
            .map_err(Error::wrap)?;
        slot.released.store(true, Ordering::Release);
        Ok(out)
    }

    pub(super) fn compute_groups(&self) -> u64 {
        (self.plan.hot.len() + self.plan.cold.len()) as u64
    }
    pub(super) fn cold_experts(&self) -> u64 {
        self.cold_count as u64
    }
    pub(super) fn h2d_bytes(&self) -> u64 {
        (self.cold_count * self.bytes.iter().sum::<usize>()) as u64
    }
}

impl Drop for ColdPhase {
    fn drop(&mut self) {
        if !self.pool.slot(self.slot).released.load(Ordering::Acquire) {
            if let Err(error) = self.pool.finish() {
                tracing::error!("aborted cold consumer completion failed: {error}");
            }
        }
    }
}
