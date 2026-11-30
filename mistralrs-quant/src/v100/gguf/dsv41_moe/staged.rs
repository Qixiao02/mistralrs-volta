mod balanced;
mod device;
mod prefill;

pub use balanced::{BalancedGateUp, BalancedStagedExperts, ColdLayer, ColdRing, ColdRingStats};

use std::{
    ffi::c_void,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{cuda::cudarc::driver::sys, DType, Device, Error, Result, Tensor};
use half::f16;

use super::{aligned, Geometry, MoeArgs, VECTOR_BYTES};
use crate::{
    gguf::{archive::MappedExpertRows, expert_cache::ExpertCache, expert_copy::ExpertCopySpan},
    v100::{
        decode_chunk_tokens, device_ptr,
        gguf::{
            host_experts::{raw, HostPlane, Plane},
            iq::PackedGpu,
            runtime,
        },
    },
    QuantMethod,
};

const GROUPED_PREFILL_ENV: &str = "MISTRALRS_V100_DSV41_GROUPED_PREFILL";
const PREFILL_DMA_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_DMA";
const PREFILL_SINGLE_FENCE_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_SINGLE_FENCE";
const PREFILL_HOT_ALIAS_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_HOT_ALIAS";
const GROUPED_EXPERTS: usize = prefill::GROUP_EXPERTS;
const EARLY_COLD_GROUPS: usize = prefill::BUFFER_COUNT;
static HOT_ALIAS_REPORTED: AtomicBool = AtomicBool::new(false);

struct GroupedBatch {
    experts: Vec<u32>,
    routes: Vec<u32>,
    indices: Vec<u32>,
}

struct GroupedPlan {
    batches: Vec<GroupedBatch>,
    inverse: Vec<u32>,
}

struct HotWindow {
    first: usize,
    count: usize,
    batch: GroupedBatch,
}

struct HotColdPlan {
    hot: Vec<HotWindow>,
    cold: Vec<GroupedBatch>,
}

struct PrefillBatchCtx<'a> {
    x: &'a Tensor,
    weights: &'a Tensor,
    canonical: &'a Tensor,
    topk: usize,
    hidden: usize,
}

fn bank_slot_window(bank: &Tensor, bytes: usize, first: usize, count: usize) -> Result<Tensor> {
    bank.narrow(0, first * bytes, count * bytes)?
        .reshape((count, bytes))
}

fn hot_cold_routes(routes: &[u32], residency: &[u32], slots: usize) -> Option<HotColdPlan> {
    if routes.len() > u32::MAX as usize || slots == 0 {
        return None;
    }
    let mut by_expert = vec![Vec::new(); residency.len()];
    for (route, &expert) in routes.iter().enumerate() {
        by_expert.get_mut(expert as usize)?.push(route as u32);
    }
    let mut hot: Vec<_> = (0..slots)
        .step_by(GROUPED_EXPERTS)
        .map(|first| HotWindow {
            first,
            count: GROUPED_EXPERTS.min(slots - first),
            batch: GroupedBatch {
                experts: Vec::new(),
                routes: Vec::new(),
                indices: Vec::new(),
            },
        })
        .collect();
    let mut cold_experts = Vec::new();
    for (expert, rows) in by_expert
        .iter()
        .enumerate()
        .filter(|(_, rows)| !rows.is_empty())
    {
        let slot = residency[expert];
        if slot == device::MISSING {
            cold_experts.push(expert as u32);
        } else {
            let slot = slot as usize;
            if slot >= slots {
                return None;
            }
            let window = &mut hot[slot / GROUPED_EXPERTS];
            window.batch.experts.push(expert as u32);
            window.batch.routes.extend_from_slice(rows);
            window.batch.indices.extend(std::iter::repeat_n(
                (slot - window.first) as u32,
                rows.len(),
            ));
        }
    }
    hot.retain(|window| !window.batch.routes.is_empty());
    let cold = cold_experts
        .chunks(GROUPED_EXPERTS)
        .map(|experts| {
            let mut batch = GroupedBatch {
                experts: experts.to_vec(),
                routes: Vec::new(),
                indices: Vec::new(),
            };
            for (index, &expert) in experts.iter().enumerate() {
                let rows = &by_expert[expert as usize];
                batch.routes.extend_from_slice(rows);
                batch
                    .indices
                    .extend(std::iter::repeat_n(index as u32, rows.len()));
            }
            batch
        })
        .collect();
    Some(HotColdPlan { hot, cold })
}

fn grouped_routes(routes: &[u32], residency: &[u32]) -> Option<GroupedPlan> {
    if routes.len() > u32::MAX as usize {
        return None;
    }
    let mut by_expert = vec![Vec::new(); residency.len()];
    for (route, &expert) in routes.iter().enumerate() {
        by_expert.get_mut(expert as usize)?.push(route as u32);
    }
    let mut selected: Vec<_> = by_expert
        .iter()
        .enumerate()
        .filter(|(_, rows)| !rows.is_empty())
        .map(|(expert, _)| expert as u32)
        .collect();
    selected.sort_by_key(|&expert| (residency[expert as usize] == device::MISSING, expert));
    let mut inverse = vec![0; routes.len()];
    let mut cursor = 0;
    let mut batches = Vec::with_capacity(selected.len().div_ceil(GROUPED_EXPERTS));
    for experts in selected.chunks(GROUPED_EXPERTS) {
        let mut batch = GroupedBatch {
            experts: experts.to_vec(),
            routes: Vec::new(),
            indices: Vec::new(),
        };
        for (index, &expert) in experts.iter().enumerate() {
            for &route in &by_expert[expert as usize] {
                inverse[route as usize] = cursor as u32;
                cursor += 1;
                batch.routes.push(route);
                batch.indices.push(index as u32);
            }
        }
        batches.push(batch);
    }
    Some(GroupedPlan { batches, inverse })
}

fn staged_chunk_tokens(
    tokens: usize,
    device_cache: bool,
    supported: impl Fn(usize) -> bool,
) -> Option<usize> {
    let rows = if device_cache {
        tokens.min(crate::v100::DECODE_CHUNK_MAX_ROWS)
    } else {
        tokens
    };
    decode_chunk_tokens(rows, supported)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertCacheStats {
    pub routes: u64,
    pub fills: u64,
    pub bytes: u64,
    pub grouped_calls: u64,
    pub grouped_batches: u64,
    pub dma_groups: u64,
    pub dma_cold_experts: u64,
    pub dma_h2d_bytes: u64,
    pub dma_d2d_bytes: u64,
}

struct CacheState {
    slots: ExpertCache,
    stats: ExpertCacheStats,
}

#[derive(Clone)]
enum HostBacking {
    Pinned([HostPlane; 3]),
    Mapped {
        planes: [MappedExpertRows; 3],
        ring: Arc<Mutex<raw::Ring>>,
    },
}

impl HostBacking {
    fn pinned(&self) -> Result<&[HostPlane; 3]> {
        match self {
            Self::Pinned(planes) => Ok(planes),
            Self::Mapped { .. } => {
                candle_core::bail!("mapped expert rows cannot use pinned or UVA transport")
            }
        }
    }

    fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    fn submit_mapped(
        &self,
        destinations: [Option<u64>; 3],
        slots: usize,
        spans: &[ExpertCopySpan],
        stream: sys::CUstream,
        coalesce_destinations: bool,
    ) -> Result<raw::Transfer> {
        let Self::Mapped { planes, ring } = self else {
            candle_core::bail!("mapped transport requires a mapped expert source");
        };
        ring.lock().unwrap().submit(raw::Batch {
            source: planes,
            destinations,
            slots,
            spans,
            stream,
            coalesce_destinations,
        })
    }
}

pub struct StagedExperts {
    owners: [Arc<PackedGpu>; 3],
    host: HostBacking,
    device_cache: Option<device::DeviceCache>,
    bank: [Tensor; 3],
    expert_bytes: [usize; 3],
    row_bytes: [usize; 2],
    types: [i32; 2],
    geometry: Geometry,
    experts: usize,
    grouped_prefill: bool,
    prefill_dma: bool,
    prefill_single_fence: bool,
    prefill_hot_alias: bool,
    state: Mutex<CacheState>,
}

impl StagedExperts {
    /// Logical bank and cache-state Tensor bytes, excluding allocator rounding and shared prefill workspaces.
    pub fn device_cache_storage_bytes(
        experts: usize,
        slots: usize,
        planes: [usize; 3],
    ) -> Result<usize> {
        device::storage_bytes(experts, slots, planes)
            .ok_or_else(|| Error::msg("device expert cache allocation size overflow"))
    }

    pub fn device_cache_min_slots(experts: usize) -> usize {
        experts.min(device::MAX_ROUTES)
    }

    /// Per-layer history and per-device LUT bytes when the decode gap policy is enabled.
    pub fn device_cache_gap_storage_bytes() -> Option<(usize, usize)> {
        device::gap_storage_bytes()
    }

    pub fn prepare(
        gate: &dyn QuantMethod,
        up: &dyn QuantMethod,
        down: &dyn QuantMethod,
        slots: NonZeroUsize,
    ) -> Result<Option<Self>> {
        let (Some(gate), Some(up), Some(down)) = (
            gate.v100_gguf_plane(),
            up.v100_gguf_plane(),
            down.v100_gguf_plane(),
        ) else {
            return Ok(None);
        };
        let owners = [gate.gpu.clone(), up.gpu.clone(), down.gpu.clone()];
        let (Some(gate), Some(up), Some(down)) = (
            gate.gpu.tiled_plane(),
            up.gpu.tiled_plane(),
            down.gpu.tiled_plane(),
        ) else {
            return Ok(None);
        };
        let Some(geometry) = Geometry::of(&gate, &up, &down) else {
            return Ok(None);
        };
        let (Plane::Host(gate_host), Plane::Host(up_host), Plane::Host(down_host)) =
            (gate.raw, up.raw, down.raw)
        else {
            return Ok(None);
        };
        let experts = gate.shape[0];
        let slots =
            NonZeroUsize::new(slots.get().min(experts)).expect("expert stacks are nonempty");
        let expert_bytes = [
            geometry.inter * gate.row_bytes,
            geometry.inter * up.row_bytes,
            geometry.hidden * down.row_bytes,
        ];
        let device = gate_host.device();
        let bank = expert_bytes
            .map(|bytes| unsafe { Tensor::empty(slots.get() * bytes, DType::U8, device) });
        let [gate_bank, up_bank, down_bank] = bank;
        let prefill_dma = std::env::var_os(PREFILL_DMA_ENV).is_some_and(|v| v == "1");
        Ok(Some(Self {
            owners,
            device_cache: None,
            host: HostBacking::Pinned([gate_host.clone(), up_host.clone(), down_host.clone()]),
            bank: [gate_bank?, up_bank?, down_bank?],
            expert_bytes,
            row_bytes: [gate.row_bytes, down.row_bytes],
            types: [gate.dtype, down.dtype],
            geometry,
            experts,
            grouped_prefill: prefill_dma
                || std::env::var_os(GROUPED_PREFILL_ENV).is_some_and(|v| v == "1"),
            prefill_dma,
            prefill_single_fence: prefill_dma
                && std::env::var_os(PREFILL_SINGLE_FENCE_ENV).is_some_and(|v| v == "1"),
            prefill_hot_alias: prefill_dma
                && std::env::var_os(PREFILL_HOT_ALIAS_ENV).is_some_and(|v| v == "1"),
            state: Mutex::new(CacheState {
                slots: ExpertCache::new(slots),
                stats: ExpertCacheStats::default(),
            }),
        }))
    }

    pub fn prepare_device(
        gate: &dyn QuantMethod,
        up: &dyn QuantMethod,
        down: &dyn QuantMethod,
        slots: NonZeroUsize,
    ) -> Result<Option<Self>> {
        let Some(mut cache) = Self::prepare(gate, up, down, slots)? else {
            return Ok(None);
        };
        cache.device_cache = Some(device::DeviceCache::new(&cache)?);
        Ok(Some(cache))
    }

    pub fn configure_device_cache_trace(&mut self, rank: usize, layer: usize) {
        if let Some(cache) = &mut self.device_cache {
            cache.configure_trace(rank, layer, self.experts, self.expert_bytes);
        }
    }

    pub fn is_device(&self) -> bool {
        self.device_cache.is_some()
    }

    pub fn stats(&self) -> Result<ExpertCacheStats> {
        match &self.device_cache {
            Some(cache) => {
                let state = self.state.lock().expect("expert cache");
                let mut stats = cache.stats()?;
                let host = state.stats;
                stats.routes += host.routes;
                stats.grouped_calls = host.grouped_calls;
                stats.grouped_batches = host.grouped_batches;
                stats.dma_groups = host.dma_groups;
                stats.dma_cold_experts = host.dma_cold_experts;
                stats.dma_h2d_bytes = host.dma_h2d_bytes;
                stats.dma_d2d_bytes = host.dma_d2d_bytes;
                Ok(stats)
            }
            None => Ok(self.state.lock().expect("expert cache").stats),
        }
    }

    pub fn prefill_dma_stats(&self) -> Option<(u64, u64, u64, u64)> {
        if !self.prefill_dma {
            return None;
        }
        let stats = self.state.lock().expect("expert cache").stats;
        Some((
            stats.dma_groups,
            stats.dma_cold_experts,
            stats.dma_h2d_bytes,
            stats.dma_d2d_bytes,
        ))
    }

    #[doc(hidden)]
    pub fn decode_cache_snapshot(&self) -> Result<Vec<Tensor>> {
        self.device_cache
            .as_ref()
            .ok_or_else(|| Error::msg("decode cache snapshot requires a device cache"))?
            .snapshot(self)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let (tokens, hidden) = x.dims2()?;
        let (index_tokens, topk) = ids.dims2()?;
        if tokens == 0
            || hidden != self.geometry.hidden
            || index_tokens != tokens
            || weights.dims() != ids.dims()
            || ids.dtype() != DType::U32
            || x.dtype() != DType::F16
            || shared.is_some_and(|s| s.dims() != [tokens, hidden] || s.dtype() != DType::F16)
        {
            return Ok(None);
        }
        let supported = |rows: usize| unsafe {
            super::mistralrs_v100_dsv41_moe_decode_supported(
                self.types[0],
                self.types[1],
                rows as i32,
                topk as i32,
                hidden as i32,
                self.geometry.inter as i32,
            )
        };
        let Some(chunk) = staged_chunk_tokens(tokens, self.is_device(), supported) else {
            return Ok(None);
        };
        if self.grouped_prefill
            && self.is_device()
            && tokens > crate::v100::DECODE_CHUNK_MAX_ROWS
            && self
                .owners
                .iter()
                .all(|owner| owner.device_prefill_supported())
        {
            let stream = x.device().as_cuda_device()?.cuda_stream();
            if stream.capture_status().map_err(Error::wrap)?
                == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            {
                return self.forward_grouped(x, ids, weights, shared).map(Some);
            }
        }
        if chunk < tokens {
            let mut outputs = Vec::with_capacity(tokens.div_ceil(chunk));
            for start in (0..tokens).step_by(chunk) {
                let rows = chunk.min(tokens - start);
                let shared_rows = shared.map(|s| s.narrow(0, start, rows)).transpose()?;
                let Some(out) = self.forward(
                    &x.narrow(0, start, rows)?,
                    &ids.narrow(0, start, rows)?,
                    &weights.narrow(0, start, rows)?,
                    shared_rows.as_ref(),
                )?
                else {
                    return Ok(None);
                };
                outputs.push(out);
            }
            return Ok(Some(Tensor::cat(&outputs, 0)?));
        }
        if self.is_device() && ids.elem_count() > device::MAX_ROUTES {
            return Ok(None);
        }
        let Device::Cuda(dev) = x.device() else {
            return Ok(None);
        };
        let stream = dev.cuda_stream();
        let mut state = self.state.lock().expect("expert cache");
        let ids = if let Some(cache) = &self.device_cache {
            cache.forward(self, ids)?
        } else {
            crate::v100::gguf::uncaptured(&stream)?;
            let host = self.host.pinned()?;
            let routes = ids.flatten_all()?.to_vec1::<u32>()?;
            if routes.iter().any(|&id| id as usize >= self.experts) {
                candle_core::bail!("staged expert id is outside the source stack");
            }
            let Some(assignment) = state.slots.assign(&routes) else {
                return Ok(None);
            };
            stream.context().bind_to_thread().map_err(Error::wrap)?;
            for fill in &assignment.fills {
                for plane in 0..self.bank.len() {
                    let bytes = self.expert_bytes[plane];
                    let src = unsafe { host[plane].host_ptr()?.add(fill.expert as usize * bytes) };
                    let dst =
                        device_ptr::<u8>(&self.bank[plane])? + (fill.slot as usize * bytes) as u64;
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            dst,
                            src as *const c_void,
                            bytes,
                            stream.cu_stream(),
                        )
                    }
                    .result()
                    .map_err(Error::wrap)?;
                    state.stats.bytes += bytes as u64;
                }
            }
            state.stats.routes += routes.len() as u64;
            state.stats.fills += assignment.fills.len() as u64;
            Tensor::from_vec(assignment.indices, (tokens, topk), x.device())?
        };
        let weights = weights.to_dtype(DType::F32)?.contiguous()?;
        let x = aligned(x, VECTOR_BYTES)?;
        let shared = shared.map(Tensor::contiguous).transpose()?;
        let mut outputs = Vec::with_capacity(tokens.div_ceil(chunk));
        for start in (0..tokens).step_by(chunk) {
            let rows = chunk.min(tokens - start);
            let x = x.narrow(0, start, rows)?;
            let ids = ids.narrow(0, start, rows)?;
            let weights = weights.narrow(0, start, rows)?;
            let shared = shared
                .as_ref()
                .map(|s| s.narrow(0, start, rows))
                .transpose()?;
            let act = unsafe {
                Tensor::empty((rows * topk, self.geometry.inter), DType::F16, x.device())?
            };
            let out = unsafe { Tensor::empty((rows, hidden), DType::F32, x.device())? };
            runtime::retain_graph_tensors(
                [&x, &ids, &weights, &act, &out]
                    .into_iter()
                    .chain(shared.iter()),
            )?;
            let args = MoeArgs {
                x: device_ptr::<f16>(&x)? as *const c_void,
                gate: device_ptr::<u8>(&self.bank[0])? as *const u8,
                up: device_ptr::<u8>(&self.bank[1])? as *const u8,
                down: device_ptr::<u8>(&self.bank[2])? as *const u8,
                ids: device_ptr::<u32>(&ids)? as *const u32,
                route_weights: device_ptr::<f32>(&weights)? as *const f32,
                shared_out: shared.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const c_void,
                act: device_ptr::<f16>(&act)? as *mut c_void,
                out: device_ptr::<f32>(&out)? as *mut f32,
                gate_row_bytes: self.row_bytes[0] as u64,
                down_row_bytes: self.row_bytes[1] as u64,
                gate_type: self.types[0],
                down_type: self.types[1],
                tokens: rows as i32,
                topk: topk as i32,
                hidden: hidden as i32,
                inter: self.geometry.inter as i32,
            };
            let status =
                unsafe { super::mistralrs_v100_dsv41_moe_decode(&args, stream.cu_stream()) };
            if status != 0 {
                candle_core::bail!("staged DeepSeek-V4.1 MoE failed with CUDA status {status}");
            }
            outputs.push(out);
        }
        Ok(Some(if outputs.len() == 1 {
            outputs.pop().unwrap()
        } else {
            Tensor::cat(&outputs, 0)?
        }))
    }

    fn forward_grouped(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Tensor> {
        if self.prefill_dma {
            return self.forward_prefill_dma(x, ids, weights, shared);
        }
        let (tokens, hidden) = x.dims2()?;
        let topk = ids.dim(1)?;
        let cache = self.device_cache.as_ref().expect("device expert cache");
        let mut state = self.state.lock().expect("expert cache");
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let residency = cache.residency()?;
        let plan = grouped_routes(&routes, &residency)
            .ok_or_else(|| Error::msg("grouped expert id is outside the source stack"))?;
        if state.stats.grouped_calls == 0 {
            tracing::info!(
                tokens,
                topk,
                batches = plan.batches.len(),
                "DeepSeek-V4.1 bank-aware grouped prefill enabled"
            );
        }
        state.stats.grouped_calls += 1;
        state.stats.grouped_batches += plan.batches.len() as u64;
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let mut outputs = Vec::with_capacity(plan.batches.len());
        for batch in plan.batches {
            let count = batch.routes.len();
            let experts = Tensor::from_slice(&batch.experts, batch.experts.len(), x.device())?;
            let slots = cache.forward(self, &experts)?;
            state.stats.routes += (count - batch.experts.len()) as u64;
            let rows = Tensor::from_vec(
                batch
                    .routes
                    .iter()
                    .map(|&r| r / topk as u32)
                    .collect::<Vec<_>>(),
                count,
                x.device(),
            )?;
            let route_indices = Tensor::from_vec(batch.routes, count, x.device())?;
            let local_ids = Tensor::from_vec(batch.indices, (count, 1), x.device())?;
            let input = x.index_select(&rows, 0)?.reshape((count, 1, hidden))?;
            let weights = weights
                .index_select(&route_indices, 0)?
                .reshape((count, 1))?;
            let project = |plane: usize, input: &Tensor| -> Result<Tensor> {
                let bank = self.bank[plane].reshape((
                    self.bank[plane].elem_count() / self.expert_bytes[plane],
                    self.expert_bytes[plane],
                ))?;
                let packed = bank.index_select(&slots, 0)?;
                self.owners[plane].device_prefill(&packed, input, &local_ids)
            };
            let gate = project(0, &input)?;
            let up = project(1, &input)?;
            let act =
                super::swiglu_tail(&gate, &up, &weights)?.expect("supported grouped SwiGLU shape");
            outputs.push(project(2, &act)?.reshape((count, hidden))?);
        }
        let inverse = Tensor::from_vec(plan.inverse, tokens * topk, x.device())?;
        let down = Tensor::cat(&outputs, 0)?
            .index_select(&inverse, 0)?
            .reshape((tokens, topk, hidden))?;
        super::route_sum(&down, shared)?.ok_or_else(|| Error::msg("unsupported grouped route sum"))
    }

    fn forward_prefill_dma(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Tensor> {
        if self.prefill_hot_alias {
            return self.forward_prefill_hot_alias(x, ids, weights, shared);
        }
        let (tokens, hidden) = x.dims2()?;
        let topk = ids.dim(1)?;
        let cache = self.device_cache.as_ref().expect("device expert cache");
        let mut state = self.state.lock().expect("expert cache");
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let residency = cache.residency()?;
        let plan = grouped_routes(&routes, &residency)
            .ok_or_else(|| Error::msg("grouped expert id is outside the source stack"))?;
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let canonical = unsafe { Tensor::empty((tokens * topk, hidden), DType::F16, x.device())? };
        let mut transport = prefill::Transport::new(self)?;
        transport.prefetch(0, &plan.batches[0].experts, &residency)?;
        for (index, batch) in plan.batches.iter().enumerate() {
            let packed = transport.ready(index, batch.experts.len())?;
            if let Some(next) = plan.batches.get(index + 1) {
                transport.prefetch(index + 1, &next.experts, &residency)?;
            }
            let count = batch.routes.len();
            let rows = Tensor::from_vec(
                batch
                    .routes
                    .iter()
                    .map(|&r| r / topk as u32)
                    .collect::<Vec<_>>(),
                count,
                x.device(),
            )?;
            let route_indices = Tensor::from_slice(&batch.routes, count, x.device())?;
            let local_ids = Tensor::from_slice(&batch.indices, (count, 1), x.device())?;
            let input = x.index_select(&rows, 0)?.reshape((count, 1, hidden))?;
            let route_weights = weights
                .index_select(&route_indices, 0)?
                .reshape((count, 1))?;
            let gate = self.owners[0].device_prefill(&packed[0], &input, &local_ids)?;
            let up = self.owners[1].device_prefill(&packed[1], &input, &local_ids)?;
            let act = super::swiglu_tail(&gate, &up, &route_weights)?
                .expect("supported grouped SwiGLU shape");
            let down = self.owners[2]
                .device_prefill(&packed[2], &act, &local_ids)?
                .reshape((count, hidden))?;
            super::scatter_grouped_routes(&canonical, &down, &route_indices)?;
            transport.consumed(index)?;
        }
        let output = super::route_sum(&canonical.reshape((tokens, topk, hidden))?, shared)?
            .ok_or_else(|| Error::msg("unsupported grouped route sum"))?;
        transport.finish_success(self.prefill_single_fence)?;
        let traffic = transport.stats();
        if state.stats.dma_groups == 0 {
            tracing::info!(
                tokens,
                topk,
                single_fence = self.prefill_single_fence,
                "DeepSeek-V4.1 independent DMA prefill enabled"
            );
        }
        state.stats.routes += routes.len() as u64;
        state.stats.grouped_calls += 1;
        state.stats.grouped_batches += traffic.batches;
        state.stats.dma_groups += traffic.batches;
        state.stats.dma_cold_experts += traffic.cold_experts;
        state.stats.dma_h2d_bytes += traffic.h2d_bytes;
        state.stats.dma_d2d_bytes += traffic.d2d_bytes;
        Ok(output)
    }

    fn compute_prefill_batch(
        &self,
        batch: &GroupedBatch,
        packed: &[Tensor; 3],
        call: &PrefillBatchCtx<'_>,
    ) -> Result<()> {
        let count = batch.routes.len();
        let rows = Tensor::from_vec(
            batch
                .routes
                .iter()
                .map(|&r| r / call.topk as u32)
                .collect::<Vec<_>>(),
            count,
            call.x.device(),
        )?;
        let route_indices = Tensor::from_slice(&batch.routes, count, call.x.device())?;
        let local_ids = Tensor::from_slice(&batch.indices, (count, 1), call.x.device())?;
        let input = call
            .x
            .index_select(&rows, 0)?
            .reshape((count, 1, call.hidden))?;
        let route_weights = call
            .weights
            .index_select(&route_indices, 0)?
            .reshape((count, 1))?;
        let gate = self.owners[0].device_prefill(&packed[0], &input, &local_ids)?;
        let up = self.owners[1].device_prefill(&packed[1], &input, &local_ids)?;
        let act = super::swiglu_tail(&gate, &up, &route_weights)?
            .expect("supported grouped SwiGLU shape");
        let down = self.owners[2]
            .device_prefill(&packed[2], &act, &local_ids)?
            .reshape((count, call.hidden))?;
        super::scatter_grouped_routes(call.canonical, &down, &route_indices)
    }

    fn forward_prefill_hot_alias(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (tokens, hidden) = x.dims2()?;
        let topk = ids.dim(1)?;
        let cache = self.device_cache.as_ref().expect("device expert cache");
        let mut state = self.state.lock().expect("expert cache");
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let residency = cache.residency()?;
        let slots = self.bank[0].elem_count() / self.expert_bytes[0];
        let plan = hot_cold_routes(&routes, &residency, slots)
            .ok_or_else(|| Error::msg("unsupported hot expert slot window"))?;
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let canonical = unsafe { Tensor::empty((tokens * topk, hidden), DType::F16, x.device())? };
        let call = PrefillBatchCtx {
            x,
            weights: &weights,
            canonical: &canonical,
            topk,
            hidden,
        };
        let mut transport = prefill::Transport::new(self)?;
        let prefetched = EARLY_COLD_GROUPS.min(plan.cold.len());
        for (index, batch) in plan.cold.iter().take(prefetched).enumerate() {
            transport.prefetch(index, &batch.experts, &residency)?;
        }
        for window in &plan.hot {
            let packed = std::array::from_fn::<_, 3, _>(|plane| {
                let bytes = self.expert_bytes[plane];
                bank_slot_window(&self.bank[plane], bytes, window.first, window.count)
            });
            let [gate, up, down] = packed;
            self.compute_prefill_batch(&window.batch, &[gate?, up?, down?], &call)?;
        }
        for (index, batch) in plan.cold.iter().enumerate() {
            let packed = transport.ready(index, batch.experts.len())?;
            self.compute_prefill_batch(batch, &packed, &call)?;
            transport.consumed(index)?;
            if let Some(next) = plan.cold.get(index + EARLY_COLD_GROUPS) {
                transport.prefetch(index + EARLY_COLD_GROUPS, &next.experts, &residency)?;
            }
        }
        let output = super::route_sum(&canonical.reshape((tokens, topk, hidden))?, shared)?
            .ok_or_else(|| Error::msg("unsupported grouped route sum"))?;
        transport.finish_success(self.prefill_single_fence)?;
        let traffic = transport.stats();
        if state.stats.dma_groups == 0 && state.stats.grouped_calls == 0 {
            tracing::info!(
                tokens,
                topk,
                single_fence = self.prefill_single_fence,
                hot_alias = true,
                "DeepSeek-V4.1 independent DMA prefill enabled"
            );
        }
        if !plan.hot.is_empty()
            && prefetched > 0
            && !HOT_ALIAS_REPORTED.swap(true, Ordering::Relaxed)
        {
            tracing::info!(
                hot_groups = plan.hot.len(),
                cold_groups = plan.cold.len(),
                early_cold_groups = prefetched,
                "DeepSeek-V4.1 hot slot alias and early cold prefetch enabled"
            );
        }
        state.stats.routes += routes.len() as u64;
        state.stats.grouped_calls += 1;
        state.stats.grouped_batches += (plan.hot.len() + plan.cold.len()) as u64;
        state.stats.dma_groups += traffic.batches;
        state.stats.dma_cold_experts += traffic.cold_experts;
        state.stats.dma_h2d_bytes += traffic.h2d_bytes;
        state.stats.dma_d2d_bytes += traffic.d2d_bytes;
        Ok(output)
    }
}

impl Drop for StagedExperts {
    fn drop(&mut self) {
        if let Err(error) = self.bank[0].device().synchronize() {
            tracing::error!("staged expert completion failed during drop: {error}");
        }
        if let Ok(stats) = self.stats() {
            tracing::info!("DeepSeek-V4.1 staged expert cache: {stats:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bank_slot_window, grouped_routes, hot_cold_routes, staged_chunk_tokens, GROUPED_EXPERTS,
    };

    #[test]
    fn hot_windows_follow_permuted_slots_and_partial_windows() {
        let mut residency = vec![u32::MAX; 80];
        for (expert, slot) in [(1, 15), (3, 16), (5, 31), (7, 32)] {
            residency[expert] = slot;
        }
        let routes = [3, 1, 2, 7, 5, 3];
        let plan = hot_cold_routes(&routes, &residency, 33).unwrap();
        assert_eq!(
            plan.hot
                .iter()
                .map(|w| (w.first, w.count))
                .collect::<Vec<_>>(),
            [(0, 16), (16, 16), (32, 1)]
        );
        let mut seen = Vec::new();
        for window in &plan.hot {
            for (&route, &index) in window.batch.routes.iter().zip(&window.batch.indices) {
                assert_eq!(
                    residency[routes[route as usize] as usize] as usize,
                    window.first + index as usize
                );
                seen.push(route);
            }
        }
        for batch in &plan.cold {
            for (&route, &index) in batch.routes.iter().zip(&batch.indices) {
                assert_eq!(routes[route as usize], batch.experts[index as usize]);
                seen.push(route);
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..routes.len() as u32).collect::<Vec<_>>());
    }

    #[test]
    fn hot_windows_allow_all_hot_or_cold_and_reject_bad_slots() {
        assert!(hot_cold_routes(&[0, 1], &[0, 16], 17)
            .unwrap()
            .cold
            .is_empty());
        assert!(hot_cold_routes(&[0, 1], &[u32::MAX; 2], 17)
            .unwrap()
            .hot
            .is_empty());
        assert!(hot_cold_routes(&[0], &[17], 17).is_none());
        assert!(hot_cold_routes(&[2], &[0, 1], 17).is_none());
    }

    #[test]
    #[ignore = "run alone on the selected CUDA device"]
    fn hot_slot_window_alias_keeps_nonzero_bank_offset() -> candle_core::Result<()> {
        const BYTES: usize = 32;
        const FIRST: usize = 16;
        const COUNT: usize = 16;
        let dev = candle_core::Device::new_cuda(0)?;
        let bytes: Vec<_> = (0..GROUPED_EXPERTS * 3 * BYTES)
            .map(|i| (i % 251) as u8)
            .collect();
        let bank = candle_core::Tensor::from_slice(&bytes, bytes.len(), &dev)?;
        let window = bank_slot_window(&bank, BYTES, FIRST, COUNT)?.contiguous()?;
        assert!(window.is_contiguous());
        assert_eq!(
            crate::v100::device_ptr::<u8>(&window)?,
            crate::v100::device_ptr::<u8>(&bank)? + (FIRST * BYTES) as u64
        );
        assert_eq!(
            window.flatten_all()?.to_vec1::<u8>()?,
            bytes[FIRST * BYTES..(FIRST + COUNT) * BYTES]
        );
        Ok(())
    }
    use crate::v100::DECODE_CHUNK_MAX_ROWS;
    use std::cell::Cell;

    const MAX_DECODE_ROWS: usize = 8;
    const DEVICE_ROWS: [usize; 12] = [1, 7, 8, 9, 63, 64, 65, 128, 256, 512, 513, 1024];
    const PROMPT_ROWS: [usize; 5] = [65, 128, 256, 512, 1024];

    #[test]
    fn grouped_routes_preserve_slot_order_and_bound_cache_protection() {
        const EXPERTS: usize = 384;
        const TOPK: usize = 6;
        for tokens in DEVICE_ROWS {
            let routes: Vec<_> = (0..tokens * TOPK)
                .map(|i| ((i * 37 + i / TOPK) % EXPERTS) as u32)
                .collect();
            let plan = grouped_routes(&routes, &vec![super::device::MISSING; EXPERTS]).unwrap();
            let mut ordered = Vec::new();
            let mut seen_experts = Vec::new();
            for batch in &plan.batches {
                assert!(batch.experts.len() <= GROUPED_EXPERTS);
                assert!(batch.experts.len() <= super::device::MAX_ROUTES);
                assert_eq!(batch.routes.len(), batch.indices.len());
                seen_experts.extend_from_slice(&batch.experts);
                for (&route, &local) in batch.routes.iter().zip(&batch.indices) {
                    assert_eq!(routes[route as usize], batch.experts[local as usize]);
                }
                for pair in batch.routes.windows(2).zip(batch.indices.windows(2)) {
                    if pair.1[0] == pair.1[1] {
                        assert!(pair.0[0] < pair.0[1]);
                    }
                }
                ordered.extend_from_slice(&batch.routes);
            }
            assert!(seen_experts.windows(2).all(|pair| pair[0] < pair[1]));
            assert_eq!(ordered.len(), routes.len());
            for (route, &inverse) in plan.inverse.iter().enumerate() {
                assert_eq!(ordered[inverse as usize], route as u32);
            }
        }
    }

    #[test]
    fn grouped_routes_cover_duplicate_ids_and_a_partial_expert_batch() {
        const EXPERTS: usize = GROUPED_EXPERTS + 1;
        let routes: Vec<_> = (0..EXPERTS * 3).map(|i| (i % EXPERTS) as u32).collect();
        let residency = vec![super::device::MISSING; EXPERTS];
        let plan = grouped_routes(&routes, &residency).unwrap();
        assert_eq!(plan.batches.len(), 2);
        assert_eq!(plan.batches[1].experts, [GROUPED_EXPERTS as u32]);
        assert_eq!(plan.batches[1].routes.len(), 3);
        assert_eq!(plan.batches[1].indices, [0; 3]);
        let plan = grouped_routes(&[5; 31], &residency).unwrap();
        assert_eq!(plan.batches.len(), 1);
        assert_eq!(plan.batches[0].experts, [5]);
        assert_eq!(plan.inverse, (0..31).collect::<Vec<_>>());
    }

    #[test]
    fn grouped_routes_reject_invalid_ids_without_a_partial_plan() {
        let residency = [super::device::MISSING; 384];
        assert!(grouped_routes(&[0, 3, 4], &residency[..4]).is_none());
        assert!(grouped_routes(&[u32::MAX], &residency).is_none());
        assert!(grouped_routes(&[], &residency).unwrap().batches.is_empty());
    }

    #[test]
    fn grouped_routes_consume_resident_experts_before_evicting_them() {
        const EXPERTS: usize = 384;
        const SLOTS: usize = 304;
        const ROUNDS: usize = 8;
        let mut cache = super::ExpertCache::new(std::num::NonZeroUsize::new(SLOTS).unwrap());
        let initial: Vec<_> = (0..SLOTS as u32).collect();
        cache.assign(&initial).unwrap();
        let mut occupants = initial;
        let mut residency: Vec<_> = (0..EXPERTS)
            .map(|e| {
                if e < SLOTS {
                    e as u32
                } else {
                    super::device::MISSING
                }
            })
            .collect();
        let routes: Vec<_> = (0..EXPERTS * 3)
            .map(|i| ((i * 37) % EXPERTS) as u32)
            .collect();
        for _ in 0..ROUNDS {
            let plan = grouped_routes(&routes, &residency).unwrap();
            let order: Vec<_> = plan
                .batches
                .iter()
                .flat_map(|b| &b.experts)
                .copied()
                .collect();
            assert!(order[..SLOTS]
                .iter()
                .all(|&e| residency[e as usize] != super::device::MISSING));
            assert!(order[SLOTS..]
                .iter()
                .all(|&e| residency[e as usize] == super::device::MISSING));
            let mut fills = 0;
            for batch in plan.batches {
                let assignment = cache.assign(&batch.experts).unwrap();
                fills += assignment.fills.len();
                for fill in assignment.fills {
                    residency[occupants[fill.slot as usize] as usize] = super::device::MISSING;
                    occupants[fill.slot as usize] = fill.expert;
                    residency[fill.expert as usize] = fill.slot;
                }
            }
            assert_eq!(fills, EXPERTS - SLOTS);
        }
    }

    #[test]
    fn device_prompts_keep_supported_decode_subchunks_and_tails() {
        for tokens in DEVICE_ROWS {
            let max_probe = Cell::new(0);
            let chunk = staged_chunk_tokens(tokens, true, |rows| {
                max_probe.set(max_probe.get().max(rows));
                rows <= MAX_DECODE_ROWS
            })
            .expect("supported device cache");
            assert_eq!(chunk, tokens.min(MAX_DECODE_ROWS));
            assert!(max_probe.get() <= DECODE_CHUNK_MAX_ROWS);
            let lengths: Vec<_> = (0..tokens)
                .step_by(chunk)
                .map(|start| chunk.min(tokens - start))
                .collect();
            assert_eq!(lengths.iter().sum::<usize>(), tokens);
            assert!(lengths
                .iter()
                .all(|&rows| rows > 0 && rows <= MAX_DECODE_ROWS));
        }
    }

    #[test]
    fn cpu_managed_prompts_keep_the_existing_fallback() {
        for tokens in PROMPT_ROWS {
            assert_eq!(
                staged_chunk_tokens(tokens, false, |_| panic!(
                    "prompt fallback probes no decode shape"
                )),
                None
            );
        }
        assert_eq!(
            staged_chunk_tokens(DECODE_CHUNK_MAX_ROWS, false, |rows| rows <= MAX_DECODE_ROWS),
            Some(MAX_DECODE_ROWS)
        );
    }

    #[test]
    fn unsupported_device_geometry_keeps_the_existing_fallback() {
        for tokens in DEVICE_ROWS {
            assert_eq!(staged_chunk_tokens(tokens, true, |_| false), None);
        }
    }
}
