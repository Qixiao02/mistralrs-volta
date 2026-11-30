use std::{
    ffi::c_void,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use candle_core::{cuda::cudarc::driver::sys, DType, Device, Error, Result, Tensor};
use half::f16;

use super::{aligned, Geometry, MoeArgs, VECTOR_BYTES};
use crate::{
    gguf::expert_cache::ExpertCache,
    v100::{
        decode_chunk_tokens, device_ptr,
        gguf::{
            host_experts::{HostPlane, Plane},
            iq::PackedGpu,
            runtime,
        },
    },
    QuantMethod,
};

pub const MAX_ROUTES: usize = 64;
pub const MAX_EXPERTS: usize = 384;
pub const DEFAULT_EXPERTS: usize = 288;
const MISSING: u32 = u32::MAX;
const COUNTERS: usize = 4;
const COUNTER_ROUTES: usize = 1;
const COUNTER_FILLS: usize = 2;
const COUNTER_BYTES: usize = 3;
const GAP_HISTORY_WORDS: usize = 2;
const GAP_LUT_BYTES: usize = 256 * 2 * size_of::<u32>();
const GROUPED_EXPERTS: usize = 16;
const GROUPED_PREFILL_ENV: &str = "MISTRALRS_V100_GLM5_GROUPED_PREFILL";
const DECODE_CACHE_GAP_ENV: &str = "MISTRALRS_V100_GLM5_DECODE_CACHE_GAP";
const DSV41_DECODE_CACHE_GAP_ENV: &str = "MISTRALRS_V100_DSV41_DECODE_CACHE_GAP";

#[repr(C)]
struct CacheArgs {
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
    up_bytes: u64,
    down_bytes: u64,
    routes: i32,
    experts: i32,
    slots: i32,
}

extern "C" {
    fn mistralrs_v100_glm5_moe_cache_prepare(
        args: *const CacheArgs,
        history: *mut u64,
        stream: sys::CUstream,
    ) -> i32;
    fn mistralrs_v100_glm5_moe_decode_cached(
        cache_args: *const CacheArgs,
        moe_args: *const MoeArgs,
        history: *mut u64,
        stream: sys::CUstream,
    ) -> i32;
}

pub type Glm5ExpertCacheStats = ExpertCacheStats;
pub type Glm5StagedExperts = StagedExperts;

#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertCacheStats {
    pub routes: u64,
    pub fills: u64,
    pub bytes: u64,
    pub grouped_calls: u64,
    pub grouped_batches: u64,
}

struct CacheState {
    slots: ExpertCache,
    stats: ExpertCacheStats,
}

#[derive(Clone)]
enum HostBacking {
    Pinned([HostPlane; 3]),
}

impl HostBacking {
    fn pinned(&self) -> Result<&[HostPlane; 3]> {
        match self {
            Self::Pinned(planes) => Ok(planes),
        }
    }
}

struct GroupedBatch {
    experts: Vec<u32>,
    routes: Vec<u32>,
    indices: Vec<u32>,
}

struct GroupedPlan {
    batches: Vec<GroupedBatch>,
    inverse: Vec<u32>,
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
    selected.sort_by_key(|&expert| (residency[expert as usize] == MISSING, expert));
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

fn gap_policy_enabled() -> bool {
    std::env::var_os(DECODE_CACHE_GAP_ENV).is_some_and(|v| v == "1")
        || std::env::var_os(DSV41_DECODE_CACHE_GAP_ENV).is_some_and(|v| v == "1")
}

pub fn gap_storage_bytes_for(experts: usize) -> Option<(usize, usize)> {
    gap_policy_enabled().then_some((
        experts * GAP_HISTORY_WORDS * size_of::<i64>(),
        GAP_LUT_BYTES,
    ))
}

pub fn storage_bytes(experts: usize, slots: usize, planes: [usize; 3]) -> Option<usize> {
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

struct DeviceCache {
    expert_slot: Tensor,
    slot_expert: Tensor,
    age: Tensor,
    counters: Tensor,
    work: Tensor,
    gap_history: Option<Tensor>,
    cached_residency: Mutex<Option<Vec<u32>>>,
    slots: usize,
}

impl DeviceCache {
    fn new(cache: &StagedExperts) -> Result<Self> {
        let slots = cache.bank[0].elem_count() / cache.expert_bytes[0];
        let min_slots = cache.experts.min(MAX_ROUTES);
        if slots < min_slots {
            candle_core::bail!("the device expert cache needs at least {min_slots} slots");
        }
        let device = cache.bank[0].device();
        let gap_history = if gap_policy_enabled() {
            if cache.experts > MAX_EXPERTS || slots > cache.experts {
                candle_core::bail!(
                    "{DECODE_CACHE_GAP_ENV} requires at most {MAX_EXPERTS} experts and at least {min_slots} slots"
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
        let HostBacking::Pinned(host) = &cache.host;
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
        let initial_residency = (0..cache.experts)
            .map(|expert| {
                if expert < slots {
                    expert as u32
                } else {
                    MISSING
                }
            })
            .collect::<Vec<_>>();
        Ok(Self {
            expert_slot: Tensor::from_slice(&initial_residency, cache.experts, device)?,
            slot_expert: Tensor::from_vec((0..slots as u32).collect::<Vec<_>>(), slots, device)?,
            age: Tensor::zeros(slots, DType::I64, device)?,
            counters: Tensor::zeros(COUNTERS, DType::I64, device)?,
            work: Tensor::zeros(1 + 2 * MAX_ROUTES, DType::U32, device)?,
            gap_history,
            cached_residency: Mutex::new(Some(initial_residency)),
            slots,
        })
    }

    fn stats(&self) -> Result<ExpertCacheStats> {
        let values = self.counters.to_vec1::<i64>()?;
        Ok(ExpertCacheStats {
            routes: values[COUNTER_ROUTES] as u64,
            fills: values[COUNTER_FILLS] as u64,
            bytes: values[COUNTER_BYTES] as u64,
            ..Default::default()
        })
    }

    fn residency(&self) -> Result<Vec<u32>> {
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

    fn cache_args(
        &self,
        cache: &StagedExperts,
        ids: &Tensor,
        mapped: &Tensor,
    ) -> Result<(CacheArgs, Option<*mut u64>)> {
        let history = self
            .gap_history
            .as_ref()
            .map(device_ptr::<i64>)
            .transpose()?
            .map(|ptr| ptr as *mut u64);
        let HostBacking::Pinned(host) = &cache.host;
        let args = CacheArgs {
            ids: device_ptr::<u32>(ids)? as *const u32,
            mapped: device_ptr::<u32>(mapped)? as *mut u32,
            expert_slot: device_ptr::<u32>(&self.expert_slot)? as *mut u32,
            slot_expert: device_ptr::<u32>(&self.slot_expert)? as *mut u32,
            age: device_ptr::<i64>(&self.age)? as *mut u64,
            counters: device_ptr::<i64>(&self.counters)? as *mut u64,
            work: device_ptr::<u32>(&self.work)? as *mut u32,
            host: host.each_ref().map(|plane| plane.ptr() as *const u8),
            bank: [
                device_ptr::<u8>(&cache.bank[0])? as *mut u8,
                device_ptr::<u8>(&cache.bank[1])? as *mut u8,
                device_ptr::<u8>(&cache.bank[2])? as *mut u8,
            ],
            gate_bytes: cache.expert_bytes[0] as u64,
            up_bytes: cache.expert_bytes[1] as u64,
            down_bytes: cache.expert_bytes[2] as u64,
            routes: ids.elem_count() as i32,
            experts: cache.experts as i32,
            slots: self.slots as i32,
        };
        Ok((args, history))
    }

    fn retain_tensors(&self, cache: &StagedExperts, ids: &Tensor, mapped: &Tensor) -> Result<()> {
        let stream = ids.device().as_cuda_device()?.cuda_stream();
        for owner in &cache.owners {
            runtime::retain_iq(owner, &stream)?;
        }
        runtime::retain_graph_tensors(
            [
                ids,
                mapped,
                &self.expert_slot,
                &self.slot_expert,
                &self.age,
                &self.counters,
                &self.work,
            ]
            .into_iter()
            .chain(cache.bank.iter())
            .chain(self.gap_history.iter()),
        )
    }

    fn prepare_slots(&self, cache: &StagedExperts, ids: &Tensor) -> Result<Tensor> {
        *self.cached_residency.lock().expect("residency cache") = None;
        let ids = ids.contiguous()?;
        let mapped = unsafe { Tensor::empty(ids.shape(), DType::U32, ids.device())? };
        let stream = ids.device().as_cuda_device()?.cuda_stream();
        self.retain_tensors(cache, &ids, &mapped)?;
        let (args, history) = self.cache_args(cache, &ids, &mapped)?;
        let status = unsafe {
            mistralrs_v100_glm5_moe_cache_prepare(
                &args,
                history.unwrap_or(std::ptr::null_mut()),
                stream.cu_stream(),
            )
        };
        if status != 0 {
            candle_core::bail!(
                "GLM-5.3-Flash device expert cache failed with CUDA status {status}"
            );
        }
        Ok(mapped)
    }
}

pub struct StagedExperts {
    owners: [Arc<PackedGpu>; 3],
    host: HostBacking,
    device_cache: Option<DeviceCache>,
    bank: [Tensor; 3],
    expert_bytes: [usize; 3],
    row_bytes: [usize; 3],
    types: [i32; 3],
    geometry: Geometry,
    experts: usize,
    grouped_prefill: bool,
    state: Mutex<CacheState>,
}

impl StagedExperts {
    pub fn device_cache_storage_bytes(
        experts: usize,
        slots: usize,
        planes: [usize; 3],
    ) -> Result<usize> {
        storage_bytes(experts, slots, planes)
            .ok_or_else(|| Error::msg("device expert cache allocation size overflow"))
    }

    pub fn device_cache_min_slots(experts: usize) -> usize {
        experts.min(MAX_ROUTES)
    }

    pub fn device_cache_gap_storage_bytes() -> Option<(usize, usize)> {
        gap_storage_bytes_for(DEFAULT_EXPERTS)
    }

    pub fn device_cache_gap_storage_bytes_for(experts: usize) -> Option<(usize, usize)> {
        gap_storage_bytes_for(experts)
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
        let (Plane::Host(g), Plane::Host(u), Plane::Host(d)) = (gate.raw, up.raw, down.raw) else {
            return Ok(None);
        };
        let device = g.device().clone();
        let host = HostBacking::Pinned([g.clone(), u.clone(), d.clone()]);
        let experts = gate.shape[0];
        let slots =
            NonZeroUsize::new(slots.get().min(experts)).expect("expert stacks are nonempty");
        let expert_bytes = [
            geometry.inter * gate.row_bytes,
            geometry.inter * up.row_bytes,
            geometry.hidden * down.row_bytes,
        ];
        let bank = expert_bytes
            .map(|bytes| unsafe { Tensor::empty(slots.get() * bytes, DType::U8, &device) });
        let [gate_bank, up_bank, down_bank] = bank;
        Ok(Some(Self {
            owners,
            device_cache: None,
            host,
            bank: [gate_bank?, up_bank?, down_bank?],
            expert_bytes,
            row_bytes: [gate.row_bytes, up.row_bytes, down.row_bytes],
            types: [gate.dtype, up.dtype, down.dtype],
            geometry,
            experts,
            grouped_prefill: std::env::var_os(GROUPED_PREFILL_ENV).is_some_and(|v| v == "1"),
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
        cache.device_cache = Some(DeviceCache::new(&cache)?);
        Ok(Some(cache))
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
                Ok(stats)
            }
            None => Ok(self.state.lock().expect("expert cache").stats),
        }
    }

    pub fn decode(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
        swiglu_limit: f32,
    ) -> Result<Option<Tensor>> {
        self.forward(x, ids, weights, shared, swiglu_limit)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared: Option<&Tensor>,
        swiglu_limit: f32,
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
            super::mistralrs_v100_glm5_moe_decode_supported(
                self.types[0],
                self.types[1],
                self.types[2],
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
                return self
                    .forward_grouped(x, ids, weights, shared, swiglu_limit)
                    .map(Some);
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
                    swiglu_limit,
                )?
                else {
                    return Ok(None);
                };
                outputs.push(out);
            }
            return Ok(Some(Tensor::cat(&outputs, 0)?));
        }
        if self.is_device() && ids.elem_count() > MAX_ROUTES {
            return Ok(None);
        }
        let Device::Cuda(dev) = x.device() else {
            return Ok(None);
        };
        let stream = dev.cuda_stream();
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let mut state = self.state.lock().expect("expert cache");
        if let Some(cache) = &self.device_cache {
            if chunk == tokens {
                *cache.cached_residency.lock().expect("residency cache") = None;
                let ids = ids.contiguous()?;
                let mapped = unsafe { Tensor::empty(ids.shape(), DType::U32, ids.device())? };
                cache.retain_tensors(self, &ids, &mapped)?;
                let (cache_args, history) = cache.cache_args(self, &ids, &mapped)?;
                let weights = weights.to_dtype(DType::F32)?.contiguous()?;
                let x = aligned(x, VECTOR_BYTES)?;
                let shared = shared.map(Tensor::contiguous).transpose()?;
                let act = unsafe {
                    Tensor::empty((tokens * topk, self.geometry.inter), DType::F16, x.device())?
                };
                let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, x.device())? };
                runtime::retain_graph_tensors(
                    [&x, &mapped, &weights, &act, &out]
                        .into_iter()
                        .chain(shared.iter()),
                )?;
                let moe_args = MoeArgs {
                    x: device_ptr::<f16>(&x)? as *const c_void,
                    gate: device_ptr::<u8>(&self.bank[0])? as *const u8,
                    up: device_ptr::<u8>(&self.bank[1])? as *const u8,
                    down: device_ptr::<u8>(&self.bank[2])? as *const u8,
                    ids: device_ptr::<u32>(&mapped)? as *const u32,
                    route_weights: device_ptr::<f32>(&weights)? as *const f32,
                    shared_out: shared.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const c_void,
                    act: device_ptr::<f16>(&act)? as *mut c_void,
                    out: device_ptr::<f32>(&out)? as *mut f32,
                    gate_row_bytes: self.row_bytes[0] as u64,
                    up_row_bytes: self.row_bytes[1] as u64,
                    down_row_bytes: self.row_bytes[2] as u64,
                    gate_type: self.types[0],
                    up_type: self.types[1],
                    down_type: self.types[2],
                    tokens: tokens as i32,
                    topk: topk as i32,
                    hidden: hidden as i32,
                    inter: self.geometry.inter as i32,
                    swiglu_limit,
                };
                let status = unsafe {
                    mistralrs_v100_glm5_moe_decode_cached(
                        &cache_args,
                        &moe_args,
                        history.unwrap_or(std::ptr::null_mut()),
                        stream.cu_stream(),
                    )
                };
                if status != 0 {
                    candle_core::bail!(
                        "staged GLM-5.3-Flash MoE cached decode failed with CUDA status {status}"
                    );
                }
                return Ok(Some(out));
            }
        }
        let ids = if let Some(cache) = &self.device_cache {
            cache.prepare_slots(self, ids)?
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
                up_row_bytes: self.row_bytes[1] as u64,
                down_row_bytes: self.row_bytes[2] as u64,
                gate_type: self.types[0],
                up_type: self.types[1],
                down_type: self.types[2],
                tokens: rows as i32,
                topk: topk as i32,
                hidden: hidden as i32,
                inter: self.geometry.inter as i32,
                swiglu_limit,
            };
            let status =
                unsafe { super::mistralrs_v100_glm5_moe_decode(&args, stream.cu_stream()) };
            if status != 0 {
                candle_core::bail!("staged GLM-5.3-Flash MoE failed with CUDA status {status}");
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
        swiglu_limit: f32,
    ) -> Result<Tensor> {
        let (tokens, hidden) = x.dims2()?;
        let topk = ids.dim(1)?;
        let cache = self.device_cache.as_ref().expect("device expert cache");
        let mut state = self.state.lock().expect("expert cache");
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let residency = cache.residency()?;
        let plan = grouped_routes(&routes, &residency)
            .ok_or_else(|| Error::msg("grouped expert id is outside the source stack"))?;
        state.stats.grouped_calls += 1;
        state.stats.grouped_batches += plan.batches.len() as u64;
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let mut outputs = Vec::with_capacity(plan.batches.len());
        for batch in plan.batches {
            let count = batch.routes.len();
            let experts = Tensor::from_slice(&batch.experts, batch.experts.len(), x.device())?;
            let slots = cache.prepare_slots(self, &experts)?;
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
            let act = super::swiglu_tail(&gate, &up, &weights, swiglu_limit)?
                .expect("supported grouped SwiGLU shape");
            outputs.push(project(2, &act)?.reshape((count, hidden))?);
        }
        let inverse = Tensor::from_vec(plan.inverse, tokens * topk, x.device())?;
        let down = Tensor::cat(&outputs, 0)?
            .index_select(&inverse, 0)?
            .reshape((tokens, topk, hidden))?;
        super::route_sum(&down, shared)?.ok_or_else(|| Error::msg("unsupported grouped route sum"))
    }
}
