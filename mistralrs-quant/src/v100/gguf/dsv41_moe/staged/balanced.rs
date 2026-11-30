use std::{
    ffi::c_void,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard, Once,
    },
};

use candle_core::{
    cuda::cudarc::driver::{sys, CudaSlice},
    DType, Error, Result, Tensor,
};
use half::f16;

mod cold;
pub use cold::{ColdLayer, ColdRing, ColdRingStats};

use super::{
    bank_slot_window, device, grouped_routes, hot_cold_routes, prefill, CacheState,
    ExpertCacheStats, GroupedBatch, HostBacking, HotWindow, StagedExperts,
};
use crate::{
    gguf::expert_cache::ExpertCache,
    v100::{
        device_ptr,
        gguf::{
            dsv41_moe::{aligned, Geometry, MoeArgs, VECTOR_BYTES},
            host_experts::Plane,
            iq::PackedGpu,
            runtime,
        },
    },
    QuantMethod,
};

const DECODE_TOKENS: usize = 8;
const DECODE_TOPK: usize = 6;
const HIDDEN: usize = 5120;
const TILE_ROWS: usize = 32;
const BLOCK_COLS: usize = 256;
const MAX_DOWN_BLOCKS: usize = 16;
const KNOWN_TYPES: [i32; 3] = [16, 17, 29];
const PAIRED_GATE_UP_ENV: &str = "MISTRALRS_V100_DSV41_PAIRED_GATE_UP";
const PAIRED_GATE_UP_TYPE: i32 = 16;
const PAIRED_GATE_UP_TOKENS: usize = 4;
const PAIRED_GATE_UP_TOPK: usize = 6;
const PAIRED_GATE_UP_INTER: usize = 576;
const PREFILL_HOT_ALIAS_ENV: &str = "MISTRALRS_V100_DSV41_BALANCED_PREFILL_HOT_ALIAS";
const MAPPED_PREFILL_COMPUTE_FIRST_ENV: &str = "MISTRALRS_V100_DSV41_MAPPED_PREFILL_COMPUTE_FIRST";
static PAIRED_GATE_UP_REPORTED: Once = Once::new();
static PREFILL_HOT_ALIAS_REPORTED: AtomicBool = AtomicBool::new(false);
static MAPPED_PREFILL_COMPUTE_FIRST_REPORTED: Once = Once::new();

extern "C" {
    fn mistralrs_v100_dsv41_balanced_gate_up(args: *const MoeArgs, stream: sys::CUstream) -> i32;
    fn mistralrs_v100_dsv41_balanced_gate_up_pair(
        args: *const MoeArgs,
        stream: sys::CUstream,
    ) -> i32;
    fn mistralrs_v100_dsv41_balanced_down(args: *const MoeArgs, stream: sys::CUstream) -> i32;
}

pub struct BalancedStagedExperts {
    owners: [Arc<PackedGpu>; 3],
    cache: Option<StagedExperts>,
    input: usize,
    local_inter: usize,
    full_inter: usize,
    output: usize,
    row_bytes: [usize; 2],
    types: [i32; 2],
    paired_gate_up: bool,
    prefill_hot_alias: bool,
    mapped_prefill_compute_first: bool,
}

enum Phase {
    Decode {
        ids: Tensor,
        wait_down: bool,
    },
    Device(Tensor, Option<CudaSlice<u32>>),
    Prefill {
        plan: HostPrefillPlan,
        indices: PrefillDeviceIndices,
        tables: Vec<Tensor>,
        traffic: prefill::DmaStats,
        down_transport: Option<(prefill::Transport, usize)>,
    },
    Cold(cold::ColdPhase),
}

struct PrefillDeviceIndices {
    rows: Tensor,
    routes: Tensor,
    local: Tensor,
    offsets: Vec<(usize, usize)>,
}

impl PrefillDeviceIndices {
    fn new(plan: &HostPrefillPlan, topk: usize, device: &candle_core::Device) -> Result<Self> {
        let batches = plan.hot.iter().map(|w| &w.batch).chain(plan.staged.iter());
        let total: usize = batches.clone().map(|b| b.routes.len()).sum();
        let mut all_rows = Vec::with_capacity(total);
        let mut all_routes = Vec::with_capacity(total);
        let mut all_local = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(plan.hot.len() + plan.staged.len());
        let topk_u32 = topk as u32;
        for batch in batches {
            let offset = all_routes.len();
            let count = batch.routes.len();
            all_rows.extend(batch.routes.iter().map(|&r| r / topk_u32));
            all_routes.extend_from_slice(&batch.routes);
            all_local.extend_from_slice(&batch.indices);
            offsets.push((offset, count));
        }
        let alloc_len = total.max(1);
        if total == 0 {
            all_rows.push(0);
            all_routes.push(0);
            all_local.push(0);
        }
        Ok(Self {
            rows: Tensor::from_vec(all_rows, alloc_len, device)?,
            routes: Tensor::from_vec(all_routes, alloc_len, device)?,
            local: Tensor::from_vec(all_local, (alloc_len, 1), device)?,
            offsets,
        })
    }
}

struct DecodeGateCall<'a> {
    x: &'a Tensor,
    ids: &'a Tensor,
    weights: &'a Tensor,
    act: &'a Tensor,
    tokens: usize,
    topk: usize,
    verifying: bool,
}

struct PrefillCall<'a> {
    x: &'a Tensor,
    ids: &'a Tensor,
    weights: &'a Tensor,
    tokens: usize,
    topk: usize,
}

struct HostPrefillLease<'a> {
    state: MutexGuard<'a, CacheState>,
    residency: Vec<u32>,
}

struct HostPrefillPlan {
    hot: Vec<HotWindow>,
    staged: Vec<GroupedBatch>,
    residency: Vec<u32>,
}

impl HostPrefillPlan {
    fn new(routes: &[u32], residency: Vec<u32>, slots: usize, alias: bool) -> Result<Self> {
        let invalid_routes = || Error::msg("balanced route outside expert stack");
        if alias {
            let plan = hot_cold_routes(routes, &residency, slots).ok_or_else(invalid_routes)?;
            // The prefill kernel decodes the entire window, including unused slots.
            if !plan.hot.is_empty() && plan.hot.iter().all(|w| w.batch.experts.len() == w.count) {
                return Ok(Self {
                    hot: plan.hot,
                    staged: plan.cold,
                    residency,
                });
            }
        }
        let plan = grouped_routes(routes, &residency).ok_or_else(invalid_routes)?;
        Ok(Self {
            hot: Vec::new(),
            staged: plan.batches,
            residency,
        })
    }

    fn compute_groups(&self) -> u64 {
        (self.hot.len() + self.staged.len()) as u64
    }
}

pub struct BalancedGateUp<'a> {
    parent: &'a BalancedStagedExperts,
    activation: Tensor,
    phase: Phase,
    // Keep mapped slots fixed until the gathered activation has passed through down.
    state: Option<MutexGuard<'a, CacheState>>,
    tokens: usize,
    topk: usize,
}

impl BalancedStagedExperts {
    pub fn configure_device_cache_trace(&mut self, rank: usize, layer: usize) {
        if let Some(cache) = &mut self.cache {
            cache.configure_device_cache_trace(rank, layer);
        }
    }

    pub fn prepare(
        gate: &dyn QuantMethod,
        up: &dyn QuantMethod,
        down: &dyn QuantMethod,
        slots: Option<NonZeroUsize>,
    ) -> Result<Option<Self>> {
        let (Some(g), Some(u), Some(d)) = (
            gate.v100_gguf_plane(),
            up.v100_gguf_plane(),
            down.v100_gguf_plane(),
        ) else {
            return Ok(None);
        };
        let owners = [g.gpu.clone(), u.gpu.clone(), d.gpu.clone()];
        let (Some(g), Some(u), Some(d)) = (
            g.gpu.tiled_plane(),
            u.gpu.tiled_plane(),
            d.gpu.tiled_plane(),
        ) else {
            return Ok(None);
        };
        let (&[experts, local_inter, input], &[down_experts, output, full_inter]) =
            (g.shape, d.shape)
        else {
            return Ok(None);
        };
        if input != HIDDEN
            || experts == 0
            || down_experts != experts
            || u.shape != g.shape
            || u.dtype != g.dtype
            || u.row_bytes != g.row_bytes
            || [g.column_offset, u.column_offset, d.column_offset] != [0; 3]
            || !KNOWN_TYPES.contains(&g.dtype)
            || !KNOWN_TYPES.contains(&d.dtype)
            || local_inter == 0
            || !local_inter.is_multiple_of(TILE_ROWS)
            || output == 0
            || !output.is_multiple_of(TILE_ROWS)
            || full_inter == 0
            || !full_inter.is_multiple_of(BLOCK_COLS)
            || full_inter / BLOCK_COLS > MAX_DOWN_BLOCKS
            || !owners.iter().all(|owner| owner.device_prefill_supported())
        {
            return Ok(None);
        }
        let expert_bytes = [
            local_inter * g.row_bytes,
            local_inter * u.row_bytes,
            output * d.row_bytes,
        ];
        let host = match (g.raw, u.raw, d.raw) {
            (Plane::Host(gh), Plane::Host(uh), Plane::Host(dh)) => {
                Some(HostBacking::Pinned([gh.clone(), uh.clone(), dh.clone()]))
            }
            (Plane::MappedRows(gh, _), Plane::MappedRows(uh, _), Plane::MappedRows(dh, _))
                if matches!(
                    [experts, local_inter, output, full_inter],
                    [384, 576, 1280, 2304] | [384, 288, 640, 2304]
                ) =>
            {
                Some(HostBacking::Mapped {
                    planes: [gh.clone(), uh.clone(), dh.clone()],
                    ring: owners[0].mapped_staging()?,
                })
            }
            (Plane::Device(_), Plane::Device(_), Plane::Device(_)) => None,
            _ => return Ok(None),
        };
        let cache = match host {
            Some(host) => {
                let slots =
                    slots.ok_or_else(|| Error::msg("balanced host experts require cache slots"))?;
                let slots = NonZeroUsize::new(slots.get().min(experts)).unwrap();
                let banks = expert_bytes.map(|bytes| unsafe {
                    Tensor::empty(slots.get() * bytes, DType::U8, g.raw.device())
                });
                let [gb, ub, db] = banks;
                let mut cache = StagedExperts {
                    owners: owners.clone(),
                    host,
                    device_cache: None,
                    bank: [gb?, ub?, db?],
                    expert_bytes,
                    row_bytes: [g.row_bytes, d.row_bytes],
                    types: [g.dtype, d.dtype],
                    geometry: Geometry {
                        hidden: input,
                        inter: local_inter,
                    },
                    experts,
                    grouped_prefill: true,
                    prefill_dma: true,
                    prefill_single_fence: false,
                    prefill_hot_alias: false,
                    state: Mutex::new(CacheState {
                        slots: ExpertCache::new(slots),
                        stats: ExpertCacheStats::default(),
                    }),
                };
                cache.device_cache = Some(device::DeviceCache::new(&cache)?);
                Some(cache)
            }
            None => None,
        };
        tracing::info!(
            experts,
            input,
            local_inter,
            full_inter,
            output,
            host_cache = cache.is_some(),
            mapped_experts = cache.as_ref().is_some_and(|cache| cache.host.is_mapped()),
            "DeepSeek-V4.1 balanced TP expert phases prepared"
        );
        let mapped_prefill_compute_first = cache
            .as_ref()
            .is_some_and(|cache| cache.host.is_mapped())
            && std::env::var_os(MAPPED_PREFILL_COMPUTE_FIRST_ENV).is_some_and(|value| value == "1");
        Ok(Some(Self {
            owners,
            cache,
            input,
            local_inter,
            full_inter,
            output,
            row_bytes: [g.row_bytes, d.row_bytes],
            types: [g.dtype, d.dtype],
            paired_gate_up: g.dtype == PAIRED_GATE_UP_TYPE
                && input == HIDDEN
                && matches!(local_inter, PAIRED_GATE_UP_INTER | 288)
                && std::env::var_os(PAIRED_GATE_UP_ENV).is_some_and(|value| value == "1"),
            prefill_hot_alias: std::env::var_os(PREFILL_HOT_ALIAS_ENV)
                .is_some_and(|value| value == "1"),
            mapped_prefill_compute_first,
        }))
    }

    pub fn cache_graph_compatible(&self) -> bool {
        !self.uses_mapped_host_experts()
    }

    pub fn has_host_cache(&self) -> bool {
        self.cache.is_some()
    }

    pub fn uses_mapped_host_experts(&self) -> bool {
        self.cache
            .as_ref()
            .is_some_and(|cache| cache.host.is_mapped())
    }

    pub fn mapped_staging_bytes() -> usize {
        crate::v100::gguf::host_experts::raw::PINNED_BYTES
    }

    pub fn stats(&self) -> Result<ExpertCacheStats> {
        self.cache
            .as_ref()
            .map_or(Ok(ExpertCacheStats::default()), StagedExperts::stats)
    }

    pub fn prefill_dma_stats(&self) -> Option<(u64, u64, u64, u64)> {
        self.cache
            .as_ref()
            .and_then(StagedExperts::prefill_dma_stats)
    }

    #[doc(hidden)]
    pub fn decode_cache_snapshot(&self) -> Result<Vec<Tensor>> {
        self.cache
            .as_ref()
            .ok_or_else(|| Error::msg("balanced snapshot requires host cache"))?
            .decode_cache_snapshot()
    }

    pub fn gate_up<'a>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<BalancedGateUp<'a>> {
        self.gate_up_inner(x, ids, weights, false)
    }

    pub fn gate_up_verify<'a>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<BalancedGateUp<'a>> {
        self.gate_up_inner(x, ids, weights, true)
    }

    pub fn gate_up_with_shared<'a, S>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        verifying: bool,
        shared_fn: impl FnOnce() -> Result<S>,
    ) -> Result<(BalancedGateUp<'a>, S)> {
        let (tokens, input) = x.dims2()?;
        let (rows, topk) = ids.dims2()?;
        if tokens == 0
            || rows != tokens
            || input != self.input
            || topk == 0
            || ids.dtype() != DType::U32
            || weights.dims() != ids.dims()
            || x.dtype() != DType::F16
        {
            candle_core::bail!("invalid balanced gate/up shapes or dtypes");
        }
        if tokens <= DECODE_TOKENS && topk <= DECODE_TOPK {
            if let Some(cache) = &self.cache {
                let state = cache.state.lock().expect("balanced expert cache");
                let device_cache = cache.device_cache.as_ref().unwrap();
                let (mapped, wait, shared) =
                    device_cache.forward_split_dma_with_shared(cache, ids, shared_fn)?;
                let mut guard = BalancedGateUp {
                    parent: self,
                    activation: Tensor::zeros(1, DType::F16, &candle_core::Device::Cpu)?,
                    phase: Phase::Decode {
                        ids: mapped,
                        wait_down: wait.down,
                    },
                    state: Some(state),
                    tokens,
                    topk,
                };
                let x = aligned(x, VECTOR_BYTES)?;
                let weights = weights.to_dtype(DType::F32)?.contiguous()?;
                let activation = unsafe {
                    Tensor::empty((tokens, topk, self.local_inter), DType::F16, x.device())?
                };
                if wait.gate_up {
                    let stream = x.device().as_cuda_device()?.cuda_stream();
                    device_cache.wait_gate_up_dma(&stream)?;
                }
                let Phase::Decode { ids: mapped, .. } = &guard.phase else {
                    unreachable!();
                };
                self.launch_gate(DecodeGateCall {
                    x: &x,
                    ids: mapped,
                    weights: &weights,
                    act: &activation,
                    tokens,
                    topk,
                    verifying,
                })?;
                guard.activation = activation;
                return Ok((guard, shared));
            }
        }
        if let Some(cache) = &self.cache {
            let call = self.prefill_call(x, ids, weights)?;
            let state = cache.state.lock().expect("balanced expert cache");
            let residency = cache.device_cache.as_ref().unwrap().residency()?;
            return self.host_gate_up_prefill_with_shared(
                call,
                HostPrefillLease { state, residency },
                shared_fn,
            );
        }
        let shared = shared_fn()?;
        let phase = self.gate_up_inner(x, ids, weights, verifying)?;
        Ok((phase, shared))
    }

    fn gate_up_inner<'a>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        verifying: bool,
    ) -> Result<BalancedGateUp<'a>> {
        let (tokens, input) = x.dims2()?;
        let (rows, topk) = ids.dims2()?;
        if tokens == 0
            || rows != tokens
            || input != self.input
            || topk == 0
            || ids.dtype() != DType::U32
            || weights.dims() != ids.dims()
            || x.dtype() != DType::F16
        {
            candle_core::bail!("invalid balanced gate/up shapes or dtypes");
        }
        let state = self
            .cache
            .as_ref()
            .map(|cache| cache.state.lock().expect("balanced expert cache"));
        let (activation, phase) = if tokens <= DECODE_TOKENS && topk <= DECODE_TOPK {
            let mapped = match &self.cache {
                Some(cache) => cache.device_cache.as_ref().unwrap().forward(cache, ids)?,
                None => ids.contiguous()?,
            };
            let x = aligned(x, VECTOR_BYTES)?;
            let weights = weights.to_dtype(DType::F32)?.contiguous()?;
            let activation =
                unsafe { Tensor::empty((tokens, topk, self.local_inter), DType::F16, x.device())? };
            self.launch_gate(DecodeGateCall {
                x: &x,
                ids: &mapped,
                weights: &weights,
                act: &activation,
                tokens,
                topk,
                verifying,
            })?;
            (
                activation,
                Phase::Decode {
                    ids: mapped,
                    wait_down: false,
                },
            )
        } else if let Some(cache) = &self.cache {
            let call = self.prefill_call(x, ids, weights)?;
            let residency = cache.device_cache.as_ref().unwrap().residency()?;
            return self.host_gate_up_prefill(
                call,
                HostPrefillLease {
                    state: state.unwrap(),
                    residency,
                },
            );
        } else {
            return self.resident_gate_up_prefill(self.prefill_call(x, ids, weights)?);
        };
        Ok(BalancedGateUp {
            parent: self,
            activation,
            phase,
            state,
            tokens,
            topk,
        })
    }

    pub fn gate_up_prefill<'a>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<BalancedGateUp<'a>> {
        self.gate_up_prefill_with_shared(x, ids, weights, || Ok(()))
            .map(|(phase, ())| phase)
    }

    pub fn gate_up_prefill_with_shared<'a, S>(
        &'a self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared_fn: impl FnOnce() -> Result<S>,
    ) -> Result<(BalancedGateUp<'a>, S)> {
        let call = self.prefill_call(x, ids, weights)?;
        match &self.cache {
            Some(cache) => {
                let state = cache.state.lock().expect("balanced expert cache");
                let residency = cache.device_cache.as_ref().unwrap().residency()?;
                self.host_gate_up_prefill_with_shared(
                    call,
                    HostPrefillLease { state, residency },
                    shared_fn,
                )
            }
            None => {
                let shared = shared_fn()?;
                Ok((self.resident_gate_up_prefill(call)?, shared))
            }
        }
    }

    fn prefill_call<'a>(
        &self,
        x: &'a Tensor,
        ids: &'a Tensor,
        weights: &'a Tensor,
    ) -> Result<PrefillCall<'a>> {
        let (tokens, input) = x.dims2()?;
        let (rows, topk) = ids.dims2()?;
        if tokens == 0
            || rows != tokens
            || input != self.input
            || topk == 0
            || ids.dtype() != DType::U32
            || weights.dims() != ids.dims()
            || x.dtype() != DType::F16
        {
            candle_core::bail!("invalid balanced prefill shapes or dtypes");
        }
        crate::v100::gguf::uncaptured(&x.device().as_cuda_device()?.cuda_stream())?;
        Ok(PrefillCall {
            x,
            ids,
            weights,
            tokens,
            topk,
        })
    }

    fn host_gate_up_prefill<'a>(
        &'a self,
        call: PrefillCall<'_>,
        lease: HostPrefillLease<'a>,
    ) -> Result<BalancedGateUp<'a>> {
        self.host_gate_up_prefill_with_shared(call, lease, || Ok(()))
            .map(|(phase, ())| phase)
    }

    fn host_gate_up_prefill_with_shared<'a, S>(
        &'a self,
        call: PrefillCall<'_>,
        lease: HostPrefillLease<'a>,
        shared_fn: impl FnOnce() -> Result<S>,
    ) -> Result<(BalancedGateUp<'a>, S)> {
        let PrefillCall {
            x,
            ids,
            weights,
            tokens,
            topk,
        } = call;
        let HostPrefillLease { state, residency } = lease;
        let cache = self.cache.as_ref().unwrap();
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let slots = cache.bank[0].elem_count() / cache.expert_bytes[0];
        let plan = HostPrefillPlan::new(&routes, residency, slots, self.prefill_hot_alias)?;
        let early = if plan.hot.is_empty() {
            1
        } else {
            prefill::BUFFER_COUNT
        };
        let mut prefetched = early.min(plan.staged.len());
        let transport = if prefetched > 0 {
            let mut transport = prefill::Transport::new_planes(cache, [true, true, false])?;
            for (index, batch) in plan.staged.iter().take(prefetched).enumerate() {
                transport.prefetch(index, &batch.experts, &plan.residency)?;
            }
            Some(transport)
        } else {
            None
        };
        let shared = shared_fn()?;
        let indices = PrefillDeviceIndices::new(&plan, topk, x.device())?;
        let weights = weights.to_dtype(DType::F32)?.flatten_all()?;
        let canonical =
            unsafe { Tensor::empty((tokens * topk, self.local_inter), DType::F16, x.device())? };
        let mut tables = Vec::with_capacity(plan.hot.len() + plan.staged.len());
        let mut batch_idx = 0usize;
        let mut gate_up = |_batch: &GroupedBatch, packed: &[Tensor; 3]| -> Result<()> {
            let (offset, count) = indices.offsets[batch_idx];
            batch_idx += 1;
            let routes = indices.routes.narrow(0, offset, count)?;
            let rows = indices.rows.narrow(0, offset, count)?;
            let local = indices.local.narrow(0, offset, count)?;
            let input = x.index_select(&rows, 0)?.reshape((count, 1, self.input))?;
            let weights = weights.index_select(&routes, 0)?.reshape((count, 1))?;
            let (gate, batch_tables) =
                self.owners[0].device_prefill_with_tables(&packed[0], &input, &local, None)?;
            let (up, _) = self.owners[1].device_prefill_with_tables(
                &packed[1],
                &input,
                &local,
                Some(&batch_tables),
            )?;
            tables.push(batch_tables);
            let act = super::super::swiglu_tail(&gate, &up, &weights)?
                .ok_or_else(|| Error::msg("unsupported balanced SwiGLU"))?;
            super::super::scatter_grouped_routes(
                &canonical,
                &act.reshape((count, self.local_inter))?,
                &routes,
            )
        };
        if !plan.hot.is_empty() && !PREFILL_HOT_ALIAS_REPORTED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                hot_groups = plan.hot.len(),
                cold_groups = plan.staged.len(),
                "DeepSeek-V4.1 balanced prefill resident aliases enabled"
            );
        }
        plan.hot.iter().try_for_each(|window| {
            let [gate, up, down] = std::array::from_fn::<_, 3, _>(|plane| {
                bank_slot_window(
                    &cache.bank[plane],
                    cache.expert_bytes[plane],
                    window.first,
                    window.count,
                )
            });
            gate_up(&window.batch, &[gate?, up?, down?])
        })?;
        let traffic = if let Some(mut transport) = transport {
            self.run_staged_batches(&plan, &mut transport, &mut prefetched, &mut gate_up)?;
            transport.finish()?;
            transport.stats()
        } else {
            prefill::DmaStats::default()
        };
        let down_prefetched = prefill::BUFFER_COUNT.min(plan.staged.len());
        let down_transport = if down_prefetched > 0 {
            let mut down_transport = prefill::Transport::new_planes(cache, [false, false, true])?;
            for (index, batch) in plan.staged.iter().take(down_prefetched).enumerate() {
                down_transport.prefetch(index, &batch.experts, &plan.residency)?;
            }
            Some((down_transport, down_prefetched))
        } else {
            None
        };
        Ok((
            BalancedGateUp {
                parent: self,
                activation: canonical.reshape((tokens, topk, self.local_inter))?,
                phase: Phase::Prefill {
                    plan,
                    indices,
                    tables,
                    traffic,
                    down_transport,
                },
                state: Some(state),
                tokens,
                topk,
            },
            shared,
        ))
    }

    fn run_staged_batches(
        &self,
        plan: &HostPrefillPlan,
        transport: &mut prefill::Transport,
        prefetched: &mut usize,
        compute: &mut impl FnMut(&GroupedBatch, &[Tensor; 3]) -> Result<()>,
    ) -> Result<()> {
        for (index, batch) in plan.staged.iter().enumerate() {
            let packed = transport.ready(index, batch.experts.len())?;
            let mut prefetch_next = |transport: &mut prefill::Transport| -> Result<()> {
                if index + 1 == *prefetched {
                    if let Some(next) = plan.staged.get(*prefetched) {
                        transport.prefetch(*prefetched, &next.experts, &plan.residency)?;
                        *prefetched += 1;
                        if self.mapped_prefill_compute_first {
                            MAPPED_PREFILL_COMPUTE_FIRST_REPORTED.call_once(|| {
                                tracing::info!(
                                    "DeepSeek-V4.1 mapped prefill compute-first submitted"
                                );
                            });
                        }
                    }
                }
                Ok(())
            };
            if !self.mapped_prefill_compute_first {
                prefetch_next(transport)?;
            }
            compute(batch, &packed)?;
            transport.consumed(index)?;
            if self.mapped_prefill_compute_first {
                // Mapped staging can fault file pages before it submits the next DMA.
                prefetch_next(transport)?;
            }
        }
        Ok(())
    }

    fn resident_gate_up_prefill<'a>(&'a self, call: PrefillCall<'_>) -> Result<BalancedGateUp<'a>> {
        let PrefillCall {
            x,
            ids,
            weights,
            tokens,
            topk,
        } = call;
        let input = x.reshape((tokens, 1, self.input))?;
        let (activation, scratch) = match PackedGpu::forward_resident_glu_with_scratch(
            &self.owners[0],
            &self.owners[1],
            &input,
            ids,
            weights,
        )? {
            Some((activation, scratch)) => (activation, scratch),
            None => {
                let (gate, up, scratch) = PackedGpu::forward_resident_pair_with_scratch(
                    &self.owners[0],
                    &self.owners[1],
                    &input,
                    ids,
                )?;
                let activation = super::super::swiglu_tail(&gate, &up, weights)?
                    .ok_or_else(|| Error::msg("unsupported balanced SwiGLU"))?;
                (activation, scratch)
            }
        };
        let scratch = scratch.filter(|_| self.owners[0].same_resident_tables(&self.owners[2]));
        Ok(BalancedGateUp {
            parent: self,
            activation,
            phase: Phase::Device(ids.contiguous()?, scratch),
            state: None,
            tokens,
            topk,
        })
    }

    fn planes(&self) -> Result<[u64; 3]> {
        if let Some(cache) = &self.cache {
            let [g, u, d] = cache.bank.each_ref().map(device_ptr::<u8>);
            Ok([g?, u?, d?])
        } else {
            let [g, u, d] = self
                .owners
                .each_ref()
                .map(|owner| owner.tiled_plane().unwrap().raw.ptr());
            Ok([g?, u?, d?])
        }
    }

    fn args(&self, ids: &Tensor, tokens: usize, topk: usize) -> Result<MoeArgs> {
        let [gate, up, down] = self.planes()?;
        Ok(MoeArgs {
            x: std::ptr::null(),
            gate: gate as *const u8,
            up: up as *const u8,
            down: down as *const u8,
            ids: device_ptr::<u32>(ids)? as *const u32,
            route_weights: std::ptr::null(),
            shared_out: std::ptr::null(),
            act: std::ptr::null_mut(),
            out: std::ptr::null_mut(),
            gate_row_bytes: self.row_bytes[0] as u64,
            down_row_bytes: self.row_bytes[1] as u64,
            gate_type: self.types[0],
            down_type: self.types[1],
            tokens: tokens as i32,
            topk: topk as i32,
            hidden: self.input as i32,
            inter: self.local_inter as i32,
        })
    }

    fn retain(&self, tensors: &[&Tensor]) -> Result<bool> {
        let stream = tensors[0].device().as_cuda_device()?.cuda_stream();
        let mut capturing = false;
        for owner in &self.owners {
            capturing |= runtime::retain_iq(owner, &stream)?;
        }
        runtime::retain_graph_tensors(tensors.iter().copied())?;
        Ok(capturing)
    }

    fn launch_gate(&self, call: DecodeGateCall<'_>) -> Result<()> {
        let DecodeGateCall {
            x,
            ids,
            weights,
            act,
            tokens,
            topk,
            verifying,
        } = call;
        let capturing = self.retain(&[x, ids, weights, act])?;
        let mut args = self.args(ids, tokens, topk)?;
        args.x = device_ptr::<f16>(x)? as *const c_void;
        args.route_weights = device_ptr::<f32>(weights)? as *const f32;
        args.act = device_ptr::<f16>(act)? as *mut c_void;
        let stream = x.device().as_cuda_device()?.cuda_stream();
        let paired = self.paired_gate_up
            && verifying
            && !capturing
            && tokens == PAIRED_GATE_UP_TOKENS
            && topk == PAIRED_GATE_UP_TOPK;
        let status = unsafe {
            if paired {
                mistralrs_v100_dsv41_balanced_gate_up_pair(&args, stream.cu_stream())
            } else {
                mistralrs_v100_dsv41_balanced_gate_up(&args, stream.cu_stream())
            }
        };
        if status != 0 {
            candle_core::bail!("balanced gate/up failed with CUDA status {status}");
        }
        if paired {
            PAIRED_GATE_UP_REPORTED.call_once(|| {
                tracing::info!(
                    tokens,
                    topk,
                    input = self.input,
                    local_inter = self.local_inter,
                    gate_type = self.types[0],
                    "DeepSeek-V4.1 paired gate/up launched"
                );
            });
        }
        Ok(())
    }
}

impl BalancedGateUp<'_> {
    pub fn activation(&self) -> &Tensor {
        &self.activation
    }

    pub fn down(mut self, gathered: &Tensor, shared: Option<&Tensor>) -> Result<Tensor> {
        let parent = self.parent;
        if gathered.dtype() != DType::F16
            || gathered.dims() != [self.tokens, self.topk, parent.full_inter]
            || shared.is_some_and(|s| {
                s.dtype() != DType::F16 || s.dims() != [self.tokens, parent.output]
            })
        {
            candle_core::bail!("invalid balanced gathered activation or shared output");
        }
        self.activation = Tensor::zeros(1, DType::F16, &candle_core::Device::Cpu)?;
        let output = match &mut self.phase {
            Phase::Decode { ids, wait_down } => {
                let gathered = aligned(gathered, VECTOR_BYTES)?;
                let out = unsafe {
                    Tensor::empty((self.tokens, parent.output), DType::F32, gathered.device())?
                };
                let mut tensors = vec![&gathered, &*ids, &out];
                tensors.extend(shared);
                parent.retain(&tensors)?;
                let mut args = parent.args(ids, self.tokens, self.topk)?;
                args.hidden = parent.output as i32;
                args.inter = parent.full_inter as i32;
                args.act = device_ptr::<f16>(&gathered)? as *mut c_void;
                args.out = device_ptr::<f32>(&out)? as *mut f32;
                args.shared_out = shared.map_or(Ok(0), device_ptr::<f16>)? as *const c_void;
                let stream = gathered.device().as_cuda_device()?.cuda_stream();
                if *wait_down {
                    if let Some(cache) = &parent.cache {
                        cache
                            .device_cache
                            .as_ref()
                            .unwrap()
                            .wait_down_dma(&stream)?;
                    }
                    *wait_down = false;
                }
                let status =
                    unsafe { mistralrs_v100_dsv41_balanced_down(&args, stream.cu_stream()) };
                if status != 0 {
                    candle_core::bail!("balanced down failed with CUDA status {status}");
                }
                out
            }
            Phase::Device(ids, scratch) => {
                let down = parent.owners[2].forward_resident_with_scratch(
                    gathered,
                    ids,
                    scratch.take(),
                )?;
                super::super::route_sum(&down, shared)?
                    .ok_or_else(|| Error::msg("unsupported balanced route sum"))?
            }
            Phase::Prefill {
                plan,
                indices,
                tables,
                traffic,
                down_transport,
            } => {
                let cache = parent.cache.as_ref().unwrap();
                let (transport, mut prefetched) = match down_transport.take() {
                    Some((transport, prefetched)) => (Some(transport), prefetched),
                    None => (None, 0),
                };
                let canonical = unsafe {
                    Tensor::empty(
                        (self.tokens * self.topk, parent.output),
                        DType::F16,
                        gathered.device(),
                    )?
                };
                let flat = gathered.reshape((self.tokens * self.topk, parent.full_inter))?;
                let mut batch_idx = 0usize;
                let mut down = |_batch: &GroupedBatch, packed: &[Tensor; 3]| -> Result<()> {
                    let (offset, count) = indices.offsets[batch_idx];
                    let batch_tables = &tables[batch_idx];
                    batch_idx += 1;
                    let routes = indices.routes.narrow(0, offset, count)?;
                    let ids = indices.local.narrow(0, offset, count)?;
                    let input =
                        flat.index_select(&routes, 0)?
                            .reshape((count, 1, parent.full_inter))?;
                    let (down, _) = parent.owners[2].device_prefill_with_tables(
                        &packed[2],
                        &input,
                        &ids,
                        Some(batch_tables),
                    )?;
                    let down = down.reshape((count, parent.output))?;
                    super::super::scatter_grouped_routes(&canonical, &down, &routes)
                };
                let hot = plan.hot.iter().try_for_each(|window| {
                    let [gate, up, down_plane] = std::array::from_fn::<_, 3, _>(|plane| {
                        bank_slot_window(
                            &cache.bank[plane],
                            cache.expert_bytes[plane],
                            window.first,
                            window.count,
                        )
                    });
                    down(&window.batch, &[gate?, up?, down_plane?])
                });
                let finish = || {
                    super::super::route_sum(
                        &canonical.reshape((self.tokens, self.topk, parent.output))?,
                        shared,
                    )?
                    .ok_or_else(|| Error::msg("unsupported balanced route sum"))
                };
                let (out, down_stats) = if let Some(mut transport) = transport {
                    hot?;
                    parent.run_staged_batches(plan, &mut transport, &mut prefetched, &mut down)?;
                    let out = finish()?;
                    transport.finish()?;
                    (out, transport.stats())
                } else {
                    let out = hot.and_then(|()| finish());
                    let drained = cache.bank[0].device().synchronize();
                    let out = out?;
                    drained?;
                    (out, prefill::DmaStats::default())
                };
                let state = self.state.as_mut().unwrap();
                state.stats.routes += (self.tokens * self.topk) as u64;
                state.stats.grouped_calls += 1;
                state.stats.grouped_batches += plan.compute_groups() * 2;
                state.stats.dma_groups += traffic.batches + down_stats.batches;
                state.stats.dma_cold_experts += down_stats.cold_experts;
                state.stats.dma_h2d_bytes += traffic.h2d_bytes + down_stats.h2d_bytes;
                state.stats.dma_d2d_bytes += traffic.d2d_bytes + down_stats.d2d_bytes;
                out
            }
            Phase::Cold(phase) => {
                let out = phase.down(parent, gathered, shared, self.tokens, self.topk)?;
                let stats = &mut self.state.as_mut().unwrap().stats;
                stats.routes += (self.tokens * self.topk) as u64;
                stats.grouped_calls += 1;
                stats.grouped_batches += phase.compute_groups() * 2;
                stats.dma_groups += 1;
                stats.dma_cold_experts += phase.cold_experts();
                stats.dma_h2d_bytes += phase.h2d_bytes();
                out
            }
        };
        Ok(output)
    }
}

impl Drop for BalancedGateUp<'_> {
    fn drop(&mut self) {
        if let Phase::Decode {
            ids,
            wait_down: true,
        } = &mut self.phase
        {
            if let Some(cache) = &self.parent.cache {
                if let Ok(cuda) = ids.device().as_cuda_device() {
                    let _ = cache
                        .device_cache
                        .as_ref()
                        .unwrap()
                        .wait_down_dma(&cuda.cuda_stream());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_prefill_aliases_selected_slots_and_stages_only_cold_experts() -> Result<()> {
        let missing = device::MISSING;
        let routes = [0, 3, 2, 0, 1, 3];
        let plan = HostPrefillPlan::new(&routes, vec![1, missing, 0, missing], 2, true)?;
        let window = &plan.hot[0];
        assert_eq!((window.first, window.count), (0, 2));
        assert_eq!(window.batch.routes, [0, 3, 2]);
        assert_eq!(window.batch.indices, [1, 1, 0]);
        assert_eq!(plan.staged[0].experts, [1, 3]);
        assert_eq!(plan.staged[0].routes, [4, 1, 5]);
        assert_eq!(plan.staged[0].indices, [0, 1, 1]);
        assert_eq!(plan.compute_groups(), 2);
        Ok(())
    }

    #[test]
    fn host_prefill_keeps_compact_staging_when_alias_is_off_or_has_holes() -> Result<()> {
        let routes = [0, 2, 0];
        let residency = vec![1, 0, device::MISSING];
        for enabled in [false, true] {
            let plan = HostPrefillPlan::new(&routes, residency.clone(), 2, enabled)?;
            assert!(plan.hot.is_empty());
            assert_eq!(plan.staged[0].experts, [0, 2]);
            assert_eq!(plan.staged[0].routes, [0, 2, 1]);
        }
        Ok(())
    }
}
