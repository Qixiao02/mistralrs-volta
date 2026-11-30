//! Host+hot hybrid SM70 MXFP4 MoE fast runtime: F16 Tensor Core router, unique cold-expert H2D staging, and grouped prefill.

use std::{borrow::Cow, ops::Range};

#[cfg(feature = "v100")]
use std::{
    ptr::NonNull,
    sync::{Arc, Mutex, OnceLock, Weak},
};

#[cfg(feature = "v100")]
use candle_core::{
    cuda_backend::cudarc::driver::{result as cu_result, sys, CudaContext, DevicePtr},
    DType, Device, DeviceLocation, Storage, D,
};
use candle_core::{Result, Tensor};

use super::{
    direct_load::Mxfp4ExpertLinear, layer::Probe, moe::Moe, mxfp4::Mxfp4PackedTile,
    route::RouteSettings,
};

#[cfg(feature = "v100")]
use super::ops::{clamped_swiglu, quant_forward};
#[cfg(feature = "v100")]
use crate::v100::dsv41_moe_mxfp4::{
    self, Mxfp4DownInput, Mxfp4ExpertDevice, Mxfp4GateUpInput, Mxfp4MoeInput,
    Mxfp4PrefillWorkspace, Mxfp4RouteSettings, DEFAULT_PREFILL_MAX_TOKENS, MAX_ROUTE_EXPERTS,
    MAX_TOPK,
};

pub(crate) const ROUTER_GEMV_MAX_TOKENS: usize = 8;
pub(crate) const DEFAULT_STAGING_SLOTS: usize = 64;
pub(crate) const DEFAULT_HYBRID_STAGING_SLOTS: usize = 8;
pub(crate) const DEFAULT_STAGING_RING_DEPTH: usize = 2;
pub(crate) const STAGING_SLOTS_ENV: &str = "MISTRALRS_V100_DSV41_MXFP4_STAGING_SLOTS";
pub(crate) const ROUTE_INDICES_PROBE: &str = "route_indices";
pub(crate) const ROUTE_WEIGHTS_PROBE: &str = "route_weights";

#[cfg(feature = "v100")]
const VALUES_PER_BYTE: usize = 2;
#[cfg(feature = "v100")]
const F32_BYTES: usize = core::mem::size_of::<f32>();
#[cfg(feature = "v100")]
const I32_BYTES: usize = core::mem::size_of::<i32>();
#[cfg(feature = "v100")]
const MXFP4_BLOCK: usize = super::mxfp4::MXFP4_BLOCK;
#[cfg(feature = "v100")]
const X_ALIGN_HALVES: usize = 8;
#[cfg(all(feature = "v100", feature = "nccl"))]
const OVERLAP_BANDS: usize = 4;
#[cfg(all(feature = "v100", feature = "nccl"))]
const OVERLAP_HIDDEN_ALIGN: usize = 512;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mxfp4RuntimeStats {
    pub routes: u64,
    pub cold_subchunks: u64,
    pub cold_fills: u64,
    pub cold_dma_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ColdTileBytes<'a> {
    pub weight: &'a [u8],
    pub scales: &'a [u8],
    pub row_scales_le: &'a [u8],
}

pub(crate) trait ColdExpertSource {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn num_experts(&self) -> usize;
    fn expert_base(&self) -> usize {
        0
    }
    fn total_experts(&self) -> usize {
        self.num_experts()
    }
    fn hot_count(&self) -> usize;
    fn slot_of_expert(&self) -> &[i32];
    fn hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)>;
    #[cfg(feature = "v100")]
    fn take_hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        self.hot_device_tensors()
    }
    fn tile_of_expert(&self, expert: usize) -> Result<Cow<'_, Mxfp4PackedTile>>;
    fn pinned_cold_tile(&self, _cold_idx: usize) -> Option<ColdTileBytes<'_>> {
        None
    }
}

impl ColdExpertSource for Mxfp4ExpertLinear {
    fn rows(&self) -> usize {
        self.rows()
    }

    fn cols(&self) -> usize {
        self.cols()
    }

    fn num_experts(&self) -> usize {
        self.num_experts()
    }

    fn expert_base(&self) -> usize {
        self.expert_base()
    }

    fn total_experts(&self) -> usize {
        self.total_experts()
    }

    fn hot_count(&self) -> usize {
        self.hot_count()
    }

    fn slot_of_expert(&self) -> &[i32] {
        self.slot_of_expert()
    }

    fn hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        self.hot_device_tensors()
    }

    #[cfg(feature = "v100")]
    fn take_hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        self.take_hot_device_tensors()
    }

    fn tile_of_expert(&self, expert: usize) -> Result<Cow<'_, Mxfp4PackedTile>> {
        self.tile_of_expert(expert)
    }

    fn pinned_cold_tile(&self, cold_idx: usize) -> Option<ColdTileBytes<'_>> {
        self.pinned_cold_tile(cold_idx)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagedSubchunkPlan {
    pub token_range: Range<usize>,
    pub ring_frame: usize,
    pub stage_base_slot: usize,
    pub active_slots_end: usize,
    pub unique_cold_experts: Vec<u32>,
    pub cold_pool_indices: Vec<usize>,
    pub remapped_slot_of_expert: Vec<i32>,
}

/// Deduplicates cold expert IDs per batch/subchunk and assigns compact staging ring slots after `hot_slots`.
#[derive(Debug)]
pub(crate) struct ColdStagingPlanner {
    base_slot_of_expert: Vec<i32>,
    hot_only_slot_of_expert: Vec<i32>,
    expert_base: usize,
    total_experts: usize,
    hot_slots_span: usize,
    cold_count: usize,
    staging_cap: usize,
    ring_depth: usize,
    ring_cursor: usize,
    seen_gen: Vec<u32>,
    row_gen: Vec<u32>,
    cur_gen: u32,
}

impl ColdStagingPlanner {
    pub(crate) fn new(
        base_slot_of_expert: Vec<i32>,
        topk: usize,
        requested_staging_slots: usize,
        requested_ring_depth: usize,
    ) -> Result<Self> {
        let total = base_slot_of_expert.len();
        Self::new_with_range(
            base_slot_of_expert,
            topk,
            requested_staging_slots,
            requested_ring_depth,
            0,
            total,
        )
    }

    pub(crate) fn new_with_range(
        base_slot_of_expert: Vec<i32>,
        topk: usize,
        requested_staging_slots: usize,
        requested_ring_depth: usize,
        expert_base: usize,
        total_experts: usize,
    ) -> Result<Self> {
        let num_experts = base_slot_of_expert.len();
        if num_experts == 0
            || total_experts == 0
            || expert_base + num_experts > total_experts
            || topk == 0
            || topk > total_experts
        {
            candle_core::bail!(
                "invalid cold staging planner parameters: local={num_experts}, base={expert_base}, total={total_experts}, topk={topk}"
            );
        }
        let mut hot_slots_span = 0usize;
        let mut cold_count = 0usize;
        let mut hot_only_slot_of_expert = Vec::with_capacity(num_experts);
        for &slot in &base_slot_of_expert {
            if slot >= 0 {
                hot_slots_span = hot_slots_span.max(slot as usize + 1);
                hot_only_slot_of_expert.push(slot);
            } else {
                cold_count += 1;
                hot_only_slot_of_expert.push(-1);
            }
        }
        let (staging_cap, ring_depth) = if cold_count == 0 {
            (0, 0)
        } else {
            let min_needed = topk.min(cold_count);
            let cap = requested_staging_slots.max(min_needed).min(cold_count);
            (cap, requested_ring_depth.max(1))
        };
        Ok(Self {
            base_slot_of_expert,
            hot_only_slot_of_expert,
            expert_base,
            total_experts,
            hot_slots_span,
            cold_count,
            staging_cap,
            ring_depth,
            ring_cursor: 0,
            seen_gen: vec![0; num_experts],
            row_gen: vec![0; num_experts],
            cur_gen: 1,
        })
    }

    pub(crate) fn num_experts(&self) -> usize {
        self.base_slot_of_expert.len()
    }

    pub(crate) fn hot_slots_span(&self) -> usize {
        self.hot_slots_span
    }

    pub(crate) fn cold_count(&self) -> usize {
        self.cold_count
    }

    pub(crate) fn staging_cap(&self) -> usize {
        self.staging_cap
    }

    pub(crate) fn ring_depth(&self) -> usize {
        self.ring_depth
    }

    pub(crate) fn total_device_slots(&self) -> usize {
        self.hot_slots_span + self.ring_depth * self.staging_cap
    }

    pub(crate) fn hot_only_slot_of_expert(&self) -> &[i32] {
        &self.hot_only_slot_of_expert
    }

    fn bump_gen(gen_val: &mut u32, table: &mut [u32]) -> u32 {
        if *gen_val == u32::MAX {
            table.fill(0);
            *gen_val = 1;
        } else {
            *gen_val += 1;
        }
        *gen_val
    }

    fn build_subchunk(
        &mut self,
        token_range: Range<usize>,
        unique_cold_experts: Vec<u32>,
    ) -> StagedSubchunkPlan {
        if unique_cold_experts.is_empty() {
            return StagedSubchunkPlan {
                token_range,
                ring_frame: self.ring_cursor,
                stage_base_slot: self.hot_slots_span,
                active_slots_end: self.hot_slots_span,
                unique_cold_experts,
                cold_pool_indices: Vec::new(),
                remapped_slot_of_expert: self.hot_only_slot_of_expert.clone(),
            };
        }
        let ring_frame = self.ring_cursor;
        self.ring_cursor = (self.ring_cursor + 1) % self.ring_depth;
        let stage_base_slot = self.hot_slots_span + ring_frame * self.staging_cap;
        let active_slots_end = stage_base_slot + unique_cold_experts.len();
        let mut remapped = self.hot_only_slot_of_expert.clone();
        let mut cold_pool_indices = Vec::with_capacity(unique_cold_experts.len());
        for (idx, &local_eid) in unique_cold_experts.iter().enumerate() {
            let raw_slot = self.base_slot_of_expert[local_eid as usize];
            debug_assert!(raw_slot < 0);
            cold_pool_indices.push((-1 - raw_slot) as usize);
            remapped[local_eid as usize] = (stage_base_slot + idx) as i32;
        }
        StagedSubchunkPlan {
            token_range,
            ring_frame,
            stage_base_slot,
            active_slots_end,
            unique_cold_experts,
            cold_pool_indices,
            remapped_slot_of_expert: remapped,
        }
    }

    pub(crate) fn plan_batch(
        &mut self,
        ids: &[u32],
        tokens: usize,
        topk: usize,
    ) -> Result<Vec<StagedSubchunkPlan>> {
        if ids.len() != tokens * topk {
            candle_core::bail!(
                "route ids length {} mismatches tokens={tokens} * topk={topk}",
                ids.len()
            );
        }
        if tokens == 0 {
            return Ok(Vec::new());
        }
        let local_experts = self.base_slot_of_expert.len();
        let total_experts = self.total_experts;
        let expert_base = self.expert_base;
        if self.cold_count == 0 {
            for &eid in ids {
                if (eid as usize) >= total_experts {
                    candle_core::bail!("routed expert id {eid} out of range {total_experts}");
                }
            }
            return Ok(vec![StagedSubchunkPlan {
                token_range: 0..tokens,
                ring_frame: 0,
                stage_base_slot: self.hot_slots_span,
                active_slots_end: self.hot_slots_span,
                unique_cold_experts: Vec::new(),
                cold_pool_indices: Vec::new(),
                remapped_slot_of_expert: self.hot_only_slot_of_expert.clone(),
            }]);
        }

        let mut plans = Vec::new();
        let mut sub_start = 0usize;
        let mut cur_cold: Vec<u32> = Vec::with_capacity(self.staging_cap);
        let mut chunk_mark = Self::bump_gen(&mut self.cur_gen, &mut self.seen_gen);
        let mut row_stamp = 0u32;

        for t in 0..tokens {
            let row = &ids[t * topk..(t + 1) * topk];
            let rmark = Self::bump_gen(&mut row_stamp, &mut self.row_gen);
            let mut new_cold_in_row = 0usize;
            for &eid in row {
                let g = eid as usize;
                if g >= total_experts {
                    candle_core::bail!("routed expert id {eid} out of range {total_experts}");
                }
                if g < expert_base || g >= expert_base + local_experts {
                    continue;
                }
                let e = g - expert_base;
                if self.base_slot_of_expert[e] < 0
                    && self.seen_gen[e] != chunk_mark
                    && self.row_gen[e] != rmark
                {
                    self.row_gen[e] = rmark;
                    new_cold_in_row += 1;
                }
            }

            if cur_cold.len() + new_cold_in_row > self.staging_cap && t > sub_start {
                let finished =
                    std::mem::replace(&mut cur_cold, Vec::with_capacity(self.staging_cap));
                plans.push(self.build_subchunk(sub_start..t, finished));
                sub_start = t;
                chunk_mark = Self::bump_gen(&mut self.cur_gen, &mut self.seen_gen);
            }

            for &eid in row {
                let g = eid as usize;
                if g < expert_base || g >= expert_base + local_experts {
                    continue;
                }
                let e = g - expert_base;
                if self.base_slot_of_expert[e] < 0 && self.seen_gen[e] != chunk_mark {
                    self.seen_gen[e] = chunk_mark;
                    cur_cold.push(e as u32);
                }
            }
        }

        plans.push(self.build_subchunk(sub_start..tokens, cur_cold));
        Ok(plans)
    }
}

#[cfg(feature = "v100")]
fn configured_staging_slots(has_hot: bool) -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let explicit = *OVERRIDE.get_or_init(|| {
        std::env::var(STAGING_SLOTS_ENV)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 1)
    });
    explicit.unwrap_or(if has_hot {
        DEFAULT_HYBRID_STAGING_SLOTS
    } else {
        DEFAULT_STAGING_SLOTS
    })
}

#[cfg(feature = "v100")]
fn raw_dev_ptr(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::U8 => ptr!(u8),
        DType::F32 => ptr!(f32),
        DType::I32 => ptr!(i32),
        DType::U32 => ptr!(u32),
        DType::F16 => ptr!(half::f16),
        other => candle_core::bail!("unsupported dtype {other:?} for raw device pointer"),
    })
}

#[cfg(feature = "v100")]
struct PinnedStagingSlot {
    ptr: NonNull<u8>,
    cap: usize,
    event: sys::CUevent,
    context: Arc<CudaContext>,
}

// Safety: host pointer and CUDA event are owned exclusively under a Mutex and synchronized before drop.
#[cfg(feature = "v100")]
unsafe impl Send for PinnedStagingSlot {}
#[cfg(feature = "v100")]
unsafe impl Sync for PinnedStagingSlot {}

#[cfg(feature = "v100")]
impl PinnedStagingSlot {
    fn new(context: &Arc<CudaContext>, cap: usize) -> Result<Self> {
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let alloc_len = cap.max(16);
        let mut raw_host: *mut core::ffi::c_void = core::ptr::null_mut();
        unsafe { sys::cuMemHostAlloc(&mut raw_host, alloc_len, sys::CU_MEMHOSTALLOC_PORTABLE) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        let Some(ptr) = NonNull::new(raw_host.cast::<u8>()) else {
            candle_core::bail!("cuMemHostAlloc returned null pointer");
        };
        let mut event: sys::CUevent = core::ptr::null_mut();
        let created = unsafe {
            sys::cuEventCreate(
                &mut event,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            )
        }
        .result();
        if let Err(err) = created {
            unsafe {
                let _ = sys::cuMemFreeHost(raw_host);
            }
            return Err(candle_core::Error::wrap(err));
        }
        Ok(Self {
            ptr,
            cap: alloc_len,
            event,
            context: context.clone(),
        })
    }

    fn wait(&self) -> Result<()> {
        unsafe { sys::cuEventSynchronize(self.event) }
            .result()
            .map_err(candle_core::Error::wrap)
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.cap);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    fn record(&self, stream: sys::CUstream) -> Result<()> {
        unsafe { sys::cuEventRecord(self.event, stream) }
            .result()
            .map_err(candle_core::Error::wrap)
    }
}

#[cfg(feature = "v100")]
impl Drop for PinnedStagingSlot {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        unsafe {
            let _ = sys::cuEventSynchronize(self.event);
            let _ = sys::cuEventDestroy_v2(self.event);
            let _ = sys::cuMemFreeHost(self.ptr.as_ptr().cast());
        }
    }
}

#[cfg(feature = "v100")]
struct StagedProjBank {
    device_bank: Mxfp4ExpertDevice,
    w_tile_bytes: usize,
    s_tile_bytes: usize,
    r_tile_bytes: usize,
}

#[cfg(feature = "v100")]
impl StagedProjBank {
    fn from_source<S: ColdExpertSource>(
        src: &S,
        total_slots: usize,
        hot_slots_span: usize,
        has_cold: bool,
        identity_hot_slots: bool,
        hot_only_map: Option<&Tensor>,
        device: &Device,
    ) -> Result<Self> {
        let rows = src.rows();
        let cols = src.cols();
        let w_tile_bytes = rows * (cols / VALUES_PER_BYTE);
        let s_tile_bytes = rows * (cols / MXFP4_BLOCK);
        let r_tile_bytes = rows * F32_BYTES;

        let device_bank = if !has_cold {
            let Some((w, s, rs)) = src.hot_device_tensors() else {
                candle_core::bail!("all-hot MXFP4 layer is missing device expert tensors");
            };
            let bank = Mxfp4ExpertDevice::new(w, s, rs, hot_slots_span, rows, cols)?;
            if identity_hot_slots {
                bank
            } else if let Some(map) = hot_only_map {
                bank.with_slot_of_expert(map.clone())?
            } else {
                bank
            }
        } else {
            let stream = device.as_cuda_device()?.cuda_stream();
            stream
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            // Safety: hot prefix is initialized below via D2D copy; cold staging slots are filled before kernel read.
            let (weight, scales, row_scales) = unsafe {
                (
                    Tensor::empty((total_slots, w_tile_bytes), DType::U8, device)?,
                    Tensor::empty((total_slots, s_tile_bytes), DType::U8, device)?,
                    Tensor::empty((total_slots, rows), DType::F32, device)?,
                )
            };
            if hot_slots_span > 0 {
                let Some((hw, hs, hrs)) = src.take_hot_device_tensors() else {
                    candle_core::bail!("hybrid MXFP4 layer missing hot device tensors");
                };
                unsafe {
                    cu_result::memcpy_dtod_async(
                        raw_dev_ptr(&weight)?,
                        raw_dev_ptr(&hw)?,
                        hot_slots_span * w_tile_bytes,
                        stream.cu_stream(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    cu_result::memcpy_dtod_async(
                        raw_dev_ptr(&scales)?,
                        raw_dev_ptr(&hs)?,
                        hot_slots_span * s_tile_bytes,
                        stream.cu_stream(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    cu_result::memcpy_dtod_async(
                        raw_dev_ptr(&row_scales)?,
                        raw_dev_ptr(&hrs)?,
                        hot_slots_span * r_tile_bytes,
                        stream.cu_stream(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                }
                // Release pre-load hot buffers before allocating the next projection bank.
                stream.synchronize().map_err(candle_core::Error::wrap)?;
                drop((hw, hs, hrs));
            }
            Mxfp4ExpertDevice::new(weight, scales, row_scales, total_slots, rows, cols)?
        };

        let device_bank = device_bank.with_expert_range(src.expert_base(), src.total_experts())?;

        Ok(Self {
            device_bank,
            w_tile_bytes,
            s_tile_bytes,
            r_tile_bytes,
        })
    }

    fn per_tile_bytes(&self) -> usize {
        self.w_tile_bytes + self.s_tile_bytes + self.r_tile_bytes
    }

    fn stage_into_slot_range<S: ColdExpertSource>(
        &self,
        src: &S,
        plan: &StagedSubchunkPlan,
        bounce: Option<&mut PinnedStagingSlot>,
        bounce_offset: usize,
        stream: sys::CUstream,
    ) -> Result<(u64, bool)> {
        let count = plan.unique_cold_experts.len();
        if count == 0 {
            return Ok((0, false));
        }
        let dst_w_base = raw_dev_ptr(&self.device_bank.weight)?
            + (plan.stage_base_slot * self.w_tile_bytes) as u64;
        let dst_s_base = raw_dev_ptr(&self.device_bank.scales)?
            + (plan.stage_base_slot * self.s_tile_bytes) as u64;
        let dst_r_base = raw_dev_ptr(&self.device_bank.row_scales)?
            + (plan.stage_base_slot * self.r_tile_bytes) as u64;
        let total_bytes = (count * self.per_tile_bytes()) as u64;

        if src.pinned_cold_tile(plan.cold_pool_indices[0]).is_some() {
            let mut idx = 0usize;
            while idx < count {
                let first_pool = plan.cold_pool_indices[idx];
                let mut run = 1usize;
                while idx + run < count && plan.cold_pool_indices[idx + run] == first_pool + run {
                    run += 1;
                }
                let slice0 = src
                    .pinned_cold_tile(first_pool)
                    .expect("pinned cold tile verified");
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_w_base + (idx * self.w_tile_bytes) as u64,
                        slice0.weight.as_ptr().cast(),
                        run * self.w_tile_bytes,
                        stream,
                    )
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_s_base + (idx * self.s_tile_bytes) as u64,
                        slice0.scales.as_ptr().cast(),
                        run * self.s_tile_bytes,
                        stream,
                    )
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_r_base + (idx * self.r_tile_bytes) as u64,
                        slice0.row_scales_le.as_ptr().cast(),
                        run * self.r_tile_bytes,
                        stream,
                    )
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                }
                idx += run;
            }
            return Ok((total_bytes, false));
        }

        let Some(slot) = bounce else {
            candle_core::bail!("missing pinned bounce slot for cold expert staging");
        };
        let w_span = count * self.w_tile_bytes;
        let s_span = count * self.s_tile_bytes;
        let r_span = count * self.r_tile_bytes;
        let total_span = w_span + s_span + r_span;
        let buf = &mut slot.as_mut_slice(bounce_offset + total_span)[bounce_offset..];
        let (w_dst, rest) = buf.split_at_mut(w_span);
        let (s_dst, r_dst) = rest.split_at_mut(s_span);

        for (i, &eid) in plan.unique_cold_experts.iter().enumerate() {
            let tile = src.tile_of_expert(eid as usize)?;
            w_dst[i * self.w_tile_bytes..(i + 1) * self.w_tile_bytes].copy_from_slice(&tile.weight);
            s_dst[i * self.s_tile_bytes..(i + 1) * self.s_tile_bytes].copy_from_slice(&tile.scales);
            let r_slice = &mut r_dst[i * self.r_tile_bytes..(i + 1) * self.r_tile_bytes];
            for (dst_chunk, &rs) in r_slice.chunks_exact_mut(F32_BYTES).zip(&tile.row_scales) {
                dst_chunk.copy_from_slice(&rs.to_le_bytes());
            }
        }

        let host_base = unsafe { slot.ptr.as_ptr().add(bounce_offset) };
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst_w_base, host_base.cast(), w_span, stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyHtoDAsync_v2(dst_s_base, host_base.add(w_span).cast(), s_span, stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyHtoDAsync_v2(
                dst_r_base,
                host_base.add(w_span + s_span).cast(),
                r_span,
                stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
        Ok((total_bytes, true))
    }
}

#[cfg(feature = "v100")]
type SharedWorkspaceKey = (DeviceLocation, usize, usize, usize, usize);

#[cfg(feature = "v100")]
struct SharedWorkspaceEntry {
    key: SharedWorkspaceKey,
    ws: Weak<Mxfp4PrefillWorkspace>,
}

#[cfg(feature = "v100")]
fn shared_prefill_workspace(
    max_tokens: usize,
    topk: usize,
    inter: usize,
    slots: usize,
    device: &Device,
) -> Result<Arc<Mxfp4PrefillWorkspace>> {
    static WORKSPACES: OnceLock<Mutex<Vec<SharedWorkspaceEntry>>> = OnceLock::new();
    let key: SharedWorkspaceKey = (device.location(), max_tokens, topk, inter, slots);
    let pool = WORKSPACES.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = pool.lock().expect("MXFP4 shared prefill workspace lock");
    let mut live = None;
    guard.retain(|entry| match entry.ws.upgrade() {
        Some(ws) => {
            if entry.key == key && live.is_none() {
                live = Some(ws);
            }
            true
        }
        None => false,
    });
    if let Some(ws) = live {
        return Ok(ws);
    }
    let ws = Arc::new(Mxfp4PrefillWorkspace::new(
        max_tokens, topk, inter, slots, device,
    )?);
    guard.push(SharedWorkspaceEntry {
        key,
        ws: Arc::downgrade(&ws),
    });
    Ok(ws)
}

#[cfg(feature = "v100")]
struct RuntimeMutState {
    planner: ColdStagingPlanner,
    bounce_ring: Vec<PinnedStagingSlot>,
    stats: Mxfp4RuntimeStats,
}

#[cfg(feature = "v100")]
pub struct Mxfp4FastRuntime {
    router_f16: Tensor,
    router_f16_t: Tensor,
    bias_f32: Tensor,
    route: Mxfp4RouteSettings,
    swiglu_limit: f32,
    w1: StagedProjBank,
    w3: StagedProjBank,
    w2: StagedProjBank,
    hot_only_slot_map: Option<Tensor>,
    ring_slot_maps: Vec<Tensor>,
    workspace: Arc<Mxfp4PrefillWorkspace>,
    has_cold: bool,
    state: Mutex<RuntimeMutState>,
}

#[cfg(not(feature = "v100"))]
pub struct Mxfp4FastRuntime {
    _private: (),
}

#[cfg(feature = "v100")]
impl Mxfp4FastRuntime {
    pub(crate) fn prepare<S: ColdExpertSource>(
        router: &Tensor,
        bias: &[f32],
        route: RouteSettings,
        swiglu_limit: f32,
        w1_src: &S,
        w3_src: &S,
        w2_src: &S,
    ) -> Result<Self> {
        let device = router.device();
        if !device.is_cuda() {
            candle_core::bail!("Mxfp4FastRuntime requires a CUDA device");
        }
        let (r_experts, hidden) = router.dims2()?;
        let inter = w1_src.rows();
        if r_experts != route.experts
            || r_experts == 0
            || r_experts > MAX_ROUTE_EXPERTS
            || route.topk == 0
            || route.topk > MAX_TOPK
            || bias.len() != r_experts
        {
            candle_core::bail!(
                "unsupported MXFP4 fast router geometry: router={:?}, bias={}, route={route:?}",
                router.dims(),
                bias.len()
            );
        }
        let out_hidden = w2_src.rows();
        let down_inter = w2_src.cols();
        let local_experts = w1_src.num_experts();
        let expert_base = w1_src.expert_base();
        if w1_src.cols() != hidden
            || w3_src.rows() != inter
            || w3_src.cols() != hidden
            || out_hidden == 0
            || down_inter < inter
            || w1_src.total_experts() != r_experts
            || w3_src.total_experts() != r_experts
            || w2_src.total_experts() != r_experts
            || w3_src.num_experts() != local_experts
            || w2_src.num_experts() != local_experts
            || w3_src.expert_base() != expert_base
            || w2_src.expert_base() != expert_base
            || w1_src.hot_count() != w3_src.hot_count()
            || w1_src.hot_count() != w2_src.hot_count()
            || w1_src.slot_of_expert() != w3_src.slot_of_expert()
            || w1_src.slot_of_expert() != w2_src.slot_of_expert()
        {
            candle_core::bail!("mismatched MXFP4 expert projection banks for Mxfp4FastRuntime");
        }
        if !dsv41_moe_mxfp4::supported(route.topk, hidden, inter)
            || !dsv41_moe_mxfp4::supported(route.topk, out_hidden, down_inter)
        {
            candle_core::bail!(
                "SM70 MXFP4 kernel does not support topk={}, gate_up={inter}x{hidden}, down={out_hidden}x{down_inter}",
                route.topk
            );
        }

        let planner = ColdStagingPlanner::new_with_range(
            w1_src.slot_of_expert().to_vec(),
            route.topk,
            configured_staging_slots(w1_src.hot_count() > 0),
            DEFAULT_STAGING_RING_DEPTH,
            expert_base,
            r_experts,
        )?;
        let has_cold = planner.cold_count() > 0;
        let total_slots = planner.total_device_slots();
        let hot_slots_span = planner.hot_slots_span();
        let identity_hot = !has_cold
            && planner
                .hot_only_slot_of_expert()
                .iter()
                .enumerate()
                .all(|(i, &s)| s == i as i32);

        let hot_only_slot_map = if identity_hot {
            None
        } else {
            Some(Tensor::from_slice(
                planner.hot_only_slot_of_expert(),
                local_experts,
                device,
            )?)
        };

        let mut ring_slot_maps = Vec::with_capacity(planner.ring_depth());
        for _ in 0..planner.ring_depth() {
            // Safety: async H2D overwrites all local_experts i32 entries before kernel launch.
            let slot_dev = unsafe { Tensor::empty(local_experts, DType::I32, device)? };
            ring_slot_maps.push(slot_dev);
        }

        let w1 = StagedProjBank::from_source(
            w1_src,
            total_slots,
            hot_slots_span,
            has_cold,
            identity_hot,
            hot_only_slot_map.as_ref(),
            device,
        )?;
        let w3 = StagedProjBank::from_source(
            w3_src,
            total_slots,
            hot_slots_span,
            has_cold,
            identity_hot,
            hot_only_slot_map.as_ref(),
            device,
        )?;
        let w2 = StagedProjBank::from_source(
            w2_src,
            total_slots,
            hot_slots_span,
            has_cold,
            identity_hot,
            hot_only_slot_map.as_ref(),
            device,
        )?;

        let router_f16 = router.to_dtype(DType::F16)?.contiguous()?;
        let router_f16_t = router_f16.t()?;
        let bias_f32 = Tensor::from_slice(bias, r_experts, device)?;
        let workspace = shared_prefill_workspace(
            DEFAULT_PREFILL_MAX_TOKENS,
            route.topk,
            inter,
            total_slots.max(1),
            device,
        )?;

        Ok(Self {
            router_f16,
            router_f16_t,
            bias_f32,
            route: route.into(),
            swiglu_limit,
            w1,
            w3,
            w2,
            hot_only_slot_map,
            ring_slot_maps,
            workspace,
            has_cold,
            state: Mutex::new(RuntimeMutState {
                planner,
                bounce_ring: Vec::new(),
                stats: Mxfp4RuntimeStats::default(),
            }),
        })
    }

    pub fn router_f16(&self) -> &Tensor {
        &self.router_f16
    }

    pub fn has_cold_experts(&self) -> bool {
        self.has_cold
    }

    pub fn stats(&self) -> Mxfp4RuntimeStats {
        self.state
            .lock()
            .expect("MXFP4 fast runtime state lock")
            .stats
    }

    /// Computes router logits without casting activations or weights to F32 on prefill (`T > 8`).
    pub fn router_logits(&self, x_f16: &Tensor) -> Result<Tensor> {
        let tokens = x_f16.dim(0)?;
        if tokens <= ROUTER_GEMV_MAX_TOKENS {
            if let Some(logits) = mistralrs_quant::v100_dsv41_gemv(x_f16, &self.router_f16, true)? {
                return Ok(logits);
            }
        }
        x_f16.matmul(&self.router_f16_t)
    }

    pub fn route(&self, x_f16: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = self.router_logits(x_f16)?;
        dsv41_moe_mxfp4::route_topk(&logits, Some(&self.bias_f32), self.route)
    }

    fn ensure_bounce_ring(&self, st: &mut RuntimeMutState, pinned_cold_source: bool) -> Result<()> {
        if !st.bounce_ring.is_empty() || st.planner.ring_depth() == 0 {
            return Ok(());
        }
        let context = self
            .router_f16
            .device()
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .clone();
        let slot_map_bytes = st.planner.num_experts() * I32_BYTES;
        let tile_bounce_bytes = if pinned_cold_source {
            0
        } else {
            st.planner.staging_cap()
                * (self.w1.per_tile_bytes() + self.w3.per_tile_bytes() + self.w2.per_tile_bytes())
        };
        let per_frame_bytes = slot_map_bytes + tile_bounce_bytes;
        for _ in 0..st.planner.ring_depth() {
            st.bounce_ring
                .push(PinnedStagingSlot::new(&context, per_frame_bytes)?);
        }
        Ok(())
    }

    fn stage_subchunk_banks<S: ColdExpertSource>(
        &self,
        st: &mut RuntimeMutState,
        plan: &StagedSubchunkPlan,
        sources: (&S, &S, &S),
    ) -> Result<(Mxfp4ExpertDevice, Mxfp4ExpertDevice, Mxfp4ExpertDevice)> {
        if plan.unique_cold_experts.is_empty() {
            let map = self.hot_only_slot_map.clone();
            return Ok((
                self.w1
                    .device_bank
                    .prefix_slots_view(plan.active_slots_end, map.clone())?,
                self.w3
                    .device_bank
                    .prefix_slots_view(plan.active_slots_end, map.clone())?,
                self.w2
                    .device_bank
                    .prefix_slots_view(plan.active_slots_end, map)?,
            ));
        }

        let pinned_cold_source = plan.cold_pool_indices.first().is_some_and(|&first| {
            sources.0.pinned_cold_tile(first).is_some()
                && sources.1.pinned_cold_tile(first).is_some()
                && sources.2.pinned_cold_tile(first).is_some()
        });
        self.ensure_bounce_ring(st, pinned_cold_source)?;
        let cuda_stream = self.router_f16.device().as_cuda_device()?.cuda_stream();
        cuda_stream
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let cu_stream = cuda_stream.cu_stream();
        let slot_dev = &self.ring_slot_maps[plan.ring_frame];
        let map_bytes = plan.remapped_slot_of_expert.len() * I32_BYTES;

        let bounce_slot = &mut st.bounce_ring[plan.ring_frame];
        bounce_slot.wait()?;
        {
            let dst_map = bounce_slot.as_mut_slice(map_bytes);
            for (chunk, &v) in dst_map
                .chunks_exact_mut(I32_BYTES)
                .zip(&plan.remapped_slot_of_expert)
            {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    raw_dev_ptr(slot_dev)?,
                    bounce_slot.ptr.as_ptr().cast(),
                    map_bytes,
                    cu_stream,
                )
                .result()
                .map_err(candle_core::Error::wrap)?;
            }
        }

        let count = plan.unique_cold_experts.len();
        let off1 = map_bytes;
        let off3 = off1 + count * self.w1.per_tile_bytes();
        let off2 = off3 + count * self.w3.per_tile_bytes();

        let (b1, _) =
            self.w1
                .stage_into_slot_range(sources.0, plan, Some(bounce_slot), off1, cu_stream)?;
        let (b3, _) =
            self.w3
                .stage_into_slot_range(sources.1, plan, Some(bounce_slot), off3, cu_stream)?;
        let (b2, _) =
            self.w2
                .stage_into_slot_range(sources.2, plan, Some(bounce_slot), off2, cu_stream)?;
        bounce_slot.record(cu_stream)?;

        st.stats.cold_subchunks += 1;
        st.stats.cold_fills += count as u64;
        st.stats.cold_dma_bytes += b1 + b3 + b2 + map_bytes as u64;

        let map = Some(slot_dev.clone());
        Ok((
            self.w1
                .device_bank
                .prefix_slots_view(plan.active_slots_end, map.clone())?,
            self.w3
                .device_bank
                .prefix_slots_view(plan.active_slots_end, map.clone())?,
            self.w2
                .device_bank
                .prefix_slots_view(plan.active_slots_end, map)?,
        ))
    }

    pub(crate) fn forward_routed<S: ColdExpertSource>(
        &self,
        x_f16: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        shared_out: Option<&Tensor>,
        cold_sources: Option<(&S, &S, &S)>,
    ) -> Result<Tensor> {
        let (tokens, _hidden) = x_f16.dims2()?;
        let (_, topk) = ids.dims2()?;
        if tokens == 0 {
            return Tensor::zeros((0, self.w2.device_bank.rows), DType::F32, x_f16.device());
        }

        if !self.has_cold {
            self.state
                .lock()
                .expect("MXFP4 fast runtime state lock")
                .stats
                .routes += (tokens * topk) as u64;
            return dsv41_moe_mxfp4::moe_forward_with_workspace(
                &Mxfp4MoeInput {
                    x: x_f16,
                    w1: &self.w1.device_bank,
                    w3: &self.w3.device_bank,
                    w2: &self.w2.device_bank,
                    ids,
                    topk_weights: weights,
                    slot_of_expert: None,
                    shared_out,
                    swiglu_limit: self.swiglu_limit,
                    fold_weight: true,
                },
                &self.workspace,
            );
        }

        let Some(sources) = cold_sources else {
            candle_core::bail!("hybrid MXFP4 layer requires cold expert sources for staging");
        };
        let ids_host = ids.flatten_all()?.to_vec1::<u32>()?;
        let mut guard = self.state.lock().expect("MXFP4 fast runtime state lock");
        guard.stats.routes += ids_host.len() as u64;
        let plans = guard.planner.plan_batch(&ids_host, tokens, topk)?;

        let mut parts = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sub_len = plan.token_range.len();
            let (w1_view, w3_view, w2_view) =
                self.stage_subchunk_banks(&mut guard, plan, sources)?;
            let x_sub = if plans.len() == 1 {
                x_f16.clone()
            } else {
                x_f16.narrow(0, plan.token_range.start, sub_len)?
            };
            let ids_sub = if plans.len() == 1 {
                ids.clone()
            } else {
                ids.narrow(0, plan.token_range.start, sub_len)?
            };
            let weights_sub = if plans.len() == 1 {
                weights.clone()
            } else {
                weights.narrow(0, plan.token_range.start, sub_len)?
            };
            let shared_sub = match shared_out {
                Some(sh) if plans.len() == 1 => Some(sh.clone()),
                Some(sh) => Some(sh.narrow(0, plan.token_range.start, sub_len)?),
                None => None,
            };
            let out_sub = dsv41_moe_mxfp4::moe_forward_with_workspace(
                &Mxfp4MoeInput {
                    x: &x_sub,
                    w1: &w1_view,
                    w3: &w3_view,
                    w2: &w2_view,
                    ids: &ids_sub,
                    topk_weights: &weights_sub,
                    slot_of_expert: None,
                    shared_out: shared_sub.as_ref(),
                    swiglu_limit: self.swiglu_limit,
                    fold_weight: true,
                },
                &self.workspace,
            )?;
            parts.push(out_sub);
        }
        drop(guard);

        if parts.len() == 1 {
            Ok(parts.pop().expect("single subchunk output"))
        } else {
            Tensor::cat(&parts, 0)
        }
    }

    fn shared_partial(moe: &Moe, x_f16: &Tensor) -> Result<Tensor> {
        let act = match mistralrs_quant::v100_dsv41_gate_up(
            x_f16,
            moe.shared.gate.as_ref(),
            moe.shared.up.as_ref(),
            moe.shared_limit,
        )? {
            Some(act) => act,
            None => {
                let gate = quant_forward(&moe.shared.gate, x_f16)?;
                let up = quant_forward(&moe.shared.up, x_f16)?;
                clamped_swiglu(&gate, &up, moe.shared_limit)?.to_dtype(DType::F16)?
            }
        };
        let act = match &moe.balanced_tp {
            Some(tp) => tp.gather_activation(&act)?,
            None => act,
        };
        moe.shared.down.forward(&act)
    }

    pub(crate) fn forward_moe<S: ColdExpertSource>(
        &self,
        moe: &Moe,
        x: &Tensor,
        start: usize,
        probe: Probe<'_>,
        cold_sources: Option<(&S, &S, &S)>,
    ) -> Result<Tensor> {
        let tokens = x.dim(0)?;
        let x_f16 = x.to_dtype(DType::F16)?.contiguous()?;
        let (ids, weights) = match &moe.route_replay {
            Some(replay) => replay.rows(start, tokens)?,
            None => self.route(&x_f16)?,
        };
        probe(ROUTE_INDICES_PROBE, &ids)?;
        probe(ROUTE_WEIGHTS_PROBE, &weights)?;

        let shared = Self::shared_partial(moe, &x_f16)?;
        if let Some(tp) = &moe.balanced_tp {
            if !self.has_cold {
                let act = dsv41_moe_mxfp4::moe_gate_up_swiglu(&Mxfp4GateUpInput {
                    x: &x_f16,
                    w1: &self.w1.device_bank,
                    w3: &self.w3.device_bank,
                    ids: &ids,
                    topk_weights: Some(&weights),
                    slot_of_expert: None,
                    swiglu_limit: self.swiglu_limit,
                    fold_weight: true,
                })?;
                let topk = ids.dim(D::Minus1)?;
                let inter_local = act.dim(D::Minus1)?;
                let full_act_3d =
                    tp.gather_activation(&act.reshape((tokens, topk, inter_local))?)?;
                let full_inter = full_act_3d.dim(D::Minus1)?;
                let full_act = full_act_3d.reshape((tokens * topk, full_inter))?;
                let local_out = dsv41_moe_mxfp4::moe_down_sum(&Mxfp4DownInput {
                    act: &full_act,
                    w2: &self.w2.device_bank,
                    ids: &ids,
                    topk_weights: None,
                    slot_of_expert: None,
                    shared_out: Some(&shared),
                    weight_folded: true,
                })?;
                return tp.pad_output(&local_out);
            }
        }

        let out = self.forward_routed(&x_f16, &ids, &weights, Some(&shared), cold_sources)?;
        match &moe.balanced_tp {
            Some(tp) => tp.pad_output(&out),
            None => Ok(out),
        }
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn forward_moe_2band_overlap<S: ColdExpertSource>(
        &self,
        moe: &Moe,
        x: &Tensor,
        start: usize,
        probe: Probe<'_>,
        cold_sources: (&S, &S, &S),
        overlap: &Arc<crate::v100::dsv41_mhc::Dsv41CommOverlap>,
    ) -> Result<Option<Tensor>> {
        let _ = cold_sources;
        let (tokens, x_cols) = x.dims2()?;
        let hidden = self.w2.device_bank.rows;
        if self.has_cold
            || moe.balanced_tp.is_some()
            || x_cols != hidden
            || !dsv41_moe_mxfp4::atomic_free_prefill_enabled()
            || tokens < dsv41_moe_mxfp4::grouped_prefill_min_tokens()
            || tokens > self.workspace.max_tokens()
            || !hidden.is_multiple_of(OVERLAP_HIDDEN_ALIGN)
            || !overlap.supports_4band_for_rows(tokens)
        {
            return Ok(None);
        }

        let x_f16 = x.to_dtype(DType::F16)?.contiguous()?;
        let x_f16 = if x_f16.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
            x_f16
        } else {
            x_f16.copy()?
        };
        let (ids, weights) = match &moe.route_replay {
            Some(replay) => replay.rows(start, tokens)?,
            None => self.route(&x_f16)?,
        };
        let ids = ids.contiguous()?;
        let weights = weights.to_dtype(DType::F32)?.contiguous()?;
        let topk = ids.dim(D::Minus1)?;
        let shared = Self::shared_partial(moe, &x_f16)?;
        let shared = match shared.dtype() {
            DType::F16 | DType::F32 => shared.contiguous()?,
            _ => shared.to_dtype(DType::F32)?.contiguous()?,
        };
        let moe_in = Mxfp4MoeInput {
            x: &x_f16,
            w1: &self.w1.device_bank,
            w3: &self.w3.device_bank,
            w2: &self.w2.device_bank,
            ids: &ids,
            topk_weights: &weights,
            slot_of_expert: None,
            shared_out: Some(&shared),
            swiglu_limit: self.swiglu_limit,
            fold_weight: true,
        };
        dsv41_moe_mxfp4::moe_prefill_w13_prepare(&moe_in, &self.workspace)?;
        let band_cols = hidden / OVERLAP_BANDS;
        let Some(out) =
            overlap.all_reduce_4band_pipelined(tokens, x_f16.device(), |b, out_ptr| {
                // Safety: band4 scatter slot covers tokens * band_cols f16 elements on x_f16's device.
                unsafe {
                    dsv41_moe_mxfp4::moe_prefill_w2_band_f16_raw(
                        &moe_in,
                        &self.workspace,
                        b * band_cols,
                        band_cols,
                        out_ptr,
                    )
                }
            })?
        else {
            return Ok(None);
        };

        probe(ROUTE_INDICES_PROBE, &ids)?;
        probe(ROUTE_WEIGHTS_PROBE, &weights)?;
        self.state
            .lock()
            .expect("MXFP4 fast runtime state lock")
            .stats
            .routes += (tokens * topk) as u64;
        Ok(Some(out))
    }
}

#[cfg(not(feature = "v100"))]
impl Mxfp4FastRuntime {
    pub(crate) fn prepare<S: ColdExpertSource>(
        _router: &Tensor,
        _bias: &[f32],
        _route: RouteSettings,
        _swiglu_limit: f32,
        _w1_src: &S,
        _w3_src: &S,
        _w2_src: &S,
    ) -> Result<Self> {
        candle_core::bail!("DeepSeek-V4.1 Mxfp4FastRuntime requires the v100 build")
    }

    pub fn has_cold_experts(&self) -> bool {
        false
    }

    pub fn stats(&self) -> Mxfp4RuntimeStats {
        Mxfp4RuntimeStats::default()
    }

    pub fn router_logits(&self, _x_f16: &Tensor) -> Result<Tensor> {
        candle_core::bail!("DeepSeek-V4.1 Mxfp4FastRuntime requires the v100 build")
    }

    pub fn route(&self, _x_f16: &Tensor) -> Result<(Tensor, Tensor)> {
        candle_core::bail!("DeepSeek-V4.1 Mxfp4FastRuntime requires the v100 build")
    }

    pub(crate) fn forward_routed<S: ColdExpertSource>(
        &self,
        _x_f16: &Tensor,
        _ids: &Tensor,
        _weights: &Tensor,
        _shared_out: Option<&Tensor>,
        _cold_sources: Option<(&S, &S, &S)>,
    ) -> Result<Tensor> {
        candle_core::bail!("DeepSeek-V4.1 Mxfp4FastRuntime requires the v100 build")
    }

    pub(crate) fn forward_moe<S: ColdExpertSource>(
        &self,
        _moe: &Moe,
        _x: &Tensor,
        _start: usize,
        _probe: Probe<'_>,
        _cold_sources: Option<(&S, &S, &S)>,
    ) -> Result<Tensor> {
        candle_core::bail!("DeepSeek-V4.1 Mxfp4FastRuntime requires the v100 build")
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};
    use mistralrs_quant::GgufExpertResidency;

    use super::*;
    use crate::models::deepseek41::mxfp4::{
        dequant_mxfp4_sm70_reference, pack_mxfp4_matrix_sm70, MXFP4_BLOCK,
    };

    #[test]
    fn planner_all_hot_preserves_slots_without_staging() -> Result<()> {
        let base_map = vec![2, 0, 3, 1];
        let mut planner = ColdStagingPlanner::new(base_map.clone(), 2, 4, 2)?;
        assert_eq!(planner.cold_count(), 0);
        assert_eq!(planner.hot_slots_span(), 4);
        assert_eq!(planner.total_device_slots(), 4);

        let ids = vec![3, 1, 0, 2, 1, 3];
        let plans = planner.plan_batch(&ids, 3, 2)?;
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].token_range, 0..3);
        assert!(plans[0].unique_cold_experts.is_empty());
        assert_eq!(plans[0].active_slots_end, 4);
        assert_eq!(plans[0].remapped_slot_of_expert, base_map);
        Ok(())
    }

    #[test]
    fn planner_deduplicates_cold_experts_and_assigns_appended_slots() -> Result<()> {
        // 8 experts: experts 0, 2, 5 are hot (slots 1, 0, 2); experts 1, 3, 4, 6, 7 are cold (pool 0..4).
        let base_map = vec![1, -1, 0, -2, -3, 2, -4, -5];
        let mut planner = ColdStagingPlanner::new(base_map, 3, 8, 2)?;
        assert_eq!(planner.hot_slots_span(), 3);
        assert_eq!(planner.cold_count(), 5);
        assert_eq!(planner.staging_cap(), 5);
        assert_eq!(planner.total_device_slots(), 3 + 2 * 5);

        let ids = vec![
            0, 4, 2, // cold: 4
            7, 4, 1, // cold: 7, 1 (4 already staged!)
            5, 1, 7, // cold: none new
        ];
        let plans = planner.plan_batch(&ids, 3, 3)?;
        assert_eq!(plans.len(), 1);
        let p = &plans[0];
        assert_eq!(p.token_range, 0..3);
        assert_eq!(p.ring_frame, 0);
        assert_eq!(p.stage_base_slot, 3);
        assert_eq!(p.active_slots_end, 6);
        assert_eq!(p.unique_cold_experts, vec![4, 7, 1]);
        assert_eq!(p.cold_pool_indices, vec![2, 4, 0]);
        assert_eq!(p.remapped_slot_of_expert, vec![1, 5, 0, -1, 3, 2, -1, 4]);
        Ok(())
    }

    #[test]
    fn planner_splits_batch_across_ring_frames_when_cold_exceeds_cap() -> Result<()> {
        // 2 hot experts (0, 1) + 8 cold experts (2..10), topk=3, staging_cap=4, ring_depth=2.
        let base_map = vec![0, 1, -1, -2, -3, -4, -5, -6, -7, -8];
        let mut planner = ColdStagingPlanner::new(base_map, 3, 4, 2)?;
        assert_eq!(planner.staging_cap(), 4);
        assert_eq!(planner.ring_depth(), 2);

        let ids = vec![
            0, 2, 3, // cold {2, 3} -> len 2
            1, 3, 4, // cold {2, 3, 4} -> len 3
            5, 6,
            2, // adding {5, 6} would hit 5 > 4 -> flushes [0..2), starts [2..) with {5, 6, 2}
            6, 7, 0, // cold {5, 6, 2, 7} -> len 4
            8, 9,
            1, // adding {8, 9} would hit 6 > 4 -> flushes [2..4), starts [4..5) with {8, 9}
        ];
        let plans = planner.plan_batch(&ids, 5, 3)?;
        assert_eq!(plans.len(), 3);

        assert_eq!(plans[0].token_range, 0..2);
        assert_eq!(plans[0].ring_frame, 0);
        assert_eq!(plans[0].stage_base_slot, 2);
        assert_eq!(plans[0].unique_cold_experts, vec![2, 3, 4]);
        assert_eq!(plans[0].active_slots_end, 5);

        assert_eq!(plans[1].token_range, 2..4);
        assert_eq!(plans[1].ring_frame, 1);
        assert_eq!(plans[1].stage_base_slot, 6);
        assert_eq!(plans[1].unique_cold_experts, vec![5, 6, 2, 7]);
        assert_eq!(plans[1].active_slots_end, 10);

        assert_eq!(plans[2].token_range, 4..5);
        assert_eq!(plans[2].ring_frame, 0);
        assert_eq!(plans[2].stage_base_slot, 2);
        assert_eq!(plans[2].unique_cold_experts, vec![8, 9]);
        assert_eq!(plans[2].active_slots_end, 4);

        for plan in &plans {
            for t in plan.token_range.clone() {
                for &eid in &ids[t * 3..(t + 1) * 3] {
                    let slot = plan.remapped_slot_of_expert[eid as usize];
                    assert!(
                        slot >= 0 && (slot as usize) < plan.active_slots_end,
                        "token {t} expert {eid} mapped to invalid slot {slot}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn planner_hot_hit_batch_on_hybrid_layer_skips_cold_staging() -> Result<()> {
        let base_map = vec![0, 1, -1, -2];
        let mut planner = ColdStagingPlanner::new(base_map, 2, 2, 2)?;
        let plans = planner.plan_batch(&[0, 1, 1, 0], 2, 2)?;
        assert_eq!(plans.len(), 1);
        assert!(plans[0].unique_cold_experts.is_empty());
        assert_eq!(plans[0].active_slots_end, 2);
        assert_eq!(plans[0].remapped_slot_of_expert, vec![0, 1, -1, -1]);
        Ok(())
    }

    #[test]
    fn cold_expert_source_integrates_with_mxfp4_expert_linear() -> Result<()> {
        let rows = 32;
        let cols = 64;
        let num_experts = 6;
        let hot_count = 2;
        let mut tiles = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let codes = vec![((e as u8 + 1) * 0x11) & 0x77; rows * cols / 2];
            let e8m0 = vec![126 + (e as u8); rows * (cols / MXFP4_BLOCK)];
            tiles.push(
                pack_mxfp4_matrix_sm70(&codes, &e8m0, rows, cols)
                    .map_err(candle_core::Error::wrap)?,
            );
        }
        let linear = Mxfp4ExpertLinear::from_tiles(
            tiles.clone(),
            hot_count,
            GgufExpertResidency::HostPinned,
            DType::F32,
            &Device::Cpu,
        )?;
        let mut planner = ColdStagingPlanner::new(linear.slot_of_expert().to_vec(), 2, 2, 2)?;
        let ids = vec![0, 4, 5, 2, 1, 4];
        let plans = planner.plan_batch(&ids, 3, 2)?;
        assert_eq!(plans.len(), 3);
        assert_eq!(plans[0].token_range, 0..1);
        assert_eq!(plans[1].token_range, 1..2);
        assert_eq!(plans[2].token_range, 2..3);

        for plan in &plans {
            let mut virtual_bank: Vec<Option<Mxfp4PackedTile>> = vec![None; plan.active_slots_end];
            for e in 0..hot_count {
                virtual_bank[e] = Some(tiles[e].clone());
            }
            for (idx, &cold_eid) in plan.unique_cold_experts.iter().enumerate() {
                let fetched = ColdExpertSource::tile_of_expert(&linear, cold_eid as usize)?;
                virtual_bank[plan.stage_base_slot + idx] = Some(fetched.into_owned());
            }
            for t in plan.token_range.clone() {
                for &eid in &ids[t * 2..(t + 1) * 2] {
                    let slot = plan.remapped_slot_of_expert[eid as usize] as usize;
                    let staged_tile = virtual_bank[slot].as_ref().expect("populated slot");
                    assert_eq!(
                        dequant_mxfp4_sm70_reference(staged_tile),
                        linear.dequant_expert_f32(eid as usize)?
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ep2_cold_staging_planner_filters_remote_island_experts() -> Result<()> {
        // Total 8 experts split EP=2: island 0 owns [0..4) (2 hot, 2 cold), island 1 owns [4..8) (2 hot, 2 cold).
        let mut p0 = ColdStagingPlanner::new_with_range(vec![0, 1, -1, -2], 2, 2, 2, 0, 8)?;
        let mut p1 = ColdStagingPlanner::new_with_range(vec![0, 1, -1, -2], 2, 2, 2, 4, 8)?;

        // Token 0 routes exclusively to island 1's cold experts (6, 7); token 1 routes to (2, 7).
        let ids = vec![6u32, 7, 2, 7];
        let plans0 = p0.plan_batch(&ids, 2, 2)?;
        let plans1 = p1.plan_batch(&ids, 2, 2)?;
        assert_eq!(plans0.len(), 1);
        assert_eq!(plans0[0].unique_cold_experts, vec![2]);
        assert_eq!(plans1.len(), 1);
        assert_eq!(plans1[0].unique_cold_experts, vec![2, 3]);

        // CPU EP=2 parity on Mxfp4ExpertLinear::from_tiles_with_range.
        let mut tiles = Vec::with_capacity(8);
        for e in 0..8 {
            let codes: Vec<u8> = (0..32 * 32)
                .map(|i| (((i + e * 7) % 15) as u8) | ((((i * 3 + e) % 15) as u8) << 4))
                .collect();
            let e8m0 = vec![126u8; 32 * 2];
            tiles.push(pack_mxfp4_matrix_sm70(&codes, &e8m0, 32, 64).unwrap());
        }
        let full = Mxfp4ExpertLinear::from_tiles(
            tiles.clone(),
            8,
            GgufExpertResidency::Device,
            DType::F32,
            &Device::Cpu,
        )?;
        let i0 = Mxfp4ExpertLinear::from_tiles_with_range(
            tiles[0..4].to_vec(),
            2,
            GgufExpertResidency::HostPinned,
            DType::F32,
            &Device::Cpu,
            0,
            8,
        )?;
        let i1 = Mxfp4ExpertLinear::from_tiles_with_range(
            tiles[4..8].to_vec(),
            2,
            GgufExpertResidency::HostPinned,
            DType::F32,
            &Device::Cpu,
            4,
            8,
        )?;
        let x = Tensor::from_vec(
            (0..2 * 64).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect(),
            (2, 1, 64),
            &Device::Cpu,
        )?;
        let idx = Tensor::from_vec(ids, (2, 2), &Device::Cpu)?;
        use mistralrs_quant::QuantMethod;
        let y_full = full
            .gather_forward(&x, &idx)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_sum = (i0.gather_forward(&x, &idx)? + i1.gather_forward(&x, &idx)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in y_full.iter().zip(&y_sum) {
            assert!((a - b).abs() < 1e-5, "EP=2 CPU mismatch: {a} vs {b}");
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn shared_prefill_workspace_reuses_live_and_releases_on_drop() -> Result<()> {
        let dev = Device::Cpu;
        let a = shared_prefill_workspace(32, 6, 64, 8, &dev)?;
        let b = shared_prefill_workspace(32, 6, 64, 8, &dev)?;
        let c = shared_prefill_workspace(32, 6, 128, 8, &dev)?;
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c));
        let weak = Arc::downgrade(&a);
        drop(a);
        drop(b);
        assert!(weak.upgrade().is_none());
        let d = shared_prefill_workspace(32, 6, 64, 8, &dev)?;
        assert_eq!(Arc::strong_count(&d), 1);
        Ok(())
    }
}
