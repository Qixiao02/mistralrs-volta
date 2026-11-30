//! Direct HF safetensors loader for DeepSeek-V4.1: builds segments and SM70 MXFP4 expert stacks.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{sys, PinnedHostSlice};
use candle_core::{DType, Device, Shape, Tensor, D};
use mistralrs_quant::{
    distributed::AllGather, plan_weight_isq, Comm, GgufExpertResidency, IsqPlanParams, IsqRequest,
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, Shard,
};
use rayon::prelude::*;

use super::{
    attn::{Attention, AttnEngine, AttnSettings, AttnWeights},
    compress::{Compressor, Indexer},
    config::{
        AttnMode, Deepseek41Config, ExpertTpPolicy, HostExperts, LayerPlan, SegmentSpec, TpPlan,
    },
    engram::EngramGate,
    fast::HostCacheBackend,
    hc::{mix_width, HcParams, HcSettings},
    hf_weights::{
        engram_wkv_shard, expert_shard_cut, island_even_shard, load_dense_linear,
        load_dense_tensor, load_routed_expert_tile, read_1d_f32_tensor, read_1d_f32_vec,
        scan_engram_refs, shared_expert_shards, wo_a_group_shards, wo_b_shard, wq_b_shard,
        DenseCutSpec, DenseLinearSpec, ExpertProj,
    },
    layer::{Block, EngramLayer, Reducer},
    model::{Deepseek41Model, Embed, Head},
    moe::{BalancedMoeTp, Expert, Moe},
    mxfp4::{dequant_mxfp4_sm70_reference, Mxfp4PackedTile, MXFP4_BLOCK},
    rope::RopeSpec,
    route::RouteSettings,
    shard_reader::ShardReader,
};

#[cfg(test)]
use super::hf_weights::even_shard;
pub(crate) use super::hf_weights::EngramShardRef;

const HC_SCALE_COUNT: usize = 3;
const F32_BYTES: usize = std::mem::size_of::<f32>();

fn on_load_pool<T: Send>(
    device: &Device,
    f: impl FnOnce() -> anyhow::Result<T> + Send,
) -> anyhow::Result<T> {
    #[cfg(feature = "v100")]
    if device.is_cuda() {
        return crate::v100::load_pool::load_pool()?.install(f);
    }
    #[cfg(not(feature = "v100"))]
    let _ = device;
    f()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HfLoadOptions {
    pub act: DType,
    pub host_experts: HostExperts,
    pub expert_tp: ExpertTpPolicy,
    pub hot_experts_per_layer: Option<usize>,
    pub hierarchical_tp8: bool,
}

impl Default for HfLoadOptions {
    fn default() -> Self {
        Self {
            act: DType::F32,
            host_experts: HostExperts::None,
            expert_tp: ExpertTpPolicy::BlockAligned,
            hot_experts_per_layer: None,
            hierarchical_tp8: false,
        }
    }
}

struct HotDeviceTensors {
    weight: Tensor,
    scales: Tensor,
    row_scales: Tensor,
}

#[cfg(feature = "cuda")]
struct PinnedSlab {
    _alloc: PinnedHostSlice<u8>,
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

// Safety: allocations are immutable after initialization and outlive all slice borrows.
#[cfg(feature = "cuda")]
unsafe impl Send for PinnedSlab {}
#[cfg(feature = "cuda")]
unsafe impl Sync for PinnedSlab {}

#[cfg(feature = "cuda")]
impl PinnedSlab {
    fn from_bytes(device: &Device, src: &[u8]) -> candle_core::Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        let len = src.len().max(1);
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        let mut alloc = unsafe { context.alloc_pinned_with_flags::<u8>(len, flags) }
            .map_err(candle_core::Error::wrap)?;
        if !src.is_empty() {
            alloc
                .as_mut_slice()
                .map_err(candle_core::Error::wrap)?
                .copy_from_slice(src);
        }
        let ptr = std::ptr::NonNull::new(alloc.as_mut_ptr().map_err(candle_core::Error::wrap)?)
            .ok_or_else(|| candle_core::Error::msg("CUDA returned null pinned pointer"))?;
        Ok(Self {
            _alloc: alloc,
            ptr,
            len: src.len(),
        })
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

#[cfg(feature = "cuda")]
struct PinnedColdPool {
    weight: PinnedSlab,
    scales: PinnedSlab,
    row_scales: PinnedSlab,
    tile_weight_bytes: usize,
    tile_scale_bytes: usize,
    tile_row_scale_bytes: usize,
}

#[cfg(feature = "cuda")]
impl PinnedColdPool {
    fn from_tiles(
        tiles: &[Mxfp4PackedTile],
        rows: usize,
        w_len: usize,
        s_len: usize,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let tile_row_scale_bytes = rows * F32_BYTES;
        let mut w_all = Vec::with_capacity(tiles.len() * w_len);
        let mut s_all = Vec::with_capacity(tiles.len() * s_len);
        let mut r_all = Vec::with_capacity(tiles.len() * tile_row_scale_bytes);
        for t in tiles {
            w_all.extend_from_slice(&t.weight);
            s_all.extend_from_slice(&t.scales);
            for &rs in &t.row_scales {
                r_all.extend_from_slice(&rs.to_le_bytes());
            }
        }
        Ok(Self {
            weight: PinnedSlab::from_bytes(device, &w_all)?,
            scales: PinnedSlab::from_bytes(device, &s_all)?,
            row_scales: PinnedSlab::from_bytes(device, &r_all)?,
            tile_weight_bytes: w_len,
            tile_scale_bytes: s_len,
            tile_row_scale_bytes,
        })
    }

    fn tile(&self, idx: usize, rows: usize, cols: usize) -> Mxfp4PackedTile {
        let w_off = idx * self.tile_weight_bytes;
        let s_off = idx * self.tile_scale_bytes;
        let r_off = idx * self.tile_row_scale_bytes;
        let weight = self.weight.as_slice()[w_off..w_off + self.tile_weight_bytes].to_vec();
        let scales = self.scales.as_slice()[s_off..s_off + self.tile_scale_bytes].to_vec();
        let row_scales = self.row_scales.as_slice()[r_off..r_off + self.tile_row_scale_bytes]
            .chunks_exact(F32_BYTES)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Mxfp4PackedTile {
            weight,
            scales,
            row_scales,
            rows,
            cols,
        }
    }

    fn raw_tile(&self, idx: usize) -> Option<super::moe_mxfp4_fast::ColdTileBytes<'_>> {
        let w_off = idx.checked_mul(self.tile_weight_bytes)?;
        let s_off = idx.checked_mul(self.tile_scale_bytes)?;
        let r_off = idx.checked_mul(self.tile_row_scale_bytes)?;
        Some(super::moe_mxfp4_fast::ColdTileBytes {
            weight: self
                .weight
                .as_slice()
                .get(w_off..w_off + self.tile_weight_bytes)?,
            scales: self
                .scales
                .as_slice()
                .get(s_off..s_off + self.tile_scale_bytes)?,
            row_scales_le: self
                .row_scales
                .as_slice()
                .get(r_off..r_off + self.tile_row_scale_bytes)?,
        })
    }
}

pub(crate) struct Mxfp4ExpertLinear {
    rows: usize,
    cols: usize,
    num_experts: usize,
    expert_base: usize,
    total_experts: usize,
    hot_count: usize,
    slot_of_expert: Vec<i32>,
    hot_tiles: Vec<Mxfp4PackedTile>,
    cold_tiles: Vec<Mxfp4PackedTile>,
    hot_device: std::sync::Mutex<Option<HotDeviceTensors>>,
    #[cfg(feature = "cuda")]
    cold_pinned: Option<PinnedColdPool>,
    act_dtype: DType,
    device: Device,
}

impl fmt::Debug for Mxfp4ExpertLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mxfp4ExpertLinear")
            .field("num_experts", &self.num_experts)
            .field("expert_base", &self.expert_base)
            .field("total_experts", &self.total_experts)
            .field("hot_count", &self.hot_count)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("device", &self.device)
            .finish()
    }
}

impl Mxfp4ExpertLinear {
    pub(crate) fn from_tiles(
        tiles: Vec<Mxfp4PackedTile>,
        hot_count: usize,
        residency: GgufExpertResidency,
        act_dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let total = tiles.len();
        Self::from_tiles_with_range(tiles, hot_count, residency, act_dtype, device, 0, total)
    }

    pub(crate) fn from_tiles_with_range(
        mut tiles: Vec<Mxfp4PackedTile>,
        hot_count: usize,
        residency: GgufExpertResidency,
        act_dtype: DType,
        device: &Device,
        expert_base: usize,
        total_experts: usize,
    ) -> candle_core::Result<Self> {
        let Some(first) = tiles.first() else {
            candle_core::bail!("Mxfp4ExpertLinear requires at least one expert tile");
        };
        let (rows, cols) = (first.rows, first.cols);
        let w_len = first.weight.len();
        let s_len = first.scales.len();
        for (idx, tile) in tiles.iter().enumerate() {
            if tile.rows != rows
                || tile.cols != cols
                || tile.weight.len() != w_len
                || tile.scales.len() != s_len
                || tile.row_scales.len() != rows
            {
                candle_core::bail!(
                    "expert {idx} tile geometry {}x{} mismatches expected {rows}x{cols}",
                    tile.rows,
                    tile.cols
                );
            }
        }
        let num_experts = tiles.len();
        let hot_count = hot_count.min(num_experts);
        let cold_tiles = tiles.split_off(hot_count);
        let mut hot_tiles = tiles;
        let mut slot_of_expert = Vec::with_capacity(num_experts);
        for e in 0..hot_count {
            slot_of_expert.push(e as i32);
        }
        for e in 0..(num_experts - hot_count) {
            slot_of_expert.push(-1 - (e as i32));
        }

        let hot_device = if device.is_cuda() && hot_count > 0 {
            let mut w_all = Vec::with_capacity(hot_count * w_len);
            let mut s_all = Vec::with_capacity(hot_count * s_len);
            let mut r_all = Vec::with_capacity(hot_count * rows);
            for t in &hot_tiles {
                w_all.extend_from_slice(&t.weight);
                s_all.extend_from_slice(&t.scales);
                r_all.extend_from_slice(&t.row_scales);
            }
            let weight =
                Tensor::from_vec(w_all, (hot_count, w_len), &Device::Cpu)?.to_device(device)?;
            let scales =
                Tensor::from_vec(s_all, (hot_count, s_len), &Device::Cpu)?.to_device(device)?;
            let row_scales =
                Tensor::from_vec(r_all, (hot_count, rows), &Device::Cpu)?.to_device(device)?;
            // Free host copies once uploaded to device; reference fallback reads back from hot_device.
            hot_tiles = Vec::new();
            Some(HotDeviceTensors {
                weight,
                scales,
                row_scales,
            })
        } else {
            None
        };

        #[cfg(not(feature = "cuda"))]
        let _ = residency;
        #[cfg(feature = "cuda")]
        let (cold_tiles, cold_pinned) = if device.is_cuda()
            && !cold_tiles.is_empty()
            && residency == GgufExpertResidency::HostPinned
        {
            let pool = PinnedColdPool::from_tiles(&cold_tiles, rows, w_len, s_len, device)?;
            (Vec::new(), Some(pool))
        } else {
            (cold_tiles, None)
        };

        if expert_base + num_experts > total_experts {
            candle_core::bail!(
                "Mxfp4ExpertLinear range [{expert_base}, {}) exceeds total_experts={total_experts}",
                expert_base + num_experts
            );
        }
        Ok(Self {
            rows,
            cols,
            num_experts,
            expert_base,
            total_experts,
            hot_count,
            slot_of_expert,
            hot_tiles,
            cold_tiles,
            hot_device: std::sync::Mutex::new(hot_device),
            #[cfg(feature = "cuda")]
            cold_pinned,
            act_dtype,
            device: device.clone(),
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub(crate) fn expert_base(&self) -> usize {
        self.expert_base
    }

    pub(crate) fn total_experts(&self) -> usize {
        self.total_experts
    }

    pub(crate) fn hot_count(&self) -> usize {
        self.hot_count
    }

    pub(crate) fn slot_of_expert(&self) -> &[i32] {
        &self.slot_of_expert
    }

    pub(crate) fn hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        self.hot_device
            .lock()
            .expect("hot_device lock")
            .as_ref()
            .map(|h| (h.weight.clone(), h.scales.clone(), h.row_scales.clone()))
    }

    #[cfg(feature = "v100")]
    pub(crate) fn take_hot_device_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        self.hot_device
            .lock()
            .expect("hot_device lock")
            .take()
            .map(|h| (h.weight, h.scales, h.row_scales))
    }

    pub(crate) fn pinned_cold_tile(
        &self,
        cold_idx: usize,
    ) -> Option<super::moe_mxfp4_fast::ColdTileBytes<'_>> {
        #[cfg(feature = "cuda")]
        if let Some(pool) = &self.cold_pinned {
            return pool.raw_tile(cold_idx);
        }
        let _ = cold_idx;
        None
    }

    pub(crate) fn tile_of_expert(
        &self,
        expert: usize,
    ) -> candle_core::Result<Cow<'_, Mxfp4PackedTile>> {
        let slot = *self.slot_of_expert.get(expert).ok_or_else(|| {
            candle_core::Error::msg(format!("expert {expert} out of range {}", self.num_experts))
        })?;
        if slot >= 0 {
            let idx = slot as usize;
            if let Some(tile) = self.hot_tiles.get(idx) {
                return Ok(Cow::Borrowed(tile));
            }
            let dev_guard = self.hot_device.lock().expect("hot_device lock");
            let dev = dev_guard
                .as_ref()
                .ok_or_else(|| candle_core::Error::msg("missing hot expert tile backing"))?;
            let weight = dev
                .weight
                .narrow(0, idx, 1)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u8>()?;
            let scales = dev
                .scales
                .narrow(0, idx, 1)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u8>()?;
            let row_scales = dev
                .row_scales
                .narrow(0, idx, 1)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            return Ok(Cow::Owned(Mxfp4PackedTile {
                weight,
                scales,
                row_scales,
                rows: self.rows,
                cols: self.cols,
            }));
        }
        let cold_idx = (-1 - slot) as usize;
        if let Some(tile) = self.cold_tiles.get(cold_idx) {
            return Ok(Cow::Borrowed(tile));
        }
        #[cfg(feature = "cuda")]
        if let Some(pool) = &self.cold_pinned {
            return Ok(Cow::Owned(pool.tile(cold_idx, self.rows, self.cols)));
        }
        candle_core::bail!("missing cold expert tile backing for expert {expert}")
    }

    pub(crate) fn dequant_expert_f32(&self, expert: usize) -> candle_core::Result<Vec<f32>> {
        let tile = self.tile_of_expert(expert)?;
        Ok(dequant_mxfp4_sm70_reference(&tile))
    }
}

impl QuantizedSerde for Mxfp4ExpertLinear {
    fn name(&self) -> &'static str {
        "mxfp4-sm70-experts"
    }
}

impl QuantMethod for Mxfp4ExpertLinear {
    fn new(_method: QuantMethodConfig) -> candle_core::Result<Self>
    where
        Self: Sized,
    {
        candle_core::bail!(
            "Mxfp4ExpertLinear must be constructed via Mxfp4ExpertLinear::from_tiles"
        )
    }

    fn dequantize_w(&self) -> candle_core::Result<Tensor> {
        let mut all = Vec::with_capacity(self.num_experts * self.rows * self.cols);
        for expert in 0..self.num_experts {
            all.extend_from_slice(&self.dequant_expert_f32(expert)?);
        }
        Tensor::from_vec(all, (self.num_experts, self.rows, self.cols), &Device::Cpu)?
            .to_device(&self.device)
    }

    fn forward_raw(&self, a: &Tensor) -> candle_core::Result<Tensor> {
        let k = a.dim(D::Minus1)?;
        if k != self.cols {
            candle_core::bail!(
                "Mxfp4ExpertLinear::forward_raw expected trailing dim {}, got {k}",
                self.cols
            );
        }
        if self.num_experts == 1 {
            let mut out_shape = a.dims().to_vec();
            *out_shape.last_mut().expect("rank >= 1") = self.rows;
            let rows_in = a.elem_count() / k;
            let w_f32 = self.dequant_expert_f32(0)?;
            let w = Tensor::from_vec(w_f32, (self.rows, self.cols), &Device::Cpu)?;
            let a_cpu = a
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .reshape((rows_in, k))?;
            return a_cpu
                .matmul(&w.t()?)?
                .reshape(out_shape)?
                .to_device(a.device())?
                .to_dtype(a.dtype());
        }
        if a.dims() == [self.num_experts, self.cols]
            || (a.rank() == 3 && a.dim(0)? == self.num_experts && a.dim(2)? == self.cols)
        {
            let tokens_per_expert = if a.rank() == 2 { 1 } else { a.dim(1)? };
            let a_vec = a
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut out = vec![0f32; self.num_experts * tokens_per_expert * self.rows];
            for e in 0..self.num_experts {
                let w = self.dequant_expert_f32(e)?;
                for t in 0..tokens_per_expert {
                    let x_slice = &a_vec[(e * tokens_per_expert + t) * k..];
                    let y_slice = &mut out[(e * tokens_per_expert + t) * self.rows..];
                    for r in 0..self.rows {
                        let w_row = &w[r * k..(r + 1) * k];
                        y_slice[r] = x_slice.iter().zip(w_row).map(|(&x, &w)| x * w).sum();
                    }
                }
            }
            let out_shape: Shape = if a.rank() == 2 {
                (self.num_experts, self.rows).into()
            } else {
                (self.num_experts, tokens_per_expert, self.rows).into()
            };
            return Tensor::from_vec(out, out_shape, &Device::Cpu)?
                .to_device(a.device())?
                .to_dtype(a.dtype());
        }
        candle_core::bail!(
            "Mxfp4ExpertLinear with {} experts expects gather_forward or [experts, ..., {}] input, got {:?}",
            self.num_experts,
            self.cols,
            a.dims()
        )
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> candle_core::Result<Tensor> {
        let (out_shape, total_tokens, topk, broadcast_topk) = match (a.dims(), indices.dims()) {
            (&[t, 1, c], &[it, k]) if t == it && c == self.cols => {
                (Shape::from_dims(&[t, k, self.rows]), t, k, true)
            }
            (&[t, ak, c], &[it, ik]) if t == it && ak == ik && c == self.cols => {
                (Shape::from_dims(&[t, ik, self.rows]), t, ik, false)
            }
            (&[t, c], &[it, k]) if t == it && c == self.cols => {
                (Shape::from_dims(&[t, k, self.rows]), t, k, true)
            }
            (&[b, s, 1, 1, c], &[ib, is, k]) if b == ib && s == is && c == self.cols => {
                (Shape::from_dims(&[b, s, k, self.rows]), b * s, k, true)
            }
            (&[b, s, ak, c], &[ib, is, ik])
                if b == ib && s == is && ak == ik && c == self.cols =>
            {
                (Shape::from_dims(&[b, s, ik, self.rows]), b * s, ik, false)
            }
            _ => candle_core::bail!(
                "Mxfp4ExpertLinear::gather_forward incompatible shapes: a={:?}, indices={:?}, weight=[{}, {}, {}]",
                a.dims(),
                indices.dims(),
                self.num_experts,
                self.rows,
                self.cols
            ),
        };
        let total_pairs = total_tokens * topk;
        if total_pairs == 0 {
            return Tensor::zeros(out_shape, a.dtype(), a.device());
        }
        let ids_vec = indices
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let a_vec = a
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut cache: HashMap<u32, Vec<f32>> = HashMap::new();
        for &eid in &ids_vec {
            let g = eid as usize;
            if g >= self.expert_base && g < self.expert_base + self.num_experts {
                let local = g - self.expert_base;
                if !cache.contains_key(&eid) {
                    cache.insert(eid, self.dequant_expert_f32(local)?);
                }
            }
        }

        let mut out = vec![0f32; total_pairs * self.rows];
        for (pair_idx, &eid) in ids_vec.iter().enumerate() {
            let Some(w) = cache.get(&eid) else {
                continue;
            };
            let x_idx = if broadcast_topk {
                pair_idx / topk
            } else {
                pair_idx
            };
            let x_row = &a_vec[x_idx * self.cols..(x_idx + 1) * self.cols];
            let y_row = &mut out[pair_idx * self.rows..(pair_idx + 1) * self.rows];
            for r in 0..self.rows {
                let w_row = &w[r * self.cols..(r + 1) * self.cols];
                y_row[r] = x_row.iter().zip(w_row).map(|(&x, &w)| x * w).sum();
            }
        }
        Tensor::from_vec(out, out_shape, &Device::Cpu)?
            .to_device(a.device())?
            .to_dtype(a.dtype())
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.act_dtype, self.device.clone())
    }

    fn plan_isq(&self, request: &IsqRequest) -> candle_core::Result<IsqPlanParams> {
        Ok(plan_weight_isq(
            self.act_dtype,
            self.device.clone(),
            vec![self.num_experts, self.rows, self.cols],
            request,
            false,
        ))
    }

    fn add_delta_w(&self, _delta: &Tensor) -> candle_core::Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("Mxfp4ExpertLinear does not support add_delta_w")
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        _n_quantized: &std::sync::atomic::AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> candle_core::Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() && self.device.same_device(&device) {
            return Ok(self);
        }
        candle_core::bail!("Mxfp4ExpertLinear does not support ISQ requantization")
    }
}

pub(crate) struct Deepseek41HfDirectLoader {
    reader: ShardReader,
    engram_refs: Vec<EngramShardRef>,
}

fn hot_count_for_layer(opts: &HfLoadOptions, layer: usize, num_experts: usize) -> usize {
    match opts.host_experts {
        HostExperts::None => opts
            .hot_experts_per_layer
            .unwrap_or(num_experts)
            .min(num_experts),
        HostExperts::FromLayer(first) if layer < first => num_experts,
        HostExperts::FromLayer(_) => opts.hot_experts_per_layer.unwrap_or(0).min(num_experts),
    }
}

struct LoadCtx<'a> {
    reader: &'a ShardReader,
    cfg: &'a Deepseek41Config,
    tp: TpPlan,
    opts: HfLoadOptions,
    comm: &'a Arc<Comm>,
    reduce: Arc<Reducer>,
    device: &'a Device,
}

impl LoadCtx<'_> {
    fn dense_linear(
        &self,
        prefix: &str,
        expected_shape: (usize, usize),
        shard: Shard,
        allow_v100_w8: bool,
    ) -> Result<Arc<dyn QuantMethod>> {
        load_dense_linear(
            self.reader,
            &DenseLinearSpec {
                prefix,
                expected_shape,
                shard,
                act: self.opts.act,
                allow_v100_w8,
            },
            self.device,
        )
    }

    fn dense_tensor(
        &self,
        prefix: &str,
        expected_shape: (usize, usize),
        dtype: DType,
    ) -> Result<Tensor> {
        load_dense_tensor(
            self.reader,
            &DenseCutSpec {
                prefix,
                expected_shape,
                shard: Shard::default(),
                dtype,
            },
            self.device,
        )
    }

    fn attention(&self, plan: &LayerPlan) -> Result<Attention> {
        let cfg = self.cfg;
        let layer = plan.index;
        let prefix = format!("layers.{layer}.attn");
        let local_heads = self.tp.local_heads(cfg).len();
        let wo_a_shape = (cfg.o_groups * cfg.o_lora_rank, cfg.n_local_groups_dim());
        let wo_a = wo_a_group_shards(cfg, self.tp)
            .into_iter()
            .map(|shard| self.dense_linear(&format!("{prefix}.wo_a"), wo_a_shape, shard, true))
            .collect::<Result<Vec<_>>>()?;

        let compressor = plan
            .owns_compressor()
            .then(|| {
                let cp = format!("{prefix}.compressor");
                Ok::<_, anyhow::Error>(Compressor {
                    wkv: self.dense_tensor(
                        &format!("{cp}.wkv"),
                        (cfg.head_dim, cfg.hidden_size),
                        DType::F32,
                    )?,
                    wgate: (plan.compress_ratio > 1)
                        .then(|| {
                            self.dense_tensor(
                                &format!("{cp}.wgate"),
                                (cfg.head_dim, cfg.hidden_size),
                                DType::F32,
                            )
                        })
                        .transpose()?,
                    norm: read_1d_f32_tensor(
                        self.reader,
                        &format!("{cp}.norm.weight"),
                        cfg.head_dim,
                        self.device,
                    )?,
                    ratio: plan.compress_ratio,
                    eps: cfg.rms_norm_eps,
                })
            })
            .transpose()?;

        let indexer = plan
            .has_indexer()
            .then(|| {
                let ip = format!("{prefix}.indexer");
                let width = cfg.index_n_heads * cfg.index_head_dim;
                let owns_keys = plan.mode == AttnMode::Full;
                Ok::<_, anyhow::Error>(Indexer {
                    wq_b: self.dense_tensor(
                        &format!("{ip}.wq_b"),
                        (width, cfg.q_lora_rank),
                        self.opts.act,
                    )?,
                    proj: self.dense_tensor(
                        &format!("{ip}.weights_proj"),
                        (cfg.index_n_heads, cfg.hidden_size),
                        DType::F32,
                    )?,
                    wk: owns_keys
                        .then(|| {
                            self.dense_tensor(
                                &format!("{ip}.wk"),
                                (cfg.index_head_dim, cfg.head_dim),
                                DType::F32,
                            )
                        })
                        .transpose()?,
                    k_norm: owns_keys
                        .then(|| {
                            read_1d_f32_tensor(
                                self.reader,
                                &format!("{ip}.k_norm.weight"),
                                cfg.index_head_dim,
                                self.device,
                            )
                        })
                        .transpose()?,
                    heads: cfg.index_n_heads,
                    head_dim: cfg.index_head_dim,
                    act: self.opts.act,
                    eps: cfg.rms_norm_eps,
                })
            })
            .transpose()?;

        let heads = self.tp.local_heads(cfg);
        let sinks = read_1d_f32_tensor(
            self.reader,
            &format!("{prefix}.attn_sink"),
            cfg.num_attention_heads,
            self.device,
        )?
        .narrow(0, heads.start, heads.len())?
        .contiguous()?;

        Ok(Attention {
            plan: plan.clone(),
            weights: AttnWeights {
                wq_a: self.dense_linear(
                    &format!("{prefix}.wq_a"),
                    (cfg.q_lora_rank, cfg.hidden_size),
                    Shard::default(),
                    true,
                )?,
                q_norm: read_1d_f32_tensor(
                    self.reader,
                    &format!("{prefix}.q_norm.weight"),
                    cfg.q_lora_rank,
                    self.device,
                )?,
                wq_b: self.dense_linear(
                    &format!("{prefix}.wq_b"),
                    (cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank),
                    wq_b_shard(self.tp),
                    true,
                )?,
                wkv: self.dense_linear(
                    &format!("{prefix}.wkv"),
                    (cfg.head_dim, cfg.hidden_size),
                    Shard::default(),
                    true,
                )?,
                kv_norm: read_1d_f32_tensor(
                    self.reader,
                    &format!("{prefix}.kv_norm.weight"),
                    cfg.head_dim,
                    self.device,
                )?,
                wo_a,
                wo_b: self.dense_linear(
                    &format!("{prefix}.wo_b"),
                    (cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank),
                    wo_b_shard(self.tp),
                    true,
                )?,
                sinks,
                compressor,
                indexer,
            },
            settings: AttnSettings {
                local_heads,
                head_dim: cfg.head_dim,
                window: cfg.window_size,
                eps: cfg.rms_norm_eps,
                index_topk: cfg.index_topk,
                candidate_topk_blocks: cfg.candidate_topk_blocks,
                candidate_block_size: cfg.candidate_block_size,
            },
            rope: RopeSpec::for_layer(cfg, plan.compress_ratio),
            engine: AttnEngine::default(),
        })
    }

    fn routed_mxfp4_proj(&self, layer: usize, proj: ExpertProj) -> Result<Arc<Mxfp4ExpertLinear>> {
        let cfg = self.cfg;
        let expected_shape = match proj {
            ExpertProj::W1 | ExpertProj::W3 => (cfg.moe_intermediate_size, cfg.hidden_size),
            ExpertProj::W2 => (cfg.hidden_size, cfg.moe_intermediate_size),
        };
        let cut = expert_shard_cut(cfg, self.tp, layer, proj)?;
        let suffix = proj.as_str();
        let expert_range = self.tp.routed_expert_range(cfg);
        let tiles: Vec<Mxfp4PackedTile> = on_load_pool(self.device, || {
            expert_range
                .clone()
                .into_par_iter()
                .map(|expert| {
                    let prefix = format!("layers.{layer}.ffn.experts.{expert}.{suffix}");
                    load_routed_expert_tile(self.reader, &prefix, expected_shape, &cut)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let residency = self.opts.host_experts.residency(layer);
        let hot_count = hot_count_for_layer(&self.opts, layer, expert_range.len());
        let linear = Mxfp4ExpertLinear::from_tiles_with_range(
            tiles,
            hot_count,
            residency,
            self.opts.act,
            self.device,
            expert_range.start,
            cfg.n_routed_experts,
        )?;
        Ok(Arc::new(linear))
    }

    fn moe(&self, layer: usize) -> Result<Moe> {
        let cfg = self.cfg;
        let prefix = format!("layers.{layer}.ffn");
        let bias = read_1d_f32_vec(
            self.reader,
            &format!("{prefix}.gate.bias"),
            cfg.n_routed_experts,
        )?;
        let bias_vl_name = format!("{prefix}.gate.bias_vl");
        if self.reader.contains(&bias_vl_name) {
            let _ = read_1d_f32_vec(self.reader, &bias_vl_name, cfg.n_routed_experts)?;
        }
        let router = self.dense_tensor(
            &format!("{prefix}.gate"),
            (cfg.n_routed_experts, cfg.hidden_size),
            DType::F32,
        )?;
        let [s1, s3, s2] = shared_expert_shards(cfg, self.tp, layer)?;
        let sp = format!("{prefix}.shared_experts");
        let shared = Expert {
            gate: self.dense_linear(
                &format!("{sp}.w1"),
                (cfg.moe_intermediate_size, cfg.hidden_size),
                s1,
                true,
            )?,
            up: self.dense_linear(
                &format!("{sp}.w3"),
                (cfg.moe_intermediate_size, cfg.hidden_size),
                s3,
                true,
            )?,
            down: self.dense_linear(
                &format!("{sp}.w2"),
                (cfg.hidden_size, cfg.moe_intermediate_size),
                s2,
                true,
            )?,
        };
        let w1 = self.routed_mxfp4_proj(layer, ExpertProj::W1)?;
        let w3 = self.routed_mxfp4_proj(layer, ExpertProj::W3)?;
        let w2 = self.routed_mxfp4_proj(layer, ExpertProj::W2)?;
        let routed = Expert {
            gate: w1.clone(),
            up: w3.clone(),
            down: w2.clone(),
        };
        let balanced = self.tp.expert_policy == ExpertTpPolicy::BalancedRows;
        let host_cache_slots = self
            .opts
            .hot_experts_per_layer
            .and_then(std::num::NonZeroUsize::new)
            .filter(|_| self.opts.host_experts.residency(layer).on_host());
        Ok(Moe {
            router,
            bias,
            route: RouteSettings {
                experts: cfg.n_routed_experts,
                topk: cfg.n_activated_experts,
                score_func: cfg.score_func,
                norm_topk: cfg.norm_topk_prob,
                scale: cfg.route_scale,
            },
            routed,
            shared,
            routed_limit: cfg.swiglu_limit(layer, false),
            shared_limit: cfg.swiglu_limit(layer, true),
            fast: None,
            route_replay: None,
            host_cache_slots,
            host_cache_backend: HostCacheBackend::default(),
            balanced_tp: balanced.then(|| {
                BalancedMoeTp::new(self.comm, self.tp.expert_output(cfg), cfg.hidden_size)
            }),
            mxfp4_routed: Some((w1, w3, w2)),
        })
    }

    fn hc(&self, layer: usize, which: &str) -> Result<HcParams> {
        let cfg = self.cfg;
        let mix = mix_width(cfg.hc_mult);
        let fn_ = self.dense_tensor(
            &format!("layers.{layer}.hc_{which}_fn"),
            (mix, cfg.hc_mult * cfg.hidden_size),
            DType::F32,
        )?;
        let base = read_1d_f32_tensor(
            self.reader,
            &format!("layers.{layer}.hc_{which}_base"),
            mix,
            self.device,
        )?;
        let scale = read_1d_f32_tensor(
            self.reader,
            &format!("layers.{layer}.hc_{which}_scale"),
            HC_SCALE_COUNT,
            self.device,
        )?;
        Ok(HcParams::new(fn_, base, &scale)?)
    }

    fn engram(&self, layer: usize) -> Result<EngramLayer> {
        let cfg = self.cfg;
        let engram_cfg = cfg
            .engram
            .as_ref()
            .with_context(|| format!("layer {layer} has engram_slot without EngramConfig"))?;
        let dim = cfg.hidden_size;
        let ep = format!("layers.{layer}.engram");
        let q = self.dense_tensor(&format!("{ep}.q_weight"), (cfg.hc_mult, dim), DType::F32)?;
        let k = self.dense_tensor(&format!("{ep}.k_weight"), (cfg.hc_mult, dim), DType::F32)?;
        let wkv_shape = (
            (cfg.hc_mult + 1) * dim,
            engram_cfg.hash_cols() * engram_cfg.head_dim,
        );
        let wkv = self.dense_linear(
            &format!("{ep}.wkv"),
            wkv_shape,
            engram_wkv_shard(cfg, self.tp),
            true,
        )?;
        Ok(EngramLayer {
            gate: EngramGate {
                wkv,
                weight: (q * k)?,
                streams: cfg.hc_mult,
                dim,
                eps: cfg.rms_norm_eps,
            },
            gather: (self.tp.island_world > 1)
                .then(|| AllGather::new(self.reduce.island_comm().unwrap_or(self.comm), 1)),
        })
    }

    fn block(&self, plan: &LayerPlan) -> Result<Block> {
        let cfg = self.cfg;
        let layer = plan.index;
        Ok(Block {
            plan: plan.clone(),
            attn: self.attention(plan)?,
            moe: self.moe(layer)?,
            attn_norm: read_1d_f32_tensor(
                self.reader,
                &format!("layers.{layer}.attn_norm.weight"),
                cfg.hidden_size,
                self.device,
            )?,
            ffn_norm: read_1d_f32_tensor(
                self.reader,
                &format!("layers.{layer}.ffn_norm.weight"),
                cfg.hidden_size,
                self.device,
            )?,
            hc_attn: self.hc(layer, "attn")?,
            hc_ffn: self.hc(layer, "ffn")?,
            engram: plan.engram_slot.map(|_| self.engram(layer)).transpose()?,
            hc: HcSettings {
                streams: cfg.hc_mult,
                sinkhorn_iters: cfg.hc_sinkhorn_iters,
                norm_eps: cfg.rms_norm_eps,
                eps: f64::from(cfg.hc_eps),
            },
            eps: cfg.rms_norm_eps,
            reduce: self.reduce.clone(),
            fast: None,
        })
    }
}

impl Deepseek41HfDirectLoader {
    pub(crate) fn open(files: &[PathBuf]) -> Result<Self> {
        let reader = ShardReader::open(files)?;
        let engram_refs = scan_engram_refs(&reader)?;
        Ok(Self {
            reader,
            engram_refs,
        })
    }

    pub(crate) fn open_dir(dir: &Path) -> Result<Self> {
        let reader = ShardReader::open_dir(dir)?;
        let engram_refs = scan_engram_refs(&reader)?;
        Ok(Self {
            reader,
            engram_refs,
        })
    }

    pub(crate) fn reader(&self) -> &ShardReader {
        &self.reader
    }

    pub(crate) fn engram_refs(&self) -> &[EngramShardRef] {
        &self.engram_refs
    }

    pub(crate) fn load_segment(
        &self,
        cfg: &Deepseek41Config,
        comm: &Arc<Comm>,
        segment: SegmentSpec,
        opts: &HfLoadOptions,
        device: &Device,
    ) -> Result<Deepseek41Model> {
        self.load_segment_with_tokenizer(cfg, None, comm, segment, opts, device)
    }

    pub(crate) fn load_segment_with_tokenizer(
        &self,
        cfg: &Deepseek41Config,
        tokenizer: Option<&tokenizers::Tokenizer>,
        comm: &Arc<Comm>,
        segment: SegmentSpec,
        opts: &HfLoadOptions,
        device: &Device,
    ) -> Result<Deepseek41Model> {
        segment.validate(cfg)?;
        let plans = cfg.layer_plans()?;
        let first = &plans[segment.layer_start];
        ensure!(
            matches!(first.mode, AttnMode::Swa | AttnMode::Full),
            "a segment cannot start at layer {}, which reads state from earlier layers",
            segment.layer_start
        );
        let (tp, reduce) = if opts.hierarchical_tp8 {
            let tp = TpPlan::hierarchical_tp8(cfg, comm.rank(), comm.world_size())?;
            let reduce = Arc::new(Reducer::new_hierarchical(comm, device, cfg.hidden_size)?);
            (tp, reduce)
        } else {
            let tp =
                TpPlan::with_expert_policy(cfg, comm.rank(), comm.world_size(), opts.expert_tp)?;
            let reduce = Arc::new(Reducer::new(comm));
            (tp, reduce)
        };
        let engram = match (&cfg.engram, tokenizer) {
            (Some(engram_cfg), Some(tok)) => {
                let dist = super::hf_engram::EngramDistCtx { comm, device, tp };
                super::hf_engram::open_hf_engram_distributed(
                    &self.engram_refs,
                    tok,
                    engram_cfg,
                    segment,
                    Some(dist),
                )?
            }
            _ => None,
        };
        let ctx = LoadCtx {
            reader: &self.reader,
            cfg,
            tp,
            opts: *opts,
            comm,
            reduce: reduce.clone(),
            device,
        };

        let embed = segment
            .has_embed
            .then(|| -> Result<Embed> {
                Ok(Embed {
                    table: ctx.dense_linear(
                        "embed",
                        (cfg.vocab_size, cfg.hidden_size),
                        island_even_shard(0, tp),
                        false,
                    )?,
                    rows: tp.vocab_rows(cfg),
                    reduce: reduce.clone(),
                })
            })
            .transpose()?;

        let mut blocks = Vec::with_capacity(segment.layers().len());
        for layer in segment.layers() {
            blocks.push(ctx.block(&plans[layer])?);
            if opts.host_experts.residency(layer).on_host() {
                let can_release = if tp.world <= 1 {
                    true
                } else if let Some(ring) =
                    crate::distributed::local_tp_vote_ring().filter(|r| r.world_size() == tp.world)
                {
                    ring.vote_min(layer as u64).is_ok()
                } else {
                    false
                };
                if tp.rank == 0 && can_release {
                    self.reader.release_all_pages();
                }
            }
        }

        let head = segment
            .has_head
            .then(|| -> Result<Head> {
                Ok(Head {
                    norm: read_1d_f32_tensor(&self.reader, "norm.weight", cfg.hidden_size, device)?,
                    proj: ctx.dense_linear(
                        "head",
                        (cfg.vocab_size, cfg.hidden_size),
                        island_even_shard(0, tp),
                        true,
                    )?,
                    gather: (tp.island_world > 1)
                        .then(|| AllGather::new(reduce.island_comm().unwrap_or(comm), 1)),
                    eps: cfg.rms_norm_eps,
                })
            })
            .transpose()?;

        let next_attn_norm = (segment.layer_end < cfg.num_hidden_layers)
            .then(|| {
                read_1d_f32_tensor(
                    &self.reader,
                    &format!("layers.{}.attn_norm.weight", segment.layer_end),
                    cfg.hidden_size,
                    device,
                )
            })
            .transpose()?;

        if tp.world > 1 {
            if let Some(ring) =
                crate::distributed::local_tp_vote_ring().filter(|r| r.world_size() == tp.world)
            {
                let _ = ring.vote_min(segment.layer_end as u64);
            }
        }
        if tp.rank == 0 {
            self.reader.release_all_pages();
            if let Some(engram) = &engram {
                engram.rows.warm_host_tables();
            }
        }

        Ok(Deepseek41Model {
            config: cfg.clone(),
            plans,
            spec: segment,
            tp,
            embed,
            blocks,
            head,
            engram,
            next_attn_norm,
            device: device.clone(),
            reduce,
            fast: None,
        })
    }
}

pub(crate) fn load_hf_segment(
    files: &[PathBuf],
    cfg: &Deepseek41Config,
    comm: &Arc<Comm>,
    segment: SegmentSpec,
    opts: &HfLoadOptions,
    device: &Device,
) -> Result<Deepseek41Model> {
    let loader = Deepseek41HfDirectLoader::open(files)?;
    loader.load_segment(cfg, comm, segment, opts, device)
}

pub(crate) fn load_hf_segment_with_tokenizer(
    files: &[PathBuf],
    cfg: &Deepseek41Config,
    tokenizer: Option<&tokenizers::Tokenizer>,
    comm: &Arc<Comm>,
    segment: SegmentSpec,
    opts: &HfLoadOptions,
    device: &Device,
) -> Result<Deepseek41Model> {
    let loader = Deepseek41HfDirectLoader::open(files)?;
    loader.load_segment_with_tokenizer(cfg, tokenizer, comm, segment, opts, device)
}

pub(crate) fn load_hf_segment_from_dir(
    dir: &Path,
    cfg: &Deepseek41Config,
    comm: &Arc<Comm>,
    segment: SegmentSpec,
    opts: &HfLoadOptions,
    device: &Device,
) -> Result<Deepseek41Model> {
    let loader = Deepseek41HfDirectLoader::open_dir(dir)?;
    loader.load_segment(cfg, comm, segment, opts, device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::{
        config::{EngramConfig, ScoreFunc},
        engram::{EngramAssets, EngramHasher, EngramRows},
        model::{LogitRows, SegmentInput},
        mxfp4::{
            dequant_fp8_e8m0_block32_to_f32, dequant_mxfp4_raw_reference, pack_mxfp4_matrix_sm70,
            FP8_BLOCK32, NVFP4_GROUP,
        },
    };
    use float8::F8E4M3;
    use half::bf16;
    use mistralrs_quant::{Id, UnquantLinear};
    use safetensors::tensor::{Dtype as SafeDtype, TensorView};

    const VOCAB: usize = 64;
    const HIDDEN: usize = 64;
    const HEADS: usize = 4;
    const TP2_HEADS: usize = 16;
    const HEAD_DIM: usize = 32;
    const ROPE_DIM: usize = 8;
    const Q_RANK: usize = 32;
    const O_RANK: usize = 32;
    const O_GROUPS: usize = 2;
    const INTER: usize = 64;
    const EXPERTS: usize = 4;
    const TOPK: usize = 2;
    const INDEX_HEADS: usize = 2;
    const INDEX_DIM: usize = 32;
    const INDEX_TOPK: usize = 3;
    const HC_MULT: usize = 4;
    const FORWARD_TOL: f32 = 1e-4;
    const STAGE_TOL: f32 = 1e-5;

    #[derive(Clone, Copy)]
    enum ExpertFmt {
        NativeMxfp4,
        Nvfp4,
    }

    struct RawTensorData {
        name: String,
        dtype: SafeDtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        fn f32_val(&mut self, scale: f32) -> f32 {
            let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        }

        fn bf16_vec(&mut self, count: usize, scale: f32) -> (Vec<f32>, Vec<u8>) {
            let mut vals = Vec::with_capacity(count);
            let mut bytes = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let q = bf16::from_f32(self.f32_val(scale));
                vals.push(q.to_f32());
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            (vals, bytes)
        }

        fn f32_vec(&mut self, count: usize, scale: f32) -> (Vec<f32>, Vec<u8>) {
            let mut vals = Vec::with_capacity(count);
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                let v = self.f32_val(scale);
                vals.push(v);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (vals, bytes)
        }

        fn norm_bf16(&mut self, len: usize) -> (Vec<f32>, Vec<u8>) {
            let mut vals = Vec::with_capacity(len);
            let mut bytes = Vec::with_capacity(len * 2);
            for _ in 0..len {
                let q = bf16::from_f32(1.0 + self.f32_val(0.2));
                vals.push(q.to_f32());
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            (vals, bytes)
        }

        fn fp8_block32(
            &mut self,
            rows: usize,
            cols: usize,
            scale: f32,
        ) -> (Vec<f32>, Vec<u8>, Vec<u8>) {
            let sr = rows.div_ceil(FP8_BLOCK32);
            let sc = cols.div_ceil(FP8_BLOCK32);
            let fp8: Vec<u8> = (0..rows * cols)
                .map(|_| F8E4M3::from_f32(self.f32_val(scale)).to_bits())
                .collect();
            let e8m0: Vec<u8> = (0..sr * sc)
                .map(|_| 124 + (self.next_u32() % 5) as u8)
                .collect();
            let f32_vals = dequant_fp8_e8m0_block32_to_f32(&fp8, &e8m0, rows, cols).unwrap();
            (f32_vals, fp8, e8m0)
        }

        fn mxfp4(&mut self, rows: usize, cols: usize) -> (Vec<f32>, Vec<u8>, Vec<u8>) {
            let codes: Vec<u8> = (0..rows * cols / 2)
                .map(|_| {
                    let lo = (self.next_u32() % 16) as u8;
                    let hi = (self.next_u32() % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let e8m0: Vec<u8> = (0..rows * (cols / MXFP4_BLOCK))
                .map(|_| 122 + (self.next_u32() % 7) as u8)
                .collect();
            let f32_vals = dequant_mxfp4_raw_reference(&codes, &e8m0, rows, cols).unwrap();
            (f32_vals, codes, e8m0)
        }
    }

    struct SynthCheckpoint {
        cfg: Deepseek41Config,
        dir: tempfile::TempDir,
        files: Vec<PathBuf>,
        ref_model: Deepseek41Model,
    }

    struct TestEngramRows {
        width: usize,
    }

    impl EngramRows for TestEngramRows {
        fn row_values(&self) -> usize {
            self.width
        }

        fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
            Ok(rows
                .iter()
                .flat_map(|&row| {
                    (0..self.width).map(move |i| {
                        ((row as f32 * 0.29 + i as f32 + slot as f32 * 3.0) * 0.17).sin()
                    })
                })
                .collect())
        }
    }

    fn test_config(heads: usize, reindex: bool, with_engram: bool) -> Deepseek41Config {
        let index_source_layers = if reindex { vec![1, 2, 3] } else { vec![1, 2] };
        let engram = with_engram.then(|| EngramConfig {
            layer_ids: vec![1],
            num_embeddings: vec![1320],
            max_ngram_size: 3,
            vocab_size: VOCAB,
            n_heads: 8,
            head_dim: HEAD_DIM,
            pad_id: 2,
            compressed_vocab_size: 40,
            file: String::new(),
        });
        Deepseek41Config {
            vocab_size: VOCAB,
            hidden_size: HIDDEN,
            num_hidden_layers: 4,
            num_attention_heads: heads,
            head_dim: HEAD_DIM,
            rope_head_dim: ROPE_DIM,
            q_lora_rank: Q_RANK,
            o_lora_rank: O_RANK,
            o_groups: O_GROUPS,
            window_size: 4,
            rms_norm_eps: 1e-20,
            n_routed_experts: EXPERTS,
            n_activated_experts: TOPK,
            moe_intermediate_size: INTER,
            route_scale: 1.5,
            norm_topk_prob: true,
            score_func: ScoreFunc::SqrtSoftplus,
            swiglu_limit_exp: vec![10.0; 4],
            swiglu_limit_shexp: vec![10.0; 4],
            compress_ratios: vec![0, 2, 1, 1],
            kv_source_layers: vec![1, 2],
            index_source_layers,
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            original_seq_len: 64,
            rope_factor: 4.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            index_n_heads: INDEX_HEADS,
            index_head_dim: INDEX_DIM,
            index_topk: INDEX_TOPK,
            candidate_source_layer: Some(2),
            candidate_topk_blocks: 2,
            candidate_block_size: 2,
            hc_mult: HC_MULT,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram,
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            max_position_embeddings: 256,
        }
    }

    fn test_engram_assets(cfg: &Deepseek41Config) -> EngramAssets {
        let engram = cfg.engram.as_ref().unwrap();
        let primes = [
            67i64, 71, 73, 79, 83, 89, 97, 101, 67, 71, 73, 79, 83, 89, 97, 101,
        ];
        let mut offsets = Vec::with_capacity(16);
        let mut acc = 0i64;
        for &p in &primes {
            offsets.push(acc);
            acc += p;
        }
        assert_eq!(acc as usize, engram.num_embeddings[0]);
        let layers = EngramHasher::split_layers(&primes, &offsets, &[3, 5, 7], engram).unwrap();
        let token_map = (0..VOCAB as u32).map(|i| i % 40).collect();
        EngramAssets {
            hasher: EngramHasher::new(token_map, layers, engram).unwrap(),
            rows: Arc::new(TestEngramRows {
                width: engram.head_dim,
            }),
        }
    }

    fn f32_tensor(vals: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(vals, shape.to_vec(), &Device::Cpu).unwrap()
    }

    fn unquant_f32(vals: Vec<f32>, shape: &[usize]) -> Result<Arc<dyn QuantMethod>> {
        let w = f32_tensor(vals, shape);
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(candle_nn::Linear::new(w, None)),
        )?))
    }

    fn build_checkpoint(
        seed: u64,
        heads: usize,
        fmt: ExpertFmt,
        reindex: bool,
        with_engram: bool,
        mixed_bf16_dense: bool,
    ) -> Result<SynthCheckpoint> {
        let cfg = test_config(heads, reindex, with_engram);
        let plans = cfg.layer_plans()?;
        struct SynthWriter {
            rng: Rng,
            raw_tensors: Vec<(usize, RawTensorData)>,
        }
        impl SynthWriter {
            fn push(
                &mut self,
                shard_idx: usize,
                name: String,
                dtype: SafeDtype,
                shape: Vec<usize>,
                bytes: Vec<u8>,
            ) {
                self.raw_tensors.push((
                    shard_idx,
                    RawTensorData {
                        name,
                        dtype,
                        shape,
                        bytes,
                    },
                ));
            }

            fn bf16_vec(
                &mut self,
                shard_idx: usize,
                name: String,
                len: usize,
                norm: bool,
            ) -> Vec<f32> {
                let (vals, bytes) = if norm {
                    self.rng.norm_bf16(len)
                } else {
                    self.rng.bf16_vec(len, 0.4)
                };
                self.push(shard_idx, name, SafeDtype::BF16, vec![len], bytes);
                vals
            }

            fn bf16_mat(
                &mut self,
                shard_idx: usize,
                name: String,
                rows: usize,
                cols: usize,
                scale: f32,
            ) -> Vec<f32> {
                let (vals, bytes) = self.rng.bf16_vec(rows * cols, scale);
                self.push(shard_idx, name, SafeDtype::BF16, vec![rows, cols], bytes);
                vals
            }

            fn f32_arr(
                &mut self,
                shard_idx: usize,
                name: String,
                shape: Vec<usize>,
                scale: f32,
            ) -> Vec<f32> {
                let count: usize = shape.iter().product();
                let (vals, bytes) = self.rng.f32_vec(count, scale);
                self.push(shard_idx, name, SafeDtype::F32, shape, bytes);
                vals
            }

            fn dense(
                &mut self,
                shard_idx: usize,
                prefix: &str,
                rows: usize,
                cols: usize,
                scale: f32,
                use_bf16: bool,
            ) -> Vec<f32> {
                if use_bf16 {
                    let (vals, bytes) = self.rng.bf16_vec(rows * cols, scale);
                    self.push(
                        shard_idx,
                        format!("{prefix}.weight"),
                        SafeDtype::BF16,
                        vec![rows, cols],
                        bytes,
                    );
                    vals
                } else {
                    let (vals, fp8, e8m0) = self.rng.fp8_block32(rows, cols, scale);
                    self.push(
                        shard_idx,
                        format!("{prefix}.weight"),
                        SafeDtype::F8_E4M3,
                        vec![rows, cols],
                        fp8,
                    );
                    self.push(
                        shard_idx,
                        format!("{prefix}.scale"),
                        SafeDtype::F8_E8M0,
                        vec![rows.div_ceil(FP8_BLOCK32), cols.div_ceil(FP8_BLOCK32)],
                        e8m0,
                    );
                    vals
                }
            }

            fn expert_proj(
                &mut self,
                shard_idx: usize,
                layer: usize,
                fmt: ExpertFmt,
                proj: &str,
                rows: usize,
                cols: usize,
            ) -> Vec<f32> {
                let mut stacked = Vec::with_capacity(EXPERTS * rows * cols);
                for e in 0..EXPERTS {
                    let (f32_vals, codes, e8m0) = self.rng.mxfp4(rows, cols);
                    stacked.extend_from_slice(&f32_vals);
                    let prefix = format!("layers.{layer}.ffn.experts.{e}.{proj}");
                    match fmt {
                        ExpertFmt::NativeMxfp4 => {
                            self.push(
                                shard_idx,
                                format!("{prefix}.weight"),
                                SafeDtype::I8,
                                vec![rows, cols / 2],
                                codes,
                            );
                            self.push(
                                shard_idx,
                                format!("{prefix}.scale"),
                                SafeDtype::F8_E8M0,
                                vec![rows, cols / MXFP4_BLOCK],
                                e8m0,
                            );
                        }
                        ExpertFmt::Nvfp4 => {
                            let global_scale = 2.0f32;
                            let nv_scales: Vec<u8> = e8m0
                                .iter()
                                .flat_map(|&exp| {
                                    let s = 2.0f32.powi(i32::from(exp) - 127) / global_scale;
                                    let q = F8E4M3::from_f32(s).to_bits();
                                    [q, q]
                                })
                                .collect();
                            self.push(
                                shard_idx,
                                format!("{prefix}.weight"),
                                SafeDtype::U8,
                                vec![rows, cols / 2],
                                codes,
                            );
                            self.push(
                                shard_idx,
                                format!("{prefix}.weight_scale"),
                                SafeDtype::F8_E4M3,
                                vec![rows, cols / NVFP4_GROUP],
                                nv_scales,
                            );
                            self.push(
                                shard_idx,
                                format!("{prefix}.weight_scale_2"),
                                SafeDtype::F32,
                                vec![],
                                global_scale.to_le_bytes().to_vec(),
                            );
                        }
                    }
                }
                stacked
            }
        }

        let mut w = SynthWriter {
            rng: Rng(seed),
            raw_tensors: Vec::new(),
        };

        let embed_vals = w.bf16_mat(0, "embed.weight".into(), VOCAB, HIDDEN, 0.5);
        let norm_vals = w.bf16_vec(2, "norm.weight".into(), HIDDEN, true);
        let head_vals = w.bf16_mat(2, "head.weight".into(), VOCAB, HIDDEN, 0.3);

        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let reduce = Arc::new(Reducer::new(&comm));
        let tp = TpPlan::new(&cfg, 0, 1)?;
        let mut ref_blocks = Vec::with_capacity(4);

        for plan in &plans {
            let l = plan.index;
            let shard_idx = match l {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            };
            let bf16_dense = mixed_bf16_dense && (l % 2 == 1);
            let attn_norm_vals = w.bf16_vec(
                if l == 2 { 1 } else { shard_idx },
                format!("layers.{l}.attn_norm.weight"),
                HIDDEN,
                true,
            );
            let ffn_norm_vals = w.bf16_vec(
                shard_idx,
                format!("layers.{l}.ffn_norm.weight"),
                HIDDEN,
                true,
            );

            let mix = mix_width(HC_MULT);
            let mut mk_hc = |which: &str| -> Result<HcParams> {
                let fn_v = w.f32_arr(
                    shard_idx,
                    format!("layers.{l}.hc_{which}_fn"),
                    vec![mix, HC_MULT * HIDDEN],
                    0.15,
                );
                let base_v = w.f32_arr(
                    shard_idx,
                    format!("layers.{l}.hc_{which}_base"),
                    vec![mix],
                    0.3,
                );
                let scale_v = w.f32_arr(
                    shard_idx,
                    format!("layers.{l}.hc_{which}_scale"),
                    vec![3],
                    0.5,
                );
                Ok(HcParams::new(
                    f32_tensor(fn_v, &[mix, HC_MULT * HIDDEN]),
                    f32_tensor(base_v, &[mix]),
                    &f32_tensor(scale_v, &[3]),
                )?)
            };
            let hc_attn = mk_hc("attn")?;
            let hc_ffn = mk_hc("ffn")?;

            let wq_a_v = w.dense(
                shard_idx,
                &format!("layers.{l}.attn.wq_a"),
                Q_RANK,
                HIDDEN,
                0.25,
                bf16_dense,
            );
            let q_norm_v = w.bf16_vec(
                shard_idx,
                format!("layers.{l}.attn.q_norm.weight"),
                Q_RANK,
                true,
            );
            let wq_b_v = w.dense(
                shard_idx,
                &format!("layers.{l}.attn.wq_b"),
                heads * HEAD_DIM,
                Q_RANK,
                0.25,
                bf16_dense,
            );
            let wkv_v = w.dense(
                shard_idx,
                &format!("layers.{l}.attn.wkv"),
                HEAD_DIM,
                HIDDEN,
                0.25,
                bf16_dense,
            );
            let kv_norm_v = w.bf16_vec(
                shard_idx,
                format!("layers.{l}.attn.kv_norm.weight"),
                HEAD_DIM,
                true,
            );
            let group_w = cfg.n_local_groups_dim();
            let wo_a_v = w.dense(
                shard_idx,
                &format!("layers.{l}.attn.wo_a"),
                O_GROUPS * O_RANK,
                group_w,
                0.25,
                bf16_dense,
            );
            let wo_b_v = w.dense(
                shard_idx,
                &format!("layers.{l}.attn.wo_b"),
                HIDDEN,
                O_GROUPS * O_RANK,
                0.25,
                bf16_dense,
            );
            let sink_v = w.f32_arr(
                shard_idx,
                format!("layers.{l}.attn.attn_sink"),
                vec![heads],
                0.5,
            );

            let compressor = plan
                .owns_compressor()
                .then(|| -> Result<Compressor> {
                    let wkv = f32_tensor(
                        w.bf16_mat(
                            shard_idx,
                            format!("layers.{l}.attn.compressor.wkv.weight"),
                            HEAD_DIM,
                            HIDDEN,
                            0.25,
                        ),
                        &[HEAD_DIM, HIDDEN],
                    );
                    let wgate = (plan.compress_ratio > 1).then(|| {
                        f32_tensor(
                            w.bf16_mat(
                                shard_idx,
                                format!("layers.{l}.attn.compressor.wgate.weight"),
                                HEAD_DIM,
                                HIDDEN,
                                0.25,
                            ),
                            &[HEAD_DIM, HIDDEN],
                        )
                    });
                    let norm = f32_tensor(
                        w.bf16_vec(
                            shard_idx,
                            format!("layers.{l}.attn.compressor.norm.weight"),
                            HEAD_DIM,
                            true,
                        ),
                        &[HEAD_DIM],
                    );
                    Ok(Compressor {
                        wkv,
                        wgate,
                        norm,
                        ratio: plan.compress_ratio,
                        eps: cfg.rms_norm_eps,
                    })
                })
                .transpose()?;

            let indexer = plan
                .has_indexer()
                .then(|| -> Result<Indexer> {
                    let wq_b = f32_tensor(
                        w.dense(
                            shard_idx,
                            &format!("layers.{l}.attn.indexer.wq_b"),
                            INDEX_HEADS * INDEX_DIM,
                            Q_RANK,
                            0.25,
                            bf16_dense,
                        ),
                        &[INDEX_HEADS * INDEX_DIM, Q_RANK],
                    );
                    let proj = f32_tensor(
                        w.bf16_mat(
                            shard_idx,
                            format!("layers.{l}.attn.indexer.weights_proj.weight"),
                            INDEX_HEADS,
                            HIDDEN,
                            0.25,
                        ),
                        &[INDEX_HEADS, HIDDEN],
                    );
                    let owns_keys = plan.mode == AttnMode::Full;
                    let wk = owns_keys.then(|| {
                        f32_tensor(
                            w.bf16_mat(
                                shard_idx,
                                format!("layers.{l}.attn.indexer.wk.weight"),
                                INDEX_DIM,
                                HEAD_DIM,
                                0.25,
                            ),
                            &[INDEX_DIM, HEAD_DIM],
                        )
                    });
                    let k_norm = owns_keys.then(|| {
                        f32_tensor(
                            w.bf16_vec(
                                shard_idx,
                                format!("layers.{l}.attn.indexer.k_norm.weight"),
                                INDEX_DIM,
                                true,
                            ),
                            &[INDEX_DIM],
                        )
                    });
                    Ok(Indexer {
                        wq_b,
                        proj,
                        wk,
                        k_norm,
                        heads: INDEX_HEADS,
                        head_dim: INDEX_DIM,
                        act: DType::F32,
                        eps: cfg.rms_norm_eps,
                    })
                })
                .transpose()?;

            let wo_a_layers: Vec<Arc<dyn QuantMethod>> = (0..O_GROUPS)
                .map(|g| {
                    let slice = wo_a_v[g * O_RANK * group_w..(g + 1) * O_RANK * group_w].to_vec();
                    unquant_f32(slice, &[O_RANK, group_w])
                })
                .collect::<Result<Vec<_>>>()?;

            let attn = Attention {
                plan: plan.clone(),
                weights: AttnWeights {
                    wq_a: unquant_f32(wq_a_v, &[Q_RANK, HIDDEN])?,
                    q_norm: f32_tensor(q_norm_v, &[Q_RANK]),
                    wq_b: unquant_f32(wq_b_v, &[heads * HEAD_DIM, Q_RANK])?,
                    wkv: unquant_f32(wkv_v, &[HEAD_DIM, HIDDEN])?,
                    kv_norm: f32_tensor(kv_norm_v, &[HEAD_DIM]),
                    wo_a: wo_a_layers,
                    wo_b: unquant_f32(wo_b_v, &[HIDDEN, O_GROUPS * O_RANK])?,
                    sinks: f32_tensor(sink_v, &[heads]),
                    compressor,
                    indexer,
                },
                settings: AttnSettings {
                    local_heads: heads,
                    head_dim: HEAD_DIM,
                    window: cfg.window_size,
                    eps: cfg.rms_norm_eps,
                    index_topk: INDEX_TOPK,
                    candidate_topk_blocks: cfg.candidate_topk_blocks,
                    candidate_block_size: cfg.candidate_block_size,
                },
                rope: RopeSpec::for_layer(&cfg, plan.compress_ratio),
                engine: AttnEngine::default(),
            };

            let router_v = w.bf16_mat(
                shard_idx,
                format!("layers.{l}.ffn.gate.weight"),
                EXPERTS,
                HIDDEN,
                0.5,
            );
            let bias_v = w.f32_arr(
                shard_idx,
                format!("layers.{l}.ffn.gate.bias"),
                vec![EXPERTS],
                0.2,
            );

            let s1_v = w.dense(
                shard_idx,
                &format!("layers.{l}.ffn.shared_experts.w1"),
                INTER,
                HIDDEN,
                0.25,
                bf16_dense,
            );
            let s3_v = w.dense(
                shard_idx,
                &format!("layers.{l}.ffn.shared_experts.w3"),
                INTER,
                HIDDEN,
                0.25,
                bf16_dense,
            );
            let s2_v = w.dense(
                shard_idx,
                &format!("layers.{l}.ffn.shared_experts.w2"),
                HIDDEN,
                INTER,
                0.25,
                bf16_dense,
            );

            let w1_all = w.expert_proj(shard_idx, l, fmt, "w1", INTER, HIDDEN);
            let w3_all = w.expert_proj(shard_idx, l, fmt, "w3", INTER, HIDDEN);
            let w2_all = w.expert_proj(shard_idx, l, fmt, "w2", HIDDEN, INTER);

            let moe = Moe {
                router: f32_tensor(router_v, &[EXPERTS, HIDDEN]),
                bias: bias_v,
                route: RouteSettings {
                    experts: EXPERTS,
                    topk: TOPK,
                    score_func: cfg.score_func,
                    norm_topk: cfg.norm_topk_prob,
                    scale: cfg.route_scale,
                },
                routed: Expert {
                    gate: unquant_f32(w1_all, &[EXPERTS, INTER, HIDDEN])?,
                    up: unquant_f32(w3_all, &[EXPERTS, INTER, HIDDEN])?,
                    down: unquant_f32(w2_all, &[EXPERTS, HIDDEN, INTER])?,
                },
                shared: Expert {
                    gate: unquant_f32(s1_v, &[INTER, HIDDEN])?,
                    up: unquant_f32(s3_v, &[INTER, HIDDEN])?,
                    down: unquant_f32(s2_v, &[HIDDEN, INTER])?,
                },
                routed_limit: cfg.swiglu_limit(l, false),
                shared_limit: cfg.swiglu_limit(l, true),
                fast: None,
                route_replay: None,
                host_cache_slots: None,
                host_cache_backend: HostCacheBackend::default(),
                balanced_tp: None,
                mxfp4_routed: None,
            };

            let engram_layer = plan
                .engram_slot
                .map(|_| -> Result<EngramLayer> {
                    let ec = cfg.engram.as_ref().unwrap();
                    let eq = w.bf16_mat(
                        shard_idx,
                        format!("layers.{l}.engram.q_weight"),
                        HC_MULT,
                        HIDDEN,
                        0.3,
                    );
                    let ek = w.bf16_mat(
                        shard_idx,
                        format!("layers.{l}.engram.k_weight"),
                        HC_MULT,
                        HIDDEN,
                        0.3,
                    );
                    let wkv_rows = (HC_MULT + 1) * HIDDEN;
                    let wkv_cols = ec.hash_cols() * ec.head_dim;
                    let ewkv = w.dense(
                        shard_idx,
                        &format!("layers.{l}.engram.wkv"),
                        wkv_rows,
                        wkv_cols,
                        0.2,
                        bf16_dense,
                    );
                    // Large engram.embed table stays unmaterialized in EngramShardRef.
                    let emb_rows = ec.num_embeddings[0];
                    let emb_cols = 16usize;
                    w.push(
                        shard_idx,
                        format!("layers.{l}.engram.embed.weight"),
                        SafeDtype::I8,
                        vec![emb_rows, emb_cols],
                        vec![0x11u8; emb_rows * emb_cols],
                    );
                    w.push(
                        shard_idx,
                        format!("layers.{l}.engram.embed.scale"),
                        SafeDtype::F8_E8M0,
                        vec![emb_rows, 1],
                        vec![127u8; emb_rows],
                    );
                    Ok(EngramLayer {
                        gate: EngramGate {
                            wkv: unquant_f32(ewkv, &[wkv_rows, wkv_cols])?,
                            weight: (f32_tensor(eq, &[HC_MULT, HIDDEN])
                                * f32_tensor(ek, &[HC_MULT, HIDDEN]))?,
                            streams: HC_MULT,
                            dim: HIDDEN,
                            eps: cfg.rms_norm_eps,
                        },
                        gather: None,
                    })
                })
                .transpose()?;

            ref_blocks.push(Block {
                plan: plan.clone(),
                attn,
                moe,
                attn_norm: f32_tensor(attn_norm_vals, &[HIDDEN]),
                ffn_norm: f32_tensor(ffn_norm_vals, &[HIDDEN]),
                hc_attn,
                hc_ffn,
                engram: engram_layer,
                hc: HcSettings {
                    streams: HC_MULT,
                    sinkhorn_iters: cfg.hc_sinkhorn_iters,
                    norm_eps: cfg.rms_norm_eps,
                    eps: f64::from(cfg.hc_eps),
                },
                eps: cfg.rms_norm_eps,
                reduce: reduce.clone(),
                fast: None,
            });
        }

        let dir = tempfile::tempdir()?;
        let shard_names = [
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ];
        let mut weight_map = HashMap::new();
        let mut files = Vec::with_capacity(3);
        let raw_tensors = w.raw_tensors;
        for (idx, fname) in shard_names.iter().enumerate() {
            let path = dir.path().join(fname);
            let items: Vec<&RawTensorData> = raw_tensors
                .iter()
                .filter(|(s, _)| *s == idx)
                .map(|(_, d)| d)
                .collect();
            let views: Vec<(&str, TensorView<'_>)> = items
                .iter()
                .map(|d| {
                    weight_map.insert(d.name.clone(), (*fname).to_string());
                    Ok((
                        d.name.as_str(),
                        TensorView::new(d.dtype, d.shape.clone(), &d.bytes)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            safetensors::serialize_to_file(views, None, &path)?;
            files.push(path);
        }
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string(&serde_json::json!({ "weight_map": weight_map }))?,
        )?;

        let ref_model = Deepseek41Model {
            engram: with_engram.then(|| test_engram_assets(&cfg)),
            config: cfg.clone(),
            plans,
            spec: SegmentSpec::whole(4),
            tp,
            embed: Some(Embed {
                table: unquant_f32(embed_vals, &[VOCAB, HIDDEN])?,
                rows: 0..VOCAB,
                reduce: reduce.clone(),
            }),
            blocks: ref_blocks,
            head: Some(Head {
                norm: f32_tensor(norm_vals, &[HIDDEN]),
                proj: unquant_f32(head_vals, &[VOCAB, HIDDEN])?,
                gather: None,
                eps: cfg.rms_norm_eps,
            }),
            next_attn_norm: None,
            device: Device::Cpu,
            reduce,
            fast: None,
        };

        Ok(SynthCheckpoint {
            cfg,
            dir,
            files,
            ref_model,
        })
    }

    fn run_prefill_and_decode(model: &Deepseek41Model, tokens: &[u32]) -> Result<Vec<f32>> {
        let split = tokens.len() - 3;
        let mut state = model.new_state(32)?;
        let prefill = model.forward(
            SegmentInput {
                start: 0,
                tokens: Some(&tokens[..split]),
                stream: None,
            },
            LogitRows::All,
            &mut state,
        )?;
        let mut out = prefill.logits.unwrap().flatten_all()?.to_vec1::<f32>()?;
        for (step, &tok) in tokens[split..].iter().enumerate() {
            let dec = model.forward(
                SegmentInput {
                    start: split + step,
                    tokens: Some(&[tok]),
                    stream: None,
                },
                LogitRows::Last,
                &mut state,
            )?;
            out.extend(dec.logits.unwrap().flatten_all()?.to_vec1::<f32>()?);
        }
        Ok(out)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn native_mxfp4_multishard_with_engram_matches_f32_reference() -> Result<()> {
        let ckpt = build_checkpoint(101, HEADS, ExpertFmt::NativeMxfp4, true, true, true)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let loader = Deepseek41HfDirectLoader::open_dir(ckpt.dir.path())?;
        assert_eq!(loader.engram_refs().len(), 1);
        assert_eq!(loader.engram_refs()[0].layer, 1);
        assert_eq!(loader.engram_refs()[0].weight.shape, vec![1320, 16]);
        assert_eq!(
            loader.engram_refs()[0].scale.as_ref().unwrap().shape,
            vec![1320, 1]
        );

        let mut model = loader.load_segment(
            &ckpt.cfg,
            &comm,
            SegmentSpec::whole(4),
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        model.engram = Some(test_engram_assets(&ckpt.cfg));

        let tokens = [3u32, 11, 27, 5, 19, 41, 8, 14, 52];
        let want = run_prefill_and_decode(&ckpt.ref_model, &tokens)?;
        let got = run_prefill_and_decode(&model, &tokens)?;
        let err = max_abs_diff(&got, &want);
        assert!(err < FORWARD_TOL, "max_abs {err} >= {FORWARD_TOL}");
        Ok(())
    }

    #[test]
    fn nvfp4_and_reuse_mode_match_f32_reference() -> Result<()> {
        let ckpt = build_checkpoint(202, HEADS, ExpertFmt::Nvfp4, false, false, false)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let model = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm,
            SegmentSpec::whole(4),
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        assert_eq!(model.plans[0].mode, AttnMode::Swa);
        assert_eq!(model.plans[1].mode, AttnMode::Full);
        assert_eq!(model.plans[2].mode, AttnMode::Full);
        assert!(model.plans[2].is_decoder_source());
        assert_eq!(model.plans[3].mode, AttnMode::Reuse);

        let tokens = [1u32, 9, 17, 33, 45, 7, 22, 60, 4];
        let want = run_prefill_and_decode(&ckpt.ref_model, &tokens)?;
        let got = run_prefill_and_decode(&model, &tokens)?;
        let err = max_abs_diff(&got, &want);
        assert!(err < FORWARD_TOL, "max_abs {err} >= {FORWARD_TOL}");
        Ok(())
    }

    #[test]
    fn segment_stage0_and_stage1_slicing_hands_over_exactly() -> Result<()> {
        let ckpt = build_checkpoint(303, HEADS, ExpertFmt::NativeMxfp4, true, false, false)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let whole = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm,
            SegmentSpec::whole(4),
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        let stage0 = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm,
            SegmentSpec {
                layer_start: 0,
                layer_end: 2,
                has_embed: true,
                has_head: false,
            },
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        let stage1 = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm,
            SegmentSpec {
                layer_start: 2,
                layer_end: 4,
                has_embed: false,
                has_head: true,
            },
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        assert!(stage0.embed.is_some() && stage0.head.is_none() && stage0.next_attn_norm.is_some());
        assert!(stage1.embed.is_none() && stage1.head.is_some() && stage1.next_attn_norm.is_none());

        let tokens = [5u32, 12, 24, 36, 48, 6, 18, 30, 42];
        let expected = run_prefill_and_decode(&whole, &tokens)?;

        let mut s0 = stage0.new_state(32)?;
        let mut s1 = stage1.new_state(32)?;
        let mut got = Vec::new();
        let split = tokens.len() - 3;

        let out0 = stage0.forward(
            SegmentInput {
                start: 0,
                tokens: Some(&tokens[..split]),
                stream: None,
            },
            LogitRows::None,
            &mut s0,
        )?;
        let out1 = stage1.forward(
            SegmentInput {
                start: 0,
                tokens: None,
                stream: Some(out0.stream),
            },
            LogitRows::All,
            &mut s1,
        )?;
        got.extend(out1.logits.unwrap().flatten_all()?.to_vec1::<f32>()?);

        for (step, &tok) in tokens[split..].iter().enumerate() {
            let start = split + step;
            let o0 = stage0.forward(
                SegmentInput {
                    start,
                    tokens: Some(&[tok]),
                    stream: None,
                },
                LogitRows::None,
                &mut s0,
            )?;
            let o1 = stage1.forward(
                SegmentInput {
                    start,
                    tokens: None,
                    stream: Some(o0.stream),
                },
                LogitRows::Last,
                &mut s1,
            )?;
            got.extend(o1.logits.unwrap().flatten_all()?.to_vec1::<f32>()?);
        }

        let err = max_abs_diff(&got, &expected);
        assert!(err < STAGE_TOL, "stage handover max_abs {err}");
        Ok(())
    }

    #[test]
    fn partial_hot_slot_residency_preserves_exact_outputs() -> Result<()> {
        let ckpt = build_checkpoint(404, HEADS, ExpertFmt::NativeMxfp4, true, false, false)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let all_hot = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm,
            SegmentSpec::whole(4),
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        let partial = load_hf_segment_from_dir(
            ckpt.dir.path(),
            &ckpt.cfg,
            &comm,
            SegmentSpec::whole(4),
            &HfLoadOptions {
                act: DType::F32,
                host_experts: HostExperts::FromLayer(2),
                expert_tp: ExpertTpPolicy::BlockAligned,
                hot_experts_per_layer: Some(2),
                hierarchical_tp8: false,
            },
            &Device::Cpu,
        )?;

        let tokens = [2u32, 13, 29, 44, 51, 9, 17, 25, 33];
        let want = run_prefill_and_decode(&all_hot, &tokens)?;
        let got = run_prefill_and_decode(&partial, &tokens)?;
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn tp_cuts_cover_all_projections_and_sum_to_full() -> Result<()> {
        use crate::models::deepseek41::{
            ops::quant_forward,
            state::{Frame, SeqState},
        };

        let ckpt = build_checkpoint(505, TP2_HEADS, ExpertFmt::NativeMxfp4, true, true, false)?;
        let comm1 = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let full = load_hf_segment(
            &ckpt.files,
            &ckpt.cfg,
            &comm1,
            SegmentSpec::whole(4),
            &HfLoadOptions::default(),
            &Device::Cpu,
        )?;
        let loader = Deepseek41HfDirectLoader::open(&ckpt.files)?;
        let plans = ckpt.cfg.layer_plans()?;
        let reduce = Arc::new(Reducer::new(&comm1));
        let mut ctxs = Vec::with_capacity(2);
        for rank in 0..2 {
            ctxs.push(LoadCtx {
                reader: loader.reader(),
                cfg: &ckpt.cfg,
                tp: TpPlan::new(&ckpt.cfg, rank, 2)?,
                opts: HfLoadOptions::default(),
                comm: &comm1,
                reduce: reduce.clone(),
                device: &Device::Cpu,
            });
        }

        let tokens = [4u32, 33, 28, 49, 50, 1];
        let full_emb = full
            .embed
            .as_ref()
            .unwrap()
            .forward(&tokens, &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut emb_sum = vec![0f32; full_emb.len()];
        for ctx in &ctxs {
            let emb = Embed {
                table: ctx.dense_linear("embed", (VOCAB, HIDDEN), even_shard(0, ctx.tp), false)?,
                rows: ctx.tp.vocab_rows(&ckpt.cfg),
                reduce: reduce.clone(),
            };
            let part = emb
                .forward(&tokens, &Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (acc, v) in emb_sum.iter_mut().zip(part) {
                *acc += v;
            }
        }
        assert!(max_abs_diff(&emb_sum, &full_emb) < FORWARD_TOL);

        let x = Tensor::from_vec(
            (0..6 * HIDDEN)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect::<Vec<_>>(),
            (6, HIDDEN),
            &Device::Cpu,
        )?;

        let full_head = quant_forward(&full.head.as_ref().unwrap().proj, &x)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let h0 = quant_forward(
            &ctxs[0].dense_linear("head", (VOCAB, HIDDEN), even_shard(0, ctxs[0].tp), true)?,
            &x,
        )?;
        let h1 = quant_forward(
            &ctxs[1].dense_linear("head", (VOCAB, HIDDEN), even_shard(0, ctxs[1].tp), true)?,
            &x,
        )?;
        let head_cat = Tensor::cat(&[&h0, &h1], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(max_abs_diff(&head_cat, &full_head) < FORWARD_TOL);

        let mut full_state = full.new_state(32)?;
        let full_attn = full
            .block(0)?
            .attn
            .forward(&x, 0, &mut Frame::default(), &mut full_state)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut attn_sum = vec![0f32; full_attn.len()];
        for ctx in &ctxs {
            let attn = ctx.attention(&plans[0])?;
            let mut state = SeqState::new(&ckpt.cfg, &plans, 0..4, 32, &Device::Cpu)?;
            let part = attn
                .forward(&x, 0, &mut Frame::default(), &mut state)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (acc, v) in attn_sum.iter_mut().zip(part) {
                *acc += v;
            }
        }
        assert!(max_abs_diff(&attn_sum, &full_attn) < FORWARD_TOL);

        for layer in 0..4 {
            let full_moe = full
                .block(layer)?
                .moe
                .forward(&x)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let p0 = ctxs[0]
                .moe(layer)?
                .forward(&x)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let p1 = ctxs[1]
                .moe(layer)?
                .forward(&x)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let summed: Vec<f32> = p0.iter().zip(&p1).map(|(a, b)| a + b).collect();
            let err = max_abs_diff(&summed, &full_moe);
            let max_ref = full_moe.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
            let tol = FORWARD_TOL.max(max_ref * 1e-5);
            assert!(
                err <= tol,
                "TP2 MoE layer {layer} max_abs {err} > {tol} (max_ref {max_ref})"
            );
        }

        let ec = ckpt.cfg.engram.as_ref().unwrap();
        let ew_cols = ec.hash_cols() * ec.head_dim;
        let ew_in = Tensor::from_vec(
            (0..4 * ew_cols)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect::<Vec<_>>(),
            (4, ew_cols),
            &Device::Cpu,
        )?;
        let full_ew = quant_forward(&full.block(1)?.engram.as_ref().unwrap().gate.wkv, &ew_in)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let e0 = quant_forward(&ctxs[0].engram(1)?.gate.wkv, &ew_in)?;
        let e1 = quant_forward(&ctxs[1].engram(1)?.gate.wkv, &ew_in)?;
        let e_cat = Tensor::cat(&[&e0, &e1], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(max_abs_diff(&e_cat, &full_ew) < FORWARD_TOL);

        let mut bal_cfg = ckpt.cfg.clone();
        bal_cfg.moe_intermediate_size = crate::models::deepseek41::config::SUPERBLOCK;
        let bal_inter = bal_cfg.moe_intermediate_size;
        let bal_dir = tempfile::tempdir()?;
        let mut bal_rng = Rng(909);
        let mut bal_raw: Vec<RawTensorData> = Vec::new();
        let (_, gw_b) = bal_rng.bf16_vec(EXPERTS * HIDDEN, 0.5);
        bal_raw.push(RawTensorData {
            name: "layers.0.ffn.gate.weight".into(),
            dtype: SafeDtype::BF16,
            shape: vec![EXPERTS, HIDDEN],
            bytes: gw_b,
        });
        let (_, gb_b) = bal_rng.f32_vec(EXPERTS, 0.2);
        bal_raw.push(RawTensorData {
            name: "layers.0.ffn.gate.bias".into(),
            dtype: SafeDtype::F32,
            shape: vec![EXPERTS],
            bytes: gb_b,
        });
        for (proj, rows, cols) in [
            ("w1", bal_inter, HIDDEN),
            ("w3", bal_inter, HIDDEN),
            ("w2", HIDDEN, bal_inter),
        ] {
            let (_, sb) = bal_rng.bf16_vec(rows * cols, 0.25);
            bal_raw.push(RawTensorData {
                name: format!("layers.0.ffn.shared_experts.{proj}.weight"),
                dtype: SafeDtype::BF16,
                shape: vec![rows, cols],
                bytes: sb,
            });
            for e in 0..EXPERTS {
                let (_, codes, e8m0) = bal_rng.mxfp4(rows, cols);
                bal_raw.push(RawTensorData {
                    name: format!("layers.0.ffn.experts.{e}.{proj}.weight"),
                    dtype: SafeDtype::I8,
                    shape: vec![rows, cols / 2],
                    bytes: codes,
                });
                bal_raw.push(RawTensorData {
                    name: format!("layers.0.ffn.experts.{e}.{proj}.scale"),
                    dtype: SafeDtype::F8_E8M0,
                    shape: vec![rows, cols / MXFP4_BLOCK],
                    bytes: e8m0,
                });
            }
        }
        let bal_views: Vec<(&str, TensorView<'_>)> = bal_raw
            .iter()
            .map(|d| {
                Ok((
                    d.name.as_str(),
                    TensorView::new(d.dtype, d.shape.clone(), &d.bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(bal_views, None, &bal_dir.path().join("model.safetensors"))?;
        let bal_reader = ShardReader::open_dir(bal_dir.path())?;
        let full_bal = LoadCtx {
            reader: &bal_reader,
            cfg: &bal_cfg,
            tp: TpPlan::new(&bal_cfg, 0, 1)?,
            opts: HfLoadOptions::default(),
            comm: &comm1,
            reduce: reduce.clone(),
            device: &Device::Cpu,
        }
        .moe(0)?;
        let bal_opts = HfLoadOptions {
            expert_tp: ExpertTpPolicy::BalancedRows,
            ..HfLoadOptions::default()
        };
        let bal0 = LoadCtx {
            reader: &bal_reader,
            cfg: &bal_cfg,
            tp: TpPlan::with_expert_policy(&bal_cfg, 0, 2, ExpertTpPolicy::BalancedRows)?,
            opts: bal_opts,
            comm: &comm1,
            reduce: reduce.clone(),
            device: &Device::Cpu,
        }
        .moe(0)?;
        let bal1 = LoadCtx {
            reader: &bal_reader,
            cfg: &bal_cfg,
            tp: TpPlan::with_expert_policy(&bal_cfg, 1, 2, ExpertTpPolicy::BalancedRows)?,
            opts: bal_opts,
            comm: &comm1,
            reduce,
            device: &Device::Cpu,
        }
        .moe(0)?;
        assert!(bal0.balanced_tp.is_some() && bal1.balanced_tp.is_some());
        let full_w2 = full_bal
            .routed
            .down
            .dequantize_w()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let bal_w2 = Tensor::cat(
            &[
                &bal0.routed.down.dequantize_w()?,
                &bal1.routed.down.dequantize_w()?,
            ],
            1,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_eq!(bal_w2, full_w2);
        Ok(())
    }

    #[test]
    fn mxfp4_expert_linear_partial_slots_route_and_forward_accurately() -> Result<()> {
        let mut rng = Rng(606);
        let (rows, cols) = (32usize, 64usize);
        let mut tiles = Vec::with_capacity(4);
        let mut refs = Vec::with_capacity(4);
        for _ in 0..4 {
            let (f32_vals, codes, e8m0) = rng.mxfp4(rows, cols);
            refs.push(f32_vals);
            tiles.push(pack_mxfp4_matrix_sm70(&codes, &e8m0, rows, cols)?);
        }
        let linear = Mxfp4ExpertLinear::from_tiles(
            tiles,
            2,
            GgufExpertResidency::HostPinned,
            DType::F32,
            &Device::Cpu,
        )?;
        assert_eq!(linear.hot_count(), 2);
        assert_eq!(linear.slot_of_expert(), &[0, 1, -1, -2]);

        let x = Tensor::from_vec(
            (0..2 * cols)
                .map(|i| (i as f32 - 30.0) * 0.05)
                .collect::<Vec<_>>(),
            (2, 1, cols),
            &Device::Cpu,
        )?;
        let ids = Tensor::from_vec(vec![0u32, 3, 2, 1], (2, 2), &Device::Cpu)?;
        let got = linear.gather_forward(&x, &ids)?.to_vec3::<f32>()?;
        let xv = x.flatten_all()?.to_vec1::<f32>()?;
        for t in 0..2 {
            for (k, &eid) in [0usize, 3, 2, 1][t * 2..(t + 1) * 2].iter().enumerate() {
                for r in 0..rows {
                    let want: f32 = (0..cols)
                        .map(|c| xv[t * cols + c] * refs[eid][r * cols + c])
                        .sum();
                    assert!((got[t][k][r] - want).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }
}
