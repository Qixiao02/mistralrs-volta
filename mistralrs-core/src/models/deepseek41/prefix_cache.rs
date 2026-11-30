//! Two-tier L1 GPU (PackedFp4 + packed_index) and L2 Host-Pinned CSA2 KV prefix cache.

use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

use anyhow::{bail, ensure, Result};
use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};

#[cfg(feature = "cuda")]
use crate::cuda::pinned_arena::{
    compute_cu_stream, cuda_context, tensor_device_ptr, OwnedArenaBuffer, PinnedSlabArena,
    RawDmaEvent, RawDmaStream,
};

use super::{
    config::{Deepseek41Config, SegmentSpec},
    state::{SeqState, SourceState},
};

pub const PREFIX_BLOCK_TOKENS: usize = 1024;
pub const PACKED_KV_ROW_BYTES: usize = 288;
pub const PACKED_INDEX_ROW_BYTES: usize = 80;
pub const SWA_WINDOW_TOKENS: usize = 128;
pub const DEFAULT_L1_GPU_MIB: usize = 1536;
pub const DEFAULT_L2_HOST_MIB: usize = 16_384;
pub const PROMOTE_WINDOW_BLOCKS: usize = 8;

#[cfg(feature = "v100")]
const _: () = assert!(
    PACKED_KV_ROW_BYTES == crate::v100::dsv41_idx::PACKED_KV_DIM
        && PACKED_INDEX_ROW_BYTES == crate::v100::dsv41_idx::PACKED_INDEX_DIM
);

const MIB: usize = 1 << 20;
const PREFIX_HASH_MAGIC: &[u8] = b"DSV41PFX1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixBlockKey(pub [u8; 32]);

/// Byte accounting of one `1024`-token CSA2 prefix block for a pipeline segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Csa2StageGeometry {
    pub layer_start: usize,
    pub layer_end: usize,
    pub kv_rows_per_block: usize,
    pub index_rows_per_block: usize,
    pub block_bytes: usize,
}

impl Csa2StageGeometry {
    pub fn for_segment(config: &Deepseek41Config, segment: SegmentSpec) -> Result<Self> {
        Self::for_segment_with_dcp(config, segment, 1)
    }

    pub fn for_segment_with_dcp(
        config: &Deepseek41Config,
        segment: SegmentSpec,
        dcp_size: usize,
    ) -> Result<Self> {
        ensure!(dcp_size > 0, "dcp_size must be non-zero");
        segment.validate(config)?;
        let plans = config.layer_plans()?;
        let mut kv_rows_per_block = 0usize;
        let mut index_rows_per_block = 0usize;
        for plan in plans
            .iter()
            .take(segment.layer_end)
            .skip(segment.layer_start)
        {
            if plan.compress_ratio == 0 {
                continue;
            }
            let stride = if dcp_size > 1 {
                plan.compress_ratio * dcp_size * super::config::DCP_CAND_BLOCK
            } else {
                plan.compress_ratio
            };
            ensure!(
                PREFIX_BLOCK_TOKENS.is_multiple_of(stride),
                "prefix block {} must divide by compress stride {}",
                PREFIX_BLOCK_TOKENS,
                stride
            );
            let rows = (PREFIX_BLOCK_TOKENS / plan.compress_ratio) / dcp_size;
            if plan.owns_compressor() {
                kv_rows_per_block += rows;
            }
            if plan.has_indexer() {
                index_rows_per_block += rows;
            }
        }
        let block_bytes =
            kv_rows_per_block * PACKED_KV_ROW_BYTES + index_rows_per_block * PACKED_INDEX_ROW_BYTES;
        Ok(Self {
            layer_start: segment.layer_start,
            layer_end: segment.layer_end,
            kv_rows_per_block,
            index_rows_per_block,
            block_bytes,
        })
    }

    pub fn bytes_per_token(self) -> usize {
        self.block_bytes / PREFIX_BLOCK_TOKENS
    }

    pub fn block_capacity_for_bytes(self, budget_bytes: usize) -> usize {
        if self.block_bytes == 0 {
            return 0;
        }
        budget_bytes / self.block_bytes
    }

    pub fn token_capacity_for_mib(self, mib: usize) -> usize {
        self.block_capacity_for_bytes(mib.saturating_mul(MIB)) * PREFIX_BLOCK_TOKENS
    }

    pub fn tag(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(self.layer_start as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.layer_end as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.kv_rows_per_block as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.index_rows_per_block as u32).to_le_bytes());
        out
    }
}

/// Chained SHA-256 keys over full `1024`-token blocks scoped by segment geometry.
pub fn compute_prefix_block_keys(
    tokens: &[u32],
    geometry: Csa2StageGeometry,
) -> Vec<PrefixBlockKey> {
    let n_blocks = tokens.len() / PREFIX_BLOCK_TOKENS;
    let mut keys = Vec::with_capacity(n_blocks);
    let mut prev = [0u8; 32];
    let tag = geometry.tag();
    for block_tokens in tokens.chunks_exact(PREFIX_BLOCK_TOKENS) {
        let mut hasher = Sha256::new();
        hasher.update(PREFIX_HASH_MAGIC);
        hasher.update(tag);
        hasher.update(prev);
        for &tok in block_tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();
        prev = digest;
        keys.push(PrefixBlockKey(digest));
    }
    keys
}

/// Unanimous PP2xTP4 collective prefix agreement (`vote_min` across all ranks).
pub fn agree_matched_blocks(local_matched_blocks: usize, peer_min_blocks: usize) -> usize {
    local_matched_blocks.min(peer_min_blocks)
}

/// Collective prefix block agreement across a TP communicator via NCCL AllReduce(Min).
pub fn agree_prefix_blocks_comm(
    local_matched: usize,
    comm: &mistralrs_quant::Comm,
) -> Result<usize> {
    let world_size = comm.world_size();
    if world_size <= 1 {
        return Ok(local_matched);
    }
    if let Some(ring) =
        crate::distributed::local_tp_vote_ring().filter(|ring| ring.world_size() == world_size)
    {
        return Ok(usize::try_from(ring.vote_min(local_matched as u64)?)?);
    }
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    if let mistralrs_quant::Comm::Nccl(nccl) = comm {
        use candle_core::cuda_backend::cudarc::nccl::{result::NcclStatus, ReduceOp};

        let stream = nccl.inner().stream();
        let mut buffer = stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| anyhow::anyhow!("prefix vote alloc failed: {e:?}"))?;
        let send = [local_matched as u64];
        stream
            .memcpy_htod(&send, &mut buffer)
            .map_err(|e| anyhow::anyhow!("prefix vote HtoD failed: {e:?}"))?;
        let status = nccl
            .inner()
            .all_reduce_in_place(&mut buffer, &ReduceOp::Min)
            .map_err(|e| anyhow::anyhow!("prefix vote AllReduce(Min) failed: {e:?}"))?;
        ensure!(
            status == NcclStatus::Success,
            "prefix vote NCCL AllReduce(Min) incomplete"
        );
        let mut recv = [0u64; 1];
        stream
            .memcpy_dtoh(&buffer, &mut recv)
            .map_err(|e| anyhow::anyhow!("prefix vote DtoH failed: {e:?}"))?;
        stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("prefix vote sync failed: {e:?}"))?;
        return Ok(usize::try_from(recv[0])?);
    }
    Ok(local_matched)
}

/// Maps block index to owning TP rank when L2 Host RAM shards blocks over TP4.
pub fn tp_shard_owner(block_idx: usize, tp_world: usize) -> usize {
    assert!(tp_world > 0);
    block_idx % tp_world
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierLocation {
    L1Gpu,
    L2Host { owner_rank: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Csa2BlockPayload {
    pub packed_kv: Vec<u8>,
    pub packed_index: Vec<u8>,
}

impl Csa2BlockPayload {
    pub fn byte_len(&self) -> usize {
        self.packed_kv.len() + self.packed_index.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceBlockSlice {
    pub layer: usize,
    pub ratio: usize,
    pub rows_per_block: usize,
    pub kv_width: usize,
    pub kv_dtype: DType,
    pub kv_row_bytes: usize,
    pub kv_offset: usize,
    pub kv_bytes: usize,
    pub index_width: usize,
    pub index_dtype: DType,
    pub index_row_bytes: usize,
    pub index_offset: usize,
    pub index_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockLayout {
    pub sources: Vec<SourceBlockSlice>,
    pub total_kv_bytes: usize,
    pub total_index_bytes: usize,
    pub total_bytes: usize,
}

impl StateBlockLayout {
    pub fn from_state(state: &SeqState) -> Result<Self> {
        let mut sorted: Vec<(&usize, &SourceState)> = state.sources.iter().collect();
        sorted.sort_unstable_by_key(|(&layer, _)| layer);

        let mut raw = Vec::with_capacity(sorted.len());
        let mut total_kv_bytes = 0usize;
        for (&layer, source) in &sorted {
            let dcp_size = source.dcp_size.max(1);
            let stride = if dcp_size > 1 {
                source.ratio * dcp_size * super::config::DCP_CAND_BLOCK
            } else {
                source.ratio
            };
            ensure!(
                source.ratio > 0 && PREFIX_BLOCK_TOKENS.is_multiple_of(stride),
                "layer {layer} stride {stride} does not divide {}",
                PREFIX_BLOCK_TOKENS
            );
            let rows_per_block = source.local_entry_count(PREFIX_BLOCK_TOKENS);
            let kv_pool = source.kv.pool();
            let idx_pool = source.index_k.pool();
            let kv_width = kv_pool.dim(2)?;
            let kv_dtype = kv_pool.dtype();
            let kv_row_bytes = kv_width * kv_dtype.size_in_bytes();
            let kv_bytes = rows_per_block * kv_row_bytes;
            let index_width = idx_pool.dim(2)?;
            let index_dtype = idx_pool.dtype();
            let index_row_bytes = index_width * index_dtype.size_in_bytes();
            let index_bytes = rows_per_block * index_row_bytes;
            let kv_offset = total_kv_bytes;
            total_kv_bytes += kv_bytes;
            raw.push((
                layer,
                source.ratio,
                rows_per_block,
                kv_width,
                kv_dtype,
                kv_row_bytes,
                kv_offset,
                kv_bytes,
                index_width,
                index_dtype,
                index_row_bytes,
                index_bytes,
            ));
        }

        let mut sources = Vec::with_capacity(raw.len());
        let mut cur_index_offset = total_kv_bytes;
        for (
            layer,
            ratio,
            rows_per_block,
            kv_width,
            kv_dtype,
            kv_row_bytes,
            kv_offset,
            kv_bytes,
            index_width,
            index_dtype,
            index_row_bytes,
            index_bytes,
        ) in raw
        {
            let index_offset = cur_index_offset;
            cur_index_offset += index_bytes;
            sources.push(SourceBlockSlice {
                layer,
                ratio,
                rows_per_block,
                kv_width,
                kv_dtype,
                kv_row_bytes,
                kv_offset,
                kv_bytes,
                index_width,
                index_dtype,
                index_row_bytes,
                index_offset,
                index_bytes,
            });
        }
        let total_index_bytes = cur_index_offset - total_kv_bytes;
        Ok(Self {
            sources,
            total_kv_bytes,
            total_index_bytes,
            total_bytes: cur_index_offset,
        })
    }
}

fn tensor_raw_bytes(t: &Tensor) -> Result<Vec<u8>> {
    let flat = t.to_device(&Device::Cpu)?.contiguous()?.flatten_all()?;
    Ok(match flat.dtype() {
        DType::U8 => flat.to_vec1::<u8>()?,
        DType::F16 => {
            use half::slice::HalfFloatSliceExt;
            bytemuck::cast_slice(flat.to_vec1::<half::f16>()?.reinterpret_cast()).to_vec()
        }
        DType::F32 => bytemuck::cast_slice(&flat.to_vec1::<f32>()?).to_vec(),
        DType::U32 => bytemuck::cast_slice(&flat.to_vec1::<u32>()?).to_vec(),
        other => bail!("unsupported KV cache tensor dtype {other:?}"),
    })
}

pub fn extract_block_from_state(
    state: &SeqState,
    block_idx: usize,
) -> Result<(StateBlockLayout, Csa2BlockPayload)> {
    let layout = StateBlockLayout::from_state(state)?;
    let mut packed_kv = vec![0u8; layout.total_kv_bytes];
    let mut packed_index = vec![0u8; layout.total_index_bytes];
    for slice in &layout.sources {
        let source = state
            .sources
            .get(&slice.layer)
            .ok_or_else(|| anyhow::anyhow!("missing source layer {}", slice.layer))?;
        let row_start = block_idx * slice.rows_per_block;
        let row_end = row_start + slice.rows_per_block;
        ensure!(
            row_end <= source.kv.len() && row_end <= source.index_k.len(),
            "block {block_idx} requires rows {row_start}..{row_end}, source {} holds ({}, {})",
            slice.layer,
            source.kv.len(),
            source.index_k.len()
        );
        let kv_slice = source
            .kv
            .pool()
            .narrow(1, row_start, slice.rows_per_block)?;
        let idx_slice = source
            .index_k
            .pool()
            .narrow(1, row_start, slice.rows_per_block)?;
        packed_kv[slice.kv_offset..slice.kv_offset + slice.kv_bytes]
            .copy_from_slice(&tensor_raw_bytes(&kv_slice)?);
        let rel_idx_off = slice.index_offset - layout.total_kv_bytes;
        packed_index[rel_idx_off..rel_idx_off + slice.index_bytes]
            .copy_from_slice(&tensor_raw_bytes(&idx_slice)?);
    }
    Ok((
        layout,
        Csa2BlockPayload {
            packed_kv,
            packed_index,
        },
    ))
}

pub fn restore_payloads_to_state(
    state: &mut SeqState,
    layout: &StateBlockLayout,
    payloads: &[&Csa2BlockPayload],
) -> Result<usize> {
    if payloads.is_empty() {
        return Ok(0);
    }
    ensure!(
        state.position == 0,
        "prefix restore requires a fresh state at position 0, got {}",
        state.position
    );
    let current_layout = StateBlockLayout::from_state(state)?;
    ensure!(
        &current_layout == layout,
        "state block layout mismatch during prefix restore"
    );
    let n_blocks = payloads.len();
    let total_tokens = n_blocks * PREFIX_BLOCK_TOKENS;

    for slice in &layout.sources {
        let source = state
            .sources
            .get(&slice.layer)
            .ok_or_else(|| anyhow::anyhow!("missing source layer {}", slice.layer))?;
        let total_rows = n_blocks * slice.rows_per_block;
        source.kv.reserve(total_rows)?;
        source.index_k.reserve(total_rows)?;
    }

    for window_start in (0..n_blocks).step_by(PROMOTE_WINDOW_BLOCKS) {
        let window_end = (window_start + PROMOTE_WINDOW_BLOCKS).min(n_blocks);
        for (block_idx, payload) in payloads[window_start..window_end]
            .iter()
            .enumerate()
            .map(|(i, p)| (window_start + i, *p))
        {
            ensure!(
                payload.packed_kv.len() == layout.total_kv_bytes
                    && payload.packed_index.len() == layout.total_index_bytes,
                "payload byte lengths ({}, {}) do not match layout ({}, {})",
                payload.packed_kv.len(),
                payload.packed_index.len(),
                layout.total_kv_bytes,
                layout.total_index_bytes
            );
            for slice in &layout.sources {
                let source = state.sources.get_mut(&slice.layer).unwrap();
                let row_start = block_idx * slice.rows_per_block;
                let kv_bytes =
                    &payload.packed_kv[slice.kv_offset..slice.kv_offset + slice.kv_bytes];
                let kv_tensor = Tensor::from_raw_buffer(
                    kv_bytes,
                    slice.kv_dtype,
                    &[1, slice.rows_per_block, slice.kv_width],
                    source.kv.pool().device(),
                )?;
                source.kv.pool().slice_set(&kv_tensor, 1, row_start)?;

                let rel_idx_off = slice.index_offset - layout.total_kv_bytes;
                let idx_bytes = &payload.packed_index[rel_idx_off..rel_idx_off + slice.index_bytes];
                let idx_tensor = Tensor::from_raw_buffer(
                    idx_bytes,
                    slice.index_dtype,
                    &[1, slice.rows_per_block, slice.index_width],
                    source.index_k.pool().device(),
                )?;
                source.index_k.pool().slice_set(&idx_tensor, 1, row_start)?;
            }
        }
    }

    for slice in &layout.sources {
        let source = state.sources.get_mut(&slice.layer).unwrap();
        let total_rows = n_blocks * slice.rows_per_block;
        source.kv.advance(total_rows)?;
        source.index_k.advance(total_rows)?;
        source.pushed = total_tokens;
    }
    state.skip_to(total_tokens);
    Ok(total_tokens)
}

#[cfg(feature = "cuda")]
pub struct PinnedKvBlock {
    layout: StateBlockLayout,
    buffer: OwnedArenaBuffer,
}

#[cfg(feature = "cuda")]
impl PinnedKvBlock {
    pub fn layout(&self) -> &StateBlockLayout {
        &self.layout
    }

    pub fn byte_len(&self) -> usize {
        self.buffer.len_bytes()
    }

    pub fn is_all_pinned(&self) -> bool {
        self.buffer.is_all_pinned()
    }

    pub(crate) fn read_payload(&self, dma: Option<&mut RawDmaStream>) -> Result<Csa2BlockPayload> {
        let raw = self
            .buffer
            .read_host_bytes(0, self.layout.total_bytes, dma)?;
        Ok(Csa2BlockPayload {
            packed_kv: raw[..self.layout.total_kv_bytes].to_vec(),
            packed_index: raw[self.layout.total_kv_bytes..].to_vec(),
        })
    }
}

#[cfg(feature = "cuda")]
struct PinnedKvDma {
    arena: Arc<Mutex<PinnedSlabArena>>,
    dma: RawDmaStream,
    compute_ready: RawDmaEvent,
    window_event: RawDmaEvent,
    xfer_done: RawDmaEvent,
}

#[cfg(feature = "cuda")]
impl Drop for PinnedKvDma {
    fn drop(&mut self) {
        let _ = self.dma.synchronize();
    }
}

#[cfg(feature = "cuda")]
impl PinnedKvDma {
    fn new(device: &Device, requested_budget_bytes: usize) -> Result<Self> {
        let cap = if requested_budget_bytes > 0 {
            requested_budget_bytes
        } else {
            DEFAULT_L2_HOST_MIB * MIB
        };
        let arena = Arc::new(Mutex::new(PinnedSlabArena::new(device, Some(cap))?));
        let dma = RawDmaStream::new(device)?;
        let ctx = cuda_context(device)?;
        let compute_ready = RawDmaEvent::new(&ctx)?;
        let window_event = RawDmaEvent::new(&ctx)?;
        let xfer_done = RawDmaEvent::new(&ctx)?;
        Ok(Self {
            arena,
            dma,
            compute_ready,
            window_event,
            xfer_done,
        })
    }
}

#[cfg(feature = "cuda")]
struct DmaSliceCopy {
    offset: usize,
    bytes: usize,
    dev_ptr: u64,
}

#[cfg(feature = "cuda")]
pub(crate) fn capture_block_from_state_async(
    state: &SeqState,
    block_idx: usize,
    device: &Device,
    arena: &Arc<Mutex<PinnedSlabArena>>,
    dma: &mut RawDmaStream,
    compute_ready: &RawDmaEvent,
    xfer_done: &RawDmaEvent,
) -> Result<PinnedKvBlock> {
    ensure!(
        device.is_cuda(),
        "async DtoH block capture requires a CUDA device"
    );
    let layout = StateBlockLayout::from_state(state)?;
    let mut copies = Vec::with_capacity(layout.sources.len() * 2);
    for slice in &layout.sources {
        let source = state
            .sources
            .get(&slice.layer)
            .ok_or_else(|| anyhow::anyhow!("missing source layer {}", slice.layer))?;
        let row_start = block_idx * slice.rows_per_block;
        let row_end = row_start + slice.rows_per_block;
        ensure!(
            row_end <= source.kv.len() && row_end <= source.index_k.len(),
            "block {block_idx} requires rows {row_start}..{row_end}, source {} holds ({}, {})",
            slice.layer,
            source.kv.len(),
            source.index_k.len()
        );
        if slice.kv_bytes > 0 {
            let kv_ptr =
                tensor_device_ptr(source.kv.pool())? + (row_start * slice.kv_row_bytes) as u64;
            copies.push(DmaSliceCopy {
                offset: slice.kv_offset,
                bytes: slice.kv_bytes,
                dev_ptr: kv_ptr,
            });
        }
        if slice.index_bytes > 0 {
            let idx_ptr = tensor_device_ptr(source.index_k.pool())?
                + (row_start * slice.index_row_bytes) as u64;
            copies.push(DmaSliceCopy {
                offset: slice.index_offset,
                bytes: slice.index_bytes,
                dev_ptr: idx_ptr,
            });
        }
    }

    let mut buffer = OwnedArenaBuffer::allocate(arena, layout.total_bytes, true)?;
    if !copies.is_empty() {
        dma.bind()?;
        let compute_stream = compute_cu_stream(device)?;
        compute_ready.record(compute_stream)?;
        compute_ready.wait_on(dma.raw_stream())?;
        for copy in &copies {
            buffer.dtoh_range_async(copy.offset, copy.bytes, copy.dev_ptr, dma)?;
        }
        // Order compute_stream behind DtoH so RowCache reset/free never races in-flight DMA.
        xfer_done.record(dma.raw_stream())?;
        xfer_done.wait_on(compute_stream)?;
    }
    Ok(PinnedKvBlock { layout, buffer })
}

#[cfg(feature = "cuda")]
pub(crate) fn restore_blocks_to_state_async(
    blocks: &[&PinnedKvBlock],
    state: &mut SeqState,
    device: &Device,
    dma: &mut RawDmaStream,
    compute_ready: &RawDmaEvent,
    window_event: &RawDmaEvent,
    xfer_done: &RawDmaEvent,
) -> Result<usize> {
    if blocks.is_empty() {
        return Ok(0);
    }
    ensure!(
        device.is_cuda(),
        "async HtoD block restore requires a CUDA device"
    );
    ensure!(
        state.position == 0,
        "prefix restore requires a fresh state at position 0, got {}",
        state.position
    );
    let layout = StateBlockLayout::from_state(state)?;
    for block in blocks {
        ensure!(
            block.layout == layout,
            "pinned block layout does not match destination SeqState"
        );
    }

    let n_blocks = blocks.len();
    let total_tokens = n_blocks * PREFIX_BLOCK_TOKENS;
    let mut base_ptrs = Vec::with_capacity(layout.sources.len());
    for slice in &layout.sources {
        let source = state
            .sources
            .get(&slice.layer)
            .ok_or_else(|| anyhow::anyhow!("missing source layer {}", slice.layer))?;
        let total_rows = n_blocks * slice.rows_per_block;
        source.kv.reserve(total_rows)?;
        source.index_k.reserve(total_rows)?;
        base_ptrs.push((
            tensor_device_ptr(source.kv.pool())?,
            tensor_device_ptr(source.index_k.pool())?,
        ));
    }

    if layout.total_bytes > 0 {
        dma.bind()?;
        let compute_stream = compute_cu_stream(device)?;
        // Wait for async pool zero-fill on compute_stream before writing restored KV rows.
        compute_ready.record(compute_stream)?;
        compute_ready.wait_on(dma.raw_stream())?;

        for window_start in (0..n_blocks).step_by(PROMOTE_WINDOW_BLOCKS) {
            let window_end = (window_start + PROMOTE_WINDOW_BLOCKS).min(n_blocks);
            for (offset_in_win, block) in blocks[window_start..window_end].iter().enumerate() {
                let block_idx = window_start + offset_in_win;
                for (slice, &(kv_base, idx_base)) in layout.sources.iter().zip(&base_ptrs) {
                    if slice.kv_bytes > 0 {
                        let dst_kv = kv_base + (block_idx * slice.kv_bytes) as u64;
                        block.buffer.htod_range_async(
                            slice.kv_offset,
                            slice.kv_bytes,
                            dst_kv,
                            dma,
                        )?;
                    }
                    if slice.index_bytes > 0 {
                        let dst_idx = idx_base + (block_idx * slice.index_bytes) as u64;
                        block.buffer.htod_range_async(
                            slice.index_offset,
                            slice.index_bytes,
                            dst_idx,
                            dma,
                        )?;
                    }
                }
            }
            window_event.record(dma.raw_stream())?;
        }

        xfer_done.record(dma.raw_stream())?;
        xfer_done.wait_on(compute_stream)?;
    }

    for slice in &layout.sources {
        let source = state.sources.get_mut(&slice.layer).unwrap();
        let total_rows = n_blocks * slice.rows_per_block;
        source.kv.advance(total_rows)?;
        source.index_k.advance(total_rows)?;
        source.pushed = total_tokens;
    }
    state.skip_to(total_tokens);
    Ok(total_tokens)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub misses: u64,
    pub demotions: u64,
    pub promotions: u64,
    pub l2_evictions: u64,
    pub l1_bytes: usize,
    pub l2_bytes: usize,
    pub saved_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupResult {
    pub matched_blocks: usize,
    pub l1_blocks: usize,
    pub l2_blocks: usize,
    pub keys: Vec<PrefixBlockKey>,
}

enum EntryBacking {
    HostPayload(Csa2BlockPayload),
    StatePayload {
        layout: StateBlockLayout,
        payload: Csa2BlockPayload,
    },
    #[cfg(feature = "cuda")]
    Pinned(PinnedKvBlock),
}

impl EntryBacking {
    fn byte_len(&self) -> usize {
        match self {
            Self::HostPayload(payload) | Self::StatePayload { payload, .. } => payload.byte_len(),
            #[cfg(feature = "cuda")]
            Self::Pinned(block) => block.byte_len(),
        }
    }
}

struct CacheEntry {
    location: TierLocation,
    backing: EntryBacking,
}

/// Two-tier CSA2 prefix block index tracking exact L1 GPU & L2 Host byte budgets and LRU state.
pub struct TwoTierKvPrefixCache {
    geometry: Csa2StageGeometry,
    l1_budget_bytes: usize,
    l2_budget_bytes: usize,
    tp_world: usize,
    entries: HashMap<PrefixBlockKey, CacheEntry>,
    l1_lru: VecDeque<PrefixBlockKey>,
    l2_lru: VecDeque<PrefixBlockKey>,
    stats: PrefixCacheStats,
    #[cfg(feature = "cuda")]
    cuda_dma: Option<Mutex<PinnedKvDma>>,
}

impl TwoTierKvPrefixCache {
    pub fn new(
        geometry: Csa2StageGeometry,
        l1_budget_bytes: usize,
        l2_budget_bytes: usize,
        tp_world: usize,
    ) -> Result<Self> {
        ensure!(tp_world > 0, "tp_world must be non-zero");
        Ok(Self {
            geometry,
            l1_budget_bytes,
            l2_budget_bytes,
            tp_world,
            entries: HashMap::new(),
            l1_lru: VecDeque::new(),
            l2_lru: VecDeque::new(),
            stats: PrefixCacheStats::default(),
            #[cfg(feature = "cuda")]
            cuda_dma: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn attach_cuda_arena(&mut self, device: &Device) -> Result<()> {
        if device.is_cuda() && self.cuda_dma.is_none() {
            self.cuda_dma = Some(Mutex::new(PinnedKvDma::new(device, self.l2_budget_bytes)?));
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn pinned_arena_max_bytes(&self) -> Option<usize> {
        let dma = self.cuda_dma.as_ref()?.lock().ok()?;
        let max_bytes = dma.arena.lock().ok()?.max_pinned_bytes();
        Some(max_bytes)
    }

    pub fn stats(&self) -> PrefixCacheStats {
        self.stats
    }

    pub fn geometry(&self) -> Csa2StageGeometry {
        self.geometry
    }

    pub fn lookup_prefix(&mut self, tokens: &[u32]) -> LookupResult {
        let all_keys = compute_prefix_block_keys(tokens, self.geometry);
        let mut matched_keys = Vec::new();
        let mut l1_blocks = 0usize;
        let mut l2_blocks = 0usize;

        for key in all_keys {
            let Some(entry) = self.entries.get(&key) else {
                break;
            };
            match entry.location {
                TierLocation::L1Gpu => {
                    l1_blocks += 1;
                    self.stats.l1_hits += 1;
                    touch_lru(&mut self.l1_lru, key);
                }
                TierLocation::L2Host { .. } => {
                    l2_blocks += 1;
                    self.stats.l2_hits += 1;
                    touch_lru(&mut self.l2_lru, key);
                }
            }
            matched_keys.push(key);
        }

        if matched_keys.is_empty() && tokens.len() >= PREFIX_BLOCK_TOKENS {
            self.stats.misses += 1;
        } else {
            self.stats.saved_tokens += (matched_keys.len() * PREFIX_BLOCK_TOKENS) as u64;
        }

        LookupResult {
            matched_blocks: matched_keys.len(),
            l1_blocks,
            l2_blocks,
            keys: matched_keys,
        }
    }

    pub fn insert_chain(
        &mut self,
        tokens: &[u32],
        payloads: Vec<Csa2BlockPayload>,
    ) -> Result<usize> {
        let keys = compute_prefix_block_keys(tokens, self.geometry);
        ensure!(
            keys.len() == payloads.len(),
            "prefix key count {} differs from payloads {}",
            keys.len(),
            payloads.len()
        );
        let mut inserted = 0usize;
        for (idx, (key, payload)) in keys.into_iter().zip(payloads).enumerate() {
            ensure!(
                payload.byte_len() == self.geometry.block_bytes,
                "payload byte len {} does not match segment block bytes {}",
                payload.byte_len(),
                self.geometry.block_bytes
            );
            if self.touch_existing(key) {
                continue;
            }
            if self.insert_backing(idx, key, EntryBacking::HostPayload(payload)) {
                inserted += 1;
            }
        }
        Ok(inserted)
    }

    pub fn capture_state_blocks(
        &mut self,
        tokens: &[u32],
        state: &SeqState,
        device: &Device,
    ) -> Result<usize> {
        let available_blocks = (tokens.len().min(state.position)) / PREFIX_BLOCK_TOKENS;
        if available_blocks == 0 {
            return Ok(0);
        }
        let keys = compute_prefix_block_keys(
            &tokens[..available_blocks * PREFIX_BLOCK_TOKENS],
            self.geometry,
        );
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            self.attach_cuda_arena(device)?;
        }

        let mut inserted = 0usize;
        for (idx, key) in keys.into_iter().enumerate() {
            if self.touch_existing(key) {
                continue;
            }
            let backing = self.capture_one_backing(state, idx, device)?;
            if self.insert_backing(idx, key, backing) {
                inserted += 1;
            }
        }
        Ok(inserted)
    }

    fn capture_one_backing(
        &self,
        state: &SeqState,
        block_idx: usize,
        device: &Device,
    ) -> Result<EntryBacking> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let dma_mutex = self
                .cuda_dma
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("CUDA prefix arena not initialized"))?;
            let mut guard = dma_mutex
                .lock()
                .map_err(|_| anyhow::anyhow!("CUDA prefix DMA lock poisoned"))?;
            let PinnedKvDma {
                ref arena,
                ref mut dma,
                ref compute_ready,
                ref xfer_done,
                ..
            } = *guard;
            let pinned = capture_block_from_state_async(
                state,
                block_idx,
                device,
                arena,
                dma,
                compute_ready,
                xfer_done,
            )?;
            return Ok(EntryBacking::Pinned(pinned));
        }
        let _ = device;
        let (layout, payload) = extract_block_from_state(state, block_idx)?;
        Ok(EntryBacking::StatePayload { layout, payload })
    }

    pub fn restore_prefix_to_state(
        &mut self,
        tokens: &[u32],
        state: &mut SeqState,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
    ) -> Result<usize> {
        let lookup = self.lookup_prefix(tokens);
        let agreed = match comm {
            Some(c) => agree_prefix_blocks_comm(lookup.matched_blocks, c)?,
            None => lookup.matched_blocks,
        };
        if agreed == 0 {
            return Ok(0);
        }
        let keys = &lookup.keys[..agreed];
        let _ = self.promote_keys(keys);

        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            self.attach_cuda_arena(device)?;
            let mut blocks = Vec::with_capacity(keys.len());
            for key in keys {
                let entry = self
                    .entries
                    .get(key)
                    .ok_or_else(|| anyhow::anyhow!("agreed prefix block missing"))?;
                let EntryBacking::Pinned(ref block) = entry.backing else {
                    bail!("expected CUDA pinned backing for agreed prefix block");
                };
                blocks.push(block);
            }
            let dma_mutex = self
                .cuda_dma
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("CUDA prefix arena not initialized"))?;
            let mut guard = dma_mutex
                .lock()
                .map_err(|_| anyhow::anyhow!("CUDA prefix DMA lock poisoned"))?;
            let PinnedKvDma {
                ref mut dma,
                ref compute_ready,
                ref window_event,
                ref xfer_done,
                ..
            } = *guard;
            return restore_blocks_to_state_async(
                &blocks,
                state,
                device,
                dma,
                compute_ready,
                window_event,
                xfer_done,
            );
        }

        let _ = device;
        let mut expected_layout: Option<&StateBlockLayout> = None;
        let mut payloads = Vec::with_capacity(keys.len());
        for key in keys {
            let entry = self
                .entries
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("agreed prefix block missing"))?;
            let EntryBacking::StatePayload {
                ref layout,
                ref payload,
            } = entry.backing
            else {
                bail!("expected CPU state payload backing for prefix block");
            };
            if let Some(prev) = expected_layout {
                ensure!(prev == layout, "inconsistent state block layouts in chain");
            } else {
                expected_layout = Some(layout);
            }
            payloads.push(payload);
        }
        restore_payloads_to_state(state, expected_layout.unwrap(), &payloads)
    }

    fn touch_existing(&mut self, key: PrefixBlockKey) -> bool {
        let Some(existing) = self.entries.get(&key) else {
            return false;
        };
        match existing.location {
            TierLocation::L1Gpu => touch_lru(&mut self.l1_lru, key),
            TierLocation::L2Host { .. } => {
                let _ = self.promote_keys(&[key]);
            }
        }
        true
    }

    fn insert_backing(&mut self, idx: usize, key: PrefixBlockKey, backing: EntryBacking) -> bool {
        let bytes = backing.byte_len();
        if bytes <= self.l1_budget_bytes {
            let _ = self.make_l1_room_excluding(bytes, idx, None);
            self.entries.insert(
                key,
                CacheEntry {
                    location: TierLocation::L1Gpu,
                    backing,
                },
            );
            self.l1_lru.push_back(key);
            self.stats.l1_bytes += bytes;
            true
        } else if bytes <= self.l2_budget_bytes {
            let owner_rank = tp_shard_owner(idx, self.tp_world);
            self.make_l2_room_excluding(bytes, None);
            self.entries.insert(
                key,
                CacheEntry {
                    location: TierLocation::L2Host { owner_rank },
                    backing,
                },
            );
            self.l2_lru.push_back(key);
            self.stats.l2_bytes += bytes;
            true
        } else {
            false
        }
    }

    /// Promotes matched L2 blocks to L1 while protecting other L1 blocks in the same prefix.
    pub fn promote_keys(&mut self, keys: &[PrefixBlockKey]) -> usize {
        let protected: HashSet<PrefixBlockKey> = keys.iter().copied().collect();
        let mut promoted = 0usize;
        for (idx, &key) in keys.iter().enumerate() {
            let Some(bytes) = self.entries.get(&key).and_then(|e| {
                matches!(e.location, TierLocation::L2Host { .. }).then(|| e.backing.byte_len())
            }) else {
                continue;
            };
            if bytes > self.l1_budget_bytes {
                continue;
            }
            let free_needed = (self.stats.l1_bytes + bytes).saturating_sub(self.l1_budget_bytes);
            if free_needed > 0 && self.evictable_l1_bytes(&protected) < free_needed {
                continue;
            }
            // Vacate the L2 slot first so equal L1/L2 budgets swap cleanly without self-eviction.
            remove_from_lru(&mut self.l2_lru, key);
            self.stats.l2_bytes -= bytes;
            let _ = self.make_l1_room_excluding(bytes, idx, Some(&protected));
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.location = TierLocation::L1Gpu;
                self.l1_lru.push_back(key);
                self.stats.l1_bytes += bytes;
                self.stats.promotions += 1;
                promoted += 1;
            }
        }
        promoted
    }

    /// Demotes all L1 GPU entries to L2 host storage (or evicts when L2 budget is zero).
    pub fn demote_all_l1_to_l2(&mut self) -> usize {
        let mut moved = 0usize;
        while let Some(key) = self.l1_lru.pop_front() {
            let Some(bytes) = self.entries.get(&key).map(|e| e.backing.byte_len()) else {
                continue;
            };
            self.stats.l1_bytes = self.stats.l1_bytes.saturating_sub(bytes);
            moved += 1;
            if self.l2_budget_bytes > 0 && bytes <= self.l2_budget_bytes {
                self.make_l2_room_excluding(bytes, None);
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.location = TierLocation::L2Host {
                        owner_rank: tp_shard_owner(moved - 1, self.tp_world),
                    };
                    self.l2_lru.push_back(key);
                    self.stats.l2_bytes += bytes;
                    self.stats.demotions += 1;
                    continue;
                }
            }
            self.entries.remove(&key);
            self.stats.l2_evictions += 1;
        }
        moved
    }

    pub fn location(&self, key: &PrefixBlockKey) -> Option<TierLocation> {
        self.entries.get(key).map(|entry| entry.location)
    }

    fn evictable_l1_bytes(&self, protected: &HashSet<PrefixBlockKey>) -> usize {
        self.l1_lru
            .iter()
            .filter(|key| !protected.contains(key))
            .filter_map(|key| self.entries.get(key).map(|e| e.backing.byte_len()))
            .sum()
    }

    fn make_l1_room_excluding(
        &mut self,
        needed: usize,
        owner_hint: usize,
        protected: Option<&HashSet<PrefixBlockKey>>,
    ) -> bool {
        while self.stats.l1_bytes + needed > self.l1_budget_bytes {
            let victim_pos = self
                .l1_lru
                .iter()
                .position(|key| !protected.is_some_and(|set| set.contains(key)));
            let Some(pos) = victim_pos else {
                return false;
            };
            let Some(victim) = self.l1_lru.remove(pos) else {
                break;
            };
            let Some(bytes) = self.entries.get(&victim).map(|e| e.backing.byte_len()) else {
                continue;
            };
            self.stats.l1_bytes -= bytes;
            if bytes <= self.l2_budget_bytes {
                self.make_l2_room_excluding(bytes, protected);
                if let Some(entry) = self.entries.get_mut(&victim) {
                    entry.location = TierLocation::L2Host {
                        owner_rank: tp_shard_owner(owner_hint, self.tp_world),
                    };
                    self.l2_lru.push_back(victim);
                    self.stats.l2_bytes += bytes;
                    self.stats.demotions += 1;
                    continue;
                }
            }
            self.entries.remove(&victim);
            self.stats.l2_evictions += 1;
        }
        true
    }

    fn make_l2_room_excluding(
        &mut self,
        needed: usize,
        protected: Option<&HashSet<PrefixBlockKey>>,
    ) {
        while self.stats.l2_bytes + needed > self.l2_budget_bytes {
            let victim_pos = self
                .l2_lru
                .iter()
                .position(|key| !protected.is_some_and(|set| set.contains(key)))
                .or_else(|| (!self.l2_lru.is_empty()).then_some(0));
            let Some(pos) = victim_pos else {
                break;
            };
            let Some(victim) = self.l2_lru.remove(pos) else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim) {
                self.stats.l2_bytes -= removed.backing.byte_len();
                self.stats.l2_evictions += 1;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ParkedWindowMeta {
    layer: usize,
    window: usize,
    dim: usize,
    seen: usize,
    valid: usize,
    offset: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct ParkedSourceMeta {
    layer: usize,
    ratio: usize,
    pushed: usize,
    kv_len: usize,
    kv_width: usize,
    kv_dtype: DType,
    kv_offset: usize,
    kv_bytes: usize,
    index_len: usize,
    index_width: usize,
    index_dtype: DType,
    index_offset: usize,
    index_bytes: usize,
    carry_dim: usize,
    kv_carry_offset: usize,
    kv_carry_bytes: usize,
    score_carry_offset: usize,
    score_carry_bytes: usize,
}

enum ParkedStorage {
    Host(Vec<u8>),
    #[cfg(feature = "cuda")]
    Pinned(OwnedArenaBuffer),
}

struct ParkedSeqState {
    capacity: usize,
    position: usize,
    ngram_history: Vec<u32>,
    windows: Vec<ParkedWindowMeta>,
    sources: Vec<ParkedSourceMeta>,
    total_bytes: usize,
    storage: ParkedStorage,
}

/// Host-pinned DtoH/HtoD park store for active `SeqState`s across single-stage and PP2xTP4 stages.
pub struct PinnedStatePark {
    budget_bytes: usize,
    used_bytes: usize,
    parked: HashMap<usize, ParkedSeqState>,
    #[cfg(feature = "cuda")]
    cuda_dma: Option<Mutex<PinnedKvDma>>,
}

impl PinnedStatePark {
    pub fn new(budget_bytes: usize) -> Self {
        let budget_bytes = if budget_bytes > 0 {
            budget_bytes
        } else {
            DEFAULT_L2_HOST_MIB * MIB
        };
        Self {
            budget_bytes,
            used_bytes: 0,
            parked: HashMap::new(),
            #[cfg(feature = "cuda")]
            cuda_dma: None,
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn is_parked(&self, seq_id: usize) -> bool {
        self.parked.contains_key(&seq_id)
    }

    pub fn parked_capacity(&self, seq_id: usize) -> Option<usize> {
        self.parked.get(&seq_id).map(|entry| entry.capacity)
    }

    pub fn release(&mut self, ids: &[usize]) {
        for id in ids {
            if let Some(removed) = self.parked.remove(id) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.total_bytes);
            }
        }
    }

    pub fn park(
        &mut self,
        seq_id: usize,
        capacity: usize,
        state: &SeqState,
        device: &Device,
    ) -> Result<bool> {
        if self.parked.contains_key(&seq_id) || state.position == 0 {
            return Ok(false);
        }

        let mut win_sorted: Vec<_> = state.windows.iter().collect();
        win_sorted.sort_unstable_by_key(|(&layer, _)| layer);
        let mut src_sorted: Vec<_> = state.sources.iter().collect();
        src_sorted.sort_unstable_by_key(|(&layer, _)| layer);

        let mut cur_offset = 0usize;
        let mut windows = Vec::with_capacity(win_sorted.len());
        for (&layer, ring) in &win_sorted {
            let buf = ring.buffer();
            let (_, window, dim) = buf.dims3()?;
            let bytes = window * dim * buf.dtype().size_in_bytes();
            windows.push(ParkedWindowMeta {
                layer,
                window,
                dim,
                seen: ring.seen(),
                valid: ring.valid(),
                offset: cur_offset,
                bytes,
            });
            cur_offset = cur_offset
                .checked_add(bytes)
                .ok_or_else(|| anyhow::anyhow!("parked state window byte overflow"))?;
        }

        let mut sources = Vec::with_capacity(src_sorted.len());
        for (&layer, source) in &src_sorted {
            let kv_pool = source.kv.pool();
            let kv_width = kv_pool.dim(2)?;
            let kv_dtype = kv_pool.dtype();
            let kv_len = source.kv.len();
            let kv_bytes = kv_len * kv_width * kv_dtype.size_in_bytes();
            let kv_offset = cur_offset;
            cur_offset = cur_offset
                .checked_add(kv_bytes)
                .ok_or_else(|| anyhow::anyhow!("parked state kv byte overflow"))?;

            let idx_pool = source.index_k.pool();
            let index_width = idx_pool.dim(2)?;
            let index_dtype = idx_pool.dtype();
            let index_len = source.index_k.len();
            let index_bytes = index_len * index_width * index_dtype.size_in_bytes();
            let index_offset = cur_offset;
            cur_offset = cur_offset
                .checked_add(index_bytes)
                .ok_or_else(|| anyhow::anyhow!("parked state index byte overflow"))?;

            let (kv_carry, score_carry) = source.carry_pool();
            let carry_dim = kv_carry.dim(2)?;
            let kv_carry_bytes = source.ratio * carry_dim * kv_carry.dtype().size_in_bytes();
            let kv_carry_offset = cur_offset;
            cur_offset += kv_carry_bytes;
            let score_carry_bytes = source.ratio * carry_dim * score_carry.dtype().size_in_bytes();
            let score_carry_offset = cur_offset;
            cur_offset += score_carry_bytes;

            sources.push(ParkedSourceMeta {
                layer,
                ratio: source.ratio,
                pushed: source.pushed,
                kv_len,
                kv_width,
                kv_dtype,
                kv_offset,
                kv_bytes,
                index_len,
                index_width,
                index_dtype,
                index_offset,
                index_bytes,
                carry_dim,
                kv_carry_offset,
                kv_carry_bytes,
                score_carry_offset,
                score_carry_bytes,
            });
        }

        let total_bytes = cur_offset;
        if self
            .used_bytes
            .checked_add(total_bytes)
            .is_none_or(|next| next > self.budget_bytes)
        {
            return Ok(false);
        }

        let storage = self.capture_park_storage(state, &windows, &sources, total_bytes, device)?;
        self.used_bytes += total_bytes;
        self.parked.insert(
            seq_id,
            ParkedSeqState {
                capacity,
                position: state.position,
                ngram_history: state.ngram_history.clone(),
                windows,
                sources,
                total_bytes,
                storage,
            },
        );
        Ok(true)
    }

    fn capture_park_storage(
        &mut self,
        state: &SeqState,
        windows: &[ParkedWindowMeta],
        sources: &[ParkedSourceMeta],
        total_bytes: usize,
        device: &Device,
    ) -> Result<ParkedStorage> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            if self.cuda_dma.is_none() {
                self.cuda_dma = Some(Mutex::new(PinnedKvDma::new(device, self.budget_bytes)?));
            }
            let mut copies = Vec::with_capacity(windows.len() + sources.len() * 4);
            for w in windows {
                if w.bytes > 0 {
                    let ring = &state.windows[&w.layer];
                    copies.push(DmaSliceCopy {
                        offset: w.offset,
                        bytes: w.bytes,
                        dev_ptr: tensor_device_ptr(ring.buffer())?,
                    });
                }
            }
            for s in sources {
                let source = &state.sources[&s.layer];
                if s.kv_bytes > 0 {
                    copies.push(DmaSliceCopy {
                        offset: s.kv_offset,
                        bytes: s.kv_bytes,
                        dev_ptr: tensor_device_ptr(source.kv.pool())?,
                    });
                }
                if s.index_bytes > 0 {
                    copies.push(DmaSliceCopy {
                        offset: s.index_offset,
                        bytes: s.index_bytes,
                        dev_ptr: tensor_device_ptr(source.index_k.pool())?,
                    });
                }
                let (kv_carry, score_carry) = source.carry_pool();
                if s.kv_carry_bytes > 0 {
                    copies.push(DmaSliceCopy {
                        offset: s.kv_carry_offset,
                        bytes: s.kv_carry_bytes,
                        dev_ptr: tensor_device_ptr(kv_carry)?,
                    });
                }
                if s.score_carry_bytes > 0 {
                    copies.push(DmaSliceCopy {
                        offset: s.score_carry_offset,
                        bytes: s.score_carry_bytes,
                        dev_ptr: tensor_device_ptr(score_carry)?,
                    });
                }
            }
            let mut guard = self
                .cuda_dma
                .as_ref()
                .unwrap()
                .lock()
                .map_err(|_| anyhow::anyhow!("CUDA park DMA lock poisoned"))?;
            let PinnedKvDma {
                ref arena,
                ref mut dma,
                ref compute_ready,
                ref xfer_done,
                ..
            } = *guard;
            let mut buffer = OwnedArenaBuffer::allocate(arena, total_bytes, true)?;
            if !copies.is_empty() {
                dma.bind()?;
                let compute_stream = compute_cu_stream(device)?;
                compute_ready.record(compute_stream)?;
                compute_ready.wait_on(dma.raw_stream())?;
                for copy in &copies {
                    buffer.dtoh_range_async(copy.offset, copy.bytes, copy.dev_ptr, dma)?;
                }
                xfer_done.record(dma.raw_stream())?;
                xfer_done.wait_on(compute_stream)?;
            }
            return Ok(ParkedStorage::Pinned(buffer));
        }

        let _ = device;
        let mut host = vec![0u8; total_bytes];
        for w in windows {
            if w.bytes > 0 {
                let raw = tensor_raw_bytes(state.windows[&w.layer].buffer())?;
                host[w.offset..w.offset + w.bytes].copy_from_slice(&raw);
            }
        }
        for s in sources {
            let source = &state.sources[&s.layer];
            if s.kv_bytes > 0 {
                let raw = tensor_raw_bytes(&source.kv.pool().narrow(1, 0, s.kv_len)?)?;
                host[s.kv_offset..s.kv_offset + s.kv_bytes].copy_from_slice(&raw);
            }
            if s.index_bytes > 0 {
                let raw = tensor_raw_bytes(&source.index_k.pool().narrow(1, 0, s.index_len)?)?;
                host[s.index_offset..s.index_offset + s.index_bytes].copy_from_slice(&raw);
            }
            let (kv_carry, score_carry) = source.carry_pool();
            if s.kv_carry_bytes > 0 {
                let raw = tensor_raw_bytes(kv_carry)?;
                host[s.kv_carry_offset..s.kv_carry_offset + s.kv_carry_bytes].copy_from_slice(&raw);
            }
            if s.score_carry_bytes > 0 {
                let raw = tensor_raw_bytes(score_carry)?;
                host[s.score_carry_offset..s.score_carry_offset + s.score_carry_bytes]
                    .copy_from_slice(&raw);
            }
        }
        Ok(ParkedStorage::Host(host))
    }

    pub fn resume(&mut self, seq_id: usize, state: &mut SeqState, device: &Device) -> Result<bool> {
        let Some(entry) = self.parked.get(&seq_id) else {
            return Ok(false);
        };
        state.reset();
        for s in &entry.sources {
            let source = state
                .sources
                .get(&s.layer)
                .ok_or_else(|| anyhow::anyhow!("missing source layer {} on resume", s.layer))?;
            ensure!(
                source.ratio == s.ratio,
                "source {} ratio mismatch on resume",
                s.layer
            );
            source.kv.reserve(s.kv_len)?;
            source.index_k.reserve(s.index_len)?;
        }

        match &entry.storage {
            #[cfg(feature = "cuda")]
            ParkedStorage::Pinned(buffer) if device.is_cuda() => {
                let mut copies = Vec::with_capacity(entry.windows.len() + entry.sources.len() * 4);
                for w in &entry.windows {
                    let ring = state
                        .windows
                        .get(&w.layer)
                        .ok_or_else(|| anyhow::anyhow!("missing window {} on resume", w.layer))?;
                    if w.bytes > 0 {
                        copies.push(DmaSliceCopy {
                            offset: w.offset,
                            bytes: w.bytes,
                            dev_ptr: tensor_device_ptr(ring.buffer())?,
                        });
                    }
                }
                for s in &entry.sources {
                    let source = &state.sources[&s.layer];
                    if s.kv_bytes > 0 {
                        copies.push(DmaSliceCopy {
                            offset: s.kv_offset,
                            bytes: s.kv_bytes,
                            dev_ptr: tensor_device_ptr(source.kv.pool())?,
                        });
                    }
                    if s.index_bytes > 0 {
                        copies.push(DmaSliceCopy {
                            offset: s.index_offset,
                            bytes: s.index_bytes,
                            dev_ptr: tensor_device_ptr(source.index_k.pool())?,
                        });
                    }
                    let (kv_carry, score_carry) = source.carry_pool();
                    if s.kv_carry_bytes > 0 {
                        copies.push(DmaSliceCopy {
                            offset: s.kv_carry_offset,
                            bytes: s.kv_carry_bytes,
                            dev_ptr: tensor_device_ptr(kv_carry)?,
                        });
                    }
                    if s.score_carry_bytes > 0 {
                        copies.push(DmaSliceCopy {
                            offset: s.score_carry_offset,
                            bytes: s.score_carry_bytes,
                            dev_ptr: tensor_device_ptr(score_carry)?,
                        });
                    }
                }
                if !copies.is_empty() {
                    let mut guard = self
                        .cuda_dma
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("CUDA park DMA missing on resume"))?
                        .lock()
                        .map_err(|_| anyhow::anyhow!("CUDA park DMA lock poisoned"))?;
                    let PinnedKvDma {
                        ref mut dma,
                        ref compute_ready,
                        ref xfer_done,
                        ..
                    } = *guard;
                    dma.bind()?;
                    let compute_stream = compute_cu_stream(device)?;
                    compute_ready.record(compute_stream)?;
                    compute_ready.wait_on(dma.raw_stream())?;
                    for copy in &copies {
                        buffer.htod_range_async(copy.offset, copy.bytes, copy.dev_ptr, dma)?;
                    }
                    xfer_done.record(dma.raw_stream())?;
                    xfer_done.wait_on(compute_stream)?;
                }
            }
            #[cfg(feature = "cuda")]
            ParkedStorage::Pinned(_) => {
                bail!("cannot resume CUDA-pinned state onto a non-CUDA device");
            }
            ParkedStorage::Host(host) => {
                let _ = device;
                for w in &entry.windows {
                    let ring = state
                        .windows
                        .get(&w.layer)
                        .ok_or_else(|| anyhow::anyhow!("missing window {} on resume", w.layer))?;
                    if w.bytes > 0 {
                        let t = Tensor::from_raw_buffer(
                            &host[w.offset..w.offset + w.bytes],
                            DType::F16,
                            &[1, w.window, w.dim],
                            ring.buffer().device(),
                        )?;
                        ring.buffer().slice_set(&t, 1, 0)?;
                    }
                }
                for s in &entry.sources {
                    let source = &state.sources[&s.layer];
                    if s.kv_bytes > 0 {
                        let t = Tensor::from_raw_buffer(
                            &host[s.kv_offset..s.kv_offset + s.kv_bytes],
                            s.kv_dtype,
                            &[1, s.kv_len, s.kv_width],
                            source.kv.pool().device(),
                        )?;
                        source.kv.pool().slice_set(&t, 1, 0)?;
                    }
                    if s.index_bytes > 0 {
                        let t = Tensor::from_raw_buffer(
                            &host[s.index_offset..s.index_offset + s.index_bytes],
                            s.index_dtype,
                            &[1, s.index_len, s.index_width],
                            source.index_k.pool().device(),
                        )?;
                        source.index_k.pool().slice_set(&t, 1, 0)?;
                    }
                    let (kv_carry, score_carry) = source.carry_pool();
                    if s.kv_carry_bytes > 0 {
                        let t = Tensor::from_raw_buffer(
                            &host[s.kv_carry_offset..s.kv_carry_offset + s.kv_carry_bytes],
                            DType::F32,
                            &[1, s.ratio, s.carry_dim],
                            kv_carry.device(),
                        )?;
                        kv_carry.slice_set(&t, 1, 0)?;
                    }
                    if s.score_carry_bytes > 0 {
                        let t = Tensor::from_raw_buffer(
                            &host[s.score_carry_offset..s.score_carry_offset + s.score_carry_bytes],
                            DType::F32,
                            &[1, s.ratio, s.carry_dim],
                            score_carry.device(),
                        )?;
                        score_carry.slice_set(&t, 1, 0)?;
                    }
                }
            }
        }

        let removed = self.parked.remove(&seq_id).expect("verified parked above");
        self.used_bytes = self.used_bytes.saturating_sub(removed.total_bytes);
        for w in &removed.windows {
            let ring = state.windows.get_mut(&w.layer).unwrap();
            ring.skip_to(w.seen - w.valid);
            ring.advance(w.valid);
        }
        for s in &removed.sources {
            let source = state.sources.get_mut(&s.layer).unwrap();
            source.kv.advance(s.kv_len)?;
            source.index_k.advance(s.index_len)?;
            source.pushed = s.pushed;
        }
        state.ngram_history = removed.ngram_history;
        state.position = removed.position;
        Ok(true)
    }
}

fn touch_lru(queue: &mut VecDeque<PrefixBlockKey>, key: PrefixBlockKey) {
    remove_from_lru(queue, key);
    queue.push_back(key);
}

fn remove_from_lru(queue: &mut VecDeque<PrefixBlockKey>, key: PrefixBlockKey) {
    if let Some(pos) = queue.iter().position(|k| *k == key) {
        queue.remove(pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::config::tests::{flash_config, tiny_config};

    fn dummy_payload(geom: Csa2StageGeometry, seed: u8) -> Csa2BlockPayload {
        Csa2BlockPayload {
            packed_kv: vec![seed; geom.kv_rows_per_block * PACKED_KV_ROW_BYTES],
            packed_index: vec![
                seed.wrapping_add(1);
                geom.index_rows_per_block * PACKED_INDEX_ROW_BYTES
            ],
        }
    }

    #[test]
    fn stage_geometry_matches_exact_bytes_per_token() {
        let cfg = flash_config();
        let stage0 = Csa2StageGeometry::for_segment(
            &cfg,
            SegmentSpec {
                layer_start: 0,
                layer_end: 20,
                has_embed: true,
                has_head: false,
            },
        )
        .unwrap();
        let stage1 = Csa2StageGeometry::for_segment(
            &cfg,
            SegmentSpec {
                layer_start: 20,
                layer_end: 40,
                has_embed: false,
                has_head: true,
            },
        )
        .unwrap();

        assert_eq!(stage0.bytes_per_token(), 552);
        assert_eq!(stage0.block_bytes, 552 * 1024);
        assert_eq!(stage1.bytes_per_token(), 688);
        assert_eq!(stage1.block_bytes, 688 * 1024);
        assert!(stage1.token_capacity_for_mib(1536) > 2_200_000);
    }

    #[test]
    fn l1_demotes_to_l2_and_promotes_within_strict_budgets() {
        let cfg = flash_config();
        let geom = Csa2StageGeometry::for_segment(
            &cfg,
            SegmentSpec {
                layer_start: 20,
                layer_end: 40,
                has_embed: false,
                has_head: true,
            },
        )
        .unwrap();
        let l1_budget = geom.block_bytes * 2;
        let l2_budget = geom.block_bytes * 2;
        let mut cache = TwoTierKvPrefixCache::new(geom, l1_budget, l2_budget, 4).unwrap();

        let tokens_a: Vec<u32> = (0..3 * PREFIX_BLOCK_TOKENS as u32).collect();
        let payloads_a = vec![
            dummy_payload(geom, 1),
            dummy_payload(geom, 2),
            dummy_payload(geom, 3),
        ];
        cache.insert_chain(&tokens_a, payloads_a).unwrap();

        let keys_a = compute_prefix_block_keys(&tokens_a, geom);
        assert!(matches!(
            cache.location(&keys_a[0]),
            Some(TierLocation::L2Host { .. })
        ));
        assert_eq!(cache.location(&keys_a[1]), Some(TierLocation::L1Gpu));
        assert_eq!(cache.location(&keys_a[2]), Some(TierLocation::L1Gpu));
        assert_eq!(cache.stats().demotions, 1);

        let hit = cache.lookup_prefix(&tokens_a);
        assert_eq!(hit.matched_blocks, 3);
        assert_eq!(hit.l1_blocks, 2);
        assert_eq!(hit.l2_blocks, 1);

        // Promoting an oversized prefix must not demote sibling L1 blocks from the same prefix.
        assert_eq!(cache.promote_keys(&hit.keys), 0);
        assert_eq!(cache.stats().demotions, 1);
        assert_eq!(cache.location(&keys_a[1]), Some(TierLocation::L1Gpu));
        assert_eq!(cache.location(&keys_a[2]), Some(TierLocation::L1Gpu));
        assert!(cache.stats().l1_bytes <= l1_budget);
        assert!(cache.stats().l2_bytes <= l2_budget);

        // Separate 2-block prefixes verify clean L1 <-> L2 swap promotion and L2 LRU eviction.
        let mut swap_cache = TwoTierKvPrefixCache::new(geom, l1_budget, l2_budget, 4).unwrap();
        let tokens_b: Vec<u32> = (100_000..100_000 + 2 * PREFIX_BLOCK_TOKENS as u32).collect();
        let tokens_c: Vec<u32> = (200_000..200_000 + 2 * PREFIX_BLOCK_TOKENS as u32).collect();
        let tokens_d: Vec<u32> = (300_000..300_000 + 2 * PREFIX_BLOCK_TOKENS as u32).collect();
        let keys_b = compute_prefix_block_keys(&tokens_b, geom);
        let keys_c = compute_prefix_block_keys(&tokens_c, geom);

        swap_cache
            .insert_chain(
                &tokens_b,
                vec![dummy_payload(geom, 4), dummy_payload(geom, 5)],
            )
            .unwrap();
        swap_cache
            .insert_chain(
                &tokens_c,
                vec![dummy_payload(geom, 6), dummy_payload(geom, 7)],
            )
            .unwrap();
        assert_eq!(swap_cache.stats().demotions, 2);
        assert_eq!(swap_cache.stats().l2_evictions, 0);

        let hit_b = swap_cache.lookup_prefix(&tokens_b);
        assert_eq!(hit_b.l2_blocks, 2);
        assert_eq!(swap_cache.promote_keys(&hit_b.keys), 2);
        assert_eq!(swap_cache.location(&keys_b[0]), Some(TierLocation::L1Gpu));
        assert_eq!(swap_cache.location(&keys_b[1]), Some(TierLocation::L1Gpu));
        assert!(matches!(
            swap_cache.location(&keys_c[0]),
            Some(TierLocation::L2Host { .. })
        ));
        assert_eq!(swap_cache.stats().l2_evictions, 0);
        assert!(swap_cache.stats().l1_bytes <= l1_budget);
        assert!(swap_cache.stats().l2_bytes <= l2_budget);

        swap_cache
            .insert_chain(
                &tokens_d,
                vec![dummy_payload(geom, 8), dummy_payload(geom, 9)],
            )
            .unwrap();
        assert_eq!(swap_cache.stats().l2_evictions, 2);
        assert_eq!(swap_cache.location(&keys_c[0]), None);
        assert!(swap_cache.stats().l1_bytes <= l1_budget);
        assert!(swap_cache.stats().l2_bytes <= l2_budget);
    }

    #[test]
    fn demote_all_l1_to_l2_empties_l1_and_preserves_l2_hits() {
        let cfg = flash_config();
        let geom = Csa2StageGeometry::for_segment(
            &cfg,
            SegmentSpec {
                layer_start: 20,
                layer_end: 40,
                has_embed: false,
                has_head: true,
            },
        )
        .unwrap();
        let l1_budget = geom.block_bytes * 3;
        let l2_budget = geom.block_bytes * 3;
        let mut cache = TwoTierKvPrefixCache::new(geom, l1_budget, l2_budget, 4).unwrap();

        let tokens_a: Vec<u32> = (0..3 * PREFIX_BLOCK_TOKENS as u32).collect();
        let payloads_a = vec![
            dummy_payload(geom, 1),
            dummy_payload(geom, 2),
            dummy_payload(geom, 3),
        ];
        cache.insert_chain(&tokens_a, payloads_a).unwrap();
        assert_eq!(cache.stats().l1_bytes, geom.block_bytes * 3);
        assert_eq!(cache.stats().l2_bytes, 0);

        let moved = cache.demote_all_l1_to_l2();
        assert_eq!(moved, 3);
        assert_eq!(cache.stats().l1_bytes, 0);
        assert_eq!(cache.stats().l2_bytes, geom.block_bytes * 3);
        assert_eq!(cache.stats().demotions, 3);

        let hit = cache.lookup_prefix(&tokens_a);
        assert_eq!(hit.matched_blocks, 3);
        assert_eq!(hit.l1_blocks, 0);
        assert_eq!(hit.l2_blocks, 3);
        assert_eq!(cache.demote_all_l1_to_l2(), 0);

        let mut no_l2 = TwoTierKvPrefixCache::new(geom, l1_budget, 0, 4).unwrap();
        no_l2
            .insert_chain(
                &tokens_a[..PREFIX_BLOCK_TOKENS],
                vec![dummy_payload(geom, 9)],
            )
            .unwrap();
        assert_eq!(no_l2.demote_all_l1_to_l2(), 1);
        assert_eq!(no_l2.stats().l1_bytes, 0);
        assert_eq!(no_l2.stats().l2_bytes, 0);
        assert_eq!(no_l2.stats().l2_evictions, 1);
        assert_eq!(
            no_l2
                .lookup_prefix(&tokens_a[..PREFIX_BLOCK_TOKENS])
                .matched_blocks,
            0
        );
    }

    #[test]
    fn prefix_hashes_diverge_on_single_token_change_and_vote_min_aligns_ranks() {
        let cfg = flash_config();
        let geom = Csa2StageGeometry::for_segment(&cfg, SegmentSpec::whole(40)).unwrap();
        let mut t1: Vec<u32> = (0..2048).collect();
        let keys1 = compute_prefix_block_keys(&t1, geom);
        t1[1024] = 999_999;
        let keys2 = compute_prefix_block_keys(&t1, geom);
        assert_eq!(keys1[0], keys2[0]);
        assert_ne!(keys1[1], keys2[1]);
        assert_eq!(agree_matched_blocks(3, 1), 1);

        let id = mistralrs_quant::Id::new();
        let comm = mistralrs_quant::Comm::from_device(id, &Device::Cpu, 0, 1).unwrap();
        assert_eq!(agree_prefix_blocks_comm(5, &comm).unwrap(), 5);
    }

    #[test]
    fn mixed_ratio_state_block_extract_and_restore_roundtrip() -> Result<()> {
        let cfg = tiny_config();
        let plans = cfg.layer_plans()?;
        let total_tokens = 2 * PREFIX_BLOCK_TOKENS;
        let mut src_state = SeqState::new(&cfg, &plans, 0..6, total_tokens + 64, &Device::Cpu)?;

        for (&layer, source) in &mut src_state.sources {
            let rows = total_tokens / source.ratio;
            let kv_vals: Vec<f32> = (0..rows * cfg.head_dim)
                .map(|i| ((i + layer * 101) % 251) as f32 * 0.25)
                .collect();
            let idx_vals: Vec<f32> = (0..rows * cfg.index_head_dim)
                .map(|i| ((i + layer * 37) % 199) as f32 * -0.5)
                .collect();
            source.kv.append(&Tensor::from_vec(
                kv_vals,
                (rows, cfg.head_dim),
                &Device::Cpu,
            )?)?;
            source.index_k.append(&Tensor::from_vec(
                idx_vals,
                (rows, cfg.index_head_dim),
                &Device::Cpu,
            )?)?;
            source.pushed = total_tokens;
        }
        src_state.skip_to(total_tokens);

        let layout = StateBlockLayout::from_state(&src_state)?;
        assert_eq!(layout.sources.len(), 2);
        assert_eq!((layout.sources[0].layer, layout.sources[0].ratio), (1, 2));
        assert_eq!(layout.sources[0].rows_per_block, 512);
        assert_eq!((layout.sources[1].layer, layout.sources[1].ratio), (3, 1));
        assert_eq!(layout.sources[1].rows_per_block, 1024);

        let geom = Csa2StageGeometry::for_segment(&cfg, SegmentSpec::whole(6))?;
        let mut cache = TwoTierKvPrefixCache::new(geom, 4 * MIB, 16 * MIB, 4)?;
        let tokens: Vec<u32> = (0..total_tokens as u32).map(|t| t % 64).collect();
        let inserted = cache.capture_state_blocks(&tokens, &src_state, &Device::Cpu)?;
        assert_eq!(inserted, 2);

        let mut dst_state = SeqState::new(&cfg, &plans, 0..6, total_tokens + 64, &Device::Cpu)?;
        let restored =
            cache.restore_prefix_to_state(&tokens, &mut dst_state, &Device::Cpu, None)?;
        assert_eq!(restored, total_tokens);
        assert_eq!(dst_state.position, total_tokens);
        for (&layer, ring) in &dst_state.windows {
            assert_eq!(ring.seen(), total_tokens, "window {layer}");
            assert_eq!(ring.valid(), 0, "window {layer}");
        }
        for &layer in &[1usize, 3] {
            let s_orig = &src_state.sources[&layer];
            let s_rest = &dst_state.sources[&layer];
            assert_eq!(s_rest.pushed, total_tokens);
            assert_eq!(s_rest.kv.len(), s_orig.kv.len());
            assert_eq!(s_rest.index_k.len(), s_orig.index_k.len());
            assert_eq!(
                tensor_raw_bytes(&s_rest.kv.view()?)?,
                tensor_raw_bytes(&s_orig.kv.view()?)?
            );
            assert_eq!(
                tensor_raw_bytes(&s_rest.index_k.view()?)?,
                tensor_raw_bytes(&s_orig.index_k.view()?)?
            );
        }
        Ok(())
    }

    #[test]
    fn pinned_state_park_and_resume_preserves_open_group_and_wrapped_windows() -> Result<()> {
        let cfg = tiny_config();
        let plans = cfg.layer_plans()?;
        let position = 13usize;
        let capacity = 32usize;
        let mut state = SeqState::new(&cfg, &plans, 0..6, capacity, &Device::Cpu)?;
        let win_rows = Tensor::arange(0f32, (position * cfg.head_dim) as f32, &Device::Cpu)?
            .reshape((position, cfg.head_dim))?;
        for ring in state.windows.values_mut() {
            ring.append(&win_rows)?;
        }
        for (&layer, source) in &mut state.sources {
            let groups = position / source.ratio;
            let kv = Tensor::full(layer as f32 + 0.75, (groups, cfg.head_dim), &Device::Cpu)?;
            let idx = Tensor::full(
                half::f16::from_f32(layer as f32 - 0.25),
                (groups, cfg.index_head_dim),
                &Device::Cpu,
            )?;
            source.kv.append(&kv)?;
            source.index_k.append(&idx)?;
            let tail_kv = Tensor::full(9.5f32, (1, cfg.head_dim), &Device::Cpu)?;
            let tail_sc = Tensor::full(-1.25f32, (1, cfg.head_dim), &Device::Cpu)?;
            source.store_tail(&tail_kv, &tail_sc, position - 1)?;
            source.pushed = position;
        }
        state.position = position;
        state.ngram_history = (0..position as u32).map(|i| (i * 7) % 50).collect();

        let mut tiny_park = PinnedStatePark::new(16);
        assert!(!tiny_park.park(42, capacity, &state, &Device::Cpu)?);
        assert!(!tiny_park.is_parked(42));

        let mut park = PinnedStatePark::new(MIB);
        assert!(park.park(42, capacity, &state, &Device::Cpu)?);
        assert!(park.is_parked(42));
        assert_eq!(park.parked_capacity(42), Some(capacity));
        assert!(park.used_bytes() > 0);

        let mut restored = SeqState::new(&cfg, &plans, 0..6, capacity, &Device::Cpu)?;
        assert!(park.resume(42, &mut restored, &Device::Cpu)?);
        assert!(!park.is_parked(42));
        assert_eq!(park.used_bytes(), 0);
        assert_eq!(restored.position, state.position);
        assert_eq!(restored.ngram_history, state.ngram_history);
        assert_eq!(restored.sources[&1].pending(), 1);
        for (&layer, orig_ring) in &state.windows {
            let rest_ring = &restored.windows[&layer];
            assert_eq!(rest_ring.seen(), orig_ring.seen());
            assert_eq!(rest_ring.valid(), cfg.window_size);
            assert_eq!(
                tensor_raw_bytes(rest_ring.buffer())?,
                tensor_raw_bytes(orig_ring.buffer())?
            );
            let (orig_rec, orig_first) = orig_ring.recent()?;
            let (rest_rec, rest_first) = rest_ring.recent()?;
            assert_eq!(rest_first, orig_first);
            assert_eq!(
                tensor_raw_bytes(&rest_rec.unwrap())?,
                tensor_raw_bytes(&orig_rec.unwrap())?
            );
        }
        for (&layer, orig_src) in &state.sources {
            let rest_src = &restored.sources[&layer];
            assert_eq!(rest_src.pushed, orig_src.pushed);
            assert_eq!(rest_src.pending(), orig_src.pending());
            assert_eq!(
                tensor_raw_bytes(&rest_src.kv.view()?)?,
                tensor_raw_bytes(&orig_src.kv.view()?)?
            );
            assert_eq!(
                tensor_raw_bytes(&rest_src.index_k.view()?)?,
                tensor_raw_bytes(&orig_src.index_k.view()?)?
            );
            assert_eq!(
                tensor_raw_bytes(rest_src.carry_pool().0)?,
                tensor_raw_bytes(orig_src.carry_pool().0)?
            );
            assert_eq!(
                tensor_raw_bytes(rest_src.carry_pool().1)?,
                tensor_raw_bytes(orig_src.carry_pool().1)?
            );
        }
        Ok(())
    }
}
