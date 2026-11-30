use std::{
    str::FromStr,
    sync::{Arc, Mutex, MutexGuard},
};

use candle_core::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use super::config::{KvCacheLayout, ModelConfigLike};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::flashinfer::{register_fa3_prefill_caches, Fa3PrefillWorkspaceRegistration};

#[cfg(feature = "cuda")]
const SWAP_DMA_ALIGN_BYTES: usize = 64;

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn cuda_supports_fp8(device: &Device) -> bool {
    use candle_core::cuda::cudarc::driver::{result, sys};

    if !mistralrs_paged_attn::USE_FP8 {
        return false;
    }
    let Device::Cuda(cuda) = device else {
        return false;
    };
    let ordinal = cuda.cuda_stream().context().ordinal();
    #[allow(clippy::cast_possible_truncation)]
    let Ok(device) = result::device::get(ordinal as i32) else {
        return false;
    };
    unsafe {
        result::device::get_attribute(
            device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
        .is_ok_and(|major| major >= 8)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Default)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
pub enum PagedCacheType {
    /// I8G64 for models that default to it on a supporting device, else the activation dtype.
    #[default]
    Auto,
    /// Activation dtype, never replaced by a packed format.
    Native,
    F8E4M3,
    I8G64,
}

impl PagedCacheType {
    fn defaults_to_int8(&self, act_dtype: DType, config: &dyn ModelConfigLike) -> bool {
        *self == Self::Auto && act_dtype == DType::F16 && config.defaults_to_v100_int8_paged_kv()
    }

    pub fn resolve_for_model(
        &self,
        act_dtype: DType,
        config: &dyn ModelConfigLike,
        device: &Device,
        layer_devices: &[Option<Device>],
    ) -> Self {
        let packed = Self::I8G64;
        if self.defaults_to_int8(act_dtype, config)
            && packed
                .validate(act_dtype, config, device, layer_devices)
                .is_ok()
        {
            packed
        } else {
            *self
        }
    }

    pub fn to_dtype(&self, act_dtype: DType) -> DType {
        match self {
            PagedCacheType::F8E4M3 => DType::F8E4M3,
            PagedCacheType::Auto | PagedCacheType::Native => act_dtype,
            PagedCacheType::I8G64 => DType::U8,
        }
    }

    pub fn bytes_per_token(&self, act_dtype: DType, config: &dyn ModelConfigLike) -> usize {
        if *self == Self::I8G64 {
            use crate::paged_attention::config::INT8_KV_ROW_BYTES;
            return (0..config.num_layers())
                .filter(|&layer| config.layer_has_paged_kv_cache(layer))
                .map(|layer| {
                    2 * config.num_kv_heads_for_layer(layer) * INT8_KV_ROW_BYTES
                        + config.paged_kv_auxiliary_bytes_per_token(layer)
                })
                .sum();
        }
        self.to_dtype(act_dtype).size_in_bytes() * config.total_kv_cache_elements_per_token()
    }

    pub fn validate(
        &self,
        act_dtype: DType,
        model_config: &dyn ModelConfigLike,
        device: &Device,
        layer_devices: &[Option<Device>],
    ) -> std::result::Result<(), String> {
        if matches!(self, Self::Auto | Self::Native) {
            return Ok(());
        }
        if *self == Self::I8G64 {
            return self.validate_int8(act_dtype, model_config, device, layer_devices);
        }
        if !matches!(act_dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(format!(
                "FP8 KV cache requires f16, bf16, or f32 activations, got {act_dtype:?}"
            ));
        }

        for layer_idx in 0..model_config.num_layers() {
            if !model_config.layer_has_paged_kv_cache(layer_idx) {
                continue;
            }
            if matches!(
                model_config.kv_cache_layout_for_layer(layer_idx),
                KvCacheLayout::Mla { .. }
            ) {
                return Err(format!(
                    "FP8 KV cache is not supported for MLA layer {layer_idx}"
                ));
            }
            let layer_device = layer_devices
                .get(layer_idx)
                .and_then(Option::as_ref)
                .unwrap_or(device);
            if layer_device.is_cuda() {
                #[cfg(all(feature = "cuda", target_family = "unix"))]
                if !cuda_supports_fp8(layer_device) {
                    return Err(
                        "FP8 KV cache requires CUDA compute capability 8.0 or newer and a matching CUDA build"
                            .to_string(),
                    );
                }
                #[cfg(not(all(feature = "cuda", target_family = "unix")))]
                return Err("FP8 KV cache requires the CUDA paged-attention backend".to_string());
            } else if layer_device.is_metal() {
                #[cfg(not(feature = "metal"))]
                return Err("FP8 KV cache requires the Metal paged-attention backend".to_string());
            } else {
                return Err(format!(
                    "FP8 KV cache is only supported on CUDA or Metal, got {layer_device:?} for layer {layer_idx}"
                ));
            }
        }
        Ok(())
    }

    fn validate_int8(
        &self,
        dtype: DType,
        config: &dyn ModelConfigLike,
        device: &Device,
        layer_devices: &[Option<Device>],
    ) -> std::result::Result<(), String> {
        use crate::paged_attention::config::INT8_KV_HEAD_DIM;
        if dtype != DType::F16 || !config.supports_v100_int8_paged_kv() {
            return Err("I8G64 KV requires an opted-in model with f16 activations".to_string());
        }
        for layer in
            (0..config.num_layers()).filter(|&layer| config.layer_has_paged_kv_cache(layer))
        {
            if !matches!(
                config.kv_cache_layout_for_layer(layer),
                KvCacheLayout::Standard | KvCacheLayout::StandardNoFlashInfer
            ) || config.k_head_dim_for_layer(layer) != INT8_KV_HEAD_DIM
                || config.v_head_dim_for_layer(layer) != INT8_KV_HEAD_DIM
                || config.has_kv_cache_sharing()
            {
                return Err(format!(
                    "I8G64 KV requires owned Standard D256 caches at layer {layer}"
                ));
            }
            let device = layer_devices
                .get(layer)
                .and_then(Option::as_ref)
                .unwrap_or(device);
            #[cfg(all(feature = "cuda", feature = "v100", target_family = "unix"))]
            if mistralrs_paged_attn::v100_flash_prefill_available(device) {
                continue;
            }
            let _ = device;
            return Err(
                "I8G64 KV requires a v100 CUDA_COMPUTE_CAP=70 build and SM70 CUDA device"
                    .to_string(),
            );
        }
        Ok(())
    }
}

impl FromStr for PagedCacheType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "native" => Ok(Self::Native),
            "f8e4m3" => Ok(Self::F8E4M3),
            "i8g64" => Ok(Self::I8G64),
            other => Err(format!(
                "Unexpected `PagedCacheType`, got `{other}` but expected `auto`, `native`, `f8e4m3`, or `i8g64`."
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CacheConfig {
    pub block_size: usize,
    pub num_gpu_blocks: usize,
    pub cache_type: PagedCacheType,
    pub kv_cache_group_ids: Vec<u32>,
}

pub type KVCache = (Tensor, Tensor);
pub type KVCacheBlockSnapshot = Vec<(usize, Tensor, Tensor)>;

#[cfg(feature = "cuda")]
#[derive(Debug)]
struct PinnedKvLayerMeta {
    layer: usize,
    key_page_dims: Vec<usize>,
    value_page_dims: Vec<usize>,
    key_dtype: DType,
    value_dtype: DType,
    key_page_bytes: usize,
    value_page_bytes: usize,
    key_offset: usize,
    value_offset: usize,
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
struct PinnedKvDeviceBatch {
    device: Device,
    layers: Vec<PinnedKvLayerMeta>,
    buf: crate::cuda::pinned_arena::OwnedArenaBuffer,
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct PinnedKvSwapBlocks {
    num_blocks: usize,
    bytes: usize,
    layer_order: Vec<usize>,
    devices: Vec<PinnedKvDeviceBatch>,
}

#[derive(Debug)]
pub(crate) enum SwappedKvBlocks {
    HostSnapshots {
        blocks: Vec<KVCacheBlockSnapshot>,
        bytes: usize,
    },
    #[cfg(feature = "cuda")]
    PinnedDma(PinnedKvSwapBlocks),
}

impl SwappedKvBlocks {
    pub(crate) fn from_host_snapshots(blocks: Vec<KVCacheBlockSnapshot>) -> Self {
        let bytes = blocks
            .iter()
            .flat_map(|block| block.iter())
            .map(|(_, k, v)| {
                k.elem_count()
                    .saturating_mul(k.dtype().size_in_bytes())
                    .saturating_add(v.elem_count().saturating_mul(v.dtype().size_in_bytes()))
            })
            .fold(0usize, usize::saturating_add);
        Self::HostSnapshots { blocks, bytes }
    }

    pub(crate) fn num_blocks(&self) -> usize {
        match self {
            Self::HostSnapshots { blocks, .. } => blocks.len(),
            #[cfg(feature = "cuda")]
            Self::PinnedDma(pinned) => pinned.num_blocks,
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::HostSnapshots { bytes, .. } => *bytes,
            #[cfg(feature = "cuda")]
            Self::PinnedDma(pinned) => pinned.bytes,
        }
    }
}

#[cfg(any(feature = "cuda", feature = "v100", test))]
pub(crate) fn coalesce_block_runs(block_ids: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut idx = 0usize;
    while idx < block_ids.len() {
        let phys_start = block_ids[idx];
        let mut run_len = 1usize;
        while idx + run_len < block_ids.len()
            && phys_start
                .checked_add(run_len)
                .is_some_and(|expected| block_ids[idx + run_len] == expected)
        {
            run_len += 1;
        }
        runs.push((idx, phys_start, run_len));
        idx += run_len;
    }
    runs
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactKvLayerSpec {
    pub layer: usize,
    pub key_page_dims: Vec<usize>,
    pub value_page_dims: Vec<usize>,
    pub key_dtype: DType,
    pub value_dtype: DType,
    pub key_page_bytes: usize,
    pub value_page_bytes: usize,
    pub key_offset: usize,
    pub value_offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactKvLayout {
    pub layers: Vec<CompactKvLayerSpec>,
    pub total_block_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CompactKvBlockPayload {
    pub layout: Arc<CompactKvLayout>,
    pub data: Arc<[u8]>,
}

impl CompactKvBlockPayload {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}

pub(crate) fn copy_tensor_to_le_bytes(tensor: &Tensor, dst: &mut [u8]) -> Result<()> {
    let host = if tensor.device().is_cpu() && tensor.is_contiguous() {
        tensor.clone()
    } else {
        tensor
            .detach()
            .force_contiguous()?
            .to_device(&Device::Cpu)?
    };
    let (storage, layout) = host.storage_and_layout();
    let candle_core::Storage::Cpu(cpu) = &*storage else {
        candle_core::bail!("expected CPU tensor storage");
    };
    let start = layout.start_offset();
    let elems = layout.shape().elem_count();
    macro_rules! copy_pod {
        ($slice:expr) => {{
            let sub = &$slice[start..start + elems];
            let byte_len = std::mem::size_of_val(sub);
            if byte_len != dst.len() {
                candle_core::bail!(
                    "tensor byte copy mismatch: got {byte_len}, expected {}",
                    dst.len()
                );
            }
            // Safety: all matched candle CpuStorage element types are plain POD scalars.
            let raw = unsafe { std::slice::from_raw_parts(sub.as_ptr().cast::<u8>(), byte_len) };
            dst.copy_from_slice(raw);
        }};
    }
    match cpu {
        candle_core::CpuStorage::U8(v) => copy_pod!(v),
        candle_core::CpuStorage::U32(v) => copy_pod!(v),
        candle_core::CpuStorage::I16(v) => copy_pod!(v),
        candle_core::CpuStorage::I32(v) => copy_pod!(v),
        candle_core::CpuStorage::I64(v) => copy_pod!(v),
        candle_core::CpuStorage::BF16(v) => copy_pod!(v),
        candle_core::CpuStorage::F16(v) => copy_pod!(v),
        candle_core::CpuStorage::F32(v) => copy_pod!(v),
        candle_core::CpuStorage::F64(v) => copy_pod!(v),
        candle_core::CpuStorage::F8E4M3(v) => copy_pod!(v),
        other => candle_core::bail!(
            "unsupported CPU storage dtype {:?}",
            candle_core::backend::BackendStorage::dtype(other)
        ),
    }
    Ok(())
}

fn tensor_from_typed_le_bytes<T: candle_core::WithDType>(
    data: &[u8],
    shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let elem_bytes = T::DTYPE.size_in_bytes();
    if !data.len().is_multiple_of(elem_bytes) {
        candle_core::bail!(
            "raw byte buffer length {} is not divisible by element size {elem_bytes}",
            data.len()
        );
    }
    let elem_count = data.len() / elem_bytes;
    let expected_elems = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| candle_core::Error::msg("tensor shape element count overflow"))
    })?;
    if elem_count != expected_elems {
        candle_core::bail!("raw byte element count {elem_count} does not match shape {shape:?}");
    }
    if (data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
        // Safety: pointer alignment and exact byte length were verified above for POD scalar `T`.
        let typed = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<T>(), elem_count) };
        Tensor::from_slice(typed, shape, device)
    } else {
        let mut aligned: Vec<T> = Vec::with_capacity(elem_count);
        // Safety: `aligned` owns `elem_count * size_of::<T>() == data.len()` bytes of non-overlapping memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                aligned.as_mut_ptr().cast::<u8>(),
                data.len(),
            );
            aligned.set_len(elem_count);
        }
        Tensor::from_slice(&aligned, shape, device)
    }
}

pub(crate) fn tensor_from_le_bytes(
    data: &[u8],
    dtype: DType,
    shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    match dtype {
        DType::U8 => tensor_from_typed_le_bytes::<u8>(data, shape, device),
        DType::U32 => tensor_from_typed_le_bytes::<u32>(data, shape, device),
        DType::I16 => tensor_from_typed_le_bytes::<i16>(data, shape, device),
        DType::I32 => tensor_from_typed_le_bytes::<i32>(data, shape, device),
        DType::I64 => tensor_from_typed_le_bytes::<i64>(data, shape, device),
        DType::BF16 => tensor_from_typed_le_bytes::<half::bf16>(data, shape, device),
        DType::F16 => tensor_from_typed_le_bytes::<half::f16>(data, shape, device),
        DType::F32 => tensor_from_typed_le_bytes::<f32>(data, shape, device),
        DType::F64 => tensor_from_typed_le_bytes::<f64>(data, shape, device),
        DType::F8E4M3 => tensor_from_typed_le_bytes::<float8::F8E4M3>(data, shape, device),
        other => candle_core::bail!("unsupported raw byte tensor dtype {other:?}"),
    }
}

#[cfg(feature = "cuda")]
fn align_up_dma(offset: usize) -> usize {
    let mask = SWAP_DMA_ALIGN_BYTES - 1;
    (offset + mask) & !mask
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSessionLayout {
    Standard,
    Hnd,
    I8G64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSessionLayerLayout {
    pub layer: usize,
    pub layout: KvSessionLayout,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSessionPlan {
    pub block_size: usize,
    pub computed_tokens: usize,
    pub block_ids: Vec<usize>,
    pub layers: Vec<KvSessionLayerLayout>,
}

#[derive(Clone, Debug)]
struct HostKvSessionLayer {
    geometry: KvSessionLayerLayout,
    key_shape: Vec<usize>,
    value_shape: Vec<usize>,
    pages: Vec<(usize, Tensor, Tensor)>,
}

#[derive(Clone, Debug)]
pub struct HostKvSessionSnapshot {
    plan: KvSessionPlan,
    layers: Vec<HostKvSessionLayer>,
}

impl HostKvSessionSnapshot {
    pub fn plan(&self) -> &KvSessionPlan {
        &self.plan
    }

    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| &layer.pages)
            .map(|(_, key, value)| {
                key.elem_count() * key.dtype().size_in_bytes()
                    + value.elem_count() * value.dtype().size_in_bytes()
            })
            .sum()
    }
}

fn host_tensor_copy(tensor: &Tensor) -> Result<Tensor> {
    tensor.detach().force_contiguous()?.to_device(&Device::Cpu)
}

fn session_token_axes(
    key: &Tensor,
    value: &Tensor,
    layout: KvSessionLayout,
    block_size: usize,
) -> Result<(usize, usize)> {
    let (key_rank, value_rank, key_axis, value_axis) = match layout {
        KvSessionLayout::Standard => (5, 4, 3, 3),
        KvSessionLayout::Hnd | KvSessionLayout::I8G64 => (4, 4, 2, 2),
    };
    if key.rank() != key_rank
        || value.rank() != value_rank
        || key.dims().contains(&0)
        || value.dims().contains(&0)
        || key.dim(key_axis)? != block_size
        || value.dim(value_axis)? != block_size
        || key.dim(0)? != value.dim(0)?
        || key.dim(1)? != value.dim(1)?
        || key.dtype() != value.dtype()
        || !key.is_contiguous()
        || !value.is_contiguous()
    {
        candle_core::bail!("invalid session KV geometry for {layout:?}");
    }
    match layout {
        KvSessionLayout::I8G64 => {
            if key.dtype() != DType::U8
                || block_size != super::config::INT8_KV_BLOCK_SIZE
                || key.dim(3)? != super::config::INT8_KV_ROW_BYTES
                || value.dim(3)? != super::config::INT8_KV_ROW_BYTES
            {
                candle_core::bail!("invalid I8G64 session KV geometry");
            }
        }
        _ if !matches!(
            key.dtype(),
            DType::F16 | DType::BF16 | DType::F32 | DType::F8E4M3
        ) =>
        {
            candle_core::bail!("unsupported session KV dtype {:?}", key.dtype());
        }
        _ => {}
    }
    Ok((key_axis, value_axis))
}

fn validate_session_plan(cache: &[KVCache], plan: &KvSessionPlan) -> Result<()> {
    if plan.block_size == 0
        || plan.block_ids.len() != plan.computed_tokens.div_ceil(plan.block_size)
        || plan
            .block_ids
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != plan.block_ids.len()
    {
        candle_core::bail!("invalid session KV block plan");
    }
    let expected = cache
        .iter()
        .enumerate()
        .filter_map(|(layer, (key, _))| {
            (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
        })
        .collect::<Vec<_>>();
    if plan
        .layers
        .iter()
        .map(|layer| layer.layer)
        .collect::<Vec<_>>()
        != expected
    {
        candle_core::bail!("session KV layers must list every owned cache layer in order");
    }
    for layer in &plan.layers {
        let (key, value) = &cache[layer.layer];
        session_token_axes(key, value, layer.layout, plan.block_size)?;
        if plan.block_ids.iter().any(|&block| block >= key.dims()[0]) {
            candle_core::bail!(
                "session KV physical block exceeds layer {} capacity",
                layer.layer
            );
        }
    }
    Ok(())
}

pub struct CacheEngine {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    _fa3_prefill_workspaces: Fa3PrefillWorkspaceRegistration,
    fa3_prefill_num_sm_by_layer: Vec<Option<usize>>,
    gpu_cache: Arc<Mutex<Vec<KVCache>>>,
}

impl CacheEngine {
    pub fn new(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        dtype: DType,
        device: &Device,
        layer_devices: Vec<Option<Device>>,
    ) -> Result<Self> {
        cache_config
            .cache_type
            .validate(dtype, model_config, device, &layer_devices)
            .map_err(candle_core::Error::msg)?;
        if cache_config.cache_type == PagedCacheType::I8G64
            && cache_config.block_size != crate::paged_attention::config::INT8_KV_BLOCK_SIZE
        {
            candle_core::bail!("I8G64 KV requires block size 32");
        }
        let dtype = cache_config.cache_type.to_dtype(dtype);
        let gpu_cache =
            Self::allocate_gpu_cache(model_config, cache_config, dtype, device, layer_devices)?;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        let fa3_prefill_workspaces = register_fa3_prefill_caches(&gpu_cache)?;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        let fa3_prefill_num_sm_by_layer =
            Self::fa3_prefill_cache_coverage(model_config, cache_config, &gpu_cache)?;
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let fa3_prefill_num_sm_by_layer = vec![None; model_config.num_layers()];
        Ok(Self {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            _fa3_prefill_workspaces: fa3_prefill_workspaces,
            fa3_prefill_num_sm_by_layer,
            gpu_cache: Arc::new(Mutex::new(gpu_cache)),
        })
    }

    pub fn fa3_prefill_num_sm_by_layer(&self) -> &[Option<usize>] {
        &self.fa3_prefill_num_sm_by_layer
    }

    pub fn get_kv_cache(&self) -> MutexGuard<'_, Vec<KVCache>> {
        // Use blocking lock instead of busy-wait spin loop to avoid CPU waste
        // and potential thread starvation issues
        self.gpu_cache.lock().expect("KV cache mutex was poisoned")
    }

    /// Copy one physical KV block to CPU memory for an opt-in host tier.
    ///
    /// The snapshot keeps the model's packed cache layout and includes the
    /// absolute layer index so hybrid models can omit recurrent layers.
    pub fn export_block(&self, block_id: usize) -> Result<KVCacheBlockSnapshot> {
        let cache = self.gpu_cache.lock().expect("KV cache mutex was poisoned");
        let mut snapshot = Vec::with_capacity(cache.len());
        for (layer, (key, value)) in cache.iter().enumerate() {
            if key.dims().first().copied().unwrap_or(0) == 0 {
                continue;
            }
            if block_id >= key.dims()[0] {
                candle_core::bail!(
                    "KV block {block_id} exceeds layer {layer} capacity {}",
                    key.dims()[0]
                );
            }
            let key_block = host_tensor_copy(&key.narrow(0, block_id, 1)?.squeeze(0)?)?;
            let value_block = host_tensor_copy(&value.narrow(0, block_id, 1)?.squeeze(0)?)?;
            snapshot.push((layer, key_block, value_block));
        }
        Ok(snapshot)
    }

    /// Restore a CPU snapshot into one physical GPU cache block.
    ///
    /// This is the synchronous correctness path. CUDA callers can replace it
    /// with a stream/event copy once the working-set plan is stable.
    pub fn import_block(&self, block_id: usize, snapshot: &KVCacheBlockSnapshot) -> Result<()> {
        let cache = self.gpu_cache.lock().expect("KV cache mutex was poisoned");
        let expected = cache
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
            })
            .collect::<Vec<_>>();
        if snapshot
            .iter()
            .map(|(layer, _, _)| *layer)
            .collect::<Vec<_>>()
            != expected
        {
            candle_core::bail!("KV snapshot must contain every owned layer in order");
        }
        for &(layer, ref key_block, ref value_block) in snapshot {
            let (key_cache, value_cache) = &cache[layer];
            if block_id >= key_cache.dims().first().copied().unwrap_or(0) {
                candle_core::bail!("KV block {block_id} exceeds layer {layer} capacity");
            }
            for (dst, src) in [(key_cache, key_block), (value_cache, value_block)] {
                if block_id >= dst.dims().first().copied().unwrap_or(0)
                    || src.dims() != &dst.dims()[1..]
                    || src.dtype() != dst.dtype()
                    || !src.device().is_cpu()
                    || !src.is_contiguous()
                    || !dst.is_contiguous()
                {
                    candle_core::bail!("invalid KV snapshot at layer {layer}");
                }
            }
        }
        let staged = snapshot
            .iter()
            .map(|(layer, key, value)| {
                let (dst_key, dst_value) = &cache[*layer];
                Ok((
                    *layer,
                    key.unsqueeze(0)?.to_device(dst_key.device())?,
                    value.unsqueeze(0)?.to_device(dst_value.device())?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for (layer, key, value) in staged {
            cache[layer].0.slice_set(&key, 0, block_id)?;
            cache[layer].1.slice_set(&value, 0, block_id)?;
        }
        Ok(())
    }

    pub(crate) fn export_blocks_swapped(&self, block_ids: &[usize]) -> Result<SwappedKvBlocks> {
        let cache = self.get_kv_cache();
        let owned_layers = cache
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
            })
            .collect::<Vec<_>>();
        for &layer in &owned_layers {
            let (key, value) = &cache[layer];
            let capacity = key.dims()[0];
            if value.dims().first().copied().unwrap_or(0) != capacity {
                candle_core::bail!("KV layer {layer} key/value block capacities diverged");
            }
            for &block_id in block_ids {
                if block_id >= capacity {
                    candle_core::bail!(
                        "KV block {block_id} exceeds layer {layer} capacity {capacity}"
                    );
                }
            }
        }
        if block_ids.is_empty() || owned_layers.is_empty() {
            return Ok(SwappedKvBlocks::from_host_snapshots(vec![
                Vec::new();
                block_ids.len()
            ]));
        }

        #[cfg(feature = "cuda")]
        if owned_layers.iter().all(|&layer| {
            let (key, value) = &cache[layer];
            key.device().is_cuda()
                && key.device().same_device(value.device())
                && key.is_contiguous()
                && value.is_contiguous()
        }) {
            return Self::export_blocks_pinned_cuda(&cache, &owned_layers, block_ids);
        }

        let mut blocks = Vec::with_capacity(block_ids.len());
        for &block_id in block_ids {
            let mut snapshot = Vec::with_capacity(owned_layers.len());
            for &layer in &owned_layers {
                let (key, value) = &cache[layer];
                let key_block = host_tensor_copy(&key.narrow(0, block_id, 1)?.squeeze(0)?)?;
                let value_block = host_tensor_copy(&value.narrow(0, block_id, 1)?.squeeze(0)?)?;
                snapshot.push((layer, key_block, value_block));
            }
            blocks.push(snapshot);
        }
        Ok(SwappedKvBlocks::from_host_snapshots(blocks))
    }

    pub(crate) fn import_blocks_swapped(
        &self,
        block_ids: &[usize],
        swapped: &SwappedKvBlocks,
    ) -> Result<()> {
        match swapped {
            SwappedKvBlocks::HostSnapshots { blocks, .. } => {
                if block_ids.len() != blocks.len() {
                    candle_core::bail!(
                        "KV swap block count mismatch: got {}, expected {}",
                        block_ids.len(),
                        blocks.len()
                    );
                }
                let cache = self.get_kv_cache();
                let expected = cache
                    .iter()
                    .enumerate()
                    .filter_map(|(layer, (key, _))| {
                        (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
                    })
                    .collect::<Vec<_>>();
                for (&block_id, snapshot) in block_ids.iter().zip(blocks) {
                    if snapshot
                        .iter()
                        .map(|(layer, _, _)| *layer)
                        .collect::<Vec<_>>()
                        != expected
                    {
                        candle_core::bail!("KV snapshot must contain every owned layer in order");
                    }
                    for &(layer, ref key_block, ref value_block) in snapshot {
                        let (key_cache, value_cache) = &cache[layer];
                        for (dst, src) in [(key_cache, key_block), (value_cache, value_block)] {
                            if block_id >= dst.dims().first().copied().unwrap_or(0)
                                || src.dims() != &dst.dims()[1..]
                                || src.dtype() != dst.dtype()
                                || !src.device().is_cpu()
                                || !src.is_contiguous()
                                || !dst.is_contiguous()
                            {
                                candle_core::bail!("invalid KV snapshot at layer {layer}");
                            }
                        }
                    }
                }
                let mut staged = Vec::with_capacity(block_ids.len() * expected.len());
                for (&block_id, snapshot) in block_ids.iter().zip(blocks) {
                    for (layer, key, value) in snapshot {
                        let (dst_key, dst_value) = &cache[*layer];
                        staged.push((
                            block_id,
                            *layer,
                            key.unsqueeze(0)?.to_device(dst_key.device())?,
                            value.unsqueeze(0)?.to_device(dst_value.device())?,
                        ));
                    }
                }
                for (block_id, layer, key, value) in staged {
                    cache[layer].0.slice_set(&key, 0, block_id)?;
                    cache[layer].1.slice_set(&value, 0, block_id)?;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            SwappedKvBlocks::PinnedDma(pinned) => self.import_blocks_pinned_cuda(block_ids, pinned),
        }
    }

    #[cfg(feature = "cuda")]
    fn export_blocks_pinned_cuda(
        cache: &[KVCache],
        owned_layers: &[usize],
        block_ids: &[usize],
    ) -> Result<SwappedKvBlocks> {
        let mut device_plans: Vec<(Device, Vec<PinnedKvLayerMeta>, usize)> = Vec::new();
        let mut total_payload_bytes = 0usize;
        for &layer in owned_layers {
            let (key, value) = &cache[layer];
            let num_gpu_blocks = key.dims()[0];
            let key_page_bytes = (key.elem_count() / num_gpu_blocks)
                .checked_mul(key.dtype().size_in_bytes())
                .ok_or_else(|| candle_core::Error::msg("KV key page byte size overflow"))?;
            let value_page_bytes = (value.elem_count() / num_gpu_blocks)
                .checked_mul(value.dtype().size_in_bytes())
                .ok_or_else(|| candle_core::Error::msg("KV value page byte size overflow"))?;
            let key_span_bytes = block_ids
                .len()
                .checked_mul(key_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV swap key span size overflow"))?;
            let value_span_bytes = block_ids
                .len()
                .checked_mul(value_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV swap value span size overflow"))?;
            total_payload_bytes = total_payload_bytes
                .saturating_add(key_span_bytes)
                .saturating_add(value_span_bytes);

            let dev_idx = match device_plans
                .iter()
                .position(|(dev, _, _)| dev.same_device(key.device()))
            {
                Some(idx) => idx,
                None => {
                    device_plans.push((key.device().clone(), Vec::new(), 0));
                    device_plans.len() - 1
                }
            };
            let (_, ref mut metas, ref mut cursor) = device_plans[dev_idx];
            let key_offset = align_up_dma(*cursor);
            let after_key = key_offset
                .checked_add(key_span_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV swap buffer offset overflow"))?;
            let value_offset = align_up_dma(after_key);
            *cursor = value_offset
                .checked_add(value_span_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV swap buffer offset overflow"))?;
            metas.push(PinnedKvLayerMeta {
                layer,
                key_page_dims: key.dims()[1..].to_vec(),
                value_page_dims: value.dims()[1..].to_vec(),
                key_dtype: key.dtype(),
                value_dtype: value.dtype(),
                key_page_bytes,
                value_page_bytes,
                key_offset,
                value_offset,
            });
        }

        let runs = coalesce_block_runs(block_ids);
        let mut devices = Vec::with_capacity(device_plans.len());
        for (device, layers, buf_bytes) in device_plans {
            let shared = crate::cuda::pinned_arena::shared_device_dma(&device)?;
            let mut buf = crate::cuda::pinned_arena::OwnedArenaBuffer::allocate(
                &shared.arena,
                buf_bytes,
                true,
            )?;
            let mut dma = shared.stream.lock().expect("shared device dma stream lock");
            dma.wait_compute(&device)?;
            for meta in &layers {
                let (ref key, ref value) = cache[meta.layer];
                let key_base = crate::cuda::pinned_arena::tensor_device_ptr(key)?;
                let value_base = crate::cuda::pinned_arena::tensor_device_ptr(value)?;
                for &(logical_start, physical_start, run_len) in &runs {
                    if meta.key_page_bytes > 0 {
                        buf.dtoh_range_async(
                            meta.key_offset + logical_start * meta.key_page_bytes,
                            run_len * meta.key_page_bytes,
                            key_base + (physical_start * meta.key_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                    if meta.value_page_bytes > 0 {
                        buf.dtoh_range_async(
                            meta.value_offset + logical_start * meta.value_page_bytes,
                            run_len * meta.value_page_bytes,
                            value_base + (physical_start * meta.value_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                }
            }
            dma.synchronize()?;
            devices.push(PinnedKvDeviceBatch {
                device,
                layers,
                buf,
            });
        }

        Ok(SwappedKvBlocks::PinnedDma(PinnedKvSwapBlocks {
            num_blocks: block_ids.len(),
            bytes: total_payload_bytes,
            layer_order: owned_layers.to_vec(),
            devices,
        }))
    }

    #[cfg(feature = "cuda")]
    fn import_blocks_pinned_cuda(
        &self,
        block_ids: &[usize],
        pinned: &PinnedKvSwapBlocks,
    ) -> Result<()> {
        if block_ids.len() != pinned.num_blocks {
            candle_core::bail!(
                "KV swap block count mismatch: got {}, expected {}",
                block_ids.len(),
                pinned.num_blocks
            );
        }
        let cache = self.get_kv_cache();
        let expected = cache
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
            })
            .collect::<Vec<_>>();
        if pinned.layer_order != expected {
            candle_core::bail!("KV snapshot must contain every owned layer in order");
        }
        for batch in &pinned.devices {
            for meta in &batch.layers {
                let (key_cache, value_cache) = &cache[meta.layer];
                let k_cap = key_cache.dims().first().copied().unwrap_or(0);
                let v_cap = value_cache.dims().first().copied().unwrap_or(0);
                if !key_cache.device().same_device(&batch.device)
                    || !value_cache.device().same_device(&batch.device)
                    || !key_cache.is_contiguous()
                    || !value_cache.is_contiguous()
                    || &key_cache.dims()[1..] != meta.key_page_dims.as_slice()
                    || &value_cache.dims()[1..] != meta.value_page_dims.as_slice()
                    || key_cache.dtype() != meta.key_dtype
                    || value_cache.dtype() != meta.value_dtype
                    || block_ids
                        .iter()
                        .any(|&block_id| block_id >= k_cap || block_id >= v_cap)
                {
                    candle_core::bail!("invalid pinned KV snapshot at layer {}", meta.layer);
                }
            }
        }

        let runs = coalesce_block_runs(block_ids);
        for batch in &pinned.devices {
            let shared = crate::cuda::pinned_arena::shared_device_dma(&batch.device)?;
            let mut dma = shared.stream.lock().expect("shared device dma stream lock");
            dma.wait_compute(&batch.device)?;
            for meta in &batch.layers {
                let (ref key, ref value) = cache[meta.layer];
                let key_base = crate::cuda::pinned_arena::tensor_device_ptr(key)?;
                let value_base = crate::cuda::pinned_arena::tensor_device_ptr(value)?;
                for &(logical_start, physical_start, run_len) in &runs {
                    if meta.key_page_bytes > 0 {
                        batch.buf.htod_range_async(
                            meta.key_offset + logical_start * meta.key_page_bytes,
                            run_len * meta.key_page_bytes,
                            key_base + (physical_start * meta.key_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                    if meta.value_page_bytes > 0 {
                        batch.buf.htod_range_async(
                            meta.value_offset + logical_start * meta.value_page_bytes,
                            run_len * meta.value_page_bytes,
                            value_base + (physical_start * meta.value_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                }
            }
            dma.synchronize()?;
        }
        Ok(())
    }

    fn build_compact_kv_layout(
        cache: &[KVCache],
        owned_layers: &[usize],
    ) -> Result<Arc<CompactKvLayout>> {
        let mut layers = Vec::with_capacity(owned_layers.len());
        let mut total_block_bytes = 0usize;
        for &layer in owned_layers {
            let (key, value) = &cache[layer];
            let num_gpu_blocks = key.dims()[0];
            let key_page_bytes = (key.elem_count() / num_gpu_blocks)
                .checked_mul(key.dtype().size_in_bytes())
                .ok_or_else(|| candle_core::Error::msg("KV compact key page size overflow"))?;
            let value_page_bytes = (value.elem_count() / num_gpu_blocks)
                .checked_mul(value.dtype().size_in_bytes())
                .ok_or_else(|| candle_core::Error::msg("KV compact value page size overflow"))?;
            let key_offset = total_block_bytes;
            let value_offset = key_offset
                .checked_add(key_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact block offset overflow"))?;
            total_block_bytes = value_offset
                .checked_add(value_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact block size overflow"))?;
            layers.push(CompactKvLayerSpec {
                layer,
                key_page_dims: key.dims()[1..].to_vec(),
                value_page_dims: value.dims()[1..].to_vec(),
                key_dtype: key.dtype(),
                value_dtype: value.dtype(),
                key_page_bytes,
                value_page_bytes,
                key_offset,
                value_offset,
            });
        }
        Ok(Arc::new(CompactKvLayout {
            layers,
            total_block_bytes,
        }))
    }

    pub fn export_blocks_compact(&self, block_ids: &[usize]) -> Result<Vec<CompactKvBlockPayload>> {
        let cache = self.get_kv_cache();
        let owned_layers = cache
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
            })
            .collect::<Vec<_>>();
        for &layer in &owned_layers {
            let (key, value) = &cache[layer];
            let capacity = key.dims()[0];
            if value.dims().first().copied().unwrap_or(0) != capacity {
                candle_core::bail!("KV layer {layer} key/value block capacities diverged");
            }
            for &block_id in block_ids {
                if block_id >= capacity {
                    candle_core::bail!(
                        "KV block {block_id} exceeds layer {layer} capacity {capacity}"
                    );
                }
            }
        }
        let layout = Self::build_compact_kv_layout(&cache, &owned_layers)?;
        if block_ids.is_empty() || owned_layers.is_empty() {
            let empty_data: Arc<[u8]> = Arc::from([]);
            return Ok((0..block_ids.len())
                .map(|_| CompactKvBlockPayload {
                    layout: Arc::clone(&layout),
                    data: Arc::clone(&empty_data),
                })
                .collect());
        }

        #[cfg(feature = "cuda")]
        if owned_layers.iter().all(|&layer| {
            let (key, value) = &cache[layer];
            key.device().is_cuda()
                && key.device().same_device(value.device())
                && key.is_contiguous()
                && value.is_contiguous()
        }) {
            let SwappedKvBlocks::PinnedDma(pinned) =
                Self::export_blocks_pinned_cuda(&cache, &owned_layers, block_ids)?
            else {
                unreachable!("CUDA export must return PinnedDma");
            };
            drop(cache);
            let mut buffers: Vec<Vec<u8>> = (0..block_ids.len())
                .map(|_| vec![0u8; layout.total_block_bytes])
                .collect();
            for batch in &pinned.devices {
                for meta in &batch.layers {
                    let spec_idx = owned_layers
                        .binary_search(&meta.layer)
                        .expect("owned_layers is sorted");
                    let spec = &layout.layers[spec_idx];
                    let key_span = batch.buf.read_host_bytes(
                        meta.key_offset,
                        block_ids.len() * meta.key_page_bytes,
                        None,
                    )?;
                    let val_span = batch.buf.read_host_bytes(
                        meta.value_offset,
                        block_ids.len() * meta.value_page_bytes,
                        None,
                    )?;
                    for (idx, dst_buf) in buffers.iter_mut().enumerate() {
                        if spec.key_page_bytes > 0 {
                            let src_start = idx * spec.key_page_bytes;
                            dst_buf[spec.key_offset..spec.key_offset + spec.key_page_bytes]
                                .copy_from_slice(
                                    &key_span[src_start..src_start + spec.key_page_bytes],
                                );
                        }
                        if spec.value_page_bytes > 0 {
                            let src_start = idx * spec.value_page_bytes;
                            dst_buf[spec.value_offset..spec.value_offset + spec.value_page_bytes]
                                .copy_from_slice(
                                    &val_span[src_start..src_start + spec.value_page_bytes],
                                );
                        }
                    }
                }
            }
            return Ok(buffers
                .into_iter()
                .map(|buf| CompactKvBlockPayload {
                    layout: Arc::clone(&layout),
                    data: Arc::from(buf),
                })
                .collect());
        }

        let mut out = Vec::with_capacity(block_ids.len());
        for &block_id in block_ids {
            let mut buf = vec![0u8; layout.total_block_bytes];
            for spec in &layout.layers {
                let (key, value) = &cache[spec.layer];
                if spec.key_page_bytes > 0 {
                    let k_view = key.narrow(0, block_id, 1)?.squeeze(0)?;
                    copy_tensor_to_le_bytes(
                        &k_view,
                        &mut buf[spec.key_offset..spec.key_offset + spec.key_page_bytes],
                    )?;
                }
                if spec.value_page_bytes > 0 {
                    let v_view = value.narrow(0, block_id, 1)?.squeeze(0)?;
                    copy_tensor_to_le_bytes(
                        &v_view,
                        &mut buf[spec.value_offset..spec.value_offset + spec.value_page_bytes],
                    )?;
                }
            }
            out.push(CompactKvBlockPayload {
                layout: Arc::clone(&layout),
                data: Arc::from(buf),
            });
        }
        Ok(out)
    }

    pub fn import_blocks_compact(
        &self,
        block_ids: &[usize],
        payloads: &[&CompactKvBlockPayload],
    ) -> Result<()> {
        if block_ids.len() != payloads.len() {
            candle_core::bail!(
                "KV compact import block count mismatch: got {}, expected {}",
                block_ids.len(),
                payloads.len()
            );
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        let cache = self.get_kv_cache();
        let owned_layers = cache
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims().first().copied().unwrap_or(0) != 0).then_some(layer)
            })
            .collect::<Vec<_>>();
        for &layer in &owned_layers {
            let (key, value) = &cache[layer];
            let k_cap = key.dims().first().copied().unwrap_or(0);
            let v_cap = value.dims().first().copied().unwrap_or(0);
            if k_cap != v_cap || !key.is_contiguous() || !value.is_contiguous() {
                candle_core::bail!("invalid destination KV cache geometry at layer {layer}");
            }
            for &block_id in block_ids {
                if block_id >= k_cap {
                    candle_core::bail!(
                        "KV block {block_id} exceeds layer {layer} capacity {k_cap}"
                    );
                }
            }
        }
        let expected_layout = Self::build_compact_kv_layout(&cache, &owned_layers)?;
        for payload in payloads {
            if payload.data.len() != expected_layout.total_block_bytes
                || (!Arc::ptr_eq(&payload.layout, &expected_layout)
                    && *payload.layout != *expected_layout)
            {
                candle_core::bail!("KV compact payload layout mismatch");
            }
        }
        if owned_layers.is_empty() {
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        if owned_layers.iter().all(|&layer| {
            let (key, value) = &cache[layer];
            key.device().is_cuda() && key.device().same_device(value.device())
        }) {
            return Self::import_blocks_compact_cuda(&cache, block_ids, &expected_layout, payloads);
        }

        let mut staged = Vec::with_capacity(block_ids.len() * expected_layout.layers.len());
        for (&block_id, payload) in block_ids.iter().zip(payloads) {
            for spec in &expected_layout.layers {
                let (dst_key, dst_val) = &cache[spec.layer];
                let key_bytes =
                    &payload.data[spec.key_offset..spec.key_offset + spec.key_page_bytes];
                let val_bytes =
                    &payload.data[spec.value_offset..spec.value_offset + spec.value_page_bytes];
                let key_tensor = tensor_from_le_bytes(
                    key_bytes,
                    spec.key_dtype,
                    &spec.key_page_dims,
                    dst_key.device(),
                )?
                .unsqueeze(0)?;
                let val_tensor = tensor_from_le_bytes(
                    val_bytes,
                    spec.value_dtype,
                    &spec.value_page_dims,
                    dst_val.device(),
                )?
                .unsqueeze(0)?;
                staged.push((block_id, spec.layer, key_tensor, val_tensor));
            }
        }
        for (block_id, layer, key, value) in staged {
            cache[layer].0.slice_set(&key, 0, block_id)?;
            cache[layer].1.slice_set(&value, 0, block_id)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn import_blocks_compact_cuda(
        cache: &[KVCache],
        block_ids: &[usize],
        layout: &CompactKvLayout,
        payloads: &[&CompactKvBlockPayload],
    ) -> Result<()> {
        let mut device_plans: Vec<(Device, Vec<(usize, usize, usize)>, usize)> = Vec::new();
        for (spec_idx, spec) in layout.layers.iter().enumerate() {
            let (key, _) = &cache[spec.layer];
            let key_span_bytes = block_ids
                .len()
                .checked_mul(spec.key_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact key span overflow"))?;
            let val_span_bytes = block_ids
                .len()
                .checked_mul(spec.value_page_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact value span overflow"))?;
            let dev_idx = match device_plans
                .iter()
                .position(|(dev, _, _)| dev.same_device(key.device()))
            {
                Some(idx) => idx,
                None => {
                    device_plans.push((key.device().clone(), Vec::new(), 0));
                    device_plans.len() - 1
                }
            };
            let (_, ref mut metas, ref mut cursor) = device_plans[dev_idx];
            let key_offset = align_up_dma(*cursor);
            let after_key = key_offset
                .checked_add(key_span_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact buffer offset overflow"))?;
            let val_offset = align_up_dma(after_key);
            *cursor = val_offset
                .checked_add(val_span_bytes)
                .ok_or_else(|| candle_core::Error::msg("KV compact buffer offset overflow"))?;
            metas.push((spec_idx, key_offset, val_offset));
        }

        let runs = coalesce_block_runs(block_ids);
        let mut packed_span = Vec::new();
        for (device, layer_metas, buf_bytes) in device_plans {
            let shared = crate::cuda::pinned_arena::shared_device_dma(&device)?;
            let mut buf = crate::cuda::pinned_arena::OwnedArenaBuffer::allocate(
                &shared.arena,
                buf_bytes,
                true,
            )?;
            let mut dma = shared.stream.lock().expect("shared device dma stream lock");
            for &(spec_idx, key_offset, val_offset) in &layer_metas {
                let spec = &layout.layers[spec_idx];
                if spec.key_page_bytes > 0 {
                    packed_span.clear();
                    packed_span.reserve(block_ids.len() * spec.key_page_bytes);
                    for payload in payloads {
                        packed_span.extend_from_slice(
                            &payload.data[spec.key_offset..spec.key_offset + spec.key_page_bytes],
                        );
                    }
                    buf.write_host_bytes(key_offset, &packed_span, Some(&mut dma))?;
                }
                if spec.value_page_bytes > 0 {
                    packed_span.clear();
                    packed_span.reserve(block_ids.len() * spec.value_page_bytes);
                    for payload in payloads {
                        packed_span.extend_from_slice(
                            &payload.data
                                [spec.value_offset..spec.value_offset + spec.value_page_bytes],
                        );
                    }
                    buf.write_host_bytes(val_offset, &packed_span, Some(&mut dma))?;
                }
            }
            dma.wait_compute(&device)?;
            for &(spec_idx, key_offset, val_offset) in &layer_metas {
                let spec = &layout.layers[spec_idx];
                let (ref key, ref value) = cache[spec.layer];
                let key_base = crate::cuda::pinned_arena::tensor_device_ptr(key)?;
                let val_base = crate::cuda::pinned_arena::tensor_device_ptr(value)?;
                for &(logical_start, physical_start, run_len) in &runs {
                    if spec.key_page_bytes > 0 {
                        buf.htod_range_async(
                            key_offset + logical_start * spec.key_page_bytes,
                            run_len * spec.key_page_bytes,
                            key_base + (physical_start * spec.key_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                    if spec.value_page_bytes > 0 {
                        buf.htod_range_async(
                            val_offset + logical_start * spec.value_page_bytes,
                            run_len * spec.value_page_bytes,
                            val_base + (physical_start * spec.value_page_bytes) as u64,
                            &mut dma,
                        )?;
                    }
                }
            }
            dma.synchronize()?;
        }
        Ok(())
    }

    pub fn capture_host_session(&self, plan: &KvSessionPlan) -> Result<HostKvSessionSnapshot> {
        let cache = self.get_kv_cache();
        validate_session_plan(&cache, plan)?;
        let mut layers = Vec::with_capacity(plan.layers.len());
        for geometry in &plan.layers {
            let (key, value) = &cache[geometry.layer];
            let (key_axis, value_axis) =
                session_token_axes(key, value, geometry.layout, plan.block_size)?;
            let mut pages = Vec::with_capacity(plan.block_ids.len());
            for (logical, &physical) in plan.block_ids.iter().enumerate() {
                let valid_len =
                    (plan.computed_tokens - logical * plan.block_size).min(plan.block_size);
                pages.push((
                    valid_len,
                    host_tensor_copy(&key.narrow(0, physical, 1)?.narrow(key_axis, 0, valid_len)?)?,
                    host_tensor_copy(
                        &value
                            .narrow(0, physical, 1)?
                            .narrow(value_axis, 0, valid_len)?,
                    )?,
                ));
            }
            layers.push(HostKvSessionLayer {
                geometry: geometry.clone(),
                key_shape: key.dims()[1..].to_vec(),
                value_shape: value.dims()[1..].to_vec(),
                pages,
            });
        }
        Ok(HostKvSessionSnapshot {
            plan: plan.clone(),
            layers,
        })
    }

    fn validate_host_session_locked(
        cache: &[KVCache],
        plan: &KvSessionPlan,
        snapshot: &HostKvSessionSnapshot,
    ) -> Result<()> {
        validate_session_plan(cache, plan)?;
        if plan.block_size != snapshot.plan.block_size
            || plan.computed_tokens != snapshot.plan.computed_tokens
            || plan.layers != snapshot.plan.layers
            || snapshot.layers.len() != plan.layers.len()
        {
            candle_core::bail!("session KV snapshot plan mismatch");
        }
        for (expected, layer) in plan.layers.iter().zip(&snapshot.layers) {
            let (key, value) = &cache[expected.layer];
            let (key_axis, value_axis) =
                session_token_axes(key, value, expected.layout, plan.block_size)?;
            if &layer.geometry != expected
                || layer.key_shape != key.dims()[1..]
                || layer.value_shape != value.dims()[1..]
                || layer.pages.len() != plan.block_ids.len()
            {
                candle_core::bail!("session KV snapshot layer geometry mismatch");
            }
            for (logical, (valid_len, host_key, host_value)) in layer.pages.iter().enumerate() {
                let expected_len =
                    (plan.computed_tokens - logical * plan.block_size).min(plan.block_size);
                if *valid_len != expected_len {
                    candle_core::bail!("session KV snapshot valid length mismatch");
                }
                for (dst, src, axis) in [(key, host_key, key_axis), (value, host_value, value_axis)]
                {
                    let mut shape = dst.dims().to_vec();
                    shape[0] = 1;
                    shape[axis] = expected_len;
                    if src.dims() != shape
                        || src.dtype() != dst.dtype()
                        || !src.device().is_cpu()
                        || !src.is_contiguous()
                    {
                        candle_core::bail!("invalid session KV snapshot page");
                    }
                }
            }
        }
        Ok(())
    }

    pub fn validate_host_session_restore(
        &self,
        plan: &KvSessionPlan,
        snapshot: &HostKvSessionSnapshot,
    ) -> Result<()> {
        Self::validate_host_session_locked(&self.get_kv_cache(), plan, snapshot)
    }

    pub fn restore_host_session_in_place(
        &self,
        plan: &KvSessionPlan,
        snapshot: &HostKvSessionSnapshot,
    ) -> Result<()> {
        let cache = self.get_kv_cache();
        Self::validate_host_session_locked(&cache, plan, snapshot)?;
        let mut staged = Vec::new();
        for layer in &snapshot.layers {
            let (key, value) = &cache[layer.geometry.layer];
            let (key_axis, value_axis) =
                session_token_axes(key, value, layer.geometry.layout, plan.block_size)?;
            for (logical, (_, host_key, host_value)) in layer.pages.iter().enumerate() {
                staged.push((
                    layer.geometry.layer,
                    plan.block_ids[logical],
                    key_axis,
                    value_axis,
                    host_key.to_device(key.device())?,
                    host_value.to_device(value.device())?,
                ));
            }
        }
        for (layer, physical, key_axis, value_axis, key, value) in staged {
            cache[layer]
                .0
                .narrow(0, physical, 1)?
                .slice_set(&key, key_axis, 0)?;
            cache[layer]
                .1
                .narrow(0, physical, 1)?
                .slice_set(&value, value_axis, 0)?;
        }
        Ok(())
    }

    fn allocate_gpu_cache(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        dtype: DType,
        device: &Device,
        layer_devices: Vec<Option<Device>>,
    ) -> Result<Vec<KVCache>> {
        let mut gpu_cache = Vec::new();

        for (layer_idx, device) in layer_devices
            .iter()
            .take(model_config.num_layers())
            .map(|x| x.as_ref().unwrap_or(device))
            .enumerate()
        {
            // Hybrid models keep no paged cache on linear/recurrent layers, but the vec stays indexed
            // by absolute layer index, so those get an empty tensor of the right rank instead.
            let num_gpu_blocks = if model_config.layer_has_paged_kv_cache(layer_idx) {
                cache_config.num_gpu_blocks
            } else {
                0
            };
            if cache_config.cache_type == PagedCacheType::I8G64 {
                let shape = (
                    num_gpu_blocks,
                    model_config.num_kv_heads_for_layer(layer_idx),
                    super::config::INT8_KV_BLOCK_SIZE,
                    super::config::INT8_KV_ROW_BYTES,
                );
                gpu_cache.push((
                    Tensor::zeros(shape, DType::U8, device)?,
                    Tensor::zeros(shape, DType::U8, device)?,
                ));
                continue;
            }
            let requested_kv_cache_layout = model_config.kv_cache_layout_for_layer(layer_idx);
            let kv_cache_layout =
                if matches!(requested_kv_cache_layout, KvCacheLayout::FlashInferHnd)
                    && !device.is_cuda()
                {
                    KvCacheLayout::Standard
                } else {
                    requested_kv_cache_layout
                };
            let (key_blocks, value_blocks) = match kv_cache_layout {
                KvCacheLayout::Standard | KvCacheLayout::StandardNoFlashInfer => {
                    let key_block_shape = Self::calculate_key_block_shape(
                        model_config,
                        dtype,
                        cache_config.block_size,
                        layer_idx,
                    );
                    let value_block_shape = Self::calculate_value_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    #[allow(unused)]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use candle_core::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * key_block_shape.0
                                * key_block_shape.1
                                * key_block_shape.2
                                * key_block_shape.3;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                    key_block_shape.3,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        unsafe {
                            Tensor::empty(
                                (
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                    key_block_shape.3,
                                ),
                                dtype,
                                device,
                            )?
                        }
                    };
                    #[allow(unused)]
                    let value_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use candle_core::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * value_block_shape.0
                                * value_block_shape.1
                                * value_block_shape.2;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    value_block_shape.0,
                                    value_block_shape.1,
                                    value_block_shape.2,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        unsafe {
                            Tensor::empty(
                                (
                                    num_gpu_blocks,
                                    value_block_shape.0,
                                    value_block_shape.1,
                                    value_block_shape.2,
                                ),
                                dtype,
                                device,
                            )?
                        }
                    };
                    (key_blocks, value_blocks)
                }
                KvCacheLayout::FlashInferHnd => {
                    let key_block_shape = Self::calculate_flashinfer_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    #[allow(unused)]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use candle_core::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * key_block_shape.0
                                * key_block_shape.1
                                * key_block_shape.2;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        unsafe {
                            Tensor::empty(
                                (
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                ),
                                dtype,
                                device,
                            )?
                        }
                    };
                    let value_blocks = unsafe {
                        Tensor::empty(
                            (
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                            ),
                            dtype,
                            device,
                        )?
                    };
                    (key_blocks, value_blocks)
                }
                KvCacheLayout::Mla {
                    kv_lora_rank,
                    kpe_head_dim,
                } => {
                    #[allow(unused)]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use candle_core::{MetalStorage, Shape, Storage};

                            let elem_count =
                                num_gpu_blocks * cache_config.block_size * kv_lora_rank;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    cache_config.block_size,
                                    kv_lora_rank,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        unsafe {
                            Tensor::empty(
                                (num_gpu_blocks, cache_config.block_size, kv_lora_rank),
                                dtype,
                                device,
                            )?
                        }
                    };
                    #[allow(unused)]
                    let value_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use candle_core::{MetalStorage, Shape, Storage};

                            let elem_count =
                                num_gpu_blocks * cache_config.block_size * kpe_head_dim;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    cache_config.block_size,
                                    kpe_head_dim,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        unsafe {
                            Tensor::empty(
                                (num_gpu_blocks, cache_config.block_size, kpe_head_dim),
                                dtype,
                                device,
                            )?
                        }
                    };
                    (key_blocks, value_blocks)
                }
            };
            gpu_cache.push((key_blocks, value_blocks));
        }
        Ok(gpu_cache)
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn fa3_prefill_cache_coverage(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        gpu_cache: &[KVCache],
    ) -> Result<Vec<Option<usize>>> {
        if !mistralrs_paged_attn::USE_FA3_FP8_PAGED || cache_config.num_gpu_blocks == 0 {
            return Ok(vec![None; model_config.num_layers()]);
        }
        (0..model_config.num_layers())
            .map(|layer_idx| -> Result<Option<usize>> {
                if !model_config.layer_has_paged_kv_cache(layer_idx) {
                    return Ok(None);
                }
                let Some((key_cache, value_cache)) = gpu_cache.get(layer_idx) else {
                    return Ok(None);
                };
                let kv_heads = model_config.num_kv_heads_for_layer(layer_idx);
                let q_heads = model_config.num_attn_heads_for_layer(layer_idx);
                let k_head_dim = model_config.k_head_dim_for_layer(layer_idx);
                let v_head_dim = model_config.v_head_dim_for_layer(layer_idx);
                let expected_shape = (
                    cache_config.num_gpu_blocks,
                    kv_heads,
                    cache_config.block_size,
                    k_head_dim,
                );
                if model_config.kv_cache_layout_for_layer(layer_idx) != KvCacheLayout::FlashInferHnd
                    || kv_heads == 0
                    || q_heads == 0
                    || !q_heads.is_multiple_of(kv_heads)
                    || k_head_dim != 256
                    || v_head_dim != k_head_dim
                    || key_cache.dtype() != DType::F8E4M3
                    || value_cache.dtype() != DType::F8E4M3
                    || key_cache.dims4().ok() != Some(expected_shape)
                    || value_cache.dims4().ok() != Some(expected_shape)
                {
                    return Ok(None);
                }
                crate::flashinfer::fa3_prefill_cache_num_sm(
                    key_cache,
                    value_cache,
                    q_heads,
                    kv_heads,
                    k_head_dim,
                    cache_config.block_size,
                )
            })
            .collect()
    }

    fn calculate_key_block_shape(
        model_config: &dyn ModelConfigLike,
        dtype: DType,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize, usize) {
        let element_size = dtype.size_in_bytes();
        let x = 16 / element_size;
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            model_config.k_head_dim_for_layer(layer_idx) / x,
            block_size,
            x,
        )
    }

    fn calculate_value_block_shape(
        model_config: &dyn ModelConfigLike,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            model_config.v_head_dim_for_layer(layer_idx),
            block_size,
        )
    }

    fn calculate_flashinfer_block_shape(
        model_config: &dyn ModelConfigLike,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            block_size,
            model_config.k_head_dim_for_layer(layer_idx),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::config::ModelConfigMetadata;

    fn model_config(layout: KvCacheLayout) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: 4096,
            num_layers: 2,
            hidden_size: 1024,
            num_kv_heads: 4,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: layout,
        }
    }

    fn session_engine(cache: Vec<KVCache>) -> Result<CacheEngine> {
        let engine = CacheEngine::new(
            &model_config(KvCacheLayout::Standard),
            &CacheConfig {
                block_size: 4,
                num_gpu_blocks: 4,
                cache_type: PagedCacheType::Native,
                kv_cache_group_ids: vec![0],
            },
            DType::F16,
            &Device::Cpu,
            vec![],
        )?;
        *engine.get_kv_cache() = cache;
        Ok(engine)
    }

    fn f16_bits(tensor: &Tensor) -> Result<Vec<u16>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(half::f16::to_bits)
            .collect())
    }

    #[test]
    fn block_import_preserves_aliases_bits_and_validates_every_layer() -> Result<()> {
        let values = [0x8000, 0x7e35, 0x3c00, 0xfc00, 0x1234, 0x0000];
        let tensor = Tensor::from_vec(
            values.map(half::f16::from_bits).to_vec(),
            (3, 2),
            &Device::Cpu,
        )?;
        let engine = session_engine(vec![
            (tensor.copy()?, tensor.copy()?),
            (tensor.copy()?, tensor.copy()?),
        ])?;
        let alias = engine.get_kv_cache()[0].0.clone();
        let snapshot = engine.export_block(1)?;
        alias.slice_set(&Tensor::zeros((3, 2), DType::F16, &Device::Cpu)?, 0, 0)?;
        assert_eq!(f16_bits(&snapshot[0].1)?, values[2..4]);
        let mut invalid = snapshot.clone();
        invalid[1].2 = Tensor::zeros(3, DType::F16, &Device::Cpu)?;
        assert!(engine.import_block(1, &invalid).is_err());
        assert_eq!(f16_bits(&alias)?, vec![0; values.len()]);
        engine.import_block(1, &snapshot)?;
        assert_eq!(f16_bits(&alias)?, vec![0, 0, values[2], values[3], 0, 0]);
        assert!(engine.import_block(1, &snapshot[..1].to_vec()).is_err());
        Ok(())
    }

    #[test]
    fn session_standard_partial_pages_keep_padding_and_other_pages() -> Result<()> {
        let key = Tensor::from_vec(
            (0..32).map(|i| i as f32).collect::<Vec<_>>(),
            (4, 1, 1, 4, 2),
            &Device::Cpu,
        )?;
        let value = Tensor::from_vec(
            (100..132).map(|i| i as f32).collect::<Vec<_>>(),
            (4, 1, 2, 4),
            &Device::Cpu,
        )?;
        let engine = session_engine(vec![(key.clone(), value.clone())])?;
        let plan = KvSessionPlan {
            block_size: 4,
            computed_tokens: 5,
            block_ids: vec![2, 1],
            layers: vec![KvSessionLayerLayout {
                layer: 0,
                layout: KvSessionLayout::Standard,
            }],
        };
        let snapshot = engine.capture_host_session(&plan)?;
        assert_eq!(snapshot.bytes(), 5 * 4 * size_of::<f32>());
        assert_eq!(snapshot.layers[0].pages[1].1.dims(), &[1, 1, 1, 1, 2]);
        key.slice_set(&Tensor::full(-1f32, key.shape(), &Device::Cpu)?, 0, 0)?;
        value.slice_set(&Tensor::full(-1f32, value.shape(), &Device::Cpu)?, 0, 0)?;
        let mut destination = plan.clone();
        destination.block_ids = vec![3, 0];
        engine.restore_host_session_in_place(&destination, &snapshot)?;
        let mut expected_key = vec![-1f32; 32];
        expected_key[24..32].copy_from_slice(&(16..24).map(|i| i as f32).collect::<Vec<_>>());
        expected_key[0..2].copy_from_slice(&[8f32, 9f32]);
        assert_eq!(key.flatten_all()?.to_vec1::<f32>()?, expected_key);
        let mut expected_value = vec![-1f32; 32];
        expected_value[24..32].copy_from_slice(&(116..124).map(|i| i as f32).collect::<Vec<_>>());
        expected_value[0] = 108.;
        expected_value[4] = 112.;
        assert_eq!(value.flatten_all()?.to_vec1::<f32>()?, expected_value);
        Ok(())
    }

    #[test]
    fn session_packed_partial_pages_copy_exact_bytes_without_padding() -> Result<()> {
        let shape = (
            3,
            1,
            super::super::config::INT8_KV_BLOCK_SIZE,
            super::super::config::INT8_KV_ROW_BYTES,
        );
        let count =
            3 * super::super::config::INT8_KV_BLOCK_SIZE * super::super::config::INT8_KV_ROW_BYTES;
        let original = (0..count).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let key = Tensor::from_vec(original.clone(), shape, &Device::Cpu)?;
        let value = key.copy()?;
        let engine = session_engine(vec![(key.clone(), value.clone())])?;
        let plan = KvSessionPlan {
            block_size: super::super::config::INT8_KV_BLOCK_SIZE,
            computed_tokens: 3,
            block_ids: vec![2],
            layers: vec![KvSessionLayerLayout {
                layer: 0,
                layout: KvSessionLayout::I8G64,
            }],
        };
        let snapshot = engine.capture_host_session(&plan)?;
        let width = super::super::config::INT8_KV_ROW_BYTES;
        assert_eq!(snapshot.bytes(), 3 * width * 2);
        key.slice_set(&Tensor::full(255u8, shape, &Device::Cpu)?, 0, 0)?;
        let mut destination = plan.clone();
        destination.block_ids = vec![1];
        engine.restore_host_session_in_place(&destination, &snapshot)?;
        let mut expected = vec![255u8; count];
        expected[plan.block_size * width..plan.block_size * width + 3 * width].copy_from_slice(
            &original[2 * plan.block_size * width..2 * plan.block_size * width + 3 * width],
        );
        assert_eq!(key.flatten_all()?.to_vec1::<u8>()?, expected);
        Ok(())
    }

    #[test]
    fn session_validation_rejects_final_layer_before_writing() -> Result<()> {
        let tensor = Tensor::full(7f32, (3, 1, 4, 2), &Device::Cpu)?;
        let engine = session_engine(vec![
            (tensor.copy()?, tensor.copy()?),
            (tensor.copy()?, tensor.copy()?),
        ])?;
        let plan = KvSessionPlan {
            block_size: 4,
            computed_tokens: 3,
            block_ids: vec![1],
            layers: (0..2)
                .map(|layer| KvSessionLayerLayout {
                    layer,
                    layout: KvSessionLayout::Hnd,
                })
                .collect(),
        };
        let mut snapshot = engine.capture_host_session(&plan)?;
        let alias = engine.get_kv_cache()[0].0.clone();
        alias.slice_set(
            &Tensor::zeros(alias.shape(), DType::F32, &Device::Cpu)?,
            0,
            0,
        )?;
        snapshot.layers[1].pages[0].2 = Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?;
        assert!(engine
            .restore_host_session_in_place(&plan, &snapshot)
            .is_err());
        assert_eq!(alias.flatten_all()?.to_vec1::<f32>()?, vec![0f32; 24]);
        let mut unknown = plan.clone();
        unknown.layers[1].layout = KvSessionLayout::Standard;
        assert!(engine.capture_host_session(&unknown).is_err());
        unknown = plan.clone();
        unknown.block_ids = vec![usize::MAX];
        assert!(engine.capture_host_session(&unknown).is_err());
        unknown = plan;
        unknown.computed_tokens = 5;
        unknown.block_ids = vec![1, 1];
        assert!(engine.capture_host_session(&unknown).is_err());
        Ok(())
    }

    #[test]
    fn i8g64_cache_is_explicit_and_rejects_unsupported_models_and_devices() {
        use crate::paged_attention::HybridPagedKvCacheConfig;
        assert_eq!(
            PagedCacheType::from_str("i8g64").unwrap(),
            PagedCacheType::I8G64
        );
        assert_eq!(PagedCacheType::default(), PagedCacheType::Auto);
        let mut base = model_config(KvCacheLayout::Standard);
        base.k_head_dim = crate::paged_attention::config::INT8_KV_HEAD_DIM;
        base.v_head_dim = base.k_head_dim;
        assert!(PagedCacheType::I8G64
            .validate(DType::F16, &base, &Device::Cpu, &[])
            .unwrap_err()
            .contains("opted-in model"));
        let hybrid =
            HybridPagedKvCacheConfig::new(base, vec![true, false]).with_v100_int8_paged_kv();
        assert_eq!(
            PagedCacheType::I8G64.bytes_per_token(DType::F16, &hybrid),
            2 * hybrid.num_kv_heads() * crate::paged_attention::config::INT8_KV_ROW_BYTES
        );
        assert!(PagedCacheType::I8G64
            .validate(DType::BF16, &hybrid, &Device::Cpu, &[])
            .unwrap_err()
            .contains("f16 activations"));
        assert!(PagedCacheType::I8G64
            .validate(DType::F16, &hybrid, &Device::Cpu, &[])
            .unwrap_err()
            .contains("SM70 CUDA device"));
    }

    #[test]
    fn auto_cache_defaults_to_int8_only_for_opted_in_f16_models() {
        use crate::paged_attention::HybridPagedKvCacheConfig;
        let mut base = model_config(KvCacheLayout::Standard);
        base.k_head_dim = crate::paged_attention::config::INT8_KV_HEAD_DIM;
        base.v_head_dim = base.k_head_dim;
        let supports_only = HybridPagedKvCacheConfig::new(base.clone(), vec![true, false])
            .with_v100_int8_paged_kv();
        let defaults = HybridPagedKvCacheConfig::new(base, vec![true, false])
            .with_v100_int8_paged_kv_default();
        assert!(supports_only.supports_v100_int8_paged_kv());
        assert!(!supports_only.defaults_to_v100_int8_paged_kv());
        assert!(PagedCacheType::Auto.defaults_to_int8(DType::F16, &defaults));
        assert!(!PagedCacheType::Auto.defaults_to_int8(DType::F16, &supports_only));
        assert!(!PagedCacheType::Auto.defaults_to_int8(DType::BF16, &defaults));
        assert!(!PagedCacheType::Auto
            .defaults_to_int8(DType::F16, &model_config(KvCacheLayout::Standard)));
        assert!(!PagedCacheType::Native.defaults_to_int8(DType::F16, &defaults));
        assert!(!PagedCacheType::I8G64.defaults_to_int8(DType::F16, &defaults));
    }

    #[test]
    fn auto_cache_keeps_the_native_dtype_where_int8_cannot_run() {
        use crate::paged_attention::HybridPagedKvCacheConfig;
        let mut base = model_config(KvCacheLayout::Standard);
        base.k_head_dim = crate::paged_attention::config::INT8_KV_HEAD_DIM;
        base.v_head_dim = base.k_head_dim;
        let defaults = HybridPagedKvCacheConfig::new(base, vec![true, false])
            .with_v100_int8_paged_kv_default();
        for requested in [PagedCacheType::Auto, PagedCacheType::Native] {
            assert_eq!(
                requested.resolve_for_model(DType::F16, &defaults, &Device::Cpu, &[]),
                requested
            );
            assert_eq!(requested.to_dtype(DType::F16), DType::F16);
        }
        assert_eq!(
            PagedCacheType::from_str("native").unwrap(),
            PagedCacheType::Native
        );
    }

    #[test]
    fn fp8_cache_rejects_cpu_before_allocation() {
        let err = PagedCacheType::F8E4M3
            .validate(
                DType::BF16,
                &model_config(KvCacheLayout::Standard),
                &Device::Cpu,
                &[],
            )
            .unwrap_err();
        assert!(err.contains("only supported on CUDA or Metal"));
    }

    #[test]
    fn fp8_cache_rejects_mla_before_allocation() {
        let err = PagedCacheType::F8E4M3
            .validate(
                DType::BF16,
                &model_config(KvCacheLayout::Mla {
                    kv_lora_rank: 512,
                    kpe_head_dim: 64,
                }),
                &Device::Cpu,
                &[],
            )
            .unwrap_err();
        assert!(err.contains("not supported for MLA layer 0"));
    }

    #[test]
    fn standard_block_snapshot_round_trips_on_cpu() -> Result<()> {
        let model = model_config(KvCacheLayout::Standard);
        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 2,
            cache_type: PagedCacheType::Auto,
            kv_cache_group_ids: vec![0],
        };
        let engine = CacheEngine::new(
            &model,
            &cache,
            DType::BF16,
            &Device::Cpu,
            vec![None; model.num_layers],
        )?;
        let snapshot = engine.export_block(0)?;
        assert_eq!(snapshot.len(), model.num_layers);
        engine.import_block(1, &snapshot)?;
        let caches = engine.get_kv_cache();
        assert_eq!(caches[0].0.dims()[0], cache.num_gpu_blocks);
        assert_eq!(caches[0].1.dims()[0], cache.num_gpu_blocks);
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn fa3_prefill_coverage_requires_compatible_registered_caches() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut model = model_config(KvCacheLayout::FlashInferHnd);
        model.k_head_dim = 256;
        model.v_head_dim = 256;
        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 2,
            cache_type: PagedCacheType::F8E4M3,
            kv_cache_group_ids: vec![0],
        };
        let engine = CacheEngine::new(
            &model,
            &cache,
            DType::BF16,
            &device,
            vec![None; model.num_layers],
        )?;
        let expected_num_sm = if mistralrs_paged_attn::USE_FA3_FP8_PAGED {
            crate::flashinfer::fa3_device_num_sm(&device)
        } else {
            None
        };
        assert_eq!(
            engine.fa3_prefill_num_sm_by_layer(),
            &[expected_num_sm, expected_num_sm]
        );

        model.v_head_dim = 128;
        let incompatible = CacheEngine::new(
            &model,
            &cache,
            DType::BF16,
            &device,
            vec![None; model.num_layers],
        )?;
        assert_eq!(incompatible.fa3_prefill_num_sm_by_layer(), &[None, None]);
        Ok(())
    }

    #[test]
    fn batched_swapped_blocks_coalesce_runs_and_round_trip() -> Result<()> {
        assert_eq!(
            coalesce_block_runs(&[5, 6, 7, 12, 13, 2, 3, 4, 9]),
            vec![(0, 5, 3), (3, 12, 2), (5, 2, 3), (8, 9, 1)]
        );
        assert!(coalesce_block_runs(&[]).is_empty());

        let k0 = Tensor::from_vec(
            (0..24).map(|i| i as f32).collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let v0 = Tensor::from_vec(
            (100..124).map(|i| i as f32).collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let empty = Tensor::zeros((0, 2, 2), DType::F32, &Device::Cpu)?;
        let k2 = Tensor::from_vec(
            (200..224).map(|i| i as f32).collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let v2 = Tensor::from_vec(
            (300..324).map(|i| i as f32).collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let engine = session_engine(vec![
            (k0.clone(), v0.clone()),
            (empty.clone(), empty),
            (k2.clone(), v2.clone()),
        ])?;

        let swapped = engine.export_blocks_swapped(&[1, 2, 5])?;
        assert_eq!(swapped.num_blocks(), 3);
        assert_eq!(swapped.bytes(), 3 * 2 * 2 * 4 * size_of::<f32>());

        k0.slice_set(&Tensor::zeros(k0.shape(), DType::F32, &Device::Cpu)?, 0, 0)?;
        v0.slice_set(&Tensor::zeros(v0.shape(), DType::F32, &Device::Cpu)?, 0, 0)?;
        k2.slice_set(&Tensor::zeros(k2.shape(), DType::F32, &Device::Cpu)?, 0, 0)?;
        v2.slice_set(&Tensor::zeros(v2.shape(), DType::F32, &Device::Cpu)?, 0, 0)?;

        assert!(engine.import_blocks_swapped(&[4, 3], &swapped).is_err());
        assert!(engine.import_blocks_swapped(&[4, 3, 9], &swapped).is_err());
        assert_eq!(k0.flatten_all()?.to_vec1::<f32>()?, vec![0f32; 24]);

        engine.import_blocks_swapped(&[3, 4, 0], &swapped)?;
        assert_eq!(
            k0.narrow(0, 3, 2)?.flatten_all()?.to_vec1::<f32>()?,
            (4..12).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            k0.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<f32>()?,
            (20..24).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            v2.narrow(0, 3, 2)?.flatten_all()?.to_vec1::<f32>()?,
            (304..312).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            v2.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<f32>()?,
            (320..324).map(|i| i as f32).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn compact_kv_blocks_export_slice_and_import_independently() -> Result<()> {
        let k0 = Tensor::from_vec(
            (0..24u16)
                .map(|i| half::f16::from_f32(f32::from(i) * 0.5))
                .collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let v0 = Tensor::from_vec(
            (100..124u16)
                .map(|i| half::f16::from_f32(f32::from(i)))
                .collect::<Vec<_>>(),
            (6, 2, 2),
            &Device::Cpu,
        )?;
        let empty = Tensor::zeros((0, 2, 2), DType::F16, &Device::Cpu)?;
        let k2 = Tensor::from_vec((0..24u8).collect::<Vec<_>>(), (6, 2, 2), &Device::Cpu)?;
        let v2 = Tensor::from_vec((50..74u8).collect::<Vec<_>>(), (6, 2, 2), &Device::Cpu)?;
        let engine = session_engine(vec![
            (k0.clone(), v0.clone()),
            (empty.clone(), empty),
            (k2.clone(), v2.clone()),
        ])?;

        let exported = engine.export_blocks_compact(&[4, 1, 5])?;
        assert_eq!(exported.len(), 3);
        let expected_block_bytes = 2 * 4 * size_of::<half::f16>() + 2 * 4 * size_of::<u8>();
        assert_eq!(exported[0].bytes(), expected_block_bytes);

        k0.slice_set(&Tensor::zeros(k0.shape(), DType::F16, &Device::Cpu)?, 0, 0)?;
        v0.slice_set(&Tensor::zeros(v0.shape(), DType::F16, &Device::Cpu)?, 0, 0)?;
        k2.slice_set(&Tensor::zeros(k2.shape(), DType::U8, &Device::Cpu)?, 0, 0)?;
        v2.slice_set(&Tensor::zeros(v2.shape(), DType::U8, &Device::Cpu)?, 0, 0)?;

        engine.import_blocks_compact(&[2, 0], &[&exported[2], &exported[1]])?;
        assert_eq!(
            f16_bits(&k0.narrow(0, 2, 1)?)?,
            (20..24u16)
                .map(|i| half::f16::from_f32(f32::from(i) * 0.5).to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            f16_bits(&v0.narrow(0, 0, 1)?)?,
            (104..108u16)
                .map(|i| half::f16::from_f32(f32::from(i)).to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            k2.narrow(0, 2, 1)?.flatten_all()?.to_vec1::<u8>()?,
            (20..24u8).collect::<Vec<_>>()
        );
        assert_eq!(
            v2.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<u8>()?,
            (54..58u8).collect::<Vec<_>>()
        );
        Ok(())
    }
}
