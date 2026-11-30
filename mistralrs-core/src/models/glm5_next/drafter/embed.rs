use std::{collections::HashMap, path::Path, sync::Arc};

use candle_core::{
    cuda_backend::cudarc::driver::{sys, CudaContext},
    safetensors::MmapedSafetensors,
    DType, Device, Result, Tensor,
};
use rayon::prelude::*;
use serde::Deserialize;

use crate::cuda::qwen4_exp::dev_ptr;

use super::{config::VOCAB, HIDDEN, MASK_TOKEN};

const INDEX_FILE: &str = "model.safetensors.index.json";
const EMBED_NAMES: [&str; 2] = [
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
];
const ROW_BYTES: usize = HIDDEN * std::mem::size_of::<half::f16>();
const BF16_ROW_BYTES: usize = HIDDEN * std::mem::size_of::<half::bf16>();

#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
}

/// The target's f16 embedding table in page-locked host memory; rows reach the device by async copies, so the
/// 1.27 GB table takes no device memory.
pub(super) struct PinnedTable {
    host: *mut half::f16,
    context: Arc<CudaContext>,
    device: Device,
    /// f32 `[1, HIDDEN]`: the mask row is all fp16 subnormals, so it stays exact in fp32
    mask: Tensor,
}

// Safety: the table is written once during load and only read afterwards; freed once on drop with its context bound.
unsafe impl Send for PinnedTable {}
unsafe impl Sync for PinnedTable {}

impl Drop for PinnedTable {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Safety: allocated by cuMemHostAlloc in `load` and not freed elsewhere.
        let _ = unsafe { sys::cuMemFreeHost(self.host.cast()) };
    }
}

fn bf16_at(bytes: &[u8], i: usize) -> half::bf16 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

fn find_embedding(checkpoint: &Path) -> Result<(std::path::PathBuf, &'static str)> {
    let index: Index = serde_json::from_str(&std::fs::read_to_string(checkpoint.join(INDEX_FILE))?)
        .map_err(candle_core::Error::wrap)?;
    for name in EMBED_NAMES {
        if let Some(file) = index.weight_map.get(name) {
            return Ok((checkpoint.join(file), name));
        }
    }
    candle_core::bail!(
        "no embedding table ({EMBED_NAMES:?}) in {}",
        checkpoint.display()
    )
}

impl PinnedTable {
    pub fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        let (file, name) = find_embedding(checkpoint)?;
        // Safety: the checkpoint is read only and not modified while mapped.
        let st = unsafe { MmapedSafetensors::new(&file)? };
        let view = st.get(name)?;
        if DType::try_from(view.dtype())? != DType::BF16 || view.shape() != [VOCAB, HIDDEN] {
            candle_core::bail!(
                "embedding {name} is {:?} {:?}, expected BF16 [{VOCAB}, {HIDDEN}]",
                view.dtype(),
                view.shape()
            );
        }
        let bytes = view.data();
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut host = std::ptr::null_mut();
        // Safety: a fresh allocation, owned by the returned value.
        unsafe { sys::cuMemHostAlloc(&mut host, VOCAB * ROW_BYTES, 0) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        let host = host.cast::<half::f16>();
        let mask: Vec<f32> = (0..HIDDEN)
            .map(|c| bf16_at(bytes, MASK_TOKEN as usize * HIDDEN + c).to_f32())
            .collect();
        let this = Self {
            host,
            context,
            device: device.clone(),
            mask: Tensor::from_vec(mask, (1, HIDDEN), device)?,
        };
        // Safety: `host` holds VOCAB * HIDDEN halves and nothing else refers to it yet.
        let table = unsafe { std::slice::from_raw_parts_mut(this.host, VOCAB * HIDDEN) };
        crate::v100::load_pool::load_pool()?.install(|| {
            table
                .par_chunks_mut(HIDDEN)
                .zip(bytes.par_chunks(BF16_ROW_BYTES))
                .for_each(|(dst, src)| {
                    for (c, d) in dst.iter_mut().enumerate() {
                        *d = half::f16::from_f32(bf16_at(src, c).to_f32());
                    }
                });
        });
        Ok(this)
    }

    /// f16 `[ids.len(), HIDDEN]` on the device, copied from the pinned rows on the device's stream.
    pub fn rows(&self, ids: &[u32]) -> Result<Tensor> {
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= VOCAB) {
            candle_core::bail!("token id {bad} is outside the vocabulary of {VOCAB}");
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        // Safety: every row is written by the copies below before any reader on the same stream.
        let out = unsafe { Tensor::empty((ids.len(), HIDDEN), DType::F16, &self.device)? };
        let base = dev_ptr(&out)?;
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream();
        for (i, &id) in ids.iter().enumerate() {
            // Safety: source and destination rows lie inside their allocations; the source is page-locked.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    base + (i * ROW_BYTES) as u64,
                    self.host.add(id as usize * HIDDEN).cast(),
                    ROW_BYTES,
                    stream,
                )
            }
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(out)
    }

    pub fn mask(&self) -> &Tensor {
        &self.mask
    }
}
