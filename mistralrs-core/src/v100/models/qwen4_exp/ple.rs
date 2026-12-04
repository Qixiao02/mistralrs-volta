#![allow(clippy::cast_possible_truncation)]

use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use mistralrs_quant::{
    safetensors::MmapedSafetensors, GgufArchive, QuantMethod, ReplicatedLayer, ShardedVarBuilder,
};

use super::config::{PleConfig, TextConfig};
use super::hyper::grouped_rms_norm;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const LAYER_SEED_PRIME: u64 = 10007;
const GATE_MAGNITUDE_FLOOR: f64 = 1e-6;
const TABLE_SHARD_PREFIX: &str = "shard_";
const GGUF_TABLE_NAME: &str = "per_layer_token_embd.weight";
const GGML_TYPE_IQ4_NL: u32 = 20;
#[cfg(feature = "v100")]
const GGML_TYPE_Q4_0: u32 = 2;
#[cfg(feature = "v100")]
const Q4_0_ZERO: f32 = 8.0;
const IQ4_NL_BLOCK: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
#[cfg(feature = "cuda")]
const RESIDENT_GROUP: usize = 32;
#[cfg(feature = "cuda")]
const RESIDENT_RESERVE_BYTES: usize = 2 << 30;
#[cfg(feature = "cuda")]
const RESIDENT_BITS: [usize; 2] = [8, 4];
#[cfg(feature = "cuda")]
const PLANNED_RESIDENT_BITS: usize = 4;
#[cfg(feature = "cuda")]
const RESIDENT_COPY_ROWS: usize = 1 << 20;
#[cfg(feature = "v100")]
const FP8_TABLE_DTYPE: &str = "float8_e4m3fn";
#[cfg(feature = "v100")]
const TABLE_SCALE_NAME: &str = "weight_scale";
// "1" page-locks the FP8 shards inside the checkpoint's own file mapping instead of copying them.
#[cfg(feature = "v100")]
const PLE_MAP_ENV: &str = "MISTRALRS_V100_PLE_MAP";
// A pinned GGUF table is cut into this many row ranges per rank, dealt round-robin, so a rank's copy and page faults
// spread over the loading workers.
#[cfg(feature = "v100")]
const GGUF_PIN_SHARDS_PER_RANK: usize = 16;

#[cfg(feature = "cuda")]
fn resident_bytes(rows: usize, head_dim: usize, bits: usize) -> usize {
    rows * (head_dim * bits / 8 + head_dim / RESIDENT_GROUP * 2)
}

fn fp8_ple_in_quant_config(
    quantization_config: Option<&mistralrs_quant::QuantizedConfig>,
    ple_layer_idx: usize,
) -> bool {
    let Some(quant) = quantization_config else {
        return false;
    };
    let prefix =
        format!("model.language_model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding");
    quant.resolve_fp8(&prefix).ok().flatten().is_some()
}

/// Whether a table is handled as V100 FP8 PLE (sharded in host-pinned UVA or device HBM2), so the
/// device map plans no unsharded Q4 device bytes for it.
pub(crate) fn table_in_host_memory(
    dtype: Option<&str>,
    quantization_config: Option<&mistralrs_quant::QuantizedConfig>,
    ple_layer_idx: usize,
) -> bool {
    crate::v100::enabled()
        && (dtype == Some(FP8_TABLE_DTYPE)
            || fp8_ple_in_quant_config(quantization_config, ple_layer_idx))
}

fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Hash constants of one PLE module; matches `Qwen4ExpTextNGramEmbedding`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PleHash {
    pub multipliers: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub heads_per_ngram: usize,
    pub eos: u32,
}

impl PleHash {
    pub(super) fn new(cfg: &TextConfig, ple: &PleConfig, ple_layer_index: u64) -> Self {
        if let Some(hash) = &cfg.ple_hash {
            return Self {
                multipliers: hash.layer_multipliers.clone(),
                vocab_sizes: hash.head_vocab_sizes.clone(),
                offsets: hash.head_offsets.clone(),
                heads_per_ngram: ple.heads_per_ngram,
                eos: ple.eos_token_id,
            };
        }
        let max_long = (1u64 << 63) - 1;
        let multiplier_max = max_long / (cfg.vocab_size as u64).max(1);
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = cfg
            .seed
            .wrapping_add(LAYER_SEED_PRIME.wrapping_mul(ple_layer_index));
        let multipliers = (0..ple.ngram_size as u64)
            .map(|index| {
                let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
                2 * (splitmix64(value) % half_bound) + 1
            })
            .collect();
        let num_heads = ple.num_heads();
        let mut vocab_sizes = Vec::with_capacity(num_heads);
        let mut offsets = Vec::with_capacity(num_heads);
        let mut total = 0u64;
        for head in 0..num_heads {
            let global = ple_layer_index as usize * num_heads + head;
            let size = nth_prime_after(cfg.ngram_vocab_size_base - 1, global + 1);
            vocab_sizes.push(size);
            offsets.push(total);
            total += size;
        }
        Self {
            multipliers,
            vocab_sizes,
            offsets,
            heads_per_ngram: ple.heads_per_ngram,
            eos: ple.eos_token_id,
        }
    }

    pub(super) fn num_heads(&self) -> usize {
        self.vocab_sizes.len()
    }

    /// Table rows of `tokens[local]`; `history` precedes `tokens`, oldest first, `None` for no token.
    pub(super) fn rows(
        &self,
        tokens: &[u32],
        local: usize,
        history: &[Option<u32>],
        out: &mut [u64],
    ) {
        let ngram = self.multipliers.len();
        let mut ctx = vec![self.eos as u64; ngram];
        ctx[0] = tokens[local] as u64;
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
            let tok = if local >= s {
                Some(tokens[local - s])
            } else {
                let back = s - local;
                history.len().checked_sub(back).and_then(|idx| history[idx])
            };
            cut = cut || tok.is_none_or(|tok| tok == self.eos);
            *slot = if cut {
                self.eos as u64
            } else {
                tok.unwrap() as u64
            };
        }
        for n in 2..=ngram {
            let mixed = ctx[..n]
                .iter()
                .zip(&self.multipliers)
                .fold(0u64, |mixed, (tok, mult)| mixed ^ tok.wrapping_mul(*mult));
            let base = (n - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                out[h] = mixed % self.vocab_sizes[h] + self.offsets[h];
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn ffi(&self) -> Result<crate::cuda::qwen4_exp::Q4PleHashParams> {
        use crate::cuda::qwen4_exp::{PLE_MAX_HEADS, PLE_MAX_NGRAM};
        if self.multipliers.len() > PLE_MAX_NGRAM || self.num_heads() > PLE_MAX_HEADS {
            candle_core::bail!("PLE n-gram configuration exceeds the CUDA kernel limits");
        }
        let mut params = crate::cuda::qwen4_exp::Q4PleHashParams {
            multipliers: [0; PLE_MAX_NGRAM],
            vocab_sizes: [1; PLE_MAX_HEADS],
            offsets: [0; PLE_MAX_HEADS],
            ngram_size: self.multipliers.len() as i32,
            heads_per_ngram: self.heads_per_ngram as i32,
            num_heads: self.num_heads() as i32,
            eos: self.eos,
        };
        params.multipliers[..self.multipliers.len()].copy_from_slice(&self.multipliers);
        params.vocab_sizes[..self.num_heads()].copy_from_slice(&self.vocab_sizes);
        params.offsets[..self.num_heads()].copy_from_slice(&self.offsets);
        Ok(params)
    }
}

/// Where the hashed n-gram table lives; it is never loaded as a weight tensor.
enum TableSource {
    /// bf16/f16 row shards in the safetensors memory map.
    Shards {
        raw: Arc<MmapedSafetensors>,
        names: Vec<String>,
        starts: Vec<usize>,
        dtype: DType,
    },
    /// Deferred FP8 row shards materialized into device HBM2 or host-pinned UVA after all layers load.
    #[cfg(feature = "v100")]
    Fp8Shards {
        raw: Arc<MmapedSafetensors>,
        names: Vec<String>,
        starts: Vec<usize>,
        scale: f32,
    },
    /// One tensor in the GGUF memory map; `load_gguf` admits only IQ4_NL, which llama.cpp emits.
    Gguf {
        archive: Arc<GgufArchive>,
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        rows: usize,
        // Q4_0 tables (same 18-byte block layout as IQ4_NL) from quantizers that do not special-case it
        #[cfg(feature = "v100")]
        q4_0: bool,
    },
}

struct PleTable {
    source: TableSource,
    head_dim: usize,
    #[cfg(feature = "cuda")]
    device_index: Option<(Tensor, Tensor)>,
    #[cfg(feature = "cuda")]
    resident: Option<ResidentTable>,
    #[cfg(feature = "v100")]
    pinned: Option<PinnedTable>,
}

/// This rank's share of the table in pinned host memory, which the GPU gathers over UVA (`device_index` points at it).
#[cfg(feature = "v100")]
struct PinnedTable {
    shards: crate::v100::ple_fp8::PinnedPleShards,
    rows: PinnedRows,
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
enum PinnedRows {
    Fp8 { scale: f32 },
    Gguf(crate::v100::ple_fp8::Q4Codebook),
}

/// Device copy of the table in a gather-kernel format so decode never faults on host pages.
#[cfg(feature = "cuda")]
struct ResidentTable {
    data: Tensor,
    scales: Option<Tensor>,
    format: crate::cuda::qwen4_exp::PleTableFormat,
}

fn iq4_nl_row_bytes(head_dim: usize) -> usize {
    head_dim / IQ4_NL_BLOCK * IQ4_NL_BLOCK_BYTES
}

/// ggml `dequantize_row_q4_0` for one row: the IQ4_NL block layout with linear `q - 8` codes.
#[cfg(feature = "v100")]
fn dequantize_q4_0_row(src: &[u8], out: &mut [f32]) {
    let (blocks, _) = src.as_chunks::<IQ4_NL_BLOCK_BYTES>();
    let (dsts, _) = out.as_chunks_mut::<IQ4_NL_BLOCK>();
    for (block, dst) in blocks.iter().zip(dsts) {
        let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        let (lo, hi) = dst.split_at_mut(IQ4_NL_BLOCK / 2);
        for (j, &byte) in block[2..].iter().enumerate() {
            lo[j] = d * (f32::from(byte & 0xf) - Q4_0_ZERO);
            hi[j] = d * (f32::from(byte >> 4) - Q4_0_ZERO);
        }
    }
}

/// ggml `dequantize_row_iq4_nl` for one row.
fn dequantize_iq4_nl_row(src: &[u8], out: &mut [f32]) {
    let (blocks, _) = src.as_chunks::<IQ4_NL_BLOCK_BYTES>();
    let (dsts, _) = out.as_chunks_mut::<IQ4_NL_BLOCK>();
    for (block, dst) in blocks.iter().zip(dsts) {
        let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        let (lo, hi) = dst.split_at_mut(IQ4_NL_BLOCK / 2);
        for (j, &byte) in block[2..].iter().enumerate() {
            lo[j] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte & 0xf)]);
            hi[j] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
        }
    }
}

impl PleTable {
    fn load(vb: &ShardedVarBuilder, head_dim: usize, device: &Device) -> Result<Self> {
        if let Some(archive) = vb.raw_gguf() {
            return Self::load_gguf(archive, head_dim);
        }
        let raw = vb.raw_safetensors().ok_or_else(|| {
            candle_core::Error::msg(
                "Qwen4-Exp PLE requires memory-mapped safetensors or GGUF weights (unset MISTRALRS_NO_MMAP)",
            )
        })?;
        let prefix = vb.prefix();
        #[cfg(feature = "v100")]
        if let Some(table) = Self::load_fp8_metadata(&raw, &prefix, head_dim, device)? {
            return Ok(table);
        }
        let mut names = Vec::new();
        let mut starts = Vec::new();
        let mut rows = 0usize;
        let mut dtype = None;
        loop {
            let name = format!("{prefix}.{TABLE_SHARD_PREFIX}{}.weight", names.len());
            let Ok(view) = raw.get(&name) else {
                break;
            };
            let shape = view.shape();
            if shape.len() != 2 || shape[1] != head_dim {
                candle_core::bail!(
                    "PLE table shard {name} has shape {shape:?}, expected [_, {head_dim}]"
                );
            }
            let shard_dtype: DType = view.dtype().try_into()?;
            if !matches!(shard_dtype, DType::BF16 | DType::F16) {
                candle_core::bail!("PLE table shard {name} has unsupported dtype {shard_dtype:?}");
            }
            if dtype.is_some_and(|dtype| dtype != shard_dtype) {
                candle_core::bail!("PLE table shards mix dtypes");
            }
            dtype = Some(shard_dtype);
            starts.push(rows);
            rows += shape[0];
            names.push(name);
        }
        let dtype = dtype.ok_or_else(|| {
            candle_core::Error::msg(format!(
                "Qwen4-Exp PLE table `{prefix}.{TABLE_SHARD_PREFIX}N.weight` not found"
            ))
        })?;
        tracing::debug!(
            shards = names.len(),
            rows,
            "Qwen4-Exp PLE n-gram table is memory-mapped"
        );
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut table = Self {
            source: TableSource::Shards {
                raw,
                names,
                starts,
                dtype,
            },
            head_dim,
            #[cfg(feature = "cuda")]
            device_index: None,
            #[cfg(feature = "cuda")]
            resident: None,
            #[cfg(feature = "v100")]
            pinned: None,
        };
        #[cfg(feature = "cuda")]
        if device.is_cuda() && device_reads_pageable_memory(device)? {
            let TableSource::Shards {
                raw, names, starts, ..
            } = &table.source
            else {
                unreachable!()
            };
            let ptrs = names
                .iter()
                .map(|name| Ok(raw.get(name)?.data().as_ptr() as i64))
                .collect::<Result<Vec<_>>>()?;
            let starts = starts.iter().map(|s| *s as i64).collect::<Vec<_>>();
            let n = ptrs.len();
            table.device_index = Some((
                Tensor::from_vec(ptrs, n, device)?,
                Tensor::from_vec(starts, n, device)?,
            ));
            tracing::debug!("Qwen4-Exp PLE rows can be gathered through pageable memory access");
        }
        #[cfg(not(feature = "cuda"))]
        let _ = device;
        Ok(table)
    }

    fn load_gguf(archive: Arc<GgufArchive>, head_dim: usize) -> Result<Self> {
        let info = archive.tensor_info(GGUF_TABLE_NAME)?;
        #[cfg(feature = "v100")]
        let q4_0 = info.dtype().raw() == GGML_TYPE_Q4_0;
        #[cfg(not(feature = "v100"))]
        let q4_0 = false;
        if info.dtype().raw() != GGML_TYPE_IQ4_NL && !q4_0 {
            candle_core::bail!(
                "Qwen4-Exp GGUF n-gram table `{GGUF_TABLE_NAME}` is {}, only IQ4_NL is supported",
                info.dtype().name()
            );
        }
        let rows = match info.shape() {
            &[rows, dim] if dim == head_dim && head_dim.is_multiple_of(IQ4_NL_BLOCK) => rows,
            shape => candle_core::bail!(
                "Qwen4-Exp GGUF n-gram table has shape {shape:?}, expected [_, {head_dim}]"
            ),
        };
        tracing::debug!(
            rows,
            "Qwen4-Exp PLE n-gram table is memory-mapped from GGUF"
        );
        Ok(Self {
            source: TableSource::Gguf {
                archive,
                rows,
                #[cfg(feature = "v100")]
                q4_0,
            },
            head_dim,
            #[cfg(feature = "cuda")]
            device_index: None,
            #[cfg(feature = "cuda")]
            resident: None,
            #[cfg(feature = "v100")]
            pinned: None,
        })
    }

    /// Validates FP8 shard metadata and scale; placement (device HBM2 vs host-pinned UVA) runs in
    /// `make_resident` once all layers are loaded so free VRAM reflects the true post-load budget.
    #[cfg(feature = "v100")]
    fn load_fp8_metadata(
        raw: &Arc<MmapedSafetensors>,
        prefix: &str,
        head_dim: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let shard_name = |i: usize| format!("{prefix}.{TABLE_SHARD_PREFIX}{i}.weight");
        let Ok(first) = raw.get(&shard_name(0)) else {
            return Ok(None);
        };
        if DType::try_from(first.dtype())? != DType::F8E4M3 {
            return Ok(None);
        }
        if !device.is_cuda() {
            candle_core::bail!("Qwen4-Exp FP8 PLE tables need a CUDA device");
        }
        if !head_dim.is_multiple_of(crate::v100::ple_fp8::ROW_BYTE_MULTIPLE) {
            candle_core::bail!("Qwen4-Exp FP8 PLE rows of {head_dim} bytes are not word aligned");
        }
        let mut names = Vec::new();
        let mut starts = Vec::new();
        let mut rows = 0usize;
        while let Ok(view) = raw.get(&shard_name(names.len())) {
            let name = shard_name(names.len());
            if DType::try_from(view.dtype())? != DType::F8E4M3
                || view.shape().len() != 2
                || view.shape()[1] != head_dim
            {
                candle_core::bail!(
                    "PLE table shard {name} is {:?} {:?}, expected F8E4M3 [_, {head_dim}]",
                    view.dtype(),
                    view.shape()
                );
            }
            starts.push(rows);
            rows += view.shape()[0];
            names.push(name);
        }
        let scale = raw
            .load(
                &format!("{prefix}.{TABLE_SCALE_NAME}"),
                &Device::Cpu,
                Some(DType::F32),
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let &[scale] = scale.as_slice() else {
            candle_core::bail!("Qwen4-Exp FP8 PLE table needs one per-tensor scale");
        };
        Ok(Some(Self {
            source: TableSource::Fp8Shards {
                raw: raw.clone(),
                names,
                starts,
                scale,
            },
            head_dim,
            device_index: None,
            resident: None,
            pinned: None,
        }))
    }

    #[cfg(feature = "v100")]
    fn materialize_fp8(
        &mut self,
        device: &Device,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<()> {
        let (raw, names, starts, scale) = match &self.source {
            TableSource::Fp8Shards {
                raw,
                names,
                starts,
                scale,
            } => (raw.clone(), names.clone(), starts.clone(), *scale),
            _ => candle_core::bail!("Qwen4-Exp PLE table is not an FP8 table"),
        };
        let views = names
            .iter()
            .map(|name| raw.get(name))
            .collect::<Result<Vec<_>>>()?;
        let data = views.iter().map(|view| view.data()).collect::<Vec<_>>();
        let rows = self.total_rows()?;
        let holding = crate::v100::ple_fp8::ShardHolding::for_rank(data.len(), comm);
        let held_indices = holding.held().to_vec();
        let local_bytes = holding.local_bytes(&data);
        let available = crate::MemoryUsage.query(device)?.available();
        let mode = crate::v100::ple_fp8::PleResidentMode::from_env();
        let upload_to_vram = mode.should_upload_to_vram(local_bytes, available);
        let start = std::time::Instant::now();
        let (shards, ptrs) = if upload_to_vram {
            let result = crate::v100::ple_fp8::PinnedPleShards::new_device(&data, device, holding)?;
            for &i in &held_indices {
                evict_page_cache(data[i]);
            }
            tracing::info!(
                shards = names.len(),
                local_shards = held_indices.len(),
                rows,
                local_mib = local_bytes >> 20,
                available_mib = available >> 20,
                mode = ?mode,
                elapsed_ms = start.elapsed().as_millis(),
                "[v100] Qwen4-Exp FP8 PLE local shards resident in device HBM2"
            );
            result
        } else {
            let in_place = std::env::var(PLE_MAP_ENV).as_deref() == Ok("1");
            let result = if in_place {
                crate::v100::ple_fp8::PinnedPleShards::register_in_place(
                    &data,
                    raw.clone(),
                    device,
                    holding,
                )?
            } else {
                crate::v100::ple_fp8::PinnedPleShards::new(&data, device, holding)?
            };
            tracing::info!(
                shards = names.len(),
                local_shards = held_indices.len(),
                rows,
                size_gb = (rows * self.head_dim) >> 30,
                local_mib = local_bytes >> 20,
                available_mib = available >> 20,
                mode = ?mode,
                in_place,
                elapsed_s = start.elapsed().as_secs(),
                "[v100] Qwen4-Exp FP8 PLE table pinned in host memory"
            );
            result
        };
        let n = ptrs.len();
        let starts_i64 = starts.iter().map(|s| *s as i64).collect::<Vec<_>>();
        self.device_index = Some((
            Tensor::from_vec(ptrs, n, device)?,
            Tensor::from_vec(starts_i64, n, device)?,
        ));
        self.pinned = Some(PinnedTable {
            shards,
            rows: PinnedRows::Fp8 { scale },
        });
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn gguf_q4_0(&self) -> bool {
        matches!(self.source, TableSource::Gguf { q4_0: true, .. })
    }

    #[cfg(feature = "v100")]
    fn gather_pinned(&self, rows: &Tensor) -> Result<Tensor> {
        let (Some(pinned), Some((ptrs, starts))) = (&self.pinned, &self.device_index) else {
            candle_core::bail!("Qwen4-Exp PLE table is not pinned in host memory");
        };
        let gathered = match pinned.rows {
            PinnedRows::Fp8 { scale } => {
                crate::v100::ple_fp8::gather_fp8(rows, ptrs, starts, self.head_dim, scale)?
            }
            PinnedRows::Gguf(codebook) => {
                crate::v100::ple_fp8::gather_q4(rows, ptrs, starts, self.head_dim, codebook)?
            }
        };
        pinned.shards.reduce(gathered)
    }

    /// Element dtype of the rows `device_index` points at.
    #[cfg(feature = "cuda")]
    fn shard_dtype(&self) -> DType {
        match &self.source {
            TableSource::Shards { dtype, .. } => *dtype,
            #[cfg(feature = "v100")]
            TableSource::Fp8Shards { .. } => DType::F8E4M3,
            TableSource::Gguf { .. } => DType::U8,
        }
    }

    fn total_rows(&self) -> Result<usize> {
        match &self.source {
            TableSource::Shards {
                raw, names, starts, ..
            } => {
                let last = names.len() - 1;
                Ok(starts[last] + raw.get(&names[last])?.shape()[0])
            }
            #[cfg(feature = "v100")]
            TableSource::Fp8Shards {
                raw, names, starts, ..
            } => {
                let last = names.len() - 1;
                Ok(starts[last] + raw.get(&names[last])?.shape()[0])
            }
            TableSource::Gguf { rows, .. } => Ok(*rows),
        }
    }

    #[cfg(feature = "cuda")]
    fn fallback_path(&self) -> &'static str {
        if self.device_index.is_some() {
            "the GPU reads rows from the memory map (slow)"
        } else {
            "rows are gathered on the host every step (slow)"
        }
    }

    /// Move the whole table into device memory when it fits beside a working reserve: GGUF IQ4_NL rows
    /// are copied as is, safetensors rows are quantized to 8 or 4 bits. A GGUF table that does not fit, or is
    /// Q4_0 (which the resident kernel does not decode), is pinned in host memory instead.
    #[cfg(feature = "cuda")]
    fn make_resident(
        &mut self,
        device: &Device,
        #[cfg(feature = "v100")] comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        if self.pinned.is_some() {
            return Ok(());
        }
        #[cfg(feature = "v100")]
        if matches!(self.source, TableSource::Fp8Shards { .. }) {
            return self.materialize_fp8(device, comm);
        }
        #[cfg(feature = "v100")]
        if self.gguf_q4_0() {
            return self.pin_gguf(device, comm);
        }
        if !self.head_dim.is_multiple_of(RESIDENT_GROUP) {
            tracing::warn!(
                head_dim = self.head_dim,
                "Qwen4-Exp PLE table rows are not a multiple of {RESIDENT_GROUP}, so it stays out of device memory; {}",
                self.fallback_path()
            );
            return Ok(());
        }
        let rows = self.total_rows()?;
        let available = crate::MemoryUsage.query(device)?.available();
        let footprint = |bits: usize| resident_bytes(rows, self.head_dim, bits);
        let Some(bits) = RESIDENT_BITS
            .into_iter()
            .filter(|bits| {
                *bits == PLANNED_RESIDENT_BITS || matches!(self.source, TableSource::Shards { .. })
            })
            .find(|bits| footprint(*bits) + RESIDENT_RESERVE_BYTES <= available)
        else {
            #[cfg(feature = "v100")]
            if matches!(self.source, TableSource::Gguf { .. }) {
                return self.pin_gguf(device, comm);
            }
            tracing::warn!(
                available_gb = available >> 30,
                needed_gb = (footprint(PLANNED_RESIDENT_BITS) + RESIDENT_RESERVE_BYTES) >> 30,
                "Qwen4-Exp PLE table does not fit in device memory; {}",
                self.fallback_path()
            );
            return Ok(());
        };
        let start = std::time::Instant::now();
        let resident = match &self.source {
            TableSource::Gguf { archive, .. } => self.copy_iq4_nl(archive, rows, device)?,
            #[cfg(feature = "v100")]
            TableSource::Fp8Shards { .. } => unreachable!("handled by materialize_fp8"),
            TableSource::Shards {
                raw,
                names,
                starts,
                dtype,
            } => self.quantize_shards(QuantizeShards {
                raw,
                names,
                starts,
                dtype: *dtype,
                rows,
                bits,
                device,
            })?,
        };
        tracing::info!(
            format = ?resident.format,
            size_gb = footprint(bits) >> 30,
            elapsed_s = start.elapsed().as_secs(),
            "Qwen4-Exp PLE table resident in device memory"
        );
        self.resident = Some(resident);
        Ok(())
    }

    /// Page-locks this rank's row ranges of a GGUF table for the UVA gather, in place in the file mapping with
    /// `MISTRALRS_V100_PLE_MAP=1` and copied otherwise; the other ranks' rows gather as zeros and one all-reduce
    /// sums them, so the ranks lock one copy of the table between them.
    #[cfg(feature = "v100")]
    fn pin_gguf(&mut self, device: &Device, comm: &Arc<mistralrs_quant::Comm>) -> Result<()> {
        let (archive, rows, q4_0) = match &self.source {
            TableSource::Gguf {
                archive,
                rows,
                q4_0,
            } => (archive.clone(), *rows, *q4_0),
            TableSource::Shards { .. } | TableSource::Fp8Shards { .. } => {
                candle_core::bail!("Qwen4-Exp PLE table is not a GGUF table")
            }
        };
        let row_bytes = iq4_nl_row_bytes(self.head_dim);
        let bytes = archive.tensor_data(GGUF_TABLE_NAME)?.bytes();
        let world = comm.world_size();
        let n_shards = world * GGUF_PIN_SHARDS_PER_RANK;
        let starts = (0..n_shards)
            .map(|shard| rows * shard / n_shards)
            .collect::<Vec<_>>();
        let shards = starts
            .iter()
            .zip(starts.iter().skip(1).chain([&rows]))
            .map(|(&lo, &hi)| &bytes[lo * row_bytes..hi * row_bytes])
            .collect::<Vec<_>>();
        let holding = crate::v100::ple_fp8::ShardHolding::for_rank(shards.len(), comm);
        let in_place = std::env::var(PLE_MAP_ENV).as_deref() == Ok("1");
        let start = std::time::Instant::now();
        let (pinned, ptrs) = if in_place {
            crate::v100::ple_fp8::PinnedPleShards::register_in_place(
                &shards,
                archive.clone(),
                device,
                holding,
            )?
        } else {
            crate::v100::ple_fp8::PinnedPleShards::new(&shards, device, holding)?
        };
        tracing::info!(
            rows,
            ranks = world,
            share_gb = (rows / world * row_bytes) >> 30,
            in_place,
            elapsed_s = start.elapsed().as_secs(),
            "[v100] Qwen4-Exp GGUF PLE table pinned in host memory"
        );
        let n = ptrs.len();
        let starts = starts.into_iter().map(|s| s as i64).collect::<Vec<_>>();
        self.device_index = Some((
            Tensor::from_vec(ptrs, n, device)?,
            Tensor::from_vec(starts, n, device)?,
        ));
        self.pinned = Some(PinnedTable {
            shards: pinned,
            rows: PinnedRows::Gguf(if q4_0 {
                crate::v100::ple_fp8::Q4Codebook::Q4_0
            } else {
                crate::v100::ple_fp8::Q4Codebook::Iq4Nl
            }),
        });
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn copy_iq4_nl(
        &self,
        archive: &GgufArchive,
        rows: usize,
        device: &Device,
    ) -> Result<ResidentTable> {
        let row_bytes = iq4_nl_row_bytes(self.head_dim);
        let bytes = archive.tensor_data(GGUF_TABLE_NAME)?.bytes();
        let data = unsafe { Tensor::empty((rows, row_bytes), DType::U8, device)? };
        for (chunk, src) in bytes.chunks(RESIDENT_COPY_ROWS * row_bytes).enumerate() {
            data.slice_set(
                &Tensor::from_slice(src, (src.len() / row_bytes, row_bytes), device)?,
                0,
                chunk * RESIDENT_COPY_ROWS,
            )?;
            evict_page_cache(src);
        }
        Ok(ResidentTable {
            data,
            scales: None,
            format: crate::cuda::qwen4_exp::PleTableFormat::Iq4Nl,
        })
    }

    #[cfg(feature = "cuda")]
    fn quantize_shards(&self, args: QuantizeShards<'_>) -> Result<ResidentTable> {
        use rayon::prelude::*;
        let QuantizeShards {
            raw,
            names,
            starts,
            dtype,
            rows,
            bits,
            device,
        } = args;
        let groups = self.head_dim / RESIDENT_GROUP;
        let row_bytes = self.head_dim * bits / 8;
        let data = unsafe { Tensor::empty((rows, row_bytes), DType::U8, device)? };
        let scales = unsafe { Tensor::empty((rows, groups), DType::F16, device)? };
        let head_dim = self.head_dim;
        let decode = match dtype {
            DType::F16 => |b: [u8; 2]| half::f16::from_le_bytes(b).to_f32(),
            _ => |b: [u8; 2]| half::bf16::from_le_bytes(b).to_f32(),
        };
        for (shard, name) in names.iter().enumerate() {
            let view = raw.get(name)?;
            let shard_rows = view.shape()[0];
            let src = view.data();
            let mut q = vec![0u8; shard_rows * row_bytes];
            let mut sc = vec![half::f16::ZERO; shard_rows * groups];
            q.par_chunks_mut(row_bytes)
                .zip(sc.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(row, (q_row, sc_row))| {
                    let base = row * head_dim * 2;
                    let value = |i: usize| decode([src[base + 2 * i], src[base + 2 * i + 1]]);
                    let q_max = if bits == 8 { 127.0 } else { 7.0 };
                    for (g, scale) in sc_row.iter_mut().enumerate() {
                        let range = g * RESIDENT_GROUP..(g + 1) * RESIDENT_GROUP;
                        let amax = range.clone().map(|i| value(i).abs()).fold(0f32, f32::max);
                        let s = half::f16::from_f32(amax / q_max);
                        *scale = s;
                        let inv = if s.to_f32() > 0.0 {
                            1.0 / s.to_f32()
                        } else {
                            0.0
                        };
                        for i in range {
                            let v = (value(i) * inv).round().clamp(-q_max, q_max) as i32;
                            if bits == 8 {
                                q_row[i] = v as i8 as u8;
                            } else {
                                q_row[i / 2] |= ((v + 8) as u8) << (4 * (i % 2));
                            }
                        }
                    }
                });
            let start_row = starts[shard];
            data.slice_set(
                &Tensor::from_vec(q, (shard_rows, row_bytes), device)?,
                0,
                start_row,
            )?;
            scales.slice_set(
                &Tensor::from_vec(sc, (shard_rows, groups), device)?,
                0,
                start_row,
            )?;
            evict_page_cache(src);
        }
        Ok(ResidentTable {
            data,
            scales: Some(scales),
            format: if bits == 8 {
                crate::cuda::qwen4_exp::PleTableFormat::Q8
            } else {
                crate::cuda::qwen4_exp::PleTableFormat::Q4
            },
        })
    }

    /// Host gather of `rows` into a `[rows.len(), head_dim]` tensor on `device`.
    fn gather_host(&self, rows: &[u64], device: &Device) -> Result<Tensor> {
        let outside = |row: u64| {
            candle_core::Error::msg(format!("PLE row {row} is outside the n-gram table"))
        };
        match &self.source {
            TableSource::Shards {
                raw,
                names,
                starts,
                dtype,
            } => {
                let row_bytes = self.head_dim * dtype.size_in_bytes();
                let mut data = vec![0u8; rows.len() * row_bytes];
                for (dst, &row) in data.chunks_exact_mut(row_bytes).zip(rows) {
                    let idx = row as usize;
                    let shard = starts.partition_point(|start| *start <= idx) - 1;
                    let view = raw.get(&names[shard])?;
                    let offset = (idx - starts[shard]) * row_bytes;
                    let src = view
                        .data()
                        .get(offset..offset + row_bytes)
                        .ok_or_else(|| outside(row))?;
                    dst.copy_from_slice(src);
                }
                Tensor::from_raw_buffer(&data, *dtype, &[rows.len(), self.head_dim], &Device::Cpu)?
                    .to_device(device)
            }
            #[cfg(feature = "v100")]
            TableSource::Fp8Shards { .. } => {
                candle_core::bail!("Qwen4-Exp FP8 PLE table requires device or pinned gather")
            }
            TableSource::Gguf { archive, .. } => {
                let row_bytes = iq4_nl_row_bytes(self.head_dim);
                let bytes = archive.tensor_data(GGUF_TABLE_NAME)?.bytes();
                let mut out = vec![0f32; rows.len() * self.head_dim];
                for (dst, &row) in out.chunks_exact_mut(self.head_dim).zip(rows) {
                    let offset = row as usize * row_bytes;
                    let src = bytes
                        .get(offset..offset + row_bytes)
                        .ok_or_else(|| outside(row))?;
                    #[cfg(feature = "v100")]
                    if self.gguf_q4_0() {
                        dequantize_q4_0_row(src, dst);
                        continue;
                    }
                    dequantize_iq4_nl_row(src, dst);
                }
                Tensor::from_vec(out, (rows.len(), self.head_dim), device)
            }
        }
    }
}

#[cfg(feature = "cuda")]
struct QuantizeShards<'a> {
    raw: &'a MmapedSafetensors,
    names: &'a [String],
    starts: &'a [usize],
    dtype: DType,
    rows: usize,
    bits: usize,
    device: &'a Device,
}

/// Drop the page cache behind a mapped range; on unified memory the allocator can't reclaim it.
#[cfg(feature = "cuda")]
fn evict_page_cache(data: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize;
        let start = data.as_ptr() as usize / page * page;
        let len = data.as_ptr() as usize + data.len() - start;
        unsafe {
            libc::madvise(start as *mut libc::c_void, len, libc::MADV_PAGEOUT);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = data;
}

#[cfg(feature = "cuda")]
fn device_reads_pageable_memory(device: &Device) -> Result<bool> {
    use candle_core::cuda::cudarc::driver::{result, sys};
    let ordinal = device.as_cuda_device()?.cuda_stream().context().ordinal();
    let dev = result::device::get(ordinal as i32).map_err(candle_core::Error::wrap)?;
    let supported = unsafe {
        result::device::get_attribute(
            dev,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
        )
    }
    .map_err(candle_core::Error::wrap)?;
    Ok(supported == 1)
}

const PLE_RING_LEN: usize = 32;
const PLE_RING_MASK: usize = PLE_RING_LEN - 1;
pub(super) const PLE_META_STRIDE: usize = PLE_RING_LEN + 1;
pub(super) const PLE_CONV_RING_WIDTH: usize = PLE_RING_LEN;
#[cfg(feature = "v100")]
const PLE_TP_SHARD_ENV: &str = "MISTRALRS_V100_PLE_TP";
#[cfg(all(feature = "v100", feature = "nccl"))]
const PLE_P2P_GATHER_ENV: &str = "MISTRALRS_V100_PLE_P2P";
#[cfg(feature = "v100")]
const PLE_PREFETCH_ENV: &str = "MISTRALRS_V100_PLE_PREFETCH";
#[cfg(feature = "v100")]
const PLE_FUSED_MAX_QLEN: usize = 16;

#[cfg(feature = "v100")]
fn ple_prefetch_enabled() -> bool {
    std::env::var(PLE_PREFETCH_ENV).as_deref() != Ok("0")
}

#[cfg(feature = "v100")]
struct PlePrefetchStream {
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
    stream: candle_core::cuda_backend::cudarc::driver::sys::CUstream,
    fork_evt: candle_core::cuda_backend::cudarc::driver::sys::CUevent,
    done_evt: candle_core::cuda_backend::cudarc::driver::sys::CUevent,
}

#[cfg(feature = "v100")]
unsafe impl Send for PlePrefetchStream {}
#[cfg(feature = "v100")]
unsafe impl Sync for PlePrefetchStream {}

#[cfg(feature = "v100")]
impl PlePrefetchStream {
    fn new(device: &Device) -> Result<Self> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut stream = std::ptr::null_mut();
        let mut fork_evt = std::ptr::null_mut();
        let mut done_evt = std::ptr::null_mut();
        unsafe {
            sys::cuStreamCreate(
                &mut stream,
                sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            let evt_flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
            if let Err(e) = sys::cuEventCreate(&mut fork_evt, evt_flags).result() {
                let _ = sys::cuStreamDestroy_v2(stream);
                return Err(candle_core::Error::wrap(e));
            }
            if let Err(e) = sys::cuEventCreate(&mut done_evt, evt_flags).result() {
                let _ = sys::cuEventDestroy_v2(fork_evt);
                let _ = sys::cuStreamDestroy_v2(stream);
                return Err(candle_core::Error::wrap(e));
            }
        }
        Ok(Self {
            context,
            stream,
            fork_evt,
            done_evt,
        })
    }
}

#[cfg(feature = "v100")]
impl Drop for PlePrefetchStream {
    fn drop(&mut self) {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if self.context.bind_to_thread().is_err() {
            return;
        }
        unsafe {
            let _ = sys::cuEventDestroy_v2(self.done_evt);
            let _ = sys::cuEventDestroy_v2(self.fork_evt);
            let _ = sys::cuStreamDestroy_v2(self.stream);
        }
    }
}

#[cfg(feature = "v100")]
pub(super) struct PrefetchedPle {
    rows: Tensor,
    gathered: Tensor,
    main_stream: candle_core::cuda_backend::cudarc::driver::sys::CUstream,
    done_evt: candle_core::cuda_backend::cudarc::driver::sys::CUevent,
    joined: bool,
}

#[cfg(feature = "v100")]
impl PrefetchedPle {
    fn join(&mut self) -> Result<()> {
        if !self.joined {
            use candle_core::cuda_backend::cudarc::driver::sys;
            unsafe { sys::cuStreamWaitEvent(self.main_stream, self.done_evt, 0) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            self.joined = true;
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
impl Drop for PrefetchedPle {
    fn drop(&mut self) {
        if !self.joined {
            use candle_core::cuda_backend::cudarc::driver::sys;
            let _ = unsafe { sys::cuStreamWaitEvent(self.main_stream, self.done_evt, 0) };
            self.joined = true;
        }
    }
}

pub(super) struct PleState<'a> {
    pub conv: &'a Tensor,
    pub history: &'a Tensor,
    pub slots: &'a Tensor,
}

pub(super) struct PleBatch<'a> {
    pub seqs: &'a [(usize, usize)],
    pub is_verify: bool,
    #[cfg(feature = "cuda")]
    pub layout: Option<&'a crate::cuda::qwen4_exp::TokenLayout>,
}

#[cfg(feature = "v100")]
struct ShardedPleProjections {
    key_proj: Arc<dyn QuantMethod>,
    value_proj: Arc<dyn QuantMethod>,
    kv_merged: Option<crate::ops::MergedDenseProjection>,
    hidden_local: usize,
    col_offset: usize,
    world_size: usize,
    stats_reduce: Option<mistralrs_quant::SumAllReduce>,
    delta_gather: Option<mistralrs_quant::distributed::AllGather>,
    delta_peers: Option<mistralrs_quant::V100GatherPeers>,
}

#[cfg(feature = "v100")]
struct PleCollectives {
    stats_reduce: Option<mistralrs_quant::SumAllReduce>,
    delta_gather: Option<mistralrs_quant::distributed::AllGather>,
    delta_peers: Option<mistralrs_quant::V100GatherPeers>,
}

#[cfg(feature = "v100")]
impl PleCollectives {
    fn for_world(comm: &Arc<mistralrs_quant::Comm>, eff_world: usize) -> Self {
        if eff_world <= 1 {
            return Self {
                stats_reduce: None,
                delta_gather: None,
                delta_peers: None,
            };
        }
        #[cfg(feature = "nccl")]
        let delta_peers = (std::env::var(PLE_P2P_GATHER_ENV).as_deref() != Ok("0"))
            .then(|| comm.v100_gather_peers())
            .flatten();
        #[cfg(not(feature = "nccl"))]
        let delta_peers = None;
        Self {
            stats_reduce: Some(mistralrs_quant::SumAllReduce::new(comm)),
            delta_gather: Some(mistralrs_quant::distributed::AllGather::new(comm, 0)),
            delta_peers,
        }
    }
}

#[cfg(feature = "v100")]
fn load_sharded_ple_projections(
    cfg: &TextConfig,
    ple: &PleConfig,
    vb: &ShardedVarBuilder,
    comm: &Arc<mistralrs_quant::Comm>,
) -> Result<Option<ShardedPleProjections>> {
    if !crate::v100::enabled() {
        return Ok(None);
    }
    let world_size = comm.world_size();
    let rank = comm.rank();
    let want_tp = world_size > 1
        && cfg.hidden_size.is_multiple_of(world_size)
        && std::env::var(PLE_TP_SHARD_ENV).as_deref() != Ok("0")
        && vb.lora_registry().is_none()
        && mistralrs_quant::get_immediate_isq().is_none();
    let (hidden_local, col_offset, eff_world) = if want_tp {
        (
            cfg.hidden_size / world_size,
            rank * (cfg.hidden_size / world_size),
            world_size,
        )
    } else {
        (cfg.hidden_size, 0, 1)
    };
    let key_vb = vb.pp("key_proj");
    let val_vb = vb.pp("value_proj");
    let key_ranges = (0..cfg.hc_count)
        .map(|c| {
            let start = c * cfg.hidden_size + col_offset;
            start..start + hidden_local
        })
        .collect::<Vec<_>>();
    let val_range = col_offset..col_offset + hidden_local;

    if let Some(source) = vb.weight_source() {
        let device = mistralrs_quant::weight_source_load_device(vb);
        if let (Some(key_proj), Some(value_proj)) = (
            source.load_linear_ranges(&key_vb.prefix(), &device, 0, &key_ranges)?,
            source.load_linear_ranges(
                &val_vb.prefix(),
                &device,
                0,
                std::slice::from_ref(&val_range),
            )?,
        ) {
            let coll = PleCollectives::for_world(comm, eff_world);
            return Ok(Some(ShardedPleProjections {
                key_proj,
                value_proj,
                kv_merged: None,
                hidden_local,
                col_offset,
                world_size: eff_world,
                stats_reduce: coll.stats_reduce,
                delta_gather: coll.delta_gather,
                delta_peers: coll.delta_peers,
            }));
        }
    }

    let unquant = |sub: &ShardedVarBuilder| -> Result<bool> {
        cfg.quantization_config.as_ref().map_or(Ok(true), |q| {
            Ok(q.resolve_checkpoint(&sub.prefix())?.is_none())
        })
    };
    if unquant(&key_vb)?
        && unquant(&val_vb)?
        && key_vb.contains_tensor("weight")
        && val_vb.contains_tensor("weight")
    {
        let key_parts = key_ranges
            .iter()
            .map(|r| {
                key_vb.get_with_hints(
                    (cfg.hc_hidden_size(), ple.embed_dim),
                    "weight",
                    mistralrs_quant::Shard::Offset {
                        dim: 0,
                        offset: r.start,
                        len: r.len(),
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let key_w = Tensor::cat(&key_parts, 0)?;
        let val_w = val_vb.get_with_hints(
            (cfg.hidden_size, ple.embed_dim),
            "weight",
            mistralrs_quant::Shard::Offset {
                dim: 0,
                offset: val_range.start,
                len: val_range.len(),
            },
        )?;
        let merged = crate::ops::MergedDenseProjection::from_weight(
            Tensor::cat(&[&key_w, &val_w], 0)?,
            vec![cfg.hc_count * hidden_local, hidden_local],
        )?;
        let coll = PleCollectives::for_world(comm, eff_world);
        return Ok(Some(ShardedPleProjections {
            key_proj: merged.constituent(0),
            value_proj: merged.constituent(1),
            kv_merged: Some(merged),
            hidden_local,
            col_offset,
            world_size: eff_world,
            stats_reduce: coll.stats_reduce,
            delta_gather: coll.delta_gather,
            delta_peers: coll.delta_peers,
        }));
    }
    Ok(None)
}

pub(super) struct PleLayer {
    table: PleTable,
    overlay: Option<crate::v100::ple_overlay::PleOverlay>,
    hash: PleHash,
    #[cfg(feature = "cuda")]
    hash_ffi: crate::cuda::qwen4_exp::Q4PleHashParams,
    key_proj: Arc<dyn QuantMethod>,
    value_proj: Arc<dyn QuantMethod>,
    #[cfg(feature = "v100")]
    kv_merged: Option<crate::ops::MergedDenseProjection>,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv_weight: Tensor,
    cfg: PleConfig,
    hc: usize,
    hidden: usize,
    hidden_local: usize,
    col_offset: usize,
    #[cfg(feature = "v100")]
    world_size: usize,
    #[cfg(feature = "v100")]
    stats_reduce: Option<mistralrs_quant::SumAllReduce>,
    #[cfg(feature = "v100")]
    delta_gather: Option<mistralrs_quant::distributed::AllGather>,
    #[cfg(feature = "v100")]
    delta_peers: Option<mistralrs_quant::V100GatherPeers>,
    #[cfg(feature = "v100")]
    prefetch: std::sync::OnceLock<PlePrefetchStream>,
    eps: f64,
}

impl PleLayer {
    pub(super) fn load(
        cfg: &TextConfig,
        ple: &PleConfig,
        vb: ShardedVarBuilder,
        #[cfg(feature = "v100")] comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        let hc_hidden = cfg.hc_hidden_size();
        let device = vb.device().clone();
        let hash = PleHash::new(cfg, ple, 0);
        let table_vb = vb.pp("ple_embedding").pp("ngram_embedding");
        let table = PleTable::load(&table_vb, ple.head_dim(), &device)?;
        let overlay = crate::v100::ple_overlay::PleOverlay::from_env(
            ple.head_dim(),
            table.total_rows()?,
            &device,
        )?;
        match &table.source {
            TableSource::Shards { raw, .. } => {
                verify_hash_buffers(raw, &vb.pp("ple_embedding").prefix(), &hash)?;
            }
            #[cfg(feature = "v100")]
            TableSource::Fp8Shards { raw, .. } => {
                verify_hash_buffers(raw, &vb.pp("ple_embedding").prefix(), &hash)?;
            }
            TableSource::Gguf { .. } => {}
        }
        // Keep the 47.7 GiB FP8 hash table sharded across all 8 ranks, while sharding key/value projections
        // intra-island under HTP8 so PLE stats reduce and residual push-gather stay 100% NVLink2 P2P.
        #[cfg(feature = "v100")]
        let proj_comm = if super::config::hierarchical_tp8_enabled()
            && comm.world_size() == super::config::HTP8_WORLD
        {
            comm.split_island(&device)?
                .unwrap_or_else(|| Arc::clone(comm))
        } else {
            Arc::clone(comm)
        };
        #[cfg(feature = "v100")]
        let sharded = load_sharded_ple_projections(cfg, ple, &vb, &proj_comm)?;
        #[cfg(feature = "v100")]
        let (
            key_proj,
            value_proj,
            kv_merged,
            hidden_local,
            col_offset,
            world_size,
            stats_reduce,
            delta_gather,
            delta_peers,
        ) = match sharded {
            Some(s) => (
                s.key_proj,
                s.value_proj,
                s.kv_merged,
                s.hidden_local,
                s.col_offset,
                s.world_size,
                s.stats_reduce,
                s.delta_gather,
                s.delta_peers,
            ),
            None => (
                ReplicatedLayer::new(
                    ple.embed_dim,
                    hc_hidden,
                    &cfg.quantization_config,
                    false,
                    vb.pp("key_proj"),
                )?,
                ReplicatedLayer::new(
                    ple.embed_dim,
                    cfg.hidden_size,
                    &cfg.quantization_config,
                    false,
                    vb.pp("value_proj"),
                )?,
                None,
                cfg.hidden_size,
                0,
                1,
                None,
                None,
                None,
            ),
        };
        #[cfg(not(feature = "v100"))]
        let (key_proj, value_proj, hidden_local, col_offset) = (
            ReplicatedLayer::new(
                ple.embed_dim,
                hc_hidden,
                &cfg.quantization_config,
                false,
                vb.pp("key_proj"),
            )?,
            ReplicatedLayer::new(
                ple.embed_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("value_proj"),
            )?,
            cfg.hidden_size,
            0usize,
        );

        let slice_hc = |t: Tensor| -> Result<Tensor> {
            if hidden_local == cfg.hidden_size {
                return t.contiguous();
            }
            let tail = t.dims()[1..].to_vec();
            let mut reshaped = vec![cfg.hc_count, cfg.hidden_size];
            reshaped.extend_from_slice(&tail);
            let mut out_shape = vec![cfg.hc_count * hidden_local];
            out_shape.extend_from_slice(&tail);
            t.reshape(reshaped)?
                .narrow(1, col_offset, hidden_local)?
                .reshape(out_shape)?
                .contiguous()
        };
        let norm = |name: &str| -> Result<Tensor> {
            slice_hc((vb.pp(name).get(hc_hidden, "weight")?.to_dtype(DType::F32)? + 1.0)?)
        };
        let conv_weight = slice_hc(
            vb.pp("conv1d")
                .get((hc_hidden, 1, ple.conv_kernel_size), "weight")?
                .squeeze(1)?,
        )?;
        Ok(Self {
            #[cfg(feature = "cuda")]
            hash_ffi: hash.ffi()?,
            table,
            overlay,
            hash,
            key_proj,
            value_proj,
            #[cfg(feature = "v100")]
            kv_merged,
            norm_key: norm("norm_key")?,
            norm_query: norm("norm_query")?,
            norm_conv: norm("norm_conv")?,
            conv_weight,
            cfg: ple.clone(),
            hc: cfg.hc_count,
            hidden: cfg.hidden_size,
            hidden_local,
            col_offset,
            #[cfg(feature = "v100")]
            world_size,
            #[cfg(feature = "v100")]
            stats_reduce,
            #[cfg(feature = "v100")]
            delta_gather,
            #[cfg(feature = "v100")]
            delta_peers,
            #[cfg(feature = "v100")]
            prefetch: std::sync::OnceLock::new(),
            eps: cfg.rms_norm_eps,
        })
    }

    pub(super) fn local_conv_channels(&self) -> usize {
        self.hc * self.hidden_local
    }

    #[cfg(feature = "cuda")]
    pub(super) fn gathers_on_device(&self) -> bool {
        self.table.resident.is_some() || self.table.device_index.is_some()
    }

    pub(super) fn make_table_resident(
        &mut self,
        device: &Device,
        #[cfg(feature = "v100")] comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            return self.table.make_resident(
                device,
                #[cfg(feature = "v100")]
                comm,
            );
        }
        #[cfg(feature = "v100")]
        let _ = comm;
        let _ = device;
        tracing::info!("Qwen4-Exp PLE rows are gathered from the memory-mapped table on the host");
        Ok(())
    }

    fn project_kv(&self, emb: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "v100")]
        if let Some(merged) = &self.kv_merged {
            let [k, v]: [Tensor; 2] = merged
                .forward(emb)?
                .try_into()
                .map_err(|_| candle_core::Error::msg("PLE merged KV returned wrong part count"))?;
            return Ok((k, v));
        }
        Ok((self.key_proj.forward(emb)?, self.value_proj.forward(emb)?))
    }

    #[cfg(feature = "v100")]
    pub(super) fn start_prefetch(
        &self,
        tokens: &Tensor,
        state: &PleState<'_>,
        batch: &PleBatch<'_>,
        device: &Device,
    ) -> Result<Option<PrefetchedPle>> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if !ple_prefetch_enabled() || !device.is_cuda() {
            return Ok(None);
        }
        let Some(layout) = batch.layout else {
            return Ok(None);
        };
        let (Some(pinned), Some((ptrs, starts))) = (&self.table.pinned, &self.table.device_index)
        else {
            return Ok(None);
        };
        let PinnedRows::Fp8 { scale } = pinned.rows else {
            return Ok(None);
        };
        if !ptrs.device().same_device(device) || !state.history.device().same_device(device) {
            return Ok(None);
        }
        let pf = match self.prefetch.get() {
            Some(pf) => pf,
            None => {
                let created = PlePrefetchStream::new(device)?;
                let _ = self.prefetch.set(created);
                self.prefetch.get().expect("just set")
            }
        };
        let tokens = if matches!(tokens.dtype(), DType::U32 | DType::I32) {
            tokens.contiguous()?
        } else {
            tokens.to_dtype(DType::U32)?.contiguous()?
        };
        let slots = if matches!(state.slots.dtype(), DType::U32 | DType::I32) {
            state.slots.contiguous()?
        } else {
            state.slots.to_dtype(DType::U32)?.contiguous()?
        };
        let num_heads = self.hash_ffi.num_heads as usize;
        // Allocate outputs on the main stream before forking so stream capture stays allocation-free on pf.stream.
        let (rows, gathered) = unsafe {
            (
                Tensor::empty((layout.n_tokens, num_heads), DType::I64, device)?,
                Tensor::empty(
                    (layout.n_tokens, num_heads * self.table.head_dim),
                    DType::F16,
                    device,
                )?,
            )
        };
        let main_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        unsafe {
            sys::cuEventRecord(pf.fork_evt, main_stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuStreamWaitEvent(pf.stream, pf.fork_evt, 0)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        crate::v100::qwen4_spec::ple_hash_ring_into_on_stream(
            crate::v100::qwen4_spec::PleHashRingArgs {
                tokens: &tokens,
                layout,
                hist_meta: state.history,
                slots: &slots,
                params: &self.hash_ffi,
                context_len: self.cfg.context_len(),
                is_verify: batch.is_verify,
            },
            &rows,
            pf.stream as i64,
        )?;
        crate::v100::ple_fp8::gather_fp8_into_on_stream(
            &rows,
            ptrs,
            starts,
            self.table.head_dim,
            scale,
            &gathered,
            pf.stream as i64,
        )?;
        unsafe {
            sys::cuEventRecord(pf.done_evt, pf.stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        Ok(Some(PrefetchedPle {
            rows,
            gathered,
            main_stream,
            done_evt: pf.done_evt,
            joined: false,
        }))
    }

    pub(super) fn forward(
        &self,
        hidden_states: &Tensor,
        tokens: &Tensor,
        state: &PleState<'_>,
        batch: &PleBatch<'_>,
        #[cfg(feature = "v100")] mut prefetched: Option<PrefetchedPle>,
    ) -> Result<Tensor> {
        let dims = hidden_states.dims().to_vec();
        let width = dims[dims.len() - 1];
        let flat = hidden_states.reshape(((), width))?;
        let n_tokens = flat.dim(0)?;
        #[cfg(feature = "v100")]
        if flat.device().is_cuda() {
            if let Some(layout) = batch.layout {
                let emb = if let Some(pf) = prefetched.as_mut() {
                    pf.join()?;
                    let pinned = self.table.pinned.as_ref().expect("prefetched pinned PLE");
                    let emb = pinned
                        .shards
                        .reduce(pf.gathered.clone())?
                        .to_dtype(flat.dtype())?;
                    match &self.overlay {
                        Some(overlay) => overlay.apply(&pf.rows, &emb)?,
                        None => emb,
                    }
                } else if self.gathers_on_device() {
                    let rows = crate::v100::qwen4_spec::ple_hash_ring(
                        crate::v100::qwen4_spec::PleHashRingArgs {
                            tokens,
                            layout,
                            hist_meta: state.history,
                            slots: state.slots,
                            params: &self.hash_ffi,
                            context_len: self.cfg.context_len(),
                            is_verify: batch.is_verify,
                        },
                    )?;
                    let emb = match (&self.table.resident, &self.table.device_index) {
                        (Some(resident), _) => crate::cuda::qwen4_exp::ple_gather_quant(
                            &rows,
                            &resident.data,
                            resident.scales.as_ref(),
                            self.table.head_dim,
                            resident.format,
                        )?,
                        (None, _) if self.table.pinned.is_some() => {
                            self.table.gather_pinned(&rows)?
                        }
                        (None, Some((ptrs, starts))) => crate::cuda::qwen4_exp::ple_gather(
                            &rows,
                            ptrs,
                            starts,
                            self.table.head_dim,
                            self.table.shard_dtype(),
                        )?,
                        (None, None) => unreachable!("checked by gathers_on_device"),
                    }
                    .to_dtype(flat.dtype())?;
                    match &self.overlay {
                        Some(overlay) => overlay.apply(&rows, &emb)?,
                        None => emb,
                    }
                } else {
                    self.host_embeddings_ring(
                        tokens,
                        state,
                        batch.seqs,
                        n_tokens,
                        flat.dtype(),
                        batch.is_verify,
                    )?
                };
                let (key_local, value_local) = self.project_kv(&emb)?;
                let stats = crate::v100::qwen4_spec::ple_gate_stats(
                    crate::v100::qwen4_spec::PleGateStatsArgs {
                        key_local: &key_local,
                        hidden_states: &flat,
                        value_local: &value_local,
                        w_key_local: &self.norm_key,
                        w_query_local: &self.norm_query,
                        hc: self.hc,
                        hidden_total: self.hidden,
                        hidden_local: self.hidden_local,
                        col_offset: self.col_offset,
                    },
                )?;
                let stats = match &self.stats_reduce {
                    Some(ar) => ar.sum_all_reduce(&stats)?,
                    None => stats,
                };
                let inline_residual = self.delta_gather.is_none();
                let rectangular_short = layout.tok_seq.is_none()
                    && layout.seq_len.is_none()
                    && layout.q_len > 0
                    && layout.q_len <= PLE_FUSED_MAX_QLEN
                    && layout.n_seqs * layout.q_len == n_tokens;
                let local_out = if rectangular_short {
                    crate::v100::qwen4_spec::ple_fused_gate_conv_ring(
                        crate::v100::qwen4_spec::PleFusedRingArgs {
                            stats: &stats,
                            value_local: &value_local,
                            residual: &flat,
                            w_conv_local: &self.norm_conv,
                            conv_weight_local: &self.conv_weight,
                            conv_ring: state.conv,
                            hist_meta: state.history,
                            slots: state.slots,
                            n_seqs: layout.n_seqs,
                            q_len: layout.q_len,
                            hc: self.hc,
                            hidden_total: self.hidden,
                            hidden_local: self.hidden_local,
                            kernel_size: self.cfg.conv_kernel_size,
                            dilation: self.cfg.conv_dilation(),
                            eps: self.eps,
                            add_residual_inline: inline_residual,
                            advance_head: !batch.is_verify,
                        },
                    )?
                } else {
                    crate::v100::qwen4_spec::ple_prefill_gate_conv_ring(
                        crate::v100::qwen4_spec::PlePrefillRingArgs {
                            stats: &stats,
                            value_local: &value_local,
                            residual: &flat,
                            w_conv_local: &self.norm_conv,
                            conv_weight_local: &self.conv_weight,
                            conv_ring: state.conv,
                            hist_meta: state.history,
                            slots: state.slots,
                            layout,
                            hc: self.hc,
                            hidden_total: self.hidden,
                            hidden_local: self.hidden_local,
                            kernel_size: self.cfg.conv_kernel_size,
                            dilation: self.cfg.conv_dilation(),
                            state_len: self.cfg.conv_state_len(),
                            eps: self.eps,
                            add_residual_inline: inline_residual,
                        },
                    )?
                };
                let out = match &self.delta_gather {
                    Some(gather) => {
                        let p2p_out = match &self.delta_peers {
                            Some(peers) => crate::v100::hc_mix::ple_push_gather_add_residual(
                                &flat,
                                &local_out,
                                self.hc,
                                self.hidden_local,
                                peers,
                            )?,
                            None => None,
                        };
                        match p2p_out {
                            Some(out) => out,
                            None => {
                                let gathered = gather.all_gather(&local_out)?;
                                crate::v100::qwen4_spec::ple_scatter_add_residual(
                                    crate::v100::qwen4_spec::PleScatterAddArgs {
                                        residual: &flat,
                                        gathered_deltas: &gathered,
                                        world_size: self.world_size,
                                        hc: self.hc,
                                        hidden_local: self.hidden_local,
                                    },
                                )?
                            }
                        }
                    }
                    None => local_out,
                };
                return out.reshape(dims);
            }
        }
        let emb = self.host_embeddings_ring(
            tokens,
            state,
            batch.seqs,
            n_tokens,
            flat.dtype(),
            batch.is_verify,
        )?;
        let (gated, normed) = self.gate_host(&emb.to_dtype(flat.dtype())?, &flat)?;
        let out =
            self.conv_host_ring(&flat, &gated, &normed, state, batch.seqs, batch.is_verify)?;
        out.reshape(dims)
    }

    fn gate_host(&self, emb: &Tensor, flat: &Tensor) -> Result<(Tensor, Tensor)> {
        let (key, value) = self.project_kv(emb)?;
        let n = flat.dim(0)?;
        let key = grouped_rms_norm(&key, &self.norm_key, self.hc, self.eps)?
            .to_dtype(DType::F32)?
            .reshape((n, self.hc, self.hidden_local))?;
        let query = grouped_rms_norm(flat, &self.norm_query, self.hc, self.eps)?
            .to_dtype(DType::F32)?
            .reshape((n, self.hc, self.hidden_local))?;
        let gate = ((key * query)?.sum_keepdim(D::Minus1)? / (self.hidden as f64).sqrt())?;
        let magnitude = gate.abs()?.maximum(GATE_MAGNITUDE_FLOOR)?.sqrt()?;
        let gate = candle_nn::ops::sigmoid(&(magnitude * gate.sign()?)?)?;
        let gated = gate
            .broadcast_mul(&value.to_dtype(DType::F32)?.unsqueeze(1)?)?
            .reshape((n, self.hc * self.hidden_local))?
            .to_dtype(flat.dtype())?;
        let normed = grouped_rms_norm(&gated, &self.norm_conv, self.hc, self.eps)?;
        Ok((gated, normed))
    }

    fn host_embeddings_ring(
        &self,
        tokens: &Tensor,
        state: &PleState<'_>,
        seqs: &[(usize, usize)],
        n_tokens: usize,
        dtype: DType,
        is_verify: bool,
    ) -> Result<Tensor> {
        let tokens = tokens
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;
        let slots = state
            .slots
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;
        let history = state.history.to_device(&Device::Cpu)?;
        let heads = self.hash.num_heads();
        let context = self.cfg.context_len();
        let mut rows = vec![self.hash.offsets[0]; n_tokens * heads];
        let mut updated_meta = Vec::with_capacity(seqs.len());
        for (seq, &(start, len)) in seqs.iter().enumerate() {
            let slot = slots[seq] as usize;
            let mut meta = history.i(slot)?.to_vec1::<f32>()?;
            let head = (meta[PLE_RING_LEN] as usize) & PLE_RING_MASK;
            let hist = (1..=context)
                .rev()
                .map(|d| {
                    let v = meta[(head + PLE_RING_LEN - d) & PLE_RING_MASK];
                    (v > 0.0).then(|| v as u32 - 1)
                })
                .collect::<Vec<_>>();
            let seq_tokens = &tokens[start..start + len];
            for local in 0..len {
                let t = start + local;
                self.hash.rows(
                    seq_tokens,
                    local,
                    &hist,
                    &mut rows[t * heads..(t + 1) * heads],
                );
            }
            if is_verify {
                for (q, &tok) in seq_tokens.iter().take(PLE_RING_LEN).enumerate() {
                    meta[(head + q) & PLE_RING_MASK] = tok as f32 + 1.0;
                }
            } else {
                let next_head = (head + len) & PLE_RING_MASK;
                for d in 1..=PLE_RING_LEN.min(len) {
                    meta[(next_head + PLE_RING_LEN - d) & PLE_RING_MASK] =
                        seq_tokens[len - d] as f32 + 1.0;
                }
            }
            updated_meta.push((slot, meta));
        }
        for (slot, meta) in updated_meta {
            let row = Tensor::from_vec(meta, (1, PLE_META_STRIDE), state.history.device())?;
            state.history.slice_set(&row, 0, slot)?;
        }
        let emb = self
            .table
            .gather_host(&rows, state.conv.device())?
            .to_dtype(dtype)?;
        let emb = match &self.overlay {
            Some(overlay) => {
                let row_ids = Tensor::from_vec(
                    rows.iter().map(|&row| row as i64).collect::<Vec<_>>(),
                    rows.len(),
                    state.conv.device(),
                )?;
                overlay.apply(&row_ids, &emb)?
            }
            None => emb,
        };
        emb.reshape((n_tokens, heads * self.table.head_dim))
    }

    fn conv_host_ring(
        &self,
        flat: &Tensor,
        gated: &Tensor,
        normed: &Tensor,
        state: &PleState<'_>,
        seqs: &[(usize, usize)],
        is_verify: bool,
    ) -> Result<Tensor> {
        let slots = state
            .slots
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;
        let history_cpu = state.history.to_device(&Device::Cpu)?;
        let kernel = self.cfg.conv_kernel_size;
        let dilation = self.cfg.conv_dilation();
        let state_len = self.cfg.conv_state_len();
        let weight = self.conv_weight.to_dtype(DType::F32)?;
        let mut conv_out = Vec::with_capacity(seqs.len());
        for (seq, &(start, len)) in seqs.iter().enumerate() {
            let slot = slots[seq] as usize;
            let mut meta = history_cpu.i(slot)?.to_vec1::<f32>()?;
            let head = (meta[PLE_RING_LEN] as usize) & PLE_RING_MASK;
            let ring_slot = state.conv.i(slot)?.to_dtype(DType::F32)?;
            let prior_cols = (1..=state_len)
                .rev()
                .map(|d| ring_slot.i((.., (head + PLE_RING_LEN - d) & PLE_RING_MASK)))
                .collect::<Result<Vec<_>>>()?;
            let history = Tensor::stack(&prior_cols, 0)?;
            let x = normed.narrow(0, start, len)?.to_dtype(DType::F32)?;
            let padded = Tensor::cat(&[&history, &x], 0)?;
            let mut acc = Tensor::zeros(x.shape(), DType::F32, x.device())?;
            for k in 0..kernel {
                let offset = state_len - (kernel - 1 - k) * dilation;
                let tap = padded.narrow(0, offset, len)?;
                acc = (acc + tap.broadcast_mul(&weight.i((.., k))?.unsqueeze(0)?)?)?;
            }
            conv_out.push(candle_nn::ops::silu(&acc)?);
            let mut ring_cols = (0..PLE_RING_LEN)
                .map(|r| state.conv.i((slot, .., r)))
                .collect::<Result<Vec<_>>>()?;
            if is_verify {
                for q in 0..len.min(PLE_RING_LEN) {
                    ring_cols[(head + q) & PLE_RING_MASK] =
                        normed.i(start + q)?.to_dtype(state.conv.dtype())?;
                }
            } else {
                let next_head = (head + len) & PLE_RING_MASK;
                for d in 1..=PLE_RING_LEN.min(len) {
                    ring_cols[(next_head + PLE_RING_LEN - d) & PLE_RING_MASK] =
                        normed.i(start + len - d)?.to_dtype(state.conv.dtype())?;
                }
                meta[PLE_RING_LEN] = next_head as f32;
                let row = Tensor::from_vec(meta, (1, PLE_META_STRIDE), state.history.device())?;
                state.history.slice_set(&row, 0, slot)?;
            }
            let updated_ring = Tensor::stack(&ring_cols, 1)?.unsqueeze(0)?.contiguous()?;
            state.conv.slice_set(&updated_ring, 0, slot)?;
        }
        let conv = Tensor::cat(&conv_out, 0)?;
        if conv.dim(0)? != flat.dim(0)? {
            candle_core::bail!("Qwen4-Exp host PLE requires unpadded, contiguous sequences");
        }
        ((flat.to_dtype(DType::F32)? + gated.to_dtype(DType::F32)?)? + conv)?.to_dtype(flat.dtype())
    }
}

fn verify_hash_buffers(raw: &MmapedSafetensors, prefix: &str, hash: &PleHash) -> Result<()> {
    let read = |name: &str| -> Result<Option<Vec<u64>>> {
        let Ok(view) = raw.get(&format!("{prefix}.{name}")) else {
            return Ok(None);
        };
        if view.dtype() != safetensors::Dtype::I64 {
            candle_core::bail!("PLE buffer {name} must be int64");
        }
        Ok(Some(
            view.data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b) as u64)
                .collect(),
        ))
    };
    for (name, expected) in [
        ("layer_multipliers", &hash.multipliers),
        ("ngram_heads_vocab_sizes", &hash.vocab_sizes),
        ("ngram_heads_offsets", &hash.offsets),
    ] {
        if let Some(stored) = read(name)? {
            if &stored != expected {
                candle_core::bail!(
                    "Qwen4-Exp PLE `{name}` in the checkpoint ({stored:?}) does not match the config ({expected:?})"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v100::models::qwen4_exp::config::tests::{
        flash_next_text_config, qwen4_35b_a3b_text_config,
    };

    #[cfg(feature = "v100")]
    #[test]
    fn q4_0_row_matches_ggml_layout() {
        const SCALE: f32 = 0.5;
        let half_block = IQ4_NL_BLOCK / 2;
        let mut block = vec![0u8; IQ4_NL_BLOCK_BYTES];
        block[..2].copy_from_slice(&half::f16::from_f32(SCALE).to_le_bytes());
        for j in 0..half_block {
            block[2 + j] = (j as u8) | ((15 - j as u8) << 4);
        }
        let mut out = vec![0f32; IQ4_NL_BLOCK];
        dequantize_q4_0_row(&block, &mut out);
        // low nibbles fill the first half of the block, high nibbles the second
        for j in 0..half_block {
            assert_eq!(out[j], SCALE * (j as f32 - Q4_0_ZERO));
            assert_eq!(out[j + half_block], SCALE * ((15 - j) as f32 - Q4_0_ZERO));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn iq4_nl_gather_matches_host_dequant() -> Result<()> {
        const HEAD_DIM: usize = 160;
        const ROWS: usize = 37;
        let device = Device::new_cuda(0)?;
        let row_bytes = iq4_nl_row_bytes(HEAD_DIM);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut table = vec![0u8; ROWS * row_bytes];
        for block in table.as_chunks_mut::<IQ4_NL_BLOCK_BYTES>().0 {
            for byte in block.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state as u8;
            }
            let scale = half::f16::from_f32(((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        let lookups: Vec<i64> = vec![0, 36, 5, 5, 17, 1, 30, 22];
        let data = Tensor::from_slice(&table, (ROWS, row_bytes), &device)?;
        let rows = Tensor::from_slice(&lookups, (2, 4), &device)?;
        let got = crate::cuda::qwen4_exp::ple_gather_quant(
            &rows,
            &data,
            None,
            HEAD_DIM,
            crate::cuda::qwen4_exp::PleTableFormat::Iq4Nl,
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let mut expected = vec![0f32; lookups.len() * HEAD_DIM];
        for (dst, &row) in expected
            .as_chunks_mut::<HEAD_DIM>()
            .0
            .iter_mut()
            .zip(&lookups)
        {
            let row = row as usize;
            dequantize_iq4_nl_row(&table[row * row_bytes..(row + 1) * row_bytes], dst);
        }
        for (g, e) in got.iter().zip(&expected) {
            assert_eq!(*g, half::bf16::from_f32(*e).to_f32());
        }
        Ok(())
    }

    // Shards are contiguous row ranges the way `pin_gguf` cuts them; 90-byte rows leave every other row off word
    // alignment, as in a real table.
    #[cfg(feature = "v100")]
    #[test]
    fn pinned_gguf_gather_matches_host_dequant() -> Result<()> {
        use crate::v100::ple_fp8::{gather_q4, PinnedPleShards, Q4Codebook, ShardHolding};
        const HEAD_DIM: usize = 160;
        const SHARD_ROWS: [usize; 3] = [11, 4, 9];
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let row_bytes = iq4_nl_row_bytes(HEAD_DIM);
        let total_rows = SHARD_ROWS.iter().sum::<usize>();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut table = vec![0u8; total_rows * row_bytes];
        for block in table.as_chunks_mut::<IQ4_NL_BLOCK_BYTES>().0 {
            for byte in block.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state as u8;
            }
            let scale = half::f16::from_f32(((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        let starts = SHARD_ROWS
            .iter()
            .scan(0usize, |next, &rows| {
                let start = *next;
                *next += rows;
                Some(start)
            })
            .collect::<Vec<_>>();
        let views = starts
            .iter()
            .zip(&SHARD_ROWS)
            .map(|(&start, &rows)| &table[start * row_bytes..(start + rows) * row_bytes])
            .collect::<Vec<_>>();
        let shard_of = |row: usize| starts.iter().rposition(|&start| start <= row).unwrap();
        let lookups: Vec<i64> = vec![0, 10, 11, 14, 15, 23, 3, 3];
        let decoders: [(Q4Codebook, fn(&[u8], &mut [f32])); 2] = [
            (Q4Codebook::Iq4Nl, dequantize_iq4_nl_row),
            (Q4Codebook::Q4_0, dequantize_q4_0_row),
        ];
        for (codebook, decode) in decoders {
            // A tensor-parallel rank holding only shard 1 gathers zeros for the other ranks' rows.
            for held in [vec![0, 1, 2], vec![1]] {
                let (_pinned, ptrs) =
                    PinnedPleShards::new(&views, &device, ShardHolding::subset(held.clone()))?;
                let n = ptrs.len();
                let shard_ptrs = Tensor::from_vec(ptrs, n, &device)?;
                let shard_starts = Tensor::from_vec(
                    starts.iter().map(|&s| s as i64).collect::<Vec<_>>(),
                    n,
                    &device,
                )?;
                let rows = Tensor::from_slice(&lookups, (2, 4), &device)?;
                let got = gather_q4(&rows, &shard_ptrs, &shard_starts, HEAD_DIM, codebook)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (lookup, &row) in lookups.iter().enumerate() {
                    let row = row as usize;
                    let mut want = vec![0f32; HEAD_DIM];
                    if held.contains(&shard_of(row)) {
                        decode(&table[row * row_bytes..(row + 1) * row_bytes], &mut want);
                    }
                    let got = &got[lookup * HEAD_DIM..(lookup + 1) * HEAD_DIM];
                    for (d, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "{codebook:?} held {held:?} row {row} dim {d}: got {g}, want {w}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hashed_rows_match_reference() {
        let cfg = flash_next_text_config(4);
        let ple = cfg.ple().unwrap().unwrap();
        let hash = PleHash::new(&cfg, &ple, 0);
        assert_eq!(
            hash.multipliers,
            [23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(&hash.vocab_sizes[..3], &[20000003, 20000023, 20000033]);
        assert_eq!(&hash.offsets[..3], &[0, 20000003, 40000026]);

        // Rows 0, 1, 7, 8 and 15 per token from `Qwen4ExpTextNGramEmbedding` with no history
        let tokens = [9707, 11, 1879, 248044, 553, 1024, 7, 248044, 248044, 42];
        let expected = [
            [16410909, 39682429, 152932897, 169641436, 300984276],
            [18158303, 36390029, 159566246, 175132467, 307699687],
            [6380558, 26411572, 148942556, 164226950, 312121804],
            [18827606, 27700912, 142052741, 163793416, 318943450],
            [12851972, 31952205, 159255184, 173644045, 312013235],
            [12082042, 20450345, 149364883, 165982112, 316678718],
            [17604418, 20085892, 154993589, 175674761, 313648512],
            [10204458, 27984170, 158727320, 162586317, 310194357],
            [9663979, 26558231, 151022725, 170054832, 300986548],
            [4064167, 21428206, 156147803, 175176707, 314347972],
        ];
        let mut rows = vec![0u64; hash.num_heads()];
        for (local, expected) in expected.iter().enumerate() {
            hash.rows(&tokens, local, &[None, None], &mut rows);
            let picked = [rows[0], rows[1], rows[7], rows[8], rows[15]];
            assert_eq!(&picked, expected, "token {local}");
        }

        // A chunk boundary: the history carries the context the reference sees in-sequence
        let mut split = vec![0u64; hash.num_heads()];
        hash.rows(&tokens[5..], 0, &[Some(248044), Some(553)], &mut split);
        hash.rows(&tokens, 5, &[None, None], &mut rows);
        assert_eq!(split, rows);
    }

    #[test]
    fn qwen4_35b_a3b_ple_hash_and_fp8_quant_detection() {
        let cfg = qwen4_35b_a3b_text_config(4);
        let ple = cfg.ple().unwrap().unwrap();
        let hash = PleHash::new(&cfg, &ple, 0);
        assert_eq!(hash.num_heads(), 16);
        assert_eq!(
            &hash.vocab_sizes[..3],
            &[10_000_019, 10_000_079, 10_000_103]
        );
        assert_eq!(&hash.offsets[..3], &[0, 10_000_019, 20_000_098]);
        let sum: u64 = hash.vocab_sizes.iter().sum();
        assert_eq!(sum, 160_003_086);
        let div = cfg.make_ngram_vocab_size_divisible_by.unwrap() as u64;
        let padded = sum.div_ceil(div) * div;
        assert_eq!(padded, 160_003_584);
        assert_eq!(padded / 128, 1_250_028);

        let tokens = [9707, 11, 1879, 248044, 553, 1024];
        let mut rows = vec![0u64; hash.num_heads()];
        let mut split = vec![0u64; hash.num_heads()];
        hash.rows(&tokens, 5, &[None, None], &mut rows);
        hash.rows(&tokens[5..], 0, &[Some(248044), Some(553)], &mut split);
        assert_eq!(rows, split);
        for ((&row, &offset), &size) in rows.iter().zip(&hash.offsets).zip(&hash.vocab_sizes) {
            assert!(row >= offset && row < offset + size);
        }

        let modelopt_mixed: mistralrs_quant::QuantizedConfig =
            serde_json::from_value(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "config_groups": {
                    "group_0": {
                        "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                        "targets": ["model.language_model.layers.0.mlp.experts"]
                    },
                    "group_1": {
                        "weights": {"dynamic": false, "num_bits": 8, "type": "float"},
                        "input_activations": {"dynamic": false, "num_bits": 8, "type": "float"},
                        "targets": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"]
                    }
                }
            }))
            .unwrap();
        assert!(fp8_ple_in_quant_config(
            Some(&modelopt_mixed),
            ple.layer_idx
        ));

        let native_fp8: mistralrs_quant::QuantizedConfig =
            serde_json::from_value(serde_json::json!({
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head", "model.language_model.layers.1.ple.key_proj"]
            }))
            .unwrap();
        assert!(fp8_ple_in_quant_config(Some(&native_fp8), ple.layer_idx));

        let nvfp4_only: mistralrs_quant::QuantizedConfig =
            serde_json::from_value(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "config_groups": {
                    "group_0": {
                        "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                        "targets": ["model.language_model.layers.0.mlp.experts"]
                    }
                }
            }))
            .unwrap();
        assert!(!fp8_ple_in_quant_config(Some(&nvfp4_only), ple.layer_idx));
        assert!(!fp8_ple_in_quant_config(None, ple.layer_idx));
    }
}
