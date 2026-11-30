//! The attention sublayer on the device: projections, RoPE, FP8/FP4 round trips, compressor, indexer, top-k and the sparse
//! attention all run as kernels on one stream, with nothing copied to the host. It reads and writes the same `SeqState` as
//! the reference operators in `attn.rs`, so either backend can serve any call of a sequence.
//!
//! Numerically it follows the kernel contract: every projection consumes the f16 rounding of the sublayer input, and the
//! window ring and the caches hold the values after their FP8/FP4 round trips, as the reference does.

use std::{cell::Cell, collections::HashMap, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{v100_dsv41_gemv, QuantMethod};

use super::{
    attn::{Attention, AttnEngine, FastOptions},
    compress::Indexer,
    config::{dcp_local_entries, AttnMode},
    hc_fast::HC_CHUNK_TOKENS,
    model::Deepseek41Model,
    ops::linear_f32,
    rope::RopeSpec,
    state::{Frame, KvCacheFormat, MainKvFormat, SeqState, StepMeta, TopkRows, SEQUENCE_SLOT},
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    v100::{
        dsv41_attn::{self, AttnArgs, AttnWorkspace, DecodeFold, HALF_HEADS},
        dsv41_idx::{
            self as idx, CompressFinish, HeadMode, IndexInputs, IndexRole, IndexScratch, Ratio,
            RopeTable, TileGroup, TokenMeta, CAND_BLOCK, CAND_BLOCKS, INDEX_DIM, INDEX_HEADS,
            KV_DIM, ROPE_DIM, ROPE_PAIRS, TOPK, WINDOW,
        },
        dsv41_idx_ref,
        dsv41_mhc::HcWorkspace,
    },
};

mod cone;
mod sp;

pub(crate) use cone::ConeFrame;
#[cfg(test)]
mod tests;

/// Rows a decode (or verification) call may carry; the decode attention kernel is built for this many.
pub const DECODE_ROWS: usize = 8;
/// Heads one attention kernel launch covers; a rank with more heads (one rank of a smaller tensor-parallel group) takes a
/// launch per group of this many.
const HEADS: usize = dsv41_attn::HEADS;
const COS_SIN_WIDTH: usize = ROPE_DIM;
const STABLE_SP_INDEX_ENV: &str = "MISTRALRS_V100_DSV41_STABLE_SP_INDEX_PREFILL";
const PACKED_MAIN_KV_ENV: &str = "MISTRALRS_V100_DSV41_PACKED_MAIN_KV";
const PACKED_INDEX_K_ENV: &str = "MISTRALRS_V100_DSV41_PACKED_INDEX_K";
const SHARED_INDEX_SCRATCH_ENV: &str = "MISTRALRS_V100_DSV41_SHARED_INDEX_SCRATCH";
const SHARED_HC_INDEX_SCRATCH_ENV: &str = "MISTRALRS_V100_DSV41_SHARED_HC_INDEX_SCRATCH";
const DIRECT_DECODE_CANDIDATES_ENV: &str = "MISTRALRS_V100_DSV41_BATCHED_DECODE_DIRECT_CANDIDATES";

fn parse_env_flag_value(name: &str, value: Option<&str>, default: bool) -> Result<bool> {
    match value {
        None => Ok(default),
        Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(value) => candle_core::bail!("{name} must be 0 or 1, got {value:?}"),
    }
}

fn env_flag_default(name: &str, default: bool) -> Result<bool> {
    let value = match std::env::var(name) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(candle_core::Error::wrap(error)),
    };
    parse_env_flag_value(name, value.as_deref(), default)
}

fn shared_hc_index_enabled(value: Option<&str>, shared_index: bool) -> Result<bool> {
    if !parse_env_flag_value(SHARED_HC_INDEX_SCRATCH_ENV, value, false)? {
        return Ok(false);
    }
    if shared_index {
        Ok(true)
    } else {
        candle_core::bail!("{SHARED_HC_INDEX_SCRATCH_ENV}=1 requires {SHARED_INDEX_SCRATCH_ENV}=1");
    }
}

fn shared_hc_index_policy_from(
    value: Option<&str>,
    default: bool,
    shared_index: bool,
) -> Result<(bool, bool)> {
    match value {
        None => Ok((default && shared_index, false)),
        Some(raw) => {
            let enabled = shared_hc_index_enabled(Some(raw), shared_index)?;
            Ok((enabled, enabled))
        }
    }
}

fn shared_hc_index_policy(default: bool, shared_index: bool) -> Result<(bool, bool)> {
    let value = match std::env::var(SHARED_HC_INDEX_SCRATCH_ENV) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(candle_core::Error::wrap(error)),
    };
    shared_hc_index_policy_from(value.as_deref(), default, shared_index)
}

pub(super) fn shared_hc_workspace(model: &Deepseek41Model) -> Result<Option<Arc<HcWorkspace>>> {
    let cuda = model.device.is_cuda();
    let shared_index = env_flag_default(SHARED_INDEX_SCRATCH_ENV, cuda)?;
    let (hc_enabled, hc_explicit) = shared_hc_index_policy(cuda, shared_index)?;
    if !hc_enabled {
        return Ok(None);
    }
    let workspace = model
        .blocks
        .first()
        .and_then(|block| match &block.attn.engine {
            AttnEngine::Fast(attn) => attn.shared.hc_workspace.clone(),
            AttnEngine::Reference => None,
        });
    let Some(workspace) = workspace else {
        if hc_explicit {
            candle_core::bail!("{SHARED_HC_INDEX_SCRATCH_ENV}=1 needs fast attention installed before the fast FFN backend");
        }
        return Ok(None);
    };
    if !model.blocks.iter().all(|block| {
        matches!(&block.attn.engine, AttnEngine::Fast(attn) if attn.shared.hc_workspace.as_ref().is_some_and(|other| Arc::ptr_eq(other, &workspace)))
    }) {
        candle_core::bail!("HC/index scratch sharing requires one shared attention workspace for the segment");
    }
    Ok(Some(workspace))
}

#[repr(C)]
struct RmsNormArgs {
    x: u64,
    w: u64,
    out: u64,
    rows: i32,
    n: i32,
    inv_n: f32,
    eps: f32,
}

extern "C" {
    fn mistralrs_v100_dsv41_rmsnorm_f16(args: *const RmsNormArgs, stream: i64) -> i32;
}

fn stream_of(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

/// RMSNorm of f16 rows with an f32 weight, rounded once to f16.
fn rms_norm_f16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let (rows, n) = x.dims2()?;
    if x.dtype() != DType::F16 || !x.is_contiguous() || !weight.is_contiguous() {
        candle_core::bail!("the fast q norm takes contiguous f16 rows and an f32 weight");
    }
    if weight.dtype() != DType::F32 || weight.dims() != [n] {
        candle_core::bail!(
            "the q norm weight must be f32 [{n}], got {:?}",
            weight.dims()
        );
    }
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((rows, n), DType::F16, x.device())? };
    mistralrs_quant::v100_retain_capture_tensors([x, weight, &out])?;
    let args = RmsNormArgs {
        x: dev_ptr(x)?,
        w: dev_ptr(weight)?,
        out: dev_ptr(&out)?,
        rows: rows as i32,
        n: n as i32,
        inv_n: (1.0 / n as f64) as f32,
        eps,
    };
    let code = unsafe { mistralrs_v100_dsv41_rmsnorm_f16(&args, stream_of(x.device())?) };
    if code != 0 {
        candle_core::bail!("dsv41 rmsnorm failed with CUDA status {code}");
    }
    Ok(out)
}

/// A quantized layer on f16 rows, f16 out, whatever type the layer computes in.
fn project16(layer: &Arc<dyn QuantMethod>, x16: &Tensor) -> Result<Tensor> {
    let input = match layer.quantized_act_type() {
        Some(_) => x16.clone(),
        None => x16.to_dtype(layer.dtype_and_device().0)?,
    };
    layer.forward(&input)?.to_dtype(DType::F16)
}

/// The row-parallel output projection's f32 partial sum, unrounded when the layer can produce it.
fn project_partial(layer: &Arc<dyn QuantMethod>, x16: &Tensor) -> Result<Tensor> {
    match layer.v100_gguf_forward_partial(x16)? {
        Some(partial) => Ok(partial),
        None => project16(layer, x16)?.to_dtype(DType::F32),
    }
}

/// The row-parallel output projection's f16 partial sum, skipping the widening cast on non-GGUF paths.
fn project_partial_f16(layer: &Arc<dyn QuantMethod>, x16: &Tensor) -> Result<Tensor> {
    match layer.v100_gguf_forward_partial(x16)? {
        Some(partial) => partial.to_dtype(DType::F16),
        None => project16(layer, x16),
    }
}

thread_local! {
    static F16_PARTIAL: Cell<bool> = const { Cell::new(false) };
}

struct F16PartialGuard(bool);

impl Drop for F16PartialGuard {
    fn drop(&mut self) {
        F16_PARTIAL.with(|flag| flag.set(self.0));
    }
}

pub(super) fn with_f16_partial<R>(f: impl FnOnce() -> R) -> R {
    let prev = F16_PARTIAL.with(|flag| {
        let prev = flag.get();
        flag.set(true);
        prev
    });
    let _guard = F16PartialGuard(prev);
    f()
}

/// `x16 [T, k]` against a replicated weight `[n, k]`, f32 `[T, n]`. Decode rows use the row-GEMV kernel on the BF16 copy; longer
/// chunks multiply in f32 against the original weight. Both read the same f16-rounded input and accumulate in f32.
fn project_f32_cached(
    x16: &Tensor,
    x32: Option<&Tensor>,
    decode_weight: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
    if x16.dim(0)? <= DECODE_ROWS {
        if let Some(out) = v100_dsv41_gemv(x16, decode_weight, true)? {
            return Ok(out);
        }
    }
    match x32 {
        Some(x32) => linear_f32(x32, weight),
        None => linear_f32(&x16.to_dtype(DType::F32)?, weight),
    }
}

fn project_f32(x16: &Tensor, decode_weight: &Tensor, weight: &Tensor) -> Result<Tensor> {
    project_f32_cached(x16, None, decode_weight, weight)
}

/// `[T, k]` f16 against the indexer's f16 query projection, f16 out.
fn project_index_queries(qr: &Tensor, decode_weight: &Tensor) -> Result<Tensor> {
    if qr.dim(0)? <= DECODE_ROWS {
        if let Some(out) = v100_dsv41_gemv(qr, decode_weight, false)? {
            return Ok(out);
        }
    }
    qr.matmul(&decode_weight.t()?)
}

/// Copies `rows` rows of an i32 `[_, width]` tensor to rows of another, on the device's stream (the tensor copy kernels have no
/// i32 variant).
pub(super) fn copy_rows_i32(
    src: &Tensor,
    src_row: usize,
    dst: &Tensor,
    dst_row: usize,
    rows: usize,
) -> Result<()> {
    let width = src.dim(1)?;
    if src.dtype() != DType::I32
        || dst.dtype() != DType::I32
        || dst.dim(1)? != width
        || !src.is_contiguous()
        || !dst.is_contiguous()
        || src_row + rows > src.dim(0)?
        || dst_row + rows > dst.dim(0)?
    {
        candle_core::bail!(
            "copy_rows_i32 needs contiguous i32 rows of one width inside both tensors"
        );
    }
    let row_bytes = (width * size_of::<i32>()) as u64;
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    // Safety: both ranges lie inside live tensors of this device, and the copy is ordered on their stream.
    unsafe {
        candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async(
            dev_ptr(dst)? + dst_row as u64 * row_bytes,
            dev_ptr(src)? + src_row as u64 * row_bytes,
            rows * row_bytes as usize,
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

fn missing(what: &str, layer: usize) -> candle_core::Error {
    candle_core::Error::msg(format!("layer {layer}: {what}"))
}

/// Rotary tables of one frequency set: the index kernels' `[max_pos, 32, 2]` (cos, sin) pairs and the attention kernel's
/// `[max_pos, 64]` rows of 32 cosines then 32 sines, from the same f32 angles.
pub struct RopeTables {
    index: RopeTable,
    cos_sin: Tensor,
}

impl RopeTables {
    fn new(device: &Device, spec: &RopeSpec, max_positions: usize) -> Result<Self> {
        let freqs: [f32; ROPE_PAIRS] = spec.freqs().try_into().map_err(|_| {
            candle_core::Error::msg(format!(
                "the fast attention needs {ROPE_PAIRS} rotary frequencies, got {}",
                spec.freqs().len()
            ))
        })?;
        let pairs = dsv41_idx_ref::rope_table(&freqs, max_positions);
        let mut cos_sin = vec![0f32; max_positions * COS_SIN_WIDTH];
        for (position, row) in cos_sin.chunks_exact_mut(COS_SIN_WIDTH).enumerate() {
            for pair in 0..ROPE_PAIRS {
                let at = (position * ROPE_PAIRS + pair) * 2;
                row[pair] = pairs[at];
                row[ROPE_PAIRS + pair] = pairs[at + 1];
            }
        }
        Ok(Self {
            index: RopeTable::from_inv_freq(device, &freqs, max_positions)?,
            cos_sin: Tensor::from_vec(cos_sin, (max_positions, COS_SIN_WIDTH), device)?,
        })
    }
}

/// What every layer of the segment shares: kernel scratch that one layer at a time uses, on one stream.
pub struct FastShared {
    options: FastOptions,
    stable_sp_index: bool,
    kv_format: KvCacheFormat,
    direct_decode_candidates: bool,
    dcp_size: usize,
    dcp_rank: usize,
    dcp_comm: Option<Arc<dsv41_attn::Dsv41DcpPairComm>>,
    workspace: AttnWorkspace,
    /// Where the window finish kernel's ring write lands; the attention kernel appends the real ring after it reads it.
    sink_ring: Tensor,
    scratch_one: Option<IndexScratch>,
    scratch_two: Option<IndexScratch>,
    hc_workspace: Option<Arc<HcWorkspace>>,
}

impl FastShared {
    fn new(
        device: &Device,
        options: FastOptions,
        ratios: &[usize],
        hidden_size: usize,
        dcp_size: usize,
        dcp_rank: usize,
        dcp_comm: Option<Arc<dsv41_attn::Dsv41DcpPairComm>>,
    ) -> Result<Self> {
        if options.max_positions == 0
            || options.index_tile == 0
            || !options.index_tile.is_multiple_of(4)
        {
            candle_core::bail!("invalid fast attention options {options:?}");
        }
        let dcp_size = dcp_size.max(1);
        let dcp_rank = dcp_rank % dcp_size;
        let max_tokens = DECODE_ROWS.max(options.index_tile);
        let stride_for = |ratio: usize| {
            let full = options.max_positions.div_ceil(ratio) + 1;
            dcp_local_entries(full, dcp_size, dcp_rank, CAND_BLOCK).max(1)
        };
        let scratch = |ratio: usize| {
            ratios
                .contains(&ratio)
                .then(|| IndexScratch::new(device, max_tokens, stride_for(ratio)))
                .transpose()
        };
        let workspace = AttnWorkspace::new(device, DECODE_ROWS)?;
        let sink_ring = Tensor::zeros((1, WINDOW, KV_DIM), DType::F16, device)?;
        let cuda = device.is_cuda();
        let shared_index = env_flag_default(SHARED_INDEX_SCRATCH_ENV, cuda)?;
        let (hc_enabled, hc_explicit) = shared_hc_index_policy(cuda, shared_index)?;
        let has_ratio_pair = ratios.contains(&1) && ratios.contains(&2);
        if hc_explicit && !has_ratio_pair {
            candle_core::bail!(
                "HC/index scratch sharing requires both compression-ratio index workspaces"
            );
        }
        let share_hc = hc_enabled && has_ratio_pair;
        let main_packed = env_flag_default(PACKED_MAIN_KV_ENV, cuda)?;
        let packed_index = env_flag_default(PACKED_INDEX_K_ENV, cuda)?;
        let mut hc_workspace = None;
        let (scratch_one, scratch_two) = if shared_index && has_ratio_pair {
            let strides = [stride_for(1), stride_for(2)];
            let [one, two] = if share_hc {
                let hc_elements =
                    HcWorkspace::shared_scratch_elements(HC_CHUNK_TOKENS, hidden_size)?;
                let score_elements = max_tokens * strides[0].max(strides[1]);
                let union_elements = hc_elements.max(score_elements);
                let backing = Tensor::zeros(union_elements, DType::F32, device)?;
                hc_workspace = Some(Arc::new(HcWorkspace::with_shared_scratch(
                    HC_CHUNK_TOKENS,
                    hidden_size,
                    &backing,
                )?));
                let pair =
                    IndexScratch::shared_pair_with_scores(device, max_tokens, strides, &backing)?;
                tracing::info!(
                    target: "dsv41_memory",
                    device = ?device.location(),
                    index_rows = max_tokens,
                    hidden_size,
                    hc_scratch_bytes = hc_elements * size_of::<f32>(),
                    index_score_bytes = score_elements * size_of::<f32>(),
                    union_bytes = union_elements * size_of::<f32>(),
                    saved_payload_bytes = hc_elements.min(score_elements) * size_of::<f32>(),
                    "DeepSeek-V4.1 HC/index shared backing created"
                );
                pair
            } else {
                IndexScratch::shared_pair(device, max_tokens, strides)?
            };
            (Some(one), Some(two))
        } else {
            (scratch(1)?, scratch(2)?)
        };
        Ok(Self {
            options,
            stable_sp_index: std::env::var(STABLE_SP_INDEX_ENV).as_deref() == Ok("1"),
            kv_format: KvCacheFormat {
                main: if main_packed {
                    MainKvFormat::PackedFp4
                } else {
                    MainKvFormat::F16
                },
                packed_index,
                dcp_size,
                dcp_rank,
            },
            direct_decode_candidates: std::env::var_os(DIRECT_DECODE_CANDIDATES_ENV)
                .is_some_and(|value| value == "1"),
            dcp_size,
            dcp_rank,
            dcp_comm,
            workspace,
            sink_ring,
            scratch_one,
            scratch_two,
            hc_workspace,
        })
    }

    fn scratch(&self, ratio: Ratio) -> Result<&IndexScratch> {
        match ratio {
            Ratio::One => self.scratch_one.as_ref(),
            Ratio::Two => self.scratch_two.as_ref(),
        }
        .ok_or_else(|| candle_core::Error::msg("no index scratch for this compression ratio"))
    }
}

/// Decode-side copies of the replicated BF16 projections: the row-GEMV kernel reads BF16 directly, and widening the original
/// BF16 values to f32 and back is exact.
struct DecodeCompressor {
    kv: Tensor,
    gate: Option<Tensor>,
}

struct DecodeIndexer {
    wq_b: Tensor,
    proj: Tensor,
    wk: Option<Tensor>,
}

fn bf16_copy(t: &Tensor, device: &Device) -> Result<Tensor> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::BF16)?
        .contiguous()?
        .to_device(device)
}

/// What the stages of one call to a layer share.
#[derive(Clone, Copy)]
struct Call<'a> {
    attn: &'a Attention,
    /// The sublayer input rounded to f16, `[T, hidden]`.
    x16: &'a Tensor,
    start: usize,
    step: &'a StepMeta,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexProjection {
    Auto,
    ConePrefill,
    StableSpPrefill,
}

struct AttendCall<'a> {
    q: &'a Tensor,
    kv_new: &'a Tensor,
    ring: &'a Tensor,
    selection: Option<&'a (Tensor, Tensor)>,
    step: &'a StepMeta,
}

#[derive(Clone, Copy)]
struct SelectProjected<'a> {
    attn: &'a Attention,
    start: usize,
    step: &'a StepMeta,
    weights: &'a Tensor,
    raw: &'a Tensor,
    kcache: &'a Tensor,
    prefill: bool,
}

struct IndexBatch {
    weights: Tensor,
    raw: Tensor,
}

/// The fast backend of one attention layer.
pub struct FastAttn {
    shared: Arc<FastShared>,
    rope: Arc<RopeTables>,
    compressor: Option<DecodeCompressor>,
    indexer: Option<DecodeIndexer>,
    eps: f32,
    grouped_output: Option<mistralrs_quant::V100Dsv41GroupedDense>,
}

fn check_layout(attn: &Attention) -> Result<()> {
    let (plan, s) = (&attn.plan, &attn.settings);
    let layer = plan.index;
    if s.local_heads == 0
        || (s.local_heads != HALF_HEADS && !s.local_heads.is_multiple_of(HEADS))
        || s.head_dim != KV_DIM
        || s.window != WINDOW
        || attn.rope.dim() != ROPE_DIM
    {
        candle_core::bail!(
            "layer {layer}: the fast attention is built for {HALF_HEADS} or a multiple of {HEADS} local heads of {KV_DIM} with a {WINDOW} window \
             and {ROPE_DIM} rotary channels, got {} heads of {} with a {} window and {}",
            s.local_heads,
            s.head_dim,
            s.window,
            attn.rope.dim()
        );
    }
    if plan.compress_ratio > 2 {
        candle_core::bail!(
            "layer {layer}: compression ratio {} is not 0, 1 or 2",
            plan.compress_ratio
        );
    }
    if plan.has_indexer()
        && (s.index_topk != TOPK
            || s.candidate_block_size != CAND_BLOCK
            || s.candidate_topk_blocks != CAND_BLOCKS)
    {
        candle_core::bail!(
            "layer {layer}: the fast indexer selects {TOPK} entries from {CAND_BLOCKS} blocks of {CAND_BLOCK}"
        );
    }
    if let Some(indexer) = &attn.weights.indexer {
        if indexer.heads != INDEX_HEADS || indexer.head_dim != INDEX_DIM {
            candle_core::bail!(
                "layer {layer}: the fast indexer has {INDEX_HEADS} heads of {INDEX_DIM}"
            );
        }
    }
    Ok(())
}

impl FastAttn {
    pub(super) fn kv_cache_format(&self) -> KvCacheFormat {
        self.shared.kv_format
    }

    pub(super) fn max_positions(&self) -> usize {
        self.shared.options.max_positions
    }

    fn new(attn: &Attention, shared: Arc<FastShared>, rope: Arc<RopeTables>) -> Result<Self> {
        check_layout(attn)?;
        let device = attn.weights.q_norm.device().clone();
        let compressor = attn
            .weights
            .compressor
            .as_ref()
            .map(|c| {
                Ok::<_, candle_core::Error>(DecodeCompressor {
                    kv: bf16_copy(&c.wkv, &device)?,
                    gate: c
                        .wgate
                        .as_ref()
                        .map(|g| bf16_copy(g, &device))
                        .transpose()?,
                })
            })
            .transpose()?;
        let indexer = attn
            .weights
            .indexer
            .as_ref()
            .map(|ix| {
                Ok::<_, candle_core::Error>(DecodeIndexer {
                    wq_b: ix.wq_b.to_dtype(DType::F16)?.contiguous()?,
                    proj: bf16_copy(&ix.proj, &device)?,
                    wk: ix
                        .wk
                        .as_ref()
                        .map(|wk| bf16_copy(wk, &device))
                        .transpose()?,
                })
            })
            .transpose()?;
        let grouped_output = if shared.options.grouped_output {
            mistralrs_quant::V100Dsv41GroupedDense::prepare(&attn.weights.wo_a)?
        } else {
            None
        };
        Ok(Self {
            grouped_output,
            shared,
            rope,
            compressor,
            indexer,
            eps: attn.settings.eps as f32,
        })
    }

    pub(super) fn check_range(&self, start: usize, tokens: usize) -> Result<()> {
        let max = self.shared.options.max_positions;
        if tokens == 0 || start + tokens > max {
            candle_core::bail!("{tokens} tokens at {start} are outside the {max} positions the fast attention is sized for");
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn swap_grouped_output(
        &mut self,
        other: &mut Option<mistralrs_quant::V100Dsv41GroupedDense>,
    ) {
        std::mem::swap(&mut self.grouped_output, other);
    }

    pub(super) fn grouped_output_active(&self) -> bool {
        self.grouped_output.is_some()
    }

    pub(super) fn graph_compatible(&self) -> bool {
        !self.shared.options.observe_selection
    }

    fn step(
        &self,
        frame: &mut Frame,
        start: usize,
        tokens: usize,
        ring_valid: usize,
        device: &Device,
    ) -> Result<StepMeta> {
        if let Some(step) =
            frame.fast.steps.iter().find(|step| {
                (step.start, step.tokens, step.ring_valid) == (start, tokens, ring_valid)
            })
        {
            return Ok(step.clone());
        }
        let step = upload_step(start, tokens, ring_valid, device)?;
        frame.fast.steps.push(step.clone());
        Ok(step)
    }

    /// The sublayer: `x` is `[T, hidden]` (f32 or f16) after the input norm, `start` the position of its first row. Returns
    /// this rank's partial sum of the output projection `[T, hidden]` f32.
    pub fn forward(
        &self,
        attn: &Attention,
        x: &Tensor,
        start: usize,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<Tensor> {
        self.forward_with_partial(attn, x, start, frame, state, false)
    }

    /// Same as [`Self::forward`], returning this rank's partial sum as `[T, hidden]` f16.
    pub fn forward_f16_partial(
        &self,
        attn: &Attention,
        x: &Tensor,
        start: usize,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<Tensor> {
        self.forward_with_partial(attn, x, start, frame, state, true)
    }

    fn forward_with_partial(
        &self,
        attn: &Attention,
        x: &Tensor,
        start: usize,
        frame: &mut Frame,
        state: &mut SeqState,
        f16_partial: bool,
    ) -> Result<Tensor> {
        let plan = &attn.plan;
        let layer = plan.index;
        let tokens = x.dim(0)?;
        let device = x.device();
        self.check_range(start, tokens)?;
        let w = &attn.weights;
        let ring_valid = state
            .windows
            .get(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .valid();
        let step = self.step(frame, start, tokens, ring_valid, device)?;
        let x16 = x.to_dtype(DType::F16)?.contiguous()?;

        let qa = project16(&w.wq_a, &x16).map_err(|e| e.context("attention q_a projection"))?;
        let qr =
            rms_norm_f16(&qa, &w.q_norm, self.eps).map_err(|e| e.context("attention q norm"))?;
        let heads = attn.settings.local_heads;
        let q = project16(&w.wq_b, &qr)
            .map_err(|e| e.context("attention q_b projection"))?
            .reshape((tokens, heads, KV_DIM))?;
        let fold = self.shared.options.fold_decode && tokens <= DECODE_ROWS;
        if !fold {
            idx::head_finish(&q, &self.rope.index, &step.pos, HeadMode::QueryRope)?;
        }
        let kv_new = self.project_window(attn, &x16, &step)?;

        let call = Call {
            attn,
            x16: &x16,
            start,
            step: &step,
        };
        let selection = if plan.mode == AttnMode::Swa {
            None
        } else {
            Some(
                self.compressed(&call, &qr, frame, state)
                    .map_err(|e| e.context("attention compressed selection"))?,
            )
        };
        let ring = state
            .windows
            .get(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .buffer();
        let out = self
            .attend(attn, &q, &kv_new, ring, selection.as_ref(), &step)
            .map_err(|e| e.context("attention sparse kernel"))?;
        state
            .windows
            .get_mut(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .advance(tokens);

        let dcp_active = self.shared.dcp_size == 2
            && self.shared.dcp_comm.is_some()
            && plan.mode != AttnMode::Swa
            && heads == HEADS;
        let o = out.reshape((tokens, heads * KV_DIM))?;
        if !fold && !dcp_active {
            idx::fp8_roundtrip(&o, &o)?;
        }
        self.project_output_with_partial(attn, &o, f16_partial)
    }

    /// Batched single-token decode for 1..=DECODE_ROWS sequences; returns `[B, hidden]` f32 partials.
    pub fn forward_decode_batch(
        &self,
        attn: &Attention,
        x: &Tensor,
        states: &mut [&mut SeqState],
        frames: &mut [Frame],
    ) -> Result<Tensor> {
        let (b, _) = x.dims2()?;
        if !(1..=DECODE_ROWS).contains(&b) || b != states.len() || b != frames.len() {
            candle_core::bail!(
                "layer {}: fast batched decode expects 1..={DECODE_ROWS} matching rows, got x={b}, states={}, frames={}",
                attn.plan.index,
                states.len(),
                frames.len()
            );
        }
        if b == 1 {
            let start = states[0].position;
            return self.forward(attn, x, start, &mut frames[0], states[0]);
        }
        let plan = &attn.plan;
        let layer = plan.index;
        let device = x.device();
        let w = &attn.weights;
        let heads = attn.settings.local_heads;
        let mut steps = Vec::with_capacity(b);
        for (seq, frame) in states.iter().zip(frames.iter_mut()) {
            self.check_range(seq.position, 1)?;
            let ring_valid = seq
                .windows
                .get(&layer)
                .ok_or_else(|| missing("no window state", layer))?
                .valid();
            steps.push(self.step(frame, seq.position, 1, ring_valid, device)?);
        }

        let x16 = x.to_dtype(DType::F16)?.contiguous()?;
        let qa = project16(&w.wq_a, &x16).map_err(|e| e.context("attention q_a projection"))?;
        let qr =
            rms_norm_f16(&qa, &w.q_norm, self.eps).map_err(|e| e.context("attention q norm"))?;
        let q_all = project16(&w.wq_b, &qr)
            .map_err(|e| e.context("attention q_b projection"))?
            .reshape((b, heads, KV_DIM))?;
        let kv_raw_all =
            project16(&w.wkv, &x16).map_err(|e| e.context("attention kv projection"))?;
        let fold = self.shared.options.fold_decode;

        let index_batch = if plan.mode != AttnMode::Swa {
            if plan.owns_compressor() {
                self.compress_batch(attn, &x16, &steps, states)
                    .map_err(|e| e.context("attention compressed selection"))?;
            }
            plan.has_indexer()
                .then(|| self.project_index_batch(attn, &x16, &qr))
                .transpose()
                .map_err(|e| {
                    e.context("attention indexer")
                        .context("attention compressed selection")
                })?
        } else {
            None
        };

        let mut outs = Vec::with_capacity(b);
        for (row, ((seq, frame), step)) in states
            .iter_mut()
            .zip(frames.iter_mut())
            .zip(&steps)
            .enumerate()
        {
            let seq: &mut SeqState = seq;
            let start = seq.position;
            let q_row = q_all.narrow(0, row, 1)?;
            if !fold {
                idx::head_finish(&q_row, &self.rope.index, &step.pos, HeadMode::QueryRope)?;
            }
            let kv_new = self.finish_window(attn, &kv_raw_all.narrow(0, row, 1)?, step)?;
            let selection = if plan.mode == AttnMode::Swa {
                None
            } else {
                Some(
                    self.finish_selection(attn, start + 1, frame, seq, |kcache, frame| {
                        let batch = index_batch
                            .as_ref()
                            .ok_or_else(|| missing("no indexer", layer))?;
                        let weights = batch.weights.narrow(0, row, 1)?;
                        let raw = batch.raw.narrow(0, row, 1)?;
                        self.select_projected(
                            &SelectProjected {
                                attn,
                                start,
                                step,
                                weights: &weights,
                                raw: &raw,
                                kcache,
                                prefill: false,
                            },
                            frame,
                        )
                    })
                    .map_err(|e| e.context("attention compressed selection"))?,
                )
            };
            let ring = seq
                .windows
                .get(&layer)
                .ok_or_else(|| missing("no window state", layer))?
                .buffer();
            let out = self
                .attend(attn, &q_row, &kv_new, ring, selection.as_ref(), step)
                .map_err(|e| e.context("attention sparse kernel"))?;
            seq.windows
                .get_mut(&layer)
                .ok_or_else(|| missing("no window state", layer))?
                .advance(1);
            outs.push(out);
        }

        let dcp_active = self.shared.dcp_size == 2
            && self.shared.dcp_comm.is_some()
            && plan.mode != AttnMode::Swa
            && heads == HEADS;
        let o_all = Tensor::cat(&outs, 0)?.reshape((b, heads * KV_DIM))?;
        if !fold && !dcp_active {
            idx::fp8_roundtrip(&o_all, &o_all)?;
        }
        self.project_output_with_partial(attn, &o_all, false)
    }

    fn cone_candidates(
        &self,
        attn: &Attention,
        stored: Option<&Tensor>,
        ready: bool,
        count: usize,
    ) -> Result<Tensor> {
        if !ready {
            return Err(missing("no FULL candidate rows for CED", attn.plan.index));
        }
        if let Some(stored) = stored {
            if stored.dims() != [count, CAND_BLOCKS] {
                candle_core::bail!("stored FULL candidate rows differ from the CED chunk");
            }
            return Ok(stored.clone());
        }
        let scratch = self
            .shared
            .scratch(Ratio::try_from(attn.plan.compress_ratio)?)?;
        let src = scratch.candidates();
        let out = unsafe { Tensor::empty((count, CAND_BLOCKS), DType::I32, src.device())? };
        copy_rows_i32(src, 0, &out, 0, count)?;
        Ok(out)
    }

    fn project_window(&self, attn: &Attention, x16: &Tensor, step: &StepMeta) -> Result<Tensor> {
        let kv_raw =
            project16(&attn.weights.wkv, x16).map_err(|e| e.context("attention kv projection"))?;
        self.finish_window(attn, &kv_raw, step)
    }

    fn finish_window(&self, attn: &Attention, kv_raw: &Tensor, step: &StepMeta) -> Result<Tensor> {
        #[cfg(test)]
        if super::prefill_probe::enabled(attn.plan.index) {
            let start = step.pos.get(0)?.to_scalar::<i32>()? as usize;
            super::prefill_probe::record(
                attn.plan.index,
                "window_raw",
                super::prefill_probe::Scope::Local,
                start,
                kv_raw,
            )?;
        }
        let kv = unsafe { Tensor::empty((kv_raw.dim(0)?, KV_DIM), DType::F16, kv_raw.device())? };
        idx::window_finish(
            kv_raw,
            &attn.weights.kv_norm,
            &self.rope.index,
            TokenMeta {
                pos: &step.pos,
                slot: &step.slot,
            },
            &self.shared.sink_ring,
            Some(&kv),
            self.eps,
        )?;
        Ok(kv)
    }

    fn project_output(&self, attn: &Attention, o: &Tensor) -> Result<Tensor> {
        let f16_partial = F16_PARTIAL.with(Cell::get);
        self.project_output_with_partial(attn, o, f16_partial)
    }

    fn project_output_with_partial(
        &self,
        attn: &Attention,
        o: &Tensor,
        f16_partial: bool,
    ) -> Result<Tensor> {
        let w = &attn.weights;
        let tokens = o.dim(0)?;
        let heads = attn.settings.local_heads;
        let groups = w.wo_a.len();
        let grouped = self
            .grouped_output
            .as_ref()
            .map(|weight| weight.forward(&o.reshape((tokens, groups, heads * KV_DIM / groups))?))
            .transpose()?
            .flatten();
        let projected = match grouped {
            Some(output) => output.reshape((tokens, output.dim(1)? * output.dim(2)?))?,
            None => {
                project_groups(attn, o).map_err(|e| e.context("attention output_a projection"))?
            }
        };
        if f16_partial {
            project_partial_f16(&w.wo_b, &projected)
        } else {
            project_partial(&w.wo_b, &projected)
        }
        .map_err(|e| e.context("attention output_b projection"))
    }

    /// The sparse attention of every group of kernel heads over the window ring and the selected compressed entries; the
    /// kernel appends `kv_new` to the ring after reading it. `[T, heads, 512]` f16 with the inverse RoPE applied.
    fn attend(
        &self,
        attn: &Attention,
        q: &Tensor,
        kv_new: &Tensor,
        ring: &Tensor,
        selection: Option<&(Tensor, Tensor)>,
        step: &StepMeta,
    ) -> Result<Tensor> {
        self.attend_with_mode(
            attn,
            AttendCall {
                q,
                kv_new,
                ring,
                selection,
                step,
            },
            false,
        )
    }

    fn attend_with_mode(
        &self,
        attn: &Attention,
        call: AttendCall<'_>,
        prefill: bool,
    ) -> Result<Tensor> {
        let AttendCall {
            q,
            kv_new,
            ring,
            selection,
            step,
        } = call;
        let (tokens, heads, _) = q.dims3()?;
        let decode = !prefill && tokens <= DECODE_ROWS;
        let group_heads = if heads == HALF_HEADS {
            HALF_HEADS
        } else {
            HEADS
        };
        let groups = heads / group_heads;
        let mut outs = Vec::with_capacity(groups);
        for group in 0..groups {
            // A launch appends the call's rows to the ring it reads, which takes older entries the next group needs: every
            // group but the last works on a copy.
            let spare = (group + 1 < groups).then(|| ring.copy()).transpose()?;
            let ring = spare.as_ref().unwrap_or(ring);
            let (q_group, sink) = if groups == 1 {
                (q.clone(), attn.weights.sinks.clone())
            } else {
                (
                    q.narrow(1, group * group_heads, group_heads)?
                        .contiguous()?,
                    attn.weights
                        .sinks
                        .narrow(0, group * group_heads, group_heads)?,
                )
            };
            let out =
                unsafe { Tensor::empty((tokens, group_heads, KV_DIM), DType::F16, q.device())? };
            if self.shared.dcp_size == 2 && attn.plan.mode != AttnMode::Swa && group_heads == HEADS
            {
                if let Some(dcp_comm) = &self.shared.dcp_comm {
                    let include_window_sink = self.shared.dcp_rank == 0;
                    let dcp_lse =
                        unsafe { Tensor::empty((tokens, HEADS, 2), DType::F32, q.device())? };
                    let args = AttnArgs {
                        q: &q_group,
                        kv_new,
                        ring: Some(ring),
                        comp: selection.map(|(comp, _)| comp),
                        topk: selection.map(|(_, selected)| selected),
                        meta: &step.rows,
                        sink: &sink,
                        cos_sin: &self.rope.cos_sin,
                        fold: DecodeFold {
                            rotate_q: self.shared.options.fold_decode && decode,
                            fp8_out: false,
                        },
                    };
                    if decode {
                        dsv41_attn::decode_dcp(
                            &args,
                            &self.shared.workspace,
                            &out,
                            &dcp_lse,
                            include_window_sink,
                        )?;
                    } else {
                        dsv41_attn::prefill_dcp(&args, &out, &dcp_lse, include_window_sink)?;
                    }
                    let merged =
                        unsafe { Tensor::empty((tokens, HEADS, KV_DIM), DType::F16, q.device())? };
                    let chunk_max = dcp_comm.max_rows().max(1);
                    for start in (0..tokens).step_by(chunk_max) {
                        let len = chunk_max.min(tokens - start);
                        dcp_comm.merge_lse(
                            &out.narrow(0, start, len)?,
                            &dcp_lse.narrow(0, start, len)?,
                            &merged.narrow(0, start, len)?,
                            true,
                        )?;
                    }
                    outs.push(merged);
                    continue;
                }
            }
            let args = AttnArgs {
                q: &q_group,
                kv_new,
                ring: Some(ring),
                comp: selection.map(|(comp, _)| comp),
                topk: selection.map(|(_, selected)| selected),
                meta: &step.rows,
                sink: &sink,
                cos_sin: &self.rope.cos_sin,
                fold: DecodeFold {
                    rotate_q: self.shared.options.fold_decode && decode,
                    fp8_out: self.shared.options.fold_decode && decode,
                },
            };
            if decode {
                dsv41_attn::decode(&args, &self.shared.workspace, &out)?;
            } else {
                dsv41_attn::prefill(&args, &out)?;
            }
            outs.push(out);
        }
        join_dim1(&outs)
    }

    /// Feeds positions whose input is `x` (`[n, hidden]`) to the compressor and the indexer keys of this KV source only.
    pub fn absorb(&self, attn: &Attention, x: &Tensor, state: &mut SeqState) -> Result<()> {
        let layer = attn.plan.index;
        let source = state
            .sources
            .get(&layer)
            .ok_or_else(|| missing("only a KV source can absorb tokens", layer))?;
        let start = source.pushed;
        let tokens = x.dim(0)?;
        self.check_range(start, tokens)?;
        let step = upload_step(start, tokens, 0, x.device())?;
        let x16 = x.to_dtype(DType::F16)?.contiguous()?;
        self.compress(
            &Call {
                attn,
                x16: &x16,
                start,
                step: &step,
            },
            state,
        )
    }

    /// The compressor and indexer-key kernels of a KV source layer for the call's tokens.
    fn compress(&self, call: &Call, state: &mut SeqState) -> Result<()> {
        self.compress_with_f32(call, None, state)
    }

    fn compress_with_f32(
        &self,
        call: &Call,
        x32: Option<&Tensor>,
        state: &mut SeqState,
    ) -> Result<()> {
        let Call {
            attn,
            x16,
            start,
            step,
        } = *call;
        let plan = &attn.plan;
        let layer = plan.index;
        let tokens = x16.dim(0)?;
        let ratio = Ratio::try_from(plan.compress_ratio)?;
        let compressor = attn
            .weights
            .compressor
            .as_ref()
            .zip(self.compressor.as_ref())
            .ok_or_else(|| missing("a KV source needs a compressor", layer))?;
        let (indexer, fast_indexer) = attn
            .weights
            .indexer
            .as_ref()
            .zip(self.indexer.as_ref())
            .ok_or_else(|| missing("a KV source needs an indexer", layer))?;
        let (wk, k_norm, fast_wk) = match (&indexer.wk, &indexer.k_norm, &fast_indexer.wk) {
            (Some(wk), Some(k_norm), Some(fast_wk)) => (wk, k_norm, fast_wk),
            _ => {
                return Err(missing(
                    "a KV source needs the indexer key projection",
                    layer,
                ))
            }
        };
        let source = state
            .sources
            .get_mut(&layer)
            .ok_or_else(|| missing("no source state", layer))?;
        if source.pushed != start {
            candle_core::bail!(
                "layer {layer}: the compressor is at {} but the chunk starts at {start}",
                source.pushed
            );
        }
        let new_groups = source.local_entry_count(start + tokens) - source.local_entry_count(start);
        source.kv.reserve(new_groups)?;
        source.index_k.reserve(new_groups)?;

        let (comp, fast_comp) = compressor;
        let owned_x32 = (x32.is_none() && tokens > DECODE_ROWS && comp.wgate.is_some())
            .then(|| x16.to_dtype(DType::F32))
            .transpose()?;
        let x32 = x32.or(owned_x32.as_ref());
        let kv = project_f32_cached(x16, x32, &fast_comp.kv, &comp.wkv)?;
        let score = match (&comp.wgate, &fast_comp.gate) {
            (Some(gate), Some(fast_gate)) => Some(project_f32_cached(x16, x32, fast_gate, gate)?),
            _ => None,
        };
        source.record_verify_raw(&kv, score.as_ref())?;
        let latent = match ratio {
            Ratio::One => unsafe { Tensor::empty((tokens, KV_DIM), DType::F16, x16.device())? },
            Ratio::Two => Tensor::zeros((tokens, KV_DIM), DType::F16, x16.device())?,
        };
        let meta = TokenMeta {
            pos: &step.pos,
            slot: &step.slot,
        };
        let (kv_state, score_state) = source.carry_pool();
        idx::compress_finish_dcp(
            &CompressFinish {
                kv: &kv,
                score: score.as_ref(),
                norm_w: &comp.norm,
                rope: &self.rope.index,
                meta,
                state: (ratio == Ratio::Two).then_some((kv_state, score_state)),
                cache: source.kv.pool(),
                latent: Some(&latent),
                ratio,
                eps: self.eps,
            },
            self.shared.dcp_size,
            self.shared.dcp_rank,
        )?;
        let keys = project_f32(&latent, fast_wk, wk)?;
        idx::index_k_finish_dcp(
            &keys,
            k_norm,
            &self.rope.index,
            meta,
            source.index_k.pool(),
            ratio,
            self.eps,
            self.shared.dcp_size,
            self.shared.dcp_rank,
        )?;
        source.pushed += tokens;
        source.kv.advance(new_groups)?;
        source.index_k.advance(new_groups)
    }

    fn compress_batch(
        &self,
        attn: &Attention,
        x16: &Tensor,
        steps: &[StepMeta],
        states: &mut [&mut SeqState],
    ) -> Result<()> {
        let plan = &attn.plan;
        let layer = plan.index;
        let b = states.len();
        let ratio = Ratio::try_from(plan.compress_ratio)?;
        let (comp, fast_comp) = attn
            .weights
            .compressor
            .as_ref()
            .zip(self.compressor.as_ref())
            .ok_or_else(|| missing("a KV source needs a compressor", layer))?;
        let (indexer, fast_indexer) = attn
            .weights
            .indexer
            .as_ref()
            .zip(self.indexer.as_ref())
            .ok_or_else(|| missing("a KV source needs an indexer", layer))?;
        let (wk, k_norm, fast_wk) = match (&indexer.wk, &indexer.k_norm, &fast_indexer.wk) {
            (Some(wk), Some(k_norm), Some(fast_wk)) => (wk, k_norm, fast_wk),
            _ => {
                return Err(missing(
                    "a KV source needs the indexer key projection",
                    layer,
                ))
            }
        };
        let mut new_groups = Vec::with_capacity(b);
        for seq in states.iter() {
            let start = seq.position;
            let source = seq
                .sources
                .get(&layer)
                .ok_or_else(|| missing("no source state", layer))?;
            if source.pushed != start {
                candle_core::bail!(
                    "layer {layer}: the compressor is at {} but the chunk starts at {start}",
                    source.pushed
                );
            }
            let added = source.local_entry_count(start + 1) - source.local_entry_count(start);
            source.kv.reserve(added)?;
            source.index_k.reserve(added)?;
            new_groups.push(added);
        }

        let kv_all = project_f32(x16, &fast_comp.kv, &comp.wkv)?;
        let score_all = match (&comp.wgate, &fast_comp.gate) {
            (Some(gate), Some(fast_gate)) => Some(project_f32(x16, fast_gate, gate)?),
            _ => None,
        };
        // Ratio::Two leaves non-completing rows unwritten, so zero-init keeps the batched wk GEMV finite.
        let latent_all = match ratio {
            Ratio::One => unsafe { Tensor::empty((b, KV_DIM), DType::F16, x16.device())? },
            Ratio::Two => Tensor::zeros((b, KV_DIM), DType::F16, x16.device())?,
        };
        for (row, (seq, step)) in states.iter_mut().zip(steps).enumerate() {
            let source = seq
                .sources
                .get_mut(&layer)
                .ok_or_else(|| missing("no source state", layer))?;
            let kv = kv_all.narrow(0, row, 1)?;
            let score = score_all
                .as_ref()
                .map(|s| s.narrow(0, row, 1))
                .transpose()?;
            source.record_verify_raw(&kv, score.as_ref())?;
            let latent = latent_all.narrow(0, row, 1)?;
            let meta = TokenMeta {
                pos: &step.pos,
                slot: &step.slot,
            };
            let (kv_state, score_state) = source.carry_pool();
            idx::compress_finish_dcp(
                &CompressFinish {
                    kv: &kv,
                    score: score.as_ref(),
                    norm_w: &comp.norm,
                    rope: &self.rope.index,
                    meta,
                    state: (ratio == Ratio::Two).then_some((kv_state, score_state)),
                    cache: source.kv.pool(),
                    latent: Some(&latent),
                    ratio,
                    eps: self.eps,
                },
                self.shared.dcp_size,
                self.shared.dcp_rank,
            )?;
        }
        let keys_all = project_f32(&latent_all, fast_wk, wk)?;
        for (row, ((seq, step), added)) in states.iter_mut().zip(steps).zip(new_groups).enumerate()
        {
            let source = seq
                .sources
                .get_mut(&layer)
                .ok_or_else(|| missing("no source state", layer))?;
            let keys = keys_all.narrow(0, row, 1)?;
            let meta = TokenMeta {
                pos: &step.pos,
                slot: &step.slot,
            };
            idx::index_k_finish_dcp(
                &keys,
                k_norm,
                &self.rope.index,
                meta,
                source.index_k.pool(),
                ratio,
                self.eps,
                self.shared.dcp_size,
                self.shared.dcp_rank,
            )?;
            source.pushed += 1;
            source.kv.advance(added)?;
            source.index_k.advance(added)?;
        }
        Ok(())
    }

    fn project_index_batch(
        &self,
        attn: &Attention,
        x16: &Tensor,
        qr: &Tensor,
    ) -> Result<IndexBatch> {
        let layer = attn.plan.index;
        let b = x16.dim(0)?;
        let (indexer, fast): (&Indexer, &DecodeIndexer) = attn
            .weights
            .indexer
            .as_ref()
            .zip(self.indexer.as_ref())
            .ok_or_else(|| missing("no indexer", layer))?;
        let weights = project_f32(x16, &fast.proj, &indexer.proj)
            .map_err(|e| e.context("indexer head weights"))?;
        let raw = project_index_queries(qr, &fast.wq_b)
            .map_err(|e| e.context("indexer queries"))?
            .reshape((b, INDEX_HEADS, INDEX_DIM))?;
        Ok(IndexBatch { weights, raw })
    }

    /// Runs the compressor when the layer owns one, then yields the compressed KV pool and the selection of its entries.
    fn compressed(
        &self,
        call: &Call,
        qr: &Tensor,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<(Tensor, Tensor)> {
        let Call {
            attn, x16, start, ..
        } = *call;
        let plan = &attn.plan;
        let tokens = x16.dim(0)?;
        let shared_x32 = (tokens > DECODE_ROWS && plan.owns_compressor() && plan.has_indexer())
            .then(|| x16.to_dtype(DType::F32))
            .transpose()?;
        if plan.owns_compressor() {
            self.compress_with_f32(call, shared_x32.as_ref(), state)?;
        }
        self.finish_selection(attn, start + tokens, frame, state, |kcache, frame| {
            self.select_with_f32(call, shared_x32.as_ref(), qr, kcache, frame)
        })
    }

    fn finish_selection(
        &self,
        attn: &Attention,
        end: usize,
        frame: &mut Frame,
        state: &SeqState,
        select: impl FnOnce(&Tensor, &mut Frame) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let plan = &attn.plan;
        let layer = plan.index;
        let kv_source = plan
            .kv_source
            .ok_or_else(|| missing("no KV source", layer))?;
        let source = state
            .sources
            .get(&kv_source)
            .ok_or_else(|| missing("the KV source has no state in this segment", layer))?;
        if source.kv.len() != source.local_entry_count(end) {
            candle_core::bail!(
                "layer {layer}: {} compressed entries for {end} positions at ratio {} (dcp {}/{})",
                source.kv.len(),
                plan.compress_ratio,
                self.shared.dcp_rank,
                self.shared.dcp_size
            );
        }
        let comp = source.kv.pool().clone();
        if !plan.has_indexer() {
            let source_layer = plan
                .topk_source
                .ok_or_else(|| missing("no top-k source", layer))?;
            return match &frame.fast.selected {
                Some((owner, selected)) if *owner == source_layer => Ok((comp, selected.clone())),
                _ => Err(missing("the top-k source ran in another segment", layer)),
            };
        }
        let key_source = plan
            .index_k_source
            .and_then(|owner| state.sources.get(&owner))
            .ok_or_else(|| missing("no indexer keys in this segment", layer))?;
        let selected =
            select(key_source.index_k.pool(), frame).map_err(|e| e.context("attention indexer"))?;
        if self.shared.options.observe_selection {
            let idx = selected
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i32>()?;
            frame.topk.insert(layer, TopkRows { width: TOPK, idx });
        }
        frame.fast.selected = Some((layer, selected.clone()));
        Ok((comp, selected))
    }

    /// The indexer of one layer: head weights and queries, then the score and top-k kernels per tile of rows.
    fn select_with_f32(
        &self,
        call: &Call,
        x32: Option<&Tensor>,
        qr: &Tensor,
        kcache: &Tensor,
        frame: &mut Frame,
    ) -> Result<Tensor> {
        self.select_with_mode_f32(call, x32, qr, kcache, frame, IndexProjection::Auto)
    }

    fn select_with_mode(
        &self,
        call: &Call,
        qr: &Tensor,
        kcache: &Tensor,
        frame: &mut Frame,
        projection: IndexProjection,
    ) -> Result<Tensor> {
        self.select_with_mode_f32(call, None, qr, kcache, frame, projection)
    }

    fn select_with_mode_f32(
        &self,
        call: &Call,
        x32: Option<&Tensor>,
        qr: &Tensor,
        kcache: &Tensor,
        frame: &mut Frame,
        projection: IndexProjection,
    ) -> Result<Tensor> {
        let Call {
            attn,
            x16,
            start,
            step,
        } = *call;
        let layer = attn.plan.index;
        let tokens = x16.dim(0)?;
        let (indexer, fast): (&Indexer, &DecodeIndexer) = attn
            .weights
            .indexer
            .as_ref()
            .zip(self.indexer.as_ref())
            .ok_or_else(|| missing("no indexer", layer))?;

        let weights = match projection {
            IndexProjection::Auto => project_f32_cached(x16, x32, &fast.proj, &indexer.proj),
            IndexProjection::ConePrefill => {
                cone::project_prefill(x16, |x| linear_f32(&x.to_dtype(DType::F32)?, &indexer.proj))
            }
            IndexProjection::StableSpPrefill => {
                sp::project_stable(&x16.to_dtype(DType::F32)?, &indexer.proj)
            }
        }
        .map_err(|e| e.context("indexer head weights"))?;
        let raw = match projection {
            IndexProjection::Auto => project_index_queries(qr, &fast.wq_b),
            IndexProjection::ConePrefill => {
                cone::project_prefill(qr, |x| x.matmul(&fast.wq_b.t()?))
            }
            IndexProjection::StableSpPrefill => sp::project_stable(qr, &fast.wq_b),
        }
        .map_err(|e| e.context("indexer queries"))?
        .reshape((tokens, INDEX_HEADS, INDEX_DIM))?;

        self.select_projected(
            &SelectProjected {
                attn,
                start,
                step,
                weights: &weights,
                raw: &raw,
                kcache,
                prefill: projection == IndexProjection::ConePrefill,
            },
            frame,
        )
    }

    fn select_projected(&self, args: &SelectProjected<'_>, frame: &mut Frame) -> Result<Tensor> {
        let SelectProjected {
            attn,
            start,
            step,
            weights,
            raw,
            kcache,
            prefill,
        } = *args;
        let plan = &attn.plan;
        let layer = plan.index;
        let tokens = weights.dim(0)?;
        let device = weights.device();
        let ratio = Ratio::try_from(plan.compress_ratio)?;
        let scratch = self.shared.scratch(ratio)?;
        let role = if plan.is_candidate_source {
            IndexRole::CandidateSource
        } else if plan.uses_candidates {
            IndexRole::Reindex
        } else {
            IndexRole::Full
        };

        #[cfg(test)]
        super::prefill_probe::record(
            layer,
            "index_query_weights",
            super::prefill_probe::Scope::Local,
            start,
            weights,
        )?;
        #[cfg(test)]
        super::prefill_probe::record(
            layer,
            "index_query_raw",
            super::prefill_probe::Scope::Local,
            start,
            raw,
        )?;
        // Safety: the kernels write every element.
        let iq = unsafe { Tensor::empty((tokens, INDEX_HEADS, INDEX_DIM), DType::F16, device)? };
        idx::index_q_finish(raw, &self.rope.index, &step.pos, &iq)?;
        #[cfg(test)]
        super::prefill_probe::record(
            layer,
            "index_query_rope",
            super::prefill_probe::Scope::Local,
            start,
            &iq,
        )?;
        let selected = unsafe { Tensor::empty((tokens, TOPK), DType::I32, device)? };

        let tile = if !prefill && tokens <= DECODE_ROWS {
            tokens
        } else {
            self.shared.options.index_tile
        };
        let save_candidates = frame.fast.saves_candidates(prefill, tokens > tile);
        let direct_candidates = self.shared.direct_decode_candidates
            && frame.fast.isolate_decode_candidates
            && !prefill
            && tokens == 1;
        match role {
            IndexRole::CandidateSource => {
                frame.fast.candidates = save_candidates
                    .then(|| Tensor::zeros((tokens, CAND_BLOCKS), DType::I32, device))
                    .transpose()?;
                frame.fast.candidates_ready = true;
            }
            IndexRole::Reindex if !frame.fast.candidates_ready => {
                return Err(missing("no candidate pool from the source layer", layer));
            }
            _ => {}
        }
        let selected_scores = (self.shared.dcp_size == 2 && self.shared.dcp_comm.is_some())
            .then(|| unsafe { Tensor::empty((tokens, TOPK), DType::F32, device) })
            .transpose()?;
        let ratio_usize = plan.compress_ratio;
        for begin in (0..tokens).step_by(tile) {
            let len = tile.min(tokens - begin);
            let full_visible = ((start + begin + len) / ratio_usize).max(1);
            let max_visible = (role != IndexRole::Reindex).then_some(
                dcp_local_entries(
                    full_visible,
                    self.shared.dcp_size,
                    self.shared.dcp_rank,
                    CAND_BLOCK,
                )
                .max(1),
            );
            let pos = step.pos.narrow(0, begin, len)?;
            let slot = step.slot.narrow(0, begin, len)?;
            let iq_tile = iq.narrow(0, begin, len)?;
            let weights_tile = weights.narrow(0, begin, len)?;
            let selected_tile = selected.narrow(0, begin, len)?;
            let inputs = IndexInputs {
                iq: &iq_tile,
                w: &weights_tile,
                kcache,
                meta: TokenMeta {
                    pos: &pos,
                    slot: &slot,
                },
                ratio,
                group: if len > 1 && role != IndexRole::Reindex {
                    TileGroup::Prefill
                } else {
                    TileGroup::Decode
                },
            };
            let saved = frame.fast.candidates.as_ref().filter(|_| save_candidates);
            let copied = saved.filter(|_| !direct_candidates);
            if let (IndexRole::Reindex, Some(candidates)) = (role, copied) {
                copy_rows_i32(candidates, begin, scratch.candidates(), 0, len)?;
            }
            if let Some(scores_all) = &selected_scores {
                let scores_tile = scores_all.narrow(0, begin, len)?;
                idx::index_select_dcp(
                    role,
                    &inputs,
                    scratch,
                    &selected_tile,
                    &scores_tile,
                    saved.filter(|_| direct_candidates),
                    max_visible,
                    self.shared.dcp_size,
                    self.shared.dcp_rank,
                )
                .map_err(|e| e.context("indexer dcp score and top-k"))?;
            } else {
                idx::index_select_with_bounds(
                    role,
                    &inputs,
                    scratch,
                    &selected_tile,
                    saved.filter(|_| direct_candidates),
                    max_visible,
                )
                .map_err(|e| e.context("indexer score and top-k"))?;
            }
            if let (IndexRole::CandidateSource, Some(candidates)) = (role, copied) {
                copy_rows_i32(scratch.candidates(), 0, candidates, begin, len)?;
            }
        }
        if let (Some(scores_local), Some(dcp_comm)) = (&selected_scores, &self.shared.dcp_comm) {
            let filtered = unsafe { Tensor::empty((tokens, TOPK), DType::I32, device)? };
            let chunk_max = dcp_comm.max_rows().max(1);
            for begin in (0..tokens).step_by(chunk_max) {
                let len = chunk_max.min(tokens - begin);
                let idx_loc = selected.narrow(0, begin, len)?;
                let sc_loc = scores_local.narrow(0, begin, len)?;
                let (idx_rem, sc_rem) = dcp_comm.exchange_topk(&idx_loc, &sc_loc)?;
                let out_tile = filtered.narrow(0, begin, len)?;
                idx::dcp2_topk_merge(
                    &idx_loc,
                    &sc_loc,
                    &idx_rem,
                    &sc_rem,
                    &out_tile,
                    self.shared.dcp_rank,
                )?;
            }
            return Ok(filtered);
        }
        Ok(selected)
    }
}

/// The parts side by side along dimension 1 as one contiguous tensor (`Tensor::cat` on that dimension returns a transposed view).
fn join_dim1(parts: &[Tensor]) -> Result<Tensor> {
    if let [only] = parts {
        return Ok(only.clone());
    }
    let first = parts
        .first()
        .ok_or_else(|| candle_core::Error::msg("nothing to join"))?;
    let mut dims = first.dims().to_vec();
    dims[1] = parts.iter().map(|part| part.dims()[1]).sum();
    // Safety: the parts cover every column.
    let joined = unsafe { Tensor::empty(dims, first.dtype(), first.device())? };
    mistralrs_quant::v100_retain_capture_tensors(parts.iter().chain([&joined]))?;
    let mut at = 0;
    for part in parts {
        let contiguous = part.contiguous()?;
        mistralrs_quant::v100_retain_capture_tensors([&contiguous])?;
        joined.slice_set(&contiguous, 1, at)?;
        at += part.dims()[1];
    }
    Ok(joined)
}

/// `o` (`[T, local_heads * head_dim]` f16 after the FP8 round trip) through the block-diagonal `wo_a`, one projection per local
/// group, joined to `[T, groups * rank]`.
fn project_groups(attn: &Attention, o: &Tensor) -> Result<Tensor> {
    let w = &attn.weights;
    let tokens = o.dim(0)?;
    let width = o.dim(1)? / w.wo_a.len();
    let parts = w
        .wo_a
        .iter()
        .enumerate()
        .map(|(group, proj)| {
            let slice = o.narrow(1, group * width, width)?;
            let slice = if tokens == 1 {
                slice
            } else {
                slice.contiguous()?
            };
            project16(proj, &slice)
        })
        .collect::<Result<Vec<_>>>()?;
    join_dim1(&parts)
}

/// Uploads the positions, slots and attention rows of a call. A graph-captured step fills persistent buffers of the same
/// layout instead, since a host copy cannot be captured.
pub(crate) fn upload_step(
    start: usize,
    tokens: usize,
    ring_valid: usize,
    device: &Device,
) -> Result<StepMeta> {
    let positions = (start..start + tokens)
        .map(|position| {
            i32::try_from(position)
                .map_err(|_| candle_core::Error::msg(format!("position {position} is past i32")))
        })
        .collect::<Result<Vec<_>>>()?;
    let rows = dsv41_attn::run_rows(SEQUENCE_SLOT, start, tokens, ring_valid);
    Ok(StepMeta {
        start,
        tokens,
        ring_valid,
        pos: Tensor::from_vec(positions, tokens, device)?,
        slot: Tensor::from_vec(vec![SEQUENCE_SLOT as i32; tokens], tokens, device)?,
        rows: dsv41_attn::meta_tensor(&rows, device)?,
    })
}

/// Switches every attention layer of the segment to the device path.
pub(crate) fn install(model: &mut Deepseek41Model, options: FastOptions) -> Result<()> {
    let device = model.device.clone();
    let hidden_size = model.config.hidden_size;
    let dcp_size = model.tp.dcp_size;
    let dcp_rank = model.tp.dcp_rank;
    #[cfg(feature = "nccl")]
    let dcp_comm = if dcp_size == 2 {
        dsv41_attn::Dsv41DcpPairComm::try_new(model.reduce.comm(), &device)?
    } else {
        None
    };
    #[cfg(not(feature = "nccl"))]
    let dcp_comm = None;
    let attentions = model
        .blocks
        .iter_mut()
        .map(|block| &mut block.attn)
        .collect();
    install_attentions_with_dcp(
        attentions,
        &device,
        options,
        hidden_size,
        dcp_size,
        dcp_rank,
        dcp_comm,
    )
}

/// Gives the layers one shared scratch and one rotary table per frequency set, and switches them to the device path.
pub(crate) fn install_attentions(
    attentions: Vec<&mut Attention>,
    device: &Device,
    options: FastOptions,
    hidden_size: usize,
) -> Result<()> {
    install_attentions_with_dcp(attentions, device, options, hidden_size, 1, 0, None)
}

fn install_attentions_with_dcp(
    attentions: Vec<&mut Attention>,
    device: &Device,
    options: FastOptions,
    hidden_size: usize,
    dcp_size: usize,
    dcp_rank: usize,
    dcp_comm: Option<Arc<dsv41_attn::Dsv41DcpPairComm>>,
) -> Result<()> {
    if !device.is_cuda() {
        candle_core::bail!("the fast attention backend runs on a CUDA device");
    }
    let ratios: Vec<usize> = attentions
        .iter()
        .map(|attn| attn.plan.compress_ratio)
        .collect();
    let shared = Arc::new(FastShared::new(
        device,
        options,
        &ratios,
        hidden_size,
        dcp_size,
        dcp_rank,
        dcp_comm,
    )?);
    let mut tables: HashMap<Vec<u32>, Arc<RopeTables>> = HashMap::new();
    for attn in attentions {
        let key: Vec<u32> = attn.rope.freqs().iter().map(|f| f.to_bits()).collect();
        let rope = match tables.get(&key) {
            Some(rope) => rope.clone(),
            None => {
                let rope = Arc::new(RopeTables::new(device, &attn.rope, options.max_positions)?);
                tables.insert(key, rope.clone());
                rope
            }
        };
        let fast = FastAttn::new(attn, shared.clone(), rope)?;
        attn.engine = AttnEngine::Fast(Box::new(fast));
    }
    Ok(())
}

#[cfg(test)]
mod env_default_tests {
    use super::*;

    #[test]
    fn env_flag_defaults_and_rejects_invalid_values() -> Result<()> {
        assert!(parse_env_flag_value(PACKED_MAIN_KV_ENV, None, true)?);
        assert!(!parse_env_flag_value(PACKED_MAIN_KV_ENV, None, false)?);
        assert!(parse_env_flag_value(PACKED_MAIN_KV_ENV, Some("1"), false)?);
        assert!(!parse_env_flag_value(PACKED_MAIN_KV_ENV, Some("0"), true)?);
        for bad in ["", "true", "2"] {
            assert!(parse_env_flag_value(PACKED_MAIN_KV_ENV, Some(bad), true).is_err());
        }

        assert_eq!(
            shared_hc_index_policy_from(None, true, true)?,
            (true, false)
        );
        assert_eq!(
            shared_hc_index_policy_from(None, true, false)?,
            (false, false)
        );
        assert_eq!(
            shared_hc_index_policy_from(None, false, true)?,
            (false, false)
        );
        assert_eq!(
            shared_hc_index_policy_from(Some("0"), true, true)?,
            (false, false)
        );
        assert_eq!(
            shared_hc_index_policy_from(Some("1"), false, true)?,
            (true, true)
        );
        assert!(shared_hc_index_policy_from(Some("1"), true, false).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod batch_decode_tests {
    use candle_nn::Linear;
    use mistralrs_quant::{QuantMethodConfig, UnquantLinear};

    use super::*;
    use crate::models::deepseek41::{
        attn::{AttnSettings, AttnWeights},
        compress::Compressor,
        config::{tests::flash_config, Deepseek41Config, LayerPlan, TpPlan},
    };

    const BATCH_LAYERS: [usize; 6] = [0, 2, 3, 20, 24, 25];
    const BATCH_PROMPTS: [usize; 4] = [140, 141, 142, 145];
    const BATCH_TP_RANKS: usize = 4;
    const BATCH_MAX_POS: usize = 512;
    const BATCH_INDEX_TILE: usize = 256;
    const BATCH_STEPS: usize = 3;
    const BATCH_REL_L2_LIMIT: f64 = 3e-2;
    const BATCH_NORM_SCALE: f32 = 0.3;
    const BATCH_INPUT_SCALE: f32 = 1.2;
    const BATCH_SEED: u64 = 0x736f_6d65_7073_6575;
    const BATCH_STEP_SALT: u64 = 0x4242;

    struct Rng(u64);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }

        fn tensor(&mut self, shape: &[usize], scale: f32, device: &Device) -> Result<Tensor> {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|_| self.next_f32() * scale).collect();
            Tensor::from_vec(values, shape.to_vec(), device)
        }

        fn norm(&mut self, width: usize, device: &Device) -> Result<Tensor> {
            (self.tensor(&[width], BATCH_NORM_SCALE, device)? + 1.0)?.contiguous()
        }
    }

    fn f16_linear(weight: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight.to_dtype(DType::F16)?, None)),
        )?))
    }

    fn build_fast_layers(
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        fold_decode: bool,
        device: &Device,
    ) -> Result<Vec<Attention>> {
        let tp = TpPlan::new(config, 0, BATCH_TP_RANKS).unwrap();
        let (hidden, d, q_rank) = (config.hidden_size, config.head_dim, config.q_lora_rank);
        let heads = tp.local_heads(config).len();
        let groups = tp.local_groups(config).len();
        let group_width = heads * d / groups;
        let fan = |n: usize| 1.0 / (n as f32).sqrt();
        let mut layers = Vec::with_capacity(BATCH_LAYERS.len());
        for layer in BATCH_LAYERS {
            let plan = &plans[layer];
            let mut rng = Rng(BATCH_SEED ^ (layer as u64 + 1).wrapping_mul(0x1000_0000_01b3));
            let wo_a = (0..groups)
                .map(|_| {
                    let w =
                        rng.tensor(&[config.o_lora_rank, group_width], fan(group_width), device)?;
                    f16_linear(&w)
                })
                .collect::<Result<Vec<_>>>()?;
            let compressor = plan
                .owns_compressor()
                .then(|| -> Result<Compressor> {
                    Ok(Compressor {
                        wkv: rng.tensor(&[d, hidden], fan(hidden), device)?,
                        wgate: (plan.compress_ratio > 1)
                            .then(|| rng.tensor(&[d, hidden], fan(hidden), device))
                            .transpose()?,
                        norm: rng.norm(d, device)?,
                        ratio: plan.compress_ratio,
                        eps: config.rms_norm_eps,
                    })
                })
                .transpose()?;
            let indexer = plan
                .has_indexer()
                .then(|| -> Result<Indexer> {
                    let width = config.index_n_heads * config.index_head_dim;
                    Ok(Indexer {
                        wq_b: rng
                            .tensor(&[width, q_rank], fan(q_rank), device)?
                            .to_dtype(DType::F16)?,
                        proj: rng.tensor(&[config.index_n_heads, hidden], fan(hidden), device)?,
                        wk: (plan.mode == AttnMode::Full)
                            .then(|| rng.tensor(&[config.index_head_dim, d], fan(d), device))
                            .transpose()?,
                        k_norm: (plan.mode == AttnMode::Full)
                            .then(|| rng.norm(config.index_head_dim, device))
                            .transpose()?,
                        heads: config.index_n_heads,
                        head_dim: config.index_head_dim,
                        act: DType::F16,
                        eps: config.rms_norm_eps,
                    })
                })
                .transpose()?;
            let wq_a = rng.tensor(&[q_rank, hidden], fan(hidden), device)?;
            let wq_b = rng.tensor(&[heads * d, q_rank], fan(q_rank), device)?;
            let wkv = rng.tensor(&[d, hidden], fan(hidden), device)?;
            let wo_b = rng.tensor(
                &[hidden, groups * config.o_lora_rank],
                fan(groups * config.o_lora_rank),
                device,
            )?;
            layers.push(Attention {
                plan: plan.clone(),
                weights: AttnWeights {
                    wq_a: f16_linear(&wq_a)?,
                    q_norm: rng.norm(q_rank, device)?,
                    wq_b: f16_linear(&wq_b)?,
                    wkv: f16_linear(&wkv)?,
                    kv_norm: rng.norm(d, device)?,
                    wo_a,
                    wo_b: f16_linear(&wo_b)?,
                    sinks: rng.tensor(&[heads], 1.0, device)?,
                    compressor,
                    indexer,
                },
                settings: AttnSettings {
                    local_heads: heads,
                    head_dim: d,
                    window: config.window_size,
                    eps: config.rms_norm_eps,
                    index_topk: config.index_topk,
                    candidate_topk_blocks: config.candidate_topk_blocks,
                    candidate_block_size: config.candidate_block_size,
                },
                rope: RopeSpec::for_layer(config, plan.compress_ratio),
                engine: AttnEngine::Reference,
            });
        }
        install_attentions(
            layers.iter_mut().collect(),
            device,
            FastOptions {
                max_positions: BATCH_MAX_POS,
                index_tile: BATCH_INDEX_TILE,
                observe_selection: true,
                fold_decode,
                grouped_output: false,
            },
            config.hidden_size,
        )?;
        Ok(layers)
    }

    fn rel_l2(a: &Tensor, b: &Tensor) -> Result<f64> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in av.iter().zip(&bv) {
            num += f64::from(x - y).powi(2);
            den += f64::from(*y).powi(2);
        }
        Ok((num / den.max(f64::MIN_POSITIVE)).sqrt())
    }

    #[test]
    fn fast_forward_batch_matches_per_row_decode() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let config = flash_config();
        let plans = config.layer_plans().unwrap();
        let range = BATCH_LAYERS[0]..BATCH_LAYERS[BATCH_LAYERS.len() - 1] + 1;
        for fold_decode in [true, false] {
            let layers = build_fast_layers(&config, &plans, fold_decode, &device)?;
            let prefill_one = |lane: usize, prompt: usize| -> Result<SeqState> {
                let mut state =
                    SeqState::new(&config, &plans, range.clone(), BATCH_MAX_POS, &device)?;
                let mut rng = Rng(BATCH_SEED ^ ((lane as u64 + 1) << 20));
                let mut frame = Frame::default();
                for attn in &layers {
                    let x =
                        rng.tensor(&[prompt, config.hidden_size], BATCH_INPUT_SCALE, &device)?;
                    attn.forward(&x, 0, &mut frame, &mut state)?;
                }
                state.position = prompt;
                Ok(state)
            };
            let mut batched: Vec<SeqState> = BATCH_PROMPTS
                .iter()
                .enumerate()
                .map(|(lane, &prompt)| prefill_one(lane, prompt))
                .collect::<Result<_>>()?;
            let mut solo: Vec<SeqState> = BATCH_PROMPTS
                .iter()
                .enumerate()
                .map(|(lane, &prompt)| prefill_one(lane, prompt))
                .collect::<Result<_>>()?;
            let mut rng = Rng(BATCH_SEED ^ BATCH_STEP_SALT);
            for _ in 0..BATCH_STEPS {
                let mut batch_frames: Vec<Frame> = (0..BATCH_PROMPTS.len())
                    .map(|_| {
                        let mut frame = Frame::default();
                        frame.fast.isolate_decode_candidates = true;
                        frame
                    })
                    .collect();
                let mut solo_frames: Vec<Frame> = (0..BATCH_PROMPTS.len())
                    .map(|_| {
                        let mut frame = Frame::default();
                        frame.fast.isolate_decode_candidates = true;
                        frame
                    })
                    .collect();
                for attn in &layers {
                    let x = rng.tensor(
                        &[BATCH_PROMPTS.len(), config.hidden_size],
                        BATCH_INPUT_SCALE,
                        &device,
                    )?;
                    let mut state_refs: Vec<&mut SeqState> = batched.iter_mut().collect();
                    let got = attn.forward_batch(&x, &mut state_refs, &mut batch_frames)?;
                    let mut expected = Vec::with_capacity(BATCH_PROMPTS.len());
                    for (row, (seq, frame)) in solo.iter_mut().zip(&mut solo_frames).enumerate() {
                        let start = seq.position;
                        expected.push(attn.forward(&x.narrow(0, row, 1)?, start, frame, seq)?);
                    }
                    let expected = Tensor::cat(&expected, 0)?;
                    assert!(
                        rel_l2(&got, &expected)? < BATCH_REL_L2_LIMIT,
                        "layer {} fold={fold_decode}",
                        attn.plan.index
                    );
                }
                for (bf, sf) in batch_frames.iter().zip(&solo_frames) {
                    assert_eq!(bf.topk, sf.topk);
                }
                for seq in &mut batched {
                    seq.position += 1;
                }
                for seq in &mut solo {
                    seq.position += 1;
                }
            }
            for (a, b) in batched.iter().zip(&solo) {
                for attn in &layers {
                    let idx = attn.plan.index;
                    assert!(
                        rel_l2(a.windows[&idx].buffer(), b.windows[&idx].buffer())?
                            < BATCH_REL_L2_LIMIT
                    );
                    if let Some(sa) = a.sources.get(&idx) {
                        let sb = &b.sources[&idx];
                        assert_eq!(
                            (sa.pushed, sa.kv.len(), sa.index_k.len()),
                            (sb.pushed, sb.kv.len(), sb.index_k.len())
                        );
                        assert!(rel_l2(&sa.kv.view()?, &sb.kv.view()?)? < BATCH_REL_L2_LIMIT);
                        assert!(
                            rel_l2(&sa.index_k.view()?, &sb.index_k.view()?)? < BATCH_REL_L2_LIMIT
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
