use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::Linear;
use mistralrs_quant::{
    distributed::SumAllReduce, Comm, QuantMethod, QuantMethodConfig, Shard, ShardedVarBuilder,
    UnquantLinear,
};

#[cfg(feature = "v100")]
use super::spec::MAX_VERIFY_ROWS;
use super::{
    config::{Glm5NextConfig, Glm5NextKvFormat},
    kda::load_linear_with_shard,
    moe_nvfp4::Glm5NextTpRank,
};
#[cfg(feature = "v100")]
use crate::v100::glm5_mla as kernels;

pub(crate) mod cold_tier;
pub(crate) mod index_plan;
pub mod probe;

use index_plan::IndexSharding;
#[cfg(feature = "v100")]
use index_plan::{IndexRoute, IndexStep, PrefillPass};
use mistralrs_quant::distributed::AllGather;
use probe::MlaProbe;
#[cfg(feature = "v100")]
use probe::{MlaIndexWork, MlaMark, MlaPass, MlaPhase};

use super::tuning::{glm5_next_tuning, DecodeRows, IndexDecode, IndexShard};
#[cfg(feature = "v100")]
use crate::v100::glm5_mla_index as index_kernels;

// Tokens per sequence a `Default` cache allocates on first use (or the first call's length when longer).
const DEFAULT_CACHE_TOKENS: usize = 16_384;
// Rows of one prefill step; bounds the step's score and attention scratch.
const PREFILL_ROWS: usize = 8192;
// Long contexts take fewer rows per step so that the f32 indexer scores (one per row per visible pool) stay this small, and
// smaller still when the cache holds many token slots (all sequences of a layer) and leaves little room for them.
#[cfg(feature = "v100")]
const PREFILL_SCORE_BYTES: usize = 128 << 20;
#[cfg(feature = "v100")]
const PREFILL_SCORE_BYTES_TIGHT: usize = 32 << 20;
#[cfg(feature = "v100")]
const TIGHT_CACHE_SLOTS: usize = 1 << 19;
#[cfg(feature = "v100")]
const STAGED_I8_TIGHT_CACHE_SLOTS: usize = 1 << 20;
// A step whose rows see too few pools to share their index is scored whole by every rank, within the tight scratch.
#[cfg(feature = "v100")]
const _: () = assert!(
    index_plan::KPOOL == kernels::KPOOL
        && index_plan::TOPK_POOLS == kernels::TOPK_POOLS
        && PREFILL_ROWS * index_plan::ROW_SHARE_MIN_POOLS * std::mem::size_of::<f32>()
            <= PREFILL_SCORE_BYTES_TIGHT
);

/// The score scratch one prefill step may take for a cache of `slots` token slots per layer.
#[cfg(feature = "v100")]
pub(super) const fn prefill_score_bytes(slots: usize) -> usize {
    prefill_score_bytes_for(slots, false)
}

#[cfg(feature = "v100")]
const fn prefill_score_bytes_for(slots: usize, staged_i8: bool) -> usize {
    let limit = if staged_i8 {
        STAGED_I8_TIGHT_CACHE_SLOTS
    } else {
        TIGHT_CACHE_SLOTS
    };
    if slots > limit {
        PREFILL_SCORE_BYTES_TIGHT
    } else {
        PREFILL_SCORE_BYTES
    }
}

fn rms_norm_ref(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let inv_rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv_rms)?.broadcast_mul(weight)
}

fn layer_norm_ref(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let centered = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let inv_std = (centered.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    centered
        .broadcast_mul(&inv_std)?
        .broadcast_mul(weight)?
        .broadcast_add(bias)
}

// The reference rounds to f16 wherever the kernels store f16 when `mimic` is set, so both see the same inputs at each step.
fn f16_round(t: Tensor, mimic: bool) -> Result<Tensor> {
    if mimic {
        t.to_dtype(DType::F16)?.to_dtype(DType::F32)
    } else {
        Ok(t)
    }
}

/// The best `keep` entries of `scores` by (score descending, index ascending), in ascending index order.
fn top_pools(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    order.truncate(keep);
    order.sort_unstable();
    order
}

/// Projections that share an input, run as one GEMM over their stacked rows when every part is a plain dense weight.
pub(super) enum FusedProj {
    Merged {
        linear: Arc<dyn QuantMethod>,
        weight: Option<Tensor>,
    },
    Split(Vec<Arc<dyn QuantMethod>>),
}

impl FusedProj {
    fn new(parts: Vec<Arc<dyn QuantMethod>>, dtype: Option<DType>) -> Result<Self> {
        let dense: Option<Vec<Tensor>> = parts
            .iter()
            .map(|p| match p.unquant_weight_bias() {
                Some((w, None)) => Some(w),
                _ => None,
            })
            .collect();
        let Some(weights) = dense else {
            return Ok(Self::Split(parts));
        };
        let weights = weights
            .iter()
            .map(|w| dtype.map_or(Ok(w.clone()), |dt| w.to_dtype(dt)))
            .collect::<Result<Vec<_>>>()?;
        let weight = if weights.len() == 1 {
            weights[0].clone()
        } else {
            Tensor::cat(&weights, 0)?
        };
        let linear = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(weight.clone(), None),
        ))?);
        Ok(Self::Merged {
            linear,
            weight: Some(weight),
        })
    }

    // The merged projection as the dense decode kernels run a `role`; split parts keep their own layers.
    fn wrapped(self, role: super::dense::DenseRole) -> Result<Self> {
        Ok(match self {
            Self::Merged { linear, weight } => {
                let linear = super::dense::wrap(linear, role)?;
                let weight = weight.filter(|_| linear.unquant_weight_bias().is_some());
                Self::Merged { linear, weight }
            }
            split => split,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Merged { linear, .. } => linear.forward(x),
            Self::Split(parts) => {
                let outs = parts
                    .iter()
                    .map(|p| p.forward(x))
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&outs, D::Minus1)
            }
        }
    }

    fn forward_f32(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Merged {
                weight: Some(weight),
                ..
            } => x
                .to_dtype(DType::F32)?
                .broadcast_matmul(&weight.to_dtype(DType::F32)?.t()?),
            Self::Merged {
                linear,
                weight: None,
            } => {
                let weight = linear.dequantize_w()?;
                x.to_dtype(DType::F32)?
                    .broadcast_matmul(&weight.to_dtype(DType::F32)?.t()?)
            }
            Self::Split(_) => self.forward(x)?.to_dtype(DType::F32),
        }
    }

    #[cfg(feature = "v100")]
    fn linear(&self) -> Option<&dyn QuantMethod> {
        match self {
            Self::Merged { linear, .. } => Some(linear.as_ref()),
            Self::Split(_) => None,
        }
    }
}

/// Per-token reference state (f32): what the latent cache, the indexer keys and the k-pool gates hold.
#[derive(Debug, Clone)]
struct RefTokens {
    /// `[b, n, kv_lora_rank]`
    latent: Tensor,
    /// `[b, n, index_head_dim]`
    k_idx: Tensor,
    /// `[b, n, index_head_dim]`
    gate: Tensor,
}

/// Per-query reference inputs (f32).
struct RefQueries {
    /// `[b, s, heads, kv_lora_rank]`, q_nope absorbed into the latent, unscaled.
    q_abs: Tensor,
    /// `[b, s, index_n_heads, index_head_dim]`
    q_idx: Tensor,
    /// `[b, s, index_n_heads]`, scaled.
    w_idx: Tensor,
}

#[derive(Clone, Copy, Debug)]
struct RefRow {
    batch: usize,
    query: usize,
    pos: usize,
}

struct RefSelection {
    /// Selected pools in ascending order, `None` when the row sees at most `index_topk / kpool` pools (all of them).
    pools: Option<Vec<u32>>,
    /// The row's index score of every visible pool when it selects.
    scores: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(super) enum MlaSpan {
    #[cfg(feature = "v100")]
    Latent {
        format: Glm5NextKvFormat,
        latent: Tensor,
        kpool: Option<Tensor>,
    },
    Reference {
        latent: Tensor,
        k_idx: Tensor,
        gate: Tensor,
    },
}

#[derive(Debug, Clone)]
pub(super) enum MlaRing {
    #[cfg(feature = "v100")]
    Latent(Tensor),
    Reference,
}

pub(super) struct MlaRestore<'a> {
    pub blocks: &'a [&'a MlaSpan],
    pub tail: Option<&'a MlaSpan>,
    pub ring: &'a MlaRing,
    pub pos: usize,
    pub target_capacity: usize,
}

#[derive(Debug, Clone)]
enum MlaStore {
    #[cfg(feature = "v100")]
    Latent(kernels::LatentCache),
    Reference(RefTokens),
}

/// Per-layer MLA state of a batch of sequences of equal length. On the V100 kernels it is a fixed-capacity device cache
/// allocated on first use (`with_capacity`, or `DEFAULT_CACHE_TOKENS`); clones share those buffers.
#[derive(Debug, Clone, Default)]
pub struct Glm5NextMlaCache {
    capacity: Option<usize>,
    format: Glm5NextKvFormat,
    staged: bool,
    dcp: Option<(usize, usize)>,
    seqlen: usize,
    restore_len: Option<usize>,
    store: Option<MlaStore>,
    #[cfg(feature = "v100")]
    tier: Option<cold_tier::ColdLatentTier>,
    device_past: Option<Tensor>,
    verify_rows: Option<usize>,
    #[cfg(feature = "cuda")]
    pending_restore_event: Option<std::sync::Arc<crate::cuda::pinned_arena::RawDmaEvent>>,
    #[cfg(all(test, feature = "v100"))]
    fake_quant: Option<kernels::FakeQuant>,
}

impl Glm5NextMlaCache {
    pub fn with_capacity(tokens: usize) -> Self {
        Self::with_format(tokens, Glm5NextKvFormat::default())
    }

    pub fn with_format(tokens: usize, format: Glm5NextKvFormat) -> Self {
        Self {
            capacity: Some(tokens),
            format,
            ..Self::default()
        }
    }

    pub(super) fn with_stage_format(
        tokens: Option<usize>,
        format: Glm5NextKvFormat,
        staged: bool,
    ) -> Self {
        Self {
            capacity: tokens,
            format,
            staged,
            ..Self::default()
        }
    }

    pub fn with_dcp(mut self, dcp_size: usize, dcp_rank: usize) -> Self {
        self.dcp = (dcp_size > 1).then_some((dcp_size, dcp_rank));
        self
    }

    pub(crate) fn dcp_geometry(&self) -> (usize, usize) {
        self.dcp.unwrap_or((1, 0))
    }

    /// A cache of the default capacity stored as `format`.
    pub fn default_with_format(format: Glm5NextKvFormat) -> Self {
        Self {
            format,
            ..Self::default()
        }
    }

    pub fn seqlen(&self) -> usize {
        self.seqlen
    }

    pub(super) fn uses_latent_store(&self) -> bool {
        if self.dcp.is_some() {
            return false;
        }
        #[cfg(feature = "v100")]
        if self.tier.is_some() {
            return false;
        }
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(_)) => true,
            _ => false,
        }
    }

    // Allows discardable and tree verify on HBM-resident ColdLatentTier while keeping prefix_cache flat-only.
    #[cfg(feature = "v100")]
    pub(super) fn supports_direct_latent_verify(&self) -> bool {
        if self.dcp.is_some() || self.has_evicted_cold_blocks() {
            return false;
        }
        matches!(&self.store, Some(MlaStore::Latent(_)))
    }

    pub(crate) fn has_cold_tier(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.tier.is_some()
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub fn has_evicted_cold_blocks(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.tier
                .as_ref()
                .is_some_and(cold_tier::ColdLatentTier::has_evicted_cold_blocks)
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub fn has_sharded_kpool(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            matches!(&self.store, Some(MlaStore::Latent(s)) if s.kpool_shard_world() > 1)
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub fn prefetch_cold_layer_hint(&self, device: &Device) -> Result<()> {
        #[cfg(feature = "v100")]
        if let Some(tier) = &self.tier {
            return tier.prefetch_cold_layer_hint(device);
        }
        #[cfg(not(feature = "v100"))]
        let _ = device;
        Ok(())
    }

    pub fn can_stay_hot_for_tree(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.tier
                .as_ref()
                .is_none_or(|t| t.can_stay_hot_for_tree(self.seqlen))
        }
        #[cfg(not(feature = "v100"))]
        {
            true
        }
    }

    pub(super) fn can_capture(&self) -> bool {
        if self.dcp.is_some() {
            return false;
        }
        #[cfg(feature = "v100")]
        if self.tier.is_some() {
            return false;
        }
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(store)) => store.batch() == 1,
            Some(MlaStore::Reference(tokens)) => tokens.latent.dim(0).ok() == Some(1),
            None => false,
        }
    }

    // `Tensor::copy` clones the whole backing buffer of a view, so spans are cut out with `force_contiguous`.
    pub(super) fn capture_span(&self, start: usize, len: usize) -> Result<Option<MlaSpan>> {
        if len == 0 || start + len > self.seqlen {
            return Ok(None);
        }
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(store)) => {
                if store.batch() != 1 || !start.is_multiple_of(kernels::KPOOL) {
                    return Ok(None);
                }
                let latent = match &self.tier {
                    Some(tier) => tier.capture_span(start, len, store.kpool().device())?,
                    None => store.latent().narrow(1, start, len)?.force_contiguous()?,
                };
                let pools = len / kernels::KPOOL;
                let kpool = if pools > 0 {
                    Some(
                        store
                            .kpool()
                            .narrow(1, start / kernels::KPOOL, pools)?
                            .force_contiguous()?,
                    )
                } else {
                    None
                };
                Ok(Some(MlaSpan::Latent {
                    format: store.format(),
                    latent,
                    kpool,
                }))
            }
            Some(MlaStore::Reference(tokens)) => {
                if tokens.latent.dim(0)? != 1 {
                    return Ok(None);
                }
                Ok(Some(MlaSpan::Reference {
                    latent: tokens.latent.narrow(1, start, len)?.force_contiguous()?,
                    k_idx: tokens.k_idx.narrow(1, start, len)?.force_contiguous()?,
                    gate: tokens.gate.narrow(1, start, len)?.force_contiguous()?,
                }))
            }
            None => Ok(None),
        }
    }

    pub(super) fn capture_ring(&self) -> Result<Option<MlaRing>> {
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(store)) => {
                if store.batch() != 1 {
                    return Ok(None);
                }
                Ok(Some(MlaRing::Latent(store.ring().copy()?)))
            }
            Some(MlaStore::Reference(tokens)) => {
                if tokens.latent.dim(0)? != 1 {
                    return Ok(None);
                }
                Ok(Some(MlaRing::Reference))
            }
            None => Ok(None),
        }
    }

    pub(super) fn capture_zero_ring(&self) -> Result<Option<MlaRing>> {
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(store)) => {
                if store.batch() != 1 {
                    return Ok(None);
                }
                let ring = store.ring();
                Ok(Some(MlaRing::Latent(Tensor::zeros(
                    ring.dims(),
                    ring.dtype(),
                    ring.device(),
                )?)))
            }
            Some(MlaStore::Reference(tokens)) => {
                if tokens.latent.dim(0)? != 1 {
                    return Ok(None);
                }
                Ok(Some(MlaRing::Reference))
            }
            None => Ok(None),
        }
    }

    pub(super) fn prepare_restore(
        &mut self,
        pos: usize,
        target_capacity: usize,
        ring: &MlaRing,
    ) -> Result<()> {
        let _ = target_capacity;
        self.verify_rows = None;
        #[cfg(feature = "cuda")]
        if let Some(ev) = self.pending_restore_event.take() {
            let _ = ev.synchronize();
        }
        self.seqlen = 0;
        self.restore_len = Some(pos);
        match ring {
            #[cfg(feature = "v100")]
            MlaRing::Latent(ring_tensor) => {
                let device = ring_tensor.device().clone();
                let (dcp_size, dcp_rank) = self.dcp_geometry();
                let need = self
                    .capacity
                    .unwrap_or(DEFAULT_CACHE_TOKENS)
                    .max(target_capacity)
                    .max(pos);
                let reuse = matches!(
                    &self.store,
                    Some(MlaStore::Latent(c))
                        if c.batch() == 1
                            && c.capacity() >= need
                            && c.format() == self.format
                            && c.dcp_size() == dcp_size
                            && c.dcp_rank() == dcp_rank
                );
                if !reuse {
                    let (store, tier) = cold_tier::alloc_store_and_tier(
                        &device,
                        1,
                        need,
                        self.format,
                        dcp_size,
                        dcp_rank,
                    )?;
                    self.store = Some(MlaStore::Latent(store));
                    self.tier = tier;
                } else if let Some(tier) = &self.tier {
                    tier.reset();
                }
                let Some(MlaStore::Latent(store)) = &self.store else {
                    unreachable!("latent store was just initialized");
                };
                store.ring().slice_set(ring_tensor, 0, 0)?;
                Ok(())
            }
            MlaRing::Reference => {
                let reuse = matches!(
                    &self.store,
                    Some(MlaStore::Reference(r))
                        if r.latent.dim(0).ok() == Some(1)
                            && r.latent.dim(1).ok() == Some(pos)
                            && r.latent.is_contiguous()
                            && r.k_idx.is_contiguous()
                            && r.gate.is_contiguous()
                );
                if !reuse {
                    self.store = None;
                }
                Ok(())
            }
        }
    }

    pub(super) fn restore_span_at(&mut self, offset: usize, span: &MlaSpan) -> Result<usize> {
        let expected_pos = self.restore_len.ok_or_else(|| {
            candle_core::Error::Msg("MLA restore_span_at called before prepare_restore".into())
        })?;
        match span {
            #[cfg(feature = "v100")]
            MlaSpan::Latent {
                format,
                latent,
                kpool,
            } => {
                let Some(MlaStore::Latent(store)) = &self.store else {
                    candle_core::bail!("mismatched MLA store variant during latent restore");
                };
                if *format != store.format() {
                    candle_core::bail!("mismatched MLA KV format during latent restore");
                }
                if !offset.is_multiple_of(kernels::KPOOL) {
                    candle_core::bail!("unaligned MLA latent restore offset {offset}");
                }
                let len = latent.dim(1)?;
                if offset + len > expected_pos || expected_pos > store.capacity() {
                    candle_core::bail!(
                        "MLA latent restore span {offset}..{} exceeds target {expected_pos}",
                        offset + len
                    );
                }
                if let Some(tier) = &self.tier {
                    tier.restore_span_at(offset, latent, store.kpool().device())?;
                } else {
                    store.latent().slice_set(latent, 1, offset)?;
                }
                if let Some(kp) = kpool {
                    store.kpool().slice_set(kp, 1, offset / kernels::KPOOL)?;
                }
                Ok(len)
            }
            MlaSpan::Reference {
                latent,
                k_idx,
                gate,
            } => {
                let len = latent.dim(1)?;
                if offset + len > expected_pos {
                    candle_core::bail!(
                        "MLA reference restore span {offset}..{} exceeds target {expected_pos}",
                        offset + len
                    );
                }
                if self.store.is_none() {
                    if offset == 0 && len == expected_pos {
                        self.store = Some(MlaStore::Reference(RefTokens {
                            latent: latent.contiguous()?.copy()?,
                            k_idx: k_idx.contiguous()?.copy()?,
                            gate: gate.contiguous()?.copy()?,
                        }));
                        return Ok(len);
                    }
                    let dev = latent.device();
                    self.store = Some(MlaStore::Reference(RefTokens {
                        latent: Tensor::zeros(
                            (1, expected_pos, latent.dim(2)?),
                            latent.dtype(),
                            dev,
                        )?,
                        k_idx: Tensor::zeros((1, expected_pos, k_idx.dim(2)?), k_idx.dtype(), dev)?,
                        gate: Tensor::zeros((1, expected_pos, gate.dim(2)?), gate.dtype(), dev)?,
                    }));
                }
                let Some(MlaStore::Reference(ref_tokens)) = &self.store else {
                    candle_core::bail!("mismatched MLA store variant during reference restore");
                };
                ref_tokens
                    .latent
                    .slice_set(&latent.contiguous()?, 1, offset)?;
                ref_tokens
                    .k_idx
                    .slice_set(&k_idx.contiguous()?, 1, offset)?;
                ref_tokens.gate.slice_set(&gate.contiguous()?, 1, offset)?;
                Ok(len)
            }
        }
    }

    pub(super) fn finish_restore(&mut self, pos: usize) -> Result<()> {
        let expected = self.restore_len.take();
        if expected != Some(pos) {
            candle_core::bail!("MLA finish_restore position {pos} does not match {expected:?}");
        }
        match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(c)) => {
                if pos > c.capacity() {
                    candle_core::bail!(
                        "restored MLA latent position {pos} exceeds capacity {}",
                        c.capacity()
                    );
                }
            }
            Some(MlaStore::Reference(r)) => {
                if r.latent.dim(1)? != pos {
                    candle_core::bail!(
                        "restored MLA reference length {} does not match position {pos}",
                        r.latent.dim(1)?
                    );
                }
            }
            None if pos == 0 => {}
            None => candle_core::bail!("MLA finish_restore missing store for position {pos}"),
        }
        self.seqlen = pos;
        Ok(())
    }

    pub(super) fn restore_spans(&mut self, spec: MlaRestore<'_>) -> Result<()> {
        self.prepare_restore(spec.pos, spec.target_capacity, spec.ring)?;
        let mut offset = 0usize;
        for span in spec.blocks.iter().copied().chain(spec.tail) {
            offset += self.restore_span_at(offset, span)?;
        }
        if offset != spec.pos {
            candle_core::bail!(
                "restored MLA span total {offset} does not match checkpoint position {}",
                spec.pos
            );
        }
        self.finish_restore(spec.pos)
    }

    /// Single-token steps on the V100 kernels read their past length from this i32 `[1]` tensor, which the caller sets to
    /// [`Self::seqlen`] before each of them; see `decode_graph_bucket`.
    pub fn bind_device_past(&mut self, past: Option<Tensor>) {
        self.device_past = past;
    }

    /// Accounts for `tokens` tokens a replayed graph appended.
    pub fn advance(&mut self, tokens: usize) -> Result<()> {
        self.check_advance(tokens)?;
        self.commit_advance(tokens);
        Ok(())
    }

    pub(super) fn check_advance(&self, tokens: usize) -> Result<()> {
        let total = self.seqlen + tokens;
        let fits = match &self.store {
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(c)) => {
                if total <= c.capacity() {
                    if let Some(tier) = &self.tier {
                        tier.prepare_step(self.seqlen, tokens, c.kpool().device())?;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if !fits {
            candle_core::bail!(
                "GLM5 MLA cache cannot advance to {total} tokens without a forward on the V100 kernels"
            );
        }
        Ok(())
    }

    pub(super) fn commit_advance(&mut self, tokens: usize) {
        self.seqlen += tokens;
    }

    pub(super) fn set_seqlen(&mut self, seqlen: usize) {
        self.seqlen = seqlen;
    }

    pub fn reset(&mut self) {
        #[cfg(feature = "cuda")]
        {
            if let Some(ev) = self.pending_restore_event.take() {
                let _ = ev.synchronize();
            }
            #[cfg(feature = "v100")]
            if let Some(MlaStore::Latent(store)) = &self.store {
                let _ = crate::cuda::pinned_arena::order_compute_after_pending_cache_dma(
                    store.latent().device(),
                );
            }
        }
        self.seqlen = 0;
        self.restore_len = None;
        self.verify_rows = None;
        #[cfg(feature = "v100")]
        if let Some(tier) = &self.tier {
            tier.reset();
        }
        if matches!(self.store, Some(MlaStore::Reference(_))) {
            self.store = None;
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn set_pending_restore_event(
        &mut self,
        event: Option<std::sync::Arc<crate::cuda::pinned_arena::RawDmaEvent>>,
    ) {
        self.pending_restore_event = event;
    }

    pub(super) fn wait_pending_restore_event(
        &mut self,
        device: &candle_core::Device,
    ) -> candle_core::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(ev) = self.pending_restore_event.take() {
            let stream = device.as_cuda_device()?.cuda_stream();
            if matches!(
                stream.capture_status(),
                Ok(status)
                    if status
                        != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            ) {
                ev.synchronize()?;
            } else {
                ev.wait_on(stream.cu_stream())?;
            }
        }
        #[cfg(feature = "v100")]
        if let (Some(tier), Some(MlaStore::Latent(_))) = (&self.tier, &self.store) {
            tier.prepare_step(self.seqlen, MAX_VERIFY_ROWS, device)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = device;
        Ok(())
    }

    /// Sizes the stores this cache allocates from now on; `model::recycle` moves the one it holds.
    pub(super) fn set_capacity(&mut self, tokens: usize) {
        self.capacity = Some(tokens);
    }

    #[cfg(feature = "v100")]
    pub(super) fn grow_tiered(&mut self, tokens: usize) -> Result<bool> {
        let Some(MlaStore::Latent(store)) = &mut self.store else {
            return Ok(false);
        };
        cold_tier::grow_tiered_store(store, &mut self.tier, self.seqlen, tokens)
    }

    /// The kernel store, for `model::recycle` to replace by a larger one or tell from another.
    #[cfg(feature = "v100")]
    pub(super) fn latent_store_mut(&mut self) -> Option<&mut kernels::LatentCache> {
        match &mut self.store {
            Some(MlaStore::Latent(store)) => Some(store),
            _ => None,
        }
    }

    /// Sequence 0's first `tokens` latents of an f16 cache as f32 `[tokens, 512]`.
    #[cfg(all(test, feature = "v100"))]
    pub(super) fn latent_rows(&self, tokens: usize) -> Result<Tensor> {
        let Some(MlaStore::Latent(store)) = &self.store else {
            candle_core::bail!("this GLM5 MLA cache holds no kernel state");
        };
        if store.latent().dtype() != DType::F16 {
            candle_core::bail!("latent_rows reads f16 caches only");
        }
        store
            .latent()
            .i(0)?
            .narrow(0, 0, tokens)?
            .to_dtype(DType::F32)
    }

    /// Every step's latent rows are rewritten by `hook` after they are written, which an f16 cache and eager steps need.
    #[cfg(all(test, feature = "v100"))]
    pub(super) fn set_fake_quant(
        &mut self,
        hook: Arc<dyn Fn(&Tensor, usize) -> Result<Tensor> + Send + Sync>,
    ) {
        self.fake_quant = Some(kernels::FakeQuant(hook));
    }

    /// Overwrites sequence 0's first rows of an f16 cache with `rows` f16 `[tokens, 512]`.
    #[cfg(all(test, feature = "v100"))]
    pub(super) fn set_latent_rows(&self, rows: &Tensor) -> Result<()> {
        let Some(MlaStore::Latent(store)) = &self.store else {
            candle_core::bail!("this GLM5 MLA cache holds no kernel state");
        };
        store.latent().slice_set(&rows.unsqueeze(0)?, 1, 0)
    }

    #[cfg(feature = "v100")]
    pub(super) fn ensure_latent_store(&mut self, device: &Device) -> Result<()> {
        let total = self.seqlen.max(1);
        let (dcp_size, dcp_rank) = self.dcp_geometry();
        let reusable = match &self.store {
            Some(MlaStore::Latent(c)) => {
                c.dcp_size() == dcp_size
                    && c.dcp_rank() == dcp_rank
                    && (self.seqlen > 0 || (c.batch() == 1 && total <= c.capacity()))
            }
            Some(MlaStore::Reference(_)) => {
                candle_core::bail!("this GLM5 MLA cache holds reference state")
            }
            None => false,
        };
        if !reusable {
            let tokens = self.capacity.unwrap_or(DEFAULT_CACHE_TOKENS).max(total);
            let (store, tier) = cold_tier::alloc_store_and_tier(
                device,
                1,
                tokens,
                self.format,
                dcp_size,
                dcp_rank,
            )?;
            self.store = Some(MlaStore::Latent(store));
            self.tier = tier;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn latent_store(
        &mut self,
        batch: usize,
        new_tokens: usize,
        device: &Device,
    ) -> Result<kernels::LatentCache> {
        let total = self.seqlen + new_tokens;
        let (dcp_size, dcp_rank) = self.dcp_geometry();
        let reusable = match &self.store {
            Some(MlaStore::Latent(c)) => {
                c.dcp_size() == dcp_size
                    && c.dcp_rank() == dcp_rank
                    && (self.seqlen > 0 || (c.batch() == batch && total <= c.capacity()))
            }
            Some(MlaStore::Reference(_)) => {
                candle_core::bail!("this GLM5 MLA cache holds reference state")
            }
            None => false,
        };
        if !reusable {
            let tokens = self.capacity.unwrap_or(DEFAULT_CACHE_TOKENS).max(total);
            let (store, tier) = cold_tier::alloc_store_and_tier(
                device,
                batch,
                tokens,
                self.format,
                dcp_size,
                dcp_rank,
            )?;
            self.store = Some(MlaStore::Latent(store));
            self.tier = tier;
        }
        if let Some(tier) = &self.tier {
            tier.prepare_step(self.seqlen, new_tokens, device)?;
        }
        let Some(MlaStore::Latent(c)) = &self.store else {
            unreachable!("the latent store was just ensured");
        };
        if c.batch() != batch || total > c.capacity() {
            candle_core::bail!(
                "GLM5 MLA cache of {} sequences x {} tokens cannot take {batch} x {total}; size it with with_capacity",
                c.batch(),
                c.capacity()
            );
        }
        let store = c.clone().with_device_past(self.device_past.clone())?;
        let store = match &self.tier {
            Some(tier) => store.with_tier_block_table(
                Some(tier.block_table()?),
                Some(tier.evicted_cold_counter()),
            ),
            None => store,
        };
        #[cfg(test)]
        let store = store.with_fake_quant(self.fake_quant.clone());
        Ok(store)
    }

    fn append_reference(&mut self, new: RefTokens) -> Result<RefTokens> {
        let tokens = match self.store.take() {
            Some(MlaStore::Reference(prev)) => RefTokens {
                latent: Tensor::cat(&[&prev.latent, &new.latent], 1)?,
                k_idx: Tensor::cat(&[&prev.k_idx, &new.k_idx], 1)?,
                gate: Tensor::cat(&[&prev.gate, &new.gate], 1)?,
            },
            None => new,
            #[cfg(feature = "v100")]
            Some(MlaStore::Latent(_)) => {
                candle_core::bail!("this GLM5 MLA cache holds V100 kernel state")
            }
        };
        self.store = Some(MlaStore::Reference(tokens.clone()));
        Ok(tokens)
    }
}

impl Glm5NextMlaCache {
    /// Keeps the first `accepted_rows` (1..=rows) of the last verify pass: `seqlen` becomes the pass's start plus
    /// `accepted_rows`, and the pooled index key state is restored so later steps equal sequential processing.
    /// A replayed verify graph counts as the pass its capture ran.
    pub fn commit_verified(&mut self, accepted_rows: usize) -> Result<()> {
        let Some(rows) = self.verify_rows else {
            candle_core::bail!("GLM5 MLA commit without a verify pass");
        };
        if accepted_rows == 0 || accepted_rows > rows {
            candle_core::bail!(
                "GLM5 MLA commit of {accepted_rows} rows of a {rows}-row verify pass"
            );
        }
        #[cfg(feature = "v100")]
        if let Some(MlaStore::Latent(store)) = &self.store {
            kernels::commit_verified(store, self.seqlen, accepted_rows)?;
            self.seqlen += accepted_rows;
            return Ok(());
        }
        if let Some(MlaStore::Reference(tokens)) = &mut self.store {
            let keep = self.seqlen + accepted_rows;
            tokens.latent = tokens.latent.narrow(1, 0, keep)?.contiguous()?;
            tokens.k_idx = tokens.k_idx.narrow(1, 0, keep)?.contiguous()?;
            tokens.gate = tokens.gate.narrow(1, 0, keep)?.contiguous()?;
            self.seqlen = keep;
            self.verify_rows = None;
            return Ok(());
        }
        candle_core::bail!("GLM5 MLA commit needs an initialized MLA cache")
    }

    pub(super) fn set_verify_rows(&mut self, rows: Option<usize>) {
        self.verify_rows = rows;
    }

    #[cfg(feature = "v100")]
    pub(super) fn can_batch_commit(&self, accepted_rows: usize) -> bool {
        matches!(&self.store, Some(MlaStore::Latent(s)) if self.seqlen + accepted_rows <= s.capacity())
            && self
                .verify_rows
                .is_some_and(|rows| accepted_rows > 0 && accepted_rows <= rows)
    }

    #[cfg(feature = "v100")]
    pub(super) fn take_batch_commit_item(
        &mut self,
        accepted_rows: usize,
    ) -> Result<Option<kernels::MlaCommitItem>> {
        let Some(rows) = self.verify_rows else {
            return Ok(None);
        };
        if accepted_rows == 0 || accepted_rows > rows {
            candle_core::bail!(
                "GLM5 MLA commit of {accepted_rows} rows of a {rows}-row verify pass"
            );
        }
        let Some(MlaStore::Latent(store)) = &self.store else {
            return Ok(None);
        };
        let item = kernels::prepare_commit_item(store, self.seqlen, accepted_rows)?;
        self.seqlen += accepted_rows;
        Ok(Some(item))
    }

    pub(super) fn commit_tree_verified(&mut self, ape: &Tensor, path: &[usize]) -> Result<()> {
        #[cfg(feature = "v100")]
        if self.has_evicted_cold_blocks() {
            candle_core::bail!(
                "GLM5 MLA tree commit is unsupported once ColdLatentTier has evicted cold blocks"
            );
        }
        let Some(rows) = self.verify_rows else {
            candle_core::bail!("GLM5 MLA tree commit without a verify pass");
        };
        if path.is_empty() || path.iter().any(|&idx| idx >= rows) {
            candle_core::bail!("GLM5 MLA tree commit path {path:?} invalid for {rows} rows");
        }
        #[cfg(feature = "v100")]
        if let Some(MlaStore::Latent(store)) = &self.store {
            let store = match &self.tier {
                Some(tier) => store.clone().with_tier_block_table(
                    Some(tier.block_table()?),
                    Some(tier.evicted_cold_counter()),
                ),
                None => store.clone(),
            };
            let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            let path_dev = Tensor::from_vec(path_i32, path.len(), ape.device())?;
            kernels::commit_tree_verified(&store, ape, self.seqlen, path.len(), &path_dev)?;
            self.seqlen += path.len();
            self.verify_rows = None;
            return Ok(());
        }
        let _ = ape;
        if let Some(MlaStore::Reference(tokens)) = &mut self.store {
            let mut keep: Vec<u32> = (0..self.seqlen as u32).collect();
            keep.extend(path.iter().map(|&idx| (self.seqlen + idx) as u32));
            let ids = Tensor::from_vec(keep, self.seqlen + path.len(), tokens.latent.device())?;
            tokens.latent = tokens.latent.index_select(&ids, 1)?.contiguous()?;
            tokens.k_idx = tokens.k_idx.index_select(&ids, 1)?.contiguous()?;
            tokens.gate = tokens.gate.index_select(&ids, 1)?.contiguous()?;
            self.seqlen += path.len();
            self.verify_rows = None;
            return Ok(());
        }
        candle_core::bail!("GLM5 MLA tree commit needs an initialized MLA cache")
    }

    #[cfg(feature = "v100")]
    pub(crate) fn set_replayed_verify_rows(&mut self, rows: usize) {
        self.verify_rows = Some(rows);
    }
}

#[cfg(feature = "v100")]
impl Glm5NextMlaCache {
    pub(super) fn ragged_row(&mut self, device: &Device) -> Result<kernels::RaggedMlaRow> {
        self.wait_pending_restore_event(device)?;
        let store = self.latent_store(1, 1, device)?;
        // Callers gate ragged launch on has_evicted_cold_blocks() after all slots prepare.
        store.ragged_row(self.seqlen)
    }
}

#[cfg(feature = "v100")]
impl Glm5NextMla {
    pub(super) fn supports_ragged(&self) -> bool {
        self.latent_kernels
    }

    pub(super) fn forward_ragged(
        &self,
        x: &Tensor,
        r: kernels::RaggedLaunch<'_>,
    ) -> Result<Tensor> {
        let (b, s, hid) = x.dims3()?;
        if !self.latent_kernels || b != r.batch || s != 1 {
            candle_core::bail!(
                "GLM5 MLA ragged decode takes [B, 1, hidden] on the V100 kernels, got {:?}",
                x.dims()
            );
        }
        let xs = x.to_dtype(DType::F16)?.reshape((b, hid))?.contiguous()?;
        let xp = self.x_proj.forward(&xs)?;
        let finished = kernels::finish_ragged(&xp, &self.finish_weights(), r)?;
        let qp = self.q_proj.forward(&finished.q_lora)?;
        let q_col = self.local_heads * self.qk_nope_head_dim;
        let sel = if r.step().sparse() {
            Some(kernels::index_select_ragged(
                &qp,
                q_col,
                &finished.w_idx,
                r,
            )?)
        } else {
            None
        };
        let q_abs = self.absorb(&qp, b)?;
        let v = self.attend_ragged_and_unabsorb(&q_abs, sel.as_ref(), r)?;
        let out = self.o_proj.forward(&v)?.reshape((b, 1, hid))?;
        self.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())
    }

    #[cfg(feature = "v100")]
    pub(super) fn attend_ragged_and_unabsorb(
        &self,
        q_abs: &Tensor,
        sel: Option<&Tensor>,
        r: kernels::RaggedLaunch<'_>,
    ) -> Result<Tensor> {
        if let Some(dcp) = &self.dcp_comm {
            let (ctx, lse) =
                kernels::attention_ragged_with_lse(q_abs, sel, r, self.kq_scale as f32)?;
            let v_local = self.unabsorb(&ctx, r.batch)?;
            return dcp.merge_v(&v_local, &lse, self.local_heads);
        }
        let ctx = kernels::attention_ragged(q_abs, sel, r, self.kq_scale as f32)?;
        self.unabsorb(&ctx, r.batch)
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_ragged_cold(
        &self,
        x: &Tensor,
        caches: &mut [&mut Glm5NextMlaCache],
        allow_partial: bool,
    ) -> Result<(Tensor, bool)> {
        let (b, s, hid) = x.dims3()?;
        if !self.latent_kernels || b == 0 || b != caches.len() || s != 1 {
            candle_core::bail!(
                "GLM5 MLA ragged cold decode takes [B, 1, hidden] for B caches, got {:?} for {}",
                x.dims(),
                caches.len()
            );
        }
        if self.dcp_comm.is_some() {
            candle_core::bail!("ColdLatentTier ragged cold decode is incompatible with MLA DCP=2");
        }
        let dev = x.device();
        let mut stores = Vec::with_capacity(b);
        let mut tiers = Vec::with_capacity(b);
        let mut ragged_rows = Vec::with_capacity(b);
        let mut steps = Vec::with_capacity(b);
        let mut max_past = 0usize;
        for c in caches.iter_mut() {
            c.wait_pending_restore_event(dev)?;
            let store = c.latent_store(1, 1, dev)?;
            ragged_rows.push(store.ragged_row(c.seqlen)?);
            steps.push(kernels::Step {
                batch: 1,
                tokens: 1,
                past: c.seqlen,
            });
            max_past = max_past.max(c.seqlen);
            stores.push(store);
            tiers.push(c.tier.clone());
        }
        let shard_world = stores[0].kpool_shard_world();
        let shard_rank = stores[0].kpool_shard_rank();
        let format = stores[0].format();
        for store in &stores[1..] {
            if store.kpool_shard_world() != shard_world || store.kpool_shard_rank() != shard_rank {
                candle_core::bail!("GLM5 MLA ragged cold slots must share kpool shard geometry");
            }
        }
        let row_bytes = std::mem::size_of::<kernels::RaggedMlaRow>();
        let mut host_bytes = Vec::with_capacity(b * row_bytes);
        for row in &ragged_rows {
            let slice = unsafe {
                std::slice::from_raw_parts(std::ptr::from_ref(row).cast::<u8>(), row_bytes)
            };
            host_bytes.extend_from_slice(slice);
        }
        let table = Tensor::from_vec(host_bytes, b * row_bytes, dev)?;
        let r = kernels::RaggedLaunch {
            table: &table,
            byte_offset: 0,
            batch: b,
            max_past,
            format,
            graph: false,
            dcp_size: self.dcp_size,
            dcp_rank: self.dcp_rank,
        };
        let xs = x.to_dtype(DType::F16)?.reshape((b, hid))?.contiguous()?;
        let xp = self.x_proj.forward(&xs)?;
        let finished = kernels::finish_ragged_with_shard(
            &xp,
            &self.finish_weights(),
            r,
            shard_world,
            shard_rank,
        )?;
        let qp = self.q_proj.forward(&finished.q_lora)?;
        let q_col = self.local_heads * self.qk_nope_head_dim;
        let sel = if r.step().sparse() {
            if shard_world > 1 {
                let local_packed = kernels::index_select_ragged_sharded_local(
                    &qp,
                    q_col,
                    &finished.w_idx,
                    r,
                    shard_world,
                    shard_rank,
                )?;
                Some(self.gather_sharded_kpool_topk(&local_packed, b, shard_world)?)
            } else {
                Some(kernels::index_select_ragged(
                    &qp,
                    q_col,
                    &finished.w_idx,
                    r,
                )?)
            }
        } else {
            None
        };
        let q_abs = self.absorb(&qp, b)?;
        let cold_slots: Vec<cold_tier::ColdBatchSlot<'_>> = stores
            .iter()
            .zip(tiers.iter())
            .zip(steps.iter())
            .enumerate()
            .map(|(i, ((store, tier), &step))| cold_tier::ColdBatchSlot {
                cache: store,
                tier: tier.as_ref(),
                step,
                row_offset: i,
            })
            .collect();
        let ctx = cold_tier::ColdLatentTier::attend_batch_cold(
            self.pool_cache_layer_id(),
            &q_abs,
            &cold_slots,
            sel.as_ref(),
            self.kq_scale as f32,
            self.attn_rows(r.step()),
        )?;
        let v = self.unabsorb(&ctx, b)?;
        let out = self.o_proj.forward(&v)?.reshape((b, 1, hid))?;
        if allow_partial {
            return Ok((out.to_dtype(x.dtype())?, true));
        }
        Ok((
            self.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())?,
            false,
        ))
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_multi_verify_cold(
        &self,
        x: &Tensor,
        slices: &[super::spec_multi::MultiSlotSlice],
        caches: &mut [&mut Glm5NextMlaCache],
        allow_partial: bool,
    ) -> Result<(Tensor, bool)> {
        let (b_in, total_rows, hid) = x.dims3()?;
        if !self.latent_kernels || b_in != 1 || slices.is_empty() || slices.len() != caches.len() {
            candle_core::bail!(
                "GLM5 MLA multi-verify cold expects [1, total_rows, hid] matching slices, got {:?} for {} slices",
                x.dims(),
                slices.len()
            );
        }
        if self.dcp_comm.is_some() {
            candle_core::bail!("ColdLatentTier multi-verify cold is incompatible with MLA DCP=2");
        }
        let dev = x.device();
        let mut stores = Vec::with_capacity(slices.len());
        let mut tiers = Vec::with_capacity(slices.len());
        let mut steps = Vec::with_capacity(slices.len());
        for (slice, c) in slices.iter().zip(caches.iter_mut()) {
            c.wait_pending_restore_event(dev)?;
            let store = c.latent_store(1, slice.rows, dev)?.verifying();
            c.set_verify_rows(Some(slice.rows));
            steps.push(kernels::Step {
                batch: 1,
                tokens: slice.rows,
                past: c.seqlen,
            });
            stores.push(store);
            tiers.push(c.tier.clone());
        }
        let shard_world = stores[0].kpool_shard_world();
        let xs = x
            .to_dtype(DType::F16)?
            .reshape((total_rows, hid))?
            .contiguous()?;
        let xp = self.x_proj.forward(&xs)?;
        let fw = self.finish_weights();
        let mla_slots: Vec<kernels::MultiVerifySlot<'_>> = slices
            .iter()
            .zip(stores.iter())
            .zip(steps.iter())
            .map(|((slice, store), &step)| kernels::MultiVerifySlot {
                cache: store,
                step,
                row_offset: slice.offset,
            })
            .collect();
        let (q_lora, w_idx) = if mla_slots.len() <= kernels::MAX_MULTI_VERIFY_SLOTS {
            let finished = kernels::finish_multi_verify(&xp, &fw, &mla_slots)?;
            (finished.q_lora, finished.w_idx)
        } else {
            let mut q_parts = Vec::new();
            let mut w_parts = Vec::new();
            for chunk in mla_slots.chunks(kernels::MAX_MULTI_VERIFY_SLOTS) {
                let row0 = chunk[0].row_offset;
                let chunk_rows: usize = chunk.iter().map(|s| s.step.tokens).sum();
                let rebased: Vec<kernels::MultiVerifySlot<'_>> = chunk
                    .iter()
                    .map(|s| kernels::MultiVerifySlot {
                        cache: s.cache,
                        step: s.step,
                        row_offset: s.row_offset - row0,
                    })
                    .collect();
                let xp_c = xp.narrow(0, row0, chunk_rows)?.contiguous()?;
                let f = kernels::finish_multi_verify(&xp_c, &fw, &rebased)?;
                q_parts.push(f.q_lora);
                w_parts.push(f.w_idx);
            }
            (Tensor::cat(&q_parts, 0)?, Tensor::cat(&w_parts, 0)?)
        };
        let qp = self.q_proj.forward(&q_lora)?;
        let q_abs = self.absorb(&qp, total_rows)?;
        let q_col = self.local_heads * self.qk_nope_head_dim;
        let sel = if steps.iter().any(|s| s.sparse()) {
            if mla_slots.len() <= kernels::MAX_MULTI_VERIFY_SLOTS {
                if shard_world > 1 {
                    let packed = kernels::index_select_multi_verify_sharded_local(
                        &qp, q_col, &w_idx, &mla_slots,
                    )?;
                    Some(self.gather_sharded_kpool_topk(&packed, total_rows, shard_world)?)
                } else {
                    Some(kernels::index_select_multi_verify(
                        &qp, q_col, &w_idx, &mla_slots,
                    )?)
                }
            } else {
                let mut sel_parts = Vec::new();
                for chunk in mla_slots.chunks(kernels::MAX_MULTI_VERIFY_SLOTS) {
                    let row0 = chunk[0].row_offset;
                    let chunk_rows: usize = chunk.iter().map(|s| s.step.tokens).sum();
                    let rebased: Vec<kernels::MultiVerifySlot<'_>> = chunk
                        .iter()
                        .map(|s| kernels::MultiVerifySlot {
                            cache: s.cache,
                            step: s.step,
                            row_offset: s.row_offset - row0,
                        })
                        .collect();
                    let qp_c = qp.narrow(0, row0, chunk_rows)?.contiguous()?;
                    let w_c = w_idx.narrow(0, row0, chunk_rows)?.contiguous()?;
                    let part = if shard_world > 1 {
                        let packed = kernels::index_select_multi_verify_sharded_local(
                            &qp_c, q_col, &w_c, &rebased,
                        )?;
                        self.gather_sharded_kpool_topk(&packed, chunk_rows, shard_world)?
                    } else {
                        kernels::index_select_multi_verify(&qp_c, q_col, &w_c, &rebased)?
                    };
                    sel_parts.push(part);
                }
                Some(Tensor::cat(&sel_parts, 0)?)
            }
        } else {
            None
        };
        let cold_slots: Vec<cold_tier::ColdBatchSlot<'_>> = slices
            .iter()
            .zip(stores.iter())
            .zip(tiers.iter())
            .zip(steps.iter())
            .map(|(((slice, store), tier), &step)| cold_tier::ColdBatchSlot {
                cache: store,
                tier: tier.as_ref(),
                step,
                row_offset: slice.offset,
            })
            .collect();
        let ctx = cold_tier::ColdLatentTier::attend_batch_cold(
            self.pool_cache_layer_id(),
            &q_abs,
            &cold_slots,
            sel.as_ref(),
            self.kq_scale as f32,
            self.attn_rows(steps[0]),
        )?;
        let v = self.unabsorb(&ctx, total_rows)?;
        let out = self.o_proj.forward(&v)?.reshape((1, total_rows, hid))?;
        if allow_partial {
            return Ok((out.to_dtype(x.dtype())?, true));
        }
        Ok((
            self.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())?,
            false,
        ))
    }

    /// [`Self::forward_verify`] without the trailing tensor-parallel reduction.
    #[cfg(feature = "v100")]
    pub fn forward_verify_partial(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
    ) -> Result<Tensor> {
        let (b, rows, hid) = x.dims3()?;
        if b != 1 || rows == 0 || rows > MAX_VERIFY_ROWS || !self.latent_kernels {
            candle_core::bail!(
                "GLM5 MLA verify takes one sequence of 1..={MAX_VERIFY_ROWS} rows on the V100 kernels, got {:?}",
                x.dims()
            );
        }
        cache.wait_pending_restore_event(x.device())?;
        let store = cache.latent_store(b, rows, x.device())?.verifying();
        let tier = cache.tier.clone();
        let step = kernels::Step {
            batch: b,
            tokens: rows,
            past: cache.seqlen,
        };
        let xs = x.to_dtype(DType::F16)?.reshape((rows, hid))?;
        let xp = self.x_proj.forward(&xs)?;
        let finished = match tier.as_ref() {
            Some(t) if t.has_evicted_cold_blocks() => {
                t.finish_verify(&xp, &self.finish_weights(), &store, step)?
            }
            _ => kernels::finish_verify(&xp, &self.finish_weights(), &store, step)?,
        };
        let out = self.latent_attend(&finished, &store, tier.as_ref(), step, None)?;
        cache.verify_rows = Some(rows);
        out.reshape((b, rows, hid))?.to_dtype(x.dtype())
    }

    /// One sequence's `rows` consecutive tokens (`x` `[1, rows, hidden]`, `rows <= MAX_VERIFY_ROWS`) appended after
    /// `cache.seqlen`; row i sees positions up to `past + i`. Graph capturable once a device past is bound (the past
    /// is the pass's start). Not committed until [`Glm5NextMlaCache::commit_verified`] picks the accepted rows.
    pub fn forward_verify(&self, x: &Tensor, cache: &mut Glm5NextMlaCache) -> Result<Tensor> {
        let out = self.forward_verify_partial(x, cache)?;
        self.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())
    }
}

/// Verify passes of `rows` rows after `past` tokens in one bucket enqueue identical launches, so `(rows, bucket)` keys
/// one captured verify graph.
#[cfg(feature = "v100")]
pub(crate) fn verify_graph_bucket(rows: usize, past: usize) -> kernels::DecodeBucket {
    kernels::DecodeBucket::of(kernels::Step {
        batch: 1,
        tokens: rows,
        past,
    })
}

/// Single-token steps of `batch` sequences after `past` tokens in one bucket enqueue identical launches, so they share
/// one captured decode graph.
#[cfg(feature = "v100")]
pub(crate) fn decode_graph_bucket(batch: usize, past: usize) -> kernels::DecodeBucket {
    kernels::DecodeBucket::of(kernels::Step {
        batch,
        tokens: 1,
        past,
    })
}

/// The k-pool compression of the indexer keys: pools of `kpool_size` consecutive tokens, each channel the softmax over the
/// pool's slots of (gate + ape) weighting the slots' keys.
pub struct Glm5NextKPoolCompressor {
    pub(super) ape: Tensor,
    kpool_size: usize,
    index_head_dim: usize,
}

impl Glm5NextKPoolCompressor {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig) -> Result<Self> {
        let ape = vb.get_with_hints_dtype(
            (cfg.kpool_size, cfg.index_head_dim),
            "ape",
            Shard::default(),
            DType::F32,
        )?;
        Ok(Self {
            ape,
            kpool_size: cfg.kpool_size,
            index_head_dim: cfg.index_head_dim,
        })
    }

    /// `[b, n, d]` keys and gates to the `[b, n / kpool, d]` f32 keys of the complete pools.
    pub fn compress(&self, k_idx_cache: &Tensor, x_gate_cache: &Tensor) -> Result<Tensor> {
        let (b, s_total, d) = k_idx_cache.dims3()?;
        let n_blocks = s_total / self.kpool_size;
        let used = n_blocks * self.kpool_size;
        let k_blk = k_idx_cache
            .narrow(1, 0, used)?
            .to_dtype(DType::F32)?
            .reshape((b, n_blocks, self.kpool_size, d))?;
        let g_blk = x_gate_cache
            .narrow(1, 0, used)?
            .to_dtype(DType::F32)?
            .reshape((b, n_blocks, self.kpool_size, self.index_head_dim))?
            .broadcast_add(
                &self
                    .ape
                    .reshape((1, 1, self.kpool_size, self.index_head_dim))?,
            )?;
        let w_blk = candle_nn::ops::softmax(&g_blk, 2)?;
        (k_blk * w_blk)?.sum(2)
    }
}

/// The DSA indexer's parameters besides its projections (which run fused with the layer's other projections): the key
/// LayerNorm and the k-pool compressor. Its heads are replicated on every rank, like the reference.
pub struct Glm5NextIndexer {
    k_norm_weight: Tensor,
    k_norm_bias: Tensor,
    pub k_pool: Glm5NextKPoolCompressor,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    kpool_size: usize,
    layer_norm_eps: f64,
    weight_scale: f64,
}

impl Glm5NextIndexer {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig) -> Result<Self> {
        let k_norm_weight = vb.pp("k_norm").get_with_hints_dtype(
            (cfg.index_head_dim,),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let k_norm_bias = vb.pp("k_norm").get_with_hints_dtype(
            (cfg.index_head_dim,),
            "bias",
            Shard::default(),
            DType::F32,
        )?;
        let k_pool = Glm5NextKPoolCompressor::load(vb.pp("k_pool"), cfg)?;
        Ok(Self {
            k_norm_weight,
            k_norm_bias,
            k_pool,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
            kpool_size: cfg.kpool_size,
            layer_norm_eps: cfg.layer_norm_eps,
            // softmax_scale (head_dim^-0.5) and n_heads^-0.5 folded into the head weights, as the reference does.
            weight_scale: ((cfg.index_n_heads * cfg.index_head_dim) as f64).powf(-0.5),
        })
    }
}

/// DSA sparse MLA (NoPE): q = q_b(RMSNorm(q_a(x))), latent = RMSNorm(kv_a(x)) cached per token, scores of the absorbed
/// q_nope against the latents of the indexer's top-2048 tokens (512 pools of 4, the incomplete pool always), softmax scale
/// qk_head_dim^-0.5, output through the v half of kv_b and o_proj.
pub struct Glm5NextMla {
    pub(super) x_proj: FusedProj,
    pub(super) q_proj: FusedProj,
    #[cfg(feature = "v100")]
    q_b_linear: Option<Arc<dyn QuantMethod>>,
    #[cfg(feature = "v100")]
    wq_b_weight: Option<Tensor>,
    pub(super) o_proj: FusedProj,
    q_a_layernorm: Tensor,
    kv_a_layernorm: Tensor,
    pub(super) attn_k_b: Tensor,
    attn_v_b: Tensor,
    pub indexer: Glm5NextIndexer,
    pub(super) all_reduce: SumAllReduce,
    #[cfg(feature = "v100")]
    index_decode_reduce: Option<SumAllReduce>,
    #[cfg(feature = "v100")]
    comm_overlap: Option<Arc<crate::v100::comm_overlap::CommOverlapEngine>>,
    #[cfg(feature = "v100")]
    pub(super) dcp_comm: Option<Arc<kernels::DcpPairComm>>,
    pub(super) dcp_size: usize,
    pub(super) dcp_rank: usize,
    pub(super) index: IndexSharding,
    pub(super) index_gather: AllGather,
    #[cfg(feature = "v100")]
    island_kpool_gather: Option<AllGather>,
    decode_rows: DecodeRows,
    probe: Option<Arc<dyn MlaProbe>>,
    pub(super) local_heads: usize,
    q_lora_rank: usize,
    pub(super) qk_nope_head_dim: usize,
    pub(super) kv_lora_rank: usize,
    v_head_dim: usize,
    rms_norm_eps: f64,
    pub(super) kq_scale: f64,
    pub(super) latent_kernels: bool,
    #[cfg(feature = "v100")]
    _tier_layer_guard: Option<cold_tier::MlaLayerGuard>,
}

/// Ranks that can share the index: the selections travel as i32, which of the collectives only NCCL's carry.
#[cfg(all(feature = "cuda", feature = "nccl"))]
fn index_world(comm: &Comm) -> usize {
    if matches!(comm, Comm::Nccl(_)) {
        comm.world_size()
    } else {
        1
    }
}

#[cfg(not(all(feature = "cuda", feature = "nccl")))]
fn index_world(_: &Comm) -> usize {
    1
}

impl Glm5NextMla {
    /// The layer with these index switches in place of the declared ones, to compare them in one process.
    pub(crate) fn with_index_switches(mut self, rows: IndexShard, decode: IndexDecode) -> Self {
        self.index = IndexSharding {
            rows,
            decode,
            ..self.index
        };
        self
    }

    /// The layer with this row mode in place of the declared one.
    pub(crate) fn with_decode_rows(mut self, rows: DecodeRows) -> Self {
        self.decode_rows = rows;
        self
    }

    /// Reports every pass on the V100 kernels to `probe`; `None` stops the reports.
    pub fn set_probe(&mut self, probe: Option<Arc<dyn MlaProbe>>) {
        self.probe = probe;
    }

    pub(super) fn prefetch_cold_layer_hint(
        &self,
        caches: &[&Glm5NextMlaCache],
        device: &Device,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            let tiers: Vec<&cold_tier::ColdLatentTier> =
                caches.iter().filter_map(|c| c.tier.as_ref()).collect();
            cold_tier::ColdLatentTier::prefetch_cold_layer_hint_batch(
                self.pool_cache_layer_id(),
                &tiers,
                device,
            )?;
        }
        #[cfg(not(feature = "v100"))]
        let _ = (caches, device);
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn pool_cache_layer_id(&self) -> usize {
        self._tier_layer_guard
            .as_ref()
            .map_or(0, cold_tier::MlaLayerGuard::layer_id)
    }

    #[cfg(feature = "v100")]
    fn gather_sharded_kpool_topk(
        &self,
        local_packed: &Tensor,
        rows: usize,
        shard_world: usize,
    ) -> Result<Tensor> {
        let gather = self
            .island_kpool_gather
            .as_ref()
            .unwrap_or(&self.index_gather);
        let gathered = gather.all_gather(local_packed)?;
        let expected_rows = shard_world * rows;
        let gathered = if self.island_kpool_gather.is_none() && gathered.dim(0)? > expected_rows {
            let island_base = (self.index.rank / shard_world) * expected_rows;
            gathered
                .narrow(0, island_base, expected_rows)?
                .contiguous()?
        } else {
            gathered
        };
        kernels::merge_sharded_topk(&gathered, rows, shard_world)
    }
}

#[cfg(feature = "v100")]
pub(super) fn latent_kernels_fit(cfg: &Glm5NextConfig, local_heads: usize) -> bool {
    cfg.q_lora_rank == kernels::Q_LORA
        && cfg.kv_lora_rank == kernels::KV_DIM
        && cfg.qk_nope_head_dim == kernels::QK_DIM
        && cfg.qk_rope_head_dim == 0
        && cfg.v_head_dim == kernels::V_DIM
        && cfg.index_n_heads == kernels::INDEX_HEADS
        && cfg.index_head_dim == kernels::INDEX_DIM
        && cfg.kpool_size == kernels::KPOOL
        && cfg.index_topk == kernels::TOPK_POOLS * kernels::KPOOL
        && kernels::heads_supported(local_heads)
}

#[cfg(not(feature = "v100"))]
pub(super) fn latent_kernels_fit(_: &Glm5NextConfig, _: usize) -> bool {
    false
}

impl Glm5NextMla {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig, comm: &Arc<Comm>) -> Result<Self> {
        Self::load_rank(vb, cfg, comm, Glm5NextTpRank::of(comm))
    }

    #[cfg(feature = "v100")]
    pub(super) fn load_hierarchical(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        island_comm: &Arc<Comm>,
        dcp_comm: Arc<kernels::DcpPairComm>,
    ) -> Result<Self> {
        let mut mla = Self::load_rank(vb, cfg, island_comm, Glm5NextTpRank::of(island_comm))?;
        mla.dcp_rank = dcp_comm.dcp_rank();
        mla.dcp_size = 2;
        mla.dcp_comm = Some(dcp_comm);
        Ok(mla)
    }

    /// The layer as rank `tp` holds it; `comm` only reduces, so one rank of a wider split loads on a single device.
    pub fn load_rank(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        let world_size = tp.world_size;
        let total_heads = cfg.num_attention_heads;
        let local_heads = total_heads / world_size;
        let qk_dim = cfg.qk_nope_head_dim;
        let kv_rank = cfg.kv_lora_rank;
        let v_dim = cfg.v_head_dim;
        let q_rank = cfg.q_lora_rank;
        let h = cfg.hidden_size;

        let col_shard = tp.shard(0);
        let row_shard = tp.shard(1);

        let q_a_proj = load_linear_with_shard(h, q_rank, Shard::default(), vb.pp("q_a_proj"))?;
        let q_a_layernorm = vb.pp("q_a_layernorm").get_with_hints_dtype(
            (q_rank,),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let q_b_proj =
            load_linear_with_shard(q_rank, total_heads * qk_dim, col_shard, vb.pp("q_b_proj"))?;
        let kv_a_proj_with_mqa =
            load_linear_with_shard(h, kv_rank, Shard::default(), vb.pp("kv_a_proj_with_mqa"))?;
        let kv_a_layernorm = vb.pp("kv_a_layernorm").get_with_hints_dtype(
            (kv_rank,),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let attn_k_b = vb.pp("attn_k_b").get_with_hints_dtype(
            (total_heads, kv_rank, qk_dim),
            "weight",
            col_shard,
            DType::F32,
        )?;
        let attn_v_b = vb.pp("attn_v_b").get_with_hints_dtype(
            (total_heads, v_dim, kv_rank),
            "weight",
            col_shard,
            DType::F32,
        )?;
        let o_proj = load_linear_with_shard(total_heads * v_dim, h, row_shard, vb.pp("o_proj"))?;

        let ivb = vb.pp("indexer");
        let index_q = cfg.index_n_heads * cfg.index_head_dim;
        let wq_b = load_linear_with_shard(q_rank, index_q, Shard::default(), ivb.pp("wq_b"))?;
        let wk = load_linear_with_shard(h, cfg.index_head_dim, Shard::default(), ivb.pp("wk"))?;
        let weights_proj = load_linear_with_shard(
            h,
            cfg.index_n_heads,
            Shard::default(),
            ivb.pp("weights_proj"),
        )?;
        let kpool_gate = load_linear_with_shard(
            h,
            cfg.index_head_dim,
            Shard::default(),
            ivb.pp("k_pool").pp("gate"),
        )?;
        let indexer = Glm5NextIndexer::load(ivb, cfg)?;

        let device = q_a_layernorm.device().clone();
        let weight_dtype = device.is_cuda().then_some(DType::F16);
        let x_proj = FusedProj::new(
            vec![q_a_proj, kv_a_proj_with_mqa, wk, kpool_gate, weights_proj],
            weight_dtype,
        )?;
        let q_proj = FusedProj::new(vec![q_b_proj, wq_b], weight_dtype)?;
        #[cfg(feature = "v100")]
        let (q_b_linear, wq_b_weight) = match &q_proj {
            FusedProj::Merged {
                weight: Some(weight),
                ..
            } if device.is_cuda() => {
                let q_b_rows = local_heads * qk_dim;
                let q_b_w = weight.narrow(0, 0, q_b_rows)?;
                let wq_b_w = weight.narrow(0, q_b_rows, index_q)?;
                let q_b_lin: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(q_b_w, None)),
                )?);
                (Some(q_b_lin), Some(wq_b_w))
            }
            _ => (None, None),
        };
        let o_proj = FusedProj::new(vec![o_proj], weight_dtype)?;
        let x_proj = x_proj.wrapped(super::dense::DenseRole::MlaIn {
            index_rows: 2 * cfg.index_head_dim + cfg.index_n_heads,
        })?;
        let q_proj = q_proj.wrapped(super::dense::DenseRole::MlaQuery {
            index_rows: index_q,
        })?;
        let o_proj = o_proj.wrapped(super::dense::DenseRole::MlaOut)?;
        let head_dtype = weight_dtype.unwrap_or(DType::F32);
        let tuning = glm5_next_tuning();
        let latent_kernels = device.is_cuda() && latent_kernels_fit(cfg, local_heads);
        #[cfg(feature = "v100")]
        let comm_overlap = if latent_kernels {
            crate::v100::comm_overlap::CommOverlapEngine::for_comm(comm, &device)?
        } else {
            None
        };
        #[allow(unused_mut)]
        let mut index = IndexSharding::new(
            comm.rank(),
            index_world(comm),
            tuning.index_shard,
            tuning.index_decode,
        );
        #[cfg(feature = "v100")]
        if let candle_core::DeviceLocation::Cuda { gpu_id } = device.location() {
            index = index.with_gpu_id(Some(gpu_id));
        }
        #[cfg(feature = "v100")]
        #[allow(unused_mut)]
        let mut index_decode_reduce = None;
        #[cfg(feature = "v100")]
        #[allow(unused_mut)]
        let mut island_kpool_gather: Option<AllGather> =
            (index_world(comm) == cold_tier::ISLAND_TP_WORLD).then(|| AllGather::new(comm, 0));
        #[cfg(all(feature = "cuda", feature = "nccl", feature = "v100"))]
        if index.world == index_plan::DUAL_ISLAND_WORLD {
            if let Some(island) = comm.split_island(&device)? {
                if island.world_size() >= 2 && island.world_size() < index.world {
                    if index_plan::index_decode_island_tp4_enabled(index.world) {
                        index = index.with_decode_group(island.rank(), island.world_size());
                        index_decode_reduce = Some(SumAllReduce::new(&island));
                    }
                    if island.world_size() == cold_tier::ISLAND_TP_WORLD {
                        island_kpool_gather = Some(AllGather::new(&island, 0));
                    }
                }
            }
        }

        Ok(Self {
            x_proj,
            q_proj,
            #[cfg(feature = "v100")]
            q_b_linear,
            #[cfg(feature = "v100")]
            wq_b_weight,
            o_proj,
            q_a_layernorm,
            kv_a_layernorm,
            attn_k_b: attn_k_b.to_dtype(head_dtype)?.contiguous()?,
            attn_v_b: attn_v_b.to_dtype(head_dtype)?.contiguous()?,
            indexer,
            all_reduce: SumAllReduce::new(comm),
            #[cfg(feature = "v100")]
            index_decode_reduce,
            #[cfg(feature = "v100")]
            comm_overlap,
            #[cfg(feature = "v100")]
            dcp_comm: None,
            dcp_size: 1,
            dcp_rank: 0,
            index,
            index_gather: AllGather::new(comm, 0),
            #[cfg(feature = "v100")]
            island_kpool_gather,
            decode_rows: tuning.rows,
            probe: None,
            local_heads,
            q_lora_rank: q_rank,
            qk_nope_head_dim: qk_dim,
            kv_lora_rank: kv_rank,
            v_head_dim: v_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            kq_scale: (cfg.qk_head_dim() as f64).powf(-0.5),
            latent_kernels,
            #[cfg(feature = "v100")]
            _tier_layer_guard: latent_kernels
                .then(|| cold_tier::MlaLayerGuard::register(&device))
                .flatten(),
        })
    }

    pub fn forward(&self, x: &Tensor, cache: &mut Glm5NextMlaCache) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if self.latent_kernels {
            return self.forward_latent(x, cache, None);
        }
        self.forward_reference(x, cache)
    }

    /// [`Self::forward`] on the V100 kernels that also hands back every step that selected: (first position, i32
    /// `[rows, 512]` pools).
    #[cfg(feature = "v100")]
    pub(crate) fn forward_with_selection(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
    ) -> Result<(Tensor, Vec<(usize, Tensor)>)> {
        let mut selections = Vec::new();
        let out = self.forward_latent(x, cache, Some(&mut selections))?;
        Ok((out, selections))
    }

    #[cfg(feature = "v100")]
    fn forward_latent(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
        mut selections: Option<&mut Vec<(usize, Tensor)>>,
    ) -> Result<Tensor> {
        let (b, s, hid) = x.dims3()?;
        cache.wait_pending_restore_event(x.device())?;
        let store = cache.latent_store(b, s, x.device())?;
        let tier = cache.tier.clone();
        // The device past is current for a pass of one token only; a longer pass may end in a step of one token.
        let store = if s == 1 {
            store
        } else {
            store.with_device_past(None)?
        };
        let x16 = x.to_dtype(DType::F16)?;
        let pools = (cache.seqlen + s) / kernels::KPOOL;
        let staged_i8 = cache.staged && cache.format == Glm5NextKvFormat::I8G64;
        let score_bytes = prefill_score_bytes_for(store.batch() * store.capacity(), staged_i8);
        let step_tokens = self.index.prefill_step_tokens(PrefillPass {
            batch: b,
            pools,
            score_bytes,
            max_rows: PREFILL_ROWS,
        });
        let can_4row = b == 1
            && selections.is_none()
            && self.dcp_comm.is_none()
            && s <= step_tokens
            && self.o_proj.linear().is_some()
            && self
                .comm_overlap
                .as_ref()
                .is_some_and(|ov| ov.supports_4row_band(s, hid, x.device()));
        if can_4row {
            let ov = self.comm_overlap.as_ref().expect("checked");
            let lin = self.o_proj.linear().expect("checked");
            if let Some(probe) = &self.probe {
                probe.pass(MlaPass {
                    batch: b,
                    tokens: s,
                    past: cache.seqlen,
                    steps: crate::v100::comm_overlap::OVERLAP_4BAND_COUNT,
                });
            }
            if let Some(out) = ov.overlap_4row_band_allreduce(
                s,
                x.device(),
                x.dtype(),
                true,
                |row_start, row_len, out_ptr| {
                    let step = kernels::Step {
                        batch: 1,
                        tokens: row_len,
                        past: cache.seqlen,
                    };
                    let xs = x16
                        .narrow(1, row_start, row_len)?
                        .contiguous()?
                        .reshape((row_len, hid))?;
                    let xp = self.x_proj.forward(&xs)?;
                    let finished = match tier.as_ref() {
                        Some(t) => t.finish(&xp, &self.finish_weights(), &store, step)?,
                        None => kernels::finish(&xp, &self.finish_weights(), &store, step)?,
                    };
                    self.mark(step, MlaPhase::Finish);
                    let v = self.latent_attend_v(&finished, &store, tier.as_ref(), step, None)?;
                    unsafe {
                        crate::v100::comm_overlap::gemm_linear_f16_into_ptr(
                            &v,
                            lin,
                            out_ptr,
                            row_len,
                            hid,
                            x.device(),
                        )?;
                    }
                    self.mark(step, MlaPhase::Output);
                    cache.seqlen += row_len;
                    Ok(())
                },
            )? {
                return Ok(out);
            }
        }
        if let Some(probe) = &self.probe {
            probe.pass(MlaPass {
                batch: b,
                tokens: s,
                past: cache.seqlen,
                steps: s.div_ceil(step_tokens),
            });
        }
        let mut outs = Vec::with_capacity(s.div_ceil(step_tokens));
        let mut done = 0;
        while done < s {
            let tokens = step_tokens.min(s - done);
            let step = kernels::Step {
                batch: b,
                tokens,
                past: cache.seqlen,
            };
            let xs = x16
                .narrow(1, done, tokens)?
                .contiguous()?
                .reshape((b * tokens, hid))?;
            let out =
                self.latent_step(&xs, &store, tier.as_ref(), step, selections.as_deref_mut())?;
            let out_rows = out.dim(0)?;
            // Single-step MLA o_proj may return the rank's RS row slice under sharded mHC.
            let out = if done == 0 && tokens == s && out_rows != b * tokens {
                out.reshape((1, out_rows, hid))?
            } else {
                out.reshape((b, tokens, hid))?
            };
            outs.push(out);
            cache.seqlen += tokens;
            done += tokens;
        }
        let out = if outs.len() == 1 {
            outs.remove(0)
        } else {
            Tensor::cat(&outs, 1)?
        };
        out.to_dtype(x.dtype())
    }

    #[cfg(feature = "v100")]
    pub(super) fn finish_weights(&self) -> kernels::FinishWeights<'_> {
        kernels::FinishWeights {
            q_norm: &self.q_a_layernorm,
            kv_norm: &self.kv_a_layernorm,
            k_norm_w: &self.indexer.k_norm_weight,
            k_norm_b: &self.indexer.k_norm_bias,
            ape: &self.indexer.k_pool.ape,
            rms_eps: self.rms_norm_eps as f32,
            ln_eps: self.indexer.layer_norm_eps as f32,
            w_scale: self.indexer.weight_scale as f32,
        }
    }

    /// One step of `x [rows, hidden]` f16 through the kernels, reduced across tensor-parallel ranks.
    #[cfg(feature = "v100")]
    fn latent_step(
        &self,
        x: &Tensor,
        store: &kernels::LatentCache,
        tier: Option<&cold_tier::ColdLatentTier>,
        step: kernels::Step,
        selections: Option<&mut Vec<(usize, Tensor)>>,
    ) -> Result<Tensor> {
        let xp = self.x_proj.forward(x)?;
        let finished = match tier {
            Some(t) => t.finish(&xp, &self.finish_weights(), store, step)?,
            None => kernels::finish(&xp, &self.finish_weights(), store, step)?,
        };
        self.mark(step, MlaPhase::Finish);
        let v = self.latent_attend_v(&finished, store, tier, step, selections)?;
        if let (Some(ov), Some(lin)) = (&self.comm_overlap, self.o_proj.linear()) {
            if ov.admits_shape(step.rows(), x.dim(1)?) {
                if let Some(out) = ov.overlap_linear_allreduce_2band(&v, lin)? {
                    self.mark(step, MlaPhase::Output);
                    return Ok(out);
                }
            }
        }
        let out = self.o_proj.forward(&v)?;
        self.mark(step, MlaPhase::Output);
        self.all_reduce.sum_all_reduce(&out)
    }

    #[cfg(feature = "v100")]
    fn mark(&self, step: kernels::Step, phase: MlaPhase) {
        if let Some(probe) = &self.probe {
            probe.mark(MlaMark {
                phase,
                batch: step.batch,
                tokens: step.tokens,
                past: step.past,
            });
        }
    }

    /// The step after its finish: q projection, selection, absorb, attention, unabsorb and o_proj (before all-reduce).
    #[cfg(feature = "v100")]
    fn latent_attend(
        &self,
        finished: &kernels::Finished,
        store: &kernels::LatentCache,
        tier: Option<&cold_tier::ColdLatentTier>,
        step: kernels::Step,
        selections: Option<&mut Vec<(usize, Tensor)>>,
    ) -> Result<Tensor> {
        let v = self.latent_attend_v(finished, store, tier, step, selections)?;
        let out = self.o_proj.forward(&v)?;
        self.mark(step, MlaPhase::Output);
        Ok(out)
    }

    #[cfg(feature = "v100")]
    fn latent_attend_v(
        &self,
        finished: &kernels::Finished,
        store: &kernels::LatentCache,
        tier: Option<&cold_tier::ColdLatentTier>,
        step: kernels::Step,
        selections: Option<&mut Vec<(usize, Tensor)>>,
    ) -> Result<Tensor> {
        if !store.verify_pass()
            && step.rows() > kernels::GEMV_MAX_TOKENS
            && store.kpool_shard_world() <= 1
        {
            if let (Some(q_b_lin), Some(wq_b_w)) = (&self.q_b_linear, &self.wq_b_weight) {
                let rows = step.rows();
                let route = self.index.route(IndexStep {
                    batch: step.batch,
                    tokens: step.tokens,
                    past: step.past,
                    verify: false,
                });
                let (q_abs, sel, work) = match route {
                    IndexRoute::Dense => {
                        let q_nope = q_b_lin.forward(&finished.q_lora)?;
                        (self.absorb(&q_nope, rows)?, None, MlaIndexWork::Dense)
                    }
                    IndexRoute::Replicated => {
                        let q_nope = q_b_lin.forward(&finished.q_lora)?;
                        let q_abs = self.absorb(&q_nope, rows)?;
                        let q_idx = kernels::wq_b_tiled(&finished.q_lora, 0, wq_b_w)?;
                        let sel = kernels::index_select(&q_idx, 0, &finished.w_idx, store, step)?;
                        (q_abs, Some(sel), MlaIndexWork::Replicated)
                    }
                    IndexRoute::RowShares(shares) => {
                        let (front, back) = shares.halves_of_rank(self.index.rank);
                        let scored = front.len() + back.len();
                        let front_q = if front.is_empty() {
                            None
                        } else {
                            let ql = finished.q_lora.narrow(0, front.start, front.len())?;
                            Some(kernels::wq_b_tiled(&ql, front.start, wq_b_w)?)
                        };
                        let back_q = if back.is_empty() {
                            None
                        } else {
                            let ql = finished.q_lora.narrow(0, back.start, back.len())?;
                            Some(kernels::wq_b_tiled(&ql, back.start, wq_b_w)?)
                        };
                        let share = kernels::RowShare {
                            front,
                            back,
                            half: shares.half(),
                        };
                        let local = kernels::index_select_halves(
                            front_q.as_ref(),
                            back_q.as_ref(),
                            &finished.w_idx,
                            store,
                            step,
                            share,
                        )?;
                        let use_u16 = kernels::can_pack_row_shares_u16(store, step);
                        let packed_u16 = if use_u16 {
                            Some(kernels::pack_row_shares_u16(&local)?)
                        } else {
                            None
                        };
                        let async_ag = match (packed_u16.as_ref(), self.comm_overlap.as_ref()) {
                            (Some(packed), Some(ov)) => {
                                ov.start_all_gather_u32(packed, shares.world())?
                            }
                            _ => None,
                        };
                        // Overlap index AllGather on comm_stream with q_b_lin + absorb on compute_stream.
                        let q_nope = q_b_lin.forward(&finished.q_lora)?;
                        let q_abs = self.absorb(&q_nope, rows)?;
                        let sel = if let Some(ag) = async_ag {
                            let gathered = ag.finish()?;
                            kernels::unfold_row_shares_u16(
                                &gathered,
                                rows,
                                shares.half(),
                                shares.world(),
                            )?
                        } else if let Some(packed) = packed_u16.as_ref() {
                            let gathered = self.index_gather.all_gather(packed)?;
                            kernels::unfold_row_shares_u16(
                                &gathered,
                                rows,
                                shares.half(),
                                shares.world(),
                            )?
                        } else {
                            self.gather_row_shares(
                                &local,
                                store,
                                step,
                                rows,
                                shares.half(),
                                shares.world(),
                            )?
                        };
                        (q_abs, Some(sel), MlaIndexWork::RowShare { rows: scored })
                    }
                    IndexRoute::PoolShards(_) => {
                        unreachable!("multi-row step cannot route to PoolShards")
                    }
                };
                self.mark(step, MlaPhase::Index(work));
                if let (Some(list), Some(sel)) = (selections, &sel) {
                    list.push((step.past, sel.clone()));
                }
                return self.attend_and_unabsorb(&q_abs, store, tier, sel.as_ref(), step);
            }
        }
        let qp = self.q_proj.forward(&finished.q_lora)?;
        self.attend_queries(&qp, &finished.w_idx, store, tier, step, selections)
    }

    #[cfg(feature = "v100")]
    pub(super) fn attend_and_unabsorb(
        &self,
        q_abs: &Tensor,
        store: &kernels::LatentCache,
        tier: Option<&cold_tier::ColdLatentTier>,
        sel: Option<&Tensor>,
        step: kernels::Step,
    ) -> Result<Tensor> {
        let rows = step.rows();
        if let Some(dcp) = &self.dcp_comm {
            if tier.is_some() {
                candle_core::bail!("ColdLatentTier is incompatible with MLA DCP=2");
            }
            let (ctx, lse) = kernels::attention_with_lse(
                q_abs,
                store,
                sel,
                step,
                self.kq_scale as f32,
                self.attn_rows(step),
            )?;
            self.mark(step, MlaPhase::Attention);
            let v_local = self.unabsorb(&ctx, rows)?;
            return dcp.merge_v(&v_local, &lse, self.local_heads);
        }
        let ctx = match tier {
            Some(t) if t.has_evicted_cold_blocks() => t.attention_for_layer(
                self.pool_cache_layer_id(),
                q_abs,
                store,
                sel,
                step,
                self.kq_scale as f32,
                self.attn_rows(step),
            )?,
            _ => kernels::attention(
                q_abs,
                store,
                sel,
                step,
                self.kq_scale as f32,
                self.attn_rows(step),
            )?,
        };
        self.mark(step, MlaPhase::Attention);
        self.unabsorb(&ctx, rows)
    }

    #[cfg(feature = "v100")]
    pub(super) fn decode_pool_shard_select(
        &self,
        qp: &Tensor,
        q_col: usize,
        w_idx: &Tensor,
        store: &kernels::LatentCache,
        step: kernels::Step,
        shards: index_plan::PoolShards,
    ) -> Result<(Tensor, Tensor)> {
        if store.kpool_shard_world() > 1 {
            let (q_abs, local_packed) = kernels::absorb_select_sharded_local(
                qp,
                q_col,
                w_idx,
                &self.attn_k_b,
                store,
                step,
            )?;
            let sel = self.gather_sharded_kpool_topk(
                &local_packed,
                step.rows(),
                store.kpool_shard_world(),
            )?;
            return Ok((q_abs, sel));
        }
        let row = index_kernels::RowQside {
            qp,
            q_col,
            w_idx,
            w_k: &self.attn_k_b,
            cache: store,
            step,
        };
        let part = index_kernels::absorb_score_shard(&row, shards, self.index.decode_rank)?;
        let reducer = self
            .index_decode_reduce
            .as_ref()
            .unwrap_or(&self.all_reduce);
        let all = reducer.sum_all_reduce(&part.candidates)?;
        let sel = index_kernels::merge_candidates(&all, shards)?;
        Ok((part.q_abs, sel))
    }

    /// Selection, absorb, attention and unabsorb of the q projection `qp`: `[rows, heads * 256]` f16 before o_proj.
    #[cfg(feature = "v100")]
    fn attend_queries(
        &self,
        qp: &Tensor,
        w_idx: &Tensor,
        store: &kernels::LatentCache,
        tier: Option<&cold_tier::ColdLatentTier>,
        step: kernels::Step,
        selections: Option<&mut Vec<(usize, Tensor)>>,
    ) -> Result<Tensor> {
        let rows = step.rows();
        let q_col = self.local_heads * self.qk_nope_head_dim;
        let route = self.index.route(IndexStep {
            batch: step.batch,
            tokens: step.tokens,
            past: step.past,
            verify: store.verify_pass(),
        });
        let (q_abs, sel, work) = if store.kpool_shard_world() > 1 && route != IndexRoute::Dense {
            let shard_world = store.kpool_shard_world();
            if rows == 1 {
                let (q_abs, local_packed) = kernels::absorb_select_sharded_local(
                    qp,
                    q_col,
                    w_idx,
                    &self.attn_k_b,
                    store,
                    step,
                )?;
                let sel = self.gather_sharded_kpool_topk(&local_packed, rows, shard_world)?;
                (q_abs, Some(sel), MlaIndexWork::PoolShard)
            } else {
                let local_packed =
                    kernels::index_select_sharded_local(qp, q_col, w_idx, store, step)?;
                let sel = self.gather_sharded_kpool_topk(&local_packed, rows, shard_world)?;
                (self.absorb(qp, rows)?, Some(sel), MlaIndexWork::PoolShard)
            }
        } else {
            match route {
                IndexRoute::Dense => (self.absorb(qp, rows)?, None, MlaIndexWork::Dense),
                IndexRoute::Replicated if rows == 1 => {
                    let (q_abs, sel) =
                        kernels::absorb_select(qp, q_col, w_idx, &self.attn_k_b, store, step)?;
                    (q_abs, Some(sel), MlaIndexWork::Replicated)
                }
                IndexRoute::Replicated => {
                    let sel = kernels::index_select(qp, q_col, w_idx, store, step)?;
                    (self.absorb(qp, rows)?, Some(sel), MlaIndexWork::Replicated)
                }
                IndexRoute::RowShares(shares) => {
                    let (front, back) = shares.halves_of_rank(self.index.rank);
                    let scored = front.len() + back.len();
                    let share = kernels::RowShare {
                        front,
                        back,
                        half: shares.half(),
                    };
                    let local = kernels::index_select_rows(qp, q_col, w_idx, store, step, share)?;
                    let sel = self.gather_row_shares(
                        &local,
                        store,
                        step,
                        rows,
                        shares.half(),
                        shares.world(),
                    )?;
                    let work = MlaIndexWork::RowShare { rows: scored };
                    (self.absorb(qp, rows)?, Some(sel), work)
                }
                IndexRoute::PoolShards(shards) => {
                    let (q_abs, sel) =
                        self.decode_pool_shard_select(qp, q_col, w_idx, store, step, shards)?;
                    (q_abs, Some(sel), MlaIndexWork::PoolShard)
                }
            }
        };
        self.mark(step, MlaPhase::Index(work));
        if let (Some(list), Some(sel)) = (selections, &sel) {
            list.push((step.past, sel.clone()));
        }
        self.attend_and_unabsorb(&q_abs, store, tier, sel.as_ref(), step)
    }

    #[cfg(feature = "v100")]
    fn gather_row_shares(
        &self,
        local: &Tensor,
        store: &kernels::LatentCache,
        step: kernels::Step,
        rows: usize,
        half: usize,
        world: usize,
    ) -> Result<Tensor> {
        if kernels::can_pack_row_shares_u16(store, step) {
            let packed = kernels::pack_row_shares_u16(local)?;
            let gathered = self.index_gather.all_gather(&packed)?;
            return kernels::unfold_row_shares_u16(&gathered, rows, half, world);
        }
        let gathered = self.index_gather.all_gather(local)?;
        kernels::unfold_row_shares(&gathered, rows, half, world)
    }

    /// Exact row mode plans the attention of a batched decode step for one row, as a step of each row alone is.
    #[cfg(feature = "v100")]
    pub(super) fn attn_rows(&self, step: kernels::Step) -> kernels::AttnRows {
        let batched_decode = step.tokens == 1 && step.rows() <= kernels::GEMV_MAX_TOKENS;
        if self.decode_rows == DecodeRows::Exact && batched_decode {
            kernels::AttnRows::Single
        } else {
            kernels::AttnRows::Step
        }
    }

    /// `qp [rows, heads * 256 + ...]` q_nope through the k half of kv_b: `[rows, heads, 512]` f16.
    #[cfg(feature = "v100")]
    pub(super) fn absorb(&self, qp: &Tensor, rows: usize) -> Result<Tensor> {
        let (h, dq, r) = (self.local_heads, self.qk_nope_head_dim, self.kv_lora_rank);
        if rows == 1 || (self.decode_rows == DecodeRows::Exact && rows <= kernels::GEMV_MAX_TOKENS)
        {
            return kernels::head_gemv(qp, 0, dq, &self.attn_k_b)?.reshape((rows, h, r));
        }
        if qp.device().is_cuda() && qp.dtype() == DType::F16 && self.attn_k_b.dtype() == DType::F16
        {
            let (q_rows, q_cols) = qp.dims2()?;
            if q_rows != rows || q_cols < h * dq {
                candle_core::bail!(
                    "MLA absorb expected qp [{rows}, >= {}], got {:?}",
                    h * dq,
                    qp.dims()
                );
            }
            return match qp.layout().stride() {
                &[qp_ld, 1] if qp_ld >= h * dq => head_gemm_f16(qp, qp_ld, &self.attn_k_b, rows),
                _ => {
                    let qp = qp.narrow(1, 0, h * dq)?.contiguous()?;
                    head_gemm_f16(&qp, h * dq, &self.attn_k_b, rows)
                }
            };
        }
        qp.narrow(1, 0, h * dq)?
            .contiguous()?
            .reshape((rows, h, dq))?
            .transpose(0, 1)?
            .contiguous()?
            .matmul(&self.attn_k_b.transpose(1, 2)?)?
            .transpose(0, 1)?
            .contiguous()
    }

    /// `ctx [rows, heads, 512]` through the v half of kv_b: `[rows, heads * 256]` f16.
    #[cfg(feature = "v100")]
    pub(super) fn unabsorb(&self, ctx: &Tensor, rows: usize) -> Result<Tensor> {
        let (h, r, v) = (self.local_heads, self.kv_lora_rank, self.v_head_dim);
        if rows == 1 || (self.decode_rows == DecodeRows::Exact && rows <= kernels::GEMV_MAX_TOKENS)
        {
            return kernels::head_gemv(&ctx.reshape((rows, h * r))?, 0, r, &self.attn_v_b);
        }
        if ctx.device().is_cuda()
            && ctx.dtype() == DType::F16
            && self.attn_v_b.dtype() == DType::F16
        {
            if ctx.dims() != [rows, h, r] {
                candle_core::bail!(
                    "MLA unabsorb expected ctx [{rows}, {h}, {r}], got {:?}",
                    ctx.dims()
                );
            }
            let ctx = ctx.contiguous()?;
            return head_gemm_f16(&ctx, h * r, &self.attn_v_b, rows)?.reshape((rows, h * v));
        }
        ctx.transpose(0, 1)?
            .contiguous()?
            .matmul(&self.attn_v_b.transpose(1, 2)?)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((rows, h * v))
    }

    pub(super) fn forward_reference(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
    ) -> Result<Tensor> {
        let (b, s, hid) = x.dims3()?;
        cache.wait_pending_restore_event(x.device())?;
        let s_prev = cache.seqlen;
        let (new, queries) = self.ref_project(x, false)?;
        let tokens = cache.append_reference(new)?;
        let rows = (0..b)
            .flat_map(|batch| {
                (0..s).map(move |query| RefRow {
                    batch,
                    query,
                    pos: s_prev + query,
                })
            })
            .collect::<Vec<_>>();
        let pooled = self.ref_pools(&tokens, &rows, false)?;
        let (out, _) = self.ref_attend(&tokens, pooled.as_ref(), &queries, &rows, None, false)?;
        cache.seqlen += s;
        let out = out.reshape((b, s, hid))?.to_dtype(x.dtype())?;
        self.all_reduce.sum_all_reduce(&out)
    }

    pub(super) fn forward_reference_verify(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
    ) -> Result<Tensor> {
        let rows = x.dim(1)?;
        let out = self.forward_reference(x, cache)?;
        cache.seqlen -= rows;
        cache.verify_rows = Some(rows);
        Ok(out)
    }

    pub(super) fn forward_reference_tree(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextMlaCache,
        tree_mask: &[u16],
    ) -> Result<Tensor> {
        cache.wait_pending_restore_event(x.device())?;
        let (b, s, hid) = x.dims3()?;
        let s_prev = cache.seqlen;
        let (new, queries) = self.ref_project(x, false)?;
        let tokens = cache.append_reference(new)?;
        let mut outs = Vec::with_capacity(s);
        for (q, &mask) in tree_mask.iter().take(s).enumerate() {
            let mut anc: Vec<u32> = (0..s_prev as u32).collect();
            anc.extend(
                (0..=q)
                    .filter(|&i| (mask >> i) & 1 != 0)
                    .map(|i| (s_prev + i) as u32),
            );
            let ids = Tensor::from_vec(anc.clone(), anc.len(), x.device())?;
            let branch = RefTokens {
                latent: tokens.latent.index_select(&ids, 1)?,
                k_idx: tokens.k_idx.index_select(&ids, 1)?,
                gate: tokens.gate.index_select(&ids, 1)?,
            };
            let row = [RefRow {
                batch: 0,
                query: q,
                pos: anc.len() - 1,
            }];
            let pooled = self.ref_pools(&branch, &row, false)?;
            outs.push(
                self.ref_attend(&branch, pooled.as_ref(), &queries, &row, None, false)?
                    .0,
            );
        }
        cache.verify_rows = Some(s);
        let out = Tensor::cat(&outs, 0)?
            .reshape((b, s, hid))?
            .to_dtype(x.dtype())?;
        self.all_reduce.sum_all_reduce(&out)
    }

    /// Reference projections of `x [b, s, hidden]`: the tokens' cache state and the queries.
    fn ref_project(&self, x: &Tensor, mimic: bool) -> Result<(RefTokens, RefQueries)> {
        let (b, s, _) = x.dims3()?;
        let (ql, r) = (self.q_lora_rank, self.kv_lora_rank);
        let (hi, di) = (self.indexer.index_n_heads, self.indexer.index_head_dim);
        let (h, dq) = (self.local_heads, self.qk_nope_head_dim);
        let xp = f16_round(self.x_proj.forward_f32(x)?, mimic)?;
        let q_lora = f16_round(
            rms_norm_ref(
                &xp.narrow(2, 0, ql)?,
                &self.q_a_layernorm,
                self.rms_norm_eps,
            )?,
            mimic,
        )?;
        let latent = f16_round(
            rms_norm_ref(
                &xp.narrow(2, ql, r)?,
                &self.kv_a_layernorm,
                self.rms_norm_eps,
            )?,
            mimic,
        )?;
        let k_idx = f16_round(
            layer_norm_ref(
                &xp.narrow(2, ql + r, di)?,
                &self.indexer.k_norm_weight,
                &self.indexer.k_norm_bias,
                self.indexer.layer_norm_eps,
            )?,
            mimic,
        )?;
        let gate = xp.narrow(2, ql + r + di, di)?.contiguous()?;
        let w_idx = (xp.narrow(2, ql + r + 2 * di, hi)?.contiguous()? * self.indexer.weight_scale)?;
        let qp = f16_round(self.q_proj.forward_f32(&q_lora)?, mimic)?;
        let q_abs = qp
            .narrow(2, 0, h * dq)?
            .contiguous()?
            .reshape((b * s, h, dq))?
            .transpose(0, 1)?
            .contiguous()?
            .matmul(
                &self
                    .attn_k_b
                    .to_dtype(DType::F32)?
                    .transpose(1, 2)?
                    .contiguous()?,
            )?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((b, s, h, r))?;
        let q_idx = qp
            .narrow(2, h * dq, hi * di)?
            .contiguous()?
            .reshape((b, s, hi, di))?;
        Ok((
            RefTokens {
                latent,
                k_idx,
                gate,
            },
            RefQueries {
                q_abs: f16_round(q_abs, mimic)?,
                q_idx,
                w_idx,
            },
        ))
    }

    /// The pooled index keys, when some of `rows` selects.
    fn ref_pools(
        &self,
        tokens: &RefTokens,
        rows: &[RefRow],
        mimic: bool,
    ) -> Result<Option<Tensor>> {
        let keep = self.indexer.index_topk / self.indexer.kpool_size;
        if rows
            .iter()
            .all(|row| (row.pos + 1) / self.indexer.kpool_size <= keep)
        {
            return Ok(None);
        }
        Ok(Some(f16_round(
            self.indexer.k_pool.compress(&tokens.k_idx, &tokens.gate)?,
            mimic,
        )?))
    }

    /// Reference attention of `rows` (f32): each row's selection (or `forced[i]` when given) and output `[rows, hidden]`.
    fn ref_attend(
        &self,
        tokens: &RefTokens,
        pooled: Option<&Tensor>,
        queries: &RefQueries,
        rows: &[RefRow],
        forced: Option<&[Option<Vec<u32>>]>,
        mimic: bool,
    ) -> Result<(Tensor, Vec<RefSelection>)> {
        let kp = self.indexer.kpool_size;
        let keep = self.indexer.index_topk / kp;
        let device = tokens.latent.device();
        let v_b = self.attn_v_b.to_dtype(DType::F32)?;
        let mut values = Vec::with_capacity(rows.len());
        let mut selections = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let n_pools = (row.pos + 1) / kp;
            let selection = match pooled {
                Some(pooled) if n_pools > keep => {
                    let q = queries.q_idx.i((row.batch, row.query))?;
                    let w = queries.w_idx.i((row.batch, row.query))?;
                    let k = pooled.i(row.batch)?.narrow(0, 0, n_pools)?;
                    let scores = q
                        .matmul(&k.t()?)?
                        .relu()?
                        .broadcast_mul(&w.unsqueeze(1)?)?
                        .sum(0)?
                        .to_vec1::<f32>()?;
                    RefSelection {
                        pools: Some(top_pools(&scores, keep)),
                        scores,
                    }
                }
                _ => RefSelection {
                    pools: None,
                    scores: Vec::new(),
                },
            };
            let chosen = forced
                .and_then(|f| f[i].as_ref())
                .or(selection.pools.as_ref());
            let mut ids: Vec<u32> = match chosen {
                Some(pools) => pools
                    .iter()
                    .flat_map(|&p| (0..kp as u32).map(move |o| p * kp as u32 + o))
                    .collect(),
                None => (0..(n_pools * kp) as u32).collect(),
            };
            ids.extend((n_pools * kp) as u32..=row.pos as u32);
            let n = ids.len();
            let ids = Tensor::from_vec(ids, n, device)?;
            let lat = tokens.latent.i(row.batch)?.index_select(&ids, 0)?;
            let q = queries.q_abs.i((row.batch, row.query))?;
            let att = candle_nn::ops::softmax_last_dim(&(q.matmul(&lat.t()?)? * self.kq_scale)?)?;
            let ctx = f16_round(att.matmul(&lat)?, mimic)?;
            let v = f16_round(v_b.matmul(&ctx.unsqueeze(2)?)?.squeeze(2)?, mimic)?;
            values.push(v.flatten_all()?);
            selections.push(selection);
        }
        let v = Tensor::stack(&values, 0)?;
        let out = f16_round(self.o_proj.forward_f32(&v)?, mimic)?;
        Ok((out, selections))
    }
}

/// Column-major `y_b^T = w_b . x_b^T` on tensor cores with f32 accumulation for row-major per-head `[rows, h, out]`.
#[cfg(feature = "v100")]
fn head_gemm_f16(x: &Tensor, x_ld: usize, w: &Tensor, rows: usize) -> Result<Tensor> {
    use std::ffi::c_void;

    use candle_core::cuda_backend::{
        cudarc::cublas::{result::gemm_strided_batched_ex, sys},
        WrapErr,
    };

    use crate::cuda::qwen4_exp::dev_ptr;

    const ALPHA: f32 = 1.0;
    const BETA: f32 = 0.0;
    let (h, out_dim, k) = w.dims3()?;
    let w = w.contiguous()?;
    let c_int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
    let c_stride = |v: usize| i64::try_from(v).map_err(candle_core::Error::wrap);
    let blas = x.device().as_cuda_device()?.cublas_handle();
    // Safety: cuBLAS writes all rows * h * out_dim outputs (beta is 0).
    let y = unsafe { Tensor::empty((rows, h, out_dim), DType::F16, x.device())? };
    mistralrs_quant::v100_retain_capture_tensors([&w, x, &y])?;
    unsafe {
        gemm_strided_batched_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            c_int(out_dim)?,
            c_int(rows)?,
            c_int(k)?,
            std::ptr::from_ref(&ALPHA).cast::<c_void>(),
            dev_ptr(&w)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            c_stride(out_dim * k)?,
            dev_ptr(x)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(x_ld)?,
            c_stride(k)?,
            std::ptr::from_ref(&BETA).cast::<c_void>(),
            dev_ptr(&y)? as *mut c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(h * out_dim)?,
            c_stride(out_dim)?,
            c_int(h)?,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .w()?;
    Ok(y)
}

#[cfg(test)]
fn tiny_mla_config(index_topk: usize) -> Glm5NextConfig {
    use crate::models::glm5_next::Glm5NextLayerType;
    Glm5NextConfig {
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        moe_intermediate_size: 16,
        num_hidden_layers: 1,
        nextn_predict_layers: 0,
        num_attention_heads: 4,
        n_shared_experts: 1,
        n_routed_experts: 8,
        routed_scaling_factor: 2.5,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
        norm_topk_prob: true,
        rms_norm_eps: 1e-5,
        layer_norm_eps: 1e-6,
        q_lora_rank: 8,
        kv_lora_rank: 8,
        qk_nope_head_dim: 4,
        qk_rope_head_dim: 0,
        v_head_dim: 4,
        index_n_heads: 2,
        index_head_dim: 4,
        index_topk,
        kpool_size: 4,
        linear_num_heads: 4,
        linear_head_dim: 4,
        linear_conv_kernel_dim: 4,
        kda_gate_lower_bound: -5.0,
        mhc_expansion_rate: 4,
        mhc_sinkhorn_iters: 20,
        mhc_norm_eps: 1e-6,
        swiglu_limit: 10.0,
        shared_swiglu_limit: 10.0,
        max_position_embeddings: 128,
        tie_word_embeddings: false,
        layer_types: vec![Glm5NextLayerType::MlaAttention],
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;

    #[test]
    fn kpool_compressor_averages_4_token_blocks_with_ape() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_mla_config(8);
        let mut tensors = HashMap::new();
        tensors.insert(
            "gate.weight".to_string(),
            Tensor::zeros((cfg.index_head_dim, cfg.hidden_size), DType::F32, &dev)?,
        );
        tensors.insert(
            "ape".to_string(),
            Tensor::zeros((cfg.kpool_size, cfg.index_head_dim), DType::F32, &dev)?,
        );
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comp = Glm5NextKPoolCompressor::load(vb, &cfg)?;

        let k_idx = Tensor::arange(0f32, 32f32, &dev)?.reshape((1, 8, 4))?;
        let x_gate = Tensor::zeros((1, 8, 4), DType::F32, &dev)?;
        let pooled = comp.compress(&k_idx, &x_gate)?;
        assert_eq!(pooled.dims(), &[1, 2, 4]);
        let vals = pooled.to_vec3::<f32>()?;
        assert!((vals[0][0][0] - 6.0).abs() < 1e-5);
        assert!((vals[0][1][0] - 22.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn top_pools_breaks_ties_by_index_and_sorts() {
        let scores = [0.5, 2.0, 2.0, -1.0, 3.0, 2.0];
        assert_eq!(top_pools(&scores, 3), vec![1, 2, 4]);
        assert_eq!(top_pools(&scores, 4), vec![1, 2, 4, 5]);
    }

    #[test]
    fn absorbed_mla_runs_dense_and_sparse_kpool_paths() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_mla_config(4);
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let qk = cfg.qk_nope_head_dim;
        let kv = cfg.kv_lora_rank;
        let v = cfg.v_head_dim;

        let mut tensors = HashMap::new();
        let mut put = |name: &str, t: Tensor| {
            tensors.insert(name.to_string(), t);
        };
        put(
            "q_a_proj.weight",
            Tensor::randn(0f32, 0.1, (cfg.q_lora_rank, h), &dev)?,
        );
        put(
            "q_a_layernorm.weight",
            Tensor::ones((cfg.q_lora_rank,), DType::F32, &dev)?,
        );
        put(
            "q_b_proj.weight",
            Tensor::randn(0f32, 0.1, (heads * qk, cfg.q_lora_rank), &dev)?,
        );
        put(
            "kv_a_proj_with_mqa.weight",
            Tensor::randn(0f32, 0.1, (kv, h), &dev)?,
        );
        put(
            "kv_a_layernorm.weight",
            Tensor::ones((kv,), DType::F32, &dev)?,
        );
        put(
            "attn_k_b.weight",
            Tensor::randn(0f32, 0.1, (heads, kv, qk), &dev)?,
        );
        put(
            "attn_v_b.weight",
            Tensor::randn(0f32, 0.1, (heads, v, kv), &dev)?,
        );
        put(
            "o_proj.weight",
            Tensor::randn(0f32, 0.1, (h, heads * v), &dev)?,
        );
        put(
            "indexer.wq_b.weight",
            Tensor::randn(
                0f32,
                0.1,
                (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank),
                &dev,
            )?,
        );
        put(
            "indexer.wk.weight",
            Tensor::randn(0f32, 0.1, (cfg.index_head_dim, h), &dev)?,
        );
        put(
            "indexer.k_norm.weight",
            Tensor::ones((cfg.index_head_dim,), DType::F32, &dev)?,
        );
        put(
            "indexer.k_norm.bias",
            Tensor::zeros((cfg.index_head_dim,), DType::F32, &dev)?,
        );
        put(
            "indexer.weights_proj.weight",
            Tensor::randn(0f32, 0.1, (cfg.index_n_heads, h), &dev)?,
        );
        put(
            "indexer.k_pool.gate.weight",
            Tensor::randn(0f32, 0.1, (cfg.index_head_dim, h), &dev)?,
        );
        put(
            "indexer.k_pool.ape",
            Tensor::zeros((cfg.kpool_size, cfg.index_head_dim), DType::F32, &dev)?,
        );

        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = Arc::new(Comm::from_device(mistralrs_quant::Id::new(), &dev, 0, 1)?);
        let mla = Glm5NextMla::load(vb, &cfg, &comm)?;

        let mut cache = Glm5NextMlaCache::default();
        let x_dense = Tensor::randn(0f32, 0.2, (1, 4, h), &dev)?;
        let out_dense = mla.forward(&x_dense, &mut cache)?;
        assert_eq!(out_dense.dims(), &[1, 4, h]);

        let x_sparse = Tensor::randn(0f32, 0.2, (1, 7, h), &dev)?;
        let out_sparse = mla.forward(&x_sparse, &mut cache)?;
        assert_eq!(out_sparse.dims(), &[1, 7, h]);
        assert_eq!(cache.seqlen(), 11);

        let mut whole = Glm5NextMlaCache::default();
        let x_all = Tensor::cat(&[&x_dense, &x_sparse], 1)?;
        let out_all = mla.forward(&x_all, &mut whole)?;
        let split = Tensor::cat(&[&out_dense, &out_sparse], 1)?;
        let diff = (out_all - split)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "chunked and whole prefill differ by {diff}");
        Ok(())
    }
}

/// Fake quantization of f16 latent rows for the real-weight bit-width study: the rows are quantized and dequantized on the
/// device, so that attention reads exactly what it would read from a cache in that format.
#[cfg(all(test, feature = "v100"))]
pub(super) mod fake_quant {
    use std::fmt;

    use candle_core::{DType, Result, Tensor, D};

    const LATENT_DIM: usize = 512;
    // The kernels floor the f16 scale of a group at the smallest f16 subnormal.
    const MIN_SCALE: f64 = 1.0 / 16_777_216.0;
    const E4M3_MAX: f64 = 448.0;
    // Clamp bounds that survive the cast to f32.
    const TENSOR_MAX: f64 = 1e30;
    const TENSOR_MIN: f64 = 1e-30;
    const E4M3_MIN_NORMAL_EXP: f64 = -6.0;
    const E4M3_MANTISSA_BITS: f64 = 3.0;
    // Exponents of the powers of two the e4m3 scales and steps are looked up for (exact, unlike exp(k ln 2)).
    const POW2_MIN_EXP: i32 = -60;
    const POW2_MAX_EXP: i32 = 20;
    // Pooled index key bytes per token: 128 f16 per 4 tokens.
    const POOLED_KEY_BYTES: usize = 64;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum SimFormat {
        // Signed integers of `bits` bits (largest code 2^(bits-1) - 1), one f16 scale (group max over the largest code) per
        // `group` values; the first `keep_first` tokens of each sequence stay f16.
        Int {
            bits: u32,
            group: usize,
            keep_first: usize,
        },
        // e4m3 elements with one power-of-two scale (a UE8M0 byte) per `group` values.
        E4m3Pow2 {
            group: usize,
        },
    }

    impl std::str::FromStr for SimFormat {
        type Err = String;

        // `int{bits}g{group}` with an optional `s{tokens}` suffix, or `e4m3g{group}p2`.
        fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
            let bad = || {
                format!("unknown latent format {s:?}, expected int8g64, int10g64s4 or e4m3g64p2")
            };
            let number = |text: &str| text.parse::<usize>().map_err(|_| bad());
            if let Some(rest) = s.strip_prefix("e4m3g") {
                let group = number(rest.strip_suffix("p2").ok_or_else(bad)?)?;
                return Self::checked(Self::E4m3Pow2 { group }).ok_or_else(bad);
            }
            let rest = s.strip_prefix("int").ok_or_else(bad)?;
            let (bits, rest) = rest.split_once('g').ok_or_else(bad)?;
            let (group, keep_first) = match rest.split_once('s') {
                Some((group, keep)) => (number(group)?, number(keep)?),
                None => (number(rest)?, 0),
            };
            let bits = u32::try_from(number(bits)?).map_err(|_| bad())?;
            Self::checked(Self::Int {
                bits,
                group,
                keep_first,
            })
            .ok_or_else(bad)
        }
    }

    impl fmt::Display for SimFormat {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match *self {
                Self::Int {
                    bits,
                    group,
                    keep_first: 0,
                } => write!(f, "int{bits}g{group}"),
                Self::Int {
                    bits,
                    group,
                    keep_first,
                } => write!(f, "int{bits}g{group}s{keep_first}"),
                Self::E4m3Pow2 { group } => write!(f, "e4m3g{group}p2"),
            }
        }
    }

    impl SimFormat {
        fn checked(format: Self) -> Option<Self> {
            let (bits, group) = match format {
                Self::Int { bits, group, .. } => (bits, group),
                Self::E4m3Pow2 { group } => (8, group),
            };
            ((2..=16).contains(&bits) && group > 0 && LATENT_DIM.is_multiple_of(group))
                .then_some(format)
        }

        fn group(self) -> usize {
            match self {
                Self::Int { group, .. } | Self::E4m3Pow2 { group } => group,
            }
        }

        /// Bytes per token per layer: the 512 elements at their width, one scale per group (2 bytes for the f16 scale of an
        /// integer format, 1 for the UE8M0 byte of e4m3) and the pooled index key. Tokens kept in f16 are not counted.
        pub(crate) fn token_bytes(self) -> usize {
            let groups = LATENT_DIM / self.group();
            let (element_bits, scale_bytes) = match self {
                Self::Int { bits, .. } => (bits as usize, 2),
                Self::E4m3Pow2 { .. } => (8, 1),
            };
            LATENT_DIM * element_bits / 8 + groups * scale_bytes + POOLED_KEY_BYTES
        }

        /// `rows [batch, tokens, 512]` f16 starting at position `first` of their sequences, quantized and dequantized back to
        /// f16.
        pub(crate) fn apply(self, rows: &Tensor, first: usize) -> Result<Tensor> {
            let (_, tokens, _) = rows.dims3()?;
            let keep = match self {
                Self::Int { keep_first, .. } => keep_first.saturating_sub(first).min(tokens),
                Self::E4m3Pow2 { .. } => 0,
            };
            if keep == tokens {
                return Ok(rows.clone());
            }
            let body = rows.narrow(1, keep, tokens - keep)?.contiguous()?;
            let quantized = self
                .quantize(&body.to_dtype(DType::F32)?)?
                .to_dtype(DType::F16)?;
            if keep == 0 {
                return Ok(quantized);
            }
            Tensor::cat(&[&rows.narrow(1, 0, keep)?, &quantized], 1)
        }

        // f32 `[batch, tokens, 512]` through the format and back.
        fn quantize(self, x: &Tensor) -> Result<Tensor> {
            let (batch, tokens, dim) = x.dims3()?;
            let group = self.group();
            let grouped = x.reshape((batch, tokens, dim / group, group))?;
            let amax = grouped.abs()?.max_keepdim(D::Minus1)?;
            let out = match self {
                Self::Int { bits, .. } => {
                    let qmax = f64::from((1u32 << (bits - 1)) - 1);
                    let scale = (amax / qmax)?
                        .clamp(MIN_SCALE, TENSOR_MAX)?
                        .to_dtype(DType::F16)?
                        .to_dtype(DType::F32)?;
                    let q = round_even(&grouped.broadcast_div(&scale)?)?.clamp(-qmax, qmax)?;
                    q.broadcast_mul(&scale)?
                }
                Self::E4m3Pow2 { .. } => {
                    let exponent = ((amax.clamp(TENSOR_MIN, TENSOR_MAX)? / E4M3_MAX)?.log()?
                        / std::f64::consts::LN_2)?
                        .ceil()?;
                    let scale = pow2(&exponent)?;
                    let scaled = grouped.broadcast_div(&scale)?;
                    e4m3_round(&scaled)?.broadcast_mul(&scale)?
                }
            };
            out.reshape((batch, tokens, dim))
        }
    }

    // 2^e for integer-valued f32 `exponents`, looked up so that the result is exact.
    fn pow2(exponents: &Tensor) -> Result<Tensor> {
        let ids = exponents
            .clamp(f64::from(POW2_MIN_EXP), f64::from(POW2_MAX_EXP))?
            .affine(1.0, -f64::from(POW2_MIN_EXP))?
            .to_dtype(DType::U32)?;
        let table: Vec<f32> = (POW2_MIN_EXP..=POW2_MAX_EXP)
            .map(|e| 2f32.powi(e))
            .collect();
        let len = table.len();
        let table = Tensor::from_vec(table, len, exponents.device())?;
        table
            .index_select(&ids.flatten_all()?, 0)?
            .reshape(exponents.shape())
    }

    // Round half to even, like the kernels' __float2int_rn and the float8 conversions.
    fn round_even(x: &Tensor) -> Result<Tensor> {
        let floor = x.floor()?;
        let diff = (x - &floor)?;
        let half = (&floor * 0.5)?;
        let odd = half
            .floor()?
            .eq(&half)?
            .to_dtype(DType::F32)?
            .affine(-1.0, 1.0)?;
        let up =
            (diff.gt(0.5)?.to_dtype(DType::F32)? + (diff.eq(0.5)?.to_dtype(DType::F32)? * odd)?)?;
        floor + up
    }

    // Each value rounded to the nearest e4m3 (3 mantissa bits, subnormals below 2^-6, at most 448).
    fn e4m3_round(y: &Tensor) -> Result<Tensor> {
        let ln2 = std::f64::consts::LN_2;
        let magnitude = y.abs()?;
        let exponent = ((magnitude
            .clamp(2f64.powf(E4M3_MIN_NORMAL_EXP), TENSOR_MAX)?
            .log()?
            / ln2)?)
            .floor()?;
        let step = pow2(&(exponent - E4M3_MANTISSA_BITS)?)?;
        let rounded = round_even(&magnitude.broadcast_div(&step)?)?
            .broadcast_mul(&step)?
            .clamp(0f64, E4M3_MAX)?;
        let sign = y.lt(0f64)?.to_dtype(DType::F32)?.affine(-2.0, 1.0)?;
        rounded.broadcast_mul(&sign)
    }
}
#[cfg(all(test, feature = "v100"))]
mod gpu_tests {
    use std::{collections::HashMap, time::Instant};

    use candle_core::Device;

    use super::*;

    const HIDDEN: usize = 4096;
    const TP4_HEADS: usize = 16;
    const TP8_HEADS: usize = 8;
    const DECODE_STEPS: usize = 5;
    const CONTEXTS: [usize; 6] = [5, 300, 2048, 2049, 5000, 9000];
    const TP8_CONTEXTS: [usize; 3] = [300, 2049, 9000];
    const FIXED_ROWS: [usize; 17] = [
        0, 1, 2, 3, 4, 63, 64, 65, 2047, 2048, 2050, 2051, 2052, 4095, 4096, 4097, 8191,
    ];
    const RANDOM_ROWS: usize = 24;
    const SEED: u64 = 0x61c5;
    // Max |gpu - ref| over a row's outputs relative to the row's max |ref|.
    const OUT_TOL: f32 = 1e-2;
    // Int8 rounding is about 0.6% RMS of a unit-variance latent; layer outputs have measured 0.6-0.9% of their max.
    const I8_OUT_TOL: f32 = 1.5e-2;
    // A group holding a large value spends its 127 levels on it, so the group's other values lose resolution.
    const I8_OUTLIER_TOL: f32 = 3e-2;
    // Device-past and host-past steps of one cache enqueue the same tiles in the same order.
    const DEVICE_PAST_TOL: f32 = 1e-3;
    // Contexts and decode steps that cover tiny caches, the pool boundary at 2048 with the dense-to-sparse switch at 2052,
    // and a context that is sparse throughout.
    const I8_STEP_CASES: [(usize, usize); 3] = [(5, 9), (2046, 9), (4099, 9)];
    const LATENT_GROUP: usize = 64;
    const LATENT_I8_ROW_BYTES: usize = kernels::KV_DIM + kernels::KV_DIM / LATENT_GROUP * 2;
    const LATENT_MIN_SCALE: f32 = 1.0 / 16_777_216.0;
    // Slack of the cache-level checks: f16 rounding of the stored latent and of the scale, relative.
    const LATENT_REL_SLACK: f32 = 3e-3;
    const OUTLIER_WEIGHT: f32 = 10.0;
    // A selection difference is a tie when the pool's reference score is this close (relative to the row's max |score|) to
    // the cut between the 512th and 513th score.
    const TIE_TOL: f32 = 1e-3;
    // Cached latents and pooled keys against the f16-rounded reference, relative to the largest value: an f16 rounding
    // flip is 2^-10 of it at most.
    const CACHE_TOL: f32 = 2e-3;
    // Rows past 32,768 tokens select through the split top-k; this one cuts its 17,500 pools into three chunks.
    const SPLIT_TOPK_CONTEXT: usize = 70_000;
    const PROFILE_ITERS: usize = 300;
    const BENCH_WARMUP: usize = 5;
    const BENCH_ITERS: usize = 40;
    const BENCH_CONTEXTS: [usize; 2] = [8192, 65_536];
    const BENCH_BATCHES: [usize; 2] = [1, 8];
    const BENCH_FORMATS: [Glm5NextKvFormat; 2] = [Glm5NextKvFormat::F16, Glm5NextKvFormat::I8G64];
    const BENCH_PREFILL_STEP: usize = 512;
    const BENCH_PREFILL: usize = 4096;

    fn glm_config(local_heads: usize) -> Glm5NextConfig {
        let mut cfg = tiny_mla_config(2048);
        cfg.hidden_size = HIDDEN;
        cfg.num_attention_heads = local_heads;
        cfg.q_lora_rank = kernels::Q_LORA;
        cfg.kv_lora_rank = kernels::KV_DIM;
        cfg.qk_nope_head_dim = kernels::QK_DIM;
        cfg.v_head_dim = kernels::V_DIM;
        cfg.index_n_heads = kernels::INDEX_HEADS;
        cfg.index_head_dim = kernels::INDEX_DIM;
        cfg.kpool_size = kernels::KPOOL;
        cfg
    }

    /// Random weights in the ranges of a trained layer: unit-variance projections of unit-variance inputs, norms near one.
    fn build(local_heads: usize, dev: &Device) -> Result<(Glm5NextMla, Glm5NextConfig)> {
        build_with(local_heads, dev, None)
    }

    /// [`build`] with the given kv_a_layernorm weight `[512]` f32 in place of the random one.
    fn build_with(
        local_heads: usize,
        dev: &Device,
        kv_norm: Option<Tensor>,
    ) -> Result<(Glm5NextMla, Glm5NextConfig)> {
        let cfg = glm_config(local_heads);
        let (h, q, r, dq, v) = (
            cfg.hidden_size,
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.qk_nope_head_dim,
            cfg.v_head_dim,
        );
        let (hi, di) = (cfg.index_n_heads, cfg.index_head_dim);
        let heads = local_heads;
        let mut t = HashMap::new();
        let mut linear = |name: &str, out: usize, inp: usize| -> Result<()> {
            let w = Tensor::randn(0f32, (inp as f32).powf(-0.5), (out, inp), dev)?;
            t.insert(format!("{name}.weight"), w.to_dtype(DType::F16)?);
            Ok(())
        };
        linear("q_a_proj", q, h)?;
        linear("q_b_proj", heads * dq, q)?;
        linear("kv_a_proj_with_mqa", r, h)?;
        linear("o_proj", h, heads * v)?;
        linear("indexer.wq_b", hi * di, q)?;
        linear("indexer.wk", di, h)?;
        linear("indexer.weights_proj", hi, h)?;
        linear("indexer.k_pool.gate", di, h)?;
        let near_one = |n: usize| -> Result<Tensor> { Tensor::randn(1f32, 0.1, n, dev) };
        t.insert("q_a_layernorm.weight".into(), near_one(q)?);
        t.insert(
            "kv_a_layernorm.weight".into(),
            match kv_norm {
                Some(w) => w,
                None => near_one(r)?,
            },
        );
        t.insert("indexer.k_norm.weight".into(), near_one(di)?);
        t.insert(
            "indexer.k_norm.bias".into(),
            Tensor::randn(0f32, 0.1, di, dev)?,
        );
        t.insert(
            "indexer.k_pool.ape".into(),
            Tensor::randn(0f32, 0.5, (cfg.kpool_size, di), dev)?,
        );
        t.insert(
            "attn_k_b.weight".into(),
            Tensor::randn(0f32, (dq as f32).powf(-0.5), (heads, r, dq), dev)?
                .to_dtype(DType::F16)?,
        );
        t.insert(
            "attn_v_b.weight".into(),
            Tensor::randn(0f32, (r as f32).powf(-0.5), (heads, v, r), dev)?.to_dtype(DType::F16)?,
        );
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(t, DType::F16, dev.clone());
        let comm = Arc::new(Comm::from_device(mistralrs_quant::Id::new(), dev, 0, 1)?);
        let mla = Glm5NextMla::load(vb, &cfg, &comm)?;
        assert!(
            mla.latent_kernels,
            "the test layer must take the V100 kernels"
        );
        Ok((mla, cfg))
    }

    fn check_rows(ctx: usize) -> Vec<usize> {
        let total = ctx + DECODE_STEPS;
        let mut rows: Vec<usize> = FIXED_ROWS.iter().copied().filter(|&r| r < ctx).collect();
        let mut state = SEED ^ ctx as u64;
        for _ in 0..RANDOM_ROWS.min(ctx) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rows.push((state >> 33) as usize % ctx);
        }
        rows.extend(ctx..total);
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()
    }

    fn max_rel_diff(a: &Tensor, reference: &Tensor) -> Result<f32> {
        let mag = reference
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        Ok(max_abs_diff(a, reference)? / mag.max(f32::MIN_POSITIVE))
    }

    struct Report {
        out_err: f32,
        latent_err: f32,
        pool_err: f32,
        selected_rows: usize,
        tie_swaps: usize,
        worst_tie: f32,
    }

    fn check_context(mla: &Glm5NextMla, dev: &Device, ctx: usize) -> Result<Report> {
        let total = ctx + DECODE_STEPS;
        let x = Tensor::randn(0f32, 1f32, (1, total, HIDDEN), dev)?.to_dtype(DType::F16)?;
        let mut cache = Glm5NextMlaCache::with_format(total, Glm5NextKvFormat::F16);
        let (prefill, mut sels) = mla.forward_with_selection(&x.narrow(1, 0, ctx)?, &mut cache)?;
        let mut outs = vec![prefill];
        for i in 0..DECODE_STEPS {
            let (out, s) = mla.forward_with_selection(&x.narrow(1, ctx + i, 1)?, &mut cache)?;
            outs.push(out);
            sels.extend(s);
        }
        assert_eq!(cache.seqlen(), total);
        let gpu_out = Tensor::cat(&outs, 1)?.i(0)?.to_dtype(DType::F32)?;
        let mut gpu_sel: HashMap<usize, Vec<u32>> = HashMap::new();
        for (past, sel) in &sels {
            for (j, row) in sel.to_vec2::<i32>()?.into_iter().enumerate() {
                let pools = row
                    .into_iter()
                    .filter(|&p| p >= 0)
                    .map(|p| p as u32)
                    .collect();
                gpu_sel.insert(past + j, pools);
            }
        }

        let mut token_parts = Vec::new();
        let mut query_parts = Vec::new();
        let mut done = 0;
        while done < total {
            let len = PREFILL_ROWS.min(total - done);
            let (tok, q) = mla.ref_project(&x.narrow(1, done, len)?, true)?;
            token_parts.push(tok);
            query_parts.push(q);
            done += len;
        }
        let cat = |f: &dyn Fn(usize) -> Tensor, n: usize| -> Result<Tensor> {
            Tensor::cat(&(0..n).map(f).collect::<Vec<_>>(), 1)
        };
        let n = token_parts.len();
        let tokens = RefTokens {
            latent: cat(&|i| token_parts[i].latent.clone(), n)?,
            k_idx: cat(&|i| token_parts[i].k_idx.clone(), n)?,
            gate: cat(&|i| token_parts[i].gate.clone(), n)?,
        };
        let queries = RefQueries {
            q_abs: cat(&|i| query_parts[i].q_abs.clone(), n)?,
            q_idx: cat(&|i| query_parts[i].q_idx.clone(), n)?,
            w_idx: cat(&|i| query_parts[i].w_idx.clone(), n)?,
        };

        let Some(MlaStore::Latent(store)) = &cache.store else {
            candle_core::bail!("the GPU path left no latent store");
        };
        let latent_err = max_rel_diff(
            &store.latent().i(0)?.narrow(0, 0, total)?,
            &tokens.latent.i(0)?,
        )?;
        let n_pools = total / kernels::KPOOL;
        let pooled_ref = f16_round(
            mla.indexer.k_pool.compress(&tokens.k_idx, &tokens.gate)?,
            true,
        )?;
        let pool_err = if n_pools > 0 {
            max_rel_diff(
                &store.kpool().i(0)?.narrow(0, 0, n_pools)?,
                &pooled_ref.i(0)?,
            )?
        } else {
            0.0
        };

        let rows = check_rows(ctx);
        let ref_rows = rows
            .iter()
            .map(|&pos| RefRow {
                batch: 0,
                query: pos,
                pos,
            })
            .collect::<Vec<_>>();
        let forced = rows
            .iter()
            .map(|pos| gpu_sel.get(pos).cloned())
            .collect::<Vec<_>>();
        let pooled = mla.ref_pools(&tokens, &ref_rows, true)?;
        let (ref_out, ref_sel) = mla.ref_attend(
            &tokens,
            pooled.as_ref(),
            &queries,
            &ref_rows,
            Some(forced.as_slice()),
            true,
        )?;

        let keep = kernels::TOPK_POOLS;
        let mut selected_rows = 0;
        let mut tie_swaps = 0;
        let mut worst_tie = 0f32;
        for ((pos, sel), gpu) in rows.iter().zip(&ref_sel).zip(&forced) {
            let Some(ref_pools) = &sel.pools else {
                assert!(
                    gpu.as_ref()
                        .is_none_or(|g| g.len() == (pos + 1) / kernels::KPOOL),
                    "row {pos}: a dense row selected a subset"
                );
                continue;
            };
            let gpu = gpu
                .as_ref()
                .unwrap_or_else(|| panic!("row {pos}: no GPU selection"));
            selected_rows += 1;
            assert_eq!(
                gpu.len(),
                keep,
                "row {pos}: GPU selected {} pools",
                gpu.len()
            );
            let mut sorted = sel.scores.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let cut = 0.5 * (sorted[keep - 1] + sorted[keep]);
            let scale = sorted[0].abs().max(sorted[sorted.len() - 1].abs());
            let gpu_set: std::collections::HashSet<u32> = gpu.iter().copied().collect();
            let ref_set: std::collections::HashSet<u32> = ref_pools.iter().copied().collect();
            for &p in gpu_set.symmetric_difference(&ref_set) {
                let gap = (sel.scores[p as usize] - cut).abs() / scale;
                worst_tie = worst_tie.max(gap);
                tie_swaps += 1;
                assert!(
                    gap <= TIE_TOL,
                    "row {pos}: pool {p} differs with score gap {gap:.3e} to the cut"
                );
            }
        }

        let ids = Tensor::from_vec(
            rows.iter().map(|&r| r as u32).collect::<Vec<_>>(),
            rows.len(),
            dev,
        )?;
        let gpu_rows = gpu_out.index_select(&ids, 0)?;
        let err = (&gpu_rows - &ref_out)?.abs()?.max(1)?.to_vec1::<f32>()?;
        let mag = ref_out.abs()?.max(1)?.to_vec1::<f32>()?;
        let out_err = err
            .iter()
            .zip(&mag)
            .map(|(e, m)| e / m.max(f32::MIN_POSITIVE))
            .fold(0f32, f32::max);
        Ok(Report {
            out_err,
            latent_err,
            pool_err,
            selected_rows,
            tie_swaps,
            worst_tie,
        })
    }

    fn run_contexts(local_heads: usize, contexts: &[usize]) -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let (mla, _) = build(local_heads, &dev)?;
        for &ctx in contexts {
            let started = Instant::now();
            let r = check_context(&mla, &dev, ctx)?;
            println!(
                "glm5 mla heads={local_heads} ctx={ctx}: out max rel err {:.3e}, latent rel err {:.3e}, pooled key rel err {:.3e}, \
                 {} selecting rows, {} tie swaps (worst gap {:.2e}), {:.1} s",
                r.out_err,
                r.latent_err,
                r.pool_err,
                r.selected_rows,
                r.tie_swaps,
                r.worst_tie,
                started.elapsed().as_secs_f64()
            );
            assert!(
                r.out_err <= OUT_TOL,
                "ctx {ctx}: output error {}",
                r.out_err
            );
            assert!(
                r.latent_err <= CACHE_TOL,
                "ctx {ctx}: latent error {}",
                r.latent_err
            );
            assert!(
                r.pool_err <= CACHE_TOL,
                "ctx {ctx}: pooled key error {}",
                r.pool_err
            );
        }
        Ok(())
    }

    #[test]
    fn glm5_mla_tp4_matches_reference() -> Result<()> {
        run_contexts(TP4_HEADS, &CONTEXTS)
    }

    #[test]
    fn glm5_mla_tp8_matches_reference() -> Result<()> {
        run_contexts(TP8_HEADS, &TP8_CONTEXTS)
    }

    #[test]
    fn glm5_mla_split_topk_matches_reference() -> Result<()> {
        run_contexts(TP4_HEADS, &[SPLIT_TOPK_CONTEXT])
    }

    // Sequences decoded together against each on its own, both stored as `format`.
    fn batched_matches_single(local_heads: usize, format: Glm5NextKvFormat) -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let (mla, _) = build(local_heads, &dev)?;
        let (batch, ctx, steps) = (3, 2300, 6);
        let x = random_input(&dev, batch, ctx + steps)?;
        let mut together = Glm5NextMlaCache::with_format(ctx + steps, format);
        let mut outs = vec![mla.forward(&x.narrow(1, 0, ctx)?, &mut together)?];
        for i in 0..steps {
            outs.push(mla.forward(&x.narrow(1, ctx + i, 1)?, &mut together)?);
        }
        let together = Tensor::cat(&outs, 1)?;
        for b in 0..batch {
            let mut alone = Glm5NextMlaCache::with_format(ctx + steps, format);
            let xb = x.narrow(0, b, 1)?;
            let mut outs = vec![mla.forward(&xb.narrow(1, 0, ctx - 7)?, &mut alone)?];
            outs.push(mla.forward(&xb.narrow(1, ctx - 7, 7 + 2)?, &mut alone)?);
            for i in 2..steps {
                outs.push(mla.forward(&xb.narrow(1, ctx + i, 1)?, &mut alone)?);
            }
            let alone = Tensor::cat(&outs, 1)?;
            let diff = max_abs_diff(&alone, &together.narrow(0, b, 1)?)?;
            let mag = together
                .narrow(0, b, 1)?
                .to_dtype(DType::F32)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            println!("glm5 mla batch row {b}: max diff {diff:.3e} of max {mag:.3e}");
            assert!(
                diff <= OUT_TOL * mag,
                "sequence {b} differs alone and batched by {diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn glm5_mla_batched_decode_matches_single() -> Result<()> {
        batched_matches_single(TP4_HEADS, Glm5NextKvFormat::F16)
    }

    #[test]
    fn glm5_mla_i8g64_batched_decode_matches_single() -> Result<()> {
        batched_matches_single(TP4_HEADS, Glm5NextKvFormat::I8G64)?;
        batched_matches_single(TP8_HEADS, Glm5NextKvFormat::I8G64)
    }

    fn random_input(dev: &Device, batch: usize, tokens: usize) -> Result<Tensor> {
        Tensor::randn(0f32, 1f32, (batch, tokens, HIDDEN), dev)?.to_dtype(DType::F16)
    }

    fn finite(t: &Tensor) -> Result<bool> {
        let t = t.to_dtype(DType::F32)?;
        let nans = t
            .ne(&t)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()?;
        let max = t.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(nans == 0.0 && max.is_finite())
    }

    #[derive(Clone, Copy, Debug)]
    struct StepCase {
        batch: usize,
        ctx: usize,
        steps: usize,
    }

    // A prefill of `ctx` tokens, then single-token steps for the rest of `x`; the output of every step. With `device_past`
    // the past is bound to the device before each single-token step, as a captured graph does.
    fn step_outputs(
        mla: &Glm5NextMla,
        x: &Tensor,
        ctx: usize,
        cache: &mut Glm5NextMlaCache,
        device_past: bool,
    ) -> Result<Vec<Tensor>> {
        let steps = x.dim(1)? - ctx;
        let mut outs = vec![mla.forward(&x.narrow(1, 0, ctx)?, cache)?];
        for i in 0..steps {
            if device_past {
                let past = i32::try_from(cache.seqlen()).map_err(candle_core::Error::wrap)?;
                cache.bind_device_past(Some(Tensor::new(&[past], x.device())?));
            }
            outs.push(mla.forward(&x.narrow(1, ctx + i, 1)?, cache)?);
        }
        Ok(outs)
    }

    // The worst step's max |got - want| relative to that step's max |want|; every `got` must be finite.
    fn worst_rel(got: &[Tensor], want: &[Tensor]) -> Result<f32> {
        let mut worst = 0f32;
        for (step, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(finite(g)?, "step {step}: non-finite output");
            worst = worst.max(max_rel_diff(g, w)?);
        }
        Ok(worst)
    }

    fn cache_of(format: Glm5NextKvFormat, case: StepCase) -> Glm5NextMlaCache {
        Glm5NextMlaCache::with_format(case.ctx + case.steps, format)
    }

    // The int8 latent cache against the f16 one on the same inputs: a prefill past the dense-to-sparse switch, then decode
    // steps, for 16 and 8 local heads and one and two sequences.
    #[test]
    fn glm5_mla_i8g64_close_to_f16() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        for heads in [TP4_HEADS, TP8_HEADS] {
            let (mla, _) = build(heads, &dev)?;
            for batch in [1, 2] {
                let case = StepCase {
                    batch,
                    ctx: 2600,
                    steps: 6,
                };
                let x = random_input(&dev, batch, case.ctx + case.steps)?;
                let want = step_outputs(
                    &mla,
                    &x,
                    case.ctx,
                    &mut cache_of(Glm5NextKvFormat::F16, case),
                    false,
                )?;
                let got = step_outputs(
                    &mla,
                    &x,
                    case.ctx,
                    &mut cache_of(Glm5NextKvFormat::I8G64, case),
                    false,
                )?;
                let worst = worst_rel(&got, &want)?;
                println!("glm5 mla i8g64 heads={heads} {case:?}: worst diff {worst:.3e} of max");
                assert!(
                    worst <= I8_OUT_TOL,
                    "heads {heads} {case:?}: i8g64 differs from f16 by {worst}"
                );
            }
        }
        Ok(())
    }

    // Decode steps that read their past from the device (the captured-graph launches) across pool boundaries and the
    // dense-to-sparse switch at 2052 tokens, against host-past steps of the same cache and against the f16 cache.
    #[test]
    fn glm5_mla_device_past_matches_host() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let (mla, _) = build(TP8_HEADS, &dev)?;
        let (ctx, steps) = (2046, 9);
        let x = random_input(&dev, 1, ctx + steps)?;
        let mut host = Glm5NextMlaCache::with_format(ctx + steps, Glm5NextKvFormat::F16);
        let mut device = Glm5NextMlaCache::with_format(ctx + steps, Glm5NextKvFormat::F16);
        mla.forward(&x.narrow(1, 0, ctx)?, &mut host)?;
        mla.forward(&x.narrow(1, 0, ctx)?, &mut device)?;
        for i in 0..steps {
            let xi = x.narrow(1, ctx + i, 1)?;
            let want = mla.forward(&xi, &mut host)?;
            let past = i32::try_from(device.seqlen()).map_err(candle_core::Error::wrap)?;
            device.bind_device_past(Some(Tensor::new(&[past], &dev)?));
            let got = mla.forward(&xi, &mut device)?;
            let diff = max_abs_diff(&got, &want)?;
            let mag = want
                .to_dtype(DType::F32)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let total = ctx + i + 1;
            println!(
                "glm5 mla device past at {total} tokens: max diff {diff:.3e} of max {mag:.3e}"
            );
            assert!(
                diff <= OUT_TOL * mag,
                "device past step at {total} tokens differs by {diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn glm5_mla_i8g64_device_past_matches_host() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        for heads in [TP8_HEADS, TP4_HEADS] {
            let (mla, _) = build(heads, &dev)?;
            for batch in [1, 3] {
                for (ctx, steps) in I8_STEP_CASES {
                    let case = StepCase { batch, ctx, steps };
                    let x = random_input(&dev, batch, ctx + steps)?;
                    let run_i8 = |device_past: bool| -> Result<Vec<Tensor>> {
                        step_outputs(
                            &mla,
                            &x,
                            ctx,
                            &mut cache_of(Glm5NextKvFormat::I8G64, case),
                            device_past,
                        )
                    };
                    let (host, device) = (run_i8(false)?, run_i8(true)?);
                    let f16 = step_outputs(
                        &mla,
                        &x,
                        ctx,
                        &mut cache_of(Glm5NextKvFormat::F16, case),
                        false,
                    )?;
                    let vs_host = worst_rel(&device, &host)?;
                    let vs_f16 = worst_rel(&device, &f16)?;
                    println!(
                        "glm5 mla i8g64 heads={heads} {case:?}: device vs host past {vs_host:.3e}, device past vs f16 {vs_f16:.3e}"
                    );
                    assert!(
                        vs_host <= DEVICE_PAST_TOL,
                        "heads {heads} {case:?}: device past differs from host past by {vs_host}"
                    );
                    assert!(
                        vs_f16 <= I8_OUT_TOL,
                        "heads {heads} {case:?}: device past differs from f16 by {vs_f16}"
                    );
                }
            }
        }
        Ok(())
    }

    // kv_a_layernorm weights per latent group of 64, with `spikes` channels set to OUTLIER_WEIGHT.
    fn kv_norm_profile(
        dev: &Device,
        groups: [f32; kernels::KV_DIM / LATENT_GROUP],
        spikes: &[usize],
    ) -> Result<Tensor> {
        let mut w: Vec<f32> = (0..kernels::KV_DIM)
            .map(|c| groups[c / LATENT_GROUP])
            .collect();
        for &c in spikes {
            w[c] = OUTLIER_WEIGHT;
        }
        Tensor::from_vec(w, kernels::KV_DIM, dev)
    }

    // Every stored group of the int8 cache against the f16 cache of the same inputs: the scale is the group's max over 127
    // (never below 2^-24), every value is within half a step, and a group of zeros stores zeros. Returns the worst error
    // in steps.
    fn check_quantized_latents(
        f16_cache: &Glm5NextMlaCache,
        i8_cache: &Glm5NextMlaCache,
        tokens: usize,
    ) -> Result<f32> {
        let (Some(MlaStore::Latent(a)), Some(MlaStore::Latent(b))) =
            (&f16_cache.store, &i8_cache.store)
        else {
            candle_core::bail!("both caches must hold kernel state");
        };
        let want = a
            .latent()
            .i(0)?
            .narrow(0, 0, tokens)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let packed = b.latent().i(0)?.narrow(0, 0, tokens)?.to_vec2::<u8>()?;
        let mut worst = 0f32;
        for (t, (row, bytes)) in want.iter().zip(&packed).enumerate() {
            assert_eq!(bytes.len(), LATENT_I8_ROW_BYTES, "token {t}: row size");
            for g in 0..kernels::KV_DIM / LATENT_GROUP {
                let vals = &row[g * LATENT_GROUP..(g + 1) * LATENT_GROUP];
                let at = kernels::KV_DIM + g * 2;
                let scale = half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32();
                let gmax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
                let ideal = (gmax / 127.0).max(LATENT_MIN_SCALE);
                if gmax / 127.0 < LATENT_MIN_SCALE * (1.0 - LATENT_REL_SLACK) {
                    assert_eq!(scale, LATENT_MIN_SCALE, "token {t} group {g}: floor scale");
                } else {
                    // Scales below 2^-14 are f16 subnormals, spaced 2^-24 apart.
                    assert!(
                        (scale - ideal).abs() <= ideal * LATENT_REL_SLACK + LATENT_MIN_SCALE * 0.5,
                        "token {t} group {g}: scale {scale} for ideal {ideal}"
                    );
                }
                for (j, v) in vals.iter().enumerate() {
                    let q = bytes[g * LATENT_GROUP + j] as i8;
                    let err = (f32::from(q) * scale - v).abs();
                    let bound = 0.6 * scale + v.abs() * 2f32.powi(-10) + 2f32.powi(-25);
                    assert!(
                        err <= bound,
                        "token {t} group {g} value {j}: {} for {v} at scale {scale}",
                        f32::from(q) * scale
                    );
                    assert!(
                        gmax != 0.0 || q == 0,
                        "token {t} group {g}: zeros stored as {q}"
                    );
                    worst = worst.max(err / scale);
                }
            }
        }
        Ok(worst)
    }

    // Latents whose groups are all zero, far below the scale floor, small, and (with spikes) dominated by one large value.
    #[test]
    fn glm5_mla_i8g64_scale_floor_and_outliers() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let profiles = [
            (
                "floor",
                [0.0, 1e-7, 1e-3, 1.0, 1.0, 1.0, 1.0, 1.0],
                vec![],
                I8_OUT_TOL,
            ),
            ("outliers", [1.0; 8], vec![7, 200, 400], I8_OUTLIER_TOL),
        ];
        for (name, groups, spikes, tol) in profiles {
            let (mla, _) = build_with(
                TP4_HEADS,
                &dev,
                Some(kv_norm_profile(&dev, groups, &spikes)?),
            )?;
            let case = StepCase {
                batch: 1,
                ctx: 2600,
                steps: 3,
            };
            let total = case.ctx + case.steps;
            let x = random_input(&dev, 1, total)?;
            let mut f16_cache = cache_of(Glm5NextKvFormat::F16, case);
            let mut i8_cache = cache_of(Glm5NextKvFormat::I8G64, case);
            let want = step_outputs(&mla, &x, case.ctx, &mut f16_cache, false)?;
            let got = step_outputs(&mla, &x, case.ctx, &mut i8_cache, false)?;
            let worst = worst_rel(&got, &want)?;
            let steps = check_quantized_latents(&f16_cache, &i8_cache, total)?;
            println!(
                "glm5 mla i8g64 {name}: output worst diff {worst:.3e}, latent error up to {steps:.3} steps"
            );
            assert!(worst <= tol, "{name}: i8g64 differs from f16 by {worst}");
        }
        Ok(())
    }

    use super::fake_quant::SimFormat;

    // The hook against the real int8 kernel path on the same prefill and decode steps. The kernel quantizes the f32 latent
    // and the hook the f16 one it left in the cache, so some elements round to the neighbouring code (and a group's f16 scale
    // may differ by one step of f16): the gap is at most a step and a bit, rare, and the two errors against the f16 cache
    // have the same RMS.
    const FAKE_QUANT_TOL: f32 = 5e-3;
    const FAKE_QUANT_MAX_FLIPS: f64 = 0.1;
    const FAKE_QUANT_MAX_GAP_STEPS: f32 = 1.2;
    const FAKE_QUANT_RMS_TOL: f64 = 0.03;

    fn sim_cache(format: SimFormat, tokens: usize) -> Glm5NextMlaCache {
        let mut cache = Glm5NextMlaCache::with_format(tokens, Glm5NextKvFormat::F16);
        cache.set_fake_quant(Arc::new(move |rows, first| format.apply(rows, first)));
        cache
    }

    #[derive(Debug)]
    struct LatentGap {
        elements: usize,
        // Elements where the two caches hold different codes, not just different f16 roundings of one code.
        flips: usize,
        widest_steps: f32,
        // RMS error of each cache against the f16 cache of the same inputs, relative to its RMS.
        real_error: f64,
        sim_error: f64,
    }

    // The dequantized int8 cache `real` against the rewritten f16 cache `sim`, both measured against the f16 cache `truth`.
    fn latent_gap(
        real: &Glm5NextMlaCache,
        sim: &Glm5NextMlaCache,
        truth: &Glm5NextMlaCache,
        batch: usize,
        tokens: usize,
    ) -> Result<LatentGap> {
        let (Some(MlaStore::Latent(a)), Some(MlaStore::Latent(b)), Some(MlaStore::Latent(c))) =
            (&real.store, &sim.store, &truth.store)
        else {
            candle_core::bail!("all caches must hold kernel state");
        };
        let rows_f32 = |cache: &kernels::LatentCache, seq: usize| -> Result<Vec<Vec<f32>>> {
            cache
                .latent()
                .i(seq)?
                .narrow(0, 0, tokens)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()
        };
        let mut gap = LatentGap {
            elements: 0,
            flips: 0,
            widest_steps: 0.0,
            real_error: 0.0,
            sim_error: 0.0,
        };
        let (mut real_sq, mut sim_sq, mut signal_sq) = (0f64, 0f64, 0f64);
        for seq in 0..batch {
            let packed = a.latent().i(seq)?.narrow(0, 0, tokens)?.to_vec2::<u8>()?;
            let (rewritten, original) = (rows_f32(b, seq)?, rows_f32(c, seq)?);
            for ((bytes, sim_row), true_row) in packed.iter().zip(&rewritten).zip(&original) {
                for g in 0..kernels::KV_DIM / LATENT_GROUP {
                    let at = kernels::KV_DIM + g * 2;
                    let scale = half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32();
                    for j in g * LATENT_GROUP..(g + 1) * LATENT_GROUP {
                        let code = f32::from(bytes[j] as i8);
                        let dequantized = half::f16::from_f32(code * scale).to_f32();
                        let steps = (dequantized - sim_row[j]).abs() / scale;
                        gap.elements += 1;
                        gap.flips += usize::from(steps > 0.5);
                        gap.widest_steps = gap.widest_steps.max(steps);
                        real_sq += f64::from((dequantized - true_row[j]).powi(2));
                        sim_sq += f64::from((sim_row[j] - true_row[j]).powi(2));
                        signal_sq += f64::from(true_row[j].powi(2));
                    }
                }
            }
        }
        gap.real_error = (real_sq / signal_sq).sqrt();
        gap.sim_error = (sim_sq / signal_sq).sqrt();
        Ok(gap)
    }

    #[test]
    fn glm5_mla_fake_int8_matches_the_i8g64_kernel() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let (mla, _) = build(TP4_HEADS, &dev)?;
        let (batch, ctx, steps) = (2, 2600, 3);
        let x = random_input(&dev, batch, ctx + steps)?;
        let format = SimFormat::Int {
            bits: 8,
            group: LATENT_GROUP,
            keep_first: 0,
        };
        let tokens = ctx + steps;
        let mut real = Glm5NextMlaCache::with_format(tokens, Glm5NextKvFormat::I8G64);
        let mut sim = sim_cache(format, tokens);
        let mut truth = Glm5NextMlaCache::with_format(tokens, Glm5NextKvFormat::F16);
        let want = step_outputs(&mla, &x, ctx, &mut real, false)?;
        let got = step_outputs(&mla, &x, ctx, &mut sim, false)?;
        let exact = step_outputs(&mla, &x, ctx, &mut truth, false)?;
        let worst = worst_rel(&got, &want)?;
        let (real_vs_f16, sim_vs_f16) = (worst_rel(&want, &exact)?, worst_rel(&got, &exact)?);
        let gap = latent_gap(&real, &sim, &truth, batch, tokens)?;
        println!(
            "glm5 mla fake {format}: outputs sim vs real {worst:.3e} (real vs f16 {real_vs_f16:.3e}, sim vs f16 {sim_vs_f16:.3e}) of max; latents {gap:?}"
        );
        assert!(worst <= FAKE_QUANT_TOL, "outputs differ by {worst}");
        assert!(
            gap.flips as f64 <= gap.elements as f64 * FAKE_QUANT_MAX_FLIPS
                && gap.widest_steps <= FAKE_QUANT_MAX_GAP_STEPS,
            "latents differ: {gap:?}"
        );
        assert!(
            (gap.sim_error / gap.real_error - 1.0).abs() <= FAKE_QUANT_RMS_TOL,
            "errors against f16 differ: {gap:?}"
        );
        Ok(())
    }

    fn rms_error(rows: &Tensor, quantized: &Tensor) -> Result<f64> {
        let (rows, quantized) = (rows.to_dtype(DType::F32)?, quantized.to_dtype(DType::F32)?);
        let err = (&quantized - &rows)?
            .sqr()?
            .mean_all()?
            .to_scalar::<f32>()?;
        let signal = rows.sqr()?.mean_all()?.to_scalar::<f32>()?;
        Ok((f64::from(err) / f64::from(signal)).sqrt())
    }

    #[test]
    fn glm5_mla_fake_quant_formats_behave() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let rows =
            Tensor::randn(0f32, 1f32, (2, 70, kernels::KV_DIM), &dev)?.to_dtype(DType::F16)?;
        let parse = |s: &str| s.parse::<SimFormat>().map_err(candle_core::Error::msg);
        let errors = ["int8g64", "int9g64", "int10g64", "int12g64"]
            .iter()
            .map(|name| rms_error(&rows, &parse(name)?.apply(&rows, 0)?))
            .collect::<Result<Vec<_>>>()?;
        println!("glm5 mla fake quant relative RMS error at 8, 9, 10 and 12 bits: {errors:?}");
        assert!(
            (5e-3..7e-3).contains(&errors[0]),
            "int8 error {}",
            errors[0]
        );
        for pair in errors[..3].windows(2) {
            assert!(
                (1.8..2.2).contains(&(pair[0] / pair[1])),
                "an extra bit halves the error: {errors:?}"
            );
        }
        assert!(
            errors[2] / errors[3] > 2.5,
            "12 bits beat 10 by a factor above 2.5: {errors:?}"
        );

        // The first four tokens of a sequence stay f16 whatever the chunk they arrive in.
        let sink = parse("int8g64s4")?;
        let changed = |q: &Tensor, from: usize, to: usize| -> Result<bool> {
            let diff = (q.narrow(1, from, to - from)?.to_dtype(DType::F32)?
                - rows.narrow(1, from, to - from)?.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
            Ok(diff > 0.0)
        };
        let q = sink.apply(&rows, 0)?;
        assert!(
            !changed(&q, 0, 4)? && changed(&q, 4, 70)?,
            "sink tokens of a first chunk"
        );
        let q = sink.apply(&rows.narrow(1, 0, 6)?.contiguous()?, 2)?;
        assert!(
            !changed(&q, 0, 2)? && changed(&q, 2, 6)?,
            "sink tokens of a later chunk"
        );
        let q = sink.apply(&rows, 4)?;
        assert!(changed(&q, 0, 70)?, "no sink tokens past position 4");

        // e4m3 with a power-of-two group scale against the float8 crate's rounding.
        let e4m3 = parse("e4m3g64p2")?;
        let got = e4m3
            .apply(&rows, 0)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let src = rows.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut differing = 0;
        for (want, have) in src.chunks(LATENT_GROUP).zip(got.chunks(LATENT_GROUP)) {
            let amax = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = 2f64.powf((f64::from(amax) / 448.0).log2().ceil());
            for (v, h) in want.iter().zip(have) {
                let q = float8::F8E4M3::from_f32((f64::from(*v) / scale) as f32).to_f32();
                let expected = half::f16::from_f32((f64::from(q) * scale) as f32).to_f32();
                differing += usize::from(expected != *h);
            }
        }
        println!(
            "glm5 mla fake e4m3g64p2: {differing} of {} values differ from the float8 crate",
            src.len()
        );
        assert!(
            differing * 500 <= src.len(),
            "{differing} values differ from the float8 crate"
        );

        assert_eq!(parse("int10g64")?.token_bytes(), 720);
        assert_eq!(
            parse("int8g64")?.token_bytes(),
            Glm5NextKvFormat::I8G64.token_bytes()
        );
        assert_eq!(e4m3.token_bytes(), 584);
        assert!("int8g63".parse::<SimFormat>().is_err() && "fp8".parse::<SimFormat>().is_err());
        Ok(())
    }

    fn time_us(dev: &Device, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
        for _ in 0..BENCH_WARMUP {
            f()?;
        }
        dev.synchronize()?;
        let started = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        dev.synchronize()?;
        Ok(started.elapsed().as_secs_f64() * 1e6 / iters as f64)
    }

    #[derive(Clone, Copy)]
    struct FillCase {
        batch: usize,
        ctx: usize,
        room: usize,
        format: Glm5NextKvFormat,
    }

    // A cache of `case.batch` sequences holding `case.ctx` random tokens, with room for `case.room` more. Every format sees
    // the same inputs.
    fn filled_cache(mla: &Glm5NextMla, dev: &Device, case: FillCase) -> Result<Glm5NextMlaCache> {
        dev.set_seed(SEED)?;
        let mut cache = Glm5NextMlaCache::with_format(case.ctx + case.room, case.format);
        let mut done = 0;
        while done < case.ctx {
            let len = BENCH_PREFILL_STEP.min(case.ctx - done);
            let x = random_input(dev, case.batch, len)?;
            mla.forward(&x, &mut cache)?;
            done += len;
        }
        Ok(cache)
    }

    // Layer time of a decode step (finish, q side, attention, absorb GEMVs, projections) per KV format.
    #[test]
    #[ignore]
    fn glm5_mla_bench() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        for heads in [TP4_HEADS, TP8_HEADS] {
            let (mla, cfg) = build(heads, &dev)?;
            for ctx in BENCH_CONTEXTS {
                for batch in BENCH_BATCHES {
                    let x = random_input(&dev, batch, 1)?;
                    let x2 = x.reshape((batch, HIDDEN))?;
                    let q_lora = Tensor::randn(0f32, 1f32, (batch, cfg.q_lora_rank), &dev)?
                        .to_dtype(DType::F16)?;
                    let v = Tensor::randn(0f32, 1f32, (batch, heads * cfg.v_head_dim), &dev)?
                        .to_dtype(DType::F16)?;
                    let proj = time_us(&dev, BENCH_ITERS, || {
                        mla.x_proj.forward(&x2)?;
                        mla.q_proj.forward(&q_lora)?;
                        mla.o_proj.forward(&v).map(drop)
                    })?;
                    for format in BENCH_FORMATS {
                        let case = FillCase {
                            batch,
                            ctx,
                            room: 1,
                            format,
                        };
                        let cache = filled_cache(&mla, &dev, case)?;
                        let layer = time_us(&dev, BENCH_ITERS, || {
                            let mut c = cache.clone();
                            mla.forward(&x, &mut c).map(drop)
                        })?;
                        println!(
                            "glm5 mla bench heads={heads} ctx={ctx} M={batch} {format:?}: layer {layer:.1} us (projection GEMVs {proj:.1} us, rest {:.1} us), world 1 so no all-reduce",
                            layer - proj
                        );
                    }
                }
            }
            let x = random_input(&dev, 1, BENCH_PREFILL)?;
            let long_ctx = BENCH_CONTEXTS[1] - BENCH_PREFILL;
            for format in BENCH_FORMATS {
                let prefill = time_us(&dev, 3, || {
                    let mut c = Glm5NextMlaCache::with_format(BENCH_PREFILL, format);
                    mla.forward(&x, &mut c).map(drop)
                })?;
                let long = filled_cache(
                    &mla,
                    &dev,
                    FillCase {
                        batch: 1,
                        ctx: long_ctx,
                        room: BENCH_PREFILL,
                        format,
                    },
                )?;
                let prefill_long = time_us(&dev, 3, || {
                    let mut c = long.clone();
                    mla.forward(&x, &mut c).map(drop)
                })?;
                println!(
                    "glm5 mla bench heads={heads} {format:?} prefill {BENCH_PREFILL} tokens: from empty {:.2} ms, after {long_ctx} tokens {:.2} ms",
                    prefill / 1e3,
                    prefill_long / 1e3
                );
            }
        }
        Ok(())
    }

    /// Decode steps of a filled cache per KV format for an nsys trace: the last PROFILE_ITERS steps of each format's
    /// window are its tail, and the kernel names differ by cache format.
    fn profile_decode(heads: usize, ctx: usize, batch: usize) -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        let (mla, _) = build(heads, &dev)?;
        let x = random_input(&dev, batch, 1)?;
        for format in BENCH_FORMATS {
            let case = FillCase {
                batch,
                ctx,
                room: 1,
                format,
            };
            let cache = filled_cache(&mla, &dev, case)?;
            let us = time_us(&dev, PROFILE_ITERS, || {
                let mut c = cache.clone();
                mla.forward(&x, &mut c).map(drop)
            })?;
            println!(
                "glm5 mla profile heads={heads} ctx={ctx} M={batch} {format:?}: {us:.1} us per step"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn glm5_mla_profile_tp4_8k_m1() -> Result<()> {
        profile_decode(TP4_HEADS, BENCH_CONTEXTS[0], 1)
    }

    #[test]
    #[ignore]
    fn glm5_mla_profile_tp4_64k_m1() -> Result<()> {
        profile_decode(TP4_HEADS, BENCH_CONTEXTS[1], 1)
    }

    #[test]
    #[ignore]
    fn glm5_mla_profile_tp4_64k_m8() -> Result<()> {
        profile_decode(TP4_HEADS, BENCH_CONTEXTS[1], 8)
    }

    mod verify {
        use candle_core::cuda_backend::cudarc::driver::{
            result::memcpy_dtod_async, sys::CUstreamCaptureMode,
        };

        use super::*;
        use crate::cuda::qwen4_exp::dev_ptr;
        use crate::pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
            CudaGraphMemoryPoolGuard,
        };

        const CONTEXTS: [usize; 8] = [5, 300, 2046, 2047, 2048, 2049, 5000, 9000];
        const TP8_CONTEXTS: [usize; 4] = [300, 2047, 2049, 5000];
        const MIN_ROWS: usize = 2;
        // Room past the context for the verify rows and the steps after a commit.
        const ROOM: usize = 64;
        const AFTER_COMMIT_STEPS: usize = 6;
        const ROUNDS: usize = 60;
        // Rounds from here cross the pool boundary at 2048 tokens and the dense-to-sparse switch at 2052.
        const ROUND_CONTEXTS: [usize; 2] = [2030, 6000];
        const ROUND_SEED: u64 = 0x5eed_ab1e;
        const GRAPH_CONTEXTS: [usize; 2] = [1500, 5000];
        const GRAPH_ROWS: usize = 6;
        const GRAPH_SHIFT: usize = 3;
        const BENCH_CONTEXTS: [usize; 4] = [1024, 8192, 32_768, 65_536];
        const BENCH_ROWS: [usize; 3] = [4, 6, 8];
        const BENCH_REPLAYS: usize = 200;
        const COMMIT_ITERS: usize = 1000;
        const COMMIT_ROWS: usize = 5;
        // Larger than the 6 MiB L2, so every timed replay starts cold.
        const EVICT_HALVES: usize = 16 << 20;

        pub(super) fn latent_of(cache: &Glm5NextMlaCache) -> Result<&kernels::LatentCache> {
            match &cache.store {
                Some(MlaStore::Latent(store)) => Ok(store),
                _ => candle_core::bail!("this GLM5 MLA cache holds no kernel state"),
            }
        }

        // A cache with its own copy of `cache`'s state and no device past.
        fn duplicate(cache: &Glm5NextMlaCache) -> Result<Glm5NextMlaCache> {
            Ok(Glm5NextMlaCache {
                store: Some(MlaStore::Latent(latent_of(cache)?.deep_copy()?)),
                device_past: None,
                verify_rows: None,
                #[cfg(feature = "cuda")]
                pending_restore_event: None,
                ..cache.clone()
            })
        }

        pub(super) fn past_tensor(past: usize, dev: &Device) -> Result<Tensor> {
            let past = i32::try_from(past).map_err(candle_core::Error::wrap)?;
            Tensor::new(&[past], dev)
        }

        // In-place copy into a buffer a captured graph reads (candle has no i32 copy kernel for slice_set).
        pub(super) fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
            assert!(dst.dims() == src.dims() && dst.dtype() == src.dtype() && src.is_contiguous());
            let stream = dst.device().as_cuda_device()?.cuda_stream();
            // Safety: both contiguous buffers outlive this stream-ordered copy, the caller synchronizes before reuse.
            unsafe {
                memcpy_dtod_async(
                    dev_ptr(dst)?,
                    dev_ptr(src)?,
                    dst.elem_count() * dst.dtype().size_in_bytes(),
                    stream.cu_stream(),
                )
            }
            .map_err(candle_core::Error::wrap)
        }

        fn bind_past(cache: &mut Glm5NextMlaCache, dev: &Device) -> Result<()> {
            cache.bind_device_past(Some(past_tensor(cache.seqlen(), dev)?));
            Ok(())
        }

        fn raw(t: &Tensor) -> Result<Vec<u16>> {
            let t = t.flatten_all()?;
            Ok(match t.dtype() {
                DType::F16 => t
                    .to_vec1::<half::f16>()?
                    .into_iter()
                    .map(|v| v.to_bits())
                    .collect(),
                DType::U8 => t.to_vec1::<u8>()?.into_iter().map(u16::from).collect(),
                other => candle_core::bail!("no raw view of {other:?}"),
            })
        }

        pub(super) fn same_bits(a: &Tensor, b: &Tensor) -> Result<bool> {
            Ok(a.dims() == b.dims() && raw(a)? == raw(b)?)
        }

        /// The latent rows and pooled keys from `from` up to the cache's length, and the whole ring.
        #[derive(PartialEq, Eq, Debug)]
        struct State {
            latent: Vec<u16>,
            kpool: Vec<u16>,
            ring: Vec<u16>,
        }

        fn state(cache: &Glm5NextMlaCache, from: usize) -> Result<State> {
            let store = latent_of(cache)?;
            let n = cache.seqlen();
            let first_pool = from / kernels::KPOOL;
            Ok(State {
                latent: raw(&store.latent().i(0)?.narrow(0, from, n - from)?)?,
                kpool: raw(&store.kpool().i(0)?.narrow(
                    0,
                    first_pool,
                    n / kernels::KPOOL - first_pool,
                )?)?,
                ring: raw(store.ring())?,
            })
        }

        fn filled(
            mla: &Glm5NextMla,
            dev: &Device,
            ctx: usize,
            format: Glm5NextKvFormat,
        ) -> Result<Glm5NextMlaCache> {
            filled_cache(
                mla,
                dev,
                FillCase {
                    batch: 1,
                    ctx,
                    room: ROOM,
                    format,
                },
            )
        }

        // One single-token finish per row of `xp` (no attention): the state sequential steps of those rows leave.
        fn finish_rows(
            mla: &Glm5NextMla,
            cache: &mut Glm5NextMlaCache,
            xp: &Tensor,
            dev: &Device,
        ) -> Result<()> {
            cache.bind_device_past(None);
            for j in 0..xp.dim(0)? {
                let store = cache.latent_store(1, 1, dev)?;
                let step = kernels::Step {
                    batch: 1,
                    tokens: 1,
                    past: cache.seqlen,
                };
                kernels::finish(&xp.narrow(0, j, 1)?, &mla.finish_weights(), &store, step)?;
                cache.seqlen += 1;
            }
            Ok(())
        }

        // Each verify row's finish outputs, cached latent and attention output against single-token steps (device past,
        // as in a decode graph) of the same projected rows, bit for bit.
        fn kernels_match(
            mla: &Glm5NextMla,
            base: &Glm5NextMlaCache,
            x: &Tensor,
            dev: &Device,
        ) -> Result<()> {
            let rows = x.dim(0)?;
            let p = base.seqlen();
            let w = mla.finish_weights();
            let xp = mla.x_proj.forward(x)?;
            let mut vc = duplicate(base)?;
            let vstore = vc
                .latent_store(1, rows, dev)?
                .with_device_past(Some(past_tensor(p, dev)?))?
                .verifying();
            let step = kernels::Step {
                batch: 1,
                tokens: rows,
                past: p,
            };
            let fin = kernels::finish_verify(&xp, &w, &vstore, step)?;
            let qp = mla.q_proj.forward(&fin.q_lora)?;
            let v_ver = mla.attend_queries(&qp, &fin.w_idx, &vstore, None, step, None)?;
            let mut sc = duplicate(base)?;
            for i in 0..rows {
                let s1 = kernels::Step {
                    batch: 1,
                    tokens: 1,
                    past: p + i,
                };
                let store = sc
                    .latent_store(1, 1, dev)?
                    .with_device_past(Some(past_tensor(p + i, dev)?))?;
                let f = kernels::finish(&xp.narrow(0, i, 1)?, &w, &store, s1)?;
                assert!(
                    same_bits(&f.q_lora, &fin.q_lora.narrow(0, i, 1)?)?,
                    "past {p} rows {rows}: row {i} q latent differs"
                );
                assert_eq!(
                    f.w_idx.flatten_all()?.to_vec1::<f32>()?,
                    fin.w_idx.narrow(0, i, 1)?.flatten_all()?.to_vec1::<f32>()?,
                    "past {p} rows {rows}: row {i} indexer weights differ"
                );
                let v1 =
                    mla.attend_queries(&qp.narrow(0, i, 1)?, &f.w_idx, &store, None, s1, None)?;
                let vr = v_ver.narrow(0, i, 1)?;
                assert!(
                    same_bits(&v1, &vr)?,
                    "past {p} rows {rows}: row {i} attention output differs, max diff {:.3e}",
                    max_abs_diff(&v1, &vr)?
                );
            }
            let (lv, ls) = (latent_of(&vc)?.latent(), latent_of(&sc)?.latent());
            assert!(
                same_bits(&lv.i(0)?.narrow(0, p, rows)?, &ls.i(0)?.narrow(0, p, rows)?)?,
                "past {p} rows {rows}: cached latents differ"
            );
            Ok(())
        }

        #[test]
        fn glm5_mla_verify_kernels_bit_exact() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            for (heads, contexts) in [(TP4_HEADS, &CONTEXTS[..]), (TP8_HEADS, &TP8_CONTEXTS[..])] {
                let mla = build(heads, &dev)?.0.with_decode_rows(DecodeRows::Exact);
                for format in BENCH_FORMATS {
                    for &ctx in contexts {
                        let base = filled(&mla, &dev, ctx, format)?;
                        let x = random_input(&dev, 1, MAX_VERIFY_ROWS)?.i(0)?;
                        for rows in MIN_ROWS..=MAX_VERIFY_ROWS {
                            kernels_match(&mla, &base, &x.narrow(0, 0, rows)?, &dev)?;
                        }
                        println!(
                            "glm5 mla verify kernels heads={heads} {format:?} ctx={ctx}: rows {MIN_ROWS}..={MAX_VERIFY_ROWS} bit-exact"
                        );
                    }
                }
            }
            Ok(())
        }

        // The worst row's max |got - want| relative to that row's max |want|, rows along dim 1.
        fn row_rel(got: &Tensor, want: &Tensor) -> Result<f32> {
            let mut worst = 0f32;
            for i in 0..want.dim(1)? {
                worst = worst.max(max_rel_diff(&got.narrow(1, i, 1)?, &want.narrow(1, i, 1)?)?);
            }
            Ok(worst)
        }

        // Layer outputs of verify passes against single-token decode (device past) of the same rows and against the
        // prefill-style multi-token step; the projections run on R rows against one, so these need not be bit-exact.
        #[test]
        fn glm5_mla_verify_matches_single_token() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            for (heads, contexts) in [(TP4_HEADS, &CONTEXTS[..]), (TP8_HEADS, &TP8_CONTEXTS[..])] {
                let (mla, _) = build(heads, &dev)?;
                let x = random_input(&dev, 1, MAX_VERIFY_ROWS)?;
                let xr = x.i(0)?;
                let batched = mla.x_proj.forward(&xr)?;
                let mut invariant = true;
                for i in 0..MAX_VERIFY_ROWS {
                    invariant &= same_bits(
                        &mla.x_proj.forward(&xr.narrow(0, i, 1)?)?,
                        &batched.narrow(0, i, 1)?,
                    )?;
                }
                println!(
                    "glm5 mla verify heads={heads}: x_proj rows of an 8-row GEMM equal 1-row GEMMs bit for bit: {invariant}"
                );
                for format in BENCH_FORMATS {
                    let tol = match format {
                        Glm5NextKvFormat::F16 => OUT_TOL,
                        Glm5NextKvFormat::I8G64 => I8_OUT_TOL,
                    };
                    for &ctx in contexts {
                        let base = filled(&mla, &dev, ctx, format)?;
                        let mut single = duplicate(&base)?;
                        let mut outs = Vec::with_capacity(MAX_VERIFY_ROWS);
                        for i in 0..MAX_VERIFY_ROWS {
                            bind_past(&mut single, &dev)?;
                            outs.push(mla.forward(&x.narrow(1, i, 1)?, &mut single)?);
                        }
                        let single = Tensor::cat(&outs, 1)?;
                        let mut vc = duplicate(&base)?;
                        let (mut vs_single, mut vs_multi, mut multi_vs_single) = (0f32, 0f32, 0f32);
                        let mut exact = true;
                        for rows in MIN_ROWS..=MAX_VERIFY_ROWS {
                            let xs = x.narrow(1, 0, rows)?;
                            let want = single.narrow(1, 0, rows)?;
                            // Odd row counts verify with the host past, even ones with a bound device past.
                            if rows % 2 == 0 {
                                bind_past(&mut vc, &dev)?;
                            } else {
                                vc.bind_device_past(None);
                            }
                            let got = mla.forward_verify(&xs, &mut vc)?;
                            assert_eq!(
                                vc.seqlen(),
                                ctx,
                                "a verify pass must not advance the cache"
                            );
                            let multi = mla.forward(&xs, &mut duplicate(&base)?)?;
                            exact &= same_bits(&got, &want)?;
                            vs_single = vs_single.max(row_rel(&got, &want)?);
                            vs_multi = vs_multi.max(row_rel(&got, &multi)?);
                            multi_vs_single = multi_vs_single.max(row_rel(&multi, &want)?);
                        }
                        println!(
                            "glm5 mla verify heads={heads} {format:?} ctx={ctx}: verify vs single-token {vs_single:.3e} (bit-exact {exact}), verify vs multi-token step {vs_multi:.3e}, multi-token step vs single-token {multi_vs_single:.3e}"
                        );
                        assert!(
                            vs_single <= tol,
                            "heads {heads} {format:?} ctx {ctx}: verify differs from single-token decode by {vs_single}"
                        );
                    }
                }
            }
            Ok(())
        }

        // After a verify pass and its commit the cache equals one that finished the accepted rows one by one, and both
        // continue identically through single-token steps and another verify pass with its commit.
        fn commit_case(
            mla: &Glm5NextMla,
            base: &Glm5NextMlaCache,
            x: &Tensor,
            rows: usize,
            accepted: usize,
            dev: &Device,
        ) -> Result<()> {
            let p = base.seqlen();
            let what = format!("past {p} rows {rows} accepted {accepted}");
            let xs = x.narrow(1, 0, rows)?;
            let mut verified = duplicate(base)?;
            bind_past(&mut verified, dev)?;
            mla.forward_verify(&xs, &mut verified)?;
            verified.commit_verified(accepted)?;
            let mut sequential = duplicate(base)?;
            let xp = mla.x_proj.forward(&xs.i(0)?)?;
            finish_rows(mla, &mut sequential, &xp.narrow(0, 0, accepted)?, dev)?;
            assert_eq!(verified.seqlen(), p + accepted, "{what}");
            assert!(
                state(&verified, p)? == state(&sequential, p)?,
                "{what}: state after the commit differs"
            );
            let mut next = rows;
            for k in 0..AFTER_COMMIT_STEPS {
                let xk = x.narrow(1, next, 1)?;
                next += 1;
                bind_past(&mut verified, dev)?;
                bind_past(&mut sequential, dev)?;
                let a = mla.forward(&xk, &mut verified)?;
                let b = mla.forward(&xk, &mut sequential)?;
                assert!(
                    same_bits(&a, &b)?,
                    "{what}: single-token step {k} after the commit differs"
                );
            }
            let again = MIN_ROWS + (rows + accepted) % (MAX_VERIFY_ROWS - MIN_ROWS + 1);
            let xv = x.narrow(1, next, again)?;
            bind_past(&mut verified, dev)?;
            bind_past(&mut sequential, dev)?;
            let a = mla.forward_verify(&xv, &mut verified)?;
            let b = mla.forward_verify(&xv, &mut sequential)?;
            assert!(
                same_bits(&a, &b)?,
                "{what}: the verify pass after the commit differs"
            );
            verified.commit_verified(again)?;
            sequential.commit_verified(again)?;
            assert!(
                state(&verified, p)? == state(&sequential, p)?,
                "{what}: state after the second commit differs"
            );
            Ok(())
        }

        #[test]
        fn glm5_mla_verify_commit_matches_sequential() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            let (mla, _) = build(TP8_HEADS, &dev)?;
            let started = Instant::now();
            for format in BENCH_FORMATS {
                for ctx in CONTEXTS {
                    let base = filled(&mla, &dev, ctx, format)?;
                    let x = random_input(&dev, 1, 2 * MAX_VERIFY_ROWS + AFTER_COMMIT_STEPS)?;
                    for rows in MIN_ROWS..=MAX_VERIFY_ROWS {
                        for accepted in 1..=rows {
                            commit_case(&mla, &base, &x, rows, accepted, &dev)?;
                        }
                    }
                    println!(
                        "glm5 mla verify commit {format:?} ctx={ctx}: every (rows, accepted) matches"
                    );
                }
            }
            println!(
                "glm5 mla verify commit: {:.1} s",
                started.elapsed().as_secs_f64()
            );
            Ok(())
        }

        struct Lcg(u64);

        impl Lcg {
            fn below(&mut self, n: usize) -> usize {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 33) as usize % n
            }
        }

        // Rounds of random length and acceptance with single-token steps mixed in: the verified cache keeps the state of
        // one that finished the accepted rows one by one and its rows stay within tolerance of the multi-token step of the
        // same projections. Rows against single-token decode (1-row GEMMs, so top-k near-ties can flip) are only reported.
        #[test]
        fn glm5_mla_verify_random_rounds() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            let (mla, _) = build(TP4_HEADS, &dev)?;
            let mut rng = Lcg(ROUND_SEED);
            for format in BENCH_FORMATS {
                let tol = match format {
                    Glm5NextKvFormat::F16 => OUT_TOL,
                    Glm5NextKvFormat::I8G64 => I8_OUT_TOL,
                };
                for ctx in ROUND_CONTEXTS {
                    let mut verified = filled_cache(
                        &mla,
                        &dev,
                        FillCase {
                            batch: 1,
                            ctx,
                            room: ROUNDS * (MAX_VERIFY_ROWS + 1),
                            format,
                        },
                    )?;
                    let mut sequential = duplicate(&verified)?;
                    let (mut worst, mut worst_same_proj, mut accepted_total, mut singles) =
                        (0f32, 0f32, 0, 0);
                    let (mut checked, mut outliers) = (0usize, 0usize);
                    for round in 0..ROUNDS {
                        let rows = MIN_ROWS + rng.below(MAX_VERIFY_ROWS - MIN_ROWS + 1);
                        let accepted = 1 + rng.below(rows);
                        let what = format!(
                            "{format:?} ctx {ctx} round {round} ({rows} rows, {accepted} accepted)"
                        );
                        let x = random_input(&dev, 1, rows)?;
                        let mut decoded = duplicate(&sequential)?;
                        let mut outs = Vec::with_capacity(rows);
                        for i in 0..rows {
                            bind_past(&mut decoded, &dev)?;
                            outs.push(mla.forward(&x.narrow(1, i, 1)?, &mut decoded)?);
                        }
                        bind_past(&mut verified, &dev)?;
                        let got = mla.forward_verify(&x, &mut verified)?;
                        let single = Tensor::cat(&outs, 1)?;
                        let multi = mla.forward(&x, &mut duplicate(&sequential)?)?;
                        for i in 0..rows {
                            let row = |t: &Tensor| t.narrow(1, i, 1);
                            let vs_single = max_rel_diff(&row(&got)?, &row(&single)?)?;
                            let vs_multi = max_rel_diff(&row(&got)?, &row(&multi)?)?;
                            worst = worst.max(vs_single);
                            worst_same_proj = worst_same_proj.max(vs_multi);
                            checked += 1;
                            if vs_single > tol {
                                outliers += 1;
                                println!(
                                    "glm5 mla verify rounds {what} row {i} at {}: vs single-token {vs_single:.3e}, vs multi-token step {vs_multi:.3e}, multi-token step vs single-token {:.3e}",
                                    verified.seqlen() + i,
                                    max_rel_diff(&row(&multi)?, &row(&single)?)?
                                );
                            }
                        }
                        verified.commit_verified(accepted)?;
                        let xp = mla.x_proj.forward(&x.i(0)?)?;
                        finish_rows(&mla, &mut sequential, &xp.narrow(0, 0, accepted)?, &dev)?;
                        accepted_total += accepted;
                        assert!(
                            state(&verified, ctx)? == state(&sequential, ctx)?,
                            "{what}: state differs"
                        );
                        if rng.below(3) == 0 {
                            let x1 = random_input(&dev, 1, 1)?;
                            bind_past(&mut verified, &dev)?;
                            bind_past(&mut sequential, &dev)?;
                            let a = mla.forward(&x1, &mut verified)?;
                            let b = mla.forward(&x1, &mut sequential)?;
                            assert!(same_bits(&a, &b)?, "{what}: single-token step differs");
                            singles += 1;
                        }
                    }
                    println!(
                        "glm5 mla verify rounds {format:?} from {ctx}: {ROUNDS} rounds, {accepted_total} accepted, {singles} single-token steps, now {} tokens, state bit-exact, worst row vs single-token {worst:.3e} ({outliers} of {checked} rows over {tol:.1e}), worst row vs multi-token step {worst_same_proj:.3e}",
                        verified.seqlen()
                    );
                    assert!(
                        worst_same_proj <= tol,
                        "{format:?} ctx {ctx}: verify rows differ from the multi-token step by {worst_same_proj}"
                    );
                }
            }
            Ok(())
        }

        pub(super) struct TestGraph {
            handle: CudaGraphHandle,
            _pool: CudaGraphMemoryPoolGuard,
        }

        impl TestGraph {
            pub(super) fn launch(&self) -> Result<()> {
                self.handle.launch()
            }
        }

        // Captures `f` into a graph and runs it once; returns the graph and what `f` returned (buffers replays rewrite).
        pub(super) fn capture<T>(
            dev: &Device,
            f: impl FnOnce() -> Result<T>,
        ) -> Result<(TestGraph, T)> {
            let cuda = dev.as_cuda_device()?;
            dev.synchronize()?;
            let stream = cuda.cuda_stream();
            let pool = prepare_cuda_graph_memory_pool(&stream)?;
            let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
            let restore = disable_event_tracking_for_capture(&stream);
            let _htod = cuda.enable_cuda_graph_htod_cache();
            stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .map_err(candle_core::Error::wrap)?;
            let out = f();
            let handle = if out.is_ok() {
                CudaGraphHandle::end_capture(&stream)
            } else {
                end_cuda_capture_discard(&stream);
                Ok(None)
            };
            restore_event_tracking_after_capture(&stream, restore);
            let out = out?;
            let handle = handle?
                .ok_or_else(|| candle_core::Error::Msg("the capture produced no graph".into()))?;
            drop(scope);
            handle.upload()?;
            handle.launch()?;
            dev.synchronize()?;
            Ok((
                TestGraph {
                    handle,
                    _pool: pool,
                },
                out,
            ))
        }

        // A captured verify pass replays like the eager one, and with the past moved inside its bucket (after a commit)
        // like an eager pass from there.
        #[test]
        fn glm5_mla_verify_graph_replay() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            let (mla, _) = build(TP4_HEADS, &dev)?;
            for format in BENCH_FORMATS {
                for ctx in GRAPH_CONTEXTS {
                    let base = filled(&mla, &dev, ctx, format)?;
                    let mut cache = duplicate(&base)?;
                    let past = past_tensor(ctx, &dev)?;
                    cache.bind_device_past(Some(past.clone()));
                    let x = random_input(&dev, 1, GRAPH_ROWS)?;
                    let eager = mla.forward_verify(&x, &mut cache)?;
                    let (graph, out) = capture(&dev, || mla.forward_verify(&x, &mut cache))?;
                    assert!(
                        same_bits(&out, &eager)?,
                        "{format:?} ctx {ctx}: replay differs from the eager pass"
                    );
                    cache.commit_verified(GRAPH_SHIFT)?;
                    let moved = ctx + GRAPH_SHIFT;
                    assert_eq!(
                        verify_graph_bucket(GRAPH_ROWS, ctx),
                        verify_graph_bucket(GRAPH_ROWS, moved),
                        "the test past must stay in its bucket"
                    );
                    let mut fresh = duplicate(&cache)?;
                    bind_past(&mut fresh, &dev)?;
                    let x2 = random_input(&dev, 1, GRAPH_ROWS)?;
                    let want = mla.forward_verify(&x2, &mut fresh)?;
                    overwrite(&past, &past_tensor(moved, &dev)?)?;
                    overwrite(&x, &x2)?;
                    graph.launch()?;
                    dev.synchronize()?;
                    assert!(
                        same_bits(&out, &want)?,
                        "{format:?} ctx {ctx}: replay at a moved past differs"
                    );
                    cache.commit_verified(GRAPH_ROWS)?;
                    fresh.commit_verified(GRAPH_ROWS)?;
                    assert!(
                        state(&cache, ctx)? == state(&fresh, ctx)?,
                        "{format:?} ctx {ctx}: state after the replay differs"
                    );
                    println!(
                        "glm5 mla verify graph {format:?} ctx={ctx} rows={GRAPH_ROWS}: replay == eager, replay at past {moved} == eager"
                    );
                }
            }
            Ok(())
        }

        // Microseconds per replay of `graph`, each after `flush` (cold L2), minus the flush alone.
        pub(super) fn replay_us(
            dev: &Device,
            graph: &TestGraph,
            flush: &TestGraph,
            flush_us: f64,
        ) -> Result<f64> {
            let us = time_us(dev, BENCH_REPLAYS, || {
                flush.launch()?;
                graph.launch()
            })?;
            Ok(us - flush_us)
        }

        fn graph_us<T>(
            dev: &Device,
            flush: &TestGraph,
            flush_us: f64,
            f: impl FnOnce() -> Result<T>,
        ) -> Result<f64> {
            let (graph, _) = capture(dev, f)?;
            replay_us(dev, &graph, flush, flush_us)
        }

        // Cold-L2 replay time of each piece of a verify pass with a bound device past.
        fn verify_parts(
            mla: &Glm5NextMla,
            cache: &Glm5NextMlaCache,
            x: &Tensor,
            dev: &Device,
            flush: &TestGraph,
            flush_us: f64,
        ) -> Result<String> {
            let rows = x.dim(1)?;
            let p = cache.seqlen();
            let store = latent_of(cache)?
                .clone()
                .with_device_past(Some(past_tensor(p, dev)?))?
                .verifying();
            let step = kernels::Step {
                batch: 1,
                tokens: rows,
                past: p,
            };
            let w = mla.finish_weights();
            let xs = x.i(0)?.contiguous()?;
            let xp = mla.x_proj.forward(&xs)?;
            let fin = kernels::finish_verify(&xp, &w, &store, step)?;
            let qp = mla.q_proj.forward(&fin.q_lora)?;
            let q_col = mla.local_heads * mla.qk_nope_head_dim;
            let sel = if step.sparse() {
                Some(kernels::index_select(&qp, q_col, &fin.w_idx, &store, step)?)
            } else {
                None
            };
            let q_abs = mla.absorb(&qp, rows)?;
            let scale = mla.kq_scale as f32;
            let planned = kernels::AttnRows::Step;
            let ctx = kernels::attention(&q_abs, &store, sel.as_ref(), step, scale, planned)?;
            let v = mla.unabsorb(&ctx, rows)?;
            let proj = graph_us(dev, flush, flush_us, || {
                mla.x_proj.forward(&xs)?;
                mla.q_proj.forward(&fin.q_lora)?;
                mla.o_proj.forward(&v)
            })?;
            let finish = graph_us(dev, flush, flush_us, || {
                kernels::finish_verify(&xp, &w, &store, step)
            })?;
            let select = match &sel {
                Some(_) => graph_us(dev, flush, flush_us, || {
                    kernels::index_select(&qp, q_col, &fin.w_idx, &store, step)
                })?,
                None => 0.0,
            };
            let gemv = graph_us(dev, flush, flush_us, || {
                mla.absorb(&qp, rows)?;
                mla.unabsorb(&ctx, rows)
            })?;
            let attn = graph_us(dev, flush, flush_us, || {
                kernels::attention(&q_abs, &store, sel.as_ref(), step, scale, planned)
            })?;
            Ok(format!(
                "projections {proj:.1}, finish {finish:.1}, index score + top-k {select:.1}, absorb + unabsorb {gemv:.1}, attention {attn:.1} us"
            ))
        }

        // Per-layer verify pass against single-token decode and the multi-token step, all as cold-L2 graph replays (the
        // multi-token step reads its past from the host), plus the verify pass's pieces and the commit.
        #[test]
        #[ignore]
        fn glm5_mla_verify_bench() -> Result<()> {
            let dev = Device::new_cuda(0)?;
            dev.set_seed(SEED)?;
            let evict = Tensor::zeros(EVICT_HALVES, DType::F16, &dev)?;
            let (flush, _) = capture(&dev, || evict.affine(1.0, 1.0))?;
            let flush_us = time_us(&dev, BENCH_REPLAYS, || flush.launch())?;
            println!("glm5 mla verify bench: L2 flush {flush_us:.1} us, subtracted");
            for heads in [TP4_HEADS, TP8_HEADS] {
                let (mla, _) = build(heads, &dev)?;
                for format in BENCH_FORMATS {
                    for ctx in BENCH_CONTEXTS {
                        let cache = filled(&mla, &dev, ctx, format)?;
                        let x1 = random_input(&dev, 1, 1)?;
                        let mut c1 = cache.clone();
                        bind_past(&mut c1, &dev)?;
                        let single =
                            graph_us(&dev, &flush, flush_us, || mla.forward(&x1, &mut c1))?;
                        for rows in BENCH_ROWS {
                            let xs = random_input(&dev, 1, rows)?;
                            let mut cv = cache.clone();
                            bind_past(&mut cv, &dev)?;
                            let verify = graph_us(&dev, &flush, flush_us, || {
                                mla.forward_verify(&xs, &mut cv)
                            })?;
                            let mut cm = cache.clone();
                            let multi =
                                graph_us(&dev, &flush, flush_us, || mla.forward(&xs, &mut cm))?;
                            let parts = verify_parts(&mla, &cache, &xs, &dev, &flush, flush_us)?;
                            println!(
                                "glm5 mla verify bench heads={heads} {format:?} ctx={ctx} R={rows}: verify {verify:.1} us, {rows} x single {:.1} us (single {single:.1}), multi-token step {multi:.1} us; {parts}",
                                rows as f64 * single
                            );
                        }
                    }
                }
            }
            let (mla, _) = build(TP4_HEADS, &dev)?;
            let mut cv = filled(&mla, &dev, BENCH_CONTEXTS[0], Glm5NextKvFormat::F16)?;
            mla.forward_verify(&random_input(&dev, 1, MAX_VERIFY_ROWS)?, &mut cv)?;
            let store = latent_of(&cv)?.clone();
            let p = cv.seqlen();
            let eager = time_us(&dev, COMMIT_ITERS, || {
                kernels::commit_verified(&store, p, COMMIT_ROWS)
            })?;
            let (graph, _) = capture(&dev, || kernels::commit_verified(&store, p, COMMIT_ROWS))?;
            let replay = time_us(&dev, COMMIT_ITERS, || graph.launch())?;
            println!(
                "glm5 mla verify commit: eager {eager:.2} us per call, graph replay {replay:.2} us"
            );
            Ok(())
        }
    }

    mod index_shards;
    #[cfg(feature = "nccl")]
    mod index_tp;
}
