use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use super::config::TextConfig;

/// Set to `0` to keep the hyper-connection projections replicated on every rank.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_HC_GATHER_ENV: &str = "MISTRALRS_V100_HC_GATHER";
/// Set to `0` to keep layer all-reduce and hyper-connection combine separate.
#[cfg(feature = "v100")]
const V100_HC_AR_COMBINE_ENV: &str = "MISTRALRS_V100_HC_AR_COMBINE";
/// Set to `0` to keep the prefill mixers replicated instead of split by tokens over the ranks.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_HC_TOKEN_SHARD_ENV: &str = "MISTRALRS_V100_HC_TOKEN_SHARD";
// Below this many tokens the two all-gathers cost more than mixing every row on every rank.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_HC_TOKEN_SHARD_MIN_TOKENS: usize = 256;

#[cfg(feature = "v100")]
fn hc_ar_combine_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var(V100_HC_AR_COMBINE_ENV).is_ok_and(|v| v == "0"))
}

/// Each rank mixes its share of a prefill's token rows; the rows are all-gathered over NCCL, and block outputs
/// summed over the ranks reach each rank as its share only.
#[cfg(all(feature = "v100", feature = "nccl"))]
struct V100TokenShard {
    comm: Arc<mistralrs_quant::Comm>,
    gather: mistralrs_quant::distributed::AllGather,
    scatter: mistralrs_quant::distributed::SumReduceScatter,
    rank: usize,
    world: usize,
}

/// This rank's share of a prefill's token rows and the collectives that move whole and split rows.
#[cfg(all(feature = "v100", feature = "nccl"))]
#[derive(Clone, Copy)]
pub(super) struct V100Rows<'a> {
    shard: &'a V100TokenShard,
    start: usize,
    len: usize,
    per: usize,
    tokens: usize,
}

#[cfg(all(feature = "v100", feature = "nccl"))]
impl V100Rows<'_> {
    pub(super) fn start(&self) -> usize {
        self.start
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// This rank's rows of `t`, whose leading dims flatten to the tokens, as `[len, last dim]`.
    pub(super) fn narrow(&self, t: &Tensor) -> Result<Tensor> {
        t.reshape((self.tokens, ()))?
            .narrow(0, self.start, self.len)
    }

    /// Every rank's `t: [len, cols]` in token order, `[tokens, cols]`.
    pub(super) fn gather(&self, t: &Tensor) -> Result<Tensor> {
        self.shard
            .gather
            .all_gather(&whole_buffer(t, self.per)?)?
            .narrow(0, 0, self.tokens)
    }

    /// This rank's rows of the sum over the ranks of `t`, whose leading dims flatten to the tokens, `[len, cols]`.
    pub(super) fn reduce_scatter(&self, t: &Tensor) -> Result<Tensor> {
        let t = t.reshape((self.tokens, ()))?;
        self.shard
            .scatter
            .reduce_scatter(&whole_buffer(&t, self.per * self.shard.world)?)?
            .narrow(0, 0, self.len)
    }

    /// Fused 4-GPU NVLink2 ReduceScatter + 4-stream HC combine + optional `next` grouped norm.
    pub(super) fn reduce_scatter_combine(
        &self,
        partial_out: &Tensor,
        res: &Tensor,
        inject: &Tensor,
        mixer: &GatedResidual,
        next: Option<&GatedResidual>,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let next = next.filter(|n| n.norm_weight.device().same_device(res.device()));
        self.shard.comm.v100_p2p_rs_hc_combine_norm_f16(
            partial_out,
            res,
            inject,
            next.map(|n| &n.norm_weight),
            self.tokens,
            self.start,
            self.len,
            mixer.hc,
            mixer.hidden,
            mixer.eps,
        )
    }
}

/// `t: [n, cols]` as one whole buffer of `rows` rows, zero-padded: NCCL moves equal shares of whole buffers.
#[cfg(all(feature = "v100", feature = "nccl"))]
fn whole_buffer(t: &Tensor, rows: usize) -> Result<Tensor> {
    match rows - t.dim(0)? {
        0 if t.is_contiguous() && t.layout().start_offset() == 0 => Ok(t.clone()),
        0 => t.copy(),
        pad => Tensor::cat(
            &[t, &Tensor::zeros((pad, t.dim(1)?), t.dtype(), t.device())?],
            0,
        ),
    }
}

/// Low-rank gated mixer over the `hc` residual streams; it stands in for every layernorm.
pub(super) struct GatedResidual {
    // (1 + w) in f32, [hc * hidden]
    pub(super) norm_weight: Tensor,
    pub(super) down: Arc<dyn QuantMethod>,
    pub(super) up: Arc<dyn QuantMethod>,
    pub(super) inject: Option<Arc<dyn QuantMethod>>,
    hc: usize,
    hidden: usize,
    eps: f64,
    // Shards the projections over the tensor-parallel ranks with in-kernel gathers.
    #[cfg(feature = "v100")]
    gather: Option<mistralrs_quant::V100GatherPeers>,
    // True when `gather` spans the full reduction group for this block's output (TP=4 or intra-island QSA/MTP).
    #[cfg(feature = "v100")]
    gather_is_full_ar: bool,
    // Dual-island 8-GPU hierarchical all-reduce (0 flat NCCL RING_LL) paired with register-fused HC combine.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    dual_island_ar: Option<Arc<mistralrs_quant::DualIslandStreamComm>>,
    // [w_down; w_inject; 0] in one projection for prefill, with the low rank; down and inject are row views of it.
    #[cfg(feature = "v100")]
    down_inject: Option<(Arc<dyn QuantMethod>, usize)>,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    token_shard: Option<V100TokenShard>,
}

// Rows of the merged HC projection are padded to this so cuBLAS keeps its aligned GEMMs (324 rows: 315 -> 478 us).
#[cfg(feature = "v100")]
const V100_GEMM_N_ALIGN: usize = 8;

/// One `[w_down; w_inject; 0]` projection, zero-padded to an aligned row count, with `down` and `inject` remade as
/// row views of it so the decode kernels keep their weights; unchanged unless both are plain unquantized weights.
#[cfg(feature = "v100")]
#[allow(clippy::type_complexity)]
fn v100_merge_down_inject(
    down: Arc<dyn QuantMethod>,
    inject: Option<Arc<dyn QuantMethod>>,
) -> Result<(
    Arc<dyn QuantMethod>,
    Option<Arc<dyn QuantMethod>>,
    Option<(Arc<dyn QuantMethod>, usize)>,
)> {
    use mistralrs_quant::{QuantMethodConfig, UnquantLinear};

    let plain = |layer: &Arc<dyn QuantMethod>| {
        layer
            .unquant_weight_bias()
            .filter(|(_, bias)| bias.is_none())
            .map(|(weight, _)| weight)
    };
    let (Some(dw), Some(iw)) = (plain(&down), inject.as_ref().and_then(plain)) else {
        return Ok((down, inject, None));
    };
    if dw.dtype() != iw.dtype() || dw.dim(1)? != iw.dim(1)? {
        return Ok((down, inject, None));
    }
    let rank = dw.dim(0)?;
    let rows = rank + iw.dim(0)?;
    let padding = Tensor::zeros(
        (rows.next_multiple_of(V100_GEMM_N_ALIGN) - rows, dw.dim(1)?),
        dw.dtype(),
        dw.device(),
    )?;
    let merged = Tensor::cat(&[&dw, &iw, &padding], 0)?;
    let linear = |weight: Tensor| -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(candle_nn::Linear::new(weight, None)),
        )?))
    };
    Ok((
        linear(merged.narrow(0, 0, rank)?)?,
        Some(linear(merged.narrow(0, rank, iw.dim(0)?)?)?),
        Some((linear(merged)?, rank)),
    ))
}

impl GatedResidual {
    pub(super) fn load(cfg: &TextConfig, vb: ShardedVarBuilder, with_inject: bool) -> Result<Self> {
        let hc_hidden = cfg.hc_hidden_size();
        let norm_weight = (vb
            .pp("hc_norm")
            .get(hc_hidden, "weight")?
            .to_dtype(DType::F32)?
            + 1.0)?;
        let down = ReplicatedLayer::new(
            hc_hidden,
            cfg.hc_lowrank,
            &cfg.quantization_config,
            false,
            vb.pp("input_mix_weight_down"),
        )?;
        let up = ReplicatedLayer::new(
            cfg.hc_lowrank,
            hc_hidden,
            &cfg.quantization_config,
            false,
            vb.pp("input_mix_weight_up"),
        )?;
        let inject = with_inject
            .then(|| {
                ReplicatedLayer::new(
                    hc_hidden,
                    cfg.hc_count,
                    &cfg.quantization_config,
                    false,
                    vb.pp("block_inject_weight"),
                )
            })
            .transpose()?;
        #[cfg(feature = "v100")]
        let (down, inject, down_inject) = v100_merge_down_inject(down, inject)?;
        Ok(Self {
            norm_weight,
            down,
            up,
            inject,
            hc: cfg.hc_count,
            hidden: cfg.hidden_size,
            eps: cfg.rms_norm_eps,
            #[cfg(feature = "v100")]
            gather: None,
            #[cfg(feature = "v100")]
            gather_is_full_ar: false,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            dual_island_ar: None,
            #[cfg(feature = "v100")]
            down_inject,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            token_shard: None,
        })
    }

    /// Mixers that every rank runs in lockstep split their work over the ranks: decode projections with in-kernel
    /// NVLink gathers, prefill token rows with NCCL all-gathers.
    #[cfg(feature = "v100")]
    pub(super) fn with_v100_gather(self, comm: &Arc<mistralrs_quant::Comm>) -> Self {
        #[cfg(feature = "nccl")]
        {
            let disabled = |env: &str| std::env::var(env).is_ok_and(|v| v == "0");
            let full_peers = comm.v100_gather_peers();
            let island_peers = full_peers.or_else(|| comm.v100_island_gather_peers());
            let skip_cross_island_shard = comm.world_size() == super::config::HTP8_WORLD
                && super::config::hierarchical_tp8_enabled();
            Self {
                gather: island_peers.filter(|_| !disabled(V100_HC_GATHER_ENV)),
                gather_is_full_ar: full_peers.is_some(),
                dual_island_ar: None,
                token_shard: (comm.world_size() > 1
                    && !skip_cross_island_shard
                    && !disabled(V100_HC_TOKEN_SHARD_ENV))
                .then(|| V100TokenShard {
                    comm: comm.clone(),
                    gather: mistralrs_quant::distributed::AllGather::new(comm, 0),
                    scatter: mistralrs_quant::distributed::SumReduceScatter::new(comm),
                    rank: comm.rank(),
                    world: comm.world_size(),
                }),
                ..self
            }
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = comm;
            self
        }
    }

    /// Configures intra-island NVLink2 HC sharding plus either intra-island fused AR+combine (`island_only_ar`)
    /// or dual-island hierarchical AR + fused HC combine (`dual_island_ar`) under TP=8.
    #[cfg(feature = "v100")]
    pub(super) fn with_v100_hierarchical(
        self,
        island_comm: &Arc<mistralrs_quant::Comm>,
        island_only_ar: bool,
        #[cfg(feature = "nccl")] dual_island_ar: Option<Arc<mistralrs_quant::DualIslandStreamComm>>,
    ) -> Self {
        #[cfg(feature = "nccl")]
        {
            let disabled = |env: &str| std::env::var(env).is_ok_and(|v| v == "0");
            let island_peers = island_comm.v100_gather_peers();
            Self {
                gather: island_peers.filter(|_| !disabled(V100_HC_GATHER_ENV)),
                gather_is_full_ar: island_only_ar && island_peers.is_some(),
                dual_island_ar: (!island_only_ar).then_some(dual_island_ar).flatten(),
                token_shard: (island_comm.world_size() > 1 && !disabled(V100_HC_TOKEN_SHARD_ENV))
                    .then(|| V100TokenShard {
                        comm: island_comm.clone(),
                        gather: mistralrs_quant::distributed::AllGather::new(island_comm, 0),
                        scatter: mistralrs_quant::distributed::SumReduceScatter::new(island_comm),
                        rank: island_comm.rank(),
                        world: island_comm.world_size(),
                    }),
                ..self
            }
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (island_comm, island_only_ar);
            self
        }
    }

    pub(super) fn norm(&self, res: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if res.device().is_cuda() {
            return crate::cuda::qwen4_exp::hc_norm(res, &self.norm_weight, self.hc, self.eps);
        }
        grouped_rms_norm(res, &self.norm_weight, self.hc, self.eps)
    }

    pub(super) fn add_embed_and_norm(
        &self,
        hidden: &Tensor,
        embeds: &Tensor,
        batch: usize,
        rows: usize,
    ) -> Result<(Tensor, Tensor)> {
        let out_shape = [batch, rows, self.hc * self.hidden];
        #[cfg(feature = "cuda")]
        if hidden.device().is_cuda() {
            return crate::cuda::qwen4_exp::mtp_add_hc_norm(
                hidden,
                embeds,
                &self.norm_weight,
                self.hc,
                self.eps,
                &out_shape,
            );
        }
        let res = hidden
            .reshape((batch, rows, self.hc, self.hidden))?
            .broadcast_add(&embeds.reshape((batch, rows, 1, self.hidden))?)?
            .reshape(&out_shape[..])?;
        let xn = self.norm(&res)?;
        Ok((res, xn))
    }

    #[cfg(feature = "v100")]
    fn v100_mix(&self, xn: &Tensor, with_inject: bool) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let layers = crate::v100::hc_mix::HcMixLayers {
            down: &*self.down,
            up: &*self.up,
            inject: self.inject.as_deref().filter(|_| with_inject),
        };
        crate::v100::hc_mix::mix_inject(xn, &layers, self.hc, self.gather.as_ref())
    }

    /// `mix(xn)` and `inject(xn)` of a block's mixer.
    pub(super) fn mix_inject(&self, xn: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "v100")]
        if let Some((h, Some(inject))) = self.v100_mix(xn, true)? {
            return Ok((h, inject));
        }
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let Some(mixed) = self.v100_token_sharded(xn)? {
            return Ok(mixed);
        }
        #[cfg(feature = "v100")]
        if let Some(mixed) = self.v100_merged_mix_inject(xn)? {
            return Ok(mixed);
        }
        Ok((self.mix(xn)?, self.inject(xn)?))
    }

    /// `mix_inject` through the merged `[w_down; w_inject]` projection, when there is one.
    #[cfg(feature = "v100")]
    fn v100_merged_mix_inject(&self, xn: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
        let Some((down_inject, rank)) = &self.down_inject else {
            return Ok(None);
        };
        let lo_inject = down_inject.forward(xn)?;
        let inject = lo_inject.narrow(D::Minus1, *rank, self.hc)?.contiguous()?;
        if let Some(h) =
            crate::v100::hc_mix::mix_lo_prefill(xn, &lo_inject, *rank, &*self.up, self.hc)?
        {
            return Ok(Some((h, inject)));
        }
        Ok(Some((
            self.mix_lo(xn, &lo_inject.narrow(D::Minus1, 0, *rank)?)?,
            inject,
        )))
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn v100_rows_with<'a>(
        &'a self,
        shard: &'a V100TokenShard,
        tokens: usize,
    ) -> Option<V100Rows<'a>> {
        self.down_inject.as_ref()?;
        let per = tokens.div_ceil(shard.world);
        // The last rank must still own rows.
        if tokens < V100_HC_TOKEN_SHARD_MIN_TOKENS || (shard.world - 1) * per >= tokens {
            return None;
        }
        let start = shard.rank * per;
        Some(V100Rows {
            shard,
            start,
            len: per.min(tokens - start),
            per,
            tokens,
        })
    }

    /// This rank's share of `tokens` prefill rows when the mixers split them over the ranks; it depends only on the
    /// token count, so every rank agrees.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn v100_rows(&self, tokens: usize) -> Option<V100Rows<'_>> {
        self.v100_rows_with(self.token_shard.as_ref()?, tokens)
    }

    /// `mix_inject` of this rank's rows `xn: [len, hc * hidden]`: the block input of every row, `[tokens, hidden]`,
    /// and the injection logits of this rank's rows.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn v100_mix_inject_rows(
        &self,
        xn: &Tensor,
        rows: V100Rows<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let (h, inject) = self.v100_merged_mix_inject(xn)?.ok_or_else(|| {
            candle_core::Error::msg("token-split mixers need the merged down projection")
        })?;
        Ok((rows.gather(&h)?, inject))
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn v100_mix_rows_only(&self, xn: &Tensor, rows: V100Rows<'_>) -> Result<Tensor> {
        let (h, _inject) = self.v100_merged_mix_inject(xn)?.ok_or_else(|| {
            candle_core::Error::msg("token-split mixers need the merged down projection")
        })?;
        rows.gather(&h)
    }

    /// Prefill `mix_inject` with each rank mixing its share of the token rows, then all-gathering them.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn v100_token_sharded(&self, xn: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
        let tokens = xn.elem_count() / xn.dim(D::Minus1)?;
        let Some(rows) = self.v100_rows(tokens) else {
            return Ok(None);
        };
        let (h, inject) = self.v100_mix_inject_rows(&rows.narrow(xn)?, rows)?;
        let mut shape = xn.dims().to_vec();
        *shape.last_mut().expect("rank >= 1") = self.hidden;
        let h = h.reshape(shape.clone())?;
        *shape.last_mut().expect("rank >= 1") = self.hc;
        Ok(Some((h, rows.gather(&inject)?.reshape(shape)?)))
    }

    /// The block input: mean over streams of `xn * sigmoid(up(silu(down(xn) / hc)))`.
    pub(super) fn mix(&self, xn: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some((h, _)) = self.v100_mix(xn, false)? {
            return Ok(h);
        }
        self.mix_lo(xn, &self.down.forward(xn)?)
    }

    /// The block input from the down projection's output `lo`.
    fn mix_lo(&self, xn: &Tensor, lo: &Tensor) -> Result<Tensor> {
        let lo = candle_nn::ops::silu(&(lo / self.hc as f64)?)?;
        let gate = self.up.forward(&lo)?;
        #[cfg(feature = "cuda")]
        if xn.device().is_cuda() {
            return crate::cuda::qwen4_exp::hc_mix(xn, &gate, self.hc);
        }
        let mut shape = xn.dims().to_vec();
        let last = shape.len() - 1;
        shape[last] = self.hc;
        shape.push(self.hidden);
        let gated = (xn * candle_nn::ops::sigmoid(&gate)?)?.reshape(shape)?;
        gated
            .to_dtype(DType::F32)?
            .mean(D::Minus2)?
            .to_dtype(xn.dtype())
    }

    /// Raw per-stream injection logits `[.., hc]`.
    pub(super) fn inject(&self, xn: &Tensor) -> Result<Tensor> {
        self.inject
            .as_ref()
            .expect("final hyper-connection mixer has no injection")
            .forward(xn)
    }

    /// `res + out * 2 * sigmoid(inject / hc)` per stream, plus the grouped norm `next` needs.
    pub(super) fn combine(
        &self,
        res: &Tensor,
        out: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let next = next.filter(|next| next.norm_weight.device().same_device(res.device()));
        #[cfg(feature = "v100")]
        if let Some(combined) = crate::v100::hc_mix::combine(
            res,
            out,
            inject,
            next.map(|next| &next.norm_weight),
            self.hc,
            self.eps,
        )? {
            return Ok(combined);
        }
        #[cfg(feature = "cuda")]
        if res.device().is_cuda() {
            return crate::cuda::qwen4_exp::hc_combine(
                res,
                out,
                inject,
                next.map(|next| &next.norm_weight),
                self.hc,
                self.eps,
            );
        }
        let dims = res.dims().to_vec();
        let mut stream_shape = dims.clone();
        let last = stream_shape.len() - 1;
        stream_shape[last] = self.hc;
        stream_shape.push(self.hidden);
        let weights =
            (candle_nn::ops::sigmoid(&(inject.to_dtype(DType::F32)? / self.hc as f64)?)? * 2.0)?;
        let injection = out
            .to_dtype(DType::F32)?
            .unsqueeze(D::Minus2)?
            .broadcast_mul(&weights.unsqueeze(D::Minus1)?)?;
        let res = (res.to_dtype(DType::F32)?.reshape(stream_shape)? + injection)?
            .reshape(dims)?
            .to_dtype(res.dtype())?;
        let xn = next.map(|next| next.norm(&res)).transpose()?;
        Ok((res, xn))
    }

    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn can_allreduce_combine(&self, tokens: usize) -> bool {
        if !hc_ar_combine_enabled() {
            return false;
        }
        if self.gather_is_full_ar
            && crate::v100::hc_mix::can_allreduce_combine(
                tokens,
                self.hc,
                self.hidden,
                self.gather.as_ref(),
            )
        {
            return true;
        }
        #[cfg(feature = "nccl")]
        if let Some(ar) = &self.dual_island_ar {
            let bytes = tokens * self.hidden * DType::F16.size_in_bytes();
            return bytes > 0 && bytes <= ar.max_bytes();
        }
        false
    }

    /// Fused NVLink P2P FP32 sum (or DualIsland hierarchical AR + fused HC combine) and optional `next` grouped norm.
    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn allreduce_combine(
        &self,
        res: &Tensor,
        partial_out: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if !hc_ar_combine_enabled() {
            return Ok(None);
        }
        let next = next.filter(|next| next.norm_weight.device().same_device(res.device()));
        if self.gather_is_full_ar {
            if let Some(peers) = self.gather.as_ref() {
                if let Some(done) = crate::v100::hc_mix::allreduce_combine(
                    res,
                    partial_out,
                    inject,
                    next.map(|next| &next.norm_weight),
                    self.hc,
                    self.eps,
                    peers,
                )? {
                    return Ok(Some(done));
                }
            }
        }
        #[cfg(feature = "nccl")]
        if let Some(ar) = &self.dual_island_ar {
            if res.dtype() == DType::F16 && res.device().is_cuda() {
                let mut partial = if partial_out.dtype() == DType::F16 {
                    partial_out.contiguous()?
                } else {
                    partial_out.to_dtype(DType::F16)?.contiguous()?
                };
                if !crate::cuda::qwen4_exp::dev_ptr(&partial)?.is_multiple_of(16) {
                    partial = partial.copy()?;
                }
                let reduced =
                    unsafe { Tensor::empty(partial.shape(), DType::F16, partial.device())? };
                let in_ptr = crate::cuda::qwen4_exp::dev_ptr(&partial)?;
                let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&reduced)?;
                let stream = partial.device().as_cuda_device()?.cuda_stream().cu_stream();
                let ok = unsafe {
                    ar.all_reduce_f16_raw(in_ptr, out_ptr, partial.elem_count(), stream)?
                };
                if ok {
                    mistralrs_quant::v100_retain_capture_tensors([&partial, &reduced])?;
                    return self.combine(res, &reduced, inject, next).map(Some);
                }
            }
        }
        Ok(None)
    }

    /// Fused NVLink P2P AllReduce + HC combine + `next` grouped norm + `next.mix_inject`.
    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn hc_allreduce_mix_inject(
        &self,
        res: &Tensor,
        partial_out: &Tensor,
        inject: &Tensor,
        next: &GatedResidual,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        if !next.norm_weight.device().same_device(res.device()) {
            return Ok(None);
        }
        let Some((next_res, Some(xn))) =
            self.allreduce_combine(res, partial_out, inject, Some(next))?
        else {
            return Ok(None);
        };
        let (next_h, next_inject) = next.mix_inject(&xn)?;
        Ok(Some((next_res, next_h, next_inject)))
    }
}

/// RMSNorm of each `hidden`-wide group of the last dim, times a per-group weight.
pub(super) fn grouped_rms_norm(
    x: &Tensor,
    weight: &Tensor,
    groups: usize,
    eps: f64,
) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let width = dims[dims.len() - 1];
    let hidden = width / groups;
    let mut grouped = dims.clone();
    let last = grouped.len() - 1;
    grouped[last] = groups;
    grouped.push(hidden);
    let xf = x.to_dtype(DType::F32)?.reshape(grouped)?;
    let inv = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    let normed = xf.broadcast_mul(&inv)?.reshape(dims)?;
    normed
        .broadcast_mul(&weight.to_device(x.device())?)?
        .to_dtype(x.dtype())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::grouped_rms_norm;

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    }

    #[test]
    fn fused_hyper_connection_kernels_match_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (tokens, hc, hidden) = (5, 4, 96);
        let res =
            Tensor::randn(0f32, 1.0, (tokens, hc * hidden), &device)?.to_dtype(DType::BF16)?;
        let weight = Tensor::randn(1f32, 0.1, hc * hidden, &device)?;
        let eps = 1e-6;

        let fused = crate::cuda::qwen4_exp::hc_norm(&res, &weight, hc, eps)?;
        let reference = grouped_rms_norm(&res, &weight, hc, eps)?;
        assert!(max_diff(&fused, &reference)? < 0.05);

        let gate =
            Tensor::randn(0f32, 1.0, (tokens, hc * hidden), &device)?.to_dtype(DType::BF16)?;
        let mixed = crate::cuda::qwen4_exp::hc_mix(&fused, &gate, hc)?;
        let reference = (fused.to_dtype(DType::F32)?
            * candle_nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?)?
        .reshape((tokens, hc, hidden))?
        .mean(1)?;
        assert!(max_diff(&mixed, &reference)? < 0.02);

        let out = Tensor::randn(0f32, 1.0, (tokens, hidden), &device)?.to_dtype(DType::BF16)?;
        let inject = Tensor::randn(0f32, 1.0, (tokens, hc), &device)?.to_dtype(DType::BF16)?;
        let (combined, next) =
            crate::cuda::qwen4_exp::hc_combine(&res, &out, &inject, Some(&weight), hc, eps)?;
        let w = (candle_nn::ops::sigmoid(&(inject.to_dtype(DType::F32)? / hc as f64)?)? * 2.0)?;
        let reference = (res.to_dtype(DType::F32)?.reshape((tokens, hc, hidden))?
            + out
                .to_dtype(DType::F32)?
                .unsqueeze(1)?
                .broadcast_mul(&w.unsqueeze(2)?)?)?
        .reshape((tokens, hc * hidden))?;
        assert!(max_diff(&combined, &reference)? < 0.05);
        let next_reference = grouped_rms_norm(&combined, &weight, hc, eps)?;
        assert!(max_diff(&next.unwrap(), &next_reference)? < 0.05);
        Ok(())
    }
}
