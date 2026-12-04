use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use super::config::TextConfig;

/// Controls in-kernel NVLink gather sharding for `hc_mix`: `auto` (default), `1` (force on), `0` (force off).
#[cfg(feature = "v100")]
const V100_HC_GATHER_ENV: &str = "MISTRALRS_V100_HC_GATHER";
/// Controls local per-row W8 quantization for `hc_mix`: `auto` (default on SM70), `1` (force on), `0` (force off).
#[cfg(feature = "v100")]
const V100_HC_W8_ENV: &str = "MISTRALRS_V100_HC_W8";
/// Set to `0` to keep layer all-reduce and hyper-connection combine separate.
#[cfg(feature = "v100")]
const V100_HC_AR_COMBINE_ENV: &str = "MISTRALRS_V100_HC_AR_COMBINE";
/// Set to `0` to disable fused 64-CTA producer-to-NVLink2 AR-combine kernels.
#[cfg(feature = "v100")]
const V100_HC_FUSED_AR_COMBINE_ENV: &str = "MISTRALRS_V100_HC_FUSED_AR_COMBINE";
/// Set to `0` to keep the prefill mixers replicated instead of split by tokens over the ranks.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_HC_TOKEN_SHARD_ENV: &str = "MISTRALRS_V100_HC_TOKEN_SHARD";
// Below this many tokens the two all-gathers cost more than mixing every row on every rank.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_HC_TOKEN_SHARD_MIN_TOKENS: usize = 256;
#[cfg(feature = "v100")]
const V100_HC_W8_ALIGN: usize = 8;
#[cfg(feature = "v100")]
const V100_SM70_CC: u32 = 700;

#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HcTriState {
    Auto,
    ForceOn,
    ForceOff,
}

#[cfg(feature = "v100")]
fn parse_tri_state(val: Option<&str>) -> HcTriState {
    match val {
        Some("1") => HcTriState::ForceOn,
        Some("0") => HcTriState::ForceOff,
        _ => HcTriState::Auto,
    }
}

#[cfg(feature = "v100")]
fn hc_gather_setting() -> HcTriState {
    static SETTING: std::sync::OnceLock<HcTriState> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| parse_tri_state(std::env::var(V100_HC_GATHER_ENV).ok().as_deref()))
}

#[cfg(feature = "v100")]
fn hc_w8_setting() -> HcTriState {
    static SETTING: std::sync::OnceLock<HcTriState> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| parse_tri_state(std::env::var(V100_HC_W8_ENV).ok().as_deref()))
}

// Default ON on SM70 for zero-barrier local W8 TC; MISTRALRS_V100_HC_GATHER=1 selects sharded FP16 on TP layer mixers.
#[cfg(feature = "v100")]
fn should_enable_hc_w8(
    w8_setting: HcTriState,
    gather_setting: HcTriState,
    sharded_tp: bool,
    v100_on: bool,
    sm70: bool,
) -> bool {
    match w8_setting {
        HcTriState::ForceOn => v100_on,
        HcTriState::ForceOff => false,
        HcTriState::Auto => {
            v100_on && sm70 && !(sharded_tp && gather_setting == HcTriState::ForceOn)
        }
    }
}

#[cfg(feature = "v100")]
fn hc_w8_enabled(with_inject: bool) -> bool {
    let sm70 =
        crate::v100::capability::min_compute_capability().is_none_or(|cc| cc == V100_SM70_CC);
    let sharded_tp = with_inject && mistralrs_quant::distributed::use_nccl();
    should_enable_hc_w8(
        hc_w8_setting(),
        hc_gather_setting(),
        sharded_tp,
        crate::v100::enabled(),
        sm70,
    )
}

#[cfg(feature = "v100")]
fn hc_ar_combine_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var(V100_HC_AR_COMBINE_ENV).is_ok_and(|v| v == "0"))
}

#[cfg(feature = "v100")]
fn hc_fused_ar_combine_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var(V100_HC_FUSED_AR_COMBINE_ENV).is_ok_and(|v| v == "0"))
}

#[cfg(feature = "v100")]
fn should_gather_hc_mix(setting: HcTriState, has_gather_peers: bool, is_w8: bool) -> bool {
    has_gather_peers && !is_w8 && setting != HcTriState::ForceOff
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
    // Shards `hc_mix` projections over the tensor-parallel ranks with in-kernel gathers.
    #[cfg(feature = "v100")]
    gather: Option<mistralrs_quant::V100GatherPeers>,
    // Full reduction peers for `hc_allreduce_combine`, decoupled from `MISTRALRS_V100_HC_GATHER`.
    #[cfg(feature = "v100")]
    ar_peers: Option<mistralrs_quant::V100GatherPeers>,
    // World size for this mixer's reduction group (1 = single-GPU local, >1 = distributed).
    #[cfg(feature = "v100")]
    ar_world: usize,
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

/// Replaces plain F16 HC weights with per-row INT8 (`V100W8Linear`) to halve HBM traffic and VRAM per GPU.
#[cfg(feature = "v100")]
#[allow(clippy::type_complexity)]
fn v100_quantize_hc_w8(
    down: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    inject: Option<Arc<dyn QuantMethod>>,
    down_inject: Option<(Arc<dyn QuantMethod>, usize)>,
    hc: usize,
) -> Result<(
    Arc<dyn QuantMethod>,
    Arc<dyn QuantMethod>,
    Option<Arc<dyn QuantMethod>>,
    Option<(Arc<dyn QuantMethod>, usize)>,
)> {
    if !hc_w8_enabled(inject.is_some()) {
        return Ok((down, up, inject, down_inject));
    }
    let plain_f16 = |layer: &Arc<dyn QuantMethod>| {
        layer
            .unquant_weight_bias()
            .filter(|(w, bias)| bias.is_none() && w.dtype() == DType::F16 && w.device().is_cuda())
            .map(|(w, _)| w)
    };
    let Some(up_w) = plain_f16(&up) else {
        return Ok((down, up, inject, down_inject));
    };
    let (width, rank) = up_w.dims2()?;
    if width == 0
        || rank == 0
        || !width.is_multiple_of(V100_HC_W8_ALIGN)
        || !rank.is_multiple_of(V100_HC_W8_ALIGN)
    {
        return Ok((down, up, inject, down_inject));
    }
    let (new_down, new_inject, new_merged) = match &down_inject {
        Some((merged_layer, merged_rank)) => {
            let Some(merged_w) = plain_f16(merged_layer) else {
                return Ok((down, up, inject, down_inject));
            };
            if merged_w.dim(1)? != width || *merged_rank != rank {
                return Ok((down, up, inject, down_inject));
            }
            let w8_merged = mistralrs_quant::V100W8Linear::from_weight(&merged_w, None)?;
            let w8_down: Arc<dyn QuantMethod> = Arc::new(w8_merged.narrow_rows(0, rank)?);
            let w8_inject: Arc<dyn QuantMethod> = Arc::new(w8_merged.narrow_rows(rank, hc)?);
            let w8_merged_arc: Arc<dyn QuantMethod> = Arc::new(w8_merged);
            (w8_down, Some(w8_inject), Some((w8_merged_arc, rank)))
        }
        None => {
            if inject.is_some() {
                return Ok((down, up, inject, down_inject));
            }
            let Some(down_w) = plain_f16(&down) else {
                return Ok((down, up, inject, down_inject));
            };
            if down_w.dims() != [rank, width] {
                return Ok((down, up, inject, down_inject));
            }
            let w8_down: Arc<dyn QuantMethod> =
                Arc::new(mistralrs_quant::V100W8Linear::from_weight(&down_w, None)?);
            (w8_down, None, None)
        }
    };
    let new_up: Arc<dyn QuantMethod> =
        Arc::new(mistralrs_quant::V100W8Linear::from_weight(&up_w, None)?);
    static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    LOGGED.get_or_init(|| {
        tracing::info!(
            width,
            rank,
            hc,
            "[v100] local W8 hyper-connection mixer enabled (zero P2P gather barriers)"
        );
    });
    Ok((new_down, new_up, new_inject, new_merged))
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
        #[cfg(feature = "v100")]
        let (down, up, inject, down_inject) =
            v100_quantize_hc_w8(down, up, inject, down_inject, cfg.hc_count)?;
        #[cfg(feature = "v100")]
        crate::v100::hc_mix::prewarm_sync_buffers(norm_weight.device())?;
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
            ar_peers: None,
            #[cfg(feature = "v100")]
            ar_world: 1,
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
                gather: island_peers.filter(|_| hc_gather_setting() != HcTriState::ForceOff),
                ar_peers: full_peers,
                ar_world: comm.world_size(),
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
                gather: island_peers.filter(|_| hc_gather_setting() != HcTriState::ForceOff),
                ar_peers: island_only_ar.then_some(island_peers).flatten(),
                ar_world: if island_only_ar {
                    island_comm.world_size()
                } else {
                    super::config::HTP8_WORLD
                },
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
        let use_gather = should_gather_hc_mix(
            hc_gather_setting(),
            self.gather.is_some(),
            self.down.v100_w8_linear().is_some(),
        );
        let gather = use_gather.then_some(self.gather.as_ref()).flatten();
        let layers = crate::v100::hc_mix::HcMixLayers {
            down: &*self.down,
            up: &*self.up,
            inject: self.inject.as_deref().filter(|_| with_inject),
        };
        crate::v100::hc_mix::mix_inject(xn, &layers, self.hc, gather)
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
        if crate::v100::hc_mix::can_allreduce_combine(
            tokens,
            self.hc,
            self.hidden,
            self.ar_peers.as_ref(),
        ) {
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
        if let Some(peers) = self.ar_peers.as_ref() {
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

    #[cfg(feature = "v100")]
    fn fused_ar_world(&self) -> Option<usize> {
        if !hc_ar_combine_enabled() || !hc_fused_ar_combine_enabled() {
            return None;
        }
        if let Some(peers) = self.ar_peers.as_ref() {
            return Some(peers.world as usize);
        }
        // Only allow local world=1 when this mixer genuinely has no cross-rank reduction group.
        (self.ar_world == 1).then_some(1)
    }

    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn can_out_proj_w8_allreduce_combine(&self, tokens: usize, k: usize) -> bool {
        let Some(world) = self.fused_ar_world() else {
            return false;
        };
        crate::v100::hc_mix::can_out_proj_ar_combine_w8(tokens, self.hc, self.hidden, k, world)
    }

    /// Fused 64/80-CTA W8 `out_proj` + NVLink P2P AR (or local `world == 1`) + HC combine + optional `next` norm.
    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn out_proj_w8_allreduce_combine(
        &self,
        args: OutProjW8CombineArgs<'_>,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if self.fused_ar_world().is_none() {
            return Ok(None);
        }
        let next = args
            .next
            .filter(|next| next.norm_weight.device().same_device(args.res.device()));
        crate::v100::hc_mix::out_proj_ar_combine_w8(crate::v100::hc_mix::OutProjArCombineW8Args {
            res: args.res,
            x: args.x,
            weight_i8: args.weight_i8,
            scales: args.scales,
            inject: args.inject,
            next_norm: next.map(|n| &n.norm_weight),
            hc: self.hc,
            eps: self.eps,
            peers: self.ar_peers.as_ref(),
        })
    }

    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn can_moe_finalize_allreduce_combine(&self, tokens: usize) -> bool {
        let Some(world) = self.fused_ar_world() else {
            return false;
        };
        crate::v100::hc_mix::can_moe_finalize_ar_combine(tokens, self.hc, self.hidden, world)
    }

    /// Fused 64/80-CTA MoE finalize (reads & self-zeroes `acc_buf` + gated `shared_out`) + NVLink P2P AR
    /// (or local `world == 1`) + HC combine + optional `next` norm.
    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn moe_finalize_allreduce_combine(
        &self,
        args: MoeFinalizeCombineArgs<'_>,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if self.fused_ar_world().is_none() {
            return Ok(None);
        }
        let next = args
            .next
            .filter(|next| next.norm_weight.device().same_device(args.res.device()));
        crate::v100::hc_mix::moe_finalize_ar_combine(
            crate::v100::hc_mix::MoeFinalizeArCombineArgs {
                res: args.res,
                acc_buf: args.acc_buf,
                shared_out: args.shared_out,
                shared_gate: args.shared_gate,
                inject: args.inject,
                next_norm: next.map(|n| &n.norm_weight),
                hc: self.hc,
                eps: self.eps,
                peers: self.ar_peers.as_ref(),
            },
        )
    }
}

#[cfg(feature = "v100")]
#[allow(dead_code)]
pub(super) struct OutProjW8CombineArgs<'a> {
    pub(super) res: &'a Tensor,
    pub(super) x: &'a Tensor,
    pub(super) weight_i8: &'a Tensor,
    pub(super) scales: &'a Tensor,
    pub(super) inject: &'a Tensor,
    pub(super) next: Option<&'a GatedResidual>,
}

#[cfg(feature = "v100")]
#[allow(dead_code)]
pub(super) struct MoeFinalizeCombineArgs<'a> {
    pub(super) res: &'a Tensor,
    pub(super) acc_buf: &'a Tensor,
    pub(super) shared_out: Option<&'a Tensor>,
    pub(super) shared_gate: Option<&'a Tensor>,
    pub(super) inject: &'a Tensor,
    pub(super) next: Option<&'a GatedResidual>,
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

#[cfg(all(test, feature = "v100"))]
mod v100_policy_tests {
    use super::{parse_tri_state, should_enable_hc_w8, should_gather_hc_mix, HcTriState};

    #[test]
    fn hc_gather_decoupling_and_local_policy() {
        assert_eq!(parse_tri_state(None), HcTriState::Auto);
        assert_eq!(parse_tri_state(Some("auto")), HcTriState::Auto);
        assert_eq!(parse_tri_state(Some("1")), HcTriState::ForceOn);
        assert_eq!(parse_tri_state(Some("0")), HcTriState::ForceOff);

        // Multi-GPU TP default on SM70: local W8 TC enabled (zero P2P gather barriers).
        assert!(should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::Auto,
            true,
            true,
            true
        ));
        assert!(!should_gather_hc_mix(HcTriState::Auto, true, true));
        // Final mixer (sharded_tp=false) stays local W8 even when HC_GATHER=1 is forced for TP layers.
        assert!(should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::ForceOn,
            false,
            true,
            true
        ));
        // Explicit HC_GATHER=1 on multi-GPU TP selects sharded FP16 on layer mixers.
        assert!(!should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::ForceOn,
            true,
            true,
            true
        ));
        assert!(should_gather_hc_mix(HcTriState::ForceOn, true, false));
        // HC_GATHER=0 keeps local W8 on SM70 while ar_peers stays decoupled.
        assert!(should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::ForceOff,
            true,
            true,
            true
        ));
        assert!(!should_gather_hc_mix(HcTriState::ForceOff, true, false));
        // Single-GPU default: auto-enables local W8 on SM70.
        assert!(should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::Auto,
            false,
            true,
            true
        ));
        // Explicit HC_W8=1 forces local W8 even when HC_GATHER=1 or non-SM70.
        assert!(should_enable_hc_w8(
            HcTriState::ForceOn,
            HcTriState::ForceOn,
            true,
            true,
            false
        ));
        // Explicit HC_W8=0 disables local W8 everywhere (layer mixers fall back to sharded FP16).
        assert!(!should_enable_hc_w8(
            HcTriState::ForceOff,
            HcTriState::Auto,
            true,
            true,
            true
        ));
        assert!(should_gather_hc_mix(HcTriState::Auto, true, false));
        assert!(!should_enable_hc_w8(
            HcTriState::ForceOff,
            HcTriState::ForceOff,
            false,
            true,
            true
        ));
        // Auto stays off on non-SM70 GPUs.
        assert!(!should_enable_hc_w8(
            HcTriState::Auto,
            HcTriState::Auto,
            true,
            true,
            false
        ));
    }
}
