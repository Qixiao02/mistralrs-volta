//! Builds a segment from a GGUF weight source. Native tensor names follow the official checkpoint
//! (`layers.N.attn.wq_a.weight`, `embed.weight`, ...); `gguf/deepseek41.rs` maps them to GGUF names.

use std::{
    cell::Cell,
    ops::Range,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{
    distributed::AllGather, gguf_anon_huge_page_bytes, gguf_check_host_pin_budget,
    weight_source_load_device, Comm, GgufExpertResidency, QuantMethod, QuantizedWeightSource,
    Shard, ShardedVarBuilder,
};

use super::{
    attn::{Attention, AttnEngine, AttnSettings, AttnWeights},
    compress::{Compressor, Indexer},
    config::{
        AttnMode, Deepseek41Config, ExpertTpPolicy, HostExperts, LayerPlan, SegmentSpec, TpPlan,
    },
    engram::{EngramAssets, EngramGate},
    hc::{HcParams, HcSettings},
    layer::{Block, EngramLayer, Reducer},
    model::{Deepseek41Model, Embed, Head},
    moe::{BalancedMoeTp, Expert, Moe},
    rope::RopeSpec,
    route::RouteSettings,
};

const PAGE_RELEASE_LAG: usize = 4;
const GIB: f64 = (1u64 << 30) as f64;
pub(crate) const MAPPED_HOST_EXPERTS_ENV: &str = "MISTRALRS_V100_DSV41_MAPPED_HOST_EXPERTS";

pub(crate) fn mapped_host_experts_requested() -> bool {
    std::env::var_os(MAPPED_HOST_EXPERTS_ENV).is_some_and(|value| value == "1")
}

pub struct LoadOptions {
    /// Precision of the dense BF16 projections that are not quantized in the GGUF.
    pub act: DType,
    pub engram: Option<EngramAssets>,
    pub host_experts: HostExperts,
    pub host_cache_slots: Option<std::num::NonZeroUsize>,
    pub host_cache_backend: crate::models::deepseek41::fast::HostCacheBackend,
    pub expert_tp: ExpertTpPolicy,
}

fn f32_tensor(vb: &ShardedVarBuilder, shape: &[usize], name: &str) -> Result<Tensor> {
    vb.get_with_hints_dtype(shape.to_vec(), name, Default::default(), DType::F32)
        .with_context(|| format!("loading {}.{name}", vb.prefix()))
}

fn weight_f32(vb: &ShardedVarBuilder, shape: &[usize]) -> Result<Tensor> {
    f32_tensor(vb, shape, "weight")
}

/// One projection of the checkpoint cut for this rank, ready to load wherever its layer's policy puts it.
struct Projection {
    source: Arc<dyn QuantizedWeightSource>,
    key: String,
    device: Device,
    shard: Shard,
}

impl Projection {
    fn new(vb: &ShardedVarBuilder, shard: Shard) -> Result<Self> {
        let source = vb
            .weight_source()
            .with_context(|| format!("{} needs a GGUF weight source", vb.prefix()))?;
        Ok(Self {
            source: source.clone(),
            key: vb.prefix(),
            device: weight_source_load_device(vb),
            shard,
        })
    }

    fn load(&self, residency: GgufExpertResidency) -> Result<Arc<dyn QuantMethod>> {
        self.source
            .load_linear_resident(&self.key, &self.device, self.shard, residency)?
            .with_context(|| format!("no weight bound for {}", self.key))
    }
}

fn quant(vb: &ShardedVarBuilder, shard: Shard) -> Result<Arc<dyn QuantMethod>> {
    let projection = Projection::new(vb, shard)?;
    // Once uploaded only a CPU forward would read the encoded bytes, so a CUDA load drops them.
    let residency = if projection.device.is_cuda() {
        GgufExpertResidency::DeviceOnly
    } else {
        GgufExpertResidency::Device
    };
    projection.load(residency)
}

/// Runs `f` on the loading workers when there are any, so its rayon work uses their threads and CUDA context.
fn on_load_pool<T: Send>(f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    #[cfg(feature = "v100")]
    {
        crate::v100::load_pool::load_pool()?.install(f)
    }
    #[cfg(not(feature = "v100"))]
    {
        f()
    }
}

fn even_shard(dim: usize, tp: TpPlan) -> Shard {
    if tp.world == 1 {
        Shard::default()
    } else {
        Shard::Simple {
            dim,
            rank: tp.rank,
            world_size: tp.world,
        }
    }
}

fn range_shard(dim: usize, range: &Range<usize>) -> Shard {
    Shard::Offset {
        dim,
        offset: range.start,
        len: range.len(),
    }
}

struct Ctx<'a> {
    cfg: &'a Deepseek41Config,
    tp: TpPlan,
    host_experts: HostExperts,
    mapped_host_experts: bool,
    host_cache_slots: Option<std::num::NonZeroUsize>,
    host_cache_backend: crate::models::deepseek41::fast::HostCacheBackend,
    act: DType,
    reduce: Arc<Reducer>,
    comm: &'a Arc<Comm>,
    host_pin_time: Cell<Duration>,
}

impl Ctx<'_> {
    fn expert_residency(&self, layer: usize) -> GgufExpertResidency {
        let residency = self.host_experts.residency(layer);
        if self.mapped_host_experts && residency == GgufExpertResidency::HostPinned {
            GgufExpertResidency::HostMappedRows
        } else {
            residency
        }
    }

    fn attention(&self, plan: &LayerPlan, vb: &ShardedVarBuilder) -> Result<Attention> {
        let cfg = self.cfg;
        let av = vb.pp("attn");
        let local_heads = cfg.num_attention_heads / self.tp.world;
        let wo_a = self
            .tp
            .local_groups(cfg)
            .map(|group| {
                quant(
                    &av.pp("wo_a"),
                    range_shard(0, &(group * cfg.o_lora_rank..(group + 1) * cfg.o_lora_rank)),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let compressor = plan
            .owns_compressor()
            .then(|| {
                let cv = av.pp("compressor");
                Ok::<_, anyhow::Error>(Compressor {
                    wkv: weight_f32(&cv.pp("wkv"), &[cfg.head_dim, cfg.hidden_size])?,
                    wgate: (plan.compress_ratio > 1)
                        .then(|| weight_f32(&cv.pp("wgate"), &[cfg.head_dim, cfg.hidden_size]))
                        .transpose()?,
                    norm: weight_f32(&cv.pp("norm"), &[cfg.head_dim])?,
                    ratio: plan.compress_ratio,
                    eps: cfg.rms_norm_eps,
                })
            })
            .transpose()?;
        let indexer = plan
            .has_indexer()
            .then(|| {
                let iv = av.pp("indexer");
                let width = cfg.index_n_heads * cfg.index_head_dim;
                let wq_b = iv
                    .pp("wq_b")
                    .get_with_hints_dtype(
                        (width, cfg.q_lora_rank),
                        "weight",
                        Default::default(),
                        self.act,
                    )
                    .context("loading the indexer query projection")?;
                let owns_keys = plan.mode == AttnMode::Full;
                Ok::<_, anyhow::Error>(Indexer {
                    wq_b,
                    proj: weight_f32(
                        &iv.pp("weights_proj"),
                        &[cfg.index_n_heads, cfg.hidden_size],
                    )?,
                    wk: owns_keys
                        .then(|| weight_f32(&iv.pp("wk"), &[cfg.index_head_dim, cfg.head_dim]))
                        .transpose()?,
                    k_norm: owns_keys
                        .then(|| weight_f32(&iv.pp("k_norm"), &[cfg.index_head_dim]))
                        .transpose()?,
                    heads: cfg.index_n_heads,
                    head_dim: cfg.index_head_dim,
                    act: self.act,
                    eps: cfg.rms_norm_eps,
                })
            })
            .transpose()?;
        let heads = self.tp.local_heads(cfg);
        let sinks = weight_f32(&av.pp("attn_sink"), &[cfg.num_attention_heads])?.narrow(
            0,
            heads.start,
            heads.len(),
        )?;
        Ok(Attention {
            plan: plan.clone(),
            weights: AttnWeights {
                wq_a: quant(&av.pp("wq_a"), Shard::default())?,
                q_norm: weight_f32(&av.pp("q_norm"), &[cfg.q_lora_rank])?,
                wq_b: quant(&av.pp("wq_b"), even_shard(0, self.tp))?,
                wkv: quant(&av.pp("wkv"), Shard::default())?,
                kv_norm: weight_f32(&av.pp("kv_norm"), &[cfg.head_dim])?,
                wo_a,
                wo_b: quant(&av.pp("wo_b"), even_shard(1, self.tp))?,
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

    /// Gate, up and down of the layer's routed experts with the cut this rank takes of each.
    fn routed_projections(
        &self,
        layer: usize,
        lv: &ShardedVarBuilder,
    ) -> [(ShardedVarBuilder, Shard); 3] {
        let width = self.tp.expert_width(self.cfg, layer);
        let down = if self.tp.expert_policy == ExpertTpPolicy::BalancedRows {
            range_shard(1, &self.tp.expert_output(self.cfg))
        } else {
            range_shard(2, &width)
        };
        let routed = lv.pp("ffn").pp("experts");
        [
            (routed.pp("w1"), range_shard(1, &width)),
            (routed.pp("w3"), range_shard(1, &width)),
            (routed.pp("w2"), down),
        ]
    }

    fn routed_experts(&self, layer: usize, lv: &ShardedVarBuilder) -> Result<Expert> {
        let residency = self.expert_residency(layer);
        let [gate, up, down] = self
            .routed_projections(layer, lv)
            .map(|(vb, shard)| Projection::new(&vb, shard));
        let (gate, up, down) = (gate?, up?, down?);
        if !residency.on_host() {
            return Ok(Expert {
                gate: gate.load(residency)?,
                up: up.load(residency)?,
                down: down.load(residency)?,
            });
        }
        let start = Instant::now();
        let expert = on_load_pool(|| {
            Ok(Expert {
                gate: gate.load(residency)?,
                up: up.load(residency)?,
                down: down.load(residency)?,
            })
        });
        self.host_pin_time
            .set(self.host_pin_time.get() + start.elapsed());
        expert
    }

    /// Fails before any pinning when the host cannot hold every rank's share of the host experts; else this rank's bytes.
    fn check_host_budget(&self, vb: &ShardedVarBuilder, layers: Range<usize>) -> Result<u64> {
        #[cfg(feature = "v100")]
        if self.mapped_host_experts {
            let bytes =
                mistralrs_quant::V100Dsv41BalancedStagedExperts::mapped_staging_bytes() as u64;
            gguf_check_host_pin_budget(bytes, self.tp.world)?;
            tracing::info!(
                rank = self.tp.rank,
                bytes,
                "DeepSeek-V4.1 mapped expert staging pin budget"
            );
            return Ok(0);
        }
        let mut bytes = 0u64;
        for layer in layers.filter(|&layer| self.host_experts.residency(layer).on_host()) {
            for (vb, shard) in self.routed_projections(layer, &vb.pp("layers").pp(layer)) {
                let projection = Projection::new(&vb, shard)?;
                bytes += projection
                    .source
                    .pinned_plane_bytes(&projection.key, shard)?
                    .with_context(|| format!("cannot size {} for pinning", projection.key))?
                    as u64;
            }
        }
        if bytes > 0 {
            gguf_check_host_pin_budget(bytes, self.tp.world)?;
            tracing::info!(
                "pinning {:.1} GiB of routed experts on this rank ({} ranks)",
                bytes as f64 / GIB,
                self.tp.world
            );
        }
        Ok(bytes)
    }

    // Process-wide PMD accounting does not establish physical folio or DMA page size.
    fn report_host_pins(&self, bytes: u64) {
        let huge = gguf_anon_huge_page_bytes().map_or_else(
            || "unreadable".to_string(),
            |huge| {
                format!(
                    "{:.1} GiB ({:.1}% of pinned)",
                    huge as f64 / GIB,
                    100.0 * huge as f64 / bytes as f64
                )
            },
        );
        tracing::info!(
            "rank {}: loaded {:.1} GiB of pinned routed experts in {:.1} s; process-wide smaps AnonHugePages {huge}",
            self.tp.rank,
            bytes as f64 / GIB,
            self.host_pin_time.get().as_secs_f64()
        );
    }

    fn release_layer_pages(&self, vb: &ShardedVarBuilder, layer: usize) -> Result<()> {
        if weight_source_load_device(vb).is_cuda() {
            if let Some(archive) = vb.raw_gguf() {
                let keep_mapped_experts =
                    self.expert_residency(layer) == GgufExpertResidency::HostMappedRows;
                let prefix = format!("blk.{layer}.");
                for name in archive
                    .tensors()
                    .keys()
                    .filter(|name| name.starts_with(&prefix))
                {
                    if keep_mapped_experts && name.ends_with("_exps.weight") {
                        continue;
                    }
                    archive.release_tensor_pages(name)?;
                }
            }
        }
        Ok(())
    }

    fn moe(&self, layer: usize, vb: &ShardedVarBuilder) -> Result<Moe> {
        let cfg = self.cfg;
        let fv = vb.pp("ffn");
        let width = self.tp.expert_width(cfg, layer);
        let output = self.tp.expert_output(cfg);
        let balanced = self.tp.expert_policy == ExpertTpPolicy::BalancedRows;
        let shared = fv.pp("shared_experts");
        let gate = fv.pp("gate");
        let bias = f32_tensor(&gate, &[cfg.n_routed_experts], "bias")?
            .to_vec1::<f32>()
            .context("reading the routing bias")?;
        Ok(Moe {
            router: weight_f32(&gate, &[cfg.n_routed_experts, cfg.hidden_size])?,
            bias,
            route: RouteSettings {
                experts: cfg.n_routed_experts,
                topk: cfg.n_activated_experts,
                score_func: cfg.score_func,
                norm_topk: cfg.norm_topk_prob,
                scale: cfg.route_scale,
            },
            routed: self.routed_experts(layer, vb)?,
            shared: Expert {
                gate: quant(&shared.pp("w1"), range_shard(0, &width))?,
                up: quant(&shared.pp("w3"), range_shard(0, &width))?,
                down: quant(
                    &shared.pp("w2"),
                    if balanced {
                        range_shard(0, &output)
                    } else {
                        range_shard(1, &width)
                    },
                )?,
            },
            routed_limit: cfg.swiglu_limit(layer, false),
            shared_limit: cfg.swiglu_limit(layer, true),
            fast: None,
            route_replay: None,
            host_cache_backend: self.host_cache_backend,
            host_cache_slots: self
                .host_cache_slots
                .filter(|_| self.host_experts.residency(layer).on_host()),
            balanced_tp: balanced.then(|| BalancedMoeTp::new(self.comm, output, cfg.hidden_size)),
            mxfp4_routed: None,
        })
    }

    fn hc(&self, vb: &ShardedVarBuilder, which: &str) -> Result<HcParams> {
        let cfg = self.cfg;
        let mix = super::hc::mix_width(cfg.hc_mult);
        Ok(HcParams::new(
            weight_f32(
                &vb.pp(format!("hc_{which}_fn")),
                &[mix, cfg.hc_mult * cfg.hidden_size],
            )?,
            weight_f32(&vb.pp(format!("hc_{which}_base")), &[mix])?,
            &weight_f32(&vb.pp(format!("hc_{which}_scale")), &[3])?,
        )?)
    }

    fn engram(&self, vb: &ShardedVarBuilder) -> Result<EngramLayer> {
        let cfg = self.cfg;
        let ev = vb.pp("engram");
        let dim = cfg.hidden_size;
        let q = weight_f32(&ev.pp("q_weight"), &[cfg.hc_mult, dim])?;
        let k = weight_f32(&ev.pp("k_weight"), &[cfg.hc_mult, dim])?;
        let rows = self.tp.engram_rows(cfg);
        Ok(EngramLayer {
            gate: EngramGate {
                wkv: quant(&ev.pp("wkv"), range_shard(0, &rows))?,
                weight: (q * k)?,
                streams: cfg.hc_mult,
                dim,
                eps: cfg.rms_norm_eps,
            },
            gather: (self.tp.world > 1).then(|| AllGather::new(self.comm, 1)),
        })
    }

    fn block(&self, plan: &LayerPlan, vb: &ShardedVarBuilder) -> Result<Block> {
        let cfg = self.cfg;
        let lv = vb.pp("layers").pp(plan.index);
        Ok(Block {
            plan: plan.clone(),
            attn: self.attention(plan, &lv)?,
            moe: self.moe(plan.index, &lv)?,
            attn_norm: weight_f32(&lv.pp("attn_norm"), &[cfg.hidden_size])?,
            ffn_norm: weight_f32(&lv.pp("ffn_norm"), &[cfg.hidden_size])?,
            hc_attn: self.hc(&lv, "attn")?,
            hc_ffn: self.hc(&lv, "ffn")?,
            engram: plan.engram_slot.map(|_| self.engram(&lv)).transpose()?,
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

impl Deepseek41Model {
    pub fn load(
        config: &Deepseek41Config,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
        spec: SegmentSpec,
        options: LoadOptions,
    ) -> Result<Self> {
        spec.validate(config)?;
        let plans = config.layer_plans()?;
        let first = &plans[spec.layer_start];
        ensure!(
            matches!(first.mode, AttnMode::Swa | AttnMode::Full),
            "a segment cannot start at layer {}, which reads state from earlier layers",
            spec.layer_start
        );
        let tp =
            TpPlan::with_expert_policy(config, comm.rank(), comm.world_size(), options.expert_tp)?;
        let mapped_host_experts = mapped_host_experts_requested();
        if mapped_host_experts {
            ensure!(
                cfg!(feature = "v100")
                    && weight_source_load_device(&vb).is_cuda()
                    && matches!(tp.world, 4 | 8)
                    && tp.expert_policy == ExpertTpPolicy::BalancedRows
                    && matches!(options.host_experts, HostExperts::FromLayer(30 | 40))
                    && (matches!(options.host_experts, HostExperts::FromLayer(40))
                        || options.host_cache_slots.is_some_and(|slots| slots.get() == 60))
                    && options.host_cache_backend == super::fast::HostCacheBackend::Device
                    && spec.layers() == (0..40)
                    && config.hidden_size == 5120
                    && config.moe_intermediate_size == 2304
                    && config.n_routed_experts == 384
                    && config.n_activated_experts == 6,
                "{MAPPED_HOST_EXPERTS_ENV}=1 requires the full DeepSeek-V4.1 target with balanced TP4 or TP8"
            );
        }
        if tp.expert_policy == ExpertTpPolicy::BalancedRows {
            tracing::info!(
                rank = tp.rank,
                world = tp.world,
                gate_rows = config.moe_intermediate_size / tp.world,
                down_rows = config.hidden_size / tp.world,
                down_k = config.moe_intermediate_size,
                "DeepSeek-V4.1 balanced expert TP rows enabled"
            );
        }
        let reduce = Arc::new(Reducer::new(comm));
        let ctx = Ctx {
            cfg: config,
            tp,
            host_experts: options.host_experts,
            mapped_host_experts,
            host_cache_slots: options.host_cache_slots,
            host_cache_backend: options.host_cache_backend,
            act: options.act,
            reduce: reduce.clone(),
            comm,
            host_pin_time: Cell::default(),
        };
        let device = vb.device().clone();
        let embed = spec
            .has_embed
            .then(|| -> Result<Embed> {
                Ok(Embed {
                    table: quant(&vb.pp("embed"), even_shard(0, tp))?,
                    rows: tp.vocab_rows(config),
                    reduce: reduce.clone(),
                })
            })
            .transpose()?;
        let host_bytes = ctx.check_host_budget(&vb, spec.layers())?;
        let mut blocks = Vec::with_capacity(spec.layers().len());
        for layer in spec.layers() {
            blocks.push(ctx.block(&plans[layer], &vb)?);
            if let Some(behind) = (layer - spec.layer_start).checked_sub(PAGE_RELEASE_LAG) {
                ctx.release_layer_pages(&vb, spec.layer_start + behind)?;
            }
        }
        for layer in spec
            .layers()
            .skip(spec.layers().len().saturating_sub(PAGE_RELEASE_LAG))
        {
            ctx.release_layer_pages(&vb, layer)?;
        }
        if host_bytes > 0 {
            ctx.report_host_pins(host_bytes);
        }
        let head = spec
            .has_head
            .then(|| -> Result<Head> {
                Ok(Head {
                    norm: weight_f32(&vb.pp("norm"), &[config.hidden_size])?,
                    proj: quant(&vb.pp("head"), even_shard(0, tp))?,
                    gather: (tp.world > 1).then(|| AllGather::new(comm, 1)),
                    eps: config.rms_norm_eps,
                })
            })
            .transpose()?;
        let next_attn_norm = (spec.layer_end < config.num_hidden_layers)
            .then(|| {
                weight_f32(
                    &vb.pp("layers").pp(spec.layer_end).pp("attn_norm"),
                    &[config.hidden_size],
                )
            })
            .transpose()?;
        let needs_engram = blocks.iter().any(|block| block.engram.is_some());
        ensure!(
            !needs_engram || options.engram.is_some(),
            "layers {:?} use Engram: pass the table and hash constants",
            spec.layers()
        );
        Ok(Self {
            config: config.clone(),
            plans,
            spec,
            tp,
            embed,
            blocks,
            head,
            engram: options.engram,
            next_attn_norm,
            device,
            reduce,
            fast: None,
        })
    }
}
