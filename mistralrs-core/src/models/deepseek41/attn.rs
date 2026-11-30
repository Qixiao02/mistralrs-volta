//! One attention layer: window KV plus, on compressing layers, the compressed entries picked by the
//! indexer, all through the single shared KV head. The reference operators here are the oracle; the device
//! kernels of the fast path live in `attn_fast.rs` and read the same state.

use std::{str::FromStr, sync::Arc};

use anyhow::bail;
use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::QuantMethod;

use super::{
    compress::{select_candidates, select_topk, visible_groups, Compressor, Indexer, Latent},
    config::{AttnMode, LayerPlan},
    model::Deepseek41Model,
    ops::{quant_forward, rms_norm},
    quant::{fp8_roundtrip, kv_fp4_roundtrip},
    rope::{RopeFrame, RopeSpec},
    sparse::{sparse_attention, SparseInputs},
    state::{Frame, SeqState, SourceState, TopkRows},
};

const INDEX_TILE: usize = 64;
const DEFAULT_MAX_POSITIONS: usize = 65_536;
const DEFAULT_INDEX_TILE_ROWS: usize = 256;

#[cfg(feature = "v100")]
pub(crate) struct SpAttnCtx<'a> {
    pub plan: &'a super::sequence_parallel::RowPlan,
    pub reduce: &'a super::layer::Reducer,
    pub frame: &'a mut Frame,
    pub state: &'a mut SeqState,
}

#[cfg(feature = "v100")]
pub(crate) use super::attn_fast::ConeFrame;

#[cfg(feature = "v100")]
pub(crate) struct ConeSourceCtx<'a> {
    pub start: usize,
    pub retained_start: usize,
    pub rows: Option<(
        &'a super::sequence_parallel::RowPlan,
        &'a super::layer::Reducer,
    )>,
    pub state: &'a mut SeqState,
}

#[cfg(feature = "v100")]
pub(crate) struct ConeAttnCtx<'a> {
    pub prepared_kv: Option<&'a Tensor>,
    pub input_start: usize,
    pub query_start: usize,
    pub frame: &'a mut Frame,
    pub cone: &'a mut ConeFrame,
    pub state: &'a mut SeqState,
}

pub struct AttnWeights {
    pub wq_a: Arc<dyn QuantMethod>,
    pub q_norm: Tensor,
    pub wq_b: Arc<dyn QuantMethod>,
    pub wkv: Arc<dyn QuantMethod>,
    pub kv_norm: Tensor,
    /// One `[o_lora_rank, group_width]` projection per local output group.
    pub wo_a: Vec<Arc<dyn QuantMethod>>,
    pub wo_b: Arc<dyn QuantMethod>,
    /// `[local_heads]` f32.
    pub sinks: Tensor,
    pub compressor: Option<Compressor>,
    pub indexer: Option<Indexer>,
}

pub struct AttnSettings {
    pub local_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub eps: f64,
    pub index_topk: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
}

/// Sizes the device path fixes at load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastOptions {
    /// Longest sequence the rotary tables and the index scratch cover.
    pub max_positions: usize,
    /// Rows of a prefill chunk the indexer scores at once, a multiple of 4.
    pub index_tile: usize,
    /// Copies every index layer's selection to the host after the layer (synchronizes), so probes can read it.
    pub observe_selection: bool,
    /// Folds query rotation and the output FP8 round trip into decode attention.
    pub fold_decode: bool,
    pub grouped_output: bool,
}

impl Default for FastOptions {
    fn default() -> Self {
        Self {
            max_positions: DEFAULT_MAX_POSITIONS,
            index_tile: DEFAULT_INDEX_TILE_ROWS,
            observe_selection: false,
            fold_decode: true,
            grouped_output: false,
        }
    }
}

/// Which implementation runs the attention sublayer of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnBackend {
    /// candle operators with host-side selection: the oracle the fast path is checked against.
    Reference,
    /// Device kernels from the projections to the output projection, with no host round trip.
    Fast(FastOptions),
}

impl FromStr for AttnBackend {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "reference" => Ok(Self::Reference),
            "fast" => Ok(Self::Fast(FastOptions::default())),
            other => bail!("attention backend {other:?} is neither `reference` nor `fast`"),
        }
    }
}

/// The implementation one layer runs; the fast one carries its device-side companions of the weights.
#[derive(Default)]
pub enum AttnEngine {
    #[default]
    Reference,
    #[cfg(feature = "v100")]
    Fast(Box<super::attn_fast::FastAttn>),
}

pub struct Attention {
    pub plan: LayerPlan,
    pub weights: AttnWeights,
    pub settings: AttnSettings,
    pub rope: RopeSpec,
    pub engine: AttnEngine,
}

impl Deepseek41Model {
    /// Switches every attention layer of the segment to `backend`. The reference backend leaves the model as loaded.
    pub fn with_attention(self, backend: AttnBackend) -> anyhow::Result<Self> {
        match backend {
            AttnBackend::Reference => Ok(self),
            AttnBackend::Fast(options) => self.with_fast_attention(options),
        }
    }

    #[cfg(feature = "v100")]
    fn with_fast_attention(mut self, options: FastOptions) -> anyhow::Result<Self> {
        super::attn_fast::install(&mut self, options)?;
        Ok(self)
    }

    #[cfg(not(feature = "v100"))]
    fn with_fast_attention(self, _options: FastOptions) -> anyhow::Result<Self> {
        bail!("the fast attention backend needs the v100 feature")
    }
}

fn missing(what: &str, layer: usize) -> candle_core::Error {
    candle_core::Error::msg(format!("layer {layer}: {what}"))
}

impl Attention {
    #[cfg(feature = "v100")]
    pub(crate) fn forward_sp(&self, x: &Tensor, ctx: SpAttnCtx<'_>) -> Result<Tensor> {
        match &self.engine {
            AttnEngine::Fast(fast) => fast.forward_sp(self, x, ctx),
            AttnEngine::Reference => {
                candle_core::bail!("sequence-parallel attention requires the fast backend")
            }
        }
    }

    #[cfg(feature = "v100")]
    pub(crate) fn prepare_cone_source(
        &self,
        x: &Tensor,
        ctx: ConeSourceCtx<'_>,
    ) -> Result<Option<Tensor>> {
        match &self.engine {
            AttnEngine::Fast(fast) => fast.prepare_cone_source(self, x, ctx),
            AttnEngine::Reference => candle_core::bail!("CED requires the fast attention backend"),
        }
    }

    #[cfg(feature = "v100")]
    pub(crate) fn cone_index_chunk(
        &self,
        frame: &Frame,
        rows: Option<(&super::sequence_parallel::RowPlan, &super::layer::Reducer)>,
        count: usize,
    ) -> Result<(Tensor, Tensor)> {
        match &self.engine {
            AttnEngine::Fast(fast) => fast.cone_index_chunk(self, frame, rows, count),
            AttnEngine::Reference => candle_core::bail!("CED requires the fast attention backend"),
        }
    }

    #[cfg(feature = "v100")]
    pub(crate) fn forward_cone(&self, x: &Tensor, ctx: ConeAttnCtx<'_>) -> Result<Tensor> {
        match &self.engine {
            AttnEngine::Fast(fast) => fast.forward_cone(self, x, ctx),
            AttnEngine::Reference => candle_core::bail!("CED requires the fast attention backend"),
        }
    }

    fn layer(&self) -> usize {
        self.plan.index
    }

    /// Appends the entries of freshly completed groups to the compressed KV and the indexer keys.
    fn append_entries(
        &self,
        latent: &Latent,
        source: &mut SourceState,
        device: &Device,
    ) -> Result<()> {
        let groups = latent.values.dim(0)?;
        let ratio = self.plan.compress_ratio;
        let positions: Vec<usize> = (0..groups)
            .map(|g| (latent.first_group + g) * ratio)
            .collect();
        let rope = self.rope.frame(&positions, device)?;
        let indexer = self
            .weights
            .indexer
            .as_ref()
            .ok_or_else(|| missing("a KV source needs an indexer", self.layer()))?;
        let keys = indexer.keys(&latent.values, &rope)?;
        let entries = kv_fp4_roundtrip(&rope.rotate_tail(&latent.values, false)?)?;
        source.kv.append(&entries)?;
        source.index_k.append(&keys)
    }

    /// Feeds positions whose hidden input is `x` (`[n, hidden]` f32, after this layer's input norm) to the
    /// compressor and the indexer keys only, without attending. Used for tokens that skip the decoder.
    pub fn absorb(&self, x: &Tensor, state: &mut SeqState) -> Result<()> {
        match &self.engine {
            AttnEngine::Reference => self.absorb_reference(x, state),
            #[cfg(feature = "v100")]
            AttnEngine::Fast(fast) => fast.absorb(self, x, state),
        }
    }

    fn absorb_reference(&self, x: &Tensor, state: &mut SeqState) -> Result<()> {
        let compressor = self
            .weights
            .compressor
            .as_ref()
            .ok_or_else(|| missing("only a KV source can absorb tokens", self.layer()))?;
        let source = state
            .sources
            .get_mut(&self.layer())
            .ok_or_else(|| missing("no source state", self.layer()))?;
        if let Some(latent) = compressor.push(x, source)? {
            self.append_entries(&latent, source, x.device())?;
        }
        Ok(())
    }

    /// `x` is `[T, hidden]` f32 after the input norm, `start` the position of its first row. Returns this rank's
    /// partial sum of the output projection `[T, hidden]` f32.
    pub fn forward(
        &self,
        x: &Tensor,
        start: usize,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<Tensor> {
        match &self.engine {
            AttnEngine::Reference => self.forward_reference(x, start, frame, state),
            #[cfg(feature = "v100")]
            AttnEngine::Fast(fast) => fast.forward(self, x, start, frame, state),
        }
    }

    /// One decode step per sequence for `[B, hidden]` after input norm; returns `[B, hidden]` f32 partials.
    pub fn forward_batch(
        &self,
        x: &Tensor,
        states: &mut [&mut SeqState],
        frames: &mut [Frame],
    ) -> Result<Tensor> {
        let (rows, _) = x.dims2()?;
        if rows == 0 || rows != states.len() || rows != frames.len() {
            candle_core::bail!(
                "layer {}: forward_batch expects matching non-empty batch sizes, got x={rows}, states={}, frames={}",
                self.layer(),
                states.len(),
                frames.len()
            );
        }
        if rows == 1 {
            let start = states[0].position;
            return self.forward(x, start, &mut frames[0], states[0]);
        }
        #[cfg(feature = "v100")]
        if let AttnEngine::Fast(fast) = &self.engine {
            if rows <= super::attn_fast::DECODE_ROWS {
                return fast.forward_decode_batch(self, x, states, frames);
            }
        }
        let mut partials = Vec::with_capacity(rows);
        for (row, (seq, frame)) in states.iter_mut().zip(frames).enumerate() {
            let input = x.narrow(0, row, 1)?;
            let start = seq.position;
            partials.push(self.forward(&input, start, frame, seq)?);
        }
        Tensor::cat(&partials, 0)
    }

    fn forward_reference(
        &self,
        x: &Tensor,
        start: usize,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<Tensor> {
        let layer = self.layer();
        let device = x.device();
        let tokens = x.dim(0)?;
        let s = &self.settings;
        let w = &self.weights;
        let positions: Vec<usize> = (start..start + tokens).collect();
        let rope = self.rope.frame(&positions, device)?;

        let qr = rms_norm(&quant_forward(&w.wq_a, x)?, &w.q_norm, s.eps)?;
        let q = quant_forward(&w.wq_b, &qr)?.reshape((tokens, s.local_heads, s.head_dim))?;
        let q = rope.rotate_tail(&q, false)?;
        let kv = rms_norm(&quant_forward(&w.wkv, x)?, &w.kv_norm, s.eps)?;
        let kv = fp8_roundtrip(&rope.rotate_tail(&kv, false)?)?.to_dtype(DType::F16)?;

        let (old, window_first) = state
            .windows
            .get(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .recent()?;
        let window_kv = match &old {
            Some(old) => Tensor::cat(&[old, &kv], 0)?,
            None => kv.clone(),
        };
        let (compressed, topk) = self.compressed_inputs(x, &qr, start, &rope, frame, state)?;
        let o = sparse_attention(&SparseInputs {
            q: &q,
            window_kv: &window_kv,
            window_first,
            compressed: compressed.as_ref(),
            topk: topk.as_ref(),
            sinks: &w.sinks,
            start,
            window: s.window,
            scale: (s.head_dim as f64).powf(-0.5),
        })?;
        state
            .windows
            .get_mut(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .append(&kv)?;
        self.project(&rope.rotate_tail(&o, true)?)
    }

    fn compressed_inputs(
        &self,
        x: &Tensor,
        qr: &Tensor,
        start: usize,
        rope: &RopeFrame,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<(Option<Tensor>, Option<TopkRows>)> {
        let plan = &self.plan;
        if plan.mode == AttnMode::Swa {
            return Ok((None, None));
        }
        let layer = plan.index;
        let tokens = x.dim(0)?;
        let ratio = plan.compress_ratio;
        if plan.owns_compressor() {
            let compressor = self
                .weights
                .compressor
                .as_ref()
                .ok_or_else(|| missing("a KV source needs a compressor", layer))?;
            let source = state
                .sources
                .get_mut(&layer)
                .ok_or_else(|| missing("no source state", layer))?;
            if let Some(latent) = compressor.push(x, source)? {
                self.append_entries(&latent, source, x.device())?;
            }
        }
        let kv_source = plan
            .kv_source
            .ok_or_else(|| missing("no KV source", layer))?;
        let source = state
            .sources
            .get(&kv_source)
            .ok_or_else(|| missing("the KV source has no state in this segment", layer))?;
        let compressed = source.kv.view()?;
        let end = start + tokens;
        let count = compressed.dim(0)?;
        if count != end / ratio {
            candle_core::bail!(
                "layer {layer}: {count} compressed entries for {end} positions at ratio {ratio}"
            );
        }
        let topk = if plan.has_indexer() {
            let indexer = self
                .weights
                .indexer
                .as_ref()
                .ok_or_else(|| missing("no indexer", layer))?;
            let topk = if count == 0 {
                TopkRows {
                    width: 0,
                    idx: Vec::new(),
                }
            } else {
                let keys = source.index_k.view()?.to_dtype(DType::F32)?;
                let visible: Vec<usize> = (0..tokens)
                    .map(|row| visible_groups(start + row, ratio))
                    .collect();
                let queries = indexer.queries(qr, x, rope)?;
                let mut scores = Vec::with_capacity(tokens * count);
                for tile in (0..tokens).step_by(INDEX_TILE) {
                    let len = INDEX_TILE.min(tokens - tile);
                    scores.extend(
                        queries
                            .scores(tile, len, &keys)?
                            .to_device(&Device::Cpu)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                }
                let s = &self.settings;
                if plan.is_candidate_source {
                    frame.candidates = Some(select_candidates(
                        &scores,
                        count,
                        &visible,
                        s.candidate_topk_blocks,
                        s.candidate_block_size,
                    ));
                }
                let mask = if plan.uses_candidates {
                    let mask = frame
                        .candidates
                        .as_ref()
                        .ok_or_else(|| missing("no candidate pool from the source layer", layer))?;
                    if mask.width != count {
                        candle_core::bail!(
                            "layer {layer}: candidate pool covers {} entries, the cache holds {count}",
                            mask.width
                        );
                    }
                    Some(mask)
                } else {
                    None
                };
                select_topk(&scores, count, &visible, s.index_topk, mask)
            };
            frame.topk.insert(layer, topk.clone());
            topk
        } else {
            let source_layer = plan
                .topk_source
                .ok_or_else(|| missing("no top-k source", layer))?;
            frame
                .topk
                .get(&source_layer)
                .cloned()
                .ok_or_else(|| missing("the top-k source ran in another segment", layer))?
        };
        Ok((Some(compressed), Some(topk)))
    }

    /// Output projection of the rotated-back `o` (`[T, local_heads, head_dim]` f32): the FP8 round trip, the
    /// block-diagonal `wo_a` over this rank's groups, then `wo_b` over this rank's slice of its input.
    fn project(&self, o: &Tensor) -> Result<Tensor> {
        let tokens = o.dim(0)?;
        let s = &self.settings;
        let w = &self.weights;
        let o = fp8_roundtrip(&o.reshape((tokens, s.local_heads * s.head_dim))?)?;
        let group_width = s.local_heads * s.head_dim / w.wo_a.len();
        let groups = w
            .wo_a
            .iter()
            .enumerate()
            .map(|(g, proj)| {
                quant_forward(
                    proj,
                    &o.narrow(1, g * group_width, group_width)?.contiguous()?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        quant_forward(&w.wo_b, &Tensor::cat(&groups, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use candle_nn::Linear;
    use mistralrs_quant::{QuantMethodConfig, UnquantLinear};

    use super::*;
    use crate::models::deepseek41::config::{tests::tiny_config, Deepseek41Config};

    const SEED: u64 = 0x517c_c1b7_2722_0a95;
    const CAPACITY: usize = 64;
    const DECODE_STEPS: usize = 4;
    const WEIGHT_SCALE: f32 = 0.25;
    const NORM_SCALE: f32 = 0.2;
    const INPUT_SCALE: f32 = 1.2;

    struct Rng(u64);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }

        fn tensor(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|_| self.next_f32() * scale).collect();
            Tensor::from_vec(values, shape.to_vec(), &Device::Cpu)
        }

        fn norm(&mut self, width: usize) -> Result<Tensor> {
            self.tensor(&[width], NORM_SCALE)? + 1.0
        }

        fn linear(&mut self, shape: &[usize]) -> Result<Arc<dyn QuantMethod>> {
            let w = self.tensor(shape, WEIGHT_SCALE)?;
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, None)),
            )?))
        }
    }

    fn build_layers(config: &Deepseek41Config, plans: &[LayerPlan]) -> Result<Vec<Attention>> {
        let mut rng = Rng(SEED);
        let (hidden, d, heads, groups) = (
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.o_groups,
        );
        let (q_rank, o_rank) = (config.q_lora_rank, config.o_lora_rank);
        let group_width = heads * d / groups;
        plans
            .iter()
            .map(|plan| {
                let wo_a = (0..groups)
                    .map(|_| rng.linear(&[o_rank, group_width]))
                    .collect::<Result<Vec<_>>>()?;
                let compressor = plan
                    .owns_compressor()
                    .then(|| -> Result<Compressor> {
                        Ok(Compressor {
                            wkv: rng.tensor(&[d, hidden], WEIGHT_SCALE)?,
                            wgate: (plan.compress_ratio > 1)
                                .then(|| rng.tensor(&[d, hidden], WEIGHT_SCALE))
                                .transpose()?,
                            norm: rng.norm(d)?,
                            ratio: plan.compress_ratio,
                            eps: config.rms_norm_eps,
                        })
                    })
                    .transpose()?;
                let indexer = plan
                    .has_indexer()
                    .then(|| -> Result<Indexer> {
                        Ok(Indexer {
                            wq_b: rng.tensor(
                                &[config.index_n_heads * config.index_head_dim, q_rank],
                                WEIGHT_SCALE,
                            )?,
                            proj: rng.tensor(&[config.index_n_heads, hidden], WEIGHT_SCALE)?,
                            wk: (plan.mode == AttnMode::Full)
                                .then(|| rng.tensor(&[config.index_head_dim, d], WEIGHT_SCALE))
                                .transpose()?,
                            k_norm: (plan.mode == AttnMode::Full)
                                .then(|| rng.norm(config.index_head_dim))
                                .transpose()?,
                            heads: config.index_n_heads,
                            head_dim: config.index_head_dim,
                            act: DType::F32,
                            eps: config.rms_norm_eps,
                        })
                    })
                    .transpose()?;
                Ok(Attention {
                    plan: plan.clone(),
                    weights: AttnWeights {
                        wq_a: rng.linear(&[q_rank, hidden])?,
                        q_norm: rng.norm(q_rank)?,
                        wq_b: rng.linear(&[heads * d, q_rank])?,
                        wkv: rng.linear(&[d, hidden])?,
                        kv_norm: rng.norm(d)?,
                        wo_a,
                        wo_b: rng.linear(&[hidden, groups * o_rank])?,
                        sinks: rng.tensor(&[heads], 1.0)?,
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
                })
            })
            .collect()
    }

    fn flat_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }

    fn prefill_state(
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        layers: &[Attention],
        prompt: usize,
        lane: usize,
    ) -> Result<SeqState> {
        let mut state = SeqState::new(config, plans, 0..layers.len(), CAPACITY, &Device::Cpu)?;
        if prompt > 0 {
            let mut rng = Rng(SEED ^ ((lane as u64 + 1) << 16));
            let mut frame = Frame::default();
            for attn in layers {
                let x = rng.tensor(&[prompt, config.hidden_size], INPUT_SCALE)?;
                attn.forward(&x, 0, &mut frame, &mut state)?;
            }
            state.position = prompt;
        }
        Ok(state)
    }

    fn assert_states_match(layers: &[Attention], a: &SeqState, b: &SeqState) -> Result<()> {
        assert_eq!(a.position, b.position);
        for attn in layers {
            let idx = attn.plan.index;
            assert_eq!(a.windows[&idx].seen(), b.windows[&idx].seen());
            assert_eq!(
                flat_f32(a.windows[&idx].buffer())?,
                flat_f32(b.windows[&idx].buffer())?
            );
            if let Some(sa) = a.sources.get(&idx) {
                let sb = &b.sources[&idx];
                assert_eq!(
                    (sa.pushed, sa.kv.len(), sa.index_k.len()),
                    (sb.pushed, sb.kv.len(), sb.index_k.len())
                );
                assert_eq!(flat_f32(&sa.kv.view()?)?, flat_f32(&sb.kv.view()?)?);
                assert_eq!(
                    flat_f32(&sa.index_k.view()?)?,
                    flat_f32(&sb.index_k.view()?)?
                );
                assert_eq!(flat_f32(sa.carry_pool().0)?, flat_f32(sb.carry_pool().0)?);
                assert_eq!(flat_f32(sa.carry_pool().1)?, flat_f32(sb.carry_pool().1)?);
            }
        }
        Ok(())
    }

    #[test]
    fn forward_batch_matches_per_row_forward_across_all_modes() -> Result<()> {
        let config = tiny_config();
        let plans = config.layer_plans().unwrap();
        let layers = build_layers(&config, &plans)?;
        for prompts in [
            &[5usize][..],
            &[0, 3, 6, 9][..],
            &[0, 1, 2, 3, 4, 5, 6, 7][..],
        ] {
            let batch = prompts.len();
            let mut batched: Vec<SeqState> = prompts
                .iter()
                .enumerate()
                .map(|(lane, &prompt)| prefill_state(&config, &plans, &layers, prompt, lane))
                .collect::<Result<_>>()?;
            let mut solo: Vec<SeqState> = prompts
                .iter()
                .enumerate()
                .map(|(lane, &prompt)| prefill_state(&config, &plans, &layers, prompt, lane))
                .collect::<Result<_>>()?;
            let mut rng = Rng(SEED ^ ((batch as u64) << 24));
            for _ in 0..DECODE_STEPS {
                let mut batch_frames: Vec<Frame> = (0..batch).map(|_| Frame::default()).collect();
                let mut solo_frames: Vec<Frame> = (0..batch).map(|_| Frame::default()).collect();
                for attn in &layers {
                    let x = rng.tensor(&[batch, config.hidden_size], INPUT_SCALE)?;
                    let mut state_refs: Vec<&mut SeqState> = batched.iter_mut().collect();
                    let got = attn.forward_batch(&x, &mut state_refs, &mut batch_frames)?;
                    let mut expected = Vec::with_capacity(batch);
                    for (row, (seq, frame)) in solo.iter_mut().zip(&mut solo_frames).enumerate() {
                        let start = seq.position;
                        expected.push(attn.forward(&x.narrow(0, row, 1)?, start, frame, seq)?);
                    }
                    let expected = Tensor::cat(&expected, 0)?;
                    assert_eq!(flat_f32(&got)?, flat_f32(&expected)?);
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
                assert_states_match(&layers, a, b)?;
            }
        }
        Ok(())
    }

    #[test]
    fn forward_batch_rejects_empty_or_mismatched_inputs() -> Result<()> {
        let config = tiny_config();
        let plans = config.layer_plans().unwrap();
        let layers = build_layers(&config, &plans)?;
        let attn = &layers[0];
        let mut s0 = SeqState::new(&config, &plans, 0..layers.len(), CAPACITY, &Device::Cpu)?;
        let mut s1 = SeqState::new(&config, &plans, 0..layers.len(), CAPACITY, &Device::Cpu)?;
        let empty = Tensor::zeros((0, config.hidden_size), DType::F32, &Device::Cpu)?;
        assert!(attn.forward_batch(&empty, &mut [], &mut []).is_err());

        let x = Tensor::zeros((2, config.hidden_size), DType::F32, &Device::Cpu)?;
        let mut frames = [Frame::default()];
        assert!(attn
            .forward_batch(&x, &mut [&mut s0, &mut s1], &mut frames)
            .is_err());
        let mut two_frames = [Frame::default(), Frame::default()];
        assert!(attn
            .forward_batch(&x, &mut [&mut s0], &mut two_frames)
            .is_err());
        Ok(())
    }
}
