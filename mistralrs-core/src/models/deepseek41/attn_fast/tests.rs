//! The fast attention path against the reference operators on random layers of the real shapes, through whole sequences:
//! prefill chunks of several sizes, decode rows, mixed backends on one state and the compressor-only absorb.
//!
//! The layers compute in f16 like the GGUF projections do (`F16Linear`), so both backends feed their GEMMs the same bits and
//! what differs is the part under test: the kernels from the norm to the sparse attention. A row whose compressed-entry selection
//! differs between the backends is left out of the output comparison, since swapping one entry of a flat softmax moves the row
//! by several percent; the selections are compared on their own.

use std::sync::{atomic::AtomicUsize, Arc};

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{
    IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde, UnquantLinear,
};

use super::{install_attentions, rms_norm_f16, upload_step, DECODE_ROWS};
use crate::cuda::qwen4_exp::dev_ptr;
use crate::models::deepseek41::{
    attn::{Attention, AttnEngine, AttnSettings, AttnWeights, FastOptions},
    compress::{Compressor, Indexer},
    config::{tests::flash_config, AttnMode, Deepseek41Config, LayerPlan, TpPlan},
    ops::rms_norm,
    rope::RopeSpec,
    state::{Frame, SeqState, TopkRows},
};

const TP_RANKS: usize = 4;
const MAX_POSITIONS: usize = 2048;
const INDEX_TILE: usize = 256;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const EQUAL_SELECTION_REL_L2: f64 = 3e-2;
const CACHE_REL_L2: f64 = 2e-2;
const CACHE_FLIPPED_FRACTION: f64 = 1e-2;
const SELECTION_ENTRY_SLACK: usize = 8;
const SP_WORLD: usize = 4;
const SP_LAYERS: [usize; 7] = [0, 2, 3, 20, 21, 24, 25];

#[test]
fn hc_index_sharing_requires_explicit_pair_sharing() -> Result<()> {
    for paired in [false, true] {
        assert!(!super::shared_hc_index_enabled(None, paired)?);
        assert!(!super::shared_hc_index_enabled(Some("0"), paired)?);
    }
    assert!(super::shared_hc_index_enabled(Some("1"), true)?);
    assert!(super::shared_hc_index_enabled(Some("1"), false).is_err());
    for value in ["", "true", "2", "01", " 1"] {
        assert!(super::shared_hc_index_enabled(Some(value), true).is_err());
    }
    Ok(())
}
const SP_CALLS: [usize; 5] = [1, 9, 257, 259, 1];
const SP_PROJECTION_SCALE: f32 = 0.125;

/// A projection that computes in f16 on f16 weights and takes f32 or f16 activations, as a packed GGUF layer does.
#[derive(Debug)]
struct F16Linear(UnquantLinear);

impl QuantizedSerde for F16Linear {
    fn name(&self) -> &'static str {
        "test f16 linear"
    }
}

impl QuantMethod for F16Linear {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        candle_core::bail!("build the test layer from its weights")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.0.dequantize_w()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.0.forward_raw(a)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F16)
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.0.dtype_and_device()
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.0.plan_isq(request)
    }

    fn add_delta_w(&self, _: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("no LoRA on a test layer")
    }

    fn apply_isq(
        self: Arc<Self>,
        _: Option<IsqType>,
        _: Device,
        _: &AtomicUsize,
        _: Option<Vec<f32>>,
        _: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("no ISQ on a test layer")
    }
}

struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn tensor(&mut self, shape: &[usize], scale: f32, device: &Device) -> Result<Tensor> {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count).map(|_| self.uniform() * scale).collect();
        Tensor::from_vec(values, shape.to_vec(), device)
    }

    fn norm(&mut self, width: usize, device: &Device) -> Result<Tensor> {
        (self.tensor(&[width], 0.3, device)? + 1.0)?.contiguous()
    }
}

fn device() -> Result<Device> {
    Device::new_cuda(0)
}

fn linear(weight: &Tensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(F16Linear(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight.to_dtype(DType::F16)?, None)),
    )?)))
}

/// Raw weights of one layer, shared by the two backends.
struct Parts {
    wq_a: Tensor,
    q_norm: Tensor,
    wq_b: Tensor,
    wkv: Tensor,
    kv_norm: Tensor,
    wo_a: Vec<Tensor>,
    wo_b: Tensor,
    sinks: Tensor,
    compressor: Option<(Tensor, Option<Tensor>, Tensor)>,
    indexer: Option<(Tensor, Tensor, Option<(Tensor, Tensor)>)>,
}

impl Parts {
    fn new(
        config: &Deepseek41Config,
        plan: &LayerPlan,
        tp: TpPlan,
        device: &Device,
    ) -> Result<Self> {
        let mut rng = Lcg(SEED ^ (plan.index as u64 + 1).wrapping_mul(0x1000_0000_01b3));
        let (hidden, d, q_rank) = (config.hidden_size, config.head_dim, config.q_lora_rank);
        let heads = tp.local_heads(config).len();
        let groups = tp.local_groups(config).len();
        let group_width = heads * d / groups;
        let fan = |n: usize| 1.0 / (n as f32).sqrt();
        let indexer = plan
            .has_indexer()
            .then(|| -> Result<_> {
                let width = config.index_n_heads * config.index_head_dim;
                let keys = if plan.mode == AttnMode::Full {
                    Some((
                        rng.tensor(&[config.index_head_dim, d], fan(d), device)?,
                        rng.norm(config.index_head_dim, device)?,
                    ))
                } else {
                    None
                };
                Ok((
                    rng.tensor(&[width, q_rank], fan(q_rank), device)?
                        .to_dtype(DType::F16)?,
                    rng.tensor(&[config.index_n_heads, hidden], fan(hidden), device)?,
                    keys,
                ))
            })
            .transpose()?;
        let compressor = plan
            .owns_compressor()
            .then(|| -> Result<_> {
                let gate = (plan.compress_ratio > 1)
                    .then(|| rng.tensor(&[d, hidden], fan(hidden), device))
                    .transpose()?;
                Ok((
                    rng.tensor(&[d, hidden], fan(hidden), device)?,
                    gate,
                    rng.norm(d, device)?,
                ))
            })
            .transpose()?;
        Ok(Self {
            wq_a: rng.tensor(&[q_rank, hidden], fan(hidden), device)?,
            q_norm: rng.norm(q_rank, device)?,
            wq_b: rng.tensor(&[heads * d, q_rank], fan(q_rank), device)?,
            wkv: rng.tensor(&[d, hidden], fan(hidden), device)?,
            kv_norm: rng.norm(d, device)?,
            wo_a: (0..groups)
                .map(|_| rng.tensor(&[config.o_lora_rank, group_width], fan(group_width), device))
                .collect::<Result<_>>()?,
            wo_b: rng.tensor(
                &[hidden, groups * config.o_lora_rank],
                fan(groups * config.o_lora_rank),
                device,
            )?,
            sinks: rng.tensor(&[heads], 1.0, device)?,
            compressor,
            indexer,
        })
    }

    fn attention(&self, config: &Deepseek41Config, plan: &LayerPlan) -> Result<Attention> {
        Ok(Attention {
            plan: plan.clone(),
            weights: AttnWeights {
                wq_a: linear(&self.wq_a)?,
                q_norm: self.q_norm.clone(),
                wq_b: linear(&self.wq_b)?,
                wkv: linear(&self.wkv)?,
                kv_norm: self.kv_norm.clone(),
                wo_a: self.wo_a.iter().map(linear).collect::<Result<_>>()?,
                wo_b: linear(&self.wo_b)?,
                sinks: self.sinks.clone(),
                compressor: self
                    .compressor
                    .as_ref()
                    .map(|(wkv, wgate, norm)| Compressor {
                        wkv: wkv.clone(),
                        wgate: wgate.clone(),
                        norm: norm.clone(),
                        ratio: plan.compress_ratio,
                        eps: config.rms_norm_eps,
                    }),
                indexer: self.indexer.as_ref().map(|(wq_b, proj, keys)| Indexer {
                    wq_b: wq_b.clone(),
                    proj: proj.clone(),
                    wk: keys.as_ref().map(|(wk, _)| wk.clone()),
                    k_norm: keys.as_ref().map(|(_, norm)| norm.clone()),
                    heads: config.index_n_heads,
                    head_dim: config.index_head_dim,
                    act: DType::F16,
                    eps: config.rms_norm_eps,
                }),
            },
            settings: AttnSettings {
                local_heads: self.sinks.dim(0)?,
                head_dim: config.head_dim,
                window: config.window_size,
                eps: config.rms_norm_eps,
                index_topk: config.index_topk,
                candidate_topk_blocks: config.candidate_topk_blocks,
                candidate_block_size: config.candidate_block_size,
            },
            rope: RopeSpec::for_layer(config, plan.compress_ratio),
            engine: AttnEngine::Reference,
        })
    }
}

fn fast_options() -> FastOptions {
    FastOptions {
        max_positions: MAX_POSITIONS,
        index_tile: INDEX_TILE,
        observe_selection: true,
        ..Default::default()
    }
}

fn flat(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

#[derive(Default, Debug, Clone, Copy)]
struct Diff {
    rel_l2: f64,
    flipped: f64,
}

fn diff(a: &Tensor, b: &Tensor) -> Result<Diff> {
    let (a, b) = (flat(a)?, flat(b)?);
    assert_eq!(a.len(), b.len());
    let (mut num, mut den, mut flipped) = (0f64, 0f64, 0usize);
    for (x, y) in a.iter().zip(&b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*y).powi(2);
        flipped += usize::from(x != y);
    }
    Ok(Diff {
        rel_l2: (num / den.max(f64::MIN_POSITIVE)).sqrt(),
        flipped: flipped as f64 / a.len().max(1) as f64,
    })
}

/// One backend's layers and sequence state.
struct Side {
    layers: Vec<(usize, Attention)>,
    state: SeqState,
}

struct Rig {
    config: Deepseek41Config,
    plans: Vec<LayerPlan>,
    device: Device,
    parts: Vec<(usize, Parts)>,
    range: std::ops::Range<usize>,
}

impl Rig {
    fn new(layers: &[usize]) -> Result<Self> {
        Self::with_ranks(layers, TP_RANKS)
    }

    fn with_ranks(layers: &[usize], ranks: usize) -> Result<Self> {
        let config = flash_config();
        let plans = config.layer_plans().unwrap();
        let device = device()?;
        let tp = TpPlan::new(&config, 0, ranks).unwrap();
        let parts = layers
            .iter()
            .map(|&layer| Ok((layer, Parts::new(&config, &plans[layer], tp, &device)?)))
            .collect::<Result<Vec<_>>>()?;
        let range = layers[0]..layers[layers.len() - 1] + 1;
        Ok(Self {
            config,
            plans,
            device,
            parts,
            range,
        })
    }

    /// The layers on one backend; the fast ones share one scratch, as the layers of a model do.
    fn attentions(&self, fast: bool) -> Result<Vec<(usize, Attention)>> {
        self.attentions_with(fast.then(fast_options))
    }

    fn attentions_with(&self, fast: Option<FastOptions>) -> Result<Vec<(usize, Attention)>> {
        let mut layers = self
            .parts
            .iter()
            .map(|(layer, parts)| Ok((*layer, parts.attention(&self.config, &self.plans[*layer])?)))
            .collect::<Result<Vec<_>>>()?;
        if let Some(options) = fast {
            install_attentions(
                layers.iter_mut().map(|(_, attn)| attn).collect(),
                &self.device,
                options,
                self.config.hidden_size,
            )?;
        }
        Ok(layers)
    }

    fn state(&self, capacity: usize) -> Result<SeqState> {
        SeqState::new(
            &self.config,
            &self.plans,
            self.range.clone(),
            capacity,
            &self.device,
        )
    }

    fn side(&self, fast: bool, capacity: usize) -> Result<Side> {
        Ok(Side {
            layers: self.attentions(fast)?,
            state: self.state(capacity)?,
        })
    }

    fn input(&self, call: usize, layer: usize, tokens: usize) -> Result<Tensor> {
        let mut rng = Lcg(SEED ^ ((call as u64) << 20) ^ ((layer as u64) << 8) ^ 0x51);
        rng.tensor(&[tokens, self.config.hidden_size], 1.7, &self.device)
    }
}

fn entries(rows: &TopkRows, row: usize) -> Vec<i32> {
    let mut values: Vec<i32> = rows.row(row).iter().copied().filter(|&v| v >= 0).collect();
    values.sort_unstable();
    values
}

/// Entries of `a` missing from `b`, for one row.
fn missing(a: &[i32], b: &[i32]) -> usize {
    a.iter().filter(|v| b.binary_search(v).is_err()).count()
}

#[derive(Default, Debug)]
struct Tally {
    /// Worst output difference over the rows whose selections agree, per layer and call.
    worst_equal: f64,
    selection_rows: usize,
    differing_rows: usize,
    differing_entries: usize,
    worst_row_entries: usize,
}

impl Tally {
    fn compare(
        &mut self,
        rig: &Rig,
        layer: usize,
        got: &Tensor,
        expected: &Tensor,
        frames: (&Frame, &Frame),
    ) -> Result<()> {
        let plan = &rig.plans[layer];
        let tokens = got.dim(0)?;
        let mut equal = vec![true; tokens];
        if let Some(source) = plan.topk_source {
            if let (Some(a), Some(b)) = (frames.0.topk.get(&source), frames.1.topk.get(&source)) {
                for (row, same) in equal.iter_mut().enumerate() {
                    let (ours, theirs) = (entries(a, row), entries(b, row));
                    *same = ours == theirs;
                    if plan.has_indexer() {
                        let lost = missing(&theirs, &ours);
                        self.selection_rows += 1;
                        self.differing_rows += usize::from(!*same);
                        self.differing_entries += lost;
                        self.worst_row_entries = self.worst_row_entries.max(lost);
                    }
                }
            }
        }
        let (got_values, expected_values) = (flat(got)?, flat(expected)?);
        let width = got_values.len() / tokens;
        let (mut num, mut den) = (0f64, 0f64);
        for row in (0..tokens).filter(|&row| equal[row]) {
            for column in row * width..(row + 1) * width {
                num += f64::from(got_values[column] - expected_values[column]).powi(2);
                den += f64::from(expected_values[column]).powi(2);
            }
        }
        let all = diff(got, expected)?.rel_l2;
        let equal_rows = equal.iter().filter(|&&same| same).count();
        let rel = (num / den.max(f64::MIN_POSITIVE)).sqrt();
        eprintln!(
            "layer {layer}, {tokens} rows: output rel L2 {all:.3e} over all rows, {rel:.3e} over the {equal_rows} rows with the same selection"
        );
        if equal_rows > 0 {
            self.worst_equal = self.worst_equal.max(rel);
        }
        Ok(())
    }

    fn assert_within_noise(&self) {
        eprintln!("{self:?}");
        assert!(self.worst_equal < EQUAL_SELECTION_REL_L2, "{self:?}");
        assert!(self.worst_row_entries <= SELECTION_ENTRY_SLACK, "{self:?}");
    }
}

fn assert_states_agree(rig: &Rig, reference: &SeqState, fast: &SeqState) -> Result<()> {
    for (layer, _) in &rig.parts {
        let (r, f) = (&reference.windows[layer], &fast.windows[layer]);
        assert_eq!(r.seen(), f.seen(), "layer {layer} window position");
        assert_eq!(r.valid(), f.valid());
        let ring = diff(f.buffer(), r.buffer())?;
        eprintln!(
            "layer {layer}: window ring rel L2 {:.3e}, {:.3}% of values differ",
            ring.rel_l2,
            ring.flipped * 100.0
        );
        assert!(ring.rel_l2 < CACHE_REL_L2 && ring.flipped < CACHE_FLIPPED_FRACTION);
        if let (Some(r), Some(f)) = (reference.sources.get(layer), fast.sources.get(layer)) {
            assert_eq!(
                (r.pushed, r.kv.len(), r.index_k.len()),
                (f.pushed, f.kv.len(), f.index_k.len())
            );
            assert_eq!(r.pending(), f.pending());
            for (name, a, b) in [
                ("compressed kv", f.kv.view()?, r.kv.view()?),
                ("index keys", f.index_k.view()?, r.index_k.view()?),
            ] {
                let d = diff(&a, &b)?;
                eprintln!(
                    "layer {layer}: {name} rel L2 {:.3e}, {:.3}% of values differ",
                    d.rel_l2,
                    d.flipped * 100.0
                );
                assert!(
                    d.rel_l2 < CACHE_REL_L2 && d.flipped < CACHE_FLIPPED_FRACTION,
                    "{name}"
                );
            }
            let carried = diff(f.carry_pool().0, r.carry_pool().0)?;
            eprintln!("layer {layer}: carried kv rel L2 {:.3e}", carried.rel_l2);
            assert!(carried.rel_l2 < CACHE_REL_L2, "carried kv");
        }
    }
    Ok(())
}

/// Runs `calls` token counts through both backends from the same inputs and compares each layer's output.
fn check(rig: &Rig, calls: &[usize]) -> Result<()> {
    let total: usize = calls.iter().sum();
    let mut reference = rig.side(false, total + 64)?;
    let mut fast = rig.side(true, total + 64)?;
    let mut tally = Tally::default();
    let mut start = 0;
    for (call, &tokens) in calls.iter().enumerate() {
        let mut frames = (Frame::default(), Frame::default());
        eprintln!("call {call}: {tokens} tokens at {start}");
        for (index, (layer, _)) in rig.parts.iter().enumerate() {
            let x = rig.input(call, *layer, tokens)?;
            let expected = reference.layers[index].1.forward(
                &x,
                start,
                &mut frames.0,
                &mut reference.state,
            )?;
            let got = fast.layers[index]
                .1
                .forward(&x, start, &mut frames.1, &mut fast.state)?;
            assert_eq!(got.dims(), expected.dims());
            assert_eq!(got.dtype(), DType::F32);
            tally.compare(rig, *layer, &got, &expected, (&frames.1, &frames.0))?;
        }
        start += tokens;
    }
    assert_states_agree(rig, &reference.state, &fast.state)?;
    tally.assert_within_noise();
    Ok(())
}

#[test]
fn the_q_norm_kernel_matches_the_definition_and_ignores_the_batch() -> Result<()> {
    let device = device()?;
    let n = 1280;
    let mut rng = Lcg(SEED);
    let x = rng.tensor(&[7, n], 3.0, &device)?.to_dtype(DType::F16)?;
    let w = rng.norm(n, &device)?;
    let all = rms_norm_f16(&x, &w, 1e-20)?;
    let expected = rms_norm(&x.to_dtype(DType::F32)?, &w, 1e-20)?;
    let d = diff(&all, &expected)?;
    assert!(d.rel_l2 < 1e-3, "{d:?}");
    for row in [0usize, 3, 6] {
        let alone = rms_norm_f16(&x.narrow(0, row, 1)?.contiguous()?, &w, 1e-20)?;
        assert_eq!(flat(&alone)?, flat(&all.narrow(0, row, 1)?)?, "row {row}");
    }
    Ok(())
}

#[test]
fn a_window_layer_matches_the_reference_through_prefill_and_decode() -> Result<()> {
    let rig = Rig::new(&[0])?;
    check(&rig, &[37, 1, 2, 160, 1, 1, 8, 5, 1])
}

#[test]
fn a_ratio_two_source_and_a_reuse_layer_match_the_reference() -> Result<()> {
    let rig = Rig::new(&[2, 3])?;
    check(&rig, &[700, 600, 90, 8, 1, 1, 3, 1, 1, 1])
}

#[test]
fn a_single_rank_launches_the_kernel_once_per_group_of_heads() -> Result<()> {
    let rig = Rig::with_ranks(&[2, 3], 1)?;
    check(&rig, &[200, 1, 3])
}

#[test]
fn the_candidate_source_and_its_reindex_and_reuse_layers_match_the_reference() -> Result<()> {
    let rig = Rig::new(&[20, 21, 24, 25])?;
    check(&rig, &[1100, 130, 8, 1, 1, 2, 1])
}

#[test]
fn single_tile_chunks_keep_the_candidates_in_the_scratch() -> Result<()> {
    let rig = Rig::new(&[20, 24])?;
    check(&rig, &[INDEX_TILE, 1, 1])
}

#[test]
fn either_backend_can_serve_any_call_of_one_sequence() -> Result<()> {
    let rig = Rig::new(&[20, 21, 24])?;
    let calls = [300, 130, 1, 1, 4, 1];
    let total: usize = calls.iter().sum();
    let mut pure = rig.side(false, total + 64)?;
    let reference = rig.attentions(false)?;
    let fast = rig.attentions(true)?;
    let mut mixed = rig.state(total + 64)?;
    let mut tally = Tally::default();
    let mut start = 0;
    for (call, &tokens) in calls.iter().enumerate() {
        let layers = if call % 2 == 1 { &fast } else { &reference };
        let (mut expected_frame, mut frame) = (Frame::default(), Frame::default());
        for (index, (layer, _)) in rig.parts.iter().enumerate() {
            let x = rig.input(call, *layer, tokens)?;
            let expected =
                pure.layers[index]
                    .1
                    .forward(&x, start, &mut expected_frame, &mut pure.state)?;
            let got = layers[index].1.forward(&x, start, &mut frame, &mut mixed)?;
            tally.compare(&rig, *layer, &got, &expected, (&frame, &expected_frame))?;
        }
        start += tokens;
    }
    assert_states_agree(&rig, &pure.state, &mixed)?;
    tally.assert_within_noise();
    Ok(())
}

#[test]
fn absorbing_tokens_builds_the_same_source_state_as_attending_to_them() -> Result<()> {
    let rig = Rig::new(&[20])?;
    let tokens = 300;
    let mut attending = rig.side(true, tokens + 64)?;
    let mut absorbed = rig.side(true, tokens + 64)?;
    let x = rig.input(0, 20, tokens)?;
    attending.layers[0]
        .1
        .forward(&x, 0, &mut Frame::default(), &mut attending.state)?;
    absorbed.layers[0].1.absorb(&x, &mut absorbed.state)?;
    let (a, b) = (&attending.state.sources[&20], &absorbed.state.sources[&20]);
    assert_eq!(
        (a.pushed, a.kv.len(), a.index_k.len()),
        (b.pushed, b.kv.len(), b.index_k.len())
    );
    assert_eq!(flat(&a.kv.view()?)?, flat(&b.kv.view()?)?);
    assert_eq!(flat(&a.index_k.view()?)?, flat(&b.index_k.view()?)?);
    Ok(())
}

#[test]
fn rows_decode_the_same_alone_and_in_a_batch() -> Result<()> {
    let rig = Rig::new(&[2])?;
    let prompt = 400;
    let batch = DECODE_ROWS;
    let run = |chunks: &[usize]| -> Result<Vec<f32>> {
        let mut side = rig.side(true, prompt + batch + 64)?;
        let mut start = 0;
        let mut out = Vec::new();
        for (call, &tokens) in chunks.iter().enumerate() {
            let x = if call == 0 {
                rig.input(100, 2, tokens)?
            } else {
                rig.input(200, 2, batch)?
                    .narrow(0, start - prompt, tokens)?
                    .contiguous()?
            };
            let y = side.layers[0]
                .1
                .forward(&x, start, &mut Frame::default(), &mut side.state)?;
            if call > 0 {
                out.extend(flat(&y)?);
            }
            start += tokens;
        }
        Ok(out)
    };
    let together = run(&[prompt, batch])?;
    let one_by_one = run(&[prompt, 1, 1, 1, 1, 1, 1, 1, 1])?;
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in together.iter().zip(&one_by_one) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
    }
    let rel = (num / den).sqrt();
    eprintln!("batch of {batch} rows against single rows: rel L2 {rel:.3e}");
    assert!(rel < EQUAL_SELECTION_REL_L2);
    Ok(())
}

#[test]
fn interleaved_reindex_uses_each_lanes_candidate_blocks() -> Result<()> {
    const SOURCE: usize = 20;
    const REINDEX: usize = 24;
    const BOUNDARY: usize = 160;
    let rig = Rig::new(&[SOURCE, REINDEX])?;
    let layers = rig.attentions(true)?;
    let starts = [BOUNDARY, BOUNDARY - 1];
    let prepare = |lane: usize, start: usize| -> Result<SeqState> {
        let mut state = rig.state(BOUNDARY + 1)?;
        let mut frame = Frame::default();
        for (layer, attn) in &layers {
            attn.forward(&rig.input(lane, *layer, start)?, 0, &mut frame, &mut state)?;
        }
        Ok(state)
    };
    let selected = |frame: &Frame| -> Result<Vec<i32>> {
        let (layer, rows) = frame.fast.selected.as_ref().unwrap();
        assert_eq!(*layer, REINDEX);
        rows.flatten_all()?.to_vec1::<i32>()
    };
    let mut expected = Vec::new();
    for (lane, start) in starts.into_iter().enumerate() {
        let mut state = prepare(lane, start)?;
        let mut frame = Frame::default();
        for (layer, attn) in &layers {
            attn.forward(
                &rig.input(lane + starts.len(), *layer, 1)?,
                start,
                &mut frame,
                &mut state,
            )?;
        }
        expected.push(selected(&frame)?);
    }
    assert!(expected[0].contains(&(BOUNDARY as i32)));
    assert!(!expected[1].contains(&(BOUNDARY as i32)));

    let mut states = [prepare(0, starts[0])?, prepare(1, starts[1])?];
    let mut frames = [Frame::default(), Frame::default()];
    for frame in &mut frames {
        frame.fast.isolate_decode_candidates = true;
    }
    for (layer, attn) in &layers {
        for (lane, start) in starts.into_iter().enumerate() {
            attn.forward(
                &rig.input(lane + starts.len(), *layer, 1)?,
                start,
                &mut frames[lane],
                &mut states[lane],
            )?;
        }
    }
    for (frame, expected) in frames.iter().zip(expected) {
        assert_eq!(selected(frame)?, expected);
    }
    Ok(())
}

#[cfg(feature = "nccl")]
fn sp_sparse_projection(weight: &Tensor, offset: usize) -> Result<Tensor> {
    let (rows, cols) = weight.dims2()?;
    let mut values = vec![0f32; rows * cols];
    for row in 0..rows {
        values[row * cols + (row + offset) % cols] = SP_PROJECTION_SCALE;
    }
    Tensor::from_vec(values, (rows, cols), weight.device())
}

#[cfg(feature = "nccl")]
fn run_sp_attention_rank(rank: usize, id: mistralrs_quant::distributed::Id) -> Result<()> {
    use crate::models::deepseek41::{attn::SpAttnCtx, layer::Reducer, sequence_parallel::RowPlan};
    use mistralrs_quant::distributed::Comm;

    let device = Device::new_cuda(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, SP_WORLD)?);
    let reduce = Reducer::new(&comm);
    let config = flash_config();
    let plans = config.layer_plans().unwrap();
    let tp = TpPlan::new(&config, rank, SP_WORLD).unwrap();
    let mut parts = Vec::new();
    for layer in SP_LAYERS {
        let mut part = Parts::new(&config, &plans[layer], tp, &device)?;
        part.wq_a = sp_sparse_projection(&part.wq_a, 0)?;
        part.wkv = sp_sparse_projection(&part.wkv, 0)?;
        if let Some((kv, gate, _)) = &mut part.compressor {
            *kv = sp_sparse_projection(kv, config.head_dim)?;
            if let Some(gate) = gate {
                *gate = sp_sparse_projection(gate, config.head_dim * 2)?;
            }
        }
        if let Some((query, weights, keys)) = &mut part.indexer {
            *query = sp_sparse_projection(query, 0)?;
            *weights = sp_sparse_projection(weights, config.index_head_dim)?;
            if let Some((keys, _)) = keys {
                *keys = sp_sparse_projection(keys, 0)?;
            }
        }
        parts.push((layer, part));
    }
    let rig = Rig {
        config,
        plans,
        device,
        parts,
        range: SP_LAYERS[0]..SP_LAYERS[SP_LAYERS.len() - 1] + 1,
    };
    let mut full = rig.side(true, MAX_POSITIONS)?;
    let mut shard = rig.side(true, MAX_POSITIONS)?;
    let mut start = 0;
    for (call, tokens) in SP_CALLS.into_iter().enumerate() {
        let mut full_frame = Frame::default();
        let mut shard_frame = Frame::default();
        let plan = RowPlan::new(start, tokens, rank, SP_WORLD)?;
        for (index, (layer, _)) in rig.parts.iter().enumerate() {
            let x = rig.input(call, *layer, tokens)?;
            let expected = full.layers[index]
                .1
                .forward(&x, start, &mut full_frame, &mut full.state)
                .map_err(|error| {
                    eprintln!(
                        "SP_ATTN_ERROR phase=full rank={rank} call={call} layer={layer}: {error:?}"
                    );
                    error.context(format!("full rank={rank} call={call} layer={layer}"))
                })?;
            let actual = if tokens > DECODE_ROWS {
                shard.layers[index]
                    .1
                    .forward_sp(
                        &plan.local(&x)?.contiguous()?,
                        SpAttnCtx {
                            plan: &plan,
                            reduce: &reduce,
                            frame: &mut shard_frame,
                            state: &mut shard.state,
                        },
                    )
                    .map_err(|error| {
                        eprintln!("SP_ATTN_ERROR phase=SP rank={rank} call={call} layer={layer}: {error:?}");
                        error.context(format!("SP rank={rank} call={call} layer={layer}"))
                    })?
            } else {
                shard.layers[index]
                    .1
                    .forward(&x, start, &mut shard_frame, &mut shard.state)?
            };
            assert_eq!(
                flat(&actual)?,
                flat(&expected)?,
                "rank={rank} call={call} layer={layer}"
            );
            assert_eq!(
                shard_frame.topk, full_frame.topk,
                "canonical observed selection rank={rank} layer={layer}"
            );
            match (&shard_frame.fast.selected, &full_frame.fast.selected) {
                (Some((owner, actual)), Some((expected_owner, expected))) => {
                    assert_eq!(owner, expected_owner);
                    assert_eq!(actual.dims(), expected.dims());
                    assert_eq!(
                        actual.flatten_all()?.to_vec1::<i32>()?,
                        expected.flatten_all()?.to_vec1::<i32>()?
                    );
                }
                (None, None) => {}
                _ => panic!("selection presence differs"),
            }
        }
        start += tokens;
        for layer in SP_LAYERS {
            let (a, b) = (&full.state.windows[&layer], &shard.state.windows[&layer]);
            assert_eq!((a.seen(), a.valid()), (start, b.valid()));
            assert_eq!(b.seen(), start);
            assert_eq!(
                flat(a.buffer())?,
                flat(b.buffer())?,
                "window rank={rank} layer={layer}"
            );
            if let Some(a) = full.state.sources.get(&layer) {
                let b = &shard.state.sources[&layer];
                assert_eq!(
                    (a.pushed, a.kv.len(), a.index_k.len(), a.pending()),
                    (b.pushed, b.kv.len(), b.index_k.len(), b.pending())
                );
                assert_eq!(b.pushed, start);
                assert_eq!(b.kv.len(), start / b.ratio);
                for (a, b) in [
                    (a.kv.pool(), b.kv.pool()),
                    (a.index_k.pool(), b.index_k.pool()),
                    (a.carry_pool().0, b.carry_pool().0),
                    (a.carry_pool().1, b.carry_pool().1),
                ] {
                    assert_eq!(flat(a)?, flat(b)?, "cache/carry rank={rank} layer={layer}");
                }
            }
        }
    }
    rig.device.synchronize()?;
    Ok(())
}

#[cfg(feature = "nccl")]
#[test]
#[ignore = "requires four visible GPUs and real NCCL; checks SP frontend rows and exact state commits"]
fn sp_local_frontends_preserve_real_rows_carry_and_canonical_selection() -> Result<()> {
    let id = mistralrs_quant::distributed::Id::new();
    assert!(matches!(id, mistralrs_quant::distributed::Id::Nccl(_)));
    std::thread::scope(|scope| -> Result<()> {
        let ranks = (0..SP_WORLD)
            .map(|rank| {
                scope.spawn(move || {
                    let result = run_sp_attention_rank(rank, id);
                    if let Err(error) = &result {
                        eprintln!("SP_ATTN_ERROR rank={rank}: {error:?}");
                    }
                    result
                })
            })
            .collect::<Vec<_>>();
        for rank in ranks {
            rank.join().expect("SP attention rank panicked")?;
        }
        Ok(())
    })?;
    println!("SP_ATTN ranks=4 local_frontends=true real_state_only=true odd_start=true legacy_decode_after=true");
    Ok(())
}

#[test]
fn a_decode_step_captures_into_a_cuda_graph_and_replays_to_the_same_bits() -> Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;

    use crate::pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    };

    let rig = Rig::new(&[2, 3])?;
    let quiet = FastOptions {
        observe_selection: false,
        ..fast_options()
    };
    let prompt = 300;
    let eager_layers = rig.attentions_with(Some(quiet))?;
    let graph_layers = rig.attentions_with(Some(quiet))?;
    let (mut eager, mut captured, mut warm) = (
        rig.state(prompt + 64)?,
        rig.state(prompt + 64)?,
        rig.state(prompt + 64)?,
    );
    for state in [&mut eager, &mut captured, &mut warm] {
        let mut frame = Frame::default();
        for (index, (layer, _)) in rig.parts.iter().enumerate() {
            let x = rig.input(0, *layer, prompt)?;
            graph_layers[index].1.forward(&x, 0, &mut frame, state)?;
        }
    }
    let inputs: Vec<Tensor> = rig
        .parts
        .iter()
        .map(|(layer, _)| rig.input(1, *layer, 1))
        .collect::<Result<_>>()?;
    let run = |layers: &[(usize, Attention)], frame: &mut Frame, state: &mut SeqState| {
        layers
            .iter()
            .zip(&inputs)
            .map(|((_, attn), x)| attn.forward(x, prompt, frame, state))
            .collect::<Result<Vec<_>>>()
    };
    let expected = run(&eager_layers, &mut Frame::default(), &mut eager)?;
    // the first call of a shape loads its kernels, which a capture cannot
    run(&graph_layers, &mut Frame::default(), &mut warm)?;

    let device = &rig.device;
    let stream = device.as_cuda_device()?.cuda_stream();
    let mut frame = Frame::default();
    for (layer, _) in &rig.parts {
        let ring_valid = captured.windows[layer].valid();
        frame
            .fast
            .steps
            .push(upload_step(prompt, 1, ring_valid, device)?);
    }
    device.synchronize()?;
    let _pool = prepare_cuda_graph_memory_pool(&stream)?;
    let restore = disable_event_tracking_for_capture(&stream);
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        .map_err(candle_core::Error::wrap)?;
    let outputs = run(&graph_layers, &mut frame, &mut captured);
    let graph = if outputs.is_ok() {
        CudaGraphHandle::end_capture(&stream)
    } else {
        end_cuda_capture_discard(&stream);
        Ok(None)
    };
    restore_event_tracking_after_capture(&stream, restore);
    let (outputs, graph) = (outputs?, graph?.expect("the capture produced no graph"));
    graph.upload()?;
    graph.launch()?;
    stream.synchronize().map_err(candle_core::Error::wrap)?;

    let agree = |captured: &SeqState, eager: &SeqState| -> Result<()> {
        for (layer, _) in &rig.parts {
            assert_eq!(
                flat(captured.windows[layer].buffer())?,
                flat(eager.windows[layer].buffer())?
            );
        }
        let (a, b) = (&captured.sources[&2], &eager.sources[&2]);
        assert_eq!((a.pushed, a.kv.len()), (b.pushed, b.kv.len()));
        assert_eq!(flat(a.kv.pool())?, flat(b.kv.pool())?);
        assert_eq!(flat(a.index_k.pool())?, flat(b.index_k.pool())?);
        assert_eq!(flat(a.carry_pool().0)?, flat(b.carry_pool().0)?);
        Ok(())
    };
    for (got, want) in outputs.iter().zip(&expected) {
        assert_eq!(flat(got)?, flat(want)?);
    }
    agree(&captured, &eager)?;

    // the next step replays the same graph: only the inputs and the step metadata are rewritten
    let next_inputs: Vec<Tensor> = rig
        .parts
        .iter()
        .map(|(layer, _)| rig.input(2, *layer, 1))
        .collect::<Result<_>>()?;
    let mut next_frame = Frame::default();
    let expected_next = eager_layers
        .iter()
        .zip(&next_inputs)
        .map(|((_, attn), x)| attn.forward(x, prompt + 1, &mut next_frame, &mut eager))
        .collect::<Result<Vec<_>>>()?;
    let fresh = upload_step(prompt + 1, 1, captured.windows[&2].valid(), device)?;
    overwrite(&frame.fast.steps[0].pos, &fresh.pos)?;
    overwrite(&frame.fast.steps[0].rows, &fresh.rows)?;
    for (graph_input, next) in inputs.iter().zip(&next_inputs) {
        overwrite(graph_input, next)?;
    }
    captured.account_device_step(1)?;
    graph.launch()?;
    stream.synchronize().map_err(candle_core::Error::wrap)?;
    for (got, want) in outputs.iter().zip(&expected_next) {
        assert_eq!(flat(got)?, flat(want)?);
    }
    agree(&captured, &eager)
}

/// Copies one device tensor over another of the same shape and type, ordered on the stream.
fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
    assert_eq!(
        (dst.dtype(), dst.elem_count()),
        (src.dtype(), src.elem_count())
    );
    let bytes = dst.elem_count() * dst.dtype().size_in_bytes();
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    // Safety: both tensors are live device buffers of `bytes` bytes on this stream's device.
    unsafe {
        candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async(
            dev_ptr(dst)?,
            dev_ptr(src)?,
            bytes,
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

#[test]
fn folded_finishes_preserve_outputs_and_caches_through_window_wraps() -> Result<()> {
    let rig = Rig::new(&[0, 2, 3, 20, 24, 25])?;
    let calls = [260, 1, 2, 8, 1, 133, 8, 1];
    let capacity = calls.iter().sum::<usize>() + 64;
    let make_side = |fold_decode| -> Result<Side> {
        Ok(Side {
            layers: rig.attentions_with(Some(FastOptions {
                fold_decode,
                ..fast_options()
            }))?,
            state: rig.state(capacity)?,
        })
    };
    let (mut apart, mut folded) = (make_side(false)?, make_side(true)?);
    let mut start = 0;
    for (call, &tokens) in calls.iter().enumerate() {
        let (mut a, mut b) = (Frame::default(), Frame::default());
        for (index, (layer, _)) in rig.parts.iter().enumerate() {
            let x = rig.input(call, *layer, tokens)?;
            let expected = apart.layers[index]
                .1
                .forward(&x, start, &mut a, &mut apart.state)?;
            let got = folded.layers[index]
                .1
                .forward(&x, start, &mut b, &mut folded.state)?;
            assert_eq!(flat(&got)?, flat(&expected)?, "layer {layer}, call {call}");
        }
        start += tokens;
    }
    for (layer, _) in &rig.parts {
        assert_eq!(
            flat(apart.state.windows[layer].buffer())?,
            flat(folded.state.windows[layer].buffer())?
        );
        if let Some(source) = apart.state.sources.get(layer) {
            let other = &folded.state.sources[layer];
            assert_eq!(flat(source.kv.pool())?, flat(other.kv.pool())?);
            assert_eq!(flat(source.index_k.pool())?, flat(other.index_k.pool())?);
        }
    }
    Ok(())
}
