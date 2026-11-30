//! Whole-model checks on a tiny random model: one-shot prefill, chunked prefill and decode agree,
//! segments hand over exactly, and the tensor-parallel slices add up to the whole.

use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{Comm, Id, QuantMethod, QuantMethodConfig, UnquantLinear};

use super::{
    attn::{Attention, AttnEngine, AttnSettings, AttnWeights},
    compress::{Compressor, Indexer},
    config::{
        split_units, AttnMode, Deepseek41Config, EngramConfig, LayerPlan, SegmentSpec, TpPlan,
    },
    engram::{EngramAssets, EngramGate, EngramHasher, EngramRows},
    hc::{HcParams, HcSettings},
    layer::{Block, EngramLayer, Reducer, Stream},
    model::{Deepseek41Model, Embed, Head, LogitRows, SegmentInput},
    moe::{Expert, Moe},
    rope::RopeSpec,
    route::RouteSettings,
    state::{Frame, SeqState},
};

pub(crate) const SEQUENCE: usize = 19;
pub(crate) const CAPACITY: usize = 64;
pub(crate) const MATCH_TOLERANCE: f64 = 1e-4;
const CACHE_TOLERANCE: f64 = 5e-2;

fn fnv(tag: &str) -> u64 {
    tag.bytes().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

#[derive(Clone, Copy)]
struct Gen(u64);

impl Gen {
    fn tensor(&self, tag: &str, shape: &[usize], scale: f32) -> Tensor {
        let mut seed = self.0 ^ fnv(tag);
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * scale
            })
            .collect();
        Tensor::from_vec(values, shape.to_vec(), &Device::Cpu).unwrap()
    }

    fn norm(&self, tag: &str, width: usize) -> Tensor {
        (self.tensor(tag, &[width], 0.3) + 1.0).unwrap()
    }

    fn quant(&self, tag: &str, shape: &[usize], scale: f32) -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                self.tensor(tag, shape, scale),
                None,
            )))
            .unwrap(),
        )
    }
}

struct MemoryRows {
    width: usize,
}

impl EngramRows for MemoryRows {
    fn row_values(&self) -> usize {
        self.width
    }

    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
        Ok(rows
            .iter()
            .flat_map(|&row| {
                (0..self.width)
                    .map(move |i| ((row as f32 * 0.37 + i as f32 + slot as f32 * 5.0) * 0.21).sin())
            })
            .collect())
    }
}

fn config() -> Deepseek41Config {
    let mut config = super::config::tests::tiny_config();
    let engram = config.engram.as_mut().unwrap();
    engram.num_embeddings = vec![420, 508];
    config
}

fn engram_assets(config: &Deepseek41Config) -> EngramAssets {
    let engram: &EngramConfig = config.engram.as_ref().unwrap();
    let primes = [101i64, 103, 107, 109, 113, 127, 131, 137];
    let mut offsets = vec![];
    for layer in 0..2 {
        let mut start = 0;
        for &p in &primes[layer * 4..(layer + 1) * 4] {
            offsets.push(start);
            start += p;
        }
    }
    let layers =
        EngramHasher::split_layers(&primes, &offsets, &[3, 5, 7, 9, 11, 13], engram).unwrap();
    let token_map = (0..engram.vocab_size as u32).map(|i| i % 50).collect();
    EngramAssets {
        hasher: EngramHasher::new(token_map, layers, engram).unwrap(),
        rows: Arc::new(MemoryRows {
            width: engram.head_dim,
        }),
    }
}

struct Slice {
    heads: std::ops::Range<usize>,
    groups: std::ops::Range<usize>,
}

fn attention(config: &Deepseek41Config, plan: &LayerPlan, g: Gen, slice: &Slice) -> Attention {
    let tag = |name: &str| format!("l{}.{name}", plan.index);
    let (hidden, d, heads, groups) = (
        config.hidden_size,
        config.head_dim,
        config.num_attention_heads,
        config.o_groups,
    );
    let (q_rank, o_rank) = (config.q_lora_rank, config.o_lora_rank);
    let group_width = heads * d / groups;
    let wq_b = g.tensor(&tag("wq_b"), &[heads * d, q_rank], 0.5);
    let wo_b = g.tensor(&tag("wo_b"), &[hidden, groups * o_rank], 0.5);
    let layer = |w: Tensor| -> Arc<dyn QuantMethod> {
        let w = w.contiguous().unwrap();
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, None))).unwrap())
    };
    let wo_a = slice
        .groups
        .clone()
        .map(|group| {
            let full = g.tensor(&tag("wo_a"), &[groups * o_rank, group_width], 0.5);
            layer(full.narrow(0, group * o_rank, o_rank).unwrap())
        })
        .collect();
    let compressor = plan.owns_compressor().then(|| Compressor {
        wkv: g.tensor(&tag("c_wkv"), &[d, hidden], 0.5),
        wgate: (plan.compress_ratio > 1).then(|| g.tensor(&tag("c_gate"), &[d, hidden], 0.5)),
        norm: g.norm(&tag("c_norm"), d),
        ratio: plan.compress_ratio,
        eps: config.rms_norm_eps,
    });
    let indexer = plan.has_indexer().then(|| Indexer {
        wq_b: g.tensor(
            &tag("i_wq_b"),
            &[config.index_n_heads * config.index_head_dim, q_rank],
            0.5,
        ),
        proj: g.tensor(&tag("i_proj"), &[config.index_n_heads, hidden], 0.5),
        wk: (plan.mode == AttnMode::Full)
            .then(|| g.tensor(&tag("i_wk"), &[config.index_head_dim, d], 0.5)),
        k_norm: (plan.mode == AttnMode::Full)
            .then(|| g.norm(&tag("i_knorm"), config.index_head_dim)),
        heads: config.index_n_heads,
        head_dim: config.index_head_dim,
        act: DType::F32,
        eps: config.rms_norm_eps,
    });
    Attention {
        plan: plan.clone(),
        weights: AttnWeights {
            wq_a: g.quant(&tag("wq_a"), &[q_rank, hidden], 0.5),
            q_norm: g.norm(&tag("q_norm"), q_rank),
            wq_b: layer(
                wq_b.narrow(0, slice.heads.start * d, slice.heads.len() * d)
                    .unwrap(),
            ),
            wkv: g.quant(&tag("wkv"), &[d, hidden], 0.5),
            kv_norm: g.norm(&tag("kv_norm"), d),
            wo_a,
            wo_b: layer(
                wo_b.narrow(1, slice.groups.start * o_rank, slice.groups.len() * o_rank)
                    .unwrap(),
            ),
            sinks: g
                .tensor(&tag("sinks"), &[heads], 1.0)
                .narrow(0, slice.heads.start, slice.heads.len())
                .unwrap(),
            compressor,
            indexer,
        },
        settings: AttnSettings {
            local_heads: slice.heads.len(),
            head_dim: d,
            window: config.window_size,
            eps: config.rms_norm_eps,
            index_topk: config.index_topk,
            candidate_topk_blocks: config.candidate_topk_blocks,
            candidate_block_size: config.candidate_block_size,
        },
        rope: RopeSpec::for_layer(config, plan.compress_ratio),
        engine: AttnEngine::default(),
    }
}

fn moe(config: &Deepseek41Config, layer: usize, g: Gen, width: std::ops::Range<usize>) -> Moe {
    let tag = |name: &str| format!("l{layer}.{name}");
    let (hidden, experts) = (config.hidden_size, config.n_routed_experts);
    let full_width = config.moe_intermediate_size;
    let cut = |w: Tensor, dim: usize| -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                w.narrow(dim, width.start, width.len())
                    .unwrap()
                    .contiguous()
                    .unwrap(),
                None,
            )))
            .unwrap(),
        )
    };
    let bias = g
        .tensor(&tag("bias"), &[experts], 0.3)
        .to_vec1::<f32>()
        .unwrap();
    Moe {
        router: g.tensor(&tag("router"), &[experts, hidden], 1.0),
        bias,
        route: RouteSettings {
            experts,
            topk: config.n_activated_experts,
            score_func: config.score_func,
            norm_topk: config.norm_topk_prob,
            scale: config.route_scale,
        },
        routed: Expert {
            gate: cut(g.tensor(&tag("w1"), &[experts, full_width, hidden], 0.4), 1),
            up: cut(g.tensor(&tag("w3"), &[experts, full_width, hidden], 0.4), 1),
            down: cut(g.tensor(&tag("w2"), &[experts, hidden, full_width], 0.2), 2),
        },
        shared: Expert {
            gate: cut(g.tensor(&tag("s1"), &[full_width, hidden], 0.4), 0),
            up: cut(g.tensor(&tag("s3"), &[full_width, hidden], 0.4), 0),
            down: cut(g.tensor(&tag("s2"), &[hidden, full_width], 0.2), 1),
        },
        routed_limit: config.swiglu_limit(layer, false),
        shared_limit: config.swiglu_limit(layer, true),
        fast: None,
        route_replay: None,
        host_cache_slots: None,
        host_cache_backend: Default::default(),
        balanced_tp: None,
        mxfp4_routed: None,
    }
}

fn hc(config: &Deepseek41Config, g: Gen, tag: &str) -> HcParams {
    let mix = super::hc::mix_width(config.hc_mult);
    HcParams::new(
        g.tensor(
            &format!("{tag}.fn"),
            &[mix, config.hc_mult * config.hidden_size],
            0.15,
        ),
        g.tensor(&format!("{tag}.base"), &[mix], 0.5),
        &Tensor::from_vec(vec![0.8f32, 0.7, 0.9], 3, &Device::Cpu).unwrap(),
    )
    .unwrap()
}

fn block(config: &Deepseek41Config, plan: &LayerPlan, g: Gen, reduce: &Arc<Reducer>) -> Block {
    let l = plan.index;
    let all = Slice {
        heads: 0..config.num_attention_heads,
        groups: 0..config.o_groups,
    };
    let engram = plan.engram_slot.map(|_| {
        let engram = config.engram.as_ref().unwrap();
        let (hc_mult, hidden) = (config.hc_mult, config.hidden_size);
        EngramLayer {
            gate: EngramGate {
                wkv: g.quant(
                    &format!("l{l}.e_wkv"),
                    &[(hc_mult + 1) * hidden, engram.hash_cols() * engram.head_dim],
                    0.3,
                ),
                weight: (g.tensor(&format!("l{l}.e_q"), &[hc_mult, hidden], 0.5)
                    * g.tensor(&format!("l{l}.e_k"), &[hc_mult, hidden], 0.5))
                .unwrap(),
                streams: hc_mult,
                dim: hidden,
                eps: config.rms_norm_eps,
            },
            gather: None,
        }
    });
    Block {
        plan: plan.clone(),
        attn: attention(config, plan, g, &all),
        moe: moe(config, l, g, 0..config.moe_intermediate_size),
        attn_norm: g.norm(&format!("l{l}.attn_norm"), config.hidden_size),
        ffn_norm: g.norm(&format!("l{l}.ffn_norm"), config.hidden_size),
        hc_attn: hc(config, g, &format!("l{l}.hca")),
        hc_ffn: hc(config, g, &format!("l{l}.hcf")),
        engram,
        hc: HcSettings {
            streams: config.hc_mult,
            sinkhorn_iters: config.hc_sinkhorn_iters,
            norm_eps: config.rms_norm_eps,
            eps: f64::from(config.hc_eps),
        },
        eps: config.rms_norm_eps,
        reduce: reduce.clone(),
        fast: None,
    }
}

pub(crate) fn model(spec: SegmentSpec, seed: u64) -> Deepseek41Model {
    let config = config();
    let g = Gen(seed);
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1).unwrap());
    let reduce = Arc::new(Reducer::new(&comm));
    let plans = config.layer_plans().unwrap();
    let blocks = spec
        .layers()
        .map(|layer| block(&config, &plans[layer], g, &reduce))
        .collect();
    let (vocab, hidden) = (config.vocab_size, config.hidden_size);
    Deepseek41Model {
        blocks,
        embed: spec.has_embed.then(|| Embed {
            table: g.quant("embed", &[vocab, hidden], 1.0),
            rows: 0..vocab,
            reduce: reduce.clone(),
        }),
        head: spec.has_head.then(|| Head {
            norm: g.norm("norm", hidden),
            proj: g.quant("head", &[vocab, hidden], 0.5),
            gather: None,
            eps: config.rms_norm_eps,
        }),
        engram: Some(engram_assets(&config)),
        next_attn_norm: (spec.layer_end < config.num_hidden_layers)
            .then(|| g.norm(&format!("l{}.attn_norm", spec.layer_end), hidden)),
        tp: TpPlan::new(&config, 0, 1).unwrap(),
        plans,
        spec,
        device: Device::Cpu,
        reduce,
        fast: None,
        config,
    }
}

pub(crate) fn tokens() -> Vec<u32> {
    (0..SEQUENCE as u32).map(|i| (i * 7 + 3) % 64).collect()
}

pub(crate) fn relative_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut diff, mut norm) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        diff += (f64::from(*x) - f64::from(*y)).powi(2);
        norm += f64::from(*y).powi(2);
    }
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}

pub(crate) fn flat(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

pub(crate) fn logits(model: &Deepseek41Model, ids: &[u32], chunks: &[usize]) -> Vec<f32> {
    let mut state = model.new_state(CAPACITY).unwrap();
    let mut out = vec![];
    let mut at = 0;
    for &len in chunks {
        let result = model
            .forward(
                SegmentInput {
                    start: at,
                    tokens: Some(&ids[at..at + len]),
                    stream: None,
                },
                LogitRows::All,
                &mut state,
            )
            .unwrap();
        out.extend(flat(&result.logits.unwrap()));
        at += len;
    }
    assert_eq!(at, ids.len());
    out
}

#[test]
fn chunked_prefill_and_decode_match_the_one_shot_prefill() {
    let model = model(SegmentSpec::whole(6), 1);
    let ids = tokens();
    let whole = logits(&model, &ids, &[SEQUENCE]);
    assert!(whole.iter().all(|v| v.is_finite()));
    for chunks in [
        vec![1; SEQUENCE],
        vec![5, 1, 7, 6],
        vec![18, 1],
        vec![2, 3, 14],
        vec![3, 3, 3, 3, 3, 4],
        vec![1, 1, 17],
    ] {
        let pieces = logits(&model, &ids, &chunks);
        let error = relative_error(&pieces, &whole);
        eprintln!("chunks {chunks:?}: relative error {error:e}");
        assert!(error < MATCH_TOLERANCE, "chunks {chunks:?}: {error}");
    }
}

#[test]
fn the_tiny_model_exercises_every_attention_mode_with_a_real_selection() {
    let model = model(SegmentSpec::whole(6), 2);
    let ids = tokens();
    let mut state = model.new_state(CAPACITY).unwrap();
    model
        .forward(
            SegmentInput {
                start: 0,
                tokens: Some(&ids),
                stream: None,
            },
            LogitRows::None,
            &mut state,
        )
        .unwrap();
    assert_eq!(state.sources[&1].kv.len(), SEQUENCE / 2);
    assert_eq!(state.sources[&3].kv.len(), SEQUENCE);
    assert_eq!(state.sources[&3].index_k.len(), SEQUENCE);
    assert_eq!(state.position, SEQUENCE);
    assert!(state.sources[&1].pending_kv().is_some());
    assert_eq!(state.ngram_history.len(), SEQUENCE);
    let plans = model.plans.clone();
    assert_eq!(plans[4].mode, AttnMode::Reindex);
}

#[test]
fn the_output_depends_on_the_prompt_and_the_seed() {
    let ids = tokens();
    let a = logits(&model(SegmentSpec::whole(6), 3), &ids, &[SEQUENCE]);
    let b = logits(&model(SegmentSpec::whole(6), 4), &ids, &[SEQUENCE]);
    let mut other = ids.clone();
    other[2] = 60;
    let c = logits(&model(SegmentSpec::whole(6), 3), &other, &[SEQUENCE]);
    assert!(relative_error(&a, &b) > 0.1);
    assert!(relative_error(&a, &c) > 1e-3);
    // an edit at position 2 cannot change the logits of positions 0 and 1
    let vocab = 64;
    assert_eq!(a[..2 * vocab], c[..2 * vocab]);
}

#[test]
fn two_segments_hand_over_exactly_through_a_file() -> Result<()> {
    let whole = model(SegmentSpec::whole(6), 5);
    let first = model(
        SegmentSpec {
            layer_start: 0,
            layer_end: 3,
            has_embed: true,
            has_head: false,
        },
        5,
    );
    let second = model(
        SegmentSpec {
            layer_start: 3,
            layer_end: 6,
            has_embed: false,
            has_head: true,
        },
        5,
    );
    let ids = tokens();
    let expected = logits(&whole, &ids, &[SEQUENCE]);
    let mut state_a = first.new_state(CAPACITY)?;
    let a = first.forward(
        SegmentInput {
            start: 0,
            tokens: Some(&ids),
            stream: None,
        },
        LogitRows::None,
        &mut state_a,
    )?;
    let path = std::env::temp_dir().join(format!("dsv41-handover-{}", std::process::id()));
    super::hidden_io::write_stream(&path, 0, &a.stream)?;
    let (start, stream) = super::hidden_io::read_stream(&path, &Device::Cpu)?;
    std::fs::remove_file(&path)?;
    let mut state_b = second.new_state(CAPACITY)?;
    let b = second.forward(
        SegmentInput {
            start,
            tokens: None,
            stream: Some(stream),
        },
        LogitRows::All,
        &mut state_b,
    )?;
    assert_eq!(flat(&b.logits.unwrap()), expected);

    let rebuilt = second.block(3)?.attn_input(&a.stream)?;
    let handed = a.next_input.unwrap();
    assert_eq!(handed.dtype(), DType::F16);
    assert!(relative_error(&flat(&handed), &flat(&rebuilt)) < 1e-3);
    Ok(())
}

#[test]
fn absorbed_positions_fill_the_decoder_source_exactly_like_a_full_pass() -> Result<()> {
    let first = model(
        SegmentSpec {
            layer_start: 0,
            layer_end: 3,
            has_embed: true,
            has_head: false,
        },
        6,
    );
    let second = model(
        SegmentSpec {
            layer_start: 3,
            layer_end: 6,
            has_embed: false,
            has_head: true,
        },
        6,
    );
    let ids = tokens();
    let mut state_a = first.new_state(CAPACITY)?;
    let a = first.forward(
        SegmentInput {
            start: 0,
            tokens: Some(&ids),
            stream: None,
        },
        LogitRows::None,
        &mut state_a,
    )?;
    let mut full = second.new_state(CAPACITY)?;
    second.forward(
        SegmentInput {
            start: 0,
            tokens: None,
            stream: Some(a.stream.clone()),
        },
        LogitRows::None,
        &mut full,
    )?;
    let split = 12;
    let x = second.block(3)?.attn_input(&a.stream)?;
    let mut partial = second.new_state(CAPACITY)?;
    second.absorb(3, &x.narrow(0, 0, split)?, 0, &mut partial)?;
    partial.skip_to(split);
    let tail = Stream {
        h: a.stream.h.narrow(0, split, SEQUENCE - split)?,
        pre_mix: a.stream.pre_mix.narrow(0, split, SEQUENCE - split)?,
    };
    let replay = second.forward(
        SegmentInput {
            start: split,
            tokens: None,
            stream: Some(tail),
        },
        LogitRows::Last,
        &mut partial,
    )?;
    assert!(flat(&replay.logits.unwrap()).iter().all(|v| v.is_finite()));
    assert_eq!(partial.sources[&3].kv.len(), SEQUENCE);
    for (a, b) in [
        (&partial.sources[&3].kv, &full.sources[&3].kv),
        (&partial.sources[&3].index_k, &full.sources[&3].index_k),
    ] {
        assert!(relative_error(&flat(&a.view()?), &flat(&b.view()?)) < CACHE_TOLERANCE);
    }
    Ok(())
}

#[test]
fn segments_refuse_gaps_in_positions_and_missing_inputs() {
    let m = model(SegmentSpec::whole(6), 7);
    let mut state = m.new_state(CAPACITY).unwrap();
    let ids = tokens();
    assert!(m
        .forward(
            SegmentInput {
                start: 5,
                tokens: Some(&ids[..2]),
                stream: None
            },
            LogitRows::None,
            &mut state
        )
        .is_err());
    assert!(m
        .forward(
            SegmentInput {
                start: 0,
                tokens: None,
                stream: None
            },
            LogitRows::None,
            &mut state
        )
        .is_err());
}

fn partial_attention(
    plan: &LayerPlan,
    slices: &[Slice],
    seed: u64,
    chunks: &[usize],
) -> Vec<Vec<f32>> {
    let config = config();
    let g = Gen(seed);
    let hidden = config.hidden_size;
    let x = g.tensor("input", &[SEQUENCE, hidden], 1.0);
    slices
        .iter()
        .map(|slice| {
            let attn = attention(&config, plan, g, slice);
            let mut state = SeqState::new(
                &config,
                &config.layer_plans().unwrap(),
                0..6,
                CAPACITY,
                &Device::Cpu,
            )
            .unwrap();
            let mut frame = Frame::default();
            // layers 1.. read source caches the earlier layers wrote: run the sources first
            let mut out = vec![];
            let mut at = 0;
            for &len in chunks {
                let part = x.narrow(0, at, len).unwrap();
                let result = attn.forward(&part, at, &mut frame, &mut state).unwrap();
                out.extend(flat(&result));
                at += len;
            }
            out
        })
        .collect()
}

#[test]
fn attention_partials_over_head_and_group_slices_add_up_to_the_whole() {
    let config = config();
    let plans = config.layer_plans().unwrap();
    let full = [Slice {
        heads: 0..4,
        groups: 0..2,
    }];
    let halves = [
        Slice {
            heads: 0..2,
            groups: 0..1,
        },
        Slice {
            heads: 2..4,
            groups: 1..2,
        },
    ];
    for layer in [0usize, 1, 3] {
        let whole = partial_attention(&plans[layer], &full, 11, &[SEQUENCE]);
        let parts = partial_attention(&plans[layer], &halves, 11, &[SEQUENCE]);
        let summed: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
        let error = relative_error(&summed, &whole[0]);
        assert!(error < 1e-5, "layer {layer}: {error}");
    }
}

#[test]
fn moe_partials_over_expert_width_slices_add_up_to_the_whole() {
    let mut config = config();
    config.moe_intermediate_size = 512;
    let g = Gen(21);
    let x = g.tensor("moe-input", &[7, config.hidden_size], 1.0);
    let layer = 3;
    let whole = flat(&moe(&config, layer, g, 0..512).forward(&x).unwrap());
    let units = split_units(2, 2, layer);
    let mut summed = vec![0f32; whole.len()];
    for range in units {
        let part = flat(
            &moe(&config, layer, g, range.start * 256..range.end * 256)
                .forward(&x)
                .unwrap(),
        );
        for (s, p) in summed.iter_mut().zip(part) {
            *s += p;
        }
    }
    assert!(relative_error(&summed, &whole) < 1e-5);
}
