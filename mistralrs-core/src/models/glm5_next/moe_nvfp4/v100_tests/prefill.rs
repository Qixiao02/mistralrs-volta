//! The fused prefill of the routed experts against the grouped path it replaces: bit for bit stage by stage and end to
//! end, against the dequantized f32 reference within its tolerance, and the dispatch against the host one.

use std::{collections::HashMap, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use float8::F8E4M3;
use mistralrs_quant::{Comm, Id, QuantizedConfig, ShardedSafeTensors};

use super::{
    bits, complete, diff, insert_router_and_shared, real_checkpoint, sm70, synthetic_config,
    synthetic_tensors, time_us, Lcg, Reference, MAX_ABS_TOL, MODELOPT_NVFP4, NVFP4_GROUP,
    REAL_LAYER, REL_RMS_TOL, SYNTH_GLOBAL_BASE, SYNTH_GLOBAL_STEP, SYNTH_SCALE_STEP,
    SYNTH_SCALE_STEPS, SYNTH_SEED,
};
use crate::models::glm5_next::{
    config::Glm5NextConfig,
    hf_weights::HF_LAYERS_PREFIX,
    layer::clamped_swiglu,
    moe_nvfp4::{
        prefill_plan::{
            column_blocks, executed_rows, fused_pass_bytes, grouped_pass_bytes, host_dispatch,
            padded_rows, tile_offsets, DispatchTables, DownBlockRows, PrefillPlan,
            DOWN_BLOCK_ROWS_LARGE,
        },
        Glm5NextMoeNvfp4, Glm5NextNvfp4Experts, Glm5NextRoutes, Glm5NextTpRank, DOWN_PROJ,
        GATE_PROJ, UP_PROJ,
    },
    tuning::MoePrefill,
};
use crate::v100::{
    glm5_moe_nvfp4::{route_sum, DECODE_MAX_ROUTES},
    glm5_moe_prefill::{moe_prefill_with, Glm5MoePrefill, PrefillPass},
};

// Just past the decode route count, tile remainders of every kind, and the prefill pass sizes.
const GROUPED_ROWS: [usize; 6] = [33, 100, 1000, 1024, 2048, 4096];
// Rows whose plans are swept over both down tile heights and band widths, and whose dispatch is read back.
const SWEEP_ROWS: [usize; 4] = [1, 33, 1000, 4096];
const REFERENCE_ROWS: [usize; 3] = [8, 40, 96];
// Reductions past mistralrs-quant's register-decode limit of 256, so its grouped gathers run the WMMA kernel.
const WIDE_HIDDEN: usize = 512;
const WIDE_INTER: usize = 512;
const WIDE_EXPERTS: usize = 12;
const WIDE_SEED: u64 = 0x6c6d_3500_2026_1111;
const REAL_WORLDS: [usize; 2] = [4, 8];
const REAL_ROWS: [usize; 3] = [1024, 2048, 4096];
const TIMING_LEGS: usize = 2;
const MIB: f64 = (1 << 20) as f64;

const fn rank(rank: usize, world_size: usize) -> Glm5NextTpRank {
    Glm5NextTpRank { rank, world_size }
}

/// A synthetic block's config and tensors, and the tensor-parallel positions it is checked at.
struct Synthetic {
    label: &'static str,
    cfg: Glm5NextConfig,
    tensors: HashMap<String, Tensor>,
    ranks: Vec<Glm5NextTpRank>,
}

impl Synthetic {
    /// Reductions of 256 and at most 128: the grouped gathers run mistralrs-quant's own m8n8k4 kernel. A quarter of
    /// the intermediate size leaves 32 columns a rank: one live warp of four and the narrow K stage.
    fn narrow() -> Result<Self> {
        let cfg = synthetic_config();
        Ok(Self {
            label: "k256",
            tensors: synthetic_tensors(&cfg)?,
            cfg,
            ranks: vec![rank(0, 1), rank(1, 2), rank(3, 4)],
        })
    }

    /// Gate and up reduce over 512 and so does down at one rank of one: the grouped gathers run the WMMA kernel.
    fn wide() -> Result<Self> {
        let mut cfg = synthetic_config();
        cfg.hidden_size = WIDE_HIDDEN;
        cfg.moe_intermediate_size = WIDE_INTER;
        cfg.n_routed_experts = WIDE_EXPERTS;
        Ok(Self {
            label: "k512",
            tensors: expert_tensors(&cfg, WIDE_SEED)?,
            cfg,
            ranks: vec![rank(0, 1), rank(1, 2)],
        })
    }

    fn all() -> Result<[Self; 2]> {
        Ok([Self::narrow()?, Self::wide()?])
    }

    fn block(&self, dev: &Device, tp: Glm5NextTpRank) -> Result<Glm5NextMoeNvfp4> {
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?);
        let vb = ShardedSafeTensors::wrap(self.tensors.clone(), DType::F16, dev.clone());
        Glm5NextMoeNvfp4::load_rank(vb, &self.cfg, &comm, &quant, tp)
    }

    fn inputs(&self, dev: &Device, rng: &mut Lcg, rows: usize, routing: Routing) -> Result<Inputs> {
        let topk = self.cfg.num_experts_per_tok;
        let ids = host_routes(rng, rows, topk, self.cfg.n_routed_experts, routing);
        Inputs::random(dev, ids, topk, self.cfg.hidden_size)
    }
}

/// Random NVFP4 experts, a router and a shared expert of `cfg`'s sizes, as `synthetic_tensors` makes its fixed ones.
fn expert_tensors(cfg: &Glm5NextConfig, seed: u64) -> Result<HashMap<String, Tensor>> {
    let (h, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    let mut rng = Lcg(seed);
    let mut tensors = HashMap::new();
    for e in 0..cfg.n_routed_experts {
        for (proj, rows, cols) in [
            (GATE_PROJ, inter, h),
            (UP_PROJ, inter, h),
            (DOWN_PROJ, h, inter),
        ] {
            let key = |name: &str| format!("experts.{e}.{proj}.{name}");
            let packed = (0..rows * cols / 2)
                .map(|_| rng.next() as u8)
                .collect::<Vec<_>>();
            let scales = (0..rows * cols / NVFP4_GROUP)
                .map(|_| {
                    F8E4M3::from_f32(SYNTH_SCALE_STEP * (1 + rng.next() % SYNTH_SCALE_STEPS) as f32)
                })
                .collect::<Vec<_>>();
            let global = SYNTH_GLOBAL_BASE + e as f32 * SYNTH_GLOBAL_STEP;
            tensors.insert(
                key("weight"),
                Tensor::from_vec(packed, (rows, cols / 2), &Device::Cpu)?,
            );
            tensors.insert(
                key("weight_scale"),
                Tensor::from_vec(scales, (rows, cols / NVFP4_GROUP), &Device::Cpu)?,
            );
            tensors.insert(key("weight_scale_2"), Tensor::new(global, &Device::Cpu)?);
            tensors.insert(key("input_scale"), Tensor::new(1f32, &Device::Cpu)?);
        }
    }
    insert_router_and_shared(&mut tensors, cfg)?;
    Ok(tensors)
}

/// Which experts the routes of a synthetic pass pick.
#[derive(Clone, Copy, Debug)]
enum Routing {
    Uniform,
    /// Slot 0 of every token is expert 0, so one expert takes a route of every row.
    OneTakesAll,
    /// Only the first `topk + 1` experts are routed, the rest stay empty.
    FewExperts,
}

const ROUTINGS: [Routing; 3] = [Routing::Uniform, Routing::OneTakesAll, Routing::FewExperts];

fn host_routes(
    rng: &mut Lcg,
    tokens: usize,
    topk: usize,
    experts: usize,
    routing: Routing,
) -> Vec<u32> {
    let pool = match routing {
        Routing::FewExperts => topk + 1,
        Routing::Uniform | Routing::OneTakesAll => experts,
    };
    let mut ids = Vec::with_capacity(tokens * topk);
    for _ in 0..tokens {
        let start = ids.len();
        if matches!(routing, Routing::OneTakesAll) {
            ids.push(0);
        }
        while ids.len() < start + topk {
            let e = rng.next() % pool as u32;
            if !ids[start..].contains(&e) {
                ids.push(e);
            }
        }
    }
    ids
}

/// One pass's inputs on the device, and its route ids on the host.
struct Inputs {
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    shared: Tensor,
    host_ids: Vec<u32>,
}

impl Inputs {
    fn random(dev: &Device, host_ids: Vec<u32>, topk: usize, hidden: usize) -> Result<Self> {
        let tokens = host_ids.len() / topk;
        let f16 = || -> Result<Tensor> {
            Tensor::randn(0f32, 1.0, (tokens, hidden), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(dev)
        };
        Ok(Self {
            x: f16()?,
            ids: Tensor::from_vec(host_ids.clone(), (tokens, topk), &Device::Cpu)?
                .to_device(dev)?,
            weights: Tensor::rand(0f32, 1.0, (tokens, topk), &Device::Cpu)?.to_device(dev)?,
            shared: f16()?,
            host_ids,
        })
    }

    /// `x` with the block's own routing and shared expert output.
    fn routed(moe: &Glm5NextMoeNvfp4, x: Tensor) -> Result<Self> {
        let (weights, ids) = moe.route(&x)?;
        Ok(Self {
            shared: moe.shared_experts.forward_partial(&x)?,
            host_ids: ids.flatten_all()?.to_vec1::<u32>()?,
            x,
            ids,
            weights,
        })
    }

    fn routes(&self) -> Glm5NextRoutes<'_> {
        Glm5NextRoutes {
            ids: &self.ids,
            weights: &self.weights,
        }
    }

    fn call<'a>(&'a self, experts: &'a Glm5NextNvfp4Experts) -> Glm5MoePrefill<'a> {
        Glm5MoePrefill {
            gate: &*experts.gate,
            up: &*experts.up,
            down: &*experts.down,
            x: &self.x,
            ids: &self.ids,
            weights: &self.weights,
            shared: &self.shared,
            swiglu_limit: experts.swiglu_limit,
            expert_base: experts.expert_base(),
            expert_stride: experts.expert_stride(),
        }
    }

    /// The fused pass over these inputs, its dispatch built.
    fn fused(
        &self,
        experts: &Glm5NextNvfp4Experts,
        plan: Option<&PrefillPlan>,
    ) -> Result<PrefillPass> {
        let pass =
            PrefillPass::new(&self.call(experts), plan)?.expect("the fused kernels take the shape");
        pass.dispatch()?;
        Ok(pass)
    }
}

/// The grouped path's activation `[tokens, topk, inter]`: two gathers and the clamped SwiGLU.
fn grouped_act(experts: &Glm5NextNvfp4Experts, inputs: &Inputs) -> Result<Tensor> {
    let x_routes = inputs.x.unsqueeze(1)?;
    clamped_swiglu(
        &experts.gate.gather_forward(&x_routes, &inputs.ids)?,
        &experts.up.gather_forward(&x_routes, &inputs.ids)?,
        experts.swiglu_limit,
    )
}

/// The grouped path's output from a given activation: the down gather and the route sum with the shared expert.
fn grouped_down(experts: &Glm5NextNvfp4Experts, inputs: &Inputs, act: &Tensor) -> Result<Tensor> {
    let ys = experts.down.gather_forward(act, &inputs.ids)?;
    Ok(route_sum(&ys, &inputs.weights, &inputs.shared)?.expect("the f16 route sum runs on SM70"))
}

/// Elements whose f16 values differ, and the largest difference among them.
fn mismatch(got: &Tensor, want: &Tensor) -> Result<(usize, f32)> {
    let (got, want) = (bits(got)?, bits(want)?);
    assert_eq!(got.len(), want.len(), "element counts");
    let mut worst = 0f32;
    let mut count = 0;
    for (g, w) in got.iter().zip(&want) {
        if g != w {
            count += 1;
            worst = worst.max((f32::from_bits(*g) - f32::from_bits(*w)).abs());
        }
    }
    Ok((count, worst))
}

fn assert_same(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
    let (count, worst) = mismatch(got, want)?;
    assert_eq!(
        count,
        0,
        "{what}: {count} of {} elements differ, by up to {worst:e}",
        got.elem_count()
    );
    Ok(())
}

fn assert_close(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
    let d = diff(
        &got.to_device(&Device::Cpu)?,
        &want.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
    )?;
    assert!(d.rel_rms < REL_RMS_TOL, "{what}: rel_rms {}", d.rel_rms);
    assert!(
        d.max_abs < MAX_ABS_TOL * d.max_ref.max(1.0),
        "{what}: max_abs {} vs max |ref| {}",
        d.max_abs,
        d.max_ref
    );
    Ok(())
}

/// Fused against grouped for one pass past the decode route count: bit-exact sorted activation, and down plus whole pass
/// within half2 atomic accumulation tolerance.
fn assert_fused_is_grouped(
    experts: &Glm5NextNvfp4Experts,
    inputs: &Inputs,
    label: &str,
) -> Result<()> {
    assert!(inputs.host_ids.len() > DECODE_MAX_ROUTES, "{label}");
    let grouped = experts.clone().with_prefill(MoePrefill::Grouped);
    let fused = experts.clone().with_prefill(MoePrefill::Fused);
    let pass = inputs.fused(experts, None)?;
    let want_act = grouped_act(experts, inputs)?;
    let want_sorted_act = want_act.flatten(0, 1)?.index_select(&pass.sorted, 0)?;
    assert_same(
        &pass.gate_up()?,
        &want_sorted_act,
        &format!("{label}: activation"),
    )?;
    let want_out = grouped_down(experts, inputs, &want_act)?;
    assert_close(
        &pass.down(&want_sorted_act)?,
        &want_out,
        &format!("{label}: down and route sum"),
    )?;
    assert_close(
        &fused.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared)?,
        &grouped.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared)?,
        &format!("{label}: whole pass"),
    )
}

#[test]
fn fused_prefill_matches_grouped_bit_for_bit() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    let mut rng = Lcg(SYNTH_SEED);
    for synth in Synthetic::all()? {
        for &tp in &synth.ranks {
            let moe = synth.block(&dev, tp)?;
            for rows in GROUPED_ROWS {
                for routing in ROUTINGS {
                    let inputs = synth.inputs(&dev, &mut rng, rows, routing)?;
                    let label = format!(
                        "{} TP{} r{} rows={rows} {routing:?}",
                        synth.label, tp.world_size, tp.rank
                    );
                    assert_fused_is_grouped(&moe.experts, &inputs, &label)?;
                }
            }
            println!(
                "[glm5-nv] synthetic {} TP{} r{}: fused == grouped for rows {GROUPED_ROWS:?}",
                synth.label, tp.world_size, tp.rank
            );
        }
    }
    Ok(())
}

// The tile heights and the band width only schedule the work: every plan gives the default plan's bits.
#[test]
fn fused_prefill_is_the_same_under_every_plan() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    let mut rng = Lcg(SYNTH_SEED);
    for synth in Synthetic::all()? {
        let moe = synth.block(&dev, synth.ranks[0])?;
        for rows in SWEEP_ROWS {
            let inputs = synth.inputs(&dev, &mut rng, rows, Routing::OneTakesAll)?;
            let call = inputs.call(&moe.experts);
            let shape = inputs.fused(&moe.experts, None)?.shape;
            let want = moe_prefill_with(&call, None)?.expect("fused pass");
            for gate_up in [DownBlockRows::Small, DownBlockRows::Large] {
                for down in [DownBlockRows::Small, DownBlockRows::Large] {
                    for band_blocks in [1, column_blocks(shape.hidden)] {
                        let plan = PrefillPlan::new(&shape)
                            .with_gate_up_block_rows(gate_up)
                            .with_down_block_rows(down)
                            .with_band_blocks(band_blocks);
                        let got = moe_prefill_with(&call, Some(&plan))?.expect("fused pass");
                        let label = format!(
                            "{} rows={rows} gate/up {gate_up} down {down}, {band_blocks} blocks a band",
                            synth.label
                        );
                        assert_close(&got, &want, &label)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn fused_prefill_matches_dequant_reference() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    for synth in Synthetic::all()? {
        let raw = ShardedSafeTensors::wrap(synth.tensors.clone(), DType::F32, Device::Cpu);
        for &tp in &synth.ranks {
            let moe = synth.block(&dev, tp)?;
            let mut reference = Reference::new(&raw, &synth.cfg, tp)?;
            for rows in REFERENCE_ROWS {
                let x = Tensor::randn(0f32, 1.0, (rows, synth.cfg.hidden_size), &Device::Cpu)?
                    .to_dtype(DType::F16)?;
                let inputs = Inputs::routed(&moe, x.to_device(&dev)?)?;
                let got = moe_prefill_with(&inputs.call(&moe.experts), None)?.expect("fused pass");
                let want = reference.forward(
                    &x.to_dtype(DType::F32)?,
                    &inputs.ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?,
                    &inputs.weights.to_device(&Device::Cpu)?.to_vec2::<f32>()?,
                )?;
                let d = diff(&got.to_device(&Device::Cpu)?, &want)?;
                println!(
                    "[glm5-nv] synthetic {} TP{} r{} rows={rows}: fused prefill rel_rms {:.2e} max_abs {:.3e} (max |ref| {:.3})",
                    synth.label, tp.world_size, tp.rank, d.rel_rms, d.max_abs, d.max_ref
                );
                assert!(
                    d.rel_rms < REL_RMS_TOL,
                    "rows={rows}: rel_rms {}",
                    d.rel_rms
                );
                assert!(
                    d.max_abs < MAX_ABS_TOL * d.max_ref.max(1.0),
                    "rows={rows}: max_abs {} vs max |ref| {}",
                    d.max_abs,
                    d.max_ref
                );
            }
        }
    }
    Ok(())
}

#[test]
fn prefill_dispatch_matches_the_host_dispatch() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    let synth = Synthetic::narrow()?;
    let experts = synth.cfg.n_routed_experts;
    let tables = DispatchTables::new(experts);
    let mut rng = Lcg(SYNTH_SEED);
    let moe = synth.block(&dev, synth.ranks[0])?;
    for rows in SWEEP_ROWS {
        for routing in ROUTINGS {
            let inputs = synth.inputs(&dev, &mut rng, rows, routing)?;
            let shape = inputs.fused(&moe.experts, None)?.shape;
            let want = host_dispatch(&inputs.host_ids, experts);
            for (gate_up, down) in [
                (DownBlockRows::Small, DownBlockRows::Small),
                (DownBlockRows::Small, DownBlockRows::Large),
                (DownBlockRows::Large, DownBlockRows::Small),
                (DownBlockRows::Large, DownBlockRows::Large),
            ] {
                let plan = PrefillPlan::new(&shape)
                    .with_gate_up_block_rows(gate_up)
                    .with_down_block_rows(down);
                let pass = inputs.fused(&moe.experts, Some(&plan))?;
                let table = |first: usize| -> Result<Vec<u32>> {
                    pass.tables.narrow(0, first, experts + 1)?.to_vec1::<u32>()
                };
                let label = format!("rows={rows} {routing:?} gate/up {gate_up} down {down}");
                assert_eq!(table(tables.bounds)?, want.bounds, "{label}: bounds");
                let check_lpt_tiles = |got: &[u32], block_rows: usize, kind: &str| {
                    let want_seq = tile_offsets(&want.bounds, block_rows);
                    let total = want_seq[experts] as usize;
                    assert_eq!(got[experts] as usize, total, "{label}: {kind} total tiles");
                    let mut covered = vec![false; total];
                    let mut order: Vec<(usize, u32)> = (0..experts)
                        .map(|e| (e, want.bounds[e + 1] - want.bounds[e]))
                        .collect();
                    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut cursor = 0usize;
                    for (e, cnt) in order {
                        let tiles = (cnt as usize).div_ceil(block_rows);
                        assert_eq!(
                            got[e] as usize, cursor,
                            "{label}: {kind} LPT offset for expert {e} (count={cnt})"
                        );
                        for slot in &mut covered[cursor..cursor + tiles] {
                            assert!(!std::mem::replace(slot, true));
                        }
                        cursor += tiles;
                    }
                    assert_eq!(cursor, total);
                    assert!(covered.into_iter().all(|c| c));
                };
                check_lpt_tiles(&table(tables.gate_up_tiles)?, gate_up.rows(), "gate/up");
                check_lpt_tiles(&table(tables.down_tiles)?, down.rows(), "down");
                // The device scatters with atomics, so an expert's routes come in any order.
                let mut sorted = pass.sorted.to_vec1::<u32>()?;
                for pair in want.bounds.windows(2) {
                    sorted[pair[0] as usize..pair[1] as usize].sort_unstable();
                }
                assert_eq!(sorted, want.sorted, "{label}: routes of each expert");
            }
        }
    }
    Ok(())
}

/// The fastest of `TIMING_LEGS` alternating timings of each closure, in microseconds.
fn alternate_us(
    dev: &Device,
    mut a: impl FnMut() -> Result<Tensor>,
    mut b: impl FnMut() -> Result<Tensor>,
) -> Result<(f64, f64)> {
    let (mut a_us, mut b_us) = (f64::MAX, f64::MAX);
    for _ in 0..TIMING_LEGS {
        a_us = a_us.min(time_us(dev, &mut a)?);
        b_us = b_us.min(time_us(dev, &mut b)?);
    }
    Ok((a_us, b_us))
}

// Real layer 3 at one rank of TP4 and TP8 with prefill-sized passes and its own routing: fused against grouped stage by
// stage and end to end, then the time of each.
#[test]
#[ignore]
fn real_layer3_fused_prefill_vs_grouped() -> anyhow::Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    let Some((ckpt, hf)) = real_checkpoint()? else {
        return Ok(());
    };
    let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{REAL_LAYER}.mlp.")]);
    if let Some(missing) = files.iter().find(|f| !complete(f)) {
        eprintln!("skipping: {} is not complete yet", missing.display());
        return Ok(());
    }
    let quant = hf
        .quantization
        .clone()
        .expect("ModelOpt quantization config");
    let vb = ckpt
        .var_builder_from(&files, &hf.model, DType::F16, &dev)?
        .pp(format!("model.layers.{REAL_LAYER}.mlp"));
    let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
    let (h, experts) = (hf.model.hidden_size, hf.model.n_routed_experts);
    let mut differing = 0;
    for world_size in REAL_WORLDS {
        let moe =
            Glm5NextMoeNvfp4::load_rank(vb.clone(), &hf.model, &comm, &quant, rank(0, world_size))?;
        let grouped = moe.experts.clone().with_prefill(MoePrefill::Grouped);
        let fused = moe.experts.clone().with_prefill(MoePrefill::Fused);
        for rows in REAL_ROWS {
            let x = Tensor::randn(0f32, 1.0, (rows, h), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(&dev)?;
            let inputs = Inputs::routed(&moe, x)?;
            let pass = inputs.fused(&fused, None)?;
            let bounds = host_dispatch(&inputs.host_ids, experts).bounds;
            let routes = inputs.host_ids.len() as f64;
            let label = format!("layer3 TP{world_size} r0 rows={rows}");
            println!(
                "[glm5-nv] {label}: gate/up {} down {} rows, bands of {} columns; rows run per routed row {:.3} (whole 64-row tiles {:.3}); pass bytes {:.1} MiB fused, {:.1} MiB grouped",
                pass.plan.gate_up_block_rows,
                pass.plan.down_block_rows,
                pass.plan.band_cols(),
                executed_rows(&bounds, pass.plan.gate_up_block_rows.rows()) as f64 / routes,
                padded_rows(&bounds, DOWN_BLOCK_ROWS_LARGE) as f64 / routes,
                fused_pass_bytes(&pass.shape, &pass.plan) as f64 / MIB,
                grouped_pass_bytes(&pass.shape) as f64 / MIB
            );
            let want_act = grouped_act(&grouped, &inputs)?;
            let want_sorted_act = want_act.flatten(0, 1)?.index_select(&pass.sorted, 0)?;
            let act = mismatch(&pass.gate_up()?, &want_sorted_act)?;
            let want_out = grouped_down(&grouped, &inputs, &want_act)?;
            let got_down = pass.down(&want_sorted_act)?;
            let got_whole = fused.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared)?;
            let want_whole = grouped.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared)?;
            assert_close(&got_down, &want_out, &format!("{label}: down"))?;
            assert_close(&got_whole, &want_whole, &format!("{label}: whole"))?;
            let down = mismatch(&got_down, &want_out)?;
            let whole = mismatch(&got_whole, &want_whole)?;
            println!(
                "[glm5-nv] {label}: elements that differ from grouped (largest difference): activation {} ({:e}), down and route sum {} ({:e}), whole pass {} ({:e})",
                act.0, act.1, down.0, down.1, whole.0, whole.1
            );
            differing += act.0;
            let (grouped_us, fused_us) = alternate_us(
                &dev,
                || grouped.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared),
                || fused.forward_grouped(&inputs.x, inputs.routes(), &inputs.shared),
            )?;
            let (grouped_act_us, fused_act_us) =
                alternate_us(&dev, || grouped_act(&grouped, &inputs), || pass.gate_up())?;
            let (grouped_down_us, fused_down_us) = alternate_us(
                &dev,
                || grouped_down(&grouped, &inputs, &want_act),
                || pass.down(&want_sorted_act),
            )?;
            println!(
                "[glm5-nv] {label}: whole pass grouped {grouped_us:.0} us, fused {fused_us:.0} us ({:.2}x); gate/up with SwiGLU {grouped_act_us:.0} -> {fused_act_us:.0} us; down with route sum {grouped_down_us:.0} -> {fused_down_us:.0} us (the grouped stages each build their dispatches, the fused ones reuse one)",
                grouped_us / fused_us
            );
        }
    }
    assert_eq!(
        differing, 0,
        "fused and grouped differ; see the counts above"
    );
    Ok(())
}
