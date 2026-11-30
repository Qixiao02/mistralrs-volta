//! Load-time measurements over the real HF checkpoint: one tensor-parallel rank's slice of a few layers on one GPU, step by
//! step, through the reference path and through the direct loader. Ignored by default, since they need the checkpoint and a
//! free card: `--ignored --nocapture` runs them.

use std::{path::Path, sync::Arc};

use candle_core::{DType, Device};
use mistralrs_quant::{Comm, Id};

use super::{
    direct_load::Glm5NextDirectLoader,
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX},
    layer::{Glm5NextDecoderLayer, Glm5NextRoutedExperts},
    load_stats::LoadMark,
    moe_nvfp4::Glm5NextTpRank,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const BENCH_WORLD: usize = 4;
const BENCH_RANK: usize = 1;
// Dense KDA with the dense MLP, the first MLA MoE layer, then two KDA MoE layers.
const BENCH_LAYERS: [usize; 4] = [0, 3, 4, 5];
const MODULE_LAYERS_PREFIX: &str = "model.layers";

#[derive(Clone, Copy, Debug)]
enum BenchPath {
    Reference,
    /// Dense linears from the direct loader, routed experts through the reference path.
    DenseOnly,
    /// Routed experts from the direct loader, dense linears through the reference path.
    ExpertsOnly,
    Direct,
}

// Loads each bench layer as rank `BENCH_RANK` of `BENCH_WORLD` and prints the step report of every layer and of the sum.
fn bench(path: BenchPath) -> anyhow::Result<()> {
    let dir = Path::new(HF_DIR);
    if !dir.join(HF_INDEX_FILE).exists() {
        eprintln!("skipping: no checkpoint at {HF_DIR}");
        return Ok(());
    }
    mistralrs_quant::v100_set_enabled(true);
    let ckpt = Glm5NextHfCheckpoint::open(dir)?;
    let hf = ckpt.config()?;
    let cfg = &hf.model;
    let prefixes: Vec<String> = BENCH_LAYERS
        .iter()
        .map(|layer| format!("{HF_LAYERS_PREFIX}{layer}."))
        .collect();
    let prefix_refs: Vec<&str> = prefixes.iter().map(String::as_str).collect();
    let files = ckpt.files_with_prefixes(&prefix_refs);
    let dev = Device::new_cuda(0)?;
    let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
    let quant = hf.quantization.clone().expect("ModelOpt config");
    let open = LoadMark::now();
    let (vb, experts) = match path {
        BenchPath::Reference => (
            ckpt.var_builder_from(&files, cfg, DType::F16, &dev)?,
            Glm5NextRoutedExperts::ModelOptNvfp4(quant),
        ),
        BenchPath::DenseOnly => (
            ckpt.direct_var_builder_from(&files, cfg, DType::F16, &dev)?
                .0,
            Glm5NextRoutedExperts::ModelOptNvfp4(quant),
        ),
        BenchPath::ExpertsOnly => {
            let loader = Arc::new(Glm5NextDirectLoader::open(&files, cfg, DType::F16, &dev)?);
            (
                ckpt.var_builder_from(&files, cfg, DType::F16, &dev)?,
                Glm5NextRoutedExperts::ModelOptNvfp4Direct { quant, loader },
            )
        }
        BenchPath::Direct => {
            let (vb, loader) = ckpt.direct_var_builder_from(&files, cfg, DType::F16, &dev)?;
            (
                vb,
                Glm5NextRoutedExperts::ModelOptNvfp4Direct { quant, loader },
            )
        }
    };
    println!("[glm5-load] {path:?}: opened the shards: {}", open.report());
    let tp = Glm5NextTpRank {
        rank: BENCH_RANK,
        world_size: BENCH_WORLD,
    };
    let total = LoadMark::now();
    let mut layers = Vec::new();
    for layer in BENCH_LAYERS {
        let mark = LoadMark::now();
        layers.push(Glm5NextDecoderLayer::load_rank_with_experts(
            vb.pp(MODULE_LAYERS_PREFIX).pp(layer),
            cfg,
            layer,
            &comm,
            &experts,
            tp,
        )?);
        let host = mark.report();
        dev.synchronize()?;
        println!(
            "[glm5-load] {path:?} layer {layer} rank {BENCH_RANK}/{BENCH_WORLD}: host {host}\n[glm5-load] {path:?} layer {layer} synced: {}",
            mark.report()
        );
    }
    println!(
        "[glm5-load] {path:?} all {} layers: {}",
        layers.len(),
        total.report()
    );
    Ok(())
}

#[test]
#[ignore = "needs the checkpoint and a free GPU"]
fn load_breakdown_reference() -> anyhow::Result<()> {
    bench(BenchPath::Reference)
}

#[test]
#[ignore = "needs the checkpoint and a free GPU"]
fn load_breakdown_direct() -> anyhow::Result<()> {
    bench(BenchPath::Direct)
}

#[test]
#[ignore = "needs the checkpoint and a free GPU"]
fn load_breakdown_dense_only() -> anyhow::Result<()> {
    bench(BenchPath::DenseOnly)
}

#[test]
#[ignore = "needs the checkpoint and a free GPU"]
fn load_breakdown_experts_only() -> anyhow::Result<()> {
    bench(BenchPath::ExpertsOnly)
}
