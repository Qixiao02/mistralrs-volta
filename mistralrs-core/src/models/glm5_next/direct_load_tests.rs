//! The direct loader against the reference path: the device bf16 -> f16 cast against the host conversion for every bf16
//! value, and every dense linear of a few real layers cut every way a rank can hold it. Needs a card, and the second test the
//! checkpoint too; the expert stacks are compared in `moe_nvfp4`.

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use mistralrs_quant::Shard;

use super::{
    hf_weights::{
        module_tensors, Glm5NextHfCheckpoint, HfTransform, HF_INDEX_FILE, HF_LAYERS_PREFIX,
    },
    kda::load_linear_with_shard,
    shard_reader::{ShardDtype, ShardReader},
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
// Dense KDA with the dense MLP, the first MLA MoE layer, a KDA MoE layer.
const DENSE_LAYERS: [usize; 3] = [0, 3, 4];
const WORLD: usize = 4;
const RANKS: [usize; 2] = [0, WORLD - 1];
const WEIGHT_SUFFIX: &str = ".weight";

fn f16_bits(t: &Tensor) -> anyhow::Result<Vec<u16>> {
    Ok(t.flatten_all()?
        .to_device(&Device::Cpu)?
        .to_vec1::<half::f16>()?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

#[test]
#[ignore = "needs a GPU"]
fn device_bf16_casts_equal_the_host_conversions_for_every_value() -> anyhow::Result<()> {
    let dev = Device::new_cuda(0)?;
    let all: Vec<half::bf16> = (0..=u16::MAX).map(half::bf16::from_bits).collect();
    let on_device = Tensor::from_vec(all.clone(), all.len(), &dev)?;
    let f16s = on_device.to_dtype(DType::F16)?.to_device(&Device::Cpu)?;
    let f32s = on_device.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let (f16s, f32s) = (f16s.to_vec1::<half::f16>()?, f32s.to_vec1::<f32>()?);
    let mut nan_payloads_differ = 0usize;
    for (i, value) in all.iter().enumerate() {
        let (want16, want32) = (half::f16::from_f32(value.to_f32()), value.to_f32());
        if value.is_nan() {
            assert!(f16s[i].is_nan() && f32s[i].is_nan(), "bf16 {i:#06x}");
            nan_payloads_differ += usize::from(f16s[i].to_bits() != want16.to_bits());
        } else {
            assert_eq!(f16s[i].to_bits(), want16.to_bits(), "bf16 {i:#06x} to f16");
            assert_eq!(f32s[i].to_bits(), want32.to_bits(), "bf16 {i:#06x} to f32");
        }
    }
    println!(
        "[glm5-load] all {} bf16 patterns convert alike; {nan_payloads_differ} NaN patterns differ in payload",
        all.len()
    );
    Ok(())
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn direct_dense_linears_equal_the_reference_for_every_cut() -> anyhow::Result<()> {
    let dir = Path::new(HF_DIR);
    if !dir.join(HF_INDEX_FILE).exists() {
        eprintln!("skipping: no checkpoint at {HF_DIR}");
        return Ok(());
    }
    mistralrs_quant::v100_set_enabled(true);
    let ckpt = Glm5NextHfCheckpoint::open(dir)?;
    let hf = ckpt.config()?;
    let cfg = &hf.model;
    let prefixes: Vec<String> = DENSE_LAYERS
        .iter()
        .map(|layer| format!("{HF_LAYERS_PREFIX}{layer}."))
        .collect();
    let prefix_refs: Vec<&str> = prefixes.iter().map(String::as_str).collect();
    let files = ckpt.files_with_prefixes(&prefix_refs);
    let dev = Device::new_cuda(0)?;
    let reference = ckpt.var_builder_from(&files, cfg, DType::F16, &dev)?;
    let (direct, _loader) = ckpt.direct_var_builder_from(&files, cfg, DType::F16, &dev)?;

    let reader = ShardReader::open(&files)?;
    let mut linears: Vec<(String, usize, usize)> = Vec::new();
    for name in reader.names() {
        let Some(loc) = reader.get(name) else {
            continue;
        };
        if loc.dtype != ShardDtype::Bf16 || loc.shape.len() != 2 {
            continue;
        }
        for (module, transform) in module_tensors(name, cfg) {
            let Some(key) = module.strip_suffix(WEIGHT_SUFFIX) else {
                continue;
            };
            if transform == HfTransform::Plain
                && DENSE_LAYERS
                    .iter()
                    .any(|l| key.starts_with(&format!("model.layers.{l}.")))
            {
                linears.push((key.to_string(), loc.shape[0], loc.shape[1]));
            }
        }
    }
    linears.sort();
    assert!(
        !linears.is_empty(),
        "no dense linears found in the bench layers"
    );

    let mut compared = 0usize;
    for (key, rows, cols) in &linears {
        let mut shards = vec![Shard::default()];
        for rank in RANKS {
            for (dim, size) in [(0, *rows), (1, *cols)] {
                if size % WORLD == 0 {
                    shards.push(Shard::Simple {
                        dim,
                        rank,
                        world_size: WORLD,
                    });
                }
            }
        }
        for shard in shards {
            let want = load_linear_with_shard(*cols, *rows, shard, reference.pp(key))?;
            let got = load_linear_with_shard(*cols, *rows, shard, direct.pp(key))?;
            let (want, _) = want.unquant_weight_bias().expect("dense reference");
            let (got, _) = got.unquant_weight_bias().expect("dense direct");
            assert_eq!(got.dims(), want.dims(), "{key} {shard:?}");
            assert_eq!(got.dtype(), want.dtype(), "{key} {shard:?}");
            assert!(
                f16_bits(&got)? == f16_bits(&want)?,
                "{key} {shard:?} differs"
            );
            compared += 1;
        }
    }
    println!(
        "[glm5-load] {} dense linears, {compared} cuts: direct equals reference bit for bit",
        linears.len()
    );
    Ok(())
}
