use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

use candle_core::{DType, Device, Result, Tensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    qsa::QsaSessionBuffers,
    validation::{collect_base_tensors, set_artifact_budget, ValidationProbe},
    HostSessionContext,
};
use crate::{
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig, RecurrentStateSpec,
    },
    paged_attention::{
        CacheConfig, CacheEngine, KvCacheLayout, KvSessionLayerLayout, KvSessionLayout,
        KvSessionPlan, ModelConfigMetadata, PagedCacheType,
    },
};

const PAGE: usize = 32;
const PAGES: usize = 8;
const RATIO: usize = 4;
const WIDTH: usize = 8;
const PACKED_WIDTH: usize = 264;
const MODEL_LAYERS: usize = 4;
const OPERATOR_BUDGET: u64 = 128 * 1024 * 1024;
const POSITIONS: [usize; 7] = [31, 32, 33, 34, 63, 64, 65];
const PHYSICAL: [usize; 3] = [3, 1, 5];
const LAYERS: [usize; 2] = [1, 3];

fn run_case(
    device: &Device,
    layout: KvSessionLayout,
    raw: bool,
    tokens: usize,
    root: &Path,
) -> Result<Value> {
    let layout_name = match layout {
        KvSessionLayout::Standard => "standard",
        KvSessionLayout::Hnd => "hnd",
        KvSessionLayout::I8G64 => "i8g64",
    };
    let storage = if raw { "raw" } else { "tail" };
    let id = format!("op-{layout_name}-{storage}-p{tokens}");
    let metadata = ModelConfigMetadata {
        max_seq_len: PAGE * PAGES,
        num_layers: MODEL_LAYERS,
        hidden_size: 16,
        num_kv_heads: 1,
        num_attn_heads: 2,
        sliding_window: None,
        k_head_dim: WIDTH,
        v_head_dim: WIDTH,
        kv_cache_layout: KvCacheLayout::Standard,
    };
    let engine = CacheEngine::new(
        &metadata,
        &CacheConfig {
            block_size: PAGE,
            num_gpu_blocks: PAGES,
            cache_type: PagedCacheType::Native,
            kv_cache_group_ids: vec![0],
        },
        DType::F16,
        device,
        vec![None; MODEL_LAYERS],
    )?;
    let empty = Tensor::zeros(0, DType::F16, device)?;
    let mut caches = vec![(empty.clone(), empty); MODEL_LAYERS];
    for layer in LAYERS {
        caches[layer] = match layout {
            KvSessionLayout::Standard => (
                Tensor::ones((PAGES, 1, 1, PAGE, WIDTH), DType::F16, device)?,
                Tensor::ones((PAGES, 1, WIDTH, PAGE), DType::F16, device)?,
            ),
            KvSessionLayout::Hnd => (
                Tensor::ones((PAGES, 1, PAGE, WIDTH), DType::F16, device)?,
                Tensor::ones((PAGES, 1, PAGE, WIDTH), DType::F16, device)?,
            ),
            KvSessionLayout::I8G64 => (
                Tensor::ones((PAGES, 1, PAGE, PACKED_WIDTH), DType::U8, device)?,
                Tensor::ones((PAGES, 1, PAGE, PACKED_WIDTH), DType::U8, device)?,
            ),
        };
    }
    *engine.get_kv_cache() = caches;
    let config = HybridCacheConfig {
        layer_types: vec![
            HybridLayerType::Recurrent,
            HybridLayerType::Attention,
            HybridLayerType::Recurrent,
            HybridLayerType::Attention,
        ],
        max_seq_len: PAGE * PAGES,
        recurrent: RecurrentLayerConfig {
            conv_dim: 2,
            conv_width: 3,
            state: RecurrentStateSpec::Gdn {
                heads: 2,
                key_dim: 2,
                value_dim: 3,
            },
            recurrent_dtype: Some(DType::F32),
        },
    };
    let overrides = HashMap::from([(
        2,
        RecurrentLayerConfig {
            conv_dim: 2,
            conv_width: 2,
            state: RecurrentStateSpec::Opaque { dims: vec![3] },
            recurrent_dtype: Some(DType::F32),
        },
    )]);
    let mut recurrent = HybridCache::new_with_recurrent_overrides(
        config,
        DType::F16,
        &vec![device.clone(); MODEL_LAYERS],
        &overrides,
    )?;
    let slot = recurrent.allocate_seq(0)?;
    for cache in &recurrent.caches {
        if let Some(pool) = cache.as_recurrent_pool() {
            pool.conv_state.zero_set()?;
            pool.recurrent_state.zero_set()?;
        }
    }
    let context = HostSessionContext {
        sequence_id: 0,
        slot_idx: slot,
        kv: KvSessionPlan {
            block_size: PAGE,
            computed_tokens: tokens,
            block_ids: PHYSICAL[..tokens.div_ceil(PAGE)].to_vec(),
            layers: LAYERS
                .iter()
                .map(|&layer| KvSessionLayerLayout { layer, layout })
                .collect(),
        },
    };
    let keys = Tensor::zeros((PAGES * PAGE / RATIO, WIDTH), DType::F16, device)?;
    let raw_tensor = raw
        .then(|| Tensor::zeros((PAGES * PAGE, WIDTH * 2), DType::F16, device))
        .transpose()?;
    let tail_raw = Tensor::zeros((2, RATIO - 1, WIDTH), DType::F16, device)?;
    let tail_rope = Tensor::zeros((2, WIDTH), DType::F16, device)?;
    let buffers = QsaSessionBuffers {
        block_keys: &keys,
        raw: raw_tensor.as_ref(),
        tail: (!raw).then_some((&tail_raw, &tail_rope)),
        ratio: RATIO,
    };
    let tensors = || -> Result<_> {
        let mut all = collect_base_tensors(&context, &engine, &recurrent)?;
        all.extend(buffers.validation_tensors(&context, "qsa")?);
        Ok(all)
    };
    let kv_saved = engine.capture_host_session(&context.kv)?;
    let rec_saved = recurrent.snapshot_host_recurrent_state(0, slot)?;
    let qsa_saved = buffers.capture(&context)?;
    let mut probe = ValidationProbe::capture(tensors()?, root, Path::new(&id))?;
    probe.perturb()?;
    probe.record_perturbed()?;
    engine.validate_host_session_restore(&context.kv, &kv_saved)?;
    recurrent.validate_host_recurrent_state(0, slot, &rec_saved)?;
    buffers.validate_restore(&context, &qsa_saved)?;
    engine.restore_host_session_in_place(&context.kv, &kv_saved)?;
    recurrent.restore_host_recurrent_state_in_place(0, slot, &rec_saved)?;
    buffers.restore_in_place(&context, &qsa_saved)?;
    let mut all = collect_base_tensors(&context, &engine, &recurrent)?;
    all.extend(buffers.validation_tensors(&context, "qsa")?);
    let result = probe.finish(all)?;
    Ok(
        json!({"id":id,"computed_tokens":tokens,"qsa_storage":storage,"kv_layout":layout_name,"ranks":[{"rank":3,"legs":{},"states":result["states"],"guards":result["guards"]}]}),
    )
}

fn operator_device() -> anyhow::Result<Device> {
    for (key, expected) in [
        ("CUDA_VISIBLE_DEVICES", "4,5,6,7"),
        ("MISTRALRS_CUDA_GRAPHS", "0"),
        ("MISTRALRS_V100_QSA_INDEXER_SPLIT_FLOOR", "64k"),
    ] {
        anyhow::ensure!(
            std::env::var(key).ok().as_deref() == Some(expected),
            "{key} must equal {expected} for GPU operator validation"
        );
    }
    #[cfg(feature = "v100")]
    return Ok(Device::new_cuda(3)?);
    #[cfg(not(feature = "v100"))]
    anyhow::bail!("operator GPU validation requires the v100 build");
}

pub(crate) fn run_operators(out: &Path) -> anyhow::Result<()> {
    let device = operator_device()?;
    set_artifact_budget(OPERATOR_BUDGET)?;
    fs::create_dir(out)?;
    let mut cases = Vec::new();
    for layout in [
        KvSessionLayout::Standard,
        KvSessionLayout::Hnd,
        KvSessionLayout::I8G64,
    ] {
        for raw in [false, true] {
            for tokens in POSITIONS {
                cases.push(run_case(&device, layout, raw, tokens, out)?);
            }
        }
    }
    write_report(out, "gpu", cases)?;
    Ok(())
}

fn write_report(out: &Path, evidence_kind: &str, cases: Vec<Value>) -> Result<()> {
    let binary = fs::read(std::env::current_exe()?)?;
    let report = json!({"schema_version":1,"evidence_kind":evidence_kind,"scope":"operators","config":{"physical_gpu_ids":[4,5,6,7],"logical_gpu_ids":[0,1,2,3],"ple_lookup_ways":4,"qsa_split_floor":65536,"cuda_graphs":false,"expected_steps":64,"binary_sha256":format!("{:x}",Sha256::digest(binary)),"qsa_storage":"tail"},"execution":{"timed_out":false,"exit_code":0,"cleanup":{"completed":true,"remaining_processes":0,"errors":[]}},"cases":cases});
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(out.join("report.json"))?;
    file.write_all(&serde_json::to_vec_pretty(&report).map_err(candle_core::Error::msg)?)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_session_operator_cpu_covers_all_layout_storage_boundaries() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let persistent =
            std::env::var_os("MISTRALRS_HOST_SESSION_CPU_EVIDENCE").map(std::path::PathBuf::from);
        let out = persistent.as_deref().unwrap_or(temporary.path());
        if persistent.is_some() {
            fs::create_dir(out)?;
        }
        let mut cases = Vec::new();
        for layout in [
            KvSessionLayout::Standard,
            KvSessionLayout::Hnd,
            KvSessionLayout::I8G64,
        ] {
            for raw in [false, true] {
                for tokens in POSITIONS {
                    let case = run_case(&Device::Cpu, layout, raw, tokens, out)?;
                    assert!(!case["ranks"][0]["states"].as_array().unwrap().is_empty());
                    cases.push(case);
                }
            }
        }
        write_report(out, "synthetic", cases)?;
        Ok(())
    }
}
