use candle_core::Device;

use super::*;
use crate::models::deepseek41::route::{route, RouteSettings};

const TOKENS: usize = 5;
const WEIGHT_TOLERANCE: f32 = 1e-5;
const WEIGHT_FLOOR: f32 = 1e-4;

fn random(count: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn stable_router_preserves_logits_across_sp_row_counts() -> Result<()> {
    const HIDDEN: usize = 5120;
    const ROWS: usize = 768;
    let device = Device::new_cuda(0)?;
    let mut seed = 12;
    let input = Tensor::from_vec(
        random(ROWS * HIDDEN, &mut seed, 1.0),
        (ROWS, HIDDEN),
        &device,
    )?
    .to_dtype(DType::F16)?;
    let router = Tensor::from_vec(
        random(ROUTE_EXPERTS * HIDDEN, &mut seed, 1.0),
        (ROUTE_EXPERTS, HIDDEN),
        &device,
    )?
    .to_dtype(DType::BF16)?;
    let expected = stable_router_logits(&input, &router)?;
    let bits = |x: Tensor| -> Result<Vec<u32>> {
        Ok(x.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    for (start, rows) in [(0, 512), (0, 259), (64, 512)] {
        let actual = stable_router_logits(&input.narrow(0, start, rows)?, &router)?;
        assert_eq!(actual.dims(), &[rows, ROUTE_EXPERTS]);
        assert!(
            bits(actual)? == bits(expected.narrow(0, start, rows)?)?,
            "start={start} rows={rows}"
        );
    }
    Ok(())
}

#[test]
fn the_device_route_matches_the_host_route() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let mut seed = 9;
    let logits = random(TOKENS * ROUTE_EXPERTS, &mut seed, 3.0);
    let bias = random(ROUTE_EXPERTS, &mut seed, 0.3);
    let settings = RouteSettings {
        experts: ROUTE_EXPERTS,
        topk: ROUTE_TOPK,
        score_func: ScoreFunc::SqrtSoftplus,
        norm_topk: true,
        scale: 1.5,
    };
    let host = route(&logits, &bias, settings);
    let logits_dev = Tensor::from_vec(logits, (TOKENS, ROUTE_EXPERTS), &device)?;
    let bias_dev = Tensor::from_vec(bias, ROUTE_EXPERTS, &device)?;
    let ids = Tensor::zeros((TOKENS, ROUTE_TOPK), DType::U32, &device)?;
    let weights = Tensor::zeros((TOKENS, ROUTE_TOPK), DType::F32, &device)?;
    route_top6(&RouteArgs {
        logits: &logits_dev,
        bias: &bias_dev,
        vl: None,
        ids: &ids,
        weights: &weights,
        route_scale: settings.scale,
    })?;
    let ids = ids.flatten_all()?.to_vec1::<u32>()?;
    let weights = weights.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(ids, host.ids);
    for (ours, theirs) in weights.iter().zip(&host.weights) {
        assert!(
            (ours - theirs).abs() <= WEIGHT_TOLERANCE * theirs.abs().max(WEIGHT_FLOOR),
            "{ours} vs {theirs}"
        );
    }
    Ok(())
}

mod golden_router_control {
    use std::{fs, io::Write, path::Path};

    use anyhow::{Context, Result};
    use candle_core::{DType, Device, Tensor};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};

    use crate::v100::dsv41_mhc::{
        route_selection_scores, route_top6, RouteArgs, ROUTE_EXPERTS, ROUTE_TOPK,
    };

    const FIXTURE_ENV: &str = "DSV41_ROUTER_CONTROL_DIR";
    const OUTPUT_ENV: &str = "DSV41_ROUTER_CONTROL_OUT";
    const HIDDEN: usize = 5120;
    const GOLDEN_CUTOFF_EXPERT: u32 = 221;
    const FLIPPED_EXPERT: usize = 290;
    const TARGET_CALL: &str = "decode3";
    const CALLS: [(&str, usize); 4] = [
        ("prefill", 12),
        ("decode1", 1),
        ("decode2", 1),
        (TARGET_CALL, 1),
    ];

    fn payload(dir: &Path, manifest: &Value, name: &str) -> Result<Vec<u8>> {
        let bytes = fs::read(dir.join(name)).with_context(|| format!("reading {name}"))?;
        let meta = &manifest["files"][name];
        anyhow::ensure!(bytes.len() as u64 == meta["bytes"].as_u64().context("payload size")?);
        anyhow::ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == meta["sha256"].as_str().context("payload hash")?,
            "payload hash differs for {name}"
        );
        Ok(bytes)
    }

    fn floats(dir: &Path, manifest: &Value, name: &str) -> Result<Vec<f32>> {
        let bytes = payload(dir, manifest, name)?;
        anyhow::ensure!(bytes.len().is_multiple_of(std::mem::size_of::<f32>()));
        Ok(bytes
            .chunks_exact(std::mem::size_of::<f32>())
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("f32 bytes")))
            .collect())
    }

    struct Oracle {
        logits: Vec<f32>,
        scores: Vec<f32>,
        ids: Vec<u32>,
        weights: Vec<f32>,
    }

    impl Oracle {
        fn load(dir: &Path, manifest: &Value, case: &Value, name: &str) -> Result<Self> {
            let value = &case[name];
            let logits = floats(
                dir,
                manifest,
                value["logits"].as_str().context("logits file")?,
            )?;
            let scores = floats(
                dir,
                manifest,
                value["scores"].as_str().context("scores file")?,
            )?;
            let weights = floats(
                dir,
                manifest,
                value["weights"].as_str().context("weights file")?,
            )?;
            let ids = payload(
                dir,
                manifest,
                value["indices"].as_str().context("indices file")?,
            )?
            .chunks_exact(std::mem::size_of::<u32>())
            .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("route index bytes")))
            .collect();
            Ok(Self {
                logits,
                scores,
                ids,
                weights,
            })
        }
    }

    fn max_error(actual: &[f32], expected: &[f32]) -> f64 {
        actual
            .iter()
            .zip(expected)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0, f64::max)
    }

    fn order(scores: &[f32]) -> Vec<usize> {
        let mut ids: Vec<_> = (0..scores.len()).collect();
        ids.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        ids
    }

    fn evaluate(
        path: &str,
        logits: &Tensor,
        bias: &Tensor,
        oracle: &Oracle,
        scale: f32,
    ) -> Result<Value> {
        let rows = logits.dim(0)?;
        anyhow::ensure!(logits.dtype() == DType::F32 && logits.dims() == [rows, ROUTE_EXPERTS]);
        anyhow::ensure!(oracle.logits.len() == rows * ROUTE_EXPERTS);
        anyhow::ensure!(oracle.scores.len() == rows * ROUTE_EXPERTS);
        anyhow::ensure!(
            oracle.ids.len() == rows * ROUTE_TOPK && oracle.weights.len() == rows * ROUTE_TOPK
        );
        let device = logits.device();
        let scores = Tensor::zeros((rows, ROUTE_EXPERTS), DType::F32, device)?;
        route_selection_scores(logits, bias, &scores)?;
        let ids = Tensor::zeros((rows, ROUTE_TOPK), DType::U32, device)?;
        let weights = Tensor::zeros((rows, ROUTE_TOPK), DType::F32, device)?;
        route_top6(&RouteArgs {
            logits,
            bias,
            vl: None,
            ids: &ids,
            weights: &weights,
            route_scale: scale,
        })?;
        let logits = logits.flatten_all()?.to_vec1::<f32>()?;
        let scores = scores.flatten_all()?.to_vec1::<f32>()?;
        let ids = ids.flatten_all()?.to_vec1::<u32>()?;
        let weights = weights.flatten_all()?.to_vec1::<f32>()?;
        anyhow::ensure!(logits
            .iter()
            .chain(&scores)
            .chain(&weights)
            .all(|value| value.is_finite()));
        let weight_error = weights
            .iter()
            .zip(&oracle.weights)
            .map(|(&a, &b)| (a - b).abs() / b.abs().max(super::WEIGHT_FLOOR))
            .fold(0.0f32, f32::max);
        let row_reports: Vec<_> = (0..rows)
            .map(|row| {
                let start = row * ROUTE_EXPERTS;
                let actual = &scores[start..start + ROUTE_EXPERTS];
                let expected = &oracle.scores[start..start + ROUTE_EXPERTS];
                let actual_order = order(actual);
                let expected_order = order(expected);
                json!({
                    "row": row,
                    "ids": &ids[row * ROUTE_TOPK..(row + 1) * ROUTE_TOPK],
                    "oracle_ids": &oracle.ids[row * ROUTE_TOPK..(row + 1) * ROUTE_TOPK],
                    "score_order_top6": &actual_order[..ROUTE_TOPK],
                    "margin_6_7": f64::from(actual[actual_order[ROUTE_TOPK - 1]]) - f64::from(actual[actual_order[ROUTE_TOPK]]),
                    "oracle_margin_6_7": f64::from(expected[expected_order[ROUTE_TOPK - 1]]) - f64::from(expected[expected_order[ROUTE_TOPK]]),
                    "score221_minus290": f64::from(actual[GOLDEN_CUTOFF_EXPERT as usize]) - f64::from(actual[FLIPPED_EXPERT]),
                })
            })
            .collect();
        Ok(json!({
            "path": path,
            "rows": rows,
            "ids_match_oracle": ids == oracle.ids,
            "weights_match_oracle": weight_error <= super::WEIGHT_TOLERANCE,
            "max_weight_relative_error": weight_error,
            "max_logit_abs_error": max_error(&logits, &oracle.logits),
            "max_selection_score_abs_error": max_error(&scores, &oracle.scores),
            "row_reports": row_reports,
            "actual_logits": logits,
            "actual_selection_scores": scores,
        }))
    }

    #[test]
    #[ignore = "requires DSV41_ROUTER_CONTROL_DIR, DSV41_ROUTER_CONTROL_OUT and a real SM70 device"]
    fn original_layer1_router_matches_independent_cpu_scores() -> Result<()> {
        let dir = std::env::var_os(FIXTURE_ENV).context(FIXTURE_ENV)?;
        let dir = Path::new(&dir);
        let output = std::env::var_os(OUTPUT_ENV).context(OUTPUT_ENV)?;
        let manifest_bytes = fs::read(dir.join("manifest.json"))?;
        let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
        let device = Device::new_cuda(0)?;
        let router_name = manifest["router"].as_str().context("router file")?;
        let raw = payload(dir, &manifest, router_name)?;
        anyhow::ensure!(raw.len() == ROUTE_EXPERTS * HIDDEN * std::mem::size_of::<half::bf16>());
        let router: Vec<_> = raw
            .chunks_exact(std::mem::size_of::<half::bf16>())
            .map(|bytes| {
                half::bf16::from_bits(u16::from_le_bytes(bytes.try_into().expect("BF16 bytes")))
            })
            .collect();
        let router = Tensor::from_vec(router, (ROUTE_EXPERTS, HIDDEN), &device)?;
        let router_f32 = router.to_dtype(DType::F32)?.contiguous()?;
        let bias = floats(
            dir,
            &manifest,
            manifest["bias"].as_str().context("bias file")?,
        )?;
        let bias = Tensor::from_vec(bias, ROUTE_EXPERTS, &device)?;
        let scale = manifest["route_scale"].as_f64().context("route scale")? as f32;
        let cases = manifest["cases"].as_array().context("fixture cases")?;
        anyhow::ensure!(cases.len() == CALLS.len());
        let mut reports = Vec::new();
        let mut failed = Vec::new();
        let mut target_checked = false;
        for (case, &(expected_label, expected_rows)) in cases.iter().zip(&CALLS) {
            let label = case["label"].as_str().context("case label")?;
            let rows = usize::try_from(case["rows"].as_u64().context("case rows")?)?;
            anyhow::ensure!(label == expected_label && rows == expected_rows);
            let original = Oracle::load(dir, &manifest, case, "original")?;
            let rounded = Oracle::load(dir, &manifest, case, "f16_input")?;
            anyhow::ensure!(
                original.ids == rounded.ids,
                "F16 input changes this fixture's oracle routes"
            );
            if label == TARGET_CALL {
                anyhow::ensure!(rows == 1 && original.ids[ROUTE_TOPK - 1] == GOLDEN_CUTOFF_EXPERT);
                target_checked = true;
            }
            let x = floats(
                dir,
                &manifest,
                case["input"].as_str().context("input file")?,
            )?;
            let x = Tensor::from_vec(x, (rows, HIDDEN), &device)?;
            let x16 = x.to_dtype(DType::F16)?.contiguous()?;
            let fast = mistralrs_quant::v100_dsv41_gemv(&x16, &router, true)?;
            let (fast, production_path) = if rows <= super::ROUTER_GEMV_MAX_TOKENS {
                (
                    fast.context("the production T1 GEMV declined the fixture")?,
                    "gemv_f16_bf16_f32",
                )
            } else {
                anyhow::ensure!(
                    fast.is_none(),
                    "the T12 control must exercise the production matmul fallback"
                );
                (
                    x16.to_dtype(DType::F32)?.matmul(&router_f32.t()?)?,
                    "matmul_f16_input_f32",
                )
            };
            let reference = x.matmul(&router_f32.t()?)?;
            let uploaded =
                Tensor::from_vec(original.logits.clone(), (rows, ROUTE_EXPERTS), &device)?;
            for (path, logits, oracle) in [
                ("cpu_logits_gpu_route", uploaded, &original),
                ("cuda_f32_matmul", reference, &original),
                (production_path, fast, &rounded),
            ] {
                let report = evaluate(path, &logits, &bias, oracle, scale)?;
                if report["ids_match_oracle"] != true || report["weights_match_oracle"] != true {
                    failed.push(format!("{label}/{path}"));
                }
                reports.push(json!({"label": label, "result": report}));
            }
        }
        anyhow::ensure!(
            target_checked,
            "the original decode3 routing boundary was not tested"
        );
        let report = json!({
            "fixture_manifest_sha256": format!("{:x}", Sha256::digest(&manifest_bytes)),
            "cpu_probe_sha256": manifest["probe_sha256"],
            "status": if failed.is_empty() { "pass" } else { "fail" },
            "g1_g2_changed": false,
            "failed_paths": failed,
            "cases": reports,
        });
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?;
        file.write_all(serde_json::to_string_pretty(&report)?.as_bytes())?;
        println!(
            "NATIVE_ROUTER_CONTROL paths={} failed={:?}",
            reports.len(),
            failed
        );
        anyhow::ensure!(
            failed.is_empty(),
            "native router control failures: {failed:?}"
        );
        Ok(())
    }
}
