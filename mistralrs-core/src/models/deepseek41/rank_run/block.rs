//! One layer against the REF block goldens (`block<L>.npz`): the golden input of every call goes in and every
//! intermediate the block produces is compared with its golden array, plus the caches the call leaves behind.
//!
//! Environment: as for the TP run (`DSV41_TEST_MODEL`, `DSV41_TEST_OUTPUT`, `DSV41_TEST_DEVICE`, world 1) plus
//! `DSV41_TEST_BLOCK_GOLDEN`, the `.npz` of the block. A layer that reads another layer's caches (3, 24) also needs
//! `DSV41_TEST_BLOCK_SOURCE_GOLDEN`, the `.npz` of that source layer (2, 20): its block runs first on its own golden input.

use std::fs::File;

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::Id;

use super::{
    flat, load_model, parse_env, route_mismatches, Golden, Loaded, RunConfig, CACHE_HEADROOM,
    ROUTE_INDICES,
};
use crate::models::deepseek41::{
    attn::AttnBackend,
    config::{Deepseek41Config, SegmentSpec},
    fast::FfnBackend,
    layer::Stream,
    metrics::vector_metrics,
    model::{LogitRows, SegmentInput},
    state::{Frame, SeqState},
};

const BLOCK_GOLDEN_ENV: &str = "DSV41_TEST_BLOCK_GOLDEN";
const SOURCE_GOLDEN_ENV: &str = "DSV41_TEST_BLOCK_SOURCE_GOLDEN";
const NOISE_ENV: &str = "DSV41_TEST_BLOCK_NOISE";
const PAIR_ENV: &str = "DSV41_TEST_BLOCK_PAIR";
const NOISE_SEED: u64 = 0x005e_ed0f_d541;
const CALLS: [&str; 3] = ["prefill", "decode1", "decode2"];
const REPORT_FILE: &str = "block-report.json";

/// What the golden (f32 everywhere) is held to: a value computed before the first half-precision GEMM is bound
/// tightly, one behind it carries rounding noise that the FP8 grids of the window KV and of `o` amplify.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Deterministic,
    Noisy,
}

const DETERMINISTIC_REL_L2: f64 = 2e-3;
const DETERMINISTIC_COSINE: f64 = 0.9999;
const NOISY_REL_L2: f64 = 5e-2;
const NOISY_COSINE: f64 = 0.999;

impl Class {
    /// The fast attention reads the f16 rounding of the sublayer input, so the caches it builds sit behind a rounding too.
    fn of(name: &str, fast_attention: bool) -> Self {
        match name {
            "state_comp_kv" | "state_index_k" | "state_kv_tail" if !fast_attention => {
                Self::Deterministic
            }
            "h_engram" | "attn_pre" | "attn_post" | "attn_comb" | "attn_in" => Self::Deterministic,
            _ => Self::Noisy,
        }
    }

    fn accepts(self, rel_l2: f64, cosine: f64) -> bool {
        match self {
            Self::Deterministic => rel_l2 <= DETERMINISTIC_REL_L2 && cosine >= DETERMINISTIC_COSINE,
            Self::Noisy => rel_l2 <= NOISY_REL_L2 && cosine >= NOISY_COSINE,
        }
    }
}

struct Compared {
    json: serde_json::Value,
    ok: bool,
}

fn compare(label: &str, name: &str, ours: &[f32], reference: &[f32], f16_input: bool) -> Compared {
    if ours.len() != reference.len() {
        let json = serde_json::json!({
            "call": label, "name": name, "ok": false,
            "error": format!("{} values against {} in the golden", ours.len(), reference.len()),
        });
        eprintln!(
            "DSV41 block {label:8} {name:16} SIZE MISMATCH {} vs {}",
            ours.len(),
            reference.len()
        );
        return Compared { json, ok: false };
    }
    let m = vector_metrics(ours, reference);
    let class = Class::of(name, f16_input);
    let ok = class.accepts(m.rel_l2, m.cosine);
    eprintln!(
        "DSV41 block {label:8} {name:16} rel_l2 {:.3e} cos {:.8} max_err {:.3e} (ref max {:.3e}) {class:?} {}",
        m.rel_l2,
        m.cosine,
        m.max_abs_error,
        m.max_abs_reference,
        if ok { "ok" } else { "OUTSIDE" }
    );
    let json = serde_json::json!({
        "call": label, "name": name, "ok": ok, "class": format!("{class:?}"), "rel_l2": m.rel_l2, "cosine": m.cosine,
        "max_abs_error": m.max_abs_error, "max_abs_reference": m.max_abs_reference,
    });
    Compared { json, ok }
}

fn compare_routes(label: &str, ours: &[f32], reference: &[i64], topk: usize) -> Compared {
    let rows = reference.len() / topk;
    let mismatched = route_mismatches(ours, reference, topk);
    eprintln!(
        "DSV41 block {label:8} {ROUTE_INDICES:16} {mismatched} of {rows} rows select other experts"
    );
    Compared {
        json: serde_json::json!({
            "call": label, "name": ROUTE_INDICES, "ok": mismatched == 0, "mismatched_rows": mismatched,
        }),
        ok: mismatched == 0,
    }
}

fn state_rows(state: &SeqState, layer: usize) -> Result<Vec<(&'static str, Vec<f32>)>> {
    let mut rows = vec![("state_window_kv", flat(state.windows[&layer].buffer())?)];
    if let Some(source) = state.sources.get(&layer) {
        rows.push(("state_comp_kv", flat(&source.kv.view()?)?));
        rows.push(("state_index_k", flat(&source.index_k.view()?)?));
        if let Some(tail) = source.pending_kv() {
            rows.push(("state_kv_tail", flat(&tail)?));
        }
    }
    Ok(rows)
}

/// `values * (1 + amplitude * u)` with `u` uniform in `[-1, 1)`: a relative perturbation to measure sensitivity.
fn perturbed(values: &[f32], amplitude: f32) -> Vec<f32> {
    let mut seed = NOISE_SEED;
    values
        .iter()
        .map(|&v| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            v * (1.0 + amplitude * u)
        })
        .collect()
}

/// The golden rows of a tail the layer keeps partially filled: only the leading rows are real.
fn leading<'a>(reference: &'a [f32], ours: &[f32]) -> &'a [f32] {
    &reference[..ours.len().min(reference.len())]
}

fn golden_layer(golden: &Golden) -> Result<usize> {
    Ok(golden.npz.get("layer")?.i64()?[0] as usize)
}

/// The residual streams a golden call feeds its layer (perturbed when `noise` asks for a sensitivity run), or `None` when the
/// golden holds no such call.
fn call_stream(
    golden: &Golden,
    label: &str,
    rows: usize,
    config: &Deepseek41Config,
    device: &Device,
    noise: Option<f32>,
) -> Result<Option<Stream>> {
    let h_key = format!("{label}_h_in");
    if !golden.npz.contains(&h_key) {
        return Ok(None);
    }
    let h_in = golden.npz.get(&h_key)?.f32()?;
    let h = Tensor::from_vec(
        match noise {
            Some(amplitude) => perturbed(h_in, amplitude),
            None => h_in.to_vec(),
        },
        (rows, config.hc_mult, config.hidden_size),
        device,
    )?;
    let pre_mix = Tensor::from_vec(
        golden.npz.get(&format!("{label}_pre_in"))?.f32()?.to_vec(),
        (rows, config.hc_mult),
        device,
    )?;
    Ok(Some(Stream { h, pre_mix }))
}

fn block_run(run: &RunConfig, golden_path: &std::path::Path, id: Id) -> Result<()> {
    let golden = Golden::open(golden_path)?;
    let layer = golden_layer(&golden)?;
    let source = std::env::var_os(SOURCE_GOLDEN_ENV)
        .map(|path| Golden::open(std::path::Path::new(&path)))
        .transpose()?;
    let source_layer = source.as_ref().map(golden_layer).transpose()?;
    if let (Some(source), Some(source_layer)) = (&source, source_layer) {
        ensure!(
            source_layer < layer && source.prompt.len() == golden.prompt.len(),
            "the source golden (layer {source_layer}) must precede layer {layer} and share its prompt"
        );
    }
    let first = source_layer.unwrap_or(layer);
    let Loaded {
        device,
        config,
        model,
        ..
    } = load_model(0, run, id, |_| SegmentSpec {
        layer_start: first,
        layer_end: layer + 1,
        has_embed: false,
        has_head: false,
    })?;
    let topk = config.n_activated_experts;
    let f16_input = matches!(run.attn, AttnBackend::Fast(_)) || run.ffn == FfnBackend::Fast;
    let capacity = golden.prompt.len() + golden.forced.len() + CACHE_HEADROOM;
    let mut state = model.new_state(capacity)?;
    // The reference backend on the same inputs, to tell the fast path's own differences from the golden's.
    let mut paired =
        (source.is_none() && run.ffn == FfnBackend::Fast && std::env::var_os(PAIR_ENV).is_some())
            .then(|| -> Result<_> {
                let reference = RunConfig {
                    ffn: FfnBackend::Reference,
                    ..run.clone()
                };
                let loaded = load_model(0, &reference, Id::new(), |_| SegmentSpec {
                    layer_start: layer,
                    layer_end: layer + 1,
                    has_embed: false,
                    has_head: false,
                })?;
                let state = loaded.model.new_state(capacity)?;
                Ok((loaded.model, state, loaded.device))
            })
            .transpose()?;
    let noise: Option<f32> = parse_env(NOISE_ENV)?;
    let mut position = 0;
    let mut rows = Vec::new();
    for (index, label) in CALLS.iter().enumerate() {
        let h_key = format!("{label}_h_in");
        if !golden.npz.contains(&h_key) {
            continue;
        }
        let tokens: Vec<u32> = if index == 0 {
            golden.prompt.clone()
        } else {
            vec![golden.forced[index - 1]]
        };
        let n = tokens.len();
        let stream = call_stream(&golden, label, n, &config, &device, noise)?
            .context("the golden lost a call")?;
        let mut probed: Vec<(String, Vec<f32>)> = Vec::new();
        let mut probe = |name: &str, tensor: &Tensor| -> candle_core::Result<()> {
            let values = tensor
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            probed.push((name.to_string(), values));
            Ok(())
        };
        match (&source, source_layer) {
            (Some(source), Some(source_layer)) => {
                let mut frame = Frame::default();
                if let Some(source_stream) = call_stream(source, label, n, &config, &device, noise)?
                {
                    model.block(source_layer)?.forward(
                        source_stream,
                        position,
                        None,
                        &mut frame,
                        &mut state,
                    )?;
                }
                model
                    .block(layer)?
                    .forward_probed(stream, position, None, &mut frame, &mut state, &mut probe)?;
                state.position += n;
            }
            _ => {
                let twin = Stream {
                    h: stream.h.clone(),
                    pre_mix: stream.pre_mix.clone(),
                };
                model.forward_probed(
                    SegmentInput {
                        start: position,
                        tokens: Some(&tokens),
                        stream: Some(stream),
                    },
                    LogitRows::None,
                    &mut state,
                    &mut |_, _| Ok(()),
                    &mut |_, name, tensor| probe(name, tensor),
                )?;
                if let Some((reference, reference_state, reference_device)) = paired.as_mut() {
                    let twin = Stream {
                        h: twin.h.to_device(reference_device)?,
                        pre_mix: twin.pre_mix.to_device(reference_device)?,
                    };
                    let mut theirs: Vec<(String, Vec<f32>)> = Vec::new();
                    reference.forward_probed(
                        SegmentInput {
                            start: position,
                            tokens: Some(&tokens),
                            stream: Some(twin),
                        },
                        LogitRows::None,
                        reference_state,
                        &mut |_, _| Ok(()),
                        &mut |_, name, tensor| {
                            theirs.push((
                                name.to_string(),
                                tensor
                                    .to_dtype(DType::F32)?
                                    .flatten_all()?
                                    .to_vec1::<f32>()?,
                            ));
                            Ok(())
                        },
                    )?;
                    for (name, ours) in &probed {
                        let Some((_, other)) = theirs.iter().find(|(n, _)| n == name) else {
                            continue;
                        };
                        if name == ROUTE_INDICES {
                            let expected: Vec<i64> = other.iter().map(|&v| v as i64).collect();
                            eprintln!(
                                "DSV41 pair {label:8} {name:16} {} rows differ",
                                route_mismatches(ours, &expected, topk)
                            );
                        } else if ours.len() == other.len() {
                            let m = vector_metrics(ours, other);
                            eprintln!(
                                "DSV41 pair {label:8} {name:16} rel_l2 {:.3e} max_err {:.3e} (ref max {:.3e})",
                                m.rel_l2, m.max_abs_error, m.max_abs_reference
                            );
                        }
                    }
                }
            }
        }
        position += n;
        for (name, ours) in &probed {
            let key = format!("{label}_{name}");
            if !golden.npz.contains(&key) {
                continue;
            }
            rows.push(if name == ROUTE_INDICES {
                compare_routes(label, ours, &golden.npz.get(&key)?.ints()?, topk)
            } else {
                compare(label, name, ours, golden.npz.get(&key)?.f32()?, f16_input)
            });
        }
        for (name, ours) in state_rows(&state, layer)? {
            let key = format!("{label}_{name}");
            if !golden.npz.contains(&key) {
                continue;
            }
            let reference = golden.npz.get(&key)?.f32()?;
            rows.push(compare(
                label,
                name,
                &ours,
                leading(reference, &ours),
                f16_input,
            ));
        }
    }
    ensure!(
        !rows.is_empty(),
        "the golden holds no call this block can run"
    );
    serde_json::to_writer_pretty(
        File::create(run.output.join(REPORT_FILE))?,
        &serde_json::json!({
            "layer": layer,
            "rows": rows.iter().map(|r| r.json.clone()).collect::<Vec<_>>(),
        }),
    )?;
    let failed = rows.iter().filter(|r| !r.ok).count();
    if failed > 0 {
        bail!(
            "{failed} of {} block comparisons of layer {layer} are outside their tolerance",
            rows.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the DeepSeek-V4.1 GGUF shards and a block golden"]
fn deepseek41_block_run() -> Result<()> {
    let run = RunConfig::from_env()?;
    ensure!(
        run.world == 1,
        "the block run is a single rank, set DSV41_TEST_WORLD=1"
    );
    std::fs::create_dir_all(&run.output)?;
    let golden =
        std::env::var_os(BLOCK_GOLDEN_ENV).with_context(|| BLOCK_GOLDEN_ENV.to_string())?;
    block_run(&run, std::path::Path::new(&golden), Id::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_before_the_first_half_precision_gemm_are_bound_tightly() {
        assert_eq!(Class::of("attn_in", false), Class::Deterministic);
        assert_eq!(Class::of("attn_in", true), Class::Deterministic);
        assert_eq!(Class::of("state_comp_kv", false), Class::Deterministic);
        assert_eq!(Class::of("state_comp_kv", true), Class::Noisy);
        assert_eq!(Class::of("attn_out", false), Class::Noisy);
        assert_eq!(Class::of("h_out", false), Class::Noisy);
        assert!(Class::Deterministic.accepts(1e-4, 0.99999));
        assert!(!Class::Deterministic.accepts(1e-2, 0.99999));
        assert!(Class::Noisy.accepts(2e-2, 0.9995));
        assert!(!Class::Noisy.accepts(2e-2, 0.99));
    }

    #[test]
    fn the_perturbation_is_deterministic_bounded_and_relative() {
        let values = vec![1.0f32, -2.0, 0.0, 4.0];
        let a = perturbed(&values, 1e-3);
        assert_eq!(a, perturbed(&values, 1e-3));
        assert_ne!(a, values);
        for (p, v) in a.iter().zip(&values) {
            assert!((p - v).abs() <= 1e-3 * v.abs() * 1.0001);
        }
        assert_eq!(a[2], 0.0);
    }
}
