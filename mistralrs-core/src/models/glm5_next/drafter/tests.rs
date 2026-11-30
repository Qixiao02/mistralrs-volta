use std::{collections::HashMap, path::Path, time::Instant};

use candle_core::{DType, Device, IndexOp, Result, Tensor};

use super::{
    candle_ops::CandleOps, forward::Trace, gemm::Linear, kv::RING_ROWS, Backend, Drafter,
    DrafterExec, DrafterPrecision, DrafterState, HeadCandidates, BLOCK_ROWS, CANDIDATES, DRAFTS,
    HIDDEN, TAP_LAYERS, TAP_WIDTH, WINDOW,
};

const DRAFTER_DIR: &str = "/models/GLM-5.3-Flash-DFlash2-6cc6c481";
const GOLDEN_DIR: &str = "/tmp/glm5-test/golden";
const CASES: [&str; 3] = ["A_prefill37", "B_window2060", "C_after_accept_m3"];
// The low-rank synthetic case drives the residual to 3e7; it only has to stay finite in fp16.
const SYNTHETIC_CASE: &str = "B_window2060";
// max |got - want| / max |want| of an fp32 intermediate (reduction order only)
const F32_REL_TOL: f64 = 1e-3;
const F32_COS_TOL: f64 = 0.99999;
const F16_FINAL_COS_TOL: f64 = 0.9999;
const W8_FINAL_COS_TOL: f64 = 0.999;
// relative tolerance of the f64 sums over all context K/V
const SUM_REL_TOL: f64 = 1e-4;
// a step of the reference walk this close to its runner-up may flip under a different reduction order
const NEAR_TIE: f32 = 1e-3;
const TIMING_WARMUP: usize = 3;
const TIMING_ROUNDS: usize = 20;
const EVICT_BYTES: usize = 64 << 20;
const VOCAB_SAMPLE: u64 = 150_000;
const GRAPH_SHORT_ROWS: usize = 37;
// with the short prompt and one pass of rounds this leaves the window two rows short of full
const GRAPH_BULK_ROWS: usize = 1940;
// every round size; 68 rows a pass
const GRAPH_ROUND_ROWS: [usize; 12] = [8, 1, 3, 8, 5, 2, 7, 8, 4, 6, 8, 8];
// one pass on a short context, one that fills the window and wraps the ring, one on the wrapped ring
const GRAPH_PASSES: usize = 3;

const LAYER_NAMES: [&str; 13] = [
    "attn_norm_out",
    "attn_conv_coeff",
    "attn_conv_pre_out",
    "q_rope",
    "k_block_rope",
    "v_block",
    "attn_out",
    "attn_conv_post_out",
    "resid_mid",
    "mlp_norm_out",
    "mlp_conv_coeff",
    "mlp_conv_pre_out",
    "mlp_conv_post_out",
];

fn gpu() -> Result<Device> {
    Device::new_cuda(0)
}

fn golden(case: &str, mode: &str) -> Result<HashMap<String, Tensor>> {
    let path = Path::new(GOLDEN_DIR).join(format!("{case}.{mode}.npz"));
    Ok(Tensor::read_npz(path)?.into_iter().collect())
}

fn key<'a>(g: &'a HashMap<String, Tensor>, name: &str) -> &'a Tensor {
    g.get(name)
        .unwrap_or_else(|| panic!("golden has no {name}"))
}

fn ints(t: &Tensor) -> Result<Vec<i64>> {
    t.flatten_all()?.to_dtype(DType::I64)?.to_vec1::<i64>()
}

fn host_f64(t: &Tensor) -> Result<Vec<f64>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()
}

struct Diff {
    rel: f64,
    min_row_cos: f64,
    finite: bool,
}

fn diff(got: &Tensor, want: &Tensor) -> Result<Diff> {
    let rows = want.dim(0)?;
    let g = host_f64(got)?;
    let w = host_f64(want)?;
    assert_eq!(
        g.len(),
        w.len(),
        "shape {:?} vs {:?}",
        got.dims(),
        want.dims()
    );
    let max_w = w.iter().fold(0f64, |m, v| m.max(v.abs()));
    let max_d = g
        .iter()
        .zip(&w)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    let cols = w.len() / rows;
    let mut min_row_cos = 1f64;
    for r in 0..rows {
        let (a, b) = (&g[r * cols..(r + 1) * cols], &w[r * cols..(r + 1) * cols]);
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nb > 0.0 {
            min_row_cos = min_row_cos.min(dot / (na * nb).max(f64::MIN_POSITIVE));
        }
    }
    Ok(Diff {
        rel: max_d / max_w.max(f64::MIN_POSITIVE),
        min_row_cos,
        finite: g.iter().all(|v| v.is_finite()),
    })
}

/// The context appends of a case: f16 taps on the device and their first positions.
fn case_appends(
    case: &str,
    g: &HashMap<String, Tensor>,
    dev: &Device,
) -> Result<Vec<(Tensor, usize)>> {
    Ok(match case {
        "A_prefill37" => vec![(key(g, "taps_f16").to_device(dev)?, 0)],
        "B_window2060" => {
            let u = key(g, "taps_lowrank_u")
                .to_dtype(DType::F32)?
                .to_device(dev)?;
            let v = key(g, "taps_lowrank_v")
                .to_dtype(DType::F32)?
                .to_device(dev)?;
            // exact: integer u times k / 64 v, partial sums far inside the f32 mantissa
            let taps = u.matmul(&v)?.to_dtype(DType::F16)?;
            let n = taps.dim(0)?;
            vec![
                (taps.narrow(0, 0, WINDOW)?.contiguous()?, 0),
                (taps.narrow(0, WINDOW, n - WINDOW)?.contiguous()?, WINDOW),
            ]
        }
        "C_after_accept_m3" => {
            let base = golden("A_prefill37", "fp32")?;
            let first = key(&base, "taps_f16").to_device(dev)?;
            let n = first.dim(0)?;
            vec![(first, 0), (key(g, "taps_appended_f16").to_device(dev)?, n)]
        }
        other => panic!("unknown case {other}"),
    })
}

fn rows_of(trace: &Trace, name: &str) -> Result<Tensor> {
    let parts: Vec<&Tensor> = trace
        .entries
        .iter()
        .filter(|(n, _)| n == name)
        .map(|(_, t)| t)
        .collect();
    Tensor::cat(&parts, 0)
}

fn golden_cands(g: &HashMap<String, Tensor>, dev: &Device) -> Result<HeadCandidates> {
    let ids: Vec<u32> = ints(key(g, "cand_ids"))?
        .into_iter()
        .map(|v| v as u32)
        .collect();
    Ok(HeadCandidates {
        vals: key(g, "unary").to_dtype(DType::F32)?.to_device(dev)?,
        ids: Tensor::from_vec(ids, (DRAFTS, CANDIDATES), dev)?,
    })
}

/// Whether the reference walk has a step within `NEAR_TIE` of its runner-up.
fn near_tie(g: &HashMap<String, Tensor>) -> Result<bool> {
    let lattice = key(g, "lattice").to_dtype(DType::F32)?.to_vec3::<f32>()?;
    let path = ints(key(g, "path_idx"))?;
    let mut prev = 0usize;
    for (s, &idx) in path.iter().enumerate() {
        let mut row = lattice[s][prev].clone();
        row.sort_by(|a, b| b.total_cmp(a));
        if row[0] - row[1] < NEAR_TIE {
            return Ok(true);
        }
        prev = idx as usize;
    }
    Ok(false)
}

struct CaseRun {
    trace: Trace,
    hidden: Tensor,
    drafts: Vec<u32>,
}

fn run_case(
    d: &Drafter,
    case: &str,
    g: &HashMap<String, Tensor>,
    anchor_f16: bool,
    dev: &Device,
) -> Result<CaseRun> {
    let mut trace = Trace::default();
    let mut state = d.new_state()?;
    for (taps, first) in case_appends(case, g, dev)? {
        d.append_context_traced(&mut state, &taps, first, Some(&mut trace))?;
    }
    let embeds = key(g, "block_embeds")
        .to_dtype(DType::F32)?
        .to_device(dev)?;
    let mut anchor = embeds.i(0..1)?;
    if anchor_f16 {
        anchor = anchor.to_dtype(DType::F16)?;
    }
    let mask = embeds.i(1..2)?;
    let last_pos = state.next_pos() - 1;
    let hidden = d.block_hidden_traced(&state, &anchor, &mask, last_pos, Some(&mut trace))?;
    let anchor_id = ints(key(g, "block_ids"))?[0] as u32;
    let drafts = d.select_traced(&hidden, &golden_cands(g, dev)?, anchor_id, Some(&mut trace))?;
    Ok(CaseRun {
        trace,
        hidden,
        drafts,
    })
}

fn check_context(
    case: &str,
    run: &CaseRun,
    g: &HashMap<String, Tensor>,
    f32_mode: bool,
) -> Result<()> {
    let rows: Vec<u32> = ints(key(g, "ctx_slice_rows"))?
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let rows = Tensor::new(rows, &Device::Cpu)?;
    let mut pairs = vec![
        ("ctx_fc_out".to_string(), "ctx_fc_out_slice".to_string()),
        (
            "ctx_hidden_norm".to_string(),
            "ctx_hidden_norm_slice".to_string(),
        ),
    ];
    for l in 0..super::config::LAYERS {
        pairs.push((format!("L{l}.ctx_k_rope"), format!("L{l}.ctx_k_rope_slice")));
        pairs.push((format!("L{l}.ctx_v"), format!("L{l}.ctx_v_slice")));
    }
    for (mine, theirs) in pairs {
        let all = rows_of(&run.trace, &mine)?.to_device(&Device::Cpu)?;
        let got = all.contiguous()?.index_select(&rows, 0)?;
        let d = diff(&got, key(g, &theirs))?;
        println!(
            "DRAFTERGOLD {case} {mine}: rel {:.3e} cos {:.7}",
            d.rel, d.min_row_cos
        );
        if f32_mode {
            assert!(
                d.rel <= F32_REL_TOL && d.min_row_cos >= F32_COS_TOL,
                "{case} {mine}"
            );
        }
        if mine.ends_with("ctx_k_rope") || mine.ends_with("ctx_v") {
            let sum: f64 = host_f64(&all)?.iter().sum();
            let abs: f64 = host_f64(&all)?.iter().map(|v| v.abs()).sum();
            let want = host_f64(key(g, &format!("{}_sum", mine.replace("_rope", ""))))?[0];
            println!("DRAFTERGOLD {case} {mine} sum {sum:.6e} want {want:.6e}");
            if f32_mode {
                assert!((sum - want).abs() <= SUM_REL_TOL * abs, "{case} {mine} sum");
            }
        }
    }
    Ok(())
}

fn check_block(
    case: &str,
    run: &CaseRun,
    g: &HashMap<String, Tensor>,
    f32_mode: bool,
) -> Result<()> {
    let mut names = vec!["block_embeds".to_string()];
    for l in 0..super::config::LAYERS {
        names.extend(LAYER_NAMES.iter().map(|n| format!("L{l}.{n}")));
    }
    names.extend(["resid_final".to_string(), "final_hidden".to_string()]);
    for name in names {
        let got = run
            .trace
            .get(&name)
            .unwrap_or_else(|| panic!("trace has no {name}"));
        let d = diff(got, key(g, &name))?;
        println!(
            "DRAFTERGOLD {case} {name}: rel {:.3e} cos {:.7} finite {}",
            d.rel, d.min_row_cos, d.finite
        );
        if f32_mode {
            assert!(
                d.rel <= F32_REL_TOL && d.min_row_cos >= F32_COS_TOL,
                "{case} {name}"
            );
        }
    }
    Ok(())
}

fn check_drafts(
    case: &str,
    run: &CaseRun,
    g: &HashMap<String, Tensor>,
    label: &str,
) -> Result<bool> {
    let want: Vec<u32> = ints(key(g, "draft_ids"))?
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let tie = near_tie(g)?;
    println!(
        "DRAFTERGOLD {case} {label} drafts {:?} want {want:?} near_tie {tie}",
        run.drafts
    );
    Ok(run.drafts == want || tie)
}

#[test]
#[ignore]
fn glm5_drafter_f32_matches_golden() -> Result<()> {
    let dev = gpu()?;
    let d = Drafter::load(Path::new(DRAFTER_DIR), &dev, DrafterPrecision::F32Reference)?;
    println!(
        "DRAFTERGOLD f32 weights {:.3} GB",
        d.weight_bytes() as f64 / 1e9
    );
    for case in CASES {
        let g = golden(case, "fp32")?;
        let run = run_case(&d, case, &g, false, &dev)?;
        check_context(case, &run, &g, true)?;
        check_block(case, &run, &g, true)?;
        for name in ["hidden_proj", "lattice"] {
            let got = run
                .trace
                .get(name)
                .unwrap_or_else(|| panic!("trace has no {name}"));
            let dd = diff(&got.flatten_from(1)?, &key(&g, name).flatten_from(1)?)?;
            println!(
                "DRAFTERGOLD {case} {name}: rel {:.3e} cos {:.7}",
                dd.rel, dd.min_row_cos
            );
            assert!(dd.rel <= F32_REL_TOL, "{case} {name}");
        }
        assert!(check_drafts(case, &run, &g, "f32")?, "{case} draft ids");
    }
    Ok(())
}

#[test]
#[ignore]
fn glm5_drafter_f16_matches_golden() -> Result<()> {
    let dev = gpu()?;
    let mut d = Drafter::load_with_options(
        Path::new(DRAFTER_DIR),
        &dev,
        DrafterPrecision::F16Scaled,
        None,
        Some(false),
    )?;
    let f16_bytes = d.weight_bytes();
    println!("DRAFTERGOLD f16 weights {:.3} GB", f16_bytes as f64 / 1e9);
    let mut failures = Vec::new();
    for label in ["kernels", "candle"] {
        if label == "candle" {
            d.backend = Backend::Candle(CandleOps::new(
                DrafterPrecision::F16Scaled,
                d.cfg.eps,
                d.cfg.rope_theta,
                d.weights.tp,
                &dev,
            )?);
        }
        for case in CASES {
            let g = golden(case, "fp32")?;
            let run = run_case(&d, case, &g, true, &dev)?;
            check_context(case, &run, &g, false)?;
            check_block(case, &run, &g, false)?;
            let fin = diff(&run.hidden, key(&g, "final_hidden"))?;
            println!(
                "DRAFTERGOLD {case} {label} final_hidden min row cos {:.7} finite {}",
                fin.min_row_cos, fin.finite
            );
            let drafts_ok = check_drafts(case, &run, &g, label)?;
            if case == SYNTHETIC_CASE {
                if !fin.finite {
                    failures.push(format!("{label} {case} not finite"));
                }
                continue;
            }
            if !(fin.finite && fin.min_row_cos >= F16_FINAL_COS_TOL && drafts_ok) {
                failures.push(format!(
                    "{label} {case}: cos {:.7} drafts ok {drafts_ok}",
                    fin.min_row_cos
                ));
            }
        }
    }
    drop(d);
    let d_w8 = Drafter::load_with_options(
        Path::new(DRAFTER_DIR),
        &dev,
        DrafterPrecision::F16Scaled,
        None,
        Some(true),
    )?;
    assert!(d_w8.is_w8());
    assert!(d_w8.weight_bytes() < f16_bytes);
    println!(
        "DRAFTERGOLD w8 weights {:.3} GB",
        d_w8.weight_bytes() as f64 / 1e9
    );
    for case in CASES {
        let g = golden(case, "fp32")?;
        let run = run_case(&d_w8, case, &g, true, &dev)?;
        let fin = diff(&run.hidden, key(&g, "final_hidden"))?;
        println!(
            "DRAFTERGOLD {case} w8 final_hidden min row cos {:.7} finite {}",
            fin.min_row_cos, fin.finite
        );
        let _ = check_drafts(case, &run, &g, "w8")?;
        if case == SYNTHETIC_CASE {
            if !fin.finite {
                failures.push(format!("w8 {case} not finite"));
            }
            continue;
        }
        if !(fin.finite && fin.min_row_cos >= W8_FINAL_COS_TOL) {
            failures.push(format!("w8 {case}: cos {:.7}", fin.min_row_cos));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

fn median_ms(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct RoundInputs {
    prompt: Tensor,
    taps: Tensor,
    anchors: Tensor,
    mask: Tensor,
    cands: HeadCandidates,
}

fn round_inputs(
    prompt_rows: usize,
    round_rows: usize,
    rounds: usize,
    dev: &Device,
) -> Result<RoundInputs> {
    let mut seed = 9u64;
    let ids: Vec<u32> = (0..DRAFTS * CANDIDATES)
        .map(|_| (lcg(&mut seed) % VOCAB_SAMPLE) as u32)
        .collect();
    let vals: Vec<f32> = (0..DRAFTS)
        .flat_map(|_| (0..CANDIDATES).map(|c| 20.0 - c as f32 * 0.5))
        .collect();
    Ok(RoundInputs {
        prompt: Tensor::randn(0f32, 1f32, (prompt_rows, TAP_WIDTH), dev)?.to_dtype(DType::F16)?,
        taps: Tensor::randn(0f32, 1f32, (round_rows, TAP_WIDTH), dev)?.to_dtype(DType::F16)?,
        anchors: Tensor::randn(0f32, 0.01f32, (rounds, HIDDEN), dev)?.to_dtype(DType::F16)?,
        mask: Tensor::randn(0f32, 1e-5f32, (1, HIDDEN), dev)?,
        cands: HeadCandidates {
            vals: Tensor::from_vec(vals, (DRAFTS, CANDIDATES), dev)?,
            ids: Tensor::from_vec(ids, (DRAFTS, CANDIDATES), dev)?,
        },
    })
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

#[test]
#[ignore]
fn glm5_drafter_graph_replays_bit_equal_to_eager() -> Result<()> {
    let dev = gpu()?;
    let d = Drafter::load(Path::new(DRAFTER_DIR), &dev, DrafterPrecision::F16Scaled)?;
    let pass_rows: usize = GRAPH_ROUND_ROWS.iter().sum();
    let rounds = GRAPH_PASSES * GRAPH_ROUND_ROWS.len();
    let inp = round_inputs(
        GRAPH_SHORT_ROWS + GRAPH_BULK_ROWS,
        GRAPH_PASSES * pass_rows,
        rounds,
        &dev,
    )?;
    let mut eager = d.new_state_exec(DrafterExec::Eager)?;
    let mut graph = d.new_state_exec(DrafterExec::Graph)?;
    let short = inp.prompt.narrow(0, 0, GRAPH_SHORT_ROWS)?;
    d.append_context(&mut eager, &short, 0)?;
    d.append_context(&mut graph, &short, 0)?;
    let mut offset = 0;
    for pass in 0..GRAPH_PASSES {
        for (i, &rows) in GRAPH_ROUND_ROWS.iter().enumerate() {
            let r = pass * GRAPH_ROUND_ROWS.len() + i;
            let taps = inp.taps.narrow(0, offset, rows)?;
            offset += rows;
            let anchor = inp.anchors.narrow(0, r, 1)?;
            let first = eager.next_pos();
            let he = d.round_hidden(&mut eager, &taps, first, &anchor, &inp.mask)?;
            let hg = d.round_hidden(&mut graph, &taps, first, &anchor, &inp.mask)?;
            let (be, bg) = (bits(&he)?, bits(&hg)?);
            let differ = be.iter().zip(&bg).filter(|(a, b)| a != b).count();
            let de = d.select(&he, &inp.cands, 1234)?;
            let dg = d.select(&hg, &inp.cands, 1234)?;
            println!(
                "DRAFTERGRAPH pass {pass} round {r} rows {rows} next {} filled {}: {differ} differing elements, drafts equal {}",
                graph.next_pos(),
                graph.filled(),
                de == dg
            );
            assert_eq!(differ, 0, "round {r}");
            assert_eq!(de, dg, "round {r}");
            assert_eq!(
                (graph.next_pos(), graph.filled()),
                (eager.next_pos(), eager.filled())
            );
        }
        // the eager block of a state whose ring the graph rounds wrote
        let anchor = inp.anchors.narrow(0, pass, 1)?;
        let last = eager.next_pos() - 1;
        let he = d.block_hidden(&mut eager, &anchor, &inp.mask, last)?;
        let hg = d.block_hidden(&mut graph, &anchor, &inp.mask, last)?;
        assert_eq!(bits(&he)?, bits(&hg)?, "eager block after pass {pass}");
        if pass == 0 {
            assert!(
                graph.filled() + GRAPH_BULK_ROWS < WINDOW - 1,
                "the first pass and the bulk append must leave the window open"
            );
            let bulk = inp
                .prompt
                .narrow(0, GRAPH_SHORT_ROWS, GRAPH_BULK_ROWS)?
                .contiguous()?;
            let first = eager.next_pos();
            d.append_context(&mut eager, &bulk, first)?;
            d.append_context(&mut graph, &bulk, first)?;
        }
    }
    assert!(
        eager.next_pos() > RING_ROWS + pass_rows,
        "the rounds must wrap the ring"
    );
    assert_eq!(graph.filled(), RING_ROWS);

    let split_taps: Vec<Tensor> = (0..TAP_LAYERS.len())
        .map(|i| inp.taps.narrow(1, i * HIDDEN, HIDDEN)?.contiguous())
        .collect::<Result<Vec<_>>>()?;
    let tap_refs: [&Tensor; TAP_LAYERS.len()] = std::array::from_fn(|i| &split_taps[i]);
    let mut pe = d.new_state_exec(DrafterExec::Eager)?;
    let mut pg = d.new_state_exec(DrafterExec::Graph)?;
    d.append_context(&mut pe, &short, 0)?;
    d.append_context(&mut pg, &short, 0)?;
    let mut prop_off = 0;
    for (r, &rows) in GRAPH_ROUND_ROWS.iter().enumerate() {
        let count = if r % 2 == 0 { DRAFTS } else { 4 };
        let anchor_emb = inp.anchors.narrow(0, r, 1)?.contiguous()?;
        let anchor_id = (1000 + r) as u32;
        let first = pe.next_pos();
        let de = d.propose_round_with(
            &mut pe,
            &tap_refs,
            prop_off,
            rows,
            first,
            anchor_id,
            &anchor_emb,
            &inp.mask,
            count,
            |h| {
                let r_cnt = h.dim(0)?;
                Ok(HeadCandidates {
                    vals: inp.cands.vals.narrow(0, 0, r_cnt)?.contiguous()?,
                    ids: inp.cands.ids.narrow(0, 0, r_cnt)?.contiguous()?,
                })
            },
        )?;
        let dg = d.propose_round_with(
            &mut pg,
            &tap_refs,
            prop_off,
            rows,
            first,
            anchor_id,
            &anchor_emb,
            &inp.mask,
            count,
            |h| {
                let r_cnt = h.dim(0)?;
                Ok(HeadCandidates {
                    vals: inp.cands.vals.narrow(0, 0, r_cnt)?.contiguous()?,
                    ids: inp.cands.ids.narrow(0, 0, r_cnt)?.contiguous()?,
                })
            },
        )?;
        prop_off += rows;
        assert_eq!(de.len(), count);
        assert_eq!(de, dg, "propose_round_with round {r} count {count}");
        assert_eq!((pg.next_pos(), pg.filled()), (pe.next_pos(), pe.filled()));
    }
    Ok(())
}

#[test]
#[ignore]
fn glm5_drafter_graph_matches_golden() -> Result<()> {
    let dev = gpu()?;
    let d = Drafter::load(Path::new(DRAFTER_DIR), &dev, DrafterPrecision::F16Scaled)?;
    let case = "C_after_accept_m3";
    let g = golden(case, "fp32")?;
    let appends = case_appends(case, &g, &dev)?;
    let mut state = d.new_state_exec(DrafterExec::Graph)?;
    let (prompt, at) = &appends[0];
    d.append_context(&mut state, prompt, *at)?;
    let (round, first) = &appends[1];
    let embeds = key(&g, "block_embeds")
        .to_dtype(DType::F32)?
        .to_device(&dev)?;
    let anchor = embeds.i(0..1)?.to_dtype(DType::F16)?;
    let hidden = d.round_hidden(&mut state, round, *first, &anchor, &embeds.i(1..2)?)?;
    let fin = diff(&hidden, key(&g, "final_hidden"))?;
    let anchor_id = ints(key(&g, "block_ids"))?[0] as u32;
    let drafts = d.select(&hidden, &golden_cands(&g, &dev)?, anchor_id)?;
    let eager = run_case(&d, case, &g, true, &dev)?;
    let want: Vec<u32> = ints(key(&g, "draft_ids"))?
        .into_iter()
        .map(|v| v as u32)
        .collect();
    println!(
        "DRAFTERGOLD {case} graph final_hidden min row cos {:.7} drafts {drafts:?} want {want:?}",
        fin.min_row_cos
    );
    let cos_tol = if d.is_w8() {
        W8_FINAL_COS_TOL
    } else {
        F16_FINAL_COS_TOL
    };
    assert!(fin.finite && fin.min_row_cos >= cos_tol);
    assert_eq!(drafts, eager.drafts);
    if !d.is_w8() {
        assert_eq!(drafts, want);
    }
    Ok(())
}

#[test]
#[ignore]
fn glm5_drafter_round_timing() -> Result<()> {
    let dev = gpu()?;
    let d = Drafter::load(Path::new(DRAFTER_DIR), &dev, DrafterPrecision::F16Scaled)?;
    let rounds = TIMING_WARMUP + TIMING_ROUNDS;
    let inp = round_inputs(WINDOW, rounds * BLOCK_ROWS, rounds, &dev)?;
    let evict = Tensor::zeros(EVICT_BYTES / 4, DType::F32, &dev)?;
    let cold = || -> Result<()> {
        let _ = evict.affine(1.0, 1.0)?;
        dev.synchronize()
    };
    let timed = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        cold()?;
        let begin = Instant::now();
        f()?;
        dev.synchronize()?;
        Ok(begin.elapsed().as_secs_f64() * 1e3)
    };
    for exec in [DrafterExec::Eager, DrafterExec::Graph] {
        let mut state = d.new_state_exec(exec)?;
        let prompt_ms = timed(&mut || d.append_context(&mut state, &inp.prompt, 0))?;
        let (mut append, mut block, mut round, mut select, mut total) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..rounds {
            let taps = inp.taps.narrow(0, r * BLOCK_ROWS, BLOCK_ROWS)?;
            let anchor = inp.anchors.narrow(0, r, 1)?;
            let first = state.next_pos();
            let mut hidden = None;
            let rd = if exec == DrafterExec::Eager {
                let a = timed(&mut || d.append_context(&mut state, &taps, first))?;
                let last = state.next_pos() - 1;
                let b = timed(&mut || {
                    hidden = Some(d.block_hidden(&mut state, &anchor, &inp.mask, last)?);
                    Ok(())
                })?;
                if r >= TIMING_WARMUP {
                    append.push(a);
                    block.push(b);
                }
                a + b
            } else {
                timed(&mut || {
                    hidden = Some(d.round_hidden(&mut state, &taps, first, &anchor, &inp.mask)?);
                    Ok(())
                })?
            };
            let hidden = hidden.unwrap();
            let s = timed(&mut || d.select(&hidden, &inp.cands, 1234).map(|_| ()))?;
            if r >= TIMING_WARMUP {
                round.push(rd);
                select.push(s);
                total.push(rd + s);
            }
        }
        let parts = if exec == DrafterExec::Eager {
            format!(
                "append 8 {:.3} ms, block {:.3} ms, ",
                median_ms(append),
                median_ms(block)
            )
        } else {
            String::new()
        };
        println!(
            "DRAFTERTIME {exec:?} ctx {} prompt append {WINDOW} rows {prompt_ms:.2} ms; per round (cold L2, median of {TIMING_ROUNDS}): {parts}append+block {:.3} ms, select {:.3} ms, total {:.3} ms; weights {:.3} GB, state {:.1} MiB",
            state.filled(),
            median_ms(round),
            median_ms(select),
            median_ms(total),
            d.weight_bytes() as f64 / 1e9,
            state.bytes() as f64 / (1 << 20) as f64
        );
    }
    Ok(())
}

fn assert_send<T: Send>() {}

// A serving slot owns its state, graph included, and moves between threads.
#[test]
fn drafter_state_is_send() {
    assert_send::<DrafterState>();
}

#[test]
fn cublas_f16_linear_matches_f32() -> Result<()> {
    let dev = gpu()?;
    for (m, n, k) in [
        (8usize, 1024usize, 4096usize),
        (3, 256, 4096),
        (37, 4096, 20480),
    ] {
        let x = Tensor::randn(0f32, 1f32, (m, k), &dev)?.to_dtype(DType::F16)?;
        let w = Tensor::randn(0f32, 0.02f32, (n, k), &dev)?.to_dtype(DType::F16)?;
        let want = x
            .to_dtype(DType::F32)?
            .matmul(&w.to_dtype(DType::F32)?.t()?)?;
        let lin = Linear::new(w.clone())?;
        let got = lin.forward(&DrafterPrecision::F16Scaled.gemm_in(&x.to_dtype(DType::F32)?)?)?;
        let d = diff(&got, &want)?;
        assert!(d.rel < 1e-5, "{m}x{n}x{k}: rel {}", d.rel);
        let rows = lin.rows(n / 2, n / 2)?;
        let got = rows.forward(&DrafterPrecision::F16Scaled.gemm_in(&x.to_dtype(DType::F32)?)?)?;
        let d = diff(&got, &want.narrow(1, n / 2, n / 2)?)?;
        assert!(d.rel < 1e-5, "{m}x{n}x{k} rows view: rel {}", d.rel);
        let big = (x.to_dtype(DType::F32)? * 4096.0)?;
        let scaled = lin.forward(&DrafterPrecision::F16Scaled.gemm_in_scaled(&(&big * 64.0)?)?)?;
        let d = diff(&scaled, &(want * (4096.0 * 64.0))?)?;
        assert!(
            d.finite && d.rel < 1e-3,
            "{m}x{n}x{k} scaled: rel {}",
            d.rel
        );
    }
    Ok(())
}
