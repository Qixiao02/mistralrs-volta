//! Rust-side checks of the DeepSeek-V4.1 mHC, router and Engram wrappers against f64 references.
#![cfg(all(feature = "v100", target_family = "unix"))]
#![allow(clippy::needless_range_loop)]

use candle_core::{DType, Device, Tensor};
use half::f16;
use mistralrs_core::dsv41_mhc::*;

const HIDDEN: usize = 256;
const TOKENS: usize = 3;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self, std: f64, mean: f64) -> f32 {
        let (a, b) = (self.uniform().max(1e-300), self.uniform());
        (mean + std * (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }

    fn vec(&mut self, n: usize, std: f64, mean: f64) -> Vec<f32> {
        (0..n).map(|_| self.normal(std, mean)).collect()
    }
}

fn cuda() -> Option<Device> {
    Device::new_cuda(0).ok()
}

fn f32t(dev: &Device, v: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(v, shape, dev).unwrap()
}

fn vec_f32(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn round_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

fn sig(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

struct Coef {
    pre: [f64; 4],
    post: [f64; 4],
    comb: [[f64; 4]; 4],
}

fn split_ref(z: &[f64]) -> Coef {
    let eps = 1e-6;
    let mut c = Coef {
        pre: [0.0; 4],
        post: [0.0; 4],
        comb: [[0.0; 4]; 4],
    };
    for j in 0..4 {
        c.pre[j] = sig(z[j]) + eps;
        c.post[j] = 2.0 * sig(z[4 + j]);
        let row = &z[8 + 4 * j..12 + 4 * j];
        let mx = row.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - mx).exp()).collect();
        let s: f64 = e.iter().sum();
        for k in 0..4 {
            c.comb[j][k] = e[k] / s + eps;
        }
    }
    let col_norm = |m: &mut [[f64; 4]; 4]| {
        for k in 0..4 {
            let s: f64 = (0..4).map(|j| m[j][k]).sum();
            for row in m.iter_mut() {
                row[k] /= s + eps;
            }
        }
    };
    col_norm(&mut c.comb);
    for _ in 1..20 {
        for row in c.comb.iter_mut() {
            let s: f64 = row.iter().sum();
            for v in row.iter_mut() {
                *v /= s + eps;
            }
        }
        col_norm(&mut c.comb);
    }
    c
}

struct Weights {
    hc_fn: Vec<f32>,
    scale: Vec<f32>,
    base: Vec<f32>,
}

fn weights(rng: &mut Rng) -> Weights {
    Weights {
        hc_fn: rng.vec(24 * 4 * HIDDEN, 0.04, 0.0),
        scale: vec![0.7, 0.4, 0.9],
        base: rng.vec(24, 1.0, 0.0),
    }
}

/// `z`, the logits of the next boundary, from a residual `[4 * HIDDEN]`.
fn mixes_ref(h: &[f64], w: &Weights) -> Vec<f64> {
    let ss: f64 = h.iter().map(|v| v * v).sum();
    let rs = 1.0 / (ss / h.len() as f64 + 1e-20).sqrt();
    (0..24)
        .map(|m| {
            let dot: f64 = (0..h.len())
                .map(|i| w.hc_fn[m * 4 * HIDDEN + i] as f64 * h[i])
                .sum();
            dot * rs
                * w.scale[if m < 4 {
                    0
                } else if m < 8 {
                    1
                } else {
                    2
                }] as f64
                + w.base[m] as f64
        })
        .collect()
}

fn update_ref(h: &[f64], out: &[f64], c: &Coef) -> Vec<f64> {
    let mut y = vec![0.0; 4 * HIDDEN];
    for k in 0..4 {
        for d in 0..HIDDEN {
            y[k * HIDDEN + d] = c.post[k] * out[d]
                + (0..4)
                    .map(|j| c.comb[j][k] * h[j * HIDDEN + d])
                    .sum::<f64>();
        }
    }
    y
}

fn x_ref(h: &[f64], pre: &[f64; 4], norm: &[f32]) -> Vec<f64> {
    let raw: Vec<f64> = (0..HIDDEN)
        .map(|d| (0..4).map(|k| pre[k] * h[k * HIDDEN + d]).sum())
        .collect();
    let ss: f64 = raw.iter().map(|v| v * v).sum();
    let rstd = 1.0 / (ss / HIDDEN as f64 + 1e-20).sqrt();
    raw.iter()
        .zip(norm)
        .map(|(v, w)| v * rstd * *w as f64)
        .collect()
}

fn f16_ulp(v: f64) -> f64 {
    let a = v.abs();
    if a < 6.103515625e-05 {
        5.960464477539063e-08
    } else {
        2f64.powi(a.log2().floor() as i32 - 10)
    }
}

fn assert_x(got: &Tensor, want: &[f64], what: &str) {
    let got: Vec<f32> = got
        .flatten_all()
        .unwrap()
        .to_vec1::<f16>()
        .unwrap()
        .iter()
        .map(|v| v.to_f32())
        .collect();
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (*g as f64 - w).abs() <= 2.0 * f16_ulp(*w),
            "{what} x[{i}] = {g}, expected {w}"
        );
    }
}

fn assert_h(got: &Tensor, want: &[f64], what: &str) {
    for (i, (g, w)) in vec_f32(got).iter().zip(want).enumerate() {
        assert!(
            (*g as f64 - w).abs() <= 1e-5 * (w.abs() + 1.0),
            "{what} h[{i}] = {g}, expected {w}"
        );
    }
}

fn mix(t: &(Tensor, Tensor, Tensor)) -> HcMixWeights<'_> {
    HcMixWeights {
        hc_fn: &t.0,
        scale: &t.1,
        base: &t.2,
    }
}

/// First boundary, a full boundary, an Engram-style update then mix-only boundary, and the final one.
#[test]
fn boundary_chain_matches_f64() {
    let Some(dev) = cuda() else {
        return;
    };
    let mut rng = Rng(5);
    let (w0, w1, w2) = (weights(&mut rng), weights(&mut rng), weights(&mut rng));
    let h0 = rng.vec(TOKENS * 4 * HIDDEN, 3.0, 0.0);
    let outs: Vec<Vec<f32>> = (0..3)
        .map(|_| {
            rng.vec(TOKENS * HIDDEN, 2.0, 0.0)
                .into_iter()
                .map(round_f16)
                .collect()
        })
        .collect();
    let norm = rng.vec(HIDDEN, 0.3, 1.0);
    let t = |w: &Weights| {
        (
            f32t(&dev, w.hc_fn.clone(), &[24, 4 * HIDDEN]),
            f32t(&dev, w.scale.clone(), &[3]),
            f32t(&dev, w.base.clone(), &[24]),
        )
    };
    let (t0, t1, t2) = (t(&w0), t(&w1), t(&w2));
    let ws = HcWorkspace::new(TOKENS, HIDDEN, &dev).unwrap();
    let numerics = HcNumerics::default();
    let h_a = f32t(&dev, h0.clone(), &[TOKENS, 4, HIDDEN]);
    let h_b = f32t(&dev, vec![0.0; TOKENS * 4 * HIDDEN], &[TOKENS, 4, HIDDEN]);
    let state = f32t(&dev, vec![0.0; TOKENS * 24], &[TOKENS, 24]);
    let x = Tensor::zeros((TOKENS, HIDDEN), DType::F16, &dev).unwrap();
    let out_t: Vec<Tensor> = outs
        .iter()
        .map(|o| {
            f32t(&dev, o.clone(), &[TOKENS, HIDDEN])
                .to_dtype(DType::F16)
                .unwrap()
        })
        .collect();
    let norm_t = f32t(&dev, norm.clone(), &[HIDDEN]);

    // boundary 0: identity pre, mixes of w0
    hc_boundary(
        &BoundaryArgs {
            kind: BoundaryKind::MixOnly {
                pre: PreSource::Identity,
                mix: mix(&t0),
            },
            h_prev: &h_a,
            h_new: None,
            state: &state,
            x: &x,
            norm_weight: &norm_t,
            numerics,
            tail: HcTail::default(),
        },
        &ws,
    )
    .unwrap();
    let hd = |v: &[f32], tok: usize| -> Vec<f64> {
        v[tok * 4 * HIDDEN..(tok + 1) * 4 * HIDDEN]
            .iter()
            .map(|v| *v as f64)
            .collect()
    };
    let mut want_h: Vec<Vec<f64>> = (0..TOKENS).map(|tok| hd(&h0, tok)).collect();
    let mut want_z: Vec<Vec<f64>> = want_h.iter().map(|h| mixes_ref(h, &w0)).collect();
    let mut want_x = Vec::new();
    for tok in 0..TOKENS {
        want_x.extend(x_ref(&want_h[tok], &[1.0, 0.0, 0.0, 0.0], &norm));
    }
    assert_x(&x, &want_x, "boundary 0");

    // boundary 1: update from the first output, mixes of w1, x from boundary 0's pre
    hc_boundary(
        &BoundaryArgs {
            kind: BoundaryKind::Full {
                out: HcOut::F16(&out_t[0]),
                mix: mix(&t1),
            },
            h_prev: &h_a,
            h_new: Some(&h_b),
            state: &state,
            x: &x,
            norm_weight: &norm_t,
            numerics,
            tail: HcTail::default(),
        },
        &ws,
    )
    .unwrap();
    let mut want_x = Vec::new();
    for tok in 0..TOKENS {
        let c = split_ref(&want_z[tok]);
        let h1 = update_ref(
            &want_h[tok],
            &outs[0][tok * HIDDEN..(tok + 1) * HIDDEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
            &c,
        );
        want_z[tok] = mixes_ref(&h1, &w1);
        want_x.extend(x_ref(&h1, &c.pre, &norm));
        want_h[tok] = h1;
    }
    let got_h: Vec<f64> = want_h.concat();
    assert_h(&h_b, &got_h, "boundary 1");
    assert_x(&x, &want_x, "boundary 1");

    // Engram-style: update only (in place over h_b), then mix-only on the state of boundary 1
    hc_update(&h_b, &h_b, HcOut::F16(&out_t[1]), &state, numerics).unwrap();
    for tok in 0..TOKENS {
        let c = split_ref(&want_z[tok]);
        want_h[tok] = update_ref(
            &want_h[tok],
            &outs[1][tok * HIDDEN..(tok + 1) * HIDDEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
            &c,
        );
    }
    assert_h(&h_b, &want_h.concat(), "update");
    hc_boundary(
        &BoundaryArgs {
            kind: BoundaryKind::MixOnly {
                pre: PreSource::State,
                mix: mix(&t2),
            },
            h_prev: &h_b,
            h_new: None,
            state: &state,
            x: &x,
            norm_weight: &norm_t,
            numerics,
            tail: HcTail::default(),
        },
        &ws,
    )
    .unwrap();
    let mut want_x = Vec::new();
    for tok in 0..TOKENS {
        let c = split_ref(&want_z[tok]);
        want_x.extend(x_ref(&want_h[tok], &c.pre, &norm));
        want_z[tok] = mixes_ref(&want_h[tok], &w2);
    }
    assert_x(&x, &want_x, "mix only after update");

    // final: update from the last output, then hc_pre and the output norm
    hc_boundary(
        &BoundaryArgs {
            kind: BoundaryKind::Final {
                out: HcOut::F16(&out_t[2]),
            },
            h_prev: &h_b,
            h_new: Some(&h_a),
            state: &state,
            x: &x,
            norm_weight: &norm_t,
            numerics,
            tail: HcTail::default(),
        },
        &ws,
    )
    .unwrap();
    let mut want_x = Vec::new();
    for tok in 0..TOKENS {
        let c = split_ref(&want_z[tok]);
        let hf = update_ref(
            &want_h[tok],
            &outs[2][tok * HIDDEN..(tok + 1) * HIDDEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
            &c,
        );
        // the next mix state is not an output of the final boundary: the state is left alone
        want_x.extend(x_ref(&hf, &c.pre, &norm));
        want_h[tok] = hf;
    }
    assert_h(&h_a, &want_h.concat(), "final");
    assert_x(&x, &want_x, "final");

    // the split of the state matches the f64 coefficients of the last mixes
    let coef = Tensor::zeros((TOKENS, 24), DType::F32, &dev).unwrap();
    hc_state_split(&state, &coef, numerics).unwrap();
    let coef = vec_f32(&coef);
    for tok in 0..TOKENS {
        let c = split_ref(&want_z[tok]);
        for j in 0..4 {
            assert!((coef[tok * 24 + j] as f64 - c.pre[j]).abs() < 1e-5);
            assert!((coef[tok * 24 + 4 + j] as f64 - c.post[j]).abs() < 1e-5);
            for k in 0..4 {
                assert!((coef[tok * 24 + 8 + 4 * j + k] as f64 - c.comb[j][k]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn route_picks_the_top_six() {
    let Some(dev) = cuda() else {
        return;
    };
    let mut rng = Rng(9);
    let tokens = 20;
    let mut logits = rng.vec(tokens * ROUTE_EXPERTS, 2.5, 0.0);
    for t in 0..tokens {
        logits[t * ROUTE_EXPERTS + (t * 7) % ROUTE_EXPERTS] = 26.0;
    }
    let bias = rng.vec(ROUTE_EXPERTS, 0.5, 1.0);
    let bias_vl = rng.vec(ROUTE_EXPERTS, 0.5, 1.0);
    let mask: Vec<u8> = (0..tokens).map(|t| (t % 3 == 1) as u8).collect();
    let (l_t, b_t, v_t) = (
        f32t(&dev, logits.clone(), &[tokens, ROUTE_EXPERTS]),
        f32t(&dev, bias.clone(), &[ROUTE_EXPERTS]),
        f32t(&dev, bias_vl.clone(), &[ROUTE_EXPERTS]),
    );
    let m_t = Tensor::from_vec(mask.clone(), tokens, &dev).unwrap();
    let ids = Tensor::zeros((tokens, ROUTE_TOPK), DType::U32, &dev).unwrap();
    let weights = Tensor::zeros((tokens, ROUTE_TOPK), DType::F32, &dev).unwrap();
    route_top6(&RouteArgs {
        logits: &l_t,
        bias: &b_t,
        vl: Some((&v_t, &m_t)),
        ids: &ids,
        weights: &weights,
        route_scale: ROUTE_SCALE,
    })
    .unwrap();
    let scores = Tensor::zeros((tokens, ROUTE_EXPERTS), DType::F32, &dev).unwrap();
    let scores_vl = Tensor::zeros((tokens, ROUTE_EXPERTS), DType::F32, &dev).unwrap();
    route_selection_scores(&l_t, &b_t, &scores).unwrap();
    route_selection_scores(&l_t, &v_t, &scores_vl).unwrap();
    let (scores, scores_vl) = (vec_f32(&scores), vec_f32(&scores_vl));
    let ids = ids.flatten_all().unwrap().to_vec1::<u32>().unwrap();
    let weights = vec_f32(&weights);
    for t in 0..tokens {
        let row = if mask[t] == 1 { &scores_vl } else { &scores };
        let row = &row[t * ROUTE_EXPERTS..(t + 1) * ROUTE_EXPERTS];
        let mut order: Vec<_> = (0..ROUTE_EXPERTS).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        assert_eq!(
            ids[t * ROUTE_TOPK..(t + 1) * ROUTE_TOPK],
            order[..ROUTE_TOPK]
                .iter()
                .map(|&e| e as u32)
                .collect::<Vec<_>>()
        );
    }
    for t in 0..tokens {
        let sel_bias = if mask[t] == 1 { &bias_vl } else { &bias };
        let score: Vec<f64> = (0..ROUTE_EXPERTS)
            .map(|e| {
                let l = logits[t * ROUTE_EXPERTS + e] as f64;
                (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt()
            })
            .collect();
        let sel: Vec<f64> = (0..ROUTE_EXPERTS)
            .map(|e| score[e] + sel_bias[e] as f64)
            .collect();
        let picked: Vec<usize> = (0..ROUTE_TOPK)
            .map(|r| ids[t * ROUTE_TOPK + r] as usize)
            .collect();
        let lowest = picked.iter().map(|&e| sel[e]).fold(f64::MAX, f64::min);
        for e in 0..ROUTE_EXPERTS {
            assert!(
                picked.contains(&e) || sel[e] <= lowest + 2e-5,
                "token {t}: expert {e} outranks a pick"
            );
        }
        for pair in picked.windows(2) {
            assert!(
                sel[pair[0]] + 2e-5 >= sel[pair[1]],
                "token {t}: picks out of order"
            );
        }
        let sum: f64 = picked.iter().map(|&e| score[e]).sum();
        for (r, &e) in picked.iter().enumerate() {
            let want = score[e] / (sum + 1e-20) * 1.5;
            assert!((weights[t * ROUTE_TOPK + r] as f64 - want).abs() <= 1e-5 * want);
        }
    }
}

#[test]
fn engram_hash_matches_integers() {
    let Some(dev) = cuda() else {
        return;
    };
    let mut rng = Rng(21);
    let (vocab, layers, tokens, pad) = (4000usize, 2usize, 40usize, 2u32);
    let token_map: Vec<u32> = (0..vocab).map(|_| (rng.next_u64() % 2500) as u32).collect();
    let mut primes = Vec::new();
    let mut offsets = Vec::new();
    for _ in 0..layers {
        let mut acc = 0i64;
        for _ in 0..ENGRAM_COLS {
            let p = 1_000_003 + (rng.next_u64() % 50_000) as i64 * 2;
            primes.push(p);
            offsets.push(acc);
            acc += p;
        }
    }
    let mult: Vec<i64> = (0..layers * ENGRAM_NGRAM)
        .map(|_| ((rng.next_u64() % (1 << 40)) * 2 + 1) as i64)
        .collect();
    let mut ids4 = Vec::new();
    for t in 0..tokens {
        let mut dead = t % 13 == 0;
        for s in 0..ENGRAM_NGRAM {
            dead = dead || (s > 0 && rng.next_u64() % 5 == 0);
            ids4.push(if dead {
                ENGRAM_NO_TOKEN
            } else {
                (rng.next_u64() % vocab as u64) as u32
            });
        }
    }
    let token_map_t = Tensor::from_vec(token_map.clone(), vocab, &dev).unwrap();
    let primes_t = Tensor::from_vec(primes.clone(), (layers, ENGRAM_COLS), &dev).unwrap();
    let offsets_t = Tensor::from_vec(offsets.clone(), (layers, ENGRAM_COLS), &dev).unwrap();
    let mult_t = Tensor::from_vec(mult.clone(), (layers, ENGRAM_NGRAM), &dev).unwrap();
    let tables = EngramHashTables {
        token_map: &token_map_t,
        primes: &primes_t,
        offsets: &offsets_t,
        multipliers: &mult_t,
        pad_token_id: pad,
    };
    let ids_t = Tensor::from_vec(ids4.clone(), (tokens, ENGRAM_NGRAM), &dev).unwrap();
    let rows = Tensor::zeros((tokens, layers, ENGRAM_COLS), DType::I64, &dev).unwrap();
    engram_hash(&ids_t, &tables, &rows).unwrap();
    let rows = rows.flatten_all().unwrap().to_vec1::<i64>().unwrap();
    for t in 0..tokens {
        for l in 0..layers {
            let mut prod = [0u64; ENGRAM_NGRAM];
            let mut blocked = false;
            for s in 0..ENGRAM_NGRAM {
                let id = ids4[t * ENGRAM_NGRAM + s];
                blocked = blocked || id as usize >= vocab;
                let c = if blocked {
                    token_map[pad as usize]
                } else {
                    token_map[id as usize]
                };
                prod[s] = (c as i64 * mult[l * ENGRAM_NGRAM + s]) as u64;
            }
            for col in 0..ENGRAM_COLS {
                let mut rolling = prod[0];
                for p in prod.iter().take(col / 8 + 2).skip(1) {
                    rolling ^= p;
                }
                let want = (rolling % primes[l * ENGRAM_COLS + col] as u64) as i64
                    + offsets[l * ENGRAM_COLS + col];
                assert_eq!(
                    rows[(t * layers + l) * ENGRAM_COLS + col],
                    want,
                    "token {t} layer {l} col {col}"
                );
            }
        }
    }
}

#[test]
fn engram_ids4_windows() {
    let Some(dev) = cuda() else {
        return;
    };
    let n = 11;
    let tokens: Vec<u32> = (0..n as u32).map(|t| 100 + t).collect();
    let carry = vec![7u32, 8, ENGRAM_NO_TOKEN];
    let tokens_t = Tensor::from_vec(tokens.clone(), n, &dev).unwrap();
    let carry_t = Tensor::from_vec(carry.clone(), 3, &dev).unwrap();
    let ids4 = Tensor::zeros((n, ENGRAM_NGRAM), DType::U32, &dev).unwrap();
    engram_ids4_chunk(&tokens_t, &carry_t, &ids4).unwrap();
    let got = ids4.flatten_all().unwrap().to_vec1::<u32>().unwrap();
    for t in 0..n {
        for s in 0..ENGRAM_NGRAM {
            let want = if t >= s {
                tokens[t - s]
            } else {
                carry[s - t - 1]
            };
            assert_eq!(got[t * ENGRAM_NGRAM + s], want);
        }
    }
    let cur = Tensor::from_vec(vec![5u32, 6], 2, &dev).unwrap();
    let hist = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, ENGRAM_NO_TOKEN], (2, 3), &dev).unwrap();
    let step = Tensor::zeros((2, ENGRAM_NGRAM), DType::U32, &dev).unwrap();
    engram_ids4_step(&cur, &hist, &step).unwrap();
    assert_eq!(
        step.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
        vec![5, 1, 2, 3, 6, 4, 5, ENGRAM_NO_TOKEN]
    );
    assert_eq!(
        hist.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
        vec![5, 1, 2, 6, 4, 5]
    );
}

#[test]
fn engram_gate_matches_f64() {
    let Some(dev) = cuda() else {
        return;
    };
    let mut rng = Rng(33);
    let tokens = 4;
    let h = rng.vec(tokens * 4 * HIDDEN, 2.0, 0.0);
    let kv: Vec<f32> = rng
        .vec(tokens * 5 * HIDDEN, 1.5, 0.0)
        .into_iter()
        .map(round_f16)
        .collect();
    let weight = rng.vec(4 * HIDDEN, 1.0, 0.0);
    let mask = [1u8, 0, 1, 1];
    let h_t = f32t(&dev, h.clone(), &[tokens, 4, HIDDEN]);
    let kv_t = f32t(&dev, kv.clone(), &[tokens, 5 * HIDDEN])
        .to_dtype(DType::F16)
        .unwrap();
    let w_t = f32t(&dev, weight.clone(), &[4, HIDDEN]);
    let m_t = Tensor::from_vec(mask.to_vec(), tokens, &dev).unwrap();
    engram_gate(&h_t, &kv_t, &w_t, Some(&m_t), 1e-20).unwrap();
    let got = vec_f32(&h_t);
    for t in 0..tokens {
        for k in 0..4 {
            let hv = &h[(t * 4 + k) * HIDDEN..(t * 4 + k + 1) * HIDDEN];
            let key = &kv[t * 5 * HIDDEN + k * HIDDEN..t * 5 * HIDDEN + (k + 1) * HIDDEN];
            let val = &kv[t * 5 * HIDDEN + 4 * HIDDEN..(t + 1) * 5 * HIDDEN];
            let sh: f64 = hv.iter().map(|v| (*v as f64).powi(2)).sum();
            let sk: f64 = key.iter().map(|v| (*v as f64).powi(2)).sum();
            let sd: f64 = (0..HIDDEN)
                .map(|d| hv[d] as f64 * weight[k * HIDDEN + d] as f64 * key[d] as f64)
                .sum();
            let rstd =
                1.0 / (sh / HIDDEN as f64 + 1e-20).sqrt() / (sk / HIDDEN as f64 + 1e-20).sqrt();
            let dot = sd * rstd / (HIDDEN as f64).sqrt();
            let gate = sig(dot.abs().max(1e-6).sqrt().copysign(dot));
            for d in 0..HIDDEN {
                let want = if mask[t] == 1 {
                    hv[d] as f64 + gate * val[d] as f64
                } else {
                    hv[d] as f64
                };
                let g = got[(t * 4 + k) * HIDDEN + d] as f64;
                assert!(
                    (g - want).abs() <= 3e-6 * (want.abs() + 1.0),
                    "token {t} stream {k} d {d}: {g} vs {want}"
                );
            }
        }
    }
}

#[test]
fn activated_handoff_preserves_fused_boundary_bits() {
    let Some(dev) = cuda() else {
        return;
    };
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for hidden in [HIDDEN, 5120] {
        let params = (
            f32t(&dev, rng.vec(24 * 4 * hidden, 0.01, 0.0), &[24, 4 * hidden]),
            f32t(&dev, vec![0.1; 3], &[3]),
            f32t(&dev, rng.vec(24, 0.2, 0.0), &[24]),
        );
        let norm = f32t(&dev, rng.vec(hidden, 0.2, 1.0), &[hidden]);
        for tokens in [1, 3, 8, 17] {
            let ws = HcWorkspace::new(tokens, hidden, &dev).unwrap();
            let numerics = HcNumerics::default();
            let h = f32t(
                &dev,
                rng.vec(tokens * 4 * hidden, 1.0, 0.0),
                &[tokens, 4, hidden],
            );
            let out = f32t(&dev, rng.vec(tokens * hidden, 0.5, 0.0), &[tokens, hidden]);
            let state = f32t(&dev, rng.vec(tokens * 24, 0.2, 0.0), &[tokens, 24]);
            let full_h = Tensor::zeros(h.shape(), DType::F32, &dev).unwrap();
            let full_x = Tensor::zeros((tokens, hidden), DType::F16, &dev).unwrap();
            let full_state = state.copy().unwrap();
            hc_boundary(
                &BoundaryArgs {
                    kind: BoundaryKind::Full {
                        out: HcOut::F32(&out),
                        mix: mix(&params),
                    },
                    h_prev: &h,
                    h_new: Some(&full_h),
                    state: &full_state,
                    x: &full_x,
                    norm_weight: &norm,
                    numerics,
                    tail: HcTail::Auto,
                },
                &ws,
            )
            .unwrap();
            let coef = Tensor::zeros((tokens, 24), DType::F32, &dev).unwrap();
            hc_state_split(&state, &coef, numerics).unwrap();
            let activated = coef.narrow(1, 0, 4).unwrap().contiguous().unwrap();
            let split_h = Tensor::zeros(h.shape(), DType::F32, &dev).unwrap();
            hc_update(&h, &split_h, HcOut::F32(&out), &state, numerics).unwrap();
            let split_state = Tensor::zeros((tokens, 24), DType::F32, &dev).unwrap();
            let split_x = Tensor::zeros((tokens, hidden), DType::F16, &dev).unwrap();
            hc_boundary(
                &BoundaryArgs {
                    kind: BoundaryKind::MixOnly {
                        pre: PreSource::Activated(&activated),
                        mix: mix(&params),
                    },
                    h_prev: &split_h,
                    h_new: None,
                    state: &split_state,
                    x: &split_x,
                    norm_weight: &norm,
                    numerics,
                    tail: HcTail::Auto,
                },
                &ws,
            )
            .unwrap();
            let bits = |t: &Tensor| vec_f32(t).into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(
                bits(&full_h),
                bits(&split_h),
                "streams hidden={hidden} T={tokens}"
            );
            assert_eq!(
                bits(&full_state),
                bits(&split_state),
                "mix hidden={hidden} T={tokens}"
            );
            let half_bits = |t: &Tensor| {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f16>()
                    .unwrap()
                    .into_iter()
                    .map(f16::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                half_bits(&full_x),
                half_bits(&split_x),
                "input hidden={hidden} T={tokens}"
            );
        }
    }
}
