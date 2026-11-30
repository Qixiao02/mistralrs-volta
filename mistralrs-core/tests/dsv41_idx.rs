//! GPU checks of the DeepSeek-V4.1 compressor, indexer and top-k kernels against the CPU reference in `dsv41_idx_ref`: the finish
//! kernels bit for bit, the indexer score and the exact top-k including ties, candidate blocks, and the T = 1 to 8 invariance.
#![cfg(feature = "v100")]

use candle_core::{DType, Device, Result, Tensor};
use float8::F8E4M3;
use half::f16;
use mistralrs_core::dsv41_idx::{
    compress_finish, fp8_roundtrip, head_finish, index_k_finish, index_q_finish, index_select,
    window_finish, CompressFinish, HeadMode, IndexInputs, IndexRole, IndexScratch, Ratio,
    RopeParams, RopeTable, TileGroup, TokenMeta, Yarn, PACKED_KV_DIM,
};
use mistralrs_core::dsv41_idx_ref as r;

const EPS: f32 = 1e-20;
const MAX_POS: usize = 40_000;
const SLOTS: usize = 4;

struct Rng(u64);

impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.bits() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / 16_777_216.0
    }

    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-7), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }

    /// Normal values with one scale per 32 channels, spread over `spread` octaves, and a few exact zeros.
    fn row(&mut self, n: usize, spread: usize, base: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n / 32 {
            let scale = base * 2f32.powi(self.below(spread + 1) as i32 - spread as i32 / 2);
            for _ in 0..32 {
                v.push(if self.below(40) == 0 {
                    0.0
                } else {
                    self.normal() * scale
                });
            }
        }
        v
    }
}

fn device() -> Result<Device> {
    Device::new_cuda(0)
}

fn rope(device: &Device) -> Result<RopeTable> {
    RopeTable::new(
        device,
        &RopeParams {
            base: 160_000.0,
            yarn: Some(Yarn {
                factor: 16.0,
                original_seq_len: 65_536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
        },
        MAX_POS,
    )
}

fn host_table() -> Vec<f32> {
    r::rope_table(
        &r::inv_freq(&RopeParams {
            base: 160_000.0,
            yarn: Some(Yarn {
                factor: 16.0,
                original_seq_len: 65_536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
        }),
        MAX_POS,
    )
}

fn f32t(v: Vec<f32>, shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_vec(v, shape, device)
}

fn f16t(v: &[f32], shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_vec(
        v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>(),
        shape,
        device,
    )
}

fn i32t(v: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_vec(
        v.iter().map(|&x| x as i32).collect::<Vec<_>>(),
        v.len(),
        device,
    )
}

fn bits16(t: &Tensor) -> Result<Vec<u16>> {
    Ok(t.flatten_all()?
        .to_vec1::<f16>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn h(x: f32) -> u16 {
    f16::from_f32(x).to_bits()
}

fn rounded(v: &mut [f32]) {
    for x in v {
        *x = r::f16_round(*x);
    }
}

#[test]
fn fp8_roundtrip_matches_reference() -> Result<()> {
    let device = device()?;
    let mut rng = Rng(11);
    let (rows, n) = (300, 512);
    let mut x = Vec::new();
    for i in 0..rows {
        let mut row = rng.row(n, 14, 0.01 * (1 + i % 50) as f32);
        if i % 7 == 0 {
            row[..32].fill(0.0);
            for v in &mut row[32..64] {
                *v = rng.normal() * 2f32.powi(-20);
            }
            let lattice = [
                0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -2.5, 448.0, 0.0,
            ];
            for v in &mut row[64..96] {
                *v = lattice[rng.below(lattice.len())] * 2f32.powi(i as i32 % 9 - 4);
            }
        }
        x.extend(row);
    }
    let out = Tensor::zeros((rows, n), DType::F16, &device)?;
    fp8_roundtrip(&f32t(x.clone(), &[rows, n], &device)?, &out)?;
    let mut want = x;
    r::fp8_roundtrip(&mut want);
    assert_eq!(
        bits16(&out)?,
        want.iter().map(|&v| h(v)).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn head_finish_matches_reference() -> Result<()> {
    let device = device()?;
    let (table, rope) = (host_table(), rope(&device)?);
    let mut rng = Rng(21);
    let (t, heads) = (9, 5);
    for mode in [HeadMode::QueryRope, HeadMode::AttnOut] {
        let mut x = (0..t * heads)
            .flat_map(|_| rng.row(512, 6, 2.0))
            .collect::<Vec<_>>();
        rounded(&mut x);
        let pos = (0..t).map(|_| rng.below(MAX_POS)).collect::<Vec<_>>();
        let dx = f16t(&x, &[t, heads, 512], &device)?;
        head_finish(&dx, &rope, &i32t(&pos, &device)?, mode)?;
        for (i, row) in x.chunks_exact_mut(512).enumerate() {
            r::rope_apply(
                &mut row[448..],
                &table,
                pos[i / heads],
                mode == HeadMode::AttnOut,
            );
            if mode == HeadMode::AttnOut {
                r::fp8_roundtrip(row);
            }
        }
        assert_eq!(
            bits16(&dx)?,
            x.iter().map(|&v| h(v)).collect::<Vec<_>>(),
            "{mode:?}"
        );
    }
    Ok(())
}

#[test]
fn window_finish_matches_reference() -> Result<()> {
    let device = device()?;
    let (table, rope) = (host_table(), rope(&device)?);
    let mut rng = Rng(31);
    let norm_w = (0..512).map(|_| 0.5 + rng.unit()).collect::<Vec<_>>();
    let dnorm = f32t(norm_w.clone(), &[512], &device)?;
    // (tokens, prefill, start, f16 input)
    for (tokens, prefill, start, half_in) in [
        (1, false, 777, true),
        (8, false, 130, false),
        (300, true, 0, false),
        (300, true, 99, true),
        (100, true, 5, false),
    ] {
        let mut x = (0..tokens)
            .flat_map(|_| rng.row(512, 8, 3.0))
            .collect::<Vec<_>>();
        if half_in {
            rounded(&mut x);
        }
        let pos = (0..tokens)
            .map(|t| if prefill { start + t } else { start + 37 * t })
            .collect::<Vec<_>>();
        let slot = (0..tokens)
            .map(|t| if prefill { 1 } else { t % 3 })
            .collect::<Vec<_>>();
        let mut ring_host = (0..3 * 128 * 512).map(|_| rng.normal()).collect::<Vec<_>>();
        rounded(&mut ring_host);
        let ring = f16t(&ring_host, &[3, 128, 512], &device)?;
        let kv_out = Tensor::zeros((tokens, 512), DType::F16, &device)?;
        let dx = if half_in {
            f16t(&x, &[tokens, 512], &device)?
        } else {
            f32t(x.clone(), &[tokens, 512], &device)?
        };
        let (dpos, dslot) = (i32t(&pos, &device)?, i32t(&slot, &device)?);
        window_finish(
            &dx,
            &dnorm,
            &rope,
            TokenMeta {
                pos: &dpos,
                slot: &dslot,
            },
            &ring,
            Some(&kv_out),
            EPS,
        )?;
        let mut want_ring = ring_host;
        let mut want_out = Vec::new();
        for t in 0..tokens {
            let row = r::window_row(&x[t * 512..(t + 1) * 512], &norm_w, EPS, &table, pos[t]);
            let at = (slot[t] * 128 + pos[t] % 128) * 512;
            want_ring[at..at + 512].copy_from_slice(&row);
            want_out.extend(row);
        }
        let name = format!("{tokens} tokens from {start}");
        assert_eq!(
            bits16(&kv_out)?,
            want_out.iter().map(|&v| h(v)).collect::<Vec<_>>(),
            "{name}"
        );
        assert_eq!(
            bits16(&ring)?,
            want_ring.iter().map(|&v| h(v)).collect::<Vec<_>>(),
            "ring {name}"
        );
    }
    Ok(())
}

/// A token stream per slot, run through the compressor kernel in chunks and decode steps, against a sequential reference.
struct CompressRun {
    ratio: Ratio,
    kv: Vec<Vec<f32>>,
    score: Vec<Vec<f32>>,
    norm_w: Vec<f32>,
    table: Vec<f32>,
    cap: usize,
    ref_kv_state: Vec<f32>,
    ref_score_state: Vec<f32>,
    ref_cache: Vec<f32>,
}

impl CompressRun {
    fn token(&mut self, slot: usize, pos: usize) -> Option<Vec<f32>> {
        let ratio = if self.ratio == Ratio::Two { 2 } else { 1 };
        let kv = self.kv[slot][pos * 512..(pos + 1) * 512].to_vec();
        let pooled = if ratio == 2 {
            let at = (slot * 2 + pos % 2) * 512;
            self.ref_kv_state[at..at + 512].copy_from_slice(&kv);
            self.ref_score_state[at..at + 512]
                .copy_from_slice(&self.score[slot][pos * 512..(pos + 1) * 512]);
            if pos % 2 == 0 {
                return None;
            }
            let first = slot * 2 * 512;
            r::pool2(
                &self.ref_kv_state[first..first + 512],
                &self.ref_score_state[first..first + 512],
                &kv,
                &self.score[slot][pos * 512..(pos + 1) * 512],
            )
        } else {
            kv
        };
        let (latent, row) =
            r::compress_row(&pooled, &self.norm_w, EPS, &self.table, pos + 1 - ratio);
        let at = (slot * self.cap + pos / ratio) * 512;
        self.ref_cache[at..at + 512].copy_from_slice(&row);
        Some(latent)
    }
}

#[test]
fn compress_finish_matches_sequential_reference() -> Result<()> {
    check_compress_finish(false)
}

#[test]
fn compress_finish_packed_matches_sequential_reference() -> Result<()> {
    check_compress_finish(true)
}

fn unpack_kv_bits(cache: &Tensor) -> Result<Vec<u16>> {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const CODE_BYTES: usize = 256;
    const SCALE_GROUP: usize = 16;
    let bytes = cache.flatten_all()?.to_vec1::<u8>()?;
    Ok(bytes
        .chunks_exact(PACKED_KV_DIM)
        .flat_map(|row| {
            (0..2 * CODE_BYTES).map(move |col| {
                let code = (row[col / 2] >> (4 * (col % 2))) & 0xf;
                let scale = F8E4M3::from_bits(row[CODE_BYTES + col / SCALE_GROUP]).to_f32();
                let value = E2M1[usize::from(code & 7)] * scale;
                h(if code & 8 == 0 { value } else { -value })
            })
        })
        .collect())
}

fn check_compress_finish(packed: bool) -> Result<()> {
    let device = device()?;
    let rope = rope(&device)?;
    let mut rng = Rng(41);
    let (cap, len) = (400, 330);
    let norm_w = (0..512).map(|_| 0.5 + rng.unit()).collect::<Vec<_>>();
    let dnorm = f32t(norm_w.clone(), &[512], &device)?;
    for ratio in [Ratio::One, Ratio::Two] {
        let mut run = CompressRun {
            ratio,
            kv: (0..SLOTS)
                .map(|_| (0..len * 512).map(|_| rng.normal() * 2.0).collect())
                .collect(),
            score: (0..SLOTS)
                .map(|_| (0..len * 512).map(|_| rng.normal() * 3.0).collect())
                .collect(),
            norm_w: norm_w.clone(),
            table: host_table(),
            cap,
            ref_kv_state: vec![0.0; SLOTS * 1024],
            ref_score_state: vec![f32::NEG_INFINITY; SLOTS * 1024],
            ref_cache: vec![0.0; SLOTS * cap * 512],
        };
        let cache = if packed {
            Tensor::zeros((SLOTS, cap, PACKED_KV_DIM), DType::U8, &device)?
        } else {
            Tensor::zeros((SLOTS, cap, 512), DType::F16, &device)?
        };
        let kv_state = Tensor::zeros((SLOTS, 2, 512), DType::F32, &device)?;
        let score_state = f32t(
            vec![f32::NEG_INFINITY; SLOTS * 1024],
            &[SLOTS, 2, 512],
            &device,
        )?;
        // Prefill chunks of odd lengths per slot, then decode steps over all slots.
        let mut calls: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut next = [0usize; SLOTS];
        for s in 0..SLOTS {
            for chunk in [51 + 14 * s, 63] {
                calls.push((next[s]..next[s] + chunk).map(|p| (s, p)).collect());
                next[s] += chunk;
            }
        }
        loop {
            let mut step = Vec::new();
            for s in 0..SLOTS {
                if next[s] < len {
                    step.push((s, next[s]));
                    next[s] += 1;
                }
            }
            if step.is_empty() {
                break;
            }
            calls.push(step);
        }
        for (i, call) in calls.iter().enumerate() {
            let tokens = call.len();
            let half_in = if ratio == Ratio::Two {
                i % 3 == 0
            } else {
                i % 2 == 0
            };
            let mut x = call
                .iter()
                .flat_map(|&(s, p)| run.kv[s][p * 512..(p + 1) * 512].to_vec())
                .collect::<Vec<_>>();
            let mut g = call
                .iter()
                .flat_map(|&(s, p)| run.score[s][p * 512..(p + 1) * 512].to_vec())
                .collect::<Vec<_>>();
            if half_in {
                rounded(&mut x);
                rounded(&mut g);
                for (t, &(s, p)) in call.iter().enumerate() {
                    run.kv[s][p * 512..(p + 1) * 512].copy_from_slice(&x[t * 512..(t + 1) * 512]);
                    run.score[s][p * 512..(p + 1) * 512]
                        .copy_from_slice(&g[t * 512..(t + 1) * 512]);
                }
            }
            let pos = call.iter().map(|&(_, p)| p).collect::<Vec<_>>();
            let slot = call.iter().map(|&(s, _)| s).collect::<Vec<_>>();
            let (dpos, dslot) = (i32t(&pos, &device)?, i32t(&slot, &device)?);
            let make = |v: &[f32]| -> Result<Tensor> {
                if half_in {
                    f16t(v, &[tokens, 512], &device)
                } else {
                    f32t(v.to_vec(), &[tokens, 512], &device)
                }
            };
            let (dx, dg) = (make(&x)?, make(&g)?);
            let latent = Tensor::zeros((tokens, 512), DType::F16, &device)?;
            compress_finish(&CompressFinish {
                kv: &dx,
                score: (ratio == Ratio::Two).then_some(&dg),
                norm_w: &dnorm,
                rope: &rope,
                meta: TokenMeta {
                    pos: &dpos,
                    slot: &dslot,
                },
                state: (ratio == Ratio::Two).then_some((&kv_state, &score_state)),
                cache: &cache,
                latent: Some(&latent),
                ratio,
                eps: EPS,
            })?;
            let got = bits16(&latent)?;
            for (t, &(s, p)) in call.iter().enumerate() {
                if let Some(want) = run.token(s, p) {
                    assert_eq!(
                        got[t * 512..(t + 1) * 512],
                        want.iter().map(|&v| h(v)).collect::<Vec<_>>(),
                        "{ratio:?} latent of slot {s} pos {p}"
                    );
                }
            }
        }
        let got = if packed {
            unpack_kv_bits(&cache)?
        } else {
            bits16(&cache)?
        };
        assert_eq!(
            got,
            run.ref_cache.iter().map(|&v| h(v)).collect::<Vec<_>>(),
            "{ratio:?} cache"
        );
        if ratio == Ratio::Two {
            assert_eq!(kv_state.flatten_all()?.to_vec1::<f32>()?, run.ref_kv_state);
            assert_eq!(
                score_state.flatten_all()?.to_vec1::<f32>()?,
                run.ref_score_state
            );
        }
    }
    Ok(())
}

#[test]
fn index_finish_matches_reference() -> Result<()> {
    let device = device()?;
    let (table, rope) = (host_table(), rope(&device)?);
    let mut rng = Rng(51);
    let (slots, cap, tokens) = (3, 300, 40);
    let norm_w = (0..128).map(|_| 0.5 + rng.unit()).collect::<Vec<_>>();
    let dnorm = f32t(norm_w.clone(), &[128], &device)?;
    for ratio in [Ratio::One, Ratio::Two] {
        let k = if ratio == Ratio::Two { 2 } else { 1 };
        let x = (0..tokens)
            .flat_map(|_| rng.row(128, 8, 2.0))
            .collect::<Vec<_>>();
        let slot = (0..tokens).map(|t| t % slots).collect::<Vec<_>>();
        let pos = (0..tokens)
            .map(|t| t / slots * 3 + t % slots)
            .collect::<Vec<_>>();
        let kcache = Tensor::zeros((slots, cap, 128), DType::F16, &device)?;
        let (dpos, dslot) = (i32t(&pos, &device)?, i32t(&slot, &device)?);
        index_k_finish(
            &f32t(x.clone(), &[tokens, 128], &device)?,
            &dnorm,
            &rope,
            TokenMeta {
                pos: &dpos,
                slot: &dslot,
            },
            &kcache,
            ratio,
            EPS,
        )?;
        let mut want = vec![0.0f32; slots * cap * 128];
        for t in (0..tokens).filter(|&t| (pos[t] + 1) % k == 0) {
            let row = r::index_k_row(
                &x[t * 128..(t + 1) * 128],
                &norm_w,
                EPS,
                &table,
                pos[t] + 1 - k,
            );
            let at = (slot[t] * cap + pos[t] / k) * 128;
            want[at..at + 128].copy_from_slice(&row);
        }
        assert_eq!(
            bits16(&kcache)?,
            want.iter().map(|&v| h(v)).collect::<Vec<_>>(),
            "{ratio:?}"
        );
    }
    let x = (0..tokens * 32)
        .flat_map(|_| rng.row(128, 8, 2.0))
        .collect::<Vec<_>>();
    let pos = (0..tokens).map(|_| rng.below(MAX_POS)).collect::<Vec<_>>();
    let out = Tensor::zeros((tokens, 32, 128), DType::F16, &device)?;
    index_q_finish(
        &f32t(x.clone(), &[tokens, 32, 128], &device)?,
        &rope,
        &i32t(&pos, &device)?,
        &out,
    )?;
    let want = (0..tokens)
        .flat_map(|t| r::index_q_rows(&x[t * 4096..(t + 1) * 4096], &table, pos[t]))
        .collect::<Vec<_>>();
    assert_eq!(
        bits16(&out)?,
        want.iter().map(|&v| h(v)).collect::<Vec<_>>(),
        "index q"
    );
    Ok(())
}

/// Lattice queries and keys the way the finish kernels leave them.
struct IndexCase {
    tokens: usize,
    cap: usize,
    ratio: usize,
    q: Vec<f32>,
    w: Vec<f32>,
    keys: Vec<f32>,
    pos: Vec<usize>,
    slot: Vec<usize>,
}

impl IndexCase {
    fn new(
        rng: &mut Rng,
        pos: Vec<usize>,
        slot: Vec<usize>,
        slots: usize,
        cap: usize,
        ratio: usize,
        ties: bool,
    ) -> Self {
        let tokens = pos.len();
        let lattice = |rng: &mut Rng, rows: usize| {
            let mut v = (0..rows)
                .flat_map(|_| rng.row(128, 8, 1.0))
                .collect::<Vec<_>>();
            for row in v.chunks_exact_mut(128) {
                r::fp4_roundtrip_e8m0(row);
            }
            rounded(&mut v);
            v
        };
        let mut q = lattice(rng, tokens * 32);
        let mut keys = lattice(rng, slots * cap);
        if ties {
            for k in 5..slots * cap {
                if k % 5 != 0 {
                    let src = k % 5;
                    keys.copy_within(src * 128..(src + 1) * 128, k * 128);
                }
            }
            for t in (0..tokens).step_by(3) {
                q[t * 4096..(t + 1) * 4096].fill(0.0);
            }
        }
        let w = (0..tokens * 32).map(|_| (rng.unit() - 0.3) * 4.0).collect();
        Self {
            tokens,
            cap,
            ratio,
            q,
            w,
            keys,
            pos,
            slot,
        }
    }

    fn vis(&self, t: usize) -> usize {
        ((self.pos[t] + 1) / self.ratio).min(self.cap)
    }

    fn scaled_w(w: &[f32]) -> Vec<f32> {
        w.iter().map(|v| v * (1.0 / 64.0)).collect()
    }

    fn scores(
        &self,
        t: usize,
        w: &[f32],
        q: &[f32],
        positions: impl Iterator<Item = usize>,
    ) -> Vec<f32> {
        let w = Self::scaled_w(&w[t * 32..(t + 1) * 32]);
        positions
            .map(|p| {
                let at = (self.slot[t] * self.cap + p) * 128;
                r::index_score(&q[t * 4096..(t + 1) * 4096], &self.keys[at..at + 128], &w)
            })
            .collect()
    }
}

struct IndexDev {
    iq: Tensor,
    w: Tensor,
    kcache: Tensor,
    pos: Tensor,
    slot: Tensor,
}

fn upload(
    case: &IndexCase,
    q: &[f32],
    w: &[f32],
    device: &Device,
    slots: usize,
) -> Result<IndexDev> {
    Ok(IndexDev {
        iq: f16t(q, &[case.tokens, 32, 128], device)?,
        w: f32t(w.to_vec(), &[case.tokens, 32], device)?,
        kcache: f16t(&case.keys, &[slots, case.cap, 128], device)?,
        pos: i32t(&case.pos, device)?,
        slot: i32t(&case.slot, device)?,
    })
}

fn rows_i32(t: &Tensor, rows: usize) -> Result<Vec<Vec<i32>>> {
    Ok(t.to_vec2::<i32>()?.into_iter().take(rows).collect())
}

fn check_full(
    name: &str,
    case: &IndexCase,
    slots: usize,
    group: TileGroup,
    role: IndexRole,
) -> Result<()> {
    let device = device()?;
    let dev = upload(case, &case.q, &case.w, &device, slots)?;
    let scratch = IndexScratch::new(&device, case.tokens, case.cap)?;
    let selected = Tensor::zeros((case.tokens, 512), DType::I32, &device)?;
    index_select(
        role,
        &IndexInputs {
            iq: &dev.iq,
            w: &dev.w,
            kcache: &dev.kcache,
            meta: TokenMeta {
                pos: &dev.pos,
                slot: &dev.slot,
            },
            ratio: Ratio::try_from(case.ratio)?,
            group,
        },
        &scratch,
        &selected,
    )?;
    let got = rows_i32(&selected, case.tokens)?;
    let cand = rows_i32(scratch.candidates(), case.tokens)?;
    for t in 0..case.tokens {
        let scores = case.scores(t, &case.w, &case.q, 0..case.vis(t));
        assert_eq!(got[t], r::topk(&scores, 512), "{name}: token {t} selection");
        if role == IndexRole::CandidateSource {
            assert_eq!(
                cand[t],
                r::candidate_blocks(&scores),
                "{name}: token {t} candidate blocks"
            );
        }
    }
    Ok(())
}

#[test]
fn index_select_matches_reference_for_decode_batches() -> Result<()> {
    let mut rng = Rng(100);
    for tokens in 1..=8 {
        let cap = 3000;
        let pos = (0..tokens)
            .map(|_| cap * 2 - 1 - rng.below(cap * 2 / 3))
            .collect::<Vec<_>>();
        let case = IndexCase::new(&mut rng, pos, (0..tokens).collect(), tokens, cap, 2, false);
        check_full(
            &format!("decode r2 T={tokens}"),
            &case,
            tokens,
            TileGroup::Decode,
            IndexRole::Full,
        )?;
    }
    let pos = (0..8)
        .map(|_| 5000 - 1 - rng.below(900))
        .collect::<Vec<_>>();
    let case = IndexCase::new(&mut rng, pos, (0..8).collect(), 8, 5000, 1, true);
    check_full(
        "decode r1 T=8 ties",
        &case,
        8,
        TileGroup::Decode,
        IndexRole::CandidateSource,
    )?;
    let case = IndexCase::new(&mut rng, vec![30], vec![0], 1, 100, 2, false);
    check_full(
        "decode r2 short",
        &case,
        1,
        TileGroup::Decode,
        IndexRole::CandidateSource,
    )?;
    Ok(())
}

#[test]
fn index_select_matches_reference_for_prefill_chunks() -> Result<()> {
    let mut rng = Rng(200);
    let (tokens, cap) = (37, 1500);
    let pos = (0..tokens)
        .map(|t| cap * 2 - tokens + t)
        .collect::<Vec<_>>();
    let case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, 2, false);
    check_full(
        "prefill r2 T=37",
        &case,
        1,
        TileGroup::Prefill,
        IndexRole::CandidateSource,
    )?;
    let (tokens, cap) = (64, 2500);
    let pos = (0..tokens).map(|t| cap - tokens + t).collect::<Vec<_>>();
    let case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, 1, true);
    check_full(
        "prefill r1 T=64 ties",
        &case,
        1,
        TileGroup::Prefill,
        IndexRole::Full,
    )?;
    Ok(())
}

#[test]
fn a_token_selects_the_same_alone_and_in_a_batch() -> Result<()> {
    let mut rng = Rng(300);
    let (cap, tokens) = (4000, 8);
    let pos = (0..tokens)
        .map(|_| cap * 2 - 1 - rng.below(2000))
        .collect::<Vec<_>>();
    let case = IndexCase::new(&mut rng, pos, (0..tokens).collect(), tokens, cap, 2, false);
    let device = device()?;
    let batch = {
        let dev = upload(&case, &case.q, &case.w, &device, tokens)?;
        let scratch = IndexScratch::new(&device, tokens, cap)?;
        let selected = Tensor::zeros((tokens, 512), DType::I32, &device)?;
        index_select(
            IndexRole::Full,
            &IndexInputs {
                iq: &dev.iq,
                w: &dev.w,
                kcache: &dev.kcache,
                meta: TokenMeta {
                    pos: &dev.pos,
                    slot: &dev.slot,
                },
                ratio: Ratio::Two,
                group: TileGroup::Decode,
            },
            &scratch,
            &selected,
        )?;
        rows_i32(&selected, tokens)?
    };
    for t in 0..tokens {
        let single = IndexCase {
            tokens: 1,
            cap,
            ratio: 2,
            q: case.q[t * 4096..(t + 1) * 4096].to_vec(),
            w: case.w[t * 32..(t + 1) * 32].to_vec(),
            keys: case.keys[t * cap * 128..(t + 1) * cap * 128].to_vec(),
            pos: vec![case.pos[t]],
            slot: vec![0],
        };
        let dev = upload(&single, &single.q, &single.w, &device, 1)?;
        let scratch = IndexScratch::new(&device, 1, cap)?;
        let selected = Tensor::zeros((1, 512), DType::I32, &device)?;
        index_select(
            IndexRole::Full,
            &IndexInputs {
                iq: &dev.iq,
                w: &dev.w,
                kcache: &dev.kcache,
                meta: TokenMeta {
                    pos: &dev.pos,
                    slot: &dev.slot,
                },
                ratio: Ratio::Two,
                group: TileGroup::Decode,
            },
            &scratch,
            &selected,
        )?;
        assert_eq!(rows_i32(&selected, 1)?[0], batch[t], "token {t}");
    }
    Ok(())
}

#[test]
fn reindex_scores_only_the_candidate_blocks() -> Result<()> {
    let device = device()?;
    let mut rng = Rng(400);
    let (tokens, cap) = (2, 20_000);
    let pos = (0..tokens)
        .map(|_| cap - 1 - rng.below(1500))
        .collect::<Vec<_>>();
    let case = IndexCase::new(&mut rng, pos, (0..tokens).collect(), tokens, cap, 1, false);
    let source = upload(&case, &case.q, &case.w, &device, tokens)?;
    let scratch = IndexScratch::new(&device, tokens, cap)?;
    let selected = Tensor::zeros((tokens, 512), DType::I32, &device)?;
    index_select(
        IndexRole::CandidateSource,
        &IndexInputs {
            iq: &source.iq,
            w: &source.w,
            kcache: &source.kcache,
            meta: TokenMeta {
                pos: &source.pos,
                slot: &source.slot,
            },
            ratio: Ratio::One,
            group: TileGroup::Decode,
        },
        &scratch,
        &selected,
    )?;
    // A later layer: its own queries and weights over the source's keys.
    let mut q2 = (0..tokens * 32)
        .flat_map(|_| rng.row(128, 8, 1.0))
        .collect::<Vec<_>>();
    for row in q2.chunks_exact_mut(128) {
        r::fp4_roundtrip_e8m0(row);
    }
    rounded(&mut q2);
    let w2 = (0..tokens * 32)
        .map(|_| (rng.unit() - 0.4) * 3.0)
        .collect::<Vec<_>>();
    let later = upload(&case, &q2, &w2, &device, tokens)?;
    let reindexed = Tensor::zeros((tokens, 512), DType::I32, &device)?;
    index_select(
        IndexRole::Reindex,
        &IndexInputs {
            iq: &later.iq,
            w: &later.w,
            kcache: &later.kcache,
            meta: TokenMeta {
                pos: &later.pos,
                slot: &later.slot,
            },
            ratio: Ratio::One,
            group: TileGroup::Decode,
        },
        &scratch,
        &reindexed,
    )?;
    let got = rows_i32(&reindexed, tokens)?;
    let source_picks = rows_i32(&selected, tokens)?;
    for t in 0..tokens {
        let vis = case.vis(t);
        let source_scores = case.scores(t, &case.w, &case.q, 0..vis);
        assert_eq!(
            source_picks[t],
            r::topk(&source_scores, 512),
            "source token {t}"
        );
        let blocks = r::candidate_blocks(&source_scores);
        assert!(
            blocks.iter().filter(|&&b| b >= 0).count() == r::CAND_BLOCKS,
            "the pool is full"
        );
        let positions = blocks
            .iter()
            .filter(|&&b| b >= 0)
            .flat_map(|&b| (b as usize * 8..b as usize * 8 + 8).filter(|&p| p < vis))
            .collect::<Vec<_>>();
        let scores = case.scores(t, &w2, &q2, positions.iter().copied());
        let want = r::topk(&scores, 512)
            .into_iter()
            .map(|i| {
                if i < 0 {
                    -1
                } else {
                    positions[i as usize] as i32
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(got[t], want, "token {t}");
    }
    Ok(())
}

#[cfg(test)]
mod g5_large_index {
    use super::*;
    use mistralrs_core::dsv41_idx::{plan_topk, TopkPlan, INDEX_DIM, INDEX_HEADS, TOPK};

    const SPLIT_CHUNK: usize = 8192;
    const SPLIT_LIMIT: usize = 131_072;
    const ABOVE_SPLIT_LIMIT: usize = SPLIT_LIMIT + 1;
    const CONTEXT_256K: usize = 262_144;
    const TAIL_WINNERS: usize = 8;
    const TIE_STRIDE: usize = 256;
    const WEIGHT_SCALE: f32 = 64.0;
    const SELECTED_POISON: i32 = -1;

    fn score(position: usize, cap: usize, row: usize) -> f32 {
        let tail = position >= cap - TAIL_WINNERS;
        match row {
            0 => {
                if tail {
                    3.0
                } else {
                    1.0
                }
            }
            1 => 0.0,
            2 => {
                if tail {
                    3.0
                } else if position.is_multiple_of(TIE_STRIDE) {
                    2.0
                } else {
                    1.0
                }
            }
            3 => {
                if tail {
                    0.0
                } else {
                    -1.0
                }
            }
            _ => unreachable!(),
        }
    }

    fn check(cap: usize, tokens: usize) -> Result<()> {
        let expected_plan = TopkPlan::Split {
            splits: cap.div_ceil(SPLIT_CHUNK),
        };
        assert_eq!(plan_topk(tokens, cap), expected_plan);
        let scores = (0..tokens)
            .map(|row| (0..cap).map(|p| score(p, cap, row)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let expected = scores
            .iter()
            .map(|row| r::topk(row, TOPK))
            .collect::<Vec<_>>();
        let mut case = IndexCase {
            tokens,
            cap,
            ratio: 1,
            q: vec![0.0; tokens * INDEX_HEADS * INDEX_DIM],
            w: vec![0.0; tokens * INDEX_HEADS],
            keys: vec![0.0; cap * INDEX_DIM],
            pos: vec![cap - 1; tokens],
            slot: vec![0; tokens],
        };
        // One-hot queries and signed unit scaled weights make every prescribed score exact.
        for row in 0..tokens {
            case.q[row * INDEX_HEADS * INDEX_DIM + row] = 1.0;
            case.w[row * INDEX_HEADS] = if row == 3 {
                -WEIGHT_SCALE
            } else {
                WEIGHT_SCALE
            };
            for position in 0..cap {
                case.keys[position * INDEX_DIM + row] = scores[row][position].abs();
            }
            if row == 1 {
                assert_eq!(expected[row], (0..TOPK as i32).collect::<Vec<_>>());
            } else {
                assert!(expected[row].contains(&((cap - 1) as i32)));
            }
        }
        for row in 0..tokens {
            let weights = IndexCase::scaled_w(&case.w[row * INDEX_HEADS..(row + 1) * INDEX_HEADS]);
            let query = &case.q[row * INDEX_HEADS * INDEX_DIM..(row + 1) * INDEX_HEADS * INDEX_DIM];
            for position in [0, SPLIT_LIMIT - 1, SPLIT_LIMIT.min(cap - 1), cap - 1] {
                let key = &case.keys[position * INDEX_DIM..(position + 1) * INDEX_DIM];
                assert_eq!(r::index_score(query, key, &weights), scores[row][position]);
            }
        }
        let device = device()?;
        let dev = upload(&case, &case.q, &case.w, &device, 1)?;
        let scratch = IndexScratch::new(&device, tokens, cap)?;
        let selected = Tensor::from_vec(
            vec![SELECTED_POISON; tokens * TOPK],
            (tokens, TOPK),
            &device,
        )?;
        index_select(
            IndexRole::Full,
            &IndexInputs {
                iq: &dev.iq,
                w: &dev.w,
                kcache: &dev.kcache,
                meta: TokenMeta {
                    pos: &dev.pos,
                    slot: &dev.slot,
                },
                ratio: Ratio::One,
                group: TileGroup::Decode,
            },
            &scratch,
            &selected,
        )?;
        assert_eq!(rows_i32(&selected, tokens)?, expected, "N={cap} T={tokens}");
        eprintln!(
            "G5_IDX_BOUNDARY N={cap} T={tokens} plan={expected_plan:?} oracle_scores={}",
            scores.iter().map(Vec::len).sum::<usize>()
        );
        Ok(())
    }

    #[test]
    fn split_limit_t1() -> Result<()> {
        check(SPLIT_LIMIT, 1)
    }

    #[test]
    fn split_limit_t4() -> Result<()> {
        check(SPLIT_LIMIT, 4)
    }

    #[test]
    fn single_fallback_131073_t1() -> Result<()> {
        check(ABOVE_SPLIT_LIMIT, 1)
    }

    #[test]
    fn single_fallback_131073_t4() -> Result<()> {
        check(ABOVE_SPLIT_LIMIT, 4)
    }

    #[test]
    fn single_fallback_256k_t1() -> Result<()> {
        check(CONTEXT_256K, 1)
    }

    #[test]
    fn single_fallback_256k_t4() -> Result<()> {
        check(CONTEXT_256K, 4)
    }
}

#[cfg(test)]
mod wave3b_topk_and_mma884 {
    use super::*;
    use mistralrs_core::dsv41_idx::{
        index_k_finish, INDEX_DIM, INDEX_HEADS, PACKED_INDEX_DIM, TOPK,
    };

    #[test]
    fn topk_smem_8k_and_16k_match_reference() -> Result<()> {
        let mut rng = Rng(500);
        for (cap, tokens) in [(8_192usize, 1usize), (8_192, 65), (16_384, 8), (16_384, 65)] {
            let pos = (0..tokens)
                .map(|t| match t % 4 {
                    0 => 0,
                    1 => 300.min(cap - 1),
                    2 => cap - 3,
                    _ => cap - 1,
                })
                .collect::<Vec<_>>();
            let case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, 1, true);
            check_full(
                &format!("topk_smem cap={cap} T={tokens}"),
                &case,
                1,
                TileGroup::Decode,
                IndexRole::Full,
            )?;
        }
        Ok(())
    }

    #[test]
    fn want_blocks_split_32k_matches_reference() -> Result<()> {
        let mut rng = Rng(510);
        let cap = 262_144usize;
        let tokens = 2usize;
        let pos = vec![cap - 1, cap - 9];
        let case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, 1, false);
        check_full(
            "want_blocks Split(4) 256K",
            &case,
            1,
            TileGroup::Decode,
            IndexRole::CandidateSource,
        )
    }

    #[test]
    fn hierarchical_topk_edge_cases_match_reference() -> Result<()> {
        let mut rng = Rng(520);
        for cap in [32_768usize, 65_536] {
            for role in [IndexRole::CandidateSource, IndexRole::Full] {
                let tokens = 6usize;
                let ratio = 2usize;
                let pos = vec![
                    0,
                    203 * ratio - 1,
                    513 * ratio - 1,
                    4_105 * ratio - 1,
                    (cap - 7) * ratio - 1,
                    cap * ratio - 1,
                ];
                let mut case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, ratio, true);
                case.q[4096..8192].fill(0.0);
                check_full(
                    &format!("hier {role:?} cap={cap} decode"),
                    &case,
                    1,
                    TileGroup::Decode,
                    role,
                )?;
            }
        }
        // Prefill T=65 exercises Single hierarchical top-k (> SPLIT_MAX_TOKENS) with analytical one-hot scores.
        let device = device()?;
        let cap = 32_768usize;
        let tokens = 65usize;
        let mut q = vec![0.0f32; tokens * INDEX_HEADS * INDEX_DIM];
        let mut w = vec![0.0f32; tokens * INDEX_HEADS];
        let mut keys = vec![0.0f32; cap * INDEX_DIM];
        let mut host_scores = vec![vec![0.0f32; cap]; tokens];
        for p in 0..cap {
            keys[p * INDEX_DIM] = if p % 97 == 0 {
                4.0
            } else if p % 7 == 0 {
                1.0
            } else {
                0.0
            };
        }
        let pos = (0..tokens)
            .map(|t| match t % 5 {
                0 => 0,
                1 => 203,
                2 => 513,
                3 => 4_107,
                _ => cap - 1,
            })
            .collect::<Vec<_>>();
        for t in 0..tokens {
            q[t * INDEX_HEADS * INDEX_DIM] = 1.0;
            w[t * INDEX_HEADS] = if t % 3 == 0 { 0.0 } else { 64.0 };
            for p in 0..cap {
                host_scores[t][p] = if t % 3 == 0 { 0.0 } else { keys[p * INDEX_DIM] };
            }
        }
        let d_iq = f16t(&q, &[tokens, INDEX_HEADS, INDEX_DIM], &device)?;
        let d_w = f32t(w, &[tokens, INDEX_HEADS], &device)?;
        let d_k = f16t(&keys, &[1, cap, INDEX_DIM], &device)?;
        let d_pos = i32t(&pos, &device)?;
        let d_slot = Tensor::zeros(tokens, DType::I32, &device)?;
        let scratch = IndexScratch::new(&device, tokens, cap)?;
        let selected = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
        for role in [IndexRole::CandidateSource, IndexRole::Full] {
            index_select(
                role,
                &IndexInputs {
                    iq: &d_iq,
                    w: &d_w,
                    kcache: &d_k,
                    meta: TokenMeta {
                        pos: &d_pos,
                        slot: &d_slot,
                    },
                    ratio: Ratio::One,
                    group: TileGroup::Prefill,
                },
                &scratch,
                &selected,
            )?;
            let got = rows_i32(&selected, tokens)?;
            for t in 0..tokens {
                let vis = pos[t] + 1;
                let row = &host_scores[t][..vis];
                assert_eq!(got[t], r::topk(row, TOPK), "hier prefill {role:?} t={t}");
                if role == IndexRole::CandidateSource {
                    let cand = rows_i32(scratch.candidates(), tokens)?;
                    assert_eq!(cand[t], r::candidate_blocks(row), "hier prefill cand t={t}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mma884_packed_decode_and_reindex_match_reference() -> Result<()> {
        let device = device()?;
        let mut rng = Rng(530);
        let cap = 32_768usize;
        let rope = rope(&device)?;
        let norm_w = (0..128).map(|_| 0.5 + rng.unit()).collect::<Vec<_>>();
        let dnorm = f32t(norm_w, &[128], &device)?;
        let keys_raw = (0..cap)
            .flat_map(|_| rng.row(128, 8, 1.5))
            .collect::<Vec<_>>();
        let k_pos = i32t(&(0..cap).collect::<Vec<_>>(), &device)?;
        let k_slot = Tensor::zeros(cap, DType::I32, &device)?;
        let half_cache = Tensor::zeros((1, cap, 128), DType::F16, &device)?;
        let packed_cache = Tensor::zeros((1, cap, PACKED_INDEX_DIM), DType::U8, &device)?;
        let d_raw = f32t(keys_raw, &[cap, 128], &device)?;
        for cache in [&half_cache, &packed_cache] {
            index_k_finish(
                &d_raw,
                &dnorm,
                &rope,
                TokenMeta {
                    pos: &k_pos,
                    slot: &k_slot,
                },
                cache,
                Ratio::One,
                EPS,
            )?;
        }
        let host_keys = half_cache
            .flatten_all()?
            .to_vec1::<f16>()?
            .into_iter()
            .map(f16::to_f32)
            .collect::<Vec<_>>();
        for tokens in [1usize, 8, 64, 128] {
            let pos = (0..tokens)
                .map(|t| cap - 1 - (t * 3) % 500)
                .collect::<Vec<_>>();
            let mut case = IndexCase::new(&mut rng, pos, vec![0; tokens], 1, cap, 1, true);
            case.keys = host_keys.clone();
            let d_iq = f16t(&case.q, &[tokens, 32, 128], &device)?;
            let d_w = f32t(case.w.clone(), &[tokens, 32], &device)?;
            let d_pos = i32t(&case.pos, &device)?;
            let d_slot = i32t(&case.slot, &device)?;
            let scratch = [
                IndexScratch::new(&device, tokens, cap)?,
                IndexScratch::new(&device, tokens, cap)?,
            ];
            let cand_sel = [
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
            ];
            let reidx_sel = [
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
            ];
            for (layout, cache) in [&half_cache, &packed_cache].into_iter().enumerate() {
                index_select(
                    IndexRole::CandidateSource,
                    &IndexInputs {
                        iq: &d_iq,
                        w: &d_w,
                        kcache: cache,
                        meta: TokenMeta {
                            pos: &d_pos,
                            slot: &d_slot,
                        },
                        ratio: Ratio::One,
                        group: TileGroup::Decode,
                    },
                    &scratch[layout],
                    &cand_sel[layout],
                )?;
                index_select(
                    IndexRole::Reindex,
                    &IndexInputs {
                        iq: &d_iq,
                        w: &d_w,
                        kcache: cache,
                        meta: TokenMeta {
                            pos: &d_pos,
                            slot: &d_slot,
                        },
                        ratio: Ratio::One,
                        group: TileGroup::Decode,
                    },
                    &scratch[layout],
                    &reidx_sel[layout],
                )?;
            }
            let got_cand_half = rows_i32(&cand_sel[0], tokens)?;
            let got_cand_packed = rows_i32(&cand_sel[1], tokens)?;
            let got_reidx_half = rows_i32(&reidx_sel[0], tokens)?;
            let got_reidx_packed = rows_i32(&reidx_sel[1], tokens)?;
            assert_eq!(got_cand_packed, got_cand_half, "T={tokens} cand");
            assert_eq!(got_reidx_packed, got_reidx_half, "T={tokens} reindex");
            if tokens <= 8 {
                for t in 0..tokens {
                    let vis = case.vis(t);
                    let src_scores = case.scores(t, &case.w, &case.q, 0..vis);
                    assert_eq!(
                        got_cand_packed[t],
                        r::topk(&src_scores, TOPK),
                        "T={tokens} ref cand t={t}"
                    );
                    let blocks = r::candidate_blocks(&src_scores);
                    let positions = blocks
                        .iter()
                        .filter(|&&b| b >= 0)
                        .flat_map(|&b| (b as usize * 8..b as usize * 8 + 8).filter(|&p| p < vis))
                        .collect::<Vec<_>>();
                    let r_scores = case.scores(t, &case.w, &case.q, positions.iter().copied());
                    let want = r::topk(&r_scores, TOPK)
                        .into_iter()
                        .map(|i| {
                            if i < 0 {
                                -1
                            } else {
                                positions[i as usize] as i32
                            }
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(got_reidx_packed[t], want, "T={tokens} ref reindex t={t}");
                }
            }
        }
        Ok(())
    }
}
