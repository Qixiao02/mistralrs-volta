//! Operator tests of the DSv4.1 sparse attention kernels against an f64 reference.

use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use super::dsv41_attn::{
    decode, meta_tensor, prefill, run_rows, AttnArgs, AttnRow, AttnWorkspace, DecodeFold, HEADS,
    HEAD_DIM, PARAMS_BYTES, ROPE_DIM, TOPK, WINDOW,
};

const MAX_POS: usize = 4096;
const COMP_CAP: usize = 2048;
const SLOTS: usize = 2;
const SEQ_SLOT: usize = 1;
const ROPE_PAIRS: usize = ROPE_DIM / 2;
const NOPE_DIM: usize = HEAD_DIM - ROPE_DIM;
const ROPE_BASE: f64 = 160_000.0;
const SCALE: f64 = 0.044194173824159216;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const MAX_ROWS: usize = 8;
const SINK_STD: f64 = 0.5;
// Probability perturbation the kernel may add per entry: the f16 hi/lo split (2^-22) plus the score error the
// tensor core accumulation carries into the exponent, with margin for scores up to a few tens.
const P_REL_TOL: f64 = 1.0 / 32768.0;
const F16_MIN_NORMAL: f64 = 6.103515625e-05;
const F16_MIN_STEP: f64 = 2.98023223876953125e-08;
const F16_MANTISSA_BITS: i32 = 11;
const ABI_SOURCE: &str = include_str!("../cuda/v100/dsv41_attn.cu");

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize % n
    }
}

struct Seq {
    hist: Vec<f16>,
    comp: Vec<f16>,
    cos_sin: Vec<f32>,
    sink: Vec<f32>,
}

fn normals(rng: &mut Rng, n: usize, std: f64) -> Vec<f16> {
    (0..n).map(|_| f16::from_f64(rng.normal() * std)).collect()
}

impl Seq {
    fn new(rng: &mut Rng) -> Self {
        let mut cos_sin = vec![0f32; MAX_POS * ROPE_DIM];
        for pos in 0..MAX_POS {
            for i in 0..ROPE_PAIRS {
                let angle = pos as f64 * ROPE_BASE.powf(-2.0 * i as f64 / ROPE_DIM as f64);
                cos_sin[pos * ROPE_DIM + i] = angle.cos() as f32;
                cos_sin[pos * ROPE_DIM + ROPE_PAIRS + i] = angle.sin() as f32;
            }
        }
        Self {
            hist: normals(rng, MAX_POS * HEAD_DIM, 1.0),
            comp: normals(rng, COMP_CAP * HEAD_DIM, 1.0),
            cos_sin,
            sink: (0..HEADS)
                .map(|_| (rng.normal() * SINK_STD) as f32)
                .collect(),
        }
    }

    fn hist_row(&self, pos: usize) -> &[f16] {
        &self.hist[pos * HEAD_DIM..(pos + 1) * HEAD_DIM]
    }

    fn comp_row(&self, idx: usize) -> &[f16] {
        &self.comp[idx * HEAD_DIM..(idx + 1) * HEAD_DIM]
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    first_pos: usize,
    rows: usize,
    ring_valid: usize,
    // Number of live compressed entries per row; `None` is a window-only call.
    topk: Option<usize>,
    holes: bool,
    q_std: f64,
}

const CASES: [Case; 14] = [
    Case {
        name: "window only, full ring",
        first_pos: 1000,
        rows: 1,
        ring_valid: 127,
        topk: None,
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "window only, sequence start",
        first_pos: 5,
        rows: 1,
        ring_valid: 5,
        topk: None,
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "window only, two blocks",
        first_pos: 20,
        rows: 1,
        ring_valid: 20,
        topk: None,
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "window + 512 compressed",
        first_pos: 1000,
        rows: 1,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "window + 77 compressed + holes",
        first_pos: 1000,
        rows: 1,
        ring_valid: 127,
        topk: Some(77),
        holes: true,
        q_std: 1.0,
    },
    Case {
        name: "first token, nothing else",
        first_pos: 0,
        rows: 1,
        ring_valid: 0,
        topk: Some(0),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "large scores",
        first_pos: 1000,
        rows: 3,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 4.0,
    },
    Case {
        name: "verify T=2",
        first_pos: 1000,
        rows: 2,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "verify T=3 window only",
        first_pos: 700,
        rows: 3,
        ring_valid: 127,
        topk: None,
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "verify T=4 holes",
        first_pos: 1000,
        rows: 4,
        ring_valid: 127,
        topk: Some(300),
        holes: true,
        q_std: 1.0,
    },
    Case {
        name: "verify T=5",
        first_pos: 2049,
        rows: 5,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "verify T=8",
        first_pos: 1000,
        rows: 8,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "start of sequence T=6",
        first_pos: 3,
        rows: 6,
        ring_valid: 3,
        topk: Some(40),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "replay rows without old window",
        first_pos: 900,
        rows: 7,
        ring_valid: 0,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
];

struct Problem {
    seq: Seq,
    rows: Vec<AttnRow>,
    q: Vec<f16>,
    kv_new: Vec<f16>,
    ring: Vec<f16>,
    topk: Option<Vec<i32>>,
}

impl Problem {
    fn build(rng: &mut Rng, case: &Case) -> Self {
        let seq = Seq::new(rng);
        let q = normals(rng, case.rows * HEADS * HEAD_DIM, case.q_std);
        let mut kv_new = Vec::with_capacity(case.rows * HEAD_DIM);
        for j in 0..case.rows {
            kv_new.extend_from_slice(seq.hist_row(case.first_pos + j));
        }
        let mut ring = vec![f16::ZERO; SLOTS * WINDOW * HEAD_DIM];
        for age in 1..=case.ring_valid.min(case.first_pos) {
            let pos = case.first_pos - age;
            let at = (SEQ_SLOT * WINDOW + pos % WINDOW) * HEAD_DIM;
            ring[at..at + HEAD_DIM].copy_from_slice(seq.hist_row(pos));
        }
        let topk = case.topk.map(|live| {
            let mut rows = vec![-1i32; case.rows * TOPK];
            for j in 0..case.rows {
                let mut pool = (0..COMP_CAP as i32).collect::<Vec<_>>();
                for i in 0..live {
                    let k = i + rng.below(COMP_CAP - i);
                    pool.swap(i, k);
                }
                let mut picks = pool[..live].to_vec();
                picks.sort_unstable();
                if case.holes {
                    for pick in picks.iter_mut().step_by(7) {
                        *pick = -1;
                    }
                }
                rows[j * TOPK..j * TOPK + live].copy_from_slice(&picks);
            }
            rows
        });
        Self {
            seq,
            rows: run_rows(SEQ_SLOT, case.first_pos, case.rows, case.ring_valid),
            q,
            kv_new,
            ring,
            topk,
        }
    }

    fn entries(&self, j: usize) -> Vec<&[f16]> {
        let row = &self.rows[j];
        let mut entries = (0..row.win_len as usize)
            .map(|age| self.seq.hist_row(row.pos as usize - age))
            .collect::<Vec<_>>();
        if let Some(topk) = &self.topk {
            entries.extend(
                topk[j * TOPK..(j + 1) * TOPK]
                    .iter()
                    .filter(|&&idx| idx >= 0)
                    .map(|&idx| self.seq.comp_row(idx as usize)),
            );
        }
        entries
    }
}

fn half_ulp(v: f64) -> f64 {
    let a = v.abs();
    if a < F16_MIN_NORMAL {
        return F16_MIN_STEP;
    }
    2f64.powi(a.log2().floor() as i32 - F16_MANTISSA_BITS)
}

// f64 attention of one row: the output after the inverse RoPE and an error bound per element.
fn reference(seq: &Seq, entries: &[&[f16]], q_row: &[f16], pos: usize) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0f64; HEADS * HEAD_DIM];
    let mut slack = vec![0f64; HEADS * HEAD_DIM];
    if entries.is_empty() {
        return (out, slack);
    }
    for h in 0..HEADS {
        let q = &q_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let scores = entries
            .iter()
            .map(|e| {
                let dot = q
                    .iter()
                    .zip(e.iter())
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>();
                dot * SCALE
            })
            .collect::<Vec<_>>();
        let sink = f64::from(seq.sink[h]);
        let top = scores.iter().fold(sink, |m, &s| m.max(s));
        let den = (sink - top).exp() + scores.iter().map(|s| (s - top).exp()).sum::<f64>();
        let o = &mut out[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let b = &mut slack[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        for (e, s) in entries.iter().zip(&scores) {
            let p = (s - top).exp() / den;
            for ((ok, bk), &v) in o.iter_mut().zip(b.iter_mut()).zip(e.iter()) {
                let v = f64::from(v);
                *ok += p * v;
                *bk += P_REL_TOL * p * v.abs();
            }
        }
        for i in 0..ROPE_PAIRS {
            let c = f64::from(seq.cos_sin[pos * ROPE_DIM + i]);
            let s = f64::from(seq.cos_sin[pos * ROPE_DIM + ROPE_PAIRS + i]);
            let (k0, k1) = (NOPE_DIM + 2 * i, NOPE_DIM + 2 * i + 1);
            let (x0, x1) = (o[k0], o[k1]);
            o[k0] = x0 * c + x1 * s;
            o[k1] = x1 * c - x0 * s;
            let (b0, b1) = (b[k0], b[k1]);
            b[k0] = c.abs() * b0 + s.abs() * b1;
            b[k1] = c.abs() * b1 + s.abs() * b0;
        }
    }
    (out, slack)
}

struct Gpu {
    device: Device,
    q: Tensor,
    kv_new: Tensor,
    ring: Tensor,
    comp: Tensor,
    topk: Option<Tensor>,
    sink: Tensor,
    cos_sin: Tensor,
    ws: AttnWorkspace,
}

impl Gpu {
    fn upload(device: &Device, pr: &Problem, rows: usize) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            q: Tensor::from_vec(pr.q.clone(), (rows, HEADS, HEAD_DIM), device)?,
            kv_new: Tensor::from_vec(pr.kv_new.clone(), (rows, HEAD_DIM), device)?,
            ring: Tensor::from_vec(pr.ring.clone(), (SLOTS, WINDOW, HEAD_DIM), device)?,
            comp: Tensor::from_vec(pr.seq.comp.clone(), (1, COMP_CAP, HEAD_DIM), device)?
                .broadcast_as((SLOTS, COMP_CAP, HEAD_DIM))?
                .contiguous()?,
            topk: pr
                .topk
                .as_ref()
                .map(|t| Tensor::from_vec(t.clone(), (rows, TOPK), device))
                .transpose()?,
            sink: Tensor::from_vec(pr.seq.sink.clone(), HEADS, device)?,
            cos_sin: Tensor::from_vec(pr.seq.cos_sin.clone(), (MAX_POS, ROPE_DIM), device)?,
            ws: AttnWorkspace::new(device, MAX_ROWS)?,
        })
    }

    // Rows `from .. from + n` of the upload with the given meta, through the decode or the prefill kernels.
    fn call(
        &self,
        prefill_kernel: bool,
        from: usize,
        n: usize,
        meta: &[AttnRow],
        with_ring: bool,
    ) -> Result<Vec<f16>> {
        let meta = meta_tensor(meta, &self.device)?;
        let out = Tensor::zeros((n, HEADS, HEAD_DIM), DType::F16, &self.device)?;
        let topk = self
            .topk
            .as_ref()
            .map(|t| t.narrow(0, from, n))
            .transpose()?;
        let args = AttnArgs {
            q: &self.q.narrow(0, from, n)?,
            kv_new: &self.kv_new.narrow(0, from, n)?,
            ring: with_ring.then_some(&self.ring),
            comp: topk.as_ref().map(|_| &self.comp),
            topk: topk.as_ref(),
            meta: &meta,
            sink: &self.sink,
            cos_sin: &self.cos_sin,
            fold: DecodeFold::default(),
        };
        if prefill_kernel {
            prefill(&args, &out)?;
        } else {
            decode(&args, &self.ws, &out)?;
        }
        out.flatten_all()?.to_vec1::<f16>()
    }

    fn run(&self, from: usize, n: usize, meta: &[AttnRow], with_ring: bool) -> Result<Vec<f16>> {
        self.call(false, from, n, meta, with_ring)
    }

    fn run_prefill(
        &self,
        from: usize,
        n: usize,
        meta: &[AttnRow],
        with_ring: bool,
    ) -> Result<Vec<f16>> {
        self.call(true, from, n, meta, with_ring)
    }
}

// Checks the rows `picks` of `got` (the first rows.len() rows of the problem) against the reference.
fn check_rows(pr: &Problem, got: &[f16], what: &str, picks: &[usize]) {
    for &j in picks {
        let got_row = &got[j * HEADS * HEAD_DIM..(j + 1) * HEADS * HEAD_DIM];
        let entries = pr.entries(j);
        let q_row = &pr.q[j * HEADS * HEAD_DIM..(j + 1) * HEADS * HEAD_DIM];
        let (want, slack) = reference(&pr.seq, &entries, q_row, pr.rows[j].pos as usize);
        let mut worst = 0f64;
        for (i, (g, w)) in got_row.iter().zip(&want).enumerate() {
            let g = f64::from(*g);
            assert!(g.is_finite(), "{what}: row {j} element {i} is not finite");
            let bound = half_ulp(*w) + slack[i];
            let ratio = (g - w).abs() / bound;
            worst = worst.max(ratio);
            assert!(
                ratio <= 1.0,
                "{what}: row {j} element {i}: got {g}, want {w}, bound {bound}"
            );
        }
        eprintln!("{what}: row {j} worst error / bound = {worst:.3}");
    }
}

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn params_layout_matches_cuda_abi() {
    assert!(ABI_SOURCE.contains(&format!("constexpr size_t PARAMS_BYTES = {PARAMS_BYTES};")));
    assert_eq!(size_of::<AttnRow>(), 16);
}

#[test]
fn run_rows_bound_the_window_by_what_exists() {
    let rows = run_rows(3, 5, 4, 5);
    assert_eq!(
        rows.iter().map(|r| r.win_len).collect::<Vec<_>>(),
        [6, 7, 8, 9]
    );
    assert_eq!(
        rows.iter().map(|r| r.chain).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let rows = run_rows(0, 1000, 3, WINDOW);
    assert!(rows
        .iter()
        .all(|r| r.win_len == WINDOW as i32 && r.slot == 0));
    let rows = run_rows(0, 900, 3, 0);
    assert_eq!(
        rows.iter().map(|r| r.win_len).collect::<Vec<_>>(),
        [1, 2, 3]
    );
}

#[test]
fn decode_matches_f64_reference_and_ignores_batch_shape() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED);
    for case in CASES {
        let pr = Problem::build(&mut rng, &case);
        let gpu = Gpu::upload(&device, &pr, case.rows)?;
        let batched = gpu.run(0, case.rows, &pr.rows, true)?;
        check_rows(
            &pr,
            &batched,
            case.name,
            &(0..case.rows).collect::<Vec<_>>(),
        );
        // The same rows one at a time, each appended to the ring before the next, must agree bit for bit.
        let fresh = Tensor::from_vec(pr.ring.clone(), (SLOTS, WINDOW, HEAD_DIM), &device)?;
        let gpu = Gpu { ring: fresh, ..gpu };
        for j in 0..case.rows {
            let mut row = pr.rows[j];
            row.chain = 0;
            let single = gpu.run(j, 1, &[row], true)?;
            assert_eq!(
                bits(&single),
                bits(&batched[j * HEADS * HEAD_DIM..(j + 1) * HEADS * HEAD_DIM]),
                "{}: row {j} differs between a batch of {} and a batch of 1",
                case.name,
                case.rows
            );
        }
        let ring = gpu.ring.flatten_all()?.to_vec1::<f16>()?;
        for j in 0..case.rows {
            let at = (SEQ_SLOT * WINDOW + (case.first_pos + j) % WINDOW) * HEAD_DIM;
            assert_eq!(
                bits(&ring[at..at + HEAD_DIM]),
                bits(&pr.kv_new[j * HEAD_DIM..(j + 1) * HEAD_DIM]),
                "{}: row {j} was not appended to the ring",
                case.name
            );
        }
    }
    Ok(())
}

#[test]
fn window_that_reads_no_ring_runs_without_one() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 1);
    let case = Case {
        name: "replay without ring",
        first_pos: 900,
        rows: 6,
        ring_valid: 0,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    };
    let pr = Problem::build(&mut rng, &case);
    let gpu = Gpu::upload(&device, &pr, case.rows)?;
    let got = gpu.run(0, case.rows, &pr.rows, false)?;
    check_rows(&pr, &got, case.name, &(0..case.rows).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn padding_and_empty_rows_write_zeros_and_no_nan() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 2);
    let case = Case {
        name: "padding",
        first_pos: 1000,
        rows: 3,
        ring_valid: 127,
        // Window only, so a row without window entries has nothing left to attend to.
        topk: None,
        holes: false,
        q_std: 1.0,
    };
    let pr = Problem::build(&mut rng, &case);
    let gpu = Gpu::upload(&device, &pr, case.rows)?;
    let empty = AttnRow {
        pos: 1001,
        win_len: 0,
        slot: SEQ_SLOT as i32,
        chain: 0,
    };
    let meta = [pr.rows[0], AttnRow::PADDING, empty];
    let got = gpu.run(0, case.rows, &meta, true)?;
    let row = HEADS * HEAD_DIM;
    assert!(
        got[row..].iter().all(|v| *v == f16::ZERO),
        "padding and empty rows must be 0"
    );
    check_rows(&pr, &got[..row], case.name, &[0]);
    let ring = gpu.ring.flatten_all()?.to_vec1::<f16>()?;
    let slot_bits = |slot: usize, ring: &[f16]| {
        let at = (SEQ_SLOT * WINDOW + slot) * HEAD_DIM;
        bits(&ring[at..at + HEAD_DIM])
    };
    // A padding row would have appended into slot 127; a row with a position appends even when it reads nothing.
    assert_eq!(
        slot_bits(WINDOW - 1, &ring),
        slot_bits(WINDOW - 1, &pr.ring)
    );
    assert_eq!(
        slot_bits(1001 % WINDOW, &ring),
        bits(&pr.kv_new[2 * HEAD_DIM..3 * HEAD_DIM])
    );
    Ok(())
}

#[test]
fn out_of_range_compressed_entries_count_as_unreachable() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 3);
    let case = CASES[4];
    let mut pr = Problem::build(&mut rng, &case);
    let clean = Gpu::upload(&device, &pr, case.rows)?.run(0, case.rows, &pr.rows, true)?;
    let topk = pr.topk.as_mut().expect("compressed case");
    for (i, idx) in topk.iter_mut().enumerate().filter(|(_, v)| **v < 0) {
        if i % 3 == 0 {
            *idx = (COMP_CAP + i) as i32;
        }
    }
    let dirty = Gpu::upload(&device, &pr, case.rows)?.run(0, case.rows, &pr.rows, true)?;
    assert_eq!(bits(&clean), bits(&dirty));
    Ok(())
}

const PREFILL_CASES: [Case; 5] = [
    Case {
        name: "prefill 40 rows",
        first_pos: 1000,
        rows: 40,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "prefill window only",
        first_pos: 1000,
        rows: 40,
        ring_valid: 127,
        topk: None,
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "prefill from sequence start",
        first_pos: 0,
        rows: 30,
        ring_valid: 0,
        topk: Some(33),
        holes: true,
        q_std: 1.0,
    },
    Case {
        name: "prefill replay rows",
        first_pos: 900,
        rows: 150,
        ring_valid: 0,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    },
    Case {
        name: "prefill 300 rows",
        first_pos: 2000,
        rows: 300,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: true,
        q_std: 1.0,
    },
];
const PICKED_ROWS: [usize; 8] = [0, 1, 2, 29, 127, 128, 129, 299];

#[test]
fn prefill_matches_f64_reference_and_fills_the_ring_tail() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 4);
    for case in PREFILL_CASES {
        let pr = Problem::build(&mut rng, &case);
        let gpu = Gpu::upload(&device, &pr, case.rows)?;
        let got = gpu.run_prefill(0, case.rows, &pr.rows, true)?;
        let picks = PICKED_ROWS
            .iter()
            .copied()
            .filter(|&j| j < case.rows)
            .chain([case.rows - 1])
            .collect::<Vec<_>>();
        check_rows(&pr, &got, case.name, &picks);
        let ring = gpu.ring.flatten_all()?.to_vec1::<f16>()?;
        let mut expected = pr.ring.clone();
        for j in case.rows.saturating_sub(WINDOW)..case.rows {
            let at = (SEQ_SLOT * WINDOW + (case.first_pos + j) % WINDOW) * HEAD_DIM;
            expected[at..at + HEAD_DIM]
                .copy_from_slice(&pr.kv_new[j * HEAD_DIM..(j + 1) * HEAD_DIM]);
        }
        assert_eq!(
            bits(&ring),
            bits(&expected),
            "{}: ring after the chunk",
            case.name
        );
    }
    Ok(())
}

#[test]
fn prefill_rows_do_not_depend_on_the_chunk_boundaries() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 5);
    let case = PREFILL_CASES[4];
    let pr = Problem::build(&mut rng, &case);
    let whole = Gpu::upload(&device, &pr, case.rows)?;
    let want = whole.run_prefill(0, case.rows, &pr.rows, true)?;
    let ring_whole = whole.ring.flatten_all()?.to_vec1::<f16>()?;
    for split in [1, 77, 128, 129, 250] {
        let gpu = Gpu {
            ring: Tensor::from_vec(pr.ring.clone(), (SLOTS, WINDOW, HEAD_DIM), &device)?,
            ..Gpu::upload(&device, &pr, case.rows)?
        };
        let mut rebased = pr.rows[split..].to_vec();
        for row in &mut rebased {
            row.chain -= split as i32;
        }
        let first = gpu.run_prefill(0, split, &pr.rows[..split], true)?;
        let second = gpu.run_prefill(split, case.rows - split, &rebased, true)?;
        let got = [first, second].concat();
        assert_eq!(bits(&got), bits(&want), "split at {split}");
        let ring = gpu.ring.flatten_all()?.to_vec1::<f16>()?;
        assert_eq!(
            bits(&ring),
            bits(&ring_whole),
            "ring after split at {split}"
        );
    }
    Ok(())
}

#[test]
fn prefill_padding_rows_write_zeros() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 6);
    let case = PREFILL_CASES[0];
    let pr = Problem::build(&mut rng, &case);
    let gpu = Gpu::upload(&device, &pr, case.rows)?;
    let mut meta = pr.rows.clone();
    meta[3] = AttnRow::PADDING;
    let got = gpu.run_prefill(0, case.rows, &meta, true)?;
    let row = HEADS * HEAD_DIM;
    assert!(got[3 * row..4 * row].iter().all(|v| *v == f16::ZERO));
    check_rows(&pr, &got, case.name, &[2, 4]);
    Ok(())
}

#[test]
fn rows_of_different_sequences_read_and_fill_their_own_slots() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 7);
    let case = Case {
        name: "two sequences",
        first_pos: 1000,
        rows: 1,
        ring_valid: 127,
        topk: Some(TOPK),
        holes: false,
        q_std: 1.0,
    };
    let a = Problem::build(&mut rng, &case);
    let mut b = Problem::build(
        &mut rng,
        &Case {
            first_pos: 1500,
            ..case
        },
    );
    // The sink and the rope table belong to the layer, not the sequence.
    b.seq.sink = a.seq.sink.clone();
    let ring_slot = |p: &Problem| {
        let at = SEQ_SLOT * WINDOW * HEAD_DIM;
        p.ring[at..at + WINDOW * HEAD_DIM].to_vec()
    };
    let (slot_a, slot_b) = (0usize, 1usize);
    let ring = Tensor::from_vec(
        [ring_slot(&a), ring_slot(&b)].concat(),
        (SLOTS, WINDOW, HEAD_DIM),
        &device,
    )?;
    let comp = Tensor::from_vec(
        [a.seq.comp.clone(), b.seq.comp.clone()].concat(),
        (SLOTS, COMP_CAP, HEAD_DIM),
        &device,
    )?;
    let topk = [a.topk.clone(), b.topk.clone()]
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
    let mut meta = vec![a.rows[0], b.rows[0]];
    meta[0].slot = slot_a as i32;
    meta[1].slot = slot_b as i32;
    let out = Tensor::zeros((2, HEADS, HEAD_DIM), DType::F16, &device)?;
    let args = AttnArgs {
        q: &Tensor::from_vec(
            [a.q.clone(), b.q.clone()].concat(),
            (2, HEADS, HEAD_DIM),
            &device,
        )?,
        kv_new: &Tensor::from_vec(
            [a.kv_new.clone(), b.kv_new.clone()].concat(),
            (2, HEAD_DIM),
            &device,
        )?,
        ring: Some(&ring),
        comp: Some(&comp),
        topk: Some(&Tensor::from_vec(topk, (2, TOPK), &device)?),
        meta: &meta_tensor(&meta, &device)?,
        sink: &Tensor::from_vec(a.seq.sink.clone(), HEADS, &device)?,
        cos_sin: &Tensor::from_vec(a.seq.cos_sin.clone(), (MAX_POS, ROPE_DIM), &device)?,
        fold: DecodeFold::default(),
    };
    decode(&args, &AttnWorkspace::new(&device, MAX_ROWS)?, &out)?;
    let got = out.flatten_all()?.to_vec1::<f16>()?;
    let row = HEADS * HEAD_DIM;
    check_rows(&a, &got[..row], "sequence in slot 0", &[0]);
    check_rows(&b, &got[row..], "sequence in slot 1", &[0]);
    let ring = ring.flatten_all()?.to_vec1::<f16>()?;
    for (slot, p) in [(slot_a, &a), (slot_b, &b)] {
        let at = (slot * WINDOW + p.rows[0].pos as usize % WINDOW) * HEAD_DIM;
        assert_eq!(
            bits(&ring[at..at + HEAD_DIM]),
            bits(&p.kv_new[..HEAD_DIM]),
            "slot {slot} ring append"
        );
    }
    Ok(())
}

#[test]
fn packed_kv_matches_f16_in_prefill_and_decode() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let cap = 33;
    let rows = 3;
    let scale_group = 16;
    let code_bytes = HEAD_DIM / 2;
    let row_bytes = code_bytes + HEAD_DIM / scale_group;
    let magnitudes = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let mut packed = vec![0u8; SLOTS * cap * row_bytes];
    let mut expanded = Vec::with_capacity(SLOTS * cap * HEAD_DIM);
    for (row, payload) in packed.chunks_exact_mut(row_bytes).enumerate() {
        for group in 0..HEAD_DIM / scale_group {
            let s = (row * 3 + group * 5) % 126 + 1;
            payload[code_bytes + group] = s as u8;
            let scale = if s < 8 {
                s as f32 / 512.
            } else {
                (1. + (s % 8) as f32 / 8.) * 2f32.powi((s / 8) as i32 - 7)
            };
            for i in 0..scale_group {
                let code = (row + group + i) % 16;
                let channel = group * scale_group + i;
                payload[channel / 2] |= (code as u8) << (4 * (channel % 2));
                let v = magnitudes[code & 7] * scale;
                expanded.push(f16::from_f32(if code & 8 == 0 { v } else { -v }));
            }
        }
    }
    let comp = Tensor::from_vec(expanded, (SLOTS, cap, HEAD_DIM), &device)?;
    let packed = Tensor::from_vec(packed, (SLOTS, cap, row_bytes), &device)?;
    let mut topk = vec![-1i32; rows * TOPK];
    for (r, picks) in topk.chunks_exact_mut(TOPK).take(2).enumerate() {
        for (i, pick) in picks.iter_mut().take(cap + 1).enumerate() {
            if i % 5 != r {
                *pick = i as i32;
            }
        }
    }
    let mut rng = Rng(SEED);
    let q = normals(&mut rng, rows * HEADS * HEAD_DIM, 0.002);
    let mut cos_sin = vec![0f32; ROPE_DIM];
    cos_sin[..ROPE_PAIRS].fill(1.);
    let meta = [
        run_rows(0, 0, 1, 0)[0],
        run_rows(1, 0, 1, 0)[0],
        AttnRow::PADDING,
    ];
    let args = AttnArgs {
        q: &Tensor::from_vec(q, (rows, HEADS, HEAD_DIM), &device)?,
        kv_new: &Tensor::zeros((rows, HEAD_DIM), DType::F16, &device)?,
        ring: None,
        comp: Some(&comp),
        topk: Some(&Tensor::from_vec(topk, (rows, TOPK), &device)?),
        meta: &meta_tensor(&meta, &device)?,
        sink: &Tensor::zeros(HEADS, DType::F32, &device)?,
        cos_sin: &Tensor::from_vec(cos_sin, (1, ROPE_DIM), &device)?,
        fold: DecodeFold::default(),
    };
    let ws = AttnWorkspace::new(&device, rows)?;
    let out = Tensor::zeros((rows, HEADS, HEAD_DIM), DType::F16, &device)?;
    let run = |prefill_kernel, args: &AttnArgs<'_>| -> Result<Vec<u16>> {
        if prefill_kernel {
            prefill(args, &out)?;
        } else {
            decode(args, &ws, &out)?;
        }
        Ok(bits(&out.flatten_all()?.to_vec1::<f16>()?))
    };
    let packed_args = AttnArgs {
        comp: Some(&packed),
        ..args
    };
    for prefill_kernel in [false, true] {
        assert_eq!(
            run(prefill_kernel, &args)?,
            run(prefill_kernel, &packed_args)?
        );
    }
    Ok(())
}

#[test]
fn decode_refuses_more_rows_than_the_workspace_holds() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut rng = Rng(SEED ^ 8);
    let case = CASES[7];
    let pr = Problem::build(&mut rng, &case);
    let gpu = Gpu {
        ws: AttnWorkspace::new(&device, 1)?,
        ..Gpu::upload(&device, &pr, case.rows)?
    };
    assert!(gpu.run(0, case.rows, &pr.rows, true).is_err());
    Ok(())
}

// The decode kernel's folded query rotation and output FP8 round trip give the bits of the standalone kernels they replace.
#[test]
fn folded_rope_and_fp8_match_the_standalone_kernels() -> Result<()> {
    use super::{
        dsv41_idx::{fp8_roundtrip, head_finish, HeadMode, RopeTable},
        dsv41_idx_ref::{inv_freq, rope_table, RopeParams},
    };

    let device = Device::new_cuda(0)?;
    let freqs = inv_freq(&RopeParams {
        base: ROPE_BASE,
        yarn: None,
    });
    let pairs = rope_table(&freqs, MAX_POS);
    let mut cos_sin = vec![0f32; MAX_POS * ROPE_DIM];
    for pos in 0..MAX_POS {
        for i in 0..ROPE_PAIRS {
            cos_sin[pos * ROPE_DIM + i] = pairs[(pos * ROPE_PAIRS + i) * 2];
            cos_sin[pos * ROPE_DIM + ROPE_PAIRS + i] = pairs[(pos * ROPE_PAIRS + i) * 2 + 1];
        }
    }
    let rope = RopeTable::from_inv_freq(&device, &freqs, MAX_POS)?;
    for (index, case_at) in [1usize, 3, 4, 7, 11, 13].into_iter().enumerate() {
        let case = CASES[case_at];
        let mut rng = Rng(SEED ^ (100 + index as u64));
        let pr = Problem::build(&mut rng, &case);
        let gpu = Gpu {
            cos_sin: Tensor::from_vec(cos_sin.clone(), (MAX_POS, ROPE_DIM), &device)?,
            ..Gpu::upload(&device, &pr, case.rows)?
        };
        let meta = meta_tensor(&pr.rows, &device)?;
        let positions: Vec<i32> = pr.rows.iter().map(|row| row.pos).collect();
        let positions = Tensor::from_vec(positions, case.rows, &device)?;
        let launch = |q: &Tensor, fold: DecodeFold| -> Result<Tensor> {
            let ring = gpu.ring.copy()?;
            let out = Tensor::zeros((case.rows, HEADS, HEAD_DIM), DType::F16, &device)?;
            let args = AttnArgs {
                q,
                kv_new: &gpu.kv_new,
                ring: Some(&ring),
                comp: gpu.topk.as_ref().map(|_| &gpu.comp),
                topk: gpu.topk.as_ref(),
                meta: &meta,
                sink: &gpu.sink,
                cos_sin: &gpu.cos_sin,
                fold,
            };
            decode(&args, &gpu.ws, &out)?;
            Ok(out)
        };
        let rotated = gpu.q.copy()?;
        head_finish(&rotated, &rope, &positions, HeadMode::QueryRope)?;
        let apart = launch(&rotated, DecodeFold::default())?;
        let flat = apart.reshape((case.rows * HEADS, HEAD_DIM))?;
        fp8_roundtrip(&flat, &flat)?;
        let folded = launch(
            &gpu.q,
            DecodeFold {
                rotate_q: true,
                fp8_out: true,
            },
        )?;
        let (a, b) = (
            apart.flatten_all()?.to_vec1::<f16>()?,
            folded.flatten_all()?.to_vec1::<f16>()?,
        );
        assert_eq!(bits(&a), bits(&b), "{}: folded steps differ", case.name);
    }
    Ok(())
}
