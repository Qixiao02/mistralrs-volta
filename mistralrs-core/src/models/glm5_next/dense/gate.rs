//! Next-token divergence between two runs fed the same tokens, the limits 8-bit dense weights must keep against a
//! yardstick measured on the same prompts, and the file a reference run leaves for the runs judged against it.

use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
};

use crate::models::glm5_next::tuning::DenseW8;

// Limits on the mean KL in units of the yardstick's, the int8 KV cache against the f16 one. The head only moves the
// final logits; every other projection perturbs the layers, which on an earlier model cost about one unit a family.
const HEAD_KV_UNITS: f64 = 0.25;
const ALL_KV_UNITS: f64 = 2.0;
// How far the top-1 agreement may trail the yardstick's.
const TOP1_SLACK: f64 = 0.02;
const FILE_MAGIC: [u8; 8] = *b"GLM5DW81";
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// One run of a prompt: the token chosen at each step and the step's log-probabilities over the vocabulary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    pub ids: Vec<u32>,
    pub logprobs: Vec<Vec<f32>>,
}

/// KL(p || q) in nats of two log-probability vectors.
pub fn kl_nats(p: &[f32], q: &[f32]) -> f64 {
    p.iter()
        .zip(q)
        .map(|(&lp, &lq)| {
            let prob = f64::from(lp).exp();
            if prob == 0.0 {
                0.0
            } else {
                prob * (f64::from(lp) - f64::from(lq))
            }
        })
        .sum()
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 {
                (i, v)
            } else {
                best
            }
        })
        .0
}

/// Steps of a greedy run up to and including its first end token, or all of them when it has none.
pub fn answer_steps(ids: &[u32], eos: &[u32]) -> usize {
    ids.iter()
        .position(|id| eos.contains(id))
        .map_or(ids.len(), |i| i + 1)
}

/// A fingerprint of a prompt's tokens, so a compared run is known to have fed the reference's prompt.
pub fn prompt_hash(ids: &[u32]) -> u64 {
    ids.iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(FNV_OFFSET, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
        })
}

/// Per-step KL(reference || other) and how often both rank the same token first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Divergence {
    kl: Vec<f64>,
    agree: usize,
}

impl Divergence {
    /// Over the first `steps` steps of two runs fed the same tokens.
    pub fn between(reference: &Trace, other: &Trace, steps: usize) -> Self {
        let mut d = Self::default();
        for (p, q) in reference.logprobs.iter().zip(&other.logprobs).take(steps) {
            d.kl.push(kl_nats(p, q));
            d.agree += usize::from(argmax(p) == argmax(q));
        }
        d
    }

    pub fn merge(&mut self, other: &Self) {
        self.kl.extend_from_slice(&other.kl);
        self.agree += other.agree;
    }

    pub fn steps(&self) -> usize {
        self.kl.len()
    }

    pub fn mean(&self) -> f64 {
        self.kl.iter().sum::<f64>() / self.kl.len().max(1) as f64
    }

    pub fn max(&self) -> f64 {
        self.kl.iter().copied().fold(0.0, f64::max)
    }

    pub fn top1(&self) -> f64 {
        self.agree as f64 / self.kl.len().max(1) as f64
    }

    pub fn summary(&self) -> String {
        format!(
            "KL mean {:.3e} max {:.3e}, top-1 {}/{}",
            self.mean(),
            self.max(),
            self.agree,
            self.kl.len()
        )
    }
}

/// What a change that already ships costs on the gate's prompts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yardstick {
    pub mean_kl: f64,
    pub top1: f64,
}

impl From<&Divergence> for Yardstick {
    fn from(d: &Divergence) -> Self {
        Self {
            mean_kl: d.mean(),
            top1: d.top1(),
        }
    }
}

/// The mean KL a run may show against the reference, and the top-1 agreement it must reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateLimits {
    pub mean_kl: f64,
    pub top1: f64,
}

/// The limits of `policy` against `yardstick`; a run with f16 dense weights is not gated.
pub fn gate_limits(policy: DenseW8, yardstick: Yardstick) -> Option<GateLimits> {
    let units = match policy {
        DenseW8::Off => return None,
        DenseW8::Head => HEAD_KV_UNITS,
        DenseW8::All => ALL_KV_UNITS,
    };
    Some(GateLimits {
        mean_kl: units * yardstick.mean_kl,
        top1: yardstick.top1 - TOP1_SLACK,
    })
}

/// Whether `measured`, the divergence of a `policy` run from the reference, stays within the limits.
pub fn gate_verdict(
    policy: DenseW8,
    measured: &Divergence,
    yardstick: Yardstick,
) -> Result<(), String> {
    let Some(limits) = gate_limits(policy, yardstick) else {
        return Ok(());
    };
    if yardstick.mean_kl <= 0.0 {
        return Err(format!(
            "the yardstick shows no divergence ({:.3e}), so it measures nothing",
            yardstick.mean_kl
        ));
    }
    if measured.steps() == 0 {
        return Err("no steps were compared".to_string());
    }
    if measured.mean() > limits.mean_kl || measured.top1() < limits.top1 {
        return Err(format!(
            "dense_w8={policy}: {} exceeds mean KL {:.3e} or misses top-1 {:.4} ({:.2} yardsticks of {:.3e})",
            measured.summary(),
            limits.mean_kl,
            limits.top1,
            measured.mean() / yardstick.mean_kl,
            yardstick.mean_kl
        ));
    }
    Ok(())
}

/// One prompt of a reference run.
#[derive(Clone, Debug, PartialEq)]
pub struct GatePrompt {
    pub name: String,
    pub prompt_hash: u64,
    /// Steps of the greedy answer, the ones a compared run is judged on.
    pub answer_steps: usize,
    pub trace: Trace,
}

/// What a reference run (f16 dense weights) leaves for the runs judged against it.
#[derive(Clone, Debug, PartialEq)]
pub struct GateReference {
    pub yardstick: Yardstick,
    pub prompts: Vec<GatePrompt>,
}

fn write_u32(out: &mut impl Write, v: usize) -> io::Result<()> {
    let v = u32::try_from(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    out.write_all(&v.to_le_bytes())
}

fn read_array<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0u8; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_u32(input: &mut impl Read) -> io::Result<usize> {
    Ok(u32::from_le_bytes(read_array(input)?) as usize)
}

impl GateReference {
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&FILE_MAGIC)?;
        out.write_all(&self.yardstick.mean_kl.to_le_bytes())?;
        out.write_all(&self.yardstick.top1.to_le_bytes())?;
        write_u32(&mut out, self.prompts.len())?;
        for prompt in &self.prompts {
            write_u32(&mut out, prompt.name.len())?;
            out.write_all(prompt.name.as_bytes())?;
            out.write_all(&prompt.prompt_hash.to_le_bytes())?;
            write_u32(&mut out, prompt.answer_steps)?;
            write_u32(&mut out, prompt.trace.ids.len())?;
            write_u32(&mut out, prompt.trace.logprobs.first().map_or(0, Vec::len))?;
            for id in &prompt.trace.ids {
                out.write_all(&id.to_le_bytes())?;
            }
            for value in prompt.trace.logprobs.iter().flatten() {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.flush()
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        let mut input = BufReader::new(File::open(path)?);
        if read_array(&mut input)? != FILE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a dense gate reference", path.display()),
            ));
        }
        let yardstick = Yardstick {
            mean_kl: f64::from_le_bytes(read_array(&mut input)?),
            top1: f64::from_le_bytes(read_array(&mut input)?),
        };
        let count = read_u32(&mut input)?;
        let mut prompts = Vec::with_capacity(count);
        for _ in 0..count {
            let mut name = vec![0u8; read_u32(&mut input)?];
            input.read_exact(&mut name)?;
            let name = String::from_utf8(name)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let prompt_hash = u64::from_le_bytes(read_array(&mut input)?);
            let answer_steps = read_u32(&mut input)?;
            let steps = read_u32(&mut input)?;
            let vocab = read_u32(&mut input)?;
            let mut ids = Vec::with_capacity(steps);
            for _ in 0..steps {
                ids.push(u32::from_le_bytes(read_array(&mut input)?));
            }
            let mut logprobs = Vec::with_capacity(steps);
            for _ in 0..steps {
                let mut row = Vec::with_capacity(vocab);
                for _ in 0..vocab {
                    row.push(f32::from_le_bytes(read_array(&mut input)?));
                }
                logprobs.push(row);
            }
            prompts.push(GatePrompt {
                name,
                prompt_hash,
                answer_steps,
                trace: Trace { ids, logprobs },
            });
        }
        Ok(Self { yardstick, prompts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: [u32; 2] = [7, 9];

    fn log_dist(probs: &[f64]) -> Vec<f32> {
        probs.iter().map(|p| p.ln() as f32).collect()
    }

    fn trace(steps: &[&[f64]]) -> Trace {
        Trace {
            ids: steps.iter().map(|p| argmax(&log_dist(p)) as u32).collect(),
            logprobs: steps.iter().map(|p| log_dist(p)).collect(),
        }
    }

    fn divergence(kl: &[f64], agree: usize) -> Divergence {
        Divergence {
            kl: kl.to_vec(),
            agree,
        }
    }

    const UNIT: Yardstick = Yardstick {
        mean_kl: 4e-3,
        top1: 0.99,
    };

    #[test]
    fn kl_of_a_distribution_with_itself_is_zero_and_known_pairs_match() {
        let p = log_dist(&[0.5, 0.25, 0.25]);
        assert_eq!(kl_nats(&p, &p), 0.0);
        let q = log_dist(&[0.25, 0.5, 0.25]);
        let want = 0.5 * (0.5f64 / 0.25).ln() + 0.25 * (0.25f64 / 0.5).ln();
        assert!((kl_nats(&p, &q) - want).abs() < 1e-7);
        let certain = [0.0, f32::NEG_INFINITY];
        assert!((kl_nats(&certain, &log_dist(&[0.5, 0.5])) - 2f64.ln()).abs() < 1e-7);
    }

    #[test]
    fn the_answer_ends_with_its_first_end_token() {
        assert_eq!(answer_steps(&[1, 2, 9, 4, 7], &EOS), 3);
        assert_eq!(answer_steps(&[7], &EOS), 1);
        assert_eq!(answer_steps(&[1, 2, 3], &EOS), 3);
        assert_eq!(answer_steps(&[], &EOS), 0);
    }

    #[test]
    fn a_divergence_counts_only_the_steps_asked_for() {
        let reference = trace(&[&[0.7, 0.3], &[0.6, 0.4], &[0.2, 0.8]]);
        let other = trace(&[&[0.7, 0.3], &[0.4, 0.6], &[0.9, 0.1]]);
        let d = Divergence::between(&reference, &other, 2);
        assert_eq!(d.steps(), 2);
        assert_eq!(d.top1(), 0.5);
        assert_eq!(d.kl[0], 0.0);
        assert!((d.mean() - d.kl[1] / 2.0).abs() < 1e-12);
        assert_eq!(d.max(), d.kl[1]);
        let mut all = Divergence::between(&reference, &other, 3);
        assert_eq!(all.steps(), 3);
        all.merge(&d);
        assert_eq!(all.steps(), 5);
        assert_eq!(all.agree, 2);
        assert_eq!(Divergence::default().mean(), 0.0);
    }

    #[test]
    fn the_head_gets_a_quarter_of_a_yardstick_and_all_two() {
        assert_eq!(gate_limits(DenseW8::Off, UNIT), None);
        let head = gate_limits(DenseW8::Head, UNIT).unwrap();
        assert_eq!(head.mean_kl, 1e-3);
        assert_eq!(head.top1, UNIT.top1 - TOP1_SLACK);
        let all = gate_limits(DenseW8::All, UNIT).unwrap();
        assert_eq!(all.mean_kl, 8e-3);
        assert_eq!(all.top1, head.top1);
        assert!((head.top1 - 0.97).abs() < 1e-12);
    }

    #[test]
    fn the_verdict_follows_the_limits() {
        let within = divergence(&[5e-4, 9e-4], 2);
        assert_eq!(gate_verdict(DenseW8::Head, &within, UNIT), Ok(()));
        let over = divergence(&[5e-3, 9e-3], 2);
        assert!(gate_verdict(DenseW8::Head, &over, UNIT).is_err());
        assert_eq!(gate_verdict(DenseW8::All, &over, UNIT), Ok(()));
        assert_eq!(gate_verdict(DenseW8::Off, &over, UNIT), Ok(()));
        let flips = divergence(&[1e-4; 10], 9);
        let verdict = gate_verdict(DenseW8::All, &flips, UNIT);
        assert!(verdict.unwrap_err().contains("top-1 9/10"));
    }

    #[test]
    fn a_silent_yardstick_or_an_empty_run_fails() {
        let silent = Yardstick {
            mean_kl: 0.0,
            top1: 1.0,
        };
        let run = divergence(&[0.0], 1);
        assert!(gate_verdict(DenseW8::Head, &run, silent).is_err());
        assert!(gate_verdict(DenseW8::Head, &Divergence::default(), UNIT).is_err());
    }

    #[test]
    fn prompts_hash_by_their_tokens() {
        assert_eq!(prompt_hash(&[]), FNV_OFFSET);
        assert_ne!(prompt_hash(&[1, 2]), prompt_hash(&[2, 1]));
        assert_eq!(prompt_hash(&[5, 6, 7]), prompt_hash(&[5, 6, 7]));
    }

    #[test]
    fn a_reference_survives_its_file() {
        let reference = GateReference {
            yardstick: UNIT,
            prompts: vec![
                GatePrompt {
                    name: "short".to_string(),
                    prompt_hash: prompt_hash(&[3, 4]),
                    answer_steps: 2,
                    trace: trace(&[&[0.7, 0.2, 0.1], &[0.1, 0.1, 0.8], &[0.3, 0.4, 0.3]]),
                },
                GatePrompt {
                    name: "empty".to_string(),
                    prompt_hash: 0,
                    answer_steps: 0,
                    trace: Trace::default(),
                },
            ],
        };
        let path = std::env::temp_dir().join(format!(
            "glm5-dense-gate-{}-{:x}.bin",
            std::process::id(),
            prompt_hash(&[11])
        ));
        reference.write(&path).unwrap();
        let back = GateReference::read(&path).unwrap();
        std::fs::write(&path, b"not a reference file").unwrap();
        let bad = GateReference::read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back, reference);
        assert_eq!(bad.unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
}
