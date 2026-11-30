//! Load-time INT8 fake quantisation of dense weights: each run of `group` input columns is rounded to a symmetric INT8
//! code with an f16 scale and rebuilt, so the f16 kernels run on the values an INT8 kernel would use.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    str::FromStr,
    sync::Mutex,
};

use candle_core::{bail, DType, Result, Tensor, D};

pub const DENSE_FAKE_INT8_ENV: &str = "MISTRALRS_V100_DENSE_FAKE_INT8";

const DEFAULT_GROUP: usize = 128;
const INT8_LEVELS: f64 = 127.0;
/// Elements per quantisation step; keeps the f32 temporaries around a gigabyte.
const CHUNK_ELEMS: usize = 1 << 26;
/// Divisor for groups whose f16 scale underflows to zero; they reconstruct to zero whatever the divisor is.
const SCALE_FLOOR: f64 = 1e-30;
const LM_HEAD_PATH: &str = "lm_head.weight";
const MTP_PREFIX: &str = "mtp.";

const USAGE: &str =
    "off|all|g<N>|lm_head|gdn_in|gdn_out|qsa_in|qsa_out|qsa_index|shared (comma separated)";

/// The dense weight groups of the hybrid GDN/QSA models that decode streams every step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DenseFamily {
    LmHead,
    /// `in_proj_qkv` and `in_proj_z` of the gated delta net layers.
    GdnIn,
    GdnOut,
    /// `q_proj`, `k_proj` and `v_proj` of the sparse attention layers.
    QsaIn,
    QsaOut,
    /// The indexer projection: 10 MB a card, and its rounding decides which blocks attention reads.
    QsaIndex,
    /// Gate, up and down of the shared expert.
    Shared,
}

const FAMILY_SUFFIXES: [(&str, DenseFamily); 11] = [
    ("linear_attn.in_proj_qkv.weight", DenseFamily::GdnIn),
    ("linear_attn.in_proj_qkvz.weight", DenseFamily::GdnIn),
    ("linear_attn.in_proj_z.weight", DenseFamily::GdnIn),
    ("linear_attn.out_proj.weight", DenseFamily::GdnOut),
    ("self_attn.q_proj.weight", DenseFamily::QsaIn),
    ("self_attn.k_proj.weight", DenseFamily::QsaIn),
    ("self_attn.v_proj.weight", DenseFamily::QsaIn),
    ("self_attn.o_proj.weight", DenseFamily::QsaOut),
    (
        "self_attn.indexer.index_qk_proj.weight",
        DenseFamily::QsaIndex,
    ),
    ("mlp.shared_expert.gate_proj.weight", DenseFamily::Shared),
    ("mlp.shared_expert.up_proj.weight", DenseFamily::Shared),
];
const SHARED_DOWN_SUFFIX: &str = "mlp.shared_expert.down_proj.weight";

impl DenseFamily {
    pub const ALL: [Self; 7] = [
        Self::LmHead,
        Self::GdnIn,
        Self::GdnOut,
        Self::QsaIn,
        Self::QsaOut,
        Self::QsaIndex,
        Self::Shared,
    ];
    /// What `all` selects.
    const DEFAULT: [Self; 6] = [
        Self::LmHead,
        Self::GdnIn,
        Self::GdnOut,
        Self::QsaIn,
        Self::QsaOut,
        Self::Shared,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::LmHead => "lm_head",
            Self::GdnIn => "gdn_in",
            Self::GdnOut => "gdn_out",
            Self::QsaIn => "qsa_in",
            Self::QsaOut => "qsa_out",
            Self::QsaIndex => "qsa_index",
            Self::Shared => "shared",
        }
    }

    /// The family of the checkpoint tensor at `path`; the router, the HC mixers, the embedding table, the small
    /// `in_proj_a/b` gates and the MTP head belong to none.
    pub fn classify(path: &str) -> Option<Self> {
        if path == LM_HEAD_PATH {
            return Some(Self::LmHead);
        }
        if path.starts_with(MTP_PREFIX) {
            return None;
        }
        let at_boundary = |suffix: &str| {
            path.strip_suffix(suffix)
                .is_some_and(|head| head.ends_with('.'))
        };
        if at_boundary(SHARED_DOWN_SUFFIX) {
            return Some(Self::Shared);
        }
        FAMILY_SUFFIXES
            .iter()
            .find_map(|(suffix, family)| at_boundary(suffix).then_some(*family))
    }
}

impl FromStr for DenseFamily {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|family| family.name() == s)
            .ok_or_else(|| format!("unknown {DENSE_FAKE_INT8_ENV} entry {s:?}, expected {USAGE}"))
    }
}

/// Which dense weights to fake quantise and how wide a scale group is; the value of [`DENSE_FAKE_INT8_ENV`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FakeQuantSpec {
    pub families: BTreeSet<DenseFamily>,
    pub group: usize,
}

/// The digits of a `g<digits>` entry; `gdn_in` is a family, not a group.
fn group_width(entry: &str) -> Option<&str> {
    entry
        .strip_prefix('g')
        .filter(|width| !width.is_empty() && width.bytes().all(|b| b.is_ascii_digit()))
}

impl FromStr for FakeQuantSpec {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let mut families = BTreeSet::new();
        let mut group = DEFAULT_GROUP;
        for entry in s.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            match entry {
                "off" => {}
                "all" => families.extend(DenseFamily::DEFAULT),
                _ => match group_width(entry) {
                    Some(width) => {
                        group = width.parse().ok().filter(|g| *g > 0).ok_or_else(|| {
                            format!(
                                "bad group {entry:?} in {DENSE_FAKE_INT8_ENV}, expected g<N> with N > 0"
                            )
                        })?
                    }
                    None => {
                        families.insert(entry.parse::<DenseFamily>()?);
                    }
                },
            }
        }
        Ok(Self { families, group })
    }
}

impl fmt::Display for FakeQuantSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = self
            .families
            .iter()
            .map(|family| family.name())
            .collect::<Vec<_>>();
        write!(f, "{} g{}", names.join(","), self.group)
    }
}

/// Squared error and squared magnitude of a reconstruction, for the relative RMS error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuantError {
    pub sq_err: f64,
    pub sq_ref: f64,
}

impl QuantError {
    pub fn rel_rms(self) -> f64 {
        if self.sq_ref > 0.0 {
            (self.sq_err / self.sq_ref).sqrt()
        } else {
            0.0
        }
    }

    fn add(&mut self, other: Self) {
        self.sq_err += other.sq_err;
        self.sq_ref += other.sq_ref;
    }

    fn between(reference: &Tensor, rebuilt: &Tensor) -> Result<Self> {
        let sum_sq =
            |t: &Tensor| -> Result<f64> { Ok(f64::from(t.sqr()?.sum_all()?.to_scalar::<f32>()?)) };
        Ok(Self {
            sq_err: sum_sq(&(reference - rebuilt)?)?,
            sq_ref: sum_sq(reference)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tally {
    tensors: usize,
    elems: u64,
    /// Tensors whose input width is not a multiple of the group, so the last group is narrower.
    ragged: usize,
    error: QuantError,
}

/// The policy plus what it did, shared by every builder derived from the one it was installed on.
#[derive(Debug)]
pub struct DenseFakeQuant {
    spec: FakeQuantSpec,
    tally: Mutex<BTreeMap<DenseFamily, Tally>>,
}

impl DenseFakeQuant {
    pub fn new(spec: FakeQuantSpec) -> Self {
        Self {
            spec,
            tally: Mutex::new(BTreeMap::new()),
        }
    }

    /// The policy named by [`DENSE_FAKE_INT8_ENV`]; `None` when it is unset or selects no family.
    pub fn from_env() -> std::result::Result<Option<Self>, String> {
        let raw = match std::env::var(DENSE_FAKE_INT8_ENV) {
            Ok(raw) => raw,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(err) => return Err(format!("{DENSE_FAKE_INT8_ENV}: {err}")),
        };
        let spec = raw.parse::<FakeQuantSpec>()?;
        Ok((!spec.families.is_empty()).then(|| Self::new(spec)))
    }

    pub fn spec(&self) -> &FakeQuantSpec {
        &self.spec
    }

    /// `w` as the INT8 kernel would see it when `path` is a selected dense weight, else `w` itself.
    pub fn apply(&self, path: &str, w: Tensor) -> Result<Tensor> {
        let Some(family) = DenseFamily::classify(path).filter(|f| self.spec.families.contains(f))
        else {
            return Ok(w);
        };
        let cols = w.dim(D::Minus1)?;
        let elems = w.elem_count() as u64;
        let (out, error) = fake_quant_int8(&w, self.spec.group)?;
        let mut tally = self.tally.lock().expect("fake quant tally poisoned");
        let entry = tally.entry(family).or_default();
        entry.tensors += 1;
        entry.elems += elems;
        entry.ragged += usize::from(cols % self.spec.group != 0);
        entry.error.add(error);
        Ok(out)
    }

    /// One line per family: tensors seen, elements, tensors with a narrower last group, relative RMS error.
    pub fn summary(&self) -> String {
        let tally = self.tally.lock().expect("fake quant tally poisoned");
        let mut lines = vec![format!("dense fake INT8 [{}]", self.spec)];
        for (family, t) in tally.iter() {
            lines.push(format!(
                "  {:<9} tensors {:>4} elems {:>12} ragged {:>3} rel_rms_err {:.4}%",
                family.name(),
                t.tensors,
                t.elems,
                t.ragged,
                t.error.rel_rms() * 100.0
            ));
        }
        lines.join("\n")
    }
}

/// `w` (`[rows, cols]`) with every run of `group` columns reconstructed from a symmetric INT8 code and an f16 scale,
/// and the error of that reconstruction. A trailing run narrower than `group` is one group of its own.
pub fn fake_quant_int8(w: &Tensor, group: usize) -> Result<(Tensor, QuantError)> {
    fake_quant_int8_chunked(w, group, CHUNK_ELEMS)
}

fn fake_quant_int8_chunked(
    w: &Tensor,
    group: usize,
    chunk_elems: usize,
) -> Result<(Tensor, QuantError)> {
    if group == 0 {
        bail!("fake quant group must be positive");
    }
    let (rows, cols) = w.dims2()?;
    let rows_per_chunk = (chunk_elems / cols.max(1)).max(1);
    let mut chunks = Vec::with_capacity(rows.div_ceil(rows_per_chunk));
    let mut error = QuantError::default();
    let mut start = 0;
    while start < rows {
        let n = rows_per_chunk.min(rows - start);
        let source = w.narrow(0, start, n)?.to_dtype(DType::F32)?;
        let rebuilt = fake_quant_f32(&source, group)?;
        error.add(QuantError::between(&source, &rebuilt)?);
        chunks.push(rebuilt.to_dtype(w.dtype())?);
        start += n;
    }
    let out = match chunks.len() {
        0 => w.clone(),
        1 => chunks.remove(0),
        _ => Tensor::cat(&chunks, 0)?,
    };
    Ok((out, error))
}

fn fake_quant_f32(x: &Tensor, group: usize) -> Result<Tensor> {
    let cols = x.dim(1)?;
    let whole = cols / group * group;
    let head = (whole > 0)
        .then(|| fake_quant_runs(&x.narrow(1, 0, whole)?, whole / group, group))
        .transpose()?;
    let tail = (whole < cols)
        .then(|| fake_quant_runs(&x.narrow(1, whole, cols - whole)?, 1, cols - whole))
        .transpose()?;
    match (head, tail) {
        (Some(head), Some(tail)) => Tensor::cat(&[&head, &tail], 1),
        (Some(only), None) | (None, Some(only)) => Ok(only),
        (None, None) => Ok(x.clone()),
    }
}

/// `x` is `[rows, runs * width]`; every `width` columns share one scale.
fn fake_quant_runs(x: &Tensor, runs: usize, width: usize) -> Result<Tensor> {
    let rows = x.dim(0)?;
    let grouped = x.contiguous()?.reshape((rows, runs, width))?;
    let amax = grouped.abs()?.max_keepdim(D::Minus1)?;
    let levels = Tensor::new(INT8_LEVELS as f32, x.device())?;
    // The scale is stored as f16, so a reconstruction uses its rounded value.
    let scale = amax
        .broadcast_div(&levels)?
        .to_dtype(DType::F16)?
        .to_dtype(DType::F32)?;
    let divisor = scale.clamp(SCALE_FLOOR, f64::from(f32::MAX))?;
    let code = grouped
        .broadcast_div(&divisor)?
        .round()?
        .clamp(-INT8_LEVELS, INT8_LEVELS)?;
    code.broadcast_mul(&scale)?.reshape((rows, runs * width))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;
    use half::{bf16, f16};

    use super::*;
    use crate::ShardedSafeTensors;

    const REAL_PATHS: [(&str, Option<DenseFamily>); 17] = [
        ("lm_head.weight", Some(DenseFamily::LmHead)),
        ("model.language_model.embed_tokens.weight", None),
        (
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            Some(DenseFamily::GdnIn),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            Some(DenseFamily::GdnIn),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            None,
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            None,
        ),
        (
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            Some(DenseFamily::GdnOut),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            None,
        ),
        (
            "model.language_model.layers.3.self_attn.q_proj.weight",
            Some(DenseFamily::QsaIn),
        ),
        (
            "model.language_model.layers.3.self_attn.v_proj.weight",
            Some(DenseFamily::QsaIn),
        ),
        (
            "model.language_model.layers.3.self_attn.o_proj.weight",
            Some(DenseFamily::QsaOut),
        ),
        (
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            Some(DenseFamily::QsaIndex),
        ),
        (
            "model.language_model.layers.3.mlp.shared_expert.down_proj.weight",
            Some(DenseFamily::Shared),
        ),
        (
            "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
            Some(DenseFamily::Shared),
        ),
        (
            "model.language_model.layers.3.mlp.shared_expert_gate.weight",
            None,
        ),
        ("model.language_model.layers.3.mlp.gate.weight", None),
        ("mtp.layers.0.self_attn.q_proj.weight", None),
    ];

    /// Deterministic values in [-1, 1).
    fn unit_noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// [`unit_noise`] with every 97th value eight times larger.
    fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
        let mut values = unit_noise(len, seed);
        values.iter_mut().step_by(97).for_each(|v| *v *= 8.0);
        values
    }

    /// The format spelled out on scalars: f16 scale of amax / 127, code rounded away from zero, product rounded to f16.
    fn reference_run(run: &[f32]) -> Vec<f32> {
        let amax = run.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = f16::from_f32(amax / 127.0).to_f32();
        let divisor = scale.max(1e-30);
        run.iter()
            .map(|v| (v / divisor).round().clamp(-127.0, 127.0) * scale)
            .collect()
    }

    fn reference(data: &[f32], cols: usize, group: usize) -> Vec<f32> {
        data.chunks(cols)
            .flat_map(|row| {
                row.chunks(group)
                    .flat_map(reference_run)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn weight(rows: usize, cols: usize, seed: u64) -> (Vec<f32>, Tensor) {
        let data = pseudo_random(rows * cols, seed);
        let t = Tensor::from_vec(data.clone(), (rows, cols), &Device::Cpu).unwrap();
        (data, t)
    }

    #[test]
    fn classifies_the_real_checkpoint_names() {
        for (path, family) in REAL_PATHS {
            assert_eq!(DenseFamily::classify(path), family, "{path}");
        }
    }

    #[test]
    fn parses_specs() {
        let all: FakeQuantSpec = "all".parse().unwrap();
        assert_eq!(all.group, 128);
        assert_eq!(all.families.len(), 6);
        assert!(!all.families.contains(&DenseFamily::QsaIndex));

        let some: FakeQuantSpec = " lm_head, gdn_out ,g64 ".parse().unwrap();
        assert_eq!(some.group, 64);
        assert_eq!(
            some.families.into_iter().collect::<Vec<_>>(),
            vec![DenseFamily::LmHead, DenseFamily::GdnOut]
        );

        let with_index: FakeQuantSpec = "all,qsa_index".parse().unwrap();
        assert_eq!(with_index.families.len(), 7);
        assert!("off".parse::<FakeQuantSpec>().unwrap().families.is_empty());
        assert!("".parse::<FakeQuantSpec>().unwrap().families.is_empty());
    }

    #[test]
    fn rejects_bad_specs() {
        for bad in ["lm-head", "all,bogus", "g0", "gx", "g-8"] {
            let err = bad.parse::<FakeQuantSpec>().unwrap_err();
            assert!(err.contains(DENSE_FAKE_INT8_ENV), "{bad}: {err}");
        }
    }

    #[test]
    fn spec_round_trips_through_display() {
        let spec: FakeQuantSpec = "shared,lm_head,g32".parse().unwrap();
        assert_eq!(spec.to_string(), "lm_head,shared g32");
    }

    #[test]
    fn values_on_the_grid_are_unchanged() {
        // every group holds +-127/16, so its scale is exactly 1/16 and every code is exactly representable
        let (rows, cols, group) = (3, 256, 128);
        let mut data = Vec::new();
        for r in 0..rows * cols / group {
            for i in 0..group {
                let code = match i {
                    0 => 127,
                    1 => -127,
                    _ => ((i * 37 + r * 11) % 255) as i32 - 127,
                };
                data.push(code as f32 / 16.0);
            }
        }
        let w = Tensor::from_vec(data.clone(), (rows, cols), &Device::Cpu).unwrap();
        let (out, error) = fake_quant_int8(&w, group).unwrap();
        assert_eq!(out.flatten_all().unwrap().to_vec1::<f32>().unwrap(), data);
        assert_eq!(error.sq_err, 0.0);
    }

    #[test]
    fn matches_the_scalar_reference() {
        for (rows, cols, group) in [(5, 256, 128), (4, 160, 128), (3, 96, 128), (2, 64, 16)] {
            let (data, w) = weight(rows, cols, 7 + cols as u64);
            let (out, _) = fake_quant_int8(&w, group).unwrap();
            let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(got, reference(&data, cols, group), "{rows}x{cols} g{group}");
        }
    }

    #[test]
    fn half_precision_inputs_keep_dtype_and_shape() {
        let (data, w) = weight(4, 256, 3);
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let input = w.to_dtype(dtype).unwrap();
            let (out, _) = fake_quant_int8(&input, 128).unwrap();
            assert_eq!(out.dtype(), dtype);
            assert_eq!(out.dims(), &[4, 256]);
        }
        let as_bf16 = w.to_dtype(DType::BF16).unwrap();
        let widened = as_bf16
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (out, _) = fake_quant_int8(&as_bf16, 128).unwrap();
        let got = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let expected = reference(&widened, 256, 128)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect::<Vec<_>>();
        assert_eq!(got, expected);
        assert_eq!(data.len(), got.len());
    }

    #[test]
    fn zero_and_underflowing_groups_reconstruct_to_zero() {
        let mut data = vec![0f32; 128];
        data.extend(std::iter::repeat_n(1e-9f32, 128));
        data.extend(pseudo_random(128, 5));
        let w = Tensor::from_vec(data, (1, 384), &Device::Cpu).unwrap();
        let (out, error) = fake_quant_int8(&w, 128).unwrap();
        let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(got[..256].iter().all(|v| *v == 0.0));
        assert!(error.rel_rms().is_finite());
    }

    #[test]
    fn chunking_does_not_change_the_result() {
        let (_, w) = weight(11, 160, 21);
        let (whole, whole_err) = fake_quant_int8_chunked(&w, 128, usize::MAX).unwrap();
        for chunk_elems in [1, 160, 4 * 160 + 3] {
            let (chunked, err) = fake_quant_int8_chunked(&w, 128, chunk_elems).unwrap();
            assert_eq!(
                chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                whole.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
            assert!((err.rel_rms() - whole_err.rel_rms()).abs() < 1e-6);
        }
    }

    #[test]
    fn gaussian_weights_land_near_the_offline_error() {
        // the sum of 12 uniforms is close to a normal
        let uniform = unit_noise(12 * 64 * 512, 11);
        let normal = uniform
            .chunks(12)
            .map(|c| c.iter().sum::<f32>() / 3.0_f32.sqrt() * 0.5)
            .collect::<Vec<_>>();
        let w = Tensor::from_vec(normal, (64, 512), &Device::Cpu).unwrap();
        let (_, error) = fake_quant_int8(&w, 128).unwrap();
        let pct = error.rel_rms() * 100.0;
        assert!((0.3..1.5).contains(&pct), "relative error {pct}%");
    }

    #[test]
    fn apply_only_touches_selected_dense_weights() {
        let spec: FakeQuantSpec = "qsa_in".parse().unwrap();
        let policy = DenseFakeQuant::new(spec);
        let (_, w) = weight(4, 256, 9);
        let untouched = policy
            .apply(
                "model.language_model.layers.3.self_attn.o_proj.weight",
                w.clone(),
            )
            .unwrap();
        assert_eq!(
            untouched.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            w.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        assert!(policy.summary().lines().count() == 1);

        let changed = policy
            .apply(
                "model.language_model.layers.3.self_attn.q_proj.weight",
                w.clone(),
            )
            .unwrap();
        assert_ne!(
            changed.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            w.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        let summary = policy.summary();
        assert!(summary.contains("qsa_in"), "{summary}");
        assert!(summary.contains("tensors    1"), "{summary}");
    }

    #[test]
    fn tallies_narrow_last_groups() {
        let policy = DenseFakeQuant::new("shared".parse().unwrap());
        let (_, w) = weight(8, 160, 4);
        policy
            .apply("layers.0.mlp.shared_expert.down_proj.weight", w)
            .unwrap();
        assert!(
            policy.summary().contains("ragged   1"),
            "{}",
            policy.summary()
        );
    }

    #[test]
    fn builder_applies_the_policy_after_the_load() {
        let (_, q) = weight(8, 256, 1);
        let (_, embed) = weight(8, 256, 2);
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.language_model.layers.3.self_attn.q_proj.weight".to_string(),
            q.clone(),
        );
        tensors.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            embed.clone(),
        );
        let policy = std::sync::Arc::new(DenseFakeQuant::new("all".parse().unwrap()));
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu)
            .with_dense_fake_quant(policy.clone());
        let layer = vb
            .pp("model")
            .pp("language_model")
            .pp("layers")
            .pp("3")
            .pp("self_attn")
            .pp("q_proj");
        let got = layer.get((8, 256), "weight").unwrap();
        let expected = fake_quant_int8(&q, 128).unwrap().0;
        assert_eq!(
            got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        let table = vb
            .pp("model")
            .pp("language_model")
            .pp("embed_tokens")
            .get((8, 256), "weight")
            .unwrap();
        assert_eq!(
            table.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            embed.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        assert!(policy.summary().contains("qsa_in"));
    }
}
