//! DeepSeek-V4.1 vision tower against reference `vision.py` goldens.
//!
//! The tiny tests run anywhere on committed fixtures. The ignored tests need the real mmproj and a golden directory
//! configured via environment variables:
//!   DSV41_MMPROJ          mmproj GGUF (full, or a mini GGUF file)
//!   DSV41_VISION_GOLDEN   golden directory (manifest.json plus one folder per image)
//!   DSV41_VISION_DEVICE   `cpu` (default) or `cuda`
//!   DSV41_VISION_PRECISION  `f32` (default) or `f16`
//!   DSV41_VISION_IMAGES   comma separated image names to run (default: all in the manifest)

use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Instant,
};

use candle_core::{DType, Device, Result, Tensor};
use half::bf16;
use mistralrs_core::deepseek41_vit::{
    decode_rgb, prepare_image, ActivationTrace, DeepSeekVit, ImageProcessorConfig, RgbView,
    TokenLayout, VitPrecision,
};
use mistralrs_quant::GgufArchive;

const TINY_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/deepseek41/vision/tiny"
);
const TINY_F32_COS_MIN: f64 = 0.999_999;
const TINY_F32_REL_L2_MAX: f64 = 2e-5;
const TINY_F16_COS_MIN: f64 = 0.999;
const TINY_F16_REL_L2_MAX: f64 = 4e-2;
const REAL_F32_COS_MIN: f64 = 0.999_99;
const REAL_F32_REL_L2_MAX: f64 = 5e-4;
const F16_VS_BF16_MAX_RATIO: f64 = 0.5;
const F16_ALIGNER_COS_MIN: f64 = 0.9999;
const TIMED_RUNS: usize = 3;
const NPY_MAGIC: &[u8] = b"\x93NUMPY";

struct Metrics {
    cos: f64,
    rel_l2: f64,
    max_abs_err: f64,
}

fn metrics(reference: &[f32], got: &[f32]) -> Metrics {
    assert_eq!(reference.len(), got.len());
    let (mut dot, mut ref_sq, mut got_sq, mut diff_sq, mut max_abs_err) =
        (0f64, 0f64, 0f64, 0f64, 0f64);
    for (r, g) in reference.iter().zip(got) {
        let (r, g) = (*r as f64, *g as f64);
        dot += r * g;
        ref_sq += r * r;
        got_sq += g * g;
        diff_sq += (g - r) * (g - r);
        max_abs_err = max_abs_err.max((g - r).abs());
    }
    Metrics {
        cos: dot / (ref_sq.sqrt() * got_sq.sqrt()),
        rel_l2: (diff_sq / ref_sq).sqrt(),
        max_abs_err,
    }
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn read_f32(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn read_bf16_bits(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(2)
        .map(|b| bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32())
        .collect()
}

/// Payload bytes and element count of a little-endian C-order `.npy` file.
fn read_npy(path: &Path) -> (Vec<u8>, String) {
    let bytes = std::fs::read(path).unwrap();
    assert!(
        bytes.starts_with(NPY_MAGIC),
        "{} is not a npy file",
        path.display()
    );
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            12,
        ),
    };
    let header = String::from_utf8(bytes[start..start + header_len].to_vec()).unwrap();
    assert!(header.contains("'fortran_order': False"), "{header}");
    (bytes[start + header_len..].to_vec(), header)
}

fn npy_f32(path: &Path) -> Vec<f32> {
    let (payload, header) = read_npy(path);
    assert!(header.contains("<f4"), "{header}");
    payload
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn npy_bf16_bits(path: &Path) -> Vec<u16> {
    let (payload, header) = read_npy(path);
    assert!(header.contains("<i2"), "{header}");
    payload
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn patches_tensor(values: Vec<f32>, n: usize, device: &Device) -> Tensor {
    let width = values.len() / n;
    Tensor::from_vec(values, (n, width), device).unwrap()
}

#[derive(serde::Deserialize)]
struct TinyCase {
    n_h: usize,
    n_w: usize,
    rows: usize,
    cols: usize,
    patches: String,
    vit: String,
    aligner: String,
    span: String,
}

#[derive(serde::Deserialize)]
struct TinyCases {
    cases: Vec<TinyCase>,
}

fn run_tiny(precision: VitPrecision, cos_min: f64, rel_l2_max: f64) -> Result<()> {
    let dir = PathBuf::from(TINY_DIR);
    let device = Device::Cpu;
    let archive = Arc::new(GgufArchive::open_file(dir.join("tiny-mmproj.gguf"))?);
    let (model, report) = DeepSeekVit::from_gguf(archive, &device, precision)?;
    assert_eq!(report.overflowed().count(), 0);
    let cases: TinyCases =
        serde_json::from_slice(&std::fs::read(dir.join("cases.json")).unwrap()).unwrap();
    for case in &cases.cases {
        let label = format!("{}x{} {precision}", case.n_h, case.n_w);
        let n = case.n_h * case.n_w;
        let patches = patches_tensor(read_bf16_bits(&dir.join(&case.patches)), n, &device);

        let vit = model.encode_vit(&patches, case.n_h, case.n_w)?;
        let m = metrics(&read_f32(&dir.join(&case.vit)), &flat(&vit));
        assert!(
            m.cos >= cos_min && m.rel_l2 <= rel_l2_max,
            "{label} vit cos {} rel {}",
            m.cos,
            m.rel_l2
        );

        let encoded = model.encode_image(&patches, case.n_h, case.n_w)?;
        let m = metrics(&read_f32(&dir.join(&case.aligner)), &flat(&encoded));
        assert!(
            m.cos >= cos_min && m.rel_l2 <= rel_l2_max,
            "{label} aligner cos {} rel {}",
            m.cos,
            m.rel_l2
        );

        let layout = TokenLayout {
            rows: case.rows,
            cols: case.cols,
        };
        let span = model.image_span_embeddings(&encoded, layout, DType::F32)?;
        assert_eq!(span.dims(), [layout.n_tokens(), 40]);
        let m = metrics(&read_f32(&dir.join(&case.span)), &flat(&span));
        assert!(
            m.cos >= cos_min && m.rel_l2 <= rel_l2_max,
            "{label} span cos {} rel {}",
            m.cos,
            m.rel_l2
        );
    }
    Ok(())
}

#[test]
fn tiny_mmproj_matches_official_f32() -> Result<()> {
    run_tiny(VitPrecision::F32, TINY_F32_COS_MIN, TINY_F32_REL_L2_MAX)
}

#[test]
fn tiny_mmproj_f16_policy_tracks_official() -> Result<()> {
    run_tiny(VitPrecision::F16, TINY_F16_COS_MIN, TINY_F16_REL_L2_MAX)
}

#[test]
fn span_embeddings_reject_a_mismatched_layout() -> Result<()> {
    let archive = Arc::new(GgufArchive::open_file(
        PathBuf::from(TINY_DIR).join("tiny-mmproj.gguf"),
    )?);
    let (model, _) = DeepSeekVit::from_gguf(archive, &Device::Cpu, VitPrecision::F32)?;
    let encoded = Tensor::zeros((5, 40), DType::F32, &Device::Cpu)?;
    let layout = TokenLayout { rows: 2, cols: 3 };
    assert!(model
        .image_span_embeddings(&encoded, layout, DType::F32)
        .is_err());
    Ok(())
}

#[test]
fn patch_count_must_fill_the_grid() -> Result<()> {
    let archive = Arc::new(GgufArchive::open_file(
        PathBuf::from(TINY_DIR).join("tiny-mmproj.gguf"),
    )?);
    let (model, _) = DeepSeekVit::from_gguf(archive, &Device::Cpu, VitPrecision::F32)?;
    let patches = Tensor::zeros((6, 588), DType::F32, &Device::Cpu)?;
    assert!(model.encode_image(&patches, 2, 4).is_err());
    Ok(())
}

#[derive(Clone, Copy)]
enum TestDevice {
    Cpu,
    Cuda,
}

impl FromStr for TestDevice {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            other => Err(format!("unknown device `{other}`")),
        }
    }
}

struct RealEnv {
    mmproj: Option<PathBuf>,
    golden: PathBuf,
    device: Device,
    precision: VitPrecision,
    images: Option<Vec<String>>,
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

impl RealEnv {
    fn from_env() -> Self {
        let _ = tracing_subscriber::fmt().try_init();
        let need = |name| env_var(name).unwrap_or_else(|| panic!("{name} must be set"));
        let device = match env_var("DSV41_VISION_DEVICE")
            .map(|v| v.parse::<TestDevice>().unwrap())
            .unwrap_or(TestDevice::Cpu)
        {
            TestDevice::Cpu => Device::Cpu,
            TestDevice::Cuda => Device::new_cuda(0).unwrap(),
        };
        let precision = env_var("DSV41_VISION_PRECISION")
            .map(|v| v.parse::<VitPrecision>().unwrap())
            .unwrap_or_default();
        Self {
            mmproj: env_var("DSV41_MMPROJ").map(PathBuf::from),
            golden: PathBuf::from(need("DSV41_VISION_GOLDEN")),
            device,
            precision,
            images: env_var("DSV41_VISION_IMAGES")
                .map(|v| v.split(',').map(str::to_string).collect()),
        }
    }

    fn mmproj(&self) -> &Path {
        self.mmproj.as_deref().expect("DSV41_MMPROJ must be set")
    }

    fn manifest(&self) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(self.golden.join("manifest.json")).unwrap()).unwrap()
    }

    fn image_names(&self, manifest: &serde_json::Value) -> Vec<String> {
        let mut names = manifest["images"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        if let Some(filter) = &self.images {
            names.retain(|n| filter.contains(n));
        }
        names
    }
}

fn official_processor() -> ImageProcessorConfig {
    ImageProcessorConfig {
        patch_size: 14,
        downsample_ratio: 3,
        max_image_tokens: 1024,
        min_pixels: 295_936,
        max_wh_ratio: None,
    }
}

#[test]
#[ignore = "needs DSV41_MMPROJ and DSV41_VISION_GOLDEN"]
fn real_mmproj_matches_golden() -> Result<()> {
    let env = RealEnv::from_env();
    let manifest = env.manifest();
    let started = Instant::now();
    let archive = Arc::new(GgufArchive::open_file(env.mmproj())?);
    let (model, report) = DeepSeekVit::from_gguf(archive, &env.device, env.precision)?;
    println!(
        "VISION_LOAD seconds={:.2} v100={} precision={} layers={} {}",
        started.elapsed().as_secs_f64(),
        mistralrs_core::v100_enabled(),
        env.precision,
        model.config().num_layers,
        report.summary()
    );
    assert_eq!(
        report.overflowed().count(),
        0,
        "a weight overflows the stored dtype"
    );
    for name in env.image_names(&manifest) {
        let info = &manifest["images"][&name];
        let (n_h, n_w) = (
            info["n_vit_h"].as_u64().unwrap() as usize,
            info["n_vit_w"].as_u64().unwrap() as usize,
        );
        let dir = env.golden.join(&name);
        let patches = patches_tensor(
            npy_bf16_bits(&dir.join("patches_bf16_bits.npy"))
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32())
                .collect(),
            n_h * n_w,
            &env.device,
        );
        let mut trace = ActivationTrace::default();
        let vit = model.encode_vit_traced(&patches, n_h, n_w, Some(&mut trace))?;
        let aligned = model.align(&vit, n_h, n_w)?;
        let mut times = Vec::new();
        for _ in 0..TIMED_RUNS {
            env.device.synchronize()?;
            let t = Instant::now();
            let out = model.encode_image(&patches, n_h, n_w)?;
            env.device.synchronize()?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
            drop(out);
        }
        times.sort_by(f64::total_cmp);
        let vit_m = metrics(&npy_f32(&dir.join("vit_f32.npy")), &flat(&vit));
        let ali_m = metrics(&npy_f32(&dir.join("aligner_f32.npy")), &flat(&aligned));
        let bf16_vit = metrics(&npy_f32(&dir.join("vit_bf16.npy")), &flat(&vit));
        let bf16_ali = metrics(&npy_f32(&dir.join("aligner_bf16.npy")), &flat(&aligned));
        let peak = trace.block_max_abs.iter().cloned().fold(0f32, f32::max);
        let against_policy = |label: &str, got: &Tensor| {
            let path = dir.join(format!("{label}_policy_f16.npy"));
            path.exists()
                .then(|| metrics(&npy_f32(&path), &flat(got)).rel_l2)
        };
        println!(
            "VISION_RESULT image={name} grid={n_h}x{n_w} embeddings={} encode_ms_min={:.1} encode_ms_median={:.1} \
             vit_cos={:.6} vit_rel_l2={:.3e} aligner_cos={:.6} aligner_rel_l2={:.3e} \
             vs_bf16_vit_rel_l2={:.3e} vs_bf16_aligner_rel_l2={:.3e} \
             vs_policy_vit_rel_l2={:?} vs_policy_aligner_rel_l2={:?} peak_residual={peak:.2}",
            (n_h.div_ceil(3)) * (n_w.div_ceil(3)),
            times[0],
            times[times.len() / 2],
            vit_m.cos,
            vit_m.rel_l2,
            ali_m.cos,
            ali_m.rel_l2,
            bf16_vit.rel_l2,
            bf16_ali.rel_l2,
            against_policy("vit", &vit),
            against_policy("aligner", &aligned),
        );
        println!(
            "VISION_TRACE image={name} block_max_abs={:?} aligner_max_abs_err={:.3e} vit_max_abs_err={:.3e}",
            trace.block_max_abs, ali_m.max_abs_err, vit_m.max_abs_err
        );
        match env.precision {
            VitPrecision::F32 => {
                for (label, m) in [("vit", &vit_m), ("aligner", &ali_m)] {
                    assert!(
                        m.cos >= REAL_F32_COS_MIN && m.rel_l2 <= REAL_F32_REL_L2_MAX,
                        "{name} {label}: cos {} rel_l2 {}",
                        m.cos,
                        m.rel_l2
                    );
                }
            }
            VitPrecision::F16 => {
                // the checkpoint's own bf16 run sits much further from exact math than the f16 policy does
                for (label, m) in [("vit", &vit_m), ("aligner", &ali_m)] {
                    let official = metrics(
                        &npy_f32(&dir.join(format!("{label}_f32.npy"))),
                        &npy_f32(&dir.join(format!("{label}_bf16.npy"))),
                    );
                    assert!(
                        m.rel_l2 < official.rel_l2 * F16_VS_BF16_MAX_RATIO && m.cos > official.cos,
                        "{name} {label}: f16 rel_l2 {} vs official bf16 {}",
                        m.rel_l2,
                        official.rel_l2
                    );
                }
                assert!(
                    ali_m.cos >= F16_ALIGNER_COS_MIN,
                    "{name}: aligner cos {}",
                    ali_m.cos
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs DSV41_VISION_GOLDEN"]
fn real_images_preprocess_to_golden_bits() {
    let env = RealEnv::from_env();
    let manifest = env.manifest();
    let cfg = official_processor();
    let mut checked = 0;
    for name in env.image_names(&manifest) {
        let dir = env.golden.join(&name);
        let source = dir.join("source_rgb.png");
        if !source.exists() {
            continue;
        }
        let rgb = decode_rgb(&std::fs::read(&source).unwrap()).unwrap();
        let prepared = prepare_image(&RgbView::from(&rgb), &cfg).unwrap();
        let info = &manifest["images"][&name];
        assert_eq!(
            prepared.n_vit_h as u64,
            info["n_vit_h"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            prepared.n_vit_w as u64,
            info["n_vit_w"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            prepared.layout.rows as u64,
            info["n_llm_h"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            prepared.layout.cols as u64,
            info["n_llm_w"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            prepared.layout.n_tokens() as u64,
            info["n_image_tokens"].as_u64().unwrap()
        );
        let expected = npy_bf16_bits(&dir.join("patches_bf16_bits.npy"));
        let got = prepared
            .patches
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(got.len(), expected.len(), "{name}");
        let mismatches = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
        assert_eq!(mismatches, 0, "{name}: {mismatches} patch values differ");
        if let (Some(images), Some(file)) =
            (env_var("DSV41_VISION_IMAGE_DIR"), info["file"].as_str())
        {
            let encoded = PathBuf::from(images).join(file);
            if encoded.exists() && !file.ends_with(".png") {
                let decoded = decode_rgb(&std::fs::read(&encoded).unwrap()).unwrap();
                let differing = decoded
                    .as_raw()
                    .iter()
                    .zip(rgb.as_raw())
                    .filter(|(a, b)| a != b)
                    .count();
                let max_diff = decoded
                    .as_raw()
                    .iter()
                    .zip(rgb.as_raw())
                    .map(|(a, b)| a.abs_diff(*b))
                    .max();
                println!(
                    "VISION_DECODE image={name} file={file} bytes_differ={differing}/{} max_abs_diff={max_diff:?}",
                    rgb.as_raw().len()
                );
            }
        }
        checked += 1;
    }
    assert!(
        checked > 0,
        "no source_rgb.png found in the golden directory"
    );
}

const TIMING_GRIDS: [(usize, usize); 3] = [(39, 39), (93, 93), (96, 96)];

#[test]
#[ignore = "needs DSV41_MMPROJ"]
fn real_mmproj_timing_on_synthetic_grids() -> Result<()> {
    let env = RealEnv::from_env();
    let archive = Arc::new(GgufArchive::open_file(env.mmproj())?);
    let (model, _) = DeepSeekVit::from_gguf(archive, &env.device, env.precision)?;
    let patch_len = model.config().patch_len();
    for (n_h, n_w) in TIMING_GRIDS {
        let patches =
            Tensor::randn(0f32, 0.5, (n_h * n_w, patch_len), &env.device)?.clamp(-1f32, 1f32)?;
        let mut times = Vec::new();
        for _ in 0..=TIMED_RUNS {
            env.device.synchronize()?;
            let t = Instant::now();
            let out = model.encode_image(&patches, n_h, n_w)?;
            env.device.synchronize()?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(out.dims()[0], n_h.div_ceil(3) * n_w.div_ceil(3));
        }
        let first = times.remove(0);
        times.sort_by(f64::total_cmp);
        println!(
            "VISION_TIMING precision={} grid={n_h}x{n_w} patches={} first_ms={first:.1} min_ms={:.1} median_ms={:.1}",
            env.precision,
            n_h * n_w,
            times[0],
            times[times.len() / 2]
        );
    }
    Ok(())
}
