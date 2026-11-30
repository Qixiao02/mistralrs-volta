#![cfg(all(feature = "cuda", feature = "v100"))]

use candle_core::{cuda::cudarc::driver::sys::CUdevice_attribute, DType, Device, Result, Tensor};
use half::{bf16, f16};
use mistralrs_quant::{
    gguf_iq_decode_block, GgufDType, GgufIqPolicy, GgufIqProfile, GgufPackedWeight,
    GgufPrefillGemm, PackedGguf, QuantMethod, QuantMethodConfig, UnquantLinear,
};
use sha2::{Digest, Sha256};

const K: usize = 5120;
const GLOBAL_HEADS: usize = 48;
const TP_RANKS: usize = 4;
const VALUE_TILES: usize = 3;
const TILE_HEADS: usize = GLOBAL_HEADS / VALUE_TILES;
const LOCAL_TILE_HEADS: usize = TILE_HEADS / TP_RANKS;
const LOCAL_HEADS: usize = GLOBAL_HEADS / TP_RANKS;
const M: usize = 251;
const MAX_INPUT_ROWS: usize = 8192;
const FIXED_M: usize = 256;
const BUCKET_ROWS: usize = 128;
const SPLITS: [usize; 2] = [128, 160];
const INPUT_SEED: u32 = 0x7e14_c2a9;
const INPUT_MIN_EXPONENT: u16 = 9;
const INPUT_EXPONENTS: u16 = 7;
const IQ_SEED: u32 = 0xc067_9e35;
const IQ_SCALE_BITS: u16 = 0x1400;
const ALPHA_ENV: &str = "MISTRALRS_PREFILL_GDN_ALPHA_BF16";
const BETA_ENV: &str = "MISTRALRS_PREFILL_GDN_BETA_BF16";
const LAYER_ENV: &str = "MISTRALRS_PREFILL_GDN_SOURCE_LAYER";
const FIXED_ENV: &str = "MISTRALRS_PREFILL_GDN_FIXED256";
const BUCKET_ENV: &str = "MISTRALRS_PREFILL_GDN_BUCKET128";
const IQ_ENV: &str = "MISTRALRS_PREFILL_GDN_IQ4_XS";
const Q4_BUDGET_ENV: &str = "MISTRALRS_V100_GGUF_Q4_CHUNKS_MB";

struct Weight {
    gpu_cast: Tensor,
    cpu_cast: Tensor,
}

struct Case {
    name: &'static str,
    rank: Option<usize>,
    n: usize,
}

fn random_word(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn halves(tensor: &Tensor) -> Result<Vec<f16>> {
    assert_eq!(tensor.dtype(), DType::F16);
    let values = tensor.flatten_all()?.to_vec1::<f16>()?;
    assert!(values.iter().all(|value| value.is_finite()));
    Ok(values)
}

fn half_sha(values: &[f16]) -> String {
    let mut sha = Sha256::new();
    for value in values {
        sha.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn read_weight(role: &str, variable: &str, source_layer: usize, device: &Device) -> Result<Weight> {
    let path = std::env::var(variable).map_err(candle_core::Error::wrap)?;
    let bytes = std::fs::read(&path).map_err(candle_core::Error::wrap)?;
    assert_eq!(bytes.len(), GLOBAL_HEADS * K * std::mem::size_of::<bf16>());
    let values = bytes
        .chunks_exact(2)
        .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
        .collect::<Vec<_>>();
    assert!(values.iter().all(|value| value.to_f32().is_finite()));
    let original = Tensor::from_vec(values, (GLOBAL_HEADS, K), &Device::Cpu)?;
    let gpu_cast = original
        .to_device(device)?
        .to_dtype(DType::F16)?
        .contiguous()?;
    let cpu_cast = original
        .to_dtype(DType::F16)?
        .contiguous()?
        .to_device(device)?;
    let gpu = halves(&gpu_cast)?;
    let cpu = halves(&cpu_cast)?;
    println!(
        "{}",
        serde_json::json!({
            "mode": "gdn_small_weight", "tensor": format!("blk.{source_layer}.ssm_{role}.weight"),
            "path": path, "raw_bytes": bytes.len(), "raw_sha256": format!("{:x}", Sha256::digest(&bytes)),
            "raw_dtype": "BF16 little-endian", "runtime_dtype": "F16", "n": GLOBAL_HEADS, "k": K,
            "head_sharded_cast": "BF16 GPU then F16", "replicated_cast": "BF16 CPU then F16 then GPU",
            "gpu_cast_f16_sha256": half_sha(&gpu), "cpu_cast_f16_sha256": half_sha(&cpu),
            "cast_different_bits": gpu.iter().zip(&cpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
            "finite": true, "diagnostic_only": true,
        })
    );
    Ok(Weight { gpu_cast, cpu_cast })
}

fn head_rows(weight: &Tensor, rank: usize) -> Result<Tensor> {
    let parts = (0..VALUE_TILES)
        .map(|tile| {
            weight.narrow(
                0,
                tile * TILE_HEADS + rank * LOCAL_TILE_HEADS,
                LOCAL_TILE_HEADS,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 0)?.contiguous()
}

fn unquantized(weight: Tensor) -> Result<UnquantLinear> {
    <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(candle_nn::Linear::new(
        weight, None,
    )))
}

fn report(
    case: &Case,
    comparison: &str,
    segments: &[usize],
    reference: &Tensor,
    actual: &Tensor,
) -> Result<usize> {
    assert_eq!(reference.dims(), actual.dims());
    let compared_rows = reference.dim(1)?;
    let reference = halves(reference)?;
    let actual = halves(actual)?;
    let mut different = 0usize;
    let mut max_abs = 0f64;
    let mut error_squared = 0f64;
    let mut reference_squared = 0f64;
    for (a, b) in reference.iter().zip(&actual) {
        different += usize::from(a.to_bits() != b.to_bits());
        let a = f64::from(a.to_f32());
        let error = a - f64::from(b.to_f32());
        max_abs = max_abs.max(error.abs());
        error_squared += error * error;
        reference_squared += a * a;
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": "gdn_small_split", "case": case.name, "rank": case.rank, "n": case.n, "k": K,
            "comparison": comparison, "reference_m": M, "actual_m_segments": segments,
            "compared_rows": compared_rows, "dtype": "F16", "elements": reference.len(), "different_bits": different,
            "max_abs": max_abs, "relative_l2": (reference_squared > 0.).then(|| (error_squared / reference_squared).sqrt()),
            "finite": true, "bitwise_equal": different == 0, "diagnostic_only": true,
        })
    );
    Ok(different)
}

fn padded(input: &Tensor, start: usize, rows: usize) -> Result<Tensor> {
    Tensor::cat(
        &[
            input.narrow(1, start, rows)?,
            Tensor::zeros((1, FIXED_M - rows, K), DType::F16, input.device())?,
        ],
        1,
    )
}

fn bucket_forward(
    layer: &dyn QuantMethod,
    input: &Tensor,
    start: usize,
    rows: usize,
) -> Result<Tensor> {
    let padded_rows = rows.div_ceil(BUCKET_ROWS) * BUCKET_ROWS;
    let padded = input
        .narrow(1, start, rows)?
        .pad_with_zeros(1, 0, padded_rows - rows)?;
    let output = layer.forward(&padded)?;
    let _ = halves(&output)?;
    output.narrow(1, 0, rows)
}

fn bucket_shape(case: &Case, segments: &[usize]) {
    println!(
        "{}",
        serde_json::json!({
            "mode": "gdn_small_bucket_shape", "case": case.name, "rank": case.rank, "n": case.n,
            "logical_m_segments": segments,
            "padded_m_segments": segments.iter().map(|rows| rows.div_ceil(BUCKET_ROWS) * BUCKET_ROWS).collect::<Vec<_>>(),
            "bucket_rows": BUCKET_ROWS, "diagnostic_only": true,
        })
    );
}

fn run_case(
    case: Case,
    layer: &dyn QuantMethod,
    input: &Tensor,
    fixed: bool,
    bucket: bool,
) -> Result<()> {
    let whole = input.narrow(1, 0, M)?;
    let reference = layer.forward(&whole)?;
    assert_eq!(reference.dims(), &[1, M, case.n]);
    let repeat = layer.forward(&whole)?;
    assert_eq!(
        report(&case, "same_m_repeat", &[M], &reference, &repeat)?,
        0
    );
    for split in SPLITS {
        let first = layer.forward(&input.narrow(1, 0, split)?)?;
        let second = layer.forward(&input.narrow(1, split, M - split)?)?;
        let joined = Tensor::cat(&[first, second], 1)?;
        report(
            &case,
            "full_vs_split",
            &[split, M - split],
            &reference,
            &joined,
        )?;
        if bucket && split == BUCKET_ROWS {
            report(
                &case,
                "full_vs_split_first128",
                &[split, M - split],
                &reference.narrow(1, 0, split)?,
                &joined.narrow(1, 0, split)?,
            )?;
            report(
                &case,
                "full_vs_split_remaining123",
                &[split, M - split],
                &reference.narrow(1, split, M - split)?,
                &joined.narrow(1, split, M - split)?,
            )?;
        }
    }
    let long = layer.forward(input)?;
    let _ = halves(&long)?;
    report(
        &case,
        "m8192_prefix",
        &[MAX_INPUT_ROWS],
        &reference,
        &long.narrow(1, 0, M)?,
    )?;
    if fixed || bucket {
        let full_fixed = layer.forward(&padded(input, 0, M)?)?.narrow(1, 0, M)?;
        if fixed {
            report(&case, "m256_prefix", &[FIXED_M], &reference, &full_fixed)?;
            for split in SPLITS {
                let first = layer
                    .forward(&padded(input, 0, split)?)?
                    .narrow(1, 0, split)?;
                let second =
                    layer
                        .forward(&padded(input, split, M - split)?)?
                        .narrow(1, 0, M - split)?;
                let joined = Tensor::cat(&[first, second], 1)?;
                report(
                    &case,
                    "all_calls_m256",
                    &[split, M - split],
                    &full_fixed,
                    &joined,
                )?;
            }
        }
        if bucket {
            let full_bucket = bucket_forward(layer, input, 0, M)?;
            bucket_shape(&case, &[M]);
            report(
                &case,
                "bucket128_vs_original251",
                &[M],
                &reference,
                &full_bucket,
            )?;
            report(
                &case,
                "bucket128_vs_fixed256",
                &[M],
                &full_fixed,
                &full_bucket,
            )?;
            for split in SPLITS {
                let first = bucket_forward(layer, input, 0, split)?;
                let second = bucket_forward(layer, input, split, M - split)?;
                let joined = Tensor::cat(&[first, second], 1)?;
                bucket_shape(&case, &[split, M - split]);
                report(
                    &case,
                    "bucket128_vs_original251",
                    &[split, M - split],
                    &reference,
                    &joined,
                )?;
                report(
                    &case,
                    "bucket128_vs_fixed256",
                    &[split, M - split],
                    &full_fixed,
                    &joined,
                )?;
            }
        }
    }
    Ok(())
}

fn iq_weight(n: usize) -> Result<GgufPackedWeight> {
    let dtype = GgufDType::IQ4_XS;
    let block_bytes = dtype.type_size().unwrap();
    let block_values = dtype.block_size().unwrap();
    let mut bytes = vec![0u8; n * K / block_values * block_bytes];
    let mut state = IQ_SEED ^ n as u32;
    let mut decoded = vec![f16::ZERO; block_values];
    for block in bytes.chunks_exact_mut(block_bytes) {
        for byte in block.iter_mut() {
            *byte = random_word(&mut state) as u8;
        }
        block[..2].copy_from_slice(&IQ_SCALE_BITS.to_le_bytes());
        gguf_iq_decode_block(dtype, block, &mut decoded)?;
        assert!(decoded.iter().all(|value| value.is_finite()));
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": "gdn_small_iq_fixture", "dtype": "IQ4_XS", "source": "synthetic valid finite blocks",
            "n": n, "k": K, "seed": IQ_SEED ^ n as u32, "d_bits": IQ_SCALE_BITS,
            "raw_sha256": format!("{:x}", Sha256::digest(&bytes)), "finite": true,
        })
    );
    GgufPackedWeight::new(dtype, vec![n, K], bytes)
}

#[test]
#[ignore = "requires reserved SM70 and raw BF16 alpha/beta fixtures; reports split differences diagnostically"]
fn sm70_gdn_small_unquantized_prefill_split_diagnostic() -> Result<()> {
    let source_layer = std::env::var(LAYER_ENV)
        .map(|value| value.parse::<usize>().map_err(candle_core::Error::wrap))
        .unwrap_or(Ok(0))?;
    let fixed = std::env::var(FIXED_ENV).as_deref() == Ok("1");
    let bucket = std::env::var(BUCKET_ENV).as_deref() == Ok("1");
    let iq = std::env::var(IQ_ENV).as_deref() == Ok("1");
    let device = Device::new_cuda(0)?;
    let context = device.as_cuda_device()?.cuda_stream().context().clone();
    let major = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(candle_core::Error::wrap)?;
    let minor = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(candle_core::Error::wrap)?;
    assert_eq!((major, minor), (7, 0));
    assert!(!candle_core::cuda_backend::gemm_reduced_precision_f16());
    let alpha = read_weight("alpha", ALPHA_ENV, source_layer, &device)?;
    let beta = read_weight("beta", BETA_ENV, source_layer, &device)?;
    let mut state = INPUT_SEED;
    let values = (0..MAX_INPUT_ROWS * K)
        .map(|_| {
            let bits = random_word(&mut state);
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exponent = INPUT_MIN_EXPONENT + ((bits >> 10) as u16 % INPUT_EXPONENTS);
            f16::from_bits(sign | (exponent << 10) | (bits as u16 & 0x03ff))
        })
        .collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::json!({
            "mode": "gdn_small_identity", "source_layer": source_layer, "input_shape": [1, MAX_INPUT_ROWS, K],
            "input_seed": INPUT_SEED, "input_f16_sha256": half_sha(&values), "input_dtype": "F16",
            "gguf_policy": format!("{:?}", GgufIqPolicy::from_env()?), "fixed_m256": fixed,
            "optional_synthetic_iq4_xs": iq, "sm": 70, "gemm_reduced_precision_f16": false,
            "unquant_path": "rank3 -> contiguous rank2 -> Candle T/N gemmStridedBatchedEx count1 compute32F output16F DEFAULT_TENSOR_OP",
            "all_measured_m_exceed_gemv_limit8": true, "diagnostic_only": true,
        })
    );
    if bucket {
        println!(
            "{}",
            serde_json::json!({
                "mode": "gdn_small_bucket_identity", "environment": BUCKET_ENV,
                "bucket_rows": BUCKET_ROWS, "max_rows": FIXED_M, "whole_rows": M,
                "references": ["original251", "fixed256"], "diagnostic_only": true,
            })
        );
    }
    let input = Tensor::from_vec(values, (1, MAX_INPUT_ROWS, K), &device)?;
    for rank in 0..TP_RANKS {
        let a = head_rows(&alpha.gpu_cast, rank)?;
        let b = head_rows(&beta.gpu_cast, rank)?;
        let merged = unquantized(Tensor::cat(&[&b, &a], 0)?.contiguous()?)?;
        run_case(
            Case {
                name: "tp_merged_beta_alpha",
                rank: Some(rank),
                n: 2 * LOCAL_HEADS,
            },
            &merged,
            &input,
            fixed,
            bucket,
        )?;
        for (name, weight) in [
            ("tp_single_alpha_control", a),
            ("tp_single_beta_control", b),
        ] {
            let layer = unquantized(weight)?;
            run_case(
                Case {
                    name,
                    rank: Some(rank),
                    n: LOCAL_HEADS,
                },
                &layer,
                &input,
                fixed,
                bucket,
            )?;
        }
    }
    for (name, weight) in [
        ("replicated_alpha_n48_control", alpha.cpu_cast),
        ("replicated_beta_n48_control", beta.cpu_cast),
    ] {
        let layer = unquantized(weight)?;
        run_case(
            Case {
                name,
                rank: None,
                n: GLOBAL_HEADS,
            },
            &layer,
            &input,
            fixed,
            bucket,
        )?;
    }
    if iq {
        assert_eq!(
            GgufIqPolicy::from_env()?,
            GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll).with_prefill(GgufPrefillGemm::Tile)
        );
        assert_eq!(
            std::env::var(Q4_BUDGET_ENV).unwrap_or_else(|_| "0".to_string()),
            "0"
        );
        for (name, n) in [
            ("synthetic_blk0_qkv_iq4_xs", 2560),
            ("synthetic_blk0_z_iq4_xs", 1536),
        ] {
            let layer = PackedGguf::new(iq_weight(n)?, None, &device)?;
            run_case(
                Case {
                    name,
                    rank: None,
                    n,
                },
                &layer,
                &input,
                fixed,
                bucket,
            )?;
        }
    }
    device.synchronize()?;
    Ok(())
}
