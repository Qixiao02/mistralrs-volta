use std::{io::Write, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use half::f16;
use mistralrs_quant::{
    GgufArchive, GgufBindingMap, GgufDType, GgufPackedWeight, GgufTensorBinding, GgufWeightSource,
    PackedGguf, QuantMethod, QuantizedWeightSource, Shard,
};
#[cfg(feature = "v100")]
use mistralrs_quant::{
    GgufExpertCopy, GgufExpertSchedule, GgufExpertSlab, GgufIqPolicy, GgufIqProfile,
    GgufMoeSchedule, GgufPrefillGemm, GGUF_DENSE_GEMV_MAX_TOKENS,
};
use tempfile::NamedTempFile;

const FORMATS: [u32; 13] = [12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42];
const TOLERANCE: f32 = 0.003;
#[cfg(feature = "v100")]
const REPLAYS: usize = 16;
#[cfg(feature = "v100")]
const WIDE_F32_TOLERANCE: f64 = 0.00001;

fn fixture(dtype: GgufDType) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/gguf/iq/{}.bin", dtype.name())),
    )
    .unwrap()
}

fn weight(dtype: GgufDType, shape: Vec<usize>) -> Result<GgufPackedWeight> {
    let count = shape.iter().product::<usize>() / dtype.block_size().unwrap();
    GgufPackedWeight::new(dtype, shape, weight_bytes(dtype, count))
}

fn weight_bytes(dtype: GgufDType, count: usize) -> Vec<u8> {
    let raw = fixture(dtype);
    let size = dtype.type_size().unwrap();
    let mut bytes = Vec::with_capacity(count * size);
    for index in 0..count {
        let source = (6 + index % 4) * size;
        bytes.extend_from_slice(&raw[source..source + size]);
    }
    bytes
}

fn input(rows: usize, k: usize, device: &Device) -> Result<Tensor> {
    if std::env::var_os("GGUF_IQ_BENCH_FULL_SIGNIFICAND").is_some() {
        return stress_input(rows, k, device);
    }
    Tensor::from_vec(
        (0..rows * k)
            .map(|i| f16::from_f32(((i * 17 % 31) as f32 - 15.0) / 128.0))
            .collect::<Vec<_>>(),
        (rows, k),
        device,
    )
}

fn stress_input(rows: usize, k: usize, device: &Device) -> Result<Tensor> {
    const RNG_MULTIPLIER: u32 = 747_796_405;
    const RNG_INCREMENT: u32 = 2_891_336_453;
    const RNG_SCALE: f32 = 16_777_216.0;
    const OUTLIER_INTERVAL: usize = 127;
    const OUTLIER_SCALE: f32 = 16.0;
    const INPUT_SCALE: f32 = 0.3;
    Tensor::from_vec(
        (0..rows * k)
            .map(|i| {
                let bits = (i as u32)
                    .wrapping_mul(RNG_MULTIPLIER)
                    .wrapping_add(RNG_INCREMENT);
                f16::from_f32(
                    ((bits >> 8) as f32 / RNG_SCALE - 0.5)
                        * if i.is_multiple_of(OUTLIER_INTERVAL) {
                            OUTLIER_SCALE
                        } else {
                            INPUT_SCALE
                        },
                )
            })
            .collect::<Vec<_>>(),
        (rows, k),
        device,
    )
}

fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dims(), b.dims());
    let a = a
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let b = b
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (index, (&a, &b)) in a.iter().zip(&b).enumerate() {
        assert!(
            (a - b).abs() <= TOLERANCE * (1.0 + b.abs()),
            "output {index}: {a} vs {b}"
        );
    }
    Ok(())
}

fn archive(weight: &GgufPackedWeight, bytes: &[u8]) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    archive_named(weight, bytes, "blk.0.linear.weight")
}

/// A GGUF holding each `(name, weight, bytes)`, data aligned to 32 bytes.
/// A GGUF file holding `tensors` plus a one-block IQ4_NL marker, so K-quant-only sets still load packed as they do
/// inside an IQ checkpoint.
#[cfg(feature = "v100")]
fn archive_tensors(
    tensors: &[(&str, &GgufPackedWeight, &[u8])],
) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let marker_bytes = vec![0u8; GgufDType::IQ4_NL.type_size().unwrap()];
    let marker = GgufPackedWeight::new(
        GgufDType::IQ4_NL,
        vec![1, GgufDType::IQ4_NL.block_size().unwrap()],
        marker_bytes.clone(),
    )?;
    let tensors = tensors
        .iter()
        .copied()
        .chain([("fixture.iq.weight", &marker, marker_bytes.as_slice())])
        .collect::<Vec<_>>();
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    let mut offset = 0u64;
    for (name, weight, bytes) in &tensors {
        raw.extend_from_slice(&(name.len() as u64).to_le_bytes());
        raw.extend_from_slice(name.as_bytes());
        raw.extend_from_slice(&(weight.shape().len() as u32).to_le_bytes());
        for &dim in weight.shape().iter().rev() {
            raw.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        raw.extend_from_slice(&weight.dtype().raw().to_le_bytes());
        raw.extend_from_slice(&offset.to_le_bytes());
        offset += (bytes.len().div_ceil(32) * 32) as u64;
    }
    raw.resize(raw.len().div_ceil(32) * 32, 0);
    for (_, _, bytes) in &tensors {
        raw.extend_from_slice(bytes);
        raw.resize(raw.len().div_ceil(32) * 32, 0);
    }
    let mut file = NamedTempFile::new()?;
    file.write_all(&raw)?;
    file.flush()?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    Ok((file, archive))
}

fn archive_named(
    weight: &GgufPackedWeight,
    bytes: &[u8],
    name: &str,
) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    raw.extend_from_slice(&(name.len() as u64).to_le_bytes());
    raw.extend_from_slice(name.as_bytes());
    raw.extend_from_slice(&(weight.shape().len() as u32).to_le_bytes());
    for &dim in weight.shape().iter().rev() {
        raw.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    raw.extend_from_slice(&weight.dtype().raw().to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    let marker_name = "fixture.iq.weight";
    raw.extend_from_slice(&(marker_name.len() as u64).to_le_bytes());
    raw.extend_from_slice(marker_name.as_bytes());
    raw.extend_from_slice(&2u32.to_le_bytes());
    raw.extend_from_slice(&32u64.to_le_bytes());
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.extend_from_slice(&20u32.to_le_bytes());
    raw.extend_from_slice(&((bytes.len().div_ceil(32) * 32) as u64).to_le_bytes());
    raw.resize(raw.len().div_ceil(32) * 32, 0);
    raw.extend_from_slice(bytes);
    raw.resize(raw.len().div_ceil(32) * 32, 0);
    raw.extend_from_slice(&[0u8; 18]);
    raw.resize(raw.len().div_ceil(32) * 32, 0);
    let mut file = NamedTempFile::new()?;
    file.write_all(&raw)?;
    file.flush()?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    Ok((file, archive))
}

#[test]
fn packed_iq_tp_cuts_preserve_original_blocks_and_scales() -> Result<()> {
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        let matrix = weight(dtype, vec![7, 2560])?;
        let expected = matrix.decode(&Device::Cpu)?;
        for rank in 0..4 {
            let shard = matrix.narrow(1, rank * 640, 640)?;
            assert_eq!(shard.shape(), &[7, 640]);
            assert!(
                shard.storage_bytes()
                    <= 7 * (640 + 2 * dtype.block_size().unwrap())
                        .div_ceil(dtype.block_size().unwrap())
                        * dtype.type_size().unwrap()
            );
            let actual = shard
                .decode(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f16>()?;
            let expected = expected
                .narrow(1, rank * 640, 640)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f16>()?;
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let nested = shard.narrow(1, 31, 129)?.decode(&Device::Cpu)?;
            close(
                &nested,
                &matrix
                    .decode(&Device::Cpu)?
                    .narrow(1, rank * 640 + 31, 129)?,
            )?;
        }
        let stacked = weight(dtype, vec![3, 4, 512])?;
        close(
            &stacked.narrow(1, 1, 2)?.decode(&Device::Cpu)?,
            &stacked.decode(&Device::Cpu)?.narrow(1, 1, 2)?,
        )?;
    }
    Ok(())
}

#[test]
fn native_iq_loader_keeps_weights_packed_and_handles_structural_tp() -> Result<()> {
    for raw in FORMATS {
        if matches!(raw, 12..=14) {
            continue;
        }
        let dtype = GgufDType::new(raw);
        let bytes = fixture(dtype);
        let matrix =
            GgufPackedWeight::new(dtype, vec![64, dtype.block_size().unwrap()], bytes.clone())?;
        let (_file, archive) = archive(&matrix, &bytes)?;
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.layers.0.linear.weight",
                GgufTensorBinding::tensor("blk.0.linear.weight"),
            )
            .with_binding(
                "model.layers.0.split.weight",
                GgufTensorBinding::tensor("blk.0.linear.weight").slice(0, 5, 17),
            )
            .with_binding(
                "model.layers.0.concat.weight",
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor("blk.0.linear.weight").slice(0, 6, 3),
                        GgufTensorBinding::tensor("blk.0.linear.weight").slice(0, 8, 2),
                    ],
                    0,
                ),
            );
        let source = GgufWeightSource::new(archive, &bindings, DType::F16)?;
        assert_eq!(source.shard_alignment("model.layers.0.linear")?, 1);
        let layer = source
            .load_linear(
                "model.layers.0.concat",
                &Device::Cpu,
                Shard::Simple {
                    dim: 0,
                    rank: 0,
                    world_size: 1,
                },
            )?
            .unwrap();
        assert!(layer.get_qtensor().is_none());
        assert_eq!(layer.name(), "GGUF-IQ");
        let expected = Tensor::cat(
            &[
                matrix.narrow(0, 6, 3)?.decode(&Device::Cpu)?,
                matrix.narrow(0, 8, 2)?.decode(&Device::Cpu)?,
            ],
            0,
        )?;
        close(&layer.dequantize_w()?, &expected)?;
        let input = input(2, dtype.block_size().unwrap(), &Device::Cpu)?;
        close(
            &layer.forward(&input)?,
            &input
                .to_dtype(DType::F32)?
                .matmul(&expected.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::F16)?,
        )?;
    }
    Ok(())
}

fn check_execution(device: &Device) -> Result<()> {
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        let matrix = weight(dtype, vec![7, 512])?;
        let cpu = PackedGguf::new(matrix.clone(), None, &Device::Cpu)?;
        let layer = PackedGguf::new(matrix.clone(), None, device)?;
        for m in [1, 2, 8, 17] {
            let host_input = input(m, 512, &Device::Cpu)?;
            close(
                &layer.forward(&host_input.to_device(device)?)?,
                &cpu.forward(&host_input)?,
            )?;
        }
        let ids = Tensor::from_vec(vec![6u32, 0, 3, 3], (2, 2), device)?;
        close(
            &layer.embedding_forward(&ids, DType::F16)?,
            &cpu.embedding_forward(&ids.to_device(&Device::Cpu)?, DType::F16)?,
        )?;
        let experts = weight(dtype, vec![3, 7, 512])?;
        let cpu = PackedGguf::new(experts.clone(), None, &Device::Cpu)?;
        let gpu = PackedGguf::new(experts, None, device)?;
        let ids = Tensor::from_vec(vec![2u32, 0, 1, 1], (2, 2), device)?;
        for slots in [1, 2] {
            let x = input(2 * slots, 512, &Device::Cpu)?.reshape((2, slots, 512))?;
            close(
                &gpu.gather_forward(&x.to_device(device)?, &ids)?,
                &cpu.gather_forward(&x, &ids.to_device(&Device::Cpu)?)?,
            )?;
        }
        let x = input(2, 640, &Device::Cpu)?;
        let shard = weight(dtype, vec![7, 2560])?.narrow(1, 640, 640)?;
        let expected = PackedGguf::new(shard.clone(), None, &Device::Cpu)?.forward(&x)?;
        close(
            &PackedGguf::new(shard, None, device)?.forward(&x.to_device(device)?)?,
            &expected,
        )?;
    }
    Ok(())
}

#[test]
fn cpu_iq_dense_experts_and_embedding_execute_without_full_expansion() -> Result<()> {
    check_execution(&Device::Cpu)
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_dense_experts_embedding_and_tp_views() -> Result<()> {
    check_execution(&Device::new_cuda(0)?)
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_profile_roles_and_head_fallbacks() -> Result<()> {
    let device = Device::new_cuda(0)?;
    for (raw, name, experts, selected) in [
        (14, "output.weight", false, true),
        (14, "blk.0.attn_qkv.weight", false, false),
        (20, "blk.0.ffn_gate_exps.weight", true, false),
        (20, "blk.0.ffn_down_exps.weight", true, true),
        (42, "blk.0.ffn_down_exps.weight", true, true),
    ] {
        let dtype = GgufDType::new(raw);
        let k = 512;
        let shape = if experts { vec![3, 37, k] } else { vec![37, k] };
        let matrix = weight(dtype, shape)?;
        let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let (_file, archive) = archive_named(&matrix, &bytes, name)?;
        let bindings = GgufBindingMap::new()
            .with_binding("projection.weight", GgufTensorBinding::tensor(name));
        let load = |profile| -> Result<Arc<dyn QuantMethod>> {
            Ok(
                GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                    .with_v100_iq_policy(GgufIqPolicy::new(profile))
                    .load_linear(
                        "projection",
                        &device,
                        Shard::Simple {
                            dim: 0,
                            rank: 0,
                            world_size: 1,
                        },
                    )?
                    .unwrap(),
            )
        };
        let reference = load(GgufIqProfile::Reference)?;
        for profile in [
            GgufIqProfile::TensorCoreDownHead,
            GgufIqProfile::TensorCoreDecode,
        ] {
            let candidate = load(profile)?;
            for m in [1, 8, 17] {
                let x = stress_input(m, k, &device)?;
                let (actual, expected) = if experts {
                    let ids = Tensor::from_vec(
                        (0..m * 2).map(|i| (i % 2) as u32).collect::<Vec<_>>(),
                        (m, 2),
                        &device,
                    )?;
                    let x = x.reshape((m, 1, k))?;
                    (
                        candidate.gather_forward(&x, &ids)?,
                        reference.gather_forward(&x, &ids)?,
                    )
                } else {
                    let actual = candidate.v100_gguf_forward_partial(&x)?.unwrap();
                    let expected = reference.v100_gguf_forward_partial(&x)?.unwrap();
                    assert_eq!(
                        actual.flatten_all()?.to_vec1::<f32>()?,
                        expected.flatten_all()?.to_vec1::<f32>()?
                    );
                    (candidate.forward(&x)?, reference.forward(&x)?)
                };
                close(&actual, &expected)?;
                if !selected || (!experts && m > 8) {
                    assert_eq!(
                        actual.flatten_all()?.to_vec1::<f16>()?,
                        expected.flatten_all()?.to_vec1::<f16>()?
                    );
                }
            }
        }
    }
    Ok(())
}

/// One Q6_K head row in iq_head's exact order: per block, groups, parts and lanes, four f32 accumulators fed by FMAs
/// of the f16-rounded coefficients.
#[cfg(feature = "v100")]
fn q6k_head_row(row: &[u8], x: &[f16]) -> f32 {
    let mut sums = [0f32; 4];
    for (block, b) in row.chunks_exact(210).enumerate() {
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        let term = |acc: f32, x: f16, coefficient: f32| {
            x.to_f32().mul_add(f16::from_f32(coefficient).to_f32(), acc)
        };
        for group in 0..2 {
            for part in 0..2 {
                let scale = |offset: usize| d * f32::from(b[192 + group * 8 + part + offset] as i8);
                let (s0, s1, s2, s3) = (scale(0), scale(2), scale(4), scale(6));
                for lane in part * 16..(part + 1) * 16 {
                    let lo0 = i32::from(b[group * 64 + lane]);
                    let lo1 = i32::from(b[group * 64 + lane + 32]);
                    let hi = i32::from(b[128 + group * 32 + lane]);
                    let col = block * 256 + group * 128 + lane;
                    sums[0] = term(
                        sums[0],
                        x[col],
                        s0 * (((lo0 & 15) | ((hi & 3) << 4)) - 32) as f32,
                    );
                    sums[1] = term(
                        sums[1],
                        x[col + 32],
                        s1 * (((lo1 & 15) | (((hi >> 2) & 3) << 4)) - 32) as f32,
                    );
                    sums[2] = term(
                        sums[2],
                        x[col + 64],
                        s2 * (((lo0 >> 4) | (((hi >> 4) & 3) << 4)) - 32) as f32,
                    );
                    sums[3] = term(
                        sums[3],
                        x[col + 96],
                        s3 * (((lo1 >> 4) | ((hi >> 6) << 4)) - 32) as f32,
                    );
                }
            }
        }
    }
    ((sums[0] + sums[1]) + sums[2]) + sums[3]
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_head_matches_its_cpu_order_bit_for_bit() -> Result<()> {
    const N: usize = 77;
    const K: usize = 2560;
    let device = Device::new_cuda(0)?;
    let dtype = GgufDType::Q6_K;
    let matrix = weight(dtype, vec![N, K])?;
    let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
    let (_file, archive) = archive_named(&matrix, &bytes, "output.weight")?;
    let head = dense_gemv_layer(
        &archive,
        "output.weight",
        GgufIqProfile::TensorCoreGemvAll,
        &device,
        Shard::Simple {
            dim: 0,
            rank: 0,
            world_size: 1,
        },
    )?;
    let x = stress_input(1, K, &device)?;
    let xs = values::<f16>(&x)?;
    let row_bytes = K / 256 * 210;
    let expected = (0..N)
        .map(|row| {
            f16::from_f32(q6k_head_row(
                &bytes[row * row_bytes..(row + 1) * row_bytes],
                &xs,
            ))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        values::<f16>(&head.forward(&x)?)?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_head_profile_preserves_partial_k_fallback() -> Result<()> {
    const N: usize = 37;
    const K: usize = 2560;
    const WORLD: usize = 4;
    let device = Device::new_cuda_with_stream(0)?;
    let dtype = GgufDType::new(14);
    let matrix = weight(dtype, vec![N, K])?;
    let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
    let (_file, archive) = archive_named(&matrix, &bytes, "output.weight")?;
    let bindings = GgufBindingMap::new()
        .with_binding("head.weight", GgufTensorBinding::tensor("output.weight"));
    let shard = Shard::Simple {
        dim: 1,
        rank: 1,
        world_size: WORLD,
    };
    let load = |profile| -> Result<Arc<dyn QuantMethod>> {
        Ok(
            GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                .with_v100_iq_policy(GgufIqPolicy::new(profile))
                .load_linear("head", &device, shard)?
                .unwrap(),
        )
    };
    let reference = load(GgufIqProfile::Reference)?;
    let candidate = load(GgufIqProfile::TensorCoreDecode)?;
    let x = stress_input(1, K / WORLD, &device)?;
    close(&candidate.forward(&x)?, &reference.forward(&x)?)?;
    assert_eq!(
        candidate
            .v100_gguf_forward_partial(&x)?
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?,
        reference
            .v100_gguf_forward_partial(&x)?
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?
    );
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_graph_replays_retain_strict_decode_buffers_after_layer_drop() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::V100GgufCaptureScope;
    let backend = std::env::var("MISTRALRS_V100_GGUF_IQ").ok();
    let device = Device::new_cuda(0)?;
    let matrix = weight(GgufDType::new(14), vec![2048, 2560])?;
    std::env::set_var("MISTRALRS_V100_GGUF_IQ", "reference");
    let reference = PackedGguf::new(matrix.clone(), None, &device)?;
    let first = stress_input(1, 2560, &device)?;
    let second = (&first * 0.5)?;
    let mut expected = Vec::new();
    for x in [&first, &second] {
        expected.push(
            reference
                .v100_gguf_forward_partial(x)?
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
    }
    std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore-decode");
    let candidate = Arc::new(PackedGguf::new(matrix, None, &device)?);
    if let Some(backend) = backend {
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", backend);
    } else {
        std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    }
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for (index, input) in [first.clone(), second.clone()].into_iter().enumerate() {
            let candidate = candidate.clone();
            let expected = &expected[index];
            handles.push(scope.spawn(move || -> Result<()> {
                for _ in 0..REPLAYS {
                    let values = candidate
                        .v100_gguf_forward_partial(&input)?
                        .unwrap()
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    assert_eq!(&values, expected);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    })?;
    let retained = candidate.v100_gguf_forward_partial(&first)?.unwrap();
    let _next = candidate.v100_gguf_forward_partial(&second)?.unwrap();
    assert_eq!(retained.flatten_all()?.to_vec1::<f32>()?, expected[0]);
    let output = candidate.forward(&first)?;
    device.synchronize()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let scope = V100GgufCaptureScope::new(&stream)?;
    unsafe { stream.context().disable_event_tracking() };
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let captured = candidate.v100_gguf_forward_partial(&first);
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let captured = captured?.unwrap();
    let graph = graph.map_err(Error::wrap)?.unwrap();
    let resources = V100GgufCaptureScope::take_resources(&stream);
    assert_eq!(resources.weight_count(), 1);
    drop(scope);
    drop(first);
    drop(second);
    drop(candidate);
    for _ in 0..REPLAYS {
        graph.launch().map_err(Error::wrap)?;
        assert_eq!(captured.flatten_all()?.to_vec1::<f32>()?, expected[0]);
    }
    stream.synchronize().map_err(Error::wrap)?;
    drop(graph);
    drop(resources);
    assert_eq!(
        output.flatten_all()?.to_vec1::<f16>()?,
        expected[0]
            .iter()
            .copied()
            .map(f16::from_f32)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_parallel_loading_uses_a_private_capture_stream() -> Result<()> {
    struct WorkerLifetime(Arc<std::sync::Barrier>);
    impl Drop for WorkerLifetime {
        fn drop(&mut self) {
            self.0.wait();
        }
    }
    const WORKERS: usize = 4;
    const LOADS: usize = 3;
    let finished = Arc::new(std::sync::Barrier::new(WORKERS));
    let device = Device::new_cuda(0)?;
    let dtype = GgufDType::new(14);
    let matrix = weight(dtype, vec![512, 512])?;
    let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
    let (_file, archive) = archive_named(&matrix, &bytes, "blk.0.attn_qkv.weight")?;
    let bindings = GgufBindingMap::new().with_binding(
        "projection.weight",
        GgufTensorBinding::tensor("blk.0.attn_qkv.weight"),
    );
    let source_for = |profile| -> Result<GgufWeightSource> {
        Ok(
            GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                .with_v100_iq_policy(GgufIqPolicy::new(profile)),
        )
    };
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    let reference = source_for(GgufIqProfile::Reference)?
        .load_linear("projection", &device, shard)?
        .unwrap();
    let x = stress_input(1, 512, &device)?;
    let expected = reference
        .v100_gguf_forward_partial(&x)?
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    let source = Arc::new(source_for(GgufIqProfile::TensorCoreDecode)?);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for _ in 0..WORKERS {
            let finished = finished.clone();
            let source = source.clone();
            let device = device.clone();
            let expected = &expected;
            let x = &x;
            handles.push(scope.spawn(move || -> Result<Vec<Arc<dyn QuantMethod>>> {
                // Keep CUDA thread-state teardown outside concurrent graph instantiation.
                let _lifetime = WorkerLifetime(finished);
                let mut layers = Vec::new();
                for _ in 0..LOADS {
                    let layer = source.load_linear("projection", &device, shard)?.unwrap();
                    let values = layer
                        .v100_gguf_forward_partial(x)?
                        .unwrap()
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    assert_eq!(&values, expected);
                    layers.push(layer);
                }
                Ok(layers)
            }));
        }
        let mut retained = Vec::new();
        for handle in handles {
            retained.extend(handle.join().unwrap()?);
        }
        assert_eq!(retained.len(), WORKERS * LOADS);
        Ok(())
    })?;
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_mixed_format_fusion_uses_the_same_operand_contract() -> Result<()> {
    use mistralrs_quant::{
        fused_glu, try_forward_with_shared_quantized_activation, try_fused_quantized_ffn,
        try_fused_quantized_gate_up, try_fused_quantized_qkv, GluActivationType,
    };
    let device = Device::new_cuda(0)?;
    let gate = PackedGguf::new(weight(GgufDType::new(20), vec![512, 512])?, None, &device)?;
    let up = PackedGguf::new(weight(GgufDType::new(21), vec![512, 512])?, None, &device)?;
    let down = PackedGguf::new(weight(GgufDType::new(22), vec![512, 512])?, None, &device)?;
    let x = (input(2, 512, &device)? * 0.001)?;
    let g = gate.forward(&x)?;
    let u = up.forward(&x)?;
    let shared = try_forward_with_shared_quantized_activation(&x, &[&gate, &up])?.unwrap();
    close(&shared[0], &g)?;
    close(&shared[1], &u)?;
    let expected = fused_glu(&g, &u, GluActivationType::Silu)?;
    close(
        &try_fused_quantized_gate_up(&x, &gate, &up, GluActivationType::Silu)?.unwrap(),
        &expected,
    )?;
    close(
        &try_fused_quantized_ffn(&x, &gate, &up, &down, GluActivationType::Silu)?.unwrap(),
        &down.forward(&expected)?,
    )?;
    let (q, k, v) = try_fused_quantized_qkv(&x, &gate, &up, &down)?.unwrap();
    close(&q, &g)?;
    close(&k, &u)?;
    close(&v, &down.forward(&x)?)?;
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_embedding_bits_match_independent_fixtures() -> Result<()> {
    let device = Device::new_cuda(0)?;
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        let matrix =
            GgufPackedWeight::new(dtype, vec![64, dtype.block_size().unwrap()], fixture(dtype))?;
        let layer = PackedGguf::new(matrix, None, &device)?;
        let ids = Tensor::from_vec((0u32..64).collect::<Vec<_>>(), 64, &device)?;
        let actual = layer
            .embedding_forward(&ids, DType::F16)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f16>()?;
        let expected = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("tests/fixtures/gguf/iq/{}.f16.bin", dtype.name())),
        )?;
        for (index, value) in actual.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                u16::from_le_bytes([expected[index * 2], expected[index * 2 + 1]]),
                "{} value {index}",
                dtype.name()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "requires bounded real-model samples from fetch_iq_samples.py"]
fn sm70_real_iq3s_model_samples_match_independent_decoder() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var("GGUF_IQ_REAL_SAMPLES").map_err(candle_core::Error::wrap)?,
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("samples.json"))?)
            .map_err(candle_core::Error::wrap)?;
    let device = Device::new_cuda(0)?;
    for sample in manifest["samples"].as_array().unwrap() {
        let dtype = GgufDType::new(sample["dtype"].as_u64().unwrap() as u32);
        let count = sample["blocks"].as_u64().unwrap() as usize;
        let bytes = std::fs::read(root.join(format!("{}.bin", dtype.name())))?;
        let weight = GgufPackedWeight::new(dtype, vec![count, dtype.block_size().unwrap()], bytes)?;
        let layer = PackedGguf::new(weight, None, &device)?;
        let ids = Tensor::from_vec((0..count as u32).collect::<Vec<_>>(), count, &device)?;
        let actual = layer
            .embedding_forward(&ids, DType::F16)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f16>()?;
        let expected = std::fs::read(root.join(format!("{}.f16.bin", dtype.name())))?;
        for (index, value) in actual.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                u16::from_le_bytes([expected[index * 2], expected[index * 2 + 1]]),
                "{} value {index}",
                dtype.name()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_wide_decode_preserves_f32_precision_and_output_ownership() -> Result<()> {
    const N: usize = 2051;
    const K: usize = 2560;
    let backend = std::env::var("MISTRALRS_V100_GGUF_IQ").ok();
    let device = Device::new_cuda_with_stream(0)?;
    for raw in [12, 14, 20, 23] {
        let matrix = weight(GgufDType::new(raw), vec![N, K])?;
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", "reference");
        let reference = PackedGguf::new(matrix.clone(), None, &device)?;
        let x = stress_input(1, K, &device)?;
        let expected = reference.v100_gguf_forward_partial(&x)?.unwrap();
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore-decode-wide");
        let candidate = PackedGguf::new(matrix, None, &device)?;
        let actual = candidate.v100_gguf_forward_partial(&x)?.unwrap();
        let _next = candidate.v100_gguf_forward_partial(&(&x * 0.5)?)?;
        drop(candidate);
        let values = actual.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
        let mut error = 0.0;
        let mut norm = 0.0;
        for (&actual, &expected) in values.iter().zip(&expected) {
            assert!(actual.is_finite() && expected.is_finite());
            error += (f64::from(actual) - f64::from(expected)).powi(2);
            norm += f64::from(expected).powi(2);
        }
        assert!((error / norm).sqrt() <= WIDE_F32_TOLERANCE);
    }
    if let Some(backend) = backend {
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", backend);
    } else {
        std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "measures the named output-head profile on the verified model"]
fn sm70_iq_real_head_profile_qualification() -> Result<()> {
    use mistralrs_quant::v100_gguf_iq_benchmark_reference;
    const REPEATS: usize = 16;
    const WARMUPS: usize = 4;
    let models = std::env::var("GGUF_IQ_BENCH_MODEL").map_err(candle_core::Error::wrap)?;
    let paths = models
        .split(';')
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>();
    for path in &paths {
        let provenance: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("source.json"))?)
                .map_err(candle_core::Error::wrap)?;
        assert_eq!(provenance["full_file_sha256_verified"], true);
    }
    let archive = Arc::new(GgufArchive::open(paths)?);
    assert_eq!(archive.tensor_info("output.weight")?.dtype().raw(), 14);
    let k = archive.tensor_info("output.weight")?.shape()[1];
    let bindings = GgufBindingMap::new()
        .with_binding("head.weight", GgufTensorBinding::tensor("output.weight"));
    let source = GgufWeightSource::new(archive, &bindings, DType::F16)?.with_v100_iq_policy(
        GgufIqPolicy::new(GgufIqProfile::TensorCoreDecode).with_reference_bank(true),
    );
    let device = Device::new_cuda_with_stream(0)?;
    let x = stress_input(1, k, &device)?;
    let mut records = Vec::new();
    for rank in 0..4 {
        let layer = source
            .load_linear(
                "head",
                &device,
                Shard::Simple {
                    dim: 0,
                    rank,
                    world_size: 4,
                },
            )?
            .unwrap();
        let mut timings = Vec::new();
        let mut expected = None;
        let mut l2 = 0.0;
        for reference in [true, false, false, true] {
            v100_gguf_iq_benchmark_reference(reference);
            let output = layer.forward(&x)?;
            if reference {
                expected = Some(output.clone());
            } else {
                close(&output, expected.as_ref().unwrap())?;
                let actual = output.flatten_all()?.to_vec1::<f16>()?;
                let expected = expected.as_ref().unwrap().flatten_all()?.to_vec1::<f16>()?;
                let norm = expected
                    .iter()
                    .map(|x| f64::from(x.to_f32()).powi(2))
                    .sum::<f64>();
                let error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).powi(2))
                    .sum::<f64>();
                l2 = (error / norm).sqrt();
            }
            for _ in 0..WARMUPS {
                layer.forward(&x)?;
            }
            device.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..REPEATS {
                layer.forward(&x)?;
            }
            device.synchronize()?;
            timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
        }
        let row = serde_json::json!({"rank":rank,"reference_ms":(timings[0]+timings[3])/2.0,"candidate_ms":(timings[1]+timings[2])/2.0,"speedup":(timings[0]+timings[3])/(timings[1]+timings[2]),"normalized_l2":l2});
        eprintln!("{row}");
        records.push(row);
    }
    v100_gguf_iq_benchmark_reference(false);
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "measures strict decode launch overhead on a reserved SM70 device"]
fn sm70_iq_strict_decode_cache_qualification() -> Result<()> {
    use mistralrs_quant::v100_gguf_iq_benchmark_reference;
    const REPEATS: usize = 32;
    const WARMUPS: usize = 4;
    let device = Device::new_cuda_with_stream(0)?;
    let backend = std::env::var("MISTRALRS_V100_GGUF_IQ").ok();
    let dual = std::env::var("MISTRALRS_V100_GGUF_IQ_BENCH_DUAL").ok();
    let wide = backend.as_deref() == Some("tensorcore-decode-wide");
    std::env::set_var(
        "MISTRALRS_V100_GGUF_IQ",
        if wide {
            "tensorcore-decode-wide"
        } else {
            "tensorcore-decode"
        },
    );
    std::env::set_var("MISTRALRS_V100_GGUF_IQ_BENCH_DUAL", "1");
    let mut records = Vec::new();
    for (raw, n, k) in [
        (14, 128, 2560),
        (12, 160, 2560),
        (23, 160, 2560),
        (14, 1536, 2560),
        (14, 2560, 2560),
        (14, 2560, 1536),
        (20, 2560, 160),
    ] {
        let dtype = GgufDType::new(raw);
        let matrix = weight(dtype, vec![n, k])?;
        let layer = PackedGguf::new(matrix, None, &device)?;
        let input = stress_input(1, k, &device)?;
        for partial in [true, false] {
            let forward = || {
                if partial {
                    layer.v100_gguf_forward_partial(&input).map(Option::unwrap)
                } else {
                    layer.forward(&input)
                }
            };
            let mut timings = Vec::new();
            let mut expected: Option<Vec<f32>> = None;
            for reference in [true, false, false, true] {
                v100_gguf_iq_benchmark_reference(reference);
                let values = forward()?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                if let Some(expected) = &expected {
                    if wide {
                        let norm = expected.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                        let error = values
                            .iter()
                            .zip(expected)
                            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                            .sum::<f64>();
                        assert!(
                            (error / norm).sqrt()
                                <= if partial {
                                    WIDE_F32_TOLERANCE
                                } else {
                                    f64::from(TOLERANCE)
                                }
                        );
                    } else {
                        assert_eq!(&values, expected);
                    }
                } else {
                    expected = Some(values);
                }
                for _ in 0..WARMUPS {
                    forward()?;
                }
                device.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..REPEATS {
                    forward()?;
                }
                device.synchronize()?;
                timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
            }
            let record = serde_json::json!({"dtype":dtype.name(),"n":n,"k":k,"partial":partial,
                "reference_ms":(timings[0]+timings[3])/2.0,"cached_ms":(timings[1]+timings[2])/2.0,
                "speedup":(timings[0]+timings[3])/(timings[1]+timings[2])});
            eprintln!("{record}");
            records.push(record);
        }
    }
    v100_gguf_iq_benchmark_reference(false);
    for (key, value) in [
        ("MISTRALRS_V100_GGUF_IQ", backend),
        ("MISTRALRS_V100_GGUF_IQ_BENCH_DUAL", dual),
    ] {
        if let Some(value) = value {
            std::env::set_var(key, value);
        } else {
            std::env::remove_var(key);
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "measures candidate Tensor Core paths on reserved SM70 devices"]
fn sm70_iq_tensorcore_qualification() -> Result<()> {
    const EXPERTS: usize = 512;
    const TOPK: usize = 10;
    const WARMUPS: usize = 3;
    const REPEATS: usize = 10;
    let device = Device::new_cuda(0)?;
    let mut records = Vec::new();
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        for (n, k, stacked) in [(2560, 2560, false), (160, 2560, true), (2560, 640, true)] {
            let matrix = if stacked && k == 640 {
                weight(dtype, vec![EXPERTS, n, 768])?.narrow(2, 128, 160)?
            } else {
                weight(
                    dtype,
                    if stacked {
                        vec![EXPERTS, n, k]
                    } else {
                        vec![n, k]
                    },
                )?
            };
            let k = matrix.cols();
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "reference");
            let reference = PackedGguf::new(matrix.clone(), None, &device)?;
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore");
            let candidate = PackedGguf::new(matrix, None, &device)?;
            for tokens in [1, 8, 32] {
                for slots in if stacked { vec![1, TOPK] } else { vec![1] } {
                    let x = input(tokens * slots, k, &device)?.reshape((tokens, slots, k))?;
                    let ids = Tensor::from_vec(
                        (0..tokens * TOPK)
                            .map(|i| ((i * 37) % EXPERTS) as u32)
                            .collect::<Vec<_>>(),
                        (tokens, TOPK),
                        &device,
                    )?;
                    let forward = |layer: &PackedGguf| {
                        if stacked {
                            layer.gather_forward(&x, &ids)
                        } else {
                            layer.forward(&x)
                        }
                    };
                    let expected = forward(&reference)?;
                    let actual = forward(&candidate)?;
                    close(&actual, &expected)?;
                    let mut timings = Vec::new();
                    for layer in [&reference, &candidate] {
                        for _ in 0..WARMUPS {
                            forward(layer)?;
                        }
                        device.synchronize()?;
                        let start = std::time::Instant::now();
                        for _ in 0..REPEATS {
                            forward(layer)?;
                        }
                        device.synchronize()?;
                        timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
                    }
                    let record = serde_json::json!({"dtype":dtype.name(),"n":n,"k":k,"tokens":tokens,"input_slots":slots,"topk":if stacked {TOPK} else {1},"operation":if stacked {"gather"} else {"dense"},"reference_ms":timings[0],"tensorcore_ms":timings[1],"speedup":timings[0]/timings[1]});
                    eprintln!("{record}");
                    records.push(record);
                }
            }
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "requires the fully verified IQ3_S first shard and a reserved SM70 device"]
fn sm70_iq_real_tensorcore_qualification() -> Result<()> {
    const TOPK: usize = 10;
    const REPEATS: usize = 10;
    const NAMES: [&str; 8] = [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.17.ffn_gate_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.47.ffn_gate_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.0.attn_qkv.weight",
        "output.weight",
    ];
    let models = std::env::var("GGUF_IQ_BENCH_MODEL")
        .map_err(candle_core::Error::wrap)?
        .split(';')
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>();
    for model in &models {
        let provenance: serde_json::Value =
            serde_json::from_slice(&std::fs::read(model.with_extension("source.json"))?)
                .map_err(candle_core::Error::wrap)?;
        assert_eq!(provenance["full_file_sha256_verified"], true);
    }
    let archive = GgufArchive::open(models)?;
    let device = Device::new_cuda(0)?;
    let mut records = Vec::new();
    for name in NAMES {
        let info = archive.tensor_info(name)?;
        let original = GgufPackedWeight::new(
            info.dtype(),
            info.shape().to_vec(),
            archive.tensor_data(name)?.bytes().to_vec(),
        )?;
        let stacked = original.shape().len() == 3;
        let axis = if name.contains("down_exps") {
            2
        } else if stacked {
            1
        } else {
            0
        };
        let width = original.shape()[axis] / 4;
        for rank in 0..4 {
            let matrix = original.narrow(axis, rank * width, width)?;
            let k = matrix.cols();
            let n = matrix.shape()[matrix.shape().len() - 2];
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "reference");
            let reference = PackedGguf::new(matrix.clone(), None, &device)?;
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore");
            let candidate = PackedGguf::new(matrix, None, &device)?;
            for tokens in [1, 8, 32] {
                let slots = if name.contains("down_exps") { TOPK } else { 1 };
                let x = input(tokens * slots, k, &device)?.reshape((tokens, slots, k))?;
                let ids = Tensor::from_vec(
                    (0..tokens * TOPK)
                        .map(|i| ((i * 37) % 512) as u32)
                        .collect::<Vec<_>>(),
                    (tokens, TOPK),
                    &device,
                )?;
                let forward = |layer: &PackedGguf| {
                    if stacked {
                        layer.gather_forward(&x, &ids)
                    } else {
                        layer.forward(&x)
                    }
                };
                let expected = forward(&reference)?;
                let actual = forward(&candidate)?;
                close(&actual, &expected)?;
                let a = actual
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let b = expected
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let l2 = (a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                    .sum::<f64>()
                    / b.iter()
                        .map(|b| (*b as f64).powi(2))
                        .sum::<f64>()
                        .max(f64::MIN_POSITIVE))
                .sqrt();
                assert!(l2 <= 1e-3, "real {name} rank {rank}: L2={l2}");
                let mut timings = Vec::new();
                for layer in [&reference, &candidate] {
                    for _ in 0..3 {
                        forward(layer)?;
                    }
                    device.synchronize()?;
                    let start = std::time::Instant::now();
                    for _ in 0..REPEATS {
                        forward(layer)?;
                    }
                    device.synchronize()?;
                    timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
                }
                let changed_outputs = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                let record = serde_json::json!({"tensor":name,"dtype":info.dtype().name(),"rank":rank,"n":n,"k":k,"tokens":tokens,"input_slots":slots,"normalized_l2":l2,"changed_outputs":changed_outputs,"activation_fixture":if std::env::var_os("GGUF_IQ_BENCH_FULL_SIGNIFICAND").is_some() {"full_significand"} else {"dyadic"},"operation":if stacked {"gather"} else {"dense"},"reference_ms":timings[0],"tensorcore_ms":timings[1],"speedup":timings[0]/timings[1]});
                eprintln!("{record}");
                records.push(record);
            }
        }
    }
    let path = std::env::var("GGUF_IQ_BENCH_OUTPUT").map_err(candle_core::Error::wrap)?;
    std::fs::write(
        path,
        serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
    )?;
    std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_tensorcore_full_significand_inputs() -> Result<()> {
    const EXPERTS: usize = 3;
    const TOPK: usize = 2;
    const N: usize = 37;
    const K: usize = 2816;
    let previous = std::env::var_os("MISTRALRS_V100_GGUF_IQ");
    let device = Device::new_cuda(0)?;
    for raw in FORMATS {
        for stacked in [false, true] {
            let matrix = weight(
                GgufDType::new(raw),
                if stacked {
                    vec![EXPERTS, N, K]
                } else {
                    vec![N, K]
                },
            )?;
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "reference");
            let reference = PackedGguf::new(matrix.clone(), None, &device)?;
            std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore");
            let candidate = PackedGguf::new(matrix, None, &device)?;
            for m in [1, 8, 17] {
                let slots = if stacked { TOPK } else { 1 };
                let x = stress_input(m * slots, K, &device)?.reshape((m, slots, K))?;
                let ids = Tensor::from_vec(
                    (0..m * TOPK)
                        .map(|i| (i % EXPERTS) as u32)
                        .collect::<Vec<_>>(),
                    (m, TOPK),
                    &device,
                )?;
                if stacked {
                    close(
                        &candidate.gather_forward(&x, &ids)?,
                        &reference.gather_forward(&x, &ids)?,
                    )?;
                } else {
                    close(&candidate.forward(&x)?, &reference.forward(&x)?)?;
                    close(
                        &candidate.v100_gguf_forward_partial(&x)?.unwrap(),
                        &reference.v100_gguf_forward_partial(&x)?.unwrap(),
                    )?;
                }
            }
        }
    }
    if let Some(value) = previous {
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", value);
    } else {
        std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_expert_f16_overflow_boundary_and_tail() -> Result<()> {
    const EXPERTS: usize = 2;
    const ROWS: usize = 33;
    const K: usize = 32;
    const TOKENS: usize = 2;
    const TOPK: usize = 2;
    const SCALE_ONE: [u8; 2] = [0, 0x3c];
    const CODE_ONE: u8 = 0x88;
    const CARRY: f32 = 16.0;
    const CORRECTION: f32 = 0.00390625;
    let previous = std::env::var_os("MISTRALRS_V100_GGUF_IQ");
    std::env::set_var("MISTRALRS_V100_GGUF_IQ", "tensorcore");
    let device = Device::new_cuda(0)?;
    let block = [SCALE_ONE.to_vec(), vec![CODE_ONE; K / 2]].concat();
    let matrix = GgufPackedWeight::new(
        GgufDType::new(20),
        vec![EXPERTS, ROWS, K],
        block.repeat(EXPERTS * ROWS),
    )?;
    let layer = PackedGguf::new(matrix, None, &device)?;
    let mut values = vec![f16::ZERO; TOKENS * K];
    for token in 0..TOKENS {
        let sign = if token == 0 { 1.0 } else { -1.0 };
        values[token * K] = f16::from_f32(sign * f16::MAX.to_f32());
        values[token * K + 1] = f16::from_f32(sign * CARRY);
        values[token * K + 2] = f16::from_f32(-sign * CORRECTION);
    }
    let input = Tensor::from_vec(values, (TOKENS, 1, K), &device)?;
    let ids = Tensor::from_vec(vec![0u32, 1, 1, 0], (TOKENS, TOPK), &device)?;
    let output = layer
        .gather_forward(&input, &ids)?
        .flatten_all()?
        .to_vec1::<f16>()?;
    for (index, value) in output.iter().enumerate() {
        assert_eq!(
            *value,
            if index < TOPK * ROWS {
                f16::MAX
            } else {
                f16::MIN
            }
        );
    }
    if let Some(value) = previous {
        std::env::set_var("MISTRALRS_V100_GGUF_IQ", value);
    } else {
        std::env::remove_var("MISTRALRS_V100_GGUF_IQ");
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_graph_replays_retain_weights_after_layer_drop() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::V100GgufCaptureScope;
    let device = Device::new_cuda(0)?;
    for (n, k, m) in [(7, 512, 2), (160, 2560, 1), (512, 2560, 17)] {
        let layer = PackedGguf::new(weight(GgufDType::new(21), vec![n, k])?, None, &device)?;
        let x = input(m, k, &device)?;
        let expected = layer.forward(&x)?;
        let expected_partial = layer.v100_gguf_forward_partial(&x)?.unwrap();
        let ids = Tensor::from_vec(vec![1u32, (n - 1) as u32], 2, &device)?;
        let expected_embedding = layer.embedding_forward(&ids, DType::F16)?;
        device.synchronize()?;
        let stream = device.as_cuda_device()?.cuda_stream();
        let scope = V100GgufCaptureScope::new(&stream)?;
        unsafe { stream.context().disable_event_tracking() };
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(Error::wrap)?;
        let output = layer.forward(&x);
        let partial = layer.v100_gguf_forward_partial(&x);
        let embedding = layer.embedding_forward(&ids, DType::F16);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        unsafe { stream.context().enable_event_tracking() };
        let output = output?;
        let partial = partial?.unwrap();
        let embedding = embedding?;
        let graph = graph.map_err(Error::wrap)?.unwrap();
        let resources = V100GgufCaptureScope::take_resources(&stream);
        assert_eq!(resources.weight_count(), 1);
        drop(scope);
        drop(layer);
        for _ in 0..REPLAYS {
            graph.launch().map_err(Error::wrap)?;
            close(&output, &expected)?;
            close(&partial, &expected_partial)?;
            close(&embedding, &expected_embedding)?;
        }
        stream.synchronize().map_err(Error::wrap)?;
        drop(graph);
        drop(resources);
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_graph_replays_retain_routed_experts_after_inputs_drop() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::V100GgufCaptureScope;
    const EXPERTS: usize = 3;
    const N: usize = 37;
    const K: usize = 2560;
    const TOKENS: usize = 2;
    const TOPK: usize = 2;
    let device = Device::new_cuda(0)?;
    let layer = PackedGguf::new(
        weight(GgufDType::new(20), vec![EXPERTS, N, K])?,
        None,
        &device,
    )?;
    let x = stress_input(TOKENS, K, &device)?.reshape((TOKENS, 1, K))?;
    let ids = Tensor::from_vec(vec![0u32, 2, 2, 1], (TOKENS, TOPK), &device)?;
    let expected = layer.gather_forward(&x, &ids)?;
    device.synchronize()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let scope = V100GgufCaptureScope::new(&stream)?;
    unsafe { stream.context().disable_event_tracking() };
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let output = layer.gather_forward(&x, &ids);
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let output = output?;
    let graph = graph.map_err(Error::wrap)?.unwrap();
    let resources = V100GgufCaptureScope::take_resources(&stream);
    assert_eq!(resources.weight_count(), 1);
    drop(scope);
    drop(layer);
    drop(x);
    drop(ids);
    for _ in 0..REPLAYS {
        graph.launch().map_err(Error::wrap)?;
        close(&output, &expected)?;
    }
    stream.synchronize().map_err(Error::wrap)?;
    drop(graph);
    drop(resources);
    Ok(())
}

#[cfg(feature = "v100")]
const DENSE_GEMV_FORMATS: [GgufDType; 5] = [
    GgufDType::Q4_K,
    GgufDType::Q5_K,
    GgufDType::Q6_K,
    GgufDType::IQ4_NL,
    GgufDType::IQ4_XS,
];

/// The formats of the dense GEMV and the tile GEMM; the lattice ones appear only in dense roles of other checkpoints,
/// so the real-model qualification keeps DENSE_GEMV_FORMATS.
#[cfg(feature = "v100")]
const SYNTHETIC_DENSE_FORMATS: [GgufDType; 12] = [
    GgufDType::Q4_K,
    GgufDType::Q5_K,
    GgufDType::Q6_K,
    GgufDType::IQ2_XXS,
    GgufDType::IQ2_XS,
    GgufDType::IQ3_XXS,
    GgufDType::IQ1_S,
    GgufDType::IQ4_NL,
    GgufDType::IQ3_S,
    GgufDType::IQ2_S,
    GgufDType::IQ4_XS,
    GgufDType::IQ1_M,
];

#[cfg(feature = "v100")]
fn max_f16_steps(a: &Tensor, b: &Tensor) -> Result<i32> {
    let ordered = |tensor: &Tensor| -> Result<Vec<i32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f16>()?
            .into_iter()
            .map(|value| {
                let bits = i32::from(value.to_bits());
                if bits & 0x8000 != 0 {
                    -(bits & 0x7fff)
                } else {
                    bits
                }
            })
            .collect())
    };
    Ok(ordered(a)?
        .into_iter()
        .zip(ordered(b)?)
        .map(|(a, b)| (a - b).abs())
        .max()
        .unwrap_or(0))
}

#[cfg(feature = "v100")]
fn normalized_l2(actual: &Tensor, expected: &Tensor) -> Result<f64> {
    let actual = values::<f32>(&actual.to_dtype(DType::F32)?)?;
    let expected = values::<f32>(&expected.to_dtype(DType::F32)?)?;
    let norm = expected.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>();
    Ok((error / norm.max(f64::MIN_POSITIVE)).sqrt())
}

fn values<T: candle_core::WithDType>(tensor: &Tensor) -> Result<Vec<T>> {
    tensor.flatten_all()?.to_vec1::<T>()
}

#[cfg(feature = "v100")]
fn policy_layer(
    archive: &Arc<GgufArchive>,
    name: &str,
    policy: GgufIqPolicy,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    let bindings =
        GgufBindingMap::new().with_binding("projection.weight", GgufTensorBinding::tensor(name));
    Ok(
        GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
            .with_v100_iq_policy(policy)
            .load_linear("projection", device, shard)?
            .unwrap(),
    )
}

#[cfg(feature = "v100")]
fn dense_gemv_layer(
    archive: &Arc<GgufArchive>,
    name: &str,
    profile: GgufIqProfile,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    policy_layer(archive, name, GgufIqPolicy::new(profile), device, shard)
}

#[cfg(feature = "v100")]
fn expert_layer(
    archive: &Arc<GgufArchive>,
    name: &str,
    schedule: GgufExpertSchedule,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreDecodeGemvExperts)
        .with_expert_schedule(schedule);
    policy_layer(archive, name, policy, device, shard)
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_dense_gemv_matches_the_strict_reference() -> Result<()> {
    const N: usize = 37;
    // Past the split GEMV's 320 row tiles, so these rows take the one-CTA-per-tile kernels.
    const BATCHED_N: usize = 320 * 32 + 16;
    const K: usize = 1280;
    const NAME: &str = "blk.0.attn_qkv.weight";
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    for dtype in SYNTHETIC_DENSE_FORMATS {
        let matrix = weight(dtype, vec![N, K])?;
        let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let (_file, archive) = archive_named(&matrix, &bytes, NAME)?;
        let reference = dense_gemv_layer(&archive, NAME, GgufIqProfile::Reference, &device, shard)?;
        let candidate = dense_gemv_layer(
            &archive,
            NAME,
            GgufIqProfile::TensorCoreDecodeGemv,
            &device,
            shard,
        )?;
        let x = input(1, K, &device)?;
        let actual = candidate.forward(&x)?;
        let expected = reference.forward(&x)?;
        close(&actual, &expected)?;
        assert!(max_f16_steps(&actual, &expected)? <= 1, "{}", dtype.name());
        // Row-parallel partials and M > 1 keep the strict route over the tiled planes.
        assert_eq!(
            candidate
                .v100_gguf_forward_partial(&x)?
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?,
            reference
                .v100_gguf_forward_partial(&x)?
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?
        );
        for m in [2, 8] {
            let x = input(m, K, &device)?;
            assert_eq!(
                candidate.forward(&x)?.flatten_all()?.to_vec1::<f16>()?,
                reference.forward(&x)?.flatten_all()?.to_vec1::<f16>()?
            );
        }
        let xs = input(GGUF_DENSE_GEMV_MAX_TOKENS + 1, K, &device)?;
        // Up to 320 row tiles the batched profile runs the split GEMV, compared below; past its token limit the
        // dequantize-and-HGEMM route, which sums in another order than the FP32 strict path.
        let small = dense_gemv_layer(
            &archive,
            NAME,
            GgufIqProfile::TensorCoreGemvAll,
            &device,
            shard,
        )?;
        assert!(
            max_f16_steps(&small.forward(&xs)?, &reference.forward(&xs)?)? <= 1,
            "{} prefill route",
            dtype.name()
        );
        assert!(
            normalized_l2(
                &small.v100_gguf_forward_partial(&xs)?.unwrap(),
                &reference.v100_gguf_forward_partial(&xs)?.unwrap()
            )? <= WIDE_F32_TOLERANCE,
            "{} prefill route partial",
            dtype.name()
        );
        // The batched profile also takes partials and small M, and every token sums in its M=1 order.
        let matrix = weight(dtype, vec![BATCHED_N, K])?;
        let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let (_batched_file, batched_archive) = archive_named(&matrix, &bytes, NAME)?;
        let reference = dense_gemv_layer(
            &batched_archive,
            NAME,
            GgufIqProfile::Reference,
            &device,
            shard,
        )?;
        let batched = dense_gemv_layer(
            &batched_archive,
            NAME,
            GgufIqProfile::TensorCoreGemvAll,
            &device,
            shard,
        )?;
        for m in 1..=GGUF_DENSE_GEMV_MAX_TOKENS + 1 {
            let x = xs.narrow(0, 0, m)?;
            let actual = batched.forward(&x)?;
            let expected = reference.forward(&x)?;
            let partial = batched.v100_gguf_forward_partial(&x)?.unwrap();
            let expected_partial = reference.v100_gguf_forward_partial(&x)?.unwrap();
            if m > GGUF_DENSE_GEMV_MAX_TOKENS {
                assert!(
                    max_f16_steps(&actual, &expected)? <= 1,
                    "{} m={m} prefill route",
                    dtype.name()
                );
                assert!(
                    normalized_l2(&partial, &expected_partial)? <= WIDE_F32_TOLERANCE,
                    "{} m={m} prefill route partial",
                    dtype.name()
                );
                continue;
            }
            assert!(
                max_f16_steps(&actual, &expected)? <= 1,
                "{} m={m}",
                dtype.name()
            );
            assert!(
                normalized_l2(&partial, &expected_partial)? <= WIDE_F32_TOLERANCE,
                "{} m={m}",
                dtype.name()
            );
            for token in 0..m {
                let row = x.narrow(0, token, 1)?;
                assert_eq!(
                    values::<f16>(&actual.narrow(0, token, 1)?)?,
                    values::<f16>(&batched.forward(&row)?)?,
                    "{} m={m} token={token}",
                    dtype.name()
                );
                assert_eq!(
                    values::<f32>(&partial.narrow(0, token, 1)?)?,
                    values::<f32>(&batched.v100_gguf_forward_partial(&row)?.unwrap())?,
                    "{} m={m} token={token} partial",
                    dtype.name()
                );
            }
            // The batched matrix starts with the small one's rows; wide matrices sum on the tensor-core GEMV, the narrow
            // one on the strict warp kernels, so the two agree to the FP32 summation order only.
            assert!(
                max_f16_steps(&small.forward(&x)?, &actual.narrow(1, 0, N)?.contiguous()?)? <= 1,
                "{} m={m} split",
                dtype.name()
            );
            assert!(
                normalized_l2(
                    &small.v100_gguf_forward_partial(&x)?.unwrap(),
                    &partial.narrow(1, 0, N)?.contiguous()?
                )? <= WIDE_F32_TOLERANCE,
                "{} m={m} split partial",
                dtype.name()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "measures the dense GEMV (M <= 8, F16 and FP32 partial outputs) against the strict path on the verified model"]
fn sm70_iq_real_dense_gemv_qualification() -> Result<()> {
    const REPEATS: usize = 64;
    const WARMUPS: usize = 8;
    const WORLD: usize = 4;
    const TOKENS: [usize; 4] = [1, 2, 4, 8];
    let models = std::env::var("GGUF_IQ_BENCH_MODEL").map_err(candle_core::Error::wrap)?;
    let paths = models
        .split(';')
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>();
    let archive = Arc::new(GgufArchive::open(paths)?);
    let mut tensors = archive
        .tensors()
        .iter()
        .filter(|(name, info)| {
            name.starts_with("blk.")
                && info.shape().len() == 2
                && DENSE_GEMV_FORMATS.contains(&info.dtype())
        })
        .map(|(name, info)| (info.dtype().raw(), name.clone()))
        .collect::<Vec<_>>();
    tensors.sort();
    tensors.dedup_by_key(|(raw, _)| *raw);
    let device = Device::new_cuda_with_stream(0)?;
    let mut records = Vec::new();
    for (_, name) in &tensors {
        let k = archive.tensor_info(name)?.shape()[1];
        for rank in 0..WORLD {
            let shard = Shard::Simple {
                dim: 0,
                rank,
                world_size: WORLD,
            };
            let reference = dense_gemv_layer(
                &archive,
                name,
                GgufIqProfile::TensorCoreDecode,
                &device,
                shard,
            )?;
            let candidate = dense_gemv_layer(
                &archive,
                name,
                GgufIqProfile::TensorCoreGemvAll,
                &device,
                shard,
            )?;
            for tokens in TOKENS {
                let x = input(tokens, k, &device)?;
                for partial in [false, true] {
                    let run = |layer: &Arc<dyn QuantMethod>| -> Result<Tensor> {
                        if partial {
                            Ok(layer.v100_gguf_forward_partial(&x)?.unwrap())
                        } else {
                            layer.forward(&x)
                        }
                    };
                    let expected = run(&reference)?;
                    let actual = run(&candidate)?;
                    let mut timings = Vec::new();
                    for layer in [&reference, &candidate, &candidate, &reference] {
                        for _ in 0..WARMUPS {
                            run(layer)?;
                        }
                        device.synchronize()?;
                        let start = std::time::Instant::now();
                        for _ in 0..REPEATS {
                            run(layer)?;
                        }
                        device.synchronize()?;
                        timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
                    }
                    let steps = max_f16_steps(
                        &actual.to_dtype(DType::F16)?,
                        &expected.to_dtype(DType::F16)?,
                    )?;
                    let row = serde_json::json!({"tensor":name,"dtype":archive.tensor_info(name)?.dtype().name(),"rank":rank,"tokens":tokens,"partial":partial,"rows":expected.elem_count()/tokens,"k":k,"reference_ms":(timings[0]+timings[3])/2.0,"candidate_ms":(timings[1]+timings[2])/2.0,"speedup":(timings[0]+timings[3])/(timings[1]+timings[2]),"normalized_l2":normalized_l2(&actual,&expected)?,"max_f16_steps":steps});
                    eprintln!("{row}");
                    records.push(row);
                }
            }
        }
    }
    assert_eq!(tensors.len(), DENSE_GEMV_FORMATS.len());
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_fused_gate_up_silu_matches_the_split_gemv() -> Result<()> {
    const N: usize = 160;
    const K: usize = 2560;
    // Fixture coefficients reach ~1000; at full scale gate overflows f16 and silu(-inf) is NaN on both sides.
    const INPUT_SCALE: f64 = 1.0 / 64.0;
    const GATE: &str = "blk.0.ffn_gate_shexp.weight";
    const UP: &str = "blk.0.ffn_up_shexp.weight";
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    for (gate_type, up_type) in [
        (GgufDType::Q4_K, GgufDType::IQ4_XS),
        (GgufDType::Q6_K, GgufDType::Q5_K),
        (GgufDType::IQ4_NL, GgufDType::Q4_K),
        (GgufDType::IQ4_XS, GgufDType::IQ4_XS),
        (GgufDType::IQ3_S, GgufDType::IQ3_XXS),
        (GgufDType::IQ2_S, GgufDType::IQ3_S),
    ] {
        let gate = weight(gate_type, vec![N, K])?;
        let up = weight(up_type, vec![N, K])?;
        let gate_bytes = weight_bytes(
            gate_type,
            gate.storage_bytes() / gate_type.type_size().unwrap(),
        );
        let up_bytes = weight_bytes(up_type, up.storage_bytes() / up_type.type_size().unwrap());
        let (_file, archive) =
            archive_tensors(&[(GATE, &gate, &gate_bytes), (UP, &up, &up_bytes)])?;
        let gate_layer = dense_gemv_layer(
            &archive,
            GATE,
            GgufIqProfile::TensorCoreGemvAll,
            &device,
            shard,
        )?;
        let up_layer = dense_gemv_layer(
            &archive,
            UP,
            GgufIqProfile::TensorCoreGemvAll,
            &device,
            shard,
        )?;
        for m in 1..=GGUF_DENSE_GEMV_MAX_TOKENS {
            let x = (input(m, K, &device)? * INPUT_SCALE)?;
            let actual = mistralrs_quant::v100_gguf_gate_up_silu(&x, &*gate_layer, &*up_layer)?
                .expect("tiled dense GGUF pairs take the fused GLU");
            // Each projection sums as its split GEMV does, so only the SiLU's exp can move the result.
            let g = values::<f16>(&gate_layer.forward(&x)?)?;
            let u = values::<f16>(&up_layer.forward(&x)?)?;
            let expected = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| {
                    let g = g.to_f32();
                    let act = f16::from_f32(g / (1.0 + (-g).exp())).to_f32();
                    f16::from_f32(u.to_f32() * act)
                })
                .collect::<Vec<_>>();
            let expected = Tensor::from_vec(expected, (m, N), &device)?;
            assert!(
                max_f16_steps(&actual, &expected)? <= 1,
                "{}+{} m={m}",
                gate_type.name(),
                up_type.name()
            );
        }
        let x = input(GGUF_DENSE_GEMV_MAX_TOKENS + 1, K, &device)?;
        assert!(mistralrs_quant::v100_gguf_gate_up_silu(&x, &*gate_layer, &*up_layer)?.is_none());
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn bench_archive() -> Result<Arc<GgufArchive>> {
    let models = std::env::var("GGUF_IQ_BENCH_MODEL").map_err(candle_core::Error::wrap)?;
    Ok(Arc::new(GgufArchive::open(models.split(';'))?))
}

/// The first layer of each (routed gate/up format, down format) pair.
#[cfg(feature = "v100")]
fn real_moe_layers(archive: &GgufArchive) -> Vec<String> {
    let mut layers = archive
        .tensors()
        .iter()
        .filter_map(|(name, info)| {
            let prefix = name.strip_suffix(".ffn_gate_exps.weight")?;
            let down = archive
                .tensor_info(&format!("{prefix}.ffn_down_exps.weight"))
                .ok()?;
            Some(((info.dtype().raw(), down.dtype().raw()), prefix.to_string()))
        })
        .collect::<Vec<_>>();
    layers.sort();
    layers.dedup_by_key(|(pair, _)| *pair);
    layers.into_iter().map(|(_, prefix)| prefix).collect()
}

/// One rank's routed gate, up and down stacks of a layer under the serving profile.
#[cfg(feature = "v100")]
struct RealMoeStacks {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

#[cfg(feature = "v100")]
impl RealMoeStacks {
    fn load(
        archive: &Arc<GgufArchive>,
        prefix: &str,
        rank: usize,
        world_size: usize,
        device: &Device,
    ) -> Result<Self> {
        let layer = |role: &str, dim: usize| {
            dense_gemv_layer(
                archive,
                &format!("{prefix}.{role}.weight"),
                GgufIqProfile::TensorCoreGemvAll,
                device,
                Shard::Simple {
                    dim,
                    rank,
                    world_size,
                },
            )
        };
        Ok(Self {
            gate: layer("ffn_gate_exps", 1)?,
            up: layer("ffn_up_exps", 1)?,
            down: layer("ffn_down_exps", 2)?,
        })
    }

    fn fused(&self, x: &Tensor, routes: &(Tensor, Tensor)) -> Result<Tensor> {
        Ok(mistralrs_quant::v100_gguf_moe_decode(
            &*self.gate,
            &*self.up,
            &*self.down,
            x,
            &routes.0,
            &routes.1,
            None,
        )?
        .expect("tiled GGUF stacks take the fused decode"))
    }

    fn unfused(&self, x: &Tensor, routes: &(Tensor, Tensor)) -> Result<Tensor> {
        let (ids, weights) = routes;
        let (tokens, hidden) = x.dims2()?;
        let x3 = x.reshape((tokens, 1, hidden))?;
        let g = self.gate.gather_forward(&x3, ids)?;
        let u = self.up.gather_forward(&x3, ids)?;
        let act = (candle_nn::ops::silu(&g)? * u)?;
        let ys = self.down.gather_forward(&act, ids)?;
        Ok(mistralrs_quant::v100_weighted_route_sum(&ys, weights)?.unwrap())
    }

    /// `unfused` with gate, up and the GLU in one call through the F16 copies, as the prefill takes it.
    fn glu_prefill(&self, x: &Tensor, routes: &(Tensor, Tensor)) -> Result<Tensor> {
        let (ids, weights) = routes;
        let (tokens, hidden) = x.dims2()?;
        let x3 = x.reshape((tokens, 1, hidden))?;
        let act = mistralrs_quant::v100_gguf_expert_glu(&*self.gate, &*self.up, &x3, ids)?
            .expect("the F16 stacks take the fused GLU");
        let ys = self.down.gather_forward(&act, ids)?;
        Ok(mistralrs_quant::v100_weighted_route_sum(&ys, weights)?.unwrap())
    }

    /// `glu_prefill` with down in the same call under one expert sort.
    fn moe_prefill(&self, x: &Tensor, routes: &(Tensor, Tensor)) -> Result<Tensor> {
        let (ids, weights) = routes;
        let (tokens, hidden) = x.dims2()?;
        let x3 = x.reshape((tokens, 1, hidden))?;
        let ys =
            mistralrs_quant::v100_gguf_expert_moe(&*self.gate, &*self.up, &*self.down, &x3, ids)?
                .expect("the copied stacks take the fused MoE");
        Ok(mistralrs_quant::v100_weighted_route_sum(&ys, weights)?.unwrap())
    }
}

/// Route ids and weights of `tokens` tokens: distinct experts per token, shifted by `call` so that the calls of one
/// graph read different experts.
#[cfg(feature = "v100")]
fn real_moe_routes(
    tokens: usize,
    topk: usize,
    experts: usize,
    call: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    const TOKEN_STRIDE: usize = 37;
    const SLOT_STRIDE: usize = 51;
    const CALL_STRIDE: usize = 97;
    let ids = Tensor::from_vec(
        (0..tokens * topk)
            .map(|i| {
                ((i / topk * TOKEN_STRIDE + i % topk * SLOT_STRIDE + call * CALL_STRIDE) % experts)
                    as u32
            })
            .collect::<Vec<_>>(),
        (tokens, topk),
        device,
    )?;
    let weights = Tensor::from_vec(
        (0..tokens * topk)
            .map(|i| 1.0 / (2.0 + (i % topk) as f32))
            .collect::<Vec<_>>(),
        (tokens, topk),
        device,
    )?;
    Ok((ids, weights))
}

/// GPU milliseconds per call of `run(0..calls)` captured into one graph and replayed, so host launches stay out of the
/// timing; calls that read different weights stream them cold, as a decode step does.
#[cfg(feature = "v100")]
fn graph_ms(device: &Device, calls: usize, run: &dyn Fn(usize) -> Result<Tensor>) -> Result<f64> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::V100GgufCaptureScope;
    const WARMUP_REPLAYS: usize = 4;
    const TIMED_REPLAYS: usize = 16;
    device.synchronize()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let scope = V100GgufCaptureScope::new(&stream)?;
    unsafe { stream.context().disable_event_tracking() };
    // The decode step graphs capture in relaxed mode too.
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        .map_err(Error::wrap)?;
    let outputs = (0..calls).map(run).collect::<Result<Vec<_>>>();
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let outputs = outputs?;
    let graph = graph.map_err(Error::wrap)?.unwrap();
    let resources = V100GgufCaptureScope::take_resources(&stream);
    drop(scope);
    for _ in 0..WARMUP_REPLAYS {
        graph.launch().map_err(Error::wrap)?;
    }
    stream.synchronize().map_err(Error::wrap)?;
    let start = std::time::Instant::now();
    for _ in 0..TIMED_REPLAYS {
        graph.launch().map_err(Error::wrap)?;
    }
    stream.synchronize().map_err(Error::wrap)?;
    let ms = start.elapsed().as_secs_f64() * 1000.0 / (TIMED_REPLAYS * calls) as f64;
    drop(graph);
    drop(resources);
    drop(outputs);
    Ok(ms)
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the fused routed-expert decode against the unfused routes on the verified model"]
fn sm70_iq_real_fused_moe_qualification() -> Result<()> {
    const REPEATS: usize = 64;
    const WARMUPS: usize = 8;
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const TOKENS: [usize; 4] = [1, 2, 4, 8];
    // Route sets per graph: together their experts are several times the 6 MB L2.
    const GRAPH_CALLS: usize = 8;
    let archive = bench_archive()?;
    let layers = real_moe_layers(&archive);
    let device = Device::new_cuda_with_stream(0)?;
    let mut records = Vec::new();
    for prefix in &layers {
        let gate_name = format!("{prefix}.ffn_gate_exps.weight");
        let shape = archive.tensor_info(&gate_name)?.shape().to_vec();
        let (experts, hidden) = (shape[0], shape[2]);
        for rank in 0..WORLD {
            let stacks = RealMoeStacks::load(&archive, prefix, rank, WORLD, &device)?;
            for tokens in TOKENS {
                let routes = (0..GRAPH_CALLS)
                    .map(|call| real_moe_routes(tokens, TOPK, experts, call, &device))
                    .collect::<Result<Vec<_>>>()?;
                let x = input(tokens, hidden, &device)?;
                let fused = |call: usize| stacks.fused(&x, &routes[call]);
                let unfused = |call: usize| stacks.unfused(&x, &routes[call]);
                let expected = unfused(0)?;
                let actual = fused(0)?;
                let abba = [
                    &unfused as &dyn Fn(usize) -> Result<Tensor>,
                    &fused,
                    &fused,
                    &unfused,
                ];
                let mut eager = Vec::new();
                for run in abba {
                    for _ in 0..WARMUPS {
                        run(0)?;
                    }
                    device.synchronize()?;
                    let start = std::time::Instant::now();
                    for _ in 0..REPEATS {
                        run(0)?;
                    }
                    device.synchronize()?;
                    eager.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
                }
                let graph = abba
                    .into_iter()
                    .map(|run| graph_ms(&device, GRAPH_CALLS, run))
                    .collect::<Result<Vec<_>>>()?;
                let row = serde_json::json!({
                    "layer": prefix,
                    "gate": archive.tensor_info(&gate_name)?.dtype().name(),
                    "down": archive.tensor_info(&format!("{prefix}.ffn_down_exps.weight"))?.dtype().name(),
                    "rank": rank,
                    "tokens": tokens,
                    "eager_unfused_ms": (eager[0] + eager[3]) / 2.0,
                    "eager_fused_ms": (eager[1] + eager[2]) / 2.0,
                    "graph_unfused_ms": (graph[0] + graph[3]) / 2.0,
                    "graph_fused_ms": (graph[1] + graph[2]) / 2.0,
                    "graph_speedup": (graph[0] + graph[3]) / (graph[1] + graph[2]),
                    "normalized_l2": normalized_l2(&actual, &expected)?,
                    "max_f16_steps": max_f16_steps(&actual, &expected)?,
                });
                eprintln!("{row}");
                records.push(row);
            }
        }
    }
    assert!(!layers.is_empty());
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "runs the unfused and fused routed-expert decode once per format pair and token count, for ncu"]
fn sm70_iq_real_fused_moe_profile() -> Result<()> {
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const TOKENS: [usize; 2] = [1, 8];
    let archive = bench_archive()?;
    let layers = real_moe_layers(&archive);
    let device = Device::new_cuda_with_stream(0)?;
    for prefix in &layers {
        let shape = archive
            .tensor_info(&format!("{prefix}.ffn_gate_exps.weight"))?
            .shape()
            .to_vec();
        let (experts, hidden) = (shape[0], shape[2]);
        let stacks = RealMoeStacks::load(&archive, prefix, 0, WORLD, &device)?;
        for tokens in TOKENS {
            let routes = real_moe_routes(tokens, TOPK, experts, 0, &device)?;
            let x = input(tokens, hidden, &device)?;
            stacks.unfused(&x, &routes)?;
            stacks.fused(&x, &routes)?;
            device.synchronize()?;
        }
    }
    assert!(!layers.is_empty());
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_split_k_replay_reorders_only_the_fp32_sum() -> Result<()> {
    const N: usize = 300;
    const K: usize = 2560;
    const MAX_NORMALIZED_F32_ERROR: f64 = 1e-5;
    const NAME: &str = "blk.0.attn_qkv.weight";
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    let dtype = GgufDType::Q6_K;
    let matrix = weight(dtype, vec![N, K])?;
    let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
    let (_file, archive) = archive_named(&matrix, &bytes, NAME)?;
    let reference = dense_gemv_layer(&archive, NAME, GgufIqProfile::Reference, &device, shard)?;
    let candidate = dense_gemv_layer(
        &archive,
        NAME,
        GgufIqProfile::TensorCoreDecodeSplitK,
        &device,
        shard,
    )?;
    let x = input(1, K, &device)?;
    let expected = reference
        .v100_gguf_forward_partial(&x)?
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    let actual = candidate
        .v100_gguf_forward_partial(&x)?
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    let norm = expected.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>();
    assert!((error / norm).sqrt() <= MAX_NORMALIZED_F32_ERROR);
    assert!(max_f16_steps(&candidate.forward(&x)?, &reference.forward(&x)?)? <= 1);
    // The yardstick also reorders the strict multi-token path, so prefill carries order noise too.
    let x = input(5, K, &device)?;
    let actual = candidate.forward(&x)?;
    let expected = reference.forward(&x)?;
    close(&actual, &expected)?;
    assert!(max_f16_steps(&actual, &expected)? <= 1);
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_expert_gemv_matches_the_reference_routes() -> Result<()> {
    const EXPERTS: usize = 3;
    const N: usize = 37;
    const K: usize = 1280;
    const TOPK: usize = 2;
    const MAX_NORMALIZED_L2: f64 = 1e-3;
    const NAME: &str = "blk.0.ffn_gate_exps.weight";
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    for dtype in [
        GgufDType::IQ2_XXS,
        GgufDType::IQ2_XS,
        GgufDType::IQ2_S,
        GgufDType::IQ3_XXS,
        GgufDType::IQ3_S,
        GgufDType::IQ4_XS,
        GgufDType::IQ1_M,
    ] {
        let matrix = weight(dtype, vec![EXPERTS, N, K])?;
        let bytes = weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let (_file, archive) = archive_named(&matrix, &bytes, NAME)?;
        let reference = dense_gemv_layer(&archive, NAME, GgufIqProfile::Reference, &device, shard)?;
        let candidate = expert_layer(&archive, NAME, GgufExpertSchedule::PerRoute, &device, shard)?;
        let grouped = expert_layer(&archive, NAME, GgufExpertSchedule::Grouped, &device, shard)?;
        for m in [1, 5, 17, 70] {
            let ids = Tensor::from_vec(
                (0..m * TOPK)
                    .map(|i| ((i * 7 + i / TOPK) % EXPERTS) as u32)
                    .collect::<Vec<_>>(),
                (m, TOPK),
                &device,
            )?;
            for slots in [1, TOPK] {
                let x = input(m * slots, K, &device)?.reshape((m, slots, K))?;
                let actual = candidate.gather_forward(&x, &ids)?;
                let expected = reference.gather_forward(&x, &ids)?;
                close(&actual, &expected)?;
                assert!(
                    normalized_l2(&actual, &expected)? <= MAX_NORMALIZED_L2,
                    "{} m={m} slots={slots}",
                    dtype.name()
                );
                // Grouping only moves a route to another block, never changes its summation order.
                assert_eq!(
                    values::<f16>(&grouped.gather_forward(&x, &ids)?)?,
                    values::<f16>(&actual)?,
                    "{} m={m} slots={slots} grouped",
                    dtype.name()
                );
            }
        }
    }
    Ok(())
}

/// `sum_k w[t, k] * f16(down(f16(f16(up) * f16(silu(f16(gate))))))` plus the gated shared expert, in f32 over decoded
/// f16 weights: gate and up `[experts, inter, hidden]`, down `[experts, hidden, inter]`, x `[tokens, hidden]`.
#[cfg(feature = "v100")]
struct MoeReference<'a> {
    gate: &'a [f32],
    up: &'a [f32],
    down: &'a [f32],
    hidden: usize,
    inter: usize,
}

#[cfg(feature = "v100")]
impl MoeReference<'_> {
    fn forward(
        &self,
        x: &[f32],
        ids: &[u32],
        weights: &[f32],
        topk: usize,
        shared: Option<(&[f32], &[f32])>,
    ) -> Vec<f32> {
        let round = |v: f32| f16::from_f32(v).to_f32();
        let (hidden, inter) = (self.hidden, self.inter);
        let tokens = x.len() / hidden;
        let mut out = vec![0f32; tokens * hidden];
        for t in 0..tokens {
            let xt = &x[t * hidden..(t + 1) * hidden];
            let dot = |w: &[f32]| w.iter().zip(xt).fold(0f32, |acc, (&w, &x)| acc + w * x);
            let mut total = vec![0f32; hidden];
            for k in 0..topk {
                let e = ids[t * topk + k] as usize;
                let act = (0..inter)
                    .map(|n| {
                        let row = (e * inter + n) * hidden;
                        let g = round(dot(&self.gate[row..row + hidden]));
                        let u = round(dot(&self.up[row..row + hidden]));
                        round(u * round(g / (1.0 + (-g).exp())))
                    })
                    .collect::<Vec<_>>();
                for (h, total) in total.iter_mut().enumerate() {
                    let row = (e * hidden + h) * inter;
                    let d = self.down[row..row + inter]
                        .iter()
                        .zip(&act)
                        .fold(0f32, |acc, (&w, &a)| acc + w * a);
                    *total += weights[t * topk + k] * round(d);
                }
            }
            if let Some((shared_out, gate_weight)) = shared {
                let gate = 1.0 / (1.0 + (-round(dot(gate_weight))).exp());
                for (h, total) in total.iter_mut().enumerate() {
                    *total += gate * shared_out[t * hidden + h];
                }
            }
            for (h, total) in total.into_iter().enumerate() {
                out[t * hidden + h] = round(total);
            }
        }
        out
    }
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_fused_moe_decode_matches_the_unfused_routes() -> Result<()> {
    const EXPERTS: usize = 6;
    // 1280 runs the gate and up warps side by side; 2816 (11 superblocks, 22 warps) walks them one after the other.
    const HIDDENS: [usize; 2] = [1280, 2816];
    const WORLD: usize = 4;
    // 96 per rank cuts Q2_0's 64-value down blocks, so ranks 1 and 3 start 32 values into a block.
    const INTER: usize = WORLD * 96;
    const TOPK: usize = 3;
    const MAX_NORMALIZED_L2: f64 = 2e-3;
    // One row past the decode chunk limit (64), where the launch splits into chunks and no longer declines.
    const OVER_CHUNK_ROWS: usize = 65;
    // Fixture coefficients reach ~1000, so x shrinks until three chained projections stay inside f16 for every format.
    const INPUT_SCALE: f64 = 1.0 / 128.0;
    const GATE: &str = "blk.0.ffn_gate_exps.weight";
    const UP: &str = "blk.0.ffn_up_exps.weight";
    const DOWN: &str = "blk.0.ffn_down_exps.weight";
    let device = Device::new_cuda(0)?;
    let cpu_values = |matrix: &GgufPackedWeight| -> Result<Vec<f32>> {
        values::<f32>(&matrix.decode(&Device::Cpu)?.to_dtype(DType::F32)?)
    };
    // Each projection starts at another fixture block, so swapping gate, up or down changes the result.
    let matrix = |dtype: GgufDType, shape: Vec<usize>, shift: usize| {
        let raw = fixture(dtype);
        let size = dtype.type_size().unwrap();
        let count = shape.iter().product::<usize>() / dtype.block_size().unwrap();
        let bytes = (0..count)
            .flat_map(|index| {
                let source = (6 + (index + shift) % 4) * size;
                raw[source..source + size].to_vec()
            })
            .collect::<Vec<_>>();
        GgufPackedWeight::new(dtype, shape, bytes.clone()).map(|weight| (weight, bytes))
    };
    for gate_type in [
        GgufDType::IQ2_S,
        GgufDType::IQ3_XXS,
        GgufDType::IQ3_S,
        GgufDType::IQ4_XS,
    ] {
        for (down_type, hidden) in [GgufDType::IQ4_NL, GgufDType::Q2_0]
            .into_iter()
            .flat_map(|down_type| HIDDENS.map(|hidden| (down_type, hidden)))
        {
            let (gate, gate_bytes) = matrix(gate_type, vec![EXPERTS, INTER, hidden], 0)?;
            let (up, up_bytes) = matrix(gate_type, vec![EXPERTS, INTER, hidden], 1)?;
            let (down, down_bytes) = matrix(down_type, vec![EXPERTS, hidden, INTER], 2)?;
            let (_file, archive) = archive_tensors(&[
                (GATE, &gate, &gate_bytes),
                (UP, &up, &up_bytes),
                (DOWN, &down, &down_bytes),
            ])?;
            let (gate_full, up_full, down_full) =
                (cpu_values(&gate)?, cpu_values(&up)?, cpu_values(&down)?);
            for rank in 0..WORLD {
                let local = INTER / WORLD;
                let layer = |name: &str, dim: usize, profile: GgufIqProfile| {
                    dense_gemv_layer(
                        &archive,
                        name,
                        profile,
                        &device,
                        Shard::Simple {
                            dim,
                            rank,
                            world_size: WORLD,
                        },
                    )
                };
                let gate_layer = layer(GATE, 1, GgufIqProfile::TensorCoreGemvAll)?;
                let up_layer = layer(UP, 1, GgufIqProfile::TensorCoreGemvAll)?;
                let down_layer = layer(DOWN, 2, GgufIqProfile::TensorCoreGemvAll)?;
                let slice = |full: &[f32], rows: usize, cols: usize, dim: usize| -> Vec<f32> {
                    let mut out = Vec::new();
                    for e in 0..EXPERTS {
                        for r in 0..rows {
                            let row = &full[(e * rows + r) * cols..(e * rows + r + 1) * cols];
                            match dim {
                                1 if (rank * local..(rank + 1) * local).contains(&r) => {
                                    out.extend_from_slice(row)
                                }
                                2 => out.extend_from_slice(&row[rank * local..(rank + 1) * local]),
                                _ => {}
                            }
                        }
                    }
                    out
                };
                let gate_local = slice(&gate_full, INTER, hidden, 1);
                let up_local = slice(&up_full, INTER, hidden, 1);
                let down_local = slice(&down_full, hidden, INTER, 2);
                let reference = MoeReference {
                    gate: &gate_local,
                    up: &up_local,
                    down: &down_local,
                    hidden,
                    inter: local,
                };
                for m in [1, 2, 5, 8] {
                    let ids = Tensor::from_vec(
                        (0..m * TOPK)
                            .map(|i| ((i * 5 + i / TOPK + rank) % EXPERTS) as u32)
                            .collect::<Vec<_>>(),
                        (m, TOPK),
                        &device,
                    )?;
                    let route_weights = Tensor::from_vec(
                        (0..m * TOPK)
                            .map(|i| 0.25 + (i % TOPK) as f32 * 0.125)
                            .collect::<Vec<_>>(),
                        (m, TOPK),
                        &device,
                    )?;
                    let x = (input(m, hidden, &device)? * INPUT_SCALE)?;
                    let shared_out = (input(m, hidden, &device)? * 4.0)?;
                    let gate_weight = input(1, hidden, &device)?;
                    let shared = mistralrs_quant::V100SharedExpert {
                        out: &shared_out,
                        gate_weight: &gate_weight,
                        precomputed_gate: None,
                    };
                    for with_shared in [false, true] {
                        let actual = mistralrs_quant::v100_gguf_moe_decode(
                            &*gate_layer,
                            &*up_layer,
                            &*down_layer,
                            &x,
                            &ids,
                            &route_weights,
                            with_shared.then_some(&shared),
                        )?
                        .expect("tiled GGUF stacks take the fused decode");
                        let shared_values = (
                            values::<f32>(&shared_out.to_dtype(DType::F32)?)?,
                            values::<f32>(&gate_weight.to_dtype(DType::F32)?)?,
                        );
                        let expected = reference.forward(
                            &values::<f32>(&x.to_dtype(DType::F32)?)?,
                            &values::<u32>(&ids)?,
                            &values::<f32>(&route_weights)?,
                            TOPK,
                            with_shared.then_some((&shared_values.0, &shared_values.1)),
                        );
                        let label = format!(
                            "{}+{} hidden={hidden} rank={rank} m={m} shared={with_shared}",
                            gate_type.name(),
                            down_type.name()
                        );
                        assert!(
                            expected.iter().all(|v| v.is_finite()),
                            "{label}: the reference leaves the f16 range"
                        );
                        let expected = Tensor::from_vec(expected, (m, hidden), &Device::Cpu)?;
                        close(&actual, &expected)?;
                        assert!(
                            normalized_l2(&actual.to_device(&Device::Cpu)?, &expected)?
                                <= MAX_NORMALIZED_L2,
                            "{label}"
                        );
                    }
                }
                // Untiled stacks and more tokens than the decode kernels take fall back to the unfused routes.
                let x = input(OVER_CHUNK_ROWS, hidden, &device)?;
                let ids = Tensor::zeros((OVER_CHUNK_ROWS, TOPK), DType::U32, &device)?;
                let route_weights = Tensor::ones((OVER_CHUNK_ROWS, TOPK), DType::F32, &device)?;
                let decline = |gate: &dyn QuantMethod, x: &Tensor, ids: &Tensor, w: &Tensor| {
                    mistralrs_quant::v100_gguf_moe_decode(
                        gate,
                        &*up_layer,
                        &*down_layer,
                        x,
                        ids,
                        w,
                        None,
                    )
                };
                assert!(decline(&*gate_layer, &x, &ids, &route_weights)?.is_none());
                let reference_gate = layer(GATE, 1, GgufIqProfile::Reference)?;
                assert!(decline(
                    &*reference_gate,
                    &x.narrow(0, 0, 1)?,
                    &ids.narrow(0, 0, 1)?,
                    &route_weights.narrow(0, 0, 1)?
                )?
                .is_none());
            }
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the per-route and grouped expert kernels against the reference expert kernel on the verified model"]
fn sm70_iq_real_expert_gemv_qualification() -> Result<()> {
    const REPEATS: usize = 16;
    const WARMUPS: usize = 4;
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const TOKENS: [usize; 8] = [1, 8, 16, 32, 64, 128, 512, 2048];
    const EXPERT_FORMATS: [GgufDType; 4] = [
        GgufDType::IQ2_S,
        GgufDType::IQ3_XXS,
        GgufDType::IQ3_S,
        GgufDType::IQ4_XS,
    ];
    let models = std::env::var("GGUF_IQ_BENCH_MODEL").map_err(candle_core::Error::wrap)?;
    let paths = models
        .split(';')
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>();
    let archive = Arc::new(GgufArchive::open(paths)?);
    let mut tensors = archive
        .tensors()
        .iter()
        .filter(|(name, info)| {
            name.ends_with(".ffn_gate_exps.weight") && EXPERT_FORMATS.contains(&info.dtype())
        })
        .map(|(name, info)| (info.dtype().raw(), name.clone()))
        .collect::<Vec<_>>();
    tensors.sort();
    tensors.dedup_by_key(|(raw, _)| *raw);
    let device = Device::new_cuda_with_stream(0)?;
    let mut records = Vec::new();
    for (_, name) in &tensors {
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let (experts, k) = (shape[0], shape[2]);
        for rank in 0..WORLD {
            let shard = Shard::Simple {
                dim: 1,
                rank,
                world_size: WORLD,
            };
            let reference = dense_gemv_layer(
                &archive,
                name,
                GgufIqProfile::TensorCoreDecode,
                &device,
                shard,
            )?;
            let route = expert_layer(&archive, name, GgufExpertSchedule::PerRoute, &device, shard)?;
            let grouped =
                expert_layer(&archive, name, GgufExpertSchedule::Grouped, &device, shard)?;
            for tokens in TOKENS {
                let ids = Tensor::from_vec(
                    (0..tokens * TOPK)
                        .map(|i| ((i / TOPK * 131 + i % TOPK * 37) % experts) as u32)
                        .collect::<Vec<_>>(),
                    (tokens, TOPK),
                    &device,
                )?;
                let x = input(tokens, k, &device)?.reshape((tokens, 1, k))?;
                let expected = reference.gather_forward(&x, &ids)?;
                let actual = route.gather_forward(&x, &ids)?;
                let identical =
                    values::<f16>(&grouped.gather_forward(&x, &ids)?)? == values::<f16>(&actual)?;
                let mut timings = Vec::new();
                for layer in [&reference, &route, &grouped, &grouped, &route, &reference] {
                    for _ in 0..WARMUPS {
                        layer.gather_forward(&x, &ids)?;
                    }
                    device.synchronize()?;
                    let start = std::time::Instant::now();
                    for _ in 0..REPEATS {
                        layer.gather_forward(&x, &ids)?;
                    }
                    device.synchronize()?;
                    timings.push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
                }
                let reference_ms = (timings[0] + timings[5]) / 2.0;
                let route_ms = (timings[1] + timings[4]) / 2.0;
                let grouped_ms = (timings[2] + timings[3]) / 2.0;
                let row = serde_json::json!({"tensor":name,"dtype":archive.tensor_info(name)?.dtype().name(),"rank":rank,"tokens":tokens,"topk":TOPK,"rows":actual.elem_count()/(tokens*TOPK),"k":k,"reference_ms":reference_ms,"route_ms":route_ms,"grouped_ms":grouped_ms,"route_speedup":reference_ms/route_ms,"grouped_speedup":reference_ms/grouped_ms,"auto_grouped":GgufExpertSchedule::Auto.grouped(tokens),"grouped_identical":identical,"normalized_l2":normalized_l2(&actual,&expected)?,"max_f16_steps":max_f16_steps(&actual,&expected)?});
                eprintln!("{row}");
                records.push(row);
            }
        }
    }
    assert_eq!(tensors.len(), EXPERT_FORMATS.len());
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    assert!(records.iter().all(|row| row["grouped_identical"] == true));
    Ok(())
}

/// Blocks for `count` positions drawn pseudo-randomly from the fixture blocks that decode to small finite values, so
/// rows, experts and K windows differ from one another and a mapping bug cannot hide behind repeated data.
fn varied_weight_bytes(dtype: GgufDType, count: usize) -> Vec<u8> {
    const MAX_ABS: f32 = 64.0;
    const MIN_USABLE: usize = 8;
    let raw = fixture(dtype);
    let size = dtype.type_size().unwrap();
    let mut decoded = vec![f16::ZERO; dtype.block_size().unwrap()];
    let usable = (0..raw.len() / size)
        .filter(|&block| {
            mistralrs_quant::gguf_iq_decode_block(
                dtype,
                &raw[block * size..(block + 1) * size],
                &mut decoded,
            )
            .is_ok()
                && decoded
                    .iter()
                    .all(|value| value.is_finite() && value.to_f32().abs() <= MAX_ABS)
        })
        .collect::<Vec<_>>();
    assert!(
        usable.len() >= MIN_USABLE,
        "{} fixture has {} small blocks",
        dtype.name(),
        usable.len()
    );
    let mut bytes = Vec::with_capacity(count * size);
    for index in 0..count {
        let pick = (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
        let block = usable[pick as usize % usable.len()];
        bytes.extend_from_slice(&raw[block * size..(block + 1) * size]);
    }
    bytes
}

#[test]
fn varied_weight_bytes_draw_distinct_small_blocks_of_every_format() {
    const MIN_DISTINCT: usize = 8;
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        let size = dtype.type_size().unwrap();
        let bytes = varied_weight_bytes(dtype, 128);
        assert_eq!(bytes.len(), 128 * size);
        let distinct = bytes.chunks(size).collect::<std::collections::HashSet<_>>();
        assert!(
            distinct.len() >= MIN_DISTINCT,
            "{} draws {} distinct blocks",
            dtype.name(),
            distinct.len()
        );
    }
}

/// The F16 value operand() gives every weight of `bytes`, block by block.
fn decoded_weights(dtype: GgufDType, bytes: &[u8]) -> Result<Vec<f16>> {
    let block = dtype.block_size().unwrap();
    let size = dtype.type_size().unwrap();
    let mut values = vec![f16::ZERO; bytes.len() / size * block];
    for (chunk, decoded) in bytes.chunks_exact(size).zip(values.chunks_exact_mut(block)) {
        mistralrs_quant::gguf_iq_decode_block(dtype, chunk, decoded)?;
    }
    Ok(values)
}

/// Double-precision dots of F16 activation rows with rows of decoded weights, the oracle of the varied-data tests:
/// whatever order a route sums in, it stays within `k * 2^-23 * sum |term|` of them.
struct ExactDots<'a> {
    x: Vec<f16>,
    k: usize,
    weights: &'a [f16],
    k_full: usize,
    window: usize,
}

impl<'a> ExactDots<'a> {
    /// Rows of `x` are `[.., k]`; weight rows are `k_full` long and a row's K window starts at `window`.
    fn new(x: &Tensor, weights: &'a [f16], k_full: usize, window: usize) -> Result<Self> {
        Ok(Self {
            k: *x.dims().last().unwrap(),
            x: values::<f16>(x)?,
            weights,
            k_full,
            window,
        })
    }

    /// (dot, sum of |terms|) of activation row `row` with weight row `weight_row`.
    fn at(&self, row: usize, weight_row: usize) -> (f64, f64) {
        let x = &self.x[row * self.k..(row + 1) * self.k];
        let start = weight_row * self.k_full + self.window;
        let w = &self.weights[start..start + self.k];
        x.iter()
            .zip(w)
            .fold((0.0, 0.0), |(dot, magnitude), (&x, &w)| {
                let term = f64::from(x.to_f32()) * f64::from(w.to_f32());
                (dot + term, magnitude + term.abs())
            })
    }
}

/// Every output is its exact dot rounded to the output type, or within one F16 step (F16 outputs) plus the bound on
/// FP32 summation orders and tensor core accumulation of it; `dot(i)` is output i's (dot, sum of |terms|).
fn assert_exact_dots(
    label: &str,
    actual: &Tensor,
    k: usize,
    dot: impl Fn(usize) -> (f64, f64),
) -> Result<()> {
    let f32_output = actual.dtype() == DType::F32;
    let got = values::<f32>(&actual.to_dtype(DType::F32)?)?;
    for (index, &value) in got.iter().enumerate() {
        let (exact, magnitude) = dot(index);
        let value = f64::from(value);
        assert!(value.is_finite(), "{label}: output {index} is {value}");
        let rounded = if f32_output {
            exact
        } else {
            f64::from(f16::from_f64(exact).to_f32())
        };
        if value == rounded {
            continue;
        }
        let step = if f32_output {
            0.0
        } else {
            let bits = f16::from_f64(exact).to_bits();
            (f64::from(f16::from_bits(bits + 1).to_f32())
                - f64::from(f16::from_bits(bits).to_f32()))
            .abs()
        };
        let sum_bound = k as f64 * 2f64.powi(-23) * magnitude;
        let bound = step + sum_bound + if f32_output { 1e-6 * magnitude } else { 0.0 };
        assert!(
            (value - exact).abs() <= bound,
            "{label}: output {index} is {value}, exact {exact}, bound {bound}"
        );
    }
    Ok(())
}

/// Pseudo-random F16 activations in [-0.125, 0.125): sums of their products with the weights are not exact, so the
/// summation order shows in the rounding.
fn varied_input(rows: usize, k: usize, device: &Device) -> Result<Tensor> {
    let mut state = 0x9e37_79b9_u32;
    Tensor::from_vec(
        (0..rows * k)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f16::from_f32(((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25)
            })
            .collect::<Vec<_>>(),
        (rows, k),
        device,
    )
}

/// The CPU layers sum in FP32 over the same F16 operands, so the oracle of the GPU tests must hold for them too.
#[test]
fn the_exact_dot_oracle_holds_for_the_cpu_layers_of_every_format() -> Result<()> {
    const N: usize = 8;
    const K: usize = 512;
    const EXPERTS: usize = 3;
    const TOPK: usize = 2;
    let cpu = Device::Cpu;
    for raw in FORMATS {
        let dtype = GgufDType::new(raw);
        let block = dtype.block_size().unwrap();
        let name = dtype.name();
        let bytes = varied_weight_bytes(dtype, N * K / block);
        let weights = decoded_weights(dtype, &bytes)?;
        let layer = PackedGguf::new(GgufPackedWeight::new(dtype, vec![N, K], bytes)?, None, &cpu)?;
        for m in [1, 9] {
            let x = varied_input(m, K, &cpu)?;
            let dots = ExactDots::new(&x, &weights, K, 0)?;
            let label = format!("{name} dense m={m}");
            assert_exact_dots(&label, &layer.forward(&x)?, K, |index| {
                dots.at(index / N, index % N)
            })?;
        }
        let bytes = varied_weight_bytes(dtype, EXPERTS * N * K / block);
        let weights = decoded_weights(dtype, &bytes)?;
        let shape = vec![EXPERTS, N, K];
        let layer = PackedGguf::new(GgufPackedWeight::new(dtype, shape, bytes)?, None, &cpu)?;
        for m in [1, 9] {
            let routed = (0..m * TOPK)
                .map(|i| ((i * 7 + i / TOPK) % EXPERTS) as u32)
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(routed.clone(), (m, TOPK), &cpu)?;
            for slots in [1, TOPK] {
                let x = varied_input(m * slots, K, &cpu)?;
                let dots = ExactDots::new(&x, &weights, K, 0)?;
                let label = format!("{name} experts m={m} slots={slots}");
                let actual = layer.gather_forward(&x.reshape((m, slots, K))?, &ids)?;
                assert_exact_dots(&label, &actual, K, |index| {
                    let route = index / N;
                    let slot = if slots == 1 { 0 } else { route % TOPK };
                    dots.at(
                        route / TOPK * slots + slot,
                        routed[route] as usize * N + index % N,
                    )
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn the_exact_dot_oracle_follows_q2_0_k_windows_on_the_cpu() -> Result<()> {
    const EXPERTS: usize = 3;
    const N: usize = 8;
    const K: usize = 640;
    const WORLD: usize = 4;
    const TOPK: usize = 2;
    const M: usize = 9;
    let cpu = Device::Cpu;
    let dtype = GgufDType::Q2_0;
    let bytes = varied_weight_bytes(dtype, EXPERTS * N * K / dtype.block_size().unwrap());
    let weights = decoded_weights(dtype, &bytes)?;
    let full = GgufPackedWeight::new(dtype, vec![EXPERTS, N, K], bytes)?;
    let k = K / WORLD;
    let routed = (0..M * TOPK)
        .map(|i| ((i * 5 + i / TOPK) % EXPERTS) as u32)
        .collect::<Vec<_>>();
    let ids = Tensor::from_vec(routed.clone(), (M, TOPK), &cpu)?;
    for rank in 0..WORLD {
        let layer = PackedGguf::new(full.narrow(2, rank * k, k)?, None, &cpu)?;
        let x = varied_input(M * TOPK, k, &cpu)?;
        let dots = ExactDots::new(&x, &weights, K, rank * k)?;
        let actual = layer.gather_forward(&x.reshape((M, TOPK, k))?, &ids)?;
        assert_exact_dots(&format!("rank {rank}"), &actual, k, |index| {
            let route = index / N;
            dots.at(route, routed[route] as usize * N + index % N)
        })?;
    }
    Ok(())
}

fn cpu_q4_k_weight(n: usize, k: usize) -> (GgufPackedWeight, Vec<f16>) {
    let dtype = GgufDType::Q4_K;
    let bytes = varied_weight_bytes(dtype, n * k / dtype.block_size().unwrap());
    let decoded = decoded_weights(dtype, &bytes).unwrap();
    (
        GgufPackedWeight::new(dtype, vec![n, k], bytes).unwrap(),
        decoded,
    )
}

#[test]
#[should_panic(expected = "exact")]
fn the_exact_dot_oracle_rejects_a_neighbouring_weight_row() {
    const N: usize = 8;
    const K: usize = 512;
    let (weight, weights) = cpu_q4_k_weight(N, K);
    let layer = PackedGguf::new(weight, None, &Device::Cpu).unwrap();
    let x = varied_input(9, K, &Device::Cpu).unwrap();
    let dots = ExactDots::new(&x, &weights, K, 0).unwrap();
    let actual = layer.forward(&x).unwrap();
    assert_exact_dots("neighbour", &actual, K, |index| {
        dots.at(index / N, (index % N + 1) % N)
    })
    .unwrap();
}

#[test]
#[should_panic(expected = "exact")]
fn the_exact_dot_oracle_rejects_a_k_window_off_by_one() {
    const N: usize = 8;
    const K: usize = 512;
    const WINDOW: usize = 256;
    let (weight, weights) = cpu_q4_k_weight(N, K);
    let layer = PackedGguf::new(weight.narrow(1, 0, WINDOW).unwrap(), None, &Device::Cpu).unwrap();
    let x = varied_input(9, WINDOW, &Device::Cpu).unwrap();
    let dots = ExactDots::new(&x, &weights, K, 1).unwrap();
    let actual = layer.forward(&x).unwrap();
    assert_exact_dots("window", &actual, WINDOW, |index| {
        dots.at(index / N, index % N)
    })
    .unwrap();
}

/// Gemv-all layer whose dense calls from `dequant_from` tokens up decode the whole weight for cuBLAS; below that the
/// tile GEMM takes everything past the decode GEMV.
#[cfg(feature = "v100")]
fn tile_layer(
    archive: &Arc<GgufArchive>,
    name: &str,
    dequant_from: usize,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
        .with_dense_dequant_from(dequant_from)
        .with_routed_tile_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1)
        .with_routed_f16_from(usize::MAX);
    policy_layer(archive, name, policy, device, shard)
}

/// Experts whose routed calls go through `copy` (F16 for the formats without an I8 copy) from 9 tokens up.
#[cfg(feature = "v100")]
fn copy_layer(
    archive: &Arc<GgufArchive>,
    name: &str,
    copy: GgufExpertCopy,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    policy_layer(archive, name, copy_policy(copy), device, shard)
}

/// Gemv-all policy whose routed calls go through `copy` from 9 tokens up.
#[cfg(feature = "v100")]
fn copy_policy(copy: GgufExpertCopy) -> GgufIqPolicy {
    GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
        .with_routed_tile_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1)
        .with_routed_f16_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1)
        .with_expert_copy(copy)
}

#[cfg(feature = "v100")]
fn assert_same_bits(label: &str, actual: &Tensor, expected: &Tensor) -> Result<()> {
    let bits = |tensor: &Tensor| -> Result<Vec<u16>> {
        Ok(values::<f16>(tensor)?
            .into_iter()
            .map(f16::to_bits)
            .collect())
    };
    assert!(bits(actual)? == bits(expected)?, "{label}: outputs differ");
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_tile_gemm_and_dequantize_route_match_the_strict_dense_reference() -> Result<()> {
    // 96 rows: a CTA with two weight tiles and one with a single tile; token counts cross the 64-row tile edge.
    const N: usize = 96;
    const K: usize = 1280;
    const NAME: &str = "blk.0.attn_qkv.weight";
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    for dtype in SYNTHETIC_DENSE_FORMATS {
        let matrix = weight(dtype, vec![N, K])?;
        let bytes = varied_weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let weights = decoded_weights(dtype, &bytes)?;
        let (_file, archive) = archive_named(&matrix, &bytes, NAME)?;
        let reference = dense_gemv_layer(&archive, NAME, GgufIqProfile::Reference, &device, shard)?;
        let tile = tile_layer(&archive, NAME, usize::MAX, &device, shard)?;
        let dequantized = tile_layer(
            &archive,
            NAME,
            GGUF_DENSE_GEMV_MAX_TOKENS + 1,
            &device,
            shard,
        )?;
        for m in [9, 17, 33, 64, 65, 130] {
            let x = varied_input(m, K, &device)?;
            let dots = ExactDots::new(&x, &weights, K, 0)?;
            let exact = |index: usize| dots.at(index / N, index % N);
            let name = dtype.name();
            assert_exact_dots(
                &format!("{name} reference m={m}"),
                &reference.forward(&x)?,
                K,
                exact,
            )?;
            for (route, layer) in [("tile", &tile), ("dequantize", &dequantized)] {
                let label = format!("{name} {route} m={m}");
                assert_exact_dots(&label, &layer.forward(&x)?, K, exact)?;
                let partial = layer.v100_gguf_forward_partial(&x)?.unwrap();
                assert_exact_dots(&format!("{label} partial"), &partial, K, exact)?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_silu_mul_matches_candle_bit_for_bit() -> Result<()> {
    const UP_STRIDE: u16 = 7919;
    let device = Device::new_cuda(0)?;
    // Every non-NaN f16 as gate, against finite up values that sweep the exponents.
    let gate = (0..=u16::MAX)
        .map(f16::from_bits)
        .filter(|value| !value.is_nan())
        .collect::<Vec<_>>();
    let up = (0..gate.len())
        .map(|i| {
            let value = f16::from_bits((i as u16).wrapping_mul(UP_STRIDE));
            if value.is_finite() {
                value
            } else {
                f16::ONE
            }
        })
        .collect::<Vec<_>>();
    let len = gate.len() / 2 * 2;
    let gate = Tensor::from_vec(gate[..len].to_vec(), len, &device)?;
    let up = Tensor::from_vec(up[..len].to_vec(), len, &device)?;
    let fused = mistralrs_quant::v100_silu_mul(&gate, &up)?.expect("SM70 takes the fused silu mul");
    assert_same_bits("silu mul", &fused, &(&up * gate.silu()?)?)?;
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_tile_gemm_matches_the_reference_routes_of_stacked_experts() -> Result<()> {
    const EXPERTS: usize = 5;
    const N: usize = 96;
    const K: usize = 1280;
    const TOPK: usize = 2;
    let device = Device::new_cuda(0)?;
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    // Gate/up formats and IQ4_NL as a down projection (K = 160 is a TP4 window of the Flash-Next intermediate size);
    // K-quant experts have no decode kernel, so the tile GEMM serves them from one token.
    let cases = [
        (GgufDType::IQ2_S, "blk.0.ffn_gate_exps.weight", K, 9),
        (GgufDType::IQ3_XXS, "blk.0.ffn_up_exps.weight", K, 9),
        (GgufDType::IQ3_S, "blk.0.ffn_gate_exps.weight", K, 9),
        (GgufDType::IQ4_XS, "blk.0.ffn_gate_exps.weight", K, 9),
        (GgufDType::IQ4_NL, "blk.0.ffn_down_exps.weight", 160, 9),
        (GgufDType::Q4_K, "blk.0.ffn_gate_exps.weight", K, 1),
        (GgufDType::Q5_K, "blk.0.ffn_down_exps.weight", K, 1),
        (GgufDType::Q6_K, "blk.0.ffn_up_exps.weight", K, 1),
    ];
    for (dtype, name, k, first_tokens) in cases {
        let matrix = weight(dtype, vec![EXPERTS, N, k])?;
        let bytes = varied_weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
        let weights = decoded_weights(dtype, &bytes)?;
        let (_file, archive) = archive_named(&matrix, &bytes, name)?;
        let reference = dense_gemv_layer(&archive, name, GgufIqProfile::Reference, &device, shard)?;
        let candidate = tile_layer(&archive, name, usize::MAX, &device, shard)?;
        let f16_copy = copy_layer(&archive, name, GgufExpertCopy::F16, &device, shard)?;
        let i8_copy = copy_layer(&archive, name, GgufExpertCopy::I8, &device, shard)?;
        for m in [first_tokens, 9, 17, 70, 130] {
            // Skewed routing: some experts get many routes, one gets none.
            let routed = (0..m * TOPK)
                .map(|i| {
                    (((i * 7 + i / TOPK) % (EXPERTS - 1)) as u32 + u32::from(i % 11 == 0))
                        % EXPERTS as u32
                })
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(routed.clone(), (m, TOPK), &device)?;
            for slots in [1, TOPK] {
                let x = varied_input(m * slots, k, &device)?;
                let dots = ExactDots::new(&x, &weights, k, 0)?;
                let exact = |index: usize| {
                    let route = index / N;
                    let slot = if slots == 1 { 0 } else { route % TOPK };
                    dots.at(
                        route / TOPK * slots + slot,
                        routed[route] as usize * N + index % N,
                    )
                };
                let x = x.reshape((m, slots, k))?;
                let label = format!("{} m={m} slots={slots}", dtype.name());
                assert_exact_dots(
                    &format!("{label} reference"),
                    &reference.gather_forward(&x, &ids)?,
                    k,
                    exact,
                )?;
                let tiled = candidate.gather_forward(&x, &ids)?;
                assert_exact_dots(&label, &tiled, k, exact)?;
                let copied = f16_copy.gather_forward(&x, &ids)?;
                assert_same_bits(&format!("{label} f16 copy"), &copied, &tiled)?;
                assert_same_bits(
                    &format!("{label} i8 copy"),
                    &i8_copy.gather_forward(&x, &ids)?,
                    &tiled,
                )?;
                // One stack as both gate and up: the fused GLU's rows, columns and rounding; the real-model qualification
                // tells gate from up.
                if slots == 1 && m > GGUF_DENSE_GEMV_MAX_TOKENS {
                    let glu =
                        mistralrs_quant::v100_gguf_expert_glu(&*f16_copy, &*f16_copy, &x, &ids)?
                            .expect("the F16 stack takes the fused GLU");
                    assert_same_bits(&format!("{label} glu"), &glu, &(&copied * copied.silu()?)?)?;
                    let i8_glu =
                        mistralrs_quant::v100_gguf_expert_glu(&*i8_copy, &*i8_copy, &x, &ids)?
                            .expect("the I8 stack takes the fused GLU");
                    assert_same_bits(&format!("{label} i8 glu"), &i8_glu, &glu)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_tile_gemm_serves_q2_0_k_windows_that_start_inside_a_block() -> Result<()> {
    const EXPERTS: usize = 5;
    const N: usize = 96;
    const WORLD: usize = 4;
    // 160-value windows at 0, 160, 320 and 480 of 64-value blocks: in-block offsets 0, 32, 0 and 32, as Flash-Next's TP4
    // down projection leaves them.
    const K: usize = 640;
    const TOPK: usize = 2;
    const NAME: &str = "blk.0.ffn_down_exps.weight";
    let device = Device::new_cuda(0)?;
    let dtype = GgufDType::Q2_0;
    let matrix = weight(dtype, vec![EXPERTS, N, K])?;
    let bytes = varied_weight_bytes(dtype, matrix.storage_bytes() / dtype.type_size().unwrap());
    let weights = decoded_weights(dtype, &bytes)?;
    let (_file, archive) = archive_named(&matrix, &bytes, NAME)?;
    for rank in 0..WORLD {
        let shard = Shard::Simple {
            dim: 2,
            rank,
            world_size: WORLD,
        };
        let reference = dense_gemv_layer(&archive, NAME, GgufIqProfile::Reference, &device, shard)?;
        let candidate = tile_layer(&archive, NAME, usize::MAX, &device, shard)?;
        let f16_copy = copy_layer(&archive, NAME, GgufExpertCopy::F16, &device, shard)?;
        let i8_copy = copy_layer(&archive, NAME, GgufExpertCopy::I8, &device, shard)?;
        let k = K / WORLD;
        for m in [9, 17, 70, 130] {
            let routed = (0..m * TOPK)
                .map(|i| {
                    (((i * 7 + i / TOPK) % (EXPERTS - 1)) as u32 + u32::from(i % 11 == 0))
                        % EXPERTS as u32
                })
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(routed.clone(), (m, TOPK), &device)?;
            let x = varied_input(m * TOPK, k, &device)?;
            let dots = ExactDots::new(&x, &weights, K, rank * k)?;
            let exact = |index: usize| {
                let route = index / N;
                dots.at(route, routed[route] as usize * N + index % N)
            };
            let x = x.reshape((m, TOPK, k))?;
            let label = format!("rank {rank} m={m}");
            assert_exact_dots(
                &format!("{label} reference"),
                &reference.gather_forward(&x, &ids)?,
                k,
                exact,
            )?;
            let tiled = candidate.gather_forward(&x, &ids)?;
            assert_exact_dots(&label, &tiled, k, exact)?;
            assert_same_bits(
                &format!("{label} f16 copy"),
                &f16_copy.gather_forward(&x, &ids)?,
                &tiled,
            )?;
            assert_same_bits(
                &format!("{label} i8 copy"),
                &i8_copy.gather_forward(&x, &ids)?,
                &tiled,
            )?;
        }
    }
    Ok(())
}

/// `varied_weight_bytes` from `shift` blocks on, so that two stacks of one format and shape differ.
#[cfg(feature = "v100")]
fn shifted_weight_bytes(dtype: GgufDType, count: usize, shift: usize) -> Vec<u8> {
    let size = dtype.type_size().unwrap();
    varied_weight_bytes(dtype, count + shift).split_off(shift * size)
}

#[cfg(feature = "v100")]
#[test]
fn sm70_iq_fused_moe_prefill_matches_the_glu_and_down_calls() -> Result<()> {
    // Two experts leave the single slab no pipelined plan, so Pipelined falls back to the serial plan there.
    const EXPERT_COUNTS: [usize; 2] = [5, 2];
    const HIDDEN: usize = 1280;
    const INTER: usize = 96;
    const WORLD: usize = 4;
    const TOPK: usize = 2;
    const UP_SHIFT: usize = 3;
    const DOWN_SHIFT: usize = 7;
    // The token count whose fused calls also replay from a graph.
    const GRAPH_TOKENS: usize = 70;
    // Keeps silu(gate) * up and down's sums of the varied weights inside f16.
    const INPUT_SCALE: f64 = 0.03125;
    const GATE: &str = "blk.0.ffn_gate_exps.weight";
    const UP: &str = "blk.0.ffn_up_exps.weight";
    const DOWN: &str = "blk.0.ffn_down_exps.weight";
    let device = Device::new_cuda(0)?;
    let whole = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    // IQ4_XS has no I8 copy, so its GLU stays on the F16 copy; down is IQ4_NL whole or a TP4 Q2_0 window, whose 96-value
    // windows start at in-block offsets 0, 32, 0 and 32.
    let schedules = [
        (GgufMoeSchedule::Serial, GgufExpertSlab::Single),
        (GgufMoeSchedule::Pipelined, GgufExpertSlab::Single),
        (GgufMoeSchedule::Pipelined, GgufExpertSlab::Double),
    ];
    let downs = [
        (GgufDType::IQ4_NL, 1, 0),
        (GgufDType::Q2_0, WORLD, 0),
        (GgufDType::Q2_0, WORLD, 1),
    ];
    for (experts, gate_type) in EXPERT_COUNTS.into_iter().flat_map(|experts| {
        [
            GgufDType::IQ2_S,
            GgufDType::IQ3_XXS,
            GgufDType::IQ3_S,
            GgufDType::IQ4_XS,
        ]
        .map(|gate_type| (experts, gate_type))
    }) {
        for (down_type, world, rank) in downs {
            let stack = |dtype: GgufDType, shape: Vec<usize>, shift: usize, name: &str| {
                let matrix = weight(dtype, shape)?;
                let blocks = matrix.storage_bytes() / dtype.type_size().unwrap();
                archive_named(&matrix, &shifted_weight_bytes(dtype, blocks, shift), name)
            };
            let (_gate_file, gate_archive) =
                stack(gate_type, vec![experts, INTER, HIDDEN], 0, GATE)?;
            let (_up_file, up_archive) =
                stack(gate_type, vec![experts, INTER, HIDDEN], UP_SHIFT, UP)?;
            let (_down_file, down_archive) = stack(
                down_type,
                vec![experts, HIDDEN, INTER * world],
                DOWN_SHIFT,
                DOWN,
            )?;
            let down_shard = Shard::Simple {
                dim: 2,
                rank,
                world_size: world,
            };
            let layers = |policy: GgufIqPolicy| -> Result<[Arc<dyn QuantMethod>; 3]> {
                Ok([
                    policy_layer(&gate_archive, GATE, policy.clone(), &device, whole)?,
                    policy_layer(&up_archive, UP, policy.clone(), &device, whole)?,
                    policy_layer(&down_archive, DOWN, policy, &device, down_shard)?,
                ])
            };
            let f16_layers = layers(copy_policy(GgufExpertCopy::F16))?;
            let fused = [GgufExpertCopy::F16, GgufExpertCopy::I8]
                .into_iter()
                .flat_map(|copy| schedules.map(|(schedule, slab)| (copy, schedule, slab)))
                .map(|(copy, schedule, slab)| {
                    let policy = copy_policy(copy)
                        .with_moe_schedule(schedule)
                        .with_expert_slab(slab);
                    Ok((format!("{copy:?} {schedule:?} {slab:?}"), layers(policy)?))
                })
                .collect::<Result<Vec<_>>>()?;
            for m in [9, 70, 130] {
                let routed = (0..m * TOPK)
                    .map(|i| {
                        (((i * 7 + i / TOPK) % (experts - 1)) as u32 + u32::from(i % 11 == 0))
                            % experts as u32
                    })
                    .collect::<Vec<_>>();
                let ids = Tensor::from_vec(routed, (m, TOPK), &device)?;
                let x =
                    (varied_input(m, HIDDEN, &device)? * INPUT_SCALE)?.reshape((m, 1, HIDDEN))?;
                let separate = |[gate, up, down]: &[Arc<dyn QuantMethod>; 3]| -> Result<Tensor> {
                    let act = mistralrs_quant::v100_gguf_expert_glu(&**gate, &**up, &x, &ids)?
                        .expect("the copied stacks take the fused GLU");
                    down.gather_forward(&act, &ids)
                };
                let expected = separate(&f16_layers)?;
                let pair = format!(
                    "{experts} experts {}+{} rank {rank} m={m}",
                    gate_type.name(),
                    down_type.name()
                );
                assert!(
                    values::<f32>(&expected.to_dtype(DType::F32)?)?
                        .iter()
                        .all(|value| value.is_finite()),
                    "{pair}: the reference overflows"
                );
                for (policy, stacks) in &fused {
                    let label = format!("{pair} {policy}");
                    let [gate, up, down] = stacks;
                    let actual =
                        mistralrs_quant::v100_gguf_expert_moe(&**gate, &**up, &**down, &x, &ids)?
                            .expect("the copied stacks take the fused MoE");
                    assert_same_bits(&format!("{label} separate"), &actual, &separate(stacks)?)?;
                    assert_same_bits(&label, &actual, &expected)?;
                    if m == GRAPH_TOKENS {
                        assert_graph_replays(
                            &format!("{label} graph"),
                            &device,
                            &expected,
                            || {
                                Ok(mistralrs_quant::v100_gguf_expert_moe(
                                    &**gate, &**up, &**down, &x, &ids,
                                )?
                                .expect("the copied stacks take the fused MoE"))
                            },
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Captures `run` into a graph whose replays must give `expected` bit for bit, with every buffer the call made for
/// itself dropped on the host side.
#[cfg(feature = "v100")]
fn assert_graph_replays(
    label: &str,
    device: &Device,
    expected: &Tensor,
    run: impl FnOnce() -> Result<Tensor>,
) -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::V100GgufCaptureScope;
    device.synchronize()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let scope = V100GgufCaptureScope::new(&stream)?;
    unsafe { stream.context().disable_event_tracking() };
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let output = run();
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let output = output?;
    let graph = graph.map_err(Error::wrap)?.unwrap();
    let resources = V100GgufCaptureScope::take_resources(&stream);
    drop(scope);
    for _ in 0..REPLAYS {
        graph.launch().map_err(Error::wrap)?;
        assert_same_bits(label, &output, expected)?;
    }
    stream.synchronize().map_err(Error::wrap)?;
    drop(graph);
    drop(resources);
    Ok(())
}

/// Token counts of a real-model timing: GGUF_IQ_BENCH_TOKENS (comma-separated) when set, else the test's own.
#[cfg(feature = "v100")]
fn bench_tokens(defaults: &[usize]) -> Vec<usize> {
    std::env::var("GGUF_IQ_BENCH_TOKENS").map_or_else(
        |_| defaults.to_vec(),
        |list| {
            list.split(',')
                .map(|tokens| {
                    tokens
                        .trim()
                        .parse()
                        .expect("GGUF_IQ_BENCH_TOKENS holds token counts")
                })
                .collect()
        },
    )
}

/// Gemv-all stacks of a layer built with `policy`.
#[cfg(feature = "v100")]
fn real_moe_stacks(
    archive: &Arc<GgufArchive>,
    prefix: &str,
    world_size: usize,
    device: &Device,
    policy: &GgufIqPolicy,
) -> Result<RealMoeStacks> {
    let layer = |role: &str, dim: usize| {
        policy_layer(
            archive,
            &format!("{prefix}.{role}.weight"),
            policy.clone(),
            device,
            Shard::Simple {
                dim,
                rank: 0,
                world_size,
            },
        )
    };
    Ok(RealMoeStacks {
        gate: layer("ffn_gate_exps", 1)?,
        up: layer("ffn_up_exps", 1)?,
        down: layer("ffn_down_exps", 2)?,
    })
}

/// Gemv-all stacks of a layer whose calls past the decode GEMVs take `prefill`, the decode tile GEMM from 9 tokens up.
#[cfg(feature = "v100")]
fn real_moe_stacks_with_prefill(
    archive: &Arc<GgufArchive>,
    prefix: &str,
    world_size: usize,
    device: &Device,
    prefill: GgufPrefillGemm,
) -> Result<RealMoeStacks> {
    let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
        .with_prefill(prefill)
        .with_routed_tile_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1)
        .with_routed_f16_from(usize::MAX);
    real_moe_stacks(archive, prefix, world_size, device, &policy)
}

/// Gemv-all stacks of a layer whose routed calls go through `copy` of the experts from 9 tokens up.
#[cfg(feature = "v100")]
fn real_moe_stacks_copy(
    archive: &Arc<GgufArchive>,
    prefix: &str,
    world_size: usize,
    device: &Device,
    copy: GgufExpertCopy,
) -> Result<RealMoeStacks> {
    real_moe_stacks(
        archive,
        prefix,
        world_size,
        device,
        &bench_moe(copy_policy(copy))?,
    )
}

/// The expert copy of a real-model timing: GGUF_IQ_BENCH_COPY (i8 or f16) when set, else I8.
#[cfg(feature = "v100")]
fn bench_copy() -> Result<GgufExpertCopy> {
    std::env::var("GGUF_IQ_BENCH_COPY").map_or(Ok(GgufExpertCopy::I8), |copy| copy.parse())
}

/// `policy` with the fused MoE schedule GGUF_IQ_BENCH_SCHEDULE (serial or pipelined) and the expert slab
/// GGUF_IQ_BENCH_SLAB (single or double) of a real-model timing when set.
#[cfg(feature = "v100")]
fn bench_moe(policy: GgufIqPolicy) -> Result<GgufIqPolicy> {
    let policy = match std::env::var("GGUF_IQ_BENCH_SCHEDULE") {
        Ok(schedule) => policy.with_moe_schedule(schedule.parse()?),
        Err(_) => policy,
    };
    Ok(match std::env::var("GGUF_IQ_BENCH_SLAB") {
        Ok(slab) => policy.with_expert_slab(slab.parse()?),
        Err(_) => policy,
    })
}

/// The first rank-2 block tensor of each (format, shape) among the formats the tile GEMM decodes, with the TP4 shard
/// rank 0 serves: row-parallel projections split K when it stays block-aligned, the rest split the rows.
#[cfg(feature = "v100")]
fn real_dense_prefill_tensors(
    archive: &GgufArchive,
    world_size: usize,
) -> Vec<(String, Shard, usize)> {
    const ROW_PARALLEL: [&str; 4] = ["attn_output", "ffn_down", "ssm_out", "ffn_down_shexp"];
    let mut tensors = archive
        .tensors()
        .iter()
        .filter(|(name, info)| {
            name.starts_with("blk.")
                && info.shape().len() == 2
                && SYNTHETIC_DENSE_FORMATS.contains(&info.dtype())
        })
        .map(|(name, info)| (info.dtype().raw(), info.shape().to_vec(), name.clone()))
        .collect::<Vec<_>>();
    tensors.sort();
    tensors.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    tensors
        .into_iter()
        .map(|(raw, shape, name)| {
            let block = GgufDType::new(raw).block_size().unwrap();
            let row_parallel = ROW_PARALLEL.iter().any(|part| name.contains(part))
                && shape[1].is_multiple_of(world_size * block);
            let shard = Shard::Simple {
                dim: usize::from(row_parallel),
                rank: 0,
                world_size,
            };
            let k = if row_parallel {
                shape[1] / world_size
            } else {
                shape[1]
            };
            (name, shard, k)
        })
        .collect()
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the dense prefill routes (tile GEMM, dequantize + HGEMM, FP32 SGEMM) on the verified model"]
fn sm70_iq_real_dense_prefill_qualification() -> Result<()> {
    const REPEATS: usize = 6;
    const WARMUPS: usize = 2;
    const WORLD: usize = 4;
    const TOKENS: [usize; 11] = [9, 16, 32, 64, 128, 256, 384, 512, 1024, 2048, 8192];
    let archive = bench_archive()?;
    let tensors = real_dense_prefill_tensors(&archive, WORLD);
    assert!(!tensors.is_empty());
    let device = Device::new_cuda_with_stream(0)?;
    let base = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll);
    let policies = [
        ("legacy", base.clone().with_prefill(GgufPrefillGemm::Legacy)),
        ("tile", base.clone().with_dense_dequant_from(usize::MAX)),
        (
            "dequantize",
            base.with_dense_dequant_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1),
        ),
    ];
    let mut records = Vec::new();
    for (name, shard, k) in &tensors {
        let info = archive.tensor_info(name)?;
        let layers = policies
            .iter()
            .map(|(_, policy)| policy_layer(&archive, name, policy.clone(), &device, *shard))
            .collect::<Result<Vec<_>>>()?;
        for tokens in bench_tokens(&TOKENS) {
            let x = input(tokens, *k, &device)?;
            let expected = layers[0].forward(&x)?;
            let rows = expected.elem_count() / tokens;
            let mut timings = [Vec::new(), Vec::new(), Vec::new()];
            for leg in [0, 1, 2, 2, 1, 0] {
                for _ in 0..WARMUPS {
                    layers[leg].forward(&x)?;
                }
                device.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..REPEATS {
                    layers[leg].forward(&x)?;
                }
                device.synchronize()?;
                timings[leg].push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
            }
            let ms = timings.map(|runs| runs.iter().sum::<f64>() / runs.len() as f64);
            let tflops = |ms: f64| 2.0 * (tokens * rows * k) as f64 / (ms * 1e-3) / 1e12;
            let mut row = serde_json::json!({
                "tensor": name, "dtype": info.dtype().name(), "tokens": tokens, "rows": rows, "k": k,
            });
            for (leg, (label, _)) in policies.iter().enumerate() {
                let actual = layers[leg].forward(&x)?;
                row[format!("{label}_ms")] = ms[leg].into();
                row[format!("{label}_tflops")] = tflops(ms[leg]).into();
                row[format!("{label}_normalized_l2")] = normalized_l2(&actual, &expected)?.into();
                row[format!("{label}_max_f16_steps")] = max_f16_steps(&actual, &expected)?.into();
            }
            row["tile_speedup"] = (ms[0] / ms[1]).into();
            row["dequantize_speedup"] = (ms[0] / ms[2]).into();
            eprintln!("{row}");
            records.push(row);
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the routed-expert prefill (tile GEMM against the previous routes) on the verified model"]
fn sm70_iq_real_expert_prefill_qualification() -> Result<()> {
    const REPEATS: usize = 4;
    const WARMUPS: usize = 2;
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const TOKENS: [usize; 15] = [
        9, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192,
    ];
    let archive = bench_archive()?;
    let layers = real_moe_layers(&archive);
    assert!(!layers.is_empty());
    let device = Device::new_cuda_with_stream(0)?;
    let mut records = Vec::new();
    for prefix in &layers {
        let gate_name = format!("{prefix}.ffn_gate_exps.weight");
        let down_name = format!("{prefix}.ffn_down_exps.weight");
        let gate_info = archive.tensor_info(&gate_name)?;
        let (experts, inter, hidden) = (
            gate_info.shape()[0],
            gate_info.shape()[1] / WORLD,
            gate_info.shape()[2],
        );
        let stacks = [
            real_moe_stacks_with_prefill(
                &archive,
                prefix,
                WORLD,
                &device,
                GgufPrefillGemm::Legacy,
            )?,
            real_moe_stacks_with_prefill(&archive, prefix, WORLD, &device, GgufPrefillGemm::Tile)?,
            real_moe_stacks_copy(&archive, prefix, WORLD, &device, GgufExpertCopy::F16)?,
            real_moe_stacks_copy(&archive, prefix, WORLD, &device, GgufExpertCopy::I8)?,
        ];
        for tokens in bench_tokens(&TOKENS) {
            let routes = real_moe_routes(tokens, TOPK, experts, 0, &device)?;
            let x = input(tokens, hidden, &device)?;
            let expected = stacks[0].unfused(&x, &routes)?;
            let actual = stacks[1].unfused(&x, &routes)?;
            let copied = stacks[2].unfused(&x, &routes)?;
            let fused = stacks[2].glu_prefill(&x, &routes)?;
            let i8_copied = stacks[3].unfused(&x, &routes)?;
            let i8_fused = stacks[3].glu_prefill(&x, &routes)?;
            let moe = stacks[2].moe_prefill(&x, &routes)?;
            let i8_moe = stacks[3].moe_prefill(&x, &routes)?;
            // Legs 2 and 3 are the F16 stacks unfused and through the fused GLU, 4 and 5 the I8 stacks, 6 and 7 the
            // F16 and I8 stacks through the fused MoE.
            let run = |leg: usize| -> Result<Tensor> {
                match leg {
                    3 => stacks[2].glu_prefill(&x, &routes),
                    4 => stacks[3].unfused(&x, &routes),
                    5 => stacks[3].glu_prefill(&x, &routes),
                    6 => stacks[2].moe_prefill(&x, &routes),
                    7 => stacks[3].moe_prefill(&x, &routes),
                    _ => stacks[leg].unfused(&x, &routes),
                }
            };
            let mut timings = [(); 8].map(|_| Vec::new());
            for leg in [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0] {
                for _ in 0..WARMUPS {
                    run(leg)?;
                }
                device.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..REPEATS {
                    run(leg)?;
                }
                device.synchronize()?;
                timings[leg].push(start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64);
            }
            let ms = timings.map(|runs| runs.iter().sum::<f64>() / runs.len() as f64);
            let flops = 2.0 * (tokens * TOPK) as f64 * (3 * inter * hidden) as f64;
            let row = serde_json::json!({
                "layer": prefix,
                "gate": gate_info.dtype().name(),
                "down": archive.tensor_info(&down_name)?.dtype().name(),
                "tokens": tokens,
                "legacy_ms": ms[0],
                "tile_ms": ms[1],
                "legacy_tflops": flops / (ms[0] * 1e-3) / 1e12,
                "tile_tflops": flops / (ms[1] * 1e-3) / 1e12,
                "speedup": ms[0] / ms[1],
                "normalized_l2": normalized_l2(&actual, &expected)?,
                "max_f16_steps": max_f16_steps(&actual, &expected)?,
                "f16_ms": ms[2],
                "f16_tflops": flops / (ms[2] * 1e-3) / 1e12,
                "f16_speedup": ms[0] / ms[2],
                "f16_over_tile": ms[1] / ms[2],
                "f16_normalized_l2": normalized_l2(&copied, &expected)?,
                "f16_max_f16_steps": max_f16_steps(&copied, &expected)?,
                "f16_matches_tile": max_f16_steps(&copied, &actual)? == 0,
                "glu_ms": ms[3],
                "glu_over_f16": ms[2] / ms[3],
                "glu_matches_f16": max_f16_steps(&fused, &copied)? == 0,
                "i8_ms": ms[4],
                "i8_glu_ms": ms[5],
                "i8_over_f16": ms[2] / ms[4],
                "i8_glu_over_glu": ms[3] / ms[5],
                "i8_matches_f16": max_f16_steps(&i8_copied, &copied)? == 0,
                "i8_glu_matches_glu": max_f16_steps(&i8_fused, &fused)? == 0,
                "moe_ms": ms[6],
                "i8_moe_ms": ms[7],
                "moe_over_glu": ms[3] / ms[6],
                "i8_moe_over_glu": ms[5] / ms[7],
                "moe_matches_glu": max_f16_steps(&moe, &fused)? == 0,
                "i8_moe_matches_glu": max_f16_steps(&i8_moe, &i8_fused)? == 0,
            });
            eprintln!("{row}");
            for exact in [
                "f16_matches_tile",
                "glu_matches_f16",
                "i8_matches_f16",
                "i8_glu_matches_glu",
                "moe_matches_glu",
                "i8_moe_matches_glu",
            ] {
                assert!(row[exact] == true, "{exact}: {row}");
            }
            records.push(row);
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "runs the fused routed MoE prefill (GGUF_IQ_BENCH_COPY) of each real MoE layer kind a few times, for nsys"]
fn sm70_iq_real_moe_f16_profile() -> Result<()> {
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const REPEATS: usize = 3;
    let archive = bench_archive()?;
    let device = Device::new_cuda_with_stream(0)?;
    // GGUF_IQ_BENCH_MOE=separate runs the GLU call and down's gather call instead, the same binary's baseline.
    let separate = std::env::var("GGUF_IQ_BENCH_MOE").is_ok_and(|path| path == "separate");
    for tokens in bench_tokens(&[8192]) {
        for prefix in &real_moe_layers(&archive) {
            let shape = archive
                .tensor_info(&format!("{prefix}.ffn_gate_exps.weight"))?
                .shape()
                .to_vec();
            let routes = real_moe_routes(tokens, TOPK, shape[0], 0, &device)?;
            let x = input(tokens, shape[2], &device)?;
            let stacks = real_moe_stacks_copy(&archive, prefix, WORLD, &device, bench_copy()?)?;
            for _ in 0..REPEATS {
                if separate {
                    stacks.glu_prefill(&x, &routes)?;
                } else {
                    stacks.moe_prefill(&x, &routes)?;
                }
            }
            device.synchronize()?;
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "runs each dense and routed-expert prefill route once per tensor at 2048 tokens, for nsys"]
fn sm70_iq_real_prefill_profile() -> Result<()> {
    const WORLD: usize = 4;
    const TOPK: usize = 10;
    const TOKENS: usize = 2048;
    let archive = bench_archive()?;
    let device = Device::new_cuda_with_stream(0)?;
    let base = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll);
    let policies = [
        base.clone().with_prefill(GgufPrefillGemm::Legacy),
        base.clone().with_dense_dequant_from(usize::MAX),
        base.with_dense_dequant_from(GGUF_DENSE_GEMV_MAX_TOKENS + 1),
    ];
    for (name, shard, k) in real_dense_prefill_tensors(&archive, WORLD) {
        let x = input(TOKENS, k, &device)?;
        for policy in &policies {
            policy_layer(&archive, &name, policy.clone(), &device, shard)?.forward(&x)?;
        }
    }
    for prefix in &real_moe_layers(&archive) {
        let shape = archive
            .tensor_info(&format!("{prefix}.ffn_gate_exps.weight"))?
            .shape()
            .to_vec();
        let routes = real_moe_routes(TOKENS, TOPK, shape[0], 0, &device)?;
        let x = input(TOKENS, shape[2], &device)?;
        for prefill in [GgufPrefillGemm::Legacy, GgufPrefillGemm::Tile] {
            real_moe_stacks_with_prefill(&archive, prefix, WORLD, &device, prefill)?
                .unfused(&x, &routes)?;
        }
        for copy in [GgufExpertCopy::F16, GgufExpertCopy::I8] {
            real_moe_stacks_copy(&archive, prefix, WORLD, &device, copy)?.unfused(&x, &routes)?;
        }
    }
    device.synchronize()?;
    Ok(())
}

/// One (role, format) of the 27B dense GEMV shapes: up to four layers of that role, one rank's slice of each.
#[cfg(feature = "v100")]
struct Dense27Case {
    role: String,
    dtype: GgufDType,
    names: Vec<String>,
    shard: Shard,
    n: usize,
    k: usize,
    k_full: usize,
}

#[cfg(feature = "v100")]
fn real_dense27_cases(archive: &GgufArchive, world: usize) -> Vec<Dense27Case> {
    const COLUMN_PARALLEL: [&str; 8] = [
        "ffn_gate",
        "ffn_up",
        "attn_qkv",
        "attn_gate",
        "attn_q",
        "attn_k",
        "attn_v",
        "output",
    ];
    const ROW_PARALLEL: [&str; 3] = ["ffn_down", "ssm_out", "attn_output"];
    const LAYERS_PER_CASE: usize = 4;
    let filter = std::env::var("GGUF_IQ_BENCH_ROLES").ok();
    let mut groups: std::collections::BTreeMap<(String, u32), Vec<(usize, String)>> =
        std::collections::BTreeMap::new();
    for (name, info) in archive.tensors() {
        if info.shape().len() != 2 || !SYNTHETIC_DENSE_FORMATS.contains(&info.dtype()) {
            continue;
        }
        let (role, layer) = if name == "output.weight" {
            ("output".to_string(), 0)
        } else {
            let parts = name.split('.').collect::<Vec<_>>();
            match (parts.first(), parts.get(1).map(|p| p.parse::<usize>())) {
                (Some(&"blk"), Some(Ok(layer))) if parts.len() == 4 => {
                    (parts[2].to_string(), layer)
                }
                _ => continue,
            }
        };
        if !COLUMN_PARALLEL.contains(&role.as_str()) && !ROW_PARALLEL.contains(&role.as_str()) {
            continue;
        }
        if filter.as_ref().is_some_and(|roles| {
            !roles
                .split(',')
                .any(|wanted| wanted == role || wanted == format!("{role}:{}", info.dtype().name()))
        }) {
            continue;
        }
        groups
            .entry((role, info.dtype().raw()))
            .or_default()
            .push((layer, name.clone()));
    }
    groups
        .into_iter()
        .map(|((role, raw), mut layers)| {
            layers.sort();
            let dtype = GgufDType::new(raw);
            let count = layers.len();
            let pick = (0..LAYERS_PER_CASE.min(count))
                .map(|i| {
                    layers[i * (count - 1) / (LAYERS_PER_CASE.min(count) - 1).max(1)]
                        .1
                        .clone()
                })
                .collect::<Vec<_>>();
            let shape = archive.tensor_info(&pick[0]).unwrap().shape().to_vec();
            let row_parallel = ROW_PARALLEL.contains(&role.as_str());
            let shard = Shard::Simple {
                dim: usize::from(row_parallel),
                rank: 0,
                world_size: world,
            };
            Dense27Case {
                role,
                dtype,
                names: pick,
                shard,
                n: if row_parallel {
                    shape[0]
                } else {
                    shape[0] / world
                },
                k: if row_parallel {
                    shape[1] / world
                } else {
                    shape[1]
                },
                k_full: shape[1],
            }
        })
        .collect()
}

/// (normalized L2 error against the exact dots, worst ratio of an error to its bound) of `m` varied inputs on the first
/// `rows` outputs of the case's first layer.
#[cfg(feature = "v100")]
fn dense27_exact_check(
    archive: &GgufArchive,
    case: &Dense27Case,
    layer: &Arc<dyn QuantMethod>,
    m: usize,
    rows: usize,
    device: &Device,
) -> Result<(f64, f64)> {
    let info = archive.tensor_info(&case.names[0])?;
    let block = case.dtype.block_size().unwrap();
    let size = case.dtype.type_size().unwrap();
    let row_bytes = info.shape()[1] / block * size;
    let rows = rows.min(case.n);
    let data = archive.tensor_data(&case.names[0])?.bytes();
    let weights = decoded_weights(case.dtype, &data[..rows * row_bytes])?;
    let x = varied_input(m, case.k, device)?;
    let actual = layer.forward(&x)?.narrow(1, 0, rows)?;
    let got = values::<f32>(&actual.to_dtype(DType::F32)?)?;
    let dots = ExactDots::new(&x, &weights, case.k_full, 0)?;
    let (mut error, mut norm, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for (index, &value) in got.iter().enumerate() {
        let (exact, magnitude) = dots.at(index / rows, index % rows);
        let value = f64::from(value);
        let rounded = f64::from(f16::from_f64(exact).to_f32());
        let bits = f16::from_f64(exact).to_bits();
        let step = (f64::from(f16::from_bits(bits + 1).to_f32())
            - f64::from(f16::from_bits(bits).to_f32()))
        .abs();
        let bound = step + case.k as f64 * 2f64.powi(-23) * magnitude;
        error += (value - rounded).powi(2);
        norm += rounded.powi(2);
        worst = worst.max((value - exact).abs() / bound.max(f64::MIN_POSITIVE));
    }
    Ok(((error / norm.max(f64::MIN_POSITIVE)).sqrt(), worst))
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the dense GEMV on every (role, format) of the 27B checkpoint, one TP4 rank, and checks it against exact dots"]
fn sm70_iq_real_dense27_decode_qualification() -> Result<()> {
    const WORLD: usize = 4;
    const CHECK_ROWS: usize = 256;
    let archive = bench_archive()?;
    let device = Device::new_cuda_with_stream(0)?;
    let tokens = bench_tokens(&[1, 2, 4, 8]);
    let check = std::env::var("GGUF_IQ_BENCH_CHECK").map_or(true, |value| value != "0");
    let mut records = Vec::new();
    for case in real_dense27_cases(&archive, WORLD) {
        let layers = case
            .names
            .iter()
            .map(|name| {
                dense_gemv_layer(
                    &archive,
                    name,
                    GgufIqProfile::TensorCoreGemvAll,
                    &device,
                    case.shard,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let block = case.dtype.block_size().unwrap();
        let bytes = (case.n * (case.k / block) * case.dtype.type_size().unwrap()) as f64;
        for &m in &tokens {
            let x = input(m, case.k, &device)?;
            let calls = 4 * layers.len();
            let ms = graph_ms(&device, calls, &|i| layers[i % layers.len()].forward(&x))?;
            let (l2, worst) = if check && (m == 1 || m == 8) {
                dense27_exact_check(&archive, &case, &layers[0], m, CHECK_ROWS, &device)?
            } else {
                (f64::NAN, f64::NAN)
            };
            let row = serde_json::json!({
                "role": case.role, "dtype": case.dtype.name(), "n": case.n, "k": case.k, "tokens": m,
                "layers": layers.len(), "ms": ms, "us": ms * 1000.0, "gbps": bytes / (ms * 1e-3) / 1e9,
                "l2_vs_exact": l2, "worst_bound_ratio": worst,
            });
            eprintln!("{row}");
            records.push(row);
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "times the fused gate/up GLU on the 27B layers of each (gate format, up format) pair, one TP4 rank"]
fn sm70_iq_real_dense27_glu_qualification() -> Result<()> {
    const WORLD: usize = 4;
    const PAIRS_PER_CASE: usize = 4;
    let archive = bench_archive()?;
    let device = Device::new_cuda_with_stream(0)?;
    let tokens = bench_tokens(&[1, 2, 4, 8]);
    let mut pairs: std::collections::BTreeMap<(u32, u32), Vec<usize>> =
        std::collections::BTreeMap::new();
    for layer in 0..256 {
        let (Ok(gate), Ok(up)) = (
            archive.tensor_info(&format!("blk.{layer}.ffn_gate.weight")),
            archive.tensor_info(&format!("blk.{layer}.ffn_up.weight")),
        ) else {
            continue;
        };
        pairs
            .entry((gate.dtype().raw(), up.dtype().raw()))
            .or_default()
            .push(layer);
    }
    let shard = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: WORLD,
    };
    let mut records = Vec::new();
    for ((gate_raw, up_raw), layers) in pairs {
        let count = layers.len();
        let pick = (0..PAIRS_PER_CASE.min(count))
            .map(|i| layers[i * (count - 1) / (PAIRS_PER_CASE.min(count) - 1).max(1)])
            .collect::<Vec<_>>();
        let gates_and_ups = pick
            .iter()
            .map(|layer| {
                Ok((
                    dense_gemv_layer(
                        &archive,
                        &format!("blk.{layer}.ffn_gate.weight"),
                        GgufIqProfile::TensorCoreGemvAll,
                        &device,
                        shard,
                    )?,
                    dense_gemv_layer(
                        &archive,
                        &format!("blk.{layer}.ffn_up.weight"),
                        GgufIqProfile::TensorCoreGemvAll,
                        &device,
                        shard,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let gate_info = archive.tensor_info(&format!("blk.{}.ffn_gate.weight", pick[0]))?;
        let (n, k) = (gate_info.shape()[0] / WORLD, gate_info.shape()[1]);
        let bytes = |raw: u32| {
            let dtype = GgufDType::new(raw);
            (n * (k / dtype.block_size().unwrap()) * dtype.type_size().unwrap()) as f64
        };
        for &m in &tokens {
            let x = (input(m, k, &device)? * (1.0 / 64.0))?;
            let (gate, up) = &gates_and_ups[0];
            let Some(fused) = mistralrs_quant::v100_gguf_gate_up_silu(&x, &**gate, &**up)? else {
                eprintln!(
                    "{}",
                    serde_json::json!({"gate": GgufDType::new(gate_raw).name(), "up": GgufDType::new(up_raw).name(), "tokens": m, "fused": false})
                );
                continue;
            };
            let calls = 4 * gates_and_ups.len();
            let ms = graph_ms(&device, calls, &|i| {
                let (gate, up) = &gates_and_ups[i % gates_and_ups.len()];
                Ok(mistralrs_quant::v100_gguf_gate_up_silu(&x, &**gate, &**up)?.unwrap())
            })?;
            let g = values::<f16>(&gate.forward(&x)?)?;
            let u = values::<f16>(&up.forward(&x)?)?;
            let expected = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| {
                    let g = g.to_f32();
                    let act = f16::from_f32(g / (1.0 + (-g).exp())).to_f32();
                    f16::from_f32(u.to_f32() * act)
                })
                .collect::<Vec<_>>();
            let expected = Tensor::from_vec(expected, (m, n), &device)?;
            let row = serde_json::json!({
                "gate": GgufDType::new(gate_raw).name(), "up": GgufDType::new(up_raw).name(), "n": n, "k": k,
                "tokens": m, "pairs": gates_and_ups.len(), "ms": ms, "us": ms * 1000.0,
                "gbps": (bytes(gate_raw) + bytes(up_raw)) / (ms * 1e-3) / 1e9,
                "max_f16_steps_vs_split": max_f16_steps(&fused, &expected)?,
            });
            eprintln!("{row}");
            records.push(row);
        }
    }
    if let Some(path) = std::env::var_os("GGUF_IQ_BENCH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&records).map_err(candle_core::Error::wrap)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
const DSV41_HIDDEN: usize = 5120;
#[cfg(feature = "v100")]
const DSV41_FULL_INTER: usize = 2304;
#[cfg(feature = "v100")]
const DSV41_EXPERTS: usize = 8;
#[cfg(feature = "v100")]
const DSV41_TOPK: usize = 6;
#[cfg(feature = "v100")]
const DSV41_FORMATS: [GgufDType; 3] = [GgufDType::IQ2_XXS, GgufDType::IQ2_XS, GgufDType::IQ1_M];
// Row cuts of one rank of the 3/2/2/2 superblock split of the 2304-wide experts: the heavy rank, then a light one.
#[cfg(feature = "v100")]
const DSV41_CUTS: [(usize, usize); 2] = [(0, 768), (768, 512)];
#[cfg(feature = "v100")]
const DSV41_SWIGLU_LIMIT: f32 = 10.0;
#[cfg(feature = "v100")]
const DSV41_MAX_NORMALIZED_L2: f64 = 2e-3;
#[cfg(feature = "v100")]
const DSV41_GATE: &str = "blk.0.ffn_gate_exps.weight";
#[cfg(feature = "v100")]
const DSV41_UP: &str = "blk.0.ffn_up_exps.weight";
#[cfg(feature = "v100")]
const DSV41_DOWN: &str = "blk.0.ffn_down_exps.weight";

/// `count` blocks of random bytes whose scale (IQ2_XXS and IQ2_XS: d, IQ1_M: the f16 base spread over the top nibbles of
/// its four scale words) is finite and near the real checkpoint's, so the sums of three chained projections stay inside f16.
#[cfg(feature = "v100")]
fn dsv41_blocks(dtype: GgufDType, count: usize, seed: u64) -> Vec<u8> {
    const SCALE_LOW: f32 = 5e-5;
    const SCALE_SPAN: f32 = 4.5e-4;
    const IQ1_M_SCALES: usize = 48;
    let size = dtype.type_size().unwrap();
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let mut bytes = vec![0u8; count * size];
    for block in bytes.chunks_mut(size) {
        for byte in block.iter_mut() {
            *byte = next() as u8;
        }
        let scale =
            f16::from_f32(SCALE_LOW + SCALE_SPAN * (next() % 10_000) as f32 / 10_000.0).to_bits();
        if dtype == GgufDType::IQ1_M {
            for word in 0..4 {
                let at = IQ1_M_SCALES + 2 * word;
                let old = u16::from_le_bytes([block[at], block[at + 1]]);
                let new = (old & 0x0fff) | (((scale >> (4 * word)) & 0xf) << 12);
                block[at..at + 2].copy_from_slice(&new.to_le_bytes());
            }
        } else {
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    bytes
}

#[cfg(feature = "v100")]
fn dsv41_dot(w: &[f32], x: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut lanes = [0f32; LANES];
    for (w, x) in w.chunks_exact(LANES).zip(x.chunks_exact(LANES)) {
        for lane in 0..LANES {
            lanes[lane] += w[lane] * x[lane];
        }
    }
    lanes.iter().sum()
}

/// The clamped-SwiGLU expert contract over decoded f16 weights, in f32: gate and up round to f16, `act` is
/// `f16(silu(min(gate, 10)) * clamp(up, -10, 10) * w)`, each route's down output rounds to f16 and the routes sum in slot order,
/// then the shared partial. `gate` and `up` are `[experts, inter, hidden]`, `down` `[experts, hidden, inter]`, all rank-local.
#[cfg(feature = "v100")]
struct Dsv41Reference {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    inter: usize,
}

#[cfg(feature = "v100")]
impl Dsv41Reference {
    fn forward(&self, x: &[f32], ids: &[u32], weights: &[f32], shared: Option<&[f32]>) -> Vec<f32> {
        let round = |v: f32| f16::from_f32(v).to_f32();
        let tokens = x.len() / DSV41_HIDDEN;
        let mut out = vec![0f32; tokens * DSV41_HIDDEN];
        for t in 0..tokens {
            let xt = &x[t * DSV41_HIDDEN..(t + 1) * DSV41_HIDDEN];
            let mut total = vec![0f32; DSV41_HIDDEN];
            for k in 0..DSV41_TOPK {
                let e = ids[t * DSV41_TOPK + k] as usize;
                let act = (0..self.inter)
                    .map(|n| {
                        let row = (e * self.inter + n) * DSV41_HIDDEN;
                        let g = round(dsv41_dot(&self.gate[row..row + DSV41_HIDDEN], xt));
                        let u = round(dsv41_dot(&self.up[row..row + DSV41_HIDDEN], xt));
                        let g = g.min(DSV41_SWIGLU_LIMIT);
                        let u = u.clamp(-DSV41_SWIGLU_LIMIT, DSV41_SWIGLU_LIMIT);
                        round(g / (1.0 + (-g).exp()) * u * weights[t * DSV41_TOPK + k])
                    })
                    .collect::<Vec<_>>();
                for (h, total) in total.iter_mut().enumerate() {
                    let row = (e * DSV41_HIDDEN + h) * self.inter;
                    *total += round(dsv41_dot(&self.down[row..row + self.inter], &act));
                }
            }
            for (h, total) in total.into_iter().enumerate() {
                out[t * DSV41_HIDDEN + h] = total + shared.map_or(0.0, |s| s[t * DSV41_HIDDEN + h]);
            }
        }
        out
    }
}

/// One layer of a format pair at the full 2304 width: the packed weights in an archive and their decoded values.
#[cfg(feature = "v100")]
struct Dsv41Layer {
    _file: NamedTempFile,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    archive: Arc<GgufArchive>,
}

#[cfg(feature = "v100")]
impl Dsv41Layer {
    fn new(gate_type: GgufDType, down_type: GgufDType, seed: u64) -> Result<Self> {
        let decoded = |matrix: &GgufPackedWeight| -> Result<Vec<f32>> {
            values::<f32>(&matrix.decode(&Device::Cpu)?.to_dtype(DType::F32)?)
        };
        let matrix = |dtype: GgufDType, shape: Vec<usize>, seed: u64| {
            let count = shape.iter().product::<usize>() / dtype.block_size().unwrap();
            let bytes = dsv41_blocks(dtype, count, seed);
            GgufPackedWeight::new(dtype, shape, bytes.clone()).map(|weight| (weight, bytes))
        };
        let wide = vec![DSV41_EXPERTS, DSV41_FULL_INTER, DSV41_HIDDEN];
        let (gate, gate_bytes) = matrix(gate_type, wide.clone(), seed)?;
        let (up, up_bytes) = matrix(gate_type, wide, seed + 1)?;
        let tall = vec![DSV41_EXPERTS, DSV41_HIDDEN, DSV41_FULL_INTER];
        let (down, down_bytes) = matrix(down_type, tall, seed + 2)?;
        let (file, archive) = archive_tensors(&[
            (DSV41_GATE, &gate, &gate_bytes),
            (DSV41_UP, &up, &up_bytes),
            (DSV41_DOWN, &down, &down_bytes),
        ])?;
        Ok(Self {
            gate: decoded(&gate)?,
            up: decoded(&up)?,
            down: decoded(&down)?,
            _file: file,
            archive,
        })
    }

    /// Gate, up and down of one rank's cut (`offset`, `len` rows of gate and up, the same columns of down).
    fn layers(&self, cut: (usize, usize), device: &Device) -> Result<[Arc<dyn QuantMethod>; 3]> {
        let (offset, len) = cut;
        let load = |name: &str, dim: usize| {
            dense_gemv_layer(
                &self.archive,
                name,
                GgufIqProfile::TensorCoreGemvAll,
                device,
                Shard::Offset { dim, offset, len },
            )
        };
        Ok([
            load(DSV41_GATE, 1)?,
            load(DSV41_UP, 1)?,
            load(DSV41_DOWN, 2)?,
        ])
    }

    /// The reference over one rank's cut of the decoded weights.
    fn reference(&self, cut: (usize, usize)) -> Dsv41Reference {
        let (offset, len) = cut;
        let rows = |full: &[f32]| {
            (0..DSV41_EXPERTS)
                .flat_map(|e| {
                    let start = (e * DSV41_FULL_INTER + offset) * DSV41_HIDDEN;
                    full[start..start + len * DSV41_HIDDEN].iter().copied()
                })
                .collect::<Vec<_>>()
        };
        let columns = (0..DSV41_EXPERTS * DSV41_HIDDEN)
            .flat_map(|row| {
                let start = row * DSV41_FULL_INTER + offset;
                self.down[start..start + len].iter().copied()
            })
            .collect::<Vec<_>>();
        Dsv41Reference {
            gate: rows(&self.gate),
            up: rows(&self.up),
            down: columns,
            inter: len,
        }
    }
}

/// Activations of per-token amplitude (so some tokens clamp the gate and up and others don't), routes that rotate over the
/// experts with distinct experts inside a token, route weights in the range the router scales to, and a shared partial.
#[cfg(feature = "v100")]
fn dsv41_inputs(
    tokens: usize,
    shift: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    const AMPLITUDES: [f64; 4] = [1.0, 40.0, 160.0, 400.0];
    let x = Tensor::cat(
        &(0..tokens)
            .map(|t| {
                input(1, DSV41_HIDDEN, device)?
                    .affine(AMPLITUDES[(t + shift) % AMPLITUDES.len()], 0.0)
            })
            .collect::<Result<Vec<_>>>()?,
        0,
    )?;
    let ids = Tensor::from_vec(
        (0..tokens * DSV41_TOPK)
            .map(|i| {
                let (t, k) = (i / DSV41_TOPK, i % DSV41_TOPK);
                ((t * 3 + k * 5 + shift) % DSV41_EXPERTS) as u32
            })
            .collect::<Vec<_>>(),
        (tokens, DSV41_TOPK),
        device,
    )?;
    let weights = Tensor::from_vec(
        (0..tokens * DSV41_TOPK)
            .map(|i| 0.05 + 0.2 * ((i * 7 + shift) % 7) as f32)
            .collect::<Vec<_>>(),
        (tokens, DSV41_TOPK),
        device,
    )?;
    let shared = (input(tokens, DSV41_HIDDEN, device)? * 4.0)?;
    Ok((x, ids, weights, shared))
}

#[cfg(feature = "v100")]
#[test]
fn sm70_dsv41_moe_decode_matches_the_reference_and_the_unfused_gathers() -> Result<()> {
    let device = Device::new_cuda(0)?;
    for (index, gate_type) in DSV41_FORMATS.into_iter().enumerate() {
        for (down_index, down_type) in DSV41_FORMATS.into_iter().enumerate() {
            let layer = Dsv41Layer::new(gate_type, down_type, (3 * index + down_index) as u64)?;
            for cut in DSV41_CUTS {
                let [gate, up, down] = layer.layers(cut, &device)?;
                let reference = layer.reference(cut);
                for tokens in [1, 2, 5, 8] {
                    let (x, ids, weights, shared) = dsv41_inputs(tokens, tokens + cut.1, &device)?;
                    let x_values = values::<f32>(&x.to_dtype(DType::F32)?)?;
                    let shared_values = values::<f32>(&shared.to_dtype(DType::F32)?)?;
                    for with_shared in [false, true] {
                        let shared = with_shared.then_some(&shared);
                        let label = format!(
                            "{}+{} cut {cut:?} tokens {tokens} shared {with_shared}",
                            gate_type.name(),
                            down_type.name()
                        );
                        let fused = mistralrs_quant::v100_dsv41_moe_decode(
                            &*gate, &*up, &*down, &x, &ids, &weights, shared,
                        )?
                        .unwrap_or_else(|| panic!("{label}: the fused decode takes this call"));
                        let expected = reference.forward(
                            &x_values,
                            &values::<u32>(&ids)?,
                            &values::<f32>(&weights)?,
                            with_shared.then_some(shared_values.as_slice()),
                        );
                        assert!(
                            expected.iter().all(|v| v.is_finite()),
                            "{label}: the reference leaves the f16 range"
                        );
                        let expected =
                            Tensor::from_vec(expected, (tokens, DSV41_HIDDEN), &Device::Cpu)?;
                        let error = normalized_l2(&fused.to_device(&Device::Cpu)?, &expected)?;
                        assert!(
                            error <= DSV41_MAX_NORMALIZED_L2,
                            "{label}: normalized L2 {error}"
                        );
                        // The unfused gathers: per-route gate and up, the tail kernel, down, the route sum.
                        let x3 = x.reshape((tokens, 1, DSV41_HIDDEN))?;
                        let act = mistralrs_quant::v100_dsv41_swiglu_tail(
                            &gate.gather_forward(&x3, &ids)?,
                            &up.gather_forward(&x3, &ids)?,
                            &weights,
                        )?
                        .expect("the tail kernel takes f16 gathers");
                        let unfused = mistralrs_quant::v100_dsv41_route_sum(
                            &down.gather_forward(&act, &ids)?,
                            shared,
                        )?
                        .expect("the route sum takes f16 gathers");
                        let error = normalized_l2(&fused, &unfused)?;
                        assert!(
                            error <= DSV41_MAX_NORMALIZED_L2,
                            "{label}: unfused normalized L2 {error}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_dsv41_moe_forward_through_the_f16_copies_matches_the_reference() -> Result<()> {
    // From 96 routed tokens the gathers decode F16 copies of the experts and multiply them with the wide GEMM.
    const TOKENS: usize = 128;
    let device = Device::new_cuda(0)?;
    for (gate_type, down_type) in [
        (GgufDType::IQ1_M, GgufDType::IQ1_M),
        (GgufDType::IQ2_XXS, GgufDType::IQ2_XS),
        (GgufDType::IQ2_XS, GgufDType::IQ1_M),
    ] {
        let layer = Dsv41Layer::new(gate_type, down_type, 100)?;
        for cut in DSV41_CUTS {
            let [gate, up, down] = layer.layers(cut, &device)?;
            let (x, ids, weights, shared) = dsv41_inputs(TOKENS, 1, &device)?;
            let actual = mistralrs_quant::v100_dsv41_moe_forward(
                &*gate,
                &*up,
                &*down,
                &x,
                &ids,
                &weights,
                Some(&shared),
            )?
            .expect("SM70 takes the unfused composition");
            assert_eq!(actual.dims(), [TOKENS, DSV41_HIDDEN]);
            let expected = layer.reference(cut).forward(
                &values::<f32>(&x.to_dtype(DType::F32)?)?,
                &values::<u32>(&ids)?,
                &values::<f32>(&weights)?,
                Some(&values::<f32>(&shared.to_dtype(DType::F32)?)?),
            );
            let expected = Tensor::from_vec(expected, (TOKENS, DSV41_HIDDEN), &Device::Cpu)?;
            let error = normalized_l2(&actual.to_device(&Device::Cpu)?, &expected)?;
            assert!(
                error <= DSV41_MAX_NORMALIZED_L2,
                "{}+{} cut {cut:?}: normalized L2 {error}",
                gate_type.name(),
                down_type.name()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[test]
fn sm70_dsv41_swiglu_tail_and_route_sum_follow_their_definitions() -> Result<()> {
    const TOKENS: usize = 3;
    const TOPK: usize = 8;
    const INTER: usize = 64;
    const HIDDEN: usize = 16;
    // One f16 step is 2^-10 of the value; the f32 pipeline may land one step from the correctly rounded double.
    const RELATIVE_STEP: f64 = 1.2e-3;
    const ABSOLUTE_FLOOR: f64 = 1e-6;
    let device = Device::new_cuda(0)?;
    let rows = TOKENS * TOPK;
    let gate_values = (0..rows * INTER)
        .map(|i| f16::from_f32((i % 41) as f32 * 0.9 - 18.0))
        .collect::<Vec<_>>();
    let up_values = (0..rows * INTER)
        .map(|i| f16::from_f32((i * 7 % 37) as f32 * 0.75 - 13.5))
        .collect::<Vec<_>>();
    let weights = (0..rows)
        .map(|r| 0.1 + 0.15 * (r % 9) as f32)
        .collect::<Vec<_>>();
    let gate = Tensor::from_vec(gate_values.clone(), (TOKENS, TOPK, INTER), &device)?;
    let up = Tensor::from_vec(up_values.clone(), (TOKENS, TOPK, INTER), &device)?;
    let route_weights = Tensor::from_vec(weights.clone(), (TOKENS, TOPK), &device)?;
    let act = mistralrs_quant::v100_dsv41_swiglu_tail(&gate, &up, &route_weights)?
        .expect("the tail kernel takes f16 gathers");
    for (i, got) in values::<f16>(&act)?.iter().enumerate() {
        let limit = f64::from(DSV41_SWIGLU_LIMIT);
        let g = f64::from(gate_values[i].to_f32()).min(limit);
        let u = f64::from(up_values[i].to_f32()).clamp(-limit, limit);
        let expected = g / (1.0 + (-g).exp()) * u * f64::from(weights[i / INTER]);
        assert!(
            (f64::from(got.to_f32()) - expected).abs()
                <= RELATIVE_STEP * expected.abs() + ABSOLUTE_FLOOR,
            "tail element {i}: {got} vs {expected}"
        );
    }
    // The route sum: f32 sum over the slots in order, plus the shared partial.
    let down_values = (0..rows * HIDDEN)
        .map(|i| f16::from_f32((i % 29) as f32 * 0.37 - 5.0))
        .collect::<Vec<_>>();
    let shared_values = (0..TOKENS * HIDDEN)
        .map(|i| f16::from_f32(i as f32 * 0.05))
        .collect::<Vec<_>>();
    let down = Tensor::from_vec(down_values.clone(), (TOKENS, TOPK, HIDDEN), &device)?;
    let shared = Tensor::from_vec(shared_values.clone(), (TOKENS, HIDDEN), &device)?;
    let sums = values::<f32>(
        &mistralrs_quant::v100_dsv41_route_sum(&down, Some(&shared))?
            .expect("the route sum takes f16 gathers"),
    )?;
    for (i, got) in sums.iter().enumerate() {
        let (t, h) = (i / HIDDEN, i % HIDDEN);
        let mut expected = 0f32;
        for slot in 0..TOPK {
            expected += down_values[(t * TOPK + slot) * HIDDEN + h].to_f32();
        }
        expected += shared_values[i].to_f32();
        assert_eq!(got.to_bits(), expected.to_bits(), "route sum element {i}");
    }
    Ok(())
}
