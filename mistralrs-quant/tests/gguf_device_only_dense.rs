//! Dense GGUF projections loaded `GgufExpertResidency::DeviceOnly` against the default residency on SM70: the same
//! bits for decode and prefill row counts, while only the default keeps the encoded bytes in host memory.
#![cfg(feature = "v100")]

use std::{io::Write, sync::Arc};

use candle_core::{
    quantized::{gguf_file, GgmlDType, QTensor},
    DType, Device, Result, Tensor,
};
use mistralrs_quant::{
    GgufArchive, GgufBindingMap, GgufDenseKernel, GgufExpertResidency, GgufIqPolicy, GgufIqProfile,
    GgufPrefillGemm, GgufQ8Backend, GgufTensorBinding, GgufWeightSource, QuantMethod,
    QuantizedWeightSource, Shard,
};
use tempfile::NamedTempFile;

const KEY: &str = "model.linear";
const BINDING: &str = "model.linear.weight";
const TENSOR: &str = "linear.weight";
/// Row counts inside the batched dense GEMV, then prefill row counts past it.
const ROWS: [usize; 6] = [1, 3, 8, 9, 17, 64];
const PARTIAL_MAX_ROWS: usize = 8;
const Q8_SHAPES: [(usize, usize); 2] = [(1280, 5120), (512, 5120)];
const Q5K_SHAPES: [(usize, usize); 2] = [(768, 5120), (5120, 512)];
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;
const WEIGHT_STD: f32 = 1.0;
const INPUT_STD: f32 = 0.5;

fn archive_of(n: usize, k: usize, dtype: GgmlDType) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let values = Tensor::randn(0f32, WEIGHT_STD, (n, k), &Device::Cpu)?;
    let weight = QTensor::quantize(&values, dtype)?;
    let mut file = NamedTempFile::new()?;
    gguf_file::write(file.as_file_mut(), &[], &[(TENSOR, &weight)])?;
    file.flush()?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    Ok((file, archive))
}

fn source(archive: Arc<GgufArchive>) -> Result<GgufWeightSource> {
    let bindings = GgufBindingMap::new().with_binding(BINDING, GgufTensorBinding::tensor(TENSOR));
    GgufWeightSource::new(archive, &bindings, DType::F16)
}

fn load(
    source: &GgufWeightSource,
    device: &Device,
    residency: GgufExpertResidency,
) -> Result<Arc<dyn QuantMethod>> {
    Ok(source
        .load_linear_resident(KEY, device, Shard::default(), residency)?
        .unwrap())
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn assert_same_bits(
    kept: &dyn QuantMethod,
    dropped: &dyn QuantMethod,
    k: usize,
    device: &Device,
    label: &str,
) -> Result<()> {
    for rows in ROWS {
        let x = Tensor::randn(0f32, INPUT_STD, (rows, k), &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(device)?;
        assert_eq!(
            bits(&kept.forward(&x)?)?,
            bits(&dropped.forward(&x)?)?,
            "{label} rows={rows}"
        );
        if rows <= PARTIAL_MAX_ROWS {
            assert_eq!(
                bits(&kept.v100_gguf_forward_partial(&x)?.unwrap())?,
                bits(&dropped.v100_gguf_forward_partial(&x)?.unwrap())?,
                "{label} partial rows={rows}"
            );
        }
    }
    Ok(())
}

#[test]
fn device_only_q8_matches_the_default_and_keeps_no_host_blocks() -> Result<()> {
    let device = Device::new_cuda_with_stream(0)?;
    for (n, k) in Q8_SHAPES {
        let (_file, archive) = archive_of(n, k, GgmlDType::Q8_0)?;
        let source = source(archive)?.with_v100_q8_backend(GgufQ8Backend::Auto)?;
        let kept = load(&source, &device, GgufExpertResidency::Device)?;
        let dropped = load(&source, &device, GgufExpertResidency::DeviceOnly)?;
        assert!(kept.v100_gguf_f16() && dropped.v100_gguf_f16(), "n={n}");
        let memory = source.v100_q8_memory()?;
        assert_eq!(memory.weights, 2, "n={n}");
        assert_eq!(
            memory.host_quantized_bytes,
            n * k / Q8_BLOCK * Q8_BLOCK_BYTES,
            "n={n}"
        );
        assert!(kept.dequantize_w().is_ok() && dropped.dequantize_w().is_err());
        assert_same_bits(&*kept, &*dropped, k, &device, &format!("q8 n={n} k={k}"))?;
    }
    Ok(())
}

#[test]
fn device_only_q5k_matches_the_default_and_releases_the_host_bytes() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
        .with_dense_kernel(GgufDenseKernel::Dsv41)
        .with_prefill(GgufPrefillGemm::Tile);
    for (n, k) in Q5K_SHAPES {
        let (_file, archive) = archive_of(n, k, GgmlDType::Q5K)?;
        let source = source(archive)?.with_v100_iq_policy(policy.clone());
        let kept = load(&source, &device, GgufExpertResidency::Device)?;
        let dropped = load(&source, &device, GgufExpertResidency::DeviceOnly)?;
        assert!(
            kept.v100_gguf_plane().is_some() && dropped.v100_gguf_plane().is_some(),
            "n={n}"
        );
        assert!(kept.dequantize_w().is_ok() && dropped.dequantize_w().is_err());
        assert_same_bits(&*kept, &*dropped, k, &device, &format!("q5k n={n} k={k}"))?;
    }
    Ok(())
}
