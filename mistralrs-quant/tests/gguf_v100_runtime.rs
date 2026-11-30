use std::{io::Write, sync::Arc};

use candle_core::{
    quantized::{gguf_file, GgmlDType, QTensor},
    DType, Device, Error, Result, Tensor, D,
};
use mistralrs_quant::{
    fused_glu, try_forward_fused_quantized_glu, try_forward_with_shared_quantized_activation,
    try_fused_quantized_ffn, try_fused_quantized_gate_up, try_fused_quantized_qkv, GgufArchive,
    GgufBindingMap, GgufQ8Backend, GgufTensorBinding, GgufWeightSource, GluActivationType,
    QuantMethod, QuantizedWeightSource, Shard, V100GgufCaptureScope,
};
use tempfile::NamedTempFile;

const ERROR_LIMIT: f32 = 0.02;
const PARTIAL_ERROR_LIMIT: f32 = 1e-5;
const REPLAYS: usize = 32;
#[cfg(feature = "nccl")]
const FALLBACK_WORLD_SIZE: usize = 2;

fn values(rows: usize, cols: usize, seed: usize) -> Result<Tensor> {
    Tensor::from_vec(
        (0..rows * cols)
            .map(|i| (((i + seed) * 17 % 31) as f32 - 15.0) / 128.0)
            .collect(),
        (rows, cols),
        &Device::Cpu,
    )
}

fn fixture() -> Result<(NamedTempFile, Arc<GgufArchive>, GgufBindingMap)> {
    let descriptions = [
        ("linear", 64, 640, GgmlDType::Q8_0),
        ("gate", 96, 128, GgmlDType::Q8_0),
        ("up", 96, 128, GgmlDType::Q8_0),
        ("down", 128, 96, GgmlDType::Q8_0),
        ("q", 64, 128, GgmlDType::Q8_0),
        ("k", 32, 128, GgmlDType::Q8_0),
        ("v", 32, 128, GgmlDType::Q8_0),
        ("mixed", 96, 128, GgmlDType::Q4_0),
        ("qualified", 2560, 640, GgmlDType::Q8_0),
        ("wide", 4096, 640, GgmlDType::Q8_0),
    ];
    let tensors = descriptions
        .iter()
        .enumerate()
        .map(|(seed, (_, n, k, dtype))| QTensor::quantize(&values(*n, *k, seed)?, *dtype))
        .collect::<Result<Vec<_>>>()?;
    let names = descriptions
        .iter()
        .map(|(name, _, _, _)| format!("{name}.weight"))
        .collect::<Vec<_>>();
    let mut entries = names
        .iter()
        .zip(&tensors)
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<_>>();
    let bias = QTensor::quantize(
        &Tensor::from_vec(
            (0..64).map(|i| i as f32 / 128.0).collect::<Vec<_>>(),
            64,
            &Device::Cpu,
        )?,
        GgmlDType::F32,
    )?;
    entries.push(("linear.bias", &bias));
    let mut file = NamedTempFile::new().map_err(Error::wrap)?;
    gguf_file::write(file.as_file_mut(), &[], &entries)?;
    file.flush().map_err(Error::wrap)?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    let mut bindings = GgufBindingMap::new();
    for name in &names {
        bindings.insert(format!("model.{name}"), GgufTensorBinding::tensor(name));
    }
    bindings.insert(
        "model.linear.bias",
        GgufTensorBinding::tensor("linear.bias"),
    );
    bindings.insert(
        "model.merged.weight",
        GgufTensorBinding::concat(
            vec![
                GgufTensorBinding::tensor("gate.weight"),
                GgufTensorBinding::tensor("up.weight"),
            ],
            0,
        ),
    );
    Ok((file, archive, bindings))
}

fn source(archive: Arc<GgufArchive>, bindings: &GgufBindingMap) -> Result<Arc<GgufWeightSource>> {
    Ok(Arc::new(
        GgufWeightSource::new(archive, bindings, DType::F16)?
            .with_v100_q8_backend(GgufQ8Backend::Auto)?,
    ))
}

fn load(source: &GgufWeightSource, name: &str, device: &Device) -> Result<Arc<dyn QuantMethod>> {
    Ok(source
        .load_linear(&format!("model.{name}"), device, Shard::default())?
        .unwrap())
}

fn close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    close_with_limit(actual, expected, ERROR_LIMIT)
}

fn close_with_limit(actual: &Tensor, expected: &Tensor, limit: f32) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    let error = (actual.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    assert!(error <= limit, "max absolute error {error}");
    Ok(())
}

#[test]
fn load_fusion_and_bounded_shared_workspace() -> Result<()> {
    let (_file, archive, bindings) = fixture()?;
    let source = source(archive, &bindings)?;
    let device = Device::new_cuda_with_stream(0)?;
    let gate = load(&source, "gate", &device)?;
    let up = load(&source, "up", &device)?;
    let down = load(&source, "down", &device)?;
    let q = load(&source, "q", &device)?;
    let k = load(&source, "k", &device)?;
    let v = load(&source, "v", &device)?;
    let mixed = load(&source, "mixed", &device)?;
    let merged = load(&source, "merged", &device)?;
    assert!(gate.v100_gguf_f16() && gate.get_qtensor().is_none());
    assert!(!mixed.v100_gguf_f16());
    let memory = source.v100_q8_memory()?;
    assert_eq!(memory.weights, 7);
    assert_eq!(memory.lanes, 1);
    assert_eq!(memory.raw_gpu_bytes, 0);
    assert_eq!(memory.workspace_gpu_bytes, 8 * 1024 * 1024);
    for m in [1, 4, 8, 9, 32] {
        let input = values(m, 128, m)?
            .to_device(&device)?
            .to_dtype(DType::F16)?;
        let gate_out = gate.forward(&input)?;
        let up_out = up.forward(&input)?;
        let intermediate = fused_glu(&gate_out, &up_out, GluActivationType::Silu)?;
        let expected = down.forward(&intermediate)?;
        close(
            &try_fused_quantized_ffn(&input, &*gate, &*up, &*down, GluActivationType::Silu)?
                .unwrap(),
            &expected,
        )?;
        close(
            &try_fused_quantized_gate_up(&input, &*gate, &*up, GluActivationType::Silu)?.unwrap(),
            &intermediate,
        )?;
        close(
            &try_forward_fused_quantized_glu(&gate_out, &up_out, &*down, GluActivationType::Silu)?
                .unwrap(),
            &expected,
        )?;
        let (a, b, c) = try_fused_quantized_qkv(&input, &*q, &*k, &*v)?.unwrap();
        close(&a, &q.forward(&input)?)?;
        close(&b, &k.forward(&input)?)?;
        close(&c, &v.forward(&input)?)?;
        let outputs =
            try_forward_with_shared_quantized_activation(&input, &[&*gate, &*mixed])?.unwrap();
        close(&outputs[0], &gate_out)?;
        close(&outputs[1], &mixed.forward(&input)?)?;
        close(
            &merged.forward(&input)?,
            &Tensor::cat(&[&gate_out, &up_out], D::Minus1)?,
        )?;
        let rounded = input
            .to_dtype(DType::F32)?
            .matmul(&gate.dequantize_w()?.t()?)?
            .to_dtype(DType::F16)?;
        close(&gate_out, &rounded)?;
    }
    let invalid = Tensor::zeros((1, 160), DType::F16, &device)?;
    assert!(
        try_fused_quantized_ffn(&invalid, &*gate, &*up, &*down, GluActivationType::Silu).is_err()
    );
    assert!(
        GgufWeightSource::new(source.archive().clone(), &bindings, DType::F16)?
            .with_v100_q8_backend(GgufQ8Backend::TensorCore)
            .is_err()
    );
    assert!(load(&source, "gate", &Device::Cpu).is_err());
    let qualified = load(&source, "qualified", &device)?;
    for m in [1, 2, 4, 8, 9] {
        let input = values(m, 640, m)?
            .to_device(&device)?
            .to_dtype(DType::F16)?;
        let expected = input
            .to_dtype(DType::F32)?
            .matmul(&qualified.dequantize_w()?.t()?)?
            .to_dtype(DType::F16)?;
        close(&qualified.forward(&input)?, &expected)?;
    }
    let wide = load(&source, "wide", &device)?;
    for m in [1, 4] {
        let input = values(m, 640, m)?
            .to_device(&device)?
            .to_dtype(DType::F16)?;
        let oracle = input
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .matmul(&wide.dequantize_w()?.to_device(&Device::Cpu)?.t()?)?;
        close_with_limit(
            &wide
                .v100_gguf_forward_partial(&input)?
                .unwrap()
                .to_device(&Device::Cpu)?,
            &oracle,
            PARTIAL_ERROR_LIMIT,
        )?;
    }
    assert_eq!(source.v100_q8_memory()?.lanes, 1);
    assert_eq!(source.v100_q8_memory()?.host_tensor_core_submissions, 4);
    assert!(source.v100_q8_memory()?.host_auto_reference_submissions > 0);
    assert!(!gate
        .serialize_uqff("gate", mistralrs_quant::IsqType::Q8_0)?
        .is_empty());
    Ok(())
}

#[test]
fn packed_tp_axes_keep_original_q8_values() -> Result<()> {
    let (_file, archive, bindings) = fixture()?;
    let source = source(archive, &bindings)?;
    let device = Device::new_cuda_with_stream(0)?;
    let full = load(&source, "linear", &device)?;
    let input = values(4, 640, 3)?
        .to_device(&device)?
        .to_dtype(DType::F16)?;
    let expected = full.forward(&input)?;
    for world_size in [1, 2, 4] {
        let mut columns = Vec::new();
        let mut partials = Vec::new();
        for rank in 0..world_size {
            let column = source
                .load_linear(
                    "model.linear",
                    &device,
                    Shard::Simple {
                        dim: 0,
                        rank,
                        world_size,
                    },
                )?
                .unwrap();
            assert!(column.v100_gguf_f16());
            columns.push(column.forward(&input)?);
            let row = source
                .load_linear(
                    "model.linear",
                    &device,
                    Shard::Simple {
                        dim: 1,
                        rank,
                        world_size,
                    },
                )?
                .unwrap();
            let local = input
                .narrow(1, rank * 640 / world_size, 640 / world_size)?
                .contiguous()?;
            let partial = if world_size > 1 {
                row.v100_gguf_forward_partial(&local)?.unwrap()
            } else {
                row.forward(&local)?.to_dtype(DType::F32)?
            };
            assert_eq!(partial.dtype(), DType::F32);
            partials.push(partial);
        }
        close(&Tensor::cat(&columns, 1)?, &expected)?;
        let mut reduced = partials
            .into_iter()
            .reduce(|a, b| (a + b).unwrap())
            .unwrap();
        if world_size > 1 {
            reduced = reduced.broadcast_add(
                &source
                    .load_optional_tensor("model.linear.bias", &device)?
                    .unwrap()
                    .to_dtype(DType::F32)?,
            )?;
        }
        close(&reduced, &expected.to_dtype(DType::F32)?)?;
        if world_size > 1 {
            let oracle = input
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .matmul(&full.dequantize_w()?.to_device(&Device::Cpu)?.t()?)?
                .broadcast_add(
                    &source
                        .load_optional_tensor("model.linear.bias", &Device::Cpu)?
                        .unwrap()
                        .to_dtype(DType::F32)?,
                )?;
            close_with_limit(
                &reduced.to_device(&Device::Cpu)?,
                &oracle,
                PARTIAL_ERROR_LIMIT,
            )?;
        }
    }
    assert!(source
        .load_linear(
            "model.linear",
            &device,
            Shard::Offset {
                dim: 1,
                offset: 16,
                len: 32
            }
        )
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires a fresh process with MISTRALRS_V100=0"]
fn runtime_off_keeps_legacy_gguf() -> Result<()> {
    assert!(!mistralrs_quant::v100_enabled());
    let (_file, archive, bindings) = fixture()?;
    let source = source(archive, &bindings)?;
    let device = Device::new_cuda_with_stream(0)?;
    let layer = load(&source, "linear", &device)?;
    assert!(!layer.v100_gguf_f16());
    assert!(layer.get_qtensor().is_some());
    let input = values(1, 640, 0)?
        .to_device(&device)?
        .to_dtype(DType::F16)?;
    assert_eq!(layer.forward(&input)?.dims(), [1, 64]);
    assert_eq!(source.v100_q8_memory()?.weights, 0);
    assert_eq!(source.v100_q8_memory()?.lanes, 0);
    Ok(())
}

#[cfg(feature = "nccl")]
#[test]
#[ignore = "requires two reserved SM70 devices and MISTRALRS_V100_PUSH_ALLREDUCE=1"]
fn failed_ipc_setup_keeps_q8_and_nccl_usable() -> Result<()> {
    use mistralrs_quant::{Comm, Id, SumAllReduce};

    assert_eq!(
        std::env::var("MISTRALRS_V100_PUSH_ALLREDUCE").as_deref(),
        Ok("1")
    );
    let (_file, archive, bindings) = fixture()?;
    let input = values(4, 640, 3)?;
    let weight = archive
        .load_qtensor("linear.weight", &Device::Cpu)?
        .dequantize(&Device::Cpu)?
        .to_dtype(DType::F16)?
        .to_dtype(DType::F32)?;
    let bias = archive
        .load_qtensor("linear.bias", &Device::Cpu)?
        .dequantize(&Device::Cpu)?;
    let expected = input.matmul(&weight.t()?)?.broadcast_add(&bias)?;
    let id = Id::new();
    std::thread::scope(|scope| {
        let workers = (0..FALLBACK_WORLD_SIZE)
            .map(|rank| {
                let archive = archive.clone();
                let bindings = &bindings;
                let input = &input;
                let expected = &expected;
                scope.spawn(move || -> Result<()> {
                    let device = Device::new_cuda_with_stream(rank)?;
                    let comm = Arc::new(Comm::from_device(id, &device, rank, FALLBACK_WORLD_SIZE)?);
                    assert!(comm.v100_gather_peers().is_none());
                    let source = source(archive, bindings)?;
                    let row = source
                        .load_linear(
                            "model.linear",
                            &device,
                            Shard::Simple {
                                dim: 1,
                                rank,
                                world_size: FALLBACK_WORLD_SIZE,
                            },
                        )?
                        .unwrap();
                    let local_k = input.dim(1)? / FALLBACK_WORLD_SIZE;
                    let local = input
                        .narrow(1, rank * local_k, local_k)?
                        .contiguous()?
                        .to_device(&device)?
                        .to_dtype(DType::F16)?;
                    let partial = row.v100_gguf_forward_partial(&local)?.unwrap();
                    assert_eq!(partial.dtype(), DType::F32);
                    let reduced = SumAllReduce::new(&comm)
                        .sum_all_reduce(&partial)?
                        .broadcast_add(
                            &source
                                .load_optional_tensor("model.linear.bias", &device)?
                                .unwrap()
                                .to_dtype(DType::F32)?,
                        )?;
                    close_with_limit(
                        &reduced.to_device(&Device::Cpu)?,
                        expected,
                        PARTIAL_ERROR_LIMIT,
                    )
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().expect("fallback rank panicked")?;
        }
        Ok(())
    })
}

#[test]
fn graphs_retain_replaced_weights_and_reusable_lane() -> Result<()> {
    use candle_core::cuda::cudarc::driver::sys;
    let (_file, archive, bindings) = fixture()?;
    let source = source(archive, &bindings)?;
    let device = Device::new_cuda_with_stream(0)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let gate = load(&source, "gate", &device)?;
    let up = load(&source, "up", &device)?;
    let input = values(4, 128, 5)?
        .to_device(&device)?
        .to_dtype(DType::F16)?;
    let expected_gate = gate.forward(&input)?;
    let expected_up = up.forward(&input)?;
    let ids = Tensor::from_vec(vec![999999u32, 4, 17, 35, 95], (1, 5), &device)?.narrow(1, 1, 4)?;
    let expected_embedding = source
        .archive()
        .load_qtensor("gate.weight", &Device::Cpu)?
        .dequantize(&Device::Cpu)?
        .index_select(
            &Tensor::from_vec(vec![4u32, 17, 35, 95], 4, &Device::Cpu)?,
            0,
        )?
        .reshape((1, 4, 128))?
        .to_dtype(DType::F16)?
        .to_device(&device)?;
    let embedding_bits = |tensor: &Tensor| -> Result<Vec<u16>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<half::f16>()?
            .iter()
            .map(|value| value.to_bits())
            .collect())
    };
    assert_eq!(
        embedding_bits(&gate.embedding_forward(&ids, DType::F16)?)?,
        embedding_bits(&expected_embedding)?
    );
    stream.synchronize().map_err(Error::wrap)?;
    unsafe { stream.context().disable_event_tracking() };
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let no_scope = (
        gate.forward(&input),
        gate.embedding_forward(&ids, DType::F16),
    );
    let empty_graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    unsafe { stream.context().enable_event_tracking() };
    drop(empty_graph.map_err(Error::wrap)?);
    assert!(no_scope.0.is_err() && no_scope.1.is_err());
    stream.context().check_err().map_err(Error::wrap)?;
    let scope = V100GgufCaptureScope::new(&stream)?;
    unsafe { stream.context().disable_event_tracking() };
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let captured = (
        gate.forward(&input),
        up.forward(&input),
        gate.embedding_forward(&ids, DType::F16),
        gate.v100_gguf_forward_partial(&input),
    );
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let (a, b) = (captured.0?, captured.1?);
    let embedding = captured.2?;
    let partial = captured.3?.unwrap();
    assert_eq!(partial.dtype(), DType::F32);
    let graph = graph.map_err(Error::wrap)?.unwrap();
    let resources = V100GgufCaptureScope::take_resources(&stream);
    assert_eq!(resources.weight_count(), 2);
    drop(scope);
    drop(gate);
    drop(up);
    for _ in 0..REPLAYS {
        graph.launch().map_err(Error::wrap)?;
        close(&a, &expected_gate)?;
        close(&b, &expected_up)?;
        close(&embedding, &expected_embedding)?;
        close(&partial, &expected_gate)?;
    }
    let indices = Tensor::from_vec(
        (0..4).flat_map(|_| 0u32..128).collect::<Vec<_>>(),
        (4, 128),
        &device,
    )?;
    input.scatter_set(&indices, &input.neg()?, 1)?;
    graph.launch().map_err(Error::wrap)?;
    close(&a, &expected_gate.neg()?)?;
    close(&b, &expected_up.neg()?)?;
    close(&partial, &expected_gate.neg()?)?;
    let reverse = Tensor::from_vec(vec![3u32, 2, 1, 0], 4, &device)?;
    ids.scatter_set(
        &Tensor::from_vec(vec![0u32, 1, 2, 3], (1, 4), &device)?,
        &Tensor::from_vec(vec![95u32, 35, 17, 4], (1, 4), &device)?,
        1,
    )?;
    graph.launch().map_err(Error::wrap)?;
    close(&embedding, &expected_embedding.index_select(&reverse, 1)?)?;
    assert_eq!(source.v100_q8_memory()?.host_embedding_submissions, 2);
    stream.synchronize().map_err(Error::wrap)?;
    drop(a);
    drop(b);
    drop(embedding);
    drop(partial);
    drop(graph);
    drop(resources);
    stream.synchronize().map_err(Error::wrap)?;
    stream.context().check_err().map_err(Error::wrap)?;
    assert_eq!(source.v100_q8_memory()?.weights, 0);
    assert_eq!(source.v100_q8_memory()?.lanes, 0);
    Ok(())
}
