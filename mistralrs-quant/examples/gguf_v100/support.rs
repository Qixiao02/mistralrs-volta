use candle_core::{cuda::cudarc::driver::sys, DType, Device, Error, Result, Tensor};
use half::f16;
use mistralrs_quant::{
    gguf_q8_reference_matmul, GgufEndian, GgufQ8Backend, GgufQ8Matrix, V100GgufQ8,
    Q8_DEFAULT_DEQUANT_BYTES,
};
use serde::Serialize;

pub const ITERATIONS: usize = 64;
pub const PAIRS: usize = 12;
const CI95_T: f64 = 2.201;
const RELATIVE_L2_LIMIT: f64 = 3e-3;
const MAX_ABSOLUTE_ERROR: f64 = 0.125;
const WARMUPS: usize = 5;

pub fn raw_weight(n: usize, k: usize) -> Vec<u8> {
    let scales = [0x0000u16, 0x8000, 0x0001, 0x2000, 0xa400, 0x2800];
    let mut data = Vec::with_capacity(n * k / 32 * 34);
    for block in 0..n * k / 32 {
        data.extend_from_slice(&scales[block % scales.len()].to_le_bytes());
        data.extend((0..32).map(|i| (block * 37 + i * 13) as u8));
    }
    data
}

fn activation(m: usize, k: usize) -> Vec<f16> {
    (0..m * k)
        .map(|i| f16::from_f32(((i * 17 + 3) % 127) as f32 / 128.0 - 0.5))
        .collect()
}

#[derive(Serialize)]
pub struct Check {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub route: String,
    pub normalized_l2: f64,
    pub max_absolute_error: f64,
    pub weight_bytes: usize,
    pub workspace_bytes: usize,
}

fn errors(actual: &[f16], expected: &[f32]) -> Result<(f64, f64)> {
    if actual.len() != expected.len() {
        candle_core::bail!("Q8 output length mismatch");
    }
    let mut norm = 0.0;
    let mut delta = 0.0;
    let mut maximum = 0.0f64;
    for (actual, &expected) in actual.iter().zip(expected) {
        let actual = actual.to_f32() as f64;
        let expected = expected as f64;
        if !actual.is_finite() || !expected.is_finite() {
            candle_core::bail!("non-finite Q8 result");
        }
        let diff = actual - expected;
        norm += expected * expected;
        delta += diff * diff;
        maximum = maximum.max(diff.abs());
    }
    let relative = (delta / norm.max(f64::MIN_POSITIVE)).sqrt();
    if relative > RELATIVE_L2_LIMIT || maximum > MAX_ABSOLUTE_ERROR {
        candle_core::bail!("Q8 error exceeds limits: normalized L2={relative}, max abs={maximum}");
    }
    Ok((relative, maximum))
}

pub fn validate(smoke: bool) -> Result<Vec<Check>> {
    let device = Device::new_cuda_with_stream(0)?;
    let cuda = device.as_cuda_device()?;
    let mut checks = validate_extremes(&device)?;
    let shapes = if smoke {
        vec![(35, 160), (2560, 640)]
    } else {
        vec![
            (1, 32),
            (1, 256),
            (35, 96),
            (32, 128),
            (32, 160),
            (35, 160),
            (33, 256),
            (64, 640),
            (2560, 160),
            (2560, 640),
        ]
    };
    for (n, k) in shapes {
        let bytes = raw_weight(n, k);
        let matrix = GgufQ8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
        let prepared = V100GgufQ8::new(matrix, &device)?;
        let budget = if n == 35 {
            k * 2 * 7
        } else {
            Q8_DEFAULT_DEQUANT_BYTES
        };
        let mut execution = prepared.executor(cuda.cuda_stream(), budget)?;
        let batches = if smoke {
            vec![1, 8, 9]
        } else {
            vec![1, 2, 4, 8, 9, 16, 20, 32]
        };
        for m in batches {
            let values = activation(m, k);
            let input = Tensor::from_slice(&values, (m, k), &device)?;
            let expected = gguf_q8_reference_matmul(&values, m, matrix)?;
            let mut backends = vec![GgufQ8Backend::Reference, GgufQ8Backend::Auto];
            if m <= 8 {
                backends.push(GgufQ8Backend::TensorCore);
            }
            for backend in backends {
                let output = execution
                    .forward(&input, backend)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                let (relative, maximum) = errors(&output, &expected)?;
                checks.push(Check {
                    m,
                    n,
                    k,
                    route: format!("{backend:?}"),
                    normalized_l2: relative,
                    max_absolute_error: maximum,
                    weight_bytes: prepared.weight_bytes(),
                    workspace_bytes: execution.workspace_bytes(),
                });
            }
            if m > 8 && execution.forward(&input, GgufQ8Backend::TensorCore).is_ok() {
                candle_core::bail!("out-of-range Tensor Core request was accepted");
            }
        }
        let input = Tensor::zeros((1, k), DType::F32, &device)?;
        if execution.forward(&input, GgufQ8Backend::Auto).is_ok() {
            candle_core::bail!("F32 input changed the F16 contract");
        }
    }
    if !smoke {
        let (n, k) = (2560, 640);
        let bytes = raw_weight(n, k);
        let matrix = GgufQ8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
        let prepared = V100GgufQ8::new(matrix, &device)?;
        let mut execution = prepared.executor(cuda.cuda_stream(), k * 2 * 127)?;
        let weight =
            Tensor::from_vec(matrix.decode_f16(), (n, k), &device)?.to_dtype(DType::F32)?;
        for m in [128, 512, 2048, 4096] {
            let input = Tensor::from_vec(activation(m, k), (m, k), &device)?;
            let expected = input
                .to_dtype(DType::F32)?
                .matmul(&weight.t()?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let output = execution
                .forward(&input, GgufQ8Backend::Auto)?
                .flatten_all()?
                .to_vec1::<f16>()?;
            let (relative, maximum) = errors(&output, &expected)?;
            checks.push(Check {
                m,
                n,
                k,
                route: "AutoPrefill".into(),
                normalized_l2: relative,
                max_absolute_error: maximum,
                weight_bytes: prepared.weight_bytes(),
                workspace_bytes: execution.workspace_bytes(),
            });
        }
    }
    Ok(checks)
}

fn validate_extremes(device: &Device) -> Result<Vec<Check>> {
    let cuda = device.as_cuda_device()?;
    let (m, n, k) = (2, 2, 32);
    let mut bytes = Vec::new();
    for scale in [64.0f32, 512.0] {
        bytes.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        bytes.extend(std::iter::repeat_n(127, 32));
    }
    let matrix = GgufQ8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
    let prepared = V100GgufQ8::new(matrix, device)?;
    let mut executor = prepared.executor(cuda.cuda_stream(), Q8_DEFAULT_DEQUANT_BYTES)?;
    let mut values = (0..32)
        .map(|i| f16::from_f32(if i < 16 { 16.0 } else { -16.0 }))
        .collect::<Vec<_>>();
    values.extend(std::iter::repeat_n(f16::from_f32(1.0 / 1024.0), 32));
    let input = Tensor::from_slice(&values, (m, k), device)?;
    let expected = vec![0.0, 0.0, 254.0, 2032.0];
    let mut checks = Vec::new();
    for backend in [
        GgufQ8Backend::Reference,
        GgufQ8Backend::TensorCore,
        GgufQ8Backend::Auto,
    ] {
        let actual = executor
            .forward(&input, backend)?
            .flatten_all()?
            .to_vec1::<f16>()?;
        if actual.iter().map(|v| v.to_f32()).collect::<Vec<_>>() != expected {
            candle_core::bail!("Q8 FP32 cancellation or signed scale overflow boundary failed");
        }
        let (relative, maximum) = errors(&actual, &expected)?;
        checks.push(Check {
            m,
            n,
            k,
            route: format!("Extremes{backend:?}"),
            normalized_l2: relative,
            max_absolute_error: maximum,
            weight_bytes: prepared.weight_bytes(),
            workspace_bytes: executor.workspace_bytes(),
        });
    }
    let mut shifted = vec![f16::ZERO];
    shifted.extend_from_slice(&values);
    let view = Tensor::from_vec(shifted, m * k + 1, device)?
        .narrow(0, 1, m * k)?
        .reshape((m, k))?;
    if executor.forward(&view, GgufQ8Backend::TensorCore).is_ok() {
        candle_core::bail!("unaligned Tensor Core input was accepted");
    }
    let output = executor
        .forward(&view, GgufQ8Backend::Auto)?
        .flatten_all()?
        .to_vec1::<f16>()?;
    errors(&output, &expected)?;
    Ok(checks)
}

pub fn validate_streams_and_graphs() -> Result<()> {
    let device = Device::new_cuda_with_stream(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let other = stream.fork().map_err(Error::wrap)?;
    let (m, n, k) = (4, 35, 160);
    let bytes = raw_weight(n, k);
    let matrix = GgufQ8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
    let prepared = V100GgufQ8::new(matrix, &device)?;
    let values = activation(m, k);
    let input = Tensor::from_slice(&values, (m, k), &device)?;
    let expected = gguf_q8_reference_matmul(&values, m, matrix)?;
    let other_values = values
        .iter()
        .map(|v| f16::from_f32(-v.to_f32()))
        .collect::<Vec<_>>();
    let other_input = Tensor::from_slice(&other_values, (m, k), &device)?;
    let other_expected = gguf_q8_reference_matmul(&other_values, m, matrix)?;
    let mut first = prepared.executor(stream.clone(), k * 2 * 7)?;
    let mut second = prepared.executor(other.clone(), k * 2 * 11)?;
    for _ in 0..16 {
        let a = first.forward(&input, GgufQ8Backend::Reference)?;
        let b = second.forward(&other_input, GgufQ8Backend::Reference)?;
        errors(&a.flatten_all()?.to_vec1::<f16>()?, &expected)?;
        errors(&b.flatten_all()?.to_vec1::<f16>()?, &other_expected)?;
    }
    for backend in [GgufQ8Backend::TensorCore, GgufQ8Backend::Reference] {
        let mut output = stream.alloc_zeros::<f16>(m * n).map_err(Error::wrap)?;
        first.forward_into(&input, &mut output, backend)?;
        stream.synchronize().map_err(Error::wrap)?;
        other.synchronize().map_err(Error::wrap)?;
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(Error::wrap)?;
        let tracked = first.forward_into(&input, &mut output, backend);
        stream
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .map_err(Error::wrap)?;
        if tracked.is_ok() {
            candle_core::bail!("tracked Q8 capture was accepted");
        }
        stream.context().check_err().map_err(Error::wrap)?;
        let context = stream.context();
        // This harness owns every stream in the context and retains all graph operands.
        unsafe { context.disable_event_tracking() };
        if let Err(error) =
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        {
            unsafe { context.enable_event_tracking() };
            return Err(Error::wrap(error));
        }
        let call = first.forward_into(&input, &mut output, backend);
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        unsafe { context.enable_event_tracking() };
        call?;
        let graph = graph
            .map_err(Error::wrap)?
            .ok_or_else(|| Error::msg("empty Q8 capture"))?;
        for _ in 0..32 {
            graph.launch().map_err(Error::wrap)?;
        }
        let actual = stream.clone_dtoh(&output).map_err(Error::wrap)?;
        errors(&actual, &expected)?;
        let indices = Tensor::from_vec(
            (0..m).flat_map(|_| 0..k as u32).collect::<Vec<_>>(),
            (m, k),
            &device,
        )?;
        input.scatter_set(&indices, &other_input, 1)?;
        graph.launch().map_err(Error::wrap)?;
        errors(
            &stream.clone_dtoh(&output).map_err(Error::wrap)?,
            &other_expected,
        )?;
        input.scatter_set(&indices, &Tensor::from_slice(&values, (m, k), &device)?, 1)?;
        stream.synchronize().map_err(Error::wrap)?;
        drop(graph);
    }
    Ok(())
}

#[derive(Serialize)]
pub struct Benchmark {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub reference_us: Vec<f64>,
    pub tensor_core_us: Vec<f64>,
    pub paired_improvement_percent: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub admitted: bool,
    pub cache_mode: &'static str,
    pub weight_banks: usize,
    pub bank_bytes: usize,
    pub l2_bytes: usize,
}

pub fn benchmark(cold: bool) -> Result<Vec<Benchmark>> {
    let device = Device::new_cuda_with_stream(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let l2_bytes = stream
        .context()
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        .map_err(Error::wrap)? as usize;
    let mut reports = Vec::new();
    for k in [160, 640] {
        let n = 2560;
        let bytes = raw_weight(n, k);
        let matrix = GgufQ8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
        let prepared = V100GgufQ8::new(matrix, &device)?;
        let bank_bytes = prepared.weight_bytes();
        let banks = if cold { l2_bytes / bank_bytes + 1 } else { 1 };
        let mut executions = vec![prepared.executor(stream.clone(), Q8_DEFAULT_DEQUANT_BYTES)?];
        for _ in 1..banks {
            executions.push(
                V100GgufQ8::new(matrix, &device)?
                    .executor(stream.clone(), Q8_DEFAULT_DEQUANT_BYTES)?,
            );
        }
        for m in [1, 2, 4, 8] {
            let input = Tensor::from_vec(activation(m, k), (m, k), &device)?;
            let mut output = stream.alloc_zeros::<f16>(m * n).map_err(Error::wrap)?;
            for iteration in 0..WARMUPS * banks {
                for backend in [GgufQ8Backend::Reference, GgufQ8Backend::TensorCore] {
                    executions[iteration % banks].forward_into(&input, &mut output, backend)?;
                }
            }
            let mut measure = |backend| -> Result<f64> {
                let start = stream
                    .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(Error::wrap)?;
                for iteration in 0..ITERATIONS {
                    executions[iteration % banks].forward_into(&input, &mut output, backend)?;
                }
                let stop = stream
                    .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(Error::wrap)?;
                stop.synchronize().map_err(Error::wrap)?;
                Ok(
                    start.elapsed_ms(&stop).map_err(Error::wrap)? as f64 * 1000.0
                        / ITERATIONS as f64,
                )
            };
            let mut reference = Vec::new();
            let mut tensor_core = Vec::new();
            for _ in 0..PAIRS {
                let a1 = measure(GgufQ8Backend::Reference)?;
                let b1 = measure(GgufQ8Backend::TensorCore)?;
                let b2 = measure(GgufQ8Backend::TensorCore)?;
                let a2 = measure(GgufQ8Backend::Reference)?;
                reference.push((a1 + a2) / 2.0);
                tensor_core.push((b1 + b2) / 2.0);
            }
            let differences = reference
                .iter()
                .zip(&tensor_core)
                .map(|(a, b)| (a - b) / a * 100.0)
                .collect::<Vec<_>>();
            let mean = differences.iter().sum::<f64>() / PAIRS as f64;
            let variance =
                differences.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (PAIRS - 1) as f64;
            let margin = CI95_T * (variance / PAIRS as f64).sqrt();
            reports.push(Benchmark {
                m,
                n,
                k,
                reference_us: reference,
                tensor_core_us: tensor_core,
                paired_improvement_percent: mean,
                ci95_low: mean - margin,
                ci95_high: mean + margin,
                admitted: mean >= 5.0 && mean - margin > 0.0,
                cache_mode: if cold {
                    "rotating_weight_banks_exceed_l2"
                } else {
                    "warm_weight_bank"
                },
                weight_banks: banks,
                bank_bytes,
                l2_bytes,
            });
        }
    }
    Ok(reports)
}

pub fn validate_raw(bytes: &[u8], n: usize, k: usize) -> Result<Vec<Check>> {
    let device = Device::new_cuda_with_stream(0)?;
    let cuda = device.as_cuda_device()?;
    let matrix = GgufQ8Matrix::new(bytes, n, k, GgufEndian::Little)?;
    let prepared = V100GgufQ8::new(matrix, &device)?;
    let mut execution = prepared.executor(cuda.cuda_stream(), Q8_DEFAULT_DEQUANT_BYTES)?;
    let mut checks = Vec::new();
    for m in [1, 2, 4, 8, 9, 20, 32] {
        let values = activation(m, k);
        let input = Tensor::from_slice(&values, (m, k), &device)?;
        let expected = gguf_q8_reference_matmul(&values, m, matrix)?;
        for backend in [
            GgufQ8Backend::TensorCore,
            GgufQ8Backend::Reference,
            GgufQ8Backend::Auto,
        ] {
            if m > 8 && backend == GgufQ8Backend::TensorCore {
                continue;
            }
            let output = execution
                .forward(&input, backend)?
                .flatten_all()?
                .to_vec1::<f16>()?;
            let (relative, maximum) = errors(&output, &expected)?;
            checks.push(Check {
                m,
                n,
                k,
                route: format!("RealWeight{backend:?}"),
                normalized_l2: relative,
                max_absolute_error: maximum,
                weight_bytes: prepared.weight_bytes(),
                workspace_bytes: execution.workspace_bytes(),
            });
        }
    }
    Ok(checks)
}
