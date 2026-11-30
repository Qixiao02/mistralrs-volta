//! Operator tests of the DeepSeek-V4.1 dense decode kernels on SM70 (kernels/v100/v100_gguf_dsv41_dense.cu): Q5_K and Q8_0 GEMV, the
//! grouped output projection, the shared expert's clamped GLU and the F16/BF16 row GEMV. Every output is held to the f64 dot of
//! the exact F16 coefficients (bound: half an f16 step of the result plus K * 2^-23 * sum |term|), every token of a batch must
//! equal its own 1-token call bit for bit, and the real-tensor test (GGUF_DSV41_MODEL = the model shards) repeats
//! the checks on rank-0 TP4 slices of the model.
#![cfg(feature = "v100")]

use std::{io::Write, sync::Arc};

use candle_core::{
    quantized::{gguf_file, GgmlDType, QTensor},
    DType, Device, Result, Tensor,
};
use half::{bf16, f16};
use mistralrs_quant::{
    gguf_iq_decode_block, v100_dsv41_gate_up, v100_dsv41_gemv, v100_dsv41_grouped_gemv,
    GgufArchive, GgufBindingMap, GgufDType, GgufDenseKernel, GgufEndian, GgufIqPolicy,
    GgufIqProfile, GgufPackedWeight, GgufQ8Backend, GgufQ8Matrix, GgufTensorBinding,
    GgufWeightSource, QuantMethod, QuantizedWeightSource, Shard, V100Dsv41GroupedDense,
    V100GgufCaptureScope,
};
use tempfile::NamedTempFile;

const MAX_TOKENS: usize = 8;
const GROUP_COUNTS: [usize; 3] = [2, 4, 8];
const GROUP_N: usize = 1024;
const GROUP_K: usize = 4096;
const GRAPH_REPLAYS: usize = 3;
const Q5K_BLOCK: usize = 256;
const Q5K_BYTES: usize = 176;
const GLU_LIMIT: f32 = 10.0;
const NAME: &str = "blk.0.projection.weight";
const ACCUMULATION_ULP: f64 = 1.0 / 8_388_608.0;
const SILU_SLOPE: f64 = 1.1;
const F16_SAFE_MAX: f64 = 65_000.0;
const MAX_REPORTED_FAILURES: usize = 12;
const UNALIGNED_PREFIX_HALVES: usize = 1;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

// A finite f16 scale: mostly normal numbers of weight-like size, some subnormals and zeros.
fn scale_bits(rng: &mut Rng) -> u16 {
    let sign = (rng.below(8) == 0) as u16;
    let mantissa = rng.below(1024) as u16;
    let exponent = match rng.below(20) {
        0 => 0,
        1 => 1,
        _ => 3 + rng.below(15) as u16,
    };
    sign << 15 | exponent << 10 | mantissa
}

fn q5k_blocks(rng: &mut Rng, count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * Q5K_BYTES);
    for _ in 0..count {
        bytes.extend_from_slice(&scale_bits(rng).to_le_bytes());
        bytes.extend_from_slice(&scale_bits(rng).to_le_bytes());
        for _ in 0..Q5K_BYTES - 4 {
            bytes.push(rng.next() as u8);
        }
    }
    bytes
}

fn q5k_values(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(bytes.len() / Q5K_BYTES * Q5K_BLOCK);
    let mut block = [f16::ZERO; Q5K_BLOCK];
    for source in bytes.chunks_exact(Q5K_BYTES) {
        gguf_iq_decode_block(GgufDType::Q5_K, source, &mut block)?;
        out.extend(block.iter().map(|v| v.to_f32()));
    }
    Ok(out)
}

fn activations(rng: &mut Rng, tokens: usize, k: usize, scale: f32) -> Vec<f16> {
    (0..tokens * k)
        .map(|_| f16::from_f32((rng.unit() - 0.5) * scale))
        .collect()
}

fn device() -> Result<Device> {
    Device::new_cuda(0)
}

// The next f16 above `value`: the size of one rounding step there.
fn half_step(value: f64) -> f64 {
    let h = f16::from_f64(value);
    let next = f16::from_bits(h.to_bits().wrapping_add(1)).to_f64();
    (next - h.to_f64()).abs()
}

struct Exact {
    dot: f64,
    magnitude: f64,
}

fn exact_dot(weights: &[f32], x: &[f16]) -> Exact {
    let (mut dot, mut magnitude) = (0.0, 0.0);
    for (&w, &x) in weights.iter().zip(x) {
        let term = f64::from(w) * x.to_f64();
        dot += term;
        magnitude += term.abs();
    }
    Exact { dot, magnitude }
}

fn within_bound(actual: f64, exact: &Exact, k: usize, f16_output: bool) -> bool {
    let rounding = if f16_output {
        half_step(exact.dot)
    } else {
        0.0
    };
    (actual - exact.dot).abs() <= rounding + k as f64 * ACCUMULATION_ULP * exact.magnitude
}

fn column(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

fn single_shard() -> Shard {
    Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    }
}

// A GGUF holding one tensor and an IQ4_NL marker, so K-quant tensors load packed as inside an IQ checkpoint.
fn archive_of(
    weight: &GgufPackedWeight,
    bytes: &[u8],
) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    raw.extend_from_slice(&(NAME.len() as u64).to_le_bytes());
    raw.extend_from_slice(NAME.as_bytes());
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

fn dsv41_policy() -> GgufIqPolicy {
    GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll).with_dense_kernel(GgufDenseKernel::Dsv41)
}

fn load_layer(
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

fn q5k_layer(
    rng: &mut Rng,
    shape: Vec<usize>,
    device: &Device,
) -> Result<(Arc<dyn QuantMethod>, Vec<f32>, NamedTempFile)> {
    let blocks = shape.iter().product::<usize>() / Q5K_BLOCK;
    let bytes = q5k_blocks(rng, blocks);
    let weight = GgufPackedWeight::new(GgufDType::Q5_K, shape, bytes.clone())?;
    let (file, archive) = archive_of(&weight, &bytes)?;
    let layer = load_layer(&archive, NAME, dsv41_policy(), device, single_shard())?;
    Ok((layer, q5k_values(&bytes)?, file))
}

fn checked_outputs(
    layer: &dyn QuantMethod,
    weights: &[f32],
    n: usize,
    k: usize,
    rng: &mut Rng,
    device: &Device,
    failures: &mut Vec<String>,
) -> Result<()> {
    let x = activations(rng, MAX_TOKENS, k, 0.5);
    let xs = Tensor::from_vec(x.clone(), (MAX_TOKENS, k), device)?;
    for tokens in 1..=MAX_TOKENS {
        let input = xs.narrow(0, 0, tokens)?.contiguous()?;
        let half_out = layer.forward(&input)?;
        let partial = layer.v100_gguf_forward_partial(&input)?.unwrap();
        assert_eq!(half_out.dims(), [tokens, n]);
        let (half_values, partial_values) = (column(&half_out)?, column(&partial)?);
        for t in 0..tokens {
            for row in 0..n {
                let exact = exact_dot(&weights[row * k..(row + 1) * k], &x[t * k..(t + 1) * k]);
                // An f16 result past the finite range saturates to infinity.
                let saturates = exact.dot.abs() > F16_SAFE_MAX;
                if !saturates && !within_bound(f64::from(half_values[t * n + row]), &exact, k, true)
                {
                    failures.push(format!(
                        "f16 n={n} k={k} tokens={tokens} token={t} row={row}: {} vs {}",
                        half_values[t * n + row],
                        exact.dot
                    ));
                }
                if !within_bound(f64::from(partial_values[t * n + row]), &exact, k, false) {
                    failures.push(format!(
                        "f32 n={n} k={k} tokens={tokens} token={t} row={row}: {} vs {}",
                        partial_values[t * n + row],
                        exact.dot
                    ));
                }
            }
        }
        // Every token sums in its 1-token order: a batch is bit for bit the calls of its rows.
        for t in 0..tokens {
            let row = input.narrow(0, t, 1)?.contiguous()?;
            if column(&half_out.narrow(0, t, 1)?)? != column(&layer.forward(&row)?)? {
                failures.push(format!(
                    "n={n} k={k} tokens={tokens} token={t} differs from its 1-token call"
                ));
            }
            if column(&partial.narrow(0, t, 1)?)?
                != column(&layer.v100_gguf_forward_partial(&row)?.unwrap())?
            {
                failures.push(format!(
                    "n={n} k={k} tokens={tokens} token={t} partial differs from its 1-token call"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn q5k_dense_matches_the_exact_dot_for_the_deepseek_shapes() -> Result<()> {
    // (n, k) of the TP4 projections: q_b, wo_b, shared down (3 and 2 superblocks), shared gate/up, Engram wkv, output head
    // (fewer rows), plus row counts that do not fill the last 32-row tile.
    const SHAPES: [(usize, usize); 9] = [
        (8192, 1280),
        (5120, 2048),
        (5120, 768),
        (5120, 512),
        (768, 5120),
        (512, 5120),
        (6400, 6144),
        (1000, 5120),
        (65, 256),
    ];
    let device = device()?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut failures = Vec::new();
    for (n, k) in SHAPES {
        let (layer, weights, _file) = q5k_layer(&mut rng, vec![n, k], &device)?;
        assert!(
            layer.v100_gguf_plane().unwrap().uses_dsv41_dense(),
            "n={n} k={k}"
        );
        checked_outputs(
            layer.as_ref(),
            &weights,
            n,
            k,
            &mut rng,
            &device,
            &mut failures,
        )?;
    }
    assert!(
        failures.is_empty(),
        "{} mismatches, first {MAX_REPORTED_FAILURES}: {:#?}",
        failures.len(),
        &failures[..failures.len().min(MAX_REPORTED_FAILURES)]
    );
    Ok(())
}

#[test]
fn the_generic_policy_keeps_the_generic_kernel() -> Result<()> {
    let device = device()?;
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let bytes = q5k_blocks(&mut rng, 4 * 5);
    let weight = GgufPackedWeight::new(GgufDType::Q5_K, vec![4, 5 * Q5K_BLOCK], bytes.clone())?;
    let (_file, archive) = archive_of(&weight, &bytes)?;
    let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll);
    let layer = load_layer(&archive, NAME, policy, &device, single_shard())?;
    assert!(!layer.v100_gguf_plane().unwrap().uses_dsv41_dense());
    Ok(())
}

#[test]
fn grouped_q5k_gemv_reads_each_group_once_for_all_tokens() -> Result<()> {
    const GROUPS: usize = 2;
    const N: usize = 1024;
    const K: usize = 4096;
    let device = device()?;
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let (layer, weights, _file) = q5k_layer(&mut rng, vec![GROUPS, N, K], &device)?;
    let x = activations(&mut rng, MAX_TOKENS * GROUPS, K, 0.5);
    let xs = Tensor::from_vec(x.clone(), (MAX_TOKENS, GROUPS, K), &device)?;
    for tokens in 1..=MAX_TOKENS {
        let input = xs.narrow(0, 0, tokens)?.contiguous()?;
        for f32_output in [false, true] {
            let out = v100_dsv41_grouped_gemv(&input, layer.as_ref(), f32_output)?.unwrap();
            assert_eq!(out.dims(), [tokens, GROUPS, N]);
            let values = column(&out)?;
            for t in 0..tokens {
                for g in 0..GROUPS {
                    for row in 0..N {
                        let w = &weights[(g * N + row) * K..(g * N + row + 1) * K];
                        let exact =
                            exact_dot(w, &x[(t * GROUPS + g) * K..(t * GROUPS + g + 1) * K]);
                        let actual = f64::from(values[(t * GROUPS + g) * N + row]);
                        assert!(
                            within_bound(actual, &exact, K, !f32_output),
                            "tokens={tokens} f32={f32_output} t={t} g={g} row={row}: {actual} vs {}",
                            exact.dot
                        );
                    }
                }
            }
            for t in 0..tokens {
                let row = input.narrow(0, t, 1)?.contiguous()?;
                let single = v100_dsv41_grouped_gemv(&row, layer.as_ref(), f32_output)?.unwrap();
                assert_eq!(
                    column(&out.narrow(0, t, 1)?)?,
                    column(&single)?,
                    "tokens={tokens} token={t}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn prepared_groups_preserve_separate_projection_bits() -> Result<()> {
    let device = device()?;
    let mut rng = Rng(0xf1e2_d3c4_b5a6_9788);
    for groups in GROUP_COUNTS {
        let mut weights = Vec::new();
        let mut files = Vec::new();
        for _ in 0..groups {
            let (weight, _, file) = q5k_layer(&mut rng, vec![GROUP_N, GROUP_K], &device)?;
            weights.push(weight);
            files.push(file);
        }
        let prepared = V100Dsv41GroupedDense::prepare(&weights)?.unwrap();
        let values = activations(&mut rng, MAX_TOKENS * groups, GROUP_K, 0.5);
        let input = Tensor::from_vec(values, (MAX_TOKENS, groups, GROUP_K), &device)?;
        for tokens in 1..=MAX_TOKENS {
            let rows = input.narrow(0, 0, tokens)?.contiguous()?;
            let got = prepared
                .forward(&rows)?
                .unwrap()
                .reshape((tokens, groups * GROUP_N))?;
            let parts = weights
                .iter()
                .enumerate()
                .map(|(group, weight)| {
                    weight.forward(
                        &rows
                            .narrow(1, group, 1)?
                            .contiguous()?
                            .reshape((tokens, GROUP_K))?,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let expected = Tensor::cat(&parts, 1)?;
            let bits = |tensor: &Tensor| -> Result<Vec<u16>> {
                Ok(tensor
                    .flatten_all()?
                    .to_vec1::<f16>()?
                    .into_iter()
                    .map(f16::to_bits)
                    .collect())
            };
            assert_eq!(
                bits(&got)?,
                bits(&expected)?,
                "groups={groups} tokens={tokens}"
            );
            if tokens == 1 {
                let mut values = vec![f16::ZERO; UNALIGNED_PREFIX_HALVES];
                values.extend(rows.flatten_all()?.to_vec1::<f16>()?);
                let padded = Tensor::from_vec(values.clone(), values.len(), &device)?;
                let unaligned = padded
                    .narrow(0, UNALIGNED_PREFIX_HALVES, groups * GROUP_K)?
                    .reshape((1, groups, GROUP_K))?;
                let got = prepared
                    .forward(&unaligned)?
                    .unwrap()
                    .reshape((1, groups * GROUP_N))?;
                assert_eq!(bits(&got)?, bits(&expected)?, "unaligned groups={groups}");
            }
        }
    }
    Ok(())
}

#[test]
fn prepared_groups_replay_after_owners_drop() -> Result<()> {
    use candle_core::cuda::cudarc::driver::sys;

    let device = device()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let mut rng = Rng(0x4ca1_9278_53fe_0bd6);
    let bits = |tensor: &Tensor| -> Result<Vec<u16>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f16>()?
            .into_iter()
            .map(f16::to_bits)
            .collect())
    };
    for groups in GROUP_COUNTS {
        let mut weights = Vec::new();
        let mut files = Vec::new();
        for _ in 0..groups {
            let (weight, _, file) = q5k_layer(&mut rng, vec![GROUP_N, GROUP_K], &device)?;
            weights.push(weight);
            files.push(file);
        }
        let input = Tensor::from_vec(
            activations(&mut rng, groups, GROUP_K, 0.5),
            (1, groups, GROUP_K),
            &device,
        )?;
        let parts = weights
            .iter()
            .enumerate()
            .map(|(group, weight)| {
                weight.forward(&input.narrow(1, group, 1)?.reshape((1, GROUP_K))?)
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = bits(&Tensor::cat(&parts, 1)?)?;
        drop(parts);
        let prepared = V100Dsv41GroupedDense::prepare(&weights)?.unwrap();
        drop(weights);
        assert_eq!(bits(&prepared.forward(&input)?.unwrap())?, expected);
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        let scope = V100GgufCaptureScope::new(&stream)?;
        unsafe { stream.context().disable_event_tracking() };
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(candle_core::Error::wrap)?;
        let captured = prepared.forward(&input);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        unsafe { stream.context().enable_event_tracking() };
        let output = captured?.unwrap();
        let graph = graph.map_err(candle_core::Error::wrap)?.unwrap();
        let resources = V100GgufCaptureScope::take_resources(&stream);
        drop(scope);
        drop(prepared);
        drop(input);
        for _ in 0..GRAPH_REPLAYS {
            graph.launch().map_err(candle_core::Error::wrap)?;
            assert_eq!(bits(&output)?, expected, "groups={groups}");
        }
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        drop(output);
        drop(graph);
        drop(resources);
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        stream
            .context()
            .check_err()
            .map_err(candle_core::Error::wrap)?;
    }
    Ok(())
}

fn silu(value: f64) -> f64 {
    value / (1.0 + (-value).exp())
}

#[test]
fn clamped_gate_up_glu_matches_the_exact_epilogue() -> Result<()> {
    const K: usize = 5120;
    let device = device()?;
    let mut rng = Rng(0x0bad_cafe_dead_beef);
    for n in [768, 512, 96] {
        let (gate, gate_weights, _gate_file) = q5k_layer(&mut rng, vec![n, K], &device)?;
        let (up, up_weights, _up_file) = q5k_layer(&mut rng, vec![n, K], &device)?;
        // Scaled so the dots reach past the clamp of 10 and the silu is neither flat nor linear.
        let x = activations(&mut rng, MAX_TOKENS, K, 2.0);
        let xs = Tensor::from_vec(x.clone(), (MAX_TOKENS, K), &device)?;
        for tokens in 1..=MAX_TOKENS {
            let input = xs.narrow(0, 0, tokens)?.contiguous()?;
            let out = v100_dsv41_gate_up(&input, gate.as_ref(), up.as_ref(), GLU_LIMIT)?.unwrap();
            assert_eq!(out.dims(), [tokens, n]);
            let values = column(&out)?;
            for t in 0..tokens {
                for row in 0..n {
                    let g = exact_dot(
                        &gate_weights[row * K..(row + 1) * K],
                        &x[t * K..(t + 1) * K],
                    );
                    let u = exact_dot(&up_weights[row * K..(row + 1) * K], &x[t * K..(t + 1) * K]);
                    let limit = f64::from(GLU_LIMIT);
                    let (gc, uc) = (g.dot.min(limit), u.dot.clamp(-limit, limit));
                    let expected = silu(gc) * uc;
                    let g_error = K as f64 * ACCUMULATION_ULP * g.magnitude;
                    let u_error = K as f64 * ACCUMULATION_ULP * u.magnitude;
                    let bound = half_step(expected)
                        + SILU_SLOPE * uc.abs() * g_error
                        + silu(gc).abs() * u_error;
                    let actual = f64::from(values[t * n + row]);
                    assert!(
                        (actual - expected).abs() <= bound,
                        "n={n} tokens={tokens} token={t} row={row}: {actual} vs {expected} (bound {bound})"
                    );
                }
            }
            for t in 0..tokens {
                let row = input.narrow(0, t, 1)?.contiguous()?;
                let single =
                    v100_dsv41_gate_up(&row, gate.as_ref(), up.as_ref(), GLU_LIMIT)?.unwrap();
                assert_eq!(
                    column(&out.narrow(0, t, 1)?)?,
                    column(&single)?,
                    "n={n} tokens={tokens} token={t}"
                );
            }
        }
        // limit 0 skips the clamps: the plain silu(gate) * up.
        let input = xs.narrow(0, 0, 1)?.contiguous()?;
        let free = column(&v100_dsv41_gate_up(&input, gate.as_ref(), up.as_ref(), 0.0)?.unwrap())?;
        let clamped =
            column(&v100_dsv41_gate_up(&input, gate.as_ref(), up.as_ref(), GLU_LIMIT)?.unwrap())?;
        assert!(
            free.iter().zip(&clamped).any(|(a, b)| a != b),
            "the clamp never engaged at n={n}"
        );
    }
    Ok(())
}

fn q8_matrix_values(bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    Ok(GgufQ8Matrix::new(bytes, rows, cols, GgufEndian::Little)?
        .decode_f16()
        .into_iter()
        .map(f16::to_f32)
        .collect())
}

#[test]
fn q8_wide_shapes_match_the_exact_dot_and_take_the_warp_split_kernel() -> Result<()> {
    const SHAPES: [(usize, usize); 2] = [(1280, 5120), (512, 5120)];
    let device = Device::new_cuda_with_stream(0)?;
    let mut rng = Rng(0x5eed_0000_0000_0001);
    for (n, k) in SHAPES {
        let values = Tensor::from_vec(
            (0..n * k)
                .map(|_| (rng.unit() - 0.5) * 4.0)
                .collect::<Vec<f32>>(),
            (n, k),
            &Device::Cpu,
        )?;
        let qtensor = QTensor::quantize(&values, GgmlDType::Q8_0)?;
        let bytes = qtensor.data()?.to_vec();
        let mut file = NamedTempFile::new()?;
        gguf_file::write(file.as_file_mut(), &[], &[("linear.weight", &qtensor)])?;
        file.flush()?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let bindings = GgufBindingMap::new().with_binding(
            "model.linear.weight",
            GgufTensorBinding::tensor("linear.weight"),
        );
        let source = GgufWeightSource::new(archive, &bindings, DType::F16)?
            .with_v100_q8_backend(GgufQ8Backend::Auto)?;
        let layer = source
            .load_linear("model.linear", &device, Shard::default())?
            .unwrap();
        let weights = q8_matrix_values(&bytes, n, k)?;
        let x = activations(&mut rng, MAX_TOKENS, k, 2.0);
        let xs = Tensor::from_vec(x.clone(), (MAX_TOKENS, k), &device)?;
        let mut calls = 0;
        for tokens in 1..=MAX_TOKENS {
            let input = xs.narrow(0, 0, tokens)?.contiguous()?;
            let out = layer.forward(&input)?;
            calls += 1;
            let got = column(&out)?;
            for t in 0..tokens {
                for row in 0..n {
                    let exact = exact_dot(&weights[row * k..(row + 1) * k], &x[t * k..(t + 1) * k]);
                    assert!(
                        within_bound(f64::from(got[t * n + row]), &exact, k, true),
                        "n={n} tokens={tokens} token={t} row={row}: {} vs {}",
                        got[t * n + row],
                        exact.dot
                    );
                }
            }
            for t in 0..tokens {
                let row = input.narrow(0, t, 1)?.contiguous()?;
                assert_eq!(
                    column(&out.narrow(0, t, 1)?)?,
                    column(&layer.forward(&row)?)?,
                    "n={n} tokens={tokens} token={t}"
                );
                calls += 1;
            }
        }
        let memory = source.v100_q8_memory()?;
        assert_eq!(memory.host_tensor_core_submissions, calls, "n={n}");
        assert_eq!(memory.host_auto_reference_submissions, 0, "n={n}");
    }
    Ok(())
}

fn bf16_weights(rng: &mut Rng, count: usize, magnitude: f32) -> Vec<bf16> {
    (0..count)
        .map(|i| {
            // Mostly weight-sized values, a few huge and a few below the f16 subnormals, which a BF16 kernel keeps exact.
            let scale = match i % 61 {
                0 => magnitude,
                1 => 1e-9,
                _ => 0.05,
            };
            bf16::from_f32((rng.unit() - 0.5) * scale)
        })
        .collect()
}

#[test]
fn row_gemv_matches_the_exact_dot_for_f16_and_bf16_weights() -> Result<()> {
    // (n, k): router, compressor, indexer weights projection, indexer key and query projections.
    const SHAPES: [(usize, usize); 6] = [
        (384, 5120),
        (512, 5120),
        (32, 5120),
        (128, 512),
        (4096, 1280),
        (37, 72),
    ];
    let device = device()?;
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    for (n, k) in SHAPES {
        for use_bf16 in [false, true] {
            // Magnitudes past f16's range only exist in the BF16 case; the F16 weights stay within it.
            let weights_bf16 = bf16_weights(&mut rng, n * k, if use_bf16 { 3.0e30 } else { 40.0 });
            let (weight, exact_weights): (Tensor, Vec<f32>) = if use_bf16 {
                (
                    Tensor::from_vec(weights_bf16.clone(), (n, k), &device)?,
                    weights_bf16.iter().map(|w| w.to_f32()).collect(),
                )
            } else {
                let f16s = weights_bf16
                    .iter()
                    .map(|w| f16::from_f32(w.to_f32()))
                    .collect::<Vec<_>>();
                (
                    Tensor::from_vec(f16s.clone(), (n, k), &device)?,
                    f16s.iter().map(|w| w.to_f32()).collect(),
                )
            };
            let x = activations(&mut rng, MAX_TOKENS, k, 2.0);
            let xs = Tensor::from_vec(x.clone(), (MAX_TOKENS, k), &device)?;
            for tokens in 1..=MAX_TOKENS {
                let input = xs.narrow(0, 0, tokens)?.contiguous()?;
                for f32_output in [false, true] {
                    let out = v100_dsv41_gemv(&input, &weight, f32_output)?.unwrap();
                    assert_eq!(out.dims(), [tokens, n]);
                    let got = column(&out)?;
                    for t in 0..tokens {
                        for row in 0..n {
                            let exact = exact_dot(
                                &exact_weights[row * k..(row + 1) * k],
                                &x[t * k..(t + 1) * k],
                            );
                            let actual = f64::from(got[t * n + row]);
                            // f16 results saturate to infinity when the exact dot is past 65504.
                            if !f32_output && exact.dot.abs() > f64::from(f16::MAX.to_f32()) {
                                continue;
                            }
                            assert!(
                                within_bound(actual, &exact, k, !f32_output),
                                "n={n} k={k} bf16={use_bf16} f32={f32_output} tokens={tokens} token={t} row={row}: {actual} vs {}",
                                exact.dot
                            );
                        }
                    }
                    for t in 0..tokens {
                        let row = input.narrow(0, t, 1)?.contiguous()?;
                        let single = v100_dsv41_gemv(&row, &weight, f32_output)?.unwrap();
                        assert_eq!(
                            column(&out.narrow(0, t, 1)?)?,
                            column(&single)?,
                            "n={n} k={k} bf16={use_bf16} tokens={tokens} token={t}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn row_gemv_declines_what_it_does_not_take() -> Result<()> {
    let device = device()?;
    let weight = Tensor::zeros((16, 64), DType::F16, &device)?;
    let x = Tensor::zeros((MAX_TOKENS + 1, 64), DType::F16, &device)?;
    assert!(v100_dsv41_gemv(&x, &weight, false)?.is_none());
    let x = Tensor::zeros((1, 63), DType::F16, &device)?;
    assert!(v100_dsv41_gemv(&x, &weight, false)?.is_none());
    let f32_weight = Tensor::zeros((16, 64), DType::F32, &device)?;
    let x = Tensor::zeros((1, 64), DType::F16, &device)?;
    assert!(v100_dsv41_gemv(&x, &f32_weight, false)?.is_none());
    Ok(())
}

// Rank-0 TP4 slices of the dense tensors of layer 2 of the IQ2_XXS GGUF (GGUF_DSV41_MODEL = all its shards, separated like
// PATH), through the same loader and policy the model uses.
#[test]
#[ignore = "needs GGUF_DSV41_MODEL, the shards of the DeepSeek-V4.1 GGUF separated like PATH"]
fn real_deepseek_tensors_match_the_exact_dot() -> Result<()> {
    const WORLD: usize = 4;
    let paths = std::env::var_os("GGUF_DSV41_MODEL")
        .ok_or_else(|| candle_core::Error::msg("GGUF_DSV41_MODEL is not set"))?;
    let archive = Arc::new(GgufArchive::open(std::env::split_paths(&paths))?);
    let device = device()?;
    let mut rng = Rng(0x7e57_0000_0000_0002);
    let mut failures = Vec::new();
    let cases = [
        (
            "blk.2.attn_q_b.weight",
            Shard::Simple {
                dim: 0,
                rank: 0,
                world_size: WORLD,
            },
        ),
        (
            "blk.2.attn_output_b.weight",
            Shard::Simple {
                dim: 1,
                rank: 0,
                world_size: WORLD,
            },
        ),
        (
            "blk.2.ffn_down_shexp.weight",
            Shard::Offset {
                dim: 1,
                offset: 0,
                len: 3 * Q5K_BLOCK,
            },
        ),
        (
            "blk.2.ffn_gate_shexp.weight",
            Shard::Offset {
                dim: 0,
                offset: 0,
                len: 3 * Q5K_BLOCK,
            },
        ),
        (
            "blk.2.ffn_up_shexp.weight",
            Shard::Offset {
                dim: 0,
                offset: 3 * Q5K_BLOCK,
                len: 2 * Q5K_BLOCK,
            },
        ),
    ];
    for (name, shard) in cases {
        let layer = load_layer(&archive, name, dsv41_policy(), &device, shard)?;
        assert!(
            layer.v100_gguf_plane().unwrap().uses_dsv41_dense(),
            "{name}"
        );
        let info = archive.tensors().get(name).unwrap().clone();
        let data = archive.tensor_data(name)?;
        let (full_k, full_n) = (info.shape()[1], info.shape()[0]);
        let row_bytes = full_k / Q5K_BLOCK * Q5K_BYTES;
        let (rows, columns) = match shard {
            Shard::Simple { dim: 0, .. } => (0..full_n / WORLD, 0..full_k),
            Shard::Simple { dim: 1, .. } => (0..full_n, 0..full_k / WORLD),
            Shard::Offset {
                dim: 0,
                offset,
                len,
            } => (offset..offset + len, 0..full_k),
            Shard::Offset {
                dim: 1,
                offset,
                len,
            } => (0..full_n, offset..offset + len),
            _ => unreachable!(),
        };
        let (n, k) = (rows.len(), columns.len());
        let mut slice = Vec::with_capacity(n * k / Q5K_BLOCK * Q5K_BYTES);
        for row in rows {
            let start = row * row_bytes + columns.start / Q5K_BLOCK * Q5K_BYTES;
            slice.extend_from_slice(&data.bytes()[start..start + k / Q5K_BLOCK * Q5K_BYTES]);
        }
        let weights = q5k_values(&slice)?;
        checked_outputs(
            layer.as_ref(),
            &weights,
            n,
            k,
            &mut rng,
            &device,
            &mut failures,
        )?;
    }
    assert!(
        failures.is_empty(),
        "{} mismatches, first {MAX_REPORTED_FAILURES}: {:#?}",
        failures.len(),
        &failures[..failures.len().min(MAX_REPORTED_FAILURES)]
    );
    Ok(())
}

#[test]
fn compact_q5k_storage_preserves_decode_and_wide_prefill_bits() -> Result<()> {
    const N: usize = 512;
    const K: usize = 5120;
    let device = device()?;
    let mut rng = Rng(0x1319_8a2e_0370_7344);
    let bytes = q5k_blocks(&mut rng, N * K / Q5K_BLOCK);
    let weight = GgufPackedWeight::new(GgufDType::Q5_K, vec![N, K], bytes.clone())?;
    let (_file, archive) = archive_of(&weight, &bytes)?;
    let policy = dsv41_policy().with_prefill(mistralrs_quant::GgufPrefillGemm::Tile);
    let resident = load_layer(&archive, NAME, policy.clone(), &device, single_shard())?;
    let compact = load_layer(
        &archive,
        NAME,
        policy.with_compact_memory(true),
        &device,
        single_shard(),
    )?;
    let original = resident.v100_gguf_plane().unwrap().memory();
    let reduced = compact.v100_gguf_plane().unwrap().memory();
    assert_eq!(original.host_plane_bytes, 0);
    assert_eq!(reduced.device_plane_bytes, 0);
    assert_eq!(original.device_plane_bytes, reduced.host_plane_bytes);
    assert_eq!(original.decode_copy_bytes, reduced.decode_copy_bytes);
    for tokens in (1..=MAX_TOKENS).chain([17, 96, 200]) {
        let x = Tensor::from_vec(activations(&mut rng, tokens, K, 0.05), (tokens, K), &device)?;
        let bits = |t: Tensor| -> Result<Vec<u32>> {
            Ok(column(&t)?.into_iter().map(f32::to_bits).collect())
        };
        assert_eq!(
            bits(resident.forward(&x)?)?,
            bits(compact.forward(&x)?)?,
            "rows={tokens}"
        );
        assert_eq!(
            bits(resident.v100_gguf_forward_partial(&x)?.unwrap())?,
            bits(compact.v100_gguf_forward_partial(&x)?.unwrap())?,
            "partial rows={tokens}"
        );
    }
    Ok(())
}
