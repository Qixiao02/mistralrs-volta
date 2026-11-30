//! GPU tests of the dense decode kernels on one SM70 device: row-exact f16 passes against the single-row passes of the
//! wrapped layer, the 8-bit kernels against their host references, captured replays, and a cold-L2 timing of every path.

use std::{sync::Arc, time::Instant};

use candle_core::{
    cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstreamCaptureMode},
    DType, Device, Result, Tensor,
};
use candle_nn::Linear;
use half::f16;
use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

use super::{
    policy::{
        DenseMode, DenseRole, ExactKernel, W8Kernel, EXACT_KERNELS, MAX_PASS_ROWS, TC_MIN_ROWS,
        W8_GROUP,
    },
    w8, wrap_with,
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    models::glm5_next::tuning::{DecodeRows, DenseW8},
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        CudaGraphMemoryPoolGuard,
    },
    v100::glm5_dense::DenseWeights,
};

const SEED: u64 = 0x6c6d_3564_656e_7365;
const WEIGHT_STD: f32 = 0.02;
// Dense projections of one tensor-parallel rank of four, rows x columns of the rank's weight.
const TP4_SHAPES: [(&str, usize, usize); 11] = [
    ("kda_in", 6416, 4096),
    ("kda_out", 4096, 2048),
    ("kda_low_rank", 2048, 128),
    ("mla_in", 2336, 4096),
    ("mla_query", 8192, 1536),
    ("mla_out", 4096, 4096),
    ("mlp_gate_up", 3072, 4096),
    ("mlp_down", 4096, 3072),
    ("shared_gate_up", 512, 4096),
    ("shared_down", 4096, 512),
    ("lm_head", 38_720, 4096),
];
// Rows that end inside a block, a width whose lanes carry unequal vector counts, and the narrow lane counts.
const ODD_SHAPES: [(&str, usize, usize); 4] = [
    ("odd_rows", 37, 64),
    ("uneven_lanes", 13, 552),
    ("one_lane", 5, 24),
    ("two_lanes", 3, 32),
];
// Shapes small enough for the host references; every width is a multiple of the 8-bit scale group.
const HOST_SHAPES: [(&str, usize, usize); 4] = [
    ("odd_rows", 37, 64),
    ("uneven_lanes", 13, 576),
    ("kda_low_rank", 2048, 128),
    ("shared_gate_up", 512, 4096),
];
const MLA_IN: (usize, usize) = (2336, 4096);
const MLA_IN_INDEX_ROWS: usize = 288;
const WRAPPED: (usize, usize) = (4096, 2048);
// Scales a group down to where its scale is the format's floor.
const TINY: f32 = 1e-3;
// 8-bit rows of Gaussian weights sit about 0.6% off the f16 rows in relative RMS.
const W8_REL_RMS: f32 = 1.5e-2;
const TC_F16_REL_RMS: f32 = 2e-3;
const TC_W8_REL_RMS: f32 = 3e-3;
const CHECK_ROWS: [usize; 10] = [1, 2, 3, 4, 5, 8, 9, 16, 32, MAX_PASS_ROWS];
const TC_CHECK_ROWS: [usize; 7] = [TC_MIN_ROWS, 5, 8, 9, 16, 32, MAX_PASS_ROWS];
const GRAPH_ROWS: [usize; 6] = [1, 4, 8, 16, 32, MAX_PASS_ROWS];
const BENCH_ROWS: [usize; 6] = [1, 2, 4, 8, 16, 32];
const BENCH_WARMUP: usize = 5;
const BENCH_REPLAYS: usize = 200;
const EVICT_HALVES: usize = 16 << 20;

const EXACT: DenseMode = DenseMode {
    rows: DecodeRows::Exact,
    w8: DenseW8::Off,
};
const FAST: DenseMode = DenseMode {
    rows: DecodeRows::Fast,
    w8: DenseW8::Off,
};
const FAST_HEAD: DenseMode = DenseMode {
    rows: DecodeRows::Fast,
    w8: DenseW8::Head,
};
const FAST_ALL: DenseMode = DenseMode {
    rows: DecodeRows::Fast,
    w8: DenseW8::All,
};

fn device() -> Result<Device> {
    mistralrs_quant::v100_set_enabled(true);
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    Ok(dev)
}

fn halves(std: f32, shape: (usize, usize), dev: &Device) -> Result<Tensor> {
    Tensor::randn(0f32, std, shape, dev)?.to_dtype(DType::F16)
}

fn bias_of(n: usize, dev: &Device) -> Result<Tensor> {
    Tensor::randn(0f32, 1f32, n, dev)?.to_dtype(DType::F16)
}

fn host(t: &Tensor) -> Result<Vec<f16>> {
    t.flatten_all()?.to_vec1::<f16>()
}

fn bits(t: &Tensor) -> Result<Vec<u16>> {
    Ok(host(t)?.into_iter().map(f16::to_bits).collect())
}

fn bits_of(values: Vec<f16>) -> Vec<u16> {
    values.into_iter().map(f16::to_bits).collect()
}

// The single-row pass production decode takes: the mistralrs-quant kernel.
fn single_row(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Vec<u16>> {
    let out = mistralrs_quant::v100_dense_gemv(x, w, bias)?.expect("the SM70 single-row GEMV");
    bits(&out)
}

fn dense(w: &Tensor, bias: Option<&Tensor>, w8_rows: usize) -> Result<DenseWeights> {
    Ok(DenseWeights::new(w, bias, w8_rows)?.expect("an SM70 device with the V100 paths on"))
}

fn layer(w: &Tensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)),
    )?))
}

fn exact(weights: &DenseWeights, x: &Tensor, kernel: ExactKernel) -> Result<Tensor> {
    Ok(weights.exact(x, kernel)?.expect("a decode pass"))
}

fn eight_bit(
    weights: &DenseWeights,
    x: &Tensor,
    kernel: W8Kernel,
    tail: ExactKernel,
) -> Result<Tensor> {
    Ok(weights
        .w8(x, kernel, tail)?
        .expect("a decode pass over 8-bit rows"))
}

fn rel_rms(got: &Tensor, want: &Tensor) -> Result<f32> {
    let got = got.to_dtype(DType::F32)?;
    let want = want.to_dtype(DType::F32)?;
    let err = (got - &want)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let ref_sq = want.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok((err / ref_sq.max(f32::MIN_POSITIVE)).sqrt())
}

// Every row of a pass of 1..=64 rows, on either row-exact kernel, with or without a bias, is the single-row pass.
#[test]
fn exact_rows_equal_single_row_passes() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in TP4_SHAPES.into_iter().chain(ODD_SHAPES) {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let x = halves(1.0, (MAX_PASS_ROWS, k), &dev)?;
        for bias in [None, Some(bias_of(n, &dev)?)] {
            let bias = bias.as_ref();
            let weights = dense(&w, bias, 0)?;
            let singles = (0..MAX_PASS_ROWS)
                .map(|t| single_row(&x.narrow(0, t, 1)?, &w, bias))
                .collect::<Result<Vec<_>>>()?;
            for kernel in EXACT_KERNELS {
                for rows in CHECK_ROWS {
                    let out = exact(&weights, &x.narrow(0, 0, rows)?, kernel)?;
                    assert_eq!(out.dims(), [rows, n]);
                    for (t, single) in singles.iter().enumerate().take(rows) {
                        assert!(
                            &bits(&out.narrow(0, t, 1)?)? == single,
                            "{name} {n}x{k} {kernel:?} bias={} rows={rows}: row {t} differs from its single-row pass",
                            bias.is_some()
                        );
                    }
                }
            }
        }
        println!(
            "glm5 dense exact {name} {n}x{k}: rows up to {MAX_PASS_ROWS} on both kernels equal their single-row passes bit for bit"
        );
    }
    Ok(())
}

// The host reference states the arithmetic the exact kernels repeat; the production kernel must follow it.
#[test]
fn the_single_row_kernel_matches_its_host_reference() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in ODD_SHAPES.into_iter().chain(HOST_SHAPES) {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let x = halves(1.0, (1, k), &dev)?;
        let bias = bias_of(n, &dev)?;
        let (wh, xh, bh) = (host(&w)?, host(&x)?, host(&bias)?);
        for with_bias in [false, true] {
            let want = bits_of(w8::gemv_f16(&xh, &wh, with_bias.then_some(bh.as_slice())));
            assert!(
                single_row(&x, &w, with_bias.then_some(&bias))? == want,
                "{name} {n}x{k} bias={with_bias}: the single-row kernel differs from the host reference"
            );
        }
    }
    Ok(())
}

// One row and prefill-sized passes are the wrapped layer's; 2..=8 rows in any layout equal single-row passes.
#[test]
fn the_wrapper_keeps_one_row_and_prefill_and_makes_decode_rows_exact() -> Result<()> {
    let dev = device()?;
    let (n, k) = WRAPPED;
    let w = halves(WEIGHT_STD, (n, k), &dev)?;
    let inner = layer(&w)?;
    assert!(Arc::ptr_eq(
        &inner,
        &wrap_with(inner.clone(), DenseRole::KdaOut, FAST)?
    ));
    let wrapped = wrap_with(inner.clone(), DenseRole::KdaOut, EXACT)?;
    assert!(!Arc::ptr_eq(&inner, &wrapped));
    assert_eq!(wrapped.dtype_and_device().0, DType::F16);
    let (kept, _) = wrapped.unquant_weight_bias().expect("the f16 weights");
    assert!(bits(&kept)? == bits(&w)?);

    let x = halves(1.0, (MAX_PASS_ROWS + 1, k), &dev)?;
    let singles = (0..=MAX_PASS_ROWS)
        .map(|t| bits(&inner.forward(&x.narrow(0, t, 1)?)?))
        .collect::<Result<Vec<_>>>()?;
    assert!(bits(&wrapped.forward(&x.narrow(0, 0, 1)?)?)? == singles[0]);
    for &rows in &CHECK_ROWS[1..] {
        let xs = x.narrow(0, 0, rows)?;
        for shape in [vec![rows, k], vec![1, rows, k], vec![rows, 1, k]] {
            let out = wrapped.forward(&xs.reshape(shape.clone())?)?;
            let mut dims = shape;
            *dims.last_mut().expect("rank >= 1") = n;
            assert_eq!(out.dims(), dims);
            let out = out.reshape((rows, n))?;
            for (t, single) in singles.iter().enumerate().take(rows) {
                assert!(
                    &bits(&out.narrow(0, t, 1)?)? == single,
                    "{dims:?}: row {t} differs from its single-row pass"
                );
            }
        }
    }
    assert!(bits(&wrapped.forward(&x)?)? == bits(&inner.forward(&x)?)?);
    Ok(())
}

#[test]
fn the_quantizer_matches_its_host_reference() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in HOST_SHAPES {
        let mut wh = host(&halves(WEIGHT_STD, (n, k), &dev)?)?;
        wh[..W8_GROUP].fill(f16::ZERO);
        for v in &mut wh[W8_GROUP..2 * W8_GROUP] {
            *v = f16::from_f32(v.to_f32() * TINY);
        }
        let w = Tensor::from_vec(wh.clone(), (n, k), &dev)?;
        let weights = dense(&w, None, n)?;
        assert_eq!(weights.w8_rows(), n);
        assert_eq!(weights.w8_bytes(), super::policy::w8_bytes(n, k));
        let (q, scales) = weights.w8_host()?.expect("8-bit rows");
        let want = w8::quantize(&wh, k);
        assert!(q == want.q, "{name} {n}x{k}: 8-bit values differ");
        assert!(
            bits_of(scales) == bits_of(want.scales),
            "{name} {n}x{k}: scales differ"
        );
    }
    Ok(())
}

// Each row of a pass over 8-bit GEMV weights is the host reference of that row, bit for bit.
#[test]
fn eight_bit_rows_match_the_host_reference() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in HOST_SHAPES {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let x = halves(1.0, (MAX_PASS_ROWS, k), &dev)?;
        let bias = bias_of(n, &dev)?;
        let rows8 = w8::quantize(&host(&w)?, k);
        let (xh, bh) = (host(&x)?, host(&bias)?);
        for with_bias in [false, true] {
            let weights = dense(&w, with_bias.then_some(&bias), n)?;
            let want: Vec<Vec<u16>> = xh
                .chunks_exact(k)
                .map(|row| bits_of(w8::gemv_w8(row, &rows8, with_bias.then_some(bh.as_slice()))))
                .collect();
            for rows in CHECK_ROWS {
                let out = eight_bit(
                    &weights,
                    &x.narrow(0, 0, rows)?,
                    W8Kernel::Gemv,
                    ExactKernel::Lanes,
                )?;
                assert_eq!(out.dims(), [rows, n]);
                for (t, reference) in want.iter().enumerate().take(rows) {
                    assert!(
                        &bits(&out.narrow(0, t, 1)?)? == reference,
                        "{name} {n}x{k} bias={with_bias} rows={rows}: row {t} differs from the host reference"
                    );
                }
            }
        }
    }
    Ok(())
}

// On the model's shapes: GEMV rows equal single-row passes, and both W8 GEMV and TC kernels track f16 and each other.
#[test]
fn eight_bit_rows_equal_single_row_passes_and_track_the_f16_rows() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in TP4_SHAPES {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let x = halves(1.0, (MAX_PASS_ROWS, k), &dev)?;
        let weights = dense(&w, None, n)?;
        let singles = (0..MAX_PASS_ROWS)
            .map(|t| {
                bits(&eight_bit(
                    &weights,
                    &x.narrow(0, t, 1)?,
                    W8Kernel::Gemv,
                    ExactKernel::Lanes,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        for &rows in &CHECK_ROWS[1..] {
            let out = eight_bit(
                &weights,
                &x.narrow(0, 0, rows)?,
                W8Kernel::Gemv,
                ExactKernel::for_rows(rows),
            )?;
            for (t, single) in singles.iter().enumerate().take(rows) {
                assert!(
                    &bits(&out.narrow(0, t, 1)?)? == single,
                    "{name} {n}x{k} rows={rows}: 8-bit row {t} differs from its single-row pass"
                );
            }
        }
        let want = exact(&weights, &x, ExactKernel::Tiled)?;
        let got = eight_bit(&weights, &x, W8Kernel::Gemv, ExactKernel::Tiled)?;
        let rel = rel_rms(&got, &want)?;
        println!(
            "glm5 dense 8-bit {name} {n}x{k}: relative RMS distance from the f16 rows {rel:.3e}"
        );
        assert!(rel < W8_REL_RMS, "{name} {n}x{k}: {rel}");
        for rows in TC_CHECK_ROWS {
            let xs = x.narrow(0, 0, rows)?;
            let want_f16 = exact(&weights, &xs, ExactKernel::Tiled)?;
            let got_f16_tc = exact(&weights, &xs, ExactKernel::TensorCore)?;
            let f16_tc_rel = rel_rms(&got_f16_tc, &want_f16)?;
            assert!(
                f16_tc_rel < TC_F16_REL_RMS,
                "{name} {n}x{k} rows={rows} f16 TC rel_rms {f16_tc_rel}"
            );
            let want_w8 = eight_bit(&weights, &xs, W8Kernel::Gemv, ExactKernel::Tiled)?;
            let got_w8_tc =
                eight_bit(&weights, &xs, W8Kernel::TensorCore, ExactKernel::TensorCore)?;
            let w8_tc_rel = rel_rms(&got_w8_tc, &want_w8)?;
            let w8_f16_rel = rel_rms(&got_w8_tc, &want_f16)?;
            assert!(
                w8_tc_rel < TC_W8_REL_RMS,
                "{name} {n}x{k} rows={rows} w8 TC vs GEMV rel_rms {w8_tc_rel}"
            );
            assert!(
                w8_f16_rel < W8_REL_RMS,
                "{name} {n}x{k} rows={rows} w8 TC vs f16 rel_rms {w8_f16_rel}"
            );
        }
    }
    Ok(())
}

// Tensor-core f16 and W8 kernels with bias and odd output row counts match the row-exact references.
#[test]
fn tensor_core_kernels_support_bias_and_all_dense_sites() -> Result<()> {
    let dev = device()?;
    for (name, n, k) in HOST_SHAPES {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let bias = bias_of(n, &dev)?;
        let x = halves(1.0, (MAX_PASS_ROWS, k), &dev)?;
        let weights = dense(&w, Some(&bias), n)?;
        for rows in TC_CHECK_ROWS {
            let xs = x.narrow(0, 0, rows)?;
            let f16_ref = exact(&weights, &xs, ExactKernel::Tiled)?;
            let f16_tc = exact(&weights, &xs, ExactKernel::TensorCore)?;
            assert!(
                rel_rms(&f16_tc, &f16_ref)? < TC_F16_REL_RMS,
                "{name} {n}x{k} rows={rows}: f16 TC with bias"
            );
            let w8_ref = eight_bit(&weights, &xs, W8Kernel::Gemv, ExactKernel::Tiled)?;
            let w8_tc = eight_bit(&weights, &xs, W8Kernel::TensorCore, ExactKernel::TensorCore)?;
            assert!(
                rel_rms(&w8_tc, &w8_ref)? < TC_W8_REL_RMS,
                "{name} {n}x{k} rows={rows}: w8 TC with bias"
            );
        }
    }
    let roles = [
        (DenseRole::KdaIn, 6416, 4096),
        (DenseRole::KdaOut, 4096, 2048),
        (DenseRole::MlaIn { index_rows: 288 }, 2336, 4096),
        (DenseRole::MlaQuery { index_rows: 4096 }, 8192, 1536),
        (DenseRole::MlaOut, 4096, 4096),
        (DenseRole::Mlp, 3072, 4096),
        (DenseRole::LmHead, 38_720, 4096),
    ];
    for (role, n, k) in roles {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let inner = layer(&w)?;
        let wrapped = wrap_with(inner.clone(), role, FAST_ALL)?;
        assert!(!Arc::ptr_eq(&inner, &wrapped), "{role:?}");
        for rows in [1, 8, 16, 32] {
            let x = halves(1.0, (rows, k), &dev)?;
            let got = wrapped.forward(&x)?;
            let want = inner.forward(&x)?;
            assert!(
                rel_rms(&got, &want)? < W8_REL_RMS,
                "{role:?} rows={rows}: FAST_ALL rel_rms"
            );
        }
    }
    Ok(())
}

// A projection with f16 index rows behind its 8-bit rows: the 8-bit columns are those of an all-8-bit projection, the
// f16 columns the single-row passes of the wrapped layer (or TC f16 on TensorCore tail).
#[test]
fn rows_kept_f16_behind_8_bit_rows_stay_exact() -> Result<()> {
    let dev = device()?;
    let (n, k) = MLA_IN;
    let head = n - MLA_IN_INDEX_ROWS;
    let w = halves(WEIGHT_STD, (n, k), &dev)?;
    let x = halves(1.0, (MAX_PASS_ROWS, k), &dev)?;
    let split = dense(&w, None, head)?;
    let all = dense(&w, None, n)?;
    assert_eq!(split.w8_rows(), head);
    let singles = (0..MAX_PASS_ROWS)
        .map(|t| single_row(&x.narrow(0, t, 1)?, &w, None))
        .collect::<Result<Vec<_>>>()?;
    for rows in GRAPH_ROWS {
        let xs = x.narrow(0, 0, rows)?;
        for tail in EXACT_KERNELS {
            let out = eight_bit(&split, &xs, W8Kernel::Gemv, tail)?;
            let reference = eight_bit(&all, &xs, W8Kernel::Gemv, tail)?;
            assert!(
                bits(&out.narrow(1, 0, head)?)? == bits(&reference.narrow(1, 0, head)?)?,
                "rows={rows} {tail:?}: the 8-bit columns differ"
            );
            for (t, single) in singles.iter().enumerate().take(rows) {
                let kept = out.narrow(0, t, 1)?.narrow(1, head, MLA_IN_INDEX_ROWS)?;
                assert!(
                    bits(&kept)? == single[head..],
                    "rows={rows} {tail:?}: f16 columns of row {t} differ from the single-row pass"
                );
            }
        }
        if rows >= TC_MIN_ROWS {
            let out_tc = eight_bit(&split, &xs, W8Kernel::TensorCore, ExactKernel::TensorCore)?;
            let ref_tc = eight_bit(&all, &xs, W8Kernel::TensorCore, ExactKernel::TensorCore)?;
            assert!(
                bits(&out_tc.narrow(1, 0, head)?)? == bits(&ref_tc.narrow(1, 0, head)?)?,
                "rows={rows} TC: the 8-bit columns differ"
            );
            let want_tail =
                exact(&split, &xs, ExactKernel::TensorCore)?.narrow(1, head, MLA_IN_INDEX_ROWS)?;
            assert!(
                bits(&out_tc.narrow(1, head, MLA_IN_INDEX_ROWS)?)? == bits(&want_tail)?,
                "rows={rows} TC: f16 tail columns differ from TC exact"
            );
        }
    }
    Ok(())
}

#[test]
fn the_wrapper_reads_8_bit_rows_only_where_the_policy_names_the_role() -> Result<()> {
    let dev = device()?;
    let (n, k) = WRAPPED;
    let w = halves(WEIGHT_STD, (n, k), &dev)?;
    let inner = layer(&w)?;
    assert!(Arc::ptr_eq(
        &inner,
        &wrap_with(inner.clone(), DenseRole::KdaOut, FAST_HEAD)?
    ));
    let head = wrap_with(inner.clone(), DenseRole::LmHead, FAST_HEAD)?;
    assert!(!Arc::ptr_eq(&inner, &head));
    let weights = dense(&w, None, n)?;
    let x = halves(1.0, (MAX_PASS_ROWS + 1, k), &dev)?;
    for rows in CHECK_ROWS {
        let xs = x.narrow(0, 0, rows)?;
        let w8_k = W8Kernel::for_mode(DecodeRows::Fast, rows);
        let tail_k = ExactKernel::for_mode(DecodeRows::Fast, rows);
        let want = eight_bit(&weights, &xs, w8_k, tail_k)?;
        assert!(
            bits(&head.forward(&xs)?)? == bits(&want)?,
            "rows={rows}: the wrapper is not on the 8-bit rows"
        );
    }
    assert!(bits(&head.forward(&x)?)? == bits(&inner.forward(&x)?)?);
    Ok(())
}

struct TestGraph {
    handle: CudaGraphHandle,
    _pool: CudaGraphMemoryPoolGuard,
}

impl TestGraph {
    fn launch(&self) -> Result<()> {
        self.handle.launch()
    }
}

// Captures `f` into a graph and runs it once; returns the graph and what `f` returned (buffers replays rewrite).
fn capture<T>(dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<(TestGraph, T)> {
    let cuda = dev.as_cuda_device()?;
    dev.synchronize()?;
    let stream = cuda.cuda_stream();
    let pool = prepare_cuda_graph_memory_pool(&stream)?;
    let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
    let restore = disable_event_tracking_for_capture(&stream);
    let _htod = cuda.enable_cuda_graph_htod_cache();
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        .map_err(candle_core::Error::wrap)?;
    let out = f();
    let handle = if out.is_ok() {
        CudaGraphHandle::end_capture(&stream)
    } else {
        end_cuda_capture_discard(&stream);
        Ok(None)
    };
    restore_event_tracking_after_capture(&stream, restore);
    let out = out?;
    let handle =
        handle?.ok_or_else(|| candle_core::Error::Msg("the capture produced no graph".into()))?;
    drop(scope);
    handle.upload()?;
    handle.launch()?;
    dev.synchronize()?;
    Ok((
        TestGraph {
            handle,
            _pool: pool,
        },
        out,
    ))
}

fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
    assert!(dst.dims() == src.dims() && dst.dtype() == src.dtype() && src.is_contiguous());
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    // Safety: both contiguous buffers outlive this stream-ordered copy, the caller synchronizes before reuse.
    unsafe {
        memcpy_dtod_async(
            dev_ptr(dst)?,
            dev_ptr(src)?,
            dst.elem_count() * dst.dtype().size_in_bytes(),
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

// A captured pass replays on activations written into its input buffer, as a decode graph does every step.
#[test]
fn captured_passes_replay_on_new_activations() -> Result<()> {
    let dev = device()?;
    let (n, k) = WRAPPED;
    let w = halves(WEIGHT_STD, (n, k), &dev)?;
    let weights = dense(&w, None, n)?;
    for rows in GRAPH_ROWS {
        let exact_k = ExactKernel::for_mode(DecodeRows::Fast, rows);
        let w8_k = W8Kernel::for_mode(DecodeRows::Fast, rows);
        let x = halves(1.0, (rows, k), &dev)?;
        let (graph, (exact_out, w8_out)) = capture(&dev, || {
            Ok((
                exact(&weights, &x, exact_k)?,
                eight_bit(&weights, &x, w8_k, exact_k)?,
            ))
        })?;
        let next = halves(1.0, (rows, k), &dev)?;
        let want_exact = bits(&exact(&weights, &next, exact_k)?)?;
        let want_w8 = bits(&eight_bit(&weights, &next, w8_k, exact_k)?)?;
        overwrite(&x, &next)?;
        graph.launch()?;
        dev.synchronize()?;
        assert!(
            bits(&exact_out)? == want_exact,
            "rows={rows}: the exact replay differs"
        );
        assert!(
            bits(&w8_out)? == want_w8,
            "rows={rows}: the 8-bit replay differs"
        );
    }
    Ok(())
}

fn time_us(dev: &Device, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..BENCH_WARMUP {
        f()?;
    }
    dev.synchronize()?;
    let started = Instant::now();
    for _ in 0..iters {
        f()?;
    }
    dev.synchronize()?;
    Ok(started.elapsed().as_secs_f64() * 1e6 / iters as f64)
}

// Microseconds per replay of the graph captured from `f`, each after `flush` (cold L2), minus the flush alone.
fn graph_us<T>(
    dev: &Device,
    flush: &TestGraph,
    flush_us: f64,
    f: impl FnOnce() -> Result<T>,
) -> Result<f64> {
    let (graph, _) = capture(dev, f)?;
    let us = time_us(dev, BENCH_REPLAYS, || {
        flush.launch()?;
        graph.launch()
    })?;
    Ok(us - flush_us)
}

// Cold-L2 replay time of one projection per path: the wrapped layer (the single-row kernel at one row, the
// tensor-core kernel at more), both exact kernels and the 8-bit kernel.
#[test]
#[ignore]
fn glm5_dense_gemv_bench() -> Result<()> {
    let dev = device()?;
    let evict = Tensor::zeros(EVICT_HALVES, DType::F16, &dev)?;
    let (flush, _) = capture(&dev, || evict.affine(1.0, 1.0))?;
    let flush_us = time_us(&dev, BENCH_REPLAYS, || flush.launch())?;
    println!("glm5 dense bench: L2 flush {flush_us:.1} us, subtracted");
    for (name, n, k) in TP4_SHAPES {
        let w = halves(WEIGHT_STD, (n, k), &dev)?;
        let weights = dense(&w, None, n)?;
        let inner = layer(&w)?;
        for rows in BENCH_ROWS {
            let x = halves(1.0, (rows, k), &dev)?;
            let wrapped = graph_us(&dev, &flush, flush_us, || inner.forward(&x))?;
            let lanes = graph_us(&dev, &flush, flush_us, || {
                exact(&weights, &x, ExactKernel::Lanes)
            })?;
            let tiled = graph_us(&dev, &flush, flush_us, || {
                exact(&weights, &x, ExactKernel::Tiled)
            })?;
            let tc_f16 = graph_us(&dev, &flush, flush_us, || {
                exact(&weights, &x, ExactKernel::for_mode(DecodeRows::Fast, rows))
            })?;
            let eight = graph_us(&dev, &flush, flush_us, || {
                eight_bit(
                    &weights,
                    &x,
                    W8Kernel::for_mode(DecodeRows::Fast, rows),
                    ExactKernel::for_mode(DecodeRows::Fast, rows),
                )
            })?;
            println!(
                "glm5 dense bench {name} {n}x{k} rows={rows}: wrapped layer {wrapped:.1} us, exact lanes {lanes:.1}, exact tiled {tiled:.1}, f16 fast {tc_f16:.1}, 8-bit {eight:.1}"
            );
        }
    }
    Ok(())
}
