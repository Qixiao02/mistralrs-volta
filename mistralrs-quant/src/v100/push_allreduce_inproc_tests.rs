//! Needs the four NVLink GPUs of one island visible as devices 0 to 3 and `--test-threads=1`; without them the GPU
//! tests return early.

use std::panic::AssertUnwindSafe;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use candle_core::cuda::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use candle_core::cuda::cudarc::driver::{CudaContext, CudaGraph, CudaStream};
use candle_core::{DType, Device, Result, Tensor, Var};
use half::f16;

use super::*;
use crate::distributed::{Comm, Id, InProcessPush, SumAllReduce};

const WORLD: usize = 4;
const WATCHDOG: Duration = Duration::from_secs(300);
const HIDDEN: usize = 4096;
const CHAIN_ROUNDS: usize = 48;
const GRAPH_REPLAYS: usize = 100;
const EXPECTED_MAX_BYTES: usize = 4 << 20;
const PROMPT_BATCH_BYTES: usize = 297 * HIDDEN * 2;
const ACCURACY_BYTES: [usize; 7] = [
    8 << 10,
    16 << 10,
    32 << 10,
    128 << 10,
    512 << 10,
    PROMPT_BATCH_BYTES,
    EXPECTED_MAX_BYTES,
];
const STRESS_BYTES: [usize; 8] = [16, 4112, 8192, 16384, 32768, 131072, 524288, 4096];
const LARGE_EPOCH_BYTES: [usize; 5] = [16, PROMPT_BATCH_BYTES, 4096, EXPECTED_MAX_BYTES, 8192];
const LARGE_EPOCH_CALLS: usize = 10;
const STRESS_CALLS: usize = 1200;
const STRESS_BATCH: usize = 40;
const STRESS_SLOW_PEER: Duration = Duration::from_micros(300);
const TEARDOWN_CALLS: usize = 200;
const TEARDOWN_STAGGER: Duration = Duration::from_millis(40);
const BENCH_WINDOWS: usize = 7;
const BENCH_REPLAYS: usize = 20;
const BENCH_ROWS: [usize; 2] = [1, 4];
const MIXED_CALLS: usize = 60;
const MIXED_CHILD: &str = "v100::push_allreduce_inproc::tests::mixed_world_child";
const MIXED_RANKS_ENV: &str = "PUSH_TEST_CHILD_RANKS";
const MIXED_ID_ENV: &str = "PUSH_TEST_NCCL_ID";
// Three f32 additions: one rounding each, relative to the magnitudes summed.
const ACCUMULATION_SLACK: f64 = 1.0 / (1u64 << 22) as f64;
const F16_MANTISSA_BITS: i32 = 10;
const F16_MIN_EXP: i32 = -14;
const SENTINEL_HALF_BITS: u16 = 0x7f7f;
const SENTINEL_WORD_BITS: u32 = 0x7f7f_7f7f;
const SENTINEL_WORD_ESCAPED_BITS: u32 = SENTINEL_WORD_BITS - 1;

struct Rank {
    rank: usize,
    device: Device,
    push: Arc<Comm>,
    nccl: Arc<Comm>,
    barrier: Arc<Barrier>,
}

impl Rank {
    fn push_sum(&self) -> PushSum<'_> {
        PushSum(&self.push)
    }

    fn nccl_sum(&self) -> SumAllReduce {
        SumAllReduce::new(&self.nccl)
    }

    fn public_sum(&self) -> SumAllReduce {
        SumAllReduce::new(&self.push)
    }
}

/// The in-process push alone: a payload it declines is an error rather than a quiet trip through NCCL.
struct PushSum<'a>(&'a Comm);

impl PushSum<'_> {
    fn sum_all_reduce(&self, x: &Tensor) -> Result<Tensor> {
        push_reduce(self.0, x)?
            .ok_or_else(|| candle_core::Error::msg("the payload fell back to NCCL"))
    }
}

fn push_reduce(comm: &Comm, x: &Tensor) -> Result<Option<Tensor>> {
    match comm {
        Comm::Nccl(nccl) => nccl.v100_in_process_all_reduce(x),
        _ => panic!("expected an NCCL communicator"),
    }
}

fn max_bytes() -> usize {
    unsafe { ffi::mistralrs_v100_push_inproc_max_bytes() as usize }
}

fn available() -> bool {
    let count = CudaContext::device_count().unwrap_or(0) as usize;
    if count < WORLD {
        eprintln!("SKIP: {WORLD} devices needed, {count} visible");
        return false;
    }
    let sm70 = (0..WORLD)
        .all(|ordinal| Device::new_cuda(ordinal).is_ok_and(|device| crate::v100::sm70(&device)));
    if !sm70 {
        eprintln!("SKIP: devices 0 to {} are not all SM70", WORLD - 1);
    }
    sm70
}

/// Aborts the process when dropped late: ranks that lost a peer spin in kernels forever.
fn watchdog() -> mpsc::Sender<()> {
    let (done, wait) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        if wait.recv_timeout(WATCHDOG) == Err(RecvTimeoutError::Timeout) {
            eprintln!("watchdog: ranks are stuck, aborting");
            std::process::abort();
        }
    });
    done
}

/// A failing rank would leave its peers spinning, so any failure aborts the process after printing it.
fn guarded<T>(rank: usize, body: impl FnOnce() -> Result<T>) -> T {
    match std::panic::catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            eprintln!("rank {rank} failed: {error:?}");
            std::process::abort();
        }
        Err(_) => {
            eprintln!("rank {rank} panicked");
            std::process::abort();
        }
    }
}

/// One thread per rank, each with its own device and two communicators over the same devices: one with the
/// in-process push all-reduce and one that is NCCL only. `None` when the machine cannot run it.
fn run_ranks<T: Send>(body: impl Fn(Rank) -> Result<T> + Sync) -> Option<Vec<T>> {
    if !available() {
        return None;
    }
    let _done = watchdog();
    let (id_push, id_nccl) = (Id::new(), Id::new());
    let barrier = Arc::new(Barrier::new(WORLD));
    let results = std::thread::scope(|scope| {
        let handles = (0..WORLD)
            .map(|rank| {
                let (body, barrier) = (&body, barrier.clone());
                scope.spawn(move || {
                    guarded(rank, || {
                        let device = Device::new_cuda(rank)?;
                        let push = Arc::new(Comm::from_device_in_process(
                            id_push,
                            &device,
                            rank,
                            WORLD,
                            InProcessPush::On,
                        )?);
                        let nccl = Arc::new(Comm::from_device_in_process(
                            id_nccl,
                            &device,
                            rank,
                            WORLD,
                            InProcessPush::Off,
                        )?);
                        let probe = Tensor::zeros((1, 8), DType::F16, &device)?;
                        assert!(
                            push_reduce(&push, &probe)?.is_some(),
                            "the in-process push all-reduce is not set up"
                        );
                        assert!(push_reduce(&nccl, &probe)?.is_none());
                        body(Rank {
                            rank,
                            device,
                            push,
                            nccl,
                            barrier,
                        })
                    })
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread"))
            .collect::<Vec<_>>()
    });
    Some(results)
}

fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Signed values over thirteen binades, so f16 rounding at different magnitudes is exercised.
fn random_value(tag: u64, rank: usize, i: usize) -> f64 {
    let h = mix(tag ^ ((rank as u64) << 48) ^ i as u64);
    let fraction = (mix(h) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
    fraction * 2f64.powi((h % 13) as i32 - 6)
}

/// Small integers, so every sum of four ranks is exact in f16.
fn exact_value(call: usize, rank: usize, i: usize) -> f64 {
    ((i * 31 + rank * 17 + call * 7) % 61) as f64 - 30.0
}

fn quantize(dtype: DType, value: f64) -> f64 {
    match dtype {
        DType::F16 => f16::from_f64(value).to_f64(),
        _ => value as f32 as f64,
    }
}

fn upload(values: &[f64], rows: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    let host = values.iter().map(|&v| v as f32).collect::<Vec<_>>();
    Tensor::from_vec(host, (rows, values.len() / rows), device)?.to_dtype(dtype)
}

fn download(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect())
}

fn ulp16(x: f64) -> f64 {
    let exponent = if x == 0.0 {
        F16_MIN_EXP
    } else {
        (x.abs().log2().floor() as i32).max(F16_MIN_EXP)
    };
    2f64.powi(exponent - F16_MANTISSA_BITS)
}

#[derive(Debug, Default)]
struct Errors {
    max_abs: f64,
    max_ulps: f64,
    max_over_magnitude: f64,
    total_abs: f64,
    violations: usize,
}

/// `exact` is the f64 sum of the quantized inputs and `magnitude` the sum of their absolute values; an element
/// violates when it is off by more than an f16 ulp (f32 slack for cancellation) or the f32 accumulation error.
fn measure(dtype: DType, got: &[f64], exact: &[f64], magnitude: &[f64]) -> Errors {
    let mut errors = Errors::default();
    for ((&got, &exact), &magnitude) in got.iter().zip(exact).zip(magnitude) {
        let error = (got - exact).abs();
        let ulp = match dtype {
            DType::F16 => ulp16(got.abs().max(exact.abs())),
            _ => 0.0,
        };
        let limit = ulp.max(ACCUMULATION_SLACK * magnitude);
        errors.max_abs = errors.max_abs.max(error);
        errors.max_ulps = errors.max_ulps.max(error / ulp16(exact));
        if magnitude > 0.0 {
            errors.max_over_magnitude = errors.max_over_magnitude.max(error / magnitude);
        }
        errors.total_abs += error;
        errors.violations += usize::from(error > limit);
    }
    errors
}

fn assert_exact(what: &str, got: &[f64], call: usize, expected: impl Fn(usize) -> f64) {
    for (i, &value) in got.iter().enumerate() {
        let want = expected(i);
        assert!(
            value == want,
            "{what} call {call} element {i}: got {value}, want {want}"
        );
    }
}

fn exact_sum(call: usize, i: usize) -> f64 {
    (0..WORLD).map(|rank| exact_value(call, rank, i)).sum()
}

fn exact_input(
    call: usize,
    rank: usize,
    n: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let values = (0..n)
        .map(|i| exact_value(call, rank, i))
        .collect::<Vec<_>>();
    upload(&values, 1, dtype, device)
}

#[test]
fn records_round_trip_every_status() {
    for (code, status) in Status::ALL.into_iter().enumerate() {
        assert_eq!(status as usize, code);
        let mut record = Record::new(status);
        record.cuda = -7;
        record.peer = 3;
        record.pid = 4242;
        record.nonce = u64::MAX - 5;
        record.buffer = 0x7f00_dead_beef;
        assert_eq!(Record::from_bytes(&record.to_bytes()).unwrap(), record);
    }
    assert!(Status::from_code(Status::ALL.len() as u8).is_err());
}

#[test]
fn refusals_name_the_rank_and_the_cuda_status() {
    let mut record = Record::new(Status::PeerMapFailed);
    record.cuda = 201;
    record.peer = 2;
    let text = record.describe(1);
    assert!(text.contains("rank 1") && text.contains("201") && text.contains("peer 2"));
    assert!(Record::new(Status::NoPeerAccess)
        .describe(3)
        .contains("rank 3"));
}

fn ready(pid: u32, nonce: u64) -> Record {
    let mut record = Record::new(Status::Ready);
    record.pid = pid;
    record.nonce = nonce;
    record
}

#[test]
fn ranks_decide_alike_from_the_gathered_records() {
    let all_ready = vec![ready(7, 9); WORLD];
    assert_eq!(refusal(&all_ready), None);

    let mut one_blocked = all_ready.clone();
    one_blocked[2] = Record::new(Status::NoPeerAccess);
    let blocked = refusal(&one_blocked).unwrap();
    assert!(!blocked.deliberate && blocked.text.starts_with("rank 2"));

    let off = vec![Record::new(Status::Off); WORLD];
    assert!(refusal(&off).unwrap().deliberate);

    let mut other_process = all_ready.clone();
    other_process[3] = ready(8, 9);
    assert!(refusal(&other_process)
        .unwrap()
        .text
        .contains("one process"));
    other_process[3] = ready(7, 10);
    assert!(refusal(&other_process).is_some());
}

extern "C" {
    fn mistralrs_v100_push_ar_max_bytes() -> i32;
    fn mistralrs_v100_push_ar_alloc(
        world: i32,
        buffer: *mut *mut c_void,
        handle: *mut c_void,
    ) -> i32;
    fn mistralrs_v100_push_ar_open(handle: *const c_void, buffer: *mut *mut c_void) -> i32;
    fn mistralrs_v100_push_ar_free(buffer: *mut c_void) -> i32;
}

#[test]
fn push_max_bytes_is_four_mib() {
    assert_eq!(max_bytes(), EXPECTED_MAX_BYTES);
    assert_eq!(
        unsafe { mistralrs_v100_push_ar_max_bytes() as usize },
        EXPECTED_MAX_BYTES
    );
}

#[test]
fn cuda_refuses_to_open_a_handle_this_process_exported() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    if !crate::v100::sm70(&device) {
        return;
    }
    device
        .as_cuda_device()
        .unwrap()
        .cuda_stream()
        .context()
        .bind_to_thread()
        .unwrap();
    let mut buffer = std::ptr::null_mut();
    let mut handle = [0u8; 64];
    assert_eq!(
        unsafe {
            mistralrs_v100_push_ar_alloc(WORLD as i32, &mut buffer, handle.as_mut_ptr().cast())
        },
        0
    );
    assert!(handle.iter().any(|&byte| byte != 0));
    let mut base = std::ptr::null_mut();
    let status = unsafe { mistralrs_v100_push_ar_open(handle.as_ptr().cast(), &mut base) };
    eprintln!("cudaIpcOpenMemHandle of this process's own handle: CUDA status {status}");
    assert_ne!(status, 0);
    unsafe { mistralrs_v100_push_ar_free(buffer) };
}

#[test]
fn setup_succeeds_on_every_rank_of_one_process() {
    let Some(ranks) = run_ranks(|rank| {
        let x = exact_input(0, rank.rank, HIDDEN, DType::F16, &rank.device)?;
        let y = push_reduce(&rank.push, &x)?.expect("in-process push");
        assert_exact("setup", &download(&y)?, 0, |i| exact_sum(0, i));
        assert!(push_reduce(&rank.nccl, &x)?.is_none());
        Ok(rank.rank)
    }) else {
        return;
    };
    assert_eq!(ranks, (0..WORLD).collect::<Vec<_>>());
    assert!(live_buffers().lock().unwrap().is_empty());
}

type Sums = Vec<(Vec<f64>, Vec<f64>)>;

fn accuracy_cases() -> Vec<(DType, usize)> {
    [DType::F16, DType::F32]
        .into_iter()
        .flat_map(|dtype| ACCURACY_BYTES.map(|bytes| (dtype, bytes)))
        .collect()
}

fn accuracy_inputs(dtype: DType, bytes: usize, rank: usize) -> Vec<f64> {
    let tag = (bytes as u64) << 8 | dtype.size_in_bytes() as u64;
    (0..bytes / dtype.size_in_bytes())
        .map(|i| quantize(dtype, random_value(tag, rank, i)))
        .collect()
}

#[test]
fn sums_match_the_f64_reference_and_agree_across_ranks() {
    let Some(per_rank) = run_ranks(|rank| {
        let mut sums: Sums = Vec::new();
        for (dtype, bytes) in accuracy_cases() {
            let values = accuracy_inputs(dtype, bytes, rank.rank);
            let x = upload(&values, 1, dtype, &rank.device)?;
            let push = rank.push_sum().sum_all_reduce(&x)?;
            let nccl = rank.nccl_sum().sum_all_reduce(&x)?;
            assert_eq!((push.dtype(), nccl.dtype()), (dtype, dtype));
            sums.push((download(&push)?, download(&nccl)?));
        }
        Ok(sums)
    }) else {
        return;
    };
    for (case, (dtype, bytes)) in accuracy_cases().into_iter().enumerate() {
        let inputs = (0..WORLD)
            .map(|rank| accuracy_inputs(dtype, bytes, rank))
            .collect::<Vec<_>>();
        let n = inputs[0].len();
        let exact = (0..n)
            .map(|i| inputs.iter().map(|v| v[i]).sum::<f64>())
            .collect::<Vec<_>>();
        let magnitude = (0..n)
            .map(|i| inputs.iter().map(|v| v[i].abs()).sum::<f64>())
            .collect::<Vec<_>>();
        let push = measure(dtype, &per_rank[0][case].0, &exact, &magnitude);
        let nccl = measure(dtype, &per_rank[0][case].1, &exact, &magnitude);
        let nccl_agrees = per_rank.iter().all(|r| r[case].1 == per_rank[0][case].1);
        eprintln!(
            "PUSHACC {dtype:?} bytes={bytes} push: {push:.3?} nccl: {nccl:.3?} nccl_ranks_agree={nccl_agrees}"
        );
        assert_eq!(push.violations, 0, "{dtype:?} {bytes} bytes: {push:?}");
        for r in &per_rank {
            assert!(
                r[case].0 == per_rank[0][case].0,
                "{dtype:?} {bytes} bytes: ranks differ"
            );
        }
        if dtype == DType::F16 {
            assert!(push.total_abs <= nccl.total_abs, "{bytes} bytes");
        }
    }
}

fn stress_dtype(call: usize) -> DType {
    if call % 3 == 1 {
        DType::F32
    } else {
        DType::F16
    }
}

fn stress_elems(call: usize) -> usize {
    let bytes = STRESS_BYTES[call % STRESS_BYTES.len()];
    bytes / stress_dtype(call).size_in_bytes()
}

#[test]
fn alternating_sizes_and_dtypes_keep_the_epochs_in_step() {
    let Some(_) = run_ranks(|rank| {
        let sum = rank.push_sum();
        let check = |call: usize, y: &Tensor| -> Result<()> {
            assert_eq!(y.dtype(), stress_dtype(call));
            assert_exact("sync", &download(y)?, call, |i| exact_sum(call, i));
            Ok(())
        };
        for call in 0..STRESS_CALLS / 2 {
            let x = exact_input(
                call,
                rank.rank,
                stress_elems(call),
                stress_dtype(call),
                &rank.device,
            )?;
            check(call, &sum.sum_all_reduce(&x)?)?;
        }
        for first in (STRESS_CALLS / 2..STRESS_CALLS).step_by(STRESS_BATCH) {
            let calls = first..(first + STRESS_BATCH).min(STRESS_CALLS);
            let inputs = calls
                .clone()
                .map(|call| {
                    exact_input(
                        call,
                        rank.rank,
                        stress_elems(call),
                        stress_dtype(call),
                        &rank.device,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let mut outputs = Vec::new();
            for (call, x) in calls.clone().zip(&inputs) {
                outputs.push(sum.sum_all_reduce(x)?);
                if call % 7 == rank.rank {
                    std::thread::sleep(STRESS_SLOW_PEER);
                }
            }
            for (call, y) in calls.zip(&outputs) {
                check(call, y)?;
            }
        }
        for step in 0..LARGE_EPOCH_CALLS {
            let call = STRESS_CALLS + step;
            let dtype = stress_dtype(call);
            let bytes = LARGE_EPOCH_BYTES[step % LARGE_EPOCH_BYTES.len()];
            let x = exact_input(
                call,
                rank.rank,
                bytes / dtype.size_in_bytes(),
                dtype,
                &rank.device,
            )?;
            let y = sum.sum_all_reduce(&x)?;
            assert_eq!(y.dtype(), dtype);
            assert_exact("large_sync", &download(&y)?, call, |i| exact_sum(call, i));
        }
        Ok(())
    }) else {
        return;
    };
}

#[test]
fn inputs_that_look_like_the_sentinel_neither_hang_nor_corrupt() {
    let Some(_) = run_ranks(|rank| {
        let sum = rank.push_sum();
        let n = 4096;
        let mut halves = (0..n)
            .map(|i| f16::from_f64(exact_value(0, rank.rank, i)))
            .collect::<Vec<_>>();
        if rank.rank == 1 {
            halves[3] = f16::from_bits(SENTINEL_HALF_BITS);
            halves[n - 1] = f16::from_bits(SENTINEL_HALF_BITS);
        }
        let y = sum.sum_all_reduce(&Tensor::from_vec(halves, (1, n), &rank.device)?)?;
        let got = download(&y)?;
        assert!(got[3].is_nan() && got[n - 1].is_nan());
        let others = got
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != 3 && i != n - 1);
        for (i, &value) in others {
            assert!(value == exact_sum(0, i), "f16 element {i}: {value}");
        }

        let mut words = (0..n)
            .map(|i| exact_value(1, rank.rank, i) as f32)
            .collect::<Vec<_>>();
        if rank.rank == 2 {
            words[5] = f32::from_bits(SENTINEL_WORD_BITS);
        }
        let y = sum.sum_all_reduce(&Tensor::from_vec(words, (1, n), &rank.device)?)?;
        let got = y.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got[5].to_bits(), SENTINEL_WORD_ESCAPED_BITS);
        for (i, &value) in got.iter().enumerate().filter(|&(i, _)| i != 5) {
            assert!(
                f64::from(value) == exact_sum(1, i),
                "f32 element {i}: {value}"
            );
        }
        Ok(())
    }) else {
        return;
    };
}

#[test]
fn unsupported_payloads_fall_back_to_nccl_and_casts_follow() {
    let Some(_) = run_ranks(|rank| {
        let sum = rank.public_sum();
        let values = |n: usize| {
            (0..n)
                .map(|i| exact_value(0, rank.rank, i))
                .collect::<Vec<_>>()
        };
        let expected = |i: usize| exact_sum(0, i);
        let cases = [
            (DType::BF16, 4096),
            (DType::F16, 4100),
            (DType::F32, 3),
            (DType::F16, max_bytes() / DType::F16.size_in_bytes() + 8),
        ];
        for (dtype, n) in cases {
            let x = upload(&values(n), 1, dtype, &rank.device)?;
            assert!(push_reduce(&rank.push, &x)?.is_none(), "{dtype:?} {n}");
            let y = sum.sum_all_reduce(&x)?;
            assert_eq!(y.dtype(), dtype);
            assert_exact(&format!("{dtype:?} {n}"), &download(&y)?, 0, expected);
        }
        let partial = upload(&values(4096), 1, DType::F32, &rank.device)?;
        let narrowed = sum.sum_all_reduce_to(&partial, DType::F16)?;
        assert_eq!(narrowed.dtype(), DType::F16);
        assert_exact("narrowed", &download(&narrowed)?, 0, expected);
        let widened = sum.sum_all_reduce_to(
            &upload(&values(4096), 1, DType::F16, &rank.device)?,
            DType::F32,
        )?;
        assert_eq!(widened.dtype(), DType::F32);
        assert_exact("widened", &download(&widened)?, 0, expected);
        Ok(())
    }) else {
        return;
    };
}

type Reduce<'a> = &'a dyn Fn(&Tensor) -> Result<Tensor>;

struct ChainGraph {
    input: Var,
    out: Tensor,
    graph: CudaGraph,
    stream: Arc<CudaStream>,
}

impl Drop for ChainGraph {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

/// `x = 0.25 * sum(x) + 0.5` repeated; with one rank's worth of data per rank the sums stay exact in f16.
fn chain(sum: Option<Reduce<'_>>, x: &Tensor) -> Result<Tensor> {
    let mut x = x.clone();
    for _ in 0..CHAIN_ROUNDS {
        if let Some(sum) = sum {
            x = sum(&x)?;
        }
        x = x.affine(0.25, 0.5)?;
    }
    Ok(x)
}

fn capture_chain(device: &Device, sum: Option<Reduce<'_>>, rows: usize) -> Result<ChainGraph> {
    let stream = device.as_cuda_device()?.cuda_stream();
    let context = stream.context();
    let input = Var::from_tensor(&Tensor::zeros((rows, HIDDEN), DType::F16, device)?)?;
    chain(sum, input.as_tensor())?;
    device.synchronize()?;
    let restore = context.is_event_tracking();
    if restore {
        unsafe { context.disable_event_tracking() };
    }
    let begun = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
    let out = begun
        .map_err(candle_core::Error::wrap)
        .and_then(|()| chain(sum, input.as_tensor()));
    let graph = stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
    if restore {
        unsafe { context.enable_event_tracking() };
    }
    let graph = graph
        .map_err(candle_core::Error::wrap)?
        .expect("the capture produced a graph");
    graph.upload().map_err(candle_core::Error::wrap)?;
    Ok(ChainGraph {
        input,
        out: out?,
        graph,
        stream,
    })
}

impl ChainGraph {
    fn replay(&self) -> Result<()> {
        self.graph.launch().map_err(candle_core::Error::wrap)
    }
}

#[test]
fn a_graph_of_48_chained_all_reduces_replays_exactly() {
    let Some(_) = run_ranks(|rank| {
        for rows in BENCH_ROWS {
            let sum = rank.push_sum();
            let reduce = |x: &Tensor| sum.sum_all_reduce(x);
            let captured = capture_chain(&rank.device, Some(&reduce), rows)?;
            for replay in 0..GRAPH_REPLAYS {
                let values = (0..rows * HIDDEN)
                    .map(|i| exact_value(replay, rank.rank, i))
                    .collect::<Vec<_>>();
                captured
                    .input
                    .set(&upload(&values, rows, DType::F16, &rank.device)?)?;
                captured.replay()?;
                let got = download(&captured.out)?;
                assert_exact(&format!("{rows} rows"), &got, replay, |i| {
                    0.25 * exact_sum(replay, i) + 0.5 * CHAIN_ROUNDS as f64
                });
            }
        }
        Ok(())
    }) else {
        return;
    };
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn replay_us(rank: &Rank, captured: &ChainGraph) -> Result<f64> {
    let mut windows = Vec::new();
    for window in 0..=BENCH_WINDOWS {
        rank.barrier.wait();
        let start = Instant::now();
        for _ in 0..BENCH_REPLAYS {
            captured.replay()?;
        }
        captured
            .stream
            .synchronize()
            .map_err(candle_core::Error::wrap)?;
        if window > 0 {
            windows.push(start.elapsed().as_secs_f64() * 1e6 / BENCH_REPLAYS as f64);
        }
    }
    Ok(median(windows))
}

#[test]
fn latency_of_a_graph_of_48_all_reduces_push_against_nccl() {
    let Some(per_rank) = run_ranks(|rank| {
        let mut rows_out = Vec::new();
        for rows in BENCH_ROWS {
            let (push, nccl) = (rank.push_sum(), rank.nccl_sum());
            let (push_fn, nccl_fn) = (
                |x: &Tensor| push.sum_all_reduce(x),
                |x: &Tensor| nccl.sum_all_reduce(x),
            );
            let floor = replay_us(&rank, &capture_chain(&rank.device, None, rows)?)?;
            let nccl_us = replay_us(&rank, &capture_chain(&rank.device, Some(&nccl_fn), rows)?)?;
            let push_us = replay_us(&rank, &capture_chain(&rank.device, Some(&push_fn), rows)?)?;
            rows_out.push((floor, nccl_us, push_us));
        }
        Ok(rows_out)
    }) else {
        return;
    };
    for (index, rows) in BENCH_ROWS.into_iter().enumerate() {
        let worst = |pick: fn(&(f64, f64, f64)) -> f64| {
            per_rank.iter().map(|r| pick(&r[index])).fold(0.0, f64::max)
        };
        let (floor, nccl, push) = (worst(|r| r.0), worst(|r| r.1), worst(|r| r.2));
        let per_ar = |total: f64| (total - floor) / CHAIN_ROUNDS as f64;
        eprintln!(
            "PUSHBENCH rows={rows} bytes={} graph_us: affine_only={floor:.1} nccl={nccl:.1} push={push:.1} \
             per_ar_us: nccl={:.2} push={:.2}",
            rows * HIDDEN * 2,
            per_ar(nccl),
            per_ar(push)
        );
    }
}

#[test]
fn ranks_may_drop_their_communicators_while_peers_are_still_running() {
    let Some(_) = run_ranks(|rank| {
        let n = 4096;
        let outputs = {
            let sum = rank.push_sum();
            (0..TEARDOWN_CALLS)
                .map(|call| {
                    let x = exact_input(call, rank.rank, n, DType::F16, &rank.device)?;
                    sum.sum_all_reduce(&x)
                })
                .collect::<Result<Vec<_>>>()?
        };
        std::thread::sleep(TEARDOWN_STAGGER * rank.rank as u32);
        let Rank {
            device, push, nccl, ..
        } = rank;
        drop((push, nccl));
        for (call, y) in outputs.iter().enumerate() {
            assert_exact("teardown", &download(y)?, call, |i| exact_sum(call, i));
        }
        device.synchronize()?;
        Ok(())
    }) else {
        return;
    };
    assert!(live_buffers().lock().unwrap().is_empty());
}

fn mixed_world_ranks(ranks: &[usize], id: Id) {
    let _done = watchdog();
    std::thread::scope(|scope| {
        for &rank in ranks {
            scope.spawn(move || {
                guarded(rank, || {
                    let device = Device::new_cuda(rank)?;
                    let comm = Arc::new(Comm::from_device_in_process(
                        id,
                        &device,
                        rank,
                        WORLD,
                        InProcessPush::On,
                    )?);
                    let probe = exact_input(0, rank, HIDDEN, DType::F16, &device)?;
                    assert!(push_reduce(&comm, &probe)?.is_none());
                    let sum = SumAllReduce::new(&comm);
                    for call in 0..MIXED_CALLS {
                        let (dtype, n) = (stress_dtype(call), stress_elems(call));
                        let y = sum.sum_all_reduce(&exact_input(call, rank, n, dtype, &device)?)?;
                        assert_exact("mixed", &download(&y)?, call, |i| exact_sum(call, i));
                    }
                    Ok(())
                })
            });
        }
    });
}

fn id_from_env(text: &str) -> Id {
    let internal = text
        .split(',')
        .map(|part| part.parse::<std::ffi::c_char>().expect("NCCL id byte"))
        .collect::<Vec<_>>();
    Id::uninit(internal.try_into().expect("NCCL id length"))
}

#[test]
#[ignore = "runs as the child process of ranks_in_two_processes_stay_on_nccl"]
fn mixed_world_child() {
    let (Ok(ranks), Ok(id)) = (std::env::var(MIXED_RANKS_ENV), std::env::var(MIXED_ID_ENV)) else {
        return;
    };
    let ranks = ranks
        .split(',')
        .map(|rank| rank.parse::<usize>().expect("rank"))
        .collect::<Vec<_>>();
    mixed_world_ranks(&ranks, id_from_env(&id));
}

#[test]
fn ranks_in_two_processes_stay_on_nccl() {
    if !available() {
        return;
    }
    let id = Id::new();
    let text = id
        .internal()
        .iter()
        .map(|byte| byte.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            MIXED_CHILD,
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(MIXED_RANKS_ENV, "2,3")
        .env(MIXED_ID_ENV, text)
        .spawn()
        .expect("child process");
    mixed_world_ranks(&[0, 1], id);
    let status = child.wait().expect("child exit");
    assert!(status.success(), "child process: {status}");
}
