//! Times the attention sublayer of one real layer: a context is prefilled through the layers the target needs, then decode steps
//! run with every layer's forward bracketed by CUDA events. Environment: `DSV41_TEST_ATTN_BENCH=LAYER:CONTEXT:STEPS[:ROWS]`.
//! With `DSV41_TEST_BENCH_GRAPH=1` the target decode is captured into a CUDA graph after its sources run eagerly, then replayed
//! without host launch gaps.

use std::str::FromStr;

use anyhow::{bail, Context, Result};
use mistralrs_quant::Id;

use super::RunConfig;
use crate::models::deepseek41::config::{Deepseek41Config, SegmentSpec};

/// When set, `cudaProfilerStart` and `cudaProfilerStop` bracket the decode steps, for `nsys profile -c cudaProfilerApi`.
#[cfg(feature = "v100")]
const PROFILE_ENV: &str = "DSV41_TEST_BENCH_PROFILE";
#[cfg(feature = "v100")]
const GRAPH_ENV: &str = "DSV41_TEST_BENCH_GRAPH";
const PREFILL_CHUNK: usize = 2048;
const WARMUP_STEPS: usize = 8;
const GRAPH_WARMUP_REPLAYS: usize = 20;
#[cfg(feature = "v100")]
const GRAPH_WARMUP_DURATION: std::time::Duration = std::time::Duration::from_millis(200);
#[cfg(feature = "v100")]
const CACHE_EVICT_BYTES: usize = 64 * 1024 * 1024;
const INPUT_SCALE: f32 = 1.7;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum BenchCache {
    #[default]
    Warm,
    Cold,
}

impl FromStr for BenchCache {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "warm" => Ok(Self::Warm),
            "cold" => Ok(Self::Cold),
            other => bail!("invalid benchmark cache policy {other:?}"),
        }
    }
}

impl BenchCache {
    fn name(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Cold => "cold",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BenchSpec {
    layer: usize,
    context: usize,
    steps: usize,
    rows: usize,
}

impl FromStr for BenchSpec {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        let parts: Vec<usize> = value
            .split(':')
            .map(|part| {
                part.trim()
                    .parse()
                    .with_context(|| format!("`{part}` in `{value}`"))
            })
            .collect::<Result<_>>()?;
        match parts[..] {
            [layer, context, steps] => Ok(Self {
                layer,
                context,
                steps,
                rows: 1,
            }),
            [layer, context, steps, rows] if rows > 0 => Ok(Self {
                layer,
                context,
                steps,
                rows,
            }),
            _ => bail!("`{value}` is not LAYER:CONTEXT:STEPS[:ROWS]"),
        }
    }
}

impl BenchSpec {
    /// The layers whose attention must run for the target's state to exist: its KV source, the candidate source it reads,
    /// and itself.
    fn layers(&self, config: &Deepseek41Config) -> Result<Vec<usize>> {
        let plans = config.layer_plans()?;
        let plan = plans
            .get(self.layer)
            .with_context(|| format!("no layer {}", self.layer))?;
        let mut layers: Vec<usize> = plan
            .kv_source
            .into_iter()
            .chain(
                config
                    .candidate_source_layer
                    .filter(|_| plan.uses_candidates),
            )
            .chain([self.layer])
            .collect();
        layers.sort_unstable();
        layers.dedup();
        Ok(layers)
    }

    pub(super) fn segment(&self, config: &Deepseek41Config) -> Result<SegmentSpec> {
        let layers = self.layers(config)?;
        Ok(SegmentSpec {
            layer_start: layers[0],
            layer_end: self.layer + 1,
            has_embed: false,
            has_head: false,
        })
    }
}

struct Lcg(u64);

impl Lcg {
    fn rows(&mut self, rows: usize, width: usize) -> Vec<f32> {
        (0..rows * width)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * INPUT_SCALE
            })
            .collect()
    }
}

#[cfg(not(feature = "v100"))]
pub(super) fn run(_rank: usize, _run: &RunConfig, _spec: &BenchSpec, _id: Id) -> Result<()> {
    bail!("the attention benchmark needs the v100 feature")
}

#[cfg(feature = "v100")]
pub(super) fn run(rank: usize, run: &RunConfig, spec: &BenchSpec, id: Id) -> Result<()> {
    use std::time::Instant;

    use anyhow::ensure;
    use candle_core::{
        cuda_backend::cudarc::driver::{profiler_start, profiler_stop, sys::CUevent_flags},
        Tensor,
    };

    use super::{load_model, Loaded, TestDevice, CACHE_HEADROOM};
    use crate::models::deepseek41::state::Frame;

    ensure!(run.device == TestDevice::Cuda, "the benchmark times a GPU");
    let Loaded {
        device,
        config,
        model,
        ..
    } = load_model(rank, run, id, |config| {
        spec.segment(config).expect("the benchmark layer")
    })?;
    let _metadata = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
    let profiled = std::env::var_os(PROFILE_ENV).is_some();
    let graph_mode = std::env::var_os(GRAPH_ENV).is_some();
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    if profiled && rank != 0 {
        // one rank under the profiler: the others only had to join the group
        serde_json::to_writer(
            std::fs::File::create(dir.join("report.json"))?,
            &serde_json::json!({ "rank": rank, "bench": [] }),
        )?;
        return Ok(());
    }
    let layers = spec.layers(&config)?;
    let positions = spec.context + (WARMUP_STEPS + spec.steps) * spec.rows;
    let mut state = model.new_state(positions + CACHE_HEADROOM)?;
    let mut rng = Lcg(SEED);
    let width = config.hidden_size;
    let input = |rng: &mut Lcg, rows: usize| {
        Tensor::from_vec(rng.rows(rows, width), (rows, width), &device)
    };

    let stream = device.as_cuda_device()?.cuda_stream();
    let eviction = cache_eviction(run.bench_cache, &device)?;
    let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let mut at = 0;
    let mut chunk_spans = Vec::new();
    while at < spec.context {
        let len = PREFILL_CHUNK.min(spec.context - at);
        let x = input(&mut rng, len)?;
        let mut frame = Frame::default();
        for &layer in &layers {
            let begin = stream.record_event(flags)?;
            model
                .block(layer)?
                .attn
                .forward(&x, at, &mut frame, &mut state)
                .with_context(|| {
                    format!("attention prefill layer {layer}, start {at}, rows {len}")
                })?;
            chunk_spans.push((layer, at, len, begin, stream.record_event(flags)?));
        }
        at += len;
    }
    device.synchronize()?;
    // the first chunk pays for kernel loading and cold caches
    for (layer, first, len, begin, end) in chunk_spans.iter().filter(|span| span.1 > 0) {
        eprintln!(
            "DSV41 attn-prefill rank {rank} layer {layer} rows {len} positions {first}..{}: gpu span {:.0} us",
            first + len,
            f64::from(begin.elapsed_ms(end)?) * 1e3
        );
    }

    let mut spans: Vec<Vec<_>> = layers.iter().map(|_| Vec::new()).collect();
    let mut launch_us: Vec<Vec<f64>> = layers.iter().map(|_| Vec::new()).collect();
    for step in 0..WARMUP_STEPS + spec.steps {
        if profiled && !graph_mode && step == WARMUP_STEPS {
            device.synchronize()?;
            profiler_start()?;
        }
        let x = input(&mut rng, spec.rows)?;
        let mut frame = Frame::default();
        for (index, &layer) in layers.iter().enumerate() {
            let _evicted = evict_cache(eviction.as_ref())?;
            let begin = stream.record_event(flags)?;
            let started = Instant::now();
            model
                .block(layer)?
                .attn
                .forward(&x, at, &mut frame, &mut state)
                .with_context(|| {
                    format!(
                        "attention decode layer {layer}, start {at}, rows {}",
                        spec.rows
                    )
                })?;
            let launched = started.elapsed();
            let end = stream.record_event(flags)?;
            if step >= WARMUP_STEPS {
                spans[index].push((begin, end));
                launch_us[index].push(launched.as_secs_f64() * 1e6);
            }
        }
        at += spec.rows;
    }
    device.synchronize()?;
    if profiled && !graph_mode {
        profiler_stop()?;
    }
    let graph_spans = if graph_mode {
        graph_replay_spans(
            &model,
            GraphBench {
                layers: &layers,
                spec,
                state: &mut state,
                at,
                input: &mut |rows| input(&mut rng, rows),
                profiled,
                cache: run.bench_cache,
            },
        )
        .context("attention graph replay timing")?
    } else {
        Vec::new()
    };

    let mut report = Vec::new();
    for (index, &layer) in layers.iter().enumerate() {
        let mut gpu: Vec<f64> = spans[index]
            .iter()
            .map(|(begin, end)| Ok(f64::from(begin.elapsed_ms(end)?) * 1e3))
            .collect::<Result<_>>()?;
        let host = &mut launch_us[index];
        gpu.sort_by(f64::total_cmp);
        host.sort_by(f64::total_cmp);
        let (gpu_p50, host_p50) = (gpu[gpu.len() / 2], host[host.len() / 2]);
        let gpu_mean = gpu.iter().sum::<f64>() / gpu.len() as f64;
        eprintln!(
            "DSV41 attn-bench rank {rank} layer {layer} rows {} context {}: gpu span p50 {gpu_p50:.1} us, mean {gpu_mean:.1} us, \
             host launch p50 {host_p50:.1} us",
            spec.rows, spec.context
        );
        let graph_timing = graph_spans.get(index).copied().flatten();
        let graph_p50 = graph_timing.map(|timing| timing.p50_us);
        if let Some(graph_p50) = graph_p50 {
            eprintln!(
                "DSV41 attn-bench rank {rank} layer {layer} rows {} context {}: graph replay p50 {graph_p50:.1} us",
                spec.rows, spec.context
            );
        }
        let grouped_output = match &model.block(layer)?.attn.engine {
            crate::models::deepseek41::attn::AttnEngine::Fast(attn) => attn.grouped_output_active(),
            _ => false,
        };
        let folded_finishes = matches!(run.attn, crate::models::deepseek41::attn::AttnBackend::Fast(options) if options.fold_decode);
        report.push(serde_json::json!({
            "layer": layer, "rows": spec.rows, "context": spec.context, "cache": run.bench_cache.name(),
            "gpu_span_us_p50": gpu_p50, "gpu_span_us_mean": gpu_mean, "host_launch_us_p50": host_p50,
            "graph_span_us_p50": graph_p50, "graph_span_us_mean": graph_timing.map(|t| t.mean_us),
            "graph_span_us_p95": graph_timing.map(|t| t.p95_us),
            "graph_warmup_ms": GRAPH_WARMUP_DURATION.as_millis(),
            "grouped_output": grouped_output, "folded_finishes": folded_finishes,
        }));
    }
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("report.json"))?,
        &serde_json::json!({ "rank": rank, "bench": report }),
    )?;
    Ok(())
}

#[cfg(feature = "v100")]
fn cache_eviction(
    cache: BenchCache,
    device: &candle_core::Device,
) -> candle_core::Result<Option<candle_core::Tensor>> {
    (cache == BenchCache::Cold)
        .then(|| {
            candle_core::Tensor::zeros(
                CACHE_EVICT_BYTES / size_of::<f32>(),
                candle_core::DType::F32,
                device,
            )
        })
        .transpose()
}

#[cfg(feature = "v100")]
fn evict_cache(
    buffer: Option<&candle_core::Tensor>,
) -> candle_core::Result<Option<candle_core::Tensor>> {
    buffer.map(|tensor| tensor.affine(1.0, 1.0)).transpose()
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
struct GraphTiming {
    p50_us: f64,
    mean_us: f64,
    p95_us: f64,
}

#[cfg(feature = "v100")]
struct GraphBench<'a> {
    layers: &'a [usize],
    spec: &'a BenchSpec,
    state: &'a mut crate::models::deepseek41::state::SeqState,
    at: usize,
    input: &'a mut dyn FnMut(usize) -> candle_core::Result<candle_core::Tensor>,
    profiled: bool,
    cache: BenchCache,
}

/// Times the target graph with its cache sources prepared eagerly outside the captured region.
#[cfg(feature = "v100")]
fn graph_replay_spans(
    model: &crate::models::deepseek41::model::Deepseek41Model,
    bench: GraphBench<'_>,
) -> Result<Vec<Option<GraphTiming>>> {
    let GraphBench {
        layers,
        spec,
        state,
        at,
        input,
        profiled,
        cache,
    } = bench;
    use candle_core::cuda_backend::cudarc::driver::{
        profiler_start, profiler_stop,
        sys::{CUevent_flags, CUstreamCaptureMode},
    };

    use crate::{
        models::deepseek41::{attn_fast::upload_step, state::Frame},
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        },
    };

    let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let mut spans = Vec::with_capacity(layers.len());
    for (index, &layer) in layers.iter().enumerate() {
        if layer != spec.layer {
            spans.push(None);
            continue;
        }
        let attn = &model.block(layer)?.attn;
        let device = attn.weights.q_norm.device().clone();
        let stream = device.as_cuda_device()?.cuda_stream();
        let eviction = cache_eviction(cache, &device)?;
        let mut frame = Frame::default();
        for &earlier in &layers[..index] {
            let x = input(spec.rows)?;
            model
                .block(earlier)?
                .attn
                .forward(&x, at, &mut frame, state)
                .with_context(|| format!("prepare source {earlier} for attention graph {layer}"))?;
        }
        let x = input(spec.rows)?;
        let ring_valid = state
            .windows
            .get(&layer)
            .context("the benchmark layer has no window state")?
            .valid();
        if !frame
            .fast
            .steps
            .iter()
            .any(|step| step.ring_valid == ring_valid)
        {
            frame
                .fast
                .steps
                .push(upload_step(at, spec.rows, ring_valid, &device)?);
        }
        device.synchronize()?;
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        // The target replaces this eager allocation; freeing it during capture would be invalid.
        if let Some((_, selected)) = &frame.fast.selected {
            mistralrs_quant::v100_retain_capture_tensors([selected])?;
        }
        let restore = disable_event_tracking_for_capture(&stream);
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let output = attn
            .forward(&x, at, &mut frame, state)
            .with_context(|| format!("capture attention layer {layer}"));
        let graph = if output.is_ok() {
            CudaGraphHandle::end_capture(&stream)
                .with_context(|| format!("finish attention capture {layer}"))
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (_output, graph) = (output?, graph?.context("the capture produced no graph")?);
        drop(scope);
        graph
            .upload()
            .with_context(|| format!("upload attention graph {layer}"))?;
        let warming = std::time::Instant::now();
        while warming.elapsed() < GRAPH_WARMUP_DURATION {
            for _ in 0..GRAPH_WARMUP_REPLAYS {
                graph
                    .launch()
                    .with_context(|| format!("warm attention graph {layer}"))?;
            }
            device
                .synchronize()
                .with_context(|| format!("synchronize attention graph {layer}"))?;
        }
        if profiled {
            profiler_start()?;
        }
        let mut events = Vec::with_capacity(spec.steps);
        for _ in 0..spec.steps {
            let _evicted = evict_cache(eviction.as_ref())?;
            let begin = stream.record_event(flags)?;
            graph.launch()?;
            events.push((begin, stream.record_event(flags)?));
        }
        device.synchronize()?;
        if profiled {
            profiler_stop()?;
        }
        let mut micros: Vec<f64> = events
            .iter()
            .map(|(begin, end)| Ok(f64::from(begin.elapsed_ms(end)?) * 1e3))
            .collect::<Result<_>>()?;
        micros.sort_by(f64::total_cmp);
        spans.push(Some(GraphTiming {
            p50_us: micros[micros.len() / 2],
            mean_us: micros.iter().sum::<f64>() / micros.len() as f64,
            p95_us: micros[(micros.len() - 1) * 95 / 100],
        }));
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::config::tests::flash_config;

    #[test]
    fn specs_parse_with_and_without_rows() {
        assert_eq!("cold".parse::<BenchCache>().unwrap(), BenchCache::Cold);
        assert_eq!("warm".parse::<BenchCache>().unwrap(), BenchCache::Warm);
        assert!("auto".parse::<BenchCache>().is_err());
        let spec: BenchSpec = "3:4096:100".parse().unwrap();
        assert_eq!(
            (spec.layer, spec.context, spec.steps, spec.rows),
            (3, 4096, 100, 1)
        );
        assert_eq!("24:512:5:8".parse::<BenchSpec>().unwrap().rows, 8);
        for bad in ["3", "3:4096", "a:1:2", "3:4:5:0", "1:2:3:4:5"] {
            assert!(bad.parse::<BenchSpec>().is_err(), "{bad}");
        }
    }

    #[test]
    fn a_target_runs_with_the_source_layers_it_reads() {
        let config = flash_config();
        let layers = |layer: usize| {
            format!("{layer}:1:1")
                .parse::<BenchSpec>()
                .unwrap()
                .layers(&config)
                .unwrap()
        };
        assert_eq!(layers(0), [0]);
        assert_eq!(layers(2), [2]);
        assert_eq!(layers(3), [2, 3]);
        assert_eq!(layers(21), [20, 21]);
        assert_eq!(layers(24), [20, 24]);
        let segment = "24:1:1"
            .parse::<BenchSpec>()
            .unwrap()
            .segment(&config)
            .unwrap();
        assert_eq!((segment.layer_start, segment.layer_end), (20, 25));
    }
}
