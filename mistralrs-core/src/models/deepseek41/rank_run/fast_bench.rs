//! GPU time of the pieces of a decode step on the fused path, measured as CUDA graph replays on the real weights of the layers
//! a rank holds: the mHC boundaries, the router, the shared and routed experts and the whole FFN sublayer.

#[cfg(not(feature = "v100"))]
pub(super) fn time_layers(
    _model: &crate::models::deepseek41::model::Deepseek41Model,
    _layers: &[usize],
    _device: &candle_core::Device,
) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::Value::Null)
}

#[cfg(feature = "v100")]
pub(super) use imp::time_layers;

#[cfg(feature = "v100")]
mod imp {
    use std::time::Instant;

    use anyhow::{ensure, Context, Result};
    use candle_core::{cuda_backend::cudarc::driver::sys, DType, Device, Tensor};
    use serde_json::{json, Value};

    use crate::{
        models::deepseek41::{layer::Block, model::Deepseek41Model},
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
            CudaGraphMemoryPoolGuard,
        },
        v100::dsv41_mhc::{
            hc_boundary, route_top6, BoundaryArgs, BoundaryKind, HcMixWeights, HcNumerics, HcOut,
            HcTail, HcWorkspace, PreSource, RouteArgs, HC_STATE_FLOATS, HC_STREAMS, ROUTE_TOPK,
        },
    };

    const TOKEN_COUNTS: [usize; 4] = [1, 2, 4, 8];
    const ENGRAM_TOKEN_COUNTS: [usize; 2] = [1, 8];
    const FETCH_SAMPLES: usize = 200;
    const MEDIAN: f64 = 0.5;
    const TAIL: f64 = 0.95;
    /// Distinct inputs (and so distinct expert sets) one captured graph cycles through.
    const CALLS: usize = 48;
    const REPEATS: usize = 20;
    const WARMUP_DURATION: std::time::Duration = std::time::Duration::from_millis(200);
    /// Larger than the L2 cache, so a flush between two calls leaves the next one cold.
    const FLUSH_ELEMENTS: usize = 8 << 20;
    const MICROSECONDS: f64 = 1e6;
    const ROUNDING: f64 = 100.0;

    fn random(shape: &[usize], dtype: DType, device: &Device, seed: u64) -> Result<Tensor> {
        let count: usize = shape.iter().product();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let values: Vec<f32> = (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();
        Ok(Tensor::from_vec(values, shape.to_vec(), device)?.to_dtype(dtype)?)
    }

    struct CapturedGraph {
        handle: CudaGraphHandle,
        _pool: CudaGraphMemoryPoolGuard,
    }

    impl std::ops::Deref for CapturedGraph {
        type Target = CudaGraphHandle;

        fn deref(&self) -> &Self::Target {
            &self.handle
        }
    }

    fn capture(
        device: &Device,
        calls: usize,
        body: &mut dyn FnMut() -> Result<()>,
    ) -> Result<CapturedGraph> {
        let stream = device.as_cuda_device()?.cuda_stream();
        let _metadata = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        body()?;
        device.synchronize()?;
        let pool = prepare_cuda_graph_memory_pool(&stream)?;
        let _scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let mut outcome = Ok(());
        for _ in 0..calls {
            outcome = body();
            if outcome.is_err() {
                break;
            }
        }
        if let Err(error) = outcome {
            end_cuda_capture_discard(&stream);
            restore_event_tracking_after_capture(&stream, restore);
            return Err(error.context("capturing the graph"));
        }
        let graph = CudaGraphHandle::end_capture(&stream);
        restore_event_tracking_after_capture(&stream, restore);
        Ok(CapturedGraph {
            handle: graph?.context("the capture produced no graph")?,
            _pool: pool,
        })
    }

    /// Microseconds per body call over `REPEATS` replays of a graph of `calls` calls.
    fn replay_us(device: &Device, graph: &CudaGraphHandle, calls: usize) -> Result<f64> {
        graph.upload()?;
        let warmup = Instant::now();
        while warmup.elapsed() < WARMUP_DURATION {
            graph.launch()?;
            device.synchronize()?;
        }
        let start = Instant::now();
        for _ in 0..REPEATS {
            graph.launch()?;
        }
        device.synchronize()?;
        Ok(start.elapsed().as_secs_f64() * MICROSECONDS / (calls * REPEATS) as f64)
    }

    fn rounded(us: f64) -> f64 {
        (us * ROUNDING).round() / ROUNDING
    }

    /// Hot (back to back) and cold (L2 flushed in between, the flush's own time taken off) time of one piece.
    struct Timer<'a> {
        device: &'a Device,
        junk: Tensor,
        flush_us: f64,
    }

    impl<'a> Timer<'a> {
        fn new(device: &'a Device) -> Result<Self> {
            let junk = Tensor::zeros(FLUSH_ELEMENTS, DType::F32, device)?;
            let mut timer = Self {
                device,
                junk,
                flush_us: 0.0,
            };
            let graph = capture(device, CALLS, &mut || timer.flush())?;
            timer.flush_us = replay_us(device, &graph, CALLS)?;
            Ok(timer)
        }

        fn flush(&self) -> Result<()> {
            self.junk.affine(1.0, 0.0)?;
            Ok(())
        }

        fn piece(&self, body: &mut dyn FnMut(usize) -> Result<()>) -> Result<Value> {
            let mut next = 0;
            let mut call = || -> Result<()> {
                body(next % CALLS)?;
                next += 1;
                Ok(())
            };
            let graph = capture(self.device, CALLS, &mut call)?;
            let hot = replay_us(self.device, &graph, CALLS)?;
            drop(graph);
            let mut next = 0;
            let mut flushed = || -> Result<()> {
                body(next % CALLS)?;
                next += 1;
                self.flush()
            };
            let graph = capture(self.device, CALLS, &mut flushed)?;
            let cold = replay_us(self.device, &graph, CALLS)? - self.flush_us;
            Ok(json!({ "hot_us": rounded(hot), "cold_us": rounded(cold) }))
        }
    }

    pub(in super::super) fn time_layers(
        model: &Deepseek41Model,
        layers: &[usize],
        device: &Device,
    ) -> Result<Value> {
        let timer = Timer::new(device)?;
        let mut report = Vec::new();
        for &layer in layers {
            let block = model.block(layer)?;
            let mut tokens = serde_json::Map::new();
            for count in TOKEN_COUNTS {
                tokens.insert(
                    count.to_string(),
                    time_tokens(model, block, count, device, &timer)?,
                );
            }
            report.push(json!({ "layer": layer, "tokens": tokens }));
        }
        Ok(json!({
            "flush_us": rounded(timer.flush_us),
            "layers": report,
            "engram": time_engram(model, device, &timer)?,
        }))
    }

    fn percentile(samples: &mut [f64], fraction: f64) -> f64 {
        samples.sort_by(f64::total_cmp);
        let index = ((samples.len() - 1) as f64 * fraction).round() as usize;
        rounded(samples[index])
    }

    fn summary(samples: &mut [f64]) -> Value {
        json!({
            "median_us": percentile(samples, MEDIAN),
            "p95_us": percentile(samples, TAIL),
            "max_us": rounded(samples.iter().copied().fold(0.0, f64::max)),
        })
    }

    /// Latency of getting a chunk's Engram rows into staging (random rows are cold in the page cache, repeated ones hot), and
    /// the GPU time of decoding them, projecting them and gating the streams.
    fn time_engram(model: &Deepseek41Model, device: &Device, timer: &Timer<'_>) -> Result<Value> {
        let Some(fetcher) = model.fast.as_ref().and_then(|fast| fast.fetcher.as_ref()) else {
            return Ok(Value::Null);
        };
        let assets = model.engram.as_ref().context("no Engram assets")?;
        let config = model.config.engram.as_ref().context("no Engram config")?;
        let block = model
            .blocks
            .iter()
            .find(|b| b.plan.engram_slot.is_some())
            .context("no Engram layer in this segment")?;
        let slot = block.plan.engram_slot.context("Engram slot")?;
        let layer = block.engram.as_ref().context("Engram layer")?;
        let slots = config.layer_ids.len();
        let rows_of = |tokens: usize, seed: u64| -> Result<Vec<Vec<i64>>> {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let ids: Vec<u32> = (0..tokens)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) as usize % model.config.vocab_size) as u32
                })
                .collect();
            let history = assets.hasher.compress(&ids)?;
            Ok((0..slots)
                .map(|s| assets.hasher.rows(s, &history, 0, tokens))
                .collect())
        };
        let mut report = serde_json::Map::new();
        for tokens in ENGRAM_TOKEN_COUNTS {
            let (mut cold, mut issue) = (Vec::new(), Vec::new());
            for sample in 0..FETCH_SAMPLES {
                let rows = rows_of(tokens, (tokens * FETCH_SAMPLES + sample) as u64)?;
                let start = Instant::now();
                let staged = fetcher.begin(rows)?;
                issue.push(start.elapsed().as_secs_f64() * MICROSECONDS);
                staged.wait()?;
                cold.push(start.elapsed().as_secs_f64() * MICROSECONDS);
            }
            let rows = rows_of(tokens, 1)?;
            let mut hot = Vec::new();
            for _ in 0..FETCH_SAMPLES {
                let start = Instant::now();
                fetcher.begin(rows.clone())?.wait()?;
                hot.push(start.elapsed().as_secs_f64() * MICROSECONDS);
            }
            let staged = fetcher.begin(rows)?;
            staged.wait()?;
            // The flag is already set, so this consumes it: the captured graphs below then hold no wait kernel, whose flag
            // would need a fetch before every replay.
            staged.wait_on_device(slot)?;
            device.synchronize()?;
            let hidden = model.config.hidden_size;
            let rows16 = staged.rows(slot)?.to_dtype(DType::F16)?;
            let kv = random(&[tokens, (HC_STREAMS + 1) * hidden], DType::F16, device, 7)?;
            let h = random(&[tokens, HC_STREAMS, hidden], DType::F32, device, 8)?;
            let gather = timer.piece(&mut |_| {
                staged.rows(slot)?;
                Ok(())
            })?;
            let project = timer.piece(&mut |_| {
                layer.gate.wkv.forward(&rows16)?;
                Ok(())
            })?;
            let gate = timer.piece(&mut |_| {
                crate::v100::dsv41_mhc::engram_gate(
                    &h,
                    &kv,
                    &layer.gate.weight,
                    None,
                    layer.gate.eps as f32,
                )?;
                Ok(())
            })?;
            let (mut host_wait, mut device_wait, mut host_free) =
                (Vec::new(), Vec::new(), Vec::new());
            for sample in 0..FETCH_SAMPLES / 2 {
                let seed = (tokens * FETCH_SAMPLES * 4 + sample) as u64;
                let start = Instant::now();
                let staged = fetcher.begin(rows_of(tokens, seed)?)?;
                staged.rows(slot)?;
                device.synchronize()?;
                host_wait.push(start.elapsed().as_secs_f64() * MICROSECONDS);
                let start = Instant::now();
                let staged = fetcher.begin(rows_of(tokens, seed + FETCH_SAMPLES as u64 * 2)?)?;
                staged.rows_after_device_wait(slot)?;
                host_free.push(start.elapsed().as_secs_f64() * MICROSECONDS);
                device.synchronize()?;
                staged.check_device_wait()?;
                device_wait.push(start.elapsed().as_secs_f64() * MICROSECONDS);
            }
            report.insert(
                tokens.to_string(),
                json!({
                    "random_rows_gathered_host_wait_us": summary(&mut host_wait),
                    "random_rows_gathered_device_wait_us": summary(&mut device_wait),
                    "device_wait_host_returns_after_us": summary(&mut host_free),
                    "begin_call_us": summary(&mut issue),
                    "random_rows_ready_us": summary(&mut cold),
                    "repeated_rows_ready_us": summary(&mut hot),
                    "gpu_gather": gather,
                    "gpu_project_local": project,
                    "gpu_gate": gate,
                }),
            );
        }
        Ok(Value::Object(report))
    }

    fn time_tokens(
        model: &Deepseek41Model,
        block: &Block,
        tokens: usize,
        device: &Device,
        timer: &Timer<'_>,
    ) -> Result<Value> {
        let moe = &block.moe;
        ensure!(
            moe.fast.is_some(),
            "timing needs a segment on the fast backend"
        );
        let hidden = model.config.hidden_size;
        let mut seed = tokens as u64 * 1000;
        let mut batch = |shape: &[usize], dtype: DType| -> Result<Vec<Tensor>> {
            (0..CALLS)
                .map(|_| {
                    seed += 1;
                    random(shape, dtype, device, seed)
                })
                .collect()
        };
        let xs = batch(&[tokens, hidden], DType::F16)?;
        let hs = batch(&[tokens, HC_STREAMS, hidden], DType::F32)?;
        let outs = batch(&[tokens, hidden], DType::F32)?;
        let state = random(&[tokens, HC_STATE_FLOATS], DType::F32, device, seed + 1)?;
        let h_new = Tensor::zeros((tokens, HC_STREAMS, hidden), DType::F32, device)?;
        let x_out = Tensor::zeros((tokens, hidden), DType::F16, device)?;
        let workspace = HcWorkspace::new(TOKEN_COUNTS[TOKEN_COUNTS.len() - 1], hidden, device)?;
        let scale = Tensor::from_slice(&block.hc_ffn.scale, block.hc_ffn.scale.len(), device)?;
        let mix = HcMixWeights {
            hc_fn: &block.hc_ffn.fn_,
            scale: &scale,
            base: &block.hc_ffn.base,
        };
        let boundary = |kind: BoundaryKind<'_>, k: usize, update: bool| -> Result<()> {
            hc_boundary(
                &BoundaryArgs {
                    kind,
                    h_prev: &hs[k],
                    h_new: update.then_some(&h_new),
                    state: &state,
                    x: &x_out,
                    norm_weight: &block.ffn_norm,
                    numerics: HcNumerics::default(),
                    tail: HcTail::Auto,
                },
                &workspace,
            )?;
            Ok(())
        };
        let full = timer.piece(&mut |k| {
            boundary(
                BoundaryKind::Full {
                    out: HcOut::F32(&outs[k]),
                    mix,
                },
                k,
                true,
            )
        })?;
        let mix_only = timer.piece(&mut |k| {
            boundary(
                BoundaryKind::MixOnly {
                    pre: PreSource::State,
                    mix,
                },
                k,
                false,
            )
        })?;

        let bias = Tensor::from_slice(&moe.bias, moe.bias.len(), device)?;
        let ids = Tensor::zeros((tokens, ROUTE_TOPK), DType::U32, device)?;
        let weights = Tensor::zeros((tokens, ROUTE_TOPK), DType::F32, device)?;
        let route = |k: usize| -> Result<()> {
            let logits = mistralrs_quant::v100_dsv41_gemv(&xs[k], &moe.router, true)?
                .context("the router GEMV does not take this shape")?;
            route_top6(&RouteArgs {
                logits: &logits,
                bias: &bias,
                vl: None,
                ids: &ids,
                weights: &weights,
                route_scale: moe.route.scale,
            })?;
            Ok(())
        };
        let router = timer.piece(&mut |k| route(k))?;

        let shared = timer.piece(&mut |k| {
            let act = mistralrs_quant::v100_dsv41_gate_up(
                &xs[k],
                moe.shared.gate.as_ref(),
                moe.shared.up.as_ref(),
                moe.shared_limit,
            )?
            .context("the shared gate/up kernel does not take this layer")?;
            moe.shared.down.forward(&act)?;
            Ok(())
        })?;

        let mut routes = Vec::with_capacity(CALLS);
        for k in 0..CALLS {
            route(k)?;
            routes.push((ids.copy()?, weights.copy()?));
        }
        let routed = timer.piece(&mut |k| {
            mistralrs_quant::v100_dsv41_moe_forward(
                moe.routed.gate.as_ref(),
                moe.routed.up.as_ref(),
                moe.routed.down.as_ref(),
                &xs[k],
                &routes[k].0,
                &routes[k].1,
                None,
            )?
            .context("the fused routed-expert kernels do not take this layer")?;
            Ok(())
        })?;

        let ffn = timer.piece(&mut |k| {
            moe.forward_fast(&xs[k], &mut |_, _| Ok(()))?;
            Ok(())
        })?;

        let eager = moe
            .forward_fast(&xs[0], &mut |_, _| Ok(()))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut captured = None;
        let graph = capture(device, 1, &mut || {
            captured = Some(moe.forward_fast(&xs[0], &mut |_, _| Ok(()))?);
            Ok(())
        })?;
        graph.upload()?;
        graph.launch()?;
        device.synchronize()?;
        let replayed = captured
            .context("the captured call produced no output")?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let graph_matches_eager = eager.len() == replayed.len()
            && eager
                .iter()
                .zip(&replayed)
                .all(|(a, b)| a.to_bits() == b.to_bits());

        Ok(json!({
            "mhc_full": full,
            "mhc_mix_only": mix_only,
            "router_and_route": router,
            "shared_expert": shared,
            "routed_experts": routed,
            "ffn_sublayer": ffn,
            "ffn_graph_replay_equals_eager": graph_matches_eager,
        }))
    }
}
