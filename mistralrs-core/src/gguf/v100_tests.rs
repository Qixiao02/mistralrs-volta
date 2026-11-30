#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{Comm, GgufArchive, GgufQ8Backend, GgufWeightSource};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config,
    normal_registry::{schema_for, CanonicalGgufArchitecture},
};
use crate::{
    device_map::DeviceMapSetting,
    kv_cache::KvCache,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoaderType,
        NormalLoadingMetadata, NormalModel, NormalModelLoader, Qwen3Loader,
    },
};

const MODEL_ENV: &str = "GGUF_V100_TEST_MODEL";
const WORLD_ENV: &str = "GGUF_V100_TEST_WORLD";
const OUTPUT_ENV: &str = "GGUF_V100_TEST_OUTPUT";
const BASELINE_ENV: &str = "GGUF_V100_TEST_BASELINE";
const RANK_ENV: &str = "GGUF_V100_TEST_RANK";
const ID_ENV: &str = "GGUF_V100_TEST_NCCL_ID";
const SCREENING_ENV: &str = "GGUF_V100_TEST_SCREENING";
const TEST_NAME: &str = "gguf::v100_tests::q8_model_loading_fusion_and_tp";
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(50);
const CACHE_TOKENS: usize = 64;
// GGUF_IQ_LONG_PROMPT_WORDS adds a case of that many varied words, so the routed-expert prefill (from 96 tokens) is in the
// comparison; the three short prompts only reach the dense prefill and decode.
const LONG_PROMPT_ENV: &str = "GGUF_IQ_LONG_PROMPT_WORDS";
const LONG_PROMPT_VOCABULARY: [&str; 30] = [
    "river", "garden", "stone", "cloud", "paper", "glass", "music", "train", "water", "tree",
    "bird", "road", "lake", "book", "farm", "wind", "bridge", "school", "science", "history",
    "language", "system", "network", "data", "memory", "process", "energy", "heat", "space",
    "color",
];
// Cache headroom per long-prompt word: common words are one token, the template and the decode steps add a few hundred.
const LONG_PROMPT_TOKENS_PER_WORD: usize = 2;
const LONG_PROMPT_EXTRA_TOKENS: usize = 512;
const LOGIT_L2_LIMIT: f64 = 3e-3;
const LOGIT_ABS_LIMIT: f64 = 0.25;
const KL_LIMIT: f64 = 1e-3;
const TOP_MARGIN: f64 = 1.0;
const CASES: [(usize, usize); 4] = [(1, 16), (4, 9), (8, 3), (16, 1)];

// Record keeps comparing past a limit breach so a whole teacher-forced trajectory can be measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Screening {
    #[default]
    Enforce,
    Record,
}

impl std::str::FromStr for Screening {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "enforce" => Ok(Self::Enforce),
            "record" => Ok(Self::Record),
            other => anyhow::bail!("invalid {SCREENING_ENV} setting {other:?}"),
        }
    }
}

impl Screening {
    fn from_env() -> Result<Self> {
        match std::env::var(SCREENING_ENV) {
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            value => value?.parse(),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Enforce => "enforce",
            Self::Record => "record",
        }
    }
}

struct CaseOutput {
    logits: Vec<f32>,
    targets: Vec<usize>,
    vocab: usize,
    batch: usize,
    tokens: usize,
    decode: bool,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct Metrics {
    normalized_l2: f64,
    max_absolute_error: f64,
    mean_kl: f64,
    reference_mean_loss: f64,
    actual_mean_loss: f64,
    top_token_flips: usize,
    flips_with_margin_at_least_one: usize,
    within_frozen_limits: bool,
}

fn measure(actual: &CaseOutput, reference: &CaseOutput) -> Result<Metrics> {
    anyhow::ensure!(actual.logits.len() == reference.logits.len());
    let mut delta = 0.0;
    let mut norm = 0.0;
    let mut maximum = 0.0f64;
    let mut kl = 0.0;
    let mut flips = 0;
    let mut large_flips = 0;
    let mut reference_loss = 0.0;
    let mut actual_loss = 0.0;
    for (row, (a, r)) in actual
        .logits
        .chunks_exact(actual.vocab)
        .zip(reference.logits.chunks_exact(reference.vocab))
        .enumerate()
    {
        let mut top = [(0usize, f64::NEG_INFINITY); 2];
        let mut actual_top = (0usize, f64::NEG_INFINITY);
        for (i, (&a, &r)) in a.iter().zip(r).enumerate() {
            let (a, r) = (a as f64, r as f64);
            anyhow::ensure!(a.is_finite() && r.is_finite(), "non-finite model logits");
            delta += (a - r).powi(2);
            norm += r * r;
            maximum = maximum.max((a - r).abs());
            if r > top[0].1 {
                top[1] = top[0];
                top[0] = (i, r);
            } else if r > top[1].1 {
                top[1] = (i, r);
            }
            if a > actual_top.1 {
                actual_top = (i, a);
            }
        }
        let r_lse = top[0].1
            + r.iter()
                .map(|&v| (v as f64 - top[0].1).exp())
                .sum::<f64>()
                .ln();
        let a_lse = actual_top.1
            + a.iter()
                .map(|&v| (v as f64 - actual_top.1).exp())
                .sum::<f64>()
                .ln();
        reference_loss += r_lse - r[reference.targets[row]] as f64;
        actual_loss += a_lse - a[actual.targets[row]] as f64;
        kl += a
            .iter()
            .zip(r)
            .map(|(&a, &r)| (r as f64 - r_lse).exp() * (r as f64 - r_lse - a as f64 + a_lse))
            .sum::<f64>();
        if top[0].0 != actual_top.0 {
            flips += 1;
            large_flips += usize::from(top[0].1 - top[1].1 >= TOP_MARGIN);
        }
    }
    let normalized_l2 = (delta / norm.max(f64::MIN_POSITIVE)).sqrt();
    let mean_kl = kl / (actual.logits.len() / actual.vocab) as f64;
    let reference_mean_loss = reference_loss / actual.targets.len() as f64;
    let actual_mean_loss = actual_loss / actual.targets.len() as f64;
    Ok(Metrics {
        normalized_l2,
        max_absolute_error: maximum,
        mean_kl,
        reference_mean_loss,
        actual_mean_loss,
        top_token_flips: flips,
        flips_with_margin_at_least_one: large_flips,
        within_frozen_limits: normalized_l2 <= LOGIT_L2_LIMIT
            && maximum <= LOGIT_ABS_LIMIT
            && mean_kl <= KL_LIMIT
            && (actual_mean_loss - reference_mean_loss).abs() <= LOGIT_ABS_LIMIT
            && large_flips == 0,
    })
}

fn compare(actual: &CaseOutput, reference: &CaseOutput) -> Result<Metrics> {
    let metrics = measure(actual, reference)?;
    anyhow::ensure!(
        metrics.within_frozen_limits,
        "Q8 model error exceeds frozen screening limits: {}",
        serde_json::to_string(&metrics)?
    );
    Ok(metrics)
}

fn evaluate(model: &dyn NormalModel, device: &Device) -> Result<Vec<CaseOutput>> {
    let mut outputs = Vec::new();
    for (batch, tokens) in CASES {
        for cache in &mut model.cache().normal().0 {
            cache.reset();
        }
        for decode in [false, true] {
            let columns = if decode { 1 } else { tokens };
            let offset = if decode { tokens } else { 0 };
            let ids = (0..batch * columns)
                .map(|i| (100 + (i * 37 + offset * 13) % 10000) as u32)
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(ids, (batch, columns), device)?;
            let offsets = vec![offset; batch];
            let contexts = vec![(0, columns); batch];
            let positions = vec![offset + columns; batch];
            let flash = FlashParams::empty(true);
            let mut context =
                ModelForwardContext::new(&offsets, &contexts, &positions, None, &flash);
            device.synchronize()?;
            let start = Instant::now();
            let logits = model.forward(&ids, &mut context)?;
            device.synchronize()?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let vocab = logits.dim(candle_core::D::Minus1)?;
            outputs.push(CaseOutput {
                logits: logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
                targets: (0..batch * columns)
                    .map(|i| 100 + ((i + 1) * 37 + offset * 13) % 10000)
                    .collect(),
                vocab,
                batch,
                tokens: columns,
                decode,
                elapsed_ms,
            });
        }
    }
    Ok(outputs)
}

fn rank_run(
    archive: Arc<GgufArchive>,
    rank: usize,
    world: usize,
    id: mistralrs_quant::Id,
    output: &Path,
) -> Result<serde_json::Value> {
    let device = Device::new_cuda_with_stream(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, world)?);
    anyhow::ensure!(
        world == 1
            || std::env::var("MISTRALRS_V100_PUSH_ALLREDUCE").as_deref() != Ok("1")
            || comm.v100_gather_peers().is_some(),
        "push-enabled qualification requires successful peer-buffer setup"
    );
    let architecture = CanonicalGgufArchitecture::Qwen3;
    let loader = NormalLoaderType::Qwen3;
    let bindings = build_normal_bindings(&archive, &loader, architecture)?;
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let config = synthesize_normal_config(&loader, archive.metadata(), &names)?;
    let layers = serde_json::from_str::<serde_json::Value>(&config)?["num_hidden_layers"]
        .as_u64()
        .unwrap() as usize;
    let mut reference = None;
    let mut runs = Vec::new();
    let baseline_dir = std::env::var_os(BASELINE_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| output.to_owned());
    for (label, backend) in [
        ("reference", GgufQ8Backend::Reference),
        ("reference_repeat", GgufQ8Backend::Reference),
        ("auto", GgufQ8Backend::Auto),
    ] {
        let source = Arc::new(
            GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                .with_v100_q8_backend(backend)?,
        );
        let mapper = DeviceMapSetting::Nccl {
            nm_device: device.clone(),
            comm: comm.clone(),
        }
        .into_mapper(layers, &device, None, std::slice::from_ref(&device))?;
        let metadata = NormalLoadingMetadata {
            mapper,
            loading_isq: false,
            real_device: device.clone(),
            multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
            matformer_slicing_config: None,
            rope_pairing: Some(schema_for(architecture).rope_pairing),
        };
        let start = Instant::now();
        let model = Qwen3Loader.load(
            &config,
            source.sharded_var_builder(device.clone()),
            metadata,
            AttentionImplementation::Eager,
        )?;
        device.synchronize()?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.0;
        for cache in &mut model.cache().normal().0 {
            if let KvCache::Normal { k, v } = cache {
                k.capacity_seq_len = CACHE_TOKENS;
                v.capacity_seq_len = CACHE_TOKENS;
            }
        }
        let values = evaluate(&*model, &device)?;
        let memory = source.v100_q8_memory()?;
        anyhow::ensure!(
            memory.weights > 0
                && memory.lanes == 1
                && memory.raw_gpu_bytes == 0
                && memory.workspace_gpu_bytes == 8 * 1024 * 1024
                && (world == 1 || memory.host_f32_partial_submissions > 0)
        );
        let mut checks = Vec::new();
        if let Some(reference) = &reference {
            for (case, expected) in values.iter().zip(reference) {
                checks.push(serde_json::json!({"batch":case.batch, "tokens":case.tokens, "decode":case.decode, "elapsed_ms":case.elapsed_ms,
                    "metrics":compare(case, expected)?}));
            }
        } else {
            for (index, case) in values.iter().enumerate() {
                let bytes = case
                    .logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>();
                let baseline_path = baseline_dir.join(format!("tp1-case{index}.f32"));
                let cross_tp1 = if rank == 0 && world > 1 {
                    let bytes = std::fs::read(&baseline_path).with_context(|| {
                        format!("missing TP1 baseline {}", baseline_path.display())
                    })?;
                    let (words, remainder) = bytes.as_chunks::<4>();
                    anyhow::ensure!(remainder.is_empty());
                    let baseline = CaseOutput {
                        logits: words.iter().map(|word| f32::from_le_bytes(*word)).collect(),
                        targets: case.targets.clone(),
                        vocab: case.vocab,
                        batch: case.batch,
                        tokens: case.tokens,
                        decode: case.decode,
                        elapsed_ms: 0.0,
                    };
                    Some(compare(case, &baseline)?)
                } else {
                    None
                };
                checks.push(serde_json::json!({"batch":case.batch, "tokens":case.tokens, "decode":case.decode, "vocab":case.vocab,
                    "elapsed_ms":case.elapsed_ms, "targets":case.targets, "cross_tp1":cross_tp1, "logits_sha256":format!("{:x}", Sha256::digest(&bytes))}));
                if rank == 0 {
                    let mut file = BufWriter::new(File::create_new(
                        output.join(format!("tp{world}-case{index}.f32")),
                    )?);
                    file.write_all(&bytes)?;
                    file.flush()?;
                }
            }
        }
        runs.push(serde_json::json!({"mode":label, "load_ms":load_ms, "q8_memory":memory, "cases":checks}));
        drop(model);
        device.synchronize()?;
        anyhow::ensure!(
            source.v100_q8_memory()?.weights == 0 && source.v100_q8_memory()?.lanes == 0,
            "Q8 resources survived model unload"
        );
        if reference.is_none() {
            reference = Some(values);
        }
    }
    Ok(
        serde_json::json!({"rank":rank,"push_allreduce_ready":comm.v100_gather_peers().is_some(),"runs":runs}),
    )
}

#[test]
#[ignore = "requires the pinned Qwen3 Q8 file and reserved SM70 devices"]
fn q8_model_loading_fusion_and_tp() -> Result<()> {
    let model = PathBuf::from(std::env::var(MODEL_ENV).context(MODEL_ENV)?);
    let world = std::env::var(WORLD_ENV)
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    anyhow::ensure!([1, 2, 4].contains(&world));
    let output = PathBuf::from(std::env::var(OUTPUT_ENV).context(OUTPUT_ENV)?);
    std::fs::create_dir_all(&output)?;
    if let Ok(rank) = std::env::var(RANK_ENV) {
        let rank = rank.parse::<usize>()?;
        anyhow::ensure!(rank < world);
        let internal = serde_json::from_str::<Vec<std::ffi::c_char>>(&std::env::var(ID_ENV)?)?;
        let id = mistralrs_quant::Id::uninit(
            internal
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid NCCL id length"))?,
        );
        let archive = Arc::new(GgufArchive::open_file(&model)?);
        let result = match rank_run(archive, rank, world, id, &output) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("Q8 model rank {rank} failed: {error:#}");
                // Peers may already be waiting in a collective; the parent owns their cancellation.
                std::process::exit(1);
            }
        };
        serde_json::to_writer_pretty(
            File::create_new(output.join(format!("tp{world}-rank{rank}.json")))?,
            &result,
        )?;
        return Ok(());
    }
    let id = serde_json::to_string(&mistralrs_quant::Id::new().internal().to_vec())?;
    let executable = std::env::current_exe()?;
    let mut children = RankProcesses(Vec::new());
    for rank in 0..world {
        children.0.push(
            Command::new(&executable)
                .args([
                    TEST_NAME,
                    "--ignored",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(RANK_ENV, rank.to_string())
                .env(ID_ENV, &id)
                .spawn()?,
        );
    }
    loop {
        let mut completed = 0;
        for (rank, child) in children.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                anyhow::ensure!(
                    status.success(),
                    "Q8 model rank {rank} exited with {status}"
                );
                completed += 1;
            }
        }
        if completed == world {
            break;
        }
        std::thread::sleep(CHILD_POLL_INTERVAL);
    }
    let results = (0..world)
        .map(|rank| {
            Ok(serde_json::from_reader::<_, serde_json::Value>(
                File::open(output.join(format!("tp{world}-rank{rank}.json")))?,
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    let report = serde_json::json!({"world_size":world,"checkpoint":model.file_name().and_then(|name| name.to_str()),"cache_capacity_tokens":CACHE_TOKENS,
        "rank_execution":"independent processes",
        "v100_flash_prefill_enabled":std::env::var("MISTRALRS_V100_FLASH_PREFILL").as_deref() != Ok("0"),
        "push_allreduce_requested":std::env::var("MISTRALRS_V100_PUSH_ALLREDUCE").as_deref() == Ok("1"),
        "precision":"F16 operands and output; FP32 matmul accumulation, row partials and collectives", "latencies_are_diagnostic":true,
        "ranks":results});
    serde_json::to_writer_pretty(
        File::create_new(output.join(format!("tp{world}.json")))?,
        &report,
    )?;
    Ok(())
}

struct RankProcesses(Vec<Child>);

struct DenseIqReference(Arc<GgufWeightSource>);

#[derive(Debug)]
struct DenseIqProjection(Tensor, Arc<dyn mistralrs_quant::QuantMethod>, String);

impl mistralrs_quant::QuantizedSerde for DenseIqProjection {
    fn name(&self) -> &'static str {
        "DenseIqReference"
    }
}

impl DenseIqProjection {
    fn partial(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        const REFERENCE_ROWS: usize = 256;
        const REFERENCE_BYTES: usize = 4 * 1024 * 1024;
        let mut shape = input.dims().to_vec();
        let k = *shape.last().unwrap();
        let n = self.0.dim(0)?;
        *shape.last_mut().unwrap() = n;
        let input = input
            .to_dtype(DType::F32)?
            .reshape((input.elem_count() / k, k))?;
        let slab = REFERENCE_ROWS.min(REFERENCE_BYTES / std::mem::size_of::<f32>() / k);
        let tiles = (0..n)
            .step_by(slab)
            .map(|start| input.matmul(&self.0.narrow(0, start, slab.min(n - start))?.t()?))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Tensor::cat(&tiles, 1)?.reshape(candle_core::Shape::from(shape))
    }
}

impl mistralrs_quant::QuantMethod for DenseIqProjection {
    fn new(_: mistralrs_quant::QuantMethodConfig) -> candle_core::Result<Self> {
        candle_core::bail!("test reference requires decoded IQ operands");
    }
    fn dequantize_w(&self) -> candle_core::Result<Tensor> {
        Ok(self.0.clone())
    }
    fn forward_raw(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let output = self.partial(input)?.to_dtype(DType::F16)?;
        if std::env::var_os("GGUF_IQ_TRACE_PROJECTIONS").is_some() {
            let actual = self
                .1
                .forward_raw(input)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let expected = output
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let delta = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum::<f64>();
            let norm = expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            let l2 = (delta / norm.max(f64::MIN_POSITIVE)).sqrt();
            eprintln!(
                "IQ projection {} M={} relative_l2={l2}",
                self.2,
                input.elem_count() / self.0.dim(1)?
            );
            if l2 > 1e-3 {
                candle_core::bail!("IQ projection {} exceeds reference error: {l2}", self.2);
            }
        }
        Ok(output)
    }
    fn embedding_forward_raw(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        let mut shape = ids.dims().to_vec();
        shape.push(self.0.dim(1)?);
        self.0
            .index_select(&ids.flatten_all()?, 0)?
            .reshape(candle_core::Shape::from(shape))?
            .to_dtype(DType::F16)
    }
    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F16)
    }
    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.0.device().clone())
    }
    fn v100_gguf_f16(&self) -> bool {
        true
    }
    fn v100_gguf_forward_partial(&self, input: &Tensor) -> candle_core::Result<Option<Tensor>> {
        self.partial(input).map(Some)
    }
    fn plan_isq(
        &self,
        _: &mistralrs_quant::IsqRequest,
    ) -> candle_core::Result<mistralrs_quant::IsqPlanParams> {
        candle_core::bail!("ISQ is outside the independent IQ model reference");
    }
    fn add_delta_w(
        &self,
        _: &Tensor,
    ) -> candle_core::Result<Arc<dyn mistralrs_quant::QuantMethod>> {
        candle_core::bail!("LoRA is outside the independent IQ model reference");
    }
    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<mistralrs_quant::IsqType>,
        device: Device,
        _: &std::sync::atomic::AtomicUsize,
        imatrix: Option<Vec<f32>>,
        _: mistralrs_quant::QuantizeOntoGuard,
    ) -> candle_core::Result<Arc<dyn mistralrs_quant::QuantMethod>> {
        if dtype.is_some() || imatrix.is_some() || !device.same_device(self.0.device()) {
            candle_core::bail!("IQ model reference cannot be converted");
        }
        Ok(self)
    }
}

impl mistralrs_quant::QuantizedWeightSource for DenseIqReference {
    fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }
    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: mistralrs_quant::Shard,
    ) -> candle_core::Result<Option<Arc<dyn mistralrs_quant::QuantMethod>>> {
        let Some(layer) = self.0.load_linear(key, device, shard)? else {
            return Ok(None);
        };
        if layer.name() != "GGUF-IQ" {
            return Ok(Some(layer));
        }
        if layer.has_bias() {
            candle_core::bail!("IQ model fixture requires bias-free projections");
        }
        Ok(Some(Arc::new(DenseIqProjection(
            layer.dequantize_w()?,
            layer,
            key.to_owned(),
        ))))
    }
    fn load_optional_tensor(
        &self,
        name: &str,
        device: &Device,
    ) -> candle_core::Result<Option<Tensor>> {
        self.0.load_optional_tensor(name, device)
    }
    fn shard_alignment(&self, key: &str) -> candle_core::Result<usize> {
        self.0.shard_alignment(key)
    }
    fn pack_factor(&self, dtype: DType) -> candle_core::Result<usize> {
        self.0.pack_factor(dtype)
    }
    fn pack_factor_for(&self, key: &str, dtype: DType) -> candle_core::Result<Option<usize>> {
        self.0.pack_factor_for(key, dtype)
    }
}

fn iq_rank_run(
    archive: Arc<GgufArchive>,
    rank: usize,
    world: usize,
    id: mistralrs_quant::Id,
) -> Result<serde_json::Value> {
    let device = Device::new_cuda_with_stream(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, world)?);
    let architecture = CanonicalGgufArchitecture::Qwen3;
    let loader = NormalLoaderType::Qwen3;
    let bindings = build_normal_bindings(&archive, &loader, architecture)?;
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let config = synthesize_normal_config(&loader, archive.metadata(), &names)?;
    let layers = serde_json::from_str::<serde_json::Value>(&config)?["num_hidden_layers"]
        .as_u64()
        .unwrap() as usize;
    let iq_tensors = archive
        .tensors()
        .values()
        .filter(|tensor| matches!(tensor.dtype().raw(), 16..=23 | 29 | 42))
        .count();
    anyhow::ensure!(iq_tensors > 0, "expected actual IQ model weights");
    let mut reference = None;
    let mut runs = Vec::new();
    for dense in [true, false] {
        let source = Arc::new(
            GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                .with_v100_q8_backend(GgufQ8Backend::Reference)?,
        );
        let mut vb = source.sharded_var_builder(device.clone());
        if dense {
            vb = vb.with_weight_source(Arc::new(DenseIqReference(source)));
        }
        let mapper = DeviceMapSetting::Nccl {
            nm_device: device.clone(),
            comm: comm.clone(),
        }
        .into_mapper(layers, &device, None, std::slice::from_ref(&device))?;
        let metadata = NormalLoadingMetadata {
            mapper,
            loading_isq: false,
            real_device: device.clone(),
            multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
            matformer_slicing_config: None,
            rope_pairing: Some(schema_for(architecture).rope_pairing),
        };
        let model = Qwen3Loader.load(&config, vb, metadata, AttentionImplementation::Eager)?;
        for cache in &mut model.cache().normal().0 {
            if let KvCache::Normal { k, v } = cache {
                k.capacity_seq_len = CACHE_TOKENS;
                v.capacity_seq_len = CACHE_TOKENS;
            }
        }
        let values = evaluate(&*model, &device)?;
        let checks = if let Some(reference) = &reference {
            values.iter().zip(reference).map(|(case,expected)| {
                Ok(serde_json::json!({"batch":case.batch,"tokens":case.tokens,"decode":case.decode,"metrics":compare(case,expected)?}))
            }).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        runs.push(serde_json::json!({"mode":if dense{"independent_dense_iq_operands"}else{"packed_iq"},"cases":checks}));
        drop(model);
        device.synchronize()?;
        if reference.is_none() {
            reference = Some(values);
        }
    }
    Ok(serde_json::json!({"rank":rank,"world":world,"iq_tensors":iq_tensors,"runs":runs}))
}

#[test]
#[ignore = "requires a complete Qwen3 IQ GGUF checkpoint and reserved SM70 devices"]
fn iq_model_loading_and_tp_matches_dense_operands() -> Result<()> {
    const IQ_TEST: &str = "gguf::v100_tests::iq_model_loading_and_tp_matches_dense_operands";
    let model = PathBuf::from(std::env::var(MODEL_ENV).context(MODEL_ENV)?);
    let output = PathBuf::from(std::env::var(OUTPUT_ENV).context(OUTPUT_ENV)?);
    let world = std::env::var(WORLD_ENV)
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    anyhow::ensure!([1, 2, 4].contains(&world));
    std::fs::create_dir_all(&output)?;
    if let Ok(rank) = std::env::var(RANK_ENV) {
        let rank = rank.parse::<usize>()?;
        let internal = serde_json::from_str::<Vec<std::ffi::c_char>>(&std::env::var(ID_ENV)?)?;
        let id = mistralrs_quant::Id::uninit(
            internal
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid NCCL id length"))?,
        );
        let result = match iq_rank_run(Arc::new(GgufArchive::open_file(&model)?), rank, world, id) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("IQ model rank {rank} failed: {error:#}");
                std::process::exit(1);
            }
        };
        serde_json::to_writer_pretty(
            File::create_new(output.join(format!("tp{world}-rank{rank}.json")))?,
            &result,
        )?;
        return Ok(());
    }
    let id = serde_json::to_string(&mistralrs_quant::Id::new().internal().to_vec())?;
    let mut children = RankProcesses(Vec::new());
    for rank in 0..world {
        children.0.push(
            Command::new(std::env::current_exe()?)
                .args([
                    IQ_TEST,
                    "--ignored",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(RANK_ENV, rank.to_string())
                .env(ID_ENV, &id)
                .spawn()?,
        );
    }
    loop {
        let mut complete = 0;
        for (rank, child) in children.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                anyhow::ensure!(status.success(), "IQ rank {rank} exited with {status}");
                complete += 1;
            }
        }
        if complete == world {
            break;
        }
        std::thread::sleep(CHILD_POLL_INTERVAL);
    }
    Ok(())
}

impl Drop for RankProcesses {
    fn drop(&mut self) {
        for child in &mut self.0 {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
            }
        }
        for child in &mut self.0 {
            let _ = child.wait();
        }
    }
}

fn qwen4exp_runs() -> Result<Vec<(String, bool)>> {
    let Ok(blocks) = std::env::var("GGUF_IQ_RESIDENT_ABBA") else {
        return Ok(vec![(String::new(), false)]);
    };
    let blocks = blocks.parse::<usize>()?;
    anyhow::ensure!(blocks > 0);
    anyhow::ensure!(
        std::env::var("MISTRALRS_V100_GGUF_IQ_BENCH_DUAL").as_deref() == Ok("1"),
        "resident timing requires both compressed owners"
    );
    anyhow::ensure!(
        !matches!(
            mistralrs_quant::GgufIqPolicy::from_env()?.profile(),
            mistralrs_quant::GgufIqProfile::Reference
                | mistralrs_quant::GgufIqProfile::TensorCoreAudit
        ),
        "resident timing requires an executing optimized candidate"
    );
    let mut runs = vec![("warmup-A".into(), true), ("warmup-B".into(), false)];
    for block in 0..blocks {
        for position in ["A1", "B1", "B2", "A2"] {
            runs.push((
                format!("block{block}-{position}"),
                position.starts_with('A'),
            ));
        }
    }
    Ok(runs)
}

fn long_prompt_words() -> Result<Option<usize>> {
    std::env::var(LONG_PROMPT_ENV)
        .ok()
        .map(|words| words.parse::<usize>().context(LONG_PROMPT_ENV))
        .transpose()
}

fn long_prompt(words: usize) -> String {
    let text = (0..words)
        .map(|i| LONG_PROMPT_VOCABULARY[(i * 37 + i / 7) % LONG_PROMPT_VOCABULARY.len()])
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "<|im_start|>user\n{text}\nWhich three words above are the most common?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

fn qwen4exp_rank_run(rank: usize, world: usize, id: mistralrs_quant::Id) -> Result<()> {
    use crate::{
        pipeline::{MultimodalModelLoader, Qwen4ExpLoader, RecurrentBatchKind, RecurrentMetadata},
        vision_models::qwen3_vl::Qwen3VLVisionSpecificArgs,
    };
    const DECODE_STEPS: usize = 32;
    const PROMPTS: [&str; 3] = [
        "<|im_start|>user\nWhat is 17 plus 25? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nExplain why the sky is blue in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\n\u{8bf7}\u{7528}\u{4e2d}\u{6587}\u{4ecb}\u{7ecd}\u{6df7}\u{5408}\u{4e13}\u{5bb6}\u{6a21}\u{578b}\u{3002}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ];
    let paths = std::env::var(MODEL_ENV)?
        .split(';')
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let output = PathBuf::from(std::env::var(OUTPUT_ENV)?);
    let baseline = std::env::var_os(BASELINE_ENV).map(PathBuf::from);
    let screening = Screening::from_env()?;
    let baseline_record = baseline
        .as_ref()
        .map(|path| {
            serde_json::from_reader::<_, serde_json::Value>(File::open(
                path.join(format!("rank{rank}.json")),
            )?)
            .map_err(anyhow::Error::from)
        })
        .transpose()?;
    let archive = Arc::new(GgufArchive::open(paths)?);
    anyhow::ensure!(
        archive.tensors().len() == 1224,
        "expected complete mixed IQ3_S target"
    );
    let tokenizer = super::convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
    let eos = tokenizer.token_to_id("<|im_end|>");
    let bindings = super::qwen4exp::build_qwen4exp_bindings(&archive)?;
    let config = super::qwen4exp::prepare_qwen4exp_config(None, &archive)?;
    let cache_tokens = long_prompt_words()?.map_or(CACHE_TOKENS * 8, |words| {
        (words * LONG_PROMPT_TOKENS_PER_WORD + LONG_PROMPT_EXTRA_TOKENS).max(CACHE_TOKENS * 8)
    });
    let config = Qwen4ExpLoader.runtime_config(&config, Some(cache_tokens))?;
    std::fs::write(
        output.join(format!("rank{rank}-config.json")),
        config.as_bytes(),
    )?;
    let device = Device::new_cuda_with_stream(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, world)?);
    let timing_barrier = mistralrs_quant::SumAllReduce::new(&comm);
    let mapper = DeviceMapSetting::Nccl {
        nm_device: device.clone(),
        comm,
    }
    .into_mapper(48, &device, None, std::slice::from_ref(&device))?;
    let source = Arc::new(
        GgufWeightSource::new(archive, &bindings, DType::F16)?
            .with_v100_q8_backend(GgufQ8Backend::Reference)?,
    );
    let metadata = NormalLoadingMetadata {
        mapper,
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    let start = Instant::now();
    let model = Qwen4ExpLoader.load(
        &config,
        source.sharded_var_builder(device.clone()),
        metadata,
        AttentionImplementation::Eager,
    )?;
    device.synchronize()?;
    let load_seconds = start.elapsed().as_secs_f64();
    let timing_token = Tensor::zeros(1, DType::F32, &device)?;
    eprintln!("IQ3_S rank {rank} loaded in {load_seconds:.3}s");
    let root_output = output;
    let runs = qwen4exp_runs()?;
    let resident = runs.len() > 1;
    anyhow::ensure!(
        !resident || baseline.is_some(),
        "resident timing requires an independent baseline"
    );
    for (label, reference_run) in runs {
        let output = if resident {
            root_output.join(&label)
        } else {
            root_output.clone()
        };
        std::fs::create_dir_all(&output)?;
        mistralrs_quant::v100_gguf_iq_benchmark_reference(reference_run);
        eprintln!("IQ3_S rank={rank} run={label} reference={reference_run}");
        let mut cases = Vec::new();
        let diagnostic_prefill = std::env::var_os("GGUF_IQ_DIAGNOSTIC_PREFILL").is_some();
        let prompts = PROMPTS
            .iter()
            .take(if diagnostic_prefill { 1 } else { PROMPTS.len() })
            .map(|prompt| prompt.to_string())
            .chain(long_prompt_words()?.map(long_prompt))
            .collect::<Vec<_>>();
        for (case, prompt) in prompts.iter().enumerate() {
            let mut history = tokenizer
                .encode(prompt.as_str(), false)
                .map_err(|error| anyhow::anyhow!("tokenize: {error}"))?
                .get_ids()
                .to_vec();
            let prompt_len = history.len();
            let slot = {
                let mut cache = model.cache().hybrid();
                cache.reset()?;
                let slot = cache.allocate_seq(case)?;
                cache.install_sequence_state_indices(&[(case, slot)])?;
                slot
            };
            let mut rows = Vec::new();
            let mut offset = 0;
            for step in 0..=if diagnostic_prefill { 0 } else { DECODE_STEPS } {
                let columns = if step == 0 { prompt_len } else { 1 };
                let ids = Tensor::from_slice(&history[offset..], (1, columns), &device)?;
                let full = Tensor::from_slice(&history, (1, history.len()), &device)?;
                let offsets = [offset];
                let contexts = [(columns - 1, 1)];
                let positions = [history.len()];
                let flash = FlashParams::empty(true);
                let indices = Tensor::new(&[slot as u32], &device)?;
                let kind = if step == 0 {
                    RecurrentBatchKind::Prefill
                } else {
                    RecurrentBatchKind::Decode
                };
                let mut context =
                    ModelForwardContext::new(&offsets, &contexts, &positions, None, &flash)
                        .with_recurrent_metadata(Some(RecurrentMetadata::new(
                            kind,
                            indices,
                            Some(vec![slot as u32]),
                        )));
                let args = Qwen3VLVisionSpecificArgs {
                    input_ids_full: full,
                    pixel_values_videos: None,
                    image_grid_thw: None,
                    video_grid_thw: None,
                    rope_img_grid_thw: None,
                    rope_vid_grid_thw: None,
                    seqlens: vec![history.len()],
                    continuous_img_pad: vec![Vec::new()],
                    continuous_vid_pad: vec![Vec::new()],
                    image_hashes: Vec::new(),
                    video_hashes: Vec::new(),
                    packed_layout: None,
                    prompt_position_ids: None,
                };
                let _aligned = timing_barrier.sum_all_reduce(&timing_token)?;
                device.synchronize()?;
                let start = Instant::now();
                let logits = model.forward(&ids, None, Box::new(args), &mut context)?;
                device.synchronize()?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                let values = logits
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                anyhow::ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "non-finite full model logits"
                );
                let next = values
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                let filename = format!("rank{rank}-case{case}-step{step}.f32");
                let bytes = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                let logits_sha256 = format!("{:x}", Sha256::digest(&bytes));
                if !resident {
                    std::fs::write(output.join(&filename), bytes)?;
                }
                let metrics = if let Some(baseline) = &baseline {
                    let bytes = std::fs::read(baseline.join(&filename))?;
                    let expected = bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    let reference = CaseOutput {
                        vocab: expected.len(),
                        logits: expected,
                        targets: vec![next as usize],
                        batch: 1,
                        tokens: 1,
                        decode: step != 0,
                        elapsed_ms: 0.0,
                    };
                    let actual = CaseOutput {
                        vocab: values.len(),
                        logits: values,
                        targets: vec![next as usize],
                        batch: 1,
                        tokens: 1,
                        decode: step != 0,
                        elapsed_ms,
                    };
                    Some(match screening {
                        Screening::Enforce => compare(&actual, &reference)?,
                        Screening::Record => measure(&actual, &reference)?,
                    })
                } else {
                    None
                };
                rows.push(serde_json::json!({"step":step,"elapsed_ms":elapsed_ms,"next_token":next,"logits_sha256":logits_sha256,"metrics":metrics}));
                eprintln!(
                    "IQ3_S rank={rank} case={case} step={step} ms={elapsed_ms:.3} token={next}"
                );
                offset = history.len();
                let context_token = baseline_record.as_ref().map_or(next, |record| {
                    record["cases"][case]["generated_ids"][step]
                        .as_u64()
                        .unwrap() as u32
                });
                history.push(context_token);
                if Some(context_token) == eos {
                    break;
                }
            }
            let generated = &history[prompt_len..];
            let predicted = rows
                .iter()
                .map(|row| row["next_token"].as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            let text = tokenizer
                .decode(generated, false)
                .map_err(|error| anyhow::anyhow!("decode: {error}"))?;
            eprintln!("IQ3_S rank={rank} case={case} output={text:?}");
            cases.push(serde_json::json!({"case":case,"prompt":prompt,"prompt_tokens":prompt_len,"teacher_forced":baseline.is_some(),"generated_ids":generated,"predicted_ids":predicted,"generated_text":text,"steps":rows}));
            anyhow::ensure!(
                model.cache().hybrid().release_seq(case, slot)?,
                "model test lost its sequence slot"
            );
        }
        serde_json::to_writer_pretty(
            File::create_new(output.join(format!("rank{rank}.json")))?,
            &serde_json::json!({"rank":rank,"world":world,"rank_barrier_before_timing":true,"diagnostic_prefill_only":diagnostic_prefill,"resident_model":resident,"screening":screening.name(),"iq_formats":if reference_run { None } else { std::env::var("MISTRALRS_V100_GGUF_IQ_TYPES").ok() },"iq_backend":if reference_run { "reference".into() } else { std::env::var("MISTRALRS_V100_GGUF_IQ").unwrap_or_else(|_|"reference".into()) },"load_seconds":load_seconds,"cases":cases}),
        )?;
    }
    mistralrs_quant::v100_gguf_iq_benchmark_reference(false);
    Ok(())
}

#[test]
fn screening_modes_parse_and_reject_unknown_names() -> Result<()> {
    assert_eq!("enforce".parse::<Screening>()?, Screening::Enforce);
    assert_eq!("record".parse::<Screening>()?, Screening::Record);
    for name in ["", "Record", "enforce ", "off"] {
        assert!(name.parse::<Screening>().is_err());
    }
    Ok(())
}

#[test]
fn record_screening_measures_without_enforcing_limits() -> Result<()> {
    let output = |logits: Vec<f32>| CaseOutput {
        vocab: logits.len(),
        logits,
        targets: vec![2],
        batch: 1,
        tokens: 1,
        decode: true,
        elapsed_ms: 0.0,
    };
    let reference = output(vec![0.0, 1.0, 4.0]);
    let close = output(vec![0.0, 1.0, 4.001]);
    let far = output(vec![0.0, 1.0, 4.1]);
    assert!(measure(&close, &reference)?.within_frozen_limits);
    assert!(compare(&close, &reference).is_ok());
    let breach = measure(&far, &reference)?;
    assert!(!breach.within_frozen_limits && breach.normalized_l2 > LOGIT_L2_LIMIT);
    assert!(
        breach.max_absolute_error <= LOGIT_ABS_LIMIT && breach.flips_with_margin_at_least_one == 0
    );
    assert!(compare(&far, &reference).is_err());
    Ok(())
}

#[test]
#[ignore = "requires both complete 83.6 GB IQ3_S shards and four reserved SM70 devices"]
fn qwen4exp_iq3s_full_model() -> Result<()> {
    const TEST: &str = "gguf::v100_tests::qwen4exp_iq3s_full_model";
    let world = std::env::var(WORLD_ENV)
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()?;
    anyhow::ensure!(world == 4);
    let output = PathBuf::from(std::env::var(OUTPUT_ENV)?);
    std::fs::create_dir_all(&output)?;
    let paths = std::env::var(MODEL_ENV)?
        .split(';')
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let expected = [
        (
            54_817_524_224u64,
            "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
        ),
        (
            28_800_138_432u64,
            "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
        ),
    ];
    anyhow::ensure!(
        paths.len() == expected.len(),
        "both complete IQ3_S shards are required"
    );
    for (path, (bytes, hash)) in paths.iter().zip(expected) {
        let source: serde_json::Value =
            serde_json::from_reader(File::open(path.with_extension("source.json"))?)?;
        anyhow::ensure!(
            path.metadata()?.len() == bytes
                && source["full_file_sha256_verified"] == true
                && source["sha256"] == hash,
            "full pinned shard SHA256 verification is required before model qualification"
        );
    }
    if let Ok(rank) = std::env::var(RANK_ENV) {
        let rank = rank.parse::<usize>()?;
        let internal = serde_json::from_str::<Vec<std::ffi::c_char>>(&std::env::var(ID_ENV)?)?;
        let id = mistralrs_quant::Id::uninit(
            internal
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid NCCL id"))?,
        );
        if let Err(error) = qwen4exp_rank_run(rank, world, id) {
            eprintln!("IQ3_S rank {rank} failed: {error:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let id = serde_json::to_string(&mistralrs_quant::Id::new().internal().to_vec())?;
    let mut children = RankProcesses(Vec::new());
    for rank in 0..world {
        children.0.push(
            Command::new(std::env::current_exe()?)
                .args([
                    TEST,
                    "--ignored",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(RANK_ENV, rank.to_string())
                .env(ID_ENV, &id)
                .spawn()?,
        );
    }
    loop {
        let mut complete = 0;
        for (rank, child) in children.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                anyhow::ensure!(status.success(), "IQ3_S rank {rank} exited with {status}");
                complete += 1;
            }
        }
        if complete == world {
            break;
        }
        std::thread::sleep(CHILD_POLL_INTERVAL);
    }
    for (label, _) in qwen4exp_runs()? {
        let resident = !label.is_empty();
        let output = if resident {
            output.join(label)
        } else {
            output.clone()
        };
        let reference: serde_json::Value =
            serde_json::from_reader(File::open(output.join("rank0.json"))?)?;
        for rank in 1..world {
            let actual: serde_json::Value =
                serde_json::from_reader(File::open(output.join(format!("rank{rank}.json")))?)?;
            for (case, expected) in reference["cases"].as_array().unwrap().iter().enumerate() {
                anyhow::ensure!(
                    actual["cases"][case]["predicted_ids"] == expected["predicted_ids"],
                    "TP ranks disagree on predicted tokens"
                );
                for (step, _) in expected["steps"].as_array().unwrap().iter().enumerate() {
                    if resident {
                        let hash = expected["steps"][step]["logits_sha256"].as_str();
                        anyhow::ensure!(hash.is_some_and(|value| value.len() == 64));
                        anyhow::ensure!(
                            actual["cases"][case]["steps"][step]["logits_sha256"].as_str() == hash,
                            "TP rank {rank} logits hash differs at case {case} step {step}"
                        );
                    } else {
                        let expected =
                            std::fs::read(output.join(format!("rank0-case{case}-step{step}.f32")))?;
                        let actual = std::fs::read(
                            output.join(format!("rank{rank}-case{case}-step{step}.f32")),
                        )?;
                        anyhow::ensure!(
                            actual == expected,
                            "TP rank {rank} logits differ at case {case} step {step}"
                        );
                    }
                }
            }
        }
        serde_json::to_writer_pretty(
            File::create_new(output.join("tp4.json"))?,
            &serde_json::json!({"world":world,"rank_logits_identical":true,"cases":reference["cases"].as_array().unwrap().len()}),
        )?;
    }
    Ok(())
}
