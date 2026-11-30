#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

#[cfg(any(test, all(feature = "v100", feature = "nccl", target_os = "linux")))]
const MODEL_POSITIONS: [usize; 7] = [31, 32, 33, 34, 63, 64, 65];

#[derive(Clone, Parser)]
#[command(about = "Explicit host-session qualification; never starts an inference service")]
struct Arguments {
    #[arg(long, value_parser = ["operators", "model"])]
    mode: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, num_args = 2)]
    model_files: Vec<PathBuf>,
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value_t = 1650)]
    timeout_seconds: u64,
    #[arg(long, hide = true)]
    rank: Option<usize>,
}

pub(crate) fn run() -> Result<()> {
    let args = Arguments::parse();
    anyhow::ensure!(
        (1..=1800).contains(&args.timeout_seconds),
        "timeout must be 1..1800 seconds"
    );
    if args.mode == "operators" {
        anyhow::ensure!(
            args.rank.is_none(),
            "operator mode does not use model ranks"
        );
        return crate::paged_attention::session_snapshot::operator_validation::run_operators(
            &args.out,
        );
    }
    #[cfg(all(feature = "v100", feature = "nccl", target_os = "linux"))]
    return gpu::run(args);
    #[cfg(not(all(feature = "v100", feature = "nccl", target_os = "linux")))]
    anyhow::bail!(
        "real TP4 model validation requires Linux and features v100,nccl,host-session-validation"
    )
}

#[cfg(all(feature = "v100", feature = "nccl", target_os = "linux"))]
mod gpu {
    use std::{
        collections::HashMap,
        ffi::CString,
        fs::{self, File},
        io::Read,
        os::unix::{ffi::OsStrExt, process::CommandExt},
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        sync::{Arc, Mutex},
        thread,
        time::{Duration, Instant},
    };

    use anyhow::{Context, Result};
    use candle_core::{DType, Device, Tensor};
    use mistralrs_quant::{Comm, GgufArchive, GgufQ8Backend, GgufWeightSource, Id};
    use rand::SeedableRng;
    use rand_isaac::Isaac64Rng;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};

    use super::{Arguments, MODEL_POSITIONS};
    use crate::{
        device_map::DeviceMapSetting,
        paged_attention::{
            session_snapshot::{
                validation::{
                    collect_validation_tensors, tensor_bytes, write_blob, ValidationProbe,
                },
                HostSessionContext, HostSessionPauseInputs, PausedHostSession,
            },
            AttentionImplementation, CacheConfig, CacheEngine, KVCacheManager,
            KvSessionLayerLayout, KvSessionLayout, KvSessionPlan, MemoryGpuConfig,
            PagedAttentionConfig, PagedCacheType,
        },
        pipeline::{
            text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
            ModelForwardContext, MultimodalModel, MultimodalModelLoader, NormalLoadingMetadata,
            Qwen4ExpLoader, RecurrentBatchKind, RecurrentMetadata,
        },
        sampler::Sampler,
        sequence::{SeqStepType, Sequence, SequenceGroup, SequenceRecognizer, SequenceState},
        speculative::SpeculativeTargetMixin,
    };

    const WORLD: usize = 4;
    const STEPS: usize = 64;
    const PAGE: usize = 32;
    const CAPACITY: usize = 256;
    const SEQUENCE: usize = 1;
    const SEED: u64 = 77;
    const POLL: Duration = Duration::from_millis(20);
    const PHASE_TIMEOUT: Duration = Duration::from_secs(120);
    const LOAD_TIMEOUT: Duration = Duration::from_secs(1200);
    const INITIAL_FREE: u64 = 28 * 1024 * 1024 * 1024;
    const CASE_FREE: u64 = 512 * 1024 * 1024;
    const LEGS: [&str; 3] = ["control", "control_repeat", "restored"];

    fn write_json(path: &Path, value: &Value) -> Result<()> {
        let temporary = path.with_extension("tmp");
        fs::write(&temporary, serde_json::to_vec(value)?)?;
        fs::rename(temporary, path)?;
        Ok(())
    }

    fn read_json(path: &Path) -> Result<Value> {
        Ok(serde_json::from_reader(File::open(path)?)?)
    }

    fn free_space(path: &Path) -> Result<u64> {
        let path = CString::new(path.as_os_str().as_bytes())?;
        let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        anyhow::ensure!(
            unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } == 0,
            "statvfs failed"
        );
        let stat = unsafe { stat.assume_init() };
        Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
    }

    fn sha_file(path: &Path) -> Result<String> {
        let mut file = File::open(path)?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        loop {
            let bytes = file.read(&mut buffer)?;
            if bytes == 0 {
                break;
            }
            hash.update(&buffer[..bytes]);
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    fn blob(root: &Path, relative: &Path, bytes: &[u8]) -> Result<Value> {
        Ok(write_blob(root, relative, bytes)?)
    }

    struct Children(Vec<Child>);
    impl Drop for Children {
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

    struct Coordination {
        root: PathBuf,
        rank: usize,
        phase: usize,
    }
    impl Coordination {
        fn exchange(&mut self, kind: &str, token: Option<u32>) -> Result<Option<u32>> {
            let directory = self.root.join("coord");
            let ready = directory.join(format!("{:05}-rank{}.json", self.phase, self.rank));
            write_json(
                &ready,
                &json!({"phase":self.phase,"rank":self.rank,"kind":kind,"token":token}),
            )?;
            let go = directory.join(format!("{:05}-go.json", self.phase));
            let started = Instant::now();
            loop {
                if go.exists() {
                    let reply = read_json(&go)?;
                    self.phase += 1;
                    return Ok(reply["token"].as_u64().map(|value| value as u32));
                }
                anyhow::ensure!(
                    started.elapsed() < LOAD_TIMEOUT,
                    "coordinator did not release phase {}",
                    self.phase
                );
                thread::sleep(POLL);
            }
        }
    }

    fn validate_environment() -> Result<()> {
        for (name, expected) in [
            ("CUDA_VISIBLE_DEVICES", "4,5,6,7"),
            ("MISTRALRS_CUDA_GRAPHS", "0"),
        ] {
            anyhow::ensure!(
                std::env::var(name).as_deref() == Ok(expected),
                "{name} must be {expected}"
            );
        }
        if let Ok(floor) = std::env::var("MISTRALRS_V100_QSA_INDEXER_SPLIT_FLOOR") {
            anyhow::ensure!(floor == "64k", "QSA split floor must remain 64k");
        }
        anyhow::ensure!(
            mistralrs_quant::distributed::use_nccl(),
            "real TP4 validation requires NCCL enabled"
        );
        anyhow::ensure!(
            crate::v100::enabled(),
            "real Qwen4Exp validation requires the V100 backend enabled"
        );
        Ok(())
    }

    pub(super) fn run(args: Arguments) -> Result<()> {
        validate_environment()?;
        anyhow::ensure!(
            args.model_files.len() == 2 && args.model_files.iter().all(|path| path.is_file()),
            "two existing model shards required"
        );
        if let Some(rank) = args.rank {
            return rank_run(&args, rank);
        }
        anyhow::ensure!(!args.out.exists(), "fresh model output directory required");
        fs::create_dir_all(&args.out)?;
        anyhow::ensure!(
            free_space(&args.out)? >= INITIAL_FREE,
            "model qualification requires 28 GiB free evidence space"
        );
        fs::create_dir(args.out.join("coord"))?;
        let id = Id::new();
        write_json(
            &args.out.join("coord/nccl.json"),
            &json!(id.internal().to_vec()),
        )?;
        let mut children = Children(Vec::new());
        for rank in 0..WORLD {
            let directory = args.out.join(format!("rank{rank}"));
            fs::create_dir(&directory)?;
            let mut command = Command::new(std::env::current_exe()?);
            command
                .args(["--mode", "model", "--out"])
                .arg(&args.out)
                .arg("--model-files")
                .args(&args.model_files)
                .arg("--timeout-seconds")
                .arg(args.timeout_seconds.to_string())
                .arg("--rank")
                .arg(rank.to_string());
            if let Some(config) = &args.config {
                command.arg("--config").arg(config);
            }
            if let Some(tokenizer) = &args.tokenizer {
                command.arg("--tokenizer").arg(tokenizer);
            }
            command.stdout(Stdio::from(File::create(directory.join("stdout.log"))?));
            command.stderr(Stdio::from(File::create(directory.join("stderr.log"))?));
            let parent = std::process::id() as libc::pid_t;
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0
                        || libc::getppid() != parent
                    {
                        return Err(std::io::Error::other("model validation parent disappeared"));
                    }
                    Ok(())
                });
            }
            children.0.push(command.spawn()?);
        }
        let started = Instant::now();
        let mut phase = 0;
        let mut phase_started = Instant::now();
        loop {
            anyhow::ensure!(
                started.elapsed().as_secs() < args.timeout_seconds,
                "model qualification timed out"
            );
            let statuses = children
                .0
                .iter_mut()
                .map(Child::try_wait)
                .collect::<std::io::Result<Vec<_>>>()?;
            anyhow::ensure!(
                statuses.iter().flatten().all(|status| status.success()),
                "a model rank failed"
            );
            if statuses.iter().all(Option::is_some) {
                break;
            }
            let ready = (0..WORLD)
                .map(|rank| args.out.join(format!("coord/{phase:05}-rank{rank}.json")))
                .collect::<Vec<_>>();
            if ready.iter().all(|path| path.exists()) {
                let messages = ready
                    .iter()
                    .map(|path| read_json(path))
                    .collect::<Result<Vec<_>>>()?;
                anyhow::ensure!(
                    messages
                        .iter()
                        .all(|message| message["kind"] == messages[0]["kind"]),
                    "rank phases diverged"
                );
                anyhow::ensure!(
                    messages
                        .iter()
                        .all(|message| message["token"] == messages[0]["token"]),
                    "rank sampled tokens diverged"
                );
                write_json(
                    &args.out.join(format!("coord/{phase:05}-go.json")),
                    &json!({"token":messages[0]["token"]}),
                )?;
                phase += 1;
                phase_started = Instant::now();
            }
            anyhow::ensure!(
                phase_started.elapsed()
                    < if phase == 1 {
                        LOAD_TIMEOUT
                    } else {
                        PHASE_TIMEOUT
                    },
                "rank phase {phase} timed out"
            );
            thread::sleep(POLL);
        }
        let records = (0..WORLD)
            .map(|rank| read_json(&args.out.join(format!("rank{rank}/cases.json"))))
            .collect::<Result<Vec<_>>>()?;
        let storage = (0..WORLD)
            .map(|rank| read_json(&args.out.join(format!("rank{rank}/qsa-storage.json"))))
            .collect::<Result<Vec<_>>>()?;
        anyhow::ensure!(
            storage.iter().all(|value| value == &storage[0]),
            "QSA storage differs across ranks"
        );
        let mut cases = Vec::new();
        for position in MODEL_POSITIONS {
            for sampling in ["greedy", "seeded"] {
                let id = format!("p{position}-{sampling}");
                let ranks = records
                    .iter()
                    .map(|record| {
                        record
                            .as_array()
                            .and_then(|cases| cases.iter().find(|case| case["id"] == id))
                            .and_then(|case| case.get("rank_result"))
                            .cloned()
                            .context("missing model rank case")
                    })
                    .collect::<Result<Vec<_>>>()?;
                cases.push(
                    json!({"id":id,"computed_tokens":position,"sampling":sampling,"ranks":ranks}),
                );
            }
        }
        write_json(
            &args.out.join("report.json"),
            &json!({
                "schema_version":1,"evidence_kind":"gpu","scope":"full_model",
                "config":{"physical_gpu_ids":[4,5,6,7],"logical_gpu_ids":[0,1,2,3],"ple_lookup_ways":4,
                    "qsa_split_floor":65536,"cuda_graphs":false,"expected_steps":STEPS,
                    "binary_sha256":sha_file(&std::env::current_exe()?)?,
                    "qsa_storage":storage[0]},
                "execution":{"timed_out":false,"exit_code":0,"cleanup":{"completed":true,"remaining_processes":0,"errors":[]}},
                "cases":cases,
            }),
        )?;
        Ok(())
    }

    fn rank_run(args: &Arguments, rank: usize) -> Result<()> {
        anyhow::ensure!(rank < WORLD, "invalid model rank");
        let mut control = Coordination {
            root: args.out.clone(),
            rank,
            phase: 0,
        };
        control.exchange("connect", None)?;
        let bytes: Vec<std::ffi::c_char> =
            serde_json::from_value(read_json(&args.out.join("coord/nccl.json"))?)?;
        let id = Id::uninit(
            bytes
                .try_into()
                .map_err(|_| anyhow::anyhow!("bad NCCL id"))?,
        );
        let archive = Arc::new(GgufArchive::open(args.model_files.clone())?);
        let tokenizer = match &args.tokenizer {
            Some(path) => tokenizers::Tokenizer::from_file(path)
                .map_err(|error| anyhow::anyhow!("tokenizer: {error}"))?,
            None => {
                crate::gguf::convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer
            }
        };
        let external = args.config.as_ref().map(fs::read_to_string).transpose()?;
        let config = crate::gguf::qwen4exp::prepare_qwen4exp_config(external.as_deref(), &archive)?;
        let config = Qwen4ExpLoader.runtime_config(&config, Some(CAPACITY))?;
        write_json(
            &args.out.join(format!("rank{rank}/model-metadata.json")),
            &json!({
                "config":serde_json::from_str::<Value>(&config)?,
                "config_sha256":format!("{:x}",Sha256::digest(config.as_bytes())),
                "model_shards":args.model_files.iter().map(|path| Ok(json!({"name":path.file_name().context("shard filename")?.to_string_lossy(),"bytes":fs::metadata(path)?.len()}))).collect::<Result<Vec<_>>>()?,
                "loader":"Qwen4ExpLoader", "driver":"direct_synchronous_model_forward", "dtype":"f16",
                "sampler":"actual_Sampler_cpu_f32", "ignore_eos":true, "decode_steps":STEPS,
            }),
        )?;
        let layers = serde_json::from_str::<Value>(&config)?["text_config"]["num_hidden_layers"]
            .as_u64()
            .context("model layer count")? as usize;
        let device = Device::new_cuda_with_stream(rank)?;
        let comm = Arc::new(Comm::from_device(id, &device, rank, WORLD)?);
        let mapper = DeviceMapSetting::Nccl {
            nm_device: device.clone(),
            comm,
        }
        .into_mapper(layers, &device, None, std::slice::from_ref(&device))?;
        let bindings = crate::gguf::qwen4exp::build_qwen4exp_bindings(&archive)?;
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
        let mut model = Qwen4ExpLoader.load(
            &config,
            source.sharded_var_builder(device.clone()),
            metadata,
            AttentionImplementation::PagedAttention,
        )?;
        model.configure_paged_aux(
            PagedAttentionConfig::new(
                Some(PAGE),
                MemoryGpuConfig::ContextSize(CAPACITY),
                PagedCacheType::Native,
            )?
            .with_serving_capacity(1)?,
        )?;
        model.disable_recurrent_decode_deferred_storage()?;
        anyhow::ensure!(
            !model.has_speculative_proposer(),
            "model validation requires disabled MTP"
        );
        let config = model.model_config();
        let cache_config = CacheConfig {
            block_size: PAGE,
            num_gpu_blocks: CAPACITY / PAGE + 2,
            cache_type: PagedCacheType::Native,
            kv_cache_group_ids: vec![0],
        };
        let engine = CacheEngine::new(
            config.as_ref(),
            &cache_config,
            DType::F16,
            &device,
            vec![None; config.num_layers()],
        )?;
        control.exchange("loaded", None)?;
        let prompt_base = tokenizer
            .encode(
                "The river crosses the garden beside a stone bridge. Explain this scene briefly.",
                false,
            )
            .map_err(|error| anyhow::anyhow!("tokenize: {error}"))?
            .get_ids()
            .to_vec();
        anyhow::ensure!(!prompt_base.is_empty(), "empty prompt vocabulary");
        let mut cases = Vec::new();
        let mut qsa_storage = None;
        for position in MODEL_POSITIONS {
            for sampling in ["greedy", "seeded"] {
                anyhow::ensure!(
                    free_space(&args.out)? >= CASE_FREE,
                    "insufficient evidence disk space before case"
                );
                let id = format!("p{position}-{sampling}");
                let prompt = (0..position)
                    .map(|index| prompt_base[index % prompt_base.len()])
                    .collect::<Vec<_>>();
                let mut legs = serde_json::Map::new();
                let mut probe_result = json!({"states":[],"guards":[]});
                for leg in LEGS {
                    control.exchange(&format!("{id}:{leg}:begin"), None)?;
                    let mut manager =
                        KVCacheManager::new(cache_config.num_gpu_blocks, PAGE, false, vec![0]);
                    manager
                        .allocate_slots(SEQUENCE, CAPACITY - 1, &[])
                        .context("KV pages exhausted")?;
                    for (key, value) in engine.get_kv_cache().iter() {
                        if key.elem_count() != 0 {
                            key.zero_set()?;
                        }
                        if value.elem_count() != 0 {
                            value.zero_set()?;
                        }
                    }
                    let slot = {
                        let mut recurrent = model.cache().hybrid();
                        recurrent.reset()?;
                        let slot = recurrent.allocate_seq(SEQUENCE)?;
                        recurrent.install_sequence_state_indices(&[(SEQUENCE, slot)])?;
                        for cache in &recurrent.caches {
                            if let Some(pool) = cache.as_recurrent_pool() {
                                pool.conv_state.zero_set()?;
                                pool.recurrent_state.zero_set()?;
                            }
                        }
                        slot
                    };
                    let mut sequence = sequence(prompt.clone(), sampling, layers)?;
                    sequence.set_recurrent_state_idx(Some(slot));
                    let logits = forward(&*model, &engine, &manager, &device, &sequence, 0, true)?;
                    sequence.set_num_computed_tokens(position);
                    sequence.set_state(SequenceState::RunningCompletion);
                    let token = sample(&mut sequence, logits, position, &tokenizer)?;
                    let metadata = model
                        .host_session_auxiliary_owner()
                        .context("QSA owner missing")?
                        .host_session_validation_metadata(&context(
                            &engine, &manager, &sequence,
                        )?)?;
                    let layers = metadata
                        .as_array()
                        .context("QSA layer metadata must be an array")?;
                    let tail = layers
                        .first()
                        .and_then(|layer| layer["metadata"]["raw_tail"].as_bool())
                        .context("QSA storage metadata missing")?;
                    anyhow::ensure!(
                        layers
                            .iter()
                            .all(|layer| layer["metadata"]["raw_tail"].as_bool() == Some(tail)),
                        "mixed QSA layer storage"
                    );
                    let actual = if tail { "tail" } else { "raw" };
                    if let Some(previous) = qsa_storage {
                        anyhow::ensure!(
                            previous == actual,
                            "QSA storage changed between validation legs"
                        );
                    } else {
                        qsa_storage = Some(actual);
                        write_json(
                            &args.out.join(format!("rank{rank}/qsa-storage.json")),
                            &json!(actual),
                        )?;
                    }
                    control.exchange(&format!("{id}:{leg}:prefill"), Some(token))?;
                    if leg == "restored" {
                        let context = context(&engine, &manager, &sequence)?;
                        let auxiliary = model
                            .host_session_auxiliary_owner()
                            .context("Qwen4Exp auxiliary owner missing")?;
                        let cpu_before = sequence.host_session_validation_witness()?;
                        let metadata_before =
                            auxiliary.host_session_validation_metadata(&context)?;
                        let paused = PausedHostSession::capture(HostSessionPauseInputs {
                            sequence: &mut sequence,
                            context: context.clone(),
                            kv_cache: &engine,
                            kv_manager: &manager,
                            recurrent: model.cache().hybrid(),
                            auxiliary,
                        })?;
                        let relative = PathBuf::from(format!("rank{rank}/{id}/probe"));
                        let mut probe = ValidationProbe::capture(
                            paused.validation_tensors()?,
                            &args.out,
                            &relative,
                        )?;
                        probe.perturb()?;
                        probe.record_perturbed()?;
                        anyhow::ensure!(
                            paused.validation_cpu_state()? == cpu_before,
                            "probe changed CPU sequence state"
                        );
                        paused.resume()?;
                        anyhow::ensure!(
                            sequence.host_session_validation_witness()? == cpu_before,
                            "resume changed CPU sequence state"
                        );
                        anyhow::ensure!(
                            auxiliary.host_session_validation_metadata(&context)?
                                == metadata_before,
                            "resume changed auxiliary owner/progress"
                        );
                        let current = collect_validation_tensors(
                            &context,
                            &engine,
                            &model.cache().hybrid(),
                            auxiliary,
                        )?;
                        probe_result = probe.finish(current)?;
                        blob(&args.out, &relative.join("cpu-before.json"), &cpu_before)?;
                        blob(
                            &args.out,
                            &relative.join("cpu-after.json"),
                            &sequence.host_session_validation_witness()?,
                        )?;
                    }
                    control.exchange(&format!("{id}:{leg}:resume-boundary"), None)?;
                    let mut steps = Vec::new();
                    for index in 0..STEPS {
                        let offset = sequence.num_computed_tokens();
                        let logits = forward(
                            &*model, &engine, &manager, &device, &sequence, offset, false,
                        )?;
                        let bytes = tensor_bytes(&logits)?;
                        let dtype = format!("{:?}", logits.dtype()).to_lowercase();
                        let shape = logits.dims().to_vec();
                        sequence.set_num_computed_tokens(offset + 1);
                        let token = sample(&mut sequence, logits, position, &tokenizer)?;
                        let directory = PathBuf::from(format!("rank{rank}/{id}/{leg}"));
                        let cpu = cpu_witness(&*model, &engine, &manager, &sequence)?;
                        let record = json!({"index":index,"token":token,"logits_dtype":dtype,"logits_shape":shape,
                            "logits":blob(&args.out,&directory.join(format!("step{index:03}.{dtype}")),&bytes)?,
                            "cpu_state":blob(&args.out,&directory.join(format!("step{index:03}.cpu.json")),&cpu)?});
                        if leg != "control" {
                            let expected = legs
                                .get("control")
                                .and_then(Value::as_array)
                                .and_then(|steps| steps.get(index))
                                .context("missing control step")?;
                            let expected_logits = expected["logits"]["path"]
                                .as_str()
                                .context("missing control logits")?;
                            let expected_cpu = expected["cpu_state"]["path"]
                                .as_str()
                                .context("missing control CPU witness")?;
                            anyhow::ensure!(expected["token"].as_u64() == Some(u64::from(token)) && fs::read(args.out.join(expected_logits))? == bytes && fs::read(args.out.join(expected_cpu))? == cpu,
                                "{id} {leg} step {index} differs byte-for-byte from control; stopping qualification");
                        }
                        steps.push(record);
                        control.exchange(&format!("{id}:{leg}:step{index}"), Some(token))?;
                    }
                    legs.insert(leg.to_string(), Value::Array(steps));
                    model.cache().hybrid().release_seq(SEQUENCE, slot)?;
                }
                cases.push(json!({"id":id,"rank_result":{"rank":rank,"legs":legs,"states":probe_result["states"],"guards":probe_result["guards"]}}));
                write_json(
                    &args.out.join(format!("rank{rank}/cases.json")),
                    &Value::Array(cases.clone()),
                )?;
            }
        }
        control.exchange("finished", None)?;
        Ok(())
    }

    fn sequence(tokens: Vec<u32>, sampling: &str, layers: usize) -> Result<Sequence> {
        let (sender, _receiver) = tokio::sync::mpsc::channel(1);
        let sampler = Sampler::new(
            if sampling == "greedy" {
                None
            } else {
                Some(0.8)
            },
            0,
            None,
            None,
            None,
            None,
            None,
            32,
            1.,
            0.,
            HashMap::new(),
            vec![],
        )?;
        Ok(Sequence::new_waiting(
            tokens,
            "fixed generated token prompt".into(),
            SEQUENCE,
            0,
            layers,
            sender,
            sampler,
            vec![],
            vec![],
            None,
            false,
            false,
            Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
                1, false, true, None,
            ))),
            0,
            0,
            SequenceRecognizer::None,
            None,
            None,
            None,
            None,
            None,
            Some(PAGE),
            None,
            None,
            SeqStepType::PromptAndDecode,
            None,
            None,
            None,
            false,
            true,
            vec![],
            Some(SEED),
        ))
    }

    fn sample(
        sequence: &mut Sequence,
        logits: Tensor,
        prompt_len: usize,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<u32> {
        let fallback = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(SEED)));
        let result = sequence.sampler().sample(
            logits.to_dtype(DType::F32)?.flatten_all()?,
            sequence.get_toks(),
            prompt_len,
            false,
            sequence.sampling_rng(&fallback),
            false,
            false,
        )?;
        let token = result.token;
        let bytes = tokenizer
            .decode(&[token], false)
            .map_err(|error| anyhow::anyhow!("decode: {error}"))?
            .into_bytes();
        sequence.add_token(result, bytes, None);
        Ok(token)
    }

    fn context(
        engine: &CacheEngine,
        manager: &KVCacheManager,
        sequence: &Sequence,
    ) -> Result<HostSessionContext> {
        let layers = engine
            .get_kv_cache()
            .iter()
            .enumerate()
            .filter_map(|(layer, (key, _))| {
                (key.dims()[0] != 0).then_some(KvSessionLayerLayout {
                    layer,
                    layout: KvSessionLayout::Standard,
                })
            })
            .collect();
        let computed = sequence.num_computed_tokens();
        Ok(HostSessionContext {
            sequence_id: SEQUENCE,
            slot_idx: sequence
                .recurrent_state_idx()
                .context("missing recurrent slot")?,
            kv: KvSessionPlan {
                block_size: PAGE,
                computed_tokens: computed,
                block_ids: manager
                    .get_block_ids(SEQUENCE)
                    .context("missing request pages")?[..computed.div_ceil(PAGE)]
                    .to_vec(),
                layers,
            },
        })
    }

    fn cpu_witness(
        model: &dyn MultimodalModel,
        engine: &CacheEngine,
        manager: &KVCacheManager,
        sequence: &Sequence,
    ) -> Result<Vec<u8>> {
        let context = context(engine, manager, sequence)?;
        let auxiliary = model
            .host_session_auxiliary_owner()
            .context("missing QSA owner")?;
        Ok(serde_json::to_vec(&json!({
            "sequence":serde_json::from_slice::<Value>(&sequence.host_session_validation_witness()?)?,
            "auxiliary":auxiliary.host_session_validation_metadata(&context)?,
        }))?)
    }

    fn forward(
        model: &dyn MultimodalModel,
        engine: &CacheEngine,
        manager: &KVCacheManager,
        device: &Device,
        sequence: &Sequence,
        offset: usize,
        prompt: bool,
    ) -> Result<Tensor> {
        let history = sequence.get_toks();
        let columns = history.len() - offset;
        let ids = Tensor::from_slice(&history[offset..], (1, columns), device)?;
        let mut paged = PagedAttentionInputMetadata::dummy(device)?;
        let locations = device.location();
        let blocks = manager
            .get_block_table(SEQUENCE, CAPACITY / PAGE)
            .context("missing block table")?;
        let block_table = Tensor::from_vec(blocks, (1, CAPACITY / PAGE), device)?;
        let lengths = Tensor::new(&[history.len() as u32], device)?;
        let mappings = manager
            .get_slot_mapping(SEQUENCE, offset, columns)
            .context("missing slot mapping")?;
        paged.block_tables = Some(HashMap::from([(locations, block_table.clone())]));
        paged.full_block_tables = paged.block_tables.clone();
        paged.context_lens = Some(HashMap::from([(locations, lengths)]));
        paged.full_context_lens = paged.context_lens.clone();
        paged.block_size = Some(PAGE);
        paged.paged_context_lens_cpu = Some(vec![history.len()]);
        paged.full_paged_context_lens_cpu = paged.paged_context_lens_cpu.clone();
        paged.slot_mappings =
            HashMap::from([(locations, Tensor::from_vec(mappings, columns, device)?)]);
        paged.max_context_len = Some(history.len());
        paged.full_max_context_len = paged.max_context_len;
        paged.is_first_prompt_chunk = prompt;
        paged.is_final_prompt_chunk = true;
        paged.query_lens = prompt.then_some(vec![columns]);
        paged.prefill_attention_heads = model.config().num_attn_heads;
        paged.prefill_key_value_heads = model.config().num_kv_heads;
        paged.prefill_head_dim = model.config().k_head_dim;
        let offsets = [offset];
        let contexts = [(columns - 1, 1)];
        let positions = [history.len()];
        let flash = FlashParams::empty(true);
        let indices = Tensor::new(
            &[sequence
                .recurrent_state_idx()
                .context("missing state slot")? as u32],
            device,
        )?;
        let caches = engine.get_kv_cache();
        let mut context = ModelForwardContext::new(
            &offsets,
            &contexts,
            &positions,
            Some((&caches, &paged)),
            &flash,
        )
        .with_recurrent_metadata(Some(RecurrentMetadata::new(
            if prompt {
                RecurrentBatchKind::Prefill
            } else {
                RecurrentBatchKind::Decode
            },
            indices,
            Some(vec![sequence.recurrent_state_idx().unwrap() as u32]),
        )));
        let args = model.default_model_specific_args(&ids);
        let logits = model.forward(&ids, None, args, &mut context)?;
        device.synchronize()?;
        let host = logits
            .flatten_all()?
            .detach()
            .force_contiguous()?
            .to_device(&Device::Cpu)?;
        anyhow::ensure!(
            host.to_dtype(DType::F32)?
                .to_vec1::<f32>()?
                .iter()
                .all(|value| value.is_finite()),
            "non-finite model logits"
        );
        Ok(host)
    }
}

#[cfg(test)]
mod tests {
    use super::MODEL_POSITIONS;

    #[test]
    fn model_positions_cover_tail_residues_and_page_boundaries() {
        for residue in 0..4 {
            assert!(MODEL_POSITIONS
                .iter()
                .any(|position| position % 4 == residue));
        }
        for boundary in [32, 64] {
            for position in [boundary - 1, boundary, boundary + 1] {
                assert!(MODEL_POSITIONS.contains(&position));
            }
        }
        assert_eq!(MODEL_POSITIONS.len() * 2, 14);
    }
}
