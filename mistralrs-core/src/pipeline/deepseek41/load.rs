//! Builds the pipeline from a bound GGUF: this rank's communicator and devices, the layers of its stage, the Engram
//! table and the vision tower.

use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};

use anyhow::{ensure, Result};
use candle_core::{DType, Device};
use mistralrs_quant::{Comm, GgufArchive, GgufBindingMap, GgufWeightSource, Id};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::info;

use super::{
    inputs::Deepseek41StepProcessor,
    options::{Deepseek41Backend, Deepseek41Options},
    pipeline::{dummy_cache, Deepseek41Pipeline},
    plan::{handoff_spec, segment_for, DEFAULT_MAX_SEQ_LEN},
    runner::{Deepseek41Runner, SpanEncoder, VitEncoder},
};
use crate::{
    distributed,
    gguf::deepseek41::open_engram,
    models::deepseek41::{
        attn::{AttnBackend, FastOptions},
        config::{Deepseek41Config, ExpertTpPolicy, HostExperts, SegmentSpec},
        fast::{FfnBackend, Observe},
        load::LoadOptions,
        model::Deepseek41Model,
    },
    paged_attention::{KvCacheLayout, ModelConfigMetadata},
    pipeline::{
        chat_template::{calculate_eos_tokens, GenerationConfig},
        llg::build_llg_factory,
        ChatTemplate, GeneralMetadata, Modalities, ModelKind, Pipeline, SupportedModality,
    },
    pipeline_parallel::pipeline_stage,
    vision_models::deepseek41_vit::{
        DeepSeekVit, DeepSeekVitConfig, ImageProcessorConfig, VitPrecision,
    },
};

#[cfg(feature = "v100")]
const DENSE_KERNEL_ENV: &str = "MISTRALRS_V100_DSV41_DENSE_KERNEL";
const INDEX_TILE_ENV: &str = "MISTRALRS_V100_DSV41_INDEX_TILE_ROWS";
const INDEX_TILE_CHOICES: [usize; 3] = [64, 128, 256];
const LONG_CTX_128K_THRESHOLD: usize = 65_536;
const LONG_CTX_256K_THRESHOLD: usize = 131_072;
const TILE_ROWS_128K: usize = 128;
const TILE_ROWS_256K: usize = 64;
const ACTIVE_RAM_ENV: &str = "MISTRALRS_V100_DSV41_ACTIVE_RAM";

pub struct LoadArgs<'a> {
    pub archive: Arc<GgufArchive>,
    pub model_files: &'a [PathBuf],
    pub mmproj_files: &'a [PathBuf],
    pub config: Deepseek41Config,
    pub bindings: GgufBindingMap,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub generation_config: Option<GenerationConfig>,
    pub model_id: String,
    pub kind: ModelKind,
    pub max_model_len: Option<usize>,
    pub options: Deepseek41Options,
}

/// This process's device and its communicator in the tensor-parallel group of its stage.
pub(crate) fn rank_device(engine_device: &Device) -> Result<(Device, Arc<Comm>)> {
    let world = distributed::tensor_parallel_size();
    let device = if world > 1 {
        Device::new_cuda(distributed::tensor_parallel_rank())?
    } else {
        engine_device.clone()
    };
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = &device {
        unsafe { dev.disable_event_tracking() };
    }
    let comm = if world > 1 {
        distributed::establish_tensor_parallel_comm(&device, 1, world, false)?
    } else {
        Comm::from_device(Id::new(), &device, 0, 1)?
    };
    Ok((device, Arc::new(comm)))
}

fn vision_config(
    mmproj_files: &[PathBuf],
    precision: Option<VitPrecision>,
) -> Result<Option<(Arc<GgufArchive>, ImageProcessorConfig, VitPrecision)>> {
    let Some(precision) = precision else {
        return Ok(None);
    };
    if mmproj_files.is_empty() {
        return Ok(None);
    }
    let archive = Arc::new(GgufArchive::open(mmproj_files)?);
    let config = DeepSeekVitConfig::from_gguf(&archive)?;
    Ok(Some((archive, config.image_processor(), precision)))
}

fn fast_options(max_positions: usize, tile: Option<&std::ffi::OsStr>) -> Result<FastOptions> {
    let mut options = FastOptions {
        max_positions,
        ..Default::default()
    };
    if let Some(tile) = tile {
        let rows = tile.to_str().and_then(|value| value.parse::<usize>().ok());
        ensure!(
            rows.is_some_and(|rows| INDEX_TILE_CHOICES.contains(&rows)),
            "{INDEX_TILE_ENV} must be 64, 128 or 256"
        );
        options.index_tile = rows.unwrap();
    } else {
        options.index_tile = if max_positions > LONG_CTX_256K_THRESHOLD {
            TILE_ROWS_256K
        } else if max_positions > LONG_CTX_128K_THRESHOLD {
            TILE_ROWS_128K
        } else {
            options.index_tile
        };
    }
    Ok(options)
}

pub fn load_pipeline(
    args: LoadArgs<'_>,
    engine_device: &Device,
) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
    let (device, comm) = rank_device(engine_device)?;
    Ok(Arc::new(Mutex::new(assemble(args, device, comm)?)))
}

pub(crate) struct AssembleModelArgs {
    pub model: Deepseek41Model,
    pub config: Deepseek41Config,
    pub segment: SegmentSpec,
    pub model_files: Vec<PathBuf>,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub generation_config: Option<GenerationConfig>,
    pub model_id: String,
    pub kind: ModelKind,
    pub max_model_len: Option<usize>,
    pub options: Deepseek41Options,
    pub device: Device,
    pub comm: Arc<Comm>,
    pub prefix_cache: Option<crate::models::deepseek41::prefix_cache::TwoTierKvPrefixCache>,
}

struct PipelineBuildArgs<'a> {
    model: Deepseek41Model,
    config: Deepseek41Config,
    loaded_layers: usize,
    max_seq_len: usize,
    encoder: Option<Box<dyn SpanEncoder>>,
    image_config: Option<ImageProcessorConfig>,
    model_files: &'a [PathBuf],
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    generation_config: Option<GenerationConfig>,
    model_id: String,
    kind: ModelKind,
    options: Deepseek41Options,
    comm: Arc<Comm>,
    active_ram: bool,
    prefix_cache: Option<crate::models::deepseek41::prefix_cache::TwoTierKvPrefixCache>,
}

fn validate_assemble_options(
    options: &Deepseek41Options,
    config: &Deepseek41Config,
    stage_none: bool,
    comm: &Comm,
    loaded_layers: usize,
) -> Result<bool> {
    ensure!(
        options.decode != crate::Deepseek41Decode::Graph
            || (options.attention == Deepseek41Backend::Fast
                && options.ffn == Deepseek41Backend::Fast),
        "graph decode needs attention=fast and ffn=fast"
    );
    ensure!(
        loaded_layers <= config.num_hidden_layers,
        "{loaded_layers} layers asked for, the model has {}",
        config.num_hidden_layers
    );
    let active_ram = std::env::var_os(ACTIVE_RAM_ENV).is_some_and(|value| value == "1");
    if active_ram {
        ensure!(
            cfg!(all(feature = "v100", feature = "nccl"))
                && stage_none
                && comm.world_size() == 4
                && options.dspark.is_some(),
            "{ACTIVE_RAM_ENV}=1 requires native DSpark with NCCL on four ranks"
        );
    }
    #[cfg(feature = "v100")]
    ensure!(
        options.dspark.is_some() || !Deepseek41Runner::dspark_profile_requested(),
        "DSV41_DSPARK_PROFILE requires a configured DSpark draft model"
    );
    if options.dspark.is_some() {
        ensure!(
            options.decode == crate::Deepseek41Decode::Eager
                && options.attention == Deepseek41Backend::Fast
                && options.ffn == Deepseek41Backend::Fast,
            "DSpark requires attention=fast, ffn=fast and decode=eager"
        );
        ensure!(
            stage_none && loaded_layers == config.num_hidden_layers,
            "DSpark requires the complete target model without pipeline parallelism"
        );
        #[cfg(not(feature = "v100"))]
        anyhow::bail!("native DSpark requires the v100 feature");
    }
    if let Some(first) = options.host_experts_from {
        ensure!(
            first <= config.num_hidden_layers,
            "host-experts-from={first} exceeds the {} model layers",
            config.num_hidden_layers
        );
    }
    Ok(active_ram)
}

fn build_attention(options: &Deepseek41Options, max_seq_len: usize) -> Result<AttnBackend> {
    match options.attention {
        Deepseek41Backend::Reference => Ok(AttnBackend::Reference),
        Deepseek41Backend::Fast => {
            let fast = fast_options(max_seq_len, std::env::var_os(INDEX_TILE_ENV).as_deref())?;
            info!(target: "dsv41_memory", index_tile_rows = fast.index_tile, "DeepSeek-V4.1 index tile selected");
            Ok(AttnBackend::Fast(fast))
        }
    }
}

fn configure_model(
    model: Deepseek41Model,
    attention: AttnBackend,
    options: &Deepseek41Options,
    device: &Device,
) -> Result<Deepseek41Model> {
    let model = model
        .with_attention(attention)?
        .with_ffn_backend(
            match options.ffn {
                Deepseek41Backend::Reference => FfnBackend::Reference,
                Deepseek41Backend::Fast => FfnBackend::Fast,
            },
            Observe::Off,
        )?
        .with_decode_mode(options.decode)?;
    device.synchronize()?;
    Ok(model)
}

/// Loads this rank's share of the model on `device` and wraps it in a pipeline.
pub fn assemble(args: LoadArgs<'_>, device: Device, comm: Arc<Comm>) -> Result<Deepseek41Pipeline> {
    let LoadArgs {
        archive,
        model_files,
        mmproj_files,
        config,
        bindings,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        max_model_len,
        options,
    } = args;
    let loaded_layers = options
        .layers
        .map_or(config.num_hidden_layers, NonZeroUsize::get);
    let stage = pipeline_stage();
    let mapped_host_experts = crate::models::deepseek41::load::mapped_host_experts_requested();
    if mapped_host_experts {
        ensure!(
            stage.is_none()
                && options.attention == Deepseek41Backend::Fast
                && options.ffn == Deepseek41Backend::Fast
                && options.decode == crate::Deepseek41Decode::Eager
                && options.host_pages == super::options::Deepseek41HostPages::Base,
            "mapped host experts require eager fast attention and FFN, base host pages and no pipeline stages"
        );
    }
    let active_ram =
        validate_assemble_options(&options, &config, stage.is_none(), &comm, loaded_layers)?;
    let spec = segment_for(stage, loaded_layers)?;
    let max_seq_len = max_model_len
        .unwrap_or(DEFAULT_MAX_SEQ_LEN)
        .min(config.max_position_embeddings);
    let attention = build_attention(&options, max_seq_len)?;
    info!(
        "DeepSeek-V4.1 rank {} of {}: layers {:?}{}{}",
        comm.rank(),
        comm.world_size(),
        spec.layers(),
        if spec.has_embed { ", embedding" } else { "" },
        if spec.has_head { ", output head" } else { "" },
    );

    #[allow(unused_mut)]
    let mut source = GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?;
    #[cfg(feature = "v100")]
    {
        let fast =
            options.attention == Deepseek41Backend::Fast || options.ffn == Deepseek41Backend::Fast;
        source = source.with_v100_q8_backend(if fast {
            mistralrs_quant::GgufQ8Backend::Auto
        } else {
            mistralrs_quant::GgufQ8Backend::Reference
        })?;
        if fast {
            let dense_kernel = match std::env::var(DENSE_KERNEL_ENV) {
                Ok(value) => value.parse()?,
                Err(std::env::VarError::NotPresent) => mistralrs_quant::GgufDenseKernel::Dsv41,
                Err(error) => return Err(error.into()),
            };
            info!(?dense_kernel, "DeepSeek-V4.1 dense kernel selected");
            source = source.with_v100_iq_policy(
                mistralrs_quant::GgufIqPolicy::new(
                    mistralrs_quant::GgufIqProfile::TensorCoreGemvAll,
                )
                .with_prefill(mistralrs_quant::GgufPrefillGemm::Tile)
                .with_dense_kernel(dense_kernel)
                .with_compact_memory(options.memory == super::options::Deepseek41Memory::Compact)
                .with_host_pages(options.host_pages),
            );
        }
    }
    let source = Arc::new(source);
    let engram = match &config.engram {
        Some(engram) if engram.layer_ids.iter().any(|&layer| spec.contains(layer)) => {
            Some(open_engram(&archive, model_files, engram)?)
        }
        _ => None,
    };
    let model = Deepseek41Model::load(
        &config,
        source.sharded_var_builder(device.clone()),
        &comm,
        spec,
        LoadOptions {
            act: if device.is_cpu() {
                DType::F32
            } else {
                DType::F16
            },
            engram,
            host_cache_slots: options.host_cache_slots,
            host_cache_backend: options.host_cache_backend,
            expert_tp: ExpertTpPolicy::from_env(),
            host_experts: options
                .host_experts_from
                .map_or(HostExperts::None, HostExperts::FromLayer),
        },
    )
    .and_then(|model| configure_model(model, attention, &options, &device));
    let model = match model {
        Err(error) if mapped_host_experts && comm.world_size() > 1 => {
            distributed::group_fail_stop(&format!("mapped expert model startup failed: {error:#}"))
        }
        model => model?,
    };

    let vision = vision_config(mmproj_files, options.vision)?;
    let image_config = vision.as_ref().map(|(_, config, _)| *config);
    let encoder: Option<Box<dyn SpanEncoder>> = match vision {
        Some((mmproj, _, precision)) if spec.has_embed => {
            let (vit, _) = DeepSeekVit::from_gguf(mmproj, &device, precision)?;
            Some(Box::new(VitEncoder(vit)))
        }
        _ => None,
    };
    assemble_pipeline(PipelineBuildArgs {
        model,
        config,
        loaded_layers,
        max_seq_len,
        encoder,
        image_config,
        model_files,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        options,
        comm,
        active_ram,
        prefix_cache: None,
    })
}

/// Wraps an already-loaded [`Deepseek41Model`] segment into a [`Deepseek41Pipeline`].
pub(crate) fn assemble_from_model(args: AssembleModelArgs) -> Result<Deepseek41Pipeline> {
    let AssembleModelArgs {
        model,
        config,
        segment,
        model_files,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        max_model_len,
        options,
        device,
        comm,
        prefix_cache,
    } = args;
    segment.validate(&config)?;
    let loaded_layers = options
        .layers
        .map_or(config.num_hidden_layers, NonZeroUsize::get);
    let stage = pipeline_stage();
    let active_ram =
        validate_assemble_options(&options, &config, stage.is_none(), &comm, loaded_layers)?;
    let max_seq_len = max_model_len
        .unwrap_or(DEFAULT_MAX_SEQ_LEN)
        .min(config.max_position_embeddings);
    let attention = build_attention(&options, max_seq_len)?;
    info!(
        "DeepSeek-V4.1 HF rank {} of {}: layers {:?}{}{}",
        comm.rank(),
        comm.world_size(),
        segment.layers(),
        if segment.has_embed { ", embedding" } else { "" },
        if segment.has_head {
            ", output head"
        } else {
            ""
        },
    );
    let model = configure_model(model, attention, &options, &device)?;
    assemble_pipeline(PipelineBuildArgs {
        model,
        config,
        loaded_layers,
        max_seq_len,
        encoder: None,
        image_config: None,
        model_files: &model_files,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        options,
        comm,
        active_ram,
        prefix_cache,
    })
}

fn assemble_pipeline(args: PipelineBuildArgs<'_>) -> Result<Deepseek41Pipeline> {
    let PipelineBuildArgs {
        model,
        config,
        loaded_layers,
        max_seq_len,
        encoder,
        image_config,
        model_files,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        options,
        comm,
        active_ram,
        prefix_cache,
    } = args;
    let _ = (&comm, active_ram);
    let has_vision = image_config.is_some();

    let handoff = handoff_spec(&config)?;
    let eos = calculate_eos_tokens(&chat_template, generation_config.as_ref(), &tokenizer);
    let generation_defaults = generation_config
        .as_ref()
        .and_then(GenerationConfig::generation_defaults);
    let llg_factory = build_llg_factory(tokenizer.clone())?;
    let metadata = Arc::new(GeneralMetadata {
        max_seq_len,
        llg_factory: Some(llg_factory),
        no_kv_cache: false,
        no_prefix_cache: true,
        num_hidden_layers: loaded_layers,
        eos_tok: eos,
        kind,
        is_xlora: false,
        activation_dtype: DType::F16,
        sliding_window: None,
        cache_config: None,
        cache_engine: None,
        model_metadata: Some(Arc::new(ModelConfigMetadata {
            max_seq_len,
            num_layers: loaded_layers,
            hidden_size: config.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: config.num_attention_heads,
            sliding_window: None,
            k_head_dim: config.head_dim,
            v_head_dim: config.head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        })),
        modalities: Modalities {
            input: if has_vision {
                vec![SupportedModality::Text, SupportedModality::Vision]
            } else {
                vec![SupportedModality::Text]
            },
            output: vec![SupportedModality::Text],
        },
        loaded_for_uqff_write: false,
    });
    let mut runner = Deepseek41Runner::new(model, encoder, options.prefill_chunk.get());
    #[cfg(feature = "v100")]
    if let Some(path) = &options.dspark {
        runner.configure_dspark(path, options.dspark_tokens, &comm)?;
    }
    runner.configure_idle_kv()?;
    if let Some(cache) = prefix_cache {
        runner.configure_prefix_cache_with_comm(cache, Arc::clone(&comm))?;
    }
    runner.configure_kv_offload(&options, model_files, &model_id, max_seq_len)?;
    #[cfg(all(feature = "v100", feature = "nccl"))]
    if active_ram {
        runner
            .setup_active_ram_experiment(Arc::clone(&comm))
            .and_then(|()| runner.warm_active_ram_experiment())
            .unwrap_or_else(|error| {
                distributed::group_fail_stop(&format!("active RAM KV setup failed: {error:#}"))
            });
    }
    Ok(Deepseek41Pipeline {
        runner,
        #[cfg(feature = "v100")]
        ced_prefills: Default::default(),
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(chat_template),
        model_id,
        metadata,
        generation_defaults,
        processor: Arc::new(Deepseek41StepProcessor::new(
            max_seq_len,
            image_config,
            if options.dspark.is_some() {
                options.dspark_tokens
            } else {
                0
            },
        )),
        dummy_cache: dummy_cache(),
        handoff,
        has_vision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_tile_override_preserves_default_and_rejects_unsupported_sizes() -> Result<()> {
        let max_positions = 131072;
        assert_eq!(
            fast_options(LONG_CTX_128K_THRESHOLD, None)?.index_tile,
            FastOptions::default().index_tile
        );
        assert_eq!(
            fast_options(LONG_CTX_128K_THRESHOLD + 1, None)?.index_tile,
            TILE_ROWS_128K
        );
        assert_eq!(
            fast_options(max_positions, None)?.index_tile,
            TILE_ROWS_128K
        );
        assert_eq!(
            fast_options(LONG_CTX_256K_THRESHOLD + 1, None)?.index_tile,
            TILE_ROWS_256K
        );
        for value in ["64", "128", "256"] {
            let options = fast_options(max_positions, Some(value.as_ref()))?;
            assert_eq!(options.index_tile, value.parse::<usize>()?);
            assert_eq!(options.max_positions, max_positions);
        }
        for value in ["", "0", "1", "65", "512", "-64", "64.0"] {
            assert!(fast_options(max_positions, Some(value.as_ref())).is_err());
        }
        Ok(())
    }

    #[test]
    fn disabled_vision_does_not_open_or_parse_a_discovered_projector() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let projector = directory.path().join("mmproj.gguf");
        let files = [projector.clone()];
        assert!(vision_config(&files, None)?.is_none());
        assert!(vision_config(&files, Some(VitPrecision::F16)).is_err());
        std::fs::write(projector, b"not a GGUF projector")?;
        assert!(vision_config(&files, None)?.is_none());
        assert!(vision_config(&files, Some(VitPrecision::F16)).is_err());
        assert!(vision_config(&[], Some(VitPrecision::F16))?.is_none());
        Ok(())
    }
}
