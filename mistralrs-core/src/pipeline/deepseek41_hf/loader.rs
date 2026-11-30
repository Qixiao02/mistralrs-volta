use std::{
    collections::{BTreeSet, HashMap},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device};
use hf_hub::{Cache, Repo, RepoType};
use serde::Deserialize;
use tokio::sync::Mutex;
use tracing::info;

use super::options::{try_deepseek41_hf_options, Deepseek41HfOptions, DEFAULT_PP_SPLIT_LAYER};
use crate::{
    get_paths,
    models::deepseek41::{
        config::{
            hierarchical_tp8_dcp_size, hierarchical_tp8_requested, Deepseek41Config,
            ExpertTpPolicy, HostExperts, SegmentSpec, HTP8_ISLANDS, HTP8_ISLAND_WORLD, HTP8_WORLD,
        },
        direct_load::{load_hf_segment_with_tokenizer, HfLoadOptions},
        moe_mxfp4_fast::{DEFAULT_HYBRID_STAGING_SLOTS, DEFAULT_STAGING_RING_DEPTH},
        mxfp4::MXFP4_BLOCK,
        prefix_cache::{Csa2StageGeometry, TwoTierKvPrefixCache},
    },
    pipeline::{
        chat_template::GenerationConfig,
        deepseek41::{
            assemble_from_model, deepseek41_options, deepseek41_options_configured, rank_device,
            segment_for_topology, AssembleModelArgs, Deepseek41Backend, Deepseek41Decode,
            Deepseek41Options,
        },
        get_chat_template, get_model_paths, AdapterPathOptions, Loader, LocalModelPaths, ModelKind,
        ModelPaths, TokenSource, XLoraPreload,
    },
    pipeline_parallel::{pipeline_stage, PipelineStage},
    utils::{progress::ProgressScopeGuard, tokenizer::get_tokenizer},
    DeviceMapSetting, IsqType, PagedAttentionConfig, Pipeline, TryIntoDType, GLOBAL_HF_CACHE,
};

pub const DEEPSEEK41_HF_ARCHITECTURE: &str = "DeepseekV41ForCausalLM";

const HF_INDEX_FILE: &str = "model.safetensors.index.json";
const SAFETENSORS_EXT: &str = "safetensors";
const MIB_BYTES: usize = 1 << 20;
const PP_STAGE_COUNT: usize = 2;
const PACKED_NIBBLES_PER_BYTE: usize = 2;
const F32_BYTES: usize = core::mem::size_of::<f32>();
const AUTO_DENSE_LAYER_MIB: usize = 80;
const AUTO_EMBED_HEAD_MIB: usize = 512;
const AUTO_DSPARK_MIB: usize = 2304;
const AUTO_HEADROOM_MIB: usize = 3072;
const ISLAND_AR_COMPRESS_ENV: &str = "MISTRALRS_V100_ISLAND_AR_COMPRESS";
const ISLAND_AR_COMPRESS_DEFAULT: &str = "1";
const ISLAND_AR_PREFILL_BITS_ENV: &str = "MISTRALRS_V100_ISLAND_AR_PREFILL_BITS";
const ISLAND_AR_PREFILL_BITS_DEFAULT: &str = "6";

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

pub struct Deepseek41HfLoader {
    model_id: String,
    tokenizer_json: Option<String>,
    chat_template: Option<String>,
    jinja_explicit: Option<String>,
    max_model_len: Option<usize>,
    hf_cache_path: Option<PathBuf>,
}

impl Deepseek41HfLoader {
    pub fn new(
        model_id: String,
        tokenizer_json: Option<String>,
        chat_template: Option<String>,
        jinja_explicit: Option<String>,
        max_model_len: Option<usize>,
        hf_cache_path: Option<PathBuf>,
    ) -> Self {
        Self {
            model_id,
            tokenizer_json,
            chat_template,
            jinja_explicit,
            max_model_len,
            hf_cache_path,
        }
    }
}

fn read_generation_config(paths: &dyn ModelPaths) -> Option<GenerationConfig> {
    paths.get_gen_conf_filename().and_then(|file| {
        let text = std::fs::read_to_string(file).ok()?;
        match serde_json::from_str::<GenerationConfig>(&text) {
            Ok(config) => Some(config),
            Err(error) => {
                tracing::warn!("Failed to parse generation_config.json: {error}");
                None
            }
        }
    })
}

fn validate_safetensors_files(files: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    ensure!(!files.is_empty(), "no safetensors checkpoint files found");
    for path in &files {
        ensure!(
            path.extension().and_then(|e| e.to_str()) == Some(SAFETENSORS_EXT),
            "DeepSeek-V4.1 HF loader requires .safetensors shards, got `{}`",
            path.display()
        );
        ensure!(
            path.is_file(),
            "checkpoint shard `{}` does not exist",
            path.display()
        );
    }
    Ok(files)
}

pub(crate) fn resolve_checkpoint_files(paths: &dyn ModelPaths) -> Result<Vec<PathBuf>> {
    let explicit = paths.get_weight_filenames();
    if !explicit.is_empty() {
        return validate_safetensors_files(explicit.to_vec());
    }
    let dir = paths
        .get_config_filename()
        .parent()
        .context("the model config has no directory")?;
    let index_path = dir.join(HF_INDEX_FILE);
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path)
            .with_context(|| format!("reading {}", index_path.display()))?;
        let index: SafetensorsIndex = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", index_path.display()))?;
        let shards: BTreeSet<&str> = index.weight_map.values().map(String::as_str).collect();
        let files = shards.into_iter().map(|rel| dir.join(rel)).collect();
        return validate_safetensors_files(files);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("listing checkpoint directory {}", dir.display()))?
    {
        let path = entry?.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some(SAFETENSORS_EXT) {
            files.push(path);
        }
    }
    files.sort();
    validate_safetensors_files(files)
}

fn resolve_segment(
    config: &Deepseek41Config,
    loaded_layers: usize,
    hf_opts: &Deepseek41HfOptions,
) -> Result<SegmentSpec> {
    resolve_segment_for_stage(config, loaded_layers, hf_opts, pipeline_stage())
}

fn resolve_segment_for_stage(
    config: &Deepseek41Config,
    loaded_layers: usize,
    hf_opts: &Deepseek41HfOptions,
    stage: Option<&PipelineStage>,
) -> Result<SegmentSpec> {
    let hierarchical_tp8 = hf_opts.hierarchical_tp8 || hierarchical_tp8_requested();
    let segment = segment_for_topology(stage, loaded_layers, hierarchical_tp8)?;
    if let Some(stage) = stage {
        if stage.count() == PP_STAGE_COUNT && hf_opts.pp_split_layer != DEFAULT_PP_SPLIT_LAYER {
            let actual_split = if stage.is_first() {
                segment.layer_end
            } else {
                segment.layer_start
            };
            ensure!(
                actual_split == hf_opts.pp_split_layer,
                "pp_split_layer={} requires pipeline stage {}/{PP_STAGE_COUNT}:{}",
                hf_opts.pp_split_layer,
                stage.index(),
                hf_opts.pp_split_layer,
            );
        }
    }
    segment.validate(config)?;
    Ok(segment)
}

#[cfg(test)]
pub(crate) fn init_kv_prefix_cache(
    config: &Deepseek41Config,
    segment: SegmentSpec,
    hf_opts: &Deepseek41HfOptions,
    tp_world: usize,
) -> Result<(Csa2StageGeometry, TwoTierKvPrefixCache)> {
    init_kv_prefix_cache_with_dcp(config, segment, hf_opts, tp_world, 1)
}

pub(crate) fn init_kv_prefix_cache_with_dcp(
    config: &Deepseek41Config,
    segment: SegmentSpec,
    hf_opts: &Deepseek41HfOptions,
    tp_world: usize,
    dcp_size: usize,
) -> Result<(Csa2StageGeometry, TwoTierKvPrefixCache)> {
    let geometry = Csa2StageGeometry::for_segment_with_dcp(config, segment, dcp_size)?;
    let l1_budget_bytes = hf_opts
        .kv_l1_mib
        .checked_mul(MIB_BYTES)
        .context("kv_l1_mib byte size overflow")?;
    let l2_budget_bytes = hf_opts
        .kv_l2_mib
        .checked_mul(MIB_BYTES)
        .context("kv_l2_mib byte size overflow")?;
    if let Some(dir) = &hf_opts.kv_l3_disk_dir {
        ensure!(
            !dir.as_os_str().is_empty(),
            "kv_l3_disk_dir cannot be empty"
        );
        ensure!(
            !dir.exists() || dir.is_dir(),
            "kv_l3_disk_dir `{}` is not a directory",
            dir.display()
        );
    }
    if let Some(hot) = hf_opts.hot_experts_per_layer {
        ensure!(
            hot <= config.n_routed_experts,
            "hot_experts_per_layer ({hot}) exceeds model n_routed_experts ({})",
            config.n_routed_experts
        );
    }
    let cache = TwoTierKvPrefixCache::new(geometry, l1_budget_bytes, l2_budget_bytes, tp_world)?;
    info!(
        target: "dsv41_kv",
        layers = ?segment.layers(),
        bytes_per_token = geometry.bytes_per_token(),
        block_bytes = geometry.block_bytes,
        l1_mib = hf_opts.kv_l1_mib,
        l1_tokens = geometry.token_capacity_for_mib(hf_opts.kv_l1_mib),
        l2_mib = hf_opts.kv_l2_mib,
        l2_tokens = geometry.token_capacity_for_mib(hf_opts.kv_l2_mib),
        tp_shard_l2 = hf_opts.tp_shard_l2,
        tp_world,
        l3_disk_dir = ?hf_opts.kv_l3_disk_dir,
        hot_experts_per_layer = ?hf_opts.hot_experts_per_layer,
        "DeepSeek-V4.1 HF two-tier CSA2 prefix cache initialized"
    );
    Ok((geometry, cache))
}

fn expert_tile_bytes_on_rank(
    config: &Deepseek41Config,
    tp_world: usize,
    hierarchical_tp8: bool,
) -> usize {
    let eff_tp = if hierarchical_tp8 {
        HTP8_ISLAND_WORLD
    } else {
        tp_world.max(1)
    };
    let inter = config
        .moe_intermediate_size
        .div_ceil(eff_tp)
        .next_multiple_of(MXFP4_BLOCK);
    let hidden = config.hidden_size;
    let gu_bytes = inter * (hidden / PACKED_NIBBLES_PER_BYTE)
        + inter * (hidden / MXFP4_BLOCK)
        + inter * F32_BYTES;
    let down_bytes = hidden * (inter / PACKED_NIBBLES_PER_BYTE)
        + hidden * (inter / MXFP4_BLOCK)
        + hidden * F32_BYTES;
    2 * gu_bytes + down_bytes
}

fn compute_auto_hot_experts(
    config: &Deepseek41Config,
    segment_layers: usize,
    tp_world: usize,
    hierarchical_tp8: bool,
    kv_l1_mib: usize,
    has_dspark: bool,
    total_vram_bytes: usize,
) -> (HostExperts, usize) {
    let local_experts = if hierarchical_tp8 {
        config.n_routed_experts / HTP8_ISLANDS
    } else {
        config.n_routed_experts
    };
    if segment_layers == 0 || local_experts == 0 {
        return (HostExperts::None, local_experts);
    }
    let tile_bytes = expert_tile_bytes_on_rank(config, tp_world, hierarchical_tp8).max(1);
    let fixed_mib = segment_layers * AUTO_DENSE_LAYER_MIB
        + AUTO_EMBED_HEAD_MIB
        + kv_l1_mib
        + if has_dspark { AUTO_DSPARK_MIB } else { 0 }
        + AUTO_HEADROOM_MIB;
    let fixed_bytes = fixed_mib.saturating_mul(MIB_BYTES);
    let budget_bytes = total_vram_bytes.saturating_sub(fixed_bytes);
    let all_hot_bytes = segment_layers
        .saturating_mul(local_experts)
        .saturating_mul(tile_bytes);
    if budget_bytes >= all_hot_bytes {
        return (HostExperts::None, local_experts);
    }
    let max_slots_per_layer = budget_bytes / (segment_layers * tile_bytes);
    let staging_slots = DEFAULT_STAGING_RING_DEPTH * DEFAULT_HYBRID_STAGING_SLOTS;
    let hot = max_slots_per_layer
        .saturating_sub(staging_slots)
        .min(local_experts);
    (HostExperts::FromLayer(0), hot)
}

#[cfg(feature = "cuda")]
fn cuda_total_vram_bytes(device: &Device) -> Option<usize> {
    use candle_core::cuda_backend::cudarc::driver::result as cu_result;
    let cuda_dev = device.as_cuda_device().ok()?;
    cuda_dev.cuda_stream().context().bind_to_thread().ok()?;
    let (_free, total) = cu_result::mem_get_info().ok()?;
    Some(total)
}

#[cfg(not(feature = "cuda"))]
fn cuda_total_vram_bytes(_device: &Device) -> Option<usize> {
    None
}

fn resolve_expert_residency(
    config: &Deepseek41Config,
    segment: SegmentSpec,
    tp_world: usize,
    device: &Device,
    g_opts: &Deepseek41Options,
    hf_opts: &Deepseek41HfOptions,
    hierarchical_tp8: bool,
) -> (HostExperts, Option<usize>) {
    let local_experts = if hierarchical_tp8 {
        config.n_routed_experts / HTP8_ISLANDS
    } else {
        config.n_routed_experts
    };
    let explicit_hot = hf_opts
        .hot_experts_per_layer
        .or_else(|| g_opts.host_cache_slots.map(NonZeroUsize::get));
    if let Some(hot_req) = explicit_hot {
        let hot = hot_req.min(local_experts);
        let host_experts = match g_opts.host_experts_from {
            Some(layer) => HostExperts::FromLayer(layer),
            None if hot < local_experts => HostExperts::FromLayer(0),
            None => HostExperts::None,
        };
        return (host_experts, Some(hot));
    }
    if let Some(layer) = g_opts.host_experts_from {
        return (HostExperts::FromLayer(layer), None);
    }
    if let Some(total_vram) = cuda_total_vram_bytes(device) {
        let has_dspark = hf_opts.dspark || g_opts.dspark.is_some();
        let (host_experts, hot) = compute_auto_hot_experts(
            config,
            segment.layers().len(),
            tp_world,
            hierarchical_tp8,
            hf_opts.kv_l1_mib,
            has_dspark,
            total_vram,
        );
        info!(
            total_vram_mib = total_vram / MIB_BYTES,
            local_experts,
            hot_experts_per_layer = hot,
            cold_experts_per_layer = local_experts.saturating_sub(hot),
            ?host_experts,
            "DeepSeek-V4.1 HF auto-sized routed expert residency from device VRAM"
        );
        return (host_experts, Some(hot));
    }
    (HostExperts::None, None)
}

fn translate_options(
    hf_opts: &Deepseek41HfOptions,
    mut base: Deepseek41Options,
    model_dir: &Path,
) -> Deepseek41Options {
    base.vision = None;
    if hf_opts.dspark {
        if base.dspark.is_none() {
            base.dspark = Some(model_dir.to_path_buf());
        }
        base.attention = Deepseek41Backend::Fast;
        base.ffn = Deepseek41Backend::Fast;
        // DSpark verify is multi-token, and load validation rejects decode=graph.
        base.decode = Deepseek41Decode::Eager;
    }
    base
}

impl Loader for Deepseek41HfLoader {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        let cache = self
            .hf_cache_path
            .clone()
            .map(Cache::new)
            .unwrap_or_default();
        GLOBAL_HF_CACHE.get_or_init(|| cache);

        let paths: Result<Box<dyn ModelPaths>> = get_paths!(
            LocalModelPaths,
            &token_source,
            revision.clone(),
            self,
            None,
            None,
            silent,
            false,
            AdapterPathOptions {
                xlora_model_id: None,
                lora_adapters: None,
                xlora_order: None,
                xlora_preload: XLoraPreload::Skip,
            }
        );
        self.load_model_from_path(
            paths?.as_ref(),
            dtype,
            device,
            silent,
            mapper,
            in_situ_quant,
            paged_attn_config,
        )
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        _dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        _mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        _paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        ensure!(
            in_situ_quant.is_none(),
            "DeepSeek-V4.1 HF is served from its native MXFP4/FP8 checkpoint and cannot be requantized"
        );
        let config_path = paths.get_config_filename();
        let dir = config_path
            .parent()
            .context("the model config has no directory")?;
        let config_json = std::fs::read_to_string(config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let config = Deepseek41Config::from_hf_json(&config_json)?;
        let model_files = resolve_checkpoint_files(paths)?;

        let hf_opts = try_deepseek41_hf_options()?;
        let mut g_opts = deepseek41_options();
        if device.is_cuda() && crate::v100_enabled() && !deepseek41_options_configured() {
            g_opts.attention = Deepseek41Backend::Fast;
            g_opts.ffn = Deepseek41Backend::Fast;
            g_opts.decode = Deepseek41Decode::Eager;
        }
        let loaded_layers = g_opts
            .layers
            .map_or(config.num_hidden_layers, NonZeroUsize::get);
        ensure!(
            loaded_layers <= config.num_hidden_layers,
            "{loaded_layers} layers asked for, the model has {}",
            config.num_hidden_layers
        );
        let hierarchical_tp8 = hf_opts.hierarchical_tp8 || hierarchical_tp8_requested();
        let htp8_dcp_size = if hierarchical_tp8 {
            hierarchical_tp8_dcp_size()
        } else {
            1
        };
        if hierarchical_tp8 {
            // Set before rank_device so DualIslandStreamComm reads them at init.
            if std::env::var_os(ISLAND_AR_COMPRESS_ENV).is_none() {
                std::env::set_var(ISLAND_AR_COMPRESS_ENV, ISLAND_AR_COMPRESS_DEFAULT);
            }
            if std::env::var_os(ISLAND_AR_PREFILL_BITS_ENV).is_none() {
                std::env::set_var(ISLAND_AR_PREFILL_BITS_ENV, ISLAND_AR_PREFILL_BITS_DEFAULT);
            }
        }
        let segment = resolve_segment(&config, loaded_layers, &hf_opts)?;
        let (device, comm) = rank_device(device)?;
        if hierarchical_tp8 {
            ensure!(
                comm.world_size() == HTP8_WORLD,
                "DSV41_HIERARCHICAL_TP8 requires {HTP8_WORLD} GPUs, got world_size={}",
                comm.world_size()
            );
            info!(
                rank = comm.rank(),
                island = comm.rank() / HTP8_ISLAND_WORLD,
                island_rank = comm.rank() % HTP8_ISLAND_WORLD,
                dcp_size = htp8_dcp_size,
                "DeepSeek-V4.1 HF Hierarchical-TP8 enabled (Hybrid EP=2 x Island-TP=4, DCP={htp8_dcp_size}, Mirrored TP=4 embed/head/engram/dspark)"
            );
        }
        let eff_tp_world = if hierarchical_tp8 {
            HTP8_ISLAND_WORLD
        } else {
            comm.world_size()
        };
        let (_geometry, prefix_cache) =
            init_kv_prefix_cache_with_dcp(&config, segment, &hf_opts, eff_tp_world, htp8_dcp_size)?;

        let tokenizer = get_tokenizer(paths.get_tokenizer_filename(), None)?;
        let act = if device.is_cpu() {
            DType::F32
        } else {
            DType::F16
        };
        let (host_experts, hot_experts_per_layer) = resolve_expert_residency(
            &config,
            segment,
            comm.world_size(),
            &device,
            &g_opts,
            &hf_opts,
            hierarchical_tp8,
        );
        let load_opts = HfLoadOptions {
            act,
            host_experts,
            expert_tp: ExpertTpPolicy::from_env(),
            hot_experts_per_layer,
            hierarchical_tp8,
        };
        let model = load_hf_segment_with_tokenizer(
            &model_files,
            &config,
            Some(&tokenizer),
            &comm,
            segment,
            &load_opts,
            &device,
        )?;
        let generation_config = read_generation_config(paths);
        let chat_template_explicit = paths
            .get_chat_template_explicit()
            .as_ref()
            .map(|path| path.to_string_lossy().to_string());
        let chat_template = get_chat_template(
            paths,
            self.jinja_explicit.as_ref(),
            chat_template_explicit.as_ref(),
            self.chat_template.as_ref(),
            None,
        );

        let options = translate_options(&hf_opts, g_opts, dir);
        let pipeline = assemble_from_model(AssembleModelArgs {
            model,
            config,
            segment,
            model_files,
            tokenizer,
            chat_template,
            generation_config,
            model_id: self.model_id.clone(),
            kind: ModelKind::Normal,
            max_model_len: self.max_model_len,
            options,
            device,
            comm,
            prefix_cache: Some(prefix_cache),
        })?;
        Ok(Arc::new(Mutex::new(pipeline)))
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        ModelKind::Normal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models::deepseek41::prefix_cache::{PrefixCacheStats, PREFIX_BLOCK_TOKENS},
        pipeline::AdapterPaths,
    };

    fn flash_hf_config_json() -> String {
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        let ratios_json = serde_json::to_string(&ratios).unwrap();
        format!(
            r#"{{
            "architectures": ["{DEEPSEEK41_HF_ARCHITECTURE}"],
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "v_head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "sliding_window": 128,
            "rms_norm_eps": 1e-20,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 2304,
            "routed_scaling_factor": 1.5,
            "norm_topk_prob": true,
            "scoring_func": "sqrtsoftplus",
            "swiglu_limit": 10.0,
            "compress_ratios": {ratios_json},
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "pad_token_id": 2,
            "bos_token_id": 0,
            "eos_token_id": [1],
            "max_position_embeddings": 1048576
        }}"#
        )
    }

    fn local_paths(dir: &Path, filenames: Vec<PathBuf>) -> LocalModelPaths<PathBuf> {
        LocalModelPaths {
            tokenizer_filename: dir.join("tokenizer.json"),
            config_filename: dir.join("config.json"),
            template_filename: None,
            filenames,
            adapter_paths: AdapterPaths::None,
            gen_conf: None,
            preprocessor_config: None,
            video_preprocessor_config: None,
            processor_config: None,
            chat_template_json_filename: None,
        }
    }

    #[test]
    fn prefix_cache_initializes_from_default_hf_options_and_hf_config() {
        let cfg = Deepseek41Config::from_hf_json(&flash_hf_config_json()).unwrap();
        let opts = Deepseek41HfOptions::default();
        assert_eq!(opts.kv_l1_mib, 1536);
        assert_eq!(opts.kv_l2_mib, 16_384);

        let stage0 = SegmentSpec {
            layer_start: 0,
            layer_end: opts.pp_split_layer,
            has_embed: true,
            has_head: false,
        };
        let (geom0, cache0) = init_kv_prefix_cache(&cfg, stage0, &opts, 4).unwrap();
        assert_eq!(geom0.bytes_per_token(), 552);
        assert_eq!(geom0.block_bytes, 552 * PREFIX_BLOCK_TOKENS);
        assert!(geom0.token_capacity_for_mib(opts.kv_l1_mib) > 2_800_000);
        assert!(geom0.token_capacity_for_mib(opts.kv_l2_mib) > 30_000_000);
        assert_eq!(cache0.geometry(), geom0);
        assert_eq!(cache0.stats(), PrefixCacheStats::default());

        let stage1 = SegmentSpec {
            layer_start: opts.pp_split_layer,
            layer_end: cfg.num_hidden_layers,
            has_embed: false,
            has_head: true,
        };
        let (geom1, cache1) = init_kv_prefix_cache(&cfg, stage1, &opts, 4).unwrap();
        assert_eq!(geom1.bytes_per_token(), 688);
        assert_eq!(geom1.block_bytes, 688 * PREFIX_BLOCK_TOKENS);
        assert!(geom1.token_capacity_for_mib(opts.kv_l1_mib) > 2_200_000);
        assert!(geom1.token_capacity_for_mib(opts.kv_l2_mib) > 24_000_000);
        assert_eq!(cache1.geometry(), geom1);

        let whole = SegmentSpec::whole(cfg.num_hidden_layers);
        let (geom_whole, _) = init_kv_prefix_cache(&cfg, whole, &opts, 1).unwrap();
        assert_eq!(geom_whole.bytes_per_token(), 1240);
        assert!(geom_whole.token_capacity_for_mib(opts.kv_l2_mib) > 13_800_000);
        let (geom_dcp2, _) = init_kv_prefix_cache_with_dcp(&cfg, whole, &opts, 4, 2).unwrap();
        assert_eq!(geom_dcp2.bytes_per_token(), 620);
    }

    #[test]
    fn prefix_cache_init_validates_hot_experts_l3_dir_and_tp_world() {
        let cfg = Deepseek41Config::from_hf_json(&flash_hf_config_json()).unwrap();
        let whole = SegmentSpec::whole(cfg.num_hidden_layers);

        let mut opts = Deepseek41HfOptions::default();
        opts.hot_experts_per_layer = Some(279);
        assert!(init_kv_prefix_cache(&cfg, whole, &opts, 4).is_ok());

        opts.hot_experts_per_layer = Some(cfg.n_routed_experts);
        assert!(init_kv_prefix_cache(&cfg, whole, &opts, 4).is_ok());

        opts.hot_experts_per_layer = Some(cfg.n_routed_experts + 1);
        assert!(init_kv_prefix_cache(&cfg, whole, &opts, 4).is_err());

        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("not_a_dir");
        std::fs::write(&file_path, b"x").unwrap();

        let mut dir_opts = Deepseek41HfOptions::default();
        dir_opts.kv_l3_disk_dir = Some(dir.path().to_path_buf());
        assert!(init_kv_prefix_cache(&cfg, whole, &dir_opts, 4).is_ok());

        dir_opts.kv_l3_disk_dir = Some(file_path);
        assert!(init_kv_prefix_cache(&cfg, whole, &dir_opts, 4).is_err());

        dir_opts.kv_l3_disk_dir = Some(PathBuf::new());
        assert!(init_kv_prefix_cache(&cfg, whole, &dir_opts, 4).is_err());

        assert!(init_kv_prefix_cache(&cfg, whole, &Deepseek41HfOptions::default(), 0).is_err());
    }

    #[test]
    fn resolve_checkpoint_files_covers_explicit_index_and_dir_fallback() {
        let dir = tempfile::tempdir().unwrap();
        assert!(resolve_checkpoint_files(&local_paths(dir.path(), Vec::new())).is_err());

        let shard_a = dir.path().join("model-00001-of-00002.safetensors");
        let shard_b = dir.path().join("model-00002-of-00002.safetensors");
        let extra = dir.path().join("extra-unused.safetensors");
        std::fs::write(&shard_a, b"").unwrap();
        std::fs::write(&shard_b, b"").unwrap();

        let from_dir = resolve_checkpoint_files(&local_paths(dir.path(), Vec::new())).unwrap();
        assert_eq!(from_dir, vec![shard_a.clone(), shard_b.clone()]);

        std::fs::write(&extra, b"").unwrap();
        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.path().join(HF_INDEX_FILE),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let from_index = resolve_checkpoint_files(&local_paths(dir.path(), Vec::new())).unwrap();
        assert_eq!(from_index, vec![shard_a.clone(), shard_b.clone()]);

        let explicit = resolve_checkpoint_files(&local_paths(dir.path(), vec![shard_a])).unwrap();
        assert_eq!(explicit.len(), 1);

        let bin_path = dir.path().join("pytorch_model.bin");
        std::fs::write(&bin_path, b"").unwrap();
        assert!(resolve_checkpoint_files(&local_paths(dir.path(), vec![bin_path])).is_err());

        let missing = dir.path().join("missing.safetensors");
        assert!(resolve_checkpoint_files(&local_paths(dir.path(), vec![missing])).is_err());
    }

    #[test]
    fn translate_options_disables_gguf_vision_and_maps_dspark() {
        let dir = Path::new("/models/deepseek-v41-flash");
        let base = Deepseek41Options::default();

        let plain = translate_options(&Deepseek41HfOptions::default(), base.clone(), dir);
        assert_eq!(plain.vision, None);
        assert_eq!(plain.dspark, None);
        assert_eq!(plain.attention, Deepseek41Backend::Reference);
        assert_eq!(plain.decode, Deepseek41Decode::Eager);

        let graph_base = Deepseek41Options {
            attention: Deepseek41Backend::Fast,
            ffn: Deepseek41Backend::Fast,
            decode: Deepseek41Decode::Graph,
            ..Deepseek41Options::default()
        };
        let graph_plain =
            translate_options(&Deepseek41HfOptions::default(), graph_base.clone(), dir);
        assert_eq!(graph_plain.vision, None);
        assert_eq!(graph_plain.dspark, None);
        assert_eq!(graph_plain.attention, Deepseek41Backend::Fast);
        assert_eq!(graph_plain.ffn, Deepseek41Backend::Fast);
        assert_eq!(graph_plain.decode, Deepseek41Decode::Graph);

        let dspark_hf = Deepseek41HfOptions {
            dspark: true,
            ..Default::default()
        };
        let mapped = translate_options(&dspark_hf, graph_base, dir);
        assert_eq!(mapped.dspark, Some(dir.to_path_buf()));
        assert_eq!(mapped.attention, Deepseek41Backend::Fast);
        assert_eq!(mapped.ffn, Deepseek41Backend::Fast);
        assert_eq!(mapped.decode, Deepseek41Decode::Eager);
    }

    #[test]
    fn loader_metadata_matches_architecture_and_constructor() {
        assert_eq!(DEEPSEEK41_HF_ARCHITECTURE, "DeepseekV41ForCausalLM");
        let loader = Deepseek41HfLoader::new(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
            None,
            None,
            None,
            Some(32_768),
            None,
        );
        assert_eq!(loader.get_id(), "deepseek-ai/DeepSeek-V4.1-Flash-1017");
        assert!(matches!(loader.get_kind(), ModelKind::Normal));
    }

    #[test]
    fn resolve_segment_honors_pipeline_stage_and_split_validation() {
        let cfg = Deepseek41Config::from_hf_json(&flash_hf_config_json()).unwrap();
        let default_opts = Deepseek41HfOptions::default();

        let whole =
            resolve_segment_for_stage(&cfg, cfg.num_hidden_layers, &default_opts, None).unwrap();
        assert_eq!(whole, SegmentSpec::whole(40));

        let s0: PipelineStage = "0/2".parse().unwrap();
        let s1: PipelineStage = "1/2".parse().unwrap();
        assert_eq!(
            resolve_segment_for_stage(&cfg, cfg.num_hidden_layers, &default_opts, Some(&s0))
                .unwrap(),
            SegmentSpec {
                layer_start: 0,
                layer_end: 20,
                has_embed: true,
                has_head: false,
            }
        );
        assert_eq!(
            resolve_segment_for_stage(&cfg, cfg.num_hidden_layers, &default_opts, Some(&s1))
                .unwrap(),
            SegmentSpec {
                layer_start: 20,
                layer_end: 40,
                has_embed: false,
                has_head: true,
            }
        );

        let custom_opts = Deepseek41HfOptions {
            pp_split_layer: 14,
            ..Default::default()
        };
        assert!(
            resolve_segment_for_stage(&cfg, cfg.num_hidden_layers, &custom_opts, Some(&s0))
                .is_err()
        );

        let s0_14: PipelineStage = "0/2:14".parse().unwrap();
        assert_eq!(
            resolve_segment_for_stage(&cfg, cfg.num_hidden_layers, &custom_opts, Some(&s0_14))
                .unwrap(),
            SegmentSpec {
                layer_start: 0,
                layer_end: 14,
                has_embed: true,
                has_head: false,
            }
        );
    }

    #[test]
    fn auto_hot_experts_fits_v100_32gb_and_keeps_all_hot_on_80gb() {
        let cfg = Deepseek41Config::from_hf_json(&flash_hf_config_json()).unwrap();
        let v100_bytes = 32_510 * MIB_BYTES;
        let (host_htp8, hot_htp8) =
            compute_auto_hot_experts(&cfg, 40, 8, true, 1536, false, v100_bytes);
        assert_eq!(host_htp8, HostExperts::FromLayer(0));
        assert!((100..150).contains(&hot_htp8), "got {hot_htp8}");

        let (host_dspark, hot_dspark) =
            compute_auto_hot_experts(&cfg, 40, 8, true, 1024, true, v100_bytes);
        assert_eq!(host_dspark, HostExperts::FromLayer(0));
        assert!(
            hot_dspark < hot_htp8 && hot_dspark >= 96,
            "got {hot_dspark}"
        );

        let (host_pp, hot_pp) =
            compute_auto_hot_experts(&cfg, 20, 4, false, 1536, false, v100_bytes);
        assert_eq!(host_pp, HostExperts::FromLayer(0));
        assert!((240..310).contains(&hot_pp), "got {hot_pp}");

        let h100_bytes = 81_920 * MIB_BYTES;
        let (host_80g, hot_80g) =
            compute_auto_hot_experts(&cfg, 40, 8, true, 1536, false, h100_bytes);
        assert_eq!(host_80g, HostExperts::None);
        assert_eq!(hot_80g, 192);
    }
}
