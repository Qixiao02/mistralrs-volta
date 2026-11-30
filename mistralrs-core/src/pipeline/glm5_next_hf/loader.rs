//! `Loader` of a GLM-5.3 HF NVFP4 checkpoint directory: finds the tokenizer, chat template and generation config next to
//! the weights and hands the directory to the pipeline loader.

use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
use candle_core::Device;
use hf_hub::{Cache, Repo, RepoType};
use tokio::sync::Mutex;

use super::{
    load::{load_pipeline, LoadArgs},
    options::glm5_next_options,
};
use crate::{
    get_paths,
    pipeline::{
        chat_template::GenerationConfig, get_chat_template, get_model_paths, AdapterPathOptions,
        Loader, LocalModelPaths, ModelKind, ModelPaths, TokenSource, XLoraPreload,
    },
    utils::{progress::ProgressScopeGuard, tokenizer::get_tokenizer},
    DeviceMapSetting, IsqType, PagedAttentionConfig, Pipeline, TryIntoDType, GLOBAL_HF_CACHE,
};

/// The `architectures` entry of the checkpoint's `config.json`.
pub const GLM5_NEXT_ARCHITECTURE: &str = "Glm5NextForConditionalGeneration";

pub struct Glm5NextHfLoader {
    model_id: String,
    tokenizer_json: Option<String>,
    chat_template: Option<String>,
    jinja_explicit: Option<String>,
    max_model_len: Option<usize>,
    hf_cache_path: Option<PathBuf>,
}

impl Glm5NextHfLoader {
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

impl Loader for Glm5NextHfLoader {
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
            "GLM-5.3 is served from its NVFP4 checkpoint and cannot be requantized"
        );
        let dir: &Path = paths
            .get_config_filename()
            .parent()
            .context("the model config has no directory")?;
        let tokenizer = get_tokenizer(paths.get_tokenizer_filename(), None)?;
        let generation_config = paths.get_gen_conf_filename().and_then(|file| {
            let text = std::fs::read_to_string(file).ok()?;
            match serde_json::from_str::<GenerationConfig>(&text) {
                Ok(config) => Some(config),
                Err(error) => {
                    tracing::warn!("Failed to parse generation_config.json: {error}");
                    None
                }
            }
        });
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
        load_pipeline(
            LoadArgs {
                dir: dir.to_path_buf(),
                tokenizer,
                chat_template,
                generation_config,
                model_id: self.model_id.clone(),
                kind: ModelKind::Normal,
                max_model_len: self.max_model_len,
                options: glm5_next_options(),
            },
            device,
        )
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        ModelKind::Normal
    }
}
