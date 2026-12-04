#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::AttentionMask;
use crate::layers_masker::CausalMaskConfig;
use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use candle_core::{Device, Result, Tensor, D};
use mistralrs_quant::ShardedVarBuilder;
use text::Qwen4ExpTextModel;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    layers::CausalMasker,
    layers_masker::PastKvLenCache,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheManager},
        AttentionImplementation, HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
        QsaPagedChunkRead, QsaPagedIndexer, QsaPagedPrefillFeatures,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    vision_models::{
        multimodal_layout::PackedMultimodalLayout,
        qwen3_5::packed_visual::{PackedVisualEncoder, PackedVisualInput},
        qwen3_vl::{
            concatenate_visual_items, vision::Qwen3VLVisionModel, Qwen3VLVisionSpecificArgs,
            VisualEncoder,
        },
    },
};

pub(crate) mod config;
#[cfg(feature = "v100")]
mod dflash2;
mod hyper;
mod mtp;
mod ple;
mod qsa;
mod qsa_tail;
mod session;
mod speculative;
mod text;

pub(crate) use config::Config;
pub(crate) use ple::table_in_host_memory;

const F16_BYTES: usize = 2;
const QSA_INDEX_I8_BLOCK_KEY_ROW_BYTES: usize = crate::v100::qsa_indexer::BLOCK_KEY_I8_ROW_BYTES;
const QSA_INDEX_I8_RATIO: usize = crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO;
const QSA_INDEX_I8_BYTES_PER_TOKEN: usize = QSA_INDEX_I8_BLOCK_KEY_ROW_BYTES / QSA_INDEX_I8_RATIO;

const _: () = assert!(QSA_INDEX_I8_BLOCK_KEY_ROW_BYTES.is_multiple_of(QSA_INDEX_I8_RATIO));
const _: () = assert!(QSA_INDEX_I8_BYTES_PER_TOKEN == 34);

/// Hybrid paged config that also budgets for the per-token QSA aux cache beside the KV cache.
pub(crate) struct Qwen4ExpPagedConfig {
    inner: HybridPagedKvCacheConfig,
    main_aux_bytes_per_token: usize,
    mtp_aux_bytes_per_token: usize,
    dense_kv_cap: usize,
    main_layers: usize,
    host_kv: bool,
    mtp_host_kv: bool,
    qsa_prefill: Option<QsaPagedPrefillFeatures>,
}

impl Qwen4ExpPagedConfig {
    pub(crate) fn new(
        base: ModelConfigMetadata,
        layer_types: &[config::LayerType],
        aux_dim: usize,
        dense_kv_cap: usize,
    ) -> Self {
        let aux_bytes = aux_dim * F16_BYTES;
        Self {
            inner: HybridPagedKvCacheConfig::new(
                base,
                layer_types
                    .iter()
                    .map(|ty| matches!(ty, config::LayerType::FullAttention))
                    .collect(),
            )
            .with_uniform_prefix_prefill_attention_features(Default::default()),
            main_aux_bytes_per_token: aux_bytes,
            mtp_aux_bytes_per_token: aux_bytes,
            dense_kv_cap,
            main_layers: layer_types.len(),
            host_kv: false,
            mtp_host_kv: false,
            qsa_prefill: None,
        }
    }

    pub(crate) fn with_main_layers(mut self, main_layers: usize) -> Self {
        self.main_layers = main_layers;
        self
    }

    pub(crate) fn with_host_kv(mut self) -> Self {
        self.host_kv = true;
        self
    }

    pub(crate) fn with_mtp_host_kv(mut self) -> Self {
        self.mtp_host_kv = true;
        self
    }

    pub(crate) fn with_aux_bytes_per_token(mut self, main_bytes: usize, mtp_bytes: usize) -> Self {
        self.main_aux_bytes_per_token = main_bytes;
        self.mtp_aux_bytes_per_token = mtp_bytes;
        self
    }

    fn is_host_kv_layer(&self, layer_idx: usize) -> bool {
        if !self.inner.layer_has_paged_kv_cache(layer_idx) {
            return false;
        }
        if layer_idx < self.main_layers {
            self.host_kv
        } else {
            self.host_kv && self.mtp_host_kv
        }
    }

    fn aux_bytes_for_layer(&self, layer_idx: usize) -> usize {
        if !self.inner.layer_has_paged_kv_cache(layer_idx) {
            0
        } else if layer_idx < self.main_layers {
            self.main_aux_bytes_per_token
        } else {
            self.mtp_aux_bytes_per_token
        }
    }

    pub(crate) fn with_v100_int8_paged_kv(mut self) -> Self {
        self.inner = self.inner.with_v100_int8_paged_kv();
        self
    }

    pub(crate) fn with_v100_int8_paged_kv_default(mut self) -> Self {
        self.inner = self.inner.with_v100_int8_paged_kv_default();
        self
    }

    fn with_qsa_prefill(mut self, qsa: config::QsaConfig) -> Self {
        use crate::v100::qsa_backend::IndexerBackend;

        self.qsa_prefill = Some(QsaPagedPrefillFeatures {
            compression_ratio: qsa.compress_ratio,
            topk: qsa.block_topk(),
            index_heads: qsa.n_heads,
            index_head_dim: qsa.head_dim,
            indexer: match IndexerBackend::from_env() {
                IndexerBackend::PerQuery => QsaPagedIndexer::PerQuery,
                IndexerBackend::TensorCore => QsaPagedIndexer::TensorCore,
                IndexerBackend::Gemm => QsaPagedIndexer::Gemm,
            },
            chunk_read: QsaPagedChunkRead::from_env(),
        });
        self
    }
}

impl ModelConfigLike for Qwen4ExpPagedConfig {
    fn qsa_paged_prefill_features(&self, layer_idx: usize) -> Option<QsaPagedPrefillFeatures> {
        self.inner
            .layer_has_paged_kv_cache(layer_idx)
            .then_some(self.qsa_prefill)
            .flatten()
    }

    fn supports_v100_int8_paged_kv(&self) -> bool {
        self.inner.supports_v100_int8_paged_kv()
    }

    fn defaults_to_v100_int8_paged_kv(&self) -> bool {
        self.inner.defaults_to_v100_int8_paged_kv()
    }

    fn paged_kv_auxiliary_bytes_per_token(&self, layer_idx: usize) -> usize {
        self.aux_bytes_for_layer(layer_idx)
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_host_kv_layer(layer_idx) {
            0
        } else {
            self.inner.num_kv_heads_for_layer(layer_idx)
        }
    }
    fn num_attn_heads(&self) -> usize {
        self.inner.num_attn_heads()
    }
    fn k_head_dim(&self) -> usize {
        self.inner.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.inner.v_head_dim()
    }
    fn attention_backend_kind(&self) -> crate::paged_attention::AttentionBackendKind {
        self.inner.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(
        &self,
        layer_idx: usize,
    ) -> crate::paged_attention::AttentionBackendKind {
        self.inner.attention_backend_kind_for_layer(layer_idx)
    }
    // Token-major rows keep sparse gathers coalesced; decode never runs FlashInfer's group-limited kernels
    fn kv_cache_layout(&self) -> crate::paged_attention::KvCacheLayout {
        // Below sm80 the HND write/gather kernels are stubs; the QSA kernels also read the split-x layout
        if !crate::v100::policy::flashinfer_allowed_by_hardware() {
            return self.inner.kv_cache_layout();
        }
        if cfg!(feature = "cuda") {
            crate::paged_attention::KvCacheLayout::FlashInferHnd
        } else {
            self.inner.kv_cache_layout()
        }
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> crate::paged_attention::KvCacheLayout {
        if !crate::v100::policy::flashinfer_allowed_by_hardware() {
            return self.inner.kv_cache_layout_for_layer(layer_idx);
        }
        if cfg!(feature = "cuda") {
            crate::paged_attention::KvCacheLayout::FlashInferHnd
        } else {
            self.inner.kv_cache_layout_for_layer(layer_idx)
        }
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.inner.kv_cache_elements_per_token()
    }
    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.inner.layer_has_paged_kv_cache(layer_idx)
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        let aux_elems = self.aux_bytes_for_layer(layer_idx).div_ceil(F16_BYTES);
        if self.is_host_kv_layer(layer_idx) {
            Some(aux_elems)
        } else {
            self.inner
                .layer_kv_cache_elements_per_token(layer_idx)
                .map(|elements| elements + aux_elems)
        }
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<crate::paged_attention::PrefixPrefillAttentionFeatures> {
        self.inner.prefix_prefill_attention_features(layer_idx)
    }
    fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
        Some(self.dense_kv_cap)
    }
}

/// The multimodal loader's entry point for this model under [`crate::v100::enabled`].
pub(crate) fn load(
    config: &str,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> anyhow::Result<Box<dyn MultimodalModel + Send + Sync>> {
    let cfg: Config = serde_json::from_str(config)?;
    Ok(Box::new(Qwen4ExpModel::new(
        &cfg,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?))
}

pub struct Qwen4ExpModel {
    text: Qwen4ExpTextModel,
    mtp_n_predict: std::sync::atomic::AtomicUsize,
    mtp_auto_depth: std::sync::atomic::AtomicBool,
    mtp5_ema: Mutex<speculative::Mtp5EmaDepthController>,
    mtp_proposer: crate::speculative::builtin_mtp::BuiltinMtpProposer,
    #[cfg(feature = "v100")]
    dflash: Mutex<Option<Arc<dflash2::QwenDFlashProposer>>>,
    mtp_raw_tail_scope: Mutex<Option<speculative::MtpRawTailScope>>,
    draft_lm_head: Mutex<Option<Arc<dyn mistralrs_quant::QuantMethod>>>,
    #[cfg(feature = "cuda")]
    mtp_graphs: Mutex<speculative::MtpGraphCache>,
    vision: Option<Qwen3VLVisionModel>,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Qwen4ExpModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vision_vb = if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
            vb.pp("vision_tower")
        } else {
            vb.pp("model").pp("visual")
        }
        .without_lora_registry();
        let vision = cfg
            .vision_config
            .as_ref()
            .map(|vision_cfg| {
                Qwen3VLVisionModel::new(
                    vision_cfg,
                    vision_vb.set_device(normal_loading_metadata.real_device.clone()),
                )
            })
            .transpose()?;
        // Use top-level quantization_config if present, otherwise fall back to text_config's
        let mut text_config = cfg.text_config.clone();
        if cfg.quantization_config.is_some() {
            text_config.quantization_config = cfg.quantization_config.clone();
        }
        let text = Qwen4ExpTextModel::new(
            &text_config,
            vb.clone(),
            cfg.tie_word_embeddings,
            cfg.mtp,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            mtp_n_predict: std::sync::atomic::AtomicUsize::new(0),
            mtp_auto_depth: std::sync::atomic::AtomicBool::new(false),
            mtp5_ema: Mutex::new(speculative::Mtp5EmaDepthController::new({
                #[cfg(feature = "v100")]
                {
                    config::hierarchical_tp8_enabled()
                }
                #[cfg(not(feature = "v100"))]
                {
                    false
                }
            })),
            mtp_proposer: Default::default(),
            #[cfg(feature = "v100")]
            dflash: Mutex::new(None),
            mtp_raw_tail_scope: Mutex::new(None),
            draft_lm_head: Mutex::new(None),
            #[cfg(feature = "cuda")]
            mtp_graphs: Mutex::new(Default::default()),
            vision,
            spatial_merge_size: cfg
                .vision_config
                .as_ref()
                .map_or(0, |vision| vision.spatial_merge_size),
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            vision_end_token_id: cfg.vision_end_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    fn vision(&self) -> Result<&Qwen3VLVisionModel> {
        self.vision
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("this Qwen4-Exp checkpoint has no vision tower"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        input_ids: &Tensor,
        input_ids_full: &Tensor,
        pixel_values: Option<Tensor>,
        pixel_values_videos: Option<Tensor>,
        image_grid_thw: Option<Tensor>,
        video_grid_thw: Option<Tensor>,
        rope_img_grid_thw: Option<Tensor>,
        rope_vid_grid_thw: Option<Tensor>,
        seqlens: Vec<usize>,
        continuous_img_pad: Vec<Vec<(usize, usize)>>,
        continuous_vid_pad: Vec<Vec<(usize, usize)>>,
        image_hashes: &[u64],
        video_hashes: &[u64],
        packed_layout: Option<&PackedMultimodalLayout>,
        prompt_position_ids: Option<&Tensor>,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let seqlen_offsets = ctx.seqlen_offsets();
        // Later chunks and decode rows attend through the paged cache, so only the first chunk needs a mask
        let attention_mask = if ctx.is_first_prompt_chunk() {
            if self.text.raw_tail_enabled
                && self.text.cfg.sliding_window.is_none()
                && input_ids.device().is_cuda()
                && input_ids.dim(1)? > 1
            {
                AttentionMask::CausalFlash
            } else {
                CausalMasker.make_causal_mask(
                    input_ids,
                    &seqlen_offsets as &dyn PastKvLenCache,
                    self.text.dtype,
                    &CausalMaskConfig {
                        sliding_window: self.text.cfg.sliding_window,
                        ..Default::default()
                    },
                )?
            }
        } else {
            AttentionMask::None
        };

        let input_embeds = self.text.embed_tokens(input_ids)?;
        if let Some(layout) = packed_layout {
            let position_ids = prompt_position_ids.ok_or_else(|| {
                candle_core::Error::msg("packed Qwen4-Exp prefill is missing prompt position IDs")
            })?;
            let input_embeds = if pixel_values.is_none() && pixel_values_videos.is_none() {
                input_embeds
            } else {
                PackedVisualEncoder::new(
                    self.vision()?,
                    &self.encoder_cache,
                    self.spatial_merge_size,
                )
                .prepare(PackedVisualInput {
                    input_embeds,
                    pixel_values: pixel_values.as_ref(),
                    pixel_values_videos: pixel_values_videos.as_ref(),
                    image_grid_thw: image_grid_thw.as_ref(),
                    video_grid_thw: video_grid_thw.as_ref(),
                    image_hashes,
                    video_hashes,
                    layout,
                })?
                .input_embeds
            };
            return self.text.forward_embeds(
                input_embeds,
                input_ids,
                &attention_mask,
                position_ids,
                ctx,
            );
        }
        let mut input_embeds = input_embeds;
        let hidden_dim = input_embeds.dim(D::Minus1)?;
        for (media, grid, hashes, pads, modality) in [
            (
                pixel_values.as_ref(),
                image_grid_thw.as_ref(),
                image_hashes,
                &continuous_img_pad,
                CacheModality::Image,
            ),
            (
                pixel_values_videos.as_ref(),
                video_grid_thw.as_ref(),
                video_hashes,
                &continuous_vid_pad,
                CacheModality::Video,
            ),
        ] {
            let Some(media) = media else {
                continue;
            };
            let Some(grid) = grid else {
                candle_core::bail!("{modality:?} pixel values require a grid_thw");
            };
            let mut media = media.clone();
            if media.rank() > 2 {
                let last_dim = media.dim(D::Minus1)?;
                media = media.reshape(((), last_dim))?;
            }
            let vision = self.vision()?;
            let (embeds, _) = if hashes.is_empty() {
                vision.forward(&media, grid)?
            } else {
                let items =
                    VisualEncoder::new(vision, &self.encoder_cache, self.spatial_merge_size)
                        .encode(&media, grid, hashes, modality)?;
                concatenate_visual_items(&items)?
            };
            let embeds = embeds
                .to_device(input_embeds.device())?
                .to_dtype(self.text.dtype)?;
            let expected: usize = pads
                .iter()
                .flat_map(|spans| spans.iter().map(|(s, e)| e - s))
                .sum();
            if embeds.dim(0)? != expected {
                candle_core::bail!(
                    "{modality:?} embedding length {} does not match placeholder tokens {expected}",
                    embeds.dim(0)?
                );
            }
            let mut offset = 0usize;
            for (batch, spans) in pads.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &embeds.narrow(0, offset, len)?.unsqueeze(0)?,
                    )?;
                    offset += len;
                }
            }
        }

        let position_ids = crate::vision_models::qwen4_exp::prepared_mrope_position_ids(
            input_ids,
            prompt_position_ids,
            rope_img_grid_thw.is_some() || rope_vid_grid_thw.is_some(),
            ctx,
        )?;
        let position_ids = match position_ids {
            Some(position_ids) => position_ids,
            None => {
                let mut ropeidx_attn_mask_bs = Vec::new();
                let max_seqlens = *seqlens
                    .iter()
                    .max()
                    .ok_or(candle_core::Error::Msg("seqlens is empty".to_string()))?;
                for len in &seqlens {
                    ropeidx_attn_mask_bs.push(Tensor::new(
                        [vec![1f32; *len], vec![0f32; max_seqlens - len]].concat(),
                        input_ids.device(),
                    )?);
                }
                let ropeidx_attn_mask = Tensor::stack(&ropeidx_attn_mask_bs, 0)?;
                let (position_ids, mrope_position_deltas) =
                    crate::vision_models::qwen3_vl::get_rope_index(
                        input_ids_full,
                        rope_img_grid_thw.as_ref(),
                        rope_vid_grid_thw.as_ref(),
                        &AttentionMask::Custom(ropeidx_attn_mask),
                        self.spatial_merge_size,
                        self.image_token_id,
                        self.video_token_id,
                        self.vision_start_token_id,
                        self.vision_end_token_id,
                    )?;
                crate::vision_models::mrope_position_ids_for_input(
                    &position_ids,
                    &mrope_position_deltas,
                    input_ids,
                    seqlen_offsets,
                )?
            }
        };

        self.text
            .forward_embeds(input_embeds, input_ids, &attention_mask, &position_ids, ctx)
    }
}

impl crate::block_diffusion::BlockDiffusionMixin for Qwen4ExpModel {}

impl MultimodalModel for Qwen4ExpModel {
    fn host_session_auxiliary_owner(
        &self,
    ) -> Option<&dyn crate::paged_attention::session_snapshot::HostSessionAuxiliaryOwner> {
        Some(self)
    }

    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen3VLVisionSpecificArgs {
            input_ids_full,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            rope_img_grid_thw,
            rope_vid_grid_thw,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            image_hashes,
            video_hashes,
            packed_layout,
            prompt_position_ids,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen3VLVisionSpecificArgs`");
        let pixel_values_video = pixel_values_videos.or_else(|| {
            (image_grid_thw.is_none() && video_grid_thw.is_some())
                .then(|| pixel_values.clone())
                .flatten()
        });
        let pixel_values = (image_grid_thw.is_some()).then_some(pixel_values).flatten();
        let rope_img = rope_img_grid_thw.or(image_grid_thw.clone());
        let rope_vid = rope_vid_grid_thw.or(video_grid_thw.clone());
        self.forward(
            input_ids,
            &input_ids_full,
            pixel_values,
            pixel_values_video,
            image_grid_thw,
            video_grid_thw,
            rope_img,
            rope_vid,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            &image_hashes,
            &video_hashes,
            packed_layout.as_ref(),
            prompt_position_ids.as_ref(),
            ctx,
        )
    }
    fn cache(&self) -> &EitherCache {
        &self.text.cache
    }
    fn device(&self) -> &Device {
        &self.text.device
    }
    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len
    }
    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs()
    }
    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs_for_args(&self, model_specific_args: &dyn Any) -> bool {
        self.supports_cuda_decode_graphs()
            && model_specific_args
                .downcast_ref::<Qwen3VLVisionSpecificArgs>()
                .is_some()
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.text.cfg
    }
    fn configure_paged_aux(
        &mut self,
        config: crate::paged_attention::PagedAttentionConfig,
    ) -> Result<()> {
        self.text.configure_paged_aux(config)?;
        crate::pipeline::register_paged_kv_auxiliary_block_store(self.text.paged_aux_block_store());
        Ok(())
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        let main_layers = self.text.layer_types.len();
        let mut layer_types = self.text.layer_types.clone();
        layer_types.extend(
            self.text
                .mtp
                .as_ref()
                .map(|_| config::LayerType::FullAttention),
        );
        let compact_aux_bytes = self
            .text
            .qsa
            .head_dim
            .div_ceil(self.text.qsa.compress_ratio)
            * F16_BYTES;
        let full_aux_bytes = self.text.full_aux_dim * F16_BYTES;
        let use_index_i8 = crate::v100::enabled()
            && crate::v100::qsa_indexer::index_i8_enabled()
            && self.text.dtype == candle_core::DType::F16
            && self.text.qsa.head_dim == crate::cuda::qwen4_exp::QSA_HEAD_DIM
            && self.text.qsa.compress_ratio == QSA_INDEX_I8_RATIO
            && self.text.device.is_cuda();
        let raw_tail_bytes = if use_index_i8 {
            QSA_INDEX_I8_BYTES_PER_TOKEN
        } else {
            compact_aux_bytes
        };
        let main_aux_bytes = if self.text.raw_tail_enabled {
            raw_tail_bytes
        } else {
            full_aux_bytes
        };
        let mtp_aux_bytes = if self.text.mtp_raw_tail_enabled {
            raw_tail_bytes
        } else {
            full_aux_bytes
        };
        let mut config = Qwen4ExpPagedConfig::new(
            self.text.cfg.clone(),
            &layer_types,
            self.text.aux_dim,
            self.text.dense_kv_cap,
        )
        .with_main_layers(main_layers)
        .with_aux_bytes_per_token(main_aux_bytes, mtp_aux_bytes);
        if self.text.has_cold_qsa_tier() || crate::v100::qsa_cold_tier::host_kv_enabled() {
            config = config.with_host_kv();
            if self.text.has_mtp_cold_qsa_tier()
                || (self.text.mtp.is_some() && crate::v100::qsa_cold_tier::host_kv_enabled())
            {
                config = config.with_mtp_host_kv();
            }
        }
        Arc::new(if self.text.raw_tail_enabled {
            config
                .with_v100_int8_paged_kv_default()
                .with_qsa_prefill(self.text.qsa)
        } else if self.text.supports_int8_paged_kv() {
            config.with_v100_int8_paged_kv_default()
        } else {
            config
        })
    }
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        let (batch_size, seq_len) = input_ids.dims2().expect("input ids must be rank 2");
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: input_ids.clone(),
            pixel_values_videos: None,
            image_grid_thw: None,
            video_grid_thw: None,
            rope_img_grid_thw: None,
            rope_vid_grid_thw: None,
            seqlens: vec![seq_len; batch_size],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
            video_hashes: vec![],
            packed_layout: None,
            prompt_position_ids: None,
        })
    }
    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for Qwen4ExpModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        if let Some(vision) = &self.vision {
            tensors.extend(vision.residual_tensors());
        }
        tensors
    }
}

impl AnyMoeBaseModelMixin for Qwen4ExpModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::{KvCacheLayout, PagedCacheType};

    #[test]
    fn raw_tail_int8_metadata_budgets_only_completed_keys_and_qsa_layers() {
        let qsa = config::QsaConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        };
        let layer_types: Vec<_> = (0..48)
            .map(|layer| {
                if layer % 4 == 3 {
                    config::LayerType::FullAttention
                } else {
                    config::LayerType::LinearAttention
                }
            })
            .collect();
        let base = ModelConfigMetadata {
            max_seq_len: 262144,
            num_layers: layer_types.len(),
            hidden_size: 2560,
            num_attn_heads: 6,
            num_kv_heads: 1,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let config = Qwen4ExpPagedConfig::new(base, &layer_types, 32, qsa.max_selected_tokens());
        assert!(!config.supports_v100_int8_paged_kv());
        assert!(!config.defaults_to_v100_int8_paged_kv());
        assert!(config.qsa_paged_prefill_features(3).is_none());
        let config = config
            .with_v100_int8_paged_kv_default()
            .with_qsa_prefill(qsa);
        assert!(config.supports_v100_int8_paged_kv());
        assert!(config.defaults_to_v100_int8_paged_kv());
        assert_eq!(
            PagedCacheType::Auto.bytes_per_token(candle_core::DType::F16, &config),
            13056
        );
        assert_eq!(
            PagedCacheType::I8G64.bytes_per_token(candle_core::DType::F16, &config),
            7104
        );
        assert_eq!(config.paged_kv_auxiliary_bytes_per_token(0), 0);
        assert_eq!(config.paged_kv_auxiliary_bytes_per_token(3), 64);
        assert!(config.qsa_paged_prefill_features(0).is_none());
        let features = config.qsa_paged_prefill_features(3).unwrap();
        assert_eq!(features.compression_ratio, 4);
        assert_eq!(features.topk, 512);
        assert_eq!(features.index_heads, 4);
        assert_eq!(features.index_head_dim, 128);
    }

    #[test]
    fn host_kv_metadata_budgets_block_keys_only_on_main_qsa_and_keeps_mtp_kv() {
        let mut layer_types: Vec<_> = (0..48)
            .map(|layer| {
                if layer % 4 == 3 {
                    config::LayerType::FullAttention
                } else {
                    config::LayerType::LinearAttention
                }
            })
            .collect();
        let base_no_mtp = ModelConfigMetadata {
            max_seq_len: 262144,
            num_layers: layer_types.len(),
            hidden_size: 2560,
            num_attn_heads: 6,
            num_kv_heads: 1,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let host_cfg = Qwen4ExpPagedConfig::new(base_no_mtp.clone(), &layer_types, 32, 2048)
            .with_v100_int8_paged_kv_default()
            .with_host_kv();
        assert_eq!(host_cfg.num_kv_heads_for_layer(3), 0);
        assert_eq!(host_cfg.layer_kv_cache_elements_per_token(3), Some(32));
        assert_eq!(
            PagedCacheType::I8G64.bytes_per_token(candle_core::DType::F16, &host_cfg),
            768
        );
        assert_eq!(
            PagedCacheType::Auto.bytes_per_token(candle_core::DType::F16, &host_cfg),
            768
        );

        // Appending the MTP head preserves HBM KV heads on layer 48 while main QSA stays host-only.
        layer_types.push(config::LayerType::FullAttention);
        let mut base_with_mtp = base_no_mtp;
        base_with_mtp.num_layers = layer_types.len();
        let host_mtp = Qwen4ExpPagedConfig::new(base_with_mtp, &layer_types, 32, 2048)
            .with_main_layers(48)
            .with_v100_int8_paged_kv_default()
            .with_host_kv();
        assert_eq!(host_mtp.num_kv_heads_for_layer(3), 0);
        assert_eq!(host_mtp.num_kv_heads_for_layer(48), 1);
        assert_eq!(
            PagedCacheType::I8G64.bytes_per_token(candle_core::DType::F16, &host_mtp),
            768 + 592
        );
    }

    #[test]
    fn host_kv_index_i8_8m_budget_fits_under_5500_mib() {
        const CONTEXT_8M: usize = 8 * 1024 * 1024;
        const BLOCK_SIZE: usize = 32;
        const MIB_BYTES: usize = 1024 * 1024;
        const MAX_BUDGET_MIB: usize = 5500;

        let mut layer_types: Vec<_> = (0..48)
            .map(|layer| {
                if layer % 4 == 3 {
                    config::LayerType::FullAttention
                } else {
                    config::LayerType::LinearAttention
                }
            })
            .collect();
        let base_no_mtp = ModelConfigMetadata {
            max_seq_len: 524_288,
            num_layers: layer_types.len(),
            hidden_size: 2560,
            num_attn_heads: 6,
            num_kv_heads: 1,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let blocks = CONTEXT_8M.div_ceil(BLOCK_SIZE) + 1;

        let no_mtp = Qwen4ExpPagedConfig::new(base_no_mtp.clone(), &layer_types, 32, 2048)
            .with_main_layers(48)
            .with_aux_bytes_per_token(QSA_INDEX_I8_BYTES_PER_TOKEN, QSA_INDEX_I8_BYTES_PER_TOKEN)
            .with_v100_int8_paged_kv_default()
            .with_host_kv();
        assert_eq!(no_mtp.num_kv_heads_for_layer(3), 0);
        assert_eq!(no_mtp.paged_kv_auxiliary_bytes_per_token(0), 0);
        assert_eq!(no_mtp.paged_kv_auxiliary_bytes_per_token(3), 34);
        let no_mtp_bpt = PagedCacheType::I8G64.bytes_per_token(candle_core::DType::F16, &no_mtp);
        assert_eq!(no_mtp_bpt, 12 * 34);
        assert_eq!(
            PagedCacheType::Auto.bytes_per_token(candle_core::DType::F16, &no_mtp),
            no_mtp_bpt
        );
        let no_mtp_mib = (blocks * BLOCK_SIZE * no_mtp_bpt).div_ceil(MIB_BYTES);
        assert_eq!(no_mtp_mib, 3265);
        assert!(no_mtp_mib <= MAX_BUDGET_MIB);

        layer_types.push(config::LayerType::FullAttention);
        let mut base_with_mtp = base_no_mtp;
        base_with_mtp.num_layers = layer_types.len();
        let with_mtp = Qwen4ExpPagedConfig::new(base_with_mtp, &layer_types, 32, 2048)
            .with_main_layers(48)
            .with_aux_bytes_per_token(QSA_INDEX_I8_BYTES_PER_TOKEN, QSA_INDEX_I8_BYTES_PER_TOKEN)
            .with_v100_int8_paged_kv_default()
            .with_host_kv()
            .with_mtp_host_kv();
        assert_eq!(with_mtp.num_kv_heads_for_layer(3), 0);
        assert_eq!(with_mtp.num_kv_heads_for_layer(48), 0);
        assert_eq!(with_mtp.paged_kv_auxiliary_bytes_per_token(0), 0);
        assert_eq!(with_mtp.paged_kv_auxiliary_bytes_per_token(3), 34);
        assert_eq!(with_mtp.paged_kv_auxiliary_bytes_per_token(48), 34);
        let with_mtp_bpt =
            PagedCacheType::I8G64.bytes_per_token(candle_core::DType::F16, &with_mtp);
        assert_eq!(with_mtp_bpt, 13 * 34);
        assert_eq!(
            PagedCacheType::Auto.bytes_per_token(candle_core::DType::F16, &with_mtp),
            with_mtp_bpt
        );
        let with_mtp_mib = (blocks * BLOCK_SIZE * with_mtp_bpt).div_ceil(MIB_BYTES);
        assert_eq!(with_mtp_mib, 3537);
        assert!(with_mtp_mib <= MAX_BUDGET_MIB);
    }
}
