//! The HF GLM-5.3 safetensors checkpoint as the VarBuilder the GLM5-Next modules load from: HF tensor names and layouts
//! mapped onto the names, shapes and dtypes the modules request, every transform done once at load.

use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Context;
use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init};
use mistralrs_quant::{
    safetensors::MmapedSafetensors, ShardedSafeTensors, ShardedVarBuilder, TensorShapes,
};
use serde::Deserialize;

use super::{
    config::{Glm5NextConfig, Glm5NextHfConfig, Glm5NextLayerType, GLM5_MTP_LAYER_TYPE},
    direct_load::{Glm5NextDirectLoader, Glm5NextDirectSource},
    load_stats::{timed, timed_bytes, LoadStep},
};

pub const HF_INDEX_FILE: &str = "model.safetensors.index.json";
pub const HF_CONFIG_FILE: &str = "config.json";
pub const HF_LAYERS_PREFIX: &str = "model.language_model.layers.";
const HF_TEXT_PREFIX: &str = "model.language_model.";
pub const HF_VISION_PREFIX: &str = "model.visual.";
const HF_ATTN_PREFIX: &str = "self_attn.";
const HF_HC_PREFIX: &str = "hc_";
const HF_CONV_SUFFIX: &str = "_conv1d.weight";
const MODULE_LAYERS_PREFIX: &str = "model.layers.";
const MODULE_TEXT_PREFIX: &str = "model.";
const MODULE_KDA_PREFIX: &str = "linear_attn.";
const CONV_IN_CHANNELS: usize = 1;

/// How an HF tensor becomes the tensor a module requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfTransform {
    Plain,
    /// `[C, ...]` to one axis, as `dt_bias` and the norms are read.
    Flatten,
    /// A depthwise conv kernel `[C, (1,) K]` as `[C, 1, K]`.
    Conv,
    /// `A_log` as the GGUF `ssm_a = -exp(A_log)` the KDA module reads.
    NegExp,
    /// The key half of `kv_b_proj [heads * (nope + v), kv_lora_rank]` as `attn_k_b [heads, kv_lora_rank, nope]`.
    KvBKey,
    /// The value half of `kv_b_proj` as `attn_v_b [heads, v, kv_lora_rank]`.
    KvBValue,
}

impl HfTransform {
    /// The module-side shape of an HF tensor of `hf_shape`.
    pub fn module_shape(self, hf_shape: &[usize], cfg: &Glm5NextConfig) -> Result<Vec<usize>> {
        let numel = hf_shape.iter().product::<usize>();
        match self {
            Self::Plain => Ok(hf_shape.to_vec()),
            Self::Flatten | Self::NegExp => Ok(vec![numel]),
            Self::Conv => {
                let channels = hf_shape.first().copied().unwrap_or(0);
                if channels == 0 {
                    candle_core::bail!("GLM5-Next conv kernel shape {hf_shape:?} has no channels");
                }
                Ok(vec![channels, CONV_IN_CHANNELS, numel / channels])
            }
            Self::KvBKey | Self::KvBValue => {
                let head_rows = cfg.qk_nope_head_dim + cfg.v_head_dim;
                let &[rows, rank] = hf_shape else {
                    candle_core::bail!("GLM5-Next kv_b_proj must be rank 2, got {hf_shape:?}");
                };
                if !rows.is_multiple_of(head_rows) {
                    candle_core::bail!(
                        "GLM5-Next kv_b_proj rows {rows} are not a multiple of nope + v = {head_rows}"
                    );
                }
                let heads = rows / head_rows;
                Ok(if self == Self::KvBKey {
                    vec![heads, rank, cfg.qk_nope_head_dim]
                } else {
                    vec![heads, cfg.v_head_dim, rank]
                })
            }
        }
    }
}

fn layer_attention_type(cfg: &Glm5NextConfig, layer: usize) -> Glm5NextLayerType {
    cfg.layer_types
        .get(layer)
        .copied()
        .unwrap_or(GLM5_MTP_LAYER_TYPE)
}

fn kda_tensor(attn: &str) -> (String, HfTransform) {
    let (name, transform) = match attn {
        "A_log" => ("ssm_a".to_string(), HfTransform::NegExp),
        "dt_bias" => ("dt_bias".to_string(), HfTransform::Flatten),
        "o_norm.weight" => ("norm.weight".to_string(), HfTransform::Flatten),
        _ => match attn.strip_suffix(HF_CONV_SUFFIX) {
            Some(qkv) => (format!("conv1d_{qkv}.weight"), HfTransform::Conv),
            None => (attn.to_string(), HfTransform::Plain),
        },
    };
    (format!("{MODULE_KDA_PREFIX}{name}"), transform)
}

fn mla_tensors(attn: &str) -> Vec<(String, HfTransform)> {
    match attn {
        "kv_b_proj.weight" => vec![
            ("self_attn.attn_k_b.weight".to_string(), HfTransform::KvBKey),
            (
                "self_attn.attn_v_b.weight".to_string(),
                HfTransform::KvBValue,
            ),
        ],
        "indexer.index_kpool_compress_gate" => vec![(
            "self_attn.indexer.k_pool.gate.weight".to_string(),
            HfTransform::Plain,
        )],
        "indexer.index_kpool_compress_ape" => {
            vec![(
                "self_attn.indexer.k_pool.ape".to_string(),
                HfTransform::Plain,
            )]
        }
        _ => vec![(format!("{HF_ATTN_PREFIX}{attn}"), HfTransform::Plain)],
    }
}

fn layer_tensors(tensor: &str, layer_type: Glm5NextLayerType) -> Vec<(String, HfTransform)> {
    if let Some((site, part)) = tensor
        .strip_prefix(HF_HC_PREFIX)
        .and_then(|hc| hc.split_once('_'))
    {
        return vec![(format!("hc_{site}.{part}.weight"), HfTransform::Plain)];
    }
    let Some(attn) = tensor.strip_prefix(HF_ATTN_PREFIX) else {
        return vec![(tensor.to_string(), HfTransform::Plain)];
    };
    match layer_type {
        Glm5NextLayerType::LinearAttention => vec![kda_tensor(attn)],
        Glm5NextLayerType::MlaAttention => mla_tensors(attn),
    }
}

/// The module tensors (name and transform) HF tensor `hf_name` feeds; none for tensors the text model never reads.
pub fn module_tensors(hf_name: &str, cfg: &Glm5NextConfig) -> Vec<(String, HfTransform)> {
    if hf_name.starts_with(HF_VISION_PREFIX) {
        return Vec::new();
    }
    if let Some(rest) = hf_name.strip_prefix(HF_LAYERS_PREFIX) {
        let Some((layer, tensor)) = rest
            .split_once('.')
            .and_then(|(idx, tensor)| Some((idx.parse::<usize>().ok()?, tensor)))
        else {
            return Vec::new();
        };
        return layer_tensors(tensor, layer_attention_type(cfg, layer))
            .into_iter()
            .map(|(name, transform)| (format!("{MODULE_LAYERS_PREFIX}{layer}.{name}"), transform))
            .collect();
    }
    if let Some(rest) = hf_name.strip_prefix(HF_TEXT_PREFIX) {
        return vec![(format!("{MODULE_TEXT_PREFIX}{rest}"), HfTransform::Plain)];
    }
    vec![(hf_name.to_string(), HfTransform::Plain)]
}

struct HfEntry {
    source: String,
    transform: HfTransform,
    shape: Vec<usize>,
}

/// A [`SimpleBackend`] over the memory-mapped HF shards that answers with module tensor names.
pub struct Glm5NextHfBackend {
    st: MmapedSafetensors,
    entries: HashMap<String, HfEntry>,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
}

impl Glm5NextHfBackend {
    pub fn new(st: MmapedSafetensors, cfg: &Glm5NextConfig) -> Result<Self> {
        let mut entries = HashMap::new();
        for (source, view) in st.tensors() {
            for (module, transform) in module_tensors(&source, cfg) {
                let shape = transform.module_shape(view.shape(), cfg)?;
                entries.insert(
                    module,
                    HfEntry {
                        source: source.clone(),
                        transform,
                        shape,
                    },
                );
            }
        }
        Ok(Self {
            st,
            entries,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            v_head_dim: cfg.v_head_dim,
        })
    }

    /// The HF tensor behind module tensor `name`.
    pub fn source_of(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(|entry| entry.source.as_str())
    }

    fn host_f32(&self, entry: &HfEntry) -> Result<Tensor> {
        timed(LoadStep::Read, || {
            self.st.load(&entry.source, &Device::Cpu, Some(DType::F32))
        })
    }

    fn load(&self, entry: &HfEntry, dtype: DType, dev: &Device) -> Result<Tensor> {
        let host = match entry.transform {
            HfTransform::Plain | HfTransform::Flatten | HfTransform::Conv => {
                let step = if dev.is_cpu() {
                    LoadStep::Read
                } else {
                    LoadStep::Upload
                };
                let bytes = (entry.shape.iter().product::<usize>() * dtype.size_in_bytes()) as u64;
                return timed_bytes(step, bytes, || {
                    self.st.load(&entry.source, dev, Some(dtype))
                })?
                .reshape(entry.shape.as_slice());
            }
            HfTransform::NegExp => timed(LoadStep::Convert, || {
                self.host_f32(entry)?
                    .exp()?
                    .neg()?
                    .reshape(entry.shape.as_slice())
            })?,
            HfTransform::KvBKey | HfTransform::KvBValue => {
                let w = self.host_f32(entry)?;
                timed(LoadStep::Convert, || {
                    let (rows, rank) = w.dims2()?;
                    let head_rows = self.qk_nope_head_dim + self.v_head_dim;
                    let per_head = w.reshape((rows / head_rows, head_rows, rank))?;
                    if entry.transform == HfTransform::KvBKey {
                        per_head
                            .narrow(1, 0, self.qk_nope_head_dim)?
                            .transpose(1, 2)?
                            .contiguous()
                    } else {
                        per_head
                            .narrow(1, self.qk_nope_head_dim, self.v_head_dim)?
                            .contiguous()
                    }
                })?
            }
        };
        timed(LoadStep::Upload, || host.to_dtype(dtype)?.to_device(dev))
    }
}

impl SimpleBackend for Glm5NextHfBackend {
    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &s {
            Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: s,
                got: tensor.shape().clone(),
            }
            .bt())?
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        let entry = self.entries.get(name).ok_or_else(|| {
            candle_core::Error::CannotFindTensor {
                path: name.to_string(),
            }
            .bt()
        })?;
        self.load(entry, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
}

impl TensorShapes for Glm5NextHfBackend {
    fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
        self.entries
            .iter()
            .map(|(name, entry)| (name.clone(), entry.shape.clone()))
            .collect()
    }
}

#[derive(Deserialize)]
struct HfIndex {
    weight_map: HashMap<String, String>,
}

/// An HF GLM-5.3 checkpoint directory: its `config.json` and the safetensors index.
pub struct Glm5NextHfCheckpoint {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
}

impl Glm5NextHfCheckpoint {
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let index_path = dir.join(HF_INDEX_FILE);
        let index: HfIndex = serde_json::from_str(
            &std::fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?,
        )
        .with_context(|| format!("parsing {}", index_path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map: index.weight_map,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn config(&self) -> anyhow::Result<Glm5NextHfConfig> {
        Glm5NextHfConfig::from_file(&self.dir.join(HF_CONFIG_FILE))
    }

    pub fn weight_map(&self) -> &HashMap<String, String> {
        &self.weight_map
    }

    /// The shard files holding any HF tensor whose name starts with one of `prefixes`, sorted.
    pub fn files_with_prefixes(&self, prefixes: &[&str]) -> Vec<PathBuf> {
        self.weight_map
            .iter()
            .filter(|(name, _)| prefixes.iter().any(|prefix| name.starts_with(prefix)))
            .map(|(_, file)| file.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|file| self.dir.join(file))
            .collect()
    }

    /// Every shard file the text model reads.
    pub fn text_files(&self) -> Vec<PathBuf> {
        self.weight_map
            .iter()
            .filter(|(name, _)| !name.starts_with(HF_VISION_PREFIX))
            .map(|(_, file)| file.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|file| self.dir.join(file))
            .collect()
    }

    /// Every shard file holding `model.visual.*` weights.
    pub fn vision_files(&self) -> Vec<PathBuf> {
        self.files_with_prefixes(&[HF_VISION_PREFIX])
    }

    /// VarBuilder over `model.visual.*` tensors, or `None` when the checkpoint carries no vision weights.
    pub fn vision_var_builder(
        &self,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<Option<ShardedVarBuilder>> {
        let files = self.vision_files();
        if files.is_empty() {
            return Ok(None);
        }
        // Safety: the shards are mapped read-only and must not change while the builder lives.
        let vb = unsafe {
            ShardedSafeTensors::sharded(
                &files,
                dtype,
                device,
                None,
                Arc::new(|name| name.starts_with(HF_VISION_PREFIX)),
            )?
        };
        Ok(Some(vb))
    }

    /// The modules' VarBuilder over the given shard files (all of [`Self::text_files`] for the whole model).
    pub fn var_builder_from(
        &self,
        files: &[PathBuf],
        cfg: &Glm5NextConfig,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<ShardedVarBuilder> {
        // Safety: the shards are mapped read-only and must not change while the builder lives.
        let st = unsafe { MmapedSafetensors::multi(files)? };
        let backend = Glm5NextHfBackend::new(st, cfg)?;
        Ok(ShardedSafeTensors::wrap(backend, dtype, device.clone()))
    }

    pub fn var_builder(
        &self,
        cfg: &Glm5NextConfig,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<ShardedVarBuilder> {
        self.var_builder_from(&self.text_files(), cfg, dtype, device)
    }

    /// [`Self::var_builder_from`] whose dense linears come from the direct loader, which is returned for the routed
    /// experts; `device` must be CUDA.
    pub fn direct_var_builder_from(
        &self,
        files: &[PathBuf],
        cfg: &Glm5NextConfig,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<(ShardedVarBuilder, Arc<Glm5NextDirectLoader>)> {
        let loader = Arc::new(Glm5NextDirectLoader::open(files, cfg, dtype, device)?);
        let vb = self
            .var_builder_from(files, cfg, dtype, device)?
            .with_weight_source(Arc::new(Glm5NextDirectSource(loader.clone())));
        Ok((vb, loader))
    }

    pub fn direct_var_builder(
        &self,
        cfg: &Glm5NextConfig,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<(ShardedVarBuilder, Arc<Glm5NextDirectLoader>)> {
        self.direct_var_builder_from(&self.text_files(), cfg, dtype, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::config::glm53_flash_config;

    #[test]
    fn hf_names_map_onto_the_module_names() {
        let cfg = glm53_flash_config();
        let one = |hf: &str| {
            let mapped = module_tensors(hf, &cfg);
            assert_eq!(mapped.len(), 1, "{hf}: {mapped:?}");
            mapped.into_iter().next().unwrap()
        };
        let plain = |name: &str| (name.to_string(), HfTransform::Plain);
        let lp = "model.language_model.layers";
        assert_eq!(
            one(&format!("{lp}.0.self_attn.A_log")),
            (
                "model.layers.0.linear_attn.ssm_a".to_string(),
                HfTransform::NegExp
            )
        );
        assert_eq!(
            one(&format!("{lp}.44.self_attn.k_conv1d.weight")),
            (
                "model.layers.44.linear_attn.conv1d_k.weight".to_string(),
                HfTransform::Conv
            )
        );
        assert_eq!(
            one(&format!("{lp}.44.self_attn.o_proj.weight")),
            plain("model.layers.44.linear_attn.o_proj.weight")
        );
        assert_eq!(
            one(&format!("{lp}.43.self_attn.o_proj.weight")),
            plain("model.layers.43.self_attn.o_proj.weight")
        );
        assert_eq!(
            one(&format!("{lp}.3.hc_ffn_fn")),
            plain("model.layers.3.hc_ffn.fn.weight")
        );
        assert_eq!(
            one(&format!(
                "{lp}.3.self_attn.indexer.index_kpool_compress_ape"
            )),
            plain("model.layers.3.self_attn.indexer.k_pool.ape")
        );
        assert_eq!(
            one(&format!("{lp}.3.mlp.experts.287.down_proj.weight_scale_2")),
            plain("model.layers.3.mlp.experts.287.down_proj.weight_scale_2")
        );
        assert_eq!(
            one(&format!("{lp}.45.self_attn.q_a_proj.weight")),
            plain("model.layers.45.self_attn.q_a_proj.weight")
        );
        assert_eq!(
            one("model.language_model.embed_tokens.weight"),
            plain("model.embed_tokens.weight")
        );
        assert_eq!(one("lm_head.weight"), plain("lm_head.weight"));
        assert!(module_tensors("model.visual.blocks.0.attn.qkv.weight", &cfg).is_empty());
        let kv_b = module_tensors(&format!("{lp}.7.self_attn.kv_b_proj.weight"), &cfg);
        assert_eq!(
            kv_b,
            vec![
                (
                    "model.layers.7.self_attn.attn_k_b.weight".to_string(),
                    HfTransform::KvBKey
                ),
                (
                    "model.layers.7.self_attn.attn_v_b.weight".to_string(),
                    HfTransform::KvBValue
                ),
            ]
        );
    }

    #[test]
    fn kv_b_split_matches_the_per_head_layout() -> Result<()> {
        let mut cfg = glm53_flash_config();
        cfg.qk_nope_head_dim = 3;
        cfg.v_head_dim = 2;
        let (heads, rank) = (2, 4);
        let rows = heads * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        assert_eq!(
            HfTransform::KvBKey.module_shape(&[rows, rank], &cfg)?,
            vec![heads, rank, 3]
        );
        assert_eq!(
            HfTransform::KvBValue.module_shape(&[rows, rank], &cfg)?,
            vec![heads, 2, rank]
        );
        assert_eq!(
            HfTransform::Conv.module_shape(&[8192, 4], &cfg)?,
            vec![8192, 1, 4]
        );
        assert_eq!(
            HfTransform::Conv.module_shape(&[8192, 1, 4], &cfg)?,
            vec![8192, 1, 4]
        );
        assert_eq!(
            HfTransform::NegExp.module_shape(&[1, 1, 64, 1], &cfg)?,
            vec![64]
        );
        Ok(())
    }

    #[test]
    fn backend_applies_the_transforms_on_load() -> anyhow::Result<()> {
        const NOPE: usize = 3;
        const V: usize = 2;
        const HEADS: usize = 2;
        const RANK: usize = 4;
        let mut cfg = glm53_flash_config();
        cfg.qk_nope_head_dim = NOPE;
        cfg.v_head_dim = V;
        let dev = Device::Cpu;
        let rows = HEADS * (NOPE + V);
        let kv_b = Tensor::arange(0f32, (rows * RANK) as f32, &dev)?.reshape((rows, RANK))?;
        let a_log = Tensor::new(&[0f32, 1.0, -1.0, 2.0], &dev)?;
        let conv = Tensor::arange(0f32, 8.0, &dev)?
            .reshape((2, 4))?
            .to_dtype(DType::BF16)?;
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{HF_LAYERS_PREFIX}3.self_attn.kv_b_proj.weight"),
            kv_b.clone(),
        );
        tensors.insert(
            format!("{HF_LAYERS_PREFIX}0.self_attn.A_log"),
            a_log.clone(),
        );
        tensors.insert(
            format!("{HF_LAYERS_PREFIX}0.self_attn.q_conv1d.weight"),
            conv.clone(),
        );
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        candle_core::safetensors::save(&tensors, &path)?;
        let backend = Glm5NextHfBackend::new(unsafe { MmapedSafetensors::new(&path)? }, &cfg)?;

        let kv = kv_b.to_vec2::<f32>()?;
        let k_b = backend
            .get_unchecked("model.layers.3.self_attn.attn_k_b.weight", DType::F32, &dev)?
            .to_vec3::<f32>()?;
        let v_b = backend
            .get_unchecked("model.layers.3.self_attn.attn_v_b.weight", DType::F32, &dev)?
            .to_vec3::<f32>()?;
        for h in 0..HEADS {
            for r in 0..RANK {
                for d in 0..NOPE {
                    assert_eq!(k_b[h][r][d], kv[h * (NOPE + V) + d][r]);
                }
                for j in 0..V {
                    assert_eq!(v_b[h][j][r], kv[h * (NOPE + V) + NOPE + j][r]);
                }
            }
        }
        let ssm_a = backend
            .get_unchecked("model.layers.0.linear_attn.ssm_a", DType::F32, &dev)?
            .to_vec1::<f32>()?;
        for (got, a) in ssm_a.iter().zip(a_log.to_vec1::<f32>()?) {
            assert!((got + a.exp()).abs() < 1e-6, "{got} vs -exp({a})");
        }
        let conv_q = backend.get(
            (2, 1, 4).into(),
            "model.layers.0.linear_attn.conv1d_q.weight",
            Init::Const(0.0),
            DType::F16,
            &dev,
        )?;
        assert_eq!(conv_q.dtype(), DType::F16);
        assert_eq!(
            conv_q
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            (0..8).map(|v| v as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            backend.tensor_shapes()["model.layers.3.self_attn.attn_v_b.weight"],
            vec![HEADS, V, RANK]
        );
        Ok(())
    }

    const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
    const MAPPED_LAYERS: [usize; 3] = [0, 3, 44];
    const SOURCE_EXTENSION: &str = "source.json";
    const VERIFIED_MARKER: &str = "\"full_file_sha256_verified\": true";

    type Requests = std::sync::Arc<std::sync::Mutex<Vec<(String, Option<Vec<usize>>)>>>;

    /// Answers every request with a filled tensor of the requested shape and records the name and shape asked for.
    #[derive(Clone, Default)]
    struct Recorder(Requests);

    fn filled(s: Shape, dtype: DType, dev: &Device) -> Result<Tensor> {
        match dtype {
            DType::U8 => Tensor::zeros(s, DType::U8, dev),
            DType::F8E4M3 => {
                Tensor::from_vec(vec![float8::F8E4M3::from_f32(1.0); s.elem_count()], s, dev)
            }
            _ => Tensor::ones(s, dtype, dev),
        }
    }

    impl SimpleBackend for Recorder {
        fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
            self.0
                .lock()
                .unwrap()
                .push((name.to_string(), Some(s.dims().to_vec())));
            filled(s, dtype, dev)
        }

        fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
            self.0.lock().unwrap().push((name.to_string(), None));
            filled(Shape::from(()), dtype, dev)
        }

        fn contains_tensor(&self, _name: &str) -> bool {
            true
        }
    }

    impl TensorShapes for Recorder {
        fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
            HashMap::new()
        }
    }

    fn complete(file: &Path) -> bool {
        std::fs::read_to_string(file.with_extension(SOURCE_EXTENSION))
            .is_ok_and(|text| text.contains(VERIFIED_MARKER))
    }

    // Every tensor the layer modules request (names and shapes, recorded by loading them) must come from the
    // checkpoint index, every HF tensor of the layer must be requested, and shapes must match the complete shards.
    #[test]
    fn hf_checkpoint_feeds_every_request_of_layers_0_3_44() -> anyhow::Result<()> {
        use crate::models::glm5_next::layer::{Glm5NextDecoderLayer, Glm5NextRoutedExperts};

        let dir = Path::new(HF_DIR);
        if !dir.join(HF_INDEX_FILE).exists() {
            eprintln!("skipping: no checkpoint at {HF_DIR}");
            return Ok(());
        }
        let ckpt = Glm5NextHfCheckpoint::open(dir)?;
        let hf = ckpt.config()?;
        let cfg = &hf.model;
        let experts = Glm5NextRoutedExperts::ModelOptNvfp4(
            hf.quantization
                .clone()
                .expect("ModelOpt quantization config"),
        );
        let dev = Device::Cpu;
        let comm = std::sync::Arc::new(mistralrs_quant::Comm::from_device(
            mistralrs_quant::Id::new(),
            &dev,
            0,
            1,
        )?);
        let indexed: BTreeSet<String> = ckpt
            .weight_map()
            .keys()
            .flat_map(|name| module_tensors(name, cfg))
            .map(|(module, _)| module)
            .collect();
        for layer in MAPPED_LAYERS {
            let recorder = Recorder::default();
            let vb = ShardedSafeTensors::wrap(recorder.clone(), DType::F16, dev.clone());
            Glm5NextDecoderLayer::load_with_experts(
                vb.pp(format!("{MODULE_LAYERS_PREFIX}{layer}")),
                cfg,
                layer,
                &comm,
                &experts,
            )?;
            let requests = recorder.0.lock().unwrap().clone();
            let prefix = format!("{MODULE_LAYERS_PREFIX}{layer}.");
            let requested: BTreeSet<String> = requests.iter().map(|(n, _)| n.clone()).collect();
            let provided: BTreeSet<String> = indexed
                .iter()
                .filter(|name| name.starts_with(&prefix))
                .cloned()
                .collect();
            let missing: Vec<_> = requested.difference(&provided).collect();
            let unused: Vec<_> = provided.difference(&requested).collect();
            assert!(
                missing.is_empty(),
                "layer {layer} requests tensors the checkpoint lacks: {missing:?}"
            );
            assert!(
                unused.is_empty(),
                "layer {layer} leaves checkpoint tensors unread: {unused:?}"
            );

            let files: Vec<PathBuf> = ckpt
                .files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{layer}.")])
                .into_iter()
                .filter(|file| complete(file))
                .collect();
            let shapes = if files.is_empty() {
                HashMap::new()
            } else {
                Glm5NextHfBackend::new(unsafe { MmapedSafetensors::multi(&files)? }, cfg)?
                    .tensor_shapes()
            };
            let mut checked = 0;
            for (name, shape) in &requests {
                let Some(have) = shapes.get(name) else {
                    continue;
                };
                match shape {
                    Some(want) => assert_eq!(have, want, "{name}"),
                    None => assert_eq!(
                        have.iter().product::<usize>(),
                        1,
                        "{name} should be a scalar"
                    ),
                }
                checked += 1;
            }
            println!(
                "[glm5-nv] layer {layer}: {} distinct tensors requested, all in the index; {checked}/{} request shapes checked against {} complete shards",
                requested.len(),
                requests.len(),
                files.len()
            );
        }
        Ok(())
    }
}
