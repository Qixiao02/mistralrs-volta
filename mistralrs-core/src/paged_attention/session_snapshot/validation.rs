use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use candle_core::{DType, Device, Result, Tensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{HostSessionAuxiliaryOwner, HostSessionContext};
use crate::{
    kv_cache::{HybridCache, RecurrentStateLayout},
    paged_attention::{CacheEngine, KvSessionLayout},
};

const MODEL_RANK_ARTIFACT_BYTES: u64 = 5 * 1024 * 1024 * 1024;
static ARTIFACT_LIMIT: AtomicU64 = AtomicU64::new(MODEL_RANK_ARTIFACT_BYTES);
static ARTIFACT_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn set_artifact_budget(bytes: u64) -> Result<()> {
    if ARTIFACT_BYTES.load(Ordering::SeqCst) != 0 {
        candle_core::bail!("artifact budget must be set before the first write");
    }
    ARTIFACT_LIMIT.store(bytes, Ordering::SeqCst);
    Ok(())
}

pub struct ValidationTensor {
    pub name: String,
    pub component: String,
    pub tensor: Tensor,
    pub writable: bool,
}

impl ValidationTensor {
    pub(crate) fn new(name: String, component: &str, tensor: Tensor, writable: bool) -> Self {
        Self {
            name,
            component: component.to_owned(),
            tensor,
            writable,
        }
    }
}

pub(crate) fn tensor_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    let flat = tensor
        .detach()
        .force_contiguous()?
        .flatten_all()?
        .to_device(&Device::Cpu)?;
    macro_rules! bytes {
        ($t:ty) => {
            flat.to_vec1::<$t>()?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
    }
    Ok(match flat.dtype() {
        DType::U8 => flat.to_vec1::<u8>()?,
        DType::U32 => bytes!(u32),
        DType::I16 => bytes!(i16),
        DType::I32 => bytes!(i32),
        DType::I64 => bytes!(i64),
        DType::F32 => bytes!(f32),
        DType::F64 => bytes!(f64),
        DType::F16 => flat
            .to_vec1::<half::f16>()?
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect(),
        DType::BF16 => flat
            .to_vec1::<half::bf16>()?
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect(),
        dtype => candle_core::bail!("unsupported byte witness dtype {dtype:?}"),
    })
}

pub(crate) fn write_blob(root: &Path, relative: &Path, bytes: &[u8]) -> Result<Value> {
    if bytes.is_empty()
        || relative.is_absolute()
        || relative
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
    {
        candle_core::bail!("invalid validation blob path or empty payload");
    }
    let path = root.join(relative);
    ARTIFACT_BYTES
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
            used.checked_add(bytes.len() as u64)
                .filter(|total| *total <= ARTIFACT_LIMIT.load(Ordering::SeqCst))
        })
        .map_err(|_| {
            candle_core::Error::msg("validation raw artifact budget exceeded before write")
        })?;
    fs::create_dir_all(
        path.parent()
            .ok_or_else(|| candle_core::Error::msg("blob has no parent"))?,
    )?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(
        json!({"path": relative.to_string_lossy().replace('\\', "/"), "bytes": bytes.len(), "sha256": format!("{:x}", Sha256::digest(bytes))}),
    )
}

fn pointers(tensor: &Tensor) -> Result<(String, String)> {
    let (storage, layout) = tensor.storage_and_layout();
    let base: u64 = match &*storage {
        candle_core::Storage::Cpu(storage) => {
            macro_rules! pointer {
                ($t:ty) => {
                    storage.as_slice::<$t>()?.as_ptr() as usize as u64
                };
            }
            match tensor.dtype() {
                DType::U8 => pointer!(u8),
                DType::U32 => pointer!(u32),
                DType::I16 => pointer!(i16),
                DType::I32 => pointer!(i32),
                DType::I64 => pointer!(i64),
                DType::F16 => pointer!(half::f16),
                DType::BF16 => pointer!(half::bf16),
                DType::F32 => pointer!(f32),
                DType::F64 => pointer!(f64),
                dtype => candle_core::bail!("unsupported pointer witness dtype {dtype:?}"),
            }
        }
        #[cfg(feature = "cuda")]
        candle_core::Storage::Cuda(storage) => {
            use candle_core::cuda_backend::cudarc::driver::DevicePtr;
            macro_rules! pointer {
                ($t:ty) => {{
                    let slice = storage.as_cuda_slice::<$t>()?;
                    slice.device_ptr(slice.stream()).0
                }};
            }
            match tensor.dtype() {
                DType::U8 => pointer!(u8),
                DType::U32 => pointer!(u32),
                DType::I16 => pointer!(i16),
                DType::I32 => pointer!(i32),
                DType::I64 => pointer!(i64),
                DType::F16 => pointer!(half::f16),
                DType::BF16 => pointer!(half::bf16),
                DType::F32 => pointer!(f32),
                DType::F64 => pointer!(f64),
                dtype => candle_core::bail!("unsupported CUDA pointer witness dtype {dtype:?}"),
            }
        }
        _ => candle_core::bail!("validation pointer device is unsupported"),
    };
    Ok((
        format!("0x{base:x}"),
        format!(
            "0x{:x}",
            base + (layout.start_offset() * tensor.dtype().size_in_bytes()) as u64
        ),
    ))
}

pub(crate) fn collect_validation_tensors(
    context: &HostSessionContext,
    kv: &CacheEngine,
    recurrent: &HybridCache,
    auxiliary: &dyn HostSessionAuxiliaryOwner,
) -> Result<Vec<ValidationTensor>> {
    let mut tensors = collect_base_tensors(context, kv, recurrent)?;
    tensors.extend(auxiliary.host_session_validation_tensors(context)?);
    Ok(tensors)
}

pub(crate) fn neighbor_indices(capacity: usize, owned: &[usize]) -> Vec<usize> {
    let mut neighbors = std::collections::BTreeSet::new();
    for &index in owned {
        for candidate in [index.checked_sub(1), index.checked_add(1)]
            .into_iter()
            .flatten()
        {
            if candidate < capacity && !owned.contains(&candidate) {
                neighbors.insert(candidate);
            }
        }
    }
    if let Some(first) = (0..capacity).find(|index| !owned.contains(index)) {
        neighbors.insert(first);
    }
    neighbors.into_iter().collect()
}

pub(crate) fn collect_base_tensors(
    context: &HostSessionContext,
    kv: &CacheEngine,
    recurrent: &HybridCache,
) -> Result<Vec<ValidationTensor>> {
    let plan = &context.kv;
    let mut tensors = Vec::new();
    for layer in &plan.layers {
        let cache = kv.get_kv_cache();
        let (key, value) = &cache[layer.layer];
        let (ka, va) = match layer.layout {
            KvSessionLayout::Standard => (3, 3),
            _ => (2, 2),
        };
        for (label, component, live, axis) in [
            ("key", "kv_keys", key, ka),
            ("value", "kv_values", value, va),
        ] {
            for (logical, &physical) in plan.block_ids.iter().enumerate() {
                let len = (plan.computed_tokens - logical * plan.block_size).min(plan.block_size);
                let page = live.narrow(0, physical, 1)?;
                tensors.push(ValidationTensor::new(
                    format!("kv.{}.{}.{}", layer.layer, label, physical),
                    component,
                    page.narrow(axis, 0, len)?,
                    true,
                ));
                if len < plan.block_size {
                    tensors.push(ValidationTensor::new(
                        format!("kv.{}.{}.{}.padding", layer.layer, label, physical),
                        "padding",
                        page.narrow(axis, len, plan.block_size - len)?,
                        false,
                    ));
                }
            }
            for neighbor in neighbor_indices(live.dim(0)?, &plan.block_ids) {
                tensors.push(ValidationTensor::new(
                    format!("kv.{}.{}.neighbor.{neighbor}", layer.layer, label),
                    "neighbor",
                    live.narrow(0, neighbor, 1)?,
                    false,
                ));
            }
        }
    }
    for (layer, cache) in recurrent.caches.iter().enumerate() {
        let Some(pool) = cache.as_recurrent_pool() else {
            continue;
        };
        let ple = matches!(pool.state_layout(), RecurrentStateLayout::Opaque);
        for (label, live) in [
            ("conv", &pool.conv_state),
            ("recurrent", &pool.recurrent_state),
        ] {
            let component = format!("{}_{label}", if ple { "ple" } else { "gdn" });
            tensors.push(ValidationTensor::new(
                format!("recurrent.{layer}.{label}"),
                &component,
                live.narrow(0, context.slot_idx, 1)?,
                true,
            ));
            for neighbor in neighbor_indices(live.dim(0)?, &[context.slot_idx]) {
                tensors.push(ValidationTensor::new(
                    format!("recurrent.{layer}.{label}.neighbor.{neighbor}"),
                    "neighbor",
                    live.narrow(0, neighbor, 1)?,
                    false,
                ));
            }
        }
    }
    Ok(tensors)
}

struct Witness {
    target: ValidationTensor,
    before: Vec<u8>,
    before_blob: Value,
    pointers: (String, String),
    perturbed_blob: Option<Value>,
    perturbed_pointers: Option<(String, String)>,
}

pub(crate) struct ValidationProbe {
    root: PathBuf,
    relative: PathBuf,
    witnesses: Vec<Witness>,
    perturbed: bool,
}

impl ValidationProbe {
    pub(crate) fn capture(
        tensors: Vec<ValidationTensor>,
        root: &Path,
        relative: &Path,
    ) -> Result<Self> {
        let mut witnesses = Vec::new();
        let mut names = std::collections::HashSet::new();
        for target in tensors {
            if !names.insert(target.name.clone())
                || target.name.contains(['/', '\\'])
                || target.tensor.elem_count() == 0
            {
                candle_core::bail!("invalid or duplicate validation tensor name");
            }
            target.tensor.device().synchronize()?;
            let before = tensor_bytes(&target.tensor)?;
            let before_blob = write_blob(
                root,
                &relative.join(format!("{}.before.bin", target.name)),
                &before,
            )?;
            let pointers = pointers(&target.tensor)?;
            witnesses.push(Witness {
                target,
                before,
                before_blob,
                pointers,
                perturbed_blob: None,
                perturbed_pointers: None,
            });
        }
        Ok(Self {
            root: root.to_owned(),
            relative: relative.to_owned(),
            witnesses,
            perturbed: false,
        })
    }

    pub(crate) fn perturb(&mut self) -> Result<()> {
        if self.perturbed {
            candle_core::bail!("validation state already perturbed");
        }
        for witness in &self.witnesses {
            if !witness.target.writable {
                continue;
            }
            witness.target.tensor.one_set()?;
            witness.target.tensor.device().synchronize()?;
            if tensor_bytes(&witness.target.tensor)? == witness.before {
                witness.target.tensor.zero_set()?;
            }
        }
        self.perturbed = true;
        Ok(())
    }

    pub(crate) fn record_perturbed(&mut self) -> Result<()> {
        if !self.perturbed {
            candle_core::bail!("validation state was not perturbed");
        }
        for witness in &mut self.witnesses {
            witness.target.tensor.device().synchronize()?;
            let bytes = tensor_bytes(&witness.target.tensor)?;
            if (bytes != witness.before) != witness.target.writable {
                candle_core::bail!("perturbation or guard failure: {}", witness.target.name);
            }
            witness.perturbed_blob = Some(write_blob(
                &self.root,
                &self
                    .relative
                    .join(format!("{}.perturbed.bin", witness.target.name)),
                &bytes,
            )?);
            witness.perturbed_pointers = Some(pointers(&witness.target.tensor)?);
        }
        Ok(())
    }

    pub(crate) fn finish(self, current: Vec<ValidationTensor>) -> Result<Value> {
        let expected_count = current.len();
        let mut current = current
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect::<BTreeMap<_, _>>();
        if current.len() != expected_count || current.len() != self.witnesses.len() {
            candle_core::bail!("validation tensor inventory changed");
        }
        let mut states = Vec::new();
        let mut guards = Vec::new();
        for witness in self.witnesses {
            let live = current
                .remove(&witness.target.name)
                .ok_or_else(|| candle_core::Error::msg("validation tensor disappeared"))?;
            if live.component != witness.target.component
                || live.writable != witness.target.writable
                || live.tensor.dims() != witness.target.tensor.dims()
                || live.tensor.dtype() != witness.target.tensor.dtype()
                || live.tensor.stride() != witness.target.tensor.stride()
            {
                candle_core::bail!("validation tensor geometry changed");
            }
            live.tensor.device().synchronize()?;
            let bytes = tensor_bytes(&live.tensor)?;
            let alias = tensor_bytes(&witness.target.tensor)?;
            let address = pointers(&live.tensor)?;
            let alias_address = pointers(&witness.target.tensor)?;
            if bytes != witness.before
                || alias != witness.before
                || address != witness.pointers
                || alias_address != witness.pointers
            {
                candle_core::bail!("restore bytes or allocation changed: {}", live.name);
            }
            let restored = write_blob(
                &self.root,
                &self.relative.join(format!("{}.restored.bin", live.name)),
                &bytes,
            )?;
            let perturbed = witness
                .perturbed_blob
                .ok_or_else(|| candle_core::Error::msg("missing perturbation witness"))?;
            if live.writable {
                let alias_blob = write_blob(
                    &self.root,
                    &self.relative.join(format!("{}.alias.bin", live.name)),
                    &alias,
                )?;
                states.push(json!({"name":live.name,"component":live.component,"before":witness.before_blob,"perturbed":perturbed,"restored":restored,"alias_restored":alias_blob,"pointers":{"allocation_before":witness.pointers.0,"allocation_perturbed":witness.perturbed_pointers.ok_or_else(||candle_core::Error::msg("missing pointer witness"))?.0,"allocation_restored":address.0,"alias_before":witness.pointers.1,"alias_restored":alias_address.1}}));
            } else {
                guards.push(json!({"name":live.name,"kind":live.component,"before":witness.before_blob,"perturbed":perturbed,"restored":restored}));
            }
        }
        Ok(json!({"states":states,"guards":guards}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_neighbors_cover_both_sides_of_each_owned_page() {
        assert_eq!(neighbor_indices(8, &[3, 1, 5]), vec![0, 2, 4, 6]);
        assert!(neighbor_indices(1, &[0]).is_empty());
    }

    #[test]
    fn validation_probe_detects_exact_bits_and_preserves_old_views() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tensor = Tensor::from_vec(
            vec![
                half::f16::from_bits(0x8000),
                half::f16::from_bits(0x7e01),
                half::f16::ONE,
                half::f16::ZERO,
            ],
            (2, 2),
            &Device::Cpu,
        )?;
        let original = tensor_bytes(&tensor)?;
        let targets = || -> Result<Vec<ValidationTensor>> {
            Ok(vec![
                ValidationTensor::new("target".into(), "kv_keys", tensor.narrow(0, 0, 1)?, true),
                ValidationTensor::new("guard".into(), "neighbor", tensor.narrow(0, 1, 1)?, false),
            ])
        };
        let mut probe = ValidationProbe::capture(targets()?, dir.path(), Path::new("probe"))?;
        probe.perturb()?;
        probe.record_perturbed()?;
        tensor.slice_set(
            &Tensor::from_raw_buffer(&original, DType::F16, &[2, 2], &Device::Cpu)?,
            0,
            0,
        )?;
        let report = probe.finish(targets()?)?;
        assert_eq!(report["states"].as_array().unwrap().len(), 1);
        assert_eq!(report["guards"].as_array().unwrap().len(), 1);
        Ok(())
    }

    #[test]
    fn validation_probe_rejects_reallocated_live_storage() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tensor = Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?;
        let mut probe = ValidationProbe::capture(
            vec![ValidationTensor::new(
                "target".into(),
                "kv_keys",
                tensor.clone(),
                true,
            )],
            dir.path(),
            Path::new("probe"),
        )?;
        probe.perturb()?;
        probe.record_perturbed()?;
        tensor.zero_set()?;
        assert!(probe
            .finish(vec![ValidationTensor::new(
                "target".into(),
                "kv_keys",
                Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?,
                true
            )])
            .is_err());
        Ok(())
    }
}
