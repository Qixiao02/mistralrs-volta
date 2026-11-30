use std::{
    collections::HashSet,
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use candle_core::Tensor;
use sha2::{Digest, Sha256};

use super::{kv_snapshot_store::SnapshotStore, mib_budget};
use crate::{
    gguf::deepseek41::engram_file,
    models::deepseek41::{
        dspark_taps::{DsparkTaps, DRAFT_WINDOW, TAP_LAYERS},
        model::Deepseek41Model,
        state::SeqState,
    },
    pipeline::deepseek41::options::{Deepseek41Backend, Deepseek41Decode, Deepseek41Options},
};

const RAM_MIB: &str = "DSV41_KV_OFFLOAD_RAM_MIB";
const DISK_DIR: &str = "DSV41_KV_OFFLOAD_DISK_DIR";
const DISK_MIB: &str = "DSV41_KV_OFFLOAD_DISK_MIB";
const STAGING_MIB: &str = "DSV41_KV_OFFLOAD_STAGING_MIB";
const DEFAULT_RAM_MIB: usize = 5120;
const MIB_BYTES: usize = 1024 * 1024;
const MIN_TOKENS: usize = 4096;
const VERSION: &[u8] = b"dsv41-prompt-kv-v2";
const ENTRY_MAGIC: &[u8; 8] = b"DS41PE\0\x02";
const ENTRY_FIELDS: usize = 5;
const ENTRY_HEADER_BYTES: usize = ENTRY_MAGIC.len() + ENTRY_FIELDS * size_of::<u64>();
const SSD_WEAR_WARNING: &str = "HIGH SSD WEAR: sustained KV snapshot writes can cause very high SSD endurance loss. The disk quota limits retained data, not cumulative writes. Monitor completed_snapshot_write_bytes and drive SMART endurance counters.";

struct SnapshotSettings {
    ram_bytes: usize,
    host_bytes: usize,
    disk: Option<(PathBuf, usize)>,
}

struct TapTail<'a> {
    position: usize,
    rows: usize,
    width: usize,
    bytes: &'a [u8],
}

struct SnapshotEntry<'a> {
    state: &'a [u8],
    taps: Option<TapTail<'a>>,
    logits: &'a [u8],
}

fn entry_byte_len(state_bytes: usize, logit_count: usize, tap_bytes: usize) -> Result<usize> {
    logit_count
        .checked_mul(size_of::<f32>())
        .and_then(|bytes| bytes.checked_add(state_bytes))
        .and_then(|bytes| bytes.checked_add(tap_bytes))
        .and_then(|bytes| bytes.checked_add(ENTRY_HEADER_BYTES))
        .context("KV snapshot entry is too large")
}

fn encode_entry(state: &[u8], logits: &[f32], taps: Option<TapTail<'_>>) -> Result<Vec<u8>> {
    let (position, rows, width, tap_bytes) = match &taps {
        Some(taps) => (taps.position, taps.rows, taps.width, taps.bytes.len()),
        None => (0, 0, 0, 0),
    };
    let mut bytes = Vec::with_capacity(entry_byte_len(state.len(), logits.len(), tap_bytes)?);
    bytes.extend_from_slice(ENTRY_MAGIC);
    for field in [state.len(), logits.len(), position, rows, width] {
        bytes.extend_from_slice(&u64::try_from(field)?.to_le_bytes());
    }
    bytes.extend_from_slice(state);
    if let Some(taps) = taps {
        bytes.extend_from_slice(taps.bytes);
    }
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

fn decode_entry(
    bytes: &[u8],
    position: usize,
    hidden: usize,
    vocab: usize,
) -> Result<SnapshotEntry<'_>> {
    ensure!(
        bytes.len() >= ENTRY_HEADER_BYTES && &bytes[..ENTRY_MAGIC.len()] == ENTRY_MAGIC,
        "unsupported prompt KV snapshot entry"
    );
    let fields = bytes[ENTRY_MAGIC.len()..ENTRY_HEADER_BYTES]
        .chunks_exact(size_of::<u64>())
        .map(|value| usize::try_from(u64::from_le_bytes(value.try_into().unwrap())))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let [state_bytes, logits, tap_position, rows, width] = fields[..] else {
        unreachable!()
    };
    ensure!(logits == vocab, "KV snapshot logits do not match the model");
    let tap_bytes = if rows == 0 {
        ensure!(
            tap_position == 0 && width == 0,
            "invalid empty KV snapshot tap metadata"
        );
        0
    } else {
        ensure!(
            position > 0
                && tap_position == position
                && rows == position.min(DRAFT_WINDOW)
                && Some(width) == hidden.checked_mul(TAP_LAYERS.len()),
            "KV snapshot taps do not cover the committed draft window"
        );
        rows.checked_mul(width)
            .and_then(|count| count.checked_mul(size_of::<f32>()))
            .context("KV snapshot taps are too large")?
    };
    ensure!(
        bytes.len() == entry_byte_len(state_bytes, logits, tap_bytes)?,
        "KV snapshot entry length does not match its metadata"
    );
    let state_end = ENTRY_HEADER_BYTES + state_bytes;
    let logits_start = state_end + tap_bytes;
    Ok(SnapshotEntry {
        state: &bytes[ENTRY_HEADER_BYTES..state_end],
        taps: (rows != 0).then(|| TapTail {
            position: tap_position,
            rows,
            width,
            bytes: &bytes[state_end..logits_start],
        }),
        logits: &bytes[logits_start..],
    })
}

fn snapshot_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(size_of::<f32>())
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect()
}

impl SnapshotSettings {
    fn resolve(
        ram_bytes: Option<usize>,
        disk_bytes: Option<usize>,
        disk_path: Option<OsString>,
        staging_bytes: Option<usize>,
        supported: bool,
    ) -> Result<Self> {
        let ram_bytes = ram_bytes.unwrap_or(if supported {
            DEFAULT_RAM_MIB * MIB_BYTES
        } else {
            0
        });
        let disk_bytes = disk_bytes.unwrap_or_default();
        ensure!(
            disk_path.is_some() == (disk_bytes > 0),
            "{DISK_DIR} and a positive {DISK_MIB} must be set together"
        );
        ensure!(
            disk_path.as_ref().is_none_or(|path| !path.is_empty()),
            "{DISK_DIR} cannot be empty"
        );
        let disk_only = ram_bytes == 0 && disk_bytes > 0;
        ensure!(
            staging_bytes.is_none() || disk_only,
            "{STAGING_MIB} is only valid with {RAM_MIB}=0 and a positive {DISK_MIB}"
        );
        let host_bytes = if disk_only {
            staging_bytes.filter(|&bytes| bytes > 0).with_context(|| {
                format!(
                    "disk-only KV snapshots require an explicit positive {STAGING_MIB}; it limits managed host staging across all TP ranks and does not retain a RAM LRU"
                )
            })?
        } else {
            ram_bytes
        };
        Ok(Self {
            ram_bytes,
            host_bytes,
            disk: disk_path.map(|path| (PathBuf::from(path), disk_bytes)),
        })
    }
}

pub(super) struct SnapshotCache {
    store: SnapshotStore,
    namespace: [u8; 32],
    offloaded: HashSet<usize>,
    min_tokens: usize,
}

impl SnapshotCache {
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn active_ram_store(&self) -> &SnapshotStore {
        &self.store
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn active_ram_store_mut(&mut self) -> &mut SnapshotStore {
        &mut self.store
    }

    pub(super) fn from_env(
        model: &Deepseek41Model,
        options: &Deepseek41Options,
        files: &[PathBuf],
        model_id: &str,
        max_seq_len: usize,
    ) -> Result<Option<Self>> {
        let trace_disabled = env::var_os(super::route_trace::ENV).is_none_or(|dir| dir.is_empty());
        let supported = model.spec.has_embed
            && model.spec.has_head
            && model.spec.layers() == (0..model.config.num_hidden_layers)
            && model.device.is_cuda()
            && options.attention == Deepseek41Backend::Fast
            && options.ffn == Deepseek41Backend::Fast
            && options.decode == Deepseek41Decode::Eager;
        let quotas = SnapshotSettings::resolve(
            mib_budget(RAM_MIB)?,
            mib_budget(DISK_MIB)?,
            env::var_os(DISK_DIR),
            mib_budget(STAGING_MIB)?,
            supported && trace_disabled,
        )?;
        let ram = quotas.ram_bytes;
        let disk_bytes = quotas.disk.as_ref().map_or(0, |(_, bytes)| *bytes);
        let world = model.tp.world;
        let host_bytes = quotas.host_bytes;
        tracing::info!(
            target: "dsv41_kv",
            rank = model.tp.rank,
            ram_enabled = ram > 0,
            disk_enabled = disk_bytes > 0,
            ram_bytes_total = ram,
            disk_bytes_total = disk_bytes,
            ram_bytes_per_rank = ram / world,
            disk_bytes_per_rank = disk_bytes / world,
            host_managed_bytes_total = host_bytes,
            host_managed_bytes_per_rank = host_bytes / world,
            host_staging_only = ram == 0 && disk_bytes > 0,
            host_byte_scope = "unique snapshot Vec capacities and admitted serialization buffers; excludes active model state, Candle/CUDA internal transfers, allocator overhead and process RSS",
            "DeepSeek-V4.1 KV snapshot tier quotas"
        );
        if ram == 0 && disk_bytes == 0 {
            return Ok(None);
        }
        ensure!(
            trace_disabled,
            "DeepSeek-V4.1 KV offload requires route tracing to be disabled"
        );
        ensure!(
            supported,
            "DeepSeek-V4.1 KV offload requires the full CUDA model with attention=fast,ffn=fast,decode=eager"
        );
        ensure!(
            host_bytes / world > 0,
            "KV snapshot host budget must provide at least one byte per TP rank"
        );

        let mut identity = Sha256::new_with_prefix(VERSION);
        hash_part(&mut identity, model_id.as_bytes());
        hash_part(
            &mut identity,
            format!("{options:?}/{max_seq_len}").as_bytes(),
        );
        hash_part(&mut identity, &(model.tp.world as u64).to_le_bytes());
        hash_part(&mut identity, &serde_json::to_vec(&model.config)?);
        let mut settings = env::vars_os()
            .filter(|(key, _)| {
                let key = key.to_string_lossy();
                key.starts_with("MISTRALRS_V100_DSV41_")
                    || key.starts_with("MISTRALRS_V100_GGUF_")
                    || matches!(
                        key.as_ref(),
                        "MISTRALRS_V100"
                            | "MISTRALRS_V100_FLASH_PREFILL"
                            | "MISTRALRS_V100_PUSH_ALLREDUCE"
                            | "MISTRALRS_NO_NCCL"
                            | "MISTRALRS_CUDA_GRAPHS"
                            | "CUDA_VISIBLE_DEVICES"
                            | "CUDA_DEVICE_ORDER"
                            | "NCCL_ALGO"
                            | "NCCL_PROTO"
                    )
            })
            .collect::<Vec<_>>();
        settings.sort();
        for (key, value) in settings {
            hash_part(&mut identity, key.as_encoded_bytes());
            hash_part(&mut identity, value.as_encoded_bytes());
        }
        hash_file_identity(&mut identity, &env::current_exe()?)?;
        for file in files {
            hash_file_identity(&mut identity, file)?;
        }
        if let Some(engram) = &model.config.engram {
            if !engram.file.is_empty() {
                hash_file_identity(&mut identity, &engram_file(files, engram)?)?;
            }
        }

        if model.tp.rank == 0 {
            if let Some((path, _)) = &quotas.disk {
                tracing::warn!(
                    target: "dsv41_kv",
                    disk_enabled = true,
                    disk_bytes_total = disk_bytes,
                    disk_bytes_per_rank = disk_bytes / world,
                    directory = %path.display(),
                    "{SSD_WEAR_WARNING}"
                );
            }
        }
        let disk = quotas.disk.map(|(path, bytes)| (path, bytes / world));
        let store =
            SnapshotStore::with_host_budget(ram / world, disk, model.tp.rank, host_bytes / world)?;
        tracing::info!(
            target: "dsv41_kv",
            rank = model.tp.rank,
            ram_bytes_per_rank = ram / world,
            disk_bytes_per_rank = disk_bytes / world,
            min_tokens = MIN_TOKENS,
            "DeepSeek-V4.1 prompt KV offload enabled"
        );
        Ok(Some(Self {
            store,
            namespace: identity.finalize().into(),
            offloaded: HashSet::new(),
            min_tokens: MIN_TOKENS,
        }))
    }

    #[cfg(test)]
    pub(super) fn for_test(store: SnapshotStore) -> Self {
        Self {
            store,
            namespace: [0; 32],
            offloaded: HashSet::new(),
            min_tokens: 1,
        }
    }

    pub(super) fn key(&self, tokens: &[u32]) -> Option<[u8; 32]> {
        (tokens.len() >= self.min_tokens).then(|| {
            let mut hash = Sha256::new_with_prefix(self.namespace);
            for token in tokens {
                hash.update(token.to_le_bytes());
            }
            hash.finalize().into()
        })
    }

    pub(super) fn restore(
        &mut self,
        key: &[u8; 32],
        state: &mut SeqState,
        model: &Deepseek41Model,
        position: usize,
    ) -> Result<Option<Tensor>> {
        let started = Instant::now();
        let local = self.store.get(key).and_then(|bytes| {
            let restored = (|| -> Result<Option<Tensor>> {
                let entry = decode_entry(
                    &bytes,
                    position,
                    model.config.hidden_size,
                    model.config.vocab_size,
                )?;
                let staging = entry
                    .logits
                    .len()
                    .checked_add(entry.taps.as_ref().map_or(0, |tail| tail.bytes.len()))
                    .context("KV restore staging is too large")?;
                let Some(_reservation) = self.store.reserve(staging) else {
                    return Ok(None);
                };
                restore_entry(entry, state, model, position).map(Some)
            })();
            match restored {
                Ok(logits) => logits,
                Err(error) => {
                    tracing::warn!(target: "dsv41_kv", %error, "KV snapshot restore failed");
                    None
                }
            }
        });
        self.store.log_usage("snapshot restore host memory usage");
        // A local disk miss or restore failure must not send TP ranks down different forward paths.
        let all_hit = if model.tp.world == 1 {
            local.is_some()
        } else {
            let vote = Tensor::new(&[if local.is_some() { 1.0f32 } else { 0.0 }], &model.device)?;
            model.reduce.sum(&vote)?.to_vec1::<f32>()?[0] == model.tp.world as f32
        };
        if all_hit {
            tracing::info!(
                target: "dsv41_kv",
                rank = model.tp.rank,
                position,
                elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                "prompt KV restored"
            );
            return Ok(local);
        }
        state.reset();
        Ok(None)
    }

    pub(super) fn capture(&mut self, key: [u8; 32], state: &SeqState, logits: &Tensor) -> bool {
        let started = Instant::now();
        let result = (|| -> Result<bool> {
            let tail = state
                .dspark_taps
                .as_ref()
                .map(DsparkTaps::tail)
                .transpose()?
                .flatten();
            ensure!(
                state.dspark_taps.is_none() || tail.is_some(),
                "cannot snapshot incomplete DSpark taps"
            );
            let tap_bytes = tail
                .as_ref()
                .map_or(0, |(_, tensor)| tensor.elem_count() * size_of::<f32>());
            let size = entry_byte_len(state.snapshot_byte_len(), logits.elem_count(), tap_bytes)?;
            if !self.store.can_store(size) {
                return Ok(false);
            }
            let capture_bytes = size
                .checked_add(size - ENTRY_HEADER_BYTES)
                .context("KV capture staging is too large")?;
            let Some(reservation) = self.store.reserve(capture_bytes) else {
                return Ok(false);
            };
            let logits = logits.flatten_all()?.to_vec1::<f32>()?;
            let state_bytes = state.snapshot_bytes()?;
            let tap_values = tail
                .as_ref()
                .map(|(_, tensor)| tensor.flatten_all()?.to_vec1::<f32>())
                .transpose()?;
            let taps = match (&tail, &tap_values) {
                (Some((start, tensor)), Some(values)) => {
                    let (rows, width) = tensor.dims2()?;
                    ensure!(
                        start.checked_add(rows) == Some(state.position)
                            && rows == state.position.min(DRAFT_WINDOW),
                        "cannot snapshot an incomplete DSpark window"
                    );
                    Some(TapTail {
                        position: state.position,
                        rows,
                        width,
                        bytes: bytemuck::cast_slice(values),
                    })
                }
                _ => None,
            };
            let bytes = encode_entry(&state_bytes, &logits, taps)?;
            let size = bytes.len();
            drop(state_bytes);
            drop(tap_values);
            drop(logits);
            let stored = self.store.put(key, reservation.into_payload(bytes)?);
            if stored {
                tracing::info!(
                    target: "dsv41_kv",
                    position = state.position,
                    bytes = size,
                    dspark_tap_bytes = tap_bytes,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "prompt KV offloaded"
                );
            }
            Ok(stored)
        })();
        match result {
            Ok(stored) => stored,
            Err(error) => {
                tracing::warn!(target: "dsv41_kv", %error, "KV snapshot capture failed");
                false
            }
        }
    }

    pub(super) fn mark(&mut self, id: usize) {
        self.offloaded.insert(id);
    }

    pub(super) fn take_mark(&mut self, id: usize) -> bool {
        self.offloaded.remove(&id)
    }
}

fn restore_entry(
    entry: SnapshotEntry<'_>,
    state: &mut SeqState,
    model: &Deepseek41Model,
    position: usize,
) -> Result<Tensor> {
    let vocab = model.config.vocab_size;
    ensure!(
        state.dspark_taps.is_none() || entry.taps.is_some(),
        "DSpark prompt KV snapshot is missing target taps"
    );
    let taps = entry
        .taps
        .map(|tail| -> Result<_> {
            let values = Tensor::from_vec(
                snapshot_f32(tail.bytes),
                (tail.rows, tail.width),
                &model.device,
            )?;
            Ok(DsparkTaps::from_tail(
                position,
                model.config.hidden_size,
                &values,
            )?)
        })
        .transpose()?;
    state.restore_snapshot(entry.state)?;
    ensure!(
        state.position == position,
        "KV snapshot has a different prompt length"
    );
    state.dspark_taps = taps;
    Ok(Tensor::from_vec(
        snapshot_f32(entry.logits),
        (1, vocab),
        &model.device,
    )?)
}

fn hash_part(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_le_bytes());
    hash.update(value);
}

fn hash_file_identity(hash: &mut Sha256, path: &Path) -> Result<()> {
    let path = path.canonicalize()?;
    let metadata = fs::metadata(&path)?;
    hash_part(hash, path.as_os_str().as_encoded_bytes());
    hash_part(hash, &metadata.len().to_le_bytes());
    hash_part(hash, format!("{:?}", metadata.modified()?).as_bytes());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        hash_part(hash, &metadata.dev().to_le_bytes());
        hash_part(hash, &metadata.ino().to_le_bytes());
        hash_part(hash, &metadata.ctime().to_le_bytes());
        hash_part(hash, &metadata.ctime_nsec().to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::{config::SegmentSpec, tests::model};
    use candle_core::DType;

    #[test]
    fn capture_admits_all_known_buffers_and_releases_reservations_on_failure() -> Result<()> {
        let model = model(SegmentSpec::whole(6), 9);
        let mut state = model.new_state(64)?;
        let logits = Tensor::zeros((1, model.config.vocab_size), DType::F32, &model.device)?;
        let size = entry_byte_len(state.snapshot_byte_len(), logits.elem_count(), 0)?;
        let capture_budget =
            size + state.snapshot_byte_len() + logits.elem_count() * size_of::<f32>();
        let mut too_small =
            SnapshotCache::for_test(SnapshotStore::new(capture_budget - 1, None, 0)?);
        assert!(!too_small.capture([1; 32], &state, &logits));
        assert!(too_small.store.reserve(capture_budget - 1).is_some());
        let mut cache = SnapshotCache::for_test(SnapshotStore::new(capture_budget, None, 0)?);
        assert!(cache.capture([1; 32], &state, &logits));
        assert!(cache.store.get(&[1; 32]).is_some());
        state.position = 1;
        assert!(!cache.capture([2; 32], &state, &logits));
        assert!(cache.store.reserve(capture_budget).is_some());
        Ok(())
    }

    #[test]
    fn restore_staging_uses_the_same_budget_and_insufficient_space_falls_back() -> Result<()> {
        let model = model(SegmentSpec::whole(6), 9);
        let state = model.new_state(64)?;
        let logits = (0..model.config.vocab_size)
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let encoded = encode_entry(&state.snapshot_bytes()?, &logits, None)?;
        let restore_budget = encoded.len() + size_of_val(logits.as_slice());
        for (budget, fits) in [(restore_budget - 1, false), (restore_budget, true)] {
            let mut cache = SnapshotCache::for_test(SnapshotStore::new(budget, None, 0)?);
            let payload = cache
                .store
                .reserve(encoded.len())
                .unwrap()
                .into_payload(encoded.clone())?;
            assert!(cache.store.put([1; 32], payload));
            let mut restored = model.new_state(64)?;
            let result = cache.restore(&[1; 32], &mut restored, &model, 0)?;
            assert_eq!(result.is_some(), fits);
            assert_eq!(restored.position, 0);
            if let Some(result) = result {
                assert_eq!(result.flatten_all()?.to_vec1::<f32>()?, logits);
            }
            assert!(cache.store.reserve(budget).is_some());
        }
        Ok(())
    }

    #[test]
    fn supported_profile_defaults_to_five_gib_ram_without_disk() -> Result<()> {
        let settings = SnapshotSettings::resolve(None, None, None, None, true)?;
        assert_eq!(settings.ram_bytes, 5 * 1024 * MIB_BYTES);
        assert_eq!(settings.ram_bytes / 4, 1280 * MIB_BYTES);
        assert_eq!(settings.host_bytes, settings.ram_bytes);
        assert!(settings.disk.is_none());
        Ok(())
    }

    #[test]
    fn explicit_zero_disables_both_tiers() -> Result<()> {
        let settings = SnapshotSettings::resolve(Some(0), Some(0), None, None, true)?;
        assert_eq!(settings.ram_bytes, 0);
        assert!(settings.disk.is_none());
        Ok(())
    }

    #[test]
    fn unsupported_profile_does_not_activate_the_implicit_ram_budget() -> Result<()> {
        let settings = SnapshotSettings::resolve(None, None, None, None, false)?;
        assert_eq!(settings.ram_bytes, 0);
        let explicit = SnapshotSettings::resolve(Some(MIB_BYTES), None, None, None, false)?;
        assert_eq!(explicit.ram_bytes, MIB_BYTES);
        Ok(())
    }

    #[test]
    fn disk_requires_a_positive_explicit_quota_and_directory() -> Result<()> {
        let path = OsString::from("kv-cache");
        assert!(SnapshotSettings::resolve(None, None, Some(path.clone()), None, true).is_err());
        assert!(SnapshotSettings::resolve(None, Some(0), Some(path.clone()), None, true).is_err());
        assert!(SnapshotSettings::resolve(None, Some(MIB_BYTES), None, None, true).is_err());
        assert!(SnapshotSettings::resolve(
            None,
            Some(MIB_BYTES),
            Some(OsString::new()),
            None,
            true
        )
        .is_err());
        let settings =
            SnapshotSettings::resolve(Some(0), Some(MIB_BYTES), Some(path), Some(MIB_BYTES), true)?;
        assert_eq!(settings.ram_bytes, 0);
        assert_eq!(settings.disk, Some((PathBuf::from("kv-cache"), MIB_BYTES)));
        Ok(())
    }

    #[test]
    fn disk_only_requires_explicit_total_tp_host_staging_without_hidden_ram() -> Result<()> {
        let path = Some(OsString::from("kv-cache"));
        for staging in [None, Some(0)] {
            assert!(SnapshotSettings::resolve(
                Some(0),
                Some(MIB_BYTES),
                path.clone(),
                staging,
                true,
            )
            .is_err());
        }
        let settings = SnapshotSettings::resolve(
            Some(0),
            Some(MIB_BYTES),
            path.clone(),
            Some(4 * MIB_BYTES),
            true,
        )?;
        assert_eq!(settings.ram_bytes, 0);
        assert_eq!(settings.host_bytes / 4, MIB_BYTES);
        assert!(
            SnapshotSettings::resolve(None, Some(MIB_BYTES), path, Some(MIB_BYTES), true,).is_err()
        );
        assert!(SnapshotSettings::resolve(Some(0), None, None, Some(MIB_BYTES), true).is_err());
        Ok(())
    }

    #[test]
    fn snapshot_entry_round_trips_exact_f32_tail_and_accounts_for_its_quota() -> Result<()> {
        const POSITION: usize = 4096;
        const HIDDEN: usize = 2;
        let state = [1u8, 2, 3];
        let logits = [1.25f32, -0.0];
        let values = (0..DRAFT_WINDOW * HIDDEN * TAP_LAYERS.len())
            .map(|index| f32::from_bits(0x3f00_0000 + index as u32))
            .collect::<Vec<_>>();
        let bytes = encode_entry(
            &state,
            &logits,
            Some(TapTail {
                position: POSITION,
                rows: DRAFT_WINDOW,
                width: HIDDEN * TAP_LAYERS.len(),
                bytes: bytemuck::cast_slice(&values),
            }),
        )?;
        assert_eq!(
            bytes.len(),
            entry_byte_len(state.len(), logits.len(), size_of_val(values.as_slice()))?
        );
        let entry = decode_entry(&bytes, POSITION, HIDDEN, logits.len())?;
        assert_eq!(entry.state, state);
        assert_eq!(
            snapshot_f32(entry.logits)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let taps = entry.taps.unwrap();
        assert_eq!(taps.bytes, bytemuck::cast_slice::<_, u8>(&values));
        let fits = SnapshotStore::new(bytes.len(), None, 0)?;
        let too_small = SnapshotStore::new(bytes.len() - 1, None, 0)?;
        assert!(fits.can_store(bytes.len()));
        assert!(!too_small.can_store(bytes.len()));
        assert_eq!(
            DRAFT_WINDOW * 5120 * TAP_LAYERS.len() * size_of::<f32>(),
            7_864_320
        );
        Ok(())
    }

    #[test]
    fn snapshot_entry_rejects_partial_corrupt_or_wrong_tail_metadata() -> Result<()> {
        const POSITION: usize = 17;
        const HIDDEN: usize = 2;
        let values = vec![0f32; POSITION * HIDDEN * TAP_LAYERS.len()];
        let bytes = encode_entry(
            &[1, 2],
            &[1f32, 2f32],
            Some(TapTail {
                position: POSITION,
                rows: POSITION,
                width: HIDDEN * TAP_LAYERS.len(),
                bytes: bytemuck::cast_slice(&values),
            }),
        )?;
        for length in [
            0,
            ENTRY_HEADER_BYTES - 1,
            ENTRY_HEADER_BYTES,
            bytes.len() - 1,
        ] {
            assert!(decode_entry(&bytes[..length], POSITION, HIDDEN, 2).is_err());
        }
        let mut corrupt = bytes.clone();
        corrupt[0] ^= 1;
        assert!(decode_entry(&corrupt, POSITION, HIDDEN, 2).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_entry(&trailing, POSITION, HIDDEN, 2).is_err());
        assert!(decode_entry(&bytes, POSITION + 1, HIDDEN, 2).is_err());
        assert!(decode_entry(&bytes, POSITION, HIDDEN + 1, 2).is_err());
        assert!(decode_entry(&bytes, POSITION, HIDDEN, 3).is_err());
        for (field, value) in [(0, u64::MAX), (2, 18), (3, 16), (4, 7)] {
            let mut corrupt = bytes.clone();
            let offset = ENTRY_MAGIC.len() + field * size_of::<u64>();
            corrupt[offset..offset + size_of::<u64>()].copy_from_slice(&value.to_le_bytes());
            assert!(decode_entry(&corrupt, POSITION, HIDDEN, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn snapshot_entry_without_draft_taps_remains_valid_for_regular_decode() -> Result<()> {
        let bytes = encode_entry(&[1, 2], &[3f32], None)?;
        let entry = decode_entry(&bytes, 4096, 5120, 1)?;
        assert!(entry.taps.is_none());
        assert_eq!(entry.state, [1, 2]);
        assert_eq!(snapshot_f32(entry.logits), [3f32]);
        Ok(())
    }
}
