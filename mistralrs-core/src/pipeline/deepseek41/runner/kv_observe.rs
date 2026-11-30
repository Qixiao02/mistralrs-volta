use candle_core::{Device, Tensor};
use serde::Serialize;
use serde_json::Value;

use super::{Deepseek41Model, SeqState, StateBook};
use crate::models::deepseek41::state::tensor_bytes;

const ENV: &str = "DSV41_KV_OBSERVE";
const SCHEMA: &str = "dsv41_kv_tensor_metadata_v1";

fn enabled_value(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(super) fn enabled() -> bool {
    enabled_value(std::env::var(ENV).ok().as_deref())
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
struct Bytes {
    window: usize,
    source_kv: usize,
    index_keys: usize,
    compressor_carry: usize,
}

impl Bytes {
    fn total(&self) -> usize {
        self.window + self.source_kv + self.index_keys + self.compressor_carry
    }

    fn add(&mut self, other: Self) {
        self.window += other.window;
        self.source_kv += other.source_kv;
        self.index_keys += other.index_keys;
        self.compressor_carry += other.compressor_carry;
    }
}

#[derive(Debug, Serialize)]
struct Pool {
    shape: Vec<usize>,
    dtype: String,
    device: String,
    allocated_bytes: usize,
    valid_rows: usize,
    valid_bytes: usize,
}

fn pool(tensor: &Tensor, valid_rows: usize) -> Pool {
    let bytes = tensor_bytes(tensor);
    Pool {
        shape: tensor.dims().to_vec(),
        dtype: format!("{:?}", tensor.dtype()),
        device: format!("{:?}", tensor.device().location()),
        allocated_bytes: bytes,
        valid_rows,
        valid_bytes: bytes / tensor.dims()[1] * valid_rows,
    }
}

#[derive(Debug, Serialize)]
struct Window {
    layer: usize,
    pool: Pool,
}

#[derive(Debug, Serialize)]
struct Source {
    layer: usize,
    ratio: usize,
    pushed: usize,
    kv: Pool,
    index_keys: Pool,
    carried_kv: Pool,
    carried_scores: Pool,
}

#[derive(Debug, Serialize)]
struct Sequence {
    sequence_id: Option<usize>,
    capacity_positions: usize,
    position: usize,
    allocated: Bytes,
    valid: Bytes,
    allocated_total_bytes: usize,
    host_history_len_bytes: usize,
    host_history_capacity_bytes: usize,
    windows: Vec<Window>,
    sources: Vec<Source>,
}

impl Sequence {
    fn collect(sequence_id: Option<usize>, capacity: usize, state: &SeqState) -> Self {
        let mut allocated = Bytes::default();
        let mut valid = Bytes::default();
        let mut windows: Vec<_> = state
            .windows
            .iter()
            .map(|(&layer, ring)| {
                let pool = pool(ring.buffer(), ring.valid());
                allocated.window += pool.allocated_bytes;
                valid.window += pool.valid_bytes;
                Window { layer, pool }
            })
            .collect();
        windows.sort_by_key(|window| window.layer);
        let mut sources: Vec<_> = state
            .sources
            .iter()
            .map(|(&layer, source)| {
                let kv = pool(source.kv.pool(), source.kv.len());
                let index_keys = pool(source.index_k.pool(), source.index_k.len());
                let (kv_carry, score_carry) = source.carry_pool();
                let carried_kv = pool(kv_carry, source.pending());
                let carried_scores = pool(score_carry, source.pending());
                allocated.source_kv += kv.allocated_bytes;
                allocated.index_keys += index_keys.allocated_bytes;
                allocated.compressor_carry +=
                    carried_kv.allocated_bytes + carried_scores.allocated_bytes;
                valid.source_kv += kv.valid_bytes;
                valid.index_keys += index_keys.valid_bytes;
                valid.compressor_carry += carried_kv.valid_bytes + carried_scores.valid_bytes;
                Source {
                    layer,
                    ratio: source.ratio,
                    pushed: source.pushed,
                    kv,
                    index_keys,
                    carried_kv,
                    carried_scores,
                }
            })
            .collect();
        sources.sort_by_key(|source| source.layer);
        Self {
            sequence_id,
            capacity_positions: capacity,
            position: state.position,
            allocated,
            valid,
            allocated_total_bytes: allocated.total(),
            host_history_len_bytes: state.ngram_history.len() * std::mem::size_of::<u32>(),
            host_history_capacity_bytes: state.ngram_history.capacity()
                * std::mem::size_of::<u32>(),
            windows,
            sources,
        }
    }
}

#[derive(Debug, Default, Serialize)]
struct Group {
    states: usize,
    allocated: Bytes,
    valid: Bytes,
    allocated_total_bytes: usize,
    host_history_len_bytes: usize,
    host_history_capacity_bytes: usize,
}

impl Group {
    fn add(&mut self, sequence: &Sequence) {
        self.states += 1;
        self.allocated.add(sequence.allocated);
        self.valid.add(sequence.valid);
        self.allocated_total_bytes = self.allocated.total();
        self.host_history_len_bytes += sequence.host_history_len_bytes;
        self.host_history_capacity_bytes += sequence.host_history_capacity_bytes;
    }
}

#[derive(Debug, Serialize)]
struct Snapshot {
    live: Group,
    retained_free: Group,
    total: Group,
    sequences: Vec<Sequence>,
}

fn snapshot(book: &StateBook<SeqState>) -> Snapshot {
    let mut live = Group::default();
    let mut retained_free = Group::default();
    let mut total = Group::default();
    let mut sequences = Vec::new();
    for (id, slot) in book.slots() {
        let sequence = Sequence::collect(id, slot.capacity, &slot.state);
        if id.is_some() {
            live.add(&sequence);
        } else {
            retained_free.add(&sequence);
        }
        total.add(&sequence);
        sequences.push(sequence);
    }
    sequences.sort_by_key(|sequence| {
        (
            sequence.sequence_id.is_none(),
            sequence.sequence_id,
            sequence.capacity_positions,
            sequence.position,
        )
    });
    Snapshot {
        live,
        retained_free,
        total,
        sequences,
    }
}

fn allocator(device: &Device) -> Value {
    #[cfg(feature = "cuda")]
    {
        use crate::utils::memory_usage::MemoryUsage;

        match MemoryUsage.query_cuda_allocator(device) {
            Ok(Some(snapshot)) => allocator_snapshot(snapshot),
            Ok(None) => serde_json::json!({
                "status": "unavailable",
                "reason": "not_a_cuda_device",
            }),
            Err(error) => serde_json::json!({
                "status": "unavailable",
                "reason": error.to_string(),
            }),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        serde_json::json!({
            "status": "unavailable",
            "reason": "cuda_feature_disabled",
        })
    }
}

#[cfg(feature = "cuda")]
fn allocator_snapshot(snapshot: crate::utils::memory_usage::CudaAllocatorSnapshot) -> Value {
    let pool = snapshot.async_pool.map(|pool| {
        serde_json::json!({
            "reserved_bytes": pool.current.reserved,
            "used_bytes": pool.current.used,
            "cached_bytes": pool.current.cached(),
            "reserved_high_bytes": pool.reserved_high,
            "used_high_bytes": pool.used_high,
            "release_threshold_bytes": pool.release_threshold,
        })
    });
    let graph = snapshot.graph_pool.map(|pool| {
        serde_json::json!({
            "reserved_bytes": pool.reserved,
            "used_bytes": pool.used,
            "cached_bytes": pool.reserved.saturating_sub(pool.used),
            "reserved_high_bytes": pool.reserved_high,
            "used_high_bytes": pool.used_high,
        })
    });
    serde_json::json!({
        "status": "available",
        "total_bytes": snapshot.total,
        "available_bytes": snapshot.available,
        "async_pool": pool,
        "graph_pool": graph,
        "synchronization": "none_added",
        "scope": "Device driver free memory and device allocator counters queried sequentially at this host boundary; queued stream work and frees may still be pending. Cached pool bytes can be reused and are not additional live Tensor allocations.",
    })
}

pub(super) fn emit(
    book: &StateBook<SeqState>,
    model: &Deepseek41Model,
    phase: &'static str,
    sequence_ids: &[usize],
) {
    let state = serde_json::json!({
        "schema": SCHEMA,
        "phase": phase,
        "rank": model.tp.rank,
        "world": model.tp.world,
        "layers": [model.spec.layer_start, model.spec.layer_end],
        "device": format!("{:?}", model.device.location()),
        "affected_sequence_ids": sequence_ids,
        "kv": snapshot(book),
        "allocator": allocator(&model.device),
        "byte_scope": "StateBook-owned logical Tensor allocation bytes from shape*dtype; pool views counted once. Physical VRAM, allocator overhead and graph-retained storage or aliases outside StateBook ownership are not tracked.",
        "excluded": ["rope", "index_score_scratch", "cuda_graph", "expert_cache", "weights", "engram_staging", "image_embeddings"],
        "cpu_history_is_kv": false,
    });
    tracing::info!(target: "dsv41_kv", "DSV41_KV {state}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use candle_core::{DType, Device};

    use crate::models::deepseek41::{config::tests::tiny_config, state::RowCache};

    fn state(capacity: usize) -> Result<SeqState> {
        let config = tiny_config();
        Ok(SeqState::new(
            &config,
            &config.layer_plans()?,
            0..config.num_hidden_layers,
            capacity,
            &Device::Cpu,
        )?)
    }

    #[test]
    fn dtype_and_actual_shape_determine_pool_bytes() -> Result<()> {
        let half = pool(&Tensor::zeros((2, 3, 5), DType::F16, &Device::Cpu)?, 1);
        let single = pool(&Tensor::zeros((2, 3, 5), DType::F32, &Device::Cpu)?, 1);
        assert_eq!((half.allocated_bytes, half.valid_bytes), (60, 20));
        assert_eq!((single.allocated_bytes, single.valid_bytes), (120, 40));
        Ok(())
    }

    #[test]
    fn reuse_layers_and_tensor_views_do_not_duplicate_sources() -> Result<()> {
        let mut state = state(10)?;
        state.sources.get_mut(&1).unwrap().index_k = RowCache::new(3, 16, &Device::Cpu)?;
        let observed = Sequence::collect(Some(7), 10, &state);
        assert_eq!(observed.windows.len(), 6);
        assert_eq!(observed.sources.len(), 2);
        assert_eq!(observed.allocated.window, 1536);
        assert_eq!(observed.allocated.source_kv, 1088);
        assert_eq!(observed.allocated.index_keys, 800);
        assert_eq!(observed.allocated.compressor_carry, 768);
        assert_eq!(observed.allocated_total_bytes, 4192);
        assert_eq!(observed.valid.total(), 0);
        Ok(())
    }

    #[test]
    fn length_and_reset_change_valid_bytes_without_resizing_pools() -> Result<()> {
        let mut state = state(10)?;
        let initial = Sequence::collect(Some(1), 10, &state);
        state.account_device_step(3)?;
        state.ngram_history.extend([1, 2, 3]);
        let advanced = Sequence::collect(Some(1), 10, &state);
        assert_eq!(initial.allocated, advanced.allocated);
        assert_eq!(advanced.position, 3);
        assert!(advanced.valid.total() > 0);
        assert_eq!(advanced.host_history_len_bytes, 12);
        state.reset();
        let reset = Sequence::collect(Some(2), 10, &state);
        assert_eq!(reset.allocated, initial.allocated);
        assert_eq!(reset.valid.total(), 0);
        assert_eq!(reset.position, 0);
        assert_eq!(reset.host_history_len_bytes, 0);
        assert_eq!(
            reset.host_history_capacity_bytes,
            advanced.host_history_capacity_bytes
        );
        Ok(())
    }

    #[test]
    fn recycling_reports_retained_and_reused_actual_capacity() -> Result<()> {
        let mut book = StateBook::default();
        let first = book.begin(1, 10, SeqState::reset, state)?;
        book.put_back(1, first);
        let live = snapshot(&book);
        book.release(&[1]);
        let free = snapshot(&book);
        assert_eq!((free.live.states, free.retained_free.states), (0, 1));
        assert_eq!(free.total.allocated, live.total.allocated);
        let recycled = book.begin(2, 5, SeqState::reset, state)?;
        assert_eq!(recycled.capacity, 10);
        book.put_back(2, recycled);
        assert_eq!(snapshot(&book).sequences[0].capacity_positions, 10);
        book.release(&[2]);
        let larger = book.begin(3, 20, SeqState::reset, state)?;
        book.put_back(3, larger);
        let evicted = snapshot(&book);
        assert_eq!((evicted.live.states, evicted.retained_free.states), (1, 0));
        let extra = book.begin(4, 10, SeqState::reset, state)?;
        book.put_back(4, extra);
        book.release(&[4]);
        let mixed = snapshot(&book);
        assert_eq!((mixed.live.states, mixed.retained_free.states), (1, 1));
        assert_eq!(
            mixed.live.allocated,
            Sequence::collect(Some(3), 20, &state(20)?).allocated
        );
        assert_eq!(
            mixed.total.allocated_total_bytes,
            mixed.live.allocated_total_bytes + mixed.retained_free.allocated_total_bytes
        );
        let encoded = serde_json::to_value(mixed)?;
        assert_eq!(encoded["sequences"][0]["sequence_id"], 3);
        assert!(encoded["sequences"][1]["sequence_id"].is_null());
        Ok(())
    }

    #[test]
    fn observation_is_opt_in() {
        assert!(!enabled_value(None));
        assert!(!enabled_value(Some("0")));
        assert!(!enabled_value(Some("true")));
        assert!(enabled_value(Some("1")));
    }

    #[test]
    fn allocator_probe_is_optional_for_cpu_inference() {
        let observed = allocator(&Device::Cpu);
        assert_eq!(observed["status"], "unavailable");
        assert!(observed["reason"].as_str().is_some());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn allocator_snapshot_keeps_live_and_cached_bytes_separate() {
        use crate::utils::memory_usage::{
            CudaAllocatorSnapshot, CudaGraphMemoryUsage, CudaMemoryPoolSnapshot,
            CudaMemoryPoolUsage,
        };
        let observed = allocator_snapshot(CudaAllocatorSnapshot {
            total: 1000,
            available: 100,
            async_pool: Some(CudaMemoryPoolSnapshot {
                current: CudaMemoryPoolUsage {
                    reserved: 800,
                    used: 300,
                },
                reserved_high: 850,
                used_high: 700,
                release_threshold: usize::MAX,
            }),
            graph_pool: Some(CudaGraphMemoryUsage {
                reserved: 50,
                used: 20,
                reserved_high: 60,
                used_high: 40,
            }),
        });
        assert_eq!(observed["available_bytes"], 100);
        assert_eq!(observed["async_pool"]["used_bytes"], 300);
        assert_eq!(observed["async_pool"]["cached_bytes"], 500);
        assert_eq!(observed["async_pool"]["used_high_bytes"], 700);
        assert_eq!(
            observed["async_pool"]["release_threshold_bytes"],
            usize::MAX
        );
        assert_eq!(observed["graph_pool"]["cached_bytes"], 30);
        assert_eq!(observed["synchronization"], "none_added");
    }
}
