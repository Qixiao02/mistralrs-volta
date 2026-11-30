use candle_core::Device;
#[cfg(feature = "cuda")]
use candle_core::Result as CandleResult;

use crate::pipeline::ClusterVramHealth;
#[cfg(feature = "cuda")]
use crate::utils::memory_usage::{CudaAllocatorSnapshot, MemoryUsage};

const MIB: usize = 1 << 20;
const HEALTH_WORDS: usize = 4;
const PROBE_WORDS: usize = HEALTH_WORDS + 1;
#[cfg(any(feature = "cuda", test))]
const PROMPT_FREE_BYTES: usize = 1024 * MIB;
const WARM_CACHE_BYTES: usize = 256 * MIB;
#[cfg(any(feature = "cuda", test))]
const MIN_RECLAIM_BYTES: usize = 128 * MIB;

const DEFAULT_REDLINE_FREE_MIB: usize = 2048;
const DEFAULT_CHUNK_SOFT_MIB: usize = 2560;
const DEFAULT_CHUNK_HARD_MIB: usize = 1536;
const MILD_PRESSURE_CHUNK_CAP: usize = 1024;
const SOFT_PRESSURE_CHUNK_CAP: usize = 512;
const HARD_PRESSURE_CHUNK_CAP: usize = 256;
const REDLINE_MIB_ENV: &str = "DSV41_VRAM_REDLINE_MIB";
const CHUNK_SOFT_MIB_ENV: &str = "DSV41_CHUNK_SOFT_MIB";
const CHUNK_HARD_MIB_ENV: &str = "DSV41_CHUNK_HARD_MIB";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PressurePolicy {
    pub redline_free_bytes: usize,
    pub chunk_soft_bytes: usize,
    pub chunk_hard_bytes: usize,
}

impl Default for PressurePolicy {
    fn default() -> Self {
        Self {
            redline_free_bytes: DEFAULT_REDLINE_FREE_MIB * MIB,
            chunk_soft_bytes: DEFAULT_CHUNK_SOFT_MIB * MIB,
            chunk_hard_bytes: DEFAULT_CHUNK_HARD_MIB * MIB,
        }
    }
}

impl PressurePolicy {
    pub(super) fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let default = Self::default();
        let redline_free_bytes =
            parse_mib(lookup(REDLINE_MIB_ENV)).unwrap_or(default.redline_free_bytes);
        let chunk_soft_bytes =
            parse_mib(lookup(CHUNK_SOFT_MIB_ENV)).unwrap_or(default.chunk_soft_bytes);
        let chunk_hard_bytes = parse_mib(lookup(CHUNK_HARD_MIB_ENV))
            .unwrap_or_else(|| default.chunk_hard_bytes.min(chunk_soft_bytes));
        Self {
            redline_free_bytes,
            chunk_soft_bytes,
            chunk_hard_bytes,
        }
    }
}

fn parse_mib(raw: Option<String>) -> Option<usize> {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .and_then(|mib| mib.checked_mul(MIB))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn adaptive_prefill_chunk(
    base_chunk: usize,
    cluster_avail_bytes: usize,
    policy: PressurePolicy,
) -> usize {
    let cap = if cluster_avail_bytes < policy.chunk_hard_bytes {
        HARD_PRESSURE_CHUNK_CAP
    } else if cluster_avail_bytes < policy.chunk_soft_bytes {
        SOFT_PRESSURE_CHUNK_CAP
    } else {
        base_chunk
    };
    base_chunk.min(cap).max(1)
}

#[allow(dead_code)]
pub(super) fn adaptive_prefill_chunk_smooth(
    base_chunk: usize,
    usable_avail_bytes: usize,
    policy: PressurePolicy,
) -> usize {
    if policy.chunk_soft_bytes == 0 {
        return base_chunk.max(1);
    }
    let cap = if usable_avail_bytes < policy.chunk_hard_bytes {
        HARD_PRESSURE_CHUNK_CAP
    } else if usable_avail_bytes < policy.redline_free_bytes {
        SOFT_PRESSURE_CHUNK_CAP
    } else if usable_avail_bytes < policy.chunk_soft_bytes {
        MILD_PRESSURE_CHUNK_CAP
    } else {
        base_chunk
    };
    base_chunk.min(cap).max(1)
}

#[allow(dead_code)]
pub(super) fn local_usable_bytes(available_bytes: usize, pool_cached_bytes: usize) -> usize {
    available_bytes.saturating_add(pool_cached_bytes.saturating_sub(WARM_CACHE_BYTES))
}

pub(super) fn needs_redline_rescue(cluster_avail_bytes: usize, policy: PressurePolicy) -> bool {
    cluster_avail_bytes < policy.redline_free_bytes
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
struct Policy {
    free_bytes: usize,
    warm_bytes: usize,
    min_reclaim_bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
impl Default for Policy {
    fn default() -> Self {
        Self {
            free_bytes: PROMPT_FREE_BYTES,
            warm_bytes: WARM_CACHE_BYTES,
            min_reclaim_bytes: MIN_RECLAIM_BYTES,
        }
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Snapshot {
    available: usize,
    reserved: usize,
    used: usize,
}

#[cfg(feature = "cuda")]
impl Snapshot {
    fn from_allocator(snapshot: CudaAllocatorSnapshot) -> Option<Self> {
        snapshot.async_pool.map(|pool| Self {
            available: snapshot.available,
            reserved: pool.current.reserved,
            used: pool.current.used,
        })
    }
}

#[cfg(any(feature = "cuda", test))]
fn trim_target(snapshot: Snapshot, policy: Policy, capture_active: bool) -> Option<usize> {
    let cached = snapshot.reserved.saturating_sub(snapshot.used);
    if capture_active
        || snapshot.available >= policy.free_bytes
        || cached.saturating_sub(policy.warm_bytes) < policy.min_reclaim_bytes
    {
        None
    } else {
        Some(snapshot.used.saturating_add(policy.warm_bytes))
    }
}

#[cfg(feature = "cuda")]
struct Reclaimed {
    before: Snapshot,
    after: Snapshot,
}

#[cfg(feature = "cuda")]
pub(super) fn capture_active(device: &Device) -> CandleResult<bool> {
    crate::pipeline::cuda_graph::is_stream_capturing(device)
}

#[cfg(feature = "cuda")]
pub(super) fn pool_trim_allowed(device: &Device) -> CandleResult<bool> {
    if !device.is_cuda() || capture_active(device)? {
        return Ok(false);
    }
    // Driver 580.x segfaults inside cuMemPoolTrimTo while any instantiated graph remains live.
    if crate::pipeline::cuda_graph::live_cuda_graph_count(device) > 0 {
        return Ok(false);
    }
    Ok(true)
}

#[cfg(feature = "cuda")]
fn reclaim(device: &Device, policy: Policy) -> CandleResult<Option<Reclaimed>> {
    if !pool_trim_allowed(device)? {
        return Ok(None);
    }
    let Some(before) = MemoryUsage
        .query_cuda_allocator(device)?
        .and_then(Snapshot::from_allocator)
    else {
        return Ok(None);
    };
    if trim_target(before, policy, false).is_none() {
        return Ok(None);
    }

    // CED can run the entire prompt before returning to engine memory maintenance.
    MemoryUsage.synchronize_cuda_context(device)?;
    if !pool_trim_allowed(device)? {
        return Ok(None);
    }
    let Some(before) = MemoryUsage
        .query_cuda_allocator(device)?
        .and_then(Snapshot::from_allocator)
    else {
        return Ok(None);
    };
    let Some(target) = trim_target(before, policy, false) else {
        return Ok(None);
    };
    MemoryUsage.trim_cuda_memory_pool(device, target)?;
    let after = MemoryUsage
        .query_cuda_allocator(device)?
        .and_then(Snapshot::from_allocator)
        .expect("CUDA async allocator disappeared during prompt maintenance");
    Ok(Some(Reclaimed { before, after }))
}

#[cfg(feature = "cuda")]
pub(super) fn before_prompt(device: &Device, rank: usize) -> CandleResult<()> {
    let started = std::time::Instant::now();
    if let Some(Reclaimed { before, after }) = reclaim(device, Policy::default())? {
        tracing::info!(
            target: "dsv41_memory",
            rank,
            available_before_bytes = before.available,
            available_after_bytes = after.available,
            reserved_before_bytes = before.reserved,
            reserved_after_bytes = after.reserved,
            used_before_bytes = before.used,
            used_after_bytes = after.used,
            reclaimed_bytes = before.reserved.saturating_sub(after.reserved),
            host_elapsed_ms = started.elapsed().as_secs_f64() * 1000.,
            "DeepSeek-V4.1 prompt pool cache reclaimed"
        );
    }
    Ok(())
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(super) fn pack_health_words(
    available_bytes: usize,
    pool_cached_bytes: usize,
    pool_reserved_bytes: usize,
    live_states: usize,
) -> [u64; HEALTH_WORDS] {
    [
        available_bytes as u64,
        u64::MAX.saturating_sub(pool_cached_bytes as u64),
        u64::MAX.saturating_sub(pool_reserved_bytes as u64),
        u64::MAX.saturating_sub(live_states as u64),
    ]
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(super) fn unpack_health_words(words: [u64; HEALTH_WORDS]) -> ClusterVramHealth {
    let to_usize = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
    ClusterVramHealth {
        min_available_bytes: to_usize(words[0]),
        max_pool_cached_bytes: to_usize(u64::MAX.saturating_sub(words[1])),
        max_pool_reserved_bytes: to_usize(u64::MAX.saturating_sub(words[2])),
        max_live_states: to_usize(u64::MAX.saturating_sub(words[3])),
    }
}

#[cfg(all(feature = "cuda", feature = "nccl"))]
struct NcclProbeBuf {
    stream: std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    device: candle_core::cuda_backend::cudarc::driver::CudaSlice<u64>,
    host: candle_core::cuda_backend::cudarc::driver::PinnedHostSlice<u64>,
}

#[cfg(all(feature = "cuda", feature = "nccl"))]
impl NcclProbeBuf {
    fn new(
        stream: std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> anyhow::Result<Self> {
        let device = stream
            .alloc_zeros::<u64>(PROBE_WORDS)
            .map_err(|e| anyhow::anyhow!("vram probe device alloc failed: {e:?}"))?;
        let mut host = unsafe {
            stream
                .context()
                .alloc_pinned_with_flags::<u64>(PROBE_WORDS, 0)
        }
        .map_err(|e| anyhow::anyhow!("vram probe pinned alloc failed: {e:?}"))?;
        unsafe {
            host.as_mut_ptr()
                .map_err(|e| anyhow::anyhow!("vram probe pinned ptr failed: {e:?}"))?
                .write_bytes(0, PROBE_WORDS);
        }
        Ok(Self {
            stream,
            device,
            host,
        })
    }

    fn all_reduce_min(
        &mut self,
        nccl: &candle_core::cuda_backend::cudarc::nccl::Comm,
        send: [u64; PROBE_WORDS],
    ) -> anyhow::Result<[u64; PROBE_WORDS]> {
        use candle_core::cuda_backend::cudarc::nccl::{result::NcclStatus, ReduceOp};

        let host_slice = self
            .host
            .as_mut_slice()
            .map_err(|e| anyhow::anyhow!("vram probe host write failed: {e:?}"))?;
        host_slice.copy_from_slice(&send);
        self.stream
            .memcpy_htod(&self.host, &mut self.device)
            .map_err(|e| anyhow::anyhow!("vram probe HtoD failed: {e:?}"))?;
        let status = nccl
            .all_reduce_in_place(&mut self.device, &ReduceOp::Min)
            .map_err(|e| anyhow::anyhow!("vram probe AllReduce(Min) failed: {e:?}"))?;
        anyhow::ensure!(
            status == NcclStatus::Success,
            "vram probe NCCL AllReduce(Min) incomplete"
        );
        self.stream
            .memcpy_dtoh(&self.device, &mut self.host)
            .map_err(|e| anyhow::anyhow!("vram probe DtoH failed: {e:?}"))?;
        self.stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("vram probe sync failed: {e:?}"))?;
        let mut recv = [0u64; PROBE_WORDS];
        recv.copy_from_slice(
            self.host
                .as_slice()
                .map_err(|e| anyhow::anyhow!("vram probe host read failed: {e:?}"))?,
        );
        Ok(recv)
    }
}

#[cfg(feature = "cuda")]
fn local_cuda_vram(device: &Device) -> anyhow::Result<Option<(usize, usize, usize)>> {
    if !device.is_cuda() || capture_active(device)? {
        return Ok(None);
    }
    Ok(Some(match MemoryUsage.query_cuda_allocator(device)? {
        Some(snapshot) => {
            let (cached, reserved) = snapshot.async_pool.map_or((0, 0), |pool| {
                (pool.current.cached(), pool.current.reserved)
            });
            (snapshot.available, cached, reserved)
        }
        None => (MemoryUsage.query(device)?.available(), 0, 0),
    }))
}

#[derive(Default)]
pub(super) struct ClusterVramProbe {
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    nccl_buf: Option<NcclProbeBuf>,
}

impl ClusterVramProbe {
    fn reduce_min_words(
        &mut self,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
        words: [u64; PROBE_WORDS],
    ) -> anyhow::Result<[u64; PROBE_WORDS]> {
        #[cfg(all(feature = "cuda", feature = "nccl"))]
        if device.is_cuda() {
            if let Some(mistralrs_quant::Comm::Nccl(nccl)) =
                comm.filter(|comm| comm.world_size() > 1)
            {
                let stream = nccl.inner().stream();
                let needs_init = self
                    .nccl_buf
                    .as_ref()
                    .is_none_or(|buf| !std::sync::Arc::ptr_eq(&buf.stream, &stream));
                if needs_init {
                    self.nccl_buf = Some(NcclProbeBuf::new(stream)?);
                }
                return self
                    .nccl_buf
                    .as_mut()
                    .unwrap()
                    .all_reduce_min(nccl.inner(), words);
            }
        }
        #[cfg(not(all(feature = "cuda", feature = "nccl")))]
        let _ = (device, comm);
        Ok(words)
    }

    pub(super) fn vote_all_ok(
        &mut self,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
        local_ok: bool,
    ) -> anyhow::Result<bool> {
        let reduced = self.reduce_min_words(device, comm, [u64::from(local_ok), 0, 0, 0, 0])?;
        Ok(reduced[0] != 0)
    }

    #[allow(dead_code)]
    pub(super) fn query_usable_bytes(
        &mut self,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
    ) -> anyhow::Result<Option<usize>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, comm);
            Ok(None)
        }
        #[cfg(feature = "cuda")]
        {
            let Some((local_avail, local_cached, _)) = local_cuda_vram(device)? else {
                return Ok(None);
            };
            let local_usable = local_usable_bytes(local_avail, local_cached) as u64;
            let reduced = self.reduce_min_words(device, comm, [local_usable, 0, 0, 0, 0])?;
            Ok(Some(usize::try_from(reduced[0]).unwrap_or(usize::MAX)))
        }
    }

    pub(super) fn query_health_and_usable(
        &mut self,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
        live_states: usize,
    ) -> anyhow::Result<Option<(ClusterVramHealth, usize)>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, comm, live_states);
            Ok(None)
        }
        #[cfg(feature = "cuda")]
        {
            let Some((local_avail, local_cached, local_reserved)) = local_cuda_vram(device)? else {
                return Ok(None);
            };
            let words = pack_health_words(local_avail, local_cached, local_reserved, live_states);
            let local_usable = local_usable_bytes(local_avail, local_cached) as u64;
            let reduced = self.reduce_min_words(
                device,
                comm,
                [words[0], words[1], words[2], words[3], local_usable],
            )?;
            let health = unpack_health_words([reduced[0], reduced[1], reduced[2], reduced[3]]);
            Ok(Some((
                health,
                usize::try_from(reduced[4]).unwrap_or(usize::MAX),
            )))
        }
    }

    pub(super) fn query_health(
        &mut self,
        device: &Device,
        comm: Option<&mistralrs_quant::Comm>,
        live_states: usize,
    ) -> anyhow::Result<Option<ClusterVramHealth>> {
        Ok(self
            .query_health_and_usable(device, comm, live_states)?
            .map(|(health, _)| health))
    }
}

#[cfg(test)]
pub(super) fn query_cluster_available_bytes(
    device: &Device,
    comm: Option<&mistralrs_quant::Comm>,
) -> anyhow::Result<Option<usize>> {
    let mut probe = ClusterVramProbe::default();
    Ok(probe
        .query_health(device, comm, 0)?
        .map(|health| health.min_available_bytes))
}

pub(super) fn reclaim_aggressive(device: &Device, rank: usize) -> anyhow::Result<bool> {
    reclaim_to_target(device, rank, false)
}

pub(super) fn trim_pool_to_zero(device: &Device, rank: usize) -> anyhow::Result<bool> {
    reclaim_to_target(device, rank, true)
}

fn reclaim_to_target(device: &Device, rank: usize, zero_target: bool) -> anyhow::Result<bool> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, rank, zero_target);
        Ok(false)
    }
    #[cfg(feature = "cuda")]
    {
        if !pool_trim_allowed(device)? {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        MemoryUsage.synchronize_cuda_context(device)?;
        if !pool_trim_allowed(device)? {
            return Ok(false);
        }
        let Some(before) = MemoryUsage
            .query_cuda_allocator(device)?
            .and_then(Snapshot::from_allocator)
        else {
            return Ok(false);
        };
        let min_bytes = if zero_target { 0 } else { before.used };
        let trimmed = MemoryUsage.trim_cuda_memory_pool(device, min_bytes)?;
        if zero_target {
            let _ = crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        }
        if !trimmed {
            return Ok(false);
        }
        let after = MemoryUsage
            .query_cuda_allocator(device)?
            .and_then(Snapshot::from_allocator)
            .unwrap_or(before);
        let reclaimed_bytes = before.reserved.saturating_sub(after.reserved);
        tracing::info!(
            target: "dsv41_memory",
            rank,
            available_before_bytes = before.available,
            available_after_bytes = after.available,
            reserved_before_bytes = before.reserved,
            reserved_after_bytes = after.reserved,
            used_before_bytes = before.used,
            used_after_bytes = after.used,
            min_bytes,
            reclaimed_bytes,
            zero_target,
            host_elapsed_ms = started.elapsed().as_secs_f64() * 1000.,
            "DeepSeek-V4.1 pool trim completed"
        );
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(available_mib: usize, cached_mib: usize) -> Snapshot {
        Snapshot {
            available: available_mib * MIB,
            reserved: (4096 + cached_mib) * MIB,
            used: 4096 * MIB,
        }
    }

    #[test]
    fn healthy_driver_headroom_keeps_reusable_cache() {
        assert_eq!(
            trim_target(snapshot(1024, 2048), Policy::default(), false),
            None
        );
    }

    #[test]
    fn pressure_releases_cache_above_the_warm_reserve() {
        let current = snapshot(576, 1516);
        assert_eq!(
            trim_target(current, Policy::default(), false),
            Some(current.used + WARM_CACHE_BYTES)
        );
    }

    #[test]
    fn reclaim_threshold_includes_the_boundary() {
        let mut current = snapshot(1024, 384);
        assert_eq!(trim_target(current, Policy::default(), false), None);
        current.available -= 1;
        assert_eq!(
            trim_target(current, Policy::default(), false),
            Some(current.used + WARM_CACHE_BYTES)
        );
    }

    #[test]
    fn insufficient_reclaimable_cache_does_not_add_a_barrier() {
        assert_eq!(
            trim_target(snapshot(0, 383), Policy::default(), false),
            None
        );
        let inconsistent = Snapshot {
            available: 0,
            reserved: MIB,
            used: 2 * MIB,
        };
        assert_eq!(trim_target(inconsistent, Policy::default(), false), None);
    }

    #[test]
    fn capture_never_requests_pool_maintenance() {
        assert_eq!(
            trim_target(snapshot(0, 2048), Policy::default(), true),
            None
        );
    }

    #[test]
    fn headroom_recovered_after_a_barrier_cancels_the_trim() {
        assert!(trim_target(snapshot(576, 1516), Policy::default(), false).is_some());
        assert_eq!(
            trim_target(snapshot(2048, 1516), Policy::default(), false),
            None
        );
    }

    #[test]
    fn adaptive_prefill_chunk_respects_pressure_boundaries_and_base_chunk() {
        let policy = PressurePolicy::default();
        assert_eq!(
            adaptive_prefill_chunk(1024, 0, policy),
            HARD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk(1024, policy.chunk_hard_bytes - 1, policy),
            HARD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk(1024, policy.chunk_hard_bytes, policy),
            SOFT_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk(1024, policy.chunk_soft_bytes - 1, policy),
            SOFT_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk(1024, policy.chunk_soft_bytes, policy),
            1024
        );
        assert_eq!(adaptive_prefill_chunk(128, 0, policy), 128);
        assert_eq!(
            adaptive_prefill_chunk(384, policy.chunk_hard_bytes, policy),
            384
        );
        assert_eq!(
            adaptive_prefill_chunk(384, policy.chunk_hard_bytes - 1, policy),
            HARD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(adaptive_prefill_chunk(0, 0, policy), 1);
        assert_eq!(adaptive_prefill_chunk(0, usize::MAX, policy), 1);
    }

    #[test]
    fn redline_rescue_and_env_policy_defaults_work() {
        let default = PressurePolicy::default();
        assert_eq!(default.redline_free_bytes, DEFAULT_REDLINE_FREE_MIB * MIB);
        assert_eq!(default.chunk_soft_bytes, DEFAULT_CHUNK_SOFT_MIB * MIB);
        assert_eq!(default.chunk_hard_bytes, DEFAULT_CHUNK_HARD_MIB * MIB);
        assert!(needs_redline_rescue(0, default));
        assert!(needs_redline_rescue(
            default.redline_free_bytes - 1,
            default
        ));
        assert!(!needs_redline_rescue(default.redline_free_bytes, default));
        assert!(!needs_redline_rescue(
            default.redline_free_bytes + MIB,
            default
        ));

        assert_eq!(PressurePolicy::from_lookup(|_| None), default);
        let custom = PressurePolicy::from_lookup(|name| match name {
            REDLINE_MIB_ENV => Some("3072".to_string()),
            CHUNK_SOFT_MIB_ENV => Some("4096".to_string()),
            CHUNK_HARD_MIB_ENV => Some("1024".to_string()),
            _ => None,
        });
        assert_eq!(custom.redline_free_bytes, 3072 * MIB);
        assert_eq!(custom.chunk_soft_bytes, 4096 * MIB);
        assert_eq!(custom.chunk_hard_bytes, 1024 * MIB);

        let disabled = PressurePolicy::from_lookup(|name| match name {
            REDLINE_MIB_ENV => Some("0".to_string()),
            CHUNK_SOFT_MIB_ENV => Some("0".to_string()),
            _ => None,
        });
        assert!(!needs_redline_rescue(0, disabled));
        assert_eq!(adaptive_prefill_chunk(1024, 0, disabled), 1024);

        let invalid = PressurePolicy::from_lookup(|_| Some("not-a-number".to_string()));
        assert_eq!(invalid, default);
        assert_eq!(
            query_cluster_available_bytes(&Device::Cpu, None).unwrap(),
            None
        );
        assert!(!reclaim_aggressive(&Device::Cpu, 0).unwrap());
        assert!(!trim_pool_to_zero(&Device::Cpu, 0).unwrap());

        let rank0 = pack_health_words(3000 * MIB, 400 * MIB, 1200 * MIB, 2);
        let rank1 = pack_health_words(1800 * MIB, 1500 * MIB, 2600 * MIB, 4);
        let reduced = [
            rank0[0].min(rank1[0]),
            rank0[1].min(rank1[1]),
            rank0[2].min(rank1[2]),
            rank0[3].min(rank1[3]),
        ];
        assert_eq!(
            unpack_health_words(reduced),
            ClusterVramHealth {
                min_available_bytes: 1800 * MIB,
                max_pool_cached_bytes: 1500 * MIB,
                max_pool_reserved_bytes: 2600 * MIB,
                max_live_states: 4,
            }
        );
    }

    #[test]
    fn adaptive_prefill_chunk_smooth_adds_intermediate_tier() {
        let policy = PressurePolicy::default();
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, 0, policy),
            HARD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.chunk_hard_bytes - 1, policy),
            HARD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.chunk_hard_bytes, policy),
            SOFT_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.redline_free_bytes - 1, policy),
            SOFT_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.redline_free_bytes, policy),
            MILD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.chunk_soft_bytes - 1, policy),
            MILD_PRESSURE_CHUNK_CAP
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(2048, policy.chunk_soft_bytes, policy),
            2048
        );
        assert_eq!(
            adaptive_prefill_chunk_smooth(512, policy.redline_free_bytes, policy),
            512
        );
        assert_eq!(adaptive_prefill_chunk_smooth(0, 0, policy), 1);

        let disabled = PressurePolicy::from_lookup(|name| match name {
            CHUNK_SOFT_MIB_ENV => Some("0".to_string()),
            _ => None,
        });
        assert_eq!(adaptive_prefill_chunk_smooth(2048, 0, disabled), 2048);
        assert_eq!(adaptive_prefill_chunk_smooth(0, 0, disabled), 1);
    }

    #[test]
    fn usable_bytes_keeps_warm_reserve_and_takes_per_rank_minimum() {
        assert_eq!(local_usable_bytes(1800 * MIB, 0), 1800 * MIB);
        assert_eq!(local_usable_bytes(1800 * MIB, WARM_CACHE_BYTES), 1800 * MIB);
        assert_eq!(
            local_usable_bytes(1800 * MIB, 1500 * MIB),
            (1800 + 1500 - 256) * MIB
        );

        // Rank 0 has low pool cache, rank 1 has high pool cache: min(usable) avoids over-estimating.
        let r0 = local_usable_bytes(2200 * MIB, 100 * MIB);
        let r1 = local_usable_bytes(1800 * MIB, 1500 * MIB);
        assert_eq!(r0, 2200 * MIB);
        assert_eq!(r1, 3044 * MIB);
        assert_eq!(r0.min(r1), 2200 * MIB);

        let mut probe = ClusterVramProbe::default();
        assert_eq!(probe.query_usable_bytes(&Device::Cpu, None).unwrap(), None);
        assert_eq!(
            probe
                .query_health_and_usable(&Device::Cpu, None, 0)
                .unwrap(),
            None
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn pool_reclaim_preserves_live_tensors_and_releases_cached_memory() -> anyhow::Result<()> {
        const SCRATCH_BYTES: usize = 32 * MIB;
        const TEST_WARM_BYTES: usize = MIB;
        const LIVE_ELEMENTS: usize = 4096;

        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let _retention = crate::pipeline::cuda_graph::retain_cuda_memory_pool(&cuda.cuda_stream())?;
        MemoryUsage.synchronize_cuda_context(&device)?;
        MemoryUsage.trim_cuda_memory_pool(&device, 0)?;
        let values = (0..LIVE_ELEMENTS).map(|n| n as f32).collect::<Vec<_>>();
        let live = candle_core::Tensor::from_vec(values.clone(), LIVE_ELEMENTS, &device)?;
        assert_eq!(live.to_vec1::<f32>()?, values);
        let scratch = unsafe { cuda.alloc::<u8>(SCRATCH_BYTES) }?;
        drop(scratch);
        MemoryUsage.synchronize_cuda_context(&device)?;
        let result = reclaim(
            &device,
            Policy {
                free_bytes: usize::MAX,
                warm_bytes: TEST_WARM_BYTES,
                min_reclaim_bytes: MIB,
            },
        )?
        .expect("the controlled scratch allocation must leave reclaimable pool cache");
        assert_eq!(result.before.used, result.after.used);
        assert!(result.after.reserved < result.before.reserved);
        assert!(result.after.available > result.before.available);
        assert_eq!(live.to_vec1::<f32>()?, values);
        Ok(())
    }
}
