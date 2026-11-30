use candle_core::{Device, DeviceLocation, Error};

pub(crate) const RECOVERABLE_OOM_TAG: &str = "[recoverable_oom]";
pub(crate) const LOCKSTEP_ABORTED_TAG: &str = "[lockstep_aborted]";

const BYTES_PER_MIB: f64 = (1024 * 1024) as f64;
const BYTES_PER_MIB_USIZE: usize = 1024 * 1024;
const CLUSTER_HEALTH_WORDS: usize = 4;
const WORKER_COUNT_ENVS: &[&str] = &[
    "MISTRALRS_LOCAL_WORLD_SIZE",
    "MISTRALRS_TP_WORLD_SIZE",
    "WORLD_SIZE",
    "NCCL_WORLD_SIZE",
];

const OOM_MARKERS: &[&str] = &[
    RECOVERABLE_OOM_TAG,
    "cuda_error_out_of_memory",
    "cuda_error_operating_system",
    "cudaerrormemoryallocation",
    "out of memory",
    "outofmemory",
    "cublas_status_alloc_failed",
];

const STICKY_DEVICE_MARKERS: &[&str] = &[
    "illegal_address",
    "illegal memory access",
    "hardware_stack_error",
    "hardware stack error",
    "ecc_uncorrectable",
    "ecc uncorrected",
    "device-side assert",
    "cuda_error_assert",
    "cudaerrorassert",
    "misaligned_address",
    "illegal_instruction",
    "launch_failure",
    "unspecified launch failure",
    "cuda_error_launch_failed",
    "cudaerrorlaunchfailure",
    "nccl",
    "cublas_status_execution_failed",
    "cublas_status_internal_error",
];

pub(crate) fn is_sticky_device_rendered(rendered: &str) -> bool {
    let lower = rendered.to_ascii_lowercase();
    STICKY_DEVICE_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

pub(crate) fn is_recoverable_oom_rendered(rendered: &str) -> bool {
    let lower = rendered.to_ascii_lowercase();
    !STICKY_DEVICE_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
        && OOM_MARKERS.iter().any(|marker| lower.contains(marker))
}

#[allow(dead_code)]
pub(crate) fn is_cuda_oom(err: &Error) -> bool {
    let debug_rendered = format!("{err:?}");
    let display_rendered = err.to_string();
    !is_sticky_device_rendered(&debug_rendered)
        && !is_sticky_device_rendered(&display_rendered)
        && (is_recoverable_oom_rendered(&debug_rendered)
            || is_recoverable_oom_rendered(&display_rendered))
}

#[allow(dead_code)]
pub(crate) fn enrich_cuda_oom(err: Error, site: &str, req_bytes: usize, device: &Device) -> Error {
    if !is_cuda_oom(&err) {
        return err;
    }
    let rendered = err.to_string();
    if rendered.contains(RECOVERABLE_OOM_TAG) {
        return err;
    }
    let req_mib = req_bytes as f64 / BYTES_PER_MIB;
    let gpu = device_ordinal_label(device);
    let snapshot = format_cuda_mem_snapshot(device);
    Error::Msg(format!(
        "{RECOVERABLE_OOM_TAG} site={site} gpu={gpu} req_mib={req_mib:.2} {snapshot}: {rendered}"
    ))
}

#[allow(dead_code)]
pub(crate) fn cuda_free_bytes(device: &Device) -> Option<usize> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys;

        let Device::Cuda(cuda) = device else {
            return None;
        };
        let stream = cuda.cuda_stream();
        let _ = stream.context().bind_to_thread();
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        if unsafe { sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_bytes) }
            == sys::CUresult::CUDA_SUCCESS
        {
            Some(free_bytes)
        } else {
            None
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        None
    }
}

#[allow(dead_code)]
pub(crate) fn cuda_mempool_free_bytes(device: &Device) -> usize {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys;

        let Device::Cuda(cuda) = device else {
            return 0;
        };
        let stream = cuda.cuda_stream();
        if !stream.context().has_async_alloc() {
            return 0;
        }
        let _ = stream.context().bind_to_thread();
        let cu_dev = stream.context().cu_device();
        let mut pool = std::ptr::null_mut();
        if unsafe { sys::cuDeviceGetMemPool(&mut pool, cu_dev) } != sys::CUresult::CUDA_SUCCESS
            || pool.is_null()
        {
            if unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, cu_dev) }
                != sys::CUresult::CUDA_SUCCESS
                || pool.is_null()
            {
                return 0;
            }
        }
        let mut reserved: u64 = 0;
        let mut used: u64 = 0;
        let ok_res = unsafe {
            sys::cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
        } == sys::CUresult::CUDA_SUCCESS;
        let ok_used = unsafe {
            sys::cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used as *mut u64).cast(),
            )
        } == sys::CUresult::CUDA_SUCCESS;
        if ok_res && ok_used {
            reserved.saturating_sub(used) as usize
        } else {
            0
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        0
    }
}

pub(crate) fn trim_cuda_mempool(device: &Device, min_bytes_to_keep: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys;

        let Device::Cuda(cuda) = device else {
            return false;
        };
        let stream = cuda.cuda_stream();
        if !stream.context().has_async_alloc() {
            return false;
        }
        // Driver 580.x segfaults inside cuMemPoolTrimTo/cuDeviceGraphMemTrim while graphs are live.
        if crate::pipeline::cuda_graph::live_cuda_graph_count(device) > 0
            || crate::pipeline::cuda_graph::is_stream_capturing(device).unwrap_or(true)
        {
            return false;
        }
        let _ = stream.context().bind_to_thread();
        let cu_dev = stream.context().cu_device();
        if min_bytes_to_keep == 0 {
            // Retire async frees queued on auxiliary NCCL/V100 streams before trimming the pool.
            let _ = unsafe { sys::cuCtxSynchronize() };
        }
        let mut default_pool = std::ptr::null_mut();
        if unsafe { sys::cuDeviceGetDefaultMemPool(&mut default_pool, cu_dev) }
            == sys::CUresult::CUDA_SUCCESS
            && !default_pool.is_null()
        {
            let _ = unsafe { sys::cuMemPoolTrimTo(default_pool, min_bytes_to_keep) };
        }
        let mut active_pool = std::ptr::null_mut();
        if unsafe { sys::cuDeviceGetMemPool(&mut active_pool, cu_dev) }
            == sys::CUresult::CUDA_SUCCESS
            && !active_pool.is_null()
            && active_pool != default_pool
        {
            let _ = unsafe { sys::cuMemPoolTrimTo(active_pool, min_bytes_to_keep) };
        }
        if min_bytes_to_keep == 0 {
            let _ = unsafe { sys::cuDeviceGraphMemTrim(cu_dev) };
        }
        true
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, min_bytes_to_keep);
        false
    }
}

pub(crate) fn effective_host_cache_mib(
    default_mib: usize,
    env_name: &str,
    mem_div: usize,
) -> usize {
    if let Ok(raw) = std::env::var(env_name) {
        return raw.trim().parse::<usize>().unwrap_or(0);
    }
    let workers = WORKER_COUNT_ENVS
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let mut mib = (default_mib / workers).max(256).min(default_mib);
    if mem_div > 0 {
        if let Some(avail_mib) = host_mem_available_mib() {
            let cap = (avail_mib / mem_div / workers).max(256);
            mib = mib.min(cap);
        }
    }
    mib
}

fn host_mem_available_mib() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kib = rest.split_whitespace().next()?.parse::<usize>().ok()?;
                return Some(kib / 1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

pub(crate) fn probe_cuda_cluster_vram_health(
    devices: &[Device],
    comm: Option<&mistralrs_quant::Comm>,
    live_states: usize,
) -> anyhow::Result<Option<crate::pipeline::ClusterVramHealth>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            devices,
            comm,
            live_states,
            BYTES_PER_MIB_USIZE,
            CLUSTER_HEALTH_WORDS,
        );
        Ok(None)
    }
    #[cfg(feature = "cuda")]
    {
        let _ = BYTES_PER_MIB_USIZE;
        let cuda_devs: Vec<&Device> = devices.iter().filter(|d| d.is_cuda()).collect();
        if cuda_devs.is_empty() {
            return Ok(None);
        }
        let mut local_min_avail = usize::MAX;
        let mut local_max_cached = 0usize;
        let mut local_max_reserved = 0usize;
        for dev in &cuda_devs {
            if crate::pipeline::cuda_graph::is_stream_capturing(dev)? {
                return Ok(None);
            }
            let (avail, cached, reserved) = match crate::MemoryUsage.query_cuda_allocator(dev)? {
                Some(snapshot) => {
                    let (c, r) = snapshot.async_pool.map_or((0, 0), |pool| {
                        (pool.current.cached(), pool.current.reserved)
                    });
                    (snapshot.available, c, r)
                }
                None => (crate::MemoryUsage.query(dev)?.available(), 0, 0),
            };
            local_min_avail = local_min_avail.min(avail);
            local_max_cached = local_max_cached.max(cached);
            local_max_reserved = local_max_reserved.max(reserved);
        }
        let mut words: [u64; CLUSTER_HEALTH_WORDS] = [
            local_min_avail as u64,
            u64::MAX.saturating_sub(local_max_cached as u64),
            u64::MAX.saturating_sub(local_max_reserved as u64),
            u64::MAX.saturating_sub(live_states as u64),
        ];
        #[cfg(feature = "nccl")]
        if let Some(mistralrs_quant::Comm::Nccl(nccl)) = comm.filter(|c| c.world_size() > 1) {
            if let Some(ring) = crate::distributed::local_tp_vote_ring()
                .filter(|ring| ring.world_size() == nccl.world_size())
            {
                words = ring.vote_min_words(words)?;
            } else {
                use candle_core::cuda_backend::cudarc::nccl::{result::NcclStatus, ReduceOp};

                let stream = nccl.inner().stream();
                let mut dev_buf = stream
                    .alloc_zeros::<u64>(CLUSTER_HEALTH_WORDS)
                    .map_err(|e| anyhow::anyhow!("cluster VRAM probe alloc failed: {e:?}"))?;
                stream
                    .memcpy_htod(&words, &mut dev_buf)
                    .map_err(|e| anyhow::anyhow!("cluster VRAM probe HtoD failed: {e:?}"))?;
                let status = nccl
                    .inner()
                    .all_reduce_in_place(&mut dev_buf, &ReduceOp::Min)
                    .map_err(|e| {
                        anyhow::anyhow!("cluster VRAM probe AllReduce(Min) failed: {e:?}")
                    })?;
                anyhow::ensure!(
                    status == NcclStatus::Success,
                    "cluster VRAM probe NCCL AllReduce(Min) incomplete"
                );
                stream
                    .memcpy_dtoh(&dev_buf, &mut words)
                    .map_err(|e| anyhow::anyhow!("cluster VRAM probe DtoH failed: {e:?}"))?;
                stream
                    .synchronize()
                    .map_err(|e| anyhow::anyhow!("cluster VRAM probe sync failed: {e:?}"))?;
            }
        }
        #[cfg(not(feature = "nccl"))]
        let _ = comm;
        let to_usize = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
        Ok(Some(crate::pipeline::ClusterVramHealth {
            min_available_bytes: to_usize(words[0]),
            max_pool_cached_bytes: to_usize(u64::MAX.saturating_sub(words[1])),
            max_pool_reserved_bytes: to_usize(u64::MAX.saturating_sub(words[2])),
            max_live_states: to_usize(u64::MAX.saturating_sub(words[3])),
        }))
    }
}

pub(crate) fn cuda_context_is_healthy() -> bool {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys;

        let mut ctx = std::ptr::null_mut();
        let ctx_status = unsafe { sys::cuCtxGetCurrent(&mut ctx) };
        if ctx_status != sys::CUresult::CUDA_SUCCESS {
            return false;
        }
        if ctx.is_null() {
            return true;
        }
        let stream_status = unsafe { sys::cuStreamQuery(std::ptr::null_mut()) };
        matches!(
            stream_status,
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_NOT_READY
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        true
    }
}

fn device_ordinal_label(device: &Device) -> String {
    match device.location() {
        DeviceLocation::Cuda { gpu_id } => gpu_id.to_string(),
        DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
        DeviceLocation::Cpu => "cpu".to_string(),
    }
}

#[cfg(feature = "cuda")]
fn format_cuda_mem_snapshot(device: &Device) -> String {
    use candle_core::cuda_backend::cudarc::driver::sys;

    let Device::Cuda(cuda) = device else {
        return "driver_free_mib=na async_pool_used_mib=na".to_string();
    };
    let stream = cuda.cuda_stream();
    if stream.context().bind_to_thread().is_err() {
        return "driver_free_mib=na async_pool_used_mib=na".to_string();
    }

    let mut free_bytes: usize = 0;
    let mut total_bytes: usize = 0;
    let driver_part = if unsafe { sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_bytes) }
        == sys::CUresult::CUDA_SUCCESS
    {
        format!(
            "driver_free_mib={:.2}/{:.2}",
            free_bytes as f64 / BYTES_PER_MIB,
            total_bytes as f64 / BYTES_PER_MIB
        )
    } else {
        "driver_free_mib=na".to_string()
    };

    if !stream.context().has_async_alloc() {
        return format!("{driver_part} async_pool_used_mib=na");
    }

    let cu_dev = stream.context().cu_device();
    let mut pool = std::ptr::null_mut();
    let pool_ok = unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, cu_dev) }
        == sys::CUresult::CUDA_SUCCESS
        || unsafe { sys::cuDeviceGetMemPool(&mut pool, cu_dev) } == sys::CUresult::CUDA_SUCCESS;
    if !pool_ok || pool.is_null() {
        return format!("{driver_part} async_pool_used_mib=na");
    }

    let used = query_pool_u64(
        pool,
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
    );
    let reserved = query_pool_u64(
        pool,
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
    );
    let used_high = query_pool_u64(
        pool,
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
    );
    match (used, reserved, used_high) {
        (Some(u), Some(r), Some(h)) => format!(
            "{driver_part} async_pool_used_mib={:.2}/{:.2} async_pool_high_mib={:.2}",
            u as f64 / BYTES_PER_MIB,
            r as f64 / BYTES_PER_MIB,
            h as f64 / BYTES_PER_MIB
        ),
        (Some(u), Some(r), None) => format!(
            "{driver_part} async_pool_used_mib={:.2}/{:.2}",
            u as f64 / BYTES_PER_MIB,
            r as f64 / BYTES_PER_MIB
        ),
        _ => format!("{driver_part} async_pool_used_mib=na"),
    }
}

#[cfg(feature = "cuda")]
fn query_pool_u64(
    pool: candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool,
    attr: candle_core::cuda_backend::cudarc::driver::sys::CUmemPool_attribute,
) -> Option<u64> {
    use candle_core::cuda_backend::cudarc::driver::sys;

    let mut val = 0u64;
    let status = unsafe { sys::cuMemPoolGetAttribute(pool, attr, (&mut val as *mut u64).cast()) };
    (status == sys::CUresult::CUDA_SUCCESS).then_some(val)
}

#[cfg(not(feature = "cuda"))]
fn format_cuda_mem_snapshot(_device: &Device) -> String {
    "driver_free_mib=na async_pool_used_mib=na".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ALLOC_BYTES: usize = 64 * 1024 * 1024;

    #[test]
    fn detects_recoverable_oom_and_rejects_sticky_faults() {
        let oom = Error::Msg("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into());
        assert!(is_cuda_oom(&oom));

        let illegal = Error::Msg(
            "DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")"
                .into(),
        );
        assert!(!is_cuda_oom(&illegal));

        let nccl = Error::Msg("NcclError(ncclUnhandledCudaError) after out of memory".into());
        assert!(!is_cuda_oom(&nccl));
    }

    #[test]
    fn enriches_oom_once_and_leaves_other_errors_untouched() {
        let oom = Error::Msg("CUDA_ERROR_OUT_OF_MEMORY".into());
        let enriched = enrich_cuda_oom(oom, "mla_ring_alloc", TEST_ALLOC_BYTES, &Device::Cpu);
        let msg = enriched.to_string();
        assert!(msg.starts_with(RECOVERABLE_OOM_TAG), "{msg}");
        assert!(msg.contains("site=mla_ring_alloc"), "{msg}");
        assert!(msg.contains("req_mib=64.00"), "{msg}");

        let twice = enrich_cuda_oom(enriched, "outer_wrap", TEST_ALLOC_BYTES, &Device::Cpu);
        assert_eq!(twice.to_string(), msg);

        let non_oom = Error::Msg("shape mismatch".into());
        let untouched = enrich_cuda_oom(non_oom, "mla_ring_alloc", TEST_ALLOC_BYTES, &Device::Cpu);
        assert_eq!(untouched.to_string(), "shape mismatch");

        trim_cuda_mempool(&Device::Cpu, 0);
        assert!(cuda_context_is_healthy());
    }
}
