//! n-gram (PLE) tables kept in pinned host memory or sharded in device HBM2, FP8 rows or GGUF
//! IQ4_NL / Q4_0 blocks; the GPU gathers rows over UVA or local HBM2 depending on free VRAM.

use std::any::Any;
use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext, PinnedHostSlice};
use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{Comm, SumAllReduce};
use rayon::prelude::*;

use crate::cuda::qwen4_exp::dev_ptr;

/// The gather kernel reads rows as 32-bit words.
pub(crate) const ROW_BYTE_MULTIPLE: usize = 4;
const HOST_PAGE_BYTES: usize = 4096;
// Unit of work when the loading workers fault a rank's table shards in.
const PREFAULT_CHUNK_BYTES: usize = 64 << 20;
pub(crate) const PLE_RESIDENT_ENV: &str = "MISTRALRS_V100_PLE_RESIDENT";
pub(crate) const PLE_RESIDENT_AUTO_HEADROOM_BYTES: usize = 12 << 30;
pub(crate) const PLE_RESIDENT_FORCE_HEADROOM_BYTES: usize = 4 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleResidentMode {
    Auto,
    Force,
    Off,
}

impl PleResidentMode {
    pub(crate) fn from_env() -> Self {
        Self::parse(std::env::var(PLE_RESIDENT_ENV).ok().as_deref())
    }

    pub(crate) fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(v)
                if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") =>
            {
                Self::Off
            }
            Some(v)
                if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") =>
            {
                Self::Force
            }
            _ => Self::Auto,
        }
    }

    pub(crate) fn should_upload_to_vram(
        self,
        local_shard_bytes: usize,
        available_vram_bytes: usize,
    ) -> bool {
        let headroom = match self {
            Self::Off => return false,
            Self::Auto => PLE_RESIDENT_AUTO_HEADROOM_BYTES,
            Self::Force => PLE_RESIDENT_FORCE_HEADROOM_BYTES,
        };
        local_shard_bytes
            .checked_add(headroom)
            .is_some_and(|needed| needed <= available_vram_bytes)
    }
}

mod ffi {
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn mistralrs_v100_ple_gather_fp8(
            rows: *const i64,
            n_lookups: i32,
            shard_ptrs: *const u64,
            shard_starts: *const i64,
            n_shards: i32,
            head_dim: i32,
            scale: f32,
            out: *mut c_void,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_ple_gather_q4(
            rows: *const i64,
            n_lookups: i32,
            shard_ptrs: *const u64,
            shard_starts: *const i64,
            n_shards: i32,
            head_dim: i32,
            codebook: i32,
            out: *mut f32,
            stream: i64,
        ) -> i32;
    }
}

enum ShardStorage {
    Copied { _slices: Vec<PinnedHostSlice<u8>> },
    Registered { _pages: RegisteredPages },
    Device { _buffers: Vec<Tensor> },
}

/// Page-locked or device-resident table shards; they must outlive every gather that reads them.
pub(crate) struct PinnedPleShards {
    _storage: ShardStorage,
    // Under tensor parallelism each rank holds every world_size-th shard and gathers zeros elsewhere.
    partial: Option<SumAllReduce>,
}

/// Which table shards this process holds; the rest get a null pointer so the gather writes zeros for them.
pub(crate) struct ShardHolding {
    held: Vec<usize>,
    partial: Option<SumAllReduce>,
}

impl ShardHolding {
    /// Every `world_size`-th shard from this rank, summed across ranks after each gather.
    pub(crate) fn for_rank(n_shards: usize, comm: &Arc<Comm>) -> Self {
        Self {
            held: (0..n_shards)
                .filter(|shard| shard % comm.world_size() == comm.rank())
                .collect(),
            partial: (comm.world_size() > 1).then(|| SumAllReduce::new(comm)),
        }
    }

    pub(crate) fn held(&self) -> &[usize] {
        &self.held
    }

    pub(crate) fn local_bytes(&self, shards: &[&[u8]]) -> usize {
        self.held.iter().map(|&i| shards[i].len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn subset(held: Vec<usize>) -> Self {
        Self {
            held,
            partial: None,
        }
    }
}

impl PinnedPleShards {
    /// Uploads this rank's shards directly into GPU HBM2 and returns their device pointers.
    pub(crate) fn new_device(
        shards: &[&[u8]],
        device: &Device,
        holding: ShardHolding,
    ) -> Result<(Self, Vec<i64>)> {
        let held = &holding.held;
        let mut buffers = Vec::with_capacity(held.len());
        let mut ptrs = vec![0i64; shards.len()];
        for &i in held {
            if shards[i].is_empty() {
                continue;
            }
            let buf = Tensor::from_slice(shards[i], shards[i].len(), device)?;
            ptrs[i] = dev_ptr(&buf)? as i64;
            buffers.push(buf);
        }
        Ok((
            Self {
                _storage: ShardStorage::Device { _buffers: buffers },
                partial: holding.partial,
            },
            ptrs,
        ))
    }

    /// Copies this rank's shards into host memory every device can address and returns the shard base
    /// pointers.
    pub(crate) fn new(
        shards: &[&[u8]],
        device: &Device,
        holding: ShardHolding,
    ) -> Result<(Self, Vec<i64>)> {
        let held = &holding.held;
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        let mut pinned = held
            .iter()
            .map(|&i| unsafe { context.alloc_pinned_with_flags::<u8>(shards[i].len(), flags) })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(candle_core::Error::wrap)?;
        super::load_pool::load_pool()?.install(|| {
            pinned
                .par_iter_mut()
                .zip(held.par_iter())
                .try_for_each(|(dst, &i)| -> Result<()> {
                    dst.as_mut_slice()
                        .map_err(candle_core::Error::wrap)?
                        .copy_from_slice(shards[i]);
                    Ok(())
                })
        })?;
        let mut ptrs = vec![0i64; shards.len()];
        for (&i, slice) in held.iter().zip(&pinned) {
            ptrs[i] = slice.as_ptr().map_err(candle_core::Error::wrap)? as i64;
        }
        Ok((
            Self {
                _storage: ShardStorage::Copied { _slices: pinned },
                partial: holding.partial,
            },
            ptrs,
        ))
    }

    /// Page-locks this rank's shards where they already live (a read-only file mapping kept alive by
    /// `owner`) and returns their device-visible pointers, so nothing is copied.
    pub(crate) fn register_in_place(
        shards: &[&[u8]],
        owner: Arc<dyn Any + Send + Sync>,
        device: &Device,
        holding: ShardHolding,
    ) -> Result<(Self, Vec<i64>)> {
        let held = &holding.held;
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut ranges = held
            .iter()
            .map(|&i| {
                let shard = shards[i];
                let start = shard.as_ptr() as usize;
                let end = start + shard.len();
                (
                    start / HOST_PAGE_BYTES * HOST_PAGE_BYTES,
                    end.div_ceil(HOST_PAGE_BYTES) * HOST_PAGE_BYTES,
                )
            })
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        // Neighbouring shards of one file share boundary pages, which may only be registered once; ranges
        // that merely touch can sit in different file mappings, and one registration cannot span two.
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start < last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let mut pages = RegisteredPages {
            context,
            bases: Vec::with_capacity(merged.len()),
            _owner: owner,
        };
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE
            | sys::CU_MEMHOSTREGISTER_DEVICEMAP
            | sys::CU_MEMHOSTREGISTER_READ_ONLY;
        // The loading workers fault the pages in; the locking stays on one thread, since concurrent registrations
        // left the GPU gathering the table about 5x slower (7 -> 33 ms per 3041-token prefill).
        let chunks = merged
            .iter()
            .flat_map(|&(start, end)| {
                (start..end)
                    .step_by(PREFAULT_CHUNK_BYTES)
                    .map(move |c| (c, (c + PREFAULT_CHUNK_BYTES).min(end)))
            })
            .collect::<Vec<_>>();
        super::load_pool::load_pool()?.install(|| {
            chunks.par_iter().for_each(|&(start, end)| {
                for page in (start..end).step_by(HOST_PAGE_BYTES) {
                    // Safety: inside this rank's shards, which `owner` keeps mapped.
                    unsafe { std::ptr::read_volatile(page as *const u8) };
                }
            })
        });
        for (start, end) in merged {
            // The driver also refuses once a process's locked total passes its budget, which is why each
            // tensor-parallel rank locks only its own shards.
            unsafe { sys::cuMemHostRegister_v2(start as *mut _, end - start, flags) }
                .result()
                .map_err(|e| {
                    candle_core::Error::Msg(format!(
                        "registering PLE pages {start:#x}+{:#x} failed: {e:?}; mappings: {}",
                        end - start,
                        mappings_overlapping(start, end)
                    ))
                })?;
            pages.bases.push(start);
        }
        let mut ptrs = vec![0i64; shards.len()];
        for &i in held {
            let mut ptr: sys::CUdeviceptr = 0;
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut ptr, shards[i].as_ptr() as *mut _, 0) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            ptrs[i] = ptr as i64;
        }
        Ok((
            Self {
                _storage: ShardStorage::Registered { _pages: pages },
                partial: holding.partial,
            },
            ptrs,
        ))
    }

    /// Sums the ranks' partial gathers when each rank holds only its slice of the shards.
    pub(crate) fn reduce(&self, gathered: Tensor) -> Result<Tensor> {
        match &self.partial {
            Some(all_reduce) => all_reduce.sum_all_reduce(&gathered),
            None => Ok(gathered),
        }
    }
}

/// The `/proc/self/maps` lines overlapping `[start, end)`, to show what a failed registration covered.
fn mappings_overlapping(start: usize, end: usize) -> String {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return "unavailable".to_string();
    };
    maps.lines()
        .filter(|line| {
            let Some((lo, hi)) = line
                .split_whitespace()
                .next()
                .and_then(|r| r.split_once('-'))
            else {
                return false;
            };
            match (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16)) {
                (Ok(lo), Ok(hi)) => lo < end && start < hi,
                _ => false,
            }
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

struct RegisteredPages {
    context: Arc<CudaContext>,
    bases: Vec<usize>,
    _owner: Arc<dyn Any + Send + Sync>,
}

impl Drop for RegisteredPages {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        for &base in &self.bases {
            // Nothing useful can be done if the driver refuses during teardown.
            let _ = unsafe { sys::cuMemHostUnregister(base as *mut _) };
        }
    }
}

/// `[tokens, heads * head_dim]` f16 rows, decoded from the pinned shards at `rows` (`[tokens, heads]` i64).
pub(crate) fn gather_fp8(
    rows: &Tensor,
    shard_ptrs: &Tensor,
    shard_starts: &Tensor,
    head_dim: usize,
    scale: f32,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let device = rows.device();
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((tokens, heads * head_dim), DType::F16, device)? };
    let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
    gather_fp8_into_on_stream(
        rows,
        shard_ptrs,
        shard_starts,
        head_dim,
        scale,
        &out,
        stream,
    )?;
    Ok(out)
}

pub(crate) fn gather_fp8_into_on_stream(
    rows: &Tensor,
    shard_ptrs: &Tensor,
    shard_starts: &Tensor,
    head_dim: usize,
    scale: f32,
    out: &Tensor,
    stream: i64,
) -> Result<()> {
    let (tokens, heads) = rows.dims2()?;
    mistralrs_quant::v100_retain_capture_tensors([rows, shard_ptrs, shard_starts, out])?;
    let status = unsafe {
        ffi::mistralrs_v100_ple_gather_fp8(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(shard_ptrs)? as *const u64,
            dev_ptr(shard_starts)? as *const i64,
            shard_ptrs.dim(0)? as i32,
            head_dim as i32,
            scale,
            dev_ptr(out)? as *mut _,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 FP8 PLE gather failed with CUDA status {status}");
    }
    Ok(())
}

/// What a GGUF n-gram table's 4-bit codes stand for; the discriminants are the kernel's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum Q4Codebook {
    /// ggml's non-uniform IQ4_NL values.
    Iq4Nl = 0,
    /// `code - 8`.
    Q4_0 = 1,
}

/// `[tokens, heads * head_dim]` f32 rows decoded from the pinned GGUF blocks at `rows` (`[tokens, heads]` i64), with
/// the host decoder's arithmetic, so a later cast rounds them exactly as the host gather would.
pub(crate) fn gather_q4(
    rows: &Tensor,
    shard_ptrs: &Tensor,
    shard_starts: &Tensor,
    head_dim: usize,
    codebook: Q4Codebook,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let device = rows.device();
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((tokens, heads * head_dim), DType::F32, device)? };
    mistralrs_quant::v100_retain_capture_tensors([rows, shard_ptrs, shard_starts, &out])?;
    let status = unsafe {
        ffi::mistralrs_v100_ple_gather_q4(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(shard_ptrs)? as *const u64,
            dev_ptr(shard_starts)? as *const i64,
            shard_ptrs.dim(0)? as i32,
            head_dim as i32,
            codebook as i32,
            dev_ptr(&out)? as *mut f32,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 GGUF PLE gather failed with CUDA status {status}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use float8::F8E4M3;
    use std::io::Write;

    const HEAD_DIM: usize = 160;
    const HEAD_DIM_128: usize = 128;
    const SHARD_ROWS: [usize; 3] = [7, 5, 9];
    const SCALE: f32 = 0.75;
    const NON_DYADIC_SCALE: f32 = 0.00183924;
    // Shards start mid-page and off word alignment in the file, so neighbours share boundary pages and the
    // gather takes its byte path, as with real checkpoints.
    const FILE_HEADER_BYTES: usize = 101;

    // Every byte value appears, including subnormals, both signs and the NaN codes.
    fn shards_with_dim(head_dim: usize) -> Vec<Vec<u8>> {
        SHARD_ROWS
            .iter()
            .scan(0usize, |next, &rows| {
                let shard = (0..rows * head_dim)
                    .map(|i| ((*next + i) * 37 % 256) as u8)
                    .collect::<Vec<u8>>();
                *next += rows * head_dim;
                Some(shard)
            })
            .collect()
    }

    fn shards() -> Vec<Vec<u8>> {
        shards_with_dim(HEAD_DIM)
    }

    fn shard_of(row: usize) -> usize {
        let mut end = 0;
        SHARD_ROWS
            .iter()
            .position(|&rows| {
                end += rows;
                row < end
            })
            .expect("row inside the table")
    }

    // Rows of shards outside `held` must gather as zeros.
    fn check_gather_with(
        ptrs: Vec<i64>,
        shards: &[Vec<u8>],
        device: &Device,
        held: &[usize],
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let starts = SHARD_ROWS
            .iter()
            .scan(0i64, |next, &rows| {
                let start = *next;
                *next += rows as i64;
                Some(start)
            })
            .collect::<Vec<_>>();
        let n = ptrs.len();
        let shard_ptrs = Tensor::from_vec(ptrs, n, device)?;
        let shard_starts = Tensor::from_vec(starts, n, device)?;
        let total_rows = SHARD_ROWS.iter().sum::<usize>() as i64;
        let wanted = vec![0i64, 6, 7, 11, 12, total_rows - 1];
        let rows = Tensor::from_vec(wanted.clone(), (2, 3), device)?;
        let got = gather_fp8(&rows, &shard_ptrs, &shard_starts, head_dim, scale)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let flat = shards.concat();
        for (lookup, &row) in wanted.iter().enumerate() {
            for d in 0..head_dim {
                let byte = flat[row as usize * head_dim + d];
                let want = if held.contains(&shard_of(row as usize)) {
                    half::f16::from_f32(F8E4M3::from_bits(byte).to_f32() * scale).to_f32()
                } else {
                    0.0
                };
                let got = got[lookup * head_dim + d];
                assert!(
                    got == want || (got.is_nan() && want.is_nan()),
                    "head_dim {head_dim} scale {scale} row {row} dim {d} byte {byte:#04x}: got {got}, want {want}"
                );
            }
        }
        Ok(())
    }

    fn check_gather(
        ptrs: Vec<i64>,
        shards: &[Vec<u8>],
        device: &Device,
        held: &[usize],
    ) -> Result<()> {
        check_gather_with(ptrs, shards, device, held, HEAD_DIM, SCALE)
    }

    #[test]
    fn ple_resident_mode_policy_handles_qwen4_and_qwen38_budgets() {
        const GIB: usize = 1 << 30;
        assert_eq!(PleResidentMode::parse(None), PleResidentMode::Auto);
        assert_eq!(PleResidentMode::parse(Some("auto")), PleResidentMode::Auto);
        assert_eq!(PleResidentMode::parse(Some("1")), PleResidentMode::Force);
        assert_eq!(PleResidentMode::parse(Some("true")), PleResidentMode::Force);
        assert_eq!(PleResidentMode::parse(Some("0")), PleResidentMode::Off);
        assert_eq!(PleResidentMode::parse(Some("off")), PleResidentMode::Off);

        // Qwen4-35B-A3B TP4 (~4.77 GiB local) and HTP8 (~2.38 GiB local) fit with >= 12 GiB headroom.
        assert!(PleResidentMode::Auto.should_upload_to_vram(5 * GIB, 21 * GIB));
        assert!(PleResidentMode::Auto.should_upload_to_vram(3 * GIB, 24 * GIB));
        assert!(!PleResidentMode::Off.should_upload_to_vram(3 * GIB, 24 * GIB));

        // Qwen3.8-Flash-Next TP4 (~11.9 GiB local) with ~14 GiB free stays on host-pinned UVA in auto.
        assert!(!PleResidentMode::Auto.should_upload_to_vram(12 * GIB, 14 * GIB));
        assert!(!PleResidentMode::Force.should_upload_to_vram(12 * GIB, 14 * GIB));
        assert!(PleResidentMode::Force.should_upload_to_vram(12 * GIB, 16 * GIB));
    }

    #[test]
    fn device_resident_gather_128_matches_host_decode() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let shards = shards_with_dim(HEAD_DIM_128);
        let views = shards.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let all = (0..shards.len()).collect::<Vec<_>>();
        for scale in [SCALE, NON_DYADIC_SCALE] {
            let (_dev_all, ptrs) =
                PinnedPleShards::new_device(&views, &device, ShardHolding::subset(all.clone()))?;
            check_gather_with(ptrs, &shards, &device, &all, HEAD_DIM_128, scale)?;
            let (_dev_part, ptrs) =
                PinnedPleShards::new_device(&views, &device, ShardHolding::subset(vec![1]))?;
            check_gather_with(ptrs, &shards, &device, &[1], HEAD_DIM_128, scale)?;
        }
        Ok(())
    }

    #[test]
    fn pinned_gather_matches_host_decode() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let shards = shards();
        let views = shards.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let all = (0..shards.len()).collect::<Vec<_>>();
        let (_pinned, ptrs) =
            PinnedPleShards::new(&views, &device, ShardHolding::subset(all.clone()))?;
        check_gather(ptrs, &shards, &device, &all)?;
        // A tensor-parallel rank holding only shard 1 contributes zeros for the rest.
        let (_pinned, ptrs) = PinnedPleShards::new(&views, &device, ShardHolding::subset(vec![1]))?;
        check_gather(ptrs, &shards, &device, &[1])?;

        let shards128 = shards_with_dim(HEAD_DIM_128);
        let views128 = shards128.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let (_pinned, ptrs) =
            PinnedPleShards::new(&views128, &device, ShardHolding::subset(all.clone()))?;
        check_gather_with(
            ptrs,
            &shards128,
            &device,
            &all,
            HEAD_DIM_128,
            NON_DYADIC_SCALE,
        )
    }

    struct ReadOnlyMap {
        ptr: *mut libc::c_void,
        len: usize,
    }

    unsafe impl Send for ReadOnlyMap {}
    unsafe impl Sync for ReadOnlyMap {}

    impl Drop for ReadOnlyMap {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.ptr, self.len) };
        }
    }

    #[test]
    fn registered_file_gather_matches_host_decode() -> Result<()> {
        use std::os::fd::AsRawFd;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        for head_dim in [HEAD_DIM, HEAD_DIM_128] {
            let shards = shards_with_dim(head_dim);
            let mut file = tempfile::tempfile()?;
            file.write_all(&[0u8; FILE_HEADER_BYTES])?;
            for shard in &shards {
                file.write_all(shard)?;
            }
            let len = FILE_HEADER_BYTES + shards.iter().map(Vec::len).sum::<usize>();
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED);
            let map = Arc::new(ReadOnlyMap { ptr, len });
            let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            let mut offset = FILE_HEADER_BYTES;
            let views = shards
                .iter()
                .map(|shard| {
                    let view = &bytes[offset..offset + shard.len()];
                    offset += shard.len();
                    view
                })
                .collect::<Vec<_>>();
            let all = (0..shards.len()).collect::<Vec<_>>();
            let (_registered, ptrs) = PinnedPleShards::register_in_place(
                &views,
                map.clone(),
                &device,
                ShardHolding::subset(all.clone()),
            )?;
            check_gather_with(ptrs, &shards, &device, &all, head_dim, SCALE)?;
        }
        Ok(())
    }
}
