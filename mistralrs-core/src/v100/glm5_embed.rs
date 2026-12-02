//! GLM-5.3 token embedding table in pinned host memory that the device gathers rows from over UVA, so the 1.27 GB table
//! takes no device memory on any tensor-parallel rank; and the greedy head that turns the last stage's streams into token
//! ids on the device. The device code is `src/cuda/v100/glm5_embed.cu`.
//!
//! A prefill pass whose ids stay on the host skips the mapped read: the host collects its rows into pinned staging and a
//! stream of its own uploads them while the compute stream still runs the pass before.

use std::{
    sync::{
        atomic::{fence, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use candle_core::{
    cuda_backend::cudarc::driver::{result, sys, CudaContext},
    DType, Device, Result, Tensor,
};

use crate::{
    cuda::qwen4_exp::dev_ptr,
    models::glm5_next::{
        pass_route::{embed_route, EmbedRoute, PassKind, STAGED_MAX_ROWS},
        tuning::{glm5_next_tuning, EmbedGather},
    },
};

const VEC_HALVES: usize = 8;
const WAIT_EVENT_DEFAULT: sys::CUevent_wait_flags = sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT;
// Streams the head collapses into one row; the kernel is specialised for the model's mHC expansion rate.
const HEAD_STREAMS: usize = 4;
const NORM_THREADS: usize = 256;
// Each rank's best (value, index) of a row is one 64-bit key, kept as two u32 words so it travels as a u32 tensor.
const KEY_WORDS: usize = 2;
const CELL_WAIT_TIMEOUT: Duration = Duration::from_secs(60);
// Polls of the ready flag between two looks at the stream, which surface a failed step instead of spinning on it.
const CELL_SPINS_PER_STREAM_CHECK: u32 = 4096;

mod ffi {
    extern "C" {
        pub(super) fn mistralrs_v100_glm5_embed_gather(
            table: u64,
            ids: u64,
            out: u64,
            rows: i32,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_head_norm(
            h: u64,
            norm_w: u64,
            out: u64,
            rows: i32,
            hidden: i32,
            eps: f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_head_argmax(
            logits: u64,
            keys: u64,
            rows: i32,
            cols: i32,
            index_base: u32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_head_combine(
            keys: u64,
            tokens: u64,
            cell: u64,
            rows: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_head_cell_ready() -> u32;
        pub(super) fn mistralrs_v100_glm5_head_cell_flag_words() -> i32;
        pub(super) fn mistralrs_v100_glm5_head_max_rows() -> i32;
    }
}

fn stream_of(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("glm5 {what} failed with status {status}");
    }
    Ok(())
}

/// The rows of one prefill pass on their way to the device beside the compute stream: collected into pinned memory,
/// uploaded on a stream of their own into a device buffer, which the pass then copies out of.
struct Staging {
    host: *mut u8,
    device: sys::CUdeviceptr,
    upload: sys::CUstream,
    // Recorded on the upload stream behind each copy in; once it has passed the pinned rows may be overwritten.
    uploaded: sys::CUevent,
    // Recorded on the compute stream behind each copy out; once it has passed the device rows may be overwritten.
    consumed: sys::CUevent,
    row_bytes: usize,
    // One pass at a time fills the buffers and queues its copies.
    turn: Mutex<()>,
    context: Arc<CudaContext>,
}

impl Staging {
    fn new(context: &Arc<CudaContext>, row_bytes: usize) -> Result<Self> {
        let bytes = STAGED_MAX_ROWS * row_bytes;
        let mut host = std::ptr::null_mut();
        let mut device: sys::CUdeviceptr = 0;
        // Safety: fresh allocations of `bytes` each, owned by the returned value. The device buffer is not from the
        // stream-ordered pool, whose blocks may only be written in the order of the stream that allocated them.
        unsafe {
            sys::cuMemHostAlloc(&mut host, bytes, 0)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemAlloc_v2(&mut device, bytes)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        let event = || {
            result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                .map_err(candle_core::Error::wrap)
        };
        Ok(Self {
            host: host.cast(),
            device,
            // A raw stream: one made through the context would switch every tensor of the device to event tracking.
            upload: result::stream::create(result::stream::StreamKind::NonBlocking)
                .map_err(candle_core::Error::wrap)?,
            uploaded: event()?,
            consumed: event()?,
            row_bytes,
            turn: Mutex::new(()),
            context: context.clone(),
        })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_err() {
            return;
        }
        // Safety: a plain query of a stream this value owns.
        if unsafe { sys::cuStreamQuery(self.upload) } != sys::CUresult::CUDA_SUCCESS {
            // an upload still queued reads and writes the buffers, so they outlive it
            return;
        }
        // Safety: all made in `new` and released once; nothing useful can be done if the driver refuses.
        unsafe {
            let _ = result::event::destroy(self.uploaded);
            let _ = result::event::destroy(self.consumed);
            let _ = result::stream::destroy(self.upload);
            let _ = sys::cuMemFree_v2(self.device);
            let _ = sys::cuMemFreeHost(self.host.cast());
        }
    }
}

// The table and the staging rows the loading workers copy between: each worker writes rows of its own.
struct RowCopy {
    table: *const u8,
    staging: *mut u8,
    row_bytes: usize,
}

// Safety: the table is only read and no two rows of the staging overlap.
unsafe impl Send for RowCopy {}
unsafe impl Sync for RowCopy {}

impl RowCopy {
    // Safety: `id` is a row of the table and `row` a row of the staging.
    unsafe fn copy(&self, row: usize, id: u32) {
        std::ptr::copy_nonoverlapping(
            self.table.add(id as usize * self.row_bytes),
            self.staging.add(row * self.row_bytes),
            self.row_bytes,
        );
    }
}

/// An f16 `[vocab, hidden]` table in page-locked host memory mapped into the device's address space.
pub struct HostEmbedding {
    host: *mut std::ffi::c_void,
    device: u64,
    vocab: usize,
    hidden: usize,
    context: Arc<CudaContext>,
    // The device the rows are gathered to.
    home: Device,
    gather: EmbedGather,
    staging: Option<Staging>,
}

// Safety: the mapping is read-only after construction and freed once, on drop, with its context bound; the staging
// buffers are used by one pass at a time.
unsafe impl Send for HostEmbedding {}
unsafe impl Sync for HostEmbedding {}

impl Drop for HostEmbedding {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Safety: allocated by cuMemHostAlloc in `from_device_with` and not freed elsewhere.
        let _ = unsafe { sys::cuMemFreeHost(self.host) };
    }
}

impl HostEmbedding {
    /// [`Self::from_device_with`] under the gather switch declared for the process.
    pub fn from_device(table: &Tensor) -> Result<Self> {
        Self::from_device_with(table, glm5_next_tuning().embed)
    }

    /// Copies a contiguous f16 `[vocab, hidden]` device table into mapped host memory. `gather` says whether prefill
    /// passes may read it through host staging, which takes one pass of rows in pinned and in device memory.
    pub fn from_device_with(table: &Tensor, gather: EmbedGather) -> Result<Self> {
        let (vocab, hidden) = table.dims2()?;
        if table.dtype() != DType::F16
            || !table.is_contiguous()
            || !hidden.is_multiple_of(VEC_HALVES)
        {
            candle_core::bail!(
                "glm5 host embedding takes a contiguous f16 table with rows of a multiple of {VEC_HALVES}, got {:?} {:?}",
                table.dtype(),
                table.dims()
            );
        }
        let context = table
            .device()
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let bytes = vocab * hidden * DType::F16.size_in_bytes();
        let mut host = std::ptr::null_mut();
        // Safety: a fresh allocation of `bytes`, owned by the returned value.
        unsafe { sys::cuMemHostAlloc(&mut host, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        let staging = match gather {
            EmbedGather::Staged => {
                Some(Staging::new(&context, hidden * DType::F16.size_in_bytes())?)
            }
            EmbedGather::Mapped => None,
        };
        let mut this = Self {
            host,
            device: 0,
            vocab,
            hidden,
            context,
            home: table.device().clone(),
            gather,
            staging,
        };
        table.device().synchronize()?;
        // Safety: `host` holds `bytes` and the source tensor is a contiguous device buffer of the same size.
        unsafe { sys::cuMemcpyDtoH_v2(this.host, dev_ptr(table)?, bytes) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        let mut device: sys::CUdeviceptr = 0;
        // Safety: `host` is a mapped allocation of this context.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, this.host, 0) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        this.device = device;
        Ok(this)
    }

    /// Where a pass of `rows` rows should build its ids: on the host for the staged read, on the device otherwise.
    pub fn route(&self, kind: PassKind, rows: usize) -> EmbedRoute {
        embed_route(self.gather, kind, rows)
    }

    /// The rows of u32 `ids` of any shape: f16 `[..ids, hidden]` on the device. Ids on the device are read through the
    /// mapped table, ids on the host through the staging when there is one; both give the same bits.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        if ids.dtype() != DType::U32 {
            candle_core::bail!("glm5 host embedding takes u32 ids, got {:?}", ids.dtype());
        }
        let mut dims = ids.dims().to_vec();
        dims.push(self.hidden);
        if !ids.device().is_cpu() {
            return self.mapped(&ids.contiguous()?)?.reshape(dims);
        }
        match &self.staging {
            Some(staging) if (1..=STAGED_MAX_ROWS).contains(&ids.elem_count()) => {
                let host_ids = ids.flatten_all()?.to_vec1::<u32>()?;
                self.staged(staging, &host_ids)?.reshape(dims)
            }
            _ => self
                .mapped(&ids.to_device(&self.home)?.contiguous()?)?
                .reshape(dims),
        }
    }

    // `[rows, hidden]` read by a device kernel from the mapped table; `ids` is contiguous on the device.
    fn mapped(&self, ids: &Tensor) -> Result<Tensor> {
        let rows = ids.elem_count();
        // Safety: the kernel writes every element of every row.
        let out = unsafe { Tensor::empty((rows, self.hidden), DType::F16, ids.device())? };
        let status = unsafe {
            ffi::mistralrs_v100_glm5_embed_gather(
                self.device,
                dev_ptr(ids)?,
                dev_ptr(&out)?,
                i32::try_from(rows).map_err(candle_core::Error::wrap)?,
                i32::try_from(self.hidden).map_err(candle_core::Error::wrap)?,
                stream_of(ids.device())?,
            )
        };
        check(status, "host embedding gather")?;
        Ok(out)
    }

    // `[rows, hidden]` collected on the host and uploaded beside the compute stream. The host usually queues a prefill
    // pass while the device still runs the one before, so the upload is over when the compute stream gets here.
    fn staged(&self, staging: &Staging, ids: &[u32]) -> Result<Tensor> {
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.vocab) {
            candle_core::bail!(
                "glm5 token id {id} is outside the {} rows of the embedding table",
                self.vocab
            );
        }
        let _turn = staging
            .turn
            .lock()
            .expect("the embedding staging lock is never poisoned");
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        // Safety: an event this value owns. The last upload still reads the pinned rows until it has passed.
        unsafe { result::event::synchronize(staging.uploaded) }
            .map_err(candle_core::Error::wrap)?;
        let rows = RowCopy {
            table: self.host.cast::<u8>(),
            staging: staging.host,
            row_bytes: staging.row_bytes,
        };
        // Direct host gather avoids spawning and joining CUDA-bound load_pool threads on every prefill chunk.
        for (row, &id) in ids.iter().enumerate() {
            unsafe { rows.copy(row, id) };
        }
        let bytes = ids.len() * staging.row_bytes;
        // Safety: the copy below writes every element once the upload has run.
        let out = unsafe { Tensor::empty((ids.len(), self.hidden), DType::F16, &self.home)? };
        let compute = self.home.as_cuda_device()?.cuda_stream().cu_stream();
        // Safety: the upload overwrites the device rows only behind the last copy out of them, the copy out reads them
        // only behind this upload, and both buffers hold `bytes`.
        unsafe {
            result::stream::wait_event(staging.upload, staging.consumed, WAIT_EVENT_DEFAULT)
                .map_err(candle_core::Error::wrap)?;
            sys::cuMemcpyHtoDAsync_v2(
                staging.device,
                staging.host.cast_const().cast(),
                bytes,
                staging.upload,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            result::event::record(staging.uploaded, staging.upload)
                .map_err(candle_core::Error::wrap)?;
            result::stream::wait_event(compute, staging.uploaded, WAIT_EVENT_DEFAULT)
                .map_err(candle_core::Error::wrap)?;
            result::memcpy_dtod_async(dev_ptr(&out)?, staging.device, bytes, compute)
                .map_err(candle_core::Error::wrap)?;
            result::event::record(staging.consumed, compute).map_err(candle_core::Error::wrap)?;
        }
        Ok(out)
    }
}

/// True when `head_norm` instantiates a kernel for `hidden`.
pub fn supports_head_norm(hidden: usize) -> bool {
    hidden.is_multiple_of(NORM_THREADS) && matches!(hidden / NORM_THREADS, 8 | 16 | 24 | 32)
}

/// Final norm of the head: the mean of the mHC streams, RMS-normalised with `norm_weight`, as f16 `[rows, hidden]`.
/// `streams` is f32 `[rows, 4, hidden]`. Bit-identical to the generic mean + norm followed by a cast to f16.
pub fn head_norm(streams: &Tensor, norm_weight: &Tensor, eps: f64) -> Result<Tensor> {
    let (rows, n, hidden) = streams.dims3()?;
    if n != HEAD_STREAMS
        || streams.dtype() != DType::F32
        || norm_weight.dtype() != DType::F32
        || norm_weight.elem_count() != hidden
        || !streams.is_contiguous()
        || !norm_weight.is_contiguous()
    {
        candle_core::bail!(
            "glm5 head norm takes contiguous f32 streams [rows, {HEAD_STREAMS}, hidden] and an f32 weight, got {:?} {:?} and {:?}",
            streams.dtype(),
            streams.dims(),
            norm_weight.dims()
        );
    }
    // Safety: the kernel writes every element of every row.
    let out = unsafe { Tensor::empty((rows, hidden), DType::F16, streams.device())? };
    let status = unsafe {
        ffi::mistralrs_v100_glm5_head_norm(
            dev_ptr(streams)?,
            dev_ptr(norm_weight)?,
            dev_ptr(&out)?,
            i32::try_from(rows).map_err(candle_core::Error::wrap)?,
            i32::try_from(hidden).map_err(candle_core::Error::wrap)?,
            eps as f32,
            stream_of(streams.device())?,
        )
    };
    check(status, "head norm")?;
    Ok(out)
}

/// Each row's best logit of an f16 `[rows, cols]` shard as a u32 `[rows, 2]` key, where the shard's first column has
/// vocabulary index `index_base`. Keys order by value and then by lower index; NaN loses to every number.
pub fn shard_argmax(logits: &Tensor, index_base: usize) -> Result<Tensor> {
    let (rows, cols) = logits.dims2()?;
    if logits.dtype() != DType::F16 || !logits.is_contiguous() {
        candle_core::bail!(
            "glm5 shard argmax takes contiguous f16 logits, got {:?} {:?}",
            logits.dtype(),
            logits.dims()
        );
    }
    // Safety: the kernel writes every key.
    let keys = unsafe { Tensor::empty((rows, KEY_WORDS), DType::U32, logits.device())? };
    let status = unsafe {
        ffi::mistralrs_v100_glm5_head_argmax(
            dev_ptr(logits)?,
            dev_ptr(&keys)?,
            i32::try_from(rows).map_err(candle_core::Error::wrap)?,
            i32::try_from(cols).map_err(candle_core::Error::wrap)?,
            u32::try_from(index_base).map_err(candle_core::Error::wrap)?,
            stream_of(logits.device())?,
        )
    };
    check(status, "shard argmax")?;
    Ok(keys)
}

/// The token ids of `rows` rows from the keys of `world` ranks, u32 `[world * rows, 2]` in rank order. With a cell, the ids
/// are also stored to its pinned host memory and its flag is raised after them.
pub fn combine_tokens(keys: &Tensor, world: usize, cell: Option<&HostTokenCell>) -> Result<Tensor> {
    let (total, words) = keys.dims2()?;
    if keys.dtype() != DType::U32
        || !keys.is_contiguous()
        || words != KEY_WORDS
        || world == 0
        || total % world != 0
    {
        candle_core::bail!(
            "glm5 token combine takes contiguous u32 keys [{world} * rows, {KEY_WORDS}], got {:?} {:?}",
            keys.dtype(),
            keys.dims()
        );
    }
    let rows = total / world;
    if let Some(cell) = cell {
        if rows > cell.rows {
            candle_core::bail!(
                "glm5 token cell holds {} rows, a step has {rows}",
                cell.rows
            );
        }
    }
    // Safety: the kernel writes every id.
    let tokens = unsafe { Tensor::empty(rows, DType::U32, keys.device())? };
    let status = unsafe {
        ffi::mistralrs_v100_glm5_head_combine(
            dev_ptr(keys)?,
            dev_ptr(&tokens)?,
            cell.map_or(0, |c| c.device),
            i32::try_from(rows).map_err(candle_core::Error::wrap)?,
            i32::try_from(world).map_err(candle_core::Error::wrap)?,
            stream_of(keys.device())?,
        )
    };
    check(status, "token combine")?;
    Ok(tokens)
}

/// Pinned host words a kernel stores a step's token ids to, so the host can poll them instead of copying them back and
/// synchronizing. One flag word, then the ids; the host lowers the flag before it launches the step.
pub struct HostTokenCell {
    host: *mut u32,
    device: u64,
    rows: usize,
    flag_words: usize,
    ready: u32,
    context: Arc<CudaContext>,
}

// Safety: the mapping lives until drop; the device writes it and the host reads it through volatile accesses.
unsafe impl Send for HostTokenCell {}
unsafe impl Sync for HostTokenCell {}

impl std::fmt::Debug for HostTokenCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostTokenCell")
            .field("rows", &self.rows)
            .finish()
    }
}

impl Drop for HostTokenCell {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Safety: allocated by cuMemHostAlloc in `new` and not freed elsewhere.
        let _ = unsafe { sys::cuMemFreeHost(self.host.cast()) };
    }
}

impl HostTokenCell {
    /// Most rows of one step a cell holds.
    pub fn max_rows() -> usize {
        unsafe { ffi::mistralrs_v100_glm5_head_max_rows() as usize }
    }

    pub fn new(device: &Device) -> Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let rows = Self::max_rows();
        let flag_words = unsafe { ffi::mistralrs_v100_glm5_head_cell_flag_words() as usize };
        let bytes = (flag_words + rows) * size_of::<u32>();
        let mut host = std::ptr::null_mut();
        // Safety: a fresh allocation of `bytes`, owned by the returned value.
        unsafe { sys::cuMemHostAlloc(&mut host, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        // Safety: `host` holds `bytes`.
        unsafe { std::ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
        let mut this = Self {
            host: host.cast(),
            device: 0,
            rows,
            flag_words,
            ready: unsafe { ffi::mistralrs_v100_glm5_head_cell_ready() },
            context,
        };
        let mut device_ptr: sys::CUdeviceptr = 0;
        // Safety: `host` is a mapped allocation of this context.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device_ptr, host, 0) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        this.device = device_ptr;
        Ok(this)
    }

    /// Lowers the flag; call before launching the step whose ids [`Self::wait`] returns.
    pub fn arm(&self) {
        // Safety: the flag word is inside the allocation.
        unsafe { std::ptr::write_volatile(self.host, 0) };
        fence(Ordering::SeqCst);
    }

    /// Spins until the step armed last has stored `rows` ids, then returns them.
    pub fn wait(&self, rows: usize, device: &Device) -> Result<Vec<u32>> {
        if rows > self.rows {
            candle_core::bail!("glm5 token cell holds {} rows, asked for {rows}", self.rows);
        }
        let stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        let begin = Instant::now();
        let mut spins = 0u32;
        loop {
            // Safety: the flag word is inside the allocation.
            if unsafe { std::ptr::read_volatile(self.host) } == self.ready {
                break;
            }
            std::hint::spin_loop();
            spins += 1;
            if spins == CELL_SPINS_PER_STREAM_CHECK {
                spins = 0;
                // Safety: a plain query of the stream this cell's step runs on.
                match unsafe { sys::cuStreamQuery(stream) } {
                    sys::CUresult::CUDA_ERROR_NOT_READY => {}
                    sys::CUresult::CUDA_SUCCESS => {
                        // the flag store may land just after the stream drained
                        if unsafe { std::ptr::read_volatile(self.host) } == self.ready {
                            break;
                        }
                        candle_core::bail!("glm5 token step finished without raising its flag");
                    }
                    err => candle_core::bail!("glm5 token step failed: {err:?}"),
                }
                if begin.elapsed() > CELL_WAIT_TIMEOUT {
                    candle_core::bail!(
                        "glm5 token step did not finish within {CELL_WAIT_TIMEOUT:?}"
                    );
                }
            }
        }
        fence(Ordering::Acquire);
        // Safety: the ids follow the flag words inside the allocation.
        Ok((0..rows)
            .map(|row| unsafe { std::ptr::read_volatile(self.host.add(self.flag_words + row)) })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, IndexOp};

    use super::*;

    const VOCAB_SHARD: usize = 38_720;
    const WORLD: usize = 4;
    const HIDDEN: usize = 4096;
    const NORM_EPS: f64 = 1e-5;

    fn gpu() -> Result<Device> {
        Device::new_cuda(0)
    }

    // Lowest index of the largest value; NaN never wins and an all-NaN row answers 0.
    fn reference_argmax(row: &[f32]) -> u32 {
        let mut best: Option<(f32, usize)> = None;
        for (i, &v) in row.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if best.is_none_or(|(b, _)| v > b) {
                best = Some((v, i));
            }
        }
        best.map_or(0, |(_, i)| i as u32)
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 40.0
    }

    fn logits_of(rows: &[Vec<f32>], dev: &Device) -> Result<Tensor> {
        let cols = rows[0].len();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::from_vec(flat, (rows.len(), cols), dev)?.to_dtype(DType::F16)
    }

    fn f16_rounded(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
        rows.iter()
            .map(|r| r.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect())
            .collect()
    }

    fn device_tokens(logits: &Tensor) -> Result<Vec<u32>> {
        let keys = shard_argmax(logits, 0)?;
        combine_tokens(&keys, 1, None)?.to_vec1::<u32>()
    }

    #[test]
    fn host_rows_match_device_rows() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let table = Tensor::randn(0f32, 1f32, (37, 64), &dev)?.to_dtype(DType::F16)?;
        let host = HostEmbedding::from_device(&table)?;
        let ids = Tensor::new(&[[3u32, 0, 36], [36, 5, 3]], &dev)?;
        let got = host.forward(&ids)?;
        assert_eq!(got.dims(), &[2, 3, 64]);
        let want = table
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((2, 3, 64))?;
        let diff = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        assert_eq!(host.forward(&ids.i(0)?)?.dims(), &[3, 64]);
        Ok(())
    }

    const STAGED_VOCAB: usize = 5003;
    const STAGED_HIDDEN: usize = 256;
    // Passes queued back to back, so that each upload waits for the copy out before it.
    const STAGED_PASSES: usize = 6;

    fn staged_ids(seed: &mut u64, rows: usize) -> Vec<u32> {
        (0..rows)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 33) % STAGED_VOCAB as u64) as u32
            })
            .collect()
    }

    fn bits(t: &Tensor) -> Result<Vec<u16>> {
        Ok(t.flatten_all()?
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(half::f16::to_bits)
            .collect())
    }

    #[test]
    fn staged_rows_are_bit_identical_to_mapped_rows() -> Result<()> {
        const STAGED_TEST_MID_ROWS: usize = 256;
        let dev = gpu()?;
        let table =
            Tensor::randn(0f32, 1f32, (STAGED_VOCAB, STAGED_HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let staged = HostEmbedding::from_device_with(&table, EmbedGather::Staged)?;
        let mapped = HostEmbedding::from_device_with(&table, EmbedGather::Mapped)?;
        let mut seed = 17u64;
        for (batch, tokens) in [
            (1, 1),
            (1, 7),
            (4, 63),
            (1, STAGED_TEST_MID_ROWS),
            (4, 256),
            (1, 2048),
            (4, 1024),
        ] {
            let rows = batch * tokens;
            let ids = staged_ids(&mut seed, rows);
            let on_host = Tensor::from_vec(ids.clone(), (batch, tokens), &Device::Cpu)?;
            let on_device = Tensor::from_vec(ids, (batch, tokens), &dev)?;
            let want = bits(&mapped.forward(&on_device)?)?;
            let got = staged.forward(&on_host)?;
            assert_eq!(got.dims(), &[batch, tokens, STAGED_HIDDEN]);
            assert!(got.device().is_cuda());
            assert_eq!(bits(&got)?, want, "{batch} x {tokens} staged");
            assert_eq!(
                bits(&staged.forward(&on_device)?)?,
                want,
                "{batch} x {tokens} device ids"
            );
            assert_eq!(
                bits(&mapped.forward(&on_host)?)?,
                want,
                "{batch} x {tokens} host ids without staging"
            );
        }
        Ok(())
    }

    #[test]
    fn staged_passes_queued_back_to_back_keep_their_own_rows() -> Result<()> {
        let dev = gpu()?;
        let table =
            Tensor::randn(0f32, 1f32, (STAGED_VOCAB, STAGED_HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let staged = HostEmbedding::from_device_with(&table, EmbedGather::Staged)?;
        let mut seed = 29u64;
        let passes: Vec<Vec<u32>> = (0..STAGED_PASSES)
            .map(|pass| staged_ids(&mut seed, STAGED_MAX_ROWS >> (pass % 3)))
            .collect();
        // No host read between the passes: the device is still copying one out when the next is collected.
        let got = passes
            .iter()
            .map(|ids| staged.forward(&Tensor::from_vec(ids.clone(), ids.len(), &Device::Cpu)?))
            .collect::<Result<Vec<_>>>()?;
        for (pass, (ids, got)) in passes.iter().zip(&got).enumerate() {
            let on_device = Tensor::from_vec(ids.clone(), ids.len(), &dev)?;
            let want = table.index_select(&on_device, 0)?;
            assert_eq!(bits(got)?, bits(&want)?, "pass {pass}");
        }
        Ok(())
    }

    #[test]
    fn staging_rejects_ids_outside_the_table_and_routes_by_the_switch() -> Result<()> {
        let dev = gpu()?;
        let table = Tensor::randn(0f32, 1f32, (37, 64), &dev)?.to_dtype(DType::F16)?;
        let staged = HostEmbedding::from_device_with(&table, EmbedGather::Staged)?;
        let bad = Tensor::new(&[3u32, 37], &Device::Cpu)?;
        assert!(staged.forward(&bad).is_err());
        assert_eq!(
            staged.route(PassKind::Prefill, STAGED_MAX_ROWS),
            EmbedRoute::Staged
        );
        assert_eq!(staged.route(PassKind::Decode, 1), EmbedRoute::Mapped);
        let mapped = HostEmbedding::from_device_with(&table, EmbedGather::Mapped)?;
        assert_eq!(
            mapped.route(PassKind::Prefill, STAGED_MAX_ROWS),
            EmbedRoute::Mapped
        );
        Ok(())
    }

    #[test]
    fn shard_argmax_matches_the_reference_for_every_row_count() -> Result<()> {
        let dev = gpu()?;
        let mut seed = 7u64;
        for rows in 1..=8 {
            let data: Vec<Vec<f32>> = (0..rows)
                .map(|_| (0..VOCAB_SHARD).map(|_| lcg(&mut seed)).collect())
                .collect();
            let data = f16_rounded(&data);
            let got = device_tokens(&logits_of(&data, &dev)?)?;
            let want: Vec<u32> = data.iter().map(|r| reference_argmax(r)).collect();
            assert_eq!(got, want, "{rows} rows");
        }
        Ok(())
    }

    #[test]
    fn ties_go_to_the_lowest_index() -> Result<()> {
        let dev = gpu()?;
        let mut row = vec![0.0f32; VOCAB_SHARD];
        let max = 12.5f32;
        let spots = [VOCAB_SHARD - 1, 20_001, 4_097, 33, 31_000];
        for &s in &spots {
            row[s] = max;
        }
        let equal = vec![3.25f32; VOCAB_SHARD];
        let negative = vec![-8.0f32; VOCAB_SHARD];
        let mut signed_zero = vec![-0.0f32; VOCAB_SHARD];
        signed_zero[9_999] = 0.0;
        let data = vec![row, equal, negative, signed_zero];
        let got = device_tokens(&logits_of(&data, &dev)?)?;
        assert_eq!(got, vec![33, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn extremes_nan_and_saturated_values() -> Result<()> {
        let dev = gpu()?;
        let mut inf_row = vec![1.0f32; VOCAB_SHARD];
        inf_row[100] = f32::INFINITY;
        inf_row[200] = f32::INFINITY;
        let mut neg_inf = vec![f32::NEG_INFINITY; VOCAB_SHARD];
        neg_inf[777] = f32::NEG_INFINITY;
        let mut nan_row = vec![f32::NAN; VOCAB_SHARD];
        nan_row[5_000] = -3.0;
        nan_row[5_001] = -1.0;
        let all_nan = vec![f32::NAN; VOCAB_SHARD];
        let mut saturated = vec![60_000.0f32; VOCAB_SHARD];
        saturated[1] = 70_000.0;
        saturated[2] = 80_000.0;
        let data = vec![inf_row, neg_inf, nan_row, all_nan, saturated];
        let tensor = logits_of(&data, &dev)?;
        let got = device_tokens(&tensor)?;
        let host = tensor.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let want: Vec<u32> = host.iter().map(|r| reference_argmax(r)).collect();
        assert_eq!(got, want);
        assert_eq!(got, vec![100, 0, 5_001, 0, 1]);
        Ok(())
    }

    #[test]
    fn unaligned_widths_take_the_scalar_path() -> Result<()> {
        let dev = gpu()?;
        let mut seed = 11u64;
        for cols in [1usize, 7, 1031, 38_721] {
            let data: Vec<Vec<f32>> = (0..3)
                .map(|_| (0..cols).map(|_| lcg(&mut seed)).collect())
                .collect();
            let data = f16_rounded(&data);
            let got = device_tokens(&logits_of(&data, &dev)?)?;
            let want: Vec<u32> = data.iter().map(|r| reference_argmax(r)).collect();
            assert_eq!(got, want, "{cols} columns");
        }
        // a view one element in is 2-byte aligned only, whatever its width
        let base = Tensor::randn(0f32, 1f32, (1, 64), &dev)?.to_dtype(DType::F16)?;
        let shifted = base.narrow(1, 1, 56)?;
        let row = shifted
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(device_tokens(&shifted)?, vec![reference_argmax(&row)]);
        Ok(())
    }

    #[test]
    fn shard_keys_combine_to_the_argmax_of_the_concatenation() -> Result<()> {
        let dev = gpu()?;
        let mut seed = 23u64;
        for rows in [1usize, 2, 5, 8] {
            for case in 0..6 {
                let mut data: Vec<Vec<f32>> = (0..rows)
                    .map(|_| (0..WORLD * VOCAB_SHARD).map(|_| lcg(&mut seed)).collect())
                    .collect();
                if case >= 3 {
                    // equal maxima in different shards: the lower rank's index must win
                    for row in &mut data {
                        row[VOCAB_SHARD + 5] = 99.0;
                        row[3 * VOCAB_SHARD + 1] = 99.0;
                        row[2 * VOCAB_SHARD + 70] = 99.0;
                    }
                }
                let data = f16_rounded(&data);
                let mut keys = Vec::new();
                for rank in 0..WORLD {
                    let shard: Vec<Vec<f32>> = data
                        .iter()
                        .map(|r| r[rank * VOCAB_SHARD..(rank + 1) * VOCAB_SHARD].to_vec())
                        .collect();
                    keys.push(shard_argmax(&logits_of(&shard, &dev)?, rank * VOCAB_SHARD)?);
                }
                let gathered = Tensor::cat(&keys, 0)?;
                let got = combine_tokens(&gathered, WORLD, None)?.to_vec1::<u32>()?;
                let want: Vec<u32> = data.iter().map(|r| reference_argmax(r)).collect();
                assert_eq!(got, want, "{rows} rows, case {case}");
            }
        }
        Ok(())
    }

    #[test]
    fn head_norm_is_bit_identical_to_the_generic_norm_and_cast() -> Result<()> {
        let dev = gpu()?;
        crate::v100::set_enabled(true);
        for rows in [1usize, 3, 8] {
            let streams = Tensor::randn(0f32, 3f32, (rows, HEAD_STREAMS, HIDDEN), &dev)?;
            let weight = (Tensor::randn(0f32, 0.2f32, HIDDEN, &dev)? + 1.0)?;
            let got = head_norm(&streams, &weight, NORM_EPS)?;
            let want = crate::v100::glm5_next_mhc::hc_mean_norm(&streams, &weight, NORM_EPS)?
                .to_dtype(DType::F16)?;
            let got_bits = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let want_bits = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(got_bits.len(), rows * HIDDEN);
            assert!(
                got_bits
                    .iter()
                    .zip(&want_bits)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{rows} rows differ"
            );
        }
        Ok(())
    }

    #[test]
    fn the_cell_hands_ids_to_the_host_without_a_copy() -> Result<()> {
        let dev = gpu()?;
        let cell = HostTokenCell::new(&dev)?;
        let mut seed = 5u64;
        for rows in [1usize, 4, 8] {
            let data: Vec<Vec<f32>> = (0..rows)
                .map(|_| (0..VOCAB_SHARD).map(|_| lcg(&mut seed)).collect())
                .collect();
            let data = f16_rounded(&data);
            let keys = shard_argmax(&logits_of(&data, &dev)?, 0)?;
            cell.arm();
            let tokens = combine_tokens(&keys, 1, Some(&cell))?;
            let polled = cell.wait(rows, &dev)?;
            assert_eq!(polled, tokens.to_vec1::<u32>()?);
            let want: Vec<u32> = data.iter().map(|r| reference_argmax(r)).collect();
            assert_eq!(polled, want);
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn token_path_latency() -> Result<()> {
        const WARM: usize = 50;
        const ITERS: usize = 500;
        let dev = gpu()?;
        let cell = HostTokenCell::new(&dev)?;
        let mut seed = 3u64;
        let row: Vec<f32> = (0..VOCAB_SHARD).map(|_| lcg(&mut seed)).collect();
        let logits = logits_of(&[row], &dev)?;
        let keys = shard_argmax(&logits, 0)?;
        dev.synchronize()?;
        let median_us = |on_cell: bool| -> Result<f64> {
            let mut times = Vec::with_capacity(ITERS);
            for i in 0..WARM + ITERS {
                let begin = Instant::now();
                if on_cell {
                    cell.arm();
                    combine_tokens(&keys, 1, Some(&cell))?;
                    cell.wait(1, &dev)?;
                } else {
                    combine_tokens(&keys, 1, None)?.to_vec1::<u32>()?;
                }
                if i >= WARM {
                    times.push(begin.elapsed().as_secs_f64() * 1e6);
                }
            }
            times.sort_by(f64::total_cmp);
            Ok(times[times.len() / 2])
        };
        let copy_us = median_us(false)?;
        let cell_us = median_us(true)?;
        println!("GLM5HEAD combine launch to host ids (median): D2H + sync {copy_us:.1} us, pinned cell {cell_us:.1} us");
        Ok(())
    }
}
