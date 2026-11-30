//! Engram on the fused path. The row numbers depend only on token ids, so as soon as a chunk's ids are known a fill job reads
//! the 144-byte IQ4_NL rows into pinned staging memory, layer slot by layer slot in the order the layers need them; the GPU
//! decodes them in place over UVA and the gate is one kernel. Under tensor parallelism each rank reads only its part of a
//! chunk's rows and the decoded parts are all-gathered over NVLink. Only the bounded staging ring is pinned.

use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
};

use anyhow::{anyhow, ensure, Context, Result};
use candle_core::{
    cuda_backend::cudarc::driver::{sys, CudaEvent, CudaStream, PinnedHostSlice},
    DType, Device, Tensor,
};
use mistralrs_quant::distributed::AllGather;

use super::{
    engram::{EngramRawFormat, EngramRows, RowShard},
    layer::{EngramInput, EngramLayer},
    sequence_parallel::RowPlan,
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    v100::{
        dsv41_mhc::engram_gate,
        ple_fp8::{gather_q4, Q4Codebook},
    },
};

/// Staging buffers in rotation: the host fills one while the GPU may still read the previous chunk's.
const STAGING_RING: usize = 2;
/// One fill job per staging buffer; the table's reader keeps the row reads in flight.
const FETCH_THREADS: usize = STAGING_RING;
/// Tokens one staging buffer holds; longer chunks take the host path.
pub const STAGING_TOKENS: usize = 10240;
/// Chunks up to this many tokens (decode) put every slot's reads in flight at once.
pub const TOGETHER_TOKENS: usize = 8;
/// The wait kernel gives up after this many GPU cycles (about two seconds at the V100 clock).
const DEVICE_WAIT_TIMEOUT_CYCLES: u64 = 3_000_000_000;
const FLAG_SET: u32 = 1;
const STATUS_FETCH_FAILED: u32 = 2;
const ENGRAM_LOCAL_WKV_MIN_ROWS: usize = 64;

extern "C" {
    fn mistralrs_v100_dsv41_engram_wait(
        flag: *mut u32,
        status: *mut u32,
        timeout_cycles: u64,
        stream: i64,
    ) -> i32;
    fn mistralrs_v100_dsv41_engram_decode_fp8_e8m0(
        src: *const u8,
        dst: *mut c_void,
        rows: i32,
        row_values: i32,
        row_bytes: i32,
        out_f16: i32,
        stream: i64,
    ) -> i32;
    fn mistralrs_v100_dsv41_engram_decode_mxfp4_e8m0(
        src: *const u8,
        dst: *mut c_void,
        rows: i32,
        row_values: i32,
        row_bytes: i32,
        out_f16: i32,
        stream: i64,
    ) -> i32;
}

/// Staging memory written by fetch workers and either read over UVA (IQ4_NL) or copied HtoD (HF).
struct PinnedBuffer {
    memory: PinnedHostSlice<u8>,
    base: NonNull<u8>,
}

// Safety: the pointer is the allocation's own, and access is partitioned by the fetch protocol.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    fn new(device: &Device, bytes: usize, device_map: bool) -> Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        let flags = if device_map {
            sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP
        } else {
            sys::CU_MEMHOSTALLOC_PORTABLE
        };
        let mut memory = unsafe { context.alloc_pinned_with_flags::<u8>(bytes, flags) }
            .map_err(candle_core::Error::wrap)?;
        let base = NonNull::new(memory.as_mut_ptr().map_err(candle_core::Error::wrap)?)
            .context("CUDA returned a null pinned pointer")?;
        Ok(Self { memory, base })
    }

    fn zeroed(device: &Device, bytes: usize, device_map: bool) -> Result<Self> {
        let buffer = Self::new(device, bytes, device_map)?;
        // Safety: the allocation is `bytes` long and nothing else holds it yet.
        unsafe { std::ptr::write_bytes(buffer.base.as_ptr(), 0, bytes) };
        Ok(buffer)
    }

    fn len(&self) -> usize {
        self.memory.len()
    }

    /// The `index`-th u32 of the buffer as an atomic: the host side of a word the wait kernel polls.
    fn word(&self, index: usize) -> &AtomicU32 {
        // Safety: in bounds of the allocation (page-aligned base) and only touched atomically.
        unsafe { &*(self.base.as_ptr() as *const AtomicU32).add(index) }
    }

    fn device_address(&self, index: usize) -> *mut u32 {
        // Under UVA the host address of mapped pinned memory is its device address.
        unsafe { (self.base.as_ptr() as *mut u32).add(index) }
    }
}

struct Staging {
    buffer: PinnedBuffer,
    /// One flag word per layer slot (set by the fetch worker, cleared by the wait kernel), then the status word.
    signal: PinnedBuffer,
    /// Device address of each layer slot's region, i64 `[1]`.
    regions: Vec<Tensor>,
    /// The GPU's last read of this buffer; the next fill waits for it.
    last_read: Mutex<Option<CudaEvent>>,
    /// The last fill job's slots: a forward that bailed out early may leave it running, and the next fill must not race it.
    filling: Mutex<Option<Arc<Vec<Arc<Fetch>>>>>,
}

/// Completion of the copy of one layer slot's rows.
#[derive(Default)]
pub struct Fetch {
    state: Mutex<Option<std::result::Result<(), String>>>,
    done: Condvar,
}

impl Fetch {
    fn finish(&self, result: Result<()>) {
        *self.state.lock().expect("fetch state") = Some(result.map_err(|e| format!("{e:#}")));
        self.done.notify_all();
    }

    /// Blocks until the job is done with this slot, whatever the outcome.
    fn settled(&self) -> std::sync::MutexGuard<'_, Option<std::result::Result<(), String>>> {
        let mut state = self.state.lock().expect("fetch state");
        while state.is_none() {
            state = self.done.wait(state).expect("fetch state");
        }
        state
    }

    /// Blocks until the rows are in staging.
    pub fn wait(&self) -> Result<()> {
        self.settled()
            .clone()
            .expect("set above")
            .map_err(anyhow::Error::msg)
    }
}

/// How a fill job schedules a chunk's layer slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FillOrder {
    /// Slot by slot, so the first Engram layer's rows land first.
    Layers,
    /// Every slot's reads in flight at once: a decode token's rows are few, and one disk round trip beats one per slot.
    Together,
}

impl FillOrder {
    fn for_tokens(tokens: usize) -> Self {
        if tokens <= TOGETHER_TOKENS {
            Self::Together
        } else {
            Self::Layers
        }
    }
}

/// How the ranks of a tensor-parallel group split every chunk's row reads.
pub struct RowSharing {
    pub shard: RowShard,
    /// Gathers the ranks' decoded parts along dim 1.
    pub gather: AllGather,
}

pub struct EngramFetcher {
    table: Arc<dyn EngramRows>,
    ring: Vec<Staging>,
    next: AtomicUsize,
    pool: rayon::ThreadPool,
    /// `0..slot_lookups` as i64: the staging slot of lookup `i` of a region is `i`.
    iota: Tensor,
    start: Tensor,
    slot_formats: Vec<EngramRawFormat>,
    all_iq4nl: bool,
    /// Per-slot fixed GPU decode buffers (`part(cols) * row_bytes` U8) for CUDA graph capture/replay.
    d_graph_slots: Vec<Tensor>,
    /// Shared GPU staging buffer (`part(STAGING_TOKENS * cols) * row_bytes` U8) for eager HF forwards.
    d_eager_buf: Option<Tensor>,
    slots: usize,
    cols: usize,
    row_bytes: usize,
    row_values: usize,
    sharing: Option<RowSharing>,
}

/// A chunk's rows in flight to staging; every Engram layer of the segment reads its slot's region.
#[derive(Clone)]
pub struct StagedRows {
    fetcher: Arc<EngramFetcher>,
    /// Per layer slot.
    fetches: Arc<Vec<Arc<Fetch>>>,
    /// Per layer slot: whether its wait kernel is already queued, which consumes the flag, so only one is.
    waited: Arc<Vec<AtomicBool>>,
    ring: usize,
    tokens: usize,
    /// The part of each slot's lookups this rank staged.
    shard: RowShard,
    /// `[tokens, 1]` f32, 0 at image positions.
    live: Option<Tensor>,
}

/// What an Engram layer of the fused chain consumes.
pub enum EngramFeed {
    /// Rows the host already read and decoded.
    Rows(EngramInput),
    Staged(StagedRows),
}

/// Bytes of one layer slot's full unsharded region of a staging buffer.
pub fn region_bytes(cols: usize, row_bytes: usize) -> usize {
    STAGING_TOKENS * cols * row_bytes
}

/// Bytes of one layer slot's sharded region of a staging buffer.
pub fn sharded_region_bytes(shard: RowShard, cols: usize, row_bytes: usize) -> usize {
    shard.part(STAGING_TOKENS * cols) * row_bytes
}

impl EngramFetcher {
    pub fn new(
        table: Arc<dyn EngramRows>,
        slots: usize,
        cols: usize,
        sharing: Option<RowSharing>,
        device: &Device,
    ) -> Result<Arc<Self>> {
        ensure!(
            slots > 0 && cols > 0,
            "Engram fetcher needs positive slots ({slots}) and cols ({cols})"
        );
        let (row_bytes, row_values) = (table.row_bytes(), table.row_values());
        ensure!(
            row_bytes > 0,
            "this Engram row source cannot hand out raw rows"
        );
        let shard = sharing.as_ref().map_or(RowShard::WHOLE, |s| s.shard);
        let slot_lookups = shard.part(STAGING_TOKENS * cols);
        let region = sharded_region_bytes(shard, cols, row_bytes);
        let slot_formats: Vec<EngramRawFormat> =
            (0..slots).map(|slot| table.raw_format(slot)).collect();
        let all_iq4nl = slot_formats
            .iter()
            .all(|&fmt| fmt == EngramRawFormat::Iq4Nl);
        ensure!(
            all_iq4nl || !slot_formats.contains(&EngramRawFormat::Iq4Nl),
            "Engram fetcher cannot mix IQ4_NL and HF formats across slots"
        );
        let signal_bytes = (slots + 1) * std::mem::size_of::<u32>();
        let device_map = all_iq4nl;
        let ring = (0..STAGING_RING)
            .map(|_| {
                let buffer = if device_map {
                    PinnedBuffer::new(device, slots * region, true)?
                } else {
                    PinnedBuffer::zeroed(device, slots * region, false)?
                };
                let regions = if device_map {
                    (0..slots)
                        .map(|slot| {
                            let address = buffer.base.as_ptr() as usize + slot * region;
                            Tensor::from_vec(vec![address as i64], 1, device)
                        })
                        .collect::<candle_core::Result<Vec<_>>>()?
                } else {
                    Vec::new()
                };
                Ok(Staging {
                    buffer,
                    signal: PinnedBuffer::zeroed(device, signal_bytes, device_map)?,
                    regions,
                    last_read: Mutex::new(None),
                    filling: Mutex::new(None),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (d_graph_slots, d_eager_buf) = if all_iq4nl {
            (Vec::new(), None)
        } else {
            let decode_bytes = shard.part(cols) * row_bytes;
            let graph_slots = (0..slots)
                .map(|_| Tensor::zeros(decode_bytes, DType::U8, device))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let eager_buf = Tensor::zeros(slot_lookups * row_bytes, DType::U8, device)?;
            (graph_slots, Some(eager_buf))
        };
        let iota = if all_iq4nl {
            Tensor::arange(0i64, slot_lookups as i64, device)?
        } else {
            Tensor::zeros(1, DType::I64, device)?
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(FETCH_THREADS)
            .thread_name(|i| format!("dsv41-engram-{i}"))
            .build()?;
        Ok(Arc::new(Self {
            table,
            ring,
            next: AtomicUsize::new(0),
            pool,
            iota,
            start: Tensor::zeros(1, DType::I64, device)?,
            slot_formats,
            all_iq4nl,
            d_graph_slots,
            d_eager_buf,
            slots,
            cols,
            row_bytes,
            row_values,
            sharing,
        }))
    }

    /// Starts copying `rows[slot]` (`tokens * cols` row numbers, empty for a slot nobody reads) into the next staging buffer
    /// in rotation and returns at once.
    pub fn begin(self: &Arc<Self>, rows: Vec<Vec<i64>>) -> Result<StagedRows> {
        self.begin_after(rows, None)
    }

    /// Like [`Self::begin`], waiting inside the worker until `after` finishes reading before issuing NVMe reads.
    pub fn begin_after(
        self: &Arc<Self>,
        rows: Vec<Vec<i64>>,
        after: Option<&StagedRows>,
    ) -> Result<StagedRows> {
        let ring = self.next.fetch_add(1, Ordering::Relaxed) % self.ring.len();
        self.begin_in_after(ring, rows, after)
    }

    /// [`Self::begin`] into staging buffer `ring`: a captured graph reads one fixed buffer, so each replay is fed through this.
    pub fn begin_in(self: &Arc<Self>, ring: usize, rows: Vec<Vec<i64>>) -> Result<StagedRows> {
        self.begin_in_after(ring, rows, None)
    }

    /// Like [`Self::begin_in`], waiting inside the worker until `after` finishes reading before issuing NVMe reads.
    pub fn begin_in_after(
        self: &Arc<Self>,
        ring: usize,
        rows: Vec<Vec<i64>>,
        after: Option<&StagedRows>,
    ) -> Result<StagedRows> {
        ensure!(ring < self.ring.len(), "no staging buffer {ring}");
        ensure!(
            rows.len() <= self.slots,
            "rows for {} layer slots, the fetcher has {}",
            rows.len(),
            self.slots
        );
        let tokens = rows
            .iter()
            .map(|r| r.len() / self.cols)
            .max()
            .unwrap_or_default();
        ensure!(
            tokens > 0 && tokens <= STAGING_TOKENS,
            "{tokens} tokens do not fit Engram staging ({STAGING_TOKENS})"
        );
        let staging = &self.ring[ring];
        if let Some(fetches) = staging.filling.lock().expect("staging").take() {
            fetches.iter().for_each(|fetch| drop(fetch.settled()));
        }
        if let Some(event) = staging.last_read.lock().expect("staging").take() {
            event.synchronize().map_err(candle_core::Error::wrap)?;
        }
        for index in 0..=self.slots {
            staging.signal.word(index).store(0, Ordering::Release);
        }
        let shard = self
            .sharing
            .as_ref()
            .map_or(RowShard::WHOLE, |sharing| sharing.shard);
        let fetches: Arc<Vec<Arc<Fetch>>> = Arc::new(
            (0..self.slots)
                .map(|_| Arc::new(Fetch::default()))
                .collect(),
        );
        *staging.filling.lock().expect("staging") = Some(fetches.clone());
        let order = FillOrder::for_tokens(tokens);
        let prev_fetches = after.map(|prev| prev.fetches.clone());
        let job = (self.clone(), fetches.clone(), prev_fetches);
        self.pool.spawn(move || {
            let (fetcher, fetches, prev_fetches) = job;
            if let Some(prev_fetches) = prev_fetches {
                for fetch in prev_fetches.iter() {
                    drop(fetch.settled());
                }
            }
            fetcher.run(ring, shard, order, &rows, &fetches);
        });
        Ok(StagedRows {
            fetcher: self.clone(),
            fetches,
            waited: Arc::new((0..self.slots).map(|_| AtomicBool::new(false)).collect()),
            ring,
            tokens,
            shard,
            live: None,
        })
    }

    /// Copies this rank's part of each slot, announcing each one as it lands; in layer order a failure is reported by the
    /// rest too, so nobody waits for rows that will not come.
    fn run(
        &self,
        ring: usize,
        shard: RowShard,
        order: FillOrder,
        rows: &[Vec<i64>],
        fetches: &[Arc<Fetch>],
    ) {
        let copy = |slot: usize| match rows.get(slot).filter(|r| !r.is_empty()) {
            Some(rows) => self.copy_slot(ring, slot, shard, &rows[shard.range(rows.len())]),
            None => Ok(()),
        };
        match order {
            FillOrder::Layers => {
                let mut failure: Option<String> = None;
                for (slot, fetch) in fetches.iter().enumerate() {
                    let result = match &failure {
                        Some(message) => Err(anyhow!(message.clone())),
                        None => copy(slot),
                    };
                    if let Err(error) = &result {
                        failure.get_or_insert_with(|| format!("{error:#}"));
                    }
                    self.announce(ring, slot, fetch, result);
                }
            }
            FillOrder::Together => self.pool.scope(|scope| {
                for (slot, fetch) in fetches.iter().enumerate() {
                    let copy = &copy;
                    scope.spawn(move |_| self.announce(ring, slot, fetch, copy(slot)));
                }
            }),
        }
    }

    fn announce(&self, ring: usize, slot: usize, fetch: &Fetch, result: Result<()>) {
        let signal = &self.ring[ring].signal;
        if result.is_err() {
            signal
                .word(self.slots)
                .store(STATUS_FETCH_FAILED, Ordering::Release);
        }
        signal.word(slot).store(FLAG_SET, Ordering::Release);
        fetch.finish(result);
    }

    fn copy_slot(&self, ring: usize, slot: usize, shard: RowShard, rows: &[i64]) -> Result<()> {
        let buffer = &self.ring[ring].buffer;
        let region = sharded_region_bytes(shard, self.cols, self.row_bytes);
        ensure!(
            (slot + 1) * region <= buffer.len() && rows.len() * self.row_bytes <= region,
            "{} rows of Engram slot {slot} do not fit staging",
            rows.len()
        );
        // Safety: the slot's region lies inside the buffer (checked above), only this job writes it, and nobody reads it
        // before the slot is announced.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                buffer.base.as_ptr().add(slot * region),
                rows.len() * self.row_bytes,
            )
        };
        self.table.copy_rows(slot, rows, dst)
    }

    /// Row values per table row.
    pub fn row_values(&self) -> usize {
        self.row_values
    }

    pub fn all_iq4nl(&self) -> bool {
        self.all_iq4nl
    }
}

impl StagedRows {
    /// Blocks until every slot's rows are in staging: a graph replay must not start before this returns, unless it holds
    /// wait kernels.
    pub fn wait(&self) -> Result<()> {
        self.fetches.iter().try_for_each(|fetch| fetch.wait())
    }

    /// The staging buffer this chunk fills.
    pub fn ring(&self) -> usize {
        self.ring
    }

    pub fn uses_device_map(&self) -> bool {
        self.fetcher.all_iq4nl()
    }

    /// Marks the chunk's image positions: `live` `[tokens, 1]` f32 is 0 there.
    pub fn with_live(mut self, live: Tensor) -> Self {
        self.live = Some(live);
        self
    }

    fn stream(&self) -> Result<Arc<CudaStream>> {
        Ok(self.fetcher.start.device().as_cuda_device()?.cuda_stream())
    }

    /// Uploads 1-token HF staged rows from host pinned memory into fixed-address GPU slot buffers before graph capture/replay.
    pub fn upload_to_device(&self, device: &Device) -> Result<()> {
        if self.fetcher.all_iq4nl {
            return Ok(());
        }
        ensure!(
            self.tokens == 1,
            "HF Engram upload_to_device expects 1 decode token, got {}",
            self.tokens
        );
        ensure!(
            device.location() == self.fetcher.start.device().location(),
            "HF Engram upload_to_device device mismatch"
        );
        self.wait()?;
        ensure!(
            !self.capturing()?,
            "HF Engram upload_to_device must run outside CUDA graph capture"
        );
        let stream = device.as_cuda_device()?.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let part = self.shard.part(self.tokens * self.fetcher.cols);
        let bytes = part * self.fetcher.row_bytes;
        let region = sharded_region_bytes(self.shard, self.fetcher.cols, self.fetcher.row_bytes);
        for (slot, dst) in self.fetcher.d_graph_slots.iter().enumerate() {
            ensure!(
                bytes <= dst.elem_count(),
                "HF Engram graph slot {slot} buffer too small ({bytes} > {})",
                dst.elem_count()
            );
            // Safety: `slot * region + bytes <= buffer.len()` and host fill has finished above.
            let src_ptr = unsafe {
                self.fetcher.ring[self.ring]
                    .buffer
                    .base
                    .as_ptr()
                    .add(slot * region)
            };
            let dst_ptr = dev_ptr(dst)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(dst_ptr, src_ptr.cast(), bytes, stream.cu_stream())
            }
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
        self.mark_read(device)?;
        Ok(())
    }

    /// Queues the wait kernel of a layer slot: the stream goes on once the fetch worker has that slot's rows in staging, the
    /// host free to run ahead.
    pub fn wait_on_device(&self, slot: usize) -> Result<()> {
        ensure!(slot < self.waited.len(), "no Engram slot {slot}");
        if !self.fetcher.all_iq4nl {
            if !self.waited[slot].swap(true, Ordering::AcqRel) {
                self.fetches[slot].wait()?;
            }
            return Ok(());
        }
        if self.waited[slot].swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let signal = &self.fetcher.ring[self.ring].signal;
        let status = unsafe {
            mistralrs_v100_dsv41_engram_wait(
                signal.device_address(slot),
                signal.device_address(self.fetcher.slots),
                DEVICE_WAIT_TIMEOUT_CYCLES,
                self.stream()?.cu_stream() as i64,
            )
        };
        ensure!(
            status == 0,
            "Engram wait kernel failed with CUDA status {status}"
        );
        Ok(())
    }

    /// After the stream has run past the waits: whether every wait saw its rows (none timed out, no fetch failed).
    pub fn check_device_wait(&self) -> Result<()> {
        let status = self.fetcher.ring[self.ring]
            .signal
            .word(self.fetcher.slots)
            .load(Ordering::Acquire);
        ensure!(
            status == 0,
            "Engram rows did not reach staging (wait status {status})"
        );
        Ok(())
    }

    /// Whether the stream is being captured into a graph.
    fn capturing(&self) -> Result<bool> {
        Ok(self
            .stream()?
            .capture_status()
            .map_err(candle_core::Error::wrap)?
            != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    /// f32 `[tokens, cols * row_values]` rows of a layer slot, decoded on the GPU from staging: the host waits for the slot's
    /// copy, except inside a graph capture, where the stream does.
    pub fn rows(&self, slot: usize) -> Result<Tensor> {
        self.rows_with_dtype(slot, false)
    }

    /// `[tokens, cols * row_values]` rows of a layer slot in F16 (`out_f16 = true`) or F32 (`out_f16 = false`).
    pub fn rows_with_dtype(&self, slot: usize, out_f16: bool) -> Result<Tensor> {
        let capturing = self.capturing()?;
        if capturing {
            if self.fetcher.all_iq4nl {
                self.wait_on_device(slot)?;
            } else {
                ensure!(slot < self.fetches.len(), "no Engram slot {slot}");
            }
        } else {
            self.fetches
                .get(slot)
                .with_context(|| format!("no Engram slot {slot}"))?
                .wait()?;
        }
        self.gather_with_dtype(slot, out_f16)
    }

    /// [`Self::rows`] with the stream, not the host, waiting for the copy.
    pub fn rows_after_device_wait(&self, slot: usize) -> Result<Tensor> {
        self.wait_on_device(slot)?;
        self.gather_with_dtype(slot, false)
    }

    fn gather_with_dtype(&self, slot: usize, out_f16: bool) -> Result<Tensor> {
        let fetcher = &self.fetcher;
        if !self.shard.is_whole() {
            return self.gather_parts_with_dtype(slot, out_f16);
        }
        if fetcher.all_iq4nl {
            let lookups = self.tokens * fetcher.cols;
            let index = fetcher
                .iota
                .narrow(0, 0, lookups)?
                .reshape((self.tokens, fetcher.cols))?;
            let rows = gather_q4(
                &index,
                &fetcher.ring[self.ring].regions[slot],
                &fetcher.start,
                fetcher.row_values,
                Q4Codebook::Iq4Nl,
            )?;
            return Ok(if out_f16 {
                rows.to_dtype(DType::F16)?
            } else {
                rows
            });
        }
        let local = self.local_rows_with_dtype(slot, out_f16)?;
        Ok(local.reshape((self.tokens, fetcher.cols * fetcher.row_values))?)
    }

    /// f32 `[part, row_values]`: this rank's part of a slot's lookups, decoded from staging (rows past a short part are
    /// stale and dropped after the gather).
    pub(super) fn local_rows(&self, slot: usize) -> Result<Tensor> {
        self.local_rows_with_dtype(slot, false)
    }

    pub(super) fn local_rows_with_dtype(&self, slot: usize, out_f16: bool) -> Result<Tensor> {
        let fetcher = &self.fetcher;
        let fmt = *fetcher
            .slot_formats
            .get(slot)
            .with_context(|| format!("no Engram slot {slot}"))?;
        let part = self.shard.part(self.tokens * fetcher.cols);
        if fmt == EngramRawFormat::Iq4Nl {
            let index = fetcher.iota.narrow(0, 0, part)?.reshape((part, 1))?;
            let rows = gather_q4(
                &index,
                &fetcher.ring[self.ring].regions[slot],
                &fetcher.start,
                fetcher.row_values,
                Q4Codebook::Iq4Nl,
            )?;
            return Ok(if out_f16 {
                rows.to_dtype(DType::F16)?
            } else {
                rows
            });
        }

        let capturing = self.capturing()?;
        let device = fetcher.start.device();
        let stream = self.stream()?;
        let src_tensor = if capturing {
            ensure!(
                self.tokens == 1,
                "HF Engram graph capture supports 1 decode token, got {}",
                self.tokens
            );
            &fetcher.d_graph_slots[slot]
        } else {
            let bytes = part * fetcher.row_bytes;
            let eager = fetcher
                .d_eager_buf
                .as_ref()
                .context("missing HF Engram eager GPU staging buffer")?;
            ensure!(
                bytes <= eager.elem_count(),
                "HF Engram eager slice ({bytes} bytes) exceeds buffer ({})",
                eager.elem_count()
            );
            stream
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let region = sharded_region_bytes(self.shard, fetcher.cols, fetcher.row_bytes);
            // Safety: `slot * region + bytes <= buffer.len()` and host fill for `slot` already settled.
            let src_ptr = unsafe {
                fetcher.ring[self.ring]
                    .buffer
                    .base
                    .as_ptr()
                    .add(slot * region)
            };
            let dst_ptr = dev_ptr(eager)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(dst_ptr, src_ptr.cast(), bytes, stream.cu_stream())
            }
            .result()
            .map_err(candle_core::Error::wrap)?;
            // HF decode and all-gather only read VRAM once HtoD is queued, so staging can be reused right away.
            self.mark_read(device)?;
            eager
        };

        let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
        // Safety: the decode kernel writes every element of `[part, fetcher.row_values]`.
        let out = unsafe { Tensor::empty((part, fetcher.row_values), out_dtype, device)? };
        mistralrs_quant::v100_retain_capture_tensors([src_tensor, &out])?;
        let src_ptr = dev_ptr(src_tensor)? as *const u8;
        let dst_ptr = dev_ptr(&out)? as *mut c_void;
        let out_f16_flag = i32::from(out_f16);
        let status = unsafe {
            match fmt {
                EngramRawFormat::Fp8E4m3E8m0 => mistralrs_v100_dsv41_engram_decode_fp8_e8m0(
                    src_ptr,
                    dst_ptr,
                    part as i32,
                    fetcher.row_values as i32,
                    fetcher.row_bytes as i32,
                    out_f16_flag,
                    stream.cu_stream() as i64,
                ),
                EngramRawFormat::Mxfp4E8m0 => mistralrs_v100_dsv41_engram_decode_mxfp4_e8m0(
                    src_ptr,
                    dst_ptr,
                    part as i32,
                    fetcher.row_values as i32,
                    fetcher.row_bytes as i32,
                    out_f16_flag,
                    stream.cu_stream() as i64,
                ),
                EngramRawFormat::Iq4Nl => unreachable!(),
            }
        };
        ensure!(
            status == 0,
            "Engram decode kernel failed with CUDA status {status}"
        );
        Ok(out)
    }

    /// The decoded parts of every rank laid end to end: the same rows a whole read decodes.
    fn gather_parts_with_dtype(&self, slot: usize, out_f16: bool) -> Result<Tensor> {
        let fetcher = &self.fetcher;
        let sharing = fetcher
            .sharing
            .as_ref()
            .context("a split Engram chunk without its all-gather")?;
        let lookups = self.tokens * fetcher.cols;
        let part = self.shard.part(lookups);
        let local = self
            .local_rows_with_dtype(slot, out_f16)?
            .reshape((1, part * fetcher.row_values))?;
        let all = sharing.gather.all_gather(&local)?;
        Ok(all
            .narrow(1, 0, lookups * fetcher.row_values)?
            .reshape((self.tokens, fetcher.cols * fetcher.row_values))?)
    }

    /// Lets the next fill of this buffer wait for the GPU work queued so far; inside a capture the replaying code calls
    /// [`Self::note_reads`] after each launch instead.
    fn mark_read(&self, device: &Device) -> Result<()> {
        if self.capturing()? {
            return Ok(());
        }
        self.note_reads(device)
    }

    /// Records the GPU work queued so far as the last reader of this chunk's staging buffer.
    pub fn note_reads(&self, device: &Device) -> Result<()> {
        let event = device
            .as_cuda_device()?
            .cuda_stream()
            .record_event(None)
            .map_err(candle_core::Error::wrap)?;
        *self.fetcher.ring[self.ring]
            .last_read
            .lock()
            .expect("staging") = Some(event);
        Ok(())
    }
}

impl EngramLayer {
    fn apply_staged_gate(
        &self,
        h: &Tensor,
        kv: &Tensor,
        in_place: bool,
    ) -> candle_core::Result<Tensor> {
        let h = if in_place { h.contiguous()? } else { h.copy()? };
        engram_gate(&h, kv, &self.gate.weight, None, self.gate.eps as f32)?;
        Ok(h)
    }

    fn forward_staged_rows_inner(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
        plan: &RowPlan,
        in_place: bool,
    ) -> candle_core::Result<Tensor> {
        let to_candle = |error: anyhow::Error| candle_core::Error::msg(format!("{error:#}"));
        let out_f16 = staged.live.is_none();
        let rows = staged.rows_with_dtype(slot, out_f16).map_err(to_candle)?;
        if staged.uses_device_map() {
            staged.mark_read(h.device()).map_err(to_candle)?;
        }
        if let Some(live) = &staged.live {
            return self.forward_rows(
                h,
                &EngramInput {
                    rows,
                    live: Some(live.clone()),
                },
                plan,
            );
        }
        let kv = match &self.gather {
            Some(gather) => {
                let local = self.gate.wkv.forward(&rows)?;
                let packet = if plan.transport_rows == plan.rows && plan.start == plan.origin {
                    local
                } else {
                    plan.pad_global(&local)?
                };
                gather.all_gather_local_rows(&packet, plan.packet_offset, plan.local_rows)?
            }
            None if plan.local_rows >= ENGRAM_LOCAL_WKV_MIN_ROWS
                && plan.local_rows.is_multiple_of(ENGRAM_LOCAL_WKV_MIN_ROWS) =>
            {
                let local_rows = plan.local(&rows)?;
                self.gate.wkv.forward(&local_rows)?
            }
            None => {
                let local = self.gate.wkv.forward(&rows)?;
                plan.local(&local)?
            }
        };
        self.apply_staged_gate(h, &kv, in_place)
    }

    pub(crate) fn forward_staged_rows(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
        plan: &RowPlan,
    ) -> candle_core::Result<Tensor> {
        self.forward_staged_rows_inner(h, staged, slot, plan, false)
    }

    pub(crate) fn forward_staged_rows_in_place(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
        plan: &RowPlan,
    ) -> candle_core::Result<Tensor> {
        self.forward_staged_rows_inner(h, staged, slot, plan, true)
    }

    fn forward_staged_inner(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
        in_place: bool,
    ) -> candle_core::Result<Tensor> {
        let to_candle = |e: anyhow::Error| candle_core::Error::msg(format!("{e:#}"));
        let out_f16 = staged.live.is_none();
        let rows = staged.rows_with_dtype(slot, out_f16).map_err(to_candle)?;
        if staged.uses_device_map() {
            staged.mark_read(h.device()).map_err(to_candle)?;
        }
        if let Some(live) = &staged.live {
            // Image chunks keep the f32 gate their host-decoded rows took: the staged rows are bit-identical to those.
            return self.forward(
                h,
                &EngramInput {
                    rows,
                    live: Some(live.clone()),
                },
            );
        }
        let local = self.gate.wkv.forward(&rows)?;
        let kv = match &self.gather {
            Some(gather) => gather.all_gather(&local.contiguous()?)?,
            None => local,
        };
        self.apply_staged_gate(h, &kv, in_place)
    }

    /// The gate applied to a copy of `h` (`[T, 4, hidden]` f32): rows from staging, `wkv` in f16, gathered across ranks, one
    /// kernel.
    pub fn forward_staged(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
    ) -> candle_core::Result<Tensor> {
        self.forward_staged_inner(h, staged, slot, false)
    }

    pub(crate) fn forward_staged_in_place(
        &self,
        h: &Tensor,
        staged: &StagedRows,
        slot: usize,
    ) -> candle_core::Result<Tensor> {
        self.forward_staged_inner(h, staged, slot, true)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hf_tests {
    use half::f16;
    use mistralrs_quant::{Comm, Id};

    use super::*;
    use crate::models::deepseek41::hf_engram::decode_raw_engram_rows;

    const HF_ROW_VALUES: usize = 256;
    const HF_SLOTS: usize = 2;
    const HF_COLS: usize = 24;
    const HF_TABLE_ROWS: usize = 64;
    const HF_SCALE_BYTES: usize = HF_ROW_VALUES / 32;

    struct HfMemTable {
        fmt: EngramRawFormat,
        row_bytes: usize,
        slots: Vec<Vec<u8>>,
    }

    impl HfMemTable {
        fn new(fmt: EngramRawFormat, seed: u64) -> Self {
            let weight_bytes = match fmt {
                EngramRawFormat::Fp8E4m3E8m0 => HF_ROW_VALUES,
                EngramRawFormat::Mxfp4E8m0 => HF_ROW_VALUES / 2,
                EngramRawFormat::Iq4Nl => unreachable!(),
            };
            let row_bytes = weight_bytes + HF_SCALE_BYTES;
            let mut state = seed;
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as u8
            };
            let slots = (0..HF_SLOTS)
                .map(|_| {
                    let mut raw = Vec::with_capacity(HF_TABLE_ROWS * row_bytes);
                    for r in 0..HF_TABLE_ROWS {
                        for c in 0..weight_bytes {
                            let mut b = next();
                            if r == 0 {
                                b = match fmt {
                                    EngramRawFormat::Fp8E4m3E8m0 => match c {
                                        0 => 0x00,
                                        1 => 0x80,
                                        2 => 0x01,
                                        3 => 0x81,
                                        4 => 0x07,
                                        5 => 0x08,
                                        6 => 0x38,
                                        7 => 0x7e,
                                        8 => 0xfe,
                                        _ => {
                                            if (b & 0x7f) == 0x7f {
                                                0x7e
                                            } else {
                                                b
                                            }
                                        }
                                    },
                                    EngramRawFormat::Mxfp4E8m0 => {
                                        if c < 16 {
                                            (c as u8) | (((15 - c) as u8) << 4)
                                        } else {
                                            b
                                        }
                                    }
                                    EngramRawFormat::Iq4Nl => unreachable!(),
                                };
                            } else if fmt == EngramRawFormat::Fp8E4m3E8m0 && (b & 0x7f) == 0x7f {
                                b &= 0xfe;
                            }
                            raw.push(b);
                        }
                        for s in 0..HF_SCALE_BYTES {
                            let e = if r == 0 {
                                match s {
                                    0 => 0,
                                    1 => 1,
                                    2 => 126,
                                    3 => 127,
                                    4 => 128,
                                    5 => 254,
                                    _ => 118 + (next() % 20),
                                }
                            } else {
                                118 + (next() % 20)
                            };
                            raw.push(e);
                        }
                    }
                    raw
                })
                .collect();
            Self {
                fmt,
                row_bytes,
                slots,
            }
        }
    }

    impl EngramRows for HfMemTable {
        fn row_values(&self) -> usize {
            HF_ROW_VALUES
        }

        fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
            let mut raw = vec![0u8; rows.len() * self.row_bytes];
            self.copy_rows(slot, rows, &mut raw)?;
            let mut out = vec![0.0f32; rows.len() * HF_ROW_VALUES];
            decode_raw_engram_rows(self.fmt, &raw, HF_ROW_VALUES, self.row_bytes, &mut out)?;
            Ok(out)
        }

        fn row_bytes(&self) -> usize {
            self.row_bytes
        }

        fn raw_format(&self, _slot: usize) -> EngramRawFormat {
            self.fmt
        }

        fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
            for (&row, out) in rows.iter().zip(dst.chunks_exact_mut(self.row_bytes)) {
                let start = row as usize * self.row_bytes;
                out.copy_from_slice(&self.slots[slot][start..start + self.row_bytes]);
            }
            Ok(())
        }
    }

    fn hf_picks(tokens: usize, seed: u64) -> Vec<Vec<i64>> {
        let mut state = seed;
        (0..HF_SLOTS)
            .map(|_| {
                (0..tokens * HF_COLS)
                    .map(|idx| {
                        if idx < HF_COLS {
                            0
                        } else {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            ((state >> 33) as usize % HF_TABLE_ROWS) as i64
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn sharded_region_bytes_scales_inversely_with_world() -> Result<()> {
        let shard4 = RowShard::new(0, 4)?;
        for row_bytes in [136usize, 264usize] {
            let whole = region_bytes(HF_COLS, row_bytes);
            assert_eq!(
                sharded_region_bytes(RowShard::WHOLE, HF_COLS, row_bytes),
                whole
            );
            assert_eq!(sharded_region_bytes(shard4, HF_COLS, row_bytes) * 4, whole);
        }
        Ok(())
    }

    #[test]
    fn hf_fp8_and_mxfp4_staged_rows_match_host_across_f32_and_f16() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return Ok(());
        };
        for fmt in [EngramRawFormat::Fp8E4m3E8m0, EngramRawFormat::Mxfp4E8m0] {
            let table = Arc::new(HfMemTable::new(fmt, 41));
            let fetcher = EngramFetcher::new(table.clone(), HF_SLOTS, HF_COLS, None, &device)?;
            for (round, tokens) in [1usize, 17, 1024, 4097, 10240, 1].into_iter().enumerate() {
                let rows = hf_picks(tokens, round as u64 + 1);
                let staged = fetcher.begin(rows.clone())?;
                assert!(!staged.uses_device_map());
                for (slot, slot_rows) in rows.iter().enumerate() {
                    let expected = table.read(slot, slot_rows)?;
                    let got_f32 = staged.rows(slot)?.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(
                        got_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "f32 {fmt:?} round {round} slot {slot}"
                    );
                    let got_f16 = staged
                        .rows_with_dtype(slot, true)?
                        .flatten_all()?
                        .to_vec1::<f16>()?;
                    let exp_f16: Vec<u16> = expected
                        .iter()
                        .map(|&v| f16::from_f32(v).to_bits())
                        .collect();
                    assert_eq!(
                        got_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        exp_f16,
                        "f16 {fmt:?} round {round} slot {slot}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hf_sharded_parts_tile_whole_chunk_in_f16() -> Result<()> {
        const WORLD: usize = 4;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return Ok(());
        };
        let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        for fmt in [EngramRawFormat::Fp8E4m3E8m0, EngramRawFormat::Mxfp4E8m0] {
            let table = Arc::new(HfMemTable::new(fmt, 73));
            let fetchers = (0..WORLD)
                .map(|rank| {
                    let sharing = RowSharing {
                        shard: RowShard::new(rank, WORLD)?,
                        gather: AllGather::new(&comm, 1),
                    };
                    EngramFetcher::new(table.clone(), HF_SLOTS, HF_COLS, Some(sharing), &device)
                })
                .collect::<Result<Vec<_>>>()?;
            for tokens in [1usize, 9, 1024, 10240] {
                let rows = hf_picks(tokens, tokens as u64 + 7);
                let staged = fetchers
                    .iter()
                    .map(|f| f.begin(rows.clone()))
                    .collect::<Result<Vec<_>>>()?;
                for s in &staged {
                    s.wait()?;
                }
                for (slot, slot_rows) in rows.iter().enumerate() {
                    let mut joined = Vec::new();
                    for (rank, s) in staged.iter().enumerate() {
                        let range = RowShard::new(rank, WORLD)?.range(slot_rows.len());
                        let local = s
                            .local_rows_with_dtype(slot, true)?
                            .flatten_all()?
                            .to_vec1::<f16>()?;
                        joined.extend(
                            local[..range.len() * HF_ROW_VALUES]
                                .iter()
                                .map(|v| v.to_bits()),
                        );
                    }
                    let expected: Vec<u16> = table
                        .read(slot, slot_rows)?
                        .into_iter()
                        .map(|v| f16::from_f32(v).to_bits())
                        .collect();
                    assert_eq!(joined, expected, "{fmt:?} tokens {tokens} slot {slot}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hf_decode_graph_upload_replays_new_rows_after_prefill_refills() -> Result<()> {
        use crate::pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        };

        const GRAPH_RING: usize = 0;
        const PREFILL_RING: usize = 1;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return Ok(());
        };
        for fmt in [EngramRawFormat::Fp8E4m3E8m0, EngramRawFormat::Mxfp4E8m0] {
            let table = Arc::new(HfMemTable::new(fmt, 97));
            let fetcher = EngramFetcher::new(table.clone(), HF_SLOTS, HF_COLS, None, &device)?;
            let captured = fetcher.begin_in(GRAPH_RING, hf_picks(1, 2))?;
            captured.wait()?;
            captured.upload_to_device(&device)?;

            let stream = device.as_cuda_device()?.cuda_stream();
            let _pool = prepare_cuda_graph_memory_pool(&stream)?;
            let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
            let restore = disable_event_tracking_for_capture(&stream);
            let _metadata = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            if let Err(error) =
                stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            {
                restore_event_tracking_after_capture(&stream, restore);
                return Err(candle_core::Error::wrap(error).into());
            }
            let outputs = (0..HF_SLOTS)
                .map(|slot| captured.rows_with_dtype(slot, true))
                .collect::<Result<Vec<_>>>();
            let graph = if outputs.is_ok() {
                CudaGraphHandle::end_capture(&stream)
            } else {
                end_cuda_capture_discard(&stream);
                Ok(None)
            };
            restore_event_tracking_after_capture(&stream, restore);
            drop(_metadata);
            let outputs = outputs?;
            let graph = graph?.context("HF Engram decode capture produced no graph")?;
            drop(scope);
            graph.upload()?;

            for (round, prefill_tokens) in [4096usize, 8193, 10240].into_iter().enumerate() {
                let prefill =
                    fetcher.begin_in(PREFILL_RING, hf_picks(prefill_tokens, round as u64 + 10))?;
                for slot in 0..HF_SLOTS {
                    prefill.rows_with_dtype(slot, true)?;
                }
                let rows = hf_picks(1, round as u64 + 30);
                let staged = fetcher.begin_in(GRAPH_RING, rows.clone())?;
                staged.wait()?;
                staged.upload_to_device(&device)?;
                graph.launch()?;
                staged.note_reads(&device)?;
                device.synchronize()?;
                for (slot, output) in outputs.iter().enumerate() {
                    let expected: Vec<u16> = table
                        .read(slot, &rows[slot])?
                        .into_iter()
                        .map(|v| f16::from_f32(v).to_bits())
                        .collect();
                    let got: Vec<u16> = output
                        .flatten_all()?
                        .to_vec1::<f16>()?
                        .into_iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(got, expected, "{fmt:?} round {round} slot {slot}");
                }
            }
        }
        Ok(())
    }
}
