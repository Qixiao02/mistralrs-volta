use std::{ffi::c_void, sync::Arc};

use candle_core::{
    cuda::cudarc::driver::{result as driver, sys, CudaContext, CudaEvent, PinnedHostSlice},
    Error, Result,
};

use crate::gguf::{
    archive::MappedExpertRows,
    expert_copy::{destination_runs, ExpertCopySpan},
};

const MAX_JOBS: usize = 48;
const SLOTS: usize = 2;
const MAX_PLANE_BYTES: usize = 852_480;
const SLAB_BYTES: usize = MAX_JOBS * MAX_PLANE_BYTES * 3;
pub(crate) const PINNED_BYTES: usize = SLOTS * SLAB_BYTES;

unsafe extern "C" {
    fn mistralrs_v100_dsv41_raw_expert_tile(
        bank: *mut u8,
        bank_bytes: usize,
        slot_stride: usize,
        bank_slots: u32,
        rows: u32,
        row_bytes: u32,
        destinations: *const u32,
        count: u32,
        stream: sys::CUstream,
    ) -> i32;
}

#[derive(Default)]
pub(crate) struct Transfer {
    pub fills: u64,
    pub bytes: u64,
    pub copies: u64,
}

pub(crate) struct Batch<'a> {
    pub source: &'a [MappedExpertRows; 3],
    pub destinations: [Option<u64>; 3],
    pub slots: usize,
    pub spans: &'a [ExpertCopySpan],
    pub stream: sys::CUstream,
    pub coalesce_destinations: bool,
}

#[derive(Clone, Copy)]
enum Completion {
    Idle,
    Event,
    Unfenced,
}

struct Slot {
    slab: PinnedHostSlice<u8>,
    complete: CudaEvent,
    state: Completion,
}

impl Slot {
    fn new(context: &Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            slab: unsafe { context.alloc_pinned_with_flags(SLAB_BYTES, 0) }.map_err(Error::wrap)?,
            complete: context
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(Error::wrap)?,
            state: Completion::Idle,
        })
    }

    fn reclaim(&mut self) -> Result<()> {
        if matches!(self.state, Completion::Event) {
            if !self.complete.try_is_complete().map_err(Error::wrap)? {
                self.complete.synchronize().map_err(Error::wrap)?;
            }
            self.state = Completion::Idle;
        }
        Ok(())
    }

    fn submit(&mut self, batch: &Batch<'_>, slots: &[u32]) -> Result<Transfer> {
        let slab = self.slab.as_mut_ptr().map_err(Error::wrap)?;
        let mut offset = 0usize;
        let mut stats = Transfer {
            fills: slots.len() as u64,
            ..Default::default()
        };
        for (source, destination) in batch.source.iter().zip(batch.destinations) {
            let Some(destination) = destination else {
                continue;
            };
            let bytes = source.shape()[1] * source.row_bytes();
            for run in destination_runs(batch.spans, batch.coalesce_destinations) {
                let start = offset;
                for span in run {
                    for expert in span.expert..span.expert + span.count {
                        let encoded = source.expert(expert)?;
                        let end = offset
                            .checked_add(encoded.len())
                            .filter(|&end| end <= SLAB_BYTES)
                            .ok_or_else(|| {
                                Error::msg("mapped expert copy exceeds the staging slab")
                            })?;
                        // The fresh slab is uninitialized and reclaim fenced the previous DMA.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                encoded.as_ptr(),
                                slab.add(offset),
                                encoded.len(),
                            );
                        }
                        offset = end;
                    }
                }
                self.state = Completion::Unfenced;
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        destination + (run[0].slot * bytes) as u64,
                        slab.add(start).cast::<c_void>(),
                        offset - start,
                        batch.stream,
                    )
                }
                .result()
                .map_err(Error::wrap)?;
                stats.bytes += (offset - start) as u64;
                stats.copies += 1;
            }
        }
        // The transposes use only device memory, so the pinned slab can be reclaimed earlier.
        unsafe { driver::event::record(self.complete.cu_event(), batch.stream) }
            .map_err(Error::wrap)?;
        self.state = Completion::Event;

        for (source, destination) in batch.source.iter().zip(batch.destinations) {
            let Some(destination) = destination else {
                continue;
            };
            let rows = source.shape()[1];
            let width = source.row_bytes();
            let bytes = rows * width;
            let status = unsafe {
                mistralrs_v100_dsv41_raw_expert_tile(
                    destination as *mut u8,
                    batch.slots * bytes,
                    bytes,
                    batch.slots as u32,
                    rows as u32,
                    width as u32,
                    slots.as_ptr(),
                    slots.len() as u32,
                    batch.stream,
                )
            };
            if status != 0 {
                candle_core::bail!("mapped expert transpose failed with CUDA status {status}");
            }
        }
        Ok(stats)
    }
}

pub(crate) struct Ring {
    context: Arc<CudaContext>,
    slots: [Option<Slot>; SLOTS],
    next: usize,
    poisoned: bool,
}

impl Ring {
    pub(crate) fn new(context: Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            slots: [Some(Slot::new(&context)?), Some(Slot::new(&context)?)],
            context,
            next: 0,
            poisoned: false,
        })
    }

    pub(crate) fn submit(&mut self, batch: Batch<'_>) -> Result<Transfer> {
        if self.poisoned {
            candle_core::bail!("mapped expert staging ring is unusable after a failed transfer");
        }
        if batch.spans.is_empty() {
            return Ok(Transfer::default());
        }
        let mut slots = [0; MAX_JOBS];
        let mut count = 0;
        for span in batch.spans {
            let end = count + span.count;
            if end > MAX_JOBS || span.slot + span.count > batch.slots {
                candle_core::bail!("mapped expert copy descriptors exceed the staging ring");
            }
            for (offset, slot) in slots[count..end].iter_mut().enumerate() {
                *slot = (span.slot + offset) as u32;
            }
            count = end;
        }
        self.context.bind_to_thread().map_err(Error::wrap)?;
        let slot = self.slots[self.next].as_mut().unwrap();
        if let Err(error) = slot.reclaim() {
            self.poisoned = true;
            return Err(error);
        }
        match slot.submit(&batch, &slots[..count]) {
            Ok(stats) => {
                self.next = (self.next + 1) % SLOTS;
                Ok(stats)
            }
            Err(error) => {
                self.poisoned = true;
                // This must run on the submitter: the Candle stream may be CUDA's per-thread stream.
                if unsafe { driver::stream::synchronize(batch.stream) }.is_ok() {
                    slot.state = Completion::Idle;
                }
                Err(error)
            }
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        for slot in self.slots.iter_mut().filter_map(Option::take) {
            let safe = match slot.state {
                Completion::Idle => true,
                Completion::Event => slot.complete.synchronize().is_ok(),
                Completion::Unfenced => false,
            };
            if !safe {
                // The driver may still be reading the pinned bytes.
                std::mem::forget(slot);
            }
        }
    }
}
