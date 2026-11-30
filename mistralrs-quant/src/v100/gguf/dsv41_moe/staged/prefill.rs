pub(super) const GROUP_EXPERTS: usize = 16;
pub(super) const BUFFER_COUNT: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Source {
    Host(usize),
    Bank(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CopySpan {
    source: Source,
    destination: usize,
    count: usize,
}

fn copy_spans(plan: &[Source]) -> Vec<CopySpan> {
    let mut spans: Vec<CopySpan> = Vec::with_capacity(plan.len());
    for (destination, source) in plan.iter().copied().enumerate() {
        if let Some(previous) = spans.last_mut() {
            let adjacent = match (previous.source, source) {
                (Source::Host(start), Source::Host(next))
                | (Source::Bank(start), Source::Bank(next)) => start + previous.count == next,
                _ => false,
            };
            if previous.destination + previous.count == destination && adjacent {
                previous.count += 1;
                continue;
            }
        }
        spans.push(CopySpan {
            source,
            destination,
            count: 1,
        });
    }
    spans
}

fn copy_plan(
    experts: &[u32],
    residency: &[u32],
    slots: usize,
    missing: u32,
) -> Option<Vec<Source>> {
    if experts.is_empty() || experts.len() > GROUP_EXPERTS {
        return None;
    }
    experts
        .iter()
        .map(|&expert| {
            let slot = *residency.get(expert as usize)?;
            if slot == missing {
                Some(Source::Host(expert as usize))
            } else {
                ((slot as usize) < slots).then_some(Source::Bank(slot as usize))
            }
        })
        .collect()
}

#[derive(Default)]
struct BufferState {
    batch: Option<usize>,
    count: usize,
    released: bool,
}

impl BufferState {
    fn reserve(&mut self, batch: usize, count: usize) -> bool {
        if count == 0 || count > GROUP_EXPERTS || (self.batch.is_some() && !self.released) {
            return false;
        }
        self.batch = Some(batch);
        self.count = count;
        self.released = false;
        true
    }

    fn ready(&self, batch: usize, count: usize) -> bool {
        self.batch == Some(batch) && self.count == count && !self.released
    }

    fn release(&mut self, batch: usize) -> bool {
        if self.batch != Some(batch) || self.released {
            return false;
        }
        self.released = true;
        true
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg(feature = "cuda")]
pub(super) struct DmaStats {
    pub h2d_bytes: u64,
    pub d2d_bytes: u64,
    pub h2d_copies: u64,
    pub d2d_copies: u64,
    pub experts: u64,
    pub cold_experts: u64,
    pub batches: u64,
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::{
        ffi::c_void,
        sync::{Arc, Once},
    };

    use candle_core::{
        cuda::cudarc::driver::{result as driver, sys, CudaEvent, CudaStream},
        DType, Error, Result, Tensor,
    };

    use super::super::{device::MISSING, HostBacking, StagedExperts};
    use super::{
        copy_plan, copy_spans, BufferState, CopySpan, DmaStats, Source, BUFFER_COUNT, GROUP_EXPERTS,
    };
    use crate::{gguf::expert_copy::ExpertCopySpan, v100::device_ptr};

    const COALESCE_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_COALESCE";
    const MAPPED_COALESCE_ENV: &str = "MISTRALRS_V100_DSV41_MAPPED_PREFILL_COALESCE";
    const UNUSED_PLANE_BYTES: usize = 1;
    static COALESCE_LOG: Once = Once::new();
    static MAPPED_COALESCE_LOG: Once = Once::new();

    pub(in super::super) struct HostCopyPlanes<'a> {
        pub(in super::super) host: [*const u8; 3],
        pub(in super::super) bank: [u64; 3],
        pub(in super::super) expert_bytes: [usize; 3],
        pub(in super::super) stream: &'a CudaStream,
    }

    fn copy_host_span(
        host: *const u8,
        bank: u64,
        expert_bytes: usize,
        span: ExpertCopySpan,
        stream: sys::CUstream,
    ) -> Result<usize> {
        let (source, destination, bytes) = span.byte_offsets(expert_bytes);
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                bank + destination as u64,
                host.add(source) as *const c_void,
                bytes,
                stream,
            )
        }
        .result()
        .map_err(Error::wrap)?;
        Ok(bytes)
    }

    pub(in super::super) fn enqueue_host_spans(
        planes: HostCopyPlanes<'_>,
        spans: &[ExpertCopySpan],
    ) -> Result<DmaStats> {
        planes
            .stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        enqueue_host_spans_on_stream(
            planes.host,
            planes.bank,
            planes.expert_bytes,
            0..planes.expert_bytes.len(),
            spans,
            planes.stream.cu_stream(),
        )
    }

    pub(in super::super) fn enqueue_host_spans_on_stream(
        host: [*const u8; 3],
        bank: [u64; 3],
        expert_bytes: [usize; 3],
        plane_range: std::ops::Range<usize>,
        spans: &[ExpertCopySpan],
        stream: sys::CUstream,
    ) -> Result<DmaStats> {
        let mut stats = DmaStats::default();
        for plane in plane_range {
            for &span in spans {
                let bytes =
                    copy_host_span(host[plane], bank[plane], expert_bytes[plane], span, stream)?;
                stats.h2d_bytes += bytes as u64;
                stats.h2d_copies += 1;
            }
        }
        stats.cold_experts = spans.iter().map(|span| span.count as u64).sum();
        stats.batches = 1;
        Ok(stats)
    }

    struct Buffer {
        planes: [Tensor; 3],
        ptrs: [u64; 3],
        ready: CudaEvent,
        consumed: CudaEvent,
        state: BufferState,
    }

    impl Buffer {
        fn new(cache: &StagedExperts, stream: &CudaStream, selected: [bool; 3]) -> Result<Self> {
            let planes = std::array::from_fn::<_, 3, _>(|plane| unsafe {
                let bytes = if selected[plane] {
                    cache.expert_bytes[plane]
                } else {
                    UNUSED_PLANE_BYTES
                };
                Tensor::empty((GROUP_EXPERTS, bytes), DType::U8, cache.bank[0].device())
            });
            let [gate, up, down] = planes;
            let planes = [gate?, up?, down?];
            let ptrs = [
                device_ptr::<u8>(&planes[0])?,
                device_ptr::<u8>(&planes[1])?,
                device_ptr::<u8>(&planes[2])?,
            ];
            Ok(Self {
                planes,
                ptrs,
                ready: stream.context().new_event(None).map_err(Error::wrap)?,
                consumed: stream.context().new_event(None).map_err(Error::wrap)?,
                state: BufferState::default(),
            })
        }
    }

    struct Resources {
        host: HostBacking,
        _bank: [Tensor; 3],
        host_ptrs: Option<[*const u8; 3]>,
        bank_ptrs: [u64; 3],
        buffers: [Buffer; BUFFER_COUNT],
        _allocated: CudaEvent,
    }

    pub(in super::super) struct Transport {
        compute: Arc<CudaStream>,
        copy: sys::CUstream,
        resources: Option<Resources>,
        expert_bytes: [usize; 3],
        experts: usize,
        slots: usize,
        coalesce: bool,
        mapped_coalesce: bool,
        selected: [bool; 3],
        drained: bool,
        stats: DmaStats,
    }

    impl Transport {
        pub(in super::super) fn new(cache: &StagedExperts) -> Result<Self> {
            Self::new_planes(cache, [true; 3])
        }

        pub(in super::super) fn new_planes(
            cache: &StagedExperts,
            selected: [bool; 3],
        ) -> Result<Self> {
            let compute = cache.bank[0].device().as_cuda_device()?.cuda_stream();
            crate::v100::gguf::uncaptured(&compute)?;
            let coalesce = std::env::var_os(COALESCE_ENV).is_some_and(|value| value == "1");
            let mapped_coalesce = cache.host.is_mapped()
                && std::env::var_os(MAPPED_COALESCE_ENV).is_some_and(|value| value == "1");
            let host_ptrs = match &cache.host {
                HostBacking::Pinned(host) => {
                    let [gate, up, down] = host.each_ref().map(|plane| plane.host_ptr());
                    Some([gate?, up?, down?])
                }
                HostBacking::Mapped { .. } => None,
            };
            let bank_ptrs = [
                device_ptr::<u8>(&cache.bank[0])?,
                device_ptr::<u8>(&cache.bank[1])?,
                device_ptr::<u8>(&cache.bank[2])?,
            ];
            let buffers = [
                Buffer::new(cache, &compute, selected)?,
                Buffer::new(cache, &compute, selected)?,
            ];
            let allocated = compute.record_event(None).map_err(Error::wrap)?;
            compute.context().bind_to_thread().map_err(Error::wrap)?;
            // Raw streams leave cudarc's allocation tracking policy unchanged.
            let copy = driver::stream::create(driver::stream::StreamKind::NonBlocking)
                .map_err(Error::wrap)?;
            let transport = Self {
                compute,
                copy,
                resources: Some(Resources {
                    host: cache.host.clone(),
                    _bank: cache.bank.clone(),
                    host_ptrs,
                    bank_ptrs,
                    buffers,
                    _allocated: allocated,
                }),
                expert_bytes: cache.expert_bytes,
                experts: cache.experts,
                slots: cache.bank[0].elem_count() / cache.expert_bytes[0],
                coalesce,
                mapped_coalesce,
                selected,
                drained: false,
                stats: DmaStats::default(),
            };
            let allocated = &transport.resources.as_ref().unwrap()._allocated;
            unsafe {
                driver::stream::wait_event(
                    copy,
                    allocated.cu_event(),
                    sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                )
            }
            .map_err(Error::wrap)?;
            if coalesce {
                COALESCE_LOG.call_once(|| {
                    tracing::info!("DeepSeek-V4.1 prefill DMA coalesce enabled");
                });
            }
            if mapped_coalesce {
                MAPPED_COALESCE_LOG.call_once(|| {
                    tracing::info!("DeepSeek-V4.1 mapped prefill destination coalescing enabled");
                });
            }
            Ok(transport)
        }

        pub(in super::super) fn prefetch(
            &mut self,
            batch: usize,
            experts: &[u32],
            residency: &[u32],
        ) -> Result<()> {
            if residency.len() != self.experts {
                candle_core::bail!("prefill residency shape differs from the expert stack");
            }
            let plan = copy_plan(experts, residency, self.slots, MISSING)
                .ok_or_else(|| Error::msg("unsupported prefill expert copy plan"))?;
            self.compute
                .context()
                .bind_to_thread()
                .map_err(Error::wrap)?;
            let resources = self.resources.as_mut().unwrap();
            let buffer = &mut resources.buffers[batch % BUFFER_COUNT];
            let reused = buffer.state.batch.is_some();
            if !buffer.state.reserve(batch, experts.len()) {
                candle_core::bail!("prefill buffer is still in use");
            }
            self.drained = false;
            if reused {
                unsafe {
                    driver::stream::wait_event(
                        self.copy,
                        buffer.consumed.cu_event(),
                        sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                    )
                }
                .map_err(Error::wrap)?;
            }
            if resources.host.is_mapped() {
                let cold = if self.coalesce {
                    copy_spans(&plan)
                } else {
                    plan.iter()
                        .copied()
                        .enumerate()
                        .map(|(destination, source)| CopySpan {
                            destination,
                            source,
                            count: 1,
                        })
                        .collect()
                };
                let spans = cold
                    .into_iter()
                    .filter_map(|span| match span.source {
                        Source::Host(expert) => Some(ExpertCopySpan {
                            expert,
                            slot: span.destination,
                            count: span.count,
                        }),
                        Source::Bank(_) => None,
                    })
                    .collect::<Vec<_>>();
                let destinations =
                    std::array::from_fn(|plane| self.selected[plane].then_some(buffer.ptrs[plane]));
                let stats = resources.host.submit_mapped(
                    destinations,
                    GROUP_EXPERTS,
                    &spans,
                    self.copy,
                    self.mapped_coalesce,
                )?;
                self.stats.h2d_bytes += stats.bytes;
                self.stats.h2d_copies += stats.copies;
            }
            let mut transfer = |plane: usize, span: CopySpan| -> Result<()> {
                if !self.selected[plane] {
                    return Ok(());
                }
                let expert_bytes = self.expert_bytes[plane];
                let bytes = span.count * expert_bytes;
                let dst = buffer.ptrs[plane] + (span.destination * expert_bytes) as u64;
                match span.source {
                    Source::Host(expert) => {
                        let Some(host_ptrs) = resources.host_ptrs else {
                            return Ok(());
                        };
                        copy_host_span(
                            host_ptrs[plane],
                            buffer.ptrs[plane],
                            expert_bytes,
                            ExpertCopySpan {
                                expert,
                                slot: span.destination,
                                count: span.count,
                            },
                            self.copy,
                        )?;
                        self.stats.h2d_bytes += bytes as u64;
                        self.stats.h2d_copies += 1;
                    }
                    Source::Bank(slot) => {
                        let src = resources.bank_ptrs[plane] + (slot * expert_bytes) as u64;
                        unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.copy) }
                            .result()
                            .map_err(Error::wrap)?;
                        self.stats.d2d_bytes += bytes as u64;
                        self.stats.d2d_copies += 1;
                    }
                }
                Ok(())
            };
            if self.coalesce {
                let spans = copy_spans(&plan);
                for plane in 0..self.expert_bytes.len() {
                    for &span in &spans {
                        transfer(plane, span)?;
                    }
                }
            } else {
                for (destination, source) in plan.iter().copied().enumerate() {
                    for plane in 0..self.expert_bytes.len() {
                        transfer(
                            plane,
                            CopySpan {
                                source,
                                destination,
                                count: 1,
                            },
                        )?;
                    }
                }
            }
            unsafe { driver::event::record(buffer.ready.cu_event(), self.copy) }
                .map_err(Error::wrap)?;
            self.stats.experts += experts.len() as u64;
            self.stats.cold_experts += plan
                .iter()
                .filter(|source| matches!(source, Source::Host(_)))
                .count() as u64;
            self.stats.batches += 1;
            Ok(())
        }

        pub(in super::super) fn ready(&self, batch: usize, count: usize) -> Result<[Tensor; 3]> {
            let buffer = &self.resources.as_ref().unwrap().buffers[batch % BUFFER_COUNT];
            if !buffer.state.ready(batch, count) {
                candle_core::bail!("prefill buffer does not contain the requested batch");
            }
            self.compute.wait(&buffer.ready).map_err(Error::wrap)?;
            let [gate, up, down] = buffer.planes.each_ref().map(|p| p.narrow(0, 0, count));
            Ok([gate?, up?, down?])
        }

        pub(in super::super) fn consumed(&mut self, batch: usize) -> Result<()> {
            let buffer = &mut self.resources.as_mut().unwrap().buffers[batch % BUFFER_COUNT];
            if buffer.state.batch != Some(batch) || buffer.state.released {
                candle_core::bail!("prefill buffer completion belongs to another batch");
            }
            buffer.consumed.record(&self.compute).map_err(Error::wrap)?;
            assert!(buffer.state.release(batch));
            Ok(())
        }

        pub(in super::super) fn finish_success(&mut self, single_fence: bool) -> Result<()> {
            if !single_fence {
                return self.finish();
            }
            if self.drained {
                return Ok(());
            }
            self.compute.synchronize().map_err(Error::wrap)?;
            unsafe { sys::cuStreamQuery(self.copy) }
                .result()
                .map_err(Error::wrap)?;
            self.drained = true;
            Ok(())
        }

        pub(in super::super) fn finish(&mut self) -> Result<()> {
            if self.drained {
                return Ok(());
            }
            let copied = self
                .compute
                .context()
                .bind_to_thread()
                .and_then(|()| unsafe { driver::stream::synchronize(self.copy) });
            let computed = self.compute.synchronize();
            copied.map_err(Error::wrap)?;
            computed.map_err(Error::wrap)?;
            self.drained = true;
            Ok(())
        }

        pub(in super::super) fn stats(&self) -> DmaStats {
            self.stats
        }
    }

    impl Drop for Transport {
        fn drop(&mut self) {
            if let Err(error) = self.finish() {
                tracing::error!("prefill DMA completion failed: {error}");
                // A failed fence cannot authorize freeing in-flight host or device allocations.
                if let Some(resources) = self.resources.take() {
                    std::mem::forget(resources);
                }
            }
            let destroyed = self
                .compute
                .context()
                .bind_to_thread()
                .and_then(|()| unsafe { driver::stream::destroy(self.copy) });
            if let Err(error) = destroyed {
                tracing::error!("prefill DMA stream teardown failed: {error}");
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub(super) use cuda::{
    enqueue_host_spans, enqueue_host_spans_on_stream, HostCopyPlanes, Transport,
};

#[cfg(test)]
mod tests {
    use super::*;

    const MISSING: u32 = u32::MAX;
    const PLANE_BYTES: [usize; 3] = [13, 13, 29];

    #[test]
    fn spans_only_join_adjacent_sources_of_the_same_kind() {
        let plan = [
            Source::Bank(7),
            Source::Bank(8),
            Source::Bank(10),
            Source::Bank(9),
            Source::Host(10),
            Source::Host(11),
            Source::Host(13),
            Source::Host(13),
        ];
        assert_eq!(
            copy_spans(&plan),
            vec![
                CopySpan {
                    source: Source::Bank(7),
                    destination: 0,
                    count: 2
                },
                CopySpan {
                    source: Source::Bank(10),
                    destination: 2,
                    count: 1
                },
                CopySpan {
                    source: Source::Bank(9),
                    destination: 3,
                    count: 1
                },
                CopySpan {
                    source: Source::Host(10),
                    destination: 4,
                    count: 2
                },
                CopySpan {
                    source: Source::Host(13),
                    destination: 6,
                    count: 1
                },
                CopySpan {
                    source: Source::Host(13),
                    destination: 7,
                    count: 1
                },
            ]
        );
        assert!(copy_spans(&[]).is_empty());
    }

    #[test]
    fn spans_preserve_mixed_hot_cold_partial_and_full_group_bytes() {
        let mut residency = vec![MISSING; 48];
        for (expert, slot) in [
            (1, 7),
            (2, 8),
            (3, 10),
            (4, 9),
            (5, 11),
            (20, 0),
            (21, 1),
            (22, 2),
            (30, 5),
            (31, 6),
        ] {
            residency[expert] = slot;
        }
        let cases = [
            (vec![7, 8, 9, 10, 11], 1),
            (vec![20, 21, 22], 1),
            (vec![1, 2, 3, 4, 5], 4),
            (vec![7, 8, 20, 21, 10, 12, 30, 31], 5),
            (vec![20, 20, 7, 7, 8], 4),
            ((32..48).collect(), 1),
        ];
        let before = residency.clone();
        for (experts, expected_spans) in cases {
            let plan = copy_plan(&experts, &residency, 12, MISSING).unwrap();
            let spans = copy_spans(&plan);
            assert_eq!(spans.len(), expected_spans);
            let expanded: Vec<_> = spans
                .iter()
                .flat_map(|span| {
                    (0..span.count).map(move |offset| {
                        (
                            span.destination + offset,
                            match span.source {
                                Source::Host(index) => Source::Host(index + offset),
                                Source::Bank(index) => Source::Bank(index + offset),
                            },
                        )
                    })
                })
                .collect();
            assert_eq!(
                expanded,
                plan.iter().copied().enumerate().collect::<Vec<_>>()
            );
            for bytes in PLANE_BYTES {
                let host: Vec<_> = (0..48 * bytes)
                    .map(|index| (index * 19 + index / 11) as u8)
                    .collect();
                let bank: Vec<_> = (0..12 * bytes)
                    .map(|index| (index * 7 + index / 3) as u8)
                    .collect();
                let mut expected = vec![0; GROUP_EXPERTS * bytes];
                let mut actual = expected.clone();
                for (destination, source) in plan.iter().copied().enumerate() {
                    let (data, start) = match source {
                        Source::Host(index) => (&host, index * bytes),
                        Source::Bank(index) => (&bank, index * bytes),
                    };
                    expected[destination * bytes..(destination + 1) * bytes]
                        .copy_from_slice(&data[start..start + bytes]);
                }
                for span in &spans {
                    let (data, start) = match span.source {
                        Source::Host(index) => (&host, index * bytes),
                        Source::Bank(index) => (&bank, index * bytes),
                    };
                    let count = span.count * bytes;
                    actual[span.destination * bytes..span.destination * bytes + count]
                        .copy_from_slice(&data[start..start + count]);
                }
                assert_eq!(actual, expected);
                for host_source in [false, true] {
                    let original_bytes = plan
                        .iter()
                        .filter(|source| matches!(source, Source::Host(_)) == host_source)
                        .count()
                        * bytes;
                    let merged_bytes = spans
                        .iter()
                        .filter(|span| matches!(span.source, Source::Host(_)) == host_source)
                        .map(|span| span.count * bytes)
                        .sum::<usize>();
                    assert_eq!(merged_bytes, original_bytes);
                }
            }
        }
        assert_eq!(residency, before);
    }

    #[test]
    fn mixed_sources_preserve_encoded_bytes_without_residency_changes() {
        let mut residency = vec![MISSING; 37];
        for (slot, expert) in [2, 5, 9, 17].into_iter().enumerate() {
            residency[expert] = slot as u32;
        }
        let before = residency.clone();
        let experts = [17, 0, 5, 36, 9, 2, 0];
        let plan = copy_plan(&experts, &residency, 4, MISSING).unwrap();
        assert_eq!(plan[0], Source::Bank(3));
        assert_eq!(plan[1], Source::Host(0));
        for bytes in PLANE_BYTES {
            let host: Vec<_> = (0..37 * bytes).map(|i| (i * 19 + i / 11) as u8).collect();
            let mut bank = vec![0; 4 * bytes];
            for (expert, &slot) in residency.iter().enumerate() {
                if slot != MISSING {
                    bank[slot as usize * bytes..(slot as usize + 1) * bytes]
                        .copy_from_slice(&host[expert * bytes..(expert + 1) * bytes]);
                }
            }
            let bank_before = bank.clone();
            let mut staging = vec![0; GROUP_EXPERTS * bytes];
            for (destination, source) in plan.iter().enumerate() {
                let raw = match *source {
                    Source::Host(expert) => &host[expert * bytes..(expert + 1) * bytes],
                    Source::Bank(slot) => &bank[slot * bytes..(slot + 1) * bytes],
                };
                staging[destination * bytes..(destination + 1) * bytes].copy_from_slice(raw);
            }
            for (destination, &expert) in experts.iter().enumerate() {
                assert_eq!(
                    &staging[destination * bytes..(destination + 1) * bytes],
                    &host[expert as usize * bytes..(expert as usize + 1) * bytes]
                );
            }
            assert_eq!(bank, bank_before);
        }
        assert_eq!(residency, before);
    }

    #[test]
    fn copy_plan_rejects_empty_oversized_and_out_of_bounds_sources() {
        let mut residency = vec![MISSING; 32];
        assert!(copy_plan(&[], &residency, 4, MISSING).is_none());
        assert!(copy_plan(&[0; GROUP_EXPERTS + 1], &residency, 4, MISSING).is_none());
        assert!(copy_plan(&[32], &residency, 4, MISSING).is_none());
        residency[1] = 4;
        assert!(copy_plan(&[0, 1], &residency, 4, MISSING).is_none());
        assert!(copy_plan(&[0; GROUP_EXPERTS], &residency, 4, MISSING).is_some());
    }

    #[test]
    fn two_buffers_require_completion_before_reuse() {
        let mut buffers: [BufferState; BUFFER_COUNT] =
            std::array::from_fn(|_| BufferState::default());
        assert!(buffers[0].reserve(0, GROUP_EXPERTS));
        assert!(buffers[1].reserve(1, 3));
        assert!(!buffers[0].reserve(2, GROUP_EXPERTS));
        assert!(!buffers[0].ready(2, GROUP_EXPERTS));
        assert!(!buffers[1].ready(1, 4));
        assert!(!buffers[0].release(2));
        assert!(buffers[0].release(0));
        assert!(!buffers[0].release(0));
        assert!(buffers[0].reserve(2, GROUP_EXPERTS));
        assert!(!buffers[0].ready(0, GROUP_EXPERTS));
        assert!(buffers[0].ready(2, GROUP_EXPERTS));
        assert!(buffers[1].ready(1, 3));
    }
}
