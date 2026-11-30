use anyhow::{ensure, Context, Result};
use candle_core::Device;

use super::{Payload, Reservation, SnapshotStore};
use crate::models::deepseek41::dspark::{state_snapshot::DsparkSnapshotLayout, DsparkState};

#[derive(Clone)]
pub(in super::super) struct DraftSnapshotLease {
    payload: Payload,
}

pub(in super::super) struct PreparedDraftRestore<'a> {
    state: DsparkState,
    _cpu_staging: Option<Reservation>,
    _recovery: &'a DraftSnapshotLease,
}

impl SnapshotStore {
    pub(in super::super) fn prepare_draft_snapshot(
        &self,
        state: &DsparkState,
        layout: &DsparkSnapshotLayout,
    ) -> Result<Option<DraftSnapshotLease>> {
        if self.ram_budget == 0 {
            return Ok(None);
        }
        let sizes = layout.memory();
        let peak = sizes
            .serialized_bytes
            .checked_add(sizes.cuda_host_staging_bytes)
            .context("DSpark snapshot capture budget overflow")?;
        let Some(reservation) = self.memory.reserve(peak) else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(sizes.serialized_bytes)
            .context("reserving DSpark snapshot payload")?;
        ensure!(
            bytes.capacity() == sizes.serialized_bytes,
            "DSpark snapshot payload capacity exceeds its reservation"
        );
        bytes.resize(sizes.serialized_bytes, 0);
        state.snapshot_into(layout, &mut bytes)?;
        Ok(Some(DraftSnapshotLease {
            payload: reservation.into_payload(bytes)?,
        }))
    }
}

impl DraftSnapshotLease {
    pub(in super::super) fn prepare_restore(
        &self,
        layout: &DsparkSnapshotLayout,
        device: &Device,
    ) -> Result<Option<PreparedDraftRestore<'_>>> {
        ensure!(
            device.is_cuda() || (cfg!(test) && device.is_cpu()),
            "active DSpark restore requires CUDA"
        );
        let sizes = layout.memory();
        let staging_bytes = if device.is_cpu() {
            sizes.restored_window_bytes
        } else {
            sizes.cuda_host_staging_bytes
        };
        let Some(staging) = self.payload.memory.reserve(staging_bytes) else {
            return Ok(None);
        };
        let mut state = DsparkState::default();
        state.restore_snapshot(layout, &self.payload, device)?;
        Ok(Some(PreparedDraftRestore {
            state,
            _cpu_staging: device.is_cpu().then_some(staging),
            _recovery: self,
        }))
    }
}

impl PreparedDraftRestore<'_> {
    pub(in super::super) fn commit(self, live: &mut DsparkState) {
        *live = self.state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::dspark::WINDOW;
    use crate::pipeline::deepseek41::runner::kv_snapshot_store::HostUsage;

    const WIDTHS: [usize; 3] = [3, 4, 5];
    const END: usize = WINDOW + 5;

    fn usage(store: &SnapshotStore) -> HostUsage {
        *store.memory.usage.lock().unwrap()
    }

    fn bytes(state: &DsparkState, layout: &DsparkSnapshotLayout) -> Result<Vec<u8>> {
        let mut bytes = vec![0; layout.memory().serialized_bytes];
        state.snapshot_into(layout, &mut bytes)?;
        Ok(bytes)
    }

    #[test]
    fn capture_reserves_peak_and_charges_one_payload_until_last_reference() -> Result<()> {
        let layout = DsparkSnapshotLayout::for_test(Some(END), WIDTHS)?;
        let state = layout.test_state()?;
        let sizes = layout.memory();
        let peak = sizes.serialized_bytes + sizes.cuda_host_staging_bytes;
        let mut store = SnapshotStore::new(peak, None, 0)?;
        let competing = store.reserve(1).unwrap();
        assert!(store.prepare_draft_snapshot(&state, &layout)?.is_none());
        drop(competing);

        let lease = store.prepare_draft_snapshot(&state, &layout)?.unwrap();
        assert_eq!(lease.payload.capacity(), sizes.serialized_bytes);
        assert_eq!(usage(&store).peak_bytes, peak);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, lease.payload.capacity());
        let reference = lease.clone();
        drop(lease);
        assert!(store.reserve(peak).is_none());
        assert_eq!(usage(&store).payload_bytes, sizes.serialized_bytes);
        drop(reference);
        assert_eq!(usage(&store).payload_bytes, 0);
        assert!(store.reserve(peak).is_some());
        Ok(())
    }

    #[test]
    fn pinned_draft_and_prompt_lru_compete_in_the_same_budget() -> Result<()> {
        const PROMPT_KEY: [u8; 32] = [1; 32];
        let layout = DsparkSnapshotLayout::for_test(Some(END), WIDTHS)?;
        let state = layout.test_state()?;
        let sizes = layout.memory();
        let mut store = SnapshotStore::new(
            sizes.serialized_bytes + sizes.cuda_host_staging_bytes,
            None,
            0,
        )?;
        let prompt = store.reserve(1).unwrap().into_payload(vec![1])?;
        assert!(store.put(PROMPT_KEY, prompt));
        assert!(store.prepare_draft_snapshot(&state, &layout)?.is_none());
        assert!(store.get(&PROMPT_KEY).is_some());
        let pressure = store.reserve(sizes.cuda_host_staging_bytes + sizes.serialized_bytes);
        assert!(pressure.is_some());
        assert!(store.get(&PROMPT_KEY).is_none());
        drop(pressure);

        let lease = store.prepare_draft_snapshot(&state, &layout)?.unwrap();
        let prompt = store.reserve(1).unwrap().into_payload(vec![1])?;
        assert!(store.put(PROMPT_KEY, prompt));
        let pressure = store.reserve(sizes.cuda_host_staging_bytes).unwrap();
        assert!(store.get(&PROMPT_KEY).is_none());
        assert_eq!(usage(&store).payload_bytes, sizes.serialized_bytes);
        assert_eq!(lease.payload.as_slice(), bytes(&state, &layout)?);
        drop(pressure);
        Ok(())
    }

    #[test]
    fn prepared_restore_reserves_peak_until_abort_or_commit() -> Result<()> {
        let layout = DsparkSnapshotLayout::for_test(Some(END), WIDTHS)?;
        let source = layout.test_state()?;
        let sizes = layout.memory();
        let peak = sizes.serialized_bytes + sizes.restored_window_bytes;
        let mut store = SnapshotStore::new(peak, None, 0)?;
        let lease = store.prepare_draft_snapshot(&source, &layout)?.unwrap();
        let competing = store.reserve(1).unwrap();
        assert!(lease.prepare_restore(&layout, &Device::Cpu)?.is_none());
        drop(competing);

        let mut live = DsparkState::default();
        let prepared = lease.prepare_restore(&layout, &Device::Cpu)?.unwrap();
        assert_eq!(usage(&store).peak_bytes, peak);
        assert_eq!(usage(&store).reserved_bytes, sizes.restored_window_bytes);
        assert!(store.reserve(1).is_none());
        assert_eq!(live.end(), None);
        drop(prepared);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(live.end(), None);
        assert_eq!(usage(&store).payload_bytes, sizes.serialized_bytes);

        lease
            .prepare_restore(&layout, &Device::Cpu)?
            .unwrap()
            .commit(&mut live);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(bytes(&live, &layout)?, bytes(&source, &layout)?);
        assert_eq!(usage(&store).payload_bytes, sizes.serialized_bytes);
        drop(lease);
        assert!(store.reserve(peak).is_some());
        Ok(())
    }

    #[test]
    fn invalid_capture_or_restore_preserves_state_and_releases_staging() -> Result<()> {
        let layout = DsparkSnapshotLayout::for_test(Some(END), WIDTHS)?;
        let wrong = DsparkSnapshotLayout::for_test(Some(END + 1), WIDTHS)?;
        let source = layout.test_state()?;
        let before = bytes(&source, &layout)?;
        let sizes = layout.memory();
        let store = SnapshotStore::new(
            sizes.serialized_bytes + sizes.restored_window_bytes,
            None,
            0,
        )?;
        assert!(store.prepare_draft_snapshot(&source, &wrong).is_err());
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, 0);
        assert_eq!(bytes(&source, &layout)?, before);

        let lease = store.prepare_draft_snapshot(&source, &layout)?.unwrap();
        assert!(lease.prepare_restore(&wrong, &Device::Cpu).is_err());
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, sizes.serialized_bytes);
        assert_eq!(lease.payload.as_slice(), before);
        assert!(lease.prepare_restore(&layout, &Device::Cpu)?.is_some());
        assert_eq!(usage(&store).reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn allocation_capacity_error_releases_capture_reservation() -> Result<()> {
        let width = isize::MAX as usize / 5;
        let layout = DsparkSnapshotLayout::for_test(Some(1), [width; 3])?;
        let sizes = layout.memory();
        assert!(sizes.serialized_bytes > isize::MAX as usize);
        let peak = sizes.serialized_bytes + sizes.cuda_host_staging_bytes;
        let mut store = SnapshotStore::new(peak, None, 0)?;
        let result = store.prepare_draft_snapshot(&DsparkState::default(), &layout);
        assert!(
            matches!(result, Err(error) if error.to_string() == "reserving DSpark snapshot payload")
        );
        assert_eq!(usage(&store).peak_bytes, peak);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, 0);
        assert!(store.reserve(peak).is_some());
        Ok(())
    }

    #[test]
    fn disabled_ram_does_not_retain_a_draft_in_the_staging_budget() -> Result<()> {
        let layout = DsparkSnapshotLayout::for_test(Some(END), WIDTHS)?;
        let state = layout.test_state()?;
        let sizes = layout.memory();
        let store = SnapshotStore::with_host_budget(
            0,
            None,
            0,
            sizes.serialized_bytes + sizes.cuda_host_staging_bytes,
        )?;
        assert!(store.prepare_draft_snapshot(&state, &layout)?.is_none());
        assert_eq!(usage(&store).peak_bytes, 0);
        Ok(())
    }
}
