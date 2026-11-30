use std::sync::{Mutex, MutexGuard, TryLockError};

use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;

use super::{Payload, Reservation, SnapshotStore};
use crate::models::deepseek41::{
    dspark::{state_snapshot::DsparkSnapshotLayout, DsparkState},
    dspark_taps::{snapshot::ActiveTapLayout, DsparkTaps},
    model::Deepseek41Model,
    state::{
        active_snapshot::{ActiveTargetHostCharge, ActiveTargetLayout, PreparedActiveTarget},
        SeqState,
    },
};

#[cfg(any(feature = "cuda", test))]
const RESTORE_VRAM_RESERVE: usize = 512 * 1024 * 1024;
#[cfg(any(feature = "cuda", test))]
const RESTORE_TRIM_SLACK: usize = 64 * 1024 * 1024;

pub(in super::super) struct ActiveRankSource<'a> {
    pub(in super::super) target: &'a SeqState,
    pub(in super::super) draft: &'a DsparkState,
    pub(in super::super) draft_layout: DsparkSnapshotLayout,
    pub(in super::super) device: &'a Device,
    pub(in super::super) hidden_size: usize,
    pub(in super::super) capacity_positions: usize,
}

struct ActiveRankLayout {
    target: ActiveTargetLayout,
    draft: DsparkSnapshotLayout,
    taps: ActiveTapLayout,
    position: usize,
    capacity_positions: usize,
    draft_offset: usize,
    tap_offset: usize,
    serialized_bytes: usize,
    #[cfg(feature = "cuda")]
    restore_device_bytes: usize,
}

impl ActiveRankLayout {
    fn new(source: ActiveRankSource<'_>, taps: &DsparkTaps) -> Result<Self> {
        let position = source.target.position;
        ensure!(
            position > 0
                && position <= source.capacity_positions
                && source.draft.end() == Some(position),
            "active DSpark target and draft must share a committed position"
        );
        let target = source.target.active_target_layout()?;
        let taps = taps.active_snapshot_layout(position, source.hidden_size)?;
        let draft_offset = target.serialized_bytes;
        let tap_offset = add(draft_offset, source.draft_layout.memory().serialized_bytes)?;
        let serialized_bytes = add(tap_offset, taps.serialized_bytes)?;
        #[cfg(feature = "cuda")]
        let restore_device_bytes = add(
            add(
                source.target.kv_allocation_bytes(),
                source.draft_layout.memory().restored_window_bytes,
            )?,
            target.transfer_bytes,
        )?;
        Ok(Self {
            target,
            draft: source.draft_layout,
            taps,
            position,
            capacity_positions: source.capacity_positions,
            draft_offset,
            tap_offset,
            serialized_bytes,
            #[cfg(feature = "cuda")]
            restore_device_bytes,
        })
    }

    fn transfer_bytes(&self) -> usize {
        self.target
            .transfer_bytes
            .max(self.draft.memory().cuda_host_staging_bytes)
            .max(self.taps.transfer_bytes)
    }

    fn restore_staging_bytes(&self, device: &Device) -> Result<usize> {
        if device.is_cpu() {
            let retained = add(
                self.draft.memory().restored_window_bytes,
                self.taps.serialized_bytes,
            )?;
            add(retained, self.target.restore_host_bytes())
        } else {
            Ok(self.transfer_bytes().max(self.target.history_bytes))
        }
    }
}

pub(in super::super) struct ActiveRankLease {
    payload: Payload,
    layout: ActiveRankLayout,
    restore_staging: Mutex<Reservation>,
}

pub(in super::super) struct PreparedActiveRank<'a> {
    target: PreparedActiveTarget<RestoreCharge>,
    draft: DsparkState,
    taps: DsparkTaps,
    // Release the guard after dropping every temporary state.
    _staging: MutexGuard<'a, Reservation>,
}

struct RestoreCharge;

impl ActiveTargetHostCharge for RestoreCharge {
    // Keep capacity charged across restore attempts and aborts.
    fn shrink_to(&mut self, _bytes: usize) {}
}

impl SnapshotStore {
    pub(in super::super) fn capture_active_rank(
        &mut self,
        source: ActiveRankSource<'_>,
    ) -> Result<Option<ActiveRankLease>> {
        if self.ram_budget == 0 {
            return Ok(None);
        }
        let target_state = source.target;
        let draft_state = source.draft;
        let device = source.device;
        ensure!(
            device.is_cuda() || (cfg!(test) && device.is_cpu()),
            "active DSpark rank capture requires CUDA"
        );
        let taps = target_state
            .dspark_taps
            .as_ref()
            .context("active DSpark target is missing committed taps")?;
        let layout = ActiveRankLayout::new(source, taps)?;
        // CUDA capture uses the same sequential transfer buffers. CPU capture copies directly.
        let staging_bytes = layout.restore_staging_bytes(device)?;
        let peak = add(layout.serialized_bytes, staging_bytes)?;
        let Some(mut reservation) = self.reserve_active(peak) else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(layout.serialized_bytes)
            .context("reserving active DSpark rank payload")?;
        ensure!(
            bytes.capacity() == layout.serialized_bytes,
            "active DSpark rank payload exceeds its reservation"
        );
        bytes.resize(layout.serialized_bytes, 0);
        let (target, draft_and_taps) = bytes.split_at_mut(layout.draft_offset);
        let (draft, tap_bytes) =
            draft_and_taps.split_at_mut(layout.tap_offset - layout.draft_offset);
        target_state.capture_active_target(&layout.target, target)?;
        draft_state.snapshot_into(&layout.draft, draft)?;
        taps.capture_active_snapshot(&layout.taps, tap_bytes)?;
        let restore_staging = Mutex::new(reservation.split_off(staging_bytes));
        Ok(Some(ActiveRankLease {
            payload: reservation.into_payload(bytes)?,
            layout,
            restore_staging,
        }))
    }
}

impl ActiveRankLease {
    pub(in super::super) fn prepare_restore(
        &self,
        model: &Deepseek41Model,
    ) -> Result<Option<PreparedActiveRank<'_>>> {
        let device = &model.device;
        ensure!(
            device.is_cuda() || (cfg!(test) && device.is_cpu()),
            "active DSpark rank restore requires CUDA"
        );
        let layout = &self.layout;
        #[cfg(feature = "cuda")]
        if !cuda_restore_ready(device, layout.restore_device_bytes)? {
            return Ok(None);
        }
        let staging = match self.restore_staging.try_lock() {
            Ok(staging) => staging,
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Poisoned(_)) => bail!("active DSpark restore staging is poisoned"),
        };
        ensure!(
            layout.restore_staging_bytes(device)? == staging.bytes,
            "active DSpark restore does not match its staging reservation"
        );
        let mut draft = DsparkState::default();
        draft.restore_snapshot(
            &layout.draft,
            &self.payload[layout.draft_offset..layout.tap_offset],
            device,
        )?;
        let taps = DsparkTaps::restore_active_snapshot(
            &layout.taps,
            &self.payload[layout.tap_offset..],
            device,
            layout.position,
            model.config.hidden_size,
        )?;
        let target = model
            .prepare_active_target(
                &layout.target,
                &self.payload[..layout.draft_offset],
                layout.capacity_positions,
                |requested| (requested <= staging.bytes).then_some(RestoreCharge),
            )?
            .context("active DSpark target exceeded its compound staging reservation")?;
        Ok(Some(PreparedActiveRank {
            target,
            draft,
            taps,
            _staging: staging,
        }))
    }
}

#[cfg(any(feature = "cuda", test))]
fn restore_trim_target(
    available: usize,
    reserved: usize,
    used: usize,
    restore: usize,
) -> Option<usize> {
    let deficit = RESTORE_VRAM_RESERVE
        .checked_sub(available)
        .filter(|&bytes| bytes != 0)?;
    let cached = reserved.saturating_sub(used);
    if cached.checked_sub(deficit)? < restore {
        return None;
    }
    // Trim rounds to allocator pages, so ask for more than the bare deficit when possible.
    Some(reserved - cached.min(deficit + RESTORE_TRIM_SLACK))
}

#[cfg(feature = "cuda")]
fn cuda_restore_ready(device: &Device, restore: usize) -> Result<bool> {
    use super::super::kv_reclaim::capture_active;
    use crate::utils::memory_usage::{CudaAllocatorSnapshot, MemoryUsage};

    let query = || MemoryUsage.query_cuda_allocator(device);
    let Some(mut memory) = query()? else {
        return Ok(true);
    };
    if memory.available < RESTORE_VRAM_RESERVE {
        let trim_target = |memory: &CudaAllocatorSnapshot| {
            let pool = memory.async_pool?.current;
            restore_trim_target(memory.available, pool.reserved, pool.used, restore)
        };
        if trim_target(&memory).is_none() || capture_active(device)? {
            return Ok(false);
        }
        MemoryUsage.synchronize_cuda_context(device)?;
        memory = query()?.context("CUDA allocator disappeared during active KV restore")?;
        if memory.available < RESTORE_VRAM_RESERVE {
            let Some(target) = trim_target(&memory) else {
                return Ok(false);
            };
            if capture_active(device)? {
                return Ok(false);
            }
            MemoryUsage.trim_cuda_memory_pool(device, target)?;
            memory = query()?.context("CUDA allocator disappeared after active KV trim")?;
        }
    }
    let cached = memory.async_pool.map_or(0, |pool| pool.current.cached());
    Ok(memory
        .available
        .checked_sub(RESTORE_VRAM_RESERVE)
        .is_some_and(|free| free.saturating_add(cached) >= restore))
}

impl PreparedActiveRank<'_> {
    pub(in super::super) fn publish<R>(
        self,
        publish: impl FnOnce(SeqState, DsparkState) -> R,
    ) -> R {
        let Self {
            target,
            draft,
            taps,
            _staging,
        } = self;
        target.commit(|mut fresh_target| {
            fresh_target.dspark_taps = Some(taps);
            publish(fresh_target, draft)
        })
    }

    pub(in super::super) fn commit(
        self,
        target: &mut SeqState,
        draft: &mut DsparkState,
    ) -> (SeqState, DsparkState) {
        self.publish(|fresh_target, fresh_draft| {
            (
                std::mem::replace(target, fresh_target),
                std::mem::replace(draft, fresh_draft),
            )
        })
    }
}

fn add(first: usize, second: usize) -> Result<usize> {
    first
        .checked_add(second)
        .context("active DSpark rank snapshot is too large")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::models::deepseek41::{
        config::SegmentSpec,
        dspark_taps::{DRAFT_WINDOW, TAP_LAYERS, VERIFY_ROWS},
        tests::model,
    };
    use crate::pipeline::deepseek41::runner::kv_snapshot_store::HostUsage;

    const POSITION: usize = DRAFT_WINDOW + VERIFY_ROWS + 9;
    const CAPACITY: usize = POSITION + 64;
    const DRAFT_WIDTHS: [usize; 3] = [3, 4, 5];
    const PREFIX_KEY: [u8; 32] = [1; 32];
    const PREFIX_BYTES: [u8; 1] = [7];

    fn fixture() -> Result<(Deepseek41Model, SeqState, DsparkState)> {
        let model = model(SegmentSpec::whole(6), 9);
        let mut target = model.new_state(CAPACITY)?;
        target.account_device_step(POSITION)?;
        target.ngram_history = (0..POSITION as u32).map(|token| u32::MAX - token).collect();
        target.dspark_taps = Some(DsparkTaps::active_snapshot_test_fixture(
            POSITION,
            model.config.hidden_size,
            &model.device,
        )?);
        let draft = DsparkSnapshotLayout::for_test(Some(POSITION), DRAFT_WIDTHS)?.test_state()?;
        Ok((model, target, draft))
    }

    fn source<'a>(
        model: &'a Deepseek41Model,
        target: &'a SeqState,
        draft: &'a DsparkState,
    ) -> Result<ActiveRankSource<'a>> {
        Ok(ActiveRankSource {
            target,
            draft,
            draft_layout: DsparkSnapshotLayout::for_test(Some(POSITION), DRAFT_WIDTHS)?,
            device: &model.device,
            hidden_size: model.config.hidden_size,
            capacity_positions: CAPACITY,
        })
    }

    fn layout(
        model: &Deepseek41Model,
        target: &SeqState,
        draft: &DsparkState,
    ) -> Result<ActiveRankLayout> {
        ActiveRankLayout::new(
            source(model, target, draft)?,
            target.dspark_taps.as_ref().unwrap(),
        )
    }

    fn restore_peak(layout: &ActiveRankLayout) -> usize {
        layout.serialized_bytes
            + layout.draft.memory().restored_window_bytes
            + layout.taps.serialized_bytes
            + layout.target.restore_host_bytes()
    }

    fn usage(store: &SnapshotStore) -> HostUsage {
        *store.memory.usage.lock().unwrap()
    }

    fn put_prefix(store: &mut SnapshotStore) -> Result<()> {
        let prefix = store
            .reserve(PREFIX_BYTES.len())
            .unwrap()
            .into_payload(PREFIX_BYTES.to_vec())?;
        assert!(store.put(PREFIX_KEY, prefix));
        Ok(())
    }

    #[test]
    fn restore_trims_only_recoverable_deficits_with_enough_capacity() {
        const MIB: usize = 1 << 20;
        let used = 512 * MIB;
        let available = RESTORE_VRAM_RESERVE - 16 * MIB;
        let reserved = used + 128 * MIB;
        assert_eq!(
            restore_trim_target(RESTORE_VRAM_RESERVE, reserved, used, 0),
            None
        );
        assert_eq!(
            restore_trim_target(available, used + 8 * MIB, used, 0),
            None
        );
        assert_eq!(
            restore_trim_target(available, reserved, used, 113 * MIB),
            None
        );
        assert_eq!(
            restore_trim_target(available, reserved, used, 112 * MIB),
            Some(reserved - 16 * MIB - RESTORE_TRIM_SLACK),
        );
        assert_eq!(
            restore_trim_target(available, used + 32 * MIB, used, 16 * MIB),
            Some(used)
        );
    }

    #[test]
    fn park_reclaims_prefix_only_when_it_can_reserve_capture_and_restore() -> Result<()> {
        let (model, target, draft) = fixture()?;
        let plan = layout(&model, &target, &draft)?;
        let peak = restore_peak(&plan);
        let staging = peak - plan.serialized_bytes;
        let mut insufficient = SnapshotStore::new(peak - 1, None, 0)?;
        put_prefix(&mut insufficient)?;
        assert!(insufficient
            .capture_active_rank(source(&model, &target, &draft)?)?
            .is_none());
        assert_eq!(usage(&insufficient).reserved_bytes, 0);
        assert_eq!(
            insufficient.get(&PREFIX_KEY).unwrap().as_slice(),
            PREFIX_BYTES
        );

        let mut full = SnapshotStore::new(peak, None, 0)?;
        put_prefix(&mut full)?;
        let reading = full.get(&PREFIX_KEY).unwrap();
        assert!(full
            .capture_active_rank(source(&model, &target, &draft)?)?
            .is_none());
        assert_eq!(full.get(&PREFIX_KEY).unwrap().as_slice(), PREFIX_BYTES);
        drop(reading);
        let lease = full
            .capture_active_rank(source(&model, &target, &draft)?)?
            .unwrap();
        assert!(full.get(&PREFIX_KEY).is_none());
        assert_eq!(usage(&full).reserved_bytes, staging);
        assert_eq!(usage(&full).peak_bytes, peak);
        drop(lease.prepare_restore(&model)?.unwrap());
        drop(lease);

        let mut store = SnapshotStore::new(peak + PREFIX_BYTES.len(), None, 0)?;
        let lease = store
            .capture_active_rank(source(&model, &target, &draft)?)?
            .unwrap();
        assert_eq!(usage(&store).payload_bytes, plan.serialized_bytes);
        assert_eq!(usage(&store).reserved_bytes, staging);
        assert_eq!(usage(&store).peak_bytes, peak);
        put_prefix(&mut store)?;
        assert!(store.memory.reserve(1).is_none());

        let prepared = lease.prepare_restore(&model)?.unwrap();
        assert!(lease.prepare_restore(&model)?.is_none());
        assert_eq!(usage(&store).peak_bytes, peak + PREFIX_BYTES.len());
        assert_eq!(usage(&store).reserved_bytes, staging);
        drop(prepared);
        assert_eq!(usage(&store).reserved_bytes, staging);
        drop(lease.prepare_restore(&model)?.unwrap());
        drop(lease);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, PREFIX_BYTES.len());
        assert_eq!(store.get(&PREFIX_KEY).unwrap().as_slice(), PREFIX_BYTES);
        Ok(())
    }

    #[test]
    fn overlapping_leases_each_hold_one_staging_reservation() -> Result<()> {
        let (model, target, draft) = fixture()?;
        let plan = layout(&model, &target, &draft)?;
        let peak = restore_peak(&plan);
        let staging = peak - plan.serialized_bytes;
        let mut store = SnapshotStore::new(2 * peak, None, 0)?;
        let mut capture = || store.capture_active_rank(source(&model, &target, &draft)?);
        let first = capture()?.unwrap();
        let second = capture()?.unwrap();
        assert!(capture()?.is_none());

        let first_prepared = first.prepare_restore(&model)?.unwrap();
        let second_prepared = second.prepare_restore(&model)?.unwrap();
        assert_eq!(usage(&store).payload_bytes, 2 * plan.serialized_bytes);
        assert_eq!(usage(&store).reserved_bytes, 2 * staging);
        assert_eq!(usage(&store).peak_bytes, 2 * peak);
        drop(first_prepared);
        drop(first);
        assert_eq!(usage(&store).reserved_bytes, staging);
        assert_eq!(usage(&store).payload_bytes, plan.serialized_bytes);
        drop(second_prepared);
        drop(second);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, 0);
        Ok(())
    }

    #[test]
    fn joint_commit_preserves_raw_taps_and_each_original_start() -> Result<()> {
        let (model, mut target, mut draft) = fixture()?;
        let plan = layout(&model, &target, &draft)?;
        let rows: usize = (0..TAP_LAYERS.len())
            .map(|index| DRAFT_WINDOW + VERIFY_ROWS - index)
            .sum();
        assert_eq!(
            plan.taps.serialized_bytes,
            rows * model.config.hidden_size * size_of::<f32>()
        );
        let mut store = SnapshotStore::new(restore_peak(&plan), None, 0)?;
        let lease = store
            .capture_active_rank(source(&model, &target, &draft)?)?
            .unwrap();
        let original = lease.payload.to_vec();
        let old = lease
            .prepare_restore(&model)?
            .unwrap()
            .commit(&mut target, &mut draft);
        assert_eq!(
            usage(&store).reserved_bytes,
            restore_peak(&plan) - plan.serialized_bytes
        );
        drop(lease);
        assert_eq!(usage(&store).reserved_bytes, 0);

        let mut verify = |target, draft| -> Result<()> {
            let lease = store
                .capture_active_rank(source(&model, target, draft)?)?
                .unwrap();
            assert_eq!(&lease.payload[..], original);
            assert_eq!(lease.layout.taps, plan.taps);
            Ok(())
        };
        verify(&old.0, &old.1)?;
        verify(&target, &draft)?;
        Ok(())
    }

    #[test]
    fn failed_capture_and_late_prepare_leave_every_original_usable() -> Result<()> {
        let (model, target, draft) = fixture()?;
        let plan = layout(&model, &target, &draft)?;
        let mut store = SnapshotStore::new(restore_peak(&plan), None, 0)?;
        let mut mismatched = source(&model, &target, &draft)?;
        let mut widths = DRAFT_WIDTHS;
        widths[0] -= 1;
        mismatched.draft_layout = DsparkSnapshotLayout::for_test(Some(POSITION), widths)?;
        assert!(store.capture_active_rank(mismatched).is_err());
        assert_eq!(usage(&store).payload_bytes, 0);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert!(usage(&store).peak_bytes > 0);

        let mut lease = store
            .capture_active_rank(source(&model, &target, &draft)?)?
            .unwrap();
        let original = lease.payload.to_vec();
        Arc::get_mut(&mut lease.payload).unwrap().bytes[0] ^= 1;
        assert!(lease.prepare_restore(&model).is_err());
        assert_eq!(
            usage(&store).reserved_bytes,
            restore_peak(&plan) - plan.serialized_bytes
        );
        assert_eq!(usage(&store).payload_bytes, plan.serialized_bytes);
        Arc::get_mut(&mut lease.payload).unwrap().bytes[0] ^= 1;
        drop(lease.prepare_restore(&model)?.unwrap());
        drop(lease);
        assert_eq!(usage(&store).reserved_bytes, 0);
        let retry = store
            .capture_active_rank(source(&model, &target, &draft)?)?
            .unwrap();
        assert_eq!(&retry.payload[..], original);
        assert_eq!(retry.layout.taps, plan.taps);
        Ok(())
    }
}
