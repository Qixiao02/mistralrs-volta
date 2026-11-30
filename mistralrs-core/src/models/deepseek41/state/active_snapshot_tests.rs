use std::cell::Cell;

use super::*;
use crate::models::deepseek41::{config::tests::tiny_config, state::RowCache};

const POSITION: usize = 9;
const CAPACITY: usize = 32;
const PACKED_MAIN_WIDTH: usize = 5;
const PACKED_INDEX_WIDTH: usize = 3;
const F16_BITS: [u16; 4] = [0x7e31, 0x8000, 0x0001, 0x3555];
const F32_BITS: [u32; 4] = [0x7fc0_1234, 0x8000_0000, 0x0000_0001, 0x3eaa_aaab];

struct Quota {
    used: Cell<usize>,
    limit: usize,
}

impl Quota {
    fn new(limit: usize) -> Self {
        Self {
            used: Cell::new(0),
            limit,
        }
    }

    fn reserve(&self, bytes: usize) -> Option<Charge<'_>> {
        let next = self.used.get().checked_add(bytes)?;
        if next > self.limit {
            return None;
        }
        self.used.set(next);
        Some(Charge { quota: self, bytes })
    }
}

struct Charge<'a> {
    quota: &'a Quota,
    bytes: usize,
}

impl ActiveTargetHostCharge for Charge<'_> {
    fn shrink_to(&mut self, bytes: usize) {
        assert!(bytes <= self.bytes);
        self.quota
            .used
            .set(self.quota.used.get() - (self.bytes - bytes));
        self.bytes = bytes;
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.shrink_to(0);
    }
}

fn fresh(capacity: usize, device: &Device) -> Result<SeqState> {
    let config = tiny_config();
    let plans = config.layer_plans().unwrap();
    let mut state = SeqState::new(&config, &plans, 1..3, capacity, device)?;
    let source = state.sources.get_mut(&1).unwrap();
    let capacity = source.kv.capacity;
    source.kv = RowCache::with_storage(capacity, PACKED_MAIN_WIDTH, DType::U8, device)?;
    source.index_k = RowCache::with_storage(capacity, PACKED_INDEX_WIDTH, DType::U8, device)?;
    Ok(state)
}

fn committed(device: &Device) -> Result<SeqState> {
    let mut state = fresh(CAPACITY, device)?;
    let config = tiny_config();
    let values = (0..POSITION * config.head_dim)
        .map(|i| f16::from_bits(F16_BITS[(i + i / config.head_dim) % F16_BITS.len()]))
        .collect();
    let tokens = Tensor::from_vec(values, (POSITION, config.head_dim), device)?;
    state.windows.get_mut(&1).unwrap().append(&tokens)?;
    let skipped = state.windows.get_mut(&2).unwrap();
    skipped.skip_to(POSITION - 1);
    skipped.append(&tokens.narrow(0, 0, 1)?)?;

    let source = state.sources.get_mut(&1).unwrap();
    let groups = POSITION / source.ratio;
    for (cache, width) in [
        (&mut source.kv, PACKED_MAIN_WIDTH),
        (&mut source.index_k, PACKED_INDEX_WIDTH),
    ] {
        let values = (0..groups * width)
            .map(|i| i.wrapping_mul(71) as u8)
            .collect();
        cache
            .rows
            .slice_set(&Tensor::from_vec(values, (groups, width), device)?, 0, 0)?;
        cache.advance(groups)?;
    }
    let values = (0..config.head_dim)
        .map(|i| f32::from_bits(F32_BITS[i % F32_BITS.len()]))
        .collect();
    let carry = Tensor::from_vec(values, (1, config.head_dim), device)?;
    source.store_tail(&carry, &carry, POSITION - 1)?;
    source.pushed = POSITION;
    state.position = POSITION;
    state.ngram_history = (0..POSITION as u32).map(|token| u32::MAX - token).collect();
    Ok(state)
}

fn capture(state: &SeqState) -> Result<(ActiveTargetLayout, Vec<u8>)> {
    let layout = state.active_target_layout()?;
    let mut bytes = vec![0; layout.serialized_bytes];
    state.capture_active_target(&layout, &mut bytes)?;
    Ok((layout, bytes))
}

fn prepare<'a>(
    layout: &ActiveTargetLayout,
    bytes: &[u8],
    quota: &'a Quota,
    device: &Device,
) -> Result<PreparedActiveTarget<Charge<'a>>> {
    prepare_target(
        layout,
        bytes,
        CAPACITY,
        |n| quota.reserve(n),
        || fresh(CAPACITY, device),
    )?
    .ok_or_else(|| Error::msg("fixture has insufficient quota"))
}

#[test]
fn v1_bytes_match_legacy_and_prepare_preserves_raw_state() -> Result<()> {
    let device = &Device::Cpu;
    let state = committed(device)?;
    let (layout, bytes) = capture(&state)?;
    assert_eq!(bytes, state.snapshot_bytes()?);
    assert_eq!(bytes.len(), state.snapshot_byte_len());
    assert_eq!(layout.history_bytes, POSITION * size_of::<u32>());
    assert_eq!(
        layout.transfer_bytes,
        (tiny_config().window_size - 1) * tiny_config().head_dim * size_of::<f16>()
    );
    let quota = Quota::new(layout.restore_host_bytes());
    let mut unaligned = vec![0; bytes.len() + 1];
    state.capture_active_target(&layout, &mut unaligned[1..])?;
    assert_eq!(&unaligned[1..], bytes);
    let restored = prepare(&layout, &unaligned[1..], &quota, device)?;
    assert_eq!(quota.used.get(), layout.history_bytes);
    let restored = restored.commit(|restored| {
        assert_eq!(quota.used.get(), layout.history_bytes);
        restored
    });
    assert_eq!(quota.used.get(), 0);
    assert_eq!(capture(&restored)?.1, bytes);
    assert_eq!(restored.windows[&1].valid(), tiny_config().window_size);
    assert_eq!(restored.windows[&2].valid(), 1);
    assert_eq!(restored.sources[&1].pending(), 1);
    assert_eq!(restored.ngram_history, state.ngram_history);
    Ok(())
}

#[test]
fn abort_and_parse_errors_release_charge_without_changing_live_state() -> Result<()> {
    let device = &Device::Cpu;
    let state = committed(device)?;
    let (layout, bytes) = capture(&state)?;
    let quota = Quota::new(layout.restore_host_bytes());
    drop(prepare(&layout, &bytes, &quota, device)?);
    assert_eq!(quota.used.get(), 0);

    let mut malformed = bytes.clone();
    malformed[0] ^= 1;
    assert!(prepare(&layout, &malformed, &quota, device).is_err());
    let mut malformed = bytes.clone();
    malformed[KV_SNAPSHOT_MAGIC.len() + size_of::<u32>()] ^= 1;
    assert!(prepare(&layout, &malformed, &quota, device).is_err());
    assert_eq!(quota.used.get(), 0);
    assert!(prepare(&layout, &bytes[..bytes.len() - 1], &quota, device).is_err());
    assert!(prepare_target(
        &layout,
        &bytes,
        POSITION - 1,
        |_| -> Option<Charge<'_>> { panic!("admitted too small capacity") },
        || fresh(CAPACITY, device)
    )
    .is_err());
    assert!(prepare_target(
        &layout,
        &bytes,
        CAPACITY,
        |n| quota.reserve(n),
        || fresh(1, device)
    )
    .is_err());
    assert!(prepare_target(
        &layout,
        &bytes,
        CAPACITY,
        |n| quota.reserve(n),
        || Err(Error::msg("allocation failed"))
    )
    .is_err());
    assert_eq!(quota.used.get(), 0);
    assert_eq!(capture(&state)?.1, bytes);
    Ok(())
}

#[test]
fn quota_and_capture_prechecks_run_before_allocating_or_writing() -> Result<()> {
    let device = &Device::Cpu;
    let mut state = committed(device)?;
    let (layout, bytes) = capture(&state)?;
    let quota = Quota::new(layout.restore_host_bytes() - 1);
    assert!(prepare_target(
        &layout,
        &bytes,
        CAPACITY,
        |n| quota.reserve(n),
        || panic!("allocated before admission")
    )?
    .is_none());
    let mut wrong_len = bytes[1..].to_vec();
    let original = wrong_len.clone();
    assert!(state
        .capture_active_target(&layout, &mut wrong_len)
        .is_err());
    assert_eq!(wrong_len, original);
    state.verify_active = true;
    assert!(state.active_target_layout().is_err());
    Ok(())
}

#[test]
fn history_and_transfer_do_not_require_simultaneous_bulk_capacity() -> Result<()> {
    const HISTORY_LEN: usize = 4096;
    let config = tiny_config();
    let plans = config.layer_plans().unwrap();
    let make = || SeqState::new(&config, &plans, 0..1, HISTORY_LEN, &Device::Cpu);
    let mut state = make()?;
    state.skip_to(HISTORY_LEN);
    state.ngram_history = (0..HISTORY_LEN as u32).collect();
    let (layout, bytes) = capture(&state)?;
    assert_eq!(layout.transfer_bytes, 0);
    assert_eq!(layout.restore_host_bytes(), HISTORY_LEN * size_of::<u32>());
    let quota = Quota::new(layout.restore_host_bytes());
    let prepared =
        prepare_target(&layout, &bytes, HISTORY_LEN, |n| quota.reserve(n), make)?.unwrap();
    assert_eq!(quota.used.get(), layout.history_bytes);
    assert_eq!(
        prepared.commit(|state| state.ngram_history),
        state.ngram_history
    );
    assert_eq!(quota.used.get(), 0);
    assert_eq!(chunk_bytes(9, 1 << 20), KV_SNAPSHOT_TRANSFER_BYTES);
    assert_eq!(
        chunk_bytes(1, KV_SNAPSHOT_TRANSFER_BYTES + 1),
        KV_SNAPSHOT_TRANSFER_BYTES + 1
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_active_target_round_trip_preserves_cpu_fixture_bits() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let cpu = capture(&committed(&Device::Cpu)?)?.1;
    let (layout, bytes) = capture(&committed(&device)?)?;
    assert_eq!(bytes, cpu);
    let quota = Quota::new(layout.restore_host_bytes());
    let restored = prepare(&layout, &bytes, &quota, &device)?.commit(|state| state);
    assert_eq!(capture(&restored)?.1, cpu);
    Ok(())
}
