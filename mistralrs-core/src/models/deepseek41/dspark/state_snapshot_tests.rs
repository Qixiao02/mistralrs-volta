use super::*;

const WIDTHS: [usize; STAGES] = [3, 4, 5];
const EDGE_BITS: [u16; 9] = [0x7e42, 0x7d01, 0xfe53, 0x8000, 0, 1, 0x8001, 0x03ff, 0x83ff];
const MODEL_WIDTH: usize = 512;

fn fixture_bits(stage: usize, index: usize) -> u16 {
    EDGE_BITS
        .get(index)
        .copied()
        .unwrap_or_else(|| ((stage + 1) * 5011 + index * 17) as u16)
}

fn state(end: usize, pad: usize) -> Result<DsparkState> {
    let rows = end.min(WINDOW);
    let windows = WIDTHS
        .into_iter()
        .enumerate()
        .map(|(stage, width)| -> Result<Tensor> {
            let mut values = vec![f16::from_bits(0x7bff); pad * width];
            values
                .extend((0..rows * width).map(|index| f16::from_bits(fixture_bits(stage, index))));
            values.extend(std::iter::repeat_n(f16::from_bits(0xfbff), pad * width));
            let tensor = Tensor::from_vec(values, (rows + 2 * pad, width), &Device::Cpu)?;
            Ok(tensor.narrow(0, pad, rows)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(DsparkState {
        first: end - rows,
        end: Some(end),
        windows,
    })
}

fn encoded(state: &DsparkState, layout: &DsparkSnapshotLayout) -> Result<Vec<u8>> {
    let mut bytes = vec![0; layout.memory().serialized_bytes];
    state.snapshot_into(layout, &mut bytes)?;
    Ok(bytes)
}

fn verify_round_trip(end: usize, pad: usize, input_offset: usize) -> Result<()> {
    let layout = DsparkSnapshotLayout::new(Some(end), WIDTHS)?;
    let bytes = encoded(&state(end, pad)?, &layout)?;
    let rows = end.min(WINDOW);
    let expected: Vec<_> = WIDTHS
        .into_iter()
        .enumerate()
        .flat_map(|(stage, width)| {
            (0..rows * width).flat_map(move |index| fixture_bits(stage, index).to_le_bytes())
        })
        .collect();
    assert_eq!(&bytes[HEADER_BYTES..], expected);
    let mut input = vec![0; input_offset];
    input.extend_from_slice(&bytes);
    let mut restored = DsparkState::default();
    restored.restore_snapshot(&layout, &input[input_offset..], &Device::Cpu)?;
    assert_eq!(restored.first, end.saturating_sub(WINDOW));
    assert_eq!(restored.end(), Some(end));
    assert_eq!(restored.windows.len(), STAGES);
    for (stage, (window, width)) in restored.windows.iter().zip(WIDTHS).enumerate() {
        assert_eq!(window.dims(), [rows, width]);
        assert_eq!(window.dtype(), DType::F16);
        for (index, value) in window.flatten_all()?.to_vec1::<f16>()?.iter().enumerate() {
            assert_eq!(value.to_bits(), fixture_bits(stage, index));
        }
    }
    Ok(())
}

#[test]
fn empty_snapshot_restores_no_windows() -> Result<()> {
    let layout = DsparkSnapshotLayout::new(None, WIDTHS)?;
    let bytes = encoded(&DsparkState::default(), &layout)?;
    assert_eq!(bytes.len(), HEADER_BYTES);
    assert_eq!(
        layout.memory(),
        DsparkSnapshotMemory {
            serialized_bytes: HEADER_BYTES,
            cuda_host_staging_bytes: 0,
            restored_window_bytes: 0,
        }
    );
    let mut restored = state(WINDOW + 1, 0)?;
    restored.restore_snapshot(&layout, &bytes, &Device::Cpu)?;
    assert_eq!(restored.first, 0);
    assert_eq!(restored.end(), None);
    assert!(restored.windows.is_empty());
    Ok(())
}

#[test]
fn short_snapshot_preserves_nan_signed_zero_and_subnormal_bits() -> Result<()> {
    verify_round_trip(3, 0, 0)
}

#[test]
fn wrapped_window_preserves_all_rows_of_a_narrowed_view() -> Result<()> {
    verify_round_trip(2 * WINDOW + 5, 2, 0)
}

#[test]
fn unaligned_input_restores_raw_half_bits() -> Result<()> {
    verify_round_trip(3, 0, 1)
}

#[test]
fn malformed_length_never_overwrites_a_live_state() -> Result<()> {
    let layout = DsparkSnapshotLayout::new(Some(WINDOW + 5), WIDTHS)?;
    let bytes = encoded(&state(WINDOW + 5, 0)?, &layout)?;
    let mut trailing = bytes.clone();
    trailing.push(0);
    let mut live = state(2, 0)?;
    let live_layout = DsparkSnapshotLayout::new(live.end(), WIDTHS)?;
    let before = encoded(&live, &live_layout)?;
    for input in [&bytes[..0], &bytes[..bytes.len() - 1], trailing.as_slice()] {
        assert!(live.restore_snapshot(&layout, input, &Device::Cpu).is_err());
        assert_eq!(encoded(&live, &live_layout)?, before);
    }
    Ok(())
}

#[test]
fn malformed_header_never_overwrites_a_live_state() -> Result<()> {
    let layout = DsparkSnapshotLayout::new(Some(WINDOW + 5), WIDTHS)?;
    let mut bytes = encoded(&state(WINDOW + 5, 0)?, &layout)?;
    let mut live = state(2, 0)?;
    let live_layout = DsparkSnapshotLayout::new(live.end(), WIDTHS)?;
    let before = encoded(&live, &live_layout)?;
    for offset in 0..HEADER_BYTES {
        bytes[offset] ^= 1;
        assert!(live
            .restore_snapshot(&layout, &bytes, &Device::Cpu)
            .is_err());
        assert_eq!(encoded(&live, &live_layout)?, before);
        bytes[offset] ^= 1;
    }
    let wrong_end = DsparkSnapshotLayout::new(Some(WINDOW + 6), WIDTHS)?;
    let mut widths = WIDTHS;
    widths.swap(0, 1);
    let wrong_widths = DsparkSnapshotLayout::new(layout.end, widths)?;
    for wrong in [&wrong_end, &wrong_widths] {
        assert_eq!(wrong.memory().serialized_bytes, bytes.len());
        assert!(live.restore_snapshot(wrong, &bytes, &Device::Cpu).is_err());
        assert_eq!(encoded(&live, &live_layout)?, before);
    }
    Ok(())
}

#[test]
fn capture_rejects_inconsistent_state_before_writing() -> Result<()> {
    let source = state(3, 0)?;
    let layout = DsparkSnapshotLayout::new(source.end(), WIDTHS)?;
    let mut output = vec![0x5a; layout.memory().serialized_bytes];
    let mut malformed = source.clone();
    malformed.first += 1;
    assert!(malformed.snapshot_into(&layout, &mut output).is_err());
    malformed = source.clone();
    malformed.windows.pop();
    assert!(malformed.snapshot_into(&layout, &mut output).is_err());
    malformed = source.clone();
    malformed.windows[0] = Tensor::zeros((3, WIDTHS[0] + 1), DType::F16, &Device::Cpu)?;
    assert!(malformed.snapshot_into(&layout, &mut output).is_err());
    malformed.windows[0] = Tensor::zeros((3, WIDTHS[0]), DType::F32, &Device::Cpu)?;
    assert!(malformed.snapshot_into(&layout, &mut output).is_err());
    malformed.windows[0] = Tensor::zeros((WIDTHS[0], 3), DType::F16, &Device::Cpu)?.t()?;
    assert!(malformed.snapshot_into(&layout, &mut output).is_err());
    assert!(source
        .snapshot_into(&layout, &mut output[..HEADER_BYTES])
        .is_err());
    assert!(output.into_iter().all(|byte| byte == 0x5a));
    Ok(())
}

#[test]
fn layout_rejects_invalid_dimensions_and_accounts_full_window_staging() -> Result<()> {
    assert!(DsparkSnapshotLayout::new(Some(0), WIDTHS).is_err());
    assert!(DsparkSnapshotLayout::new(Some(1), [0; STAGES]).is_err());
    assert!(DsparkSnapshotLayout::new(Some(WINDOW), [usize::MAX; STAGES]).is_err());
    let layout = DsparkSnapshotLayout::new(Some(WINDOW + 1), [MODEL_WIDTH; STAGES])?;
    let stage_bytes = WINDOW * MODEL_WIDTH * F16_BYTES;
    assert_eq!(
        layout.memory(),
        DsparkSnapshotMemory {
            serialized_bytes: HEADER_BYTES + STAGES * stage_bytes,
            cuda_host_staging_bytes: stage_bytes,
            restored_window_bytes: STAGES * stage_bytes,
        }
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a reserved CUDA device selected with CUDA_VISIBLE_DEVICES"]
fn cuda_raw_snapshot_round_trip_is_bit_exact() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let end = 2 * WINDOW + 5;
    let cpu = state(end, 2)?;
    let layout = DsparkSnapshotLayout::new(cpu.end(), WIDTHS)?;
    let expected = encoded(&cpu, &layout)?;
    let gpu = DsparkState {
        first: cpu.first,
        end: cpu.end,
        windows: cpu
            .windows
            .iter()
            .map(|window| window.to_device(&device))
            .collect::<candle_core::Result<_>>()?,
    };
    assert!(gpu
        .windows
        .iter()
        .all(|window| window.is_contiguous() && window.storage_and_layout().1.start_offset() > 0));
    let captured = encoded(&gpu, &layout)?;
    assert_eq!(captured, expected);

    let mut restored = DsparkState::default();
    restored.restore_snapshot(&layout, &captured, &device)?;
    assert!(restored
        .windows
        .iter()
        .all(|window| window.device().is_cuda()));
    assert_eq!(encoded(&restored, &layout)?, expected);
    Ok(())
}
