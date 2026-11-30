use candle_core::{DType, Result, Tensor};

#[cfg(any(feature = "v100", test))]
use super::state::SeqState;
use super::{layer::Reducer, sequence_parallel::RowPlan};

#[cfg(any(feature = "v100", test))]
#[allow(dead_code)]
pub(crate) mod snapshot;

pub(crate) const TAP_LAYERS: [usize; 3] = [37, 38, 39];
pub(crate) const DRAFT_WINDOW: usize = 128;
pub(crate) const VERIFY_ROWS: usize = 6;
const RETAIN_ROWS: usize = DRAFT_WINDOW + VERIFY_ROWS;

#[derive(Clone)]
struct TapRows {
    start: usize,
    values: Tensor,
}

impl TapRows {
    fn end(&self) -> usize {
        self.start + self.values.dims()[0]
    }
}

#[derive(Clone, Default)]
pub(crate) struct DsparkTaps {
    layers: [Option<TapRows>; TAP_LAYERS.len()],
}

impl DsparkTaps {
    pub(crate) fn from_tail(position: usize, hidden: usize, values: &Tensor) -> Result<Self> {
        let rows = position.min(DRAFT_WINDOW);
        if position == 0
            || hidden == 0
            || values.dtype() != DType::F32
            || values.dims() != [rows, hidden * TAP_LAYERS.len()]
        {
            candle_core::bail!(
                "DSpark restored taps require a nonempty f32 tail of the target hidden size"
            );
        }
        let mut taps = Self::default();
        for (slot, layer) in taps.layers.iter_mut().enumerate() {
            *layer = Some(TapRows {
                start: position - rows,
                values: values
                    .narrow(1, slot * hidden, hidden)?
                    .force_contiguous()?,
            });
        }
        Ok(taps)
    }

    pub(crate) fn allocation_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|rows| rows.values.elem_count() * rows.values.dtype().size_in_bytes())
            .sum()
    }

    pub(crate) fn record(
        &mut self,
        layer: usize,
        start: usize,
        hidden: &Tensor,
        plan: Option<&RowPlan>,
        reduce: &Reducer,
    ) -> Result<()> {
        let Some(slot) = TAP_LAYERS.iter().position(|&index| index == layer) else {
            return Ok(());
        };
        let (rows, streams, width) = hidden.dims3()?;
        if streams != 4 {
            candle_core::bail!("DSpark taps require four residual streams");
        }
        let (start, values) = match plan {
            None => {
                let count = rows.min(RETAIN_ROWS);
                (
                    start + rows - count,
                    hidden
                        .narrow(0, rows - count, count)?
                        .to_dtype(DType::F32)?
                        .mean(1)?,
                )
            }
            Some(plan) => {
                let end = plan.start + plan.rows;
                let tail_start = end.saturating_sub(RETAIN_ROWS).max(plan.start);
                let local_start = plan.local_start.max(tail_start);
                let local_end = (plan.local_start + plan.local_rows).min(end);
                let mut packet =
                    Tensor::zeros((end - tail_start, width), DType::F32, hidden.device())?;
                if local_start < local_end {
                    let local = hidden
                        .narrow(0, local_start - plan.local_start, local_end - local_start)?
                        .to_dtype(DType::F32)?
                        .mean(1)?;
                    packet = packet.slice_scatter0(&local, local_start - tail_start)?;
                }
                (tail_start, reduce.sum(&packet)?)
            }
        };
        self.append(slot, start, values)
    }

    #[cfg(any(feature = "v100", test))]
    pub(crate) fn record_decode_batch(
        layer: usize,
        hidden: &Tensor,
        states: &mut [&mut SeqState],
    ) -> Result<()> {
        let Some(slot) = TAP_LAYERS.iter().position(|&index| index == layer) else {
            return Ok(());
        };
        if states.iter().all(|state| state.dspark_taps.is_none()) {
            return Ok(());
        }
        let (rows, streams, _) = hidden.dims3()?;
        if streams != 4 || rows != states.len() {
            candle_core::bail!(
                "DSpark batched taps require one row of four residual streams per sequence"
            );
        }
        let values = hidden.to_dtype(DType::F32)?.mean(1)?;
        for (row, state) in states.iter_mut().enumerate() {
            let start = state.position;
            if let Some(taps) = &mut state.dspark_taps {
                taps.append(slot, start, values.narrow(0, row, 1)?)?;
            }
        }
        Ok(())
    }

    fn append(&mut self, slot: usize, start: usize, values: Tensor) -> Result<()> {
        let rows = values.dim(0)?;
        let end = start + rows;
        let combined = match self.layers[slot].as_ref() {
            Some(previous) if start > previous.start && start <= previous.end() => {
                let old = previous.values.narrow(0, 0, start - previous.start)?;
                TapRows {
                    start: previous.start,
                    values: Tensor::cat(&[&old, &values], 0)?,
                }
            }
            Some(previous) if start > previous.end() && rows < RETAIN_ROWS => {
                candle_core::bail!("DSpark tap history has a gap before position {start}")
            }
            _ => TapRows { start, values },
        };
        let count = combined.values.dim(0)?.min(RETAIN_ROWS);
        self.layers[slot] = Some(TapRows {
            start: end - count,
            values: combined
                .values
                .narrow(0, end - combined.start - count, count)?
                .force_contiguous()?,
        });
        Ok(())
    }

    pub(crate) fn truncate(&mut self, end: usize) -> Result<()> {
        for rows in self.layers.iter_mut().flatten() {
            if end < rows.start || end > rows.end() {
                candle_core::bail!("DSpark tap commit is outside the captured history");
            }
            rows.values = rows
                .values
                .narrow(0, 0, end - rows.start)?
                .force_contiguous()?;
        }
        Ok(())
    }

    pub(crate) fn range(&self, start: usize, end: usize) -> Result<Tensor> {
        if start >= end {
            candle_core::bail!("DSpark tap range must be nonempty");
        }
        let mut parts = Vec::with_capacity(TAP_LAYERS.len());
        for rows in &self.layers {
            let Some(rows) = rows.as_ref() else {
                candle_core::bail!("DSpark target taps are incomplete");
            };
            if start < rows.start || end > rows.end() {
                candle_core::bail!("DSpark tap range is outside the captured history");
            }
            parts.push(rows.values.narrow(0, start - rows.start, end - start)?);
        }
        Tensor::cat(&parts, 1)?.force_contiguous()
    }

    pub(crate) fn tail(&self) -> Result<Option<(usize, Tensor)>> {
        let Some(first) = &self.layers[0] else {
            return Ok(None);
        };
        let end = first.end();
        if self
            .layers
            .iter()
            .any(|rows| rows.as_ref().is_none_or(|rows| rows.end() != end))
        {
            return Ok(None);
        }
        let start = self
            .layers
            .iter()
            .flatten()
            .map(|rows| rows.start)
            .max()
            .unwrap()
            .max(end.saturating_sub(DRAFT_WINDOW));
        Ok(Some((start, self.range(start, end)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::{config::SegmentSpec, tests::model};
    use candle_core::Device;
    use mistralrs_quant::{Comm, Id};
    use std::sync::Arc;

    const TEST_HIDDEN: usize = 4;
    const PARTIAL_ROWS: usize = 3;

    fn tail_values(start: usize, rows: usize) -> Result<Tensor> {
        Tensor::from_vec(
            (start..start + rows)
                .flat_map(|row| {
                    (0..TEST_HIDDEN * TAP_LAYERS.len())
                        .map(move |column| (row * TEST_HIDDEN * TAP_LAYERS.len() + column) as f32)
                })
                .collect::<Vec<_>>(),
            (rows, TEST_HIDDEN * TAP_LAYERS.len()),
            &Device::Cpu,
        )
    }

    #[test]
    fn batched_decode_taps_match_serial_capture_at_each_sequence_position() -> Result<()> {
        let model = model(SegmentSpec::whole(6), 9);
        for rows in [2, 4] {
            let mut states = (0..rows)
                .map(|row| {
                    let mut state = model.new_state(384)?;
                    state.position = DRAFT_WINDOW + row * 17;
                    if row != 2 {
                        let values = tail_values(state.position - DRAFT_WINDOW, DRAFT_WINDOW)?;
                        state.dspark_taps =
                            Some(DsparkTaps::from_tail(state.position, TEST_HIDDEN, &values)?);
                    }
                    Ok(state)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut serial = states
                .iter()
                .map(|state| state.dspark_taps.clone())
                .collect::<Vec<_>>();
            let hidden = Tensor::arange(0f32, (rows * 4 * TEST_HIDDEN) as f32, &Device::Cpu)?
                .reshape((rows, 4, TEST_HIDDEN))?;
            for layer in TAP_LAYERS {
                let mut batch = states.iter_mut().collect::<Vec<_>>();
                DsparkTaps::record_decode_batch(layer, &hidden, &mut batch)?;
                for (row, (state, taps)) in states.iter().zip(&mut serial).enumerate() {
                    if let Some(taps) = taps {
                        taps.record(
                            layer,
                            state.position,
                            &hidden.narrow(0, row, 1)?,
                            None,
                            &model.reduce,
                        )?;
                    }
                }
            }
            for (state, expected) in states.iter().zip(serial) {
                if let Some(expected) = expected {
                    let (start, values) = state.dspark_taps.as_ref().unwrap().tail()?.unwrap();
                    let (expected_start, expected_values) = expected.tail()?.unwrap();
                    assert_eq!(start, state.position + 1 - DRAFT_WINDOW);
                    assert_eq!(start, expected_start);
                    assert_eq!(values.to_vec2::<f32>()?, expected_values.to_vec2::<f32>()?);
                } else {
                    assert!(state.dspark_taps.is_none());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn restored_tail_roundtrips_without_aliasing_source() -> Result<()> {
        for position in [1, DRAFT_WINDOW - 1, DRAFT_WINDOW, DRAFT_WINDOW + 1, 4096] {
            let rows = position.min(DRAFT_WINDOW);
            let start = position - rows;
            let values = tail_values(start, rows)?;
            let expected = values.to_vec2::<f32>()?;
            let taps = DsparkTaps::from_tail(position, TEST_HIDDEN, &values)?;
            let replacement = Tensor::zeros(values.shape(), DType::F32, &Device::Cpu)?;
            values.slice_set(&replacement, 0, 0)?;
            let (restored_start, restored) = taps.tail()?.unwrap();
            assert_eq!(restored_start, start);
            assert_eq!(restored.to_vec2::<f32>()?, expected);
            for layer in taps.layers.iter().flatten() {
                assert_eq!(layer.start, start);
                assert_eq!(layer.values.dims(), [rows, TEST_HIDDEN]);
                assert!(layer.values.is_contiguous());
            }
            assert_eq!(
                taps.allocation_bytes(),
                rows * TEST_HIDDEN * TAP_LAYERS.len() * DType::F32.size_in_bytes()
            );
        }
        Ok(())
    }

    #[test]
    fn restored_tail_preserves_full_window_after_partial_verification() -> Result<()> {
        const POSITION: usize = 4096;
        let values = tail_values(POSITION - DRAFT_WINDOW, DRAFT_WINDOW)?;
        let mut taps = DsparkTaps::from_tail(POSITION, TEST_HIDDEN, &values)?;
        let checkpoint = taps.clone();
        let appended = tail_values(POSITION, VERIFY_ROWS)?;
        for slot in 0..TAP_LAYERS.len() {
            taps.append(
                slot,
                POSITION,
                appended.narrow(1, slot * TEST_HIDDEN, TEST_HIDDEN)?,
            )?;
        }
        let mut rolled_back = taps.clone();
        rolled_back.truncate(POSITION)?;
        assert_eq!(
            rolled_back.tail()?.unwrap().1.to_vec2::<f32>()?,
            values.to_vec2::<f32>()?
        );
        taps.truncate(POSITION + PARTIAL_ROWS)?;
        let (start, restored) = taps.tail()?.unwrap();
        assert_eq!(start, POSITION + PARTIAL_ROWS - DRAFT_WINDOW);
        assert_eq!(
            restored.dims(),
            [DRAFT_WINDOW, TEST_HIDDEN * TAP_LAYERS.len()]
        );
        assert_eq!(
            restored.to_vec2::<f32>()?,
            tail_values(start, DRAFT_WINDOW)?.to_vec2::<f32>()?
        );
        assert_eq!(
            checkpoint.tail()?.unwrap().1.to_vec2::<f32>()?,
            values.to_vec2::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn restored_tail_rejects_invalid_extent_shape_and_dtype() -> Result<()> {
        let values = tail_values(0, DRAFT_WINDOW)?;
        assert!(DsparkTaps::from_tail(0, TEST_HIDDEN, &values).is_err());
        assert!(DsparkTaps::from_tail(DRAFT_WINDOW, 0, &values).is_err());
        assert!(DsparkTaps::from_tail(DRAFT_WINDOW - 1, TEST_HIDDEN, &values).is_err());
        assert!(DsparkTaps::from_tail(DRAFT_WINDOW, TEST_HIDDEN + 1, &values).is_err());
        assert!(DsparkTaps::from_tail(DRAFT_WINDOW, TEST_HIDDEN, &values.flatten_all()?).is_err());
        assert!(
            DsparkTaps::from_tail(DRAFT_WINDOW, TEST_HIDDEN, &values.to_dtype(DType::F16)?)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn long_prefill_chunks_replace_the_complete_retained_tail() -> Result<()> {
        let device = &Device::Cpu;
        let comm = Arc::new(Comm::from_device(Id::new(), device, 0, 1)?);
        let reduce = Reducer::new(&comm);
        let mut taps = DsparkTaps::default();
        const CHUNK: usize = 3072;
        for start in [0, CHUNK, CHUNK * 2] {
            let hidden = Tensor::arange(start as u32, (start + CHUNK) as u32, device)?
                .to_dtype(DType::F32)?
                .reshape((CHUNK, 1, 1))?
                .repeat((1, 4, 1))?;
            for layer in TAP_LAYERS {
                taps.record(layer, start, &hidden, None, &reduce)?;
            }
            let end = start + CHUNK;
            let (first, values) = taps.tail()?.unwrap();
            assert_eq!(first, end - DRAFT_WINDOW);
            let rows = values.to_vec2::<f32>()?;
            assert_eq!(rows[0], vec![first as f32; TAP_LAYERS.len()]);
            assert_eq!(
                rows[DRAFT_WINDOW - 1],
                vec![(end - 1) as f32; TAP_LAYERS.len()]
            );
        }
        Ok(())
    }

    #[test]
    fn partial_accept_preserves_full_committed_window() -> Result<()> {
        for accepted in 1..=VERIFY_ROWS {
            let mut taps = DsparkTaps::default();
            for slot in 0..TAP_LAYERS.len() {
                let old = Tensor::arange(0u32, DRAFT_WINDOW as u32, &Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .reshape((DRAFT_WINDOW, 1))?;
                taps.append(slot, 0, old)?;
            }
            let before = taps.clone();
            for slot in 0..TAP_LAYERS.len() {
                let new = Tensor::arange(
                    DRAFT_WINDOW as u32,
                    (DRAFT_WINDOW + VERIFY_ROWS) as u32,
                    &Device::Cpu,
                )?
                .to_dtype(DType::F32)?
                .reshape((VERIFY_ROWS, 1))?;
                taps.append(slot, DRAFT_WINDOW, new)?;
            }
            taps.truncate(DRAFT_WINDOW + accepted)?;
            let (start, values) = taps.tail()?.unwrap();
            assert_eq!(start, accepted);
            let rows = values.to_vec2::<f32>()?;
            assert_eq!(rows.len(), DRAFT_WINDOW);
            assert_eq!(rows[0], vec![accepted as f32; TAP_LAYERS.len()]);
            assert_eq!(
                rows[DRAFT_WINDOW - 1],
                vec![(DRAFT_WINDOW + accepted - 1) as f32; TAP_LAYERS.len()]
            );
            assert_eq!(before.tail()?.unwrap().0, 0);
            assert_eq!(
                before.tail()?.unwrap().1.to_vec2::<f32>()?[0],
                vec![0.; TAP_LAYERS.len()]
            );
        }
        Ok(())
    }
}
