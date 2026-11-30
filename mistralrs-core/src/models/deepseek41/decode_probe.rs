use std::{cell::RefCell, collections::BTreeSet};

use candle_core::{Result, Tensor};
use serde::Serialize;
use serde_json::json;

use super::probe_hash::hash_tensor_rows;

#[cfg(feature = "v100")]
const ENV: &str = "DSV41_DECODE_PROBE_POSITIONS";

#[derive(Serialize)]
pub(crate) struct Row {
    pub(crate) sequence_id: usize,
    pub(crate) absolute_start: usize,
    pub(crate) input_token_id: u32,
}

pub(crate) struct Positions(BTreeSet<usize>);

struct Capture {
    rank: usize,
    rows: Vec<Row>,
    lanes: Vec<usize>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        CAPTURE.with(|slot| *slot.borrow_mut() = None);
    }
}

impl Positions {
    #[cfg(feature = "v100")]
    pub(crate) fn from_env() -> Option<Self> {
        let value = std::env::var(ENV).ok()?;
        match value.split(',').map(|item| item.trim().parse()).collect() {
            Ok(positions) => Some(Self(positions)),
            Err(_) => {
                tracing::warn!(target: "dsv41_decode_probe", "invalid {ENV}; expected comma-separated token positions");
                None
            }
        }
    }

    pub(crate) fn capture(&self, rank: usize, rows: impl Iterator<Item = Row>) -> Option<Guard> {
        let rows: Vec<_> = rows.collect();
        let lanes: Vec<_> = rows
            .iter()
            .enumerate()
            .filter(|(_, row)| self.0.contains(&row.absolute_start))
            .map(|(lane, _)| lane)
            .collect();
        if lanes.is_empty() {
            return None;
        }
        let event = json!({"phase": "begin", "rank": rank, "rows": rows});
        tracing::info!(target: "dsv41_decode_probe", "DSV41_DECODE_PROBE {event}");
        CAPTURE.with(|slot| {
            let previous = slot.replace(Some(Capture { rank, rows, lanes }));
            assert!(previous.is_none(), "nested DeepSeek decode probe");
        });
        Some(Guard)
    }
}

pub(crate) fn is_active() -> bool {
    CAPTURE.with(|slot| slot.borrow().is_some())
}

pub(crate) fn record(layer: Option<usize>, operator: &str, tensor: &Tensor) -> Result<()> {
    CAPTURE.with(|slot| {
        let active = slot.borrow();
        let Some(Capture { rank, rows, lanes }) = active.as_ref() else {
            return Ok(());
        };
        let batch_width = tensor.dim(0)?;
        if batch_width != rows.len() {
            candle_core::bail!(
                "DeepSeek decode probe {operator}: expected {} rows, got {batch_width}",
                rows.len()
            );
        }
        for &lane in lanes {
            let row = &rows[lane];
            let mut hashes = hash_tensor_rows(&tensor.narrow(0, lane, 1)?)?;
            let hash = hashes.pop().expect("one selected decode row");
            let event = json!({
                "phase": "operator",
                "rank": rank,
                "sequence_id": row.sequence_id,
                "lane": lane,
                "batch_width": batch_width,
                "absolute_start": row.absolute_start,
                "input_token_id": row.input_token_id,
                "layer": layer,
                "operator": operator,
                "dtype": format!("{:?}", tensor.dtype()),
                "row_shape": &tensor.dims()[1..],
                "sha256": hash,
            });
            tracing::info!(target: "dsv41_decode_probe", "DSV41_DECODE_PROBE {event}");
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn capture_selects_matching_lanes_and_clears_on_drop() -> Result<()> {
        let positions = Positions(BTreeSet::from([8200]));
        let rows = || {
            [8199, 8200, 8201]
                .into_iter()
                .enumerate()
                .map(|(i, start)| Row {
                    sequence_id: i + 10,
                    absolute_start: start,
                    input_token_id: 42,
                })
        };
        let guard = positions.capture(0, rows()).unwrap();
        CAPTURE.with(|slot| {
            let capture = slot.borrow();
            let capture = capture.as_ref().unwrap();
            assert_eq!(capture.lanes, [1]);
            assert_eq!(capture.rows[1].sequence_id, 11);
        });
        let tensor = Tensor::new(&[[1u32], [2], [3]], &Device::Cpu)?;
        record(Some(0), "route_ids", &tensor)?;
        drop(guard);
        CAPTURE.with(|slot| assert!(slot.borrow().is_none()));
        assert!(positions.capture(0, rows().take(1)).is_none());
        Ok(())
    }
}
