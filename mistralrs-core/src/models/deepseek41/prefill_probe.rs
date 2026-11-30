use std::cell::RefCell;

use candle_core::{Result, Tensor};
use serde::Serialize;

use super::probe_hash::hash_tensor_rows;

pub(super) const LAYERS: usize = 4;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Scope {
    Local,
    Replicated,
    TpPartial,
}

#[derive(Serialize)]
pub(super) struct Record {
    layer: usize,
    operator: &'static str,
    scope: Scope,
    start: usize,
    stride: usize,
    shape: Vec<usize>,
    dtype: String,
    hashes: Vec<String>,
}

struct Capture {
    records: Vec<Record>,
    serving_drift: bool,
}

thread_local! {
    static RECORDS: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(super) fn capture<T>(
    run: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<(T, Vec<Record>)> {
    capture_impl(false, run)
}

pub(super) fn capture_serving_drift<T>(
    run: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<(T, Vec<Record>)> {
    capture_impl(true, run)
}

fn capture_impl<T>(
    serving_drift: bool,
    run: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<(T, Vec<Record>)> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RECORDS.with(|slot| *slot.borrow_mut() = None);
        }
    }

    anyhow::ensure!(
        RECORDS.with(|slot| slot.borrow().is_none()),
        "nested prefill capture"
    );
    RECORDS.with(|slot| {
        *slot.borrow_mut() = Some(Capture {
            records: Vec::new(),
            serving_drift,
        })
    });
    let _reset = Reset;
    let value = run()?;
    let records = RECORDS.with(|slot| slot.borrow_mut().take().unwrap());
    Ok((value, records.records))
}

pub(super) fn enabled(layer: usize) -> bool {
    RECORDS.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|capture| capture.serving_drift || layer < LAYERS)
    })
}

pub(super) fn record(
    layer: usize,
    operator: &'static str,
    scope: Scope,
    start: usize,
    tensor: &Tensor,
) -> Result<()> {
    record_strided(layer, operator, scope, start, 1, tensor)
}

pub(super) fn record_strided(
    layer: usize,
    operator: &'static str,
    scope: Scope,
    start: usize,
    stride: usize,
    tensor: &Tensor,
) -> Result<()> {
    let record = RECORDS.with(|slot| {
        slot.borrow().as_ref().is_some_and(|capture| {
            if !capture.serving_drift || layer < LAYERS {
                return layer < LAYERS;
            }
            if layer >= 20 {
                return operator.starts_with("cone_");
            }
            matches!(
                operator,
                "attn_input"
                    | "index_selection"
                    | "attn_output"
                    | "ffn_input"
                    | "route_ids"
                    | "route_weights"
                    | "moe_output"
                    | "compress_cache"
                    | "index_key_cache"
            )
        })
    });
    if !record || tensor.dim(0)? == 0 {
        return Ok(());
    }
    let hashes = hash_tensor_rows(tensor)?;
    RECORDS.with(|slot| {
        slot.borrow_mut().as_mut().unwrap().records.push(Record {
            layer,
            operator,
            scope,
            start,
            stride,
            shape: tensor.dims()[1..].to_vec(),
            dtype: format!("{:?}", tensor.dtype()),
            hashes,
        });
    });
    Ok(())
}
