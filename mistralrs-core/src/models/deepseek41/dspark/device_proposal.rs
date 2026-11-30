use std::{ptr::null_mut, sync::Arc};

use anyhow::{ensure, Result};
use candle_core::{cuda_backend::cudarc::driver::DevicePtr, DType, Storage, Tensor};

use super::{DsparkProposal, MARKOV_RANK, PROPOSAL_STATUS_BASE};

const MIN_WORLD: usize = 4;
const MAX_WORLD: usize = 8;
const LOGITS_ERROR: f32 = -1.0;
const TOKEN_ERROR: f32 = -2.0;

extern "C" {
    fn mistralrs_v100_dsv41_dspark_continue(
        pairs: *const f32,
        table: *const u16,
        result: *mut f32,
        next: *mut f32,
        begin: u32,
        rows: u32,
        world: u32,
        stream: i64,
    ) -> i32;
}

pub(super) struct Continuation<'a> {
    table: &'a Tensor,
    local_markov: Tensor,
    selected: Tensor,
    vocab_start: u32,
    vocab_rows: u32,
}

impl<'a> Continuation<'a> {
    pub(super) fn new(
        table: &'a Tensor,
        vocab_start: usize,
        vocab_rows: usize,
        proposals: usize,
    ) -> Result<Self> {
        ensure!(
            table.device().is_cuda()
                && table.dtype() == DType::BF16
                && table.dims() == [vocab_rows, MARKOV_RANK]
                && table.is_contiguous()
                && vocab_rows > 0
                && vocab_rows <= PROPOSAL_STATUS_BASE as usize / MIN_WORLD
                && vocab_start < vocab_rows * MAX_WORLD
                && vocab_start.is_multiple_of(vocab_rows),
            "DSpark device continuation requires the contiguous TP Markov table"
        );
        let local_markov = Tensor::zeros((1, MARKOV_RANK), DType::F32, table.device())?;
        let selected = Tensor::zeros(proposals, DType::F32, table.device())?;
        Ok(Self {
            table,
            local_markov,
            selected,
            vocab_start: u32::try_from(vocab_start)?,
            vocab_rows: u32::try_from(vocab_rows)?,
        })
    }

    pub(super) fn markov(&self) -> &Tensor {
        &self.local_markov
    }

    pub(super) fn select(&self, candidates: &Tensor, row: usize) -> Result<()> {
        let elem_count = candidates.elem_count();
        let world = elem_count / 2;
        ensure!(
            candidates.device().same_device(self.table.device())
                && candidates.dtype() == DType::F32
                && elem_count == 2 * world
                && matches!(world, MIN_WORLD | MAX_WORLD)
                && candidates.is_contiguous()
                && row < self.selected.elem_count(),
            "DSpark device continuation requires contiguous score/token pairs"
        );
        let stream = self.table.device().as_cuda_device()?.cuda_stream();
        macro_rules! view {
            ($tensor:expr, $ty:ty, $offset:expr, $guard:ident, $view:ident) => {
                let ($guard, layout) = $tensor.storage_and_layout();
                let Storage::Cuda(storage) = &*$guard else {
                    anyhow::bail!("DSpark device continuation requires CUDA storage");
                };
                let slice = storage.as_cuda_slice::<$ty>()?;
                ensure!(
                    Arc::ptr_eq(slice.stream(), &stream),
                    "DSpark continuation buffer uses another CUDA stream"
                );
                let $view = slice.slice(layout.start_offset() + $offset..);
            };
        }
        view!(candidates, f32, 0, candidates_storage, candidates_view);
        view!(self.table, half::bf16, 0, table_storage, table_view);
        view!(self.selected, f32, row, selected_storage, selected_view);
        view!(self.local_markov, f32, 0, markov_storage, markov_view);
        let (pairs, _pairs_event) = candidates_view.device_ptr(&stream);
        let (table, _table_event) = table_view.device_ptr(&stream);
        let (selected, _selected_event) = selected_view.device_ptr(&stream);
        let (markov, _markov_event) = markov_view.device_ptr(&stream);
        let next = if row + 1 == self.selected.elem_count() {
            null_mut()
        } else {
            markov as *mut f32
        };
        // These private writes and all their consumers are ordered on the same Candle stream.
        let status = unsafe {
            mistralrs_v100_dsv41_dspark_continue(
                pairs as *const f32,
                table as *const u16,
                selected as *mut f32,
                next,
                self.vocab_start,
                self.vocab_rows,
                world as u32,
                stream.cu_stream() as i64,
            )
        };
        ensure!(
            status == 0,
            "DSpark device continuation CUDA status {status}"
        );
        Ok(())
    }

    pub(super) fn finish(self, scores: Vec<Tensor>) -> Result<DsparkProposal> {
        let count = self.selected.elem_count();
        let packet = if scores.is_empty() {
            self.selected
        } else {
            let mut parts = Vec::with_capacity(scores.len() + 1);
            parts.push(&self.selected);
            parts.extend(&scores);
            Tensor::cat(&parts, 0)?
        };
        let packet = packet.to_vec1::<f32>()?;
        let (selected, confidence) = packet.split_at(count);
        let mut error = None;
        let mut tokens = Vec::with_capacity(count);
        for &value in selected {
            let invalid = match value {
                LOGITS_ERROR => Some("DSpark logits contain a non-finite value"),
                TOKEN_ERROR => Some("DSpark device continuation received an invalid token ID"),
                _ => None,
            };
            if let Some(message) = invalid {
                error.get_or_insert(message);
            }
            tokens.push(if invalid.is_some() { 0 } else { value as u32 });
        }
        if confidence.iter().any(|value| !value.is_finite()) {
            error.get_or_insert("DSpark confidence contains a non-finite value");
        }
        Ok(DsparkProposal {
            tokens,
            confidence: confidence.to_vec(),
            device_error: error,
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    const WORLD: usize = MIN_WORLD;
    const SHARD_ROWS: usize = 4;
    const BF16_BITS: [u16; 6] = [0, 0x8000, 1, 0x8001, 0x3f80, 0xbf81];

    #[test]
    #[ignore = "requires CUDA"]
    fn selects_tp4_ties_and_gathers_markov_bits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let cases = [
            ([-0., 3., 0., 5., -1., 9., 0., 12.], 3),
            ([0., 0., -0., 7., f32::from_bits(1), 10., -1., 13.], 10),
            (
                [-1., 1., -2., 6., -3., 11., f32::from_bits(0x8000_0001), 14.],
                14,
            ),
            ([0., 0., 5., 5., 1., 10., 5., 15.], 5),
        ];
        for rank in 0..WORLD {
            let start = rank * SHARD_ROWS;
            let values = (0..SHARD_ROWS * MARKOV_RANK)
                .map(|index| half::bf16::from_bits(BF16_BITS[(index + start) % BF16_BITS.len()]))
                .collect::<Vec<_>>();
            let table = Tensor::from_vec(values, (SHARD_ROWS, MARKOV_RANK), &device)?;
            let continuation = Continuation::new(&table, start, SHARD_ROWS, cases.len())?;
            let mut previous = vec![0; MARKOV_RANK];
            for (row, &(pairs, selected)) in cases.iter().enumerate() {
                continuation.select(&Tensor::from_slice(&pairs, (1, 2 * WORLD), &device)?, row)?;
                let bits = continuation
                    .markov()
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>();
                if row + 1 != cases.len() {
                    previous = if (start..start + SHARD_ROWS).contains(&selected) {
                        let expected =
                            table.narrow(0, selected - start, 1)?.to_dtype(DType::F32)?;
                        expected
                            .flatten_all()?
                            .to_vec1::<f32>()?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect()
                    } else {
                        vec![0; MARKOV_RANK]
                    };
                }
                assert_eq!(bits, previous);
            }
            let result = continuation.finish(Vec::new())?;
            assert_eq!(result.tokens, [3, 10, 14, 5]);
            assert!(result.device_error.is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn reports_deferred_candidate_and_confidence_failures() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let table = Tensor::from_vec(
            vec![half::bf16::from_f32(1.); SHARD_ROWS * MARKOV_RANK],
            (SHARD_ROWS, MARKOV_RANK),
            &device,
        )?;
        let pairs = [1., 1., 0., 5., -1., 9., -2., 13.];
        for (packet_index, invalid, expected) in [
            (2, f32::NAN, "DSpark logits contain a non-finite value"),
            (2, f32::INFINITY, "DSpark logits contain a non-finite value"),
            (
                2,
                f32::NEG_INFINITY,
                "DSpark logits contain a non-finite value",
            ),
            (
                3,
                5.5,
                "DSpark device continuation received an invalid token ID",
            ),
            (
                3,
                1.,
                "DSpark device continuation received an invalid token ID",
            ),
        ] {
            let continuation = Continuation::new(&table, 0, SHARD_ROWS, 2)?;
            let mut malformed = pairs;
            malformed[packet_index] = invalid;
            continuation.select(&Tensor::from_slice(&malformed, (1, 2 * WORLD), &device)?, 0)?;
            assert!(continuation
                .markov()
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|&value| value.to_bits() == 0));
            continuation.select(&Tensor::from_slice(&pairs, (1, 2 * WORLD), &device)?, 1)?;
            let result = continuation.finish(Vec::new())?;
            assert_eq!(result.tokens, [0, 1]);
            assert_eq!(result.device_error, Some(expected));
        }
        let continuation = Continuation::new(&table, 0, SHARD_ROWS, 1)?;
        continuation.select(&Tensor::from_slice(&pairs, (1, 2 * WORLD), &device)?, 0)?;
        let result = continuation.finish(vec![Tensor::from_slice(&[f32::NAN], 1, &device)?])?;
        assert_eq!(result.tokens, [1]);
        assert_eq!(
            result.device_error,
            Some("DSpark confidence contains a non-finite value")
        );
        Ok(())
    }
}
