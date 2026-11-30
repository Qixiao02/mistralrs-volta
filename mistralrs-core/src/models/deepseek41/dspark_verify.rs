use anyhow::{ensure, Result};
use candle_core::Tensor;

use super::{write_wrapped, SeqState};
use crate::models::deepseek41::dspark_taps::DsparkTaps;

pub(crate) const MAX_VERIFY_ROWS: usize = crate::models::deepseek41::dspark_taps::VERIFY_ROWS;

#[derive(Default)]
pub(super) struct VerifyRaw {
    pub(super) projections: Option<(Tensor, Tensor)>,
}

struct WindowCheckpoint {
    layer: usize,
    base: usize,
    rows: Tensor,
}

struct SourceCheckpoint {
    layer: usize,
    kv_len: usize,
    index_len: usize,
    carry: Option<(Tensor, Tensor)>,
}

#[must_use]
pub(crate) struct VerifyTxn<'a> {
    state: &'a mut SeqState,
    position: usize,
    width: usize,
    history_len: usize,
    taps: Option<DsparkTaps>,
    windows: Vec<WindowCheckpoint>,
    sources: Vec<SourceCheckpoint>,
    active: bool,
}

impl<'a> VerifyTxn<'a> {
    pub(crate) fn begin(state: &'a mut SeqState, width: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_VERIFY_ROWS).contains(&width),
            "invalid verification width {width}"
        );
        ensure!(
            !state.verify_active,
            "sequence already has a verification in progress"
        );
        let position = state.position;
        let mut windows = Vec::with_capacity(state.windows.len());
        for (&layer, ring) in &state.windows {
            ensure!(
                ring.seen == position && width <= ring.window,
                "unfinished verification window {layer}"
            );
            let first = position % ring.window;
            let head = width.min(ring.window - first);
            let mut parts = vec![ring.rows.narrow(0, first, head)?];
            if head < width {
                parts.push(ring.rows.narrow(0, 0, width - head)?);
            }
            windows.push(WindowCheckpoint {
                layer,
                base: ring.base,
                rows: Tensor::cat(&parts, 0)?.force_contiguous()?,
            });
        }
        let mut sources = Vec::with_capacity(state.sources.len());
        for (&layer, source) in &state.sources {
            ensure!(
                source.pushed == position
                    && source.kv.len == position / source.ratio
                    && source.index_k.len == position / source.ratio,
                "unfinished verification source {layer}"
            );
            let groups = (position + width) / source.ratio - position / source.ratio;
            source.kv.reserve(groups)?;
            source.index_k.reserve(groups)?;
            let carry = if source.ratio > 1 {
                Some((source.kv_rows.copy()?, source.score_rows.copy()?))
            } else {
                None
            };
            sources.push(SourceCheckpoint {
                layer,
                kv_len: source.kv.len,
                index_len: source.index_k.len,
                carry,
            });
        }
        let history_len = state.ngram_history.len();
        ensure!(
            history_len == 0 || history_len == position,
            "unfinished verification token history"
        );
        let taps = state.dspark_taps.clone();
        for source in state.sources.values_mut().filter(|source| source.ratio > 1) {
            source.verify_raw = Some(VerifyRaw::default());
        }
        state.verify_active = true;
        Ok(Self {
            state,
            position,
            width,
            history_len,
            taps,
            windows,
            sources,
            active: true,
        })
    }

    pub(crate) fn state(&mut self) -> &mut SeqState {
        self.state
    }

    pub(crate) fn commit(mut self, keep_rows: usize) -> Result<()> {
        ensure!(
            (1..=self.width).contains(&keep_rows),
            "invalid retained verification rows {keep_rows}"
        );
        let end = self.position + self.width;
        ensure!(
            self.state.position == end,
            "verification did not finish its token block"
        );
        for checkpoint in &self.windows {
            ensure!(
                self.state.windows[&checkpoint.layer].seen == end,
                "verification window is unfinished"
            );
        }
        for checkpoint in &self.sources {
            let source = &self.state.sources[&checkpoint.layer];
            ensure!(
                source.pushed == end
                    && source.kv.len == end / source.ratio
                    && source.index_k.len == end / source.ratio,
                "verification source is unfinished"
            );
            if keep_rows < self.width && source.ratio > 1 {
                let projection = source
                    .verify_raw
                    .as_ref()
                    .and_then(|raw| raw.projections.as_ref());
                ensure!(
                    projection.is_some_and(|(kv, score)| {
                        kv.dims() == [self.width, source.kv_rows.dims()[1]]
                            && score.dims() == kv.dims()
                    }),
                    "verification compressor projections are missing"
                );
            }
        }
        ensure!(
            self.state.ngram_history.is_empty() || self.state.ngram_history.len() == end,
            "verification token history is unfinished"
        );
        self.restore(keep_rows)?;
        self.active = false;
        Ok(())
    }

    pub(crate) fn rollback(mut self) -> Result<()> {
        self.restore(0)?;
        self.active = false;
        Ok(())
    }

    fn restore(&mut self, keep_rows: usize) -> Result<()> {
        let end = self.position + keep_rows;
        for checkpoint in &self.windows {
            let ring = self.state.windows.get_mut(&checkpoint.layer).unwrap();
            if keep_rows < self.width {
                let rejected = checkpoint
                    .rows
                    .narrow(0, keep_rows, self.width - keep_rows)?;
                write_wrapped(&ring.rows, end % ring.window, &rejected)?;
            }
            ring.seen = end;
            ring.base = checkpoint.base;
        }
        for checkpoint in &self.sources {
            let source = self.state.sources.get_mut(&checkpoint.layer).unwrap();
            if keep_rows < self.width {
                if let Some((kv, score)) = &checkpoint.carry {
                    source.kv_rows.slice_set(kv, 0, 0)?;
                    source.score_rows.slice_set(score, 0, 0)?;
                    if keep_rows > 0 {
                        let (kv, score) = source
                            .verify_raw
                            .as_ref()
                            .unwrap()
                            .projections
                            .as_ref()
                            .unwrap();
                        source.store_tail(
                            &kv.narrow(0, 0, keep_rows)?,
                            &score.narrow(0, 0, keep_rows)?,
                            self.position,
                        )?;
                    }
                }
            }
            let groups = end / source.ratio - self.position / source.ratio;
            source.pushed = end;
            source.kv.len = checkpoint.kv_len + groups;
            source.index_k.len = checkpoint.index_len + groups;
        }
        if keep_rows == 0 {
            self.state.ngram_history.truncate(self.history_len);
            self.state.dspark_taps = self.taps.clone();
        } else {
            self.state.ngram_history.truncate(end);
            if let Some(taps) = &mut self.state.dspark_taps {
                taps.truncate(end)?;
            }
        }
        self.state.position = end;
        for source in self.state.sources.values_mut() {
            source.verify_raw = None;
        }
        self.state.verify_active = false;
        Ok(())
    }
}

impl Drop for VerifyTxn<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Err(error) = self.restore(0) {
                tracing::error!(%error, "DeepSeek verification rollback failed");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use anyhow::bail;
    use candle_core::{DType, Device};

    use super::*;
    use crate::models::deepseek41::{config::tests::tiny_config, state::RowCache};

    const TEST_WINDOW: usize = 128;
    const TEST_CAPACITY: usize = 256;

    fn new_state(packed: bool) -> Result<SeqState> {
        let mut config = tiny_config();
        config.window_size = TEST_WINDOW;
        let plans = config.layer_plans()?;
        let mut state = SeqState::new(
            &config,
            &plans,
            0..config.num_hidden_layers,
            TEST_CAPACITY,
            &Device::Cpu,
        )?;
        if packed {
            for source in state.sources.values_mut() {
                source.kv = RowCache::with_storage(TEST_CAPACITY, 4, DType::U8, &Device::Cpu)?;
                source.index_k = RowCache::with_storage(TEST_CAPACITY, 2, DType::U8, &Device::Cpu)?;
            }
        }
        Ok(state)
    }

    fn projected(first: usize, count: usize, dim: usize) -> Result<Tensor> {
        let data = (first..first + count)
            .flat_map(|position| (0..dim).map(move |col| position as f32 + col as f32 / dim as f32))
            .collect::<Vec<_>>();
        Ok(Tensor::from_vec(data, (count, dim), &Device::Cpu)?)
    }

    fn append_cache(cache: &mut RowCache, first: usize, count: usize) -> Result<()> {
        let dim = cache.rows.dim(1)?;
        let rows = projected(first, count, dim)?.to_dtype(cache.rows.dtype())?;
        cache.rows.slice_set(&rows, 0, cache.len)?;
        cache.advance(count)?;
        Ok(())
    }

    fn forward(state: &mut SeqState, width: usize, fail_after: Option<usize>) -> Result<()> {
        let start = state.position;
        let mut mutations = 0;
        let mut checkpoint = || {
            let fail = fail_after == Some(mutations);
            mutations += 1;
            if fail {
                bail!("injected verification failure");
            }
            Ok(())
        };
        state
            .ngram_history
            .extend((start..start + width).map(|position| position as u32));
        checkpoint()?;
        for ring in state.windows.values_mut() {
            ring.append(&projected(start, width, ring.rows.dim(1)?)?)?;
            checkpoint()?;
        }
        for source in state.sources.values_mut() {
            let kv = projected(start, width, source.kv_rows.dim(1)?)?;
            let score = (&kv + 0.25)?;
            source.record_verify_raw(&kv, Some(&score))?;
            if source.ratio > 1 {
                source.store_tail(&kv, &score, start)?;
            }
            checkpoint()?;
            let first = start / source.ratio;
            let count = (start + width) / source.ratio - first;
            append_cache(&mut source.kv, first, count)?;
            checkpoint()?;
            append_cache(&mut source.index_k, first, count)?;
            source.pushed += width;
            checkpoint()?;
        }
        state.position += width;
        checkpoint()
    }

    fn assert_carry_matches(actual: &SeqState, expected: &SeqState) -> Result<()> {
        for (&layer, source) in &actual.sources {
            let reference = &expected.sources[&layer];
            for (actual, expected) in [
                (&source.kv_rows, &reference.kv_rows),
                (&source.score_rows, &reference.score_rows),
            ] {
                assert_eq!(
                    actual.flatten_all()?.to_vec1::<f32>()?,
                    expected.flatten_all()?.to_vec1::<f32>()?
                );
            }
            assert!(source.verify_raw.is_none());
        }
        Ok(())
    }

    #[test]
    fn every_accepted_prefix_matches_serial_across_ring_wrap_and_compression_parity() -> Result<()>
    {
        for packed in [false, true] {
            for start in [1, 2, 125, 126, 127, 128, 129] {
                for keep in 1..=MAX_VERIFY_ROWS {
                    let mut actual = new_state(packed)?;
                    let mut expected = new_state(packed)?;
                    forward(&mut actual, start, None)?;
                    forward(&mut expected, start, None)?;
                    let mut txn = VerifyTxn::begin(&mut actual, MAX_VERIFY_ROWS)?;
                    forward(txn.state(), MAX_VERIFY_ROWS, None)?;
                    txn.commit(keep)?;
                    forward(&mut expected, keep, None)?;
                    assert_eq!(actual.snapshot_bytes()?, expected.snapshot_bytes()?);
                    assert_carry_matches(&actual, &expected)?;
                    assert!(!actual.verifying());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn errors_after_each_mutation_restore_the_original_state_on_drop() -> Result<()> {
        for packed in [false, true] {
            let mut state = new_state(packed)?;
            forward(&mut state, 127, None)?;
            let bytes = state.snapshot_bytes()?;
            let mutation_count = 2 + state.windows.len() + 3 * state.sources.len();
            for fault in 0..mutation_count {
                let mut txn = VerifyTxn::begin(&mut state, MAX_VERIFY_ROWS)?;
                assert!(forward(txn.state(), MAX_VERIFY_ROWS, Some(fault)).is_err());
                drop(txn);
                assert_eq!(state.snapshot_bytes()?, bytes);
                assert!(!state.verifying());
            }
        }
        Ok(())
    }

    #[test]
    fn checkpoints_are_bounded_and_nested_verification_is_rejected() -> Result<()> {
        let mut state = new_state(false)?;
        forward(&mut state, 129, None)?;
        let expected_bytes = MAX_VERIFY_ROWS
            * state
                .windows
                .values()
                .map(|ring| ring.rows.dim(1).unwrap() * DType::F16.size_in_bytes())
                .sum::<usize>()
            + state
                .sources
                .values()
                .filter(|source| source.ratio > 1)
                .map(|source| {
                    (source.kv_rows.elem_count() + source.score_rows.elem_count())
                        * DType::F32.size_in_bytes()
                })
                .sum::<usize>();
        let before = state.snapshot_bytes()?;
        let mut txn = VerifyTxn::begin(&mut state, MAX_VERIFY_ROWS)?;
        let actual_bytes = txn
            .windows
            .iter()
            .map(|window| super::super::tensor_bytes(&window.rows))
            .sum::<usize>()
            + txn
                .sources
                .iter()
                .filter_map(|source| source.carry.as_ref())
                .map(|(kv, score)| {
                    super::super::tensor_bytes(kv) + super::super::tensor_bytes(score)
                })
                .sum::<usize>();
        assert_eq!(actual_bytes, expected_bytes);
        assert!(VerifyTxn::begin(txn.state(), 1).is_err());
        assert!(txn.state().snapshot_bytes().is_err());
        txn.rollback()?;
        assert_eq!(state.snapshot_bytes()?, before);
        Ok(())
    }
}
