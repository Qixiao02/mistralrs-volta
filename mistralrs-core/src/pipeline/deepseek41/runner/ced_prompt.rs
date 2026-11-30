use std::collections::HashMap;

use anyhow::{ensure, Result};
use candle_core::Tensor;

use super::{super::inputs::StepRow, kv_observe, prepare_prompt_taps, Deepseek41Runner};
use crate::{
    distributed::group_fail_stop,
    models::deepseek41::model_ced::{CedPrefillCursor, CedPrefillStep, CED_MIN_TAIL_TOKENS},
};

const INTERLEAVED_PREFILL_ENV: &str = "MISTRALRS_V100_DSV41_INTERLEAVED_PREFILL";
const TAIL_LOGIT_ROWS: usize = 1;

pub(in crate::pipeline::deepseek41) struct CedPromptRequest<'a> {
    pub seq_id: usize,
    pub start: usize,
    // The full immutable prompt is needed for exact snapshot keys at its boundaries.
    pub tokens: &'a [u32],
    pub capacity: usize,
}

pub(in crate::pipeline::deepseek41) enum CedPromptAdvance {
    Pending {
        cursor: CedPrefillCursor,
        processed_tokens: usize,
        cached_tokens: usize,
    },
    Complete {
        logits: Tensor,
        processed_tokens: usize,
        cached_tokens: usize,
    },
}

impl Deepseek41Runner {
    pub(in crate::pipeline::deepseek41) fn ced_prompt_quantum_enabled(&self) -> bool {
        std::env::var_os(INTERLEAVED_PREFILL_ENV).is_some_and(|value| value == "1")
            && self.ragged_decode_enabled()
            && self.route_trace.is_none()
            && self.decode_probe.is_none()
            && self.model.ced_enabled().is_ok_and(|enabled| enabled)
            && self.model.ced_supported()
    }

    pub(in crate::pipeline::deepseek41) fn advance_ced_prompt_quantum(
        &mut self,
        request: CedPromptRequest<'_>,
        cursor: Option<CedPrefillCursor>,
    ) -> Result<CedPromptAdvance> {
        let seq_id = request.seq_id;
        let result = self.run_ced_prompt_quantum(request, cursor);
        if let Err(error) = &result {
            if self.should_stop_group(error, true) {
                group_fail_stop(&format!("DeepSeek CED prompt quantum failed: {error:#}"));
            }
            self.discard_incomplete_ced_prompt(seq_id);
        }
        result
    }

    pub(in crate::pipeline::deepseek41) fn discard_incomplete_ced_prompt(&mut self, seq_id: usize) {
        self.states.discard(seq_id);
        self.reset_dspark(seq_id);
        self.clear_prompt_cached_tokens(&[seq_id]);
        if let Some(snapshots) = &mut self.snapshots {
            snapshots.take_mark(seq_id);
        }
    }

    fn run_ced_prompt_quantum(
        &mut self,
        request: CedPromptRequest<'_>,
        cursor: Option<CedPrefillCursor>,
    ) -> Result<CedPromptAdvance> {
        let CedPromptRequest {
            seq_id,
            start,
            tokens,
            capacity,
        } = request;
        let first = cursor.is_none();
        ensure!(
            first == (start == 0) && start < tokens.len() && tokens.len() <= capacity,
            "invalid CED prompt quantum for sequence {seq_id} at {start}"
        );
        #[cfg(feature = "nccl")]
        ensure!(
            !self
                .active_ram
                .as_ref()
                .is_some_and(|active| active.is_parked(seq_id)),
            "sequence {seq_id} is parked and must be resumed before forwarding"
        );
        let (mut slot, effective_chunk) = if first {
            ensure!(
                self.ced_prompt_quantum_enabled(),
                "interleaved CED is disabled"
            );
            let effective_chunk = self.prepare_prompt_vram()?;
            let slot = self.begin_prompt_state(seq_id, capacity)?;
            (slot, effective_chunk)
        } else {
            (self.states.checkout(seq_id)?, self.chunk)
        };
        // Prefix-resumed CED leaves state.position at restored_tokens until the final chunk commits.
        ensure!(
            if first {
                slot.state.position == 0
            } else {
                slot.state.position < start
            },
            "sequence {seq_id} already committed its CED prompt"
        );
        if first && self.dspark.is_some() {
            self.reset_dspark(seq_id);
            slot.state.dspark_taps = Some(Default::default());
        }
        let mut snapshot_key = None;
        let mut hit = None;
        if first {
            if let Some(snapshots) = &mut self.snapshots {
                snapshots.take_mark(seq_id);
                snapshot_key = snapshots.key(tokens);
                if let Some(key) = &snapshot_key {
                    hit = snapshots.restore(key, &mut slot.state, &self.model, tokens.len())?;
                }
            }
        }
        let restored = hit.is_some();
        let (logits, processed_tokens, cached_tokens) = if let Some(logits) = hit {
            (logits, tokens.len(), tokens.len())
        } else if let Some(cursor) = cursor {
            let processed_tokens = cursor.chunk_size().min(tokens.len() - start);
            let chunk = &tokens[start..start + processed_tokens];
            match self
                .model
                .advance_ced_prefill(cursor, start, chunk, &mut slot.state)?
            {
                CedPrefillStep::Pending(cursor) => {
                    self.states.put_back(seq_id, slot);
                    return Ok(CedPromptAdvance::Pending {
                        cursor,
                        processed_tokens,
                        cached_tokens: 0,
                    });
                }
                CedPrefillStep::Complete(prefill) => (prefill.logits, processed_tokens, 0),
            }
        } else {
            prepare_prompt_taps(&mut slot.state, self.dspark.is_some());
            let restored_tokens = self.restore_prefix_cache(tokens, &mut slot.state)?;
            let tail_len = tokens.len() - restored_tokens;
            if restored_tokens > 0 && tail_len < CED_MIN_TAIL_TOKENS {
                let tail_row = StepRow {
                    seq_id,
                    prompt: true,
                    start: restored_tokens,
                    tokens: tokens[restored_tokens..].to_vec(),
                    capacity,
                    images: None,
                };
                let logits = self.run_chunks(
                    &tail_row,
                    &mut slot.state,
                    &HashMap::new(),
                    effective_chunk,
                    true,
                )?;
                (logits, tokens.len(), restored_tokens)
            } else {
                let cursor = if restored_tokens > 0 {
                    self.model.begin_ced_prefill_from(
                        restored_tokens,
                        tokens.len(),
                        effective_chunk,
                        TAIL_LOGIT_ROWS,
                        &slot.state,
                    )?
                } else {
                    self.model.begin_ced_prefill(
                        tokens.len(),
                        effective_chunk,
                        TAIL_LOGIT_ROWS,
                        &slot.state,
                    )?
                };
                let tail_chunk = cursor.chunk_size().min(tail_len);
                let chunk = &tokens[restored_tokens..restored_tokens + tail_chunk];
                let processed_tokens = restored_tokens + tail_chunk;
                match self.model.advance_ced_prefill(
                    cursor,
                    restored_tokens,
                    chunk,
                    &mut slot.state,
                )? {
                    CedPrefillStep::Pending(cursor) => {
                        self.states.put_back(seq_id, slot);
                        return Ok(CedPromptAdvance::Pending {
                            cursor,
                            processed_tokens,
                            cached_tokens: restored_tokens,
                        });
                    }
                    CedPrefillStep::Complete(prefill) => {
                        (prefill.logits, processed_tokens, restored_tokens)
                    }
                }
            }
        };
        ensure!(
            slot.state.position == tokens.len(),
            "sequence {seq_id} did not commit the full CED prompt"
        );
        if !restored {
            self.capture_prefix_cache(tokens, &slot.state)?;
        }
        if let Some(snapshots) = &mut self.snapshots {
            if restored
                || snapshot_key
                    .or_else(|| snapshots.key(tokens))
                    .is_some_and(|key| snapshots.capture(key, &slot.state, &logits))
            {
                snapshots.mark(seq_id);
            }
        }
        self.seed_dspark(seq_id, &slot.state)?;
        self.model.device.synchronize()?;
        self.states.put_back(seq_id, slot);
        if self.kv_observe {
            kv_observe::emit(&self.states, &self.model, "prefill_done", &[seq_id]);
        }
        Ok(CedPromptAdvance::Complete {
            logits,
            processed_tokens,
            cached_tokens,
        })
    }
}
