//! Which way the copies of a pass go: the stage handoff on the compute stream or a copy stream of its own, the
//! embedding rows through the mapped host table or through pinned staging.

use super::tuning::{EmbedGather, HandoffCopy};

/// Rows a rank must hand over before the copy leaves the compute stream. A decode step's rows are on the host before a
/// second stream would have started, and nothing waits behind them: the next step needs their token first.
pub const STREAM_COPY_MIN_ROWS: usize = 64;
/// Rows a prefill pass must embed before its ids stay on the host; below it the mapped read costs under a millisecond.
pub const STAGED_MIN_ROWS: usize = 1024;
/// Rows the staging buffers hold: one prefill pass.
pub const STAGED_MAX_ROWS: usize = 8192;

/// The stream that carries a handoff's device-to-host copy and its flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyRoute {
    Inline,
    Stream,
}

/// The route of a handoff in which this rank hands over `rows` rows.
pub const fn handoff_route(mode: HandoffCopy, rows: usize) -> CopyRoute {
    match mode {
        HandoffCopy::Stream if rows >= STREAM_COPY_MIN_ROWS => CopyRoute::Stream,
        HandoffCopy::Stream | HandoffCopy::Inline => CopyRoute::Inline,
    }
}

/// What a pass is to its sequences. Only a decode step may be captured into a CUDA graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Prefill,
    Decode,
}

impl PassKind {
    pub const fn of_prompt(prompt: bool) -> Self {
        if prompt {
            Self::Prefill
        } else {
            Self::Decode
        }
    }
}

/// How the first stage reads the embedding rows of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedRoute {
    /// A device kernel reads the mapped host table; the ids are on the device.
    Mapped,
    /// The host collects the rows and uploads them beside the compute stream; the ids stay on the host.
    Staged,
}

/// The route of a pass of `rows` rows. A decode step stays mapped: its ids sit in a graph's input buffer.
pub const fn embed_route(mode: EmbedGather, kind: PassKind, rows: usize) -> EmbedRoute {
    match (mode, kind) {
        (EmbedGather::Staged, PassKind::Prefill)
            if rows >= STAGED_MIN_ROWS && rows <= STAGED_MAX_ROWS =>
        {
            EmbedRoute::Staged
        }
        _ => EmbedRoute::Mapped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_steps_and_short_handoffs_stay_on_the_compute_stream() {
        for rows in [1, 2, 4, 8, STREAM_COPY_MIN_ROWS - 1] {
            assert_eq!(handoff_route(HandoffCopy::Stream, rows), CopyRoute::Inline);
        }
        for rows in [STREAM_COPY_MIN_ROWS, 256, 1024, 4096] {
            assert_eq!(handoff_route(HandoffCopy::Stream, rows), CopyRoute::Stream);
        }
    }

    #[test]
    fn the_inline_switch_never_leaves_the_compute_stream() {
        for rows in [1, STREAM_COPY_MIN_ROWS, 1024, 4096, usize::MAX] {
            assert_eq!(handoff_route(HandoffCopy::Inline, rows), CopyRoute::Inline);
        }
    }

    #[test]
    fn a_sliced_prefill_pass_takes_the_copy_stream_on_every_rank() {
        const TP: usize = 4;
        const SLICE_MIN_ROWS: usize = 4;
        for pass_rows in [1usize, 2, 3, SLICE_MIN_ROWS, 8, 64] {
            let per_rank = pass_rows.div_ceil(TP);
            assert_eq!(
                handoff_route(HandoffCopy::Stream, per_rank),
                CopyRoute::Inline
            );
        }
        for pass_rows in [256usize, 512, 1024, 2048, 4096] {
            let per_rank = pass_rows.div_ceil(TP);
            assert_eq!(
                handoff_route(HandoffCopy::Stream, per_rank),
                CopyRoute::Stream
            );
        }
    }

    #[test]
    fn only_whole_prefill_passes_are_staged() {
        let staged = EmbedGather::Staged;
        for rows in [STAGED_MIN_ROWS, 2048, STAGED_MAX_ROWS] {
            assert_eq!(
                embed_route(staged, PassKind::Prefill, rows),
                EmbedRoute::Staged
            );
        }
        for rows in [1, 4, 255, STAGED_MIN_ROWS - 1, STAGED_MAX_ROWS + 1] {
            assert_eq!(
                embed_route(staged, PassKind::Prefill, rows),
                EmbedRoute::Mapped
            );
        }
    }

    #[test]
    fn decode_steps_and_the_mapped_switch_stay_mapped() {
        for rows in [1, 8, STAGED_MIN_ROWS, STAGED_MAX_ROWS] {
            assert_eq!(
                embed_route(EmbedGather::Staged, PassKind::Decode, rows),
                EmbedRoute::Mapped
            );
            for kind in [PassKind::Prefill, PassKind::Decode] {
                assert_eq!(
                    embed_route(EmbedGather::Mapped, kind, rows),
                    EmbedRoute::Mapped
                );
            }
        }
    }

    #[test]
    fn pass_kinds_follow_the_prompt_flag() {
        assert_eq!(PassKind::of_prompt(true), PassKind::Prefill);
        assert_eq!(PassKind::of_prompt(false), PassKind::Decode);
    }
}
