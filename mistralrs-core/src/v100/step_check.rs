use crate::pipeline::StepLookahead;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// How a decode step's forward used the CUDA graph cache; discriminants are the hashed wire values.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum DecodeGraphOutcome {
    Replay = 1,
    Capture = 2,
    EagerPressure = 3,
    Disabled = 4,
}

/// A step decision every tensor-parallel rank re-derives and must agree on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StepDecision {
    pub(crate) seq: u64,
    pub(crate) rows: usize,
    pub(crate) graph: DecodeGraphOutcome,
    pub(crate) is_prompt: bool,
    pub(crate) lookahead: StepLookahead,
}

/// FNV-1a 64 digest of a [`StepDecision`], stable across processes, builds and toolchains.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct StepDigest(u64);

impl StepDigest {
    pub(crate) fn of(decision: &StepDecision) -> Self {
        let StepDecision {
            seq,
            rows,
            graph,
            is_prompt,
            lookahead,
        } = *decision;
        let state = fnv1a(FNV1A_64_OFFSET_BASIS, &seq.to_le_bytes());
        let state = fnv1a(state, &(rows as u64).to_le_bytes());
        Self(fnv1a(
            state,
            &[graph as u8, u8::from(is_prompt), lookahead_tag(lookahead)],
        ))
    }

    pub(crate) const fn value(self) -> u64 {
        self.0
    }
}

const fn lookahead_tag(lookahead: StepLookahead) -> u8 {
    match lookahead {
        StepLookahead::Disabled => 0,
        StepLookahead::OneToken => 1,
    }
}

const fn fnv1a(mut state: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        state ^= bytes[i] as u64;
        state = state.wrapping_mul(FNV1A_64_PRIME);
        i += 1;
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: StepDecision = StepDecision {
        seq: 7,
        rows: 4,
        graph: DecodeGraphOutcome::Replay,
        is_prompt: false,
        lookahead: StepLookahead::OneToken,
    };
    // Changing this means the wire digest changed and mixed-version ranks would disagree.
    const BASE_DIGEST: u64 = 0xca01_a6fe_297c_365a;

    #[test]
    fn fnv1a_matches_reference_vectors() {
        assert_eq!(fnv1a(FNV1A_64_OFFSET_BASIS, b""), FNV1A_64_OFFSET_BASIS);
        assert_eq!(fnv1a(FNV1A_64_OFFSET_BASIS, b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn digest_is_pinned() {
        assert_eq!(StepDigest::of(&BASE).value(), BASE_DIGEST);
    }

    #[test]
    fn same_decision_same_digest() {
        let copy = BASE;
        assert_eq!(StepDigest::of(&BASE), StepDigest::of(&copy));
        assert_eq!(StepDigest::of(&BASE), StepDigest::of(&BASE));
    }

    #[test]
    fn every_field_change_changes_digest() {
        let variants = [
            StepDecision { seq: 8, ..BASE },
            StepDecision { seq: 0, ..BASE },
            StepDecision { rows: 5, ..BASE },
            StepDecision { rows: 0, ..BASE },
            StepDecision {
                graph: DecodeGraphOutcome::Capture,
                ..BASE
            },
            StepDecision {
                graph: DecodeGraphOutcome::EagerPressure,
                ..BASE
            },
            StepDecision {
                graph: DecodeGraphOutcome::Disabled,
                ..BASE
            },
            StepDecision {
                is_prompt: true,
                ..BASE
            },
            StepDecision {
                lookahead: StepLookahead::Disabled,
                ..BASE
            },
        ];
        let base = StepDigest::of(&BASE);
        for variant in &variants {
            assert_ne!(StepDigest::of(variant), base, "{variant:?}");
        }
        let distinct = variants
            .iter()
            .map(StepDigest::of)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(distinct.len(), variants.len());
    }

    #[test]
    fn seq_and_rows_do_not_alias() {
        let swapped = StepDecision {
            seq: 4,
            rows: 7,
            ..BASE
        };
        assert_ne!(StepDigest::of(&swapped), StepDigest::of(&BASE));
    }
}
