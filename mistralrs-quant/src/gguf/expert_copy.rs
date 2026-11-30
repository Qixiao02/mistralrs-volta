#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ExpertCopySpan {
    pub(crate) expert: usize,
    pub(crate) slot: usize,
    pub(crate) count: usize,
}

impl ExpertCopySpan {
    pub(crate) fn byte_offsets(self, expert_bytes: usize) -> (usize, usize, usize) {
        (
            self.expert * expert_bytes,
            self.slot * expert_bytes,
            self.count * expert_bytes,
        )
    }
}

pub(crate) fn destination_runs(
    spans: &[ExpertCopySpan],
    coalesce: bool,
) -> impl Iterator<Item = &[ExpertCopySpan]> {
    spans.chunk_by(move |left, right| coalesce && left.slot + left.count == right.slot)
}

pub(crate) fn assigned_copy_spans(
    work: &[u32],
    max_fills: usize,
    experts: usize,
    slots: usize,
) -> Option<Vec<ExpertCopySpan>> {
    let fills = *work.first()? as usize;
    if fills > max_fills || fills > slots || work.len() < 1 + 2 * fills {
        return None;
    }
    let mut spans: Vec<ExpertCopySpan> = Vec::with_capacity(fills);
    for job in work[1..1 + 2 * fills].chunks_exact(2) {
        let (expert, slot) = (job[0] as usize, job[1] as usize);
        if expert >= experts
            || slot >= slots
            || spans.iter().any(|span| {
                (span.expert..span.expert + span.count).contains(&expert)
                    || (span.slot..span.slot + span.count).contains(&slot)
            })
        {
            return None;
        }
        if let Some(previous) = spans.last_mut() {
            if previous.expert + previous.count == expert && previous.slot + previous.count == slot
            {
                previous.count += 1;
                continue;
            }
        }
        spans.push(ExpertCopySpan {
            expert,
            slot,
            count: 1,
        });
    }
    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathered_destination_runs_preserve_sparse_bank_bytes() {
        let spans = [
            ExpertCopySpan {
                expert: 7,
                slot: 3,
                count: 2,
            },
            ExpertCopySpan {
                expert: 40,
                slot: 5,
                count: 1,
            },
            ExpertCopySpan {
                expert: 10,
                slot: 8,
                count: 1,
            },
            ExpertCopySpan {
                expert: 6,
                slot: 9,
                count: 2,
            },
        ];
        let encoded = |expert| [expert as u8, 2 * expert as u8];
        let gather = |coalesce| {
            let mut bank = [[u8::MAX; 2]; 16];
            let mut calls = 0;
            for run in destination_runs(&spans, coalesce) {
                let mut slot = run[0].slot;
                for span in run {
                    for expert in span.expert..span.expert + span.count {
                        bank[slot] = encoded(expert);
                        slot += 1;
                    }
                }
                calls += 1;
            }
            (bank, calls)
        };
        let (separate, separate_calls) = gather(false);
        let (merged, merged_calls) = gather(true);
        assert_eq!(separate, merged);
        assert_eq!((separate_calls, merged_calls), (4, 2));
        assert_eq!(merged[5], encoded(40));
        assert_eq!(merged[6], [u8::MAX; 2]);
    }

    #[test]
    fn assigned_copies_preserve_sparse_slots_and_only_merge_adjacent_pairs() {
        let work = [5, 8, 3, 9, 4, 10, 7, 12, 8, 13, 9];
        let spans = assigned_copy_spans(&work, 36, 384, 60).unwrap();
        assert_eq!(
            spans,
            [
                ExpertCopySpan {
                    expert: 8,
                    slot: 3,
                    count: 2
                },
                ExpertCopySpan {
                    expert: 10,
                    slot: 7,
                    count: 1
                },
                ExpertCopySpan {
                    expert: 12,
                    slot: 8,
                    count: 2
                },
            ]
        );
        let expanded = spans
            .iter()
            .flat_map(|span| {
                (0..span.count).map(move |offset| (span.expert + offset, span.slot + offset))
            })
            .collect::<Vec<_>>();
        assert_eq!(expanded, [(8, 3), (9, 4), (10, 7), (12, 8), (13, 9)]);
    }

    #[test]
    fn assigned_copies_reject_partial_out_of_range_or_duplicate_descriptors() {
        for work in [
            vec![],
            vec![2, 1, 0],
            vec![1, 384, 0],
            vec![1, 1, 60],
            vec![2, 1, 0, 2, 0],
            vec![2, 1, 0, 1, 1],
        ] {
            assert!(assigned_copy_spans(&work, 36, 384, 60).is_none());
        }
        assert!(assigned_copy_spans(&[2, 1, 0, 2, 1], 1, 384, 60).is_none());
        assert_eq!(
            assigned_copy_spans(&[0, u32::MAX], 36, 384, 60),
            Some(vec![])
        );
    }

    #[test]
    fn copy_offsets_preserve_mixed_quantization_plane_bytes() {
        const EXPERTS: usize = 16;
        const SLOTS: usize = 8;
        let work = [4, 7, 2, 8, 3, 11, 6, 12, 7];
        let spans = assigned_copy_spans(&work, 36, EXPERTS, SLOTS).unwrap();
        for bytes in [56usize, 66, 176, 1120, 1320, 3520] {
            let source = (0..EXPERTS * bytes)
                .map(|i| (i * 7 + i / 13) as u8)
                .collect::<Vec<_>>();
            let mut expected = vec![0u8; SLOTS * bytes];
            for job in work[1..].chunks_exact(2) {
                let (expert, slot) = (job[0] as usize, job[1] as usize);
                expected[slot * bytes..(slot + 1) * bytes]
                    .copy_from_slice(&source[expert * bytes..(expert + 1) * bytes]);
            }
            let mut actual = vec![0u8; SLOTS * bytes];
            for &span in &spans {
                let (src, dst, count) = span.byte_offsets(bytes);
                actual[dst..dst + count].copy_from_slice(&source[src..src + count]);
            }
            assert_eq!(actual, expected);
            assert_eq!(
                spans
                    .iter()
                    .map(|span| span.byte_offsets(bytes).2)
                    .sum::<usize>(),
                4 * bytes
            );
        }
    }
}
