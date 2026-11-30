#[cfg(test)]
use super::{plan_topk, TopkPlan, SPLIT_ENTRY_WORDS, TOPK};
use super::{split_work_words as split_words, IndexScratch, CAND_BLOCK, CAND_BLOCKS};
use candle_core::{DType, Device, Result, Tensor};

fn matrix_prefix(tensor: &Tensor, rows: usize, columns: usize) -> Result<Tensor> {
    tensor
        .flatten_all()?
        .narrow(0, 0, rows * columns)?
        .reshape((rows, columns))
}

impl IndexScratch {
    // Both ratios run serially on one CUDA stream; only candidate blocks can outlive a selection.
    pub(crate) fn shared_pair(
        device: &Device,
        max_tokens: usize,
        strides: [usize; 2],
    ) -> Result<[Self; 2]> {
        Self::shared_pair_in(device, max_tokens, strides, None)
    }

    pub(crate) fn shared_pair_with_scores(
        device: &Device,
        max_tokens: usize,
        strides: [usize; 2],
        scores: &Tensor,
    ) -> Result<[Self; 2]> {
        Self::shared_pair_in(device, max_tokens, strides, Some(scores))
    }

    fn shared_pair_in(
        device: &Device,
        max_tokens: usize,
        strides: [usize; 2],
        scores: Option<&Tensor>,
    ) -> Result<[Self; 2]> {
        let mut shared = Self::with_scores(device, max_tokens, strides[0].max(strides[1]), scores)?;
        let words = strides
            .into_iter()
            .map(|stride| split_words(max_tokens, stride))
            .max()
            .unwrap();
        if words > shared.split_work.as_ref().map_or(0, Tensor::elem_count) {
            shared.split_work = Some(Tensor::zeros(words, DType::U32, device)?);
        }
        let candidates = Tensor::zeros((max_tokens, CAND_BLOCKS), DType::I32, device)?;
        let score_backing_extra_bytes = scores.map_or(0, |backing| {
            (backing.elem_count() - shared.scores.elem_count()) * size_of::<f32>()
        });
        let unique_payload_bytes = score_backing_extra_bytes
            + [
                &shared.scores,
                &shared.lengths,
                &shared.block_scores,
                &shared.block_lengths,
                &shared.cand,
                &shared.cand_scores,
                &shared.cand_lengths,
                &candidates,
            ]
            .into_iter()
            .chain(shared.split_work.iter())
            .map(|tensor| tensor.elem_count() * tensor.dtype().size_in_bytes())
            .sum::<usize>();
        let pair = [
            shared.shared_view(strides[0], shared.cand.clone())?,
            shared.shared_view(strides[1], candidates)?,
        ];
        tracing::info!(
            target: "dsv41_memory",
            shared = true,
            device = ?device.location(),
            max_tokens,
            stride_one = strides[0],
            stride_two = strides[1],
            unique_payload_bytes,
            "DeepSeek-V4.1 index scratch sharing enabled"
        );
        Ok(pair)
    }

    fn shared_view(&self, stride: usize, candidates: Tensor) -> Result<Self> {
        let words = split_words(self.max_tokens, stride);
        let split_work = if words == 0 {
            None
        } else {
            Some(self.split_work.as_ref().unwrap().narrow(0, 0, words)?)
        };
        Ok(Self {
            max_tokens: self.max_tokens,
            stride,
            scores: matrix_prefix(&self.scores, self.max_tokens, stride)?,
            lengths: self.lengths.clone(),
            block_scores: matrix_prefix(
                &self.block_scores,
                self.max_tokens,
                stride.div_ceil(CAND_BLOCK),
            )?,
            block_lengths: self.block_lengths.clone(),
            cand: candidates,
            cand_scores: self.cand_scores.clone(),
            cand_lengths: self.cand_lengths.clone(),
            split_work,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG_STRIDE: usize = 132_097;
    const OVER_SPLIT_STRIDE: usize = 294_913;
    const HALF_STRIDE: usize = 66_049;
    const SHORT_STRIDE: usize = 4097;
    const TEST_ROWS: usize = 8;
    const HALF_SPLITS: usize = 9;
    const VERIFY_ROWS: usize = 6;
    const KEY_PERIOD: usize = 31;
    const KEY_CENTER: f32 = ((KEY_PERIOD - 1) / 2) as f32;
    const HC_ROWS: usize = 4096;
    const HC_HIDDEN: usize = 5120;
    const HC_ROUNDS: usize = 3;
    const COMPARE_ELEMENTS: usize = 1024 * 1024;

    fn storage_id(tensor: &Tensor) -> usize {
        let (storage, _) = tensor.storage_and_layout();
        std::ptr::from_ref::<candle_core::Storage>(&*storage) as usize
    }

    #[test]
    fn shared_index_scratch_preserves_logical_layouts_and_candidate_storage() -> Result<()> {
        for strides in [
            [LONG_STRIDE, HALF_STRIDE],
            [HALF_STRIDE, LONG_STRIDE],
            [SHORT_STRIDE, SHORT_STRIDE.div_ceil(2)],
        ] {
            let pair = IndexScratch::shared_pair(&Device::Cpu, TEST_ROWS, strides)?;
            for (scratch, stride) in pair.iter().zip(strides) {
                assert_eq!(scratch.stride, stride);
                assert_eq!(scratch.scores.dims(), &[TEST_ROWS, stride]);
                assert_eq!(scratch.scores.stride(), &[stride, 1]);
                assert!(scratch.scores.is_contiguous());
                assert_eq!(
                    scratch.block_scores.dims(),
                    &[TEST_ROWS, stride.div_ceil(CAND_BLOCK)]
                );
                assert_eq!(
                    scratch.block_scores.stride(),
                    &[stride.div_ceil(CAND_BLOCK), 1]
                );
                assert_eq!(
                    scratch.split_work.as_ref().map_or(0, Tensor::elem_count),
                    split_words(TEST_ROWS, stride)
                );
            }
            for (left, right) in [
                (&pair[0].scores, &pair[1].scores),
                (&pair[0].lengths, &pair[1].lengths),
                (&pair[0].block_scores, &pair[1].block_scores),
                (&pair[0].block_lengths, &pair[1].block_lengths),
                (&pair[0].cand_scores, &pair[1].cand_scores),
                (&pair[0].cand_lengths, &pair[1].cand_lengths),
            ] {
                assert_eq!(storage_id(left), storage_id(right));
            }
            assert_ne!(storage_id(&pair[0].cand), storage_id(&pair[1].cand));
        }
        Ok(())
    }

    #[test]
    fn shared_index_scratch_keeps_smaller_stride_split_workspace() -> Result<()> {
        let pair =
            IndexScratch::shared_pair(&Device::Cpu, TEST_ROWS, [OVER_SPLIT_STRIDE, HALF_STRIDE])?;
        assert_eq!(plan_topk(TEST_ROWS, OVER_SPLIT_STRIDE), TopkPlan::Single);
        assert!(pair[0].split_work.is_none());
        assert_eq!(
            plan_topk(TEST_ROWS, HALF_STRIDE),
            TopkPlan::Split {
                splits: HALF_SPLITS
            }
        );
        assert_eq!(
            pair[1].split_work.as_ref().unwrap().elem_count(),
            TEST_ROWS * HALF_SPLITS * SPLIT_ENTRY_WORDS * TOPK
        );
        Ok(())
    }

    #[test]
    fn hc_index_union_scales_with_tile_and_keeps_both_candidates_separate() -> Result<()> {
        use crate::v100::dsv41_mhc::HcWorkspace;

        let hc_elements = HcWorkspace::shared_scratch_elements(HC_ROWS, HC_HIDDEN)?;
        for rows in [256, 128, 64] {
            let score_elements = rows * LONG_STRIDE;
            let union_elements = hc_elements.max(score_elements);
            let backing = Tensor::zeros(union_elements, DType::F32, &Device::Cpu)?;
            let pair = IndexScratch::shared_pair_with_scores(
                &Device::Cpu,
                rows,
                [LONG_STRIDE, HALF_STRIDE],
                &backing,
            )?;
            let _hc = HcWorkspace::with_shared_scratch(HC_ROWS, HC_HIDDEN, &backing)?;
            for (index, stride) in [LONG_STRIDE, HALF_STRIDE].into_iter().enumerate() {
                assert_eq!(storage_id(&pair[index].scores), storage_id(&backing));
                assert_eq!(pair[index].scores.dims(), &[rows, stride]);
                assert_eq!(pair[index].scores.stride(), &[stride, 1]);
                assert!(pair[index].scores.is_contiguous());
                assert_ne!(storage_id(&pair[index].cand), storage_id(&backing));
            }
            assert_ne!(storage_id(&pair[0].cand), storage_id(&pair[1].cand));
            assert_eq!(
                (hc_elements + score_elements - backing.elem_count()) * size_of::<f32>(),
                match rows {
                    256 => 125_829_120,
                    128 => 67_633_664,
                    64 => 33_816_832,
                    _ => unreachable!(),
                }
            );
        }
        Ok(())
    }

    #[test]
    fn shared_index_scores_reject_invalid_backing_without_reshaping_it() -> Result<()> {
        let elements = TEST_ROWS * SHORT_STRIDE;
        let backing = Tensor::zeros(elements + 1, DType::F32, &Device::Cpu)?;
        for candidate in [
            backing.narrow(0, 0, elements - 1)?,
            backing.narrow(0, 1, elements)?,
            Tensor::zeros(elements, DType::U32, &Device::Cpu)?,
        ] {
            assert!(IndexScratch::shared_pair_with_scores(
                &Device::Cpu,
                TEST_ROWS,
                [SHORT_STRIDE, SHORT_STRIDE.div_ceil(2)],
                &candidate,
            )
            .is_err());
        }
        Ok(())
    }

    struct SelectionCase {
        ratio: super::super::Ratio,
        queries: Tensor,
        weights: Tensor,
        keys: Tensor,
        positions: Tensor,
        slots: Tensor,
    }

    impl SelectionCase {
        fn new(
            device: &Device,
            ratio: super::super::Ratio,
            stride: usize,
            tokens: usize,
        ) -> Result<Self> {
            use super::super::{INDEX_DIM, INDEX_HEADS};

            let first_position = (stride - 1) * ratio.get() as usize - tokens;
            Ok(Self {
                ratio,
                queries: Tensor::from_vec(
                    (0..tokens * INDEX_HEADS * INDEX_DIM)
                        .map(|i| half::f16::from_f32((i % KEY_PERIOD) as f32 - KEY_CENTER))
                        .collect::<Vec<_>>(),
                    (tokens, INDEX_HEADS, INDEX_DIM),
                    device,
                )?,
                weights: Tensor::ones((tokens, INDEX_HEADS), DType::F32, device)?,
                keys: Tensor::from_vec(
                    (0..stride * INDEX_DIM)
                        .map(|i| {
                            half::f16::from_f32(
                                ((i / INDEX_DIM + i % INDEX_DIM) % KEY_PERIOD) as f32 - KEY_CENTER,
                            )
                        })
                        .collect::<Vec<_>>(),
                    (1, stride, INDEX_DIM),
                    device,
                )?,
                positions: Tensor::from_vec(
                    (first_position..first_position + tokens)
                        .map(|position| position as i32)
                        .collect::<Vec<_>>(),
                    tokens,
                    device,
                )?,
                slots: Tensor::zeros(tokens, DType::I32, device)?,
            })
        }

        fn inputs(&self, role: super::super::IndexRole) -> super::super::IndexInputs<'_> {
            use super::super::{IndexInputs, IndexRole, TileGroup, TokenMeta};

            IndexInputs {
                iq: &self.queries,
                w: &self.weights,
                kcache: &self.keys,
                meta: TokenMeta {
                    pos: &self.positions,
                    slot: &self.slots,
                },
                ratio: self.ratio,
                group: if self.positions.elem_count() > 1 && role != IndexRole::Reindex {
                    TileGroup::Prefill
                } else {
                    TileGroup::Decode
                },
            }
        }
    }

    struct BoundaryCase {
        hidden: Tensor,
        updated: Tensor,
        output: Tensor,
        state: Tensor,
        input: Tensor,
        norm: Tensor,
        weights: Tensor,
        scale: Tensor,
        base: Tensor,
    }

    impl BoundaryCase {
        fn new(device: &Device, tokens: usize) -> Result<Self> {
            use crate::v100::dsv41_mhc::{HC_STATE_FLOATS, HC_STREAMS};

            let hidden = Tensor::from_vec(
                (0..tokens * HC_STREAMS * HC_HIDDEN)
                    .map(|i| ((i % KEY_PERIOD) as f32 - KEY_CENTER) / KEY_PERIOD as f32)
                    .collect::<Vec<_>>(),
                (tokens, HC_STREAMS, HC_HIDDEN),
                device,
            )?;
            Ok(Self {
                updated: Tensor::zeros(hidden.shape(), DType::F32, device)?,
                hidden,
                output: Tensor::ones((tokens, HC_HIDDEN), DType::F32, device)?,
                state: Tensor::zeros((tokens, HC_STATE_FLOATS), DType::F32, device)?,
                input: Tensor::zeros((tokens, HC_HIDDEN), DType::F16, device)?,
                norm: Tensor::ones(HC_HIDDEN, DType::F32, device)?,
                weights: Tensor::from_vec(
                    (0..HC_STATE_FLOATS * HC_STREAMS * HC_HIDDEN)
                        .map(|i| ((i % KEY_PERIOD) as f32 - KEY_CENTER) / (HC_HIDDEN as f32))
                        .collect::<Vec<_>>(),
                    (HC_STATE_FLOATS, HC_STREAMS * HC_HIDDEN),
                    device,
                )?,
                scale: Tensor::ones(3, DType::F32, device)?,
                base: Tensor::zeros(HC_STATE_FLOATS, DType::F32, device)?,
            })
        }

        fn run(&self, workspace: &crate::v100::dsv41_mhc::HcWorkspace, step: usize) -> Result<()> {
            use crate::v100::dsv41_mhc::{
                hc_boundary, BoundaryArgs, BoundaryKind, HcMixWeights, HcNumerics, HcOut, HcTail,
                PreSource,
            };

            let mix = HcMixWeights {
                hc_fn: &self.weights,
                scale: &self.scale,
                base: &self.base,
            };
            hc_boundary(
                &BoundaryArgs {
                    kind: if step == 0 {
                        BoundaryKind::MixOnly {
                            pre: PreSource::Identity,
                            mix,
                        }
                    } else {
                        BoundaryKind::Full {
                            out: HcOut::F32(&self.output),
                            mix,
                        }
                    },
                    h_prev: &self.hidden,
                    h_new: Some(&self.updated),
                    state: &self.state,
                    x: &self.input,
                    norm_weight: &self.norm,
                    numerics: HcNumerics::default(),
                    tail: if step.is_multiple_of(2) {
                        HcTail::LastBlock
                    } else {
                        HcTail::Auto
                    },
                },
                workspace,
            )
        }

        fn comparison_outputs(&self) -> Result<Self> {
            let device = self.hidden.device();
            Ok(Self {
                hidden: self.hidden.clone(),
                updated: Tensor::zeros(self.updated.shape(), DType::F32, device)?,
                output: self.output.clone(),
                state: Tensor::zeros(self.state.shape(), DType::F32, device)?,
                input: Tensor::zeros(self.input.shape(), DType::F16, device)?,
                norm: self.norm.clone(),
                weights: self.weights.clone(),
                scale: self.scale.clone(),
                base: self.base.clone(),
            })
        }

        fn assert_same(&self, expected: &Self) -> Result<()> {
            for (name, actual, expected) in [
                ("state", &self.state, &expected.state),
                ("updated", &self.updated, &expected.updated),
                ("input", &self.input, &expected.input),
            ] {
                let actual = actual.flatten_all()?;
                let expected = expected.flatten_all()?;
                for start in (0..actual.elem_count()).step_by(COMPARE_ELEMENTS) {
                    let count = COMPARE_ELEMENTS.min(actual.elem_count() - start);
                    let actual = actual.narrow(0, start, count)?.force_contiguous()?;
                    let expected = expected.narrow(0, start, count)?.force_contiguous()?;
                    let mismatch = match actual.dtype() {
                        DType::F32 => actual
                            .to_vec1::<f32>()?
                            .into_iter()
                            .zip(expected.to_vec1::<f32>()?)
                            .position(|(left, right)| left.to_bits() != right.to_bits()),
                        DType::F16 => actual
                            .to_vec1::<half::f16>()?
                            .into_iter()
                            .zip(expected.to_vec1::<half::f16>()?)
                            .position(|(left, right)| left.to_bits() != right.to_bits()),
                        _ => unreachable!(),
                    };
                    if let Some(offset) = mismatch {
                        panic!("HC {name} bits differ at element {}", start + offset);
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn shared_hc_index_preserves_bits_across_repeated_boundaries_and_reindex() -> Result<()> {
        use super::super::{index_select, IndexRole, Ratio};
        use crate::v100::dsv41_mhc::HcWorkspace;

        let device = Device::new_cuda(0)?;
        let strides = [LONG_STRIDE, HALF_STRIDE];
        for rows in [256, 128, 64] {
            let hc_elements = HcWorkspace::shared_scratch_elements(HC_ROWS, HC_HIDDEN)?;
            let backing = Tensor::zeros(hc_elements.max(rows * LONG_STRIDE), DType::F32, &device)?;
            let shared = IndexScratch::shared_pair_with_scores(&device, rows, strides, &backing)?;
            let baseline = IndexScratch::shared_pair(&device, rows, strides)?;
            let hc_shared = HcWorkspace::with_shared_scratch(HC_ROWS, HC_HIDDEN, &backing)?;
            let hc_baseline = HcWorkspace::new(HC_ROWS, HC_HIDDEN, &device)?;
            for tokens in [1, VERIFY_ROWS] {
                let mut cases = [
                    SelectionCase::new(&device, Ratio::One, strides[0], tokens)?,
                    SelectionCase::new(&device, Ratio::Two, strides[1], tokens)?,
                ];
                let actual_hc = BoundaryCase::new(&device, tokens)?;
                let expected_hc = BoundaryCase::new(&device, tokens)?;
                let actual = [
                    Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                    Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                ];
                let expected = [
                    Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                    Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                ];
                for round in 0..HC_ROUNDS {
                    for (case, stride) in cases.iter_mut().zip(strides) {
                        let first = if round == 1 {
                            0
                        } else {
                            (stride - 1) * case.ratio.get() as usize - tokens
                        };
                        case.positions = Tensor::from_vec(
                            (first..first + tokens)
                                .map(|position| position as i32)
                                .collect::<Vec<_>>(),
                            tokens,
                            &device,
                        )?;
                    }
                    actual_hc.run(&hc_shared, 2 * round)?;
                    expected_hc.run(&hc_baseline, 2 * round)?;
                    for lane in 0..cases.len() {
                        let inputs = cases[lane].inputs(IndexRole::CandidateSource);
                        index_select(
                            IndexRole::CandidateSource,
                            &inputs,
                            &shared[lane],
                            &actual[lane],
                        )?;
                        index_select(
                            IndexRole::CandidateSource,
                            &inputs,
                            &baseline[lane],
                            &expected[lane],
                        )?;
                    }
                    actual_hc.run(&hc_shared, 2 * round + 1)?;
                    expected_hc.run(&hc_baseline, 2 * round + 1)?;
                    for lane in (0..cases.len()).rev() {
                        let inputs = cases[lane].inputs(IndexRole::Reindex);
                        index_select(IndexRole::Reindex, &inputs, &shared[lane], &actual[lane])?;
                        index_select(
                            IndexRole::Reindex,
                            &inputs,
                            &baseline[lane],
                            &expected[lane],
                        )?;
                    }
                    actual_hc.assert_same(&expected_hc)?;
                    for lane in 0..cases.len() {
                        assert_eq!(
                            actual[lane].to_vec2::<i32>()?,
                            expected[lane].to_vec2::<i32>()?
                        );
                        assert_eq!(
                            shared[lane].cand.to_vec2::<i32>()?,
                            baseline[lane].cand.to_vec2::<i32>()?
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn shared_hc_index_preserves_prefill_bits_and_candidates_after_full_workspace_writes(
    ) -> Result<()> {
        use super::super::{index_select, IndexRole, Ratio};
        use crate::v100::dsv41_mhc::HcWorkspace;

        let device = Device::new_cuda(0)?;
        let actual_hc = BoundaryCase::new(&device, HC_ROWS)?;
        let expected_hc = actual_hc.comparison_outputs()?;
        let strides = [LONG_STRIDE, HALF_STRIDE];
        for rows in [256, 128, 64] {
            let hc_elements = HcWorkspace::shared_scratch_elements(HC_ROWS, HC_HIDDEN)?;
            let backing = Tensor::zeros(hc_elements.max(rows * LONG_STRIDE), DType::F32, &device)?;
            let shared = IndexScratch::shared_pair_with_scores(&device, rows, strides, &backing)?;
            let baseline = IndexScratch::shared_pair(&device, rows, strides)?;
            let hc_shared = HcWorkspace::with_shared_scratch(HC_ROWS, HC_HIDDEN, &backing)?;
            let hc_baseline = HcWorkspace::new(HC_ROWS, HC_HIDDEN, &device)?;
            let cases = [
                SelectionCase::new(&device, Ratio::One, strides[0], rows)?,
                SelectionCase::new(&device, Ratio::Two, strides[1], rows)?,
            ];
            actual_hc.run(&hc_shared, 0)?;
            expected_hc.run(&hc_baseline, 0)?;
            for (lane, case) in cases.iter().enumerate() {
                let actual = Tensor::zeros((rows, TOPK), DType::I32, &device)?;
                let expected = Tensor::zeros((rows, TOPK), DType::I32, &device)?;
                let inputs = case.inputs(IndexRole::CandidateSource);
                index_select(IndexRole::CandidateSource, &inputs, &shared[lane], &actual)?;
                index_select(
                    IndexRole::CandidateSource,
                    &inputs,
                    &baseline[lane],
                    &expected,
                )?;
                assert!(
                    actual.to_vec2::<i32>()? == expected.to_vec2::<i32>()?,
                    "prefill selected IDs differ for tile {rows}, lane {lane}"
                );
            }
            actual_hc.run(&hc_shared, 1)?;
            expected_hc.run(&hc_baseline, 1)?;
            actual_hc.assert_same(&expected_hc)?;
            for lane in 0..cases.len() {
                assert!(
                    shared[lane].cand.to_vec2::<i32>()? == baseline[lane].cand.to_vec2::<i32>()?,
                    "prefill candidates differ after HC for tile {rows}, lane {lane}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn shared_index_scratch_matches_separate_after_ratio_interleaving() -> Result<()> {
        use super::super::{index_select, IndexRole, Ratio};

        let device = Device::new_cuda(0)?;
        let strides = [LONG_STRIDE, HALF_STRIDE];
        let shared = IndexScratch::shared_pair(&device, TEST_ROWS, strides)?;
        let separate = [
            IndexScratch::new(&device, TEST_ROWS, strides[0])?,
            IndexScratch::new(&device, TEST_ROWS, strides[1])?,
        ];
        for tokens in [1, VERIFY_ROWS] {
            let cases = [
                SelectionCase::new(&device, Ratio::One, strides[0], tokens)?,
                SelectionCase::new(&device, Ratio::Two, strides[1], tokens)?,
            ];
            let selected = [
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
            ];
            let mut expected_candidates = Vec::new();
            let mut expected_selected = Vec::new();
            let mut expected_reindex = Vec::new();
            for lane in 0..cases.len() {
                index_select(
                    IndexRole::CandidateSource,
                    &cases[lane].inputs(IndexRole::CandidateSource),
                    &separate[lane],
                    &selected[lane],
                )?;
                expected_candidates.push(separate[lane].cand.to_vec2::<i32>()?);
                expected_selected.push(selected[lane].to_vec2::<i32>()?);
                index_select(
                    IndexRole::Reindex,
                    &cases[lane].inputs(IndexRole::Reindex),
                    &separate[lane],
                    &selected[lane],
                )?;
                expected_reindex.push(selected[lane].to_vec2::<i32>()?);
            }
            let reindexed = [
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
            ];
            let full = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
            for lane in 0..cases.len() {
                index_select(
                    IndexRole::CandidateSource,
                    &cases[lane].inputs(IndexRole::CandidateSource),
                    &shared[lane],
                    &selected[lane],
                )?;
            }
            index_select(
                IndexRole::Full,
                &cases[0].inputs(IndexRole::Full),
                &shared[0],
                &full,
            )?;
            for lane in (0..cases.len()).rev() {
                index_select(
                    IndexRole::Reindex,
                    &cases[lane].inputs(IndexRole::Reindex),
                    &shared[lane],
                    &reindexed[lane],
                )?;
            }
            for lane in 0..cases.len() {
                assert_eq!(
                    shared[lane].cand.to_vec2::<i32>()?,
                    expected_candidates[lane]
                );
                assert_eq!(selected[lane].to_vec2::<i32>()?, expected_selected[lane]);
                assert_eq!(reindexed[lane].to_vec2::<i32>()?, expected_reindex[lane]);
            }
            assert_eq!(full.to_vec2::<i32>()?, expected_selected[0]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn shared_index_scratch_preserves_candidates_after_hier_full_prefill() -> Result<()> {
        use super::super::{index_select, IndexRole, Ratio};

        const PREFILL_TOKENS: usize = 65;
        let device = Device::new_cuda(0)?;
        let strides = [LONG_STRIDE, HALF_STRIDE];
        let shared = IndexScratch::shared_pair(&device, PREFILL_TOKENS, strides)?;
        let separate = IndexScratch::new(&device, PREFILL_TOKENS, strides[0])?;
        let cases = [
            SelectionCase::new(&device, Ratio::One, strides[0], PREFILL_TOKENS)?,
            SelectionCase::new(&device, Ratio::Two, strides[1], PREFILL_TOKENS)?,
        ];
        let selected = [
            Tensor::zeros((PREFILL_TOKENS, TOPK), DType::I32, &device)?,
            Tensor::zeros((PREFILL_TOKENS, TOPK), DType::I32, &device)?,
        ];
        index_select(
            IndexRole::CandidateSource,
            &cases[0].inputs(IndexRole::CandidateSource),
            &separate,
            &selected[0],
        )?;
        let expected_cand = separate.cand.to_vec2::<i32>()?;
        let full_expected = Tensor::zeros((PREFILL_TOKENS, TOPK), DType::I32, &device)?;
        index_select(
            IndexRole::Full,
            &cases[0].inputs(IndexRole::Full),
            &separate,
            &full_expected,
        )?;
        index_select(
            IndexRole::CandidateSource,
            &cases[0].inputs(IndexRole::CandidateSource),
            &shared[0],
            &selected[0],
        )?;
        index_select(
            IndexRole::CandidateSource,
            &cases[1].inputs(IndexRole::CandidateSource),
            &shared[1],
            &selected[1],
        )?;
        let full_shared = Tensor::zeros((PREFILL_TOKENS, TOPK), DType::I32, &device)?;
        index_select(
            IndexRole::Full,
            &cases[0].inputs(IndexRole::Full),
            &shared[0],
            &full_shared,
        )?;
        assert_eq!(shared[0].cand.to_vec2::<i32>()?, expected_cand);
        assert_eq!(
            full_shared.to_vec2::<i32>()?,
            full_expected.to_vec2::<i32>()?
        );
        Ok(())
    }
}
