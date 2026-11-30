use super::*;
use candle_core::Device;
use candle_nn::Linear;
use mistralrs_quant::{Id, MXFP4Layer, QuantMethodConfig, UnquantLinear};

const HIDDEN: usize = 32;
const EXPERTS: usize = 128;
const TOPK: usize = 3;
const MARKOV_TOKENS: [u32; BLOCK_SIZE] = [1, 0, 1, 0, 1];
const MARKOV_CONFIDENCE: [f32; BLOCK_SIZE] = [1.25, -0.5, 1.25, -0.5, 1.25];

fn linear(weight: Tensor) -> Arc<dyn QuantMethod> {
    Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(weight, None))).unwrap())
}

fn identity() -> candle_core::Result<Arc<dyn QuantMethod>> {
    let values = (0..HIDDEN * HIDDEN)
        .map(|i| f32::from(u8::from(i / HIDDEN == i % HIDDEN)))
        .collect::<Vec<_>>();
    Ok(linear(Tensor::from_vec(
        values,
        (HIDDEN, HIDDEN),
        &Device::Cpu,
    )?))
}

fn attention() -> candle_core::Result<DraftAttention> {
    let identity = identity()?;
    Ok(DraftAttention {
        wq_a: identity.clone(),
        q_norm: Tensor::ones(HIDDEN, DType::F32, &Device::Cpu)?,
        wq_b: identity.clone(),
        wkv: identity.clone(),
        kv_norm: Tensor::ones(HIDDEN, DType::F32, &Device::Cpu)?,
        wo_a: vec![identity.clone()],
        wo_b: identity,
        sinks: Tensor::zeros(1, DType::F32, &Device::Cpu)?,
        heads: 1,
        head_dim: HIDDEN,
        output_rank: HIDDEN,
    })
}

fn model() -> Result<DsparkModel> {
    let device = &Device::Cpu;
    let comm = Arc::new(Comm::from_device(Id::new(), device, 0, 1)?);
    let norm = Tensor::ones(HIDDEN, DType::F32, device)?;
    let identity = identity()?;
    let zero_expert: Arc<dyn QuantMethod> = Arc::new(MXFP4Layer::from_parts(
        Tensor::zeros((EXPERTS, HIDDEN, HIDDEN / 2), DType::U8, device)?,
        Tensor::from_vec(vec![127u8; EXPERTS * HIDDEN], (EXPERTS, HIDDEN, 1), device)?,
        None,
    ));
    let mut blocks = Vec::new();
    for _ in 0..STAGES {
        let mixer = HcParams::new(
            Tensor::zeros((24, HIDDEN * 4), DType::F32, device)?,
            Tensor::zeros(24, DType::F32, device)?,
            &Tensor::ones(3, DType::F32, device)?,
        )?;
        let experts = || DraftExperts {
            gate: identity.clone(),
            up: identity.clone(),
            down: identity.clone(),
        };
        blocks.push(DraftBlock {
            attn: attention()?,
            moe: DraftMoe {
                router: Tensor::zeros((EXPERTS, HIDDEN), DType::F32, device)?,
                bias: Tensor::zeros(EXPERTS, DType::F32, device)?,
                routed: DraftExperts {
                    gate: zero_expert.clone(),
                    up: zero_expert.clone(),
                    down: zero_expert.clone(),
                },
                shared: experts(),
                topk: TOPK,
                scale: 1.0,
                routed_limit: 10.0,
                shared_limit: 10.0,
            },
            attn_norm: norm.clone(),
            ffn_norm: norm.clone(),
            attn_hc: mixer.clone(),
            ffn_hc: mixer,
        });
    }
    let mut projection = vec![0f32; HIDDEN * HIDDEN * STAGES];
    for row in 0..HIDDEN {
        projection[row * HIDDEN * STAGES + row] = 1.0;
    }
    Ok(DsparkModel {
        blocks,
        main_proj: linear(Tensor::from_vec(
            projection,
            (HIDDEN, HIDDEN * STAGES),
            device,
        )?),
        main_gather: None,
        main_norm: norm.clone(),
        output_norm: norm,
        markov_embed: Tensor::zeros((1, MARKOV_RANK), DType::BF16, device)?,
        markov_head: Tensor::zeros((1, MARKOV_RANK), DType::BF16, device)?,
        confidence_head: Tensor::zeros((1, HIDDEN + MARKOV_RANK), DType::F32, device)?,
        vocab_start: 0,
        vocab_end: 1,
        hidden: HIDDEN,
        eps: 1e-20,
        hc: HcSettings {
            streams: 4,
            sinkhorn_iters: 20,
            norm_eps: 1e-20,
            eps: 1e-6,
        },
        rope: RopeSpec::new(2, 10000.0, None),
        reduce: Arc::new(Reducer::new(&comm)),
        #[cfg(feature = "v100")]
        fast: fast::DraftFast::default(),
    })
}

fn check_batched_expert_routes(device: &Device, ties: bool) -> Result<()> {
    let mut scores = (0..BLOCK_SIZE * EXPERTS)
        .map(|index| 1.0 + (index * 17 % 23) as f32 / 32.0)
        .collect::<Vec<_>>();
    let mut bias = vec![0f32; EXPERTS];
    bias[88] = 40.0;
    for row in 0..BLOCK_SIZE {
        scores[row * EXPERTS + (row * 19 + 3)] = 16.0 + row as f32;
        scores[row * EXPERTS + (row * 29 + 9)] = 14.0 + row as f32;
    }
    scores[(BLOCK_SIZE - 1) * EXPERTS + 88] = 0.01;
    if ties {
        for expert in [2, 67, 99] {
            scores[3 * EXPERTS + expert] = 60.0;
        }
    }
    let score_tensor = Tensor::from_vec(scores.clone(), (BLOCK_SIZE, EXPERTS), device)?;
    let bias_tensor = Tensor::from_vec(bias.clone(), EXPERTS, device)?;
    let (weights, indices) = expert_routes(&score_tensor, &bias_tensor, TOPK, 1.5)?;
    assert_eq!(indices.dims(), &[BLOCK_SIZE, TOPK]);
    assert_eq!(indices.dtype(), DType::U32);
    assert_eq!(weights.dims(), &[BLOCK_SIZE, TOPK]);
    let indices = indices.to_vec2::<u32>()?;
    let weights = weights.to_vec2::<f32>()?;
    for row in 0..BLOCK_SIZE {
        let mut expected = (0..EXPERTS).collect::<Vec<_>>();
        expected.sort_by(|&left, &right| {
            let left_score = scores[row * EXPERTS + left] + bias[left];
            let right_score = scores[row * EXPERTS + right] + bias[right];
            right_score
                .total_cmp(&left_score)
                .then_with(|| left.cmp(&right))
        });
        let expected = &expected[..TOPK];
        assert_eq!(
            indices[row],
            expected.iter().map(|&id| id as u32).collect::<Vec<_>>(),
            "row {row}"
        );
        let denominator = expected
            .iter()
            .map(|&expert| scores[row * EXPERTS + expert])
            .sum::<f32>();
        for (slot, &expert) in expected.iter().enumerate() {
            let expected = scores[row * EXPERTS + expert] / denominator * 1.5;
            assert!((weights[row][slot] - expected).abs() <= 1e-6);
        }
    }
    assert_ne!(indices[0], indices[BLOCK_SIZE - 1]);
    assert!(weights[BLOCK_SIZE - 1][0] < 0.001);
    Ok(())
}

#[test]
fn batched_expert_routes_keep_all_five_rows_and_unbiased_weights() -> Result<()> {
    check_batched_expert_routes(&Device::Cpu, false)
}

#[cfg(feature = "v100")]
#[test]
#[ignore = "requires a V100 selected with CUDA_VISIBLE_DEVICES"]
fn cuda_batched_expert_routes_keep_all_five_rows_and_unbiased_weights() -> Result<()> {
    check_batched_expert_routes(&Device::new_cuda(0)?, true)
}

#[test]
fn committed_windows_match_incremental_and_overlapping_seed() -> Result<()> {
    let model = model()?;
    let rows = WINDOW + BLOCK_SIZE + 3;
    let values = (0..rows * HIDDEN * STAGES)
        .map(|i| ((i * 7 % 127) as f32 - 63.0) * 10000.0)
        .collect::<Vec<_>>();
    let taps = Tensor::from_vec(values, (rows, HIDDEN * STAGES), &Device::Cpu)?;
    let mut full = DsparkState::default();
    model.seed(&mut full, &taps, 0)?;
    let mut split = DsparkState::default();
    model.seed(&mut split, &taps.narrow(0, 0, WINDOW + 1)?, 0)?;
    model.seed(
        &mut split,
        &taps.narrow(0, WINDOW - 2, rows - WINDOW + 2)?,
        WINDOW - 2,
    )?;
    assert_eq!(split.end(), Some(rows));
    assert_eq!(split.first, rows - WINDOW);
    for (actual, expected) in split.windows.iter().zip(&full.windows) {
        let actual = actual.flatten_all()?.to_vec1::<f32>()?;
        assert!(actual.iter().all(|value| value.is_finite()));
        assert_eq!(actual, expected.flatten_all()?.to_vec1::<f32>()?);
    }
    let before = split.clone();
    assert!(model
        .seed(&mut split, &taps.narrow(0, 0, 1)?, rows + 1)
        .is_err());
    assert_eq!(split.end(), before.end());
    Ok(())
}

#[test]
fn draft_attention_reads_future_block_rows_without_committing_them() -> Result<()> {
    let attention = attention()?;
    let window = Tensor::zeros((1, HIDDEN), DType::F32, &Device::Cpu)?;
    let rope = RopeSpec::new(2, 10000.0, None)
        .frame(&(0..BLOCK_SIZE).collect::<Vec<_>>(), &Device::Cpu)?;
    let x = Tensor::zeros((BLOCK_SIZE, HIDDEN), DType::F32, &Device::Cpu)?;
    let baseline = attention.forward(&x, &window, &rope, 1e-20)?;
    let mut changed = vec![0f32; BLOCK_SIZE * HIDDEN];
    changed[(BLOCK_SIZE - 1) * HIDDEN..].fill(1.0);
    let changed = Tensor::from_vec(changed, (BLOCK_SIZE, HIDDEN), &Device::Cpu)?;
    let output = attention.forward(&changed, &window, &rope, 1e-20)?;
    assert_eq!(baseline.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()?, 0.0);
    assert!(output.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0);
    assert_eq!(window.abs()?.sum_all()?.to_scalar::<f32>()?, 0.0);
    Ok(())
}

#[test]
fn main_output_shards_join_before_scale_restoration_and_normalization() -> Result<()> {
    const WORLD: usize = 4;
    const ROWS: usize = 3;
    let draft = model()?;
    let weight = draft.main_proj.dequantize_w()?;
    let taps = Tensor::from_vec(
        (0..ROWS * HIDDEN * STAGES)
            .map(|index| (index % 37) as f32 - 18.0)
            .collect::<Vec<_>>(),
        (ROWS, HIDDEN * STAGES),
        &Device::Cpu,
    )?;
    let input = taps.affine(MAIN_INPUT_SCALE, 0.0)?;
    let full = project(&draft.main_proj, &input)?;
    let width = HIDDEN / WORLD;
    let local = (0..WORLD)
        .map(|rank| {
            project(
                &linear(weight.narrow(0, rank * width, width)?.contiguous()?),
                &input,
            )
        })
        .collect::<candle_core::Result<Vec<_>>>()?;
    let gathered = Tensor::cat(&local, 1)?.contiguous()?;
    assert_eq!(
        gathered.flatten_all()?.to_vec1::<f32>()?,
        full.flatten_all()?.to_vec1::<f32>()?
    );
    let normalize = |projection: &Tensor| {
        rms_norm(
            &projection.affine(MAIN_INPUT_SCALE.recip(), 0.0)?,
            &draft.main_norm,
            draft.eps,
        )
    };
    assert_eq!(
        normalize(&gathered)?.flatten_all()?.to_vec1::<f32>()?,
        normalize(&full)?.flatten_all()?.to_vec1::<f32>()?
    );
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
    let mut with_gather = model()?;
    with_gather.main_gather = Some(AllGather::new(&comm, 1));
    let (mut plain, mut gathered) = (DsparkState::default(), DsparkState::default());
    draft.seed(&mut plain, &taps, 0)?;
    with_gather.seed(&mut gathered, &taps, 0)?;
    for (actual, expected) in gathered.windows.iter().zip(&plain.windows) {
        assert_eq!(
            actual.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
    }
    Ok(())
}

fn markov_proposal_fixture() -> Result<(DsparkModel, Deepseek41Model, DsparkState)> {
    let mut draft = model()?;
    let layers = super::super::config::tests::tiny_config().num_hidden_layers;
    let mut target =
        super::super::tests::model(super::super::config::SegmentSpec::whole(layers), 19);
    target.head.as_mut().unwrap().proj =
        linear(Tensor::zeros((2, HIDDEN), DType::F32, &Device::Cpu)?);
    let mut embed = vec![0f32; 2 * MARKOV_RANK];
    embed[0] = 1.0;
    embed[MARKOV_RANK + 1] = 1.0;
    let mut head = vec![0f32; 2 * MARKOV_RANK];
    head[1] = 2.0;
    head[MARKOV_RANK] = 2.0;
    draft.markov_embed = Tensor::from_vec(embed, (2, MARKOV_RANK), &Device::Cpu)?;
    draft.markov_head = Tensor::from_vec(head, (2, MARKOV_RANK), &Device::Cpu)?;
    draft.vocab_end = 2;
    let mut confidence = vec![0f32; HIDDEN + MARKOV_RANK];
    confidence[HIDDEN] = MARKOV_CONFIDENCE[0];
    confidence[HIDDEN + 1] = MARKOV_CONFIDENCE[1];
    draft.confidence_head = Tensor::from_vec(confidence, (1, HIDDEN + MARKOV_RANK), &Device::Cpu)?;
    let mut state = DsparkState::default();
    draft.seed(
        &mut state,
        &Tensor::ones((1, HIDDEN * STAGES), DType::F32, &Device::Cpu)?,
        0,
    )?;
    Ok((draft, target, state))
}

#[test]
fn three_stage_proposal_applies_sequential_markov_bias_and_keeps_committed_kv() -> Result<()> {
    let (draft, target, state) = markov_proposal_fixture()?;
    let saved = state.clone();
    for max_tokens in 1..=BLOCK_SIZE {
        let options = DsparkProposalOptions {
            anchor: 0,
            position: 1,
            max_tokens,
            collect_confidence: true,
        };
        let traced = draft.propose(&state, options, &target)?;
        let untraced = draft.propose(
            &state,
            DsparkProposalOptions {
                collect_confidence: false,
                ..options
            },
            &target,
        )?;
        assert_eq!(traced.tokens, MARKOV_TOKENS[..max_tokens]);
        assert_eq!(traced.confidence, MARKOV_CONFIDENCE[..max_tokens]);
        assert_eq!(untraced.tokens, traced.tokens);
        assert!(untraced.confidence.is_empty());
    }
    assert_eq!(state.end(), saved.end());
    for (actual, expected) in state.windows.iter().zip(&saved.windows) {
        assert_eq!(
            actual.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
    }
    Ok(())
}

#[test]
fn draft_packet_preserves_rank_ties_and_confidence_bits() -> Result<()> {
    let device = &Device::Cpu;
    let candidates = Tensor::new(&[[2f32, 8.], [2., 3.], [1., 2.], [0., 0.]], device)?;
    let expected = [-0.0f32, 1.25, f32::from_bits(1)];
    let scores = expected
        .iter()
        .map(|&score| Tensor::new(&[score], device))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let (token, confidence) = read_draft_candidates(candidates.clone(), 4, &scores)?;
    assert_eq!(token, 3);
    assert_eq!(
        confidence.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.map(f32::to_bits)
    );
    assert_eq!(read_draft_candidates(candidates, 4, &[])?, (3, vec![]));
    Ok(())
}

#[test]
fn optional_confidence_preserves_finite_checks() -> Result<()> {
    let (mut draft, mut target, state) = markov_proposal_fixture()?;
    draft.confidence_head = Tensor::from_vec(
        vec![f32::NAN; HIDDEN + MARKOV_RANK],
        (1, HIDDEN + MARKOV_RANK),
        &Device::Cpu,
    )?;
    let options = DsparkProposalOptions {
        anchor: 0,
        position: 1,
        max_tokens: 1,
        collect_confidence: false,
    };
    let proposal = draft.propose(&state, options, &target)?;
    assert_eq!(proposal.tokens, MARKOV_TOKENS[..options.max_tokens]);
    assert!(proposal.confidence.is_empty());
    let error = draft
        .propose(
            &state,
            DsparkProposalOptions {
                collect_confidence: true,
                ..options
            },
            &target,
        )
        .err()
        .expect("non-finite confidence must be rejected when requested");
    assert!(error
        .to_string()
        .contains("confidence contains a non-finite"));
    target.head.as_mut().unwrap().proj = linear(Tensor::from_vec(
        vec![f32::INFINITY; 2 * HIDDEN],
        (2, HIDDEN),
        &Device::Cpu,
    )?);
    let error = draft
        .propose(&state, options, &target)
        .err()
        .expect("non-finite candidates must be rejected without confidence");
    assert!(error.to_string().contains("logits contain a non-finite"));
    Ok(())
}
