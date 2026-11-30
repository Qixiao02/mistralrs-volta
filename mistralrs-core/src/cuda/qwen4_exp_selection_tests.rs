use super::*;

const REPEATS: usize = 32;
const TOPK: usize = 512;
const SMALL_BLOCKS: usize = 1031;
const MEDIUM_BLOCKS: usize = 12288;
const LONG_BLOCKS: usize = 32771;
const FALLBACK_TOPK: usize = 2048;
const MIXED_HIGH_PERIOD: usize = 97;
const MIXED_TIE_PERIOD: usize = 5;

struct Selection {
    query: Tensor,
    keys: Tensor,
    tables: Tensor,
    lens: Tensor,
    scores: Tensor,
    selected: Tensor,
    counts: Tensor,
    blocks: usize,
    topk: usize,
    stride: usize,
}

impl Selection {
    fn new(values: &[f32], topk: usize, device: &Device) -> Result<Self> {
        let blocks = values.len();
        let stride = blocks.next_multiple_of(QSA_SCORE_STRIDE_ALIGN);
        let mut query = vec![0f32; QSA_HEAD_DIM];
        query[0] = 1.;
        let query = Tensor::from_vec(query, (1, 1, QSA_HEAD_DIM), &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(device)?;
        Ok(Self {
            query,
            keys: Self::keys(values, device)?,
            tables: Tensor::from_vec((0..blocks as u32).collect::<Vec<_>>(), (1, blocks), device)?,
            lens: Tensor::new(&[(blocks * QSA_RAW_TAIL_RATIO) as u32], device)?,
            scores: Tensor::zeros((1, stride), DType::F32, device)?,
            selected: Tensor::from_vec(vec![-1i32; topk], (1, topk), device)?,
            counts: Tensor::new(&[-1i32], device)?,
            blocks,
            topk,
            stride,
        })
    }

    fn keys(values: &[f32], device: &Device) -> Result<Tensor> {
        let mut keys = vec![0.; values.len() * QSA_HEAD_DIM];
        for (row, &value) in keys.chunks_mut(QSA_HEAD_DIM).zip(values) {
            row[0] = value;
        }
        Tensor::from_vec(keys, (values.len(), QSA_HEAD_DIM), &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(device)
    }

    fn launch(&self, radix_only: bool) -> Result<()> {
        let layout = TokenLayout::rectangular(1, 1).ffi()?;
        let paged = PagedView {
            block_tables: &self.tables,
            kv_lens: &self.lens,
            block_size: QSA_RAW_TAIL_RATIO,
        }
        .ffi()?;
        unsafe {
            if radix_only {
                ffi::qwen4_qsa_topk(
                    dev_ptr(&self.scores)? as *const f32,
                    self.stride as i32,
                    layout,
                    paged,
                    QSA_RAW_TAIL_RATIO as i32,
                    self.topk as i32,
                    dev_ptr(&self.selected)? as *mut i32,
                    dev_ptr(&self.counts)? as *mut i32,
                    stream(self.query.device())?,
                );
            } else {
                ffi::qwen4_qsa_select(
                    dev_ptr(&self.query)? as *const _,
                    dev_ptr(&self.keys)? as *const _,
                    layout,
                    paged,
                    dev_ptr(&self.scores)? as *mut f32,
                    self.stride as i32,
                    1,
                    QSA_RAW_TAIL_RATIO as i32,
                    self.topk as i32,
                    QSA_HEAD_DIM as i32,
                    dev_ptr(&self.selected)? as *mut i32,
                    dev_ptr(&self.counts)? as *mut i32,
                    half_dtype_code(self.keys.dtype())?,
                    stream(self.query.device())?,
                );
            }
        }
        Ok(())
    }

    fn read(&self, values: &[f32]) -> Result<Vec<i32>> {
        assert_eq!(values.len(), self.blocks);
        assert_eq!(self.counts.to_vec1::<i32>()?, [self.topk as i32]);
        let actual = self.selected.to_vec2::<i32>()?.remove(0);
        let mut want = (0..self.blocks).collect::<Vec<_>>();
        want.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
        want.truncate(self.topk);
        want.sort_unstable();
        let mut sorted = actual.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            want.into_iter().map(|v| v as i32).collect::<Vec<_>>()
        );
        Ok(actual)
    }
}

fn mixed(blocks: usize) -> Vec<f32> {
    (0..blocks)
        .map(|index| {
            if index % MIXED_HIGH_PERIOD == 0 {
                9.
            } else if index % MIXED_TIE_PERIOD == 0 {
                5.
            } else {
                1.
            }
        })
        .collect()
}

fn check(blocks: usize, topk: usize, radix_only: bool) -> Result<()> {
    let device = Device::new_cuda(0)?;
    for values in [vec![1.; blocks], mixed(blocks)] {
        let selection = Selection::new(&values, topk, &device)?;
        if radix_only {
            let mut scores = values.clone();
            scores.resize(selection.stride, 0.);
            selection.scores.slice_set(
                &Tensor::from_vec(scores, (1, selection.stride), &device)?,
                0,
                0,
            )?;
        }
        selection.launch(radix_only)?;
        let reference = selection.read(&values)?;
        for _ in 0..REPEATS {
            selection.launch(radix_only)?;
            assert_eq!(selection.read(&values)?, reference);
        }
    }
    Ok(())
}

#[test]
fn cuda_qsa_selection_small_has_stable_order_and_ties() -> Result<()> {
    check(SMALL_BLOCKS, TOPK, false)
}

#[test]
fn cuda_qsa_selection_prefix_has_stable_order_and_ties() -> Result<()> {
    check(MEDIUM_BLOCKS, TOPK, false)
}

#[test]
fn cuda_qsa_selection_long_merge_has_stable_global_ties() -> Result<()> {
    check(LONG_BLOCKS, TOPK, false)
}

#[test]
fn cuda_qsa_selection_shape_fallback_has_stable_order_and_ties() -> Result<()> {
    check(MEDIUM_BLOCKS, FALLBACK_TOPK, false)
}

#[test]
fn cuda_qsa_selection_radix_has_stable_order_and_ties() -> Result<()> {
    check(SMALL_BLOCKS, TOPK, true)
}

#[test]
fn cuda_qsa_selection_graph_replays_current_keys_with_stable_ties() -> Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    let device = Device::new_cuda(0)?;
    let initial = vec![1.; LONG_BLOCKS];
    let updated = mixed(LONG_BLOCKS);
    let selection = Selection::new(&initial, TOPK, &device)?;
    selection.launch(false)?;
    let expected_initial = selection.read(&initial)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    stream.synchronize().map_err(candle_core::Error::wrap)?;
    let tracking = stream.context().is_event_tracking();
    if tracking {
        unsafe { stream.context().disable_event_tracking() };
    }
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        .map_err(candle_core::Error::wrap)?;
    let launched = selection.launch(false);
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    if tracking {
        unsafe { stream.context().enable_event_tracking() };
    }
    launched?;
    let graph = graph.map_err(candle_core::Error::wrap)?.unwrap();
    for _ in 0..REPEATS {
        graph.launch().map_err(candle_core::Error::wrap)?;
        assert_eq!(selection.read(&initial)?, expected_initial);
    }
    selection
        .keys
        .slice_set(&Selection::keys(&updated, &device)?, 0, 0)?;
    graph.launch().map_err(candle_core::Error::wrap)?;
    let expected_updated = selection.read(&updated)?;
    assert_ne!(expected_updated, expected_initial);
    for _ in 0..REPEATS {
        graph.launch().map_err(candle_core::Error::wrap)?;
        assert_eq!(selection.read(&updated)?, expected_updated);
    }
    stream.synchronize().map_err(candle_core::Error::wrap)?;
    Ok(())
}
