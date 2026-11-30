#![cfg(all(feature = "v100", feature = "nccl"))]

use std::sync::{Arc, Barrier};

use candle_core::{cuda::cudarc::driver::sys, DType, Device, Error, Result, Tensor};
use mistralrs_quant::distributed::{AllGather, Comm, Id, SumReduceScatter};

const WORLD: usize = 4;
const PACKET_ALIGNMENT: usize = 2;
const SHAPES: [(usize, usize); 4] = [(1, 24), (9, 1280), (65, 128), (8570, 24)];
const RANK_BASE: usize = 8;
const F32_PATTERN: usize = 31;
const F32_SCALE: f32 = 1.0 / 128.0;
const F16_PATTERN: usize = 4;
const GRAPH_REPLAYS: usize = 3;
const GRAPH_ROWS: usize = 9;
const GRAPH_COLS: usize = 128;
const GATHER_ROWS: usize = 54;
const GATHER_COLS: usize = 576;

struct RowCase {
    rows: usize,
    cols: usize,
    padded: usize,
    dtype: DType,
}

impl RowCase {
    fn new(rows: usize, cols: usize, dtype: DType) -> Self {
        let packet = rows.div_ceil(WORLD).div_ceil(PACKET_ALIGNMENT) * PACKET_ALIGNMENT;
        Self {
            rows,
            cols,
            padded: packet * WORLD,
            dtype,
        }
    }

    fn values(&self, rank: usize, step: usize) -> Vec<f32> {
        let (period, scale) = if self.dtype == DType::F32 {
            (F32_PATTERN, F32_SCALE)
        } else {
            (F16_PATTERN, 1.0)
        };
        (0..self.padded * self.cols)
            .map(|i| {
                if i / self.cols >= self.rows {
                    0.0
                } else {
                    ((rank + 1) * RANK_BASE) as f32 + ((i + step) % period) as f32 * scale
                }
            })
            .collect()
    }

    fn input(&self, rank: usize, step: usize, dev: &Device) -> Result<Tensor> {
        Tensor::from_vec(self.values(rank, step), (self.padded, self.cols), dev)?
            .to_dtype(self.dtype)
    }

    fn verify(&self, output: &Tensor, step: usize) -> Result<()> {
        let mut expected = vec![0.0; self.padded * self.cols];
        for rank in 0..WORLD {
            for (dst, value) in expected.iter_mut().zip(self.values(rank, step)) {
                *dst += value;
            }
        }
        let actual = output
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            actual, expected,
            "{:?} rows={} step={step}",
            self.dtype, self.rows
        );
        Ok(())
    }
}

fn run_rank(rank: usize, id: Id, barrier: &Barrier) -> Result<()> {
    let dev = Device::new_cuda(rank)?;
    let comm = Arc::new(Comm::from_device(id, &dev, rank, WORLD)?);
    assert_eq!(comm.world_size(), WORLD);
    let scatter = SumReduceScatter::new(&comm);
    let gather = AllGather::new(&comm, 0);
    for dtype in [DType::F16, DType::F32] {
        for (rows, cols) in SHAPES {
            let case = RowCase::new(rows, cols, dtype);
            let input = case.input(rank, 0, &dev)?;
            let local = scatter.reduce_scatter(&input)?;
            assert_eq!(local.dims(), &[case.padded / WORLD, cols]);
            assert_eq!(local.dtype(), dtype);
            case.verify(&gather.all_gather(&local)?, 0)?;
        }
    }
    let features = Tensor::from_vec(
        (0..GATHER_ROWS * GATHER_COLS)
            .map(|i| (rank * GATHER_COLS + i % GATHER_COLS) as f32)
            .collect::<Vec<_>>(),
        (GATHER_ROWS, GATHER_COLS),
        &dev,
    )?
    .to_dtype(DType::F16)?;
    let full = AllGather::new(&comm, 1)
        .all_gather(&features)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
    let expected = (0..WORLD * GATHER_COLS)
        .map(|i| half::f16::from_f32(i as f32).to_f32())
        .collect::<Vec<_>>();
    assert!(full.iter().all(|row| row == &expected));
    let case = RowCase::new(GRAPH_ROWS, GRAPH_COLS, DType::F32);
    let input = case.input(rank, 0, &dev)?;
    let warm = scatter.reduce_scatter(&input)?;
    gather.all_gather(&warm)?;
    dev.synchronize()?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    barrier.wait();
    unsafe { stream.context().disable_event_tracking() };
    let begun = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
    if let Err(error) = begun {
        unsafe { stream.context().enable_event_tracking() };
        return Err(Error::wrap(error));
    }
    let captured: Result<_> = (|| {
        let local = scatter.reduce_scatter(&input)?;
        let output = gather.all_gather(&local)?;
        Ok((local, output))
    })();
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    unsafe { stream.context().enable_event_tracking() };
    let (local, output) = captured?;
    let graph = graph.map_err(Error::wrap)?.expect("collective graph");
    for step in 1..=GRAPH_REPLAYS {
        let next = case.input(rank, step, &dev)?;
        input.slice_set(&next, 0, 0)?;
        barrier.wait();
        graph.launch().map_err(Error::wrap)?;
        case.verify(&output, step)?;
    }
    dev.synchronize()?;
    drop((graph, local, output));
    Ok(())
}

#[test]
#[ignore = "requires four visible CUDA devices and NCCL"]
fn four_rank_row_scatter_and_feature_gather_preserve_layout_and_graph_replay() -> Result<()> {
    let id = Id::new();
    assert!(matches!(id, Id::Nccl(_)));
    let barrier = Arc::new(Barrier::new(WORLD));
    std::thread::scope(|scope| -> Result<()> {
        let ranks = (0..WORLD)
            .map(|rank| {
                let barrier = barrier.clone();
                scope.spawn(move || run_rank(rank, id, &barrier))
            })
            .collect::<Vec<_>>();
        for rank in ranks {
            rank.join().expect("collective rank panicked")?;
        }
        Ok(())
    })?;
    println!("COLLECTIVES ranks=4 f16_rows=true f32_rows=true feature_gather=true graph_replays={GRAPH_REPLAYS}");
    Ok(())
}
