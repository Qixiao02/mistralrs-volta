use half::f16;

use super::*;
use crate::models::deepseek41::engram::decode_iq4nl;

const ROW_VALUES: usize = 256;
const ROW_BYTES: usize = 144;
const SLOTS: usize = 2;
const COLS: usize = 24;
const TABLE_ROWS: usize = 997;
const BLOCK_BYTES: usize = 18;
const CAPACITY_TOKENS: [usize; 16] = [
    1024, 1, 1025, 2048, 4096, 4097, 8192, 8193, 8570, 8576, 10240, 10240, 17, 10240, 10240, 1,
];
const SHARED_TOKENS: [usize; 14] = [
    1, 9, 1024, 1025, 2048, 4096, 4097, 8192, 8193, 8570, 8576, 10240, 10240, 1,
];
const OVER_CAPACITY_TOKENS: usize = 10241;
const MIB: usize = 1 << 20;
const EXPECTED_REGION_BYTES: usize = 35_389_440;
const EXPECTED_PINNED_RING_MIB: usize = 135;

struct MemoryTable {
    slots: Vec<Vec<u8>>,
}

impl MemoryTable {
    fn new(seed: u64) -> Self {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let slots = (0..SLOTS)
            .map(|_| {
                let mut bytes = Vec::with_capacity(TABLE_ROWS * ROW_BYTES);
                for _ in 0..TABLE_ROWS * ROW_BYTES / BLOCK_BYTES {
                    let d = f16::from_f32((next() % 2000) as f32 / 1000.0 + 0.001);
                    bytes.extend(d.to_le_bytes());
                    bytes.extend((0..BLOCK_BYTES - 2).map(|_| next() as u8));
                }
                bytes
            })
            .collect();
        Self { slots }
    }
}

impl EngramRows for MemoryTable {
    fn row_values(&self) -> usize {
        ROW_VALUES
    }

    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows.len() * ROW_VALUES];
        for (&row, values) in rows.iter().zip(out.chunks_exact_mut(ROW_VALUES)) {
            let start = row as usize * ROW_BYTES;
            decode_iq4nl(&self.slots[slot][start..start + ROW_BYTES], values);
        }
        Ok(out)
    }

    fn row_bytes(&self) -> usize {
        ROW_BYTES
    }

    fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
        for (&row, out) in rows.iter().zip(dst.chunks_exact_mut(ROW_BYTES)) {
            let start = row as usize * ROW_BYTES;
            out.copy_from_slice(&self.slots[slot][start..start + ROW_BYTES]);
        }
        Ok(())
    }
}

fn picks(tokens: usize, seed: u64) -> Vec<Vec<i64>> {
    let mut state = seed;
    (0..SLOTS)
        .map(|_| {
            (0..tokens * COLS)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) as usize % TABLE_ROWS) as i64
                })
                .collect()
        })
        .collect()
}

#[test]
fn staged_rows_decode_exactly_like_the_host_across_the_staging_ring() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(MemoryTable::new(3));
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    // More chunks than staging buffers, so a buffer is refilled while its previous reads are done.
    for (round, tokens) in CAPACITY_TOKENS.into_iter().enumerate() {
        let rows = picks(tokens, round as u64 + 1);
        let staged = fetcher.begin(rows.clone())?;
        assert_eq!(staged.ring(), round % STAGING_RING);
        for (slot, rows) in rows.iter().enumerate() {
            let ours = staged.rows(slot)?.flatten_all()?.to_vec1::<f32>()?;
            let theirs = table.read(slot, rows)?;
            assert_eq!(ours.len(), theirs.len());
            assert!(
                ours.iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "round {round} slot {slot}"
            );
        }
        staged.mark_read(&device)?;
    }
    Ok(())
}

/// A table whose row copies take a while, so a waiter has something to wait for.
struct SlowTable {
    inner: MemoryTable,
    delay: std::time::Duration,
}

impl EngramRows for SlowTable {
    fn row_values(&self) -> usize {
        self.inner.row_values()
    }

    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
        self.inner.read(slot, rows)
    }

    fn row_bytes(&self) -> usize {
        self.inner.row_bytes()
    }

    fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
        std::thread::sleep(self.delay);
        self.inner.copy_rows(slot, rows, dst)
    }
}

#[test]
fn the_stream_waits_for_a_slow_fetch_while_the_host_runs_on() -> Result<()> {
    const DELAY: std::time::Duration = std::time::Duration::from_millis(150);
    const HOST_FREE_WITHIN: std::time::Duration = std::time::Duration::from_millis(60);
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(SlowTable {
        inner: MemoryTable::new(11),
        delay: DELAY,
    });
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    // The first call also pays the one-off module load of the kernels; leave that out of the timing.
    let warm = fetcher.begin_in(1, picks(1, 3))?;
    warm.rows_after_device_wait(0)?;
    device.synchronize()?;
    warm.check_device_wait()?;

    let rows = picks(5, 9);
    let start = std::time::Instant::now();
    let staged = fetcher.begin_in(0, rows.clone())?;
    let first = staged.rows_after_device_wait(0)?;
    let second = staged.rows_after_device_wait(1)?;
    let enqueued = start.elapsed();
    device.synchronize()?;
    let finished = start.elapsed();
    assert!(
        enqueued < HOST_FREE_WITHIN,
        "the host was held for {enqueued:?} by a fetch of {DELAY:?}"
    );
    assert!(
        finished >= DELAY,
        "the stream ran on after {finished:?}, before the fetch could have finished"
    );
    staged.check_device_wait()?;
    for (slot, got) in [first, second].into_iter().enumerate() {
        let ours = got.flatten_all()?.to_vec1::<f32>()?;
        let theirs = table.read(slot, &rows[slot])?;
        assert!(
            ours.iter()
                .zip(&theirs)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "slot {slot}"
        );
    }
    Ok(())
}

#[test]
fn the_first_layer_slot_is_ready_before_the_second_lands() -> Result<()> {
    const DELAY: std::time::Duration = std::time::Duration::from_millis(200);
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(SlowTable {
        inner: MemoryTable::new(13),
        delay: DELAY,
    });
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    let rows = picks(TOGETHER_TOKENS + 1, 5);
    let start = std::time::Instant::now();
    let staged = fetcher.begin(rows.clone())?;
    let first = staged.rows(0)?.flatten_all()?.to_vec1::<f32>()?;
    let first_ready = start.elapsed();
    let second = staged.rows(1)?.flatten_all()?.to_vec1::<f32>()?;
    let second_ready = start.elapsed();
    assert!(
        first_ready < DELAY * 3 / 2,
        "slot 0 took {first_ready:?} with {DELAY:?} per slot"
    );
    assert!(
        second_ready >= DELAY * 2,
        "slot 1 landed after {second_ready:?}"
    );
    for (slot, got) in [first, second].into_iter().enumerate() {
        let theirs = table.read(slot, &rows[slot])?;
        assert!(got
            .iter()
            .zip(&theirs)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    Ok(())
}

#[test]
fn a_decode_tokens_slots_are_read_together() -> Result<()> {
    const DELAY: std::time::Duration = std::time::Duration::from_millis(200);
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(SlowTable {
        inner: MemoryTable::new(19),
        delay: DELAY,
    });
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    let rows = picks(1, 6);
    let start = std::time::Instant::now();
    let staged = fetcher.begin(rows.clone())?;
    staged.wait()?;
    let ready = start.elapsed();
    assert!(
        ready < DELAY * 3 / 2,
        "{SLOTS} slots took {ready:?} with {DELAY:?} each"
    );
    for (slot, slot_rows) in rows.iter().enumerate() {
        let theirs = table.read(slot, slot_rows)?;
        assert!(staged
            .rows(slot)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .zip(&theirs)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    Ok(())
}

#[test]
fn a_fetch_that_never_comes_times_out_instead_of_hanging_the_stream() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let fetcher = EngramFetcher::new(Arc::new(MemoryTable::new(1)), SLOTS, COLS, None, &device)?;
    let staged = StagedRows {
        fetcher: fetcher.clone(),
        fetches: Arc::new((0..SLOTS).map(|_| Arc::new(Fetch::default())).collect()),
        waited: Arc::new(
            (0..SLOTS)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
        ),
        ring: 0,
        tokens: 1,
        shard: RowShard::WHOLE,
        live: None,
    };
    staged.rows_after_device_wait(0)?;
    device.synchronize()?;
    assert!(staged.check_device_wait().is_err());
    Ok(())
}

#[test]
fn the_fetcher_and_its_chunks_cross_threads() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<EngramFetcher>();
    send_sync::<StagedRows>();
    send_sync::<EngramFeed>();
}

#[test]
fn a_chunk_longer_than_staging_is_refused() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let fetcher = EngramFetcher::new(Arc::new(MemoryTable::new(1)), SLOTS, COLS, None, &device)?;
    assert!(fetcher.begin(picks(OVER_CAPACITY_TOKENS, 2)).is_err());
    assert!(fetcher.begin(vec![Vec::new(); SLOTS]).is_err());
    Ok(())
}

#[test]
fn a_fetch_reports_success_and_failure_to_its_waiter() {
    let ok = Arc::new(Fetch::default());
    let waiter = {
        let ok = ok.clone();
        std::thread::spawn(move || ok.wait())
    };
    ok.finish(Ok(()));
    assert!(waiter.join().unwrap().is_ok());
    assert!(ok.wait().is_ok());
    let failed = Fetch::default();
    failed.finish(Err(anyhow::anyhow!("row outside the table")));
    let message = format!("{:#}", failed.wait().unwrap_err());
    assert!(message.contains("row outside the table"));
}

#[test]
fn a_region_holds_every_token_of_a_staging_chunk() {
    let region = region_bytes(COLS, ROW_BYTES);
    assert_eq!(region, EXPECTED_REGION_BYTES);
    assert_eq!(
        STAGING_RING * SLOTS * region,
        EXPECTED_PINNED_RING_MIB * MIB
    );
}

fn bits(tensor: &Tensor) -> Result<Vec<u32>> {
    Ok(tensor
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

#[test]
fn a_decode_graph_replays_new_rows_after_large_prefill_refills() -> Result<()> {
    use crate::pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    };

    const GRAPH_RING: usize = 0;
    const PREFILL_RING: usize = 1;
    const DECODE_TOKENS: usize = 1;
    const PREFILL_TOKENS: [usize; 8] = [4096, 4097, 8192, 8193, 8570, 8576, 10240, 10240];
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(MemoryTable::new(29));
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    let warm = fetcher.begin_in(GRAPH_RING, picks(DECODE_TOKENS, 1))?;
    for slot in 0..SLOTS {
        warm.rows_after_device_wait(slot)?;
    }
    warm.note_reads(&device)?;
    device.synchronize()?;
    warm.check_device_wait()?;
    let captured = fetcher.begin_in(GRAPH_RING, picks(DECODE_TOKENS, 2))?;
    captured.wait()?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let _pool = prepare_cuda_graph_memory_pool(&stream)?;
    let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
    let restore = disable_event_tracking_for_capture(&stream);
    let _metadata = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
    if let Err(error) =
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
    {
        restore_event_tracking_after_capture(&stream, restore);
        return Err(candle_core::Error::wrap(error).into());
    }
    let outputs = (0..SLOTS)
        .map(|slot| captured.rows(slot))
        .collect::<Result<Vec<_>>>();
    let graph = if outputs.is_ok() {
        CudaGraphHandle::end_capture(&stream)
    } else {
        end_cuda_capture_discard(&stream);
        Ok(None)
    };
    restore_event_tracking_after_capture(&stream, restore);
    drop(_metadata);
    let outputs = outputs?;
    let graph = graph?.context("the Engram decode capture produced no graph")?;
    drop(scope);
    graph.upload()?;
    for (round, tokens) in PREFILL_TOKENS.into_iter().enumerate() {
        let prefill = fetcher.begin_in(PREFILL_RING, picks(tokens, round as u64 + 10))?;
        for slot in 0..SLOTS {
            prefill.rows(slot)?;
        }
        prefill.note_reads(&device)?;
        let rows = picks(DECODE_TOKENS, round as u64 + 20);
        let staged = fetcher.begin_in(GRAPH_RING, rows.clone())?;
        staged.wait()?;
        graph.launch()?;
        staged.note_reads(&device)?;
        device.synchronize()?;
        staged.check_device_wait()?;
        for (slot, output) in outputs.iter().enumerate() {
            let expected: Vec<_> = table
                .read(slot, &rows[slot])?
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits(output)?, expected, "round {round} slot {slot}");
        }
    }
    Ok(())
}

#[test]
fn each_rank_stages_only_its_part_and_the_parts_are_the_whole_chunk() -> Result<()> {
    const WORLD: usize = 4;
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(MemoryTable::new(21));
    // A one-rank comm: its all-gather hands the part back, so only `local_rows` is checked here.
    let comm = Arc::new(mistralrs_quant::Comm::from_device(
        mistralrs_quant::Id::new(),
        &Device::Cpu,
        0,
        1,
    )?);
    let fetchers = (0..WORLD)
        .map(|rank| {
            let sharing = RowSharing {
                shard: RowShard::new(rank, WORLD)?,
                gather: AllGather::new(&comm, 1),
            };
            EngramFetcher::new(table.clone(), SLOTS, COLS, Some(sharing), &device)
        })
        .collect::<Result<Vec<_>>>()?;
    for (round, tokens) in SHARED_TOKENS.into_iter().enumerate() {
        let rows = picks(tokens, tokens as u64 + 4);
        let staged = fetchers
            .iter()
            .map(|fetcher| fetcher.begin(rows.clone()))
            .collect::<Result<Vec<_>>>()?;
        for staged in &staged {
            assert_eq!(staged.ring(), round % STAGING_RING);
            staged.wait()?;
        }
        for (slot, slot_rows) in rows.iter().enumerate() {
            let mut joined = Vec::new();
            for (rank, staged) in staged.iter().enumerate() {
                let range = RowShard::new(rank, WORLD)?.range(slot_rows.len());
                let local = bits(&staged.local_rows(slot)?)?;
                joined.extend_from_slice(&local[..range.len() * ROW_VALUES]);
            }
            let whole: Vec<u32> = table
                .read(slot, slot_rows)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(joined, whole, "{tokens} tokens slot {slot}");
        }
        for staged in staged {
            staged.mark_read(&device)?;
        }
    }
    Ok(())
}

#[test]
fn a_refill_waits_for_the_job_an_abandoned_chunk_left_running() -> Result<()> {
    const DELAY: std::time::Duration = std::time::Duration::from_millis(120);
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(SlowTable {
        inner: MemoryTable::new(17),
        delay: DELAY,
    });
    let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
    let start = std::time::Instant::now();
    drop(fetcher.begin_in(0, picks(3, 1))?);
    let rows = picks(4, 2);
    let staged = fetcher.begin_in(0, rows.clone())?;
    assert!(
        start.elapsed() >= DELAY * SLOTS as u32,
        "the refill started after {:?}, before the abandoned job was done",
        start.elapsed()
    );
    for (slot, slot_rows) in rows.iter().enumerate() {
        let whole: Vec<u32> = table
            .read(slot, slot_rows)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits(&staged.rows(slot)?)?, whole, "slot {slot}");
    }
    Ok(())
}

#[test]
fn begin_after_waits_for_previous_chunk_before_starting_next_fetch() -> Result<()> {
    struct OrderedSlowTable {
        inner: MemoryTable,
        delay: std::time::Duration,
        events: Mutex<Vec<(&'static str, usize)>>,
    }

    impl EngramRows for OrderedSlowTable {
        fn row_values(&self) -> usize {
            self.inner.row_values()
        }

        fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
            self.inner.read(slot, rows)
        }

        fn row_bytes(&self) -> usize {
            self.inner.row_bytes()
        }

        fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
            self.events.lock().unwrap().push(("start", slot));
            std::thread::sleep(self.delay);
            let res = self.inner.copy_rows(slot, rows, dst);
            self.events.lock().unwrap().push(("end", slot));
            res
        }
    }

    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    for tokens in [TOGETHER_TOKENS + 1, 1] {
        let table = Arc::new(OrderedSlowTable {
            inner: MemoryTable::new(37),
            delay: std::time::Duration::from_millis(60),
            events: Mutex::new(Vec::new()),
        });
        let fetcher = EngramFetcher::new(table.clone(), SLOTS, COLS, None, &device)?;
        let rows0 = picks(tokens, 10);
        let rows1 = picks(tokens, 20);
        let staged0 = fetcher.begin(rows0)?;
        assert!(staged0.uses_device_map());
        let staged1 = fetcher.begin_after(rows1.clone(), Some(&staged0))?;
        staged0.wait()?;
        staged1.wait()?;
        let events = table.events.lock().unwrap();
        assert_eq!(events.len(), 2 * SLOTS * 2);
        let first_half_ends = events[..2 * SLOTS].iter().filter(|e| e.0 == "end").count();
        let second_half_starts = events[2 * SLOTS..]
            .iter()
            .filter(|e| e.0 == "start")
            .count();
        assert_eq!(first_half_ends, SLOTS);
        assert_eq!(second_half_starts, SLOTS);
        for (slot, slot_rows) in rows1.iter().enumerate() {
            let expected: Vec<u32> = table
                .read(slot, slot_rows)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(bits(&staged1.rows(slot)?)?, expected);
        }
    }
    Ok(())
}

#[test]
fn forward_staged_in_place_matches_copying_forward_staged() -> Result<()> {
    use candle_nn::Linear;
    use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

    use crate::models::deepseek41::engram::EngramGate;

    const TOKENS: usize = 3;
    const HIDDEN: usize = 32;
    const STREAMS: usize = 4;
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let table = Arc::new(MemoryTable::new(51));
    let fetcher = EngramFetcher::new(table, SLOTS, COLS, None, &device)?;
    let rows = picks(TOKENS, 4);
    let staged = fetcher.begin(rows)?;
    let wkv_w = Tensor::ones(
        ((STREAMS + 1) * HIDDEN, COLS * ROW_VALUES),
        DType::F16,
        &device,
    )?;
    let wkv = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(wkv_w, None),
    ))?);
    let weight = Tensor::ones((STREAMS, HIDDEN), DType::F32, &device)?;
    let layer = EngramLayer {
        gate: EngramGate {
            wkv,
            weight,
            streams: STREAMS,
            dim: HIDDEN,
            eps: 1e-6,
        },
        gather: None,
    };
    let h_vals: Vec<f32> = (0..TOKENS * STREAMS * HIDDEN)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
        .collect();
    let h_ref = Tensor::from_vec(h_vals.clone(), (TOKENS, STREAMS, HIDDEN), &device)?;
    let h_in_place = Tensor::from_vec(h_vals, (TOKENS, STREAMS, HIDDEN), &device)?;
    let h_ptr = dev_ptr(&h_in_place)?;
    let out_copy = layer.forward_staged(&h_ref, &staged, 0)?;
    let out_in_place = layer.forward_staged_in_place(&h_in_place, &staged, 0)?;
    assert_eq!(dev_ptr(&out_in_place)?, h_ptr);
    assert_eq!(bits(&out_in_place)?, bits(&out_copy)?);
    Ok(())
}
