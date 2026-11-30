//! Routed-expert stacks of DeepSeek-V4.1 kept in pinned host memory (`GgufExpertResidency::HostPinned`) against the same stacks on
//! the device: the fused decode, the per-route gathers and the expert copies of the prefill GEMMs must give the same bits, a
//! tensor-parallel cut must load the same bytes, and the pinned memory must go with the layer.
#![cfg(feature = "v100")]

use std::{io::Write, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use half::f16;
use mistralrs_quant::{
    v100_dsv41_moe_forward, GgufArchive, GgufBindingMap, GgufDType, GgufExpertResidency,
    GgufIqPolicy, GgufIqProfile, GgufPackedWeight, GgufTensorBinding, GgufWeightSource,
    QuantMethod, QuantizedWeightSource, Shard,
};
use tempfile::NamedTempFile;

const HIDDEN: usize = 5120;
const TOPK: usize = 6;
const EXPERTS: usize = 12;
const INTER: usize = 1024;
const CUT_OFFSET: usize = 256;
const CUT_LEN: usize = 512;
const SCALE_LOW: f32 = 5e-5;
const SCALE_SPAN: f32 = 4.5e-4;
const IQ1_M_SCALE_WORDS: usize = 4;
const IQ1_M_SCALE_BYTE: usize = 48;
const ALIGNMENT: usize = 32;
const GATE: &str = "blk.0.ffn_gate_exps.weight";
const UP: &str = "blk.0.ffn_up_exps.weight";
const DOWN: &str = "blk.0.ffn_down_exps.weight";
const DECODE_TOKENS: [usize; 3] = [1, 3, 8];
const TILED_DECODE_TOKENS: [usize; 4] = [9, 16, 31, 64];
const PREFILL_TOKENS: usize = 200;
const DEVICE_OUTER_TOKENS: [usize; 6] = [65, 128, PREFILL_TOKENS, 256, 512, 513];
const DEVICE_DECODE_ROWS: usize = 8;
const KIB: usize = 1024;
const DMA_PREFILL_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_DMA";
const DMA_SINGLE_FENCE_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_SINGLE_FENCE";
const DMA_HOT_ALIAS_ENV: &str = "MISTRALRS_V100_DSV41_PREFILL_HOT_ALIAS";
const HOT_ALIAS_ROUTE_CASES: usize = 3;
const HOT_ALIAS_TOKEN_COUNT: usize = 65;
const HOT_ALIAS_WINDOW_SLOTS: [usize; 3] = [15, 16, 31];
const BALANCED_TP_WORLD: usize = 4;
const BALANCED_TP_INTER: usize = 2304;
const BALANCED_TP_EXPERTS: usize = 64;
const BALANCED_TP_SLOTS: usize = 48;
const BALANCED_TP_TOKENS: [usize; 6] = [1, 8, 9, 64, 65, 257];
const BALANCED_TP_ROUTE_STRIDE: usize = 17;
const BALANCED_TP_ROUTE_ROTATION: usize = 19;
const BALANCED_TP_GRAPH_REPLAYS: usize = 3;
const BALANCED_TP_GRAPH_TOKENS: usize = 1;
const BALANCED_TP_SHARED_SPAN: f32 = 0.125;
const BALANCED_TP_RNG_SEED: u64 = 0x05bd_58ac_001a_d314;
const COLD_RING_EXPERTS: usize = 80;
const COLD_RING_LAYERS: usize = 3;
const COLD_RING_MAX_DEPTH: usize = 2;
const COLD_RING_BLOCK_COLS: usize = 256;
const COLD_RING_TOKENS: [usize; 2] = [65, 257];
const COLD_RING_SELECTED: [u32; 16] = [2, 3, 7, 15, 16, 31, 32, 47, 48, 49, 50, 63, 64, 65, 77, 79];
const HOST_REGISTER_BASE_ENV: &str = "DSV41_HOST_PAGES_REGISTER_BASE";
const DMA_EXPERTS: usize = 384;
const DMA_SLOT_COUNTS: [usize; 2] = [224, 304];
const DMA_TOKEN_COUNTS: [usize; 3] = [65, 513, 2048];
const DMA_SNAPSHOT_TENSORS: usize = 8;
const DMA_EXPERT_BATCH: usize = 16;
const DMA_SMALL_EXPERTS: usize = 37;
const DMA_OMITTED_EXPERTS: usize = 5;
const DMA_ROUTE_STRIDE: usize = 17;
const DMA_PHASE_ROTATION: usize = 13;
const DMA_GRAPH_REPLAYS: usize = 2;
const DMA_TYPES: [(GgufDType, GgufDType); 3] = [
    (GgufDType::IQ1_M, GgufDType::IQ2_XXS),
    (GgufDType::IQ2_XXS, GgufDType::IQ2_XS),
    (GgufDType::IQ2_XS, GgufDType::IQ1_M),
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

// Random blocks of one format with a valid small scale, so the sums stay far from f16 overflow.
fn blocks(dtype: GgufDType, count: usize, rng: &mut Rng) -> Vec<u8> {
    let size = dtype.type_size().unwrap();
    let mut bytes = Vec::with_capacity(count * size);
    for _ in 0..count {
        let mut block: Vec<u8> = (0..size).map(|_| rng.next() as u8).collect();
        let d = f16::from_f32(SCALE_LOW + SCALE_SPAN * rng.unit()).to_bits();
        if dtype == GgufDType::IQ1_M {
            for word in 0..IQ1_M_SCALE_WORDS {
                let at = IQ1_M_SCALE_BYTE + 2 * word;
                let old = u16::from_le_bytes([block[at], block[at + 1]]);
                let patched = (old & 0x0fff) | (((d >> (4 * word)) & 0xf) << 12);
                block[at..at + 2].copy_from_slice(&patched.to_le_bytes());
            }
        } else {
            block[..2].copy_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&block);
    }
    bytes
}

fn stack(
    dtype: GgufDType,
    shape: Vec<usize>,
    rng: &mut Rng,
) -> Result<(GgufPackedWeight, Vec<u8>)> {
    let count = shape.iter().product::<usize>() / dtype.block_size().unwrap();
    let bytes = blocks(dtype, count, rng);
    Ok((GgufPackedWeight::new(dtype, shape, bytes.clone())?, bytes))
}

// A GGUF holding each `(name, weight, bytes)` plus a one-block IQ4_NL marker, so the tensors load packed.
fn archive_of(
    tensors: &[(&str, &GgufPackedWeight, &[u8])],
) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let marker_bytes = vec![0u8; GgufDType::IQ4_NL.type_size().unwrap()];
    let marker = GgufPackedWeight::new(
        GgufDType::IQ4_NL,
        vec![1, GgufDType::IQ4_NL.block_size().unwrap()],
        marker_bytes.clone(),
    )?;
    let tensors = tensors
        .iter()
        .copied()
        .chain([("fixture.iq.weight", &marker, marker_bytes.as_slice())])
        .collect::<Vec<_>>();
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    let mut offset = 0u64;
    for (name, weight, bytes) in &tensors {
        raw.extend_from_slice(&(name.len() as u64).to_le_bytes());
        raw.extend_from_slice(name.as_bytes());
        raw.extend_from_slice(&(weight.shape().len() as u32).to_le_bytes());
        for &dim in weight.shape().iter().rev() {
            raw.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        raw.extend_from_slice(&weight.dtype().raw().to_le_bytes());
        raw.extend_from_slice(&offset.to_le_bytes());
        offset += (bytes.len().div_ceil(ALIGNMENT) * ALIGNMENT) as u64;
    }
    raw.resize(raw.len().div_ceil(ALIGNMENT) * ALIGNMENT, 0);
    for (_, _, bytes) in &tensors {
        raw.extend_from_slice(bytes);
        raw.resize(raw.len().div_ceil(ALIGNMENT) * ALIGNMENT, 0);
    }
    let mut file = NamedTempFile::new()?;
    file.write_all(&raw)?;
    file.flush()?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    Ok((file, archive))
}

fn source(archive: &Arc<GgufArchive>) -> Result<GgufWeightSource> {
    let bindings = GgufBindingMap::new()
        .with_binding("gate.weight", GgufTensorBinding::tensor(GATE))
        .with_binding("up.weight", GgufTensorBinding::tensor(UP))
        .with_binding("down.weight", GgufTensorBinding::tensor(DOWN));
    Ok(
        GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
            .with_v100_iq_policy(GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)),
    )
}

fn expert_archive(
    experts: usize,
    inter: usize,
    types: (GgufDType, GgufDType),
    rng: &mut Rng,
) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
    let (gate, gate_bytes) = stack(types.0, vec![experts, inter, HIDDEN], rng)?;
    let (up, up_bytes) = stack(types.0, vec![experts, inter, HIDDEN], rng)?;
    let (down, down_bytes) = stack(types.1, vec![experts, HIDDEN, inter], rng)?;
    archive_of(&[
        (GATE, &gate, &gate_bytes),
        (UP, &up, &up_bytes),
        (DOWN, &down, &down_bytes),
    ])
}

struct Layers {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

// The routed experts as a tensor-parallel rank holds them: `width` rows of gate and up, the same columns of down.
fn load(
    source: &GgufWeightSource,
    device: &Device,
    cut: Option<(usize, usize)>,
    residency: GgufExpertResidency,
) -> Result<Layers> {
    let shard = |dim: usize| match cut {
        Some((offset, len)) => Shard::Offset { dim, offset, len },
        None => Shard::Offset {
            dim,
            offset: 0,
            len: INTER,
        },
    };
    let layer = |key: &str, dim: usize| {
        source
            .load_linear_resident(key, device, shard(dim), residency)
            .map(|layer| layer.expect("bound weight"))
    };
    Ok(Layers {
        gate: layer("gate", 1)?,
        up: layer("up", 1)?,
        down: layer("down", 2)?,
    })
}

fn routes(tokens: usize, rng: &mut Rng, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
    let x = Tensor::from_vec(
        (0..tokens * HIDDEN)
            .map(|_| f16::from_f32((rng.unit() - 0.5) * 4.0))
            .collect::<Vec<_>>(),
        (tokens, HIDDEN),
        device,
    )?;
    let mut ids = Vec::with_capacity(tokens * TOPK);
    for _ in 0..tokens {
        let mut pool: Vec<u32> = (0..EXPERTS as u32).collect();
        for k in 0..TOPK {
            let pick = k + (rng.next() % (EXPERTS - k) as u64) as usize;
            pool.swap(k, pick);
            ids.push(pool[k]);
        }
    }
    let weights = (0..tokens * TOPK)
        .map(|_| 0.05 + 1.45 * rng.unit())
        .collect::<Vec<f32>>();
    Ok((
        x,
        Tensor::from_vec(ids, (tokens, TOPK), device)?,
        Tensor::from_vec(weights, (tokens, TOPK), device)?,
    ))
}

fn bits32(tensor: &Tensor) -> Result<Vec<u32>> {
    Ok(tensor
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn bits16(tensor: &Tensor) -> Result<Vec<u16>> {
    Ok(tensor
        .flatten_all()?
        .to_vec1::<f16>()?
        .into_iter()
        .map(f16::to_bits)
        .collect())
}

fn assert_decode_snapshot_eq(label: &str, expected: &[Tensor], actual: &[Tensor]) -> Result<()> {
    assert_eq!(expected.len(), DMA_SNAPSHOT_TENSORS, "{label}");
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(expected.dtype(), actual.dtype(), "{label} tensor={index}");
        assert_eq!(expected.dims(), actual.dims(), "{label} tensor={index}");
        let count = u32::try_from(expected.elem_count()).expect("fixture snapshot fits a u32 sum");
        let equal = expected
            .eq(actual)?
            .to_dtype(DType::U32)?
            .sum_all()?
            .to_scalar::<u32>()?;
        assert_eq!(
            equal, count,
            "{label}: decode metadata or bank tensor {index} changed"
        );
    }
    Ok(())
}

// Outputs that are all zero or all non-finite would make any comparison empty.
fn assert_informative(label: &str, bits: &[u32]) {
    let useful = bits
        .iter()
        .filter(|&&b| f32::from_bits(b).is_finite() && b << 1 != 0)
        .count();
    assert!(
        useful > bits.len() / 2,
        "{label}: only {useful} useful values"
    );
}

// Shared-memory resident bytes of this process, where the driver's pinned allocations count (VmPin and VmLck stay 0).
fn rss_shmem_kib() -> Option<usize> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("RssShmem:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

// Bytes of the three planes `load` pins for `cut`, as the source sizes them.
fn pinned_bytes(source: &GgufWeightSource, cut: Option<(usize, usize)>) -> Result<usize> {
    let (offset, len) = cut.unwrap_or((0, INTER));
    let mut total = 0;
    for (key, dim) in [("gate", 1), ("up", 1), ("down", 2)] {
        let shard = Shard::Offset { dim, offset, len };
        total += source
            .pinned_plane_bytes(key, shard)?
            .expect("the source sizes its expert planes");
    }
    Ok(total)
}

fn compare(
    label: &str,
    device: &Layers,
    other: &Layers,
    dev: &Device,
    rng: &mut Rng,
) -> Result<()> {
    for tokens in DECODE_TOKENS.into_iter().chain([PREFILL_TOKENS]) {
        let (x, ids, weights) = routes(tokens, rng, dev)?;
        let call = |layers: &Layers| {
            v100_dsv41_moe_forward(
                layers.gate.as_ref(),
                layers.up.as_ref(),
                layers.down.as_ref(),
                &x,
                &ids,
                &weights,
                None,
            )
        };
        let expected = bits32(&call(device)?.expect("the device stacks take the call"))?;
        assert_informative(&format!("{label} moe tokens={tokens}"), &expected);
        let actual = bits32(&call(other)?.expect("the stacks take the call"))?;
        assert!(
            expected == actual,
            "{label}: moe forward differs for {tokens} tokens"
        );
        let input = x.reshape((tokens, 1, HIDDEN))?;
        for (name, a, b) in [
            ("gate", &device.gate, &other.gate),
            ("up", &device.up, &other.up),
        ] {
            let (a, b) = (
                bits16(&a.gather_forward(&input, &ids)?)?,
                bits16(&b.gather_forward(&input, &ids)?)?,
            );
            assert!(a == b, "{label}: {name} gather differs for {tokens} tokens");
        }
    }
    Ok(())
}

#[test]
fn host_pinned_expert_stacks_give_the_device_stacks_bits() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (gate_type, down_type) in [
        (GgufDType::IQ2_XXS, GgufDType::IQ2_XXS),
        (GgufDType::IQ2_XS, GgufDType::IQ1_M),
        (GgufDType::IQ1_M, GgufDType::IQ2_XS),
    ] {
        let (gate, gate_bytes) = stack(gate_type, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (up, up_bytes) = stack(gate_type, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (down, down_bytes) = stack(down_type, vec![EXPERTS, HIDDEN, INTER], &mut rng)?;
        let (_file, archive) = archive_of(&[
            (GATE, &gate, &gate_bytes),
            (UP, &up, &up_bytes),
            (DOWN, &down, &down_bytes),
        ])?;
        let source = source(&archive)?;
        for cut in [None, Some((CUT_OFFSET, CUT_LEN))] {
            let label = format!("{} + {} cut {cut:?}", gate_type.name(), down_type.name());
            let device = load(&source, &dev, cut, GgufExpertResidency::Device)?;
            let expected_kib = pinned_bytes(&source, cut)? / KIB;
            let before = rss_shmem_kib();
            let host = load(&source, &dev, cut, GgufExpertResidency::HostPinned)?;
            let loaded = rss_shmem_kib();
            let only = load(&source, &dev, cut, GgufExpertResidency::DeviceOnly)?;
            compare(&format!("{label} host"), &device, &host, &dev, &mut rng)?;
            compare(
                &format!("{label} device-only"),
                &device,
                &only,
                &dev,
                &mut rng,
            )?;
            for (name, layers) in [("host", &host), ("device-only", &only)] {
                assert!(
                    layers.gate.dequantize_w().is_err(),
                    "{label}: a {name} stack kept a host copy"
                );
            }
            drop(host);
            if let (Some(before), Some(loaded), Some(after)) = (before, loaded, rss_shmem_kib()) {
                assert!(
                    loaded >= before + expected_kib / 2,
                    "{label}: {before} KiB resident before the host planes, {loaded} KiB with them ({expected_kib} KiB expected)"
                );
                assert!(
                    after + expected_kib / 2 <= loaded,
                    "{label}: {loaded} KiB resident with the host planes, {after} KiB after dropping them"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn plane_bytes_and_residency_rules_follow_the_shard() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let (gate, gate_bytes) = stack(GgufDType::IQ2_XXS, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
    let (down, down_bytes) = stack(GgufDType::IQ1_M, vec![EXPERTS, HIDDEN, INTER], &mut rng)?;
    let dense = stack(GgufDType::IQ2_XS, vec![INTER, HIDDEN], &mut rng)?;
    let (_file, archive) = archive_of(&[
        (GATE, &gate, &gate_bytes),
        (DOWN, &down, &down_bytes),
        ("blk.0.dense.weight", &dense.0, &dense.1),
    ])?;
    let bindings = GgufBindingMap::new()
        .with_binding("gate.weight", GgufTensorBinding::tensor(GATE))
        .with_binding("down.weight", GgufTensorBinding::tensor(DOWN))
        .with_binding(
            "dense.weight",
            GgufTensorBinding::tensor("blk.0.dense.weight"),
        );
    let source = GgufWeightSource::new(archive, &bindings, DType::F16)?
        .with_v100_iq_policy(GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll));
    let rows = |len: usize| EXPERTS * len;
    let gate_row = HIDDEN / 256 * GgufDType::IQ2_XXS.type_size().unwrap();
    let down_row = CUT_LEN / 256 * GgufDType::IQ1_M.type_size().unwrap();
    let gate_cut = Shard::Offset {
        dim: 1,
        offset: CUT_OFFSET,
        len: CUT_LEN,
    };
    let down_cut = Shard::Offset {
        dim: 2,
        offset: CUT_OFFSET,
        len: CUT_LEN,
    };
    assert_eq!(
        source.pinned_plane_bytes("gate", gate_cut)?,
        Some(rows(CUT_LEN).div_ceil(32) * 32 * gate_row)
    );
    assert_eq!(
        source.pinned_plane_bytes("down", down_cut)?,
        Some(rows(HIDDEN).div_ceil(32) * 32 * down_row)
    );
    assert_eq!(source.pinned_plane_bytes("missing", gate_cut)?, None);

    let whole = Shard::Simple {
        dim: 0,
        rank: 0,
        world_size: 1,
    };
    assert!(source
        .load_linear_resident("dense", &dev, whole, GgufExpertResidency::HostPinned)
        .is_err());
    assert!(source
        .load_linear_resident("dense", &dev, whole, GgufExpertResidency::Device)?
        .is_some());
    assert!(source
        .load_linear_resident(
            "gate",
            &Device::Cpu,
            gate_cut,
            GgufExpertResidency::HostPinned
        )
        .is_err());
    Ok(())
}

#[test]
fn staged_slots_preserve_mapped_results_through_hits_and_eviction() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0x1357_9bdf_2468_ace0);
    for (gate_type, down_type) in [
        (GgufDType::IQ2_XXS, GgufDType::IQ2_XXS),
        (GgufDType::IQ2_XS, GgufDType::IQ1_M),
        (GgufDType::IQ1_M, GgufDType::IQ2_XS),
    ] {
        let (gate, gate_bytes) = stack(gate_type, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (up, up_bytes) = stack(gate_type, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (down, down_bytes) = stack(down_type, vec![EXPERTS, HIDDEN, INTER], &mut rng)?;
        let (_file, archive) = archive_of(&[
            (GATE, &gate, &gate_bytes),
            (UP, &up, &up_bytes),
            (DOWN, &down, &down_bytes),
        ])?;
        let source = source(&archive)?;
        let host = load(
            &source,
            &dev,
            Some((CUT_OFFSET, CUT_LEN)),
            GgufExpertResidency::HostPinned,
        )?;
        let cache = mistralrs_quant::V100Dsv41StagedExperts::prepare(
            host.gate.as_ref(),
            host.up.as_ref(),
            host.down.as_ref(),
            std::num::NonZeroUsize::new(TOPK).unwrap(),
        )?
        .expect("supported host geometry");
        for tokens in (1..=8).chain(TILED_DECODE_TOKENS) {
            let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
            let shared = x.affine(0.125, 0.0)?;
            for begin in [0, TOPK, 2, 1] {
                let ids = Tensor::from_vec(
                    (0..tokens * TOPK)
                        .map(|i| ((begin + i % TOPK) % EXPERTS) as u32)
                        .collect::<Vec<_>>(),
                    (tokens, TOPK),
                    &dev,
                )?;
                let expected = bits32(
                    &v100_dsv41_moe_forward(
                        host.gate.as_ref(),
                        host.up.as_ref(),
                        host.down.as_ref(),
                        &x,
                        &ids,
                        &weights,
                        Some(&shared),
                    )?
                    .unwrap(),
                )?;
                assert_informative("staged mapped oracle", &expected);
                for repeat in 0..2 {
                    let before = cache.stats()?;
                    let actual = cache
                        .forward(&x, &ids, &weights, Some(&shared))?
                        .expect("the routes fit");
                    assert_eq!(
                        expected,
                        bits32(&actual)?,
                        "{gate_type:?}/{down_type:?} rows={tokens} set={begin} repeat={repeat}"
                    );
                    if repeat == 1 {
                        assert_eq!(before.fills, cache.stats()?.fills);
                    }
                }
            }
        }
        let (x, _, weights) = routes(2, &mut rng, &dev)?;
        let ids = Tensor::from_vec((0..EXPERTS as u32).collect::<Vec<_>>(), (2, TOPK), &dev)?;
        let before = cache.stats()?;
        assert!(cache.forward(&x, &ids, &weights, None)?.is_none());
        assert_eq!(before.fills, cache.stats()?.fills);
        assert_eq!(before.routes, cache.stats()?.routes);
        let duplicates = Tensor::from_vec(vec![7u32; 2 * TOPK], (2, TOPK), &dev)?;
        let expected = bits32(
            &v100_dsv41_moe_forward(
                host.gate.as_ref(),
                host.up.as_ref(),
                host.down.as_ref(),
                &x,
                &duplicates,
                &weights,
                None,
            )?
            .unwrap(),
        )?;
        drop(host);
        let actual = cache.forward(&x, &duplicates, &weights, None)?.unwrap();
        assert_eq!(expected, bits32(&actual)?);
        println!("STAGED {gate_type:?}/{down_type:?}: {:?}", cache.stats()?);
    }
    Ok(())
}

#[test]
fn compact_expert_workspace_preserves_wide_prefill_bits() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0xa409_3822_299f_31d0);
    let (gate, gate_bytes) = stack(GgufDType::IQ2_XXS, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
    let (up, up_bytes) = stack(GgufDType::IQ2_XXS, vec![EXPERTS, INTER, HIDDEN], &mut rng)?;
    let (down, down_bytes) = stack(GgufDType::IQ1_M, vec![EXPERTS, HIDDEN, INTER], &mut rng)?;
    let (_file, archive) = archive_of(&[
        (GATE, &gate, &gate_bytes),
        (UP, &up, &up_bytes),
        (DOWN, &down, &down_bytes),
    ])?;
    let standard = source(&archive)?;
    let compact = source(&archive)?.with_v100_iq_policy(
        GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll).with_compact_memory(true),
    );
    let resident = load(
        &standard,
        &dev,
        Some((CUT_OFFSET, CUT_LEN)),
        GgufExpertResidency::DeviceOnly,
    )?;
    let compact = load(
        &compact,
        &dev,
        Some((CUT_OFFSET, CUT_LEN)),
        GgufExpertResidency::DeviceOnly,
    )?;
    compare("compact workspace", &resident, &compact, &dev, &mut rng)?;
    Ok(())
}

#[test]
fn device_slots_preserve_routes_and_captured_eviction() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::{V100Dsv41StagedExperts, V100GgufCaptureScope};
    const DEVICE_EXPERTS: usize = 64;
    const DEVICE_SLOTS: usize = 48;
    const ROUTE_OFFSETS: [usize; 4] = [0, 32, 55, 15];
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0xd131_0ba6_98df_b5ac);
    for (gate_type, down_type) in [
        (GgufDType::IQ2_XXS, GgufDType::IQ2_XXS),
        (GgufDType::IQ2_XS, GgufDType::IQ1_M),
        (GgufDType::IQ1_M, GgufDType::IQ2_XS),
    ] {
        let (gate, gate_bytes) = stack(gate_type, vec![DEVICE_EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (up, up_bytes) = stack(gate_type, vec![DEVICE_EXPERTS, INTER, HIDDEN], &mut rng)?;
        let (down, down_bytes) = stack(down_type, vec![DEVICE_EXPERTS, HIDDEN, INTER], &mut rng)?;
        let (_file, archive) = archive_of(&[
            (GATE, &gate, &gate_bytes),
            (UP, &up, &up_bytes),
            (DOWN, &down, &down_bytes),
        ])?;
        let source = source(&archive)?;
        let host = load(
            &source,
            &dev,
            Some((CUT_OFFSET, CUT_LEN)),
            GgufExpertResidency::HostPinned,
        )?;
        let cache = V100Dsv41StagedExperts::prepare_device(
            host.gate.as_ref(),
            host.up.as_ref(),
            host.down.as_ref(),
            std::num::NonZeroUsize::new(DEVICE_SLOTS).unwrap(),
        )?
        .expect("supported device cache");
        assert!(cache.is_device());
        for tokens in (1..=8).chain(TILED_DECODE_TOKENS) {
            let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
            let shared = x.affine(0.125, 0.0)?;
            for begin in ROUTE_OFFSETS {
                let ids = Tensor::from_vec(
                    (0..tokens * TOPK)
                        .map(|i| ((begin + i) % DEVICE_EXPERTS) as u32)
                        .collect::<Vec<_>>(),
                    (tokens, TOPK),
                    &dev,
                )?;
                let expected = bits32(
                    &v100_dsv41_moe_forward(
                        host.gate.as_ref(),
                        host.up.as_ref(),
                        host.down.as_ref(),
                        &x,
                        &ids,
                        &weights,
                        Some(&shared),
                    )?
                    .unwrap(),
                )?;
                assert_informative("device cache oracle", &expected);
                for repeat in 0..2 {
                    let before = cache.stats()?;
                    let actual = cache.forward(&x, &ids, &weights, Some(&shared))?.unwrap();
                    assert_eq!(
                        expected,
                        bits32(&actual)?,
                        "{gate_type:?}/{down_type:?} T={tokens} offset={begin} repeat={repeat}"
                    );
                    let after = cache.stats()?;
                    assert_eq!(after.routes - before.routes, (tokens * TOPK) as u64);
                    if repeat == 1 && tokens * TOPK <= DEVICE_SLOTS {
                        assert_eq!(before.fills, after.fills);
                    }
                }
            }
        }
        let prepare = || {
            V100Dsv41StagedExperts::prepare_device(
                host.gate.as_ref(),
                host.up.as_ref(),
                host.down.as_ref(),
                std::num::NonZeroUsize::new(DEVICE_SLOTS).unwrap(),
            )
            .map(|cache| cache.expect("supported device cache"))
        };
        let outer = prepare()?;
        let narrow = prepare()?;
        for (index, tokens) in DEVICE_OUTER_TOKENS.into_iter().enumerate() {
            let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
            let shared = x.affine(0.125, 0.0)?;
            let shared = (index % 2 == 0).then_some(&shared);
            let begin = ROUTE_OFFSETS[index % ROUTE_OFFSETS.len()];
            let ids = Tensor::from_vec(
                (0..tokens * TOPK)
                    .map(|i| ((begin + i) % DEVICE_EXPERTS) as u32)
                    .collect::<Vec<_>>(),
                (tokens, TOPK),
                &dev,
            )?;
            for repeat in 0..2 {
                let before = outer.stats()?;
                let actual = outer.forward(&x, &ids, &weights, shared)?.unwrap();
                let mut parts = Vec::new();
                for start in (0..tokens).step_by(DEVICE_DECODE_ROWS) {
                    let rows = DEVICE_DECODE_ROWS.min(tokens - start);
                    let shared_rows = shared.map(|s| s.narrow(0, start, rows)).transpose()?;
                    parts.push(
                        narrow
                            .forward(
                                &x.narrow(0, start, rows)?,
                                &ids.narrow(0, start, rows)?,
                                &weights.narrow(0, start, rows)?,
                                shared_rows.as_ref(),
                            )?
                            .unwrap(),
                    );
                }
                let expected = bits32(&Tensor::cat(&parts, 0)?)?;
                assert_informative("device outer chunk oracle", &expected);
                assert_eq!(
                    bits32(&actual)?,
                    expected,
                    "{gate_type:?}/{down_type:?} T={tokens} repeat={repeat}"
                );
                let (after, oracle) = (outer.stats()?, narrow.stats()?);
                assert_eq!(after.routes - before.routes, (tokens * TOPK) as u64);
                assert_eq!(
                    (after.routes, after.fills, after.bytes),
                    (oracle.routes, oracle.fills, oracle.bytes),
                    "device outer cache counters T={tokens} repeat={repeat}"
                );
            }
        }
        drop((outer, narrow));
        let (x, _, weights) = routes(1, &mut rng, &dev)?;
        let ids = Tensor::from_vec(vec![0u32; TOPK], (1, TOPK), &dev)?;
        cache.forward(&x, &ids, &weights, None)?.unwrap();
        dev.synchronize()?;
        let stream = dev.as_cuda_device()?.cuda_stream();
        let scope = V100GgufCaptureScope::new(&stream)?;
        let _metadata = dev.as_cuda_device()?.enable_cuda_graph_htod_cache();
        unsafe { stream.context().disable_event_tracking() };
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(Error::wrap)?;
        let output = cache.forward(&x, &ids, &weights, None);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        unsafe { stream.context().enable_event_tracking() };
        let output = output?.unwrap();
        let graph = graph.map_err(Error::wrap)?.unwrap();
        let resources = V100GgufCaptureScope::take_resources(&stream);
        drop(scope);
        let mut oracles = Vec::new();
        for begin in ROUTE_OFFSETS {
            let next = Tensor::from_vec(
                (0..TOPK)
                    .map(|i| ((begin + i) % DEVICE_EXPERTS) as u32)
                    .collect::<Vec<_>>(),
                (1, TOPK),
                &dev,
            )?;
            let expected = bits32(
                &v100_dsv41_moe_forward(
                    host.gate.as_ref(),
                    host.up.as_ref(),
                    host.down.as_ref(),
                    &x,
                    &next,
                    &weights,
                    None,
                )?
                .unwrap(),
            )?;
            oracles.push((next, expected));
        }
        drop(host);
        drop(cache);
        for (next, expected) in oracles {
            ids.slice_set(&next, 0, 0)?;
            graph.launch().map_err(Error::wrap)?;
            assert_eq!(
                expected,
                bits32(&output)?,
                "captured cache outlives source {gate_type:?}/{down_type:?}"
            );
        }
        stream.synchronize().map_err(Error::wrap)?;
        drop(graph);
        drop(resources);
    }
    Ok(())
}

#[test]
#[ignore = "run alone with MISTRALRS_V100_DSV41_GROUPED_PREFILL=1"]
fn grouped_device_prefill_preserves_wide_bits_and_avoids_cache_scan_thrashing() -> Result<()> {
    use mistralrs_quant::{GgufExpertCopy, V100Dsv41StagedExperts};
    const GROUPED_ENV: &str = "MISTRALRS_V100_DSV41_GROUPED_PREFILL";
    const CONFIGURATIONS: [(usize, usize, usize); 2] = [(64, 48, CUT_LEN), (384, 304, CUT_OFFSET)];
    const TOKEN_COUNTS: [usize; 3] = [65, 128, 513];
    const EXPERT_BATCH: usize = 16;
    const REPEATS: usize = 2;
    assert_eq!(std::env::var(GROUPED_ENV).as_deref(), Ok("1"));
    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(0x57ac_8d1b_3f90_e642);
    for (experts, slots, inter) in CONFIGURATIONS {
        for (gate_type, down_type) in [
            (GgufDType::IQ2_XXS, GgufDType::IQ2_XXS),
            (GgufDType::IQ2_XS, GgufDType::IQ1_M),
            (GgufDType::IQ1_M, GgufDType::IQ2_XS),
        ] {
            let (_file, archive) =
                expert_archive(experts, inter, (gate_type, down_type), &mut rng)?;
            for copy in [GgufExpertCopy::I8, GgufExpertCopy::F16] {
                let source = source(&archive)?.with_v100_iq_policy(
                    GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
                        .with_compact_memory(true)
                        .with_routed_tile_from(1)
                        .with_routed_f16_from(1)
                        .with_expert_copy(copy),
                );
                let host = load(
                    &source,
                    &dev,
                    Some((0, inter)),
                    GgufExpertResidency::HostPinned,
                )?;
                let cache = V100Dsv41StagedExperts::prepare_device(
                    host.gate.as_ref(),
                    host.up.as_ref(),
                    host.down.as_ref(),
                    std::num::NonZeroUsize::new(slots).unwrap(),
                )?
                .unwrap();
                let fill_bytes = pinned_bytes(&source, Some((0, inter)))? / experts;
                for (phase, tokens) in TOKEN_COUNTS.into_iter().enumerate() {
                    let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
                    let x = x.affine(4.0, 0.0)?;
                    let shared = x.affine(0.125, 0.0)?;
                    let shared = (phase % 2 == 0).then_some(&shared);
                    let ids = Tensor::from_vec(
                        (0..tokens * TOPK)
                            .map(|i| ((i * 37 + phase) % experts) as u32)
                            .collect::<Vec<_>>(),
                        (tokens, TOPK),
                        &dev,
                    )?;
                    let expected = bits32(
                        &v100_dsv41_moe_forward(
                            host.gate.as_ref(),
                            host.up.as_ref(),
                            host.down.as_ref(),
                            &x,
                            &ids,
                            &weights,
                            shared,
                        )?
                        .unwrap(),
                    )?;
                    assert_informative("grouped prefill wide oracle", &expected);
                    for repeat in 0..REPEATS {
                        let before = cache.stats()?;
                        let actual = cache.forward(&x, &ids, &weights, shared)?.unwrap();
                        assert_eq!(bits32(&actual)?, expected,
                            "grouped {gate_type:?}/{down_type:?} {copy:?} E={experts} T={tokens} repeat={repeat}");
                        let after = cache.stats()?;
                        assert_eq!(after.routes - before.routes, (tokens * TOPK) as u64);
                        assert_eq!(after.grouped_calls - before.grouped_calls, 1);
                        assert_eq!(
                            after.grouped_batches - before.grouped_batches,
                            experts.div_ceil(EXPERT_BATCH) as u64
                        );
                        assert_eq!(after.fills - before.fills, (experts - slots) as u64);
                        assert_eq!(
                            after.bytes - before.bytes,
                            (experts - slots) as u64 * fill_bytes as u64
                        );
                    }
                }
                let (x, _, weights) = routes(65, &mut rng, &dev)?;
                let ids = Tensor::from_vec(vec![0u32; 65 * TOPK], (65, TOPK), &dev)?;
                for repeat in 0..REPEATS {
                    let before = cache.stats()?;
                    let actual = cache.forward(&x, &ids, &weights, None)?.unwrap();
                    let expected = v100_dsv41_moe_forward(
                        host.gate.as_ref(),
                        host.up.as_ref(),
                        host.down.as_ref(),
                        &x,
                        &ids,
                        &weights,
                        None,
                    )?
                    .unwrap();
                    assert_eq!(bits32(&actual)?, bits32(&expected)?);
                    let after = cache.stats()?;
                    assert_eq!(after.routes - before.routes, (65 * TOPK) as u64);
                    assert_eq!(after.grouped_batches - before.grouped_batches, 1);
                    if repeat > 0 {
                        assert_eq!(after.fills, before.fills);
                    }
                }
                let (x, ids, weights) = routes(1, &mut rng, &dev)?;
                let before = cache.stats()?;
                cache.forward(&x, &ids, &weights, None)?.unwrap();
                let after = cache.stats()?;
                assert_eq!(after.grouped_calls, before.grouped_calls);
                assert_eq!(after.routes - before.routes, TOPK as u64);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "run this fixture alone with MISTRALRS_V100_DSV41_GROUPED_PREFILL=1 and --test-threads=1"]
fn dma_prefill_preserves_grouped_bits_and_live_decode_cache() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::{GgufExpertCopy, V100Dsv41StagedExperts, V100GgufCaptureScope};
    use std::{collections::BTreeSet, ffi::OsString, num::NonZeroUsize};

    struct RestoreEnvironment {
        dma: Option<OsString>,
        register_base: Option<OsString>,
    }
    impl Drop for RestoreEnvironment {
        fn drop(&mut self) {
            for (key, value) in [
                (DMA_PREFILL_ENV, &self.dma),
                (HOST_REGISTER_BASE_ENV, &self.register_base),
            ] {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
    assert_eq!(
        std::env::var("MISTRALRS_V100_DSV41_GROUPED_PREFILL").as_deref(),
        Ok("1")
    );
    let _restore = RestoreEnvironment {
        dma: std::env::var_os(DMA_PREFILL_ENV),
        register_base: std::env::var_os(HOST_REGISTER_BASE_ENV),
    };
    let register_base = _restore
        .register_base
        .as_ref()
        .is_some_and(|value| value == "1");
    let dev = Device::new_cuda(0)?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    let mut rng = Rng(0x4b83_7a16_d952_0ce1);
    for slots in DMA_SLOT_COUNTS {
        for (gate_type, down_type) in DMA_TYPES {
            let (_file, archive) =
                expert_archive(DMA_EXPERTS, CUT_OFFSET, (gate_type, down_type), &mut rng)?;
            for copy in [GgufExpertCopy::I8, GgufExpertCopy::F16] {
                let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
                    .with_compact_memory(true)
                    .with_routed_tile_from(1)
                    .with_routed_f16_from(1)
                    .with_expert_copy(copy);
                std::env::remove_var(HOST_REGISTER_BASE_ENV);
                let legacy_source = source(&archive)?.with_v100_iq_policy(policy.clone());
                let host = load(
                    &legacy_source,
                    &dev,
                    Some((0, CUT_OFFSET)),
                    GgufExpertResidency::HostPinned,
                )?;
                let dma_host = if register_base {
                    std::env::set_var(HOST_REGISTER_BASE_ENV, "1");
                    let registered_source = source(&archive)?.with_v100_iq_policy(policy);
                    load(
                        &registered_source,
                        &dev,
                        Some((0, CUT_OFFSET)),
                        GgufExpertResidency::HostPinned,
                    )?
                } else {
                    Layers {
                        gate: host.gate.clone(),
                        up: host.up.clone(),
                        down: host.down.clone(),
                    }
                };
                let prepare = |host: &Layers, dma| {
                    std::env::set_var(DMA_PREFILL_ENV, if dma { "1" } else { "0" });
                    V100Dsv41StagedExperts::prepare_device(
                        host.gate.as_ref(),
                        host.up.as_ref(),
                        host.down.as_ref(),
                        NonZeroUsize::new(slots).unwrap(),
                    )
                    .map(|cache| cache.expect("supported device cache"))
                };
                let old_grouped = prepare(&host, false)?;
                let dma = prepare(&dma_host, true)?;
                drop(dma_host);
                let decode_control = prepare(&host, false)?;
                let single_fence = std::env::var_os(DMA_SINGLE_FENCE_ENV).is_some_and(|v| v == "1");
                let hot_alias = std::env::var_os(DMA_HOT_ALIAS_ENV).is_some_and(|v| v == "1");
                let label = format!(
                    "DMA {gate_type:?}/{down_type:?} {copy:?} slots={slots} single_fence={single_fence} registered_base={register_base}"
                );
                for begin in [
                    slots - TOPK,
                    DMA_EXPERTS - DEVICE_DECODE_ROWS * TOPK,
                    DMA_SMALL_EXPERTS,
                ] {
                    let (x, _, weights) = routes(DEVICE_DECODE_ROWS, &mut rng, &dev)?;
                    let ids = Tensor::from_vec(
                        (0..DEVICE_DECODE_ROWS * TOPK)
                            .map(|i| ((begin + i) % DMA_EXPERTS) as u32)
                            .collect::<Vec<_>>(),
                        (DEVICE_DECODE_ROWS, TOPK),
                        &dev,
                    )?;
                    let expected =
                        bits32(&old_grouped.forward(&x, &ids, &weights, None)?.unwrap())?;
                    assert_eq!(
                        bits32(&dma.forward(&x, &ids, &weights, None)?.unwrap())?,
                        expected,
                        "{label} warm DMA"
                    );
                    assert_eq!(
                        bits32(&decode_control.forward(&x, &ids, &weights, None)?.unwrap())?,
                        expected,
                        "{label} warm control"
                    );
                }
                assert!(
                    dma.stats()?.fills > 0,
                    "{label}: warmup must exercise native evictions"
                );
                let (decode_x, _, decode_weights) = routes(DECODE_TOKENS[0], &mut rng, &dev)?;
                let decode_ids = Tensor::zeros((DECODE_TOKENS[0], TOPK), DType::U32, &dev)?;
                for cache in [&old_grouped, &dma, &decode_control] {
                    cache
                        .forward(&decode_x, &decode_ids, &decode_weights, None)?
                        .unwrap();
                }
                dev.synchronize()?;
                let capture = |cache: &V100Dsv41StagedExperts| -> Result<_> {
                    let scope = V100GgufCaptureScope::new(&stream)?;
                    let _metadata = dev.as_cuda_device()?.enable_cuda_graph_htod_cache();
                    unsafe { stream.context().disable_event_tracking() };
                    let begun = stream
                        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
                    if let Err(error) = begun {
                        unsafe { stream.context().enable_event_tracking() };
                        return Err(Error::wrap(error));
                    }
                    let output = cache.forward(&decode_x, &decode_ids, &decode_weights, None);
                    let graph = stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
                    unsafe { stream.context().enable_event_tracking() };
                    let output = output?.unwrap();
                    let graph = graph.map_err(Error::wrap)?.unwrap();
                    let resources = V100GgufCaptureScope::take_resources(&stream);
                    drop(scope);
                    Ok((graph, output, resources))
                };
                let (control_graph, control_out, control_resources) = capture(&decode_control)?;
                let (dma_graph, dma_out, dma_resources) = capture(&dma)?;
                assert_decode_snapshot_eq(
                    &label,
                    &decode_control.decode_cache_snapshot()?,
                    &dma.decode_cache_snapshot()?,
                )?;
                let expert_bytes =
                    pinned_bytes(&legacy_source, Some((0, CUT_OFFSET)))? / DMA_EXPERTS;
                let token_counts = DMA_TOKEN_COUNTS.into_iter().chain(std::iter::repeat_n(
                    HOT_ALIAS_TOKEN_COUNT,
                    if hot_alias { HOT_ALIAS_ROUTE_CASES } else { 0 },
                ));
                for (phase, tokens) in token_counts.enumerate() {
                    if phase == DMA_TOKEN_COUNTS.len() - 1
                        && !(slots == DMA_SLOT_COUNTS[0]
                            && (gate_type, down_type) == DMA_TYPES[0]
                            && copy == GgufExpertCopy::I8)
                    {
                        continue;
                    }
                    let selected = if phase % 2 == 0 {
                        DMA_EXPERTS - DMA_OMITTED_EXPERTS
                    } else {
                        DMA_SMALL_EXPERTS
                    };
                    let mut route_ids: Vec<_> = (0..tokens * TOPK)
                        .map(|i| {
                            (((i * DMA_ROUTE_STRIDE + phase) % selected
                                + phase * DMA_PHASE_ROTATION)
                                % DMA_EXPERTS) as u32
                        })
                        .collect::<Vec<_>>();
                    if phase >= DMA_TOKEN_COUNTS.len() {
                        let snapshot = dma.decode_cache_snapshot()?;
                        let residency = snapshot[0].to_vec1::<u32>()?;
                        let slot_expert = snapshot[1].to_vec1::<u32>()?;
                        let changed = slot_expert
                            .iter()
                            .enumerate()
                            .find(|&(slot, &expert)| expert as usize != slot)
                            .expect("native warmup permutes expert slots")
                            .0;
                        let chosen: BTreeSet<_> = HOT_ALIAS_WINDOW_SLOTS
                            .into_iter()
                            .chain([slots - 1, changed])
                            .collect();
                        let hot: Vec<_> = chosen
                            .iter()
                            .map(|&slot| {
                                let expert = slot_expert[slot];
                                assert_eq!(residency[expert as usize] as usize, slot);
                                expert
                            })
                            .collect();
                        let cold: Vec<_> = residency
                            .iter()
                            .enumerate()
                            .filter(|(_, &slot)| slot as usize >= slots)
                            .map(|(expert, _)| expert as u32)
                            .take(DMA_EXPERT_BATCH * HOT_ALIAS_ROUTE_CASES)
                            .collect();
                        assert!(!hot.is_empty() && cold.len() > DMA_EXPERT_BATCH * 2);
                        let selected = match phase - DMA_TOKEN_COUNTS.len() {
                            0 => hot,
                            1 => cold,
                            _ => hot.into_iter().chain(cold).collect(),
                        };
                        route_ids = (0..tokens * TOPK)
                            .map(|index| selected[index % selected.len()])
                            .collect();
                        drop(snapshot);
                    }
                    let unique: BTreeSet<_> = route_ids.iter().copied().collect();
                    let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
                    let x = x.affine(4.0, 0.0)?;
                    let shared = x.affine(0.125, 0.0)?;
                    let shared = (phase % 2 == 0).then_some(&shared);
                    let ids = Tensor::from_vec(route_ids, (tokens, TOPK), &dev)?;
                    let expected =
                        bits32(&old_grouped.forward(&x, &ids, &weights, shared)?.unwrap())?;
                    assert_informative("DMA old grouped oracle", &expected);
                    assert_eq!(
                        old_grouped.stats()?.dma_groups,
                        0,
                        "{label}: default transport changed"
                    );
                    let before = dma.stats()?;
                    let snapshot = dma.decode_cache_snapshot()?;
                    let residency = snapshot[0].to_vec1::<u32>()?;
                    let cold = unique
                        .iter()
                        .filter(|&&expert| residency[expert as usize] as usize >= slots)
                        .count();
                    if phase == 0 {
                        let cpu_weights = weights.to_device(&Device::Cpu)?;
                        let failed_prefill = dma
                            .forward(&x, &ids, &cpu_weights, shared)
                            .expect_err("CPU weights must reject GPU route indices after prefetch");
                        assert!(
                            failed_prefill
                                .to_string()
                                .contains("device mismatch in index-select"),
                            "{label}: unexpected early-return injection: {failed_prefill}"
                        );
                        let failed = dma.stats()?;
                        assert_eq!(
                            (
                                failed.routes,
                                failed.fills,
                                failed.bytes,
                                failed.grouped_calls,
                                failed.grouped_batches,
                                failed.dma_groups,
                                failed.dma_cold_experts,
                                failed.dma_h2d_bytes,
                                failed.dma_d2d_bytes
                            ),
                            (
                                before.routes,
                                before.fills,
                                before.bytes,
                                before.grouped_calls,
                                before.grouped_batches,
                                before.dma_groups,
                                before.dma_cold_experts,
                                before.dma_h2d_bytes,
                                before.dma_d2d_bytes
                            ),
                            "{label}: failed prefill must not commit counters"
                        );
                        assert_decode_snapshot_eq(
                            &format!("{label}: failed prefill cleanup"),
                            &snapshot,
                            &dma.decode_cache_snapshot()?,
                        )?;
                    }
                    let actual = dma.forward(&x, &ids, &weights, shared)?.unwrap();
                    assert_eq!(bits32(&actual)?, expected, "{label} T={tokens}");
                    let after = dma.stats()?;
                    assert_eq!(
                        (after.fills, after.bytes),
                        (before.fills, before.bytes),
                        "{label} native cache counters T={tokens}"
                    );
                    assert_eq!(after.routes - before.routes, (tokens * TOPK) as u64);
                    assert_eq!(
                        after.dma_groups - before.dma_groups,
                        if hot_alias {
                            cold.div_ceil(DMA_EXPERT_BATCH)
                        } else {
                            unique.len().div_ceil(DMA_EXPERT_BATCH)
                        } as u64
                    );
                    assert_eq!(
                        after.dma_cold_experts - before.dma_cold_experts,
                        cold as u64
                    );
                    assert_eq!(
                        after.dma_h2d_bytes - before.dma_h2d_bytes,
                        (cold * expert_bytes) as u64
                    );
                    assert_eq!(
                        after.dma_d2d_bytes - before.dma_d2d_bytes,
                        if hot_alias {
                            0
                        } else {
                            ((unique.len() - cold) * expert_bytes) as u64
                        }
                    );
                    if phase == 0 {
                        assert!(
                            cold > 0 && cold < unique.len(),
                            "{label}: exercise cold H2D and resident D2D"
                        );
                    }
                    assert_decode_snapshot_eq(
                        &format!("{label} prefill T={tokens}"),
                        &snapshot,
                        &dma.decode_cache_snapshot()?,
                    )?;
                    drop(snapshot);
                    let resident = (0..DMA_EXPERTS)
                        .filter(|&expert| (residency[expert] as usize) < slots)
                        .take(TOPK)
                        .map(|expert| expert as u32)
                        .collect::<Vec<_>>();
                    let missing = (0..DMA_EXPERTS)
                        .filter(|&expert| residency[expert] as usize >= slots)
                        .take(TOPK)
                        .map(|expert| expert as u32)
                        .collect::<Vec<_>>();
                    assert_eq!(resident.len(), TOPK);
                    assert_eq!(missing.len(), TOPK);
                    for next_ids in [&resident, &missing, &resident] {
                        let next = Tensor::from_slice(next_ids, (DECODE_TOKENS[0], TOPK), &dev)?;
                        decode_ids.slice_set(&next, 0, 0)?;
                        let expected = bits32(
                            &v100_dsv41_moe_forward(
                                host.gate.as_ref(),
                                host.up.as_ref(),
                                host.down.as_ref(),
                                &decode_x,
                                &decode_ids,
                                &decode_weights,
                                None,
                            )?
                            .unwrap(),
                        )?;
                        for replay in 0..DMA_GRAPH_REPLAYS {
                            let previous = dma.stats()?;
                            control_graph.launch().map_err(Error::wrap)?;
                            dma_graph.launch().map_err(Error::wrap)?;
                            assert_eq!(
                                bits32(&control_out)?,
                                expected,
                                "{label} decode control replay={replay}"
                            );
                            assert_eq!(
                                bits32(&dma_out)?,
                                expected,
                                "{label} live decode replay={replay}"
                            );
                            let (actual, control) = (dma.stats()?, decode_control.stats()?);
                            assert_eq!(
                                (actual.fills, actual.bytes),
                                (control.fills, control.bytes),
                                "{label} decode eviction counters"
                            );
                            assert_eq!(
                                (
                                    actual.dma_groups,
                                    actual.dma_cold_experts,
                                    actual.dma_h2d_bytes,
                                    actual.dma_d2d_bytes
                                ),
                                (
                                    after.dma_groups,
                                    after.dma_cold_experts,
                                    after.dma_h2d_bytes,
                                    after.dma_d2d_bytes
                                )
                            );
                            if replay > 0 {
                                assert_eq!(
                                    actual.fills, previous.fills,
                                    "{label} replayed decode must hit"
                                );
                            }
                        }
                    }
                    assert!(
                        dma.stats()?.fills > after.fills,
                        "{label}: post-prefill graph must evict"
                    );
                    assert_decode_snapshot_eq(
                        &format!("{label} post-prefill graph"),
                        &decode_control.decode_cache_snapshot()?,
                        &dma.decode_cache_snapshot()?,
                    )?;
                }
                println!("{label}: {:?}", dma.stats()?);
                stream.synchronize().map_err(Error::wrap)?;
                drop(control_graph);
                drop(dma_graph);
                drop((control_resources, dma_resources));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "isolates changing graph allocation shapes without model weights"]
fn graph_copy2d_repeated_shapes_preserve_live_allocations() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::{v100_retain_capture_tensors, V100GgufCaptureScope};
    const WIDTH: usize = 32768;
    const PART: usize = WIDTH / 4;
    const ROUNDS: usize = 4;
    let dev = Device::new_cuda(0)?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    let mut pool = std::ptr::null_mut();
    unsafe { sys::cuDeviceGetMemPool(&mut pool, stream.context().cu_device()) }
        .result()
        .map_err(Error::wrap)?;
    let mut original = 0u64;
    unsafe {
        sys::cuMemPoolGetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&mut original as *mut u64).cast(),
        )
    }
    .result()
    .map_err(Error::wrap)?;
    struct RestorePool {
        pool: sys::CUmemoryPool,
        threshold: u64,
    }
    impl Drop for RestorePool {
        fn drop(&mut self) {
            let _ = unsafe {
                sys::cuMemPoolSetAttribute(
                    self.pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    (&mut self.threshold as *mut u64).cast(),
                )
            };
        }
    }
    let _restore = RestorePool {
        pool,
        threshold: original,
    };
    for mut threshold in [0u64, u64::MAX] {
        unsafe {
            sys::cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold as *mut u64).cast(),
            )
        }
        .result()
        .map_err(Error::wrap)?;
        println!("copy2d release_threshold={threshold}");
        for round in 0..ROUNDS {
            for rows in 1..=8 {
                let _position = Tensor::from_vec((0..rows as i32).collect::<Vec<_>>(), rows, &dev)?;
                let parts = [
                    Tensor::ones((rows, PART), DType::F16, &dev)?,
                    Tensor::ones((rows, WIDTH - PART), DType::F16, &dev)?.affine(2.0, 0.0)?,
                ];
                let join = || -> Result<Tensor> {
                    let joined = unsafe { Tensor::empty((rows, WIDTH), DType::F16, &dev)? };
                    v100_retain_capture_tensors(parts.iter().chain([&joined]))?;
                    joined.slice_set(&parts[0], 1, 0)?;
                    joined.slice_set(&parts[1], 1, PART)?;
                    Ok(joined)
                };
                let expected = bits32(&join()?)?;
                dev.synchronize()?;
                let scope = V100GgufCaptureScope::new(&stream)?;
                unsafe { stream.context().disable_event_tracking() };
                stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                    .map_err(Error::wrap)?;
                let output = join();
                let graph = stream.end_capture(
                    sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                );
                unsafe { stream.context().enable_event_tracking() };
                let output = output?;
                let graph = graph.map_err(Error::wrap)?.unwrap();
                let resources = V100GgufCaptureScope::take_resources(&stream);
                drop(scope);
                for replay in 0..3 {
                    graph.launch().map_err(Error::wrap)?;
                    assert_eq!(
                        expected,
                        bits32(&output)?,
                        "round={round} rows={rows} replay={replay}"
                    );
                }
                dev.synchronize()?;
                drop(graph);
                drop(resources);
            }
        }
    }
    Ok(())
}

fn balanced_tp_output(
    ranks: &[mistralrs_quant::V100Dsv41BalancedStagedExperts],
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    shared: &Tensor,
) -> Result<Tensor> {
    let tickets = ranks
        .iter()
        .map(|rank| rank.gate_up(x, ids, weights))
        .collect::<Result<Vec<_>>>()?;
    let activations = tickets.iter().map(|t| t.activation()).collect::<Vec<_>>();
    let gathered = Tensor::cat(&activations, 2)?;
    let mut outputs = Vec::with_capacity(BALANCED_TP_WORLD);
    for (rank, ticket) in tickets.into_iter().enumerate() {
        let local = shared
            .narrow(
                1,
                rank * HIDDEN / BALANCED_TP_WORLD,
                HIDDEN / BALANCED_TP_WORLD,
            )?
            .contiguous()?;
        outputs.push(ticket.down(&gathered, Some(&local))?);
    }
    Tensor::cat(&outputs, 1)
}

fn balanced_tp_reference(
    full: &Layers,
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    shared: &Tensor,
) -> Result<Tensor> {
    use mistralrs_quant::{v100_dsv41_route_sum, v100_dsv41_swiglu_tail};
    if x.dim(0)? <= DEVICE_DECODE_ROWS {
        return Ok(v100_dsv41_moe_forward(
            full.gate.as_ref(),
            full.up.as_ref(),
            full.down.as_ref(),
            x,
            ids,
            weights,
            Some(shared),
        )?
        .expect("full TP1 decode"));
    }
    let input = x.reshape((x.dim(0)?, 1, HIDDEN))?;
    let gate = full.gate.gather_forward(&input, ids)?;
    let up = full.up.gather_forward(&input, ids)?;
    let act = v100_dsv41_swiglu_tail(&gate, &up, weights)?.expect("full TP1 SwiGLU");
    let down = full.down.gather_forward(&act, ids)?;
    Ok(v100_dsv41_route_sum(&down, Some(shared))?.expect("full TP1 route sum"))
}

#[test]
#[ignore = "checks balanced TP phases and graph replay against the same encoded full-K TP1 expert math"]
fn balanced_tp_phases_preserve_tp1_bits_and_decode_graph() -> Result<()> {
    use candle_core::{cuda::cudarc::driver::sys, Error};
    use mistralrs_quant::{GgufExpertCopy, V100Dsv41BalancedStagedExperts, V100GgufCaptureScope};
    use std::num::NonZeroUsize;

    let dev = Device::new_cuda(0)?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    let mut rng = Rng(BALANCED_TP_RNG_SEED);
    for (gate_type, down_type) in DMA_TYPES {
        let (_file, archive) = expert_archive(
            BALANCED_TP_EXPERTS,
            BALANCED_TP_INTER,
            (gate_type, down_type),
            &mut rng,
        )?;
        for copy in [GgufExpertCopy::I8, GgufExpertCopy::F16] {
            let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
                .with_compact_memory(true)
                .with_routed_tile_from(1)
                .with_routed_f16_from(1)
                .with_expert_copy(copy);
            let source = source(&archive)?.with_v100_iq_policy(policy);
            let full = Layers {
                gate: source
                    .load_linear_resident(
                        "gate",
                        &dev,
                        Shard::default(),
                        GgufExpertResidency::DeviceOnly,
                    )?
                    .unwrap(),
                up: source
                    .load_linear_resident(
                        "up",
                        &dev,
                        Shard::default(),
                        GgufExpertResidency::DeviceOnly,
                    )?
                    .unwrap(),
                down: source
                    .load_linear_resident(
                        "down",
                        &dev,
                        Shard::default(),
                        GgufExpertResidency::DeviceOnly,
                    )?
                    .unwrap(),
            };
            for host in [false, true] {
                let residency = if host {
                    GgufExpertResidency::HostPinned
                } else {
                    GgufExpertResidency::DeviceOnly
                };
                let mut ranks = Vec::with_capacity(BALANCED_TP_WORLD);
                for rank in 0..BALANCED_TP_WORLD {
                    let gate_shard = Shard::Offset {
                        dim: 1,
                        offset: rank * BALANCED_TP_INTER / BALANCED_TP_WORLD,
                        len: BALANCED_TP_INTER / BALANCED_TP_WORLD,
                    };
                    let down_shard = Shard::Offset {
                        dim: 1,
                        offset: rank * HIDDEN / BALANCED_TP_WORLD,
                        len: HIDDEN / BALANCED_TP_WORLD,
                    };
                    let gate = source
                        .load_linear_resident("gate", &dev, gate_shard, residency)?
                        .unwrap();
                    let up = source
                        .load_linear_resident("up", &dev, gate_shard, residency)?
                        .unwrap();
                    let down = source
                        .load_linear_resident("down", &dev, down_shard, residency)?
                        .unwrap();
                    ranks.push(
                        V100Dsv41BalancedStagedExperts::prepare(
                            gate.as_ref(),
                            up.as_ref(),
                            down.as_ref(),
                            host.then(|| NonZeroUsize::new(BALANCED_TP_SLOTS).unwrap()),
                        )?
                        .expect("balanced expert shape"),
                    );
                }
                let label = format!("BALANCED_TP {gate_type:?}/{down_type:?} {copy:?} host={host}");
                for (phase, tokens) in BALANCED_TP_TOKENS.into_iter().enumerate() {
                    let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
                    let ids = Tensor::from_vec(
                        (0..tokens * TOPK)
                            .map(|i| {
                                ((i * BALANCED_TP_ROUTE_STRIDE
                                    + phase * BALANCED_TP_ROUTE_ROTATION)
                                    % BALANCED_TP_EXPERTS) as u32
                            })
                            .collect::<Vec<_>>(),
                        (tokens, TOPK),
                        &dev,
                    )?;
                    let shared = Tensor::from_vec(
                        (0..tokens * HIDDEN)
                            .map(|_| f16::from_f32((rng.unit() - 0.5) * BALANCED_TP_SHARED_SPAN))
                            .collect::<Vec<_>>(),
                        (tokens, HIDDEN),
                        &dev,
                    )?;
                    let before = if host && tokens > DEVICE_DECODE_ROWS {
                        ranks
                            .iter()
                            .map(|rank| rank.decode_cache_snapshot())
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        Vec::new()
                    };
                    let expected =
                        bits32(&balanced_tp_reference(&full, &x, &ids, &weights, &shared)?)?;
                    let actual = balanced_tp_output(&ranks, &x, &ids, &weights, &shared)?;
                    assert_eq!(bits32(&actual)?, expected, "{label} tokens={tokens}");
                    for (rank, snapshot) in ranks.iter().zip(&before) {
                        assert_decode_snapshot_eq(
                            &label,
                            snapshot,
                            &rank.decode_cache_snapshot()?,
                        )?;
                    }
                }
                let (x, _, weights) = routes(BALANCED_TP_GRAPH_TOKENS, &mut rng, &dev)?;
                let ids = Tensor::zeros((BALANCED_TP_GRAPH_TOKENS, TOPK), DType::U32, &dev)?;
                let shared = Tensor::zeros((BALANCED_TP_GRAPH_TOKENS, HIDDEN), DType::F16, &dev)?;
                balanced_tp_output(&ranks, &x, &ids, &weights, &shared)?;
                dev.synchronize()?;
                let scope = V100GgufCaptureScope::new(&stream)?;
                let _metadata = dev.as_cuda_device()?.enable_cuda_graph_htod_cache();
                unsafe { stream.context().disable_event_tracking() };
                let begun =
                    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
                if let Err(error) = begun {
                    unsafe { stream.context().enable_event_tracking() };
                    return Err(Error::wrap(error));
                }
                let output = balanced_tp_output(&ranks, &x, &ids, &weights, &shared);
                let graph = stream.end_capture(
                    sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                );
                unsafe { stream.context().enable_event_tracking() };
                let output = output?;
                let graph = graph.map_err(Error::wrap)?.expect("balanced decode graph");
                let resources = V100GgufCaptureScope::take_resources(&stream);
                drop(scope);
                for rotation in [0, BALANCED_TP_SLOTS, TOPK] {
                    let next = Tensor::from_vec(
                        (0..TOPK)
                            .map(|i| ((i + rotation) % BALANCED_TP_EXPERTS) as u32)
                            .collect::<Vec<_>>(),
                        (BALANCED_TP_GRAPH_TOKENS, TOPK),
                        &dev,
                    )?;
                    ids.slice_set(&next, 0, 0)?;
                    let expected =
                        bits32(&balanced_tp_reference(&full, &x, &ids, &weights, &shared)?)?;
                    for replay in 0..BALANCED_TP_GRAPH_REPLAYS {
                        graph.launch().map_err(Error::wrap)?;
                        assert_eq!(
                            bits32(&output)?,
                            expected,
                            "{label} rotation={rotation} replay={replay}"
                        );
                    }
                }
                dev.synchronize()?;
                drop((graph, resources));
                println!("{label}: tp1_bits=true prefill_cache_unchanged=true decode_graph=true");
            }
        }
    }
    Ok(())
}

fn cold_ring_local_output(
    phase: mistralrs_quant::V100Dsv41BalancedGateUp<'_>,
    shared: &Tensor,
) -> Result<Tensor> {
    let gathered = Tensor::cat(&[phase.activation(); BALANCED_TP_WORLD], 2)?;
    phase.down(&gathered, Some(shared))
}

#[test]
#[ignore = "checks real cross-layer cold supersets, ring reuse, sparse aliases and aborted consumers"]
fn cold_ring_superset_pipeline_preserves_phase_bits_and_cache() -> Result<()> {
    use mistralrs_quant::{GgufExpertCopy, V100Dsv41BalancedStagedExperts, V100Dsv41ColdRing};
    use std::num::NonZeroUsize;

    let dev = Device::new_cuda(0)?;
    let mut rng = Rng(BALANCED_TP_RNG_SEED);
    for copy in [GgufExpertCopy::I8, GgufExpertCopy::F16] {
        let mut files = Vec::new();
        let mut control = Vec::new();
        let mut candidate = Vec::new();
        let mut resident = Vec::new();
        let mut expected_bytes = 0;
        let mut expected_layer_bytes = Vec::new();
        for (gate_type, down_type) in DMA_TYPES {
            let (file, archive) = expert_archive(
                COLD_RING_EXPERTS,
                BALANCED_TP_INTER,
                (gate_type, down_type),
                &mut rng,
            )?;
            files.push(file);
            let policy = GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll)
                .with_compact_memory(true)
                .with_routed_tile_from(1)
                .with_routed_f16_from(1)
                .with_expert_copy(copy);
            let source = source(&archive)?.with_v100_iq_policy(policy);
            let gate_shard = Shard::Offset {
                dim: 1,
                offset: BALANCED_TP_INTER / BALANCED_TP_WORLD,
                len: BALANCED_TP_INTER / BALANCED_TP_WORLD,
            };
            let down_shard = Shard::Offset {
                dim: 1,
                offset: HIDDEN / BALANCED_TP_WORLD,
                len: HIDDEN / BALANCED_TP_WORLD,
            };
            let gate = source
                .load_linear_resident("gate", &dev, gate_shard, GgufExpertResidency::HostPinned)?
                .unwrap();
            let up = source
                .load_linear_resident("up", &dev, gate_shard, GgufExpertResidency::HostPinned)?
                .unwrap();
            let down = source
                .load_linear_resident("down", &dev, down_shard, GgufExpertResidency::HostPinned)?
                .unwrap();
            let per_expert = (BALANCED_TP_INTER / BALANCED_TP_WORLD)
                * (HIDDEN / COLD_RING_BLOCK_COLS)
                * gate_type.type_size().unwrap()
                * 2
                + (HIDDEN / BALANCED_TP_WORLD)
                    * (BALANCED_TP_INTER / COLD_RING_BLOCK_COLS)
                    * down_type.type_size().unwrap();
            expected_bytes += (COLD_RING_EXPERTS - BALANCED_TP_SLOTS) * per_expert;
            expected_layer_bytes.push((COLD_RING_EXPERTS - BALANCED_TP_SLOTS) * per_expert);
            let prepare = || {
                V100Dsv41BalancedStagedExperts::prepare(
                    gate.as_ref(),
                    up.as_ref(),
                    down.as_ref(),
                    NonZeroUsize::new(BALANCED_TP_SLOTS),
                )?
                .ok_or_else(|| candle_core::Error::msg("cold ring fixture geometry"))
            };
            control.push(prepare()?);
            candidate.push(prepare()?);
            let load_resident = |name, shard| {
                source.load_linear_resident(name, &dev, shard, GgufExpertResidency::DeviceOnly)
            };
            let gate = load_resident("gate", gate_shard)?.unwrap();
            let up = load_resident("up", gate_shard)?.unwrap();
            let down = load_resident("down", down_shard)?.unwrap();
            resident.push(
                V100Dsv41BalancedStagedExperts::prepare(
                    gate.as_ref(),
                    up.as_ref(),
                    down.as_ref(),
                    None,
                )?
                .expect("resident CED fixture geometry"),
            );
        }
        let (warm_x, _, warm_weights) = routes(DEVICE_DECODE_ROWS, &mut rng, &dev)?;
        let warm_ids = Tensor::from_vec(
            (0..DEVICE_DECODE_ROWS * TOPK)
                .map(|i| {
                    ((i * BALANCED_TP_ROUTE_STRIDE + BALANCED_TP_SLOTS) % COLD_RING_EXPERTS) as u32
                })
                .collect::<Vec<_>>(),
            (DEVICE_DECODE_ROWS, TOPK),
            &dev,
        )?;
        let warm_shared = Tensor::zeros(
            (DEVICE_DECODE_ROWS, HIDDEN / BALANCED_TP_WORLD),
            DType::F16,
            &dev,
        )?;
        for (old, new) in control.iter().zip(&candidate) {
            let old_out = cold_ring_local_output(
                old.gate_up(&warm_x, &warm_ids, &warm_weights)?,
                &warm_shared,
            )?;
            let new_out = cold_ring_local_output(
                new.gate_up(&warm_x, &warm_ids, &warm_weights)?,
                &warm_shared,
            )?;
            assert_eq!(bits32(&old_out)?, bits32(&new_out)?);
            assert!(
                new.stats()?.fills > 0,
                "warmup must permute and evict cache slots"
            );
        }
        for depth in [1, 2] {
            for tokens in COLD_RING_TOKENS {
                let mut inputs = Vec::new();
                let mut expected = Vec::new();
                let mut snapshots = Vec::new();
                for (layer, old) in control.iter().enumerate() {
                    let (x, _, weights) = routes(tokens, &mut rng, &dev)?;
                    let ids = Tensor::from_vec(
                        (0..tokens * TOPK)
                            .map(|i| {
                                COLD_RING_SELECTED[(i * BALANCED_TP_ROUTE_STRIDE + layer)
                                    % COLD_RING_SELECTED.len()]
                            })
                            .collect::<Vec<_>>(),
                        (tokens, TOPK),
                        &dev,
                    )?;
                    let shared = Tensor::from_vec(
                        (0..tokens * HIDDEN / BALANCED_TP_WORLD)
                            .map(|_| f16::from_f32((rng.unit() - 0.5) * BALANCED_TP_SHARED_SPAN))
                            .collect::<Vec<_>>(),
                        (tokens, HIDDEN / BALANCED_TP_WORLD),
                        &dev,
                    )?;
                    expected.push(bits32(&cold_ring_local_output(
                        old.gate_up(&x, &ids, &weights)?,
                        &shared,
                    )?)?);
                    inputs.push((x, ids, weights, shared));
                    snapshots.push(candidate[layer].decode_cache_snapshot()?);
                }
                let layers = candidate.iter().enumerate().collect::<Vec<_>>();
                let before_stats = candidate
                    .iter()
                    .map(|cache| cache.stats())
                    .collect::<Result<Vec<_>>>()?;
                let upper = V100Dsv41ColdRing::planned_device_bytes(layers.iter().copied(), depth)?;
                let mut ring = V100Dsv41ColdRing::new(layers.iter().copied(), depth)?;
                assert!(ring.actual_device_bytes() <= upper);
                for (layer, (x, ids, weights, shared)) in inputs.iter().enumerate() {
                    let stage = ring.take(layer)?.expect("queued cold layer");
                    let phase = stage.gate_up(x, ids, weights)?;
                    if layer + depth < COLD_RING_LAYERS {
                        ring.advance()?;
                        assert!(
                            ring.take(layer + depth).is_err(),
                            "slot cannot recycle before down consumes it"
                        );
                    }
                    let actual = cold_ring_local_output(phase, shared)?;
                    assert_eq!(
                        bits32(&actual)?,
                        expected[layer],
                        "cold ring {copy:?} depth={depth} tokens={tokens} layer={layer}"
                    );
                    ring.advance()?;
                }
                ring.finish()?;
                let stats = ring.stats();
                assert_eq!(stats.layers, COLD_RING_LAYERS as u64);
                assert_eq!(
                    stats.cold_experts,
                    ((COLD_RING_EXPERTS - BALANCED_TP_SLOTS) * COLD_RING_LAYERS) as u64
                );
                assert_eq!(stats.h2d_bytes, expected_bytes as u64);
                assert!(stats.h2d_copies > 0);
                drop(ring);
                for (layer, cache) in candidate.iter().enumerate() {
                    assert_decode_snapshot_eq(
                        "cold ring preserves native cache",
                        &snapshots[layer],
                        &cache.decode_cache_snapshot()?,
                    )?;
                    let after = cache.stats()?;
                    assert_eq!(after.fills, before_stats[layer].fills);
                    assert_eq!(after.bytes, before_stats[layer].bytes);
                    assert_eq!(
                        after.routes - before_stats[layer].routes,
                        (tokens * TOPK) as u64
                    );
                    assert_eq!(after.dma_groups - before_stats[layer].dma_groups, 1);
                    assert_eq!(
                        after.dma_cold_experts - before_stats[layer].dma_cold_experts,
                        (COLD_RING_EXPERTS - BALANCED_TP_SLOTS) as u64
                    );
                    assert_eq!(
                        after.dma_h2d_bytes - before_stats[layer].dma_h2d_bytes,
                        expected_layer_bytes[layer] as u64
                    );
                    assert_eq!(after.dma_d2d_bytes, before_stats[layer].dma_d2d_bytes);
                }
                println!("COLD_RING {copy:?} depth={depth} tokens={tokens}: {stats:?} bits=true cache_unchanged=true");
            }
        }
        let snapshots = candidate
            .iter()
            .map(|cache| cache.decode_cache_snapshot())
            .collect::<Result<Vec<_>>>()?;
        const CED_ROWS: [[usize; COLD_RING_LAYERS]; 3] = [[65, 1, 65], [2, 8, 65], [1, 2, 8]];
        for depth in 1..=COLD_RING_MAX_DEPTH {
            for queries in CED_ROWS {
                let mut inputs = Vec::new();
                for (layer, (&query, old)) in queries.iter().zip(&control).enumerate() {
                    let full = COLD_RING_TOKENS[0];
                    let first = full - query;
                    let (x, _, weights) = routes(full, &mut rng, &dev)?;
                    let residency = snapshots[layer][0].to_vec1::<u32>()?;
                    let mut hot = (0..COLD_RING_EXPERTS as u32)
                        .filter(|&id| residency[id as usize] < BALANCED_TP_SLOTS as u32);
                    let mut cold = (0..COLD_RING_EXPERTS as u32)
                        .filter(|&id| residency[id as usize] >= BALANCED_TP_SLOTS as u32);
                    let hot = [hot.next().unwrap(), hot.next().unwrap()];
                    let cold = [cold.next().unwrap(), cold.next().unwrap()];
                    let pattern = match layer {
                        0 => [hot[0], cold[0], cold[0], hot[1], cold[1], hot[1]],
                        1 => [hot[0], hot[1], hot[0], hot[1], hot[0], hot[1]],
                        _ => [cold[0], cold[1], cold[0], cold[1], cold[0], cold[1]],
                    };
                    let ids = Tensor::from_vec(pattern.repeat(full), (full, TOPK), &dev)?;
                    let shared = Tensor::from_vec(
                        (0..full * HIDDEN / BALANCED_TP_WORLD)
                            .map(|_| f16::from_f32((rng.unit() - 0.5) * BALANCED_TP_SHARED_SPAN))
                            .collect::<Vec<_>>(),
                        (full, HIDDEN / BALANCED_TP_WORLD),
                        &dev,
                    )?;
                    let phase = old.gate_up(&x, &ids, &weights)?;
                    let expected_gate = bits16(&phase.activation().narrow(0, first, query)?)?;
                    let expected_down =
                        bits32(&cold_ring_local_output(phase, &shared)?.narrow(0, first, query)?)?;
                    assert_informative("CED full wide reference", &expected_down);
                    inputs.push((
                        x.narrow(0, first, query)?,
                        ids.narrow(0, first, query)?,
                        weights.narrow(0, first, query)?,
                        shared.narrow(0, first, query)?,
                        expected_gate,
                        expected_down,
                    ));
                }
                let before = candidate
                    .iter()
                    .map(|cache| cache.stats())
                    .collect::<Result<Vec<_>>>()?;
                let layers = candidate
                    .iter()
                    .zip(queries)
                    .enumerate()
                    .map(|(layer, (cache, query))| (layer, cache, query));
                let upper =
                    V100Dsv41ColdRing::planned_device_bytes_for_prefill(layers.clone(), depth)?;
                let mut ring = V100Dsv41ColdRing::new_for_prefill(layers, depth)?;
                let mut expected_superset_bytes = 0;
                let mut expected_supersets = 0;
                assert!(ring.actual_device_bytes() <= upper);
                for (layer, (x, ids, weights, shared, expected_gate, expected_down)) in
                    inputs.iter().enumerate()
                {
                    let stage = ring.take(layer)?.expect("CED scheduled layer");
                    let phase = stage.gate_up(x, ids, weights)?;
                    assert_eq!(
                        &bits16(phase.activation())?,
                        expected_gate,
                        "CED ring gate layer={layer}"
                    );
                    assert_eq!(
                        &bits32(&cold_ring_local_output(phase, shared)?)?,
                        expected_down,
                        "CED ring down layer={layer}"
                    );
                    ring.advance()?;
                    if queries[layer] > DEVICE_DECODE_ROWS {
                        expected_supersets += 1;
                        expected_superset_bytes += expected_layer_bytes[layer] as u64;
                    } else {
                        let phase = resident[layer].gate_up_prefill(x, ids, weights)?;
                        assert_eq!(
                            &bits16(phase.activation())?,
                            expected_gate,
                            "CED resident gate layer={layer}"
                        );
                        assert_eq!(
                            &bits32(&cold_ring_local_output(phase, shared)?)?,
                            expected_down,
                            "CED resident down layer={layer}"
                        );
                    }
                }
                ring.finish()?;
                let stats = ring.stats();
                assert_eq!(stats.layers, expected_supersets);
                assert_eq!(stats.h2d_bytes, expected_superset_bytes);
                if expected_supersets == 0 {
                    assert_eq!(upper, 0);
                    assert_eq!(stats.device_bytes, 0);
                    assert_eq!(stats.h2d_copies, 0);
                }
                drop(ring);
                for (layer, cache) in candidate.iter().enumerate() {
                    assert_decode_snapshot_eq(
                        "CED ring preserves native cache",
                        &snapshots[layer],
                        &cache.decode_cache_snapshot()?,
                    )?;
                    let after = cache.stats()?;
                    let prior = &before[layer];
                    let missing = COLD_RING_EXPERTS - BALANCED_TP_SLOTS;
                    let per_expert = (expected_layer_bytes[layer] / missing) as u64;
                    let (cold, hot) = if queries[layer] > DEVICE_DECODE_ROWS {
                        (missing as u64, 0)
                    } else {
                        let residency = snapshots[layer][0].to_vec1::<u32>()?;
                        let mut experts = inputs[layer].1.flatten_all()?.to_vec1::<u32>()?;
                        experts.sort_unstable();
                        experts.dedup();
                        let cold = experts
                            .iter()
                            .filter(|&&id| residency[id as usize] >= BALANCED_TP_SLOTS as u32)
                            .count() as u64;
                        (cold, experts.len() as u64 - cold)
                    };
                    assert_eq!(after.fills, prior.fills);
                    assert_eq!(after.bytes, prior.bytes);
                    assert_eq!(after.routes - prior.routes, (queries[layer] * TOPK) as u64);
                    assert_eq!(after.dma_cold_experts - prior.dma_cold_experts, cold);
                    assert_eq!(after.dma_h2d_bytes - prior.dma_h2d_bytes, cold * per_expert);
                    assert_eq!(after.dma_d2d_bytes - prior.dma_d2d_bytes, hot * per_expert);
                }
            }
        }
        for fail_weights in [false, true] {
            let mut ring = V100Dsv41ColdRing::new_for_prefill(
                [
                    (0, &candidate[0], 1),
                    (1, &candidate[1], COLD_RING_TOKENS[0]),
                ],
                1,
            )?;
            let stage = ring.take(0)?.unwrap();
            let (x, ids, weights) = routes(1, &mut rng, &dev)?;
            if fail_weights {
                let weights = weights.to_device(&Device::Cpu)?;
                let error = stage
                    .gate_up(&x, &ids, &weights)
                    .err()
                    .expect("selected device mismatch");
                assert!(
                    error
                        .to_string()
                        .contains("device mismatch in index-select"),
                    "{error}"
                );
            } else {
                drop(stage.gate_up(&x, &ids, &weights)?);
            }
            ring.finish()?;
            drop(ring);
            assert_decode_snapshot_eq(
                "aborted CED selected consumer",
                &snapshots[0],
                &candidate[0].decode_cache_snapshot()?,
            )?;
        }
        for fail_weights in [false, true] {
            let mut ring =
                V100Dsv41ColdRing::new(candidate.iter().enumerate(), COLD_RING_MAX_DEPTH)?;
            let stage = ring.take(0)?.unwrap();
            let (x, ids, weights) = routes(COLD_RING_TOKENS[0], &mut rng, &dev)?;
            if fail_weights {
                let weights = weights.to_device(&Device::Cpu)?;
                let error = stage
                    .gate_up(&x, &ids, &weights)
                    .err()
                    .expect("injected device mismatch");
                assert!(
                    error
                        .to_string()
                        .contains("device mismatch in index-select"),
                    "{error}"
                );
            } else {
                drop(stage.gate_up(&x, &ids, &weights)?);
            }
            ring.finish()?;
            drop(ring);
            for (layer, cache) in candidate.iter().enumerate() {
                assert_decode_snapshot_eq(
                    "aborted cold consumer preserves cache",
                    &snapshots[layer],
                    &cache.decode_cache_snapshot()?,
                )?;
            }
        }
        drop(files);
    }
    Ok(())
}
