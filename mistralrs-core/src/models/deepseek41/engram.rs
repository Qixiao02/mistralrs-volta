//! Engram: n-gram hash lookups into a host table, fused into the residual streams through a
//! normalized-dot gate. The row indices depend only on token ids.

use std::{ops::Range, path::Path, sync::Arc};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Result as CandleResult, Tensor, D};
use candle_nn::ops::sigmoid;
use half::f16;
use mistralrs_quant::{GgufArchive, GgufDType, QuantMethod};

use super::{config::EngramConfig, ops::quant_forward};

pub(crate) mod direct;
pub(crate) mod shared_cache;

use direct::{BlockReader, RowCacheStats, RowPath, IO_WORKERS};

pub const TOKEN_MAP_TENSOR: &str = "engram_token_map.weight";
pub const PRIMES_TENSOR: &str = "engram_primes.weight";
pub const OFFSETS_TENSOR: &str = "engram_offsets.weight";
pub const MULTIPLIERS_TENSOR: &str = "engram_multipliers.weight";
/// Marks a position that takes no part in an n-gram (image tokens).
pub const DEAD_TOKEN: u32 = u32::MAX;

const IQ4_NL_RAW_TYPE: u32 = 20;
const IQ4_NL_BLOCK_VALUES: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const IQ4_NL_HALF_BLOCK: usize = 16;
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const GATE_CLAMP: f32 = 1e-6;

/// Decodes consecutive IQ4_NL blocks (`d` then 16 nibble pairs) into f32.
pub fn decode_iq4nl(bytes: &[u8], out: &mut [f32]) {
    for (block, values) in bytes
        .chunks_exact(IQ4_NL_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(IQ4_NL_BLOCK_VALUES))
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (j, &packed) in block[2..].iter().enumerate() {
            values[j] = d * f32::from(IQ4_NL_VALUES[(packed & 0xF) as usize]);
            values[j + IQ4_NL_HALF_BLOCK] = d * f32::from(IQ4_NL_VALUES[(packed >> 4) as usize]);
        }
    }
}

fn read_ints<const N: usize, T>(
    archive: &GgufArchive,
    name: &str,
    parse: fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let data = archive
        .tensor_data(name)
        .with_context(|| format!("GGUF has no `{name}`"))?;
    Ok(data
        .bytes()
        .chunks_exact(N)
        .map(|chunk| parse(chunk.try_into().expect("chunk size")))
        .collect())
}

/// Hash constants of one Engram layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerHash {
    primes: Vec<i64>,
    offsets: Vec<i64>,
    multipliers: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct EngramHasher {
    token_map: Vec<u32>,
    layers: Vec<LayerHash>,
    heads: usize,
    max_ngram: usize,
    pad: u32,
}

impl EngramHasher {
    pub fn new(token_map: Vec<u32>, layers: Vec<LayerHash>, config: &EngramConfig) -> Result<Self> {
        let pad = *token_map
            .get(config.pad_id as usize)
            .context("Engram pad id is outside the token map")?;
        ensure!(
            token_map
                .iter()
                .all(|&id| (id as usize) < config.compressed_vocab_size),
            "Engram token map holds ids outside the compressed vocabulary"
        );
        Ok(Self {
            token_map,
            layers,
            heads: config.n_heads,
            max_ngram: config.max_ngram_size,
            pad,
        })
    }

    pub fn from_archive(archive: &GgufArchive, config: &EngramConfig) -> Result<Self> {
        let token_map = read_ints(archive, TOKEN_MAP_TENSOR, i32::from_le_bytes)?
            .into_iter()
            .map(|id| u32::try_from(id).context("negative Engram token map entry"))
            .collect::<Result<Vec<_>>>()?;
        let primes = read_ints(archive, PRIMES_TENSOR, i64::from_le_bytes)?;
        let offsets = read_ints(archive, OFFSETS_TENSOR, i64::from_le_bytes)?;
        let multipliers = read_ints(archive, MULTIPLIERS_TENSOR, i64::from_le_bytes)?;
        let layers = Self::split_layers(&primes, &offsets, &multipliers, config)?;
        Self::new(token_map, layers, config)
    }

    pub fn from_hf_tokenizer(
        tokenizer: &tokenizers::Tokenizer,
        config: &EngramConfig,
    ) -> Result<Self> {
        super::hf_engram::hasher_from_hf_tokenizer(tokenizer, config)
    }

    /// The constants are stored layer-major; the offsets are the running sums of the primes and the
    /// primes tile each layer's table, which pins the layout down.
    pub fn split_layers(
        primes: &[i64],
        offsets: &[i64],
        multipliers: &[i64],
        config: &EngramConfig,
    ) -> Result<Vec<LayerHash>> {
        let layers = config.layer_ids.len();
        let cols = config.hash_cols();
        ensure!(
            primes.len() == layers * cols && offsets.len() == primes.len(),
            "Engram primes/offsets hold {}/{} values, expected {}",
            primes.len(),
            offsets.len(),
            layers * cols
        );
        ensure!(
            multipliers.len() == layers * config.max_ngram_size,
            "Engram multipliers hold {} values, expected {}",
            multipliers.len(),
            layers * config.max_ngram_size
        );
        (0..layers)
            .map(|layer| {
                let layer_hash = LayerHash {
                    primes: primes[layer * cols..(layer + 1) * cols].to_vec(),
                    offsets: offsets[layer * cols..(layer + 1) * cols].to_vec(),
                    multipliers: multipliers
                        [layer * config.max_ngram_size..(layer + 1) * config.max_ngram_size]
                        .to_vec(),
                };
                let mut start = 0;
                for (&prime, &offset) in layer_hash.primes.iter().zip(&layer_hash.offsets) {
                    ensure!(
                        offset == start && prime >= config.vocab_size as i64,
                        "Engram hash constants of layer slot {layer} are not layer-major prime ranges"
                    );
                    start += prime;
                }
                ensure!(
                    start == config.num_embeddings[layer] as i64,
                    "Engram primes of layer slot {layer} sum to {start}, the table has {} rows",
                    config.num_embeddings[layer]
                );
                Ok(layer_hash)
            })
            .collect()
    }

    pub fn compress(&self, ids: &[u32]) -> Result<Vec<u32>> {
        ids.iter()
            .map(|&id| {
                self.token_map
                    .get(id as usize)
                    .copied()
                    .with_context(|| format!("token {id} is outside the Engram token map"))
            })
            .collect()
    }

    pub fn pad(&self) -> u32 {
        self.pad
    }

    pub fn cols(&self) -> usize {
        (self.max_ngram - 1) * self.heads
    }

    /// Table rows of position `position` of `history` (compressed ids, `DEAD_TOKEN` for dead ones) for the
    /// layer slot; columns run over n-gram sizes 2.. and then heads.
    pub fn rows_at(&self, slot: usize, history: &[u32], position: usize) -> Vec<i64> {
        let layer = &self.layers[slot];
        let mut blocked = false;
        let tokens: Vec<i64> = (0..self.max_ngram)
            .map(|shift| {
                blocked |=
                    position < shift || history[position.saturating_sub(shift)] == DEAD_TOKEN;
                i64::from(if blocked {
                    self.pad
                } else {
                    history[position - shift]
                })
            })
            .collect();
        let mut rolling = tokens[0] * layer.multipliers[0];
        let mut rows = Vec::with_capacity(self.cols());
        for (ngram, (&token, &multiplier)) in
            tokens.iter().zip(&layer.multipliers).enumerate().skip(1)
        {
            rolling ^= token * multiplier;
            for head in 0..self.heads {
                let col = (ngram - 1) * self.heads + head;
                rows.push(rolling % layer.primes[col] + layer.offsets[col]);
            }
        }
        rows
    }

    /// Rows of positions `start..start + len`, `[len * cols]`.
    pub fn rows(&self, slot: usize, history: &[u32], start: usize, len: usize) -> Vec<i64> {
        (start..start + len)
            .flat_map(|position| self.rows_at(slot, history, position))
            .collect()
    }
}

/// The hash constants and the row tables a segment with Engram layers needs.
pub struct EngramAssets {
    pub hasher: EngramHasher,
    pub rows: Arc<dyn EngramRows>,
}

/// Raw on-disk / staged row layout for an Engram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramRawFormat {
    Iq4Nl,
    Mxfp4E8m0,
    Fp8E4m3E8m0,
}

/// Decoded table rows of an Engram layer slot.
pub trait EngramRows: Send + Sync {
    fn row_values(&self) -> usize;

    fn cache_stats(&self) -> Option<RowCacheStats> {
        None
    }

    /// `[rows.len() * row_values]` f32.
    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>>;

    /// Bytes of one raw table row, 0 for a source that cannot hand out raw rows.
    fn row_bytes(&self) -> usize {
        0
    }

    /// Raw row layout used by `copy_rows` for `slot`.
    fn raw_format(&self, _slot: usize) -> EngramRawFormat {
        EngramRawFormat::Iq4Nl
    }

    /// Copies the raw rows of the slot into `dst`, `row_bytes()` each.
    fn copy_rows(&self, _slot: usize, _rows: &[i64], _dst: &mut [u8]) -> Result<()> {
        bail!("this Engram row source cannot hand out raw rows")
    }

    /// Populates and pins shared host-side tables after model weight loading finishes.
    fn warm_host_tables(&self) {}
}

/// Which of a chunk's Engram lookups one tensor-parallel rank reads: rank `r` takes the `r`-th of `world` equal runs (the last
/// may run short), so the parts laid end to end in rank order are the chunk's lookups in order. Decode tokens are split too:
/// without a shared page cache, four whole reads would queue 4x the IOs on the one disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowShard {
    rank: usize,
    world: usize,
}

impl RowShard {
    pub const WHOLE: Self = Self { rank: 0, world: 1 };

    pub fn new(rank: usize, world: usize) -> Result<Self> {
        ensure!(rank < world, "rank {rank} of a world of {world}");
        Ok(Self { rank, world })
    }

    pub fn is_whole(&self) -> bool {
        self.world == 1
    }

    /// Lookups per part: the all-gather moves equal parts, so short ones are padded to this.
    pub fn part(&self, lookups: usize) -> usize {
        lookups.div_ceil(self.world)
    }

    /// This rank's lookups of a chunk of `lookups`.
    pub fn range(&self, lookups: usize) -> Range<usize> {
        let part = self.part(lookups);
        (self.rank * part).min(lookups)..((self.rank + 1) * part).min(lookups)
    }
}

/// The IQ4_NL row tables of the Engram file, read in aligned blocks with O_DIRECT where the file system takes it.
pub struct EngramTable {
    reader: BlockReader,
    /// File offset of each layer slot's table.
    starts: Vec<u64>,
    /// Rows of each layer slot's table.
    lens: Vec<usize>,
    row_bytes: usize,
    row_values: usize,
}

impl EngramTable {
    pub fn open(path: &Path, config: &EngramConfig) -> Result<Self> {
        ensure!(
            config.head_dim.is_multiple_of(IQ4_NL_BLOCK_VALUES),
            "Engram row width {} is not whole IQ4_NL blocks",
            config.head_dim
        );
        let row_bytes = config.head_dim / IQ4_NL_BLOCK_VALUES * IQ4_NL_BLOCK_BYTES;
        let archive = GgufArchive::open_file(path)
            .with_context(|| format!("cannot open the Engram table {}", path.display()))?;
        let (mut starts, mut lens, mut file) = (Vec::new(), Vec::new(), None);
        for (slot, &layer) in config.layer_ids.iter().enumerate() {
            let name = format!("blk.{layer}.engram_embd.weight");
            let info = archive
                .tensor_info(&name)
                .with_context(|| format!("Engram file has no `{name}`"))?;
            ensure!(
                info.dtype() == GgufDType::new(IQ4_NL_RAW_TYPE),
                "`{name}` is not IQ4_NL"
            );
            ensure!(
                info.shape() == [config.num_embeddings[slot], config.head_dim],
                "`{name}` has shape {:?}, expected [{}, {}]",
                info.shape(),
                config.num_embeddings[slot],
                config.head_dim
            );
            let data = info
                .data_range()
                .with_context(|| format!("`{name}` has no exact byte range"))?;
            let shard = archive.shards()[info.shard_index()].path();
            ensure!(
                *file.get_or_insert_with(|| shard.to_path_buf()) == shard,
                "the Engram tables span several files"
            );
            starts.push(data.start as u64);
            lens.push(config.num_embeddings[slot]);
        }
        let (Some(file), Some(&probe)) = (file, starts.first()) else {
            bail!("the Engram config names no layers");
        };
        let reader = BlockReader::open(&file, probe, IO_WORKERS, row_bytes)?;
        let cache = reader.cache_stats();
        let alignment = reader.alignment();
        tracing::info!(
            "Engram table {}: rows read through {}; read alignment memory {} / offset {}; raw-row cache {} rows, {} bytes including metadata",
            path.display(),
            reader.row_path(),
            alignment.mem,
            alignment.offset,
            cache.capacity,
            cache.allocated_bytes
        );
        Ok(Self {
            reader,
            starts,
            lens,
            row_bytes,
            row_values: config.head_dim,
        })
    }

    pub fn row_path(&self) -> RowPath {
        self.reader.row_path()
    }

    fn offsets(&self, slot: usize, rows: &[i64]) -> Result<Vec<u64>> {
        let (start, len) = (self.starts[slot], self.lens[slot]);
        rows.iter()
            .map(|&row| {
                let index = usize::try_from(row)
                    .ok()
                    .filter(|&index| index < len)
                    .with_context(|| format!("Engram row {row} is outside the table"))?;
                Ok(start + (index * self.row_bytes) as u64)
            })
            .collect()
    }
}

impl EngramRows for EngramTable {
    fn row_values(&self) -> usize {
        self.row_values
    }

    fn cache_stats(&self) -> Option<RowCacheStats> {
        Some(self.reader.cache_stats())
    }

    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; rows.len() * self.row_bytes];
        self.copy_rows(slot, rows, &mut raw)?;
        let mut out = vec![0f32; rows.len() * self.row_values];
        for (bytes, values) in raw
            .chunks_exact(self.row_bytes)
            .zip(out.chunks_exact_mut(self.row_values))
        {
            decode_iq4nl(bytes, values);
        }
        Ok(out)
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == rows.len() * self.row_bytes,
            "{} bytes for {} Engram rows",
            dst.len(),
            rows.len()
        );
        self.reader.read_rows(self.offsets(slot, rows)?, dst)
    }
}

/// One Engram layer's projection and gate weights.
pub struct EngramGate {
    pub wkv: Arc<dyn QuantMethod>,
    /// `q_weight * k_weight`, `[streams, dim]` f32.
    pub weight: Tensor,
    pub streams: usize,
    pub dim: usize,
    pub eps: f64,
}

impl EngramGate {
    /// Adds the gated lookup to the streams: `h [T, S, D]` f32 with the projected `kv [T, (S + 1) * D]` f32.
    /// `live` is false for positions that must pass through untouched.
    pub fn apply(&self, h: &Tensor, kv: &Tensor, live: Option<&Tensor>) -> CandleResult<Tensor> {
        let tokens = h.dim(0)?;
        let key = kv.narrow(D::Minus1, 0, self.streams * self.dim)?.reshape((
            tokens,
            self.streams,
            self.dim,
        ))?;
        let value = kv.narrow(D::Minus1, self.streams * self.dim, self.dim)?;
        let rstd = ((h.sqr()?.mean(D::Minus1)? + self.eps)?.sqrt()?.recip()?
            * (key.sqr()?.mean(D::Minus1)? + self.eps)?.sqrt()?.recip()?)?;
        let dot = ((h.broadcast_mul(&self.weight)? * &key)?.sum(D::Minus1)? * rstd)?
            .affine((self.dim as f64).powf(-0.5), 0.0)?;
        let magnitude = dot.abs()?.clamp(GATE_CLAMP as f64, f64::INFINITY)?.sqrt()?;
        let sign = dot.ge(0.0)?.to_dtype(DType::F32)?.affine(2.0, -1.0)?;
        let mut gate = sigmoid(&(magnitude * sign)?)?;
        if let Some(live) = live {
            gate = gate.broadcast_mul(live)?;
        }
        h + gate.unsqueeze(2)?.broadcast_mul(&value.unsqueeze(1)?)?
    }

    pub fn project(&self, rows: &Tensor) -> CandleResult<Tensor> {
        quant_forward(&self.wkv, rows)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    fn config() -> EngramConfig {
        EngramConfig {
            layer_ids: vec![1, 3],
            num_embeddings: vec![0, 0],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 32,
            pad_id: 2,
            compressed_vocab_size: 50,
            file: "engram.gguf".into(),
        }
    }

    fn constants() -> (Vec<i64>, Vec<i64>, Vec<i64>, EngramConfig) {
        let mut config = config();
        let primes: Vec<i64> =
            [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157].to_vec();
        let mut offsets = vec![];
        for layer in 0..2 {
            let mut start = 0;
            for &p in &primes[layer * 6..(layer + 1) * 6] {
                offsets.push(start);
                start += p;
            }
            config.num_embeddings[layer] = start as usize;
        }
        let multipliers = vec![3, 5, 7, 9, 11, 13, 17, 19];
        (primes, offsets, multipliers, config)
    }

    fn hasher() -> EngramHasher {
        let (primes, offsets, multipliers, config) = constants();
        let layers = EngramHasher::split_layers(&primes, &offsets, &multipliers, &config).unwrap();
        let token_map = (0..200).map(|id| id % 50).collect();
        EngramHasher::new(token_map, layers, &config).unwrap()
    }

    #[test]
    fn iq4nl_rows_match_the_pinned_fixture() {
        let root = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mistralrs-quant/tests/fixtures/gguf/iq/IQ4_NL"
        );
        let bytes = std::fs::read(format!("{root}.bin")).unwrap();
        let expected = std::fs::read(format!("{root}.f16.bin")).unwrap();
        let mut out = vec![0f32; bytes.len() / IQ4_NL_BLOCK_BYTES * IQ4_NL_BLOCK_VALUES];
        decode_iq4nl(&bytes, &mut out);
        for (i, value) in out.iter().enumerate() {
            let bits = u16::from_le_bytes([expected[2 * i], expected[2 * i + 1]]);
            assert_eq!(f16::from_f32(*value).to_bits(), bits, "value {i}");
        }
    }

    #[test]
    fn layer_constants_are_checked_for_layer_major_prime_ranges() {
        let (primes, offsets, multipliers, config) = constants();
        assert!(EngramHasher::split_layers(&primes, &offsets, &multipliers, &config).is_ok());
        let mut swapped = offsets.clone();
        swapped.swap(1, 2);
        assert!(EngramHasher::split_layers(&primes, &swapped, &multipliers, &config).is_err());
        assert!(EngramHasher::split_layers(&primes, &offsets, &multipliers[1..], &config).is_err());
        let mut wrong_rows = config.clone();
        wrong_rows.num_embeddings[0] += 1;
        assert!(EngramHasher::split_layers(&primes, &offsets, &multipliers, &wrong_rows).is_err());
    }

    #[test]
    fn rows_follow_the_rolling_xor_hash() {
        let hasher = hasher();
        let (primes, offsets, multipliers, _) = constants();
        let ids: Vec<u32> = vec![7, 8, 9, 10, 11];
        let history = hasher.compress(&ids).unwrap();
        for slot in 0..2 {
            for position in 0..ids.len() {
                let rows = hasher.rows_at(slot, &history, position);
                assert_eq!(rows.len(), 6);
                let window: Vec<i64> = (0..4)
                    .map(|shift| {
                        if position >= shift {
                            i64::from(history[position - shift])
                        } else {
                            i64::from(hasher.pad())
                        }
                    })
                    .collect();
                let mut rolling = window[0] * multipliers[slot * 4];
                for ngram in 1..4 {
                    rolling ^= window[ngram] * multipliers[slot * 4 + ngram];
                    for head in 0..2 {
                        let col = (ngram - 1) * 2 + head;
                        let expected = rolling % primes[slot * 6 + col] + offsets[slot * 6 + col];
                        assert_eq!(
                            rows[col], expected,
                            "slot {slot} position {position} col {col}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dead_tokens_and_the_sequence_start_block_the_lookback() {
        let hasher = hasher();
        let mut history = hasher.compress(&[7, 8, 9, 10]).unwrap();
        history[1] = DEAD_TOKEN;
        let at_three = hasher.rows_at(0, &history, 3);
        let reference = hasher.rows_at(0, &[hasher.pad(), hasher.pad(), history[2], history[3]], 3);
        assert_eq!(at_three, reference);
        let first = hasher.rows_at(0, &history, 0);
        let alone = hasher.rows_at(0, &[history[0]], 0);
        assert_eq!(first, alone);
    }

    #[test]
    fn chunked_rows_equal_one_shot_rows() {
        let hasher = hasher();
        let history = hasher
            .compress(
                &(0..40)
                    .map(|i| (i * 7 + 3) as u32 % 199)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let whole = hasher.rows(1, &history, 0, 40);
        let mut pieces = vec![];
        for (start, len) in [(0, 1), (1, 5), (6, 21), (27, 13)] {
            pieces.extend(hasher.rows(1, &history, start, len));
        }
        assert_eq!(whole, pieces);
    }

    #[test]
    fn rank_parts_tile_the_lookups_in_rank_order() {
        for world in 1..=8 {
            for lookups in [1usize, 5, 24, 48, 97, 1536, 24 * 1024] {
                let mut next = 0;
                for rank in 0..world {
                    let shard = RowShard::new(rank, world).unwrap();
                    let range = shard.range(lookups);
                    assert_eq!(range.start, next, "world {world} lookups {lookups}");
                    assert!(range.len() <= shard.part(lookups));
                    next = range.end;
                }
                assert_eq!(next, lookups);
                assert!(RowShard::new(0, world).unwrap().part(lookups) * world >= lookups);
            }
        }
        assert!(RowShard::new(4, 4).is_err());
    }

    #[test]
    fn a_decode_token_and_a_chunk_split_evenly_over_four_ranks() {
        let shard = RowShard::new(2, 4).unwrap();
        assert_eq!(shard.range(24), 12..18);
        assert_eq!(shard.range(24 * 64), 768..1152);
        assert_eq!(RowShard::WHOLE.range(24), 0..24);
        assert!(RowShard::WHOLE.is_whole() && !shard.is_whole());
    }

    /// A GGUF v3 file holding `(layer, rows, bytes)` IQ4_NL tables of `head_dim` values a row.
    fn write_tables(path: &Path, head_dim: usize, tables: &[(usize, usize, Vec<u8>)]) {
        const ALIGN: usize = 32;
        let mut header = Vec::new();
        header.extend(b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend((tables.len() as u64).to_le_bytes());
        header.extend(0u64.to_le_bytes());
        let mut offset = 0usize;
        for (layer, rows, bytes) in tables {
            let name = format!("blk.{layer}.engram_embd.weight");
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend(2u32.to_le_bytes());
            header.extend((head_dim as u64).to_le_bytes());
            header.extend((*rows as u64).to_le_bytes());
            header.extend(IQ4_NL_RAW_TYPE.to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            offset += bytes.len().next_multiple_of(ALIGN);
        }
        header.resize(header.len().next_multiple_of(ALIGN), 0);
        for (_, _, bytes) in tables {
            header.extend(bytes);
            header.resize(header.len().next_multiple_of(ALIGN), 0);
        }
        std::fs::write(path, header).unwrap();
    }

    #[test]
    fn the_table_reads_raw_and_decoded_rows_across_block_boundaries() -> Result<()> {
        let (_, _, _, mut config) = constants();
        config.head_dim = 256;
        let row_bytes = config.head_dim / IQ4_NL_BLOCK_VALUES * IQ4_NL_BLOCK_BYTES;
        let mut seed = 41u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let tables: Vec<(usize, usize, Vec<u8>)> = config
            .layer_ids
            .iter()
            .zip(&config.num_embeddings)
            .map(|(&layer, &rows)| (layer, rows, (0..rows * row_bytes).map(|_| next()).collect()))
            .collect();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("engram.gguf");
        write_tables(&path, config.head_dim, &tables);
        let table = EngramTable::open(&path, &config)?;
        assert_eq!(table.row_bytes(), row_bytes);
        for (slot, (_, rows, bytes)) in tables.iter().enumerate() {
            let wanted: Vec<i64> = (0..300).map(|i| (i * 37 % *rows) as i64).collect();
            let mut raw = vec![0u8; wanted.len() * row_bytes];
            table.copy_rows(slot, &wanted, &mut raw)?;
            let values = table.read(slot, &wanted)?;
            for (i, &row) in wanted.iter().enumerate() {
                let expected = &bytes[row as usize * row_bytes..(row as usize + 1) * row_bytes];
                assert_eq!(
                    &raw[i * row_bytes..(i + 1) * row_bytes],
                    expected,
                    "slot {slot} row {row}"
                );
                let mut decoded = vec![0f32; config.head_dim];
                decode_iq4nl(expected, &mut decoded);
                let got = &values[i * config.head_dim..(i + 1) * config.head_dim];
                assert!(got
                    .iter()
                    .zip(&decoded)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(table.read(slot, &[*rows as i64]).is_err());
            assert!(table.read(slot, &[-1]).is_err());
        }
        Ok(())
    }

    #[test]
    fn compress_rejects_ids_outside_the_map() {
        let hasher = hasher();
        assert_eq!(hasher.compress(&[0, 51]).unwrap(), [0, 1]);
        assert!(hasher.compress(&[200]).is_err());
    }

    #[test]
    fn gate_matches_the_scalar_definition() -> CandleResult<()> {
        let (streams, dim, tokens) = (2usize, 8usize, 3usize);
        let dev = Device::Cpu;
        let mut seed = 5u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let h: Vec<f32> = (0..tokens * streams * dim).map(|_| next()).collect();
        let kv: Vec<f32> = (0..tokens * (streams + 1) * dim).map(|_| next()).collect();
        let weight: Vec<f32> = (0..streams * dim).map(|_| next()).collect();
        let layer = EngramGate {
            wkv: Arc::new(mistralrs_quant::UnquantLinear::new(
                mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                    Tensor::zeros((1, 1), DType::F32, &dev)?,
                    None,
                )),
            )?),
            weight: Tensor::from_vec(weight.clone(), (streams, dim), &dev)?,
            streams,
            dim,
            eps: 1e-20,
        };
        let out = layer
            .apply(
                &Tensor::from_vec(h.clone(), (tokens, streams, dim), &dev)?,
                &Tensor::from_vec(kv.clone(), (tokens, (streams + 1) * dim), &dev)?,
                None,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for t in 0..tokens {
            let value = &kv[t * 24 + streams * dim..(t + 1) * 24];
            for s in 0..streams {
                let hs = &h[(t * streams + s) * dim..(t * streams + s + 1) * dim];
                let key = &kv[t * 24 + s * dim..t * 24 + (s + 1) * dim];
                let mean = |v: &dyn Fn(usize) -> f64| (0..dim).map(v).sum::<f64>() / dim as f64;
                let rstd = 1.0
                    / (mean(&|i| (hs[i] as f64).powi(2)) + 1e-20).sqrt()
                    / (mean(&|i| (key[i] as f64).powi(2)) + 1e-20).sqrt();
                let dot = (0..dim)
                    .map(|i| hs[i] as f64 * weight[s * dim + i] as f64 * key[i] as f64)
                    .sum::<f64>()
                    * rstd
                    / (dim as f64).sqrt();
                let gate = 1.0 / (1.0 + (-(dot.abs().max(1e-6).sqrt() * dot.signum())).exp());
                for d in 0..dim {
                    let expected = hs[d] as f64 + gate * value[d] as f64;
                    let got = out[(t * streams + s) * dim + d] as f64;
                    assert!((got - expected).abs() < 1e-5, "t {t} s {s} d {d}");
                }
            }
        }
        Ok(())
    }
}
