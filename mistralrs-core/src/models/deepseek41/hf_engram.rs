//! HF safetensors Engram runtime tokenizer hasher and O_DIRECT MXFP4/FP8 table reader.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use candle_core::Device;
use float8::F8E4M3;
use mistralrs_quant::Comm;
use rustc_hash::{FxHashMap, FxHashSet};
use tokenizers::{
    normalizers::{
        replace::{Replace, ReplacePattern},
        Lowercase, NormalizerWrapper, Sequence, Strip, StripAccents, NFD, NFKC,
    },
    NormalizedString, Normalizer, Tokenizer,
};

use super::{
    config::{EngramConfig, SegmentSpec, TpPlan},
    engram::{
        decode_iq4nl,
        direct::{
            per_row_cache_bytes, BlockReader, BlockReaderConfig, IoMode, RowCacheStats, RowPath,
            IO_WORKERS, ROW_CACHE_BUDGET_BYTES,
        },
        shared_cache::{PairHandoff, SharedRowCache},
        EngramAssets, EngramHasher, EngramRawFormat, EngramRows,
    },
    hf_weights::EngramShardRef,
    mxfp4::MXFP4_BLOCK,
    shard_reader::ShardDtype,
};

// Private-use sentinel keeps a single-space token alive through Strip() instead of collapsing to empty.
const SPACE_SENTINEL: &str = "\u{e000}";
const WHITESPACE_RUN_REGEX: &str = "[ \t\r\n]+";
const SINGLE_SPACE_REGEX: &str = "^ $";
const SINGLE_SPACE: &str = " ";
const REPLACEMENT_CHAR: char = '\u{fffd}';

const MIN_NGRAM_SIZE: usize = 2;
const LAYER_RNG_SEED_PRIME: u64 = 10_007;

const SS_POOL_WORDS: usize = 4;
const SS_STATE_U32_WORDS: usize = 8;
const SS_INIT_A: u32 = 0x43b0_d7e5;
const SS_MULT_A: u32 = 0x931e_8875;
const SS_INIT_B: u32 = 0x8b51_f9dd;
const SS_MULT_B: u32 = 0x58f3_8ded;
const SS_MIX_MULT_L: u32 = 0xca01_f9dd;
const SS_MIX_MULT_R: u32 = 0x4973_f715;
const SS_XSHIFT: u32 = 16;

const PCG_DEFAULT_MULT_HI: u128 = 2_549_297_995_355_413_924;
const PCG_DEFAULT_MULT_LO: u128 = 4_865_540_595_714_422_341;
const PCG_DEFAULT_MULTIPLIER_128: u128 = (PCG_DEFAULT_MULT_HI << 64) | PCG_DEFAULT_MULT_LO;
const PCG_ROT_SHIFT: u32 = 122;
const PCG_XOR_SHIFT: u32 = 64;

const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
// Deterministic Miller-Rabin witness set exact across all 64-bit integers.
const MILLER_RABIN_BASES_U64: [u64; 7] = [2, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022];

const PACKED_NIBBLES_PER_BYTE: usize = 2;
const PACKED_BYTES_PER_MXFP4_BLOCK: usize = MXFP4_BLOCK / PACKED_NIBBLES_PER_BYTE;
const E8M0_NAN: u8 = 255;
// IEEE 754 binary32 bit pattern of 2^-127 (subnormal), matching PyTorch float8_e8m0fnu code 0.
const E8M0_ZERO_SUBNORMAL_BITS: u32 = 1 << 22;
const F32_EXP_SHIFT: u32 = 23;
const WEIGHT_IO_WORKERS: usize = IO_WORKERS;
const PAIR_SPLIT_DEFAULT_IO_WORKERS: usize = 16;
const SCALE_IO_WORKERS: usize = IO_WORKERS / 2;
const HTP8_WORLD: usize = 8;
const HTP8_ISLAND_WORLD: usize = 4;
const MIB_BYTES: usize = 1024 * 1024;
const GIB_BYTES: usize = 1024 * MIB_BYTES;
const ENGRAM_CACHE_MIB_ENV: &str = "DSV41_ENGRAM_ROW_CACHE_MIB";
const ENGRAM_SHARED_CACHE_GIB_ENV: &str = "DSV41_ENGRAM_SHARED_CACHE_GIB";
const ENGRAM_SHARED_CACHE_MIB_ENV: &str = "DSV41_ENGRAM_SHARED_CACHE_MIB";
const ENGRAM_IO_WORKERS_ENV: &str = "DSV41_ENGRAM_IO_WORKERS";
const ENGRAM_IO_MODE_ENV: &str = "DSV41_ENGRAM_IO_MODE";
const ENGRAM_PAIR_SPLIT_ENV: &str = "DSV41_ENGRAM_PAIR_SPLIT";
const ENGRAM_SCALE_MMAP_ENV: &str = "DSV41_ENGRAM_SCALE_MMAP";
const ENGRAM_SCALE_WARMUP_ENV: &str = "DSV41_ENGRAM_SCALE_WARMUP";
const DEFAULT_CUDA_ENGRAM_CACHE_BYTES: usize = 512 * MIB_BYTES;
const SCALE_MMAP_WARMUP_MIN_BYTES: usize = 64 * MIB_BYTES;
const SCALE_MMAP_WARMUP_BUF_BYTES: usize = 8 * MIB_BYTES;
const SCALE_SCATTER_PAR_MIN_ROWS: usize = 4096;
const SCALE_SCATTER_WORKERS: usize = 4;
const DEFAULT_PAGE_SIZE: u64 = 4096;
#[cfg(windows)]
const WINDOWS_ALLOC_GRANULARITY: u64 = 65_536;

const FP4_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const E8M0_TABLE: [f32; 256] = {
    let mut table = [0.0f32; 256];
    table[0] = f32::from_bits(E8M0_ZERO_SUBNORMAL_BITS);
    let mut code = 1usize;
    while code < E8M0_NAN as usize {
        table[code] = f32::from_bits((code as u32) << F32_EXP_SHIFT);
        code += 1;
    }
    table[E8M0_NAN as usize] = f32::NAN;
    table
};

pub(crate) fn build_compressed_token_map(tokenizer: &Tokenizer) -> Result<(Vec<u32>, usize)> {
    let normalizer = Sequence::new(vec![
        NormalizerWrapper::from(NFKC),
        NormalizerWrapper::from(NFD),
        NormalizerWrapper::from(StripAccents),
        NormalizerWrapper::from(Lowercase),
        NormalizerWrapper::from(
            Replace::new(
                ReplacePattern::Regex(WHITESPACE_RUN_REGEX.to_owned()),
                SINGLE_SPACE,
            )
            .map_err(anyhow::Error::msg)?,
        ),
        NormalizerWrapper::from(
            Replace::new(
                ReplacePattern::Regex(SINGLE_SPACE_REGEX.to_owned()),
                SPACE_SENTINEL,
            )
            .map_err(anyhow::Error::msg)?,
        ),
        NormalizerWrapper::from(Strip::new(true, true)),
        NormalizerWrapper::from(
            Replace::new(SPACE_SENTINEL, SINGLE_SPACE).map_err(anyhow::Error::msg)?,
        ),
    ]);

    let vocab_size = tokenizer.get_vocab_size(true);
    ensure!(vocab_size > 0, "tokenizer vocabulary is empty");
    let mut key_to_new: FxHashMap<String, u32> = FxHashMap::default();
    let mut lookup = Vec::with_capacity(vocab_size);
    for token_id in 0..vocab_size {
        let id = u32::try_from(token_id).context("token id exceeds u32")?;
        let text = tokenizer.decode(&[id], false).map_err(anyhow::Error::msg)?;
        let key = if text.contains(REPLACEMENT_CHAR) {
            tokenizer
                .id_to_token(id)
                .with_context(|| format!("tokenizer has no raw token string for id {id}"))?
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .map_err(anyhow::Error::msg)?;
            if normalized.get().is_empty() {
                text
            } else {
                normalized.get().to_owned()
            }
        };
        let next_id = u32::try_from(key_to_new.len()).context("compressed vocab exceeds u32")?;
        let new_id = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(new_id);
    }
    let compressed_size = key_to_new.len();
    Ok((lookup, compressed_size))
}

fn mod_pow_u64(base: u64, mut exp: u64, modulus: u64) -> u64 {
    let m = u128::from(modulus);
    let mut acc = 1u128;
    let mut b = u128::from(base) % m;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    acc as u64
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let even = n - 1;
    let s = even.trailing_zeros();
    let d = even >> s;
    let m = u128::from(n);
    for a in MILLER_RABIN_BASES_U64 {
        if a.is_multiple_of(n) {
            continue;
        }
        let mut x = mod_pow_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((u128::from(x) * u128::from(x)) % m) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn find_next_prime(start: u64, seen: &FxHashSet<u64>) -> u64 {
    let mut candidate = start + 1;
    while !is_prime_u64(candidate) || seen.contains(&candidate) {
        candidate += 1;
    }
    candidate
}

pub(crate) fn compute_engram_primes_and_offsets(
    config: &EngramConfig,
) -> Result<(Vec<i64>, Vec<i64>)> {
    ensure!(
        config.max_ngram_size >= MIN_NGRAM_SIZE,
        "Engram max_ngram_size must be at least {MIN_NGRAM_SIZE}, got {}",
        config.max_ngram_size
    );
    ensure!(config.n_heads > 0, "Engram n_heads must be positive");
    ensure!(
        config.layer_ids.len() == config.num_embeddings.len(),
        "Engram layer_ids ({}) and num_embeddings ({}) differ in length",
        config.layer_ids.len(),
        config.num_embeddings.len()
    );
    let cols = config.hash_cols();
    let total_cols = config.layer_ids.len() * cols;
    let mut primes = Vec::with_capacity(total_cols);
    let mut offsets = Vec::with_capacity(total_cols);
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let start_floor = config.vocab_size.saturating_sub(1) as u64;
    for slot in 0..config.layer_ids.len() {
        let mut running = 0i64;
        for _ngram in 0..(config.max_ngram_size - 1) {
            let mut current = start_floor;
            for _head in 0..config.n_heads {
                current = find_next_prime(current, &seen);
                seen.insert(current);
                let p = i64::try_from(current).context("Engram prime overflows i64")?;
                offsets.push(running);
                primes.push(p);
                running = running
                    .checked_add(p)
                    .context("Engram table offset overflows i64")?;
            }
        }
        ensure!(
            running == config.num_embeddings[slot] as i64,
            "Engram primes of layer slot {slot} sum to {running}, config expects {}",
            config.num_embeddings[slot]
        );
    }
    Ok((primes, offsets))
}

fn numpy_seed_sequence_u64(seed: u64) -> [u64; 4] {
    let mut entropy = [0u32; 2];
    let entropy_len = if seed <= u64::from(u32::MAX) {
        entropy[0] = seed as u32;
        1
    } else {
        entropy[0] = seed as u32;
        entropy[1] = (seed >> 32) as u32;
        2
    };

    let mut hash_const = SS_INIT_A;
    let mut hash = |mut value: u32| -> u32 {
        value ^= hash_const;
        hash_const = hash_const.wrapping_mul(SS_MULT_A);
        value = value.wrapping_mul(hash_const);
        value ^ (value >> SS_XSHIFT)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let result = SS_MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(SS_MIX_MULT_R.wrapping_mul(y));
        result ^ (result >> SS_XSHIFT)
    };

    let mut pool = [0u32; SS_POOL_WORDS];
    for i in 0..SS_POOL_WORDS {
        pool[i] = hash(if i < entropy_len { entropy[i] } else { 0 });
    }
    for i_src in 0..SS_POOL_WORDS {
        for i_dst in 0..SS_POOL_WORDS {
            if i_src != i_dst {
                let hashed = hash(pool[i_src]);
                pool[i_dst] = mix(pool[i_dst], hashed);
            }
        }
    }

    let mut gen_const = SS_INIT_B;
    let mut words = [0u32; SS_STATE_U32_WORDS];
    for (i, word) in words.iter_mut().enumerate() {
        let mut val = pool[i % SS_POOL_WORDS] ^ gen_const;
        gen_const = gen_const.wrapping_mul(SS_MULT_B);
        val = val.wrapping_mul(gen_const);
        *word = val ^ (val >> SS_XSHIFT);
    }

    [
        u64::from(words[0]) | (u64::from(words[1]) << 32),
        u64::from(words[2]) | (u64::from(words[3]) << 32),
        u64::from(words[4]) | (u64::from(words[5]) << 32),
        u64::from(words[6]) | (u64::from(words[7]) << 32),
    ]
}

// Bit-exact match of NumPy default_rng(seed) (PCG64 XSL-RR + Lemire bounded integers).
struct NumpyPcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl NumpyPcg64 {
    fn from_seed(seed: u64) -> Self {
        let s = numpy_seed_sequence_u64(seed);
        let initstate = (u128::from(s[0]) << 64) | u128::from(s[1]);
        let initseq = (u128::from(s[2]) << 64) | u128::from(s[3]);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER_128)
            .wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let rot = (self.state >> PCG_ROT_SHIFT) as u32;
        let xored = ((self.state >> PCG_XOR_SHIFT) ^ self.state) as u64;
        xored.rotate_right(rot)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    fn bounded_uint64(&mut self, rng: u64) -> u64 {
        if rng == 0 {
            return 0;
        }
        if rng <= u64::from(u32::MAX) {
            let rng32 = rng as u32;
            if rng32 == u32::MAX {
                return u64::from(self.next_u32());
            }
            let s = rng32 + 1;
            let mut m = u64::from(self.next_u32()) * u64::from(s);
            let mut l = m as u32;
            if l < s {
                let threshold = s.wrapping_neg() % s;
                while l < threshold {
                    m = u64::from(self.next_u32()) * u64::from(s);
                    l = m as u32;
                }
            }
            return m >> 32;
        }
        if rng == u64::MAX {
            return self.next_u64();
        }
        let s = rng + 1;
        let mut m = u128::from(self.next_u64()) * u128::from(s);
        let mut l = m as u64;
        if l < s {
            let threshold = s.wrapping_neg() % s;
            while l < threshold {
                m = u128::from(self.next_u64()) * u128::from(s);
                l = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

pub(crate) fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Result<Vec<i64>> {
    ensure!(
        compressed_vocab_size > 0,
        "Engram compressed_vocab_size must be positive"
    );
    let vocab_i64 = i64::try_from(compressed_vocab_size)
        .context("Engram compressed_vocab_size overflows i64")?;
    let multiplier_bound = ((i64::MAX / vocab_i64) / 2).max(1) as u64;
    let rng_max = multiplier_bound - 1;
    let mut multipliers = Vec::with_capacity(layer_ids.len() * max_ngram_size);
    for &layer_id in layer_ids {
        let seed = LAYER_RNG_SEED_PRIME
            .checked_mul(layer_id as u64)
            .context("Engram layer RNG seed overflows u64")?;
        let mut rng = NumpyPcg64::from_seed(seed);
        for _ in 0..max_ngram_size {
            let val = rng.bounded_uint64(rng_max) as i64;
            multipliers.push(val * 2 + 1);
        }
    }
    Ok(multipliers)
}

pub(crate) fn hasher_from_hf_tokenizer(
    tokenizer: &Tokenizer,
    config: &EngramConfig,
) -> Result<EngramHasher> {
    let (token_map, compressed_vocab_size) = build_compressed_token_map(tokenizer)?;
    ensure!(
        compressed_vocab_size == config.compressed_vocab_size,
        "Engram compressed vocab size mismatch: tokenizer produced {compressed_vocab_size}, config expects {}",
        config.compressed_vocab_size
    );
    let (primes, offsets) = compute_engram_primes_and_offsets(config)?;
    let multipliers = compute_hash_multipliers(
        &config.layer_ids,
        config.max_ngram_size,
        compressed_vocab_size,
    )?;
    let layers = EngramHasher::split_layers(&primes, &offsets, &multipliers, config)?;
    EngramHasher::new(token_map, layers, config)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngramWeightFmt {
    Mxfp4,
    Fp8E4m3,
}

pub(crate) fn decode_mxfp4_row(raw_codes: &[u8], raw_e8m0: &[u8], out: &mut [f32]) -> Result<()> {
    ensure!(
        out.len().is_multiple_of(MXFP4_BLOCK)
            && raw_codes.len() * PACKED_NIBBLES_PER_BYTE == out.len()
            && raw_e8m0.len() * MXFP4_BLOCK == out.len(),
        "invalid MXFP4 row slice lengths: codes={}, scales={}, out={}",
        raw_codes.len(),
        raw_e8m0.len(),
        out.len()
    );
    for ((code_block, &e), out_block) in raw_codes
        .chunks_exact(PACKED_BYTES_PER_MXFP4_BLOCK)
        .zip(raw_e8m0)
        .zip(out.chunks_exact_mut(MXFP4_BLOCK))
    {
        ensure!(e != E8M0_NAN, "Engram MXFP4 E8M0 scale contains NaN (255)");
        let scale = E8M0_TABLE[usize::from(e)];
        for (pair, &packed) in out_block
            .chunks_exact_mut(PACKED_NIBBLES_PER_BYTE)
            .zip(code_block)
        {
            pair[0] = FP4_TABLE[usize::from(packed & 0x0F)] * scale;
            pair[1] = FP4_TABLE[usize::from(packed >> 4)] * scale;
        }
    }
    Ok(())
}

pub(crate) fn decode_fp8_e8m0_row(raw_fp8: &[u8], raw_e8m0: &[u8], out: &mut [f32]) -> Result<()> {
    ensure!(
        out.len().is_multiple_of(MXFP4_BLOCK)
            && raw_fp8.len() == out.len()
            && raw_e8m0.len() * MXFP4_BLOCK == out.len(),
        "invalid FP8 Engram row slice lengths: codes={}, scales={}, out={}",
        raw_fp8.len(),
        raw_e8m0.len(),
        out.len()
    );
    for ((code_block, &e), out_block) in raw_fp8
        .chunks_exact(MXFP4_BLOCK)
        .zip(raw_e8m0)
        .zip(out.chunks_exact_mut(MXFP4_BLOCK))
    {
        ensure!(e != E8M0_NAN, "Engram FP8 E8M0 scale contains NaN (255)");
        let scale = E8M0_TABLE[usize::from(e)];
        for (dst, &bits) in out_block.iter_mut().zip(code_block) {
            *dst = F8E4M3::from_bits(bits).to_f32() * scale;
        }
    }
    Ok(())
}

pub(crate) fn decode_raw_engram_rows(
    fmt: EngramRawFormat,
    raw: &[u8],
    row_values: usize,
    row_bytes: usize,
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        row_bytes > 0
            && row_values > 0
            && raw.len().is_multiple_of(row_bytes)
            && out.len().is_multiple_of(row_values)
            && raw.len() / row_bytes == out.len() / row_values,
        "invalid raw Engram decode buffer sizes: raw={}, row_bytes={}, out={}, row_values={}",
        raw.len(),
        row_bytes,
        out.len(),
        row_values
    );
    match fmt {
        EngramRawFormat::Mxfp4E8m0 => {
            let weight_bytes = row_values / PACKED_NIBBLES_PER_BYTE;
            let scale_bytes = row_values / MXFP4_BLOCK;
            ensure!(
                row_bytes >= weight_bytes + scale_bytes,
                "MXFP4 raw row stride {row_bytes} < {}",
                weight_bytes + scale_bytes
            );
            for (raw_row, out_row) in raw
                .chunks_exact(row_bytes)
                .zip(out.chunks_exact_mut(row_values))
            {
                decode_mxfp4_row(
                    &raw_row[..weight_bytes],
                    &raw_row[weight_bytes..weight_bytes + scale_bytes],
                    out_row,
                )?;
            }
        }
        EngramRawFormat::Fp8E4m3E8m0 => {
            let weight_bytes = row_values;
            let scale_bytes = row_values / MXFP4_BLOCK;
            ensure!(
                row_bytes >= weight_bytes + scale_bytes,
                "FP8 raw row stride {row_bytes} < {}",
                weight_bytes + scale_bytes
            );
            for (raw_row, out_row) in raw
                .chunks_exact(row_bytes)
                .zip(out.chunks_exact_mut(row_values))
            {
                decode_fp8_e8m0_row(
                    &raw_row[..weight_bytes],
                    &raw_row[weight_bytes..weight_bytes + scale_bytes],
                    out_row,
                )?;
            }
        }
        EngramRawFormat::Iq4Nl => {
            for (raw_row, out_row) in raw
                .chunks_exact(row_bytes)
                .zip(out.chunks_exact_mut(row_values))
            {
                decode_iq4nl(raw_row, out_row);
            }
        }
    }
    Ok(())
}

struct ScaleMmap {
    mmap: memmap2::Mmap,
    path: PathBuf,
    start: u64,
    in_map_off: usize,
    bytes: usize,
}

fn os_page_size() -> u64 {
    #[cfg(unix)]
    {
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if size > 0 {
            return size as u64;
        }
    }
    #[cfg(windows)]
    {
        return WINDOWS_ALLOC_GRANULARITY;
    }
    #[cfg(not(windows))]
    DEFAULT_PAGE_SIZE
}

impl ScaleMmap {
    fn open(path: &Path, start: u64, bytes: usize) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("cannot open Engram scale file {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("cannot stat Engram scale file {}", path.display()))?
            .len();
        let end = start
            .checked_add(bytes as u64)
            .context("Engram scale tensor end offset overflow")?;
        ensure!(
            end <= file_len,
            "Engram scale tensor range {start}..{end} exceeds file length {file_len}"
        );
        let page_size = os_page_size();
        let map_off = start - (start % page_size);
        let in_map_off = usize::try_from(start - map_off)
            .context("Engram scale mmap offset exceeds address space")?;
        let map_len = in_map_off
            .checked_add(bytes)
            .context("Engram scale mmap length overflow")?;
        // Safety: safetensors shards are immutable for the model lifetime; no host mutation or CUDA DEVICEMAP occurs.
        let mmap = unsafe {
            memmap2::MmapOptions::new()
                .offset(map_off)
                .len(map_len)
                .map(&file)
        }
        .with_context(|| format!("cannot mmap Engram scale tensor in {}", path.display()))?;
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Random);
        }
        Ok(Self {
            mmap,
            path: path.to_path_buf(),
            start,
            in_map_off,
            bytes,
        })
    }

    fn as_slice(&self) -> &[u8] {
        &self.mmap[self.in_map_off..self.in_map_off + self.bytes]
    }

    fn warm_page_cache(&self, buf: &mut [u8]) -> (usize, bool) {
        let Ok(mut file) = File::open(&self.path) else {
            return (0, false);
        };
        if file.seek(SeekFrom::Start(self.start)).is_err() {
            return (0, false);
        }
        let mut remaining = self.bytes;
        let mut read_bytes = 0usize;
        while remaining > 0 {
            let want = remaining.min(buf.len());
            match file.read(&mut buf[..want]) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    remaining -= n;
                    read_bytes += n;
                }
            }
        }
        #[cfg(unix)]
        let locked = self.mmap.lock().is_ok();
        #[cfg(not(unix))]
        let locked = false;
        (read_bytes, locked)
    }
}

fn scale_mmap_warmup_enabled() -> bool {
    match std::env::var(ENGRAM_SCALE_WARMUP_ENV) {
        Ok(value) => value != "0",
        Err(_) => true,
    }
}

fn scatter_mmap_scales_range(
    rows: &[i64],
    dst: &mut [u8],
    scale_slice: &[u8],
    raw_row_bytes: usize,
    weight_bytes: usize,
    scale_bytes: usize,
) {
    let pad_start = weight_bytes + scale_bytes;
    for (&row, dst_row) in rows.iter().zip(dst.chunks_exact_mut(raw_row_bytes)) {
        let s_start = row as usize * scale_bytes;
        dst_row[weight_bytes..pad_start]
            .copy_from_slice(&scale_slice[s_start..s_start + scale_bytes]);
        if pad_start < raw_row_bytes {
            dst_row[pad_start..].fill(0);
        }
    }
}

fn scatter_mmap_scales(
    rows: &[i64],
    dst: &mut [u8],
    scale_slice: &[u8],
    raw_row_bytes: usize,
    weight_bytes: usize,
    scale_bytes: usize,
) {
    if rows.len() < SCALE_SCATTER_PAR_MIN_ROWS {
        scatter_mmap_scales_range(
            rows,
            dst,
            scale_slice,
            raw_row_bytes,
            weight_bytes,
            scale_bytes,
        );
        return;
    }
    let chunk_rows = rows.len().div_ceil(SCALE_SCATTER_WORKERS);
    std::thread::scope(|scope| {
        for (row_chunk, dst_chunk) in rows
            .chunks(chunk_rows)
            .zip(dst.chunks_mut(chunk_rows * raw_row_bytes))
        {
            scope.spawn(move || {
                scatter_mmap_scales_range(
                    row_chunk,
                    dst_chunk,
                    scale_slice,
                    raw_row_bytes,
                    weight_bytes,
                    scale_bytes,
                );
            });
        }
    });
}

enum ScaleSource {
    Mmap(ScaleMmap),
    Reader { reader: usize, start: u64 },
}

struct SlotPlane {
    weight_reader: usize,
    scale_source: ScaleSource,
    weight_start: u64,
    weight_row_bytes: usize,
    fmt: EngramWeightFmt,
    len: usize,
}

struct ReaderSpec {
    path: PathBuf,
    probe: u64,
    row_bytes: usize,
    is_weight: bool,
    weight_share: usize,
}

pub(crate) struct SafetensorsEngramTable {
    readers: Vec<BlockReader>,
    reader_is_weight: Vec<bool>,
    slots: Vec<Option<SlotPlane>>,
    scale_row_bytes: usize,
    raw_row_bytes: usize,
    row_values: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct EngramDistCtx<'a> {
    pub(crate) comm: &'a Arc<Comm>,
    pub(crate) device: &'a Device,
    pub(crate) tp: TpPlan,
}

pub(crate) struct TableOpenOptions<'a> {
    pub(crate) spec: Option<SegmentSpec>,
    pub(crate) budget_bytes: usize,
    pub(crate) use_scale_mmap: bool,
    pub(crate) shared_cache_bytes: usize,
    pub(crate) weight_io_workers: usize,
    pub(crate) io_mode: IoMode,
    pub(crate) pair_split: bool,
    pub(crate) dist: Option<EngramDistCtx<'a>>,
}

fn optional_env(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error).context(name.to_owned()),
    }
}

fn parse_engram_cache_budget_bytes(value: Option<&str>) -> Result<usize> {
    let default = if cfg!(feature = "cuda") {
        DEFAULT_CUDA_ENGRAM_CACHE_BYTES
    } else {
        ROW_CACHE_BUDGET_BYTES
    };
    let Some(raw) = value else {
        return Ok(default);
    };
    let mib: usize = raw.parse().with_context(|| {
        format!("{ENGRAM_CACHE_MIB_ENV} must be a positive integer MiB value, got {raw:?}")
    })?;
    ensure!(
        mib > 0,
        "{ENGRAM_CACHE_MIB_ENV} must be at least 1 MiB, got {mib}"
    );
    mib.checked_mul(MIB_BYTES)
        .with_context(|| format!("{ENGRAM_CACHE_MIB_ENV}={mib} overflows byte budget"))
}

fn engram_cache_budget_bytes() -> Result<usize> {
    let value = optional_env(ENGRAM_CACHE_MIB_ENV)?;
    parse_engram_cache_budget_bytes(value.as_deref())
}

fn parse_shared_cache_budget_bytes(gib: Option<&str>, mib: Option<&str>) -> Result<usize> {
    ensure!(
        !(gib.is_some() && mib.is_some()),
        "cannot set both {ENGRAM_SHARED_CACHE_GIB_ENV} and {ENGRAM_SHARED_CACHE_MIB_ENV}"
    );
    if let Some(raw) = gib {
        let val: usize = raw.parse().with_context(|| {
            format!(
                "{ENGRAM_SHARED_CACHE_GIB_ENV} must be a non-negative integer GiB value, got {raw:?}"
            )
        })?;
        return val
            .checked_mul(GIB_BYTES)
            .with_context(|| format!("{ENGRAM_SHARED_CACHE_GIB_ENV}={val} overflows byte budget"));
    }
    if let Some(raw) = mib {
        let val: usize = raw.parse().with_context(|| {
            format!(
                "{ENGRAM_SHARED_CACHE_MIB_ENV} must be a non-negative integer MiB value, got {raw:?}"
            )
        })?;
        return val
            .checked_mul(MIB_BYTES)
            .with_context(|| format!("{ENGRAM_SHARED_CACHE_MIB_ENV}={val} overflows byte budget"));
    }
    Ok(0)
}

fn parse_io_workers(value: Option<&str>, pair_split: bool) -> Result<usize> {
    let Some(raw) = value else {
        return Ok(if pair_split {
            PAIR_SPLIT_DEFAULT_IO_WORKERS
        } else {
            WEIGHT_IO_WORKERS
        });
    };
    let workers: usize = raw.parse().with_context(|| {
        format!("{ENGRAM_IO_WORKERS_ENV} must be a positive integer, got {raw:?}")
    })?;
    ensure!(
        workers > 0,
        "{ENGRAM_IO_WORKERS_ENV} must be at least 1, got {workers}"
    );
    Ok(workers)
}

fn parse_io_mode(value: Option<&str>) -> Result<IoMode> {
    match value {
        None | Some("direct") => Ok(IoMode::Direct),
        Some("pagecache") => Ok(IoMode::PageCache),
        Some(other) => {
            anyhow::bail!("{ENGRAM_IO_MODE_ENV} must be \"direct\" or \"pagecache\", got {other:?}")
        }
    }
}

fn parse_pair_split_enabled(value: Option<&str>, is_htp8: bool) -> Result<bool> {
    match value {
        None | Some("1") => Ok(is_htp8),
        Some("0") => Ok(false),
        Some(other) => anyhow::bail!("{ENGRAM_PAIR_SPLIT_ENV} must be 0 or 1, got {other:?}"),
    }
}

fn parse_scale_mmap_enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => anyhow::bail!("{ENGRAM_SCALE_MMAP_ENV} must be 0 or 1, got {other:?}"),
    }
}

fn scale_mmap_enabled() -> Result<bool> {
    let value = optional_env(ENGRAM_SCALE_MMAP_ENV)?;
    parse_scale_mmap_enabled(value.as_deref())
}

impl<'a> TableOpenOptions<'a> {
    fn from_env(spec: Option<SegmentSpec>, dist: Option<EngramDistCtx<'a>>) -> Result<Self> {
        let is_htp8 = dist
            .is_some_and(|d| d.tp.world == HTP8_WORLD && d.tp.island_world == HTP8_ISLAND_WORLD);
        let pair_split_raw = optional_env(ENGRAM_PAIR_SPLIT_ENV)?;
        let pair_split = parse_pair_split_enabled(pair_split_raw.as_deref(), is_htp8)?;
        let shared_gib = optional_env(ENGRAM_SHARED_CACHE_GIB_ENV)?;
        let shared_mib = optional_env(ENGRAM_SHARED_CACHE_MIB_ENV)?;
        let shared_cache_bytes =
            parse_shared_cache_budget_bytes(shared_gib.as_deref(), shared_mib.as_deref())?;
        let workers_raw = optional_env(ENGRAM_IO_WORKERS_ENV)?;
        let weight_io_workers = parse_io_workers(workers_raw.as_deref(), pair_split)?;
        let io_mode_raw = optional_env(ENGRAM_IO_MODE_ENV)?;
        let io_mode = parse_io_mode(io_mode_raw.as_deref())?;
        Ok(Self {
            spec,
            budget_bytes: engram_cache_budget_bytes()?,
            use_scale_mmap: scale_mmap_enabled()?,
            shared_cache_bytes,
            weight_io_workers,
            io_mode,
            pair_split,
            dist,
        })
    }
}

impl SafetensorsEngramTable {
    pub(crate) fn open(refs: &[EngramShardRef], config: &EngramConfig) -> Result<Self> {
        let opts = TableOpenOptions::from_env(None, None)?;
        Self::open_configured(refs, config, opts)
    }

    pub(crate) fn open_for_segment(
        refs: &[EngramShardRef],
        config: &EngramConfig,
        spec: SegmentSpec,
    ) -> Result<Self> {
        let opts = TableOpenOptions::from_env(Some(spec), None)?;
        Self::open_configured(refs, config, opts)
    }

    pub(crate) fn open_with_budget(
        refs: &[EngramShardRef],
        config: &EngramConfig,
        spec: Option<SegmentSpec>,
        budget_bytes: usize,
    ) -> Result<Self> {
        Self::open_with_options(refs, config, spec, budget_bytes, scale_mmap_enabled()?)
    }

    pub(crate) fn open_with_options(
        refs: &[EngramShardRef],
        config: &EngramConfig,
        spec: Option<SegmentSpec>,
        budget_bytes: usize,
        use_scale_mmap: bool,
    ) -> Result<Self> {
        Self::open_configured(
            refs,
            config,
            TableOpenOptions {
                spec,
                budget_bytes,
                use_scale_mmap,
                shared_cache_bytes: 0,
                weight_io_workers: WEIGHT_IO_WORKERS,
                io_mode: IoMode::Direct,
                pair_split: false,
                dist: None,
            },
        )
    }

    pub(crate) fn open_configured(
        refs: &[EngramShardRef],
        config: &EngramConfig,
        opts: TableOpenOptions<'_>,
    ) -> Result<Self> {
        ensure!(
            config.head_dim > 0 && config.head_dim.is_multiple_of(MXFP4_BLOCK),
            "Engram head_dim {} must be a non-zero multiple of {MXFP4_BLOCK}",
            config.head_dim
        );
        ensure!(
            config.layer_ids.len() == config.num_embeddings.len(),
            "Engram layer_ids ({}) and num_embeddings ({}) differ in length",
            config.layer_ids.len(),
            config.num_embeddings.len()
        );

        let is_htp8 = opts
            .dist
            .is_some_and(|d| d.tp.world == HTP8_WORLD && d.tp.island_world == HTP8_ISLAND_WORLD);
        let pair_split_active = opts.pair_split && is_htp8;

        let scale_row_bytes = config.head_dim / MXFP4_BLOCK;
        let scale_entry_cost = per_row_cache_bytes(scale_row_bytes);

        let mut reader_specs: Vec<ReaderSpec> = Vec::new();
        let mut reader_index: FxHashMap<(Option<usize>, PathBuf, usize, bool), usize> =
            FxHashMap::default();
        let mut slots = Vec::with_capacity(config.layer_ids.len());

        let mut register_reader = |slot: usize,
                                   path: PathBuf,
                                   probe: u64,
                                   row_bytes: usize,
                                   is_weight: bool,
                                   cost: usize|
         -> usize {
            // Keep one dedicated weight reader per slot under pair-split so parallel decode fetches never reorder.
            let slot_key = (is_weight && pair_split_active).then_some(slot);
            let key = (slot_key, path.clone(), row_bytes, is_weight);
            if let Some(&idx) = reader_index.get(&key) {
                reader_specs[idx].weight_share += cost;
                return idx;
            }
            let idx = reader_specs.len();
            reader_specs.push(ReaderSpec {
                path,
                probe,
                row_bytes,
                is_weight,
                weight_share: cost,
            });
            reader_index.insert(key, idx);
            idx
        };

        for (slot, (&layer, &expected_rows)) in config
            .layer_ids
            .iter()
            .zip(&config.num_embeddings)
            .enumerate()
        {
            if opts.spec.is_some_and(|s| !s.contains(layer)) {
                slots.push(None);
                continue;
            }
            ensure!(
                expected_rows > 0,
                "Engram slot {slot} (layer {layer}) has zero rows"
            );
            let mut matching = refs.iter().filter(|r| r.layer == layer);
            let shard_ref = matching
                .next()
                .with_context(|| format!("missing safetensors Engram table for layer {layer}"))?;
            ensure!(
                matching.next().is_none(),
                "duplicate safetensors Engram table entries for layer {layer}"
            );
            let (fmt, weight_row_bytes) = match shard_ref.weight.dtype {
                ShardDtype::U8 | ShardDtype::I8 => (
                    EngramWeightFmt::Mxfp4,
                    config.head_dim / PACKED_NIBBLES_PER_BYTE,
                ),
                ShardDtype::F8E4M3 => (EngramWeightFmt::Fp8E4m3, config.head_dim),
                other => {
                    anyhow::bail!(
                        "`{}` must have dtype F8_E4M3, U8 or I8, got {:?}",
                        shard_ref.weight_name,
                        other
                    );
                }
            };
            let weight_entry_cost = per_row_cache_bytes(weight_row_bytes);
            ensure!(
                shard_ref.weight.shape == [expected_rows, weight_row_bytes]
                    && shard_ref.weight.bytes == (expected_rows * weight_row_bytes) as u64,
                "`{}` has shape {:?} ({} bytes), expected [{expected_rows}, {weight_row_bytes}]",
                shard_ref.weight_name,
                shard_ref.weight.shape,
                shard_ref.weight.bytes
            );

            let scale_loc = shard_ref.scale.as_ref().with_context(|| {
                format!(
                    "missing scale tensor `layers.{layer}.engram.embed.scale` for `{}`",
                    shard_ref.weight_name
                )
            })?;
            let scale_path = shard_ref.scale_file_path.as_ref().with_context(|| {
                format!("missing shard file path for `layers.{layer}.engram.embed.scale`")
            })?;
            let scale_name = shard_ref
                .scale_name
                .as_deref()
                .unwrap_or("engram.embed.scale");
            ensure!(
                matches!(scale_loc.dtype, ShardDtype::F8E8M0 | ShardDtype::U8),
                "`{scale_name}` must have dtype F8_E8M0 or U8, got {:?}",
                scale_loc.dtype
            );
            ensure!(
                scale_loc.shape == [expected_rows, scale_row_bytes]
                    && scale_loc.bytes == (expected_rows * scale_row_bytes) as u64,
                "`{scale_name}` has shape {:?} ({} bytes), expected [{expected_rows}, {scale_row_bytes}]",
                scale_loc.shape,
                scale_loc.bytes
            );

            let weight_reader = register_reader(
                slot,
                shard_ref.file_path.clone(),
                shard_ref.weight.start,
                weight_row_bytes,
                true,
                weight_entry_cost,
            );
            let scale_bytes = expected_rows
                .checked_mul(scale_row_bytes)
                .context("Engram scale tensor byte size overflow")?;
            let scale_source = if opts.use_scale_mmap {
                match ScaleMmap::open(scale_path, scale_loc.start, scale_bytes) {
                    Ok(mmap) => ScaleSource::Mmap(mmap),
                    Err(error) => {
                        tracing::warn!(
                            "HF Engram scale mmap failed for layer {layer} ({error:#}); falling back to BlockReader"
                        );
                        let scale_reader = register_reader(
                            slot,
                            scale_path.clone(),
                            scale_loc.start,
                            scale_row_bytes,
                            false,
                            scale_entry_cost,
                        );
                        ScaleSource::Reader {
                            reader: scale_reader,
                            start: scale_loc.start,
                        }
                    }
                }
            } else {
                let scale_reader = register_reader(
                    slot,
                    scale_path.clone(),
                    scale_loc.start,
                    scale_row_bytes,
                    false,
                    scale_entry_cost,
                );
                ScaleSource::Reader {
                    reader: scale_reader,
                    start: scale_loc.start,
                }
            };

            slots.push(Some(SlotPlane {
                weight_reader,
                scale_source,
                weight_start: shard_ref.weight.start,
                weight_row_bytes,
                fmt,
                len: expected_rows,
            }));
        }

        let total_share: usize = reader_specs.iter().map(|s| s.weight_share).sum();
        ensure!(
            total_share > 0,
            "the requested segment contains no active Engram layers"
        );

        let weight_reader_count = reader_specs.iter().filter(|s| s.is_weight).count();
        let shared_per_weight = if opts.shared_cache_bytes > 0 && weight_reader_count > 0 {
            opts.shared_cache_bytes / weight_reader_count
        } else {
            0
        };

        let mut readers = Vec::with_capacity(reader_specs.len());
        let mut reader_is_weight = Vec::with_capacity(reader_specs.len());
        let mut weight_reader_idx = 0usize;
        let mut pair_split_attached = false;

        for spec in &reader_specs {
            let sub_budget = ((opts.budget_bytes as u128 * spec.weight_share as u128)
                / total_share as u128) as usize;
            let workers = if spec.is_weight {
                opts.weight_io_workers
            } else {
                SCALE_IO_WORKERS
            }
            .max(1);
            let (shared_cache, pair_handoff) = if spec.is_weight {
                let sc = if shared_per_weight > 0 {
                    let cache = match opts.dist {
                        Some(dist) if dist.tp.world > 1 => SharedRowCache::open_distributed(
                            dist.comm,
                            dist.device,
                            spec.row_bytes,
                            shared_per_weight,
                            weight_reader_idx,
                        )?,
                        _ => SharedRowCache::new_in_process(spec.row_bytes, shared_per_weight)?,
                    };
                    Some(cache)
                } else {
                    None
                };
                let ph = if pair_split_active {
                    let dist = opts.dist.expect("HTP8 pair_split requires distributed ctx");
                    let handoff = PairHandoff::open_htp8(
                        dist.comm,
                        dist.device,
                        dist.tp.island,
                        dist.tp.island_rank,
                        spec.row_bytes,
                        weight_reader_idx,
                    )?;
                    if handoff.is_some() {
                        pair_split_attached = true;
                    }
                    handoff
                } else {
                    None
                };
                weight_reader_idx += 1;
                (sc, ph)
            } else {
                (None, None)
            };
            let reader = BlockReader::open_with_config(
                &spec.path,
                spec.probe,
                BlockReaderConfig {
                    workers,
                    row_bytes: spec.row_bytes,
                    budget_bytes: sub_budget,
                    io_mode: opts.io_mode,
                    shared_cache,
                    pair_handoff,
                },
            )?;
            readers.push(reader);
            reader_is_weight.push(spec.is_weight);
        }

        let raw_row_bytes = slots
            .iter()
            .flatten()
            .map(|plane| plane.weight_row_bytes + scale_row_bytes)
            .max()
            .context("the requested segment contains no active Engram layers")?;

        let table = Self {
            readers,
            reader_is_weight,
            slots,
            scale_row_bytes,
            raw_row_bytes,
            row_values: config.head_dim,
        };
        if opts.dist.is_none_or(|d| d.tp.rank == 0) {
            if let Some(stats) = table.cache_stats() {
                let paths: Vec<RowPath> = table.readers.iter().map(BlockReader::row_path).collect();
                let shared_gib = opts.shared_cache_bytes as f64 / GIB_BYTES as f64;
                tracing::info!(
                    "HF Engram table: {} active readers ({paths:?}), io_workers={}, shared_cache={shared_gib:.2} GiB ({} row slots, {} bytes allocated), pair_split={pair_split_attached}",
                    table.readers.len(),
                    opts.weight_io_workers,
                    stats.capacity,
                    stats.allocated_bytes,
                );
            }
        }
        Ok(table)
    }

    pub(crate) fn slot_row_paths(&self, slot: usize) -> Option<(RowPath, RowPath)> {
        let plane = self.slots.get(slot)?.as_ref()?;
        let scale_path = match &plane.scale_source {
            ScaleSource::Mmap(_) => RowPath::PageCache,
            ScaleSource::Reader { reader, .. } => self.readers[*reader].row_path(),
        };
        Some((self.readers[plane.weight_reader].row_path(), scale_path))
    }

    pub(crate) fn slot_uses_scale_mmap(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|plane| matches!(plane.scale_source, ScaleSource::Mmap(_)))
    }

    fn slot_plane(&self, slot: usize) -> Result<&SlotPlane> {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .with_context(|| format!("Engram slot {slot} is not loaded in this segment"))
    }

    fn weight_offsets(&self, slot: usize, plane: &SlotPlane, rows: &[i64]) -> Result<Vec<u64>> {
        let mut offsets = Vec::with_capacity(rows.len());
        for &row in rows {
            let index = usize::try_from(row)
                .ok()
                .filter(|&index| index < plane.len)
                .with_context(|| {
                    format!(
                        "Engram row {row} is outside slot {slot} ({} rows)",
                        plane.len
                    )
                })?;
            offsets.push(plane.weight_start + (index * plane.weight_row_bytes) as u64);
        }
        Ok(offsets)
    }

    fn read_raw_planes_concurrent(
        &self,
        plane: &SlotPlane,
        weight_offsets: Vec<u64>,
        scale_reader: usize,
        scale_start: u64,
        rows: &[i64],
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut scale_offsets = Vec::with_capacity(rows.len());
        for &row in rows {
            scale_offsets.push(scale_start + (row as usize * self.scale_row_bytes) as u64);
        }
        let mut raw_weights = vec![0u8; rows.len() * plane.weight_row_bytes];
        let mut raw_scales = vec![0u8; rows.len() * self.scale_row_bytes];
        let (w_res, s_res) = std::thread::scope(|scope| {
            let w_handle = scope.spawn(|| {
                self.readers[plane.weight_reader].read_rows(weight_offsets, &mut raw_weights)
            });
            let s_res = self.readers[scale_reader].read_rows(scale_offsets, &mut raw_scales);
            let w_res = match w_handle.join() {
                Ok(res) => res,
                Err(_) => Err(anyhow::anyhow!("Engram weight read thread panicked")),
            };
            (w_res, s_res)
        });
        w_res?;
        s_res?;
        Ok((raw_weights, raw_scales))
    }
}

impl EngramRows for SafetensorsEngramTable {
    fn row_values(&self) -> usize {
        self.row_values
    }

    fn warm_host_tables(&self) {
        if !scale_mmap_warmup_enabled() {
            return;
        }
        let mmaps: Vec<&ScaleMmap> = self
            .slots
            .iter()
            .flatten()
            .filter_map(|plane| match &plane.scale_source {
                ScaleSource::Mmap(m) if m.bytes >= SCALE_MMAP_WARMUP_MIN_BYTES => Some(m),
                _ => None,
            })
            .collect();
        if mmaps.is_empty() {
            return;
        }
        let started = Instant::now();
        let mut buf = vec![0u8; SCALE_MMAP_WARMUP_BUF_BYTES];
        let mut total_bytes = 0usize;
        let mut locked_count = 0usize;
        for m in &mmaps {
            let (read_bytes, locked) = m.warm_page_cache(&mut buf);
            total_bytes += read_bytes;
            if locked {
                locked_count += 1;
            }
        }
        if total_bytes > 0 {
            tracing::info!(
                "HF Engram scale page-cache warmup finished: {:.2} GiB in {:.2}s (mlock={}/{})",
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                started.elapsed().as_secs_f64(),
                locked_count,
                mmaps.len()
            );
        }
    }

    fn cache_stats(&self) -> Option<RowCacheStats> {
        let mut total = RowCacheStats {
            hits: 0,
            misses: 0,
            unique_misses: 0,
            read_ops: 0,
            read_bytes: 0,
            rows: 0,
            capacity: 0,
            allocated_bytes: 0,
        };
        for (idx, reader) in self.readers.iter().enumerate() {
            let stats = reader.cache_stats();
            if self.reader_is_weight[idx] {
                total.hits += stats.hits;
                total.misses += stats.misses;
                total.unique_misses += stats.unique_misses;
                total.rows += stats.rows;
                total.capacity += stats.capacity;
            }
            total.read_ops += stats.read_ops;
            total.read_bytes += stats.read_bytes;
            total.allocated_bytes += stats.allocated_bytes;
        }
        Some(total)
    }

    fn read(&self, slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
        let plane = self.slot_plane(slot)?;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let weight_offsets = self.weight_offsets(slot, plane, rows)?;
        let mut out = vec![0.0f32; rows.len() * self.row_values];
        match &plane.scale_source {
            ScaleSource::Mmap(scale_mmap) => {
                let mut raw_weights = vec![0u8; rows.len() * plane.weight_row_bytes];
                self.readers[plane.weight_reader].read_rows(weight_offsets, &mut raw_weights)?;
                let scale_slice = scale_mmap.as_slice();
                let scale_bytes = self.scale_row_bytes;
                for ((w_row, &row), out_row) in raw_weights
                    .chunks_exact(plane.weight_row_bytes)
                    .zip(rows)
                    .zip(out.chunks_exact_mut(self.row_values))
                {
                    let s_start = row as usize * scale_bytes;
                    let s_row = &scale_slice[s_start..s_start + scale_bytes];
                    match plane.fmt {
                        EngramWeightFmt::Mxfp4 => decode_mxfp4_row(w_row, s_row, out_row)?,
                        EngramWeightFmt::Fp8E4m3 => decode_fp8_e8m0_row(w_row, s_row, out_row)?,
                    }
                }
            }
            ScaleSource::Reader {
                reader: scale_reader,
                start: scale_start,
            } => {
                let (raw_weights, raw_scales) = self.read_raw_planes_concurrent(
                    plane,
                    weight_offsets,
                    *scale_reader,
                    *scale_start,
                    rows,
                )?;
                for ((w_row, s_row), out_row) in raw_weights
                    .chunks_exact(plane.weight_row_bytes)
                    .zip(raw_scales.chunks_exact(self.scale_row_bytes))
                    .zip(out.chunks_exact_mut(self.row_values))
                {
                    match plane.fmt {
                        EngramWeightFmt::Mxfp4 => decode_mxfp4_row(w_row, s_row, out_row)?,
                        EngramWeightFmt::Fp8E4m3 => decode_fp8_e8m0_row(w_row, s_row, out_row)?,
                    }
                }
            }
        }
        Ok(out)
    }

    fn row_bytes(&self) -> usize {
        self.raw_row_bytes
    }

    fn raw_format(&self, slot: usize) -> EngramRawFormat {
        // Inactive PP-segment slots fall back to an active slot's format so fetchers stay uniform.
        let plane = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .or_else(|| self.slots.iter().flatten().next());
        match plane.map(|p| p.fmt) {
            Some(EngramWeightFmt::Mxfp4) => EngramRawFormat::Mxfp4E8m0,
            Some(EngramWeightFmt::Fp8E4m3) => EngramRawFormat::Fp8E4m3E8m0,
            None => EngramRawFormat::Iq4Nl,
        }
    }

    fn copy_rows(&self, slot: usize, rows: &[i64], dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == rows.len() * self.raw_row_bytes,
            "{} bytes for {} Engram rows",
            dst.len(),
            rows.len()
        );
        let plane = self.slot_plane(slot)?;
        if rows.is_empty() {
            return Ok(());
        }
        let weight_offsets = self.weight_offsets(slot, plane, rows)?;
        let weight_bytes = plane.weight_row_bytes;
        let scale_bytes = self.scale_row_bytes;
        let pad_start = weight_bytes + scale_bytes;
        match &plane.scale_source {
            ScaleSource::Mmap(scale_mmap) => {
                self.readers[plane.weight_reader].read_rows_strided(
                    &weight_offsets,
                    dst,
                    self.raw_row_bytes,
                )?;
                let scale_slice = scale_mmap.as_slice();
                scatter_mmap_scales(
                    rows,
                    dst,
                    scale_slice,
                    self.raw_row_bytes,
                    weight_bytes,
                    scale_bytes,
                );
            }
            ScaleSource::Reader {
                reader: scale_reader,
                start: scale_start,
            } => {
                let (raw_weights, raw_scales) = self.read_raw_planes_concurrent(
                    plane,
                    weight_offsets,
                    *scale_reader,
                    *scale_start,
                    rows,
                )?;
                for ((w_row, s_row), dst_row) in raw_weights
                    .chunks_exact(weight_bytes)
                    .zip(raw_scales.chunks_exact(scale_bytes))
                    .zip(dst.chunks_exact_mut(self.raw_row_bytes))
                {
                    dst_row[..weight_bytes].copy_from_slice(w_row);
                    dst_row[weight_bytes..pad_start].copy_from_slice(s_row);
                    if pad_start < self.raw_row_bytes {
                        dst_row[pad_start..].fill(0);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn open_hf_engram(
    refs: &[EngramShardRef],
    tokenizer: &Tokenizer,
    config: &EngramConfig,
    spec: SegmentSpec,
) -> Result<Option<EngramAssets>> {
    open_hf_engram_distributed(refs, tokenizer, config, spec, None)
}

pub(crate) fn open_hf_engram_distributed(
    refs: &[EngramShardRef],
    tokenizer: &Tokenizer,
    config: &EngramConfig,
    spec: SegmentSpec,
    dist: Option<EngramDistCtx<'_>>,
) -> Result<Option<EngramAssets>> {
    if !config.layer_ids.iter().any(|&layer| spec.contains(layer)) {
        return Ok(None);
    }
    let hasher = EngramHasher::from_hf_tokenizer(tokenizer, config)?;
    let opts = TableOpenOptions::from_env(Some(spec), dist)?;
    let table = SafetensorsEngramTable::open_configured(refs, config, opts)?;
    Ok(Some(EngramAssets {
        hasher,
        rows: Arc::new(table),
    }))
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use safetensors::tensor::{Dtype as SafeDtype, TensorView};

    use super::*;
    use crate::models::deepseek41::{
        engram::DEAD_TOKEN, hf_weights::scan_engram_refs, mxfp4::dequant_mxfp4_raw_reference,
        shard_reader::ShardReader,
    };

    const FLASH_LAYER0_PRIMES: [i64; 24] = [
        16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
        16_000_183, 16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289,
        16_000_307, 16_000_321, 16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403,
        16_000_409, 16_000_447, 16_000_463,
    ];
    const FLASH_LAYER1_PRIMES: [i64; 24] = [
        16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
        16_000_627, 16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729,
        16_000_759, 16_000_769, 16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841,
        16_000_877, 16_000_879, 16_000_889,
    ];

    fn synthetic_bytelevel_tokenizer() -> Tokenizer {
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
          "post_processor": null,
          "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
          "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {
              "<bos>": 0,
              "<eos>": 1,
              "<pad>": 2,
              "\u0120The": 3,
              "the": 4,
              "THE": 5,
              "\u0120\u0120the\u010a\u0109\u0120": 6,
              "caf\u00c3\u00a9": 7,
              "CAFE\u00cc\u0123": 8,
              "\u0120": 9,
              "\u0120\u0120\u0120": 10,
              "\u0109\u010a": 11,
              "\u00c4": 12,
              "\u00c5": 13,
              "\u00ef\u00ac\u0123": 14,
              "FI": 15,
              "\u00cc\u0123": 16
            },
            "merges": []
          }
        }"#;
        Tokenizer::from_str(json).expect("valid synthetic tokenizer")
    }

    #[test]
    fn flash_engram_primes_sum_to_exact_checkpoint_row_counts() -> Result<()> {
        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![384_006_168, 384_016_682],
            max_ngram_size: 4,
            vocab_size: 16_000_000,
            n_heads: 8,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 99_092,
            file: String::new(),
        };
        let (primes, offsets) = compute_engram_primes_and_offsets(&cfg)?;
        assert_eq!(primes.len(), 48);
        assert_eq!(&primes[..24], &FLASH_LAYER0_PRIMES);
        assert_eq!(&primes[24..], &FLASH_LAYER1_PRIMES);
        assert_eq!(primes[..24].iter().sum::<i64>(), 384_006_168);
        assert_eq!(primes[24..].iter().sum::<i64>(), 384_016_682);

        let mults = compute_hash_multipliers(
            &cfg.layer_ids,
            cfg.max_ngram_size,
            cfg.compressed_vocab_size,
        )?;
        let layers = EngramHasher::split_layers(&primes, &offsets, &mults, &cfg)?;
        assert_eq!(layers.len(), 2);
        Ok(())
    }

    #[test]
    fn numpy_pcg64_hash_multipliers_match_python_golden_vectors() -> Result<()> {
        let flash_ng4 = compute_hash_multipliers(&[1, 14], 4, 99_092)?;
        assert_eq!(
            flash_ng4,
            [
                76_632_096_046_245,
                4_839_876_093_313,
                35_959_672_319_349,
                73_987_337_458_391,
                67_716_810_739_261,
                51_510_806_800_915,
                30_921_347_202_721,
                82_619_226_485_591,
            ]
        );

        let flash_ng3 = compute_hash_multipliers(&[1, 14], 3, 99_092)?;
        assert_eq!(&flash_ng3[..3], &flash_ng4[..3]);
        assert_eq!(&flash_ng3[3..], &flash_ng4[4..7]);

        let misc = compute_hash_multipliers(&[0, 1, 2, 7, 14, 39], 5, 50_000)?;
        let expected_misc: [i64; 30] = [
            117_498_692_307_769,
            49_766_864_632_893,
            7_558_281_098_489,
            3_048_810_627_383,
            150_021_879_652_919,
            151_872_553_228_291,
            9_591_860_036_773,
            71_266_316_989_379,
            146_631_064_868_539,
            79_188_665_348_051,
            151_625_563_810_655,
            73_521_914_385_541,
            44_883_494_579_647,
            141_552_034_018_047,
            106_923_277_545_287,
            163_253_197_829_211,
            138_284_238_741_921,
            148_287_347_519_275,
            13_729_527_007_115,
            3_350_698_768_637,
            134_203_884_195_497,
            102_086_177_350_327,
            61_281_162_740_241,
            163_738_087_818_205,
            99_820_837_432_549,
            156_136_139_629_111,
            132_299_668_117_573,
            107_022_926_770_653,
            166_161_082_190_951,
            45_115_429_371_881,
        ];
        assert_eq!(misc, expected_misc);

        // Verify 32-bit buffered Lemire path (rng <= u32::MAX) and >32-bit seed entropy.
        let mut rng_small = NumpyPcg64::from_seed(10_007);
        let got_u32_path: Vec<u64> = (0..5).map(|_| rng_small.bounded_uint64(99)).collect();
        assert_eq!(got_u32_path, [14, 82, 61, 5, 54]);

        let mut rng_pow2_32 = NumpyPcg64::from_seed(10_007);
        let got_full_u32: Vec<u64> = (0..5)
            .map(|_| rng_pow2_32.bounded_uint64(u64::from(u32::MAX)))
            .collect();
        assert_eq!(
            got_full_u32,
            [
                644_226_611,
                3_536_058_432,
                2_662_691_893,
                223_327_894,
                2_352_731_947
            ]
        );
        Ok(())
    }

    #[test]
    fn hf_tokenizer_normalizer_collapses_equivalents_and_matches_python_ngram_hash() -> Result<()> {
        let tok = synthetic_bytelevel_tokenizer();
        let (lookup, comp_vs) = build_compressed_token_map(&tok)?;
        assert_eq!(comp_vs, 10);
        assert_eq!(lookup, [0, 1, 2, 3, 3, 3, 3, 4, 4, 5, 5, 5, 6, 7, 8, 8, 9]);

        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![660, 864],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 32,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let hasher = EngramHasher::from_hf_tokenizer(&tok, &cfg)?;
        let mut history = hasher.compress(&[0, 3, 7, 12, 14, 9])?;
        history[3] = DEAD_TOKEN;
        assert_eq!(
            hasher.rows(0, &history, 0, 6),
            [
                21, 165, 206, 392, 430, 563, 72, 135, 288, 326, 484, 536, 88, 178, 271, 373, 420,
                644, 59, 116, 300, 339, 514, 620, 71, 145, 247, 335, 491, 645, 25, 164, 210, 345,
                495, 639,
            ]
        );
        assert_eq!(
            hasher.rows(1, &history, 0, 6),
            [
                98, 167, 284, 407, 659, 772, 2, 169, 295, 542, 697, 759, 62, 249, 387, 529, 694,
                829, 84, 201, 374, 446, 608, 842, 48, 216, 361, 480, 706, 786, 53, 225, 376, 423,
                594, 731,
            ]
        );

        let mut bad_cfg = cfg;
        bad_cfg.compressed_vocab_size += 1;
        assert!(EngramHasher::from_hf_tokenizer(&tok, &bad_cfg).is_err());
        Ok(())
    }

    #[test]
    fn multi_shard_safetensors_engram_table_decodes_mxfp4_and_caches_rows() -> Result<()> {
        let tok = synthetic_bytelevel_tokenizer();
        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![660, 864],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };

        let weight_cols = cfg.head_dim / PACKED_NIBBLES_PER_BYTE;
        let scale_cols = cfg.head_dim / MXFP4_BLOCK;
        let make_plane = |rows: usize, seed0: u64| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>)> {
            let mut seed = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 33) as u8
            };
            let mut codes = Vec::with_capacity(rows * weight_cols);
            for i in 0..(rows * weight_cols) {
                // Force every nibble 0..16 (including negative zero 0x8) to appear deterministically.
                let b = if i < 16 {
                    (i as u8) | (((15 - i) as u8) << 4)
                } else {
                    next()
                };
                codes.push(b);
            }
            let mut scales = Vec::with_capacity(rows * scale_cols);
            for i in 0..(rows * scale_cols) {
                // Include code 0 (2^-127 subnormal), 1, 126, 127, 128, and high exponents.
                let e = match i {
                    0 => 0,
                    1 => 1,
                    2 => 126,
                    3 => 127,
                    4 => 128,
                    5 => 254,
                    _ => 115 + (next() % 25),
                };
                scales.push(e);
            }
            let reference = dequant_mxfp4_raw_reference(&codes, &scales, rows, cfg.head_dim)?;
            Ok((codes, scales, reference))
        };

        let (w0, s0, ref0) = make_plane(cfg.num_embeddings[0], 101)?;
        let (w1, s1, ref1) = make_plane(cfg.num_embeddings[1], 202)?;

        let dir = tempfile::tempdir()?;
        let shard0 = dir.path().join("model-00047-of-00048.safetensors");
        let shard1 = dir.path().join("model-00048-of-00048.safetensors");
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(SafeDtype::I8, vec![cfg.num_embeddings[0], weight_cols], &w0)?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(
                        SafeDtype::F8_E8M0,
                        vec![cfg.num_embeddings[0], scale_cols],
                        &s0,
                    )?,
                ),
            ],
            None,
            &shard0,
        )?;
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.14.engram.embed.weight",
                    TensorView::new(SafeDtype::U8, vec![cfg.num_embeddings[1], weight_cols], &w1)?,
                ),
                (
                    "layers.14.engram.embed.scale",
                    TensorView::new(SafeDtype::U8, vec![cfg.num_embeddings[1], scale_cols], &s1)?,
                ),
            ],
            None,
            &shard1,
        )?;

        let reader = ShardReader::open(&[shard0, shard1])?;
        let refs = scan_engram_refs(&reader)?;
        assert_eq!(refs.len(), 2);

        let mxfp4_raw_bytes = weight_cols + scale_cols;
        let table = SafetensorsEngramTable::open(&refs, &cfg)?;
        assert_eq!(table.row_values(), cfg.head_dim);
        assert_eq!(table.row_bytes(), mxfp4_raw_bytes);
        assert_eq!(table.raw_format(0), EngramRawFormat::Mxfp4E8m0);
        assert_eq!(table.raw_format(1), EngramRawFormat::Mxfp4E8m0);
        assert!(table.copy_rows(0, &[0], &mut []).is_err());

        let init_stats = table.cache_stats().expect("cache stats");
        assert!(init_stats.allocated_bytes <= engram_cache_budget_bytes()?);
        assert!(table.slot_row_paths(0).is_some());
        assert!(table.slot_row_paths(1).is_some());

        for (slot, (rows_total, expected)) in [
            (0usize, (cfg.num_embeddings[0], &ref0)),
            (1usize, (cfg.num_embeddings[1], &ref1)),
        ] {
            let mut wanted: Vec<i64> = (0..120).map(|i| ((i * 37) % rows_total) as i64).collect();
            wanted.push(0);
            wanted.push((rows_total - 1) as i64);
            let before = table.cache_stats().unwrap();
            let got = table.read(slot, &wanted)?;
            let cold = table.cache_stats().unwrap();
            assert!(cold.misses > before.misses);
            assert!(cold.read_bytes > before.read_bytes);

            for (i, &r) in wanted.iter().enumerate() {
                let row = r as usize;
                let got_row = &got[i * cfg.head_dim..(i + 1) * cfg.head_dim];
                let want_row = &expected[row * cfg.head_dim..(row + 1) * cfg.head_dim];
                for (col, (&g, &w)) in got_row.iter().zip(want_row).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "slot {slot} row {row} col {col}: got {g} ({:#x}), want {w} ({:#x})",
                        g.to_bits(),
                        w.to_bits()
                    );
                }
            }

            let mut raw = vec![0u8; wanted.len() * table.row_bytes()];
            table.copy_rows(slot, &wanted, &mut raw)?;
            let after_copy = table.cache_stats().unwrap();
            assert_eq!(after_copy.hits - cold.hits, wanted.len() as u64);
            let mut decoded = vec![0.0f32; wanted.len() * cfg.head_dim];
            decode_raw_engram_rows(
                table.raw_format(slot),
                &raw,
                cfg.head_dim,
                table.row_bytes(),
                &mut decoded,
            )?;
            assert_eq!(
                decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let got_warm = table.read(slot, &wanted)?;
            let warm = table.cache_stats().unwrap();
            assert_eq!(warm.hits - after_copy.hits, wanted.len() as u64);
            assert_eq!(warm.misses, cold.misses);
            assert_eq!(warm.read_ops, cold.read_ops);
            assert_eq!(warm.read_bytes, cold.read_bytes);
            assert_eq!(got_warm.len(), got.len());

            assert!(table.read(slot, &[rows_total as i64]).is_err());
            assert!(table.read(slot, &[-1]).is_err());
            assert!(table
                .copy_rows(slot, &[rows_total as i64], &mut vec![0u8; mxfp4_raw_bytes])
                .is_err());
            assert!(table
                .copy_rows(slot, &[-1], &mut vec![0u8; mxfp4_raw_bytes])
                .is_err());
        }

        // NaN scale (255) must be rejected cleanly.
        let mut nan_out = [0.0f32; 32];
        assert!(decode_mxfp4_row(&[0u8; 16], &[E8M0_NAN], &mut nan_out).is_err());

        // Segment without Engram layers returns Ok(None) without opening readers.
        let no_engram_seg = SegmentSpec {
            layer_start: 20,
            layer_end: 40,
            has_embed: false,
            has_head: true,
        };
        assert!(open_hf_engram(&refs, &tok, &cfg, no_engram_seg)?.is_none());

        // Segment covering only layer 14 opens only slot 1 and rejects slot 0 reads.
        let late_seg = SegmentSpec {
            layer_start: 10,
            layer_end: 20,
            has_embed: false,
            has_head: false,
        };
        let assets = open_hf_engram(&refs, &tok, &cfg, late_seg)?.expect("slot 1 assets");
        assert_eq!(assets.rows.row_bytes(), mxfp4_raw_bytes);
        assert_eq!(assets.rows.raw_format(0), EngramRawFormat::Mxfp4E8m0);
        assert_eq!(assets.rows.raw_format(1), EngramRawFormat::Mxfp4E8m0);
        assert!(assets.rows.read(0, &[0]).is_err());
        assert!(assets
            .rows
            .copy_rows(0, &[0], &mut vec![0u8; mxfp4_raw_bytes])
            .is_err());
        let slot1_row0 = assets.rows.read(1, &[0])?;
        assert_eq!(slot1_row0.len(), cfg.head_dim);
        for (&g, &w) in slot1_row0.iter().zip(&ref1[..cfg.head_dim]) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
        let mut slot1_raw = vec![0u8; mxfp4_raw_bytes];
        assets.rows.copy_rows(1, &[0], &mut slot1_raw)?;
        let mut slot1_decoded = vec![0.0f32; cfg.head_dim];
        decode_raw_engram_rows(
            assets.rows.raw_format(1),
            &slot1_raw,
            cfg.head_dim,
            assets.rows.row_bytes(),
            &mut slot1_decoded,
        )?;
        assert_eq!(
            slot1_decoded
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            slot1_row0.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn safetensors_engram_table_decodes_fp8_e4m3_rows_and_caches() -> Result<()> {
        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![128, 96],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let scale_cols = cfg.head_dim / MXFP4_BLOCK;
        let make_fp8_plane = |rows: usize, seed0: u64| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
            let mut seed = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 33) as u8
            };
            let mut codes = Vec::with_capacity(rows * cfg.head_dim);
            for _ in 0..(rows * cfg.head_dim) {
                let mut b = next();
                if (b & 0x7F) == 0x7F {
                    b &= 0xFE;
                }
                codes.push(b);
            }
            let mut scales = Vec::with_capacity(rows * scale_cols);
            for i in 0..(rows * scale_cols) {
                let e = if i == 0 { 0 } else { 118 + (next() % 20) };
                scales.push(e);
            }
            let mut expected = vec![0.0f32; rows * cfg.head_dim];
            for r in 0..rows {
                decode_fp8_e8m0_row(
                    &codes[r * cfg.head_dim..(r + 1) * cfg.head_dim],
                    &scales[r * scale_cols..(r + 1) * scale_cols],
                    &mut expected[r * cfg.head_dim..(r + 1) * cfg.head_dim],
                )
                .unwrap();
            }
            (codes, scales, expected)
        };

        let (w0, s0, ref0) = make_fp8_plane(cfg.num_embeddings[0], 303);
        let (w1, s1, ref1) = make_fp8_plane(cfg.num_embeddings[1], 404);
        let dir = tempfile::tempdir()?;
        let shard0 = dir.path().join("model-00047-of-00048.safetensors");
        let shard1 = dir.path().join("model-00048-of-00048.safetensors");
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(
                        SafeDtype::F8_E4M3,
                        vec![cfg.num_embeddings[0], cfg.head_dim],
                        &w0,
                    )?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(
                        SafeDtype::F8_E8M0,
                        vec![cfg.num_embeddings[0], scale_cols],
                        &s0,
                    )?,
                ),
            ],
            None,
            &shard0,
        )?;
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.14.engram.embed.weight",
                    TensorView::new(
                        SafeDtype::F8_E4M3,
                        vec![cfg.num_embeddings[1], cfg.head_dim],
                        &w1,
                    )?,
                ),
                (
                    "layers.14.engram.embed.scale",
                    TensorView::new(
                        SafeDtype::F8_E8M0,
                        vec![cfg.num_embeddings[1], scale_cols],
                        &s1,
                    )?,
                ),
            ],
            None,
            &shard1,
        )?;

        let fp8_raw_bytes = cfg.head_dim + scale_cols;
        let reader = ShardReader::open(&[shard0, shard1])?;
        let refs = scan_engram_refs(&reader)?;
        let table = SafetensorsEngramTable::open(&refs, &cfg)?;
        assert_eq!(table.row_bytes(), fp8_raw_bytes);
        assert_eq!(table.raw_format(0), EngramRawFormat::Fp8E4m3E8m0);
        assert_eq!(table.raw_format(1), EngramRawFormat::Fp8E4m3E8m0);
        let picks0 = [0i64, 7, 127];
        let got0 = table.read(0, &picks0)?;
        for (i, &r) in picks0.iter().enumerate() {
            let r = r as usize;
            assert_eq!(
                &got0[i * cfg.head_dim..(i + 1) * cfg.head_dim],
                &ref0[r * cfg.head_dim..(r + 1) * cfg.head_dim]
            );
        }
        let mut raw0 = vec![0u8; picks0.len() * table.row_bytes()];
        table.copy_rows(0, &picks0, &mut raw0)?;
        let mut dec0 = vec![0.0f32; picks0.len() * cfg.head_dim];
        decode_raw_engram_rows(
            table.raw_format(0),
            &raw0,
            cfg.head_dim,
            table.row_bytes(),
            &mut dec0,
        )?;
        assert_eq!(
            dec0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got0.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let picks1 = [0i64, 95];
        let got1 = table.read(1, &picks1)?;
        for (i, &r) in picks1.iter().enumerate() {
            let r = r as usize;
            assert_eq!(
                &got1[i * cfg.head_dim..(i + 1) * cfg.head_dim],
                &ref1[r * cfg.head_dim..(r + 1) * cfg.head_dim]
            );
        }
        let mut raw1 = vec![0u8; picks1.len() * table.row_bytes()];
        table.copy_rows(1, &picks1, &mut raw1)?;
        let mut dec1 = vec![0.0f32; picks1.len() * cfg.head_dim];
        decode_raw_engram_rows(
            table.raw_format(1),
            &raw1,
            cfg.head_dim,
            table.row_bytes(),
            &mut dec1,
        )?;
        assert_eq!(
            dec1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        table.copy_rows(0, &[], &mut [])?;
        let mut nan_out = [0.0f32; 32];
        assert!(decode_fp8_e8m0_row(&[0u8; 32], &[E8M0_NAN], &mut nan_out).is_err());
        Ok(())
    }

    #[test]
    fn mixed_format_safetensors_engram_table_packs_and_decodes_copy_rows() -> Result<()> {
        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![16, 16],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let mxfp4_w_cols = cfg.head_dim / PACKED_NIBBLES_PER_BYTE;
        let scale_cols = cfg.head_dim / MXFP4_BLOCK;
        let rows0 = cfg.num_embeddings[0];
        let rows1 = cfg.num_embeddings[1];
        let w0: Vec<u8> = (0..rows0 * mxfp4_w_cols)
            .map(|i| ((i % 16) as u8) | ((((15 - i % 16) & 0x0f) as u8) << 4))
            .collect();
        let s0: Vec<u8> = (0..rows0 * scale_cols)
            .map(|i| if i == 0 { 0 } else { 120 + (i % 16) as u8 })
            .collect();
        let w1: Vec<u8> = (0..rows1 * cfg.head_dim)
            .map(|i| {
                let b = (i * 29) as u8;
                if (b & 0x7f) == 0x7f {
                    0x80
                } else {
                    b
                }
            })
            .collect();
        let s1: Vec<u8> = (0..rows1 * scale_cols)
            .map(|i| if i == 0 { 0 } else { 118 + (i % 20) as u8 })
            .collect();

        let dir = tempfile::tempdir()?;
        let shard = dir.path().join("model-mixed.safetensors");
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(SafeDtype::U8, vec![rows0, mxfp4_w_cols], &w0)?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(SafeDtype::F8_E8M0, vec![rows0, scale_cols], &s0)?,
                ),
                (
                    "layers.14.engram.embed.weight",
                    TensorView::new(SafeDtype::F8_E4M3, vec![rows1, cfg.head_dim], &w1)?,
                ),
                (
                    "layers.14.engram.embed.scale",
                    TensorView::new(SafeDtype::F8_E8M0, vec![rows1, scale_cols], &s1)?,
                ),
            ],
            None,
            &shard,
        )?;

        let reader = ShardReader::open(&[shard])?;
        let refs = scan_engram_refs(&reader)?;
        let table = SafetensorsEngramTable::open(&refs, &cfg)?;
        assert_eq!(table.row_bytes(), cfg.head_dim + scale_cols);
        assert_eq!(table.raw_format(0), EngramRawFormat::Mxfp4E8m0);
        assert_eq!(table.raw_format(1), EngramRawFormat::Fp8E4m3E8m0);

        for slot in [0usize, 1] {
            let picks = [0i64, 5, 15, 0];
            let expected = table.read(slot, &picks)?;
            let mut raw = vec![0xffu8; picks.len() * table.row_bytes()];
            table.copy_rows(slot, &picks, &mut raw)?;
            if slot == 0 {
                for row in raw.chunks_exact(table.row_bytes()) {
                    assert!(row[mxfp4_w_cols + scale_cols..].iter().all(|&b| b == 0));
                }
            }
            let mut decoded = vec![0.0f32; picks.len() * cfg.head_dim];
            decode_raw_engram_rows(
                table.raw_format(slot),
                &raw,
                cfg.head_dim,
                table.row_bytes(),
                &mut decoded,
            )?;
            assert_eq!(
                decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn fp8_e4m3_and_e8m0_bit_patterns_match_reference_decoder() {
        let e8m0_bits_ref = |e: u8| -> f32 {
            if e == 0 {
                f32::from_bits(1u32 << 22)
            } else if e == E8M0_NAN {
                f32::from_bits(0x7fc0_0000)
            } else {
                f32::from_bits(u32::from(e) << F32_EXP_SHIFT)
            }
        };
        let fp8_bits_ref = |b: u8| -> f32 {
            let sign = u32::from(b >> 7);
            let exp = u32::from((b >> 3) & 0xF);
            let mant = u32::from(b & 0x7);
            if exp == 15 && mant == 7 {
                return f32::from_bits((sign << 31) | 0x7fc0_0000);
            }
            if exp == 0 {
                let mag = (mant as f32) * 2.0f32.powi(-9);
                return f32::from_bits((sign << 31) | mag.to_bits());
            }
            f32::from_bits((sign << 31) | ((exp + 120) << 23) | (mant << 20))
        };

        for e in 0..=255u8 {
            let got = e8m0_bits_ref(e);
            let want = E8M0_TABLE[usize::from(e)];
            if e == E8M0_NAN {
                assert!(got.is_nan() && want.is_nan());
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "e8m0 {e}");
            }
        }
        for b in 0..=255u8 {
            let got = fp8_bits_ref(b);
            let want = F8E4M3::from_bits(b).to_f32();
            if (b & 0x7F) == 0x7F {
                assert!(got.is_nan() && want.is_nan(), "fp8 NaN {b:#04x}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "fp8 {b:#04x}");
            }
        }
        // Verify edge combinations (signed -0.0, subnormals, max normal, E8M0 code 0, code 1, code 254).
        for b in [0x00u8, 0x80, 0x01, 0x81, 0x07, 0x08, 0x38, 0x7e, 0xfe] {
            for e in [0u8, 1, 126, 127, 128, 254] {
                let got = fp8_bits_ref(b) * e8m0_bits_ref(e);
                let want = F8E4M3::from_bits(b).to_f32() * E8M0_TABLE[usize::from(e)];
                assert_eq!(got.to_bits(), want.to_bits(), "fp8 {b:#04x} e8m0 {e}");
            }
        }
    }

    #[test]
    fn engram_cache_budget_parses_env_and_respects_open_with_budget() -> Result<()> {
        let expected_default = if cfg!(feature = "cuda") {
            DEFAULT_CUDA_ENGRAM_CACHE_BYTES
        } else {
            ROW_CACHE_BUDGET_BYTES
        };
        assert_eq!(parse_engram_cache_budget_bytes(None)?, expected_default);
        assert_eq!(
            parse_engram_cache_budget_bytes(Some("2048"))?,
            2048 * MIB_BYTES
        );
        assert_eq!(parse_engram_cache_budget_bytes(Some("1"))?, MIB_BYTES);
        for bad in ["0", "-1", "", "abc", "1.5"] {
            assert!(parse_engram_cache_budget_bytes(Some(bad)).is_err());
        }

        let cfg = EngramConfig {
            layer_ids: vec![1],
            num_embeddings: vec![32],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let weight_cols = cfg.head_dim / PACKED_NIBBLES_PER_BYTE;
        let scale_cols = cfg.head_dim / MXFP4_BLOCK;
        let w = vec![0x12u8; cfg.num_embeddings[0] * weight_cols];
        let s = vec![127u8; cfg.num_embeddings[0] * scale_cols];
        let dir = tempfile::tempdir()?;
        let shard = dir.path().join("model-budget.safetensors");
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(SafeDtype::U8, vec![cfg.num_embeddings[0], weight_cols], &w)?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(
                        SafeDtype::F8_E8M0,
                        vec![cfg.num_embeddings[0], scale_cols],
                        &s,
                    )?,
                ),
            ],
            None,
            &shard,
        )?;
        let reader = ShardReader::open(&[shard])?;
        let refs = scan_engram_refs(&reader)?;
        let custom_budget = 64 * 1024;
        let table = SafetensorsEngramTable::open_with_budget(&refs, &cfg, None, custom_budget)?;
        let stats = table.cache_stats().expect("cache stats");
        assert!(stats.allocated_bytes <= custom_budget);
        Ok(())
    }

    #[test]
    fn scale_mmap_with_page_unaligned_offset_matches_block_reader_bit_for_bit() -> Result<()> {
        assert!(parse_scale_mmap_enabled(None)?);
        assert!(parse_scale_mmap_enabled(Some("1"))?);
        assert!(!parse_scale_mmap_enabled(Some("0"))?);
        for bad in ["", "true", "2", " 0"] {
            assert!(parse_scale_mmap_enabled(Some(bad)).is_err());
        }

        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![64, 49],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let mxfp4_w_cols = cfg.head_dim / PACKED_NIBBLES_PER_BYTE;
        let scale_cols = cfg.head_dim / MXFP4_BLOCK;
        let make_mxfp4 = |rows: usize, seed0: u64| -> (Vec<u8>, Vec<u8>) {
            let mut seed = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 33) as u8
            };
            let w: Vec<u8> = (0..rows * mxfp4_w_cols).map(|_| next()).collect();
            let s: Vec<u8> = (0..rows * scale_cols)
                .map(|i| if i == 0 { 0 } else { 115 + (next() % 25) })
                .collect();
            (w, s)
        };
        let make_fp8 = |rows: usize, seed0: u64| -> (Vec<u8>, Vec<u8>) {
            let mut seed = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 33) as u8
            };
            let w: Vec<u8> = (0..rows * cfg.head_dim)
                .map(|_| {
                    let b = next();
                    if (b & 0x7f) == 0x7f {
                        b & 0xfe
                    } else {
                        b
                    }
                })
                .collect();
            let s: Vec<u8> = (0..rows * scale_cols)
                .map(|i| if i == 0 { 0 } else { 118 + (next() % 20) })
                .collect();
            (w, s)
        };
        let (w0, s0) = make_mxfp4(cfg.num_embeddings[0], 505);
        let (w1, s1) = make_fp8(cfg.num_embeddings[1], 606);
        // Deterministic safetensors layout so scale tensors sit past 64 KiB and off 4 KiB boundaries.
        let pad = vec![0x3cu8; 70_003];
        let dir = tempfile::tempdir()?;
        let shard = dir.path().join("model-unaligned-scale.safetensors");
        let entries: [(&str, &str, Vec<usize>, &[u8]); 5] = [
            ("a_pad.offset", "U8", vec![pad.len()], &pad),
            (
                "layers.1.engram.embed.weight",
                "U8",
                vec![cfg.num_embeddings[0], mxfp4_w_cols],
                &w0,
            ),
            (
                "layers.1.engram.embed.scale",
                "F8_E8M0",
                vec![cfg.num_embeddings[0], scale_cols],
                &s0,
            ),
            (
                "layers.14.engram.embed.weight",
                "F8_E4M3",
                vec![cfg.num_embeddings[1], cfg.head_dim],
                &w1,
            ),
            (
                "layers.14.engram.embed.scale",
                "F8_E8M0",
                vec![cfg.num_embeddings[1], scale_cols],
                &s1,
            ),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in &entries {
            let end = offset + bytes.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut raw_file = Vec::new();
        raw_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw_file.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in &entries {
            raw_file.extend_from_slice(bytes);
        }
        std::fs::write(&shard, raw_file)?;

        let reader = ShardReader::open(std::slice::from_ref(&shard))?;
        let refs = scan_engram_refs(&reader)?;
        for r in &refs {
            let scale_start = r.scale.as_ref().unwrap().start;
            assert!(scale_start > 65_536);
            assert_ne!(scale_start % 4096, 0);
        }
        let file_len = std::fs::metadata(&shard)?.len();
        assert!(ScaleMmap::open(&shard, file_len - 4, 8).is_err());

        let budget = 256 * 1024;
        let mmap_table =
            SafetensorsEngramTable::open_with_options(&refs, &cfg, None, budget, true)?;
        let reader_table =
            SafetensorsEngramTable::open_with_options(&refs, &cfg, None, budget, false)?;

        assert!(mmap_table.slot_uses_scale_mmap(0));
        assert!(mmap_table.slot_uses_scale_mmap(1));
        assert!(!reader_table.slot_uses_scale_mmap(0));
        assert!(!reader_table.slot_uses_scale_mmap(1));
        assert_eq!(mmap_table.readers.len(), 2);
        assert_eq!(reader_table.readers.len(), 3);
        assert!(
            mmap_table.cache_stats().unwrap().capacity
                > reader_table.cache_stats().unwrap().capacity
        );

        for (slot, total_rows) in cfg.num_embeddings.iter().copied().enumerate() {
            let picks = [total_rows as i64 - 1, 0, 17, 0, 5, total_rows as i64 - 1];
            let got_mmap = mmap_table.read(slot, &picks)?;
            let got_reader = reader_table.read(slot, &picks)?;
            assert_eq!(
                got_mmap.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got_reader.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "read mismatch on slot {slot}"
            );

            let mut raw_mmap = vec![0xaau8; picks.len() * mmap_table.row_bytes()];
            let mut raw_reader = vec![0x55u8; picks.len() * reader_table.row_bytes()];
            mmap_table.copy_rows(slot, &picks, &mut raw_mmap)?;
            reader_table.copy_rows(slot, &picks, &mut raw_reader)?;
            assert_eq!(raw_mmap, raw_reader, "copy_rows mismatch on slot {slot}");
        }
        Ok(())
    }

    #[test]
    fn wave3c_engram_env_parsers_validate_modes_workers_shared_cache_and_pair_split() -> Result<()>
    {
        assert_eq!(parse_shared_cache_budget_bytes(None, None)?, 0);
        assert_eq!(parse_shared_cache_budget_bytes(Some("0"), None)?, 0);
        assert_eq!(parse_shared_cache_budget_bytes(None, Some("0"))?, 0);
        assert_eq!(
            parse_shared_cache_budget_bytes(Some("64"), None)?,
            64 * GIB_BYTES
        );
        assert_eq!(
            parse_shared_cache_budget_bytes(None, Some("512"))?,
            512 * MIB_BYTES
        );
        assert!(parse_shared_cache_budget_bytes(Some("1"), Some("1")).is_err());
        assert!(parse_shared_cache_budget_bytes(Some("abc"), None).is_err());
        assert!(parse_shared_cache_budget_bytes(None, Some("-1")).is_err());

        assert_eq!(parse_io_workers(None, false)?, WEIGHT_IO_WORKERS);
        assert_eq!(parse_io_workers(None, true)?, PAIR_SPLIT_DEFAULT_IO_WORKERS);
        assert_eq!(parse_io_workers(Some("8"), true)?, 8);
        assert!(parse_io_workers(Some("0"), false).is_err());
        assert!(parse_io_workers(Some("bad"), false).is_err());

        assert_eq!(parse_io_mode(None)?, IoMode::Direct);
        assert_eq!(parse_io_mode(Some("direct"))?, IoMode::Direct);
        assert_eq!(parse_io_mode(Some("pagecache"))?, IoMode::PageCache);
        assert!(parse_io_mode(Some("mmap")).is_err());

        assert!(parse_pair_split_enabled(None, true)?);
        assert!(!parse_pair_split_enabled(None, false)?);
        assert!(parse_pair_split_enabled(Some("1"), true)?);
        assert!(!parse_pair_split_enabled(Some("1"), false)?);
        assert!(!parse_pair_split_enabled(Some("0"), true)?);
        assert!(parse_pair_split_enabled(Some("yes"), true).is_err());
        Ok(())
    }

    #[test]
    fn safetensors_engram_table_shared_cache_and_pagecache_mode_match_reference() -> Result<()> {
        let cfg = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![32, 32],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 256,
            pad_id: 2,
            compressed_vocab_size: 10,
            file: String::new(),
        };
        let w_cols = cfg.head_dim / PACKED_NIBBLES_PER_BYTE;
        let s_cols = cfg.head_dim / MXFP4_BLOCK;
        let w0: Vec<u8> = (0..32 * w_cols)
            .map(|i| ((i * 7 + 1) % 251) as u8)
            .collect();
        let s0: Vec<u8> = (0..32 * s_cols).map(|i| 120 + (i % 12) as u8).collect();
        let w1: Vec<u8> = (0..32 * w_cols)
            .map(|i| ((i * 13 + 5) % 241) as u8)
            .collect();
        let s1: Vec<u8> = (0..32 * s_cols).map(|i| 118 + (i % 14) as u8).collect();

        let dir = tempfile::tempdir()?;
        let shard0 = dir.path().join("layer1.safetensors");
        let shard1 = dir.path().join("layer14.safetensors");
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(SafeDtype::U8, vec![32, w_cols], &w0)?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(SafeDtype::F8_E8M0, vec![32, s_cols], &s0)?,
                ),
            ],
            None,
            &shard0,
        )?;
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.14.engram.embed.weight",
                    TensorView::new(SafeDtype::U8, vec![32, w_cols], &w1)?,
                ),
                (
                    "layers.14.engram.embed.scale",
                    TensorView::new(SafeDtype::F8_E8M0, vec![32, s_cols], &s1)?,
                ),
            ],
            None,
            &shard1,
        )?;

        let reader = ShardReader::open(&[shard0, shard1])?;
        let refs = scan_engram_refs(&reader)?;
        let ref_table =
            SafetensorsEngramTable::open_with_options(&refs, &cfg, None, 256 * 1024, true)?;
        let shared_table = SafetensorsEngramTable::open_configured(
            &refs,
            &cfg,
            TableOpenOptions {
                spec: None,
                budget_bytes: 0,
                use_scale_mmap: true,
                shared_cache_bytes: 256 * 1024,
                weight_io_workers: 4,
                io_mode: IoMode::PageCache,
                pair_split: false,
                dist: None,
            },
        )?;
        assert_eq!(
            shared_table.slot_row_paths(0),
            Some((RowPath::PageCache, RowPath::PageCache))
        );
        assert_eq!(
            shared_table.slot_row_paths(1),
            Some((RowPath::PageCache, RowPath::PageCache))
        );
        let init_stats = shared_table.cache_stats().expect("stats");
        assert!(init_stats.allocated_bytes <= 256 * 1024);

        for slot in [0usize, 1] {
            let picks = [0i64, 15, 31, 15, 7];
            let mut raw_ref = vec![0u8; picks.len() * ref_table.row_bytes()];
            let mut raw_shared = vec![0u8; picks.len() * shared_table.row_bytes()];
            ref_table.copy_rows(slot, &picks, &mut raw_ref)?;
            shared_table.copy_rows(slot, &picks, &mut raw_shared)?;
            assert_eq!(raw_shared, raw_ref, "slot {slot} cold mismatch");

            let after_cold = shared_table.cache_stats().expect("stats");
            shared_table.copy_rows(slot, &picks, &mut raw_shared)?;
            let after_warm = shared_table.cache_stats().expect("stats");
            assert_eq!(after_warm.read_ops, after_cold.read_ops);
            assert_eq!(after_warm.hits - after_cold.hits, picks.len() as u64);
        }
        Ok(())
    }
}
