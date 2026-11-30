use std::{
    borrow::Cow,
    collections::{hash_map::Entry, HashMap, HashSet},
    fs::File,
    mem::{align_of, size_of},
    ops::Range,
    path::{Path, PathBuf},
};

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use candle_core::{
    quantized::{
        gguf_file::Value,
        k_quants::{
            BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ4_1, BlockQ5K, BlockQ5_0, BlockQ5_1,
            BlockQ6K, BlockQ8K, BlockQ8_0, BlockQ8_1,
        },
        GgmlDType, QStorage, QTensor,
    },
    Device, Error, Result,
};
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
#[cfg(any(feature = "v100", test))]
use rayon::prelude::*;

#[cfg(any(feature = "v100", test))]
use super::packed::TILE_ROWS;

const DEFAULT_ALIGNMENT: usize = 32;
const MAX_STRING_LENGTH: u64 = 1 << 30;
const MAX_ARRAY_ELEMENTS: u64 = 1 << 30;
const MAX_TENSOR_DIMS: u32 = 4;
const MAX_VALUE_DEPTH: usize = 64;
const SPLIT_NO: &str = "split.no";
const SPLIT_COUNT: &str = "split.count";
const SPLIT_TENSORS_COUNT: &str = "split.tensors.count";
const GENERAL_ALIGNMENT: &str = "general.alignment";
const GENERAL_TYPE: &str = "general.type";
const GENERAL_PREFIX: &str = "general.";
const SPLIT_PREFIX: &str = "split.";
const MMPROJ_TYPE: &str = "mmproj";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufEndian {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufVersion {
    V1,
    V2,
    V3,
}

impl GgufVersion {
    const fn length_prefix_size(self) -> usize {
        match self {
            Self::V1 => 4,
            Self::V2 | Self::V3 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GgufDType(u32);

impl GgufDType {
    pub const Q4_K: Self = Self(12);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const IQ2_XXS: Self = Self(16);
    pub const IQ2_XS: Self = Self(17);
    pub const IQ3_XXS: Self = Self(18);
    pub const IQ1_S: Self = Self(19);
    pub const IQ3_S: Self = Self(21);
    pub const IQ2_S: Self = Self(22);
    pub const IQ4_NL: Self = Self(20);
    pub const IQ4_XS: Self = Self(23);
    pub const IQ1_M: Self = Self(29);
    pub const Q2_0: Self = Self(42);

    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn name(self) -> &'static str {
        match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            16 => "IQ2_XXS",
            17 => "IQ2_XS",
            18 => "IQ3_XXS",
            19 => "IQ1_S",
            20 => "IQ4_NL",
            21 => "IQ3_S",
            22 => "IQ2_S",
            23 => "IQ4_XS",
            24 => "I8",
            25 => "I16",
            26 => "I32",
            27 => "I64",
            28 => "F64",
            29 => "IQ1_M",
            30 => "BF16",
            34 => "TQ1_0",
            35 => "TQ2_0",
            39 => "MXFP4",
            40 => "NVFP4",
            41 => "Q1_0",
            42 => "Q2_0",
            _ => "UNKNOWN",
        }
    }

    pub const fn block_size(self) -> Option<usize> {
        match self.0 {
            0 | 1 | 24..=28 | 30 => Some(1),
            2 | 3 | 6..=9 | 20 | 39 => Some(32),
            40 | 42 => Some(64),
            41 => Some(128),
            10..=19 | 21..=23 | 29 | 34 | 35 => Some(256),
            _ => None,
        }
    }

    pub const fn type_size(self) -> Option<usize> {
        match self.0 {
            0 => Some(4),
            1 => Some(2),
            2 => Some(18),
            3 => Some(20),
            6 => Some(22),
            7 => Some(24),
            8 => Some(34),
            9 => Some(36),
            10 => Some(84),
            11 => Some(110),
            12 => Some(144),
            13 => Some(176),
            14 => Some(210),
            15 => Some(292),
            16 => Some(66),
            17 => Some(74),
            18 => Some(98),
            19 => Some(50),
            20 => Some(18),
            21 => Some(110),
            22 => Some(82),
            23 => Some(136),
            24 => Some(1),
            25 | 30 => Some(2),
            26 => Some(4),
            27 | 28 => Some(8),
            29 => Some(56),
            34 => Some(54),
            35 => Some(66),
            39 => Some(17),
            40 => Some(36),
            41 => Some(18),
            42 => Some(18),
            _ => None,
        }
    }

    pub fn candle_dtype(self) -> Result<GgmlDType> {
        let dtype = match self.0 {
            0 => GgmlDType::F32,
            1 => GgmlDType::F16,
            2 => GgmlDType::Q4_0,
            3 => GgmlDType::Q4_1,
            6 => GgmlDType::Q5_0,
            7 => GgmlDType::Q5_1,
            8 => GgmlDType::Q8_0,
            9 => GgmlDType::Q8_1,
            10 => GgmlDType::Q2K,
            11 => GgmlDType::Q3K,
            12 => GgmlDType::Q4K,
            13 => GgmlDType::Q5K,
            14 => GgmlDType::Q6K,
            15 => GgmlDType::Q8K,
            30 => GgmlDType::BF16,
            raw => candle_core::bail!("GGUF dtype {raw} is not supported by Candle"),
        };
        Ok(dtype)
    }

    fn tensor_byte_len(self, name: &str, shape: &[usize]) -> Result<Option<usize>> {
        let (Some(block_size), Some(type_size)) = (self.block_size(), self.type_size()) else {
            return Ok(None);
        };
        let row_size = shape.last().copied().unwrap_or(1);
        if !row_size.is_multiple_of(block_size) {
            candle_core::bail!(
                "GGUF tensor `{name}` has {row_size} elements per row, not a multiple of dtype {} block size {block_size}",
                self.0
            );
        }
        let elem_count = checked_elem_count(name, shape)?;
        let blocks = elem_count
            .checked_div(block_size)
            .ok_or_else(|| Error::msg(format!("invalid block size for GGUF tensor `{name}`")))?;
        Ok(Some(blocks.checked_mul(type_size).ok_or_else(|| {
            Error::msg(format!("byte size overflow for GGUF tensor `{name}`"))
        })?))
    }
}

#[derive(Clone, Debug)]
pub struct GgufShardInfo {
    path: PathBuf,
    version: GgufVersion,
    endian: GgufEndian,
    alignment: usize,
    tensor_data_offset: usize,
    file_len: usize,
}

impl GgufShardInfo {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub const fn version(&self) -> GgufVersion {
        self.version
    }

    pub const fn endian(&self) -> GgufEndian {
        self.endian
    }

    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    pub const fn tensor_data_offset(&self) -> usize {
        self.tensor_data_offset
    }

    pub const fn file_len(&self) -> usize {
        self.file_len
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    name: String,
    shape: Vec<usize>,
    dtype: GgufDType,
    shard_index: usize,
    relative_offset: u64,
    data_range: Option<Range<usize>>,
    storage_range: Range<usize>,
}

impl GgufTensorInfo {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub const fn dtype(&self) -> GgufDType {
        self.dtype
    }

    pub const fn shard_index(&self) -> usize {
        self.shard_index
    }

    pub const fn relative_offset(&self) -> u64 {
        self.relative_offset
    }

    pub fn data_range(&self) -> Option<Range<usize>> {
        self.data_range.clone()
    }

    pub fn storage_range(&self) -> Range<usize> {
        self.storage_range.clone()
    }

    pub fn elem_count(&self) -> Result<usize> {
        checked_elem_count(&self.name, &self.shape)
    }

    pub fn byte_len(&self) -> Option<usize> {
        self.data_range.as_ref().map(Range::len)
    }

    /// Locates one expert's complete row tiles in the original GGUF shard.
    #[cfg(any(feature = "v100", test))]
    pub(crate) fn expert_row_shard(
        &self,
        expert: usize,
        rows: Range<usize>,
    ) -> Result<GgufExpertRowShard> {
        let &[experts, expert_rows, columns] = self.shape() else {
            candle_core::bail!("GGUF tensor `{}` is not an expert stack", self.name);
        };
        if !matches!(
            self.dtype,
            GgufDType::IQ1_M | GgufDType::IQ2_XXS | GgufDType::IQ2_XS
        ) {
            candle_core::bail!("unsupported GGUF expert shard dtype {}", self.dtype.name());
        }
        if columns == 0
            || expert >= experts
            || rows.is_empty()
            || rows.end > expert_rows
            || !rows.len().is_multiple_of(TILE_ROWS)
        {
            candle_core::bail!(
                "invalid GGUF expert {expert} row shard {rows:?} for tensor `{}`",
                self.name
            );
        }
        let row_bytes =
            columns / self.dtype.block_size().unwrap() * self.dtype.type_size().unwrap();
        let origin = self.storage_range.start + expert * expert_rows * row_bytes;
        Ok(GgufExpertRowShard {
            file_range: origin + rows.start * row_bytes..origin + rows.end * row_bytes,
            row_bytes,
        })
    }
}

#[cfg(any(feature = "v100", test))]
#[derive(Clone, Debug)]
pub(crate) struct GgufExpertRowShard {
    file_range: Range<usize>,
    row_bytes: usize,
}

#[cfg(any(feature = "v100", test))]
impl GgufExpertRowShard {
    /// File-relative bytes in the tensor's shard. The tiled output has the same length.
    pub(crate) fn file_range(&self) -> Range<usize> {
        self.file_range.clone()
    }

    pub(crate) fn row_tiled_into(&self, encoded: &[u8], tiled: &mut [u8]) -> Result<()> {
        let bytes = self.file_range.len();
        if encoded.len() != bytes || tiled.len() != bytes {
            candle_core::bail!("GGUF expert row shard requires {bytes} input and output bytes");
        }
        let tile_bytes = TILE_ROWS * self.row_bytes;
        for (tile, source) in tiled
            .chunks_exact_mut(tile_bytes)
            .zip(encoded.chunks_exact(tile_bytes))
        {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            let vector_columns = pack_expert_tile_sse2(source, tile, self.row_bytes);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
            let vector_columns = 0;
            for (row, source_row) in source.chunks_exact(self.row_bytes).enumerate() {
                for (column, &byte) in source_row.iter().enumerate().skip(vector_columns) {
                    tile[column * TILE_ROWS + row] = byte;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(
    any(feature = "v100", test),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
fn pack_expert_tile_sse2(source: &[u8], tile: &mut [u8], row_bytes: usize) -> usize {
    use std::arch::x86_64::*;

    const VECTOR_ROWS: usize = 16;
    const _: () = assert!(TILE_ROWS.is_multiple_of(VECTOR_ROWS));
    let vector_columns = row_bytes / VECTOR_ROWS * VECTOR_ROWS;
    if vector_columns == 0 {
        return 0;
    }
    debug_assert_eq!(source.len(), TILE_ROWS * row_bytes);
    debug_assert_eq!(tile.len(), source.len());

    for row_base in (0..TILE_ROWS).step_by(VECTOR_ROWS) {
        for column_base in (0..vector_columns).step_by(VECTOR_ROWS) {
            // Each unaligned vector stays inside its source row or destination column.
            unsafe {
                let rows: [__m128i; VECTOR_ROWS] = std::array::from_fn(|row| {
                    let offset = (row_base + row) * row_bytes + column_base;
                    _mm_loadu_si128(source.as_ptr().add(offset).cast())
                });
                let mut pairs = [_mm_setzero_si128(); VECTOR_ROWS];
                for i in (0..VECTOR_ROWS).step_by(2) {
                    pairs[i] = _mm_unpacklo_epi8(rows[i], rows[i + 1]);
                    pairs[i + 1] = _mm_unpackhi_epi8(rows[i], rows[i + 1]);
                }
                let mut fours = [_mm_setzero_si128(); VECTOR_ROWS];
                for base in (0..VECTOR_ROWS).step_by(4) {
                    for j in 0..2 {
                        fours[base + 2 * j] =
                            _mm_unpacklo_epi16(pairs[base + j], pairs[base + 2 + j]);
                        fours[base + 2 * j + 1] =
                            _mm_unpackhi_epi16(pairs[base + j], pairs[base + 2 + j]);
                    }
                }
                let mut eights = [_mm_setzero_si128(); VECTOR_ROWS];
                for base in (0..VECTOR_ROWS).step_by(8) {
                    for j in 0..4 {
                        eights[base + 2 * j] =
                            _mm_unpacklo_epi32(fours[base + j], fours[base + 4 + j]);
                        eights[base + 2 * j + 1] =
                            _mm_unpackhi_epi32(fours[base + j], fours[base + 4 + j]);
                    }
                }
                for j in 0..8 {
                    let offset = (column_base + 2 * j) * TILE_ROWS + row_base;
                    let dst = tile.as_mut_ptr().add(offset);
                    _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi64(eights[j], eights[8 + j]));
                    _mm_storeu_si128(
                        dst.add(TILE_ROWS).cast(),
                        _mm_unpackhi_epi64(eights[j], eights[8 + j]),
                    );
                }
            }
        }
    }
    vector_columns
}

#[derive(Clone, Copy, Debug)]
pub struct GgufTensorData<'a> {
    info: &'a GgufTensorInfo,
    bytes: &'a [u8],
}

#[cfg(any(feature = "v100", test))]
pub(crate) struct GgufExpertRows<'a> {
    pub(crate) data: GgufTensorData<'a>,
    pub(crate) rows: Range<usize>,
    first: GgufExpertRowShard,
}

#[cfg(any(feature = "v100", test))]
#[derive(Clone, Debug)]
pub(crate) struct MappedExpertRows {
    archive: std::sync::Arc<GgufArchive>,
    shard: usize,
    start: usize,
    stride: usize,
    shape: [usize; 3],
    row_bytes: usize,
    dtype: GgufDType,
}

#[cfg(any(feature = "v100", test))]
impl MappedExpertRows {
    pub(crate) fn new(
        archive: std::sync::Arc<GgufArchive>,
        name: &str,
        rows: Range<usize>,
    ) -> Result<Self> {
        let info = archive.tensor_info(name)?;
        let &[experts, total_rows, columns] = info.shape() else {
            candle_core::bail!("mapped GGUF expert source requires a rank-3 tensor");
        };
        let first = info.expert_row_shard(0, rows.clone())?;
        let last = info.expert_row_shard(experts - 1, rows.clone())?;
        let stride = total_rows * first.row_bytes;
        let first_range = first.file_range();
        let last_range = last.file_range();
        if last_range.end > archive.mappings[info.shard_index].len()
            || first_range.len() != rows.len() * first.row_bytes
        {
            candle_core::bail!("mapped GGUF expert rows exceed their file");
        }
        Ok(Self {
            shard: info.shard_index,
            start: first_range.start,
            stride,
            shape: [experts, rows.len(), columns],
            row_bytes: first.row_bytes,
            dtype: info.dtype(),
            archive,
        })
    }

    pub(crate) fn shape(&self) -> &[usize; 3] {
        &self.shape
    }
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    pub(crate) fn dtype(&self) -> GgufDType {
        self.dtype
    }

    pub(crate) fn expert(&self, expert: usize) -> Result<&[u8]> {
        if expert >= self.shape[0] {
            candle_core::bail!("mapped GGUF expert id {expert} is outside the source");
        }
        let start = self.start + expert * self.stride;
        let end = start + self.shape[1] * self.row_bytes;
        Ok(&self.archive.mappings[self.shard][start..end])
    }
}

#[cfg(any(feature = "v100", test))]
impl GgufExpertRows<'_> {
    #[cfg(feature = "v100")]
    pub(crate) fn row_bytes(&self) -> usize {
        self.first.row_bytes
    }

    pub(crate) fn expert_tiled_len(&self) -> usize {
        self.first.file_range.len()
    }

    pub(crate) fn tiled_len(&self) -> usize {
        self.data.info.shape()[0] * self.expert_tiled_len()
    }

    pub(crate) fn row_tiled_into(&self, tiled: &mut [u8]) -> Result<()> {
        self.row_tiled_range_into(0..self.data.info.shape()[0], tiled)
    }

    pub(crate) fn row_tiled_range_into(
        &self,
        experts: Range<usize>,
        tiled: &mut [u8],
    ) -> Result<()> {
        let expert_bytes = self.expert_tiled_len();
        if experts.start > experts.end
            || experts.end > self.data.info.shape()[0]
            || experts.len().checked_mul(expert_bytes) != Some(tiled.len())
        {
            candle_core::bail!(
                "invalid GGUF expert range {experts:?} for {} output bytes",
                tiled.len()
            );
        }
        tiled
            .par_chunks_exact_mut(expert_bytes)
            .enumerate()
            .try_for_each(|(offset, output)| {
                self.data.copy_expert_row_shard_tiled_into(
                    experts.start + offset,
                    self.rows.clone(),
                    output,
                )
            })
    }
}

impl<'a> GgufTensorData<'a> {
    pub const fn info(self) -> &'a GgufTensorInfo {
        self.info
    }

    pub const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    #[cfg(any(feature = "v100", test))]
    pub(crate) fn expert_rows(self, rows: Range<usize>) -> Option<GgufExpertRows<'a>> {
        let first = self.info.expert_row_shard(0, rows.clone()).ok()?;
        Some(GgufExpertRows {
            data: self,
            rows,
            first,
        })
    }

    #[cfg(any(feature = "v100", test))]
    pub(crate) fn copy_expert_row_shard_tiled_into(
        self,
        expert: usize,
        rows: Range<usize>,
        tiled: &mut [u8],
    ) -> Result<()> {
        let shard = self.info.expert_row_shard(expert, rows)?;
        let range = shard.file_range();
        let origin = self.info.storage_range.start;
        shard.row_tiled_into(&self.bytes[range.start - origin..range.end - origin], tiled)
    }
}

impl AsRef<[u8]> for GgufTensorData<'_> {
    fn as_ref(&self) -> &[u8] {
        self.bytes
    }
}

fn parse_shards<I, P>(paths: I) -> Result<Vec<ParsedShard>>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    paths
        .into_iter()
        .map(|path| {
            let path = path.as_ref().to_path_buf();
            let file = File::open(&path)
                .map_err(Error::wrap)
                .map_err(|err| err.with_path(&path))?;
            // The mapping is read-only and remains owned by the archive.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(Error::wrap)
                .map_err(|err| err.with_path(&path))?;
            ParsedShard::parse(path.clone(), mmap).map_err(|err| err.with_path(&path))
        })
        .collect()
}

pub struct GgufArchive {
    mappings: Vec<Mmap>,
    shards: Vec<GgufShardInfo>,
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, GgufTensorInfo>,
}

impl std::fmt::Debug for GgufArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufArchive")
            .field("shards", &self.shards)
            .field("metadata", &self.metadata)
            .field("tensors", &self.tensors)
            .finish_non_exhaustive()
    }
}

impl GgufArchive {
    pub fn open<I, P>(paths: I) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::from_parsed(parse_shards(paths)?)
    }

    /// Opens independent GGUF components while keeping adjacent split shards in one archive.
    pub fn open_components<I, P>(paths: I) -> Result<Vec<Self>>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut parsed = parse_shards(paths)?;
        if parsed.is_empty() {
            candle_core::bail!("at least one GGUF file is required");
        }

        let mut components = Vec::new();
        while !parsed.is_empty() {
            let has_split_metadata = parsed[0].metadata.contains_key(SPLIT_NO)
                || parsed[0].metadata.contains_key(SPLIT_COUNT);
            let count = if has_split_metadata {
                metadata_usize(&parsed[0].metadata, SPLIT_COUNT)?.ok_or_else(|| {
                    Error::msg(format!(
                        "GGUF shard `{}` is missing `{SPLIT_COUNT}`",
                        parsed[0].path.display()
                    ))
                })?
            } else {
                1
            };
            if count == 0 {
                candle_core::bail!("GGUF `{SPLIT_COUNT}` must be positive");
            }
            if count > parsed.len() {
                candle_core::bail!(
                    "{} GGUF shards remain, but split metadata declares {count}",
                    parsed.len()
                );
            }
            let component = parsed.drain(..count).collect::<Vec<_>>();
            components.push(Self::from_parsed(component)?);
        }
        Ok(components)
    }

    fn from_parsed(mut parsed: Vec<ParsedShard>) -> Result<Self> {
        if parsed.is_empty() {
            candle_core::bail!("at least one GGUF file is required");
        }

        validate_and_order_splits(&mut parsed)?;
        let alignment = archive_alignment(&parsed)?;
        let declared_total = declared_tensor_count(&parsed)?;
        let mut mappings = Vec::with_capacity(parsed.len());
        let mut shards = Vec::with_capacity(parsed.len());
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_index, mut shard) in parsed.into_iter().enumerate() {
            merge_metadata(
                &mut metadata,
                std::mem::take(&mut shard.metadata),
                shard_index,
            )?;
            let (mmap, shard_info, shard_tensors) = shard.finish(shard_index, alignment)?;
            for tensor in shard_tensors {
                let name = tensor.name.clone();
                match tensors.entry(name.clone()) {
                    Entry::Vacant(entry) => {
                        entry.insert(tensor);
                    }
                    Entry::Occupied(_) => {
                        candle_core::bail!("GGUF tensor `{name}` is duplicated across shards")
                    }
                }
            }
            mappings.push(mmap);
            shards.push(shard_info);
        }

        if let Some(expected) = declared_total {
            if tensors.len() != expected {
                candle_core::bail!(
                    "GGUF split metadata declares {expected} tensors, but {} were cataloged",
                    tensors.len()
                );
            }
        }

        Ok(Self {
            mappings,
            shards,
            metadata,
            tensors,
        })
    }

    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::open([path])
    }

    pub fn merge_component(&mut self, component: Self) -> Result<()> {
        self.merge_components([component])
    }

    pub fn merge_components<I>(&mut self, components: I) -> Result<()>
    where
        I: IntoIterator<Item = Self>,
    {
        let components = components.into_iter().collect::<Vec<_>>();
        let mut metadata = self.metadata.clone();
        let mut tensor_names = self.tensors.keys().cloned().collect::<HashSet<_>>();

        for component in &components {
            validate_component_type(component)?;
            for (key, value) in &component.metadata {
                if key.starts_with(GENERAL_PREFIX) || key.starts_with(SPLIT_PREFIX) {
                    continue;
                }
                match metadata.entry(key.clone()) {
                    Entry::Vacant(entry) => {
                        entry.insert(value.clone());
                    }
                    Entry::Occupied(entry) => {
                        if !values_equal(entry.get(), value) {
                            candle_core::bail!(
                                "GGUF component metadata key `{}` conflicts with the main archive or another component",
                                entry.key()
                            );
                        }
                    }
                }
            }
            for name in component.tensors.keys() {
                if !tensor_names.insert(name.clone()) {
                    candle_core::bail!("GGUF tensor `{name}` is duplicated across components");
                }
            }
        }

        self.metadata = metadata;
        for component in components {
            let shard_offset = self.shards.len();
            let Self {
                mappings,
                shards,
                tensors,
                ..
            } = component;
            for (name, mut tensor) in tensors {
                tensor.shard_index += shard_offset;
                self.tensors.insert(name, tensor);
            }
            self.mappings.extend(mappings);
            self.shards.extend(shards);
        }
        Ok(())
    }

    pub fn shards(&self) -> &[GgufShardInfo] {
        &self.shards
    }

    pub fn metadata(&self) -> &HashMap<String, Value> {
        &self.metadata
    }

    pub fn metadata_value(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensors(&self) -> &HashMap<String, GgufTensorInfo> {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::msg(format!("cannot find GGUF tensor `{name}`")))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_data(&self, name: &str) -> Result<GgufTensorData<'_>> {
        let info = self.tensor_info(name)?;
        let range = info.data_range.as_ref().ok_or_else(|| {
            Error::msg(format!(
                "cannot determine the exact byte length of GGUF tensor `{name}` with dtype {}",
                info.dtype.raw()
            ))
        })?;
        Ok(GgufTensorData {
            info,
            bytes: &self.mappings[info.shard_index][range.clone()],
        })
    }

    /// Drops the pages of a tensor from this process's mapping and from the page cache once its bytes have been copied out. They
    /// stay on disk, so a later read faults them in again; the pages shared with the neighbouring tensors are left alone.
    #[cfg(unix)]
    pub fn release_tensor_pages(&self, name: &str) -> Result<()> {
        use std::os::fd::AsRawFd;

        let info = self.tensor_info(name)?;
        let Some(range) = info.data_range.as_ref() else {
            return Ok(());
        };
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let (start, end) = (range.start.next_multiple_of(page), range.end / page * page);
        if start >= end {
            return Ok(());
        }
        let mapping = &self.mappings[info.shard_index];
        // Safety: the span lies inside the read-only file mapping; the kernel refills dropped pages from the file.
        unsafe {
            libc::madvise(
                mapping.as_ptr().add(start) as *mut libc::c_void,
                end - start,
                libc::MADV_DONTNEED,
            );
        }
        let file = File::open(self.shards[info.shard_index].path()).map_err(Error::wrap)?;
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                start as libc::off_t,
                (end - start) as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
        Ok(())
    }

    #[cfg(not(unix))]
    pub fn release_tensor_pages(&self, _name: &str) -> Result<()> {
        Ok(())
    }

    pub fn tensor_storage_data(&self, name: &str) -> Result<GgufTensorData<'_>> {
        let info = self.tensor_info(name)?;
        Ok(GgufTensorData {
            info,
            bytes: &self.mappings[info.shard_index][info.storage_range.clone()],
        })
    }

    pub fn load_qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        let data = self.tensor_data(name)?;
        let info = data.info();
        if self.shards[info.shard_index].endian != GgufEndian::Little {
            candle_core::bail!("big-endian GGUF tensor loading is not supported");
        }
        qtensor_from_gguf_data(
            info.dtype.candle_dtype()?,
            data.bytes(),
            info.shape.clone(),
            device,
        )
    }
}

pub(super) fn qtensor_from_gguf_data(
    dtype: GgmlDType,
    data: &[u8],
    dims: Vec<usize>,
    device: &Device,
) -> Result<QTensor> {
    let elem_count = dims.iter().try_fold(1usize, |count, dim| {
        count
            .checked_mul(*dim)
            .ok_or_else(|| Error::msg("GGUF tensor element count overflow"))
    })?;
    let block_size = dtype.block_size();
    if !elem_count.is_multiple_of(block_size) {
        candle_core::bail!(
            "GGUF tensor has {elem_count} elements, not divisible by {dtype:?} block size {block_size}"
        );
    }
    let expected = (elem_count / block_size)
        .checked_mul(dtype.type_size())
        .ok_or_else(|| Error::msg("GGUF tensor byte length overflow"))?;
    if data.len() != expected {
        candle_core::bail!(
            "GGUF {dtype:?} tensor contains {} bytes, expected {expected}",
            data.len()
        );
    }
    let storage = if data.as_ptr().align_offset(ggml_dtype_alignment(dtype)) == 0 {
        QStorage::from_data(Cow::Borrowed(data), device, dtype)?
    } else {
        let mut aligned = vec![0u128; data.len().div_ceil(size_of::<u128>())];
        let bytes = bytemuck::cast_slice_mut(&mut aligned);
        bytes[..data.len()].copy_from_slice(data);
        QStorage::from_data(Cow::Borrowed(&bytes[..data.len()]), device, dtype)?
    };
    QTensor::new(storage, dims)
}

const fn ggml_dtype_alignment(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::F32 => align_of::<f32>(),
        GgmlDType::F16 => align_of::<f16>(),
        GgmlDType::Q4_0 => align_of::<BlockQ4_0>(),
        GgmlDType::Q4_1 => align_of::<BlockQ4_1>(),
        GgmlDType::Q5_0 => align_of::<BlockQ5_0>(),
        GgmlDType::Q5_1 => align_of::<BlockQ5_1>(),
        GgmlDType::Q8_0 => align_of::<BlockQ8_0>(),
        GgmlDType::Q8_1 => align_of::<BlockQ8_1>(),
        GgmlDType::Q2K => align_of::<BlockQ2K>(),
        GgmlDType::Q3K => align_of::<BlockQ3K>(),
        GgmlDType::Q4K => align_of::<BlockQ4K>(),
        GgmlDType::Q5K => align_of::<BlockQ5K>(),
        GgmlDType::Q6K => align_of::<BlockQ6K>(),
        GgmlDType::Q8K => align_of::<BlockQ8K>(),
        GgmlDType::BF16 => align_of::<bf16>(),
    }
}

#[derive(Debug)]
pub struct GgufHeaderTensor {
    name: String,
    shape: Vec<usize>,
    dtype: GgufDType,
    offset: u64,
}

impl GgufHeaderTensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> GgufDType {
        self.dtype
    }

    pub fn relative_offset(&self) -> u64 {
        self.offset
    }

    pub fn byte_len(&self) -> Result<Option<usize>> {
        self.dtype.tensor_byte_len(&self.name, &self.shape)
    }
}

#[derive(Debug)]
pub struct GgufHeader {
    version: GgufVersion,
    endian: GgufEndian,
    metadata: HashMap<String, Value>,
    tensors: Vec<GgufHeaderTensor>,
    header_end: usize,
}

struct ParsedShard {
    path: PathBuf,
    mmap: Mmap,
    version: GgufVersion,
    endian: GgufEndian,
    metadata: HashMap<String, Value>,
    tensors: Vec<GgufHeaderTensor>,
    header_end: usize,
}

impl GgufHeader {
    pub fn metadata(&self) -> &HashMap<String, Value> {
        &self.metadata
    }

    pub fn tensors(&self) -> &[GgufHeaderTensor] {
        &self.tensors
    }

    pub fn version(&self) -> GgufVersion {
        self.version
    }

    pub fn endian(&self) -> GgufEndian {
        self.endian
    }

    pub fn header_end(&self) -> usize {
        self.header_end
    }

    pub fn tensor_data_offset(&self) -> Result<usize> {
        align_up(self.header_end, header_alignment(&self.metadata)?)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let (endian, initial_offset) = parse_magic(bytes)?;
        let mut reader = SliceReader::new(bytes, initial_offset, endian);
        let version = match reader.read_u32()? {
            1 => GgufVersion::V1,
            2 => GgufVersion::V2,
            3 => GgufVersion::V3,
            version => candle_core::bail!("unsupported GGUF version {version}"),
        };
        let tensor_count = reader.read_length(version)?;
        let metadata_count = reader.read_length(version)?;
        if tensor_count > MAX_ARRAY_ELEMENTS {
            candle_core::bail!(
                "GGUF tensor count {tensor_count} exceeds maximum {MAX_ARRAY_ELEMENTS}"
            );
        }
        if metadata_count > MAX_ARRAY_ELEMENTS {
            candle_core::bail!(
                "GGUF metadata count {metadata_count} exceeds maximum {MAX_ARRAY_ELEMENTS}"
            );
        }
        validate_header_minimum(reader.remaining(), version, tensor_count, metadata_count)?;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = reader.read_string(version)?;
            let value_type = ValueType::from_raw(reader.read_u32()?)?;
            let value = reader.read_value(value_type, version, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                candle_core::bail!("GGUF metadata key `{key}` is duplicated");
            }
        }

        let mut tensors = Vec::new();
        let mut names = HashMap::new();
        for tensor_index in 0..tensor_count {
            let name = reader.read_string(version)?;
            if names.insert(name.clone(), tensor_index).is_some() {
                candle_core::bail!("GGUF tensor `{name}` is duplicated");
            }
            let n_dims = reader.read_u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                candle_core::bail!(
                    "GGUF tensor `{name}` has {n_dims} dimensions, maximum is {MAX_TENSOR_DIMS}"
                );
            }
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let dim = match version {
                    GgufVersion::V1 => u64::from(reader.read_u32()?),
                    GgufVersion::V2 | GgufVersion::V3 => reader.read_u64()?,
                };
                shape.push(usize::try_from(dim).map_err(Error::wrap)?);
            }
            shape.reverse();
            checked_elem_count(&name, &shape)?;
            let dtype = GgufDType::new(reader.read_u32()?);
            let offset = reader.read_u64()?;
            tensors.push(GgufHeaderTensor {
                name,
                shape,
                dtype,
                offset,
            });
        }

        let header_end = reader.position();
        Ok(Self {
            version,
            endian,
            metadata,
            tensors,
            header_end,
        })
    }
}

impl ParsedShard {
    fn parse(path: PathBuf, mmap: Mmap) -> Result<Self> {
        let header = GgufHeader::parse(&mmap)?;
        Ok(Self {
            path,
            mmap,
            version: header.version,
            endian: header.endian,
            metadata: header.metadata,
            tensors: header.tensors,
            header_end: header.header_end,
        })
    }

    fn finish(
        self,
        shard_index: usize,
        alignment: usize,
    ) -> Result<(Mmap, GgufShardInfo, Vec<GgufTensorInfo>)> {
        let tensor_data_offset = align_up(self.header_end, alignment)?;
        if !self.tensors.is_empty() && tensor_data_offset > self.mmap.len() {
            candle_core::bail!(
                "GGUF tensor data begins at byte {tensor_data_offset}, beyond file length {}",
                self.mmap.len()
            );
        }

        let mut tensors = Vec::with_capacity(self.tensors.len());
        for (index, raw) in self.tensors.iter().enumerate() {
            let offset = usize::try_from(raw.offset).map_err(Error::wrap)?;
            if !offset.is_multiple_of(alignment) {
                candle_core::bail!(
                    "GGUF tensor `{}` offset {offset} is not aligned to {alignment} bytes",
                    raw.name
                );
            }
            if index == 0 && offset != 0 {
                candle_core::bail!(
                    "first GGUF tensor `{}` starts at relative offset {offset}, expected 0",
                    raw.name
                );
            }
            let next_offset = self
                .tensors
                .get(index + 1)
                .map(|next| usize::try_from(next.offset).map_err(Error::wrap))
                .transpose()?;
            if let Some(next_offset) = next_offset {
                if next_offset <= offset {
                    candle_core::bail!(
                        "GGUF tensor `{}` offset {offset} is not before the next tensor offset {next_offset}",
                        raw.name
                    );
                }
            }

            let absolute_start = tensor_data_offset.checked_add(offset).ok_or_else(|| {
                Error::msg(format!("offset overflow for GGUF tensor `{}`", raw.name))
            })?;
            let available_end = match next_offset {
                Some(next) => tensor_data_offset.checked_add(next).ok_or_else(|| {
                    Error::msg(format!("offset overflow for GGUF tensor `{}`", raw.name))
                })?,
                None => self.mmap.len(),
            };
            if absolute_start > available_end || available_end > self.mmap.len() {
                candle_core::bail!(
                    "GGUF tensor `{}` range begins at {absolute_start} with storage ending at {available_end}, outside file length {}",
                    raw.name,
                    self.mmap.len()
                );
            }

            let exact_len = raw.dtype.tensor_byte_len(&raw.name, &raw.shape)?;
            let (data_range, storage_end) = match exact_len {
                Some(exact_len) => {
                    let exact_end = absolute_start.checked_add(exact_len).ok_or_else(|| {
                        Error::msg(format!(
                            "byte range overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    if exact_end > available_end {
                        candle_core::bail!(
                            "GGUF tensor `{}` needs {exact_len} bytes at byte {absolute_start}, but its storage ends at {available_end}",
                            raw.name
                        );
                    }
                    let padded_len = align_up(exact_len, alignment)?;
                    let expected_next = offset.checked_add(padded_len).ok_or_else(|| {
                        Error::msg(format!(
                            "padded size overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    if let Some(next_offset) = next_offset {
                        if next_offset != expected_next {
                            candle_core::bail!(
                                "GGUF tensor `{}` is followed by offset {next_offset}, expected {expected_next}",
                                raw.name
                            );
                        }
                    }
                    let storage_end = absolute_start.checked_add(padded_len).ok_or_else(|| {
                        Error::msg(format!(
                            "storage range overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    if storage_end > self.mmap.len() {
                        candle_core::bail!(
                            "padded storage for GGUF tensor `{}` ends at byte {storage_end}, beyond file length {}",
                            raw.name,
                            self.mmap.len()
                        );
                    }
                    (Some(absolute_start..exact_end), storage_end)
                }
                None => (None, available_end),
            };

            tensors.push(GgufTensorInfo {
                name: raw.name.clone(),
                shape: raw.shape.clone(),
                dtype: raw.dtype,
                shard_index,
                relative_offset: raw.offset,
                data_range,
                storage_range: absolute_start..storage_end,
            });
        }

        let info = GgufShardInfo {
            path: self.path,
            version: self.version,
            endian: self.endian,
            alignment,
            tensor_data_offset,
            file_len: self.mmap.len(),
        };
        Ok((self.mmap, info, tensors))
    }
}

struct SliceReader<'a> {
    data: &'a [u8],
    position: usize,
    endian: GgufEndian,
}

impl<'a> SliceReader<'a> {
    const fn new(data: &'a [u8], position: usize, endian: GgufEndian) -> Self {
        Self {
            data,
            position,
            endian,
        }
    }

    const fn position(&self) -> usize {
        self.position
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.position)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .ok_or_else(|| Error::msg("GGUF read offset overflow"))?;
        let bytes = self.data.get(self.position..end).ok_or_else(|| {
            Error::msg(format!(
                "GGUF needs {len} bytes at offset {}, only {} remain",
                self.position,
                self.remaining()
            ))
        })?;
        self.position = end;
        Ok(bytes)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let bytes = self.read_exact(2)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u16(bytes),
            GgufEndian::Big => BigEndian::read_u16(bytes),
        })
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_exact(4)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u32(bytes),
            GgufEndian::Big => BigEndian::read_u32(bytes),
        })
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_exact(8)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u64(bytes),
            GgufEndian::Big => BigEndian::read_u64(bytes),
        })
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_length(&mut self, version: GgufVersion) -> Result<u64> {
        match version {
            GgufVersion::V1 => Ok(u64::from(self.read_u32()?)),
            GgufVersion::V2 | GgufVersion::V3 => self.read_u64(),
        }
    }

    fn read_string(&mut self, version: GgufVersion) -> Result<String> {
        let len = self.read_length(version)?;
        if len > MAX_STRING_LENGTH {
            candle_core::bail!("GGUF string length {len} exceeds maximum {MAX_STRING_LENGTH}");
        }
        let len = usize::try_from(len).map_err(Error::wrap)?;
        let mut bytes = self.read_exact(len)?;
        while bytes.last() == Some(&0) {
            bytes = &bytes[..bytes.len() - 1];
        }
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(
        &mut self,
        value_type: ValueType,
        version: GgufVersion,
        depth: usize,
    ) -> Result<Value> {
        if depth > MAX_VALUE_DEPTH {
            candle_core::bail!("GGUF value nesting exceeds maximum depth {MAX_VALUE_DEPTH}");
        }
        let value = match value_type {
            ValueType::U8 => Value::U8(self.read_u8()?),
            ValueType::I8 => Value::I8(self.read_i8()?),
            ValueType::U16 => Value::U16(self.read_u16()?),
            ValueType::I16 => Value::I16(self.read_i16()?),
            ValueType::U32 => Value::U32(self.read_u32()?),
            ValueType::I32 => Value::I32(self.read_i32()?),
            ValueType::U64 => Value::U64(self.read_u64()?),
            ValueType::I64 => Value::I64(self.read_i64()?),
            ValueType::F32 => Value::F32(f32::from_bits(self.read_u32()?)),
            ValueType::F64 => Value::F64(f64::from_bits(self.read_u64()?)),
            ValueType::Bool => match self.read_u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                value => candle_core::bail!("invalid GGUF boolean value {value}"),
            },
            ValueType::String => Value::String(self.read_string(version)?),
            ValueType::Array => {
                let element_type = ValueType::from_raw(self.read_u32()?)?;
                let len = self.read_length(version)?;
                if len > MAX_ARRAY_ELEMENTS {
                    candle_core::bail!(
                        "GGUF array length {len} exceeds maximum {MAX_ARRAY_ELEMENTS}"
                    );
                }
                let minimum = u128::from(len)
                    .checked_mul(element_type.min_disk_size(version) as u128)
                    .ok_or_else(|| Error::msg("GGUF array minimum size overflow"))?;
                if minimum > self.remaining() as u128 {
                    candle_core::bail!(
                        "GGUF array of {len} values needs at least {minimum} bytes, only {} remain",
                        self.remaining()
                    );
                }
                let mut values = Vec::new();
                for _ in 0..len {
                    values.push(self.read_value(element_type, version, depth + 1)?);
                }
                Value::Array(values)
            }
        };
        Ok(value)
    }
}

#[derive(Clone, Copy)]
enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn from_raw(raw: u32) -> Result<Self> {
        let value_type = match raw {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            raw => candle_core::bail!("unknown GGUF value type {raw}"),
        };
        Ok(value_type)
    }

    const fn min_disk_size(self, version: GgufVersion) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
            Self::String => version.length_prefix_size(),
            Self::Array => 4 + version.length_prefix_size(),
        }
    }
}

fn parse_magic(data: &[u8]) -> Result<(GgufEndian, usize)> {
    let magic = data
        .get(..4)
        .ok_or_else(|| Error::msg("GGUF file is shorter than its magic"))?;
    match magic {
        b"GGUF" => Ok((GgufEndian::Little, 4)),
        b"FUGG" => Ok((GgufEndian::Big, 4)),
        _ => candle_core::bail!("invalid GGUF magic {magic:02x?}"),
    }
}

fn validate_header_minimum(
    remaining: usize,
    version: GgufVersion,
    tensor_count: u64,
    metadata_count: u64,
) -> Result<()> {
    let prefix = version.length_prefix_size() as u128;
    let metadata_minimum = u128::from(metadata_count)
        .checked_mul(prefix + 4 + 1)
        .ok_or_else(|| Error::msg("GGUF metadata minimum size overflow"))?;
    let tensor_minimum = u128::from(tensor_count)
        .checked_mul(prefix + 4 + 4 + 8)
        .ok_or_else(|| Error::msg("GGUF tensor-info minimum size overflow"))?;
    let minimum = metadata_minimum
        .checked_add(tensor_minimum)
        .ok_or_else(|| Error::msg("GGUF header minimum size overflow"))?;
    if minimum > remaining as u128 {
        candle_core::bail!(
            "GGUF header declares {tensor_count} tensors and {metadata_count} metadata entries needing at least {minimum} bytes, only {remaining} remain"
        );
    }
    Ok(())
}

fn validate_and_order_splits(shards: &mut [ParsedShard]) -> Result<()> {
    let has_split_metadata = shards.iter().any(|shard| {
        shard.metadata.contains_key(SPLIT_NO) || shard.metadata.contains_key(SPLIT_COUNT)
    });
    if !has_split_metadata {
        if shards.len() != 1 {
            candle_core::bail!(
                "{} GGUF files were supplied without split metadata",
                shards.len()
            );
        }
        return Ok(());
    }

    let mut expected_count = None;
    let mut indices = HashMap::new();
    for shard in shards.iter() {
        let index = metadata_usize(&shard.metadata, SPLIT_NO)?.ok_or_else(|| {
            Error::msg(format!(
                "GGUF shard `{}` is missing `{SPLIT_NO}`",
                shard.path.display()
            ))
        })?;
        let count = metadata_usize(&shard.metadata, SPLIT_COUNT)?.ok_or_else(|| {
            Error::msg(format!(
                "GGUF shard `{}` is missing `{SPLIT_COUNT}`",
                shard.path.display()
            ))
        })?;
        if count == 0 {
            candle_core::bail!("GGUF `{SPLIT_COUNT}` must be positive");
        }
        if index >= count {
            candle_core::bail!("GGUF split index {index} is outside split count {count}");
        }
        if let Some(expected) = expected_count {
            if count != expected {
                candle_core::bail!("GGUF shards disagree on split count: {expected} and {count}");
            }
        } else {
            expected_count = Some(count);
        }
        if indices.insert(index, shard.path.clone()).is_some() {
            candle_core::bail!("GGUF split index {index} is duplicated");
        }
    }

    let expected_count = expected_count.unwrap_or(1);
    if shards.len() != expected_count {
        candle_core::bail!(
            "{} GGUF shards were supplied, but split metadata declares {expected_count}",
            shards.len()
        );
    }
    shards.sort_by_key(|shard| metadata_usize(&shard.metadata, SPLIT_NO).ok().flatten());
    for (expected, shard) in shards.iter().enumerate() {
        let actual = metadata_usize(&shard.metadata, SPLIT_NO)?.unwrap();
        if actual != expected {
            candle_core::bail!("missing GGUF split index {expected}");
        }
    }
    Ok(())
}

fn header_alignment(metadata: &HashMap<String, Value>) -> Result<usize> {
    let primary = metadata_usize(metadata, GENERAL_ALIGNMENT)?.unwrap_or(DEFAULT_ALIGNMENT);
    if primary == 0 || !primary.is_power_of_two() {
        candle_core::bail!("GGUF alignment {primary} is not a nonzero power of two");
    }
    Ok(primary)
}

fn archive_alignment(shards: &[ParsedShard]) -> Result<usize> {
    let primary = header_alignment(&shards[0].metadata)?;
    for shard in shards.iter().skip(1) {
        if let Some(alignment) = metadata_usize(&shard.metadata, GENERAL_ALIGNMENT)? {
            if alignment != primary {
                candle_core::bail!("GGUF shards disagree on alignment: {primary} and {alignment}");
            }
        }
    }
    Ok(primary)
}

fn declared_tensor_count(shards: &[ParsedShard]) -> Result<Option<usize>> {
    let mut declared = None;
    for shard in shards {
        let Some(count) = metadata_usize(&shard.metadata, SPLIT_TENSORS_COUNT)? else {
            continue;
        };
        if let Some(expected) = declared {
            if count != expected {
                candle_core::bail!(
                    "GGUF shards disagree on declared tensor count: {expected} and {count}"
                );
            }
        } else {
            declared = Some(count);
        }
    }
    if shards.len() > 1 && declared.is_none() {
        candle_core::bail!("split GGUF is missing `{SPLIT_TENSORS_COUNT}`");
    }
    Ok(declared)
}

fn merge_metadata(
    merged: &mut HashMap<String, Value>,
    shard: HashMap<String, Value>,
    shard_index: usize,
) -> Result<()> {
    for (key, value) in shard {
        if key == SPLIT_NO && shard_index != 0 {
            continue;
        }
        match merged.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(value);
            }
            Entry::Occupied(entry) => {
                if !values_equal(entry.get(), &value) {
                    candle_core::bail!("GGUF shards disagree on metadata key `{}`", entry.key());
                }
            }
        }
    }
    Ok(())
}

fn values_equal(lhs: &Value, rhs: &Value) -> bool {
    match (lhs, rhs) {
        (Value::U8(lhs), Value::U8(rhs)) => lhs == rhs,
        (Value::I8(lhs), Value::I8(rhs)) => lhs == rhs,
        (Value::U16(lhs), Value::U16(rhs)) => lhs == rhs,
        (Value::I16(lhs), Value::I16(rhs)) => lhs == rhs,
        (Value::U32(lhs), Value::U32(rhs)) => lhs == rhs,
        (Value::I32(lhs), Value::I32(rhs)) => lhs == rhs,
        (Value::U64(lhs), Value::U64(rhs)) => lhs == rhs,
        (Value::I64(lhs), Value::I64(rhs)) => lhs == rhs,
        (Value::F32(lhs), Value::F32(rhs)) => lhs.to_bits() == rhs.to_bits(),
        (Value::F64(lhs), Value::F64(rhs)) => lhs.to_bits() == rhs.to_bits(),
        (Value::Bool(lhs), Value::Bool(rhs)) => lhs == rhs,
        (Value::String(lhs), Value::String(rhs)) => lhs == rhs,
        (Value::Array(lhs), Value::Array(rhs)) => {
            lhs.len() == rhs.len()
                && lhs
                    .iter()
                    .zip(rhs.iter())
                    .all(|(lhs, rhs)| values_equal(lhs, rhs))
        }
        _ => false,
    }
}

fn validate_component_type(component: &GgufArchive) -> Result<()> {
    match component.metadata_value(GENERAL_TYPE) {
        Some(Value::String(value)) if value == MMPROJ_TYPE => Ok(()),
        Some(Value::String(value)) => {
            candle_core::bail!(
                "GGUF component `{GENERAL_TYPE}` must be `{MMPROJ_TYPE}`, got `{value}`"
            )
        }
        Some(_) => candle_core::bail!("GGUF component `{GENERAL_TYPE}` must be a string"),
        None => candle_core::bail!("GGUF component is missing `{GENERAL_TYPE}`"),
    }
}

fn metadata_usize(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<usize>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let value = match value {
        Value::U8(value) => u64::from(*value),
        Value::U16(value) => u64::from(*value),
        Value::U32(value) => u64::from(*value),
        Value::U64(value) => *value,
        Value::I8(value) if *value >= 0 => *value as u64,
        Value::I16(value) if *value >= 0 => *value as u64,
        Value::I32(value) if *value >= 0 => *value as u64,
        Value::I64(value) if *value >= 0 => *value as u64,
        _ => candle_core::bail!("GGUF metadata `{key}` must be a nonnegative integer"),
    };
    Ok(Some(usize::try_from(value).map_err(Error::wrap)?))
}

fn checked_elem_count(name: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or_else(|| Error::msg(format!("element count overflow for GGUF tensor `{name}`")))
    })
}

fn align_up(value: usize, alignment: usize) -> Result<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| Error::msg("GGUF alignment overflow"))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, io::Write, sync::Arc};

    use byteorder::{LittleEndian, WriteBytesExt};
    use candle_core::quantized::GgmlDType;
    use tempfile::NamedTempFile;

    use super::*;
    use crate::gguf::packed::PackedWeight;

    struct TestTensor {
        name: &'static str,
        shape: Vec<u64>,
        dtype: u32,
        data: Vec<u8>,
        offset: Option<u64>,
    }

    fn write_string(writer: &mut impl Write, value: &str) {
        writer
            .write_u64::<LittleEndian>(value.len() as u64)
            .unwrap();
        writer.write_all(value.as_bytes()).unwrap();
    }

    fn value_type(value: &Value) -> u32 {
        match value {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    fn write_value(writer: &mut impl Write, value: &Value) {
        match value {
            Value::U8(value) => writer.write_u8(*value).unwrap(),
            Value::I8(value) => writer.write_i8(*value).unwrap(),
            Value::U16(value) => writer.write_u16::<LittleEndian>(*value).unwrap(),
            Value::I16(value) => writer.write_i16::<LittleEndian>(*value).unwrap(),
            Value::U32(value) => writer.write_u32::<LittleEndian>(*value).unwrap(),
            Value::I32(value) => writer.write_i32::<LittleEndian>(*value).unwrap(),
            Value::U64(value) => writer.write_u64::<LittleEndian>(*value).unwrap(),
            Value::I64(value) => writer.write_i64::<LittleEndian>(*value).unwrap(),
            Value::F32(value) => writer.write_f32::<LittleEndian>(*value).unwrap(),
            Value::F64(value) => writer.write_f64::<LittleEndian>(*value).unwrap(),
            Value::Bool(value) => writer.write_u8(u8::from(*value)).unwrap(),
            Value::String(value) => write_string(writer, value),
            Value::Array(values) => {
                let element_type = values.first().map(value_type).unwrap_or(4);
                writer.write_u32::<LittleEndian>(element_type).unwrap();
                writer
                    .write_u64::<LittleEndian>(values.len() as u64)
                    .unwrap();
                for value in values {
                    assert_eq!(value_type(value), element_type);
                    write_value(writer, value);
                }
            }
        }
    }

    fn write_test_gguf(
        metadata: &[(&str, Value)],
        tensors: &[TestTensor],
        alignment: usize,
    ) -> NamedTempFile {
        let mut offsets = Vec::new();
        let mut next_offset = 0usize;
        for tensor in tensors {
            let offset = tensor.offset.unwrap_or(next_offset as u64);
            offsets.push(offset);
            next_offset = usize::try_from(offset).unwrap() + tensor.data.len();
            next_offset = next_offset.div_ceil(alignment) * alignment;
        }

        let mut bytes = Vec::new();
        bytes.write_all(b"GGUF").unwrap();
        bytes.write_u32::<LittleEndian>(3).unwrap();
        bytes
            .write_u64::<LittleEndian>(tensors.len() as u64)
            .unwrap();
        bytes
            .write_u64::<LittleEndian>(metadata.len() as u64)
            .unwrap();
        for (key, value) in metadata {
            write_string(&mut bytes, key);
            bytes.write_u32::<LittleEndian>(value_type(value)).unwrap();
            write_value(&mut bytes, value);
        }
        for (tensor, offset) in tensors.iter().zip(offsets.iter()) {
            write_string(&mut bytes, tensor.name);
            bytes
                .write_u32::<LittleEndian>(tensor.shape.len() as u32)
                .unwrap();
            for dimension in tensor.shape.iter().rev() {
                bytes.write_u64::<LittleEndian>(*dimension).unwrap();
            }
            bytes.write_u32::<LittleEndian>(tensor.dtype).unwrap();
            bytes.write_u64::<LittleEndian>(*offset).unwrap();
        }
        let data_offset = bytes.len().div_ceil(alignment) * alignment;
        bytes.resize(data_offset, 0);
        for (tensor, offset) in tensors.iter().zip(offsets) {
            let start = data_offset + usize::try_from(offset).unwrap();
            bytes.resize(start, 0);
            bytes.extend_from_slice(&tensor.data);
            let padded = bytes.len().div_ceil(alignment) * alignment;
            bytes.resize(padded, 0);
        }

        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        file
    }

    fn base_metadata() -> Vec<(&'static str, Value)> {
        vec![
            ("general.architecture", Value::String("qwen3".to_string())),
            (GENERAL_ALIGNMENT, Value::U32(DEFAULT_ALIGNMENT as u32)),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vec![
                    Value::String("hello".to_string()),
                    Value::String("world".to_string()),
                ]),
            ),
        ]
    }

    #[test]
    fn supported_dtype_catalog_matches_candle() {
        for (raw, dtype) in [
            (0, GgmlDType::F32),
            (1, GgmlDType::F16),
            (2, GgmlDType::Q4_0),
            (3, GgmlDType::Q4_1),
            (6, GgmlDType::Q5_0),
            (7, GgmlDType::Q5_1),
            (8, GgmlDType::Q8_0),
            (9, GgmlDType::Q8_1),
            (10, GgmlDType::Q2K),
            (11, GgmlDType::Q3K),
            (12, GgmlDType::Q4K),
            (13, GgmlDType::Q5K),
            (14, GgmlDType::Q6K),
            (15, GgmlDType::Q8K),
            (30, GgmlDType::BF16),
        ] {
            let catalog = GgufDType::new(raw);
            assert_eq!(catalog.block_size(), Some(dtype.block_size()), "{dtype:?}");
            assert_eq!(catalog.type_size(), Some(dtype.type_size()), "{dtype:?}");
        }
    }

    #[test]
    fn stages_unaligned_quantized_data() -> Result<()> {
        let mut bytes = vec![0u8; GgmlDType::Q4_0.type_size() + 1];
        let aligned = ggml_dtype_alignment(GgmlDType::Q4_0);
        let start = usize::from(bytes.as_ptr().align_offset(aligned) == 0);
        let data = &mut bytes[start..start + GgmlDType::Q4_0.type_size()];
        assert_ne!(data.as_ptr().align_offset(aligned), 0);

        let tensor = qtensor_from_gguf_data(GgmlDType::Q4_0, data, vec![32], &Device::Cpu)?;
        assert_eq!(tensor.dtype(), GgmlDType::Q4_0);
        assert_eq!(tensor.dequantize(&Device::Cpu)?.dims(), [32]);
        Ok(())
    }

    #[test]
    fn expert_row_shard_matches_full_bank_row_tiling() -> Result<()> {
        const NAME: &str = "blk.0.ffn_gate_exps.weight";
        const BATCH: usize = 16;
        let shape = [BATCH + 3, 2 * TILE_ROWS + 3, 512];
        for dtype in [GgufDType::IQ1_M, GgufDType::IQ2_XXS, GgufDType::IQ2_XS] {
            let row_bytes = shape[2] / dtype.block_size().unwrap() * dtype.type_size().unwrap();
            let bytes = (0..shape[0] * shape[1] * row_bytes)
                .map(|index| ((index ^ (index >> 8)).wrapping_mul(37)) as u8)
                .collect();
            let file = write_test_gguf(
                &base_metadata(),
                &[
                    TestTensor {
                        name: "prefix.weight",
                        shape: vec![1],
                        dtype: 0,
                        data: vec![0; size_of::<f32>()],
                        offset: None,
                    },
                    TestTensor {
                        name: NAME,
                        shape: shape.map(|dim| dim as u64).to_vec(),
                        dtype: dtype.raw(),
                        data: bytes,
                        offset: None,
                    },
                ],
                DEFAULT_ALIGNMENT,
            );
            let archive = std::sync::Arc::new(GgufArchive::open_file(file.path())?);
            let tensor = archive.tensor_data(NAME)?;
            let file_bytes = fs::read(file.path())?;
            let data_start = archive.shards()[0].tensor_data_offset() + DEFAULT_ALIGNMENT;
            for rows in [0..TILE_ROWS, 3..(3 + 2 * TILE_ROWS)] {
                let mapped = MappedExpertRows::new(archive.clone(), NAME, rows.clone())?;
                assert_eq!(mapped.shape(), &[shape[0], rows.len(), shape[2]]);
                assert_eq!(mapped.row_bytes(), row_bytes);
                assert_eq!(mapped.dtype(), dtype);
                assert!(mapped.expert(shape[0]).is_err());
                let legacy = PackedWeight::from_slice_shard(
                    dtype,
                    shape.to_vec(),
                    tensor.bytes(),
                    (1, rows.start, rows.len()),
                )?
                .row_tiled();
                let direct = tensor.expert_rows(rows.clone()).unwrap();
                assert_eq!(direct.tiled_len(), legacy.len());
                let mut bank = vec![0xa5; direct.tiled_len()];
                assert!(direct.row_tiled_into(&mut bank[1..]).is_err());
                assert!(bank.iter().all(|&byte| byte == 0xa5));
                direct.row_tiled_into(&mut bank)?;
                assert_eq!(bank, legacy);
                let bytes_per_expert = rows.len() * row_bytes;
                let boundary = BATCH * bytes_per_expert;
                bank.fill(0xa5);
                assert!(direct
                    .row_tiled_range_into(BATCH..shape[0] + 1, &mut bank[boundary..])
                    .is_err());
                assert!(direct
                    .row_tiled_range_into(BATCH..shape[0], &mut bank[boundary + 1..])
                    .is_err());
                assert!(bank.iter().all(|&byte| byte == 0xa5));
                direct.row_tiled_range_into(0..BATCH, &mut bank[..boundary])?;
                assert!(bank[boundary..].iter().all(|&byte| byte == 0xa5));
                direct.row_tiled_range_into(BATCH..shape[0], &mut bank[boundary..])?;
                assert_eq!(bank, legacy);
                for expert in 0..shape[0] {
                    let shard = tensor.info().expert_row_shard(expert, rows.clone())?;
                    let source_start = (expert * shape[1] + rows.start) * row_bytes;
                    let start = data_start + source_start;
                    let range = shard.file_range();
                    assert_eq!(range, start..start + bytes_per_expert);
                    let encoded = &file_bytes[range];
                    assert_eq!(mapped.expert(expert)?, encoded);
                    assert_eq!(
                        encoded,
                        &tensor.bytes()[source_start..source_start + bytes_per_expert]
                    );
                    let expected =
                        &legacy[expert * bytes_per_expert..(expert + 1) * bytes_per_expert];
                    let mut tiled = vec![0xa5; bytes_per_expert + 2];
                    shard.row_tiled_into(encoded, &mut tiled[1..=bytes_per_expert])?;
                    assert_eq!(&tiled[1..=bytes_per_expert], expected);
                    tiled[1..=bytes_per_expert].fill(0x5a);
                    tensor.copy_expert_row_shard_tiled_into(
                        expert,
                        rows.clone(),
                        &mut tiled[1..=bytes_per_expert],
                    )?;
                    assert_eq!(&tiled[1..=bytes_per_expert], expected);
                    assert_eq!((tiled[0], tiled[bytes_per_expert + 1]), (0xa5, 0xa5));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn expert_row_shard_rejects_invalid_ranges_and_buffers() -> Result<()> {
        const NAME: &str = "blk.0.ffn_gate_exps.weight";
        let dtype = GgufDType::IQ2_XXS;
        let rows = 2 * TILE_ROWS;
        let row_bytes = dtype.type_size().unwrap();
        let file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: NAME,
                shape: vec![1, rows as u64, dtype.block_size().unwrap() as u64],
                dtype: dtype.raw(),
                data: vec![0; rows * row_bytes],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open_file(file.path())?;
        let tensor = archive.tensor_data(NAME)?;
        for (expert, range) in [
            (1, 0..TILE_ROWS),
            (0, 0..0),
            (0, 0..TILE_ROWS - 1),
            (0, rows - 1..rows + TILE_ROWS - 1),
            (0, Range { start: 2, end: 1 }),
        ] {
            assert!(tensor.info().expert_row_shard(expert, range).is_err());
        }
        let mut unsupported = tensor.info().clone();
        unsupported.dtype = GgufDType::Q4_K;
        assert!(unsupported.expert_row_shard(0, 0..TILE_ROWS).is_err());
        unsupported.dtype = dtype;
        unsupported.shape[2] = 0;
        assert!(unsupported.expert_row_shard(0, 0..TILE_ROWS).is_err());
        unsupported.shape.pop();
        assert!(unsupported.expert_row_shard(0, 0..TILE_ROWS).is_err());

        let shard = tensor.info().expert_row_shard(0, 0..TILE_ROWS)?;
        let len = TILE_ROWS * row_bytes;
        let mut tiled = vec![0xa5; len + 1];
        for encoded in [&tensor.bytes()[..len - 1], &tensor.bytes()[..len + 1]] {
            assert!(shard.row_tiled_into(encoded, &mut tiled[..len]).is_err());
        }
        assert!(shard
            .row_tiled_into(&tensor.bytes()[..len], &mut tiled)
            .is_err());
        assert!(tensor
            .copy_expert_row_shard_tiled_into(0, 0..TILE_ROWS, &mut tiled[..len - 1])
            .is_err());
        assert!(tiled.iter().all(|&byte| byte == 0xa5));
        Ok(())
    }

    #[test]
    fn catalogs_tensors_and_loads_supported_qtensor() -> Result<()> {
        let q4_data = vec![7; 36];
        let q8_1_data = vec![3; 36];
        let q8_k_data = vec![5; 292];
        let f32_data = (0..8)
            .flat_map(|value| (value as f32).to_le_bytes())
            .collect::<Vec<_>>();
        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "blk.0.attn_q.weight",
                    shape: vec![2, 32],
                    dtype: 2,
                    data: q4_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "blk.0.attn_k.weight",
                    shape: vec![1, 32],
                    dtype: 9,
                    data: q8_1_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "blk.0.attn_v.weight",
                    shape: vec![1, 256],
                    dtype: 15,
                    data: q8_k_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "output_norm.weight",
                    shape: vec![8],
                    dtype: 0,
                    data: f32_data.clone(),
                    offset: None,
                },
            ],
            DEFAULT_ALIGNMENT,
        );

        let archive = GgufArchive::open_file(file.path())?;
        assert_eq!(archive.shards().len(), 1);
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        let q4 = archive.tensor_info("blk.0.attn_q.weight")?;
        assert_eq!(q4.shape(), [2, 32]);
        assert_eq!(q4.dtype().raw(), 2);
        assert_eq!(q4.byte_len(), Some(36));
        assert_eq!(archive.tensor_data(q4.name())?.bytes(), q4_data);
        assert_eq!(
            q4.data_range().unwrap().start,
            archive.shards()[0].tensor_data_offset()
        );
        let q8_1 = archive.tensor_info("blk.0.attn_k.weight")?;
        assert_eq!(q8_1.byte_len(), Some(36));
        assert_eq!(
            archive.load_qtensor(q8_1.name(), &Device::Cpu)?.dtype(),
            GgmlDType::Q8_1
        );
        assert_eq!(archive.tensor_data(q8_1.name())?.bytes(), q8_1_data);
        let q8_k = archive.tensor_info("blk.0.attn_v.weight")?;
        assert_eq!(q8_k.byte_len(), Some(292));
        assert_eq!(
            archive.load_qtensor(q8_k.name(), &Device::Cpu)?.dtype(),
            GgmlDType::Q8K
        );
        assert_eq!(archive.tensor_data(q8_k.name())?.bytes(), q8_k_data);

        let dense = archive.load_qtensor("output_norm.weight", &Device::Cpu)?;
        assert_eq!(dense.dtype(), GgmlDType::F32);
        assert_eq!(dense.shape().dims(), [8]);
        assert_eq!(archive.tensor_data("output_norm.weight")?.bytes(), f32_data);
        Ok(())
    }

    #[test]
    fn retains_iq_and_future_dtype_codes() -> Result<()> {
        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "iq.weight",
                    shape: vec![256],
                    dtype: 16,
                    data: vec![1; 66],
                    offset: None,
                },
                TestTensor {
                    name: "future.weight",
                    shape: vec![32],
                    dtype: 999,
                    data: vec![2; 17],
                    offset: None,
                },
            ],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open_file(file.path())?;

        let iq = archive.tensor_info("iq.weight")?;
        assert_eq!(iq.dtype().raw(), 16);
        assert_eq!(iq.byte_len(), Some(66));
        assert_eq!(archive.tensor_data(iq.name())?.bytes().len(), 66);
        assert!(archive.load_qtensor(iq.name(), &Device::Cpu).is_err());

        let future = archive.tensor_info("future.weight")?;
        assert_eq!(future.dtype().raw(), 999);
        assert_eq!(future.byte_len(), None);
        assert!(archive.tensor_data(future.name()).is_err());
        assert_eq!(
            archive.tensor_storage_data(future.name())?.bytes().len(),
            DEFAULT_ALIGNMENT
        );
        Ok(())
    }

    #[test]
    fn orders_and_validates_split_shards() -> Result<()> {
        let first = write_test_gguf(
            &[
                ("general.architecture", Value::String("qwen3".to_string())),
                (GENERAL_ALIGNMENT, Value::U32(DEFAULT_ALIGNMENT as u32)),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let archive = GgufArchive::open([second.path(), first.path()])?;
        assert_eq!(archive.shards()[0].path(), first.path());
        assert_eq!(archive.shards()[1].path(), second.path());
        assert!(archive.contains_tensor("first.weight"));
        assert!(archive.contains_tensor("second.weight"));
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        Ok(())
    }

    #[test]
    fn merges_split_mmproj_component() -> Result<()> {
        let main_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("qwen3".to_string())),
                (GENERAL_TYPE, Value::String("model".to_string())),
                ("general.name", Value::String("text".to_string())),
                ("shared.value", Value::U32(7)),
            ],
            &[TestTensor {
                name: "token_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let component_first = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("general.name", Value::String("vision".to_string())),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
                (
                    "clip.projector_type",
                    Value::String("qwen3vl_merger".to_string()),
                ),
                ("shared.value", Value::U32(7)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let component_second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "mm.0.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![3; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path())?;
        let component = GgufArchive::open([component_second.path(), component_first.path()])?;
        archive.merge_component(component)?;

        assert_eq!(archive.shards().len(), 3);
        assert_eq!(archive.shards()[0].path(), main_file.path());
        assert_eq!(archive.shards()[1].path(), component_first.path());
        assert_eq!(archive.shards()[2].path(), component_second.path());
        assert_eq!(archive.tensor_info("token_embd.weight")?.shard_index(), 0);
        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(archive.tensor_info("mm.0.weight")?.shard_index(), 2);
        assert_eq!(
            archive.tensor_data("v.patch_embd.weight")?.bytes(),
            vec![2; 32]
        );
        assert_eq!(archive.tensor_data("mm.0.weight")?.bytes(), vec![3; 32]);
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        assert_eq!(
            archive.metadata_value(GENERAL_TYPE).unwrap().to_string()?,
            "model"
        );
        assert_eq!(
            archive
                .metadata_value("general.name")
                .unwrap()
                .to_string()?,
            "text"
        );
        assert_eq!(
            archive
                .metadata_value("clip.projector_type")
                .unwrap()
                .to_string()?,
            "qwen3vl_merger"
        );
        assert!(archive.metadata_value(SPLIT_COUNT).is_none());
        Ok(())
    }

    #[test]
    fn merges_multiple_mmproj_components() -> Result<()> {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let vision_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.has_vision_encoder", Value::Bool(true)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let audio_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.has_audio_encoder", Value::Bool(true)),
            ],
            &[TestTensor {
                name: "a.position_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path())?;
        archive.merge_components([
            GgufArchive::open_file(vision_file.path())?,
            GgufArchive::open_file(audio_file.path())?,
        ])?;

        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(
            archive.tensor_info("a.position_embd.weight")?.shard_index(),
            2
        );
        assert!(matches!(
            archive.metadata_value("clip.has_vision_encoder"),
            Some(Value::Bool(true))
        ));
        assert!(matches!(
            archive.metadata_value("clip.has_audio_encoder"),
            Some(Value::Bool(true))
        ));
        Ok(())
    }

    #[test]
    fn opens_split_and_independent_mmproj_components() -> Result<()> {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let vision_first = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let vision_second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "mm.0.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let audio = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
            ],
            &[TestTensor {
                name: "a.position_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![3; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let components = GgufArchive::open_components([
            vision_second.path(),
            vision_first.path(),
            audio.path(),
        ])?;

        assert_eq!(components.len(), 2);
        assert_eq!(components[0].shards().len(), 2);
        assert!(components[0].contains_tensor("v.patch_embd.weight"));
        assert!(components[0].contains_tensor("mm.0.weight"));
        assert_eq!(components[1].shards().len(), 1);
        assert!(components[1].contains_tensor("a.position_embd.weight"));

        let mut archive = GgufArchive::open_file(main_file.path())?;
        archive.merge_components(components)?;
        assert_eq!(archive.shards().len(), 4);
        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(archive.tensor_info("mm.0.weight")?.shard_index(), 2);
        assert_eq!(
            archive.tensor_info("a.position_embd.weight")?.shard_index(),
            3
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_or_duplicate_mmproj_components() {
        let main_file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let wrong_type_file = write_test_gguf(
            &[(GENERAL_TYPE, Value::String("model".to_string()))],
            &[],
            DEFAULT_ALIGNMENT,
        );
        let duplicate_file = write_test_gguf(
            &[(GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string()))],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path()).unwrap();
        let error = archive
            .merge_component(GgufArchive::open_file(wrong_type_file.path()).unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("must be `mmproj`"));
        let error = archive
            .merge_component(GgufArchive::open_file(duplicate_file.path()).unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("duplicated across components"));
        assert_eq!(archive.shards().len(), 1);
    }

    #[test]
    fn rejects_conflicting_component_metadata_atomically() {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let first_file = write_test_gguf(
            &[
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                (
                    "clip.projector_type",
                    Value::String("qwen3vl_merger".to_string()),
                ),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second_file = write_test_gguf(
            &[
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.projector_type", Value::String("gemma3".to_string())),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path()).unwrap();
        let error = archive
            .merge_components([
                GgufArchive::open_file(first_file.path()).unwrap(),
                GgufArchive::open_file(second_file.path()).unwrap(),
            ])
            .unwrap_err();
        assert!(error.to_string().contains("component metadata key"));
        assert_eq!(archive.shards().len(), 1);
        assert!(!archive.contains_tensor("first.weight"));
        assert!(!archive.contains_tensor("second.weight"));
        assert!(archive.metadata_value("clip.projector_type").is_none());
    }

    #[test]
    fn rejects_duplicate_split_tensor_names() {
        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open([first.path(), second.path()]).unwrap_err();
        assert!(error.to_string().contains("duplicated across shards"));
    }

    #[test]
    fn rejects_incomplete_splits_and_wrong_total_count() {
        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(1)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open_file(first.path()).unwrap_err();
        assert!(error
            .to_string()
            .contains("were supplied, but split metadata declares 2"));

        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(3)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(3)),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open([first.path(), second.path()]).unwrap_err();
        assert!(error.to_string().contains("declares 3 tensors"));
    }

    #[test]
    fn rejects_truncated_storage_and_unaligned_offsets() {
        let file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "truncated.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let shortened_len = fs::metadata(file.path()).unwrap().len() - 1;
        file.as_file().set_len(shortened_len).unwrap();
        let error = GgufArchive::open_file(file.path()).unwrap_err();
        assert!(error.to_string().contains("storage ends"));

        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "aligned.weight",
                    shape: vec![32],
                    dtype: 999,
                    data: vec![0; 17],
                    offset: Some(0),
                },
                TestTensor {
                    name: "unaligned.weight",
                    shape: vec![8],
                    dtype: 0,
                    data: vec![0; 32],
                    offset: Some(33),
                },
            ],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open_file(file.path()).unwrap_err();
        assert!(error.to_string().contains("not aligned"));
    }

    #[test]
    fn archive_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GgufArchive>();

        let file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let archive = Arc::new(GgufArchive::open_file(file.path()).unwrap());
        let copy = archive.clone();
        std::thread::spawn(move || {
            assert_eq!(copy.shards().len(), 1);
        })
        .join()
        .unwrap();
    }
}
