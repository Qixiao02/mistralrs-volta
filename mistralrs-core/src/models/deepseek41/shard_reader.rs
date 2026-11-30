//! Direct positioned reads from HF safetensors shards on Windows and Unix, with 2D matrix cuts and dtype decoding.

use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
};

use candle_core::Result;
use half::{bf16, f16};
use mistralrs_quant::Shard;
use serde::Deserialize;

const HEADER_LEN_BYTES: usize = 8;
const MAX_HEADER_BYTES: u64 = 1 << 30;
const METADATA_KEY: &str = "__metadata__";
const GATHER_BLOCK_BYTES: usize = 4 << 20;
const INDEX_FILE_NAME: &str = "model.safetensors.index.json";
const SINGLE_SHARD_NAME: &str = "model.safetensors";
const SAFETENSORS_EXT: &str = "safetensors";
const E8M0_NAN: u8 = 255;
const F32_EXP_SHIFT: u32 = 23;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ShardDtype {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "U8")]
    U8,
    #[serde(rename = "I8")]
    I8,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E8M0")]
    F8E8M0,
    #[serde(other)]
    Other,
}

impl ShardDtype {
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E8M0 | Self::Other => 1,
        }
    }
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: ShardDtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Located {
    pub file: usize,
    pub start: u64,
    pub bytes: u64,
    pub dtype: ShardDtype,
    pub shape: Vec<usize>,
}

impl Located {
    pub fn order(&self) -> (usize, u64) {
        (self.file, self.start)
    }

    pub fn matrix(&self) -> Result<(usize, usize)> {
        match self.shape.as_slice() {
            &[rows, cols] => Ok((rows, cols)),
            other => candle_core::bail!("expected a rank-2 tensor, got shape {other:?}"),
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    pub row0: usize,
    pub rows: usize,
    pub col0: usize,
    pub cols: usize,
}

impl Cut {
    pub fn whole((rows, cols): (usize, usize)) -> Self {
        Self {
            row0: 0,
            rows,
            col0: 0,
            cols,
        }
    }

    pub fn of_shard((rows, cols): (usize, usize), shard: Shard) -> Result<Self> {
        let (dim, start, len) = match shard {
            Shard::Simple {
                dim,
                rank,
                world_size,
            } => {
                if world_size == 0 || rank >= world_size {
                    candle_core::bail!("invalid shard rank {rank} for world_size {world_size}");
                }
                let size = match dim {
                    0 => rows,
                    1 => cols,
                    _ => candle_core::bail!("cannot cut a matrix along dimension {dim}"),
                };
                if !size.is_multiple_of(world_size) {
                    candle_core::bail!(
                        "dimension {dim} of size {size} does not split in {world_size}"
                    );
                }
                let block = size / world_size;
                (dim, rank * block, block)
            }
            Shard::Offset { dim, offset, len } => (dim, offset, len),
        };
        let whole = Self::whole((rows, cols));
        let cut = match dim {
            0 => Self {
                row0: start,
                rows: len,
                ..whole
            },
            1 => Self {
                col0: start,
                cols: len,
                ..whole
            },
            _ => candle_core::bail!("cannot cut a matrix along dimension {dim}"),
        };
        if cut.row0 + cut.rows > rows || cut.col0 + cut.cols > cols {
            candle_core::bail!("cut {cut:?} is outside a {rows} x {cols} matrix");
        }
        Ok(cut)
    }

    pub fn is_contiguous(&self, (_, cols): (usize, usize)) -> bool {
        self.col0 == 0 && self.cols == cols
    }
}

pub struct ShardReader {
    paths: Vec<PathBuf>,
    files: Vec<File>,
    tensors: HashMap<String, Located>,
}

fn read_header(file: &mut File, path: &Path) -> Result<(HashMap<String, RawTensor>, u64)> {
    let ctx = |what: &str| format!("{} of {}", what, path.display());
    let mut len_bytes = [0u8; HEADER_LEN_BYTES];
    file.read_exact(&mut len_bytes).map_err(|e| {
        candle_core::Error::msg(format!("{}: {e}", ctx("reading the header length")))
    })?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len > MAX_HEADER_BYTES {
        candle_core::bail!(
            "{}: header of {header_len} bytes",
            ctx("reading the header")
        );
    }
    let mut json = vec![0u8; header_len as usize];
    file.read_exact(&mut json)
        .map_err(|e| candle_core::Error::msg(format!("{}: {e}", ctx("reading the header"))))?;
    let mut raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&json)
        .map_err(|e| candle_core::Error::msg(format!("{}: {e}", ctx("parsing the header"))))?;
    raw.remove(METADATA_KEY);
    let tensors = raw
        .into_iter()
        .map(|(name, value)| {
            let tensor: RawTensor = serde_json::from_value(value).map_err(|e| {
                candle_core::Error::msg(format!(
                    "{}: tensor {name}: {e}",
                    ctx("parsing the header")
                ))
            })?;
            Ok((name, tensor))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    Ok((tensors, HEADER_LEN_BYTES as u64 + header_len))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

impl ShardReader {
    pub fn resolve_dir_files(dir: &Path) -> Result<Vec<PathBuf>> {
        let index_path = dir.join(INDEX_FILE_NAME);
        if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path).map_err(|e| {
                candle_core::Error::msg(format!("reading {}: {e}", index_path.display()))
            })?;
            let index: SafetensorsIndex = serde_json::from_str(&text).map_err(|e| {
                candle_core::Error::msg(format!("parsing {}: {e}", index_path.display()))
            })?;
            let files: BTreeSet<String> = index.weight_map.into_values().collect();
            if files.is_empty() {
                candle_core::bail!("{} has an empty weight_map", index_path.display());
            }
            return Ok(files.into_iter().map(|file| dir.join(file)).collect());
        }
        let single_path = dir.join(SINGLE_SHARD_NAME);
        if single_path.is_file() {
            return Ok(vec![single_path]);
        }
        let mut shards = Vec::new();
        let entries = std::fs::read_dir(dir)
            .map_err(|e| candle_core::Error::msg(format!("reading {}: {e}", dir.display())))?;
        for entry in entries {
            let entry = entry
                .map_err(|e| candle_core::Error::msg(format!("scanning {}: {e}", dir.display())))?;
            let path = entry.path();
            if path.is_file()
                && path.extension().and_then(|ext| ext.to_str()) == Some(SAFETENSORS_EXT)
            {
                shards.push(path);
            }
        }
        shards.sort();
        if shards.is_empty() {
            candle_core::bail!("no safetensors files or index found in {}", dir.display());
        }
        Ok(shards)
    }

    pub fn open_dir(dir: &Path) -> Result<Self> {
        let files = Self::resolve_dir_files(dir)?;
        Self::open(&files)
    }

    pub fn open(files: &[PathBuf]) -> Result<Self> {
        if files.is_empty() {
            candle_core::bail!("no safetensors files provided");
        }
        let mut opened = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();
        for (index, path) in files.iter().enumerate() {
            let mut file = File::open(path)
                .map_err(|e| candle_core::Error::msg(format!("opening {}: {e}", path.display())))?;
            let file_len = file
                .metadata()
                .map_err(|e| candle_core::Error::msg(format!("stat {}: {e}", path.display())))?
                .len();
            let (header, data_start) = read_header(&mut file, path)?;
            for (name, raw) in header {
                let [begin, end] = raw.data_offsets;
                let numel = raw
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d));
                let expected = numel
                    .and_then(|n| (n as u64).checked_mul(raw.dtype.size_in_bytes() as u64))
                    .ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "{}: tensor {name} shape {:?} overflows byte count",
                            path.display(),
                            raw.shape
                        ))
                    })?;
                if end < begin
                    || data_start.saturating_add(end) > file_len
                    || (raw.dtype != ShardDtype::Other && end - begin != expected)
                {
                    candle_core::bail!(
                        "{}: tensor {name} has invalid byte range [{begin}, {end}) for shape {:?}",
                        path.display(),
                        raw.shape
                    );
                }
                let loc = Located {
                    file: index,
                    start: data_start + begin,
                    bytes: end - begin,
                    dtype: raw.dtype,
                    shape: raw.shape,
                };
                if tensors.insert(name.clone(), loc).is_some() {
                    candle_core::bail!("{}: duplicate tensor {name} across shards", path.display());
                }
            }
            opened.push(file);
        }
        Ok(Self {
            paths: files.to_vec(),
            files: opened,
            tensors,
        })
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn file_path(&self, file_index: usize) -> Option<&Path> {
        self.paths.get(file_index).map(PathBuf::as_path)
    }

    pub fn get(&self, name: &str) -> Option<&Located> {
        self.tensors.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn read_at(&self, loc: &Located, offset: u64, dst: &mut [u8]) -> Result<()> {
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            candle_core::bail!("read offset overflow");
        };
        if end > loc.bytes {
            candle_core::bail!(
                "read of {} bytes at {offset} is past the {} bytes of the tensor",
                dst.len(),
                loc.bytes
            );
        }
        read_exact_at(&self.files[loc.file], dst, loc.start + offset)
            .map_err(|e| candle_core::Error::msg(format!("reading a tensor: {e}")))
    }

    pub fn read_all(&self, loc: &Located) -> Result<Vec<u8>> {
        let len = usize::try_from(loc.bytes)
            .map_err(|_| candle_core::Error::msg("tensor byte count exceeds usize"))?;
        let mut buf = vec![0u8; len];
        self.read_at(loc, 0, &mut buf)?;
        Ok(buf)
    }

    pub fn read_rows(
        &self,
        loc: &Located,
        cut: &Cut,
        rows: Range<usize>,
        scratch: &mut Vec<u8>,
        dst: &mut [u8],
    ) -> Result<()> {
        let shape = loc.matrix()?;
        let elem = loc.dtype.size_in_bytes();
        let row_bytes = shape.1 * elem;
        let out_row = cut.cols * elem;
        if rows.end > cut.rows || dst.len() != rows.len() * out_row {
            candle_core::bail!(
                "rows {rows:?} of {cut:?} do not fit a {} byte buffer",
                dst.len()
            );
        }
        if rows.is_empty() || cut.cols == 0 {
            return Ok(());
        }
        let first = cut.row0 + rows.start;
        if cut.is_contiguous(shape) {
            return self.read_at(loc, (first * row_bytes) as u64, dst);
        }
        let col_offset = cut.col0 * elem;
        let block_rows = (GATHER_BLOCK_BYTES / row_bytes).max(1);
        let mut done = 0;
        while done < rows.len() {
            let take = block_rows.min(rows.len() - done);
            if scratch.len() < take * row_bytes {
                scratch.resize(take * row_bytes, 0);
            }
            self.read_at(
                loc,
                ((first + done) * row_bytes) as u64,
                &mut scratch[..take * row_bytes],
            )?;
            for r in 0..take {
                let from = r * row_bytes + col_offset;
                let to = (done + r) * out_row;
                dst[to..to + out_row].copy_from_slice(&scratch[from..from + out_row]);
            }
            done += take;
        }
        Ok(())
    }

    pub fn read_cut(&self, loc: &Located, cut: &Cut) -> Result<Vec<u8>> {
        let elem = loc.dtype.size_in_bytes();
        let mut dst = vec![0u8; cut.rows * cut.cols * elem];
        let mut scratch = Vec::new();
        self.read_rows(loc, cut, 0..cut.rows, &mut scratch, &mut dst)?;
        Ok(dst)
    }

    pub fn read_f32(&self, loc: &Located) -> Result<Vec<f32>> {
        let raw = self.read_all(loc)?;
        decode_f32_slice(loc.dtype, &raw)
    }

    pub fn release_pages(&self, loc: &Located, offset: u64, len: u64) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // Safety: plain syscall on an open descriptor this reader owns.
            unsafe {
                libc::posix_fadvise(
                    self.files[loc.file].as_raw_fd(),
                    (loc.start + offset) as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(unix))]
        let _ = (loc, offset, len);
    }

    pub fn release_all_pages(&self) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            for file in &self.files {
                // Safety: plain fadvise hint on an open descriptor owned by this reader.
                unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
    }
}

pub fn decode_f32_slice(dtype: ShardDtype, bytes: &[u8]) -> Result<Vec<f32>> {
    let elem = dtype.size_in_bytes();
    if !bytes.len().is_multiple_of(elem) {
        candle_core::bail!(
            "byte length {} is not a multiple of {dtype:?} element size {elem}",
            bytes.len()
        );
    }
    match dtype {
        ShardDtype::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        ShardDtype::Bf16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        ShardDtype::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        ShardDtype::F8E4M3 => Ok(bytes
            .iter()
            .map(|&b| float8::F8E4M3::from_bits(b).to_f32())
            .collect()),
        ShardDtype::F8E8M0 => {
            let mut out = Vec::with_capacity(bytes.len());
            for &b in bytes {
                if b == E8M0_NAN {
                    candle_core::bail!("F8_E8M0 data contains NaN (255)");
                }
                out.push(f32::from_bits(u32::from(b) << F32_EXP_SHIFT));
            }
            Ok(out)
        }
        ShardDtype::U8 | ShardDtype::I8 | ShardDtype::Other => {
            candle_core::bail!("cannot decode {dtype:?} bytes as f32")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use safetensors::tensor::{Dtype as SafeDtype, TensorView};

    const ROWS: usize = 12;
    const COLS: usize = 40;

    fn write_shard(dir: &Path) -> anyhow::Result<(PathBuf, Tensor, Tensor)> {
        let dev = Device::Cpu;
        let bytes = Tensor::arange(0u32, (ROWS * COLS) as u32, &dev)?
            .to_dtype(DType::U8)?
            .reshape((ROWS, COLS))?;
        let halves = Tensor::arange(0f32, (ROWS * COLS) as f32, &dev)?
            .to_dtype(DType::BF16)?
            .reshape((ROWS, COLS))?;
        let mut tensors = HashMap::new();
        tensors.insert("bytes".to_string(), bytes.clone());
        tensors.insert("halves".to_string(), halves.clone());
        let path = dir.join("shard.safetensors");
        candle_core::safetensors::save(&tensors, &path)?;
        Ok((path, bytes, halves))
    }

    fn cut_bytes(t: &Tensor, cut: &Cut) -> anyhow::Result<Vec<u8>> {
        let part = t
            .narrow(0, cut.row0, cut.rows)?
            .narrow(1, cut.col0, cut.cols)?
            .contiguous()?;
        Ok(match t.dtype() {
            DType::U8 => part.flatten_all()?.to_vec1::<u8>()?,
            _ => part
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                .collect(),
        })
    }

    #[test]
    fn reads_match_the_tensor_for_row_column_and_whole_cuts() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let (path, bytes, halves) = write_shard(dir.path())?;
        let reader = ShardReader::open(&[path])?;
        let cuts = [
            Cut::whole((ROWS, COLS)),
            Cut::of_shard(
                (ROWS, COLS),
                Shard::Simple {
                    dim: 0,
                    rank: 1,
                    world_size: 4,
                },
            )?,
            Cut::of_shard(
                (ROWS, COLS),
                Shard::Simple {
                    dim: 1,
                    rank: 3,
                    world_size: 4,
                },
            )?,
            Cut::of_shard(
                (ROWS, COLS),
                Shard::Offset {
                    dim: 1,
                    offset: 5,
                    len: 9,
                },
            )?,
        ];
        for (name, tensor) in [("bytes", &bytes), ("halves", &halves)] {
            let loc = reader.get(name).expect("indexed").clone();
            for cut in &cuts {
                let want = cut_bytes(tensor, cut)?;
                let mut scratch = Vec::new();
                let mut got = vec![0u8; want.len()];
                reader.read_rows(&loc, cut, 0..cut.rows, &mut scratch, &mut got)?;
                assert_eq!(got, want, "{name} {cut:?}");
                assert_eq!(reader.read_cut(&loc, cut)?, want, "{name} read_cut");
                let mid = cut.rows / 2;
                let out_row = cut.cols * loc.dtype.size_in_bytes();
                let mut halves_got = vec![0u8; want.len()];
                let (a, b) = halves_got.split_at_mut(mid * out_row);
                reader.read_rows(&loc, cut, 0..mid, &mut scratch, a)?;
                reader.read_rows(&loc, cut, mid..cut.rows, &mut scratch, b)?;
                assert_eq!(halves_got, want, "{name} {cut:?} in two reads");
            }
        }
        Ok(())
    }

    #[test]
    fn cuts_follow_shard_apply_to() -> anyhow::Result<()> {
        let t = Tensor::arange(0u32, (ROWS * COLS) as u32, &Device::Cpu)?.reshape((ROWS, COLS))?;
        for shard in [
            Shard::Simple {
                dim: 0,
                rank: 2,
                world_size: 3,
            },
            Shard::Simple {
                dim: 1,
                rank: 0,
                world_size: 8,
            },
            Shard::Offset {
                dim: 1,
                offset: 7,
                len: 11,
            },
        ] {
            let cut = Cut::of_shard((ROWS, COLS), shard)?;
            let want = shard
                .apply_to(&t)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let got = cut_bytes(&t.to_dtype(DType::U8)?, &cut)?;
            assert_eq!(got.len(), want.len(), "{shard:?}");
            assert!(
                got.iter().zip(&want).all(|(g, w)| *g as u32 == *w % 256),
                "{shard:?}"
            );
        }
        assert!(Cut::of_shard(
            (ROWS, COLS),
            Shard::Simple {
                dim: 0,
                rank: 0,
                world_size: 5,
            }
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn open_dir_supports_single_file_and_index_json_with_all_dtypes() -> anyhow::Result<()> {
        let single_dir = tempfile::tempdir()?;
        let raw_i8 = [0x12u8, 0xfeu8, 0x80u8, 0x7fu8];
        let raw_e8m0 = [127u8, 128u8];
        let raw_fp8 = [float8::F8E4M3::from_f32(1.5).to_bits(); 2];
        let raw_f16: Vec<u8> = [1.25f32, -0.5f32]
            .into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        let views = vec![
            ("q_i8", TensorView::new(SafeDtype::I8, vec![2, 2], &raw_i8)?),
            (
                "s_e8m0",
                TensorView::new(SafeDtype::F8_E8M0, vec![2], &raw_e8m0)?,
            ),
        ];
        safetensors::serialize_to_file(views, None, &single_dir.path().join(SINGLE_SHARD_NAME))?;
        let single_reader = ShardReader::open_dir(single_dir.path())?;
        assert_eq!(single_reader.get("q_i8").unwrap().dtype, ShardDtype::I8);
        assert_eq!(
            single_reader.get("s_e8m0").unwrap().dtype,
            ShardDtype::F8E8M0
        );

        let multi_dir = tempfile::tempdir()?;
        let s1_path = multi_dir.path().join("shard-00001.safetensors");
        let s2_path = multi_dir.path().join("shard-00002.safetensors");
        safetensors::serialize_to_file(
            vec![(
                "fp8",
                TensorView::new(SafeDtype::F8_E4M3, vec![2], &raw_fp8)?,
            )],
            None,
            &s1_path,
        )?;
        safetensors::serialize_to_file(
            vec![("f16", TensorView::new(SafeDtype::F16, vec![2], &raw_f16)?)],
            None,
            &s2_path,
        )?;
        let index_json = serde_json::json!({
            "weight_map": {
                "fp8": "shard-00001.safetensors",
                "f16": "shard-00002.safetensors"
            }
        });
        std::fs::write(
            multi_dir.path().join(INDEX_FILE_NAME),
            serde_json::to_string(&index_json)?,
        )?;
        let multi_reader = ShardReader::open_dir(multi_dir.path())?;
        assert_eq!(multi_reader.paths().len(), 2);
        assert_eq!(multi_reader.get("fp8").unwrap().dtype, ShardDtype::F8E4M3);
        assert_eq!(
            multi_reader.read_f32(multi_reader.get("fp8").unwrap())?,
            vec![1.5, 1.5]
        );
        assert_eq!(
            multi_reader.read_f32(multi_reader.get("f16").unwrap())?,
            vec![1.25, -0.5]
        );
        Ok(())
    }

    #[test]
    fn decode_f32_slice_handles_floats_and_rejects_ints_or_misaligned() {
        let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            decode_f32_slice(ShardDtype::F32, &f32_bytes).unwrap(),
            vec![1.5, -2.25]
        );
        let bf16_bytes: Vec<u8> = [3.5f32, -0.5f32]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();
        assert_eq!(
            decode_f32_slice(ShardDtype::Bf16, &bf16_bytes).unwrap(),
            vec![3.5, -0.5]
        );
        assert_eq!(
            decode_f32_slice(ShardDtype::F8E8M0, &[127, 128]).unwrap(),
            vec![1.0, 2.0]
        );
        assert!(decode_f32_slice(ShardDtype::F8E8M0, &[255]).is_err());
        assert!(decode_f32_slice(ShardDtype::U8, &[1, 2]).is_err());
        assert!(decode_f32_slice(ShardDtype::I8, &[1, 2]).is_err());
        assert!(decode_f32_slice(ShardDtype::F32, &[1, 2, 3]).is_err());
    }

    #[test]
    fn a_read_past_the_tensor_is_an_error() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let (path, ..) = write_shard(dir.path())?;
        let reader = ShardReader::open(&[path])?;
        let loc = reader.get("bytes").expect("indexed").clone();
        let mut dst = vec![0u8; 8];
        assert!(reader.read_at(&loc, loc.bytes - 4, &mut dst).is_err());
        reader.read_at(&loc, loc.bytes - 8, &mut dst)?;
        Ok(())
    }
}
