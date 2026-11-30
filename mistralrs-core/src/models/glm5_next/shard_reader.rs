//! Direct reads from the HF safetensors shards: an index over the shard headers, positioned reads of byte ranges, and the
//! cut of a row-major matrix that one tensor-parallel rank holds, so a rank reads and copies only what it needs.

use std::{collections::HashMap, fs::File, io::Read, ops::Range, path::PathBuf};

use candle_core::Result;
use mistralrs_quant::Shard;
use serde::Deserialize;

const HEADER_LEN_BYTES: usize = 8;
const MAX_HEADER_BYTES: u64 = 1 << 30;
const METADATA_KEY: &str = "__metadata__";
/// Rows of a column cut are read in blocks of about this many bytes, then gathered.
const GATHER_BLOCK_BYTES: usize = 4 << 20;

/// The element types the direct loader moves; anything else is read through the generic path.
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
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(other)]
    Other,
}

impl ShardDtype {
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::U8 | Self::F8E4M3 | Self::Other => 1,
        }
    }
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: ShardDtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Where one tensor's bytes sit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Located {
    file: usize,
    start: u64,
    pub bytes: u64,
    pub dtype: ShardDtype,
    pub shape: Vec<usize>,
}

impl Located {
    /// Position in the shard files: orders reads so they move forward through each file.
    pub fn order(&self) -> (usize, u64) {
        (self.file, self.start)
    }

    /// `(rows, cols)` of a rank-2 tensor.
    pub fn matrix(&self) -> Result<(usize, usize)> {
        match self.shape.as_slice() {
            &[rows, cols] => Ok((rows, cols)),
            other => candle_core::bail!("expected a rank-2 tensor, got shape {other:?}"),
        }
    }
}

/// A rectangle of a row-major matrix, in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    pub row0: usize,
    pub rows: usize,
    pub col0: usize,
    pub cols: usize,
}

impl Cut {
    /// The whole `[rows, cols]` matrix.
    pub fn whole((rows, cols): (usize, usize)) -> Self {
        Self {
            row0: 0,
            rows,
            col0: 0,
            cols,
        }
    }

    /// The part of a `[rows, cols]` matrix that `shard` selects, the way `Shard::apply_to` slices it.
    pub fn of_shard((rows, cols): (usize, usize), shard: Shard) -> Result<Self> {
        let (dim, start, len) = match shard {
            Shard::Simple {
                dim,
                rank,
                world_size,
            } => {
                let size = match dim {
                    0 => rows,
                    1 => cols,
                    _ => candle_core::bail!("cannot cut a matrix along dimension {dim}"),
                };
                if size % world_size != 0 {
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

    /// Whether the cut's bytes are one run of the tensor's bytes.
    pub fn is_contiguous(&self, (_, cols): (usize, usize)) -> bool {
        self.col0 == 0 && self.cols == cols
    }
}

/// The shard files of a checkpoint with an index of every tensor in them.
pub struct ShardReader {
    files: Vec<File>,
    tensors: HashMap<String, Located>,
}

fn read_header(file: &mut File, path: &PathBuf) -> Result<(HashMap<String, RawTensor>, u64)> {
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
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        for (index, path) in paths.iter().enumerate() {
            let mut file = File::open(path)
                .map_err(|e| candle_core::Error::msg(format!("opening {}: {e}", path.display())))?;
            let (header, data_start) = read_header(&mut file, path)?;
            for (name, raw) in header {
                let [begin, end] = raw.data_offsets;
                let expected =
                    raw.shape.iter().product::<usize>() as u64 * raw.dtype.size_in_bytes() as u64;
                if end < begin || (raw.dtype != ShardDtype::Other && end - begin != expected) {
                    candle_core::bail!(
                        "{}: tensor {name} has {} bytes for shape {:?}",
                        path.display(),
                        end.saturating_sub(begin),
                        raw.shape
                    );
                }
                tensors.insert(
                    name,
                    Located {
                        file: index,
                        start: data_start + begin,
                        bytes: end - begin,
                        dtype: raw.dtype,
                        shape: raw.shape,
                    },
                );
            }
            files.push(file);
        }
        Ok(Self { files, tensors })
    }

    pub fn get(&self, name: &str) -> Option<&Located> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// `dst.len()` bytes of the tensor starting `offset` bytes into it.
    pub fn read_at(&self, loc: &Located, offset: u64, dst: &mut [u8]) -> Result<()> {
        if offset + dst.len() as u64 > loc.bytes {
            candle_core::bail!(
                "read of {} bytes at {offset} is past the {} bytes of the tensor",
                dst.len(),
                loc.bytes
            );
        }
        read_exact_at(&self.files[loc.file], dst, loc.start + offset)
            .map_err(|e| candle_core::Error::msg(format!("reading a tensor: {e}")))
    }

    /// Rows `rows` (relative to the cut) of `cut` into `dst`, packed row after row; `scratch` holds whole source rows
    /// when the cut does not span them.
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

    /// Asks the kernel to drop the cached pages of `len` bytes at `offset` of the tensor, once they are copied out and no
    /// other reader needs them; a hint, so failures are ignored.
    pub fn release_pages(&self, loc: &Located, offset: u64, len: u64) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // Safety: plain syscall on a descriptor this reader owns.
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    const ROWS: usize = 12;
    const COLS: usize = 40;

    fn write_shard(dir: &std::path::Path) -> anyhow::Result<(PathBuf, Tensor, Tensor)> {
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
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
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
                // The same rows read in two halves land in the same place.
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
                world_size: 5
            }
        )
        .is_err());
        Ok(())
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
