//! A reader for uncompressed `.npz` archives (`numpy.savez`), the format of the golden data.

use std::{collections::HashMap, path::Path};

use anyhow::{bail, ensure, Context, Result};

const EOCD_SIGNATURE: u32 = 0x0605_4b50;
const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
const EOCD_MIN_LEN: usize = 22;
const CENTRAL_HEADER_LEN: usize = 46;
const LOCAL_HEADER_LEN: usize = 30;
const METHOD_STORED: u16 = 0;
const NPY_MAGIC: &[u8] = b"\x93NUMPY";

#[derive(Debug, Clone, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
    /// Any other dtype (strings, ...): present but not decoded.
    Other(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl Npy {
    pub fn f32(&self) -> Result<&[f32]> {
        match &self.data {
            NpyData::F32(v) => Ok(v),
            other => bail!("array holds {other:?}, not f32"),
        }
    }

    pub fn f64(&self) -> Result<&[f64]> {
        match &self.data {
            NpyData::F64(v) => Ok(v),
            other => bail!("array holds {other:?}, not f64"),
        }
    }

    pub fn i32(&self) -> Result<&[i32]> {
        match &self.data {
            NpyData::I32(v) => Ok(v),
            other => bail!("array holds {other:?}, not i32"),
        }
    }

    pub fn i64(&self) -> Result<&[i64]> {
        match &self.data {
            NpyData::I64(v) => Ok(v),
            other => bail!("array holds {other:?}, not i64"),
        }
    }

    /// Integer arrays of either width as i64.
    pub fn ints(&self) -> Result<Vec<i64>> {
        match &self.data {
            NpyData::I64(v) => Ok(v.clone()),
            NpyData::I32(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            other => bail!("array holds {other:?}, not integers"),
        }
    }

    pub fn u8(&self) -> Result<&[u8]> {
        match &self.data {
            NpyData::U8(v) => Ok(v),
            other => bail!("array holds {other:?}, not u8"),
        }
    }

    pub fn bools(&self) -> Result<&[bool]> {
        match &self.data {
            NpyData::Bool(v) => Ok(v),
            other => bail!("array holds {other:?}, not bool"),
        }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct Npz {
    arrays: HashMap<String, Npy>,
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        bytes
            .get(at..at + 2)
            .context("zip entry out of range")?
            .try_into()?,
    ))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(at..at + 4)
            .context("zip entry out of range")?
            .try_into()?,
    ))
}

fn parse_header(header: &str) -> Result<(String, Vec<usize>)> {
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|rest| rest.split('\'').nth(1))
        .context("no descr in the npy header")?
        .to_string();
    ensure!(
        header.contains("'fortran_order': False"),
        "Fortran-ordered arrays are not supported"
    );
    let shape_text = header
        .split("'shape':")
        .nth(1)
        .and_then(|rest| rest.split('(').nth(1))
        .and_then(|rest| rest.split(')').next())
        .context("no shape in the npy header")?;
    let shape = shape_text
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<usize>().context("bad npy shape"))
        .collect::<Result<Vec<_>>>()?;
    Ok((descr, shape))
}

fn parse_npy(bytes: &[u8]) -> Result<Npy> {
    ensure!(bytes.starts_with(NPY_MAGIC), "not an npy array");
    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => (usize::from(u16_at(bytes, 8)?), 10),
        2 | 3 => (u32_at(bytes, 8)? as usize, 12),
        other => bail!("unsupported npy version {other}"),
    };
    let header = std::str::from_utf8(
        bytes
            .get(header_start..header_start + header_len)
            .context("truncated npy header")?,
    )?;
    let (descr, shape) = parse_header(header)?;
    let count: usize = shape.iter().product();
    let payload = &bytes[header_start + header_len..];
    let count = if descr.starts_with("<U") || descr.starts_with("|S") {
        0
    } else {
        count
    };
    let need = |width: usize| -> Result<&[u8]> {
        payload
            .get(..count * width)
            .with_context(|| format!("npy payload holds fewer than {count} elements"))
    };
    let data = match descr.as_str() {
        "<f4" => NpyData::F32(
            need(4)?
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ),
        "<f8" => NpyData::F64(
            need(8)?
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().expect("chunk")))
                .collect(),
        ),
        "<i4" => NpyData::I32(
            need(4)?
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ),
        "<i8" => NpyData::I64(
            need(8)?
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().expect("chunk")))
                .collect(),
        ),
        "|i1" => NpyData::I8(need(1)?.iter().map(|&b| b as i8).collect()),
        "|u1" => NpyData::U8(need(1)?.to_vec()),
        "|b1" => NpyData::Bool(need(1)?.iter().map(|&b| b != 0).collect()),
        other => NpyData::Other(other.to_string()),
    };
    Ok(Npy { shape, data })
}

impl Npz {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= EOCD_MIN_LEN, "not a zip archive");
        let eocd = (0..=bytes.len() - EOCD_MIN_LEN)
            .rev()
            .find(|&at| u32_at(bytes, at).is_ok_and(|sig| sig == EOCD_SIGNATURE))
            .context("no zip end-of-central-directory record")?;
        let entries = usize::from(u16_at(bytes, eocd + 10)?);
        let mut at = u32_at(bytes, eocd + 16)? as usize;
        let mut arrays = HashMap::new();
        for _ in 0..entries {
            ensure!(
                u32_at(bytes, at)? == CENTRAL_SIGNATURE,
                "bad zip central directory"
            );
            let method = u16_at(bytes, at + 10)?;
            let size = u32_at(bytes, at + 20)? as usize;
            let name_len = usize::from(u16_at(bytes, at + 28)?);
            let extra_len = usize::from(u16_at(bytes, at + 30)?);
            let comment_len = usize::from(u16_at(bytes, at + 32)?);
            let local = u32_at(bytes, at + 42)? as usize;
            let name = std::str::from_utf8(
                bytes
                    .get(at + CENTRAL_HEADER_LEN..at + CENTRAL_HEADER_LEN + name_len)
                    .context("truncated zip entry name")?,
            )?
            .trim_end_matches(".npy")
            .to_string();
            ensure!(
                method == METHOD_STORED,
                "entry `{name}` is compressed; write the archive with numpy.savez"
            );
            ensure!(
                u32_at(bytes, local)? == LOCAL_SIGNATURE,
                "bad zip local header"
            );
            let local_name = usize::from(u16_at(bytes, local + 26)?);
            let local_extra = usize::from(u16_at(bytes, local + 28)?);
            let start = local + LOCAL_HEADER_LEN + local_name + local_extra;
            let data = bytes
                .get(start..start + size)
                .with_context(|| format!("truncated data of `{name}`"))?;
            arrays.insert(
                name.clone(),
                parse_npy(data).with_context(|| format!("array `{name}`"))?,
            );
            at += CENTRAL_HEADER_LEN + name_len + extra_len + comment_len;
        }
        Ok(Self { arrays })
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path).with_context(|| path.display().to_string())?)
            .with_context(|| path.display().to_string())
    }

    pub fn get(&self, name: &str) -> Result<&Npy> {
        self.arrays
            .get(name)
            .with_context(|| format!("the archive has no array `{name}`"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.arrays.keys()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy(descr: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = NPY_MAGIC.to_vec();
        out.extend([1, 0]);
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(payload);
        out
    }

    fn stored_zip(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let local = out.len() as u32;
            out.extend(LOCAL_SIGNATURE.to_le_bytes());
            out.extend([20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend(0u32.to_le_bytes());
            out.extend((data.len() as u32).to_le_bytes());
            out.extend((data.len() as u32).to_le_bytes());
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(data);
            central.extend(CENTRAL_SIGNATURE.to_le_bytes());
            central.extend([20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend(0u32.to_le_bytes());
            central.extend((data.len() as u32).to_le_bytes());
            central.extend((data.len() as u32).to_le_bytes());
            central.extend((name.len() as u16).to_le_bytes());
            central.extend([0u8; 12]);
            central.extend(local.to_le_bytes());
            central.extend(name.as_bytes());
        }
        let central_at = out.len() as u32;
        out.extend(&central);
        out.extend(EOCD_SIGNATURE.to_le_bytes());
        out.extend([0u8; 4]);
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((central.len() as u32).to_le_bytes());
        out.extend(central_at.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out
    }

    #[test]
    fn reads_stored_arrays_of_every_supported_dtype() -> Result<()> {
        let floats: Vec<u8> = [1.5f32, -2.0, 3.25, 0.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let ints: Vec<u8> = [-1i32, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let longs: Vec<u8> = [1i64 << 40, -5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let zip = stored_zip(&[
            ("a.npy", npy("<f4", "(2, 3)", &floats)),
            ("b.npy", npy("<i4", "(3,)", &ints)),
            ("c.npy", npy("<i8", "(2,)", &longs)),
            ("d.npy", npy("|u1", "(4,)", &[0, 1, 255, 7])),
            ("e.npy", npy("|b1", "(2,)", &[1, 0])),
            ("scalar.npy", npy("<i8", "()", &9i64.to_le_bytes())),
        ]);
        let npz = Npz::from_bytes(&zip)?;
        assert_eq!(npz.get("a")?.shape, [2, 3]);
        assert_eq!(npz.get("a")?.f32()?, [1.5, -2.0, 3.25, 0.0, 7.0, 8.0]);
        assert_eq!(npz.get("b")?.i32()?, [-1, 2, 3]);
        assert_eq!(npz.get("c")?.i64()?, [1 << 40, -5]);
        assert_eq!(npz.get("d")?.u8()?, [0, 1, 255, 7]);
        assert_eq!(npz.get("e")?.bools()?, [true, false]);
        assert_eq!(npz.get("scalar")?.shape, Vec::<usize>::new());
        assert_eq!(npz.get("scalar")?.i64()?, [9]);
        assert!(npz.get("missing").is_err());
        assert!(npz.get("a")?.i32().is_err());
        Ok(())
    }

    #[test]
    fn rejects_non_archives_and_truncated_payloads() {
        assert!(Npz::from_bytes(b"not a zip at all, really not a zip").is_err());
        let zip = stored_zip(&[("a.npy", npy("<f4", "(4,)", &[0u8; 8]))]);
        assert!(Npz::from_bytes(&zip).is_err());
    }

    #[test]
    fn integer_arrays_of_both_widths_read_as_i64() {
        let wide = Npy {
            shape: vec![2],
            data: NpyData::I64(vec![1, -2]),
        };
        let narrow = Npy {
            shape: vec![2],
            data: NpyData::I32(vec![3, -4]),
        };
        let floats = Npy {
            shape: vec![1],
            data: NpyData::F32(vec![0.5]),
        };
        assert_eq!(wide.ints().unwrap(), [1, -2]);
        assert_eq!(narrow.ints().unwrap(), [3, -4]);
        assert!(floats.ints().is_err());
    }
}
