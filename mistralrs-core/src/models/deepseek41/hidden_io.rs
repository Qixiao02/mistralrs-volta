//! Hand-over files for the residual streams and the next segment's input, so two segments can run
//! one after the other on the same GPUs, or in different processes.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;

use super::layer::Stream;

const MAGIC: [u8; 8] = *b"DSV41HS1";
const KIND_STREAM: u32 = 1;
const KIND_MATRIX: u32 = 2;
const DTYPE_F32: u32 = 0;
const DTYPE_F16: u32 = 1;

struct Header {
    kind: u32,
    dtype: u32,
    start: u64,
    rows: u64,
    d1: u64,
    d2: u64,
}

impl Header {
    fn write(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(&MAGIC)?;
        out.write_all(&self.kind.to_le_bytes())?;
        out.write_all(&self.dtype.to_le_bytes())?;
        for value in [self.start, self.rows, self.d1, self.d2] {
            out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }

    fn read(input: &mut impl Read) -> Result<Self> {
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic)?;
        ensure!(magic == MAGIC, "not a DeepSeek-V4.1 hand-over file");
        let mut word = [0u8; 4];
        let mut long = [0u8; 8];
        input.read_exact(&mut word)?;
        let kind = u32::from_le_bytes(word);
        input.read_exact(&mut word)?;
        let dtype = u32::from_le_bytes(word);
        let mut longs = [0u64; 4];
        for value in &mut longs {
            input.read_exact(&mut long)?;
            *value = u64::from_le_bytes(long);
        }
        Ok(Self {
            kind,
            dtype,
            start: longs[0],
            rows: longs[1],
            d1: longs[2],
            d2: longs[3],
        })
    }
}

fn write_values(out: &mut impl Write, tensor: &Tensor, dtype: u32) -> Result<()> {
    let flat = tensor.flatten_all()?;
    if dtype == DTYPE_F16 {
        for value in flat.to_dtype(DType::F16)?.to_vec1::<f16>()? {
            out.write_all(&value.to_le_bytes())?;
        }
    } else {
        for value in flat.to_dtype(DType::F32)?.to_vec1::<f32>()? {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn read_values(
    input: &mut impl Read,
    count: usize,
    dtype: u32,
    shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let tensor = match dtype {
        DTYPE_F16 => {
            let mut bytes = vec![0u8; count * 2];
            input.read_exact(&mut bytes)?;
            let values: Vec<f16> = bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]))
                .collect();
            Tensor::from_vec(values, shape.to_vec(), device)?
        }
        DTYPE_F32 => {
            let mut bytes = vec![0u8; count * 4];
            input.read_exact(&mut bytes)?;
            let values: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Tensor::from_vec(values, shape.to_vec(), device)?
        }
        other => bail!("unknown hand-over element type {other}"),
    };
    Ok(tensor)
}

pub fn write_stream(path: &Path, start: usize, stream: &Stream) -> Result<()> {
    let (rows, streams, hidden) = stream.h.dims3()?;
    let mut out = BufWriter::new(File::create(path).with_context(|| path.display().to_string())?);
    Header {
        kind: KIND_STREAM,
        dtype: DTYPE_F32,
        start: start as u64,
        rows: rows as u64,
        d1: streams as u64,
        d2: hidden as u64,
    }
    .write(&mut out)?;
    write_values(&mut out, &stream.h, DTYPE_F32)?;
    write_values(&mut out, &stream.pre_mix, DTYPE_F32)?;
    out.flush()?;
    Ok(())
}

pub fn read_stream(path: &Path, device: &Device) -> Result<(usize, Stream)> {
    let mut input = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
    let header = Header::read(&mut input)?;
    ensure!(
        header.kind == KIND_STREAM,
        "{} holds no stream",
        path.display()
    );
    let (rows, streams, hidden) = (header.rows as usize, header.d1 as usize, header.d2 as usize);
    let h = read_values(
        &mut input,
        rows * streams * hidden,
        header.dtype,
        &[rows, streams, hidden],
        device,
    )?;
    let pre_mix = read_values(
        &mut input,
        rows * streams,
        header.dtype,
        &[rows, streams],
        device,
    )?;
    Ok((header.start as usize, Stream { h, pre_mix }))
}

/// Writes `[rows, width]` activations as they are, f16 or f32.
pub fn write_matrix(path: &Path, start: usize, x: &Tensor) -> Result<()> {
    let (rows, width) = x.dims2()?;
    let dtype = if x.dtype() == DType::F16 {
        DTYPE_F16
    } else {
        DTYPE_F32
    };
    let mut out = BufWriter::new(File::create(path).with_context(|| path.display().to_string())?);
    Header {
        kind: KIND_MATRIX,
        dtype,
        start: start as u64,
        rows: rows as u64,
        d1: width as u64,
        d2: 0,
    }
    .write(&mut out)?;
    write_values(&mut out, x, dtype)?;
    out.flush()?;
    Ok(())
}

pub fn read_matrix(path: &Path, device: &Device) -> Result<(usize, Tensor)> {
    let mut input = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
    let header = Header::read(&mut input)?;
    ensure!(
        header.kind == KIND_MATRIX,
        "{} holds no matrix",
        path.display()
    );
    let (rows, width) = (header.rows as usize, header.d1 as usize);
    let x = read_values(
        &mut input,
        rows * width,
        header.dtype,
        &[rows, width],
        device,
    )?;
    Ok((header.start as usize, x))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("dsv41-hidden-io-{}-{name}", std::process::id()))
    }

    #[test]
    fn streams_round_trip_bit_for_bit() -> Result<()> {
        let values: Vec<f32> = (0..2 * 4 * 6)
            .map(|i| (i as f32 * 0.37).sin() * 1e3)
            .collect();
        let mix: Vec<f32> = (0..2 * 4).map(|i| i as f32 / 7.0).collect();
        let stream = Stream {
            h: Tensor::from_vec(values.clone(), (2, 4, 6), &Device::Cpu)?,
            pre_mix: Tensor::from_vec(mix.clone(), (2, 4), &Device::Cpu)?,
        };
        let path = scratch("stream");
        write_stream(&path, 17, &stream)?;
        let (start, back) = read_stream(&path, &Device::Cpu)?;
        std::fs::remove_file(&path)?;
        assert_eq!(start, 17);
        assert_eq!(back.h.flatten_all()?.to_vec1::<f32>()?, values);
        assert_eq!(back.pre_mix.flatten_all()?.to_vec1::<f32>()?, mix);
        assert_eq!(back.h.dims(), &[2, 4, 6]);
        Ok(())
    }

    #[test]
    fn matrices_keep_their_element_type() -> Result<()> {
        let values: Vec<f32> = (0..3 * 5).map(|i| i as f32 * 0.25 - 2.0).collect();
        for dtype in [DType::F16, DType::F32] {
            let x = Tensor::from_vec(values.clone(), (3, 5), &Device::Cpu)?.to_dtype(dtype)?;
            let path = scratch(&format!("matrix-{dtype:?}"));
            write_matrix(&path, 4, &x)?;
            let (start, back) = read_matrix(&path, &Device::Cpu)?;
            std::fs::remove_file(&path)?;
            assert_eq!((start, back.dtype(), back.dims()), (4, dtype, &[3, 5][..]));
            assert_eq!(
                back.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
            );
        }
        Ok(())
    }

    #[test]
    fn foreign_and_mismatched_files_are_rejected() -> Result<()> {
        let path = scratch("foreign");
        std::fs::write(&path, b"not a hand-over file at all, just text")?;
        assert!(read_stream(&path, &Device::Cpu).is_err());
        let x = Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?;
        write_matrix(&path, 0, &x)?;
        assert!(read_stream(&path, &Device::Cpu).is_err());
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
