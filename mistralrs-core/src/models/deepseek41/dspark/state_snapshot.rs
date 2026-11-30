use anyhow::{bail, ensure, Context, Result};
use candle_core::{CpuStorage, DType, Device, Storage, Tensor};
use half::{f16, slice::HalfFloatSliceExt};

#[cfg(feature = "cuda")]
use candle_core::{
    cuda_backend::cudarc::driver::{sys, CudaStream},
    CudaStorage, Error, Shape,
};

use super::{DsparkModel, DsparkState, STAGES, WINDOW};

const MAGIC: &[u8; 8] = b"DS41DSP1";
const F16_BYTES: usize = size_of::<f16>();
const FIELD_BYTES: usize = size_of::<u64>();
const HEADER_BYTES: usize = MAGIC.len() + (3 + STAGES) * FIELD_BYTES;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DsparkSnapshotMemory {
    pub(crate) serialized_bytes: usize,
    /// Peak host staging in either copy direction on CUDA, excluding the serialized bytes.
    pub(crate) cuda_host_staging_bytes: usize,
    pub(crate) restored_window_bytes: usize,
}

pub(crate) struct DsparkSnapshotLayout {
    first: usize,
    end: Option<usize>,
    rows: usize,
    widths: [usize; STAGES],
    plane_bytes: [usize; STAGES],
    memory: DsparkSnapshotMemory,
}

impl DsparkSnapshotLayout {
    fn new(end: Option<usize>, widths: [usize; STAGES]) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "DSpark snapshots require a little-endian host"
        );
        ensure!(end != Some(0), "invalid DSpark committed end position");
        let rows = end.unwrap_or_default().min(WINDOW);
        let mut plane_bytes = [0; STAGES];
        let mut restored_window_bytes = 0usize;
        for (bytes, width) in plane_bytes.iter_mut().zip(widths) {
            ensure!(width > 0, "invalid DSpark window width");
            *bytes = rows
                .checked_mul(width)
                .and_then(|elems| elems.checked_mul(F16_BYTES))
                .context("DSpark snapshot window is too large")?;
            restored_window_bytes = restored_window_bytes
                .checked_add(*bytes)
                .context("DSpark snapshot windows are too large")?;
        }
        let serialized_bytes = HEADER_BYTES
            .checked_add(restored_window_bytes)
            .context("DSpark snapshot is too large")?;
        Ok(Self {
            first: end.unwrap_or_default() - rows,
            end,
            rows,
            widths,
            plane_bytes,
            memory: DsparkSnapshotMemory {
                serialized_bytes,
                cuda_host_staging_bytes: plane_bytes.into_iter().max().unwrap_or_default(),
                restored_window_bytes,
            },
        })
    }

    pub(crate) fn memory(&self) -> DsparkSnapshotMemory {
        self.memory
    }

    fn stage_count(&self) -> usize {
        if self.end.is_some() {
            STAGES
        } else {
            0
        }
    }

    fn header(&self) -> [u8; HEADER_BYTES] {
        let mut header = [0; HEADER_BYTES];
        header[..MAGIC.len()].copy_from_slice(MAGIC);
        let fields = [self.first, self.end.unwrap_or_default(), self.rows]
            .into_iter()
            .chain(self.widths);
        for (field, out) in fields.zip(header[MAGIC.len()..].chunks_exact_mut(FIELD_BYTES)) {
            out.copy_from_slice(&(field as u64).to_le_bytes());
        }
        header
    }
}

impl DsparkModel {
    pub(crate) fn snapshot_layout(&self, end: Option<usize>) -> Result<DsparkSnapshotLayout> {
        DsparkSnapshotLayout::new(
            end,
            std::array::from_fn(|stage| self.blocks[stage].attn.head_dim),
        )
    }
}

impl DsparkState {
    /// The caller reserves the output and staging before capture and publishes only on success.
    pub(crate) fn snapshot_into(
        &self,
        layout: &DsparkSnapshotLayout,
        output: &mut [u8],
    ) -> Result<()> {
        ensure!(
            self.first == layout.first && self.end == layout.end,
            "DSpark committed window positions do not match the snapshot layout"
        );
        ensure!(
            output.len() == layout.memory.serialized_bytes,
            "DSpark snapshot output length does not match the layout"
        );
        ensure!(
            self.windows.len() == layout.stage_count(),
            "invalid DSpark window count"
        );
        for (window, width) in self.windows.iter().zip(layout.widths) {
            ensure!(
                window.dtype() == DType::F16
                    && window.dims() == [layout.rows, width]
                    && window.is_contiguous(),
                "invalid DSpark F16 window layout"
            );
            ensure_snapshot_device(window.device())?;
        }
        let (header, mut payload) = output.split_at_mut(HEADER_BYTES);
        for (window, bytes) in self.windows.iter().zip(layout.plane_bytes) {
            let (plane, tail) = payload.split_at_mut(bytes);
            capture_window(window, plane)?;
            payload = tail;
        }
        header.copy_from_slice(&layout.header());
        Ok(())
    }

    pub(crate) fn restore_snapshot(
        &mut self,
        layout: &DsparkSnapshotLayout,
        input: &[u8],
        device: &Device,
    ) -> Result<()> {
        ensure!(
            input.len() == layout.memory.serialized_bytes,
            "DSpark snapshot is truncated or contains trailing data"
        );
        let (header, mut payload) = input.split_at(HEADER_BYTES);
        ensure!(
            header == layout.header(),
            "DSpark snapshot header does not match the committed layout"
        );
        ensure_snapshot_device(device)?;
        let mut windows = Vec::new();
        windows
            .try_reserve_exact(layout.stage_count())
            .context("reserving DSpark window handles")?;
        for stage in 0..layout.stage_count() {
            let (plane, tail) = payload.split_at(layout.plane_bytes[stage]);
            windows.push(restore_window(
                plane,
                (layout.rows, layout.widths[stage]),
                device,
            )?);
            payload = tail;
        }
        *self = Self {
            first: layout.first,
            end: layout.end,
            windows,
        };
        Ok(())
    }
}

fn ensure_snapshot_device(device: &Device) -> Result<()> {
    ensure!(
        device.is_cpu() || device.is_cuda(),
        "DSpark snapshots require CPU or CUDA tensors"
    );
    Ok(())
}

fn capture_window(window: &Tensor, output: &mut [u8]) -> Result<()> {
    let (storage, layout) = window.storage_and_layout();
    let (start, end) = layout
        .contiguous_offsets()
        .expect("validated DSpark window");
    let mut copy =
        |values: &[f16]| output.copy_from_slice(bytemuck::cast_slice(values.reinterpret_cast()));
    match &*storage {
        Storage::Cpu(CpuStorage::F16(values)) => copy(&values[start..end]),
        #[cfg(feature = "cuda")]
        Storage::Cuda(storage) => {
            let source = storage.as_cuda_slice::<f16>()?;
            let stream = source.stream();
            ensure_eager_stream(stream)?;
            let count = end - start;
            let mut values = reserve_window_values(count)?;
            values.resize(count, f16::ZERO);
            stream
                .memcpy_dtoh(&source.slice(start..end), &mut values)
                .map_err(Error::debug)?;
            stream.synchronize().map_err(Error::debug)?;
            copy(&values);
        }
        _ => bail!("unsupported DSpark F16 window storage"),
    }
    Ok(())
}

fn reserve_window_values(elements: usize) -> Result<Vec<f16>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .context("reserving a DSpark window")?;
    ensure!(
        values.capacity() == elements,
        "DSpark window capacity exceeds its transfer budget"
    );
    Ok(values)
}

fn restore_window(bytes: &[u8], shape: (usize, usize), device: &Device) -> Result<Tensor> {
    let mut values = reserve_window_values(bytes.len() / F16_BYTES)?;
    values.extend(
        bytes
            .chunks_exact(F16_BYTES)
            .map(|bits| f16::from_bits(u16::from_le_bytes([bits[0], bits[1]]))),
    );
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda) = device {
        let stream = cuda.cuda_stream();
        ensure_eager_stream(&stream)?;
        // Bypass the CUDA graph parameter cache so window bytes have no unbudgeted lifetime.
        let data = stream.clone_htod(&values).map_err(Error::debug)?;
        stream.synchronize().map_err(Error::debug)?;
        return Ok(Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(data, cuda.clone())),
            Shape::from(shape),
        )));
    }
    Ok(Tensor::from_vec(values, shape, device)?)
}

#[cfg(feature = "cuda")]
fn ensure_eager_stream(stream: &CudaStream) -> Result<()> {
    ensure!(
        stream.capture_status().map_err(Error::debug)?
            == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
        "cannot transfer a DSpark snapshot during CUDA graph capture"
    );
    Ok(())
}

#[cfg(test)]
impl DsparkSnapshotLayout {
    pub(crate) fn for_test(end: Option<usize>, widths: [usize; STAGES]) -> Result<Self> {
        Self::new(end, widths)
    }

    pub(crate) fn test_state(&self) -> Result<DsparkState> {
        const STAGE_BITS: [u16; STAGES] = [0x7e42, 0x8000, 0x0001];
        let windows = (0..self.stage_count())
            .map(|stage| {
                Tensor::from_vec(
                    vec![f16::from_bits(STAGE_BITS[stage]); self.plane_bytes[stage] / F16_BYTES],
                    (self.rows, self.widths[stage]),
                    &Device::Cpu,
                )
            })
            .collect::<candle_core::Result<_>>()?;
        Ok(DsparkState {
            first: self.first,
            end: self.end,
            windows,
        })
    }
}

#[cfg(test)]
#[path = "state_snapshot_tests.rs"]
mod tests;
