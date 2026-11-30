use candle_core::{DType, Device, Error, Result, Storage, Tensor, WithDType};
use half::{f16, slice::HalfFloatSliceExt};

#[cfg(feature = "cuda")]
use candle_core::{
    cuda_backend::{
        cudarc::driver::{sys, CudaStream, DeviceRepr},
        CudaDType,
    },
    CudaDevice, CudaStorage, Shape,
};

#[cfg(feature = "cuda")]
use std::sync::Arc;

use super::{
    snapshot_dtype, ParsedSnapshot, SeqState, SnapshotField, SnapshotRows, KV_SNAPSHOT_MAGIC,
    KV_SNAPSHOT_TENSOR_HEADER, KV_SNAPSHOT_TRANSFER_BYTES,
};
use crate::models::deepseek41::model::Deepseek41Model;

/// Bulk byte capacities; fixed per-layer metadata and device allocator overhead are separate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ActiveTargetLayout {
    pub(crate) serialized_bytes: usize,
    pub(crate) transfer_bytes: usize,
    pub(crate) history_bytes: usize,
    position: usize,
}

impl ActiveTargetLayout {
    pub(crate) fn restore_host_bytes(&self) -> usize {
        self.transfer_bytes.max(self.history_bytes)
    }
}

pub(crate) trait ActiveTargetHostCharge {
    fn shrink_to(&mut self, bytes: usize);
}

pub(crate) struct PreparedActiveTarget<G> {
    state: SeqState,
    _history_charge: G,
}

impl<G> PreparedActiveTarget<G> {
    /// The caller must compose target taps, draft state and rank agreement at publication.
    pub(crate) fn commit<R>(self, publish: impl FnOnce(SeqState) -> R) -> R {
        publish(self.state)
    }
}

impl SeqState {
    pub(crate) fn active_target_layout(&self) -> Result<ActiveTargetLayout> {
        self.check_snapshot_capture()?;
        let mut layout = ActiveTargetLayout {
            serialized_bytes: 0,
            transfer_bytes: 0,
            history_bytes: std::mem::size_of_val(self.ngram_history.as_slice()),
            position: self.position,
        };
        self.visit_snapshot_fields(|field| {
            let bytes = match field {
                SnapshotField::Bytes(bytes) => bytes.len(),
                SnapshotField::Number(value) => {
                    field_u32(value)?;
                    size_of::<u32>()
                }
                SnapshotField::Rows(tensor, first, rows) => {
                    let (_, width) = check_span(tensor, first, rows)?;
                    field_u32(width)?;
                    let row_bytes = width * tensor.dtype().size_in_bytes();
                    layout.transfer_bytes = layout.transfer_bytes.max(chunk_bytes(rows, row_bytes));
                    checked_add(
                        KV_SNAPSHOT_TENSOR_HEADER,
                        rows.checked_mul(row_bytes).ok_or_else(too_large)?,
                    )?
                }
            };
            layout.serialized_bytes = checked_add(layout.serialized_bytes, bytes)?;
            Ok(())
        })?;
        Ok(layout)
    }

    /// The caller must reserve the output capacity and `layout.transfer_bytes` before capture.
    pub(crate) fn capture_active_target(
        &self,
        layout: &ActiveTargetLayout,
        output: &mut [u8],
    ) -> Result<()> {
        if &self.active_target_layout()? != layout || output.len() != layout.serialized_bytes {
            candle_core::bail!("DeepSeek active target capture layout changed");
        }
        let mut output = output;
        self.visit_snapshot_fields(|field| {
            match field {
                SnapshotField::Bytes(bytes) => {
                    take_output(&mut output, bytes.len())?.copy_from_slice(bytes)
                }
                SnapshotField::Number(value) => write_u32(&mut output, value)?,
                SnapshotField::Rows(tensor, first, rows) => {
                    let width = tensor.dim(1)?;
                    write_u32(&mut output, snapshot_dtype(tensor.dtype())?)?;
                    write_u32(&mut output, width)?;
                    let row_bytes = width * tensor.dtype().size_in_bytes();
                    let batch = transfer_rows(row_bytes);
                    for offset in (0..rows).step_by(batch) {
                        let count = batch.min(rows - offset);
                        let out = take_output(&mut output, count * row_bytes)?;
                        capture_chunk(tensor, (first + offset) * width, out)?;
                    }
                }
            }
            Ok(())
        })?;
        debug_assert!(output.is_empty());
        Ok(())
    }
}

impl Deepseek41Model {
    pub(crate) fn prepare_active_target<G: ActiveTargetHostCharge>(
        &self,
        layout: &ActiveTargetLayout,
        bytes: &[u8],
        capacity_positions: usize,
        reserve: impl FnOnce(usize) -> Option<G>,
    ) -> Result<Option<PreparedActiveTarget<G>>> {
        ensure_device(&self.device)?;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(device) = &self.device {
            ensure_eager(&device.cuda_stream())?;
        }
        let prepared = prepare_target(layout, bytes, capacity_positions, reserve, || {
            self.new_state(capacity_positions)
        })?;
        #[cfg(feature = "cuda")]
        if let (Some(_), Device::Cuda(device)) = (&prepared, &self.device) {
            device.cuda_stream().synchronize().map_err(Error::debug)?;
        }
        Ok(prepared)
    }
}

fn prepare_target<G: ActiveTargetHostCharge>(
    layout: &ActiveTargetLayout,
    bytes: &[u8],
    capacity_positions: usize,
    reserve: impl FnOnce(usize) -> Option<G>,
    make_fresh: impl FnOnce() -> Result<SeqState>,
) -> Result<Option<PreparedActiveTarget<G>>> {
    if bytes.len() != layout.serialized_bytes || layout.position > capacity_positions {
        candle_core::bail!("DeepSeek active target snapshot length or capacity does not match");
    }
    if !bytes.starts_with(KV_SNAPSHOT_MAGIC) {
        candle_core::bail!("unsupported DeepSeek active target snapshot");
    }
    let Some(mut charge) = reserve(layout.restore_host_bytes()) else {
        return Ok(None);
    };
    let mut state = make_fresh()?;
    let ParsedSnapshot {
        position,
        history,
        loads,
        bases,
    } = state.parse_snapshot(bytes)?;
    let mut transfer_bytes = 0;
    for load in &loads {
        check_span(&load.tensor, load.first, load.rows)?;
        transfer_bytes = transfer_bytes.max(chunk_bytes(load.rows, load.row_bytes));
    }
    if position != layout.position
        || history.len() != layout.history_bytes
        || transfer_bytes != layout.transfer_bytes
    {
        candle_core::bail!("DeepSeek active target snapshot transfer layout does not match");
    }
    for load in loads {
        restore_rows(load)?;
    }
    let history = decode_values::<u32>(history)?;
    state.finish_snapshot(position, bases, history);
    charge.shrink_to(layout.history_bytes);
    Ok(Some(PreparedActiveTarget {
        state,
        _history_charge: charge,
    }))
}

fn too_large() -> Error {
    Error::msg("DeepSeek active target snapshot is too large")
}

fn checked_add(first: usize, second: usize) -> Result<usize> {
    first.checked_add(second).ok_or_else(too_large)
}

fn field_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| too_large())
}

fn write_u32(output: &mut &mut [u8], value: usize) -> Result<()> {
    take_output(output, size_of::<u32>())?.copy_from_slice(&field_u32(value)?.to_le_bytes());
    Ok(())
}

fn take_output<'a>(output: &mut &'a mut [u8], count: usize) -> Result<&'a mut [u8]> {
    let Some((head, tail)) = std::mem::take(output).split_at_mut_checked(count) else {
        candle_core::bail!("DeepSeek active target snapshot output is too short");
    };
    *output = tail;
    Ok(head)
}

fn ensure_device(device: &Device) -> Result<()> {
    if !device.is_cuda() && !(cfg!(test) && device.is_cpu()) {
        candle_core::bail!("DeepSeek active target snapshots require CUDA");
    }
    Ok(())
}

fn check_span(tensor: &Tensor, first: usize, rows: usize) -> Result<(usize, usize)> {
    let (capacity, width) = tensor.dims2()?;
    snapshot_dtype(tensor.dtype())?;
    ensure_device(tensor.device())?;
    if width == 0 || first > capacity || rows > capacity - first || !tensor.is_contiguous() {
        candle_core::bail!("invalid DeepSeek active target tensor span");
    }
    Ok((capacity, width))
}

fn transfer_rows(row_bytes: usize) -> usize {
    (KV_SNAPSHOT_TRANSFER_BYTES / row_bytes).max(1)
}

fn chunk_bytes(rows: usize, row_bytes: usize) -> usize {
    rows.min(transfer_rows(row_bytes)) * row_bytes
}

fn capture_chunk(tensor: &Tensor, first_element: usize, output: &mut [u8]) -> Result<()> {
    match tensor.dtype() {
        DType::U8 => capture_typed::<u8>(tensor, first_element, output),
        DType::F16 => capture_typed::<f16>(tensor, first_element, output),
        DType::F32 => capture_typed::<f32>(tensor, first_element, output),
        _ => unreachable!(),
    }
}

pub(in crate::models::deepseek41) fn capture_f32_plane(
    tensor: &Tensor,
    output: &mut [u8],
) -> Result<()> {
    let (rows, width) = tensor.dims2()?;
    check_span(tensor, 0, rows)?;
    if tensor.dtype() != DType::F32 || output.len() != rows * width * size_of::<f32>() {
        candle_core::bail!("invalid DeepSeek active snapshot F32 plane");
    }
    capture_typed::<f32>(tensor, 0, output)
}

pub(in crate::models::deepseek41) fn restore_f32_plane(
    shape: (usize, usize),
    bytes: &[u8],
    device: &Device,
) -> Result<Tensor> {
    ensure_device(device)?;
    let expected = shape
        .0
        .checked_mul(shape.1)
        .and_then(|n| n.checked_mul(size_of::<f32>()));
    if expected != Some(bytes.len()) {
        candle_core::bail!("invalid DeepSeek active snapshot F32 plane length");
    }
    let values = decode_values::<f32>(bytes)?;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(device) = device {
        let (tensor, stream) = upload_typed(&values, shape, device)?;
        stream.synchronize().map_err(Error::debug)?;
        return Ok(tensor);
    }
    Tensor::from_vec(values, shape, device)
}

fn capture_typed<T: SnapshotScalar>(
    tensor: &Tensor,
    first: usize,
    output: &mut [u8],
) -> Result<()> {
    let (storage, layout) = tensor.storage_and_layout();
    let start = layout.start_offset() + first;
    let count = output.len() / size_of::<T>();
    match &*storage {
        Storage::Cpu(storage) if cfg!(test) => {
            let values = T::cpu_storage_as_slice(storage)?;
            output.copy_from_slice(T::as_bytes(&values[start..start + count]));
        }
        #[cfg(feature = "cuda")]
        Storage::Cuda(storage) => {
            let source = storage.as_cuda_slice::<T>()?;
            let stream = source.stream();
            ensure_eager(stream)?;
            let mut staging = reserve_values::<T>(count)?;
            staging.resize(count, T::default());
            stream
                .memcpy_dtoh(&source.slice(start..start + count), &mut staging)
                .map_err(Error::debug)?;
            stream.synchronize().map_err(Error::debug)?;
            output.copy_from_slice(T::as_bytes(&staging));
        }
        _ => candle_core::bail!("invalid DeepSeek active target storage"),
    }
    Ok(())
}

fn restore_rows(load: SnapshotRows<'_>) -> Result<()> {
    match load.tensor.dtype() {
        DType::U8 => restore_typed::<u8>(load),
        DType::F16 => restore_typed::<f16>(load),
        DType::F32 => restore_typed::<f32>(load),
        _ => unreachable!(),
    }
}

fn restore_typed<T: SnapshotScalar>(load: SnapshotRows<'_>) -> Result<()> {
    let width = load.tensor.dim(1)?;
    let batch = transfer_rows(load.row_bytes);
    for first in (0..load.rows).step_by(batch) {
        let count = batch.min(load.rows - first);
        let start = first * load.row_bytes;
        let data = &load.data[start..start + count * load.row_bytes];
        let values = decode_values::<T>(data)?;
        let shape = (count, width);
        let offset = load.first + first;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(device) = load.tensor.device() {
            let (chunk, stream) = upload_typed(&values, shape, device)?;
            let copy = load.tensor.slice_set(&chunk, 0, offset);
            let sync = stream.synchronize().map_err(Error::debug);
            copy?;
            sync?;
            continue;
        }
        if !cfg!(test) || !load.tensor.device().is_cpu() {
            candle_core::bail!("invalid DeepSeek active target storage");
        }
        let chunk = Tensor::from_vec(values, shape, &Device::Cpu)?;
        load.tensor.slice_set(&chunk, 0, offset)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn upload_typed<T: SnapshotScalar>(
    values: &[T],
    shape: (usize, usize),
    device: &CudaDevice,
) -> Result<(Tensor, Arc<CudaStream>)> {
    let stream = device.cuda_stream();
    ensure_eager(&stream)?;
    let data = stream.clone_htod(values).map_err(Error::debug)?;
    let tensor = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(data, device.clone())),
        Shape::from(shape),
    ));
    Ok((tensor, stream))
}

#[cfg(feature = "cuda")]
fn ensure_eager(stream: &CudaStream) -> Result<()> {
    if stream.capture_status().map_err(Error::debug)?
        != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    {
        candle_core::bail!("cannot transfer a DeepSeek active target snapshot during CUDA capture");
    }
    Ok(())
}

fn reserve_values<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(Error::debug)?;
    if values.capacity() != count {
        candle_core::bail!("DeepSeek active target staging exceeds its reservation");
    }
    Ok(values)
}

fn decode_values<T: SnapshotScalar>(data: &[u8]) -> Result<Vec<T>> {
    let mut values = reserve_values(data.len() / size_of::<T>())?;
    values.extend(data.chunks_exact(size_of::<T>()).map(T::from_bytes));
    Ok(values)
}

#[cfg(feature = "cuda")]
trait CudaScalar: CudaDType + DeviceRepr {}
#[cfg(feature = "cuda")]
impl<T: CudaDType + DeviceRepr> CudaScalar for T {}
#[cfg(not(feature = "cuda"))]
trait CudaScalar {}
#[cfg(not(feature = "cuda"))]
impl<T> CudaScalar for T {}

trait SnapshotScalar: WithDType + Default + CudaScalar {
    fn as_bytes(values: &[Self]) -> &[u8];
    fn from_bytes(bytes: &[u8]) -> Self;
}

impl SnapshotScalar for u8 {
    fn as_bytes(values: &[Self]) -> &[u8] {
        values
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        bytes[0]
    }
}

impl SnapshotScalar for f16 {
    fn as_bytes(values: &[Self]) -> &[u8] {
        bytemuck::cast_slice(values.reinterpret_cast())
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        Self::from_bits(u16::from_le_bytes(bytes.try_into().unwrap()))
    }
}

impl SnapshotScalar for f32 {
    fn as_bytes(values: &[Self]) -> &[u8] {
        bytemuck::cast_slice(values)
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        Self::from_bits(u32::from_le_bytes(bytes.try_into().unwrap()))
    }
}

impl SnapshotScalar for u32 {
    fn as_bytes(values: &[Self]) -> &[u8] {
        bytemuck::cast_slice(values)
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().unwrap())
    }
}

#[cfg(test)]
#[path = "active_snapshot_tests.rs"]
mod tests;
