use std::sync::{atomic::AtomicUsize, Arc};

use candle_core::{DType, Device, Result, Shape, Tensor};
use half::f16;
#[cfg(any(feature = "v100", test))]
use rayon::prelude::*;

use super::{archive::GgufDType, codecs::iq};
#[cfg(feature = "v100")]
use super::{
    archive::{GgufExpertRows, MappedExpertRows},
    residency::ExpertResidency,
};
use crate::{QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde};

/// Rows per tile of the row-tiled plane the V100 GEMV kernels read.
#[cfg(any(feature = "v100", test))]
pub(crate) const TILE_ROWS: usize = 32;

#[derive(Clone)]
pub struct PackedWeight {
    pub(crate) dtype: GgufDType,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Arc<[u8]>,
    pub(crate) row_bytes: usize,
    pub(crate) column_offset: usize,
}

impl std::fmt::Debug for PackedWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedWeight")
            .field("dtype", &self.dtype.name())
            .field("shape", &self.shape)
            .field("bytes", &self.data.len())
            .field("column_offset", &self.column_offset)
            .finish()
    }
}

impl PackedWeight {
    pub fn new(dtype: GgufDType, shape: Vec<usize>, data: Vec<u8>) -> Result<Self> {
        if !iq::supported(dtype) || shape.is_empty() || shape.contains(&0) {
            candle_core::bail!("invalid packed GGUF {} shape {shape:?}", dtype.name());
        }
        let k = *shape.last().unwrap();
        let block = dtype.block_size().unwrap();
        if !k.is_multiple_of(block) {
            candle_core::bail!(
                "{} row width {k} must be a multiple of {block}",
                dtype.name()
            );
        }
        let elements = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or_else(|| candle_core::Error::msg("packed GGUF shape overflow"))?;
        let row_bytes = (k / block)
            .checked_mul(dtype.type_size().unwrap())
            .ok_or_else(|| candle_core::Error::msg("packed GGUF row byte overflow"))?;
        if (elements / k).checked_mul(row_bytes) != Some(data.len()) {
            candle_core::bail!("{} byte count does not match shape {shape:?}", dtype.name());
        }
        Ok(Self {
            dtype,
            shape,
            data: data.into(),
            row_bytes,
            column_offset: 0,
        })
    }

    pub fn dtype(&self) -> GgufDType {
        self.dtype
    }

    pub(crate) fn from_slice_shard(
        dtype: GgufDType,
        mut shape: Vec<usize>,
        bytes: &[u8],
        range: (usize, usize, usize),
    ) -> Result<Self> {
        let (dim, start, len) = range;
        let last = shape.len() - 1;
        let block = dtype.block_size().unwrap();
        let block_bytes = dtype.type_size().unwrap();
        let (physical_start, physical_len, column_offset) = if dim == last {
            let first = start / block;
            let end = (start + len).div_ceil(block);
            (first * block, (end - first) * block, start % block)
        } else {
            (start, len, 0)
        };
        let data = crate::slice_blocked_data(
            bytes,
            &shape,
            block,
            block_bytes,
            dim,
            physical_start,
            physical_len,
        )?;
        shape[dim] = physical_len;
        let mut weight = Self::new(dtype, shape, data)?;
        weight.shape[dim] = len;
        weight.column_offset = column_offset;
        Ok(weight)
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn storage_bytes(&self) -> usize {
        self.data.len()
    }
    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap()
    }
    pub fn rows(&self) -> usize {
        self.data.len() / self.row_bytes
    }

    /// Bytes of the row-tiled plane: whole tiles, the last one zero padded.
    #[cfg(any(feature = "v100", test))]
    pub(crate) fn row_tiled_len(&self) -> usize {
        self.rows().div_ceil(TILE_ROWS) * TILE_ROWS * self.row_bytes
    }

    /// The rows in tiles of `TILE_ROWS`, byte `c` of row `r` at `tile + c * TILE_ROWS + r % TILE_ROWS` and the last
    /// tile zero padded: the plane layout the V100 kernels stage into shared memory.
    #[cfg(any(feature = "v100", test))]
    pub(crate) fn row_tiled(&self) -> Vec<u8> {
        let mut tiled = vec![0u8; self.row_tiled_len()];
        self.row_tiled_into(&mut tiled);
        tiled
    }

    /// `row_tiled` written into `tiled` (`row_tiled_len` bytes, any contents), on the current rayon pool.
    #[cfg(any(feature = "v100", test))]
    pub(crate) fn row_tiled_into(&self, tiled: &mut [u8]) {
        let tile_bytes = TILE_ROWS * self.row_bytes;
        assert_eq!(tiled.len(), self.row_tiled_len());
        tiled
            .par_chunks_mut(tile_bytes)
            .zip(self.data.par_chunks(tile_bytes))
            .for_each(|(tile, source)| {
                if source.len() < tile_bytes {
                    tile.fill(0);
                }
                for (row, source_row) in source.chunks_exact(self.row_bytes).enumerate() {
                    for (column, &byte) in source_row.iter().enumerate() {
                        tile[column * TILE_ROWS + row] = byte;
                    }
                }
            });
    }

    /// The same weight without its encoded bytes, for a plane that holds them elsewhere.
    #[cfg(any(feature = "v100", test))]
    pub(crate) fn released(self) -> Self {
        Self {
            data: Arc::from([]),
            ..self
        }
    }

    pub(crate) fn is_released(&self) -> bool {
        self.data.is_empty()
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        if dim >= self.shape.len()
            || len == 0
            || start
                .checked_add(len)
                .is_none_or(|end| end > self.shape[dim])
        {
            candle_core::bail!("invalid packed GGUF slice dim={dim}, start={start}, len={len}");
        }
        let mut shape = self.shape.clone();
        let mut column_offset = self.column_offset;
        let last = shape.len() - 1;
        let block = self.dtype.block_size().unwrap();
        let block_bytes = self.dtype.type_size().unwrap();
        let mut physical = shape.clone();
        physical[last] = self.row_bytes / block_bytes * block;
        let (physical_start, physical_len) = if dim == last {
            let first = (self.column_offset + start) / block;
            let end = (self.column_offset + start + len).div_ceil(block);
            column_offset = (self.column_offset + start) % block;
            (first * block, (end - first) * block)
        } else {
            (start, len)
        };
        let data = crate::slice_blocked_data(
            &self.data,
            &physical,
            block,
            block_bytes,
            dim,
            physical_start,
            physical_len,
        )?;
        shape[dim] = len;
        Ok(Self {
            dtype: self.dtype,
            shape,
            data: data.into(),
            row_bytes: if dim == last {
                physical_len / block * block_bytes
            } else {
                self.row_bytes
            },
            column_offset,
        })
    }

    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        if shape.last().copied() != Some(self.cols())
            || shape.contains(&0)
            || shape.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim))
                != Some(self.rows() * self.cols())
        {
            candle_core::bail!(
                "packed GGUF reshape must preserve encoded rows: {:?} to {shape:?}",
                self.shape
            );
        }
        Ok(Self {
            shape,
            ..self.clone()
        })
    }

    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let last = self.shape.len() - 1;
        if axes.len() != self.shape.len() || axes.last().copied() != Some(last) {
            candle_core::bail!("packed GGUF permutation must preserve the encoded K axis");
        }
        let mut dims = self.shape.clone();
        dims[last] = self.row_bytes;
        let data = Tensor::from_slice(self.data.as_ref(), Shape::from(dims), &Device::Cpu)?
            .permute(axes)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<u8>()?;
        let shape = axes.iter().map(|&axis| self.shape[axis]).collect();
        Ok(Self {
            shape,
            data: data.into(),
            ..self.clone()
        })
    }

    /// Whole encoded blocks with no column offset, so rows split or join at block boundaries without reblocking.
    fn whole_blocks(&self) -> bool {
        self.column_offset == 0
            && self
                .dtype
                .block_size()
                .is_some_and(|block| self.cols().is_multiple_of(block))
    }

    /// Joins along any axis; along K (the last axis) every input must hold whole blocks, and each row's bytes
    /// are the inputs' row bytes in order.
    pub fn concat(inputs: &[Self], dim: usize) -> Result<Self> {
        let Some(first) = inputs.first() else {
            candle_core::bail!("empty packed GGUF concatenation");
        };
        let along_k = dim + 1 == first.shape.len();
        if dim >= first.shape.len()
            || inputs.iter().any(|input| {
                input.dtype != first.dtype
                    || input.shape.len() != first.shape.len()
                    || (along_k && !input.whole_blocks())
                    || (!along_k
                        && (input.column_offset != first.column_offset
                            || input.row_bytes != first.row_bytes))
                    || input
                        .shape
                        .iter()
                        .zip(&first.shape)
                        .enumerate()
                        .any(|(axis, (a, b))| axis != dim && a != b)
            })
        {
            candle_core::bail!(
                "packed GGUF concatenation requires matching formats and row layouts, and whole blocks along K"
            );
        }
        let tensors = inputs
            .iter()
            .map(|input| {
                let mut dims = input.shape.clone();
                *dims.last_mut().unwrap() = input.row_bytes;
                Tensor::from_slice(input.data.as_ref(), Shape::from(dims), &Device::Cpu)
            })
            .collect::<Result<Vec<_>>>()?;
        let data = Tensor::cat(&tensors, dim)?.flatten_all()?.to_vec1::<u8>()?;
        let mut shape = first.shape.clone();
        shape[dim] = inputs.iter().map(|input| input.shape[dim]).sum();
        let row_bytes = if along_k {
            inputs.iter().map(|input| input.row_bytes).sum()
        } else {
            first.row_bytes
        };
        Ok(Self {
            shape,
            data: data.into(),
            row_bytes,
            ..first.clone()
        })
    }

    pub fn stack(inputs: &[Self], dim: usize) -> Result<Self> {
        let Some(first) = inputs.first() else {
            candle_core::bail!("empty packed GGUF stack");
        };
        if dim >= first.shape.len()
            || inputs.iter().any(|input| {
                input.dtype != first.dtype
                    || input.shape != first.shape
                    || input.column_offset != first.column_offset
                    || input.row_bytes != first.row_bytes
            })
        {
            candle_core::bail!("packed GGUF stack must preserve matching encoded rows");
        }
        let tensors = inputs
            .iter()
            .map(|input| {
                let mut shape = input.shape.clone();
                *shape.last_mut().unwrap() = input.row_bytes;
                Tensor::from_slice(input.data.as_ref(), Shape::from(shape), &Device::Cpu)
            })
            .collect::<Result<Vec<_>>>()?;
        let data = Tensor::stack(&tensors, dim)?
            .flatten_all()?
            .to_vec1::<u8>()?;
        let mut shape = first.shape.clone();
        shape.insert(dim, inputs.len());
        Ok(Self {
            shape,
            data: data.into(),
            ..first.clone()
        })
    }

    pub(crate) fn operand(&self, row: usize, col: usize) -> f16 {
        let block = self.dtype.block_size().unwrap();
        let size = self.dtype.type_size().unwrap();
        let col = self.column_offset + col;
        let offset = row * self.row_bytes + col / block * size;
        f16::from_f32(iq::value_at(
            self.dtype,
            &self.data[offset..offset + size],
            col % block,
        ))
    }

    pub fn decode(&self, device: &Device) -> Result<Tensor> {
        let values = (0..self.rows())
            .flat_map(|row| (0..self.cols()).map(move |col| self.operand(row, col)))
            .collect::<Vec<_>>();
        Tensor::from_vec(values, Shape::from(self.shape.clone()), device)
    }
}

#[derive(Debug)]
pub struct PackedGguf {
    pub(crate) weight: PackedWeight,
    bias: Option<Tensor>,
    device: Device,
    #[cfg(feature = "v100")]
    gpu: Option<Arc<crate::v100::gguf::iq::PackedGpu>>,
}

impl PackedGguf {
    pub fn new(weight: PackedWeight, bias: Option<Tensor>, device: &Device) -> Result<Self> {
        #[cfg(feature = "v100")]
        {
            Self::new_shared(
                weight,
                bias,
                device,
                &crate::v100::gguf::iq::Context::new(super::capability::IqPolicy::from_env()?),
                None,
                ExpertResidency::Device,
            )
        }
        #[cfg(not(feature = "v100"))]
        {
            Self::new_shared(weight, bias, device)
        }
    }

    pub(crate) fn new_shared(
        weight: PackedWeight,
        bias: Option<Tensor>,
        device: &Device,
        #[cfg(feature = "v100")] context: &crate::v100::gguf::iq::Context,
        #[cfg(feature = "v100")] source_name: Option<&str>,
        #[cfg(feature = "v100")] residency: ExpertResidency,
    ) -> Result<Self> {
        if !(2..=3).contains(&weight.shape.len()) {
            candle_core::bail!("packed GGUF projection requires rank 2 or 3");
        }
        #[cfg(feature = "v100")]
        if residency != ExpertResidency::Device && !device.is_cuda() {
            candle_core::bail!("expert residency {residency} needs a CUDA device");
        }
        #[cfg(feature = "v100")]
        let gpu = if device.is_cuda() {
            Some(crate::v100::gguf::iq::PackedGpu::new(
                &weight,
                device,
                context,
                source_name,
                residency,
            )?)
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let weight = if gpu.is_some() && !residency.keeps_host_copy() {
            weight.released()
        } else {
            weight
        };
        if !device.is_cpu() {
            #[cfg(feature = "v100")]
            if gpu.is_some() {
                return Ok(Self {
                    weight,
                    bias,
                    device: device.clone(),
                    gpu,
                });
            }
            candle_core::bail!("packed GGUF IQ execution requires CPU or the SM70 v100 backend");
        }
        Ok(Self {
            weight,
            bias,
            device: device.clone(),
            #[cfg(feature = "v100")]
            gpu,
        })
    }

    #[cfg(feature = "v100")]
    pub(crate) fn new_expert_rows(
        rows: GgufExpertRows<'_>,
        bias: Option<Tensor>,
        device: &Device,
        context: &crate::v100::gguf::iq::Context,
        residency: ExpertResidency,
    ) -> Result<Self> {
        let info = rows.data.info();
        let mut shape = info.shape().to_vec();
        shape[1] = rows.rows.len();
        let weight = PackedWeight {
            dtype: info.dtype(),
            shape,
            data: Arc::from([]),
            row_bytes: rows.row_bytes(),
            column_offset: 0,
        };
        let gpu = crate::v100::gguf::iq::PackedGpu::new_with_rows(
            &weight,
            device,
            context,
            Some(info.name()),
            residency,
            Some(rows),
            None,
        )?;
        Ok(Self {
            weight,
            bias,
            device: device.clone(),
            gpu: Some(gpu),
        })
    }

    #[cfg(feature = "v100")]
    pub(crate) fn new_mapped_rows(
        rows: MappedExpertRows,
        bias: Option<Tensor>,
        device: &Device,
        context: &crate::v100::gguf::iq::Context,
    ) -> Result<Self> {
        let weight = PackedWeight {
            dtype: rows.dtype(),
            shape: rows.shape().to_vec(),
            data: Arc::from([]),
            row_bytes: rows.row_bytes(),
            column_offset: 0,
        };
        let gpu = crate::v100::gguf::iq::PackedGpu::new_with_rows(
            &weight,
            device,
            context,
            None,
            ExpertResidency::HostMappedRows,
            None,
            Some(rows),
        )?;
        Ok(Self {
            weight,
            bias,
            device: device.clone(),
            gpu: Some(gpu),
        })
    }

    fn bias(&self, output: Tensor) -> Result<Tensor> {
        match &self.bias {
            Some(bias) => output.broadcast_add(&bias.to_dtype(output.dtype())?),
            None => Ok(output),
        }
    }

    /// The encoded bytes, unless the weight was loaded without a host copy.
    fn host_weight(&self) -> Result<&PackedWeight> {
        if self.weight.is_released() {
            candle_core::bail!("this GGUF weight keeps no host copy of its encoded bytes");
        }
        Ok(&self.weight)
    }

    fn cpu_forward(&self, input: &Tensor, ids: Option<&Tensor>) -> Result<Tensor> {
        let k = self.weight.cols();
        if input.dims().last().copied() != Some(k)
            || !input.device().is_cpu()
            || input.elem_count() == 0
        {
            candle_core::bail!("packed GGUF input must be nonempty and match K={k} on CPU");
        }
        let values = input.flatten_all()?.to_vec1::<f16>()?;
        let (rows, n, selections, input_slots, mut shape) = if let Some(ids) = ids {
            let (tokens, topk) = ids.dims2()?;
            let (input_tokens, slots, _) = input.dims3()?;
            if self.weight.shape.len() != 3
                || tokens != input_tokens
                || !(slots == 1 || slots == topk)
            {
                candle_core::bail!("invalid packed GGUF expert input or routing shape");
            }
            let selections = ids.flatten_all()?.to_vec1::<u32>()?;
            if selections
                .iter()
                .any(|&id| id as usize >= self.weight.shape[0])
            {
                candle_core::bail!("packed GGUF expert id out of range");
            }
            (
                tokens * topk,
                self.weight.shape[1],
                Some(selections),
                slots,
                vec![tokens, topk],
            )
        } else {
            if self.weight.shape.len() != 2 {
                candle_core::bail!("stacked GGUF experts require gather_forward");
            }
            let mut shape = input.dims().to_vec();
            shape.pop();
            (values.len() / k, self.weight.shape[0], None, 1, shape)
        };
        let mut output = vec![0f32; rows * n];
        for row in 0..rows {
            let (expert, input_row) = if let Some(ids) = &selections {
                let topk = shape[1];
                (
                    ids[row] as usize,
                    row / topk * input_slots + if input_slots == 1 { 0 } else { row % topk },
                )
            } else {
                (0, row)
            };
            for col in 0..n {
                let mut sum = 0f32;
                for j in 0..k {
                    sum += values[input_row * k + j].to_f32()
                        * self.weight.operand(expert * n + col, j).to_f32();
                }
                output[row * n + col] = sum;
            }
        }
        shape.push(n);
        self.bias(Tensor::from_vec(output, Shape::from(shape), &Device::Cpu)?.to_dtype(DType::F16)?)
    }
}

impl QuantizedSerde for PackedGguf {
    fn name(&self) -> &'static str {
        "GGUF-IQ"
    }
}

impl QuantMethod for PackedGguf {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        candle_core::bail!("construct IQ weights through PackedGguf::new");
    }
    fn dequantize_w(&self) -> Result<Tensor> {
        self.host_weight()?
            .decode(&self.device)?
            .to_dtype(DType::F32)
    }
    fn forward_raw(&self, input: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(gpu) = &self.gpu {
            return self.bias(gpu.forward(input, None, false)?);
        }
        self.cpu_forward(input, None)
    }
    fn gather_forward_raw(&self, input: &Tensor, ids: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(gpu) = &self.gpu {
            return self.bias(gpu.forward(input, Some(ids), false)?);
        }
        self.cpu_forward(input, Some(ids))
    }
    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        if self.weight.shape.len() != 2 {
            candle_core::bail!("GGUF IQ embedding requires rank 2");
        }
        #[cfg(feature = "v100")]
        if let Some(gpu) = &self.gpu {
            return gpu.embedding(ids);
        }
        self.host_weight()?;
        let values = ids.flatten_all()?.to_vec1::<u32>()?;
        if values.iter().any(|&id| id as usize >= self.weight.rows()) {
            candle_core::bail!("GGUF IQ embedding id out of range");
        }
        let output = values
            .iter()
            .flat_map(|&id| {
                (0..self.weight.cols()).map(move |col| self.weight.operand(id as usize, col))
            })
            .collect::<Vec<_>>();
        let mut shape = ids.dims().to_vec();
        shape.push(self.weight.cols());
        Tensor::from_vec(output, Shape::from(shape), &self.device)
    }
    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F16)
    }
    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.device.clone())
    }
    #[cfg(feature = "v100")]
    fn v100_gguf_f16(&self) -> bool {
        true
    }
    #[cfg(feature = "v100")]
    fn v100_gguf_forward_partial(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.gpu
            .as_ref()
            .map(|gpu| gpu.forward(input, None, true))
            .transpose()
    }
    #[cfg(feature = "v100")]
    fn v100_gguf_plane(&self) -> Option<crate::V100GgufPlane<'_>> {
        if self.bias.is_some() {
            return None;
        }
        self.gpu.as_ref().map(|gpu| crate::V100GgufPlane { gpu })
    }
    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.device.clone(),
            self.weight.shape.clone(),
            request,
            true,
        ))
    }
    fn add_delta_w(&self, _: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!(
            "GGUF IQ LoRA merging requires explicit dequantization or requantization"
        );
    }
    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<crate::IsqType>,
        device: Device,
        _: &AtomicUsize,
        imatrix: Option<Vec<f32>>,
        _: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_some() || imatrix.is_some() {
            candle_core::bail!("GGUF IQ loading preserves the checkpoint; explicit ISQ conversion is not supported");
        }
        if self.device.same_device(&device) {
            return Ok(self);
        }
        Ok(Arc::new(Self::new(
            self.host_weight()?.clone(),
            self.bias
                .as_ref()
                .map(|b| b.to_device(&device))
                .transpose()?,
            &device,
        )?))
    }
    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMATS: [u32; 13] = [12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42];
    const EXPERTS: usize = 3;
    const ROWS: usize = 8;
    const WORLD: usize = 4;

    #[test]
    fn row_tiling_follows_the_byte_plane_definition() {
        for (rows, row_bytes) in [(1, 18), (31, 18), (32, 144), (33, 144), (70, 110), (96, 82)] {
            let data = (0..rows * row_bytes)
                .map(|i| (i * 7 + i / 5) as u8)
                .collect::<Vec<_>>();
            let weight = PackedWeight {
                dtype: GgufDType::IQ4_NL,
                shape: vec![rows, row_bytes],
                data: data.clone().into(),
                row_bytes,
                column_offset: 0,
            };
            let tiled = weight.row_tiled();
            assert_eq!(
                tiled.len(),
                rows.div_ceil(TILE_ROWS) * TILE_ROWS * row_bytes
            );
            let mut expected = vec![0u8; tiled.len()];
            for row in 0..rows {
                let tile = row / TILE_ROWS * TILE_ROWS * row_bytes;
                for column in 0..row_bytes {
                    expected[tile + column * TILE_ROWS + row % TILE_ROWS] =
                        data[row * row_bytes + column];
                }
            }
            assert_eq!(tiled, expected, "{rows} rows of {row_bytes} bytes");
            let mut dirty = vec![0xa5u8; tiled.len()];
            weight.row_tiled_into(&mut dirty);
            assert_eq!(dirty, expected, "into a dirty buffer, {rows} rows");
            let released = weight.clone().released();
            assert!(released.is_released() && !weight.is_released());
            assert_eq!((released.rows(), released.cols()), (0, row_bytes));
        }
    }

    #[test]
    fn borrowed_archive_shards_match_logical_dense_slices() -> Result<()> {
        for raw in FORMATS {
            let dtype = GgufDType::new(raw);
            let block = dtype.block_size().unwrap();
            let block_bytes = dtype.type_size().unwrap();
            let k = if block <= 64 { 640 } else { 2560 };
            let blocks = k / block;
            let fixture = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join(format!("tests/fixtures/gguf/iq/{}.bin", dtype.name())),
            )?;
            let mut bytes = Vec::new();
            for row in 0..EXPERTS * ROWS {
                for index in 0..blocks {
                    let offset = (6 + (row + index) % 4) * block_bytes;
                    bytes.extend_from_slice(&fixture[offset..offset + block_bytes]);
                }
            }
            let shape = vec![EXPERTS, ROWS, k];
            let original =
                PackedWeight::new(dtype, shape.clone(), bytes.clone())?.decode(&Device::Cpu)?;
            for dim in [1, 2] {
                let width = shape[dim] / WORLD;
                for rank in 0..WORLD {
                    let actual = PackedWeight::from_slice_shard(
                        dtype,
                        shape.clone(),
                        &bytes,
                        (dim, rank * width, width),
                    )?
                    .decode(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                    let expected = original
                        .narrow(dim, rank * width, width)?
                        .contiguous()?
                        .flatten_all()?
                        .to_vec1::<f16>()?;
                    assert_eq!(
                        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{} dim {dim} rank {rank}",
                        dtype.name()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn row_and_whole_block_column_ranges_join_like_dense_slices() -> Result<()> {
        let bits = |t: Tensor| -> Result<Vec<u16>> {
            Ok(t.flatten_all()?
                .to_vec1::<f16>()?
                .into_iter()
                .map(f16::to_bits)
                .collect())
        };
        for raw in FORMATS {
            let dtype = GgufDType::new(raw);
            let block = dtype.block_size().unwrap();
            let block_bytes = dtype.type_size().unwrap();
            let k = 6 * block;
            let fixture = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join(format!("tests/fixtures/gguf/iq/{}.bin", dtype.name())),
            )?;
            let mut bytes = Vec::new();
            for row in 0..ROWS {
                for index in 0..k / block {
                    let offset = (6 + (row + index) % 4) * block_bytes;
                    bytes.extend_from_slice(&fixture[offset..offset + block_bytes]);
                }
            }
            let shape = vec![ROWS, k];
            let original =
                PackedWeight::new(dtype, shape.clone(), bytes.clone())?.decode(&Device::Cpu)?;
            for (dim, ranges) in [
                (0, vec![1..3, 5..8]),
                (1, vec![block..2 * block, 4 * block..6 * block]),
            ] {
                let parts = ranges
                    .iter()
                    .map(|r| {
                        PackedWeight::from_slice_shard(
                            dtype,
                            shape.clone(),
                            &bytes,
                            (dim, r.start, r.len()),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let joined = PackedWeight::concat(&parts, dim)?;
                let expected = Tensor::cat(
                    &ranges
                        .iter()
                        .map(|r| original.narrow(dim, r.start, r.len()))
                        .collect::<Result<Vec<_>>>()?,
                    dim,
                )?;
                assert_eq!(
                    joined.shape(),
                    expected.dims(),
                    "{} dim {dim}",
                    dtype.name()
                );
                assert_eq!(
                    bits(joined.decode(&Device::Cpu)?)?,
                    bits(expected)?,
                    "{} dim {dim}",
                    dtype.name()
                );
            }
            // A K cut inside a block leaves a column offset, which joining along K refuses.
            let inside =
                PackedWeight::from_slice_shard(dtype, shape.clone(), &bytes, (1, 1, block))?;
            let whole =
                PackedWeight::from_slice_shard(dtype, shape, &bytes, (1, 2 * block, block))?;
            assert!(
                PackedWeight::concat(&[whole, inside], 1).is_err(),
                "{}",
                dtype.name()
            );
        }
        Ok(())
    }
}
