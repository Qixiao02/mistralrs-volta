use candle_core::{DType, Device, Result, Tensor};

const OVERLAY_ENV: &str = "MISTRALRS_PLE_OVERLAY";
const MAGIC: &[u8; 4] = b"PLEO";
const HEADER_BYTES: usize = 12;
const WORD_BYTES: usize = 4;

pub(crate) struct PleOverlay {
    rows: Vec<i64>,
    values: Vec<f32>,
    head_dim: usize,
    #[cfg(feature = "v100")]
    device: Option<DeviceOverlay>,
}

#[cfg(feature = "v100")]
struct DeviceOverlay {
    rows: Tensor,
    values: Tensor,
}

impl PleOverlay {
    pub(crate) fn from_env(
        head_dim: usize,
        table_rows: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os(OVERLAY_ENV) else {
            return Ok(None);
        };
        let bytes = std::fs::read(&path).map_err(|err| {
            candle_core::Error::msg(format!("cannot read {OVERLAY_ENV} {path:?}: {err}"))
        })?;
        let overlay = Self::parse(&bytes, head_dim, table_rows)?.on_device(device)?;
        tracing::info!(
            rows = overlay.rows.len(),
            head_dim,
            "Loaded read-only PLE row overlay"
        );
        Ok((!overlay.rows.is_empty()).then_some(overlay))
    }

    fn parse(bytes: &[u8], head_dim: usize, table_rows: usize) -> Result<Self> {
        if bytes.len() < HEADER_BYTES || &bytes[..MAGIC.len()] != MAGIC {
            candle_core::bail!("PLE overlay requires a PLEO header");
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[8..HEADER_BYTES].try_into().unwrap()) as usize;
        if dim != head_dim || dim == 0 {
            candle_core::bail!("PLE overlay dimension {dim}, expected {head_dim}");
        }
        let expected = n
            .checked_mul(
                dim.checked_add(1)
                    .ok_or_else(|| candle_core::Error::msg("PLE overlay size overflow"))?,
            )
            .and_then(|words| words.checked_mul(WORD_BYTES))
            .and_then(|payload| payload.checked_add(HEADER_BYTES));
        if expected != Some(bytes.len()) {
            candle_core::bail!(
                "PLE overlay has a truncated payload, trailing bytes or invalid row count"
            );
        }
        let row_end = HEADER_BYTES + n * WORD_BYTES;
        let mut rows = bytes[HEADER_BYTES..row_end]
            .chunks_exact(WORD_BYTES)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        if rows
            .iter()
            .any(|&row| row < 0 || row as usize >= table_rows)
        {
            candle_core::bail!("PLE overlay row is outside the table's {table_rows} rows");
        }
        let values = bytes[row_end..]
            .chunks_exact(WORD_BYTES)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        if values.iter().any(|value| !value.is_finite()) {
            candle_core::bail!("PLE overlay values must be finite f32 numbers");
        }
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&index| rows[index]);
        let sorted_values = order
            .iter()
            .flat_map(|&index| values[index * dim..(index + 1) * dim].iter().copied())
            .collect();
        rows.sort_unstable();
        if rows.windows(2).any(|pair| pair[0] == pair[1]) {
            candle_core::bail!("PLE overlay contains duplicate global row indices");
        }
        Ok(Self {
            rows: rows.into_iter().map(i64::from).collect(),
            values: sorted_values,
            head_dim,
            #[cfg(feature = "v100")]
            device: None,
        })
    }

    fn on_device(self, device: &Device) -> Result<Self> {
        #[cfg(feature = "v100")]
        {
            let mut overlay = self;
            if device.is_cuda() && !overlay.rows.is_empty() {
                let n = overlay.rows.len();
                overlay.device = Some(DeviceOverlay {
                    rows: Tensor::from_vec(overlay.rows.clone(), n, device)?,
                    values: Tensor::from_vec(
                        overlay.values.clone(),
                        (n, overlay.head_dim),
                        device,
                    )?,
                });
            }
            Ok(overlay)
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = device;
            Ok(self)
        }
    }

    pub(crate) fn apply(&self, rows: &Tensor, gathered: &Tensor) -> Result<Tensor> {
        if self.rows.is_empty() {
            return Ok(gathered.clone());
        }
        #[cfg(feature = "v100")]
        if let Some(device) = &self.device {
            return self.apply_cuda(rows, gathered, device);
        }
        let wanted = rows
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<i64>()?;
        match gathered.dtype() {
            DType::F32 => self.apply_host(&wanted, gathered, |value| value),
            DType::F16 => self.apply_host(&wanted, gathered, half::f16::from_f32),
            DType::BF16 => self.apply_host(&wanted, gathered, half::bf16::from_f32),
            dtype => candle_core::bail!("unsupported PLE overlay output dtype {dtype:?}"),
        }
    }

    fn apply_host<T: candle_core::WithDType>(
        &self,
        rows: &[i64],
        gathered: &Tensor,
        cast: impl Fn(f32) -> T,
    ) -> Result<Tensor> {
        let mut output = gathered
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<T>()?;
        for (&row, values) in rows.iter().zip(output.chunks_exact_mut(self.head_dim)) {
            if let Ok(index) = self.rows.binary_search(&row) {
                for (dst, &src) in values
                    .iter_mut()
                    .zip(&self.values[index * self.head_dim..(index + 1) * self.head_dim])
                {
                    *dst = cast(src);
                }
            }
        }
        Tensor::from_vec(output, gathered.shape(), &Device::Cpu)?.to_device(gathered.device())
    }

    #[cfg(feature = "v100")]
    fn apply_cuda(
        &self,
        rows: &Tensor,
        gathered: &Tensor,
        overlay: &DeviceOverlay,
    ) -> Result<Tensor> {
        use crate::cuda::qwen4_exp::dev_ptr;
        let dtype = match gathered.dtype() {
            DType::F16 => 0,
            DType::BF16 => 1,
            DType::F32 => 2,
            dtype => candle_core::bail!("unsupported PLE overlay output dtype {dtype:?}"),
        };
        let lookups = i32::try_from(rows.elem_count()).map_err(candle_core::Error::wrap)?;
        let n_overlay = i32::try_from(self.rows.len()).map_err(candle_core::Error::wrap)?;
        let head_dim = i32::try_from(self.head_dim).map_err(candle_core::Error::wrap)?;
        let out = unsafe { Tensor::empty(gathered.shape(), gathered.dtype(), gathered.device())? };
        mistralrs_quant::v100_retain_capture_tensors([
            rows,
            gathered,
            &overlay.rows,
            &overlay.values,
            &out,
        ])?;
        let status = unsafe {
            ffi::mistralrs_v100_ple_overlay(
                dev_ptr(rows)? as *const i64,
                lookups,
                dev_ptr(&overlay.rows)? as *const i64,
                dev_ptr(&overlay.values)? as *const f32,
                n_overlay,
                head_dim,
                dtype,
                dev_ptr(gathered)? as *const _,
                dev_ptr(&out)? as *mut _,
                gathered
                    .device()
                    .as_cuda_device()?
                    .cuda_stream()
                    .cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("PLE overlay failed with CUDA status {status}");
        }
        Ok(out)
    }
}

#[cfg(feature = "v100")]
mod ffi {
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn mistralrs_v100_ple_overlay(
            rows: *const i64,
            n_lookups: i32,
            overlay_rows: *const i64,
            values: *const f32,
            n_overlay: i32,
            head_dim: i32,
            dtype: i32,
            gathered: *const c_void,
            out: *mut c_void,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIM: usize = 3;
    const TABLE_ROWS: usize = 20;

    fn file(rows: &[i32], values: &[f32], dim: usize) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(dim as u32).to_le_bytes());
        for row in rows {
            bytes.extend_from_slice(&row.to_le_bytes());
        }
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parser_sorts_rows_without_changing_f32_values() -> Result<()> {
        let values = [1.234567, -0.0, 3.0, -5.0, 0.000001, 7.0];
        let overlay = PleOverlay::parse(&file(&[9, 2], &values, DIM), DIM, TABLE_ROWS)?;
        assert_eq!(overlay.rows, [2, 9]);
        assert_eq!(overlay.values[4].to_bits(), values[1].to_bits());
        assert_eq!(&overlay.values[..DIM], &values[DIM..]);
        Ok(())
    }

    #[test]
    fn parser_rejects_invalid_files() {
        let valid = file(&[2], &[1.0, 2.0, 3.0], DIM);
        let mut wrong_magic = valid.clone();
        wrong_magic[0] = b'X';
        let mut trailing = valid.clone();
        trailing.push(0);
        for bytes in [
            Vec::new(),
            wrong_magic,
            valid[..valid.len() - 1].to_vec(),
            trailing,
            file(&[-1], &[0.0; DIM], DIM),
            file(&[TABLE_ROWS as i32], &[0.0; DIM], DIM),
            file(&[2, 2], &[0.0; DIM * 2], DIM),
            file(&[2], &[f32::NAN; DIM], DIM),
            file(&[2], &[f32::INFINITY; DIM], DIM),
            file(&[2], &[0.0; DIM], DIM + 1),
        ] {
            assert!(PleOverlay::parse(&bytes, DIM, TABLE_ROWS).is_err());
        }
    }

    #[test]
    fn empty_overlay_is_exact_identity() -> Result<()> {
        let overlay = PleOverlay::parse(&file(&[], &[], DIM), DIM, TABLE_ROWS)?;
        let rows = Tensor::new(&[2i64], &Device::Cpu)?;
        let original = [f32::from_bits(0x7fc0_1234), -0.0, f32::INFINITY];
        let gathered = Tensor::from_vec(original.to_vec(), (1, DIM), &Device::Cpu)?;
        let result = overlay
            .apply(&rows, &gathered)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            original.map(f32::to_bits)
        );
        Ok(())
    }

    fn check_replacement(device: &Device) -> Result<()> {
        let values = [1.004, -2.003, 3.015625, 11.0, 12.0, 13.0];
        let overlay =
            PleOverlay::parse(&file(&[9, 2], &values, DIM), DIM, TABLE_ROWS)?.on_device(device)?;
        let rows = Tensor::from_vec(vec![2i64, 3, 9, 2, 19, 0], (2, 3), device)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let gathered = Tensor::from_vec(vec![-8f32; 18], (2, 9), device)?.to_dtype(dtype)?;
            let actual = overlay.apply(&rows, &gathered)?;
            let expected = Tensor::from_vec(
                vec![
                    11., 12., 13., -8., -8., -8., values[0], values[1], values[2], 11., 12., 13.,
                    -8., -8., -8., -8., -8., -8.,
                ],
                (2, 9),
                device,
            )?
            .to_dtype(dtype)?;
            assert_eq!(
                actual
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                expected
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
            assert_eq!(
                gathered
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                vec![-8.; 18]
            );
        }
        Ok(())
    }

    #[test]
    fn host_replaces_only_matching_global_rows() -> Result<()> {
        check_replacement(&Device::Cpu)
    }

    #[test]
    fn misses_keep_raw_float_bits() -> Result<()> {
        let overlay = PleOverlay::parse(&file(&[2], &[1.0; DIM], DIM), DIM, TABLE_ROWS)?;
        let rows = Tensor::new(&[3i64], &Device::Cpu)?;
        let f32_bits = [0x7fc0_1234u32, 0x8000_0000, 0xff80_0000];
        let gathered = Tensor::from_vec(
            f32_bits.map(f32::from_bits).to_vec(),
            (1, DIM),
            &Device::Cpu,
        )?;
        assert_eq!(
            overlay
                .apply(&rows, &gathered)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            f32_bits
        );
        let half_bits = [0x7e55u16, 0x8000, 0xfc00];
        let gathered = Tensor::from_vec(
            half_bits.map(half::f16::from_bits).to_vec(),
            (1, DIM),
            &Device::Cpu,
        )?;
        assert_eq!(
            overlay
                .apply(&rows, &gathered)?
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            half_bits
        );
        let bf16_bits = [0x7fc5u16, 0x8000, 0xff80];
        let gathered = Tensor::from_vec(
            bf16_bits.map(half::bf16::from_bits).to_vec(),
            (1, DIM),
            &Device::Cpu,
        )?;
        assert_eq!(
            overlay
                .apply(&rows, &gathered)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            bf16_bits
        );
        Ok(())
    }

    fn check_real_width(device: &Device) -> Result<()> {
        const HEAD_DIM: usize = 160;
        let replacement = (0..HEAD_DIM)
            .map(|i| i as f32 / 127.0 - 0.5)
            .collect::<Vec<_>>();
        let overlay = PleOverlay::parse(
            &file(&[0, 19], &replacement.repeat(2), HEAD_DIM),
            HEAD_DIM,
            TABLE_ROWS,
        )?
        .on_device(device)?;
        let ids = [0i64, 1, 18, 19, 19, 0];
        let rows = Tensor::from_vec(ids.to_vec(), (2, 3), device)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            // SM70 omits the BF16 fill kernel, but supports BF16 storage and conversion.
            let gathered = Tensor::ones((2, HEAD_DIM * 3), DType::F32, device)?.to_dtype(dtype)?;
            let actual = overlay
                .apply(&rows, &gathered)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cast = Tensor::from_vec(replacement.clone(), HEAD_DIM, device)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            for (row, values) in ids.iter().zip(actual.chunks_exact(HEAD_DIM)) {
                if *row == 0 || *row == 19 {
                    assert_eq!(values, cast);
                } else {
                    assert_eq!(values, vec![1.0; HEAD_DIM]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn host_real_head_width_and_boundary_rows() -> Result<()> {
        check_real_width(&Device::Cpu)
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_replaces_only_matching_global_rows() -> Result<()> {
        check_replacement(&Device::new_cuda(0)?)
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_real_head_width_and_boundary_rows() -> Result<()> {
        check_real_width(&Device::new_cuda(0)?)
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_overlay_after_each_gather_encoding() -> Result<()> {
        use crate::cuda::qwen4_exp::{dev_ptr, ple_gather, ple_gather_quant, PleTableFormat};
        use crate::v100::ple_fp8::{gather_fp8, gather_q4, Q4Codebook};
        const HEAD_DIM: usize = 160;
        const GROUP: usize = 32;
        const Q4_BYTES: usize = 18;
        let device = Device::new_cuda(0)?;
        let rows = Tensor::from_vec(vec![0i64, 19, 1, 18], (2, 2), &device)?;
        let starts = Tensor::new(&[0i64], &device)?;
        let pointers = |table: &Tensor| Tensor::new(&[dev_ptr(table)? as i64], &device);
        let fp8 = Tensor::from_vec(
            vec![0x38u8; TABLE_ROWS * HEAD_DIM],
            (TABLE_ROWS, HEAD_DIM),
            &device,
        )?;
        let mut q4_bytes = Vec::new();
        for _ in 0..TABLE_ROWS * HEAD_DIM / GROUP {
            q4_bytes.extend_from_slice(&half::f16::ONE.to_le_bytes());
            q4_bytes.extend_from_slice(&[0x88u8; Q4_BYTES - 2]);
        }
        let q4 = Tensor::from_vec(q4_bytes, (TABLE_ROWS, HEAD_DIM / GROUP * Q4_BYTES), &device)?;
        let resident = Tensor::from_vec(
            vec![1u8; TABLE_ROWS * HEAD_DIM],
            (TABLE_ROWS, HEAD_DIM),
            &device,
        )?;
        let scales = Tensor::ones((TABLE_ROWS, HEAD_DIM / GROUP), DType::F16, &device)?;
        let f16_table = Tensor::ones((TABLE_ROWS, HEAD_DIM), DType::F16, &device)?;
        let bases = [
            gather_fp8(&rows, &pointers(&fp8)?, &starts, HEAD_DIM, 1.0)?,
            gather_q4(&rows, &pointers(&q4)?, &starts, HEAD_DIM, Q4Codebook::Iq4Nl)?,
            gather_q4(&rows, &pointers(&q4)?, &starts, HEAD_DIM, Q4Codebook::Q4_0)?,
            ple_gather_quant(
                &rows,
                &resident,
                Some(&scales),
                HEAD_DIM,
                PleTableFormat::Q8,
            )?,
            ple_gather(&rows, &pointers(&f16_table)?, &starts, HEAD_DIM, DType::F16)?,
        ];
        let values = vec![1.004f32; HEAD_DIM];
        let overlay = PleOverlay::parse(
            &file(&[0, 19], &values.repeat(2), HEAD_DIM),
            HEAD_DIM,
            TABLE_ROWS,
        )?
        .on_device(&device)?;
        for base in bases {
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                let base = base.to_dtype(dtype)?;
                let original = base.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let actual = overlay
                    .apply(&rows, &base)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let replacement = Tensor::from_vec(values.clone(), HEAD_DIM, &device)?
                    .to_dtype(dtype)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                assert_eq!(&actual[..HEAD_DIM], replacement);
                assert_eq!(&actual[HEAD_DIM..HEAD_DIM * 2], replacement);
                assert_eq!(&actual[HEAD_DIM * 2..], &original[HEAD_DIM * 2..]);
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_graph_replay_reads_current_rows() -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let device = Device::new_cuda(0)?;
        let overlay = PleOverlay::parse(&file(&[2], &[11., 12., 13.], DIM), DIM, TABLE_ROWS)?
            .on_device(&device)?;
        let rows = Tensor::new(&[2i64], &device)?;
        let gathered = Tensor::zeros((1, DIM), DType::F16, &device)?;
        let _warmup = overlay.apply(&rows, &gathered)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let tracking = stream.context().is_event_tracking();
        if tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let captured = overlay.apply(&rows, &gathered);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        let captured = captured?;
        let graph = graph.map_err(candle_core::Error::wrap)?.unwrap();
        let resources = mistralrs_quant::V100GgufCaptureScope::take_resources(&stream);
        drop(scope);
        drop(overlay);
        drop(gathered);
        let _pressure = (0..64)
            .map(|_| Tensor::ones((1, DIM), DType::F16, &device))
            .collect::<Result<Vec<_>>>()?;
        graph.launch().map_err(candle_core::Error::wrap)?;
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        assert_eq!(
            captured
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            [11., 12., 13.]
        );
        rows.slice_set(&Tensor::new(&[3i64], &device)?, 0, 0)?;
        graph.launch().map_err(candle_core::Error::wrap)?;
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        assert_eq!(
            captured
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            [0.; DIM]
        );
        std::hint::black_box(&resources);
        Ok(())
    }
}
