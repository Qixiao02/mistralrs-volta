use super::*;
use crate::gguf::archive::GgufEndian;

#[test]
fn q8_dequantized_weight_bits_match_cpu() -> Result<()> {
    let device = Device::new_cuda_with_stream(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    for (n, k) in [
        (1, 32),
        (35, 96),
        (32, 128),
        (32, 160),
        (35, 160),
        (33, 256),
        (64, 640),
    ] {
        let scale_bits = [0x0000u16, 0x8000, 1, 0xb000, 0x2000, 0x6000];
        let mut bytes = Vec::new();
        for block in 0..n * k / 32 {
            bytes.extend_from_slice(&scale_bits[block % scale_bits.len()].to_le_bytes());
            bytes.extend((0..32).map(|i| (block * 37 + i * 13) as u8));
        }
        let matrix = Q8Matrix::new(&bytes, n, k, GgufEndian::Little)?;
        let weight = PreparedQ8::new(matrix, &device)?;
        let mut executor = weight.executor(stream.clone(), n * k * 2)?;
        let (cs, _) = weight.codes.storage_and_layout();
        let (ss, _) = weight.scales.storage_and_layout();
        let (Storage::Cuda(cs), Storage::Cuda(ss)) = (&*cs, &*ss) else {
            unreachable!()
        };
        let (codes, _codes_guard) = cs.as_cuda_slice::<u32>()?.device_ptr(&stream);
        let (scales, _scales_guard) = ss.as_cuda_slice::<u32>()?.device_ptr(&stream);
        {
            let (out, _out_guard) = executor.dequant.device_ptr_mut(&stream);
            let args = ffi::Dequant {
                weight: ffi::Weights {
                    codes: codes as *const u32,
                    scales: scales as *const u32,
                    n: n as i32,
                    k: k as i32,
                },
                out: out as *mut c_void,
                start: 0,
                rows: n as i32,
            };
            ffi::check(unsafe { ffi::mistralrs_v100_gguf_q8_dequant(&args, stream.cu_stream()) })?;
        }
        let actual = stream.clone_dtoh(&executor.dequant).map_err(Error::wrap)?;
        for (actual, expected) in actual.iter().zip(matrix.decode_f16()) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "N={n}, K={k}");
        }
    }
    assert!(ffi::check(1).is_err());
    Ok(())
}

#[test]
fn q8_stable_prefill_preserves_prefix_bits_across_row_counts() -> Result<()> {
    const N: usize = 1280;
    const K: usize = 5120;
    const ROWS: usize = 768;
    let device = Device::new_cuda_with_stream(0)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let mut rng = 0x3b69a642u32;
    let mut sample = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng >> 24) as u8
    };
    let mut bytes = Vec::with_capacity(N * K / 32 * 34);
    for _ in 0..N * K / 32 {
        bytes.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
        bytes.extend((0..32).map(|_| sample()));
    }
    let matrix = Q8Matrix::new(&bytes, N, K, GgufEndian::Little)?;
    let weight = PreparedQ8::new(matrix, &device)?;
    let mut executor = Q8Executor::reusable(
        weight,
        stream,
        crate::gguf::capability::Q8_DEFAULT_DEQUANT_BYTES,
        true,
    )?;
    let input = Tensor::from_vec(
        (0..ROWS * K)
            .map(|_| f16::from_f32(f32::from(sample() as i8) / 128.0))
            .collect::<Vec<_>>(),
        (ROWS, K),
        &device,
    )?;
    let expected = executor.forward_alloc(&input, Q8Backend::Auto)?;
    let expected_partial = executor.forward_partial(&input)?;
    for (start, rows) in [(0, 512), (0, 259), (64, 512)] {
        let slice = input.narrow(0, start, rows)?;
        let actual = executor.forward_alloc(&slice, Q8Backend::Auto)?;
        let actual_partial = executor.forward_partial(&slice)?;
        assert_eq!(actual.dims(), &[rows, N]);
        assert_eq!(actual_partial.dims(), &[rows, N]);
        {
            let (half_storage, _) = actual.storage_and_layout();
            let (float_storage, _) = actual_partial.storage_and_layout();
            let (Storage::Cuda(half_storage), Storage::Cuda(float_storage)) =
                (&*half_storage, &*float_storage)
            else {
                unreachable!()
            };
            assert_eq!(half_storage.as_cuda_slice::<f16>()?.len(), rows * N);
            assert_eq!(float_storage.as_cuda_slice::<f32>()?.len(), rows * N);
        }
        let half_bits = |x: Tensor| -> Result<Vec<u16>> {
            Ok(x.flatten_all()?
                .to_vec1::<f16>()?
                .into_iter()
                .map(f16::to_bits)
                .collect())
        };
        let float_bits = |x: Tensor| -> Result<Vec<u32>> {
            Ok(x.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        assert!(
            half_bits(actual)? == half_bits(expected.narrow(0, start, rows)?)?,
            "F16 start={start} M={rows}"
        );
        assert!(
            float_bits(actual_partial)? == float_bits(expected_partial.narrow(0, start, rows)?)?,
            "F32 start={start} M={rows}"
        );
    }
    Ok(())
}
