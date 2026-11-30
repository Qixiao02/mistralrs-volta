use candle_core::{Result, Tensor};

#[cfg(feature = "cuda")]
const GEMV_THRESHOLD: i32 = 16;
#[cfg(feature = "cuda")]
const WMMA_THRESHOLD: i32 = 256;
#[cfg(feature = "cuda")]
const WMMA_TILE_ALIGN: i32 = 16;
#[cfg(feature = "cuda")]
const WMMA_VEC_ALIGN: usize = 8;

#[cfg(feature = "cuda")]
pub fn moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;
    use candle_core::DType;
    use half::{bf16, f16};

    fn cuda_fwd<
        T: candle::cuda_backend::CudaDType + candle::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        input: &Tensor,
        weights: &Tensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        _is_prefill: bool,
    ) -> Result<Tensor> {
        let (mut size_m, size_k1) = input.dims2()?;
        if topk_weights.is_none() {
            size_m *= topk;
        }
        let (num_experts, size_n, size_k) = weights.dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k1,
            size_k
        );
        let dev = input.device().as_cuda_device()?;
        let data_type = match input.dtype() {
            DType::F16 => 0,
            DType::BF16 => 1,
            _ => {
                candle_core::bail!("moe_gemm_wmma only accept f16/bf16 inputs!")
            }
        };

        let (input, input_l) = input.storage_and_layout();
        let input = match &*input {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("input must be a cuda tensor"),
        };
        let input_offset = input_l.start_offset();

        let (weights, weights_l) = weights.storage_and_layout();
        let weights = match &*weights {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("weight must be a cuda tensor"),
        };
        let weights_offset = weights_l.start_offset();

        let (sorted_token_ids, sti_l) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };
        let sti_offset = sti_l.start_offset();

        let (experts_ids, ei_l) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };
        let ei_offset = ei_l.start_offset();

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, tw_l) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            let tw_offset = tw_l.start_offset();
            let topk_w_ptr = topk_weights
                .slice(tw_offset..)
                .device_ptr(topk_weights.stream())
                .0 as *const f32;
            topk_w_ptr
        } else {
            std::ptr::null()
        };

        let output = unsafe { dev.alloc::<T>(size_m * size_n) }?;

        let stream = dev.cuda_stream().cu_stream() as i64;
        use core::ffi::c_void;

        let num_experts_i32 = i32::try_from(num_experts).expect("num_experts too large for i32");
        let topk_i32 = i32::try_from(topk).expect("topk too large for i32");
        let size_m_i32 = i32::try_from(size_m).expect("size_m too large for i32");
        let size_n_i32 = i32::try_from(size_n).expect("size_n too large for i32");
        let size_k_i32 = i32::try_from(size_k).expect("size_k too large for i32");

        let can_wmma = size_k_i32 % WMMA_TILE_ALIGN == 0
            && size_n_i32 % WMMA_TILE_ALIGN == 0
            && input_offset % WMMA_VEC_ALIGN == 0
            && weights_offset % WMMA_VEC_ALIGN == 0;
        let use_wmma = can_wmma && size_m_i32 >= WMMA_THRESHOLD;

        let input_view = input.slice(input_offset..);
        let weights_view = weights.slice(weights_offset..);
        let sti_view = sorted_token_ids.slice(sti_offset..);
        let ei_view = experts_ids.slice(ei_offset..);
        let (input_ptr, _input_guard) = input_view.device_ptr(input.stream());
        let (weights_ptr, _weights_guard) = weights_view.device_ptr(weights.stream());
        let (sti_ptr, _sti_guard) = sti_view.device_ptr(sorted_token_ids.stream());
        let (ei_ptr, _ei_guard) = ei_view.device_ptr(experts_ids.stream());
        let (output_ptr, _output_guard) = output.device_ptr(output.stream());

        if size_m_i32 <= GEMV_THRESHOLD {
            unsafe {
                crate::cuda::ffi::moe_gemv(
                    input_ptr as *const c_void,
                    weights_ptr as *const c_void,
                    sti_ptr as *const i32,
                    ei_ptr as *const i32,
                    topk_weights_ptr,
                    output_ptr as *mut c_void,
                    num_experts_i32,
                    topk_i32,
                    size_m_i32,
                    size_n_i32,
                    size_k_i32,
                    data_type,
                    stream,
                );
            }
        } else if use_wmma {
            let expert_offsets = unsafe { dev.alloc::<i32>(num_experts + 1) }?;
            {
                let (offsets_ptr, _offsets_guard) =
                    expert_offsets.device_ptr(expert_offsets.stream());
                unsafe {
                    crate::cuda::ffi::moe_gemm_wmma(
                        input_ptr as *const c_void,
                        weights_ptr as *const c_void,
                        sti_ptr as *const i32,
                        ei_ptr as *const i32,
                        topk_weights_ptr,
                        offsets_ptr as *mut i32,
                        output_ptr as *mut c_void,
                        num_experts_i32,
                        topk_i32,
                        size_m_i32,
                        size_n_i32,
                        size_k_i32,
                        data_type,
                        stream,
                    );
                }
            }
            drop(expert_offsets);
        } else {
            unsafe {
                crate::cuda::ffi::moe_gemm(
                    input_ptr as *const c_void,
                    weights_ptr as *const c_void,
                    sti_ptr as *const i32,
                    ei_ptr as *const i32,
                    topk_weights_ptr,
                    output_ptr as *mut c_void,
                    num_experts_i32,
                    topk_i32,
                    size_m_i32,
                    size_n_i32,
                    size_k_i32,
                    data_type,
                    stream,
                );
            }
        }

        drop((
            _input_guard,
            _weights_guard,
            _sti_guard,
            _ei_guard,
            _output_guard,
        ));

        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from((candle::Storage::Cuda(output), (size_m, size_n)));

        Ok(output)
    }

    match input.dtype() {
        DType::F16 => cuda_fwd::<f16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        DType::BF16 => cuda_fwd::<bf16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        _ => {
            candle_core::bail!("moe_gemm only accept f16/bf16 inputs!")
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(unused)]
pub fn moe_gemm(
    _: &Tensor,
    _: &Tensor,
    _: &Option<Tensor>,
    _: &Tensor,
    _: &Tensor,
    _: usize,
    _: bool,
) -> Result<Tensor> {
    candle_core::bail!("moe_gemm is not implemented on this platform!")
}
