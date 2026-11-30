//! SM70 pieces of the GDN CUDA paths: the tensor-core chunked prefill entry point and checks of the staged decode
//! kernels that SM70 runs with plain copies.

use candle_core::{DType, Result, Tensor};
use half::f16;

use super::{cuda_recurrent_state_ptr, with_slot_indices, GdnStateSlots, RecurrenceInputs};

/// Chunked prefill on SM70 tensor cores for K = V = 128 and a key-major f32 state; `None` when it doesn't apply.
/// The output is token-major `[batch, seq_len, num_heads, 128]` f16, which `finish_recurrence` takes as is.
pub(crate) fn chunked_recurrence(
    inputs: RecurrenceInputs<'_>,
    state: &mut Tensor,
    slots: GdnStateSlots<'_>,
    num_heads: usize,
) -> Result<Option<Tensor>> {
    use crate::v100::gdn_chunk::{self, ChunkedPrefill, HEAD_DIM};
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;

    let RecurrenceInputs { q, k, v, g, beta } = inputs;
    let (bh, seq_len, k_dim) = q.dims3()?;
    if k_dim != HEAD_DIM
        || v.dim(2)? != HEAD_DIM
        || state.dtype() != DType::F32
        || num_heads == 0
        || bh % num_heads != 0
        || !gdn_chunk::enabled()
    {
        return Ok(None);
    }
    let batch = bh / num_heads;
    let dev = q.device().as_cuda_device()?;
    let f32_ptr = |t: &Tensor| -> Result<*mut f32> {
        let (s, l) = t.storage_and_layout();
        let candle::Storage::Cuda(c) = &*s else {
            candle::bail!("v100 chunked GDN prefill needs CUDA tensors");
        };
        let s = c.as_cuda_slice::<f32>()?;
        let ptr = s.slice(l.start_offset()..).device_ptr(s.stream()).0 as *mut f32;
        Ok(ptr)
    };
    let (state_ptr, _) = cuda_recurrent_state_ptr(state, "state")?;
    // Safety: the output phase writes every row of every sequence.
    let output_buf = unsafe { dev.alloc::<f16>(bh * seq_len * HEAD_DIM) }?;
    let out_ptr = output_buf.device_ptr(output_buf.stream()).0 as *mut f16;
    let (q, k, v, g, beta) = (
        f32_ptr(q)?,
        f32_ptr(k)?,
        f32_ptr(v)?,
        f32_ptr(g)?,
        f32_ptr(beta)?,
    );
    with_slot_indices(slots, |slot_indices, slot_batch| {
        // The kernel resolves one slot per batch row, so a shorter slot tensor would read out of bounds.
        if slot_batch != 0 && slot_batch != batch {
            candle::bail!(
                "v100 chunked GDN prefill got state slots for {slot_batch} of {batch} sequences"
            );
        }
        let prefill = ChunkedPrefill {
            q,
            k,
            v,
            g,
            beta,
            state: state_ptr as *mut f32,
            out: out_ptr,
            bh,
            seq_len,
            slot_indices,
            num_heads,
        };
        // Safety: every pointer comes from a live CUDA tensor of the documented shape on `dev`.
        unsafe { gdn_chunk::launch(dev, &prefill) }
    })?;
    let output_storage = candle::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
    Ok(Some(Tensor::from((
        candle::Storage::Cuda(output_storage),
        (batch, seq_len, num_heads, HEAD_DIM),
    ))))
}

pub(crate) struct ConvolvedF16Prefill<'a> {
    pub(crate) mixed_qkv: &'a Tensor,
    pub(crate) b: &'a Tensor,
    pub(crate) a: &'a Tensor,
    pub(crate) a_log: &'a Tensor,
    pub(crate) dt_bias: &'a Tensor,
    pub(crate) state: &'a mut Tensor,
    pub(crate) slots: GdnStateSlots<'a>,
    pub(crate) batch_size: usize,
    pub(crate) seq_len: usize,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) head_k_dim: usize,
    pub(crate) head_v_dim: usize,
    pub(crate) tiled_v_heads: bool,
}

pub(crate) fn chunked_recurrence_convolved_f16(
    args: ConvolvedF16Prefill<'_>,
) -> Result<Option<Tensor>> {
    use crate::v100::gdn_chunk::{self, ConvolvedF16ChunkedPrefill, HEAD_DIM};
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;

    let conv_dim = 2 * args.num_k_heads * args.head_k_dim + args.num_v_heads * args.head_v_dim;
    if args.head_k_dim != HEAD_DIM
        || args.head_v_dim != HEAD_DIM
        || args.batch_size == 0
        || args.seq_len == 0
        || args.num_k_heads == 0
        || args.num_v_heads == 0
        || !args.num_v_heads.is_multiple_of(args.num_k_heads)
        || args.mixed_qkv.dtype() != DType::F16
        || args.b.dtype() != DType::F16
        || args.a.dtype() != DType::F16
        || args.a_log.dtype() != DType::F32
        || args.dt_bias.dtype() != DType::F32
        || args.state.dtype() != DType::F32
        || args.mixed_qkv.dims() != [args.batch_size, args.seq_len, conv_dim]
        || args.b.dims() != [args.batch_size, args.seq_len, args.num_v_heads]
        || args.a.dims() != [args.batch_size, args.seq_len, args.num_v_heads]
        || !gdn_chunk::enabled()
    {
        return Ok(None);
    }

    let f16_ptr = |t: &Tensor| -> Result<u64> {
        let (s, l) = t.storage_and_layout();
        let candle::Storage::Cuda(c) = &*s else {
            candle::bail!("v100 convolved f16 GDN prefill needs CUDA tensors");
        };
        let slice = c.as_cuda_slice::<f16>()?;
        let ptr = slice.slice(l.start_offset()..).device_ptr(slice.stream()).0;
        Ok(ptr)
    };
    let f32_ptr = |t: &Tensor| -> Result<*const f32> {
        let (s, l) = t.storage_and_layout();
        let candle::Storage::Cuda(c) = &*s else {
            candle::bail!("v100 convolved f16 GDN prefill needs CUDA tensors");
        };
        let slice = c.as_cuda_slice::<f32>()?;
        let ptr = slice.slice(l.start_offset()..).device_ptr(slice.stream()).0 as *const f32;
        Ok(ptr)
    };

    let aligned_qkv;
    let mut mqkv_ptr = f16_ptr(args.mixed_qkv)?;
    if !mqkv_ptr.is_multiple_of(16) {
        aligned_qkv = args.mixed_qkv.copy()?;
        mqkv_ptr = f16_ptr(&aligned_qkv)?;
    }
    let b_ptr = f16_ptr(args.b)? as *const f16;
    let a_ptr = f16_ptr(args.a)? as *const f16;
    let alog_ptr = f32_ptr(args.a_log)?;
    let dtb_ptr = f32_ptr(args.dt_bias)?;
    let bh = args.batch_size * args.num_v_heads;
    let dev = args.mixed_qkv.device().as_cuda_device()?;
    let (state_ptr, _) = cuda_recurrent_state_ptr(args.state, "state")?;
    let output_buf = unsafe { dev.alloc::<f16>(bh * args.seq_len * HEAD_DIM) }?;
    let out_ptr = output_buf.device_ptr(output_buf.stream()).0 as *mut f16;

    with_slot_indices(args.slots, |slot_indices, slot_batch| {
        if slot_batch != 0 && slot_batch != args.batch_size {
            candle::bail!(
                "v100 convolved f16 GDN prefill got state slots for {slot_batch} of {} sequences",
                args.batch_size
            );
        }
        let prefill = ConvolvedF16ChunkedPrefill {
            mixed_qkv: mqkv_ptr as *const f16,
            b: b_ptr,
            a: a_ptr,
            a_log: alog_ptr,
            dt_bias: dtb_ptr,
            state: state_ptr as *mut f32,
            out: out_ptr,
            bh,
            seq_len: args.seq_len,
            slot_indices,
            num_k_heads: args.num_k_heads,
            num_heads: args.num_v_heads,
            tiled_v_heads: args.tiled_v_heads,
        };
        unsafe { gdn_chunk::launch_convolved_f16(dev, &prefill) }
    })?;

    let output_storage = candle::CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
    Ok(Some(Tensor::from((
        candle::Storage::Cuda(output_storage),
        (args.batch_size, args.seq_len, args.num_v_heads, HEAD_DIM),
    ))))
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use candle_core::Device;

    use super::super::*;
    use super::chunked_recurrence;

    fn patterned(len: usize, salt: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37) + salt.wrapping_mul(17)) % 257) as u16 as f32;
                ((x / 128.0) - 1.0) * scale + offset
            })
            .collect()
    }

    fn tensor3(data: Vec<f32>, shape: (usize, usize, usize), dev: &Device) -> Result<Tensor> {
        Tensor::from_vec(data, shape, dev)
    }

    fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
        tensor
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    fn assert_close(label: &str, lhs: &[f32], rhs: &[f32], tol: f32) {
        let worst = lhs
            .iter()
            .zip(rhs)
            .map(|(l, r)| (l - r).abs())
            .fold(0f32, |acc, d| if d > acc || d.is_nan() { d } else { acc });
        assert!(worst <= tol, "{label}: max_diff={worst}");
    }

    // The tensor-core chunked prefill against the per-token f32 recurrence, over several chunks and a tail.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn v100_chunked_prefill_matches_warp_recurrence_cuda() -> Result<()> {
        const BH: usize = 3;
        const SEQ: usize = 200;
        const DIM: usize = 128;
        // f16 operands against f32 throughout, for outputs and state entries of order one.
        const TOLERANCE: f32 = 3e-2;
        let dev = Device::new_cuda(0)?;
        let unit_rows =
            |t: Tensor| -> Result<Tensor> { t.broadcast_div(&t.sqr()?.sum_keepdim(2)?.sqrt()?) };
        let q =
            (unit_rows(Tensor::randn(0f32, 1.0, (BH, SEQ, DIM), &dev)?)? / (DIM as f64).sqrt())?;
        let k = unit_rows(Tensor::randn(0f32, 1.0, (BH, SEQ, DIM), &dev)?)?;
        let v = Tensor::randn(0f32, 1.0, (BH, SEQ, DIM), &dev)?;
        let g = (Tensor::rand(0f32, 1.0, (BH, SEQ), &dev)? * -0.3)?;
        let beta = Tensor::rand(0f32, 1.0, (BH, SEQ), &dev)?;
        let initial = (Tensor::randn(0f32, 1.0, (BH, DIM, DIM), &dev)? * 0.1)?;
        let inputs = RecurrenceInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
        };
        let mut want_state = initial.copy()?;
        let want = warp_gated_delta_rule_recurrence_cuda(
            inputs,
            &mut want_state,
            GdnStateSlots::Gathered,
        )?;
        // One and three heads per sequence, so the token-major output of both shapes is covered.
        for num_heads in [1, BH] {
            let mut got_state = initial.copy()?;
            let got =
                chunked_recurrence(inputs, &mut got_state, GdnStateSlots::Gathered, num_heads)?
                    .expect("K = V = 128 with an f32 state");
            let got = got
                .transpose(1, 2)?
                .contiguous()?
                .reshape((BH, SEQ, DIM))?
                .to_dtype(DType::F32)?;
            assert_close(
                &format!("chunked output, {num_heads} heads"),
                &flat(&got)?,
                &flat(&want)?,
                TOLERANCE,
            );
            assert_close(
                "chunked state",
                &flat(&got_state)?,
                &flat(&want_state)?,
                TOLERANCE,
            );
        }
        Ok(())
    }

    // Swift Qwen3.8-Flash-Next GDN heads per TP4 rank, f16 activations and f32 state, as SM70 runs them.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn v100_staged_decode_kernels_match_baseline_cuda() -> Result<()> {
        const NUM_K_HEADS: usize = 4;
        const NUM_V_HEADS: usize = 12;
        const TOLERANCE: f32 = 1e-4;
        let dev = Device::new_cuda(0)?;
        let conv_dim = 2 * NUM_K_HEADS * GDN_DECODE_K_DIM + NUM_V_HEADS * GDN_DECODE_V_DIM;
        let mixed_qkv = tensor3(patterned(conv_dim, 200, 0.08, 0.01), (1, 1, conv_dim), &dev)?
            .to_dtype(DType::F16)?;
        let b = tensor3(
            patterned(NUM_V_HEADS, 201, 0.2, 0.1),
            (1, 1, NUM_V_HEADS),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let a = tensor3(
            patterned(NUM_V_HEADS, 202, 0.18, -0.04),
            (1, 1, NUM_V_HEADS),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let a_log = Tensor::from_vec(
            patterned(NUM_V_HEADS, 203, 0.05, -0.2),
            (NUM_V_HEADS,),
            &dev,
        )?;
        let dt_bias =
            Tensor::from_vec(patterned(NUM_V_HEADS, 204, 0.1, 0.3), (NUM_V_HEADS,), &dev)?;
        let initial = Tensor::from_vec(
            patterned(
                NUM_V_HEADS * GDN_DECODE_K_DIM * GDN_DECODE_V_DIM,
                205,
                0.02,
                0.0,
            ),
            (1, NUM_V_HEADS, GDN_DECODE_K_DIM, GDN_DECODE_V_DIM),
            &dev,
        )?;
        let run = |kernel: GdnDecodeKernel| -> Result<(Tensor, Tensor)> {
            let mut state = initial.copy()?;
            let out = fused_decode_recurrence_cuda_impl(GdnDecodeLaunch {
                mixed_qkv: &mixed_qkv,
                b: &b,
                a: &a,
                a_log: &a_log,
                dt_bias: &dt_bias,
                state: &mut state,
                batch_size: 1,
                num_k_heads: NUM_K_HEADS,
                num_v_heads: NUM_V_HEADS,
                head_k_dim: GDN_DECODE_K_DIM,
                head_v_dim: GDN_DECODE_V_DIM,
                tiled_v_heads: false,
                state_layout: RecurrentStateLayout::GdnKeyMajor,
                slots: GdnStateSlots::Gathered,
                requested_kernel: Some(kernel),
            })?;
            Ok((out.to_dtype(DType::F32)?, state))
        };
        let (want_out, want_state) = run(GdnDecodeKernel::Baseline)?;
        for kernel in [GdnDecodeKernel::Cooperative, GdnDecodeKernel::Pipelined] {
            let (out, state) = run(kernel)?;
            assert_close(
                &format!("{kernel:?} output"),
                &flat(&out)?,
                &flat(&want_out)?,
                TOLERANCE,
            );
            assert_close(
                &format!("{kernel:?} state"),
                &flat(&state)?,
                &flat(&want_state)?,
                TOLERANCE,
            );
        }
        Ok(())
    }
}
