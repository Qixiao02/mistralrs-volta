//! Stream ordering for cross-GPU copies of layer-split models.
//!
//! candle devices run on the per-thread default stream, and a peer copy issued there completes in the
//! source device's stream order, so destination reads that follow it can still see the recycled block.

use candle_core::{Device, Result, Tensor};

/// Makes `waiter`'s stream wait for everything already queued on `source`'s stream.
pub(crate) fn join_streams(waiter: &Device, source: &Device) -> Result<()> {
    let (Device::Cuda(waiter), Device::Cuda(source)) = (waiter, source) else {
        return Ok(());
    };
    waiter
        .cuda_stream()
        .join(&source.cuda_stream())
        .map_err(candle_core::Error::wrap)
}

/// `input.to_device(dst)` that destination work is ordered after; leaves `dst` bound to the thread.
pub(crate) fn synced_to_device(input: &Tensor, dst: &Device) -> Result<Tensor> {
    let src = input.device().clone();
    if src.same_device(dst) || !src.is_cuda() || !dst.is_cuda() {
        return input.to_device(dst);
    }
    // the copy runs in source order, so pending destination users of the recycled block must finish first
    join_streams(&src, dst)?;
    let out = input.to_device(dst)?;
    join_streams(dst, &src)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::synced_to_device;

    const ROWS: usize = 24;
    const WIDTH: usize = 10240;
    const BUSY_DIM: usize = 2048;
    const BUSY_MATMULS: usize = 4;
    const ITERS: usize = 32;

    fn enable_peer_access(a: &Device, b: &Device) -> Result<()> {
        use candle_core::cuda::cudarc::driver::sys;
        for (src, dst) in [(a, b), (b, a)] {
            let src_ctx = src.as_cuda_device()?.cuda_stream().context().clone();
            let dst_ctx = dst.as_cuda_device()?.cuda_stream().context().clone();
            src_ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let status = unsafe { sys::cuCtxEnablePeerAccess(dst_ctx.cu_ctx(), 0) };
            if !matches!(
                status,
                sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
            ) {
                candle_core::bail!("cuCtxEnablePeerAccess failed: {status:?}");
            }
        }
        Ok(())
    }

    // Reads on `dst` right after the copy; a stale pool block shows up as the wrong sum.
    fn stale_reads(
        src_dev: &Device,
        dst_dev: &Device,
        copy: impl Fn(&Tensor, &Device) -> Result<Tensor>,
    ) -> Result<usize> {
        let busy = Tensor::randn(0f32, 1.0, (BUSY_DIM, BUSY_DIM), src_dev)?;
        let mut stale = 0;
        for i in 0..ITERS {
            drop(Tensor::full(-1f32, (ROWS, WIDTH), dst_dev)?.to_dtype(DType::F16)?);
            let mut x = busy.clone();
            for _ in 0..BUSY_MATMULS {
                x = x.matmul(&busy)?;
            }
            drop(x);
            let value = (i % 7 + 1) as f32;
            let src = Tensor::full(value, (ROWS, WIDTH), src_dev)?.to_dtype(DType::F16)?;
            let out = copy(&src, dst_dev)?;
            drop(src);
            let sum = out.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()?;
            if sum != value * (ROWS * WIDTH) as f32 {
                stale += 1;
            }
        }
        Ok(stale)
    }

    #[test]
    fn peer_copies_are_ordered_on_both_devices() -> Result<()> {
        let (Ok(d0), Ok(d1)) = (Device::new_cuda(0), Device::new_cuda(1)) else {
            return Ok(());
        };
        enable_peer_access(&d0, &d1)?;
        // plain copies only show the race is reproducible here; they are not asserted on
        let plain = stale_reads(&d0, &d1, |t, d| t.to_device(d))?;
        let forward = stale_reads(&d0, &d1, synced_to_device)?;
        let backward = stale_reads(&d1, &d0, synced_to_device)?;
        eprintln!("[v100-peer] stale reads of {ITERS}: plain={plain} synced={forward}/{backward}");
        assert_eq!((forward, backward), (0, 0));
        Ok(())
    }
}
