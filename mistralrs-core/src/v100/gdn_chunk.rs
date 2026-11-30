//! Chunked gated delta rule prefill on SM70 tensor cores; see `src/cuda/v100/gdn_chunk.cu`.

use candle_core::cuda::cudarc::driver::{CudaSlice, DevicePtr};
use candle_core::cuda_backend::CudaDevice;
use candle_core::Result;
use half::f16;

/// Set to `0` to keep GDN prefill on the per-token recurrence.
const ENABLE_ENV: &str = "MISTRALRS_V100_GDN_CHUNKED";
pub(crate) const HEAD_DIM: usize = 128;

#[repr(C)]
struct Scratch {
    qh: u64,
    kh: u64,
    a_bar: u64,
    p: u64,
    g: u64,
}

mod ffi {
    // A bare `f16` here would name the unstable primitive instead of the `half` type.
    use half::f16;

    extern "C" {
        pub(super) fn mistralrs_v100_gdn_chunk_size() -> i32;
        pub(super) fn mistralrs_v100_gdn_chunk_prefill(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            state: *mut f32,
            out: *mut f16,
            scratch: *const super::Scratch,
            bh: i32,
            seq_len: i32,
            slot_indices: *const i32,
            num_heads: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_gdn_chunk_prefill_convolved_f16(
            mixed_qkv: *const f16,
            b: *const f16,
            a: *const f16,
            a_log: *const f32,
            dt_bias: *const f32,
            state: *mut f32,
            out: *mut f16,
            scratch: *const super::Scratch,
            bh: i32,
            seq_len: i32,
            slot_indices: *const i32,
            num_k_heads: i32,
            num_heads: i32,
            tiled_v_heads: i32,
            stream: i64,
        ) -> i32;
    }
}

pub(crate) fn enabled() -> bool {
    super::enabled() && !std::env::var(ENABLE_ENV).is_ok_and(|v| v == "0")
}

/// Device pointers of one prefill call: q, k, v `[bh, seq_len, 128]`, g, beta `[bh, seq_len]`, the key-major f32
/// state rows and the `[batch, seq_len, num_heads, 128]` f16 output.
pub(crate) struct ChunkedPrefill {
    pub(crate) q: *const f32,
    pub(crate) k: *const f32,
    pub(crate) v: *const f32,
    pub(crate) g: *const f32,
    pub(crate) beta: *const f32,
    pub(crate) state: *mut f32,
    pub(crate) out: *mut f16,
    pub(crate) bh: usize,
    pub(crate) seq_len: usize,
    pub(crate) slot_indices: *const i32,
    pub(crate) num_heads: usize,
}

fn ptr<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Launches the fused prepare and 80-CTA recurrent output phases on `dev`'s stream.
///
/// # Safety
/// Every pointer must address a live device buffer of the documented shape on `dev`.
pub(crate) unsafe fn launch(dev: &CudaDevice, p: &ChunkedPrefill) -> Result<()> {
    let chunk = ffi::mistralrs_v100_gdn_chunk_size() as usize;
    let chunks = p.seq_len.div_ceil(chunk);
    let rows = p.bh * chunks * chunk;
    // Safety: the fused prepare kernel writes every chunk row of qh, kh, a_bar, p and g before recurrent reads them.
    let (qh, kh, a_bar, p_buf, g) = (
        dev.alloc::<f16>(rows * HEAD_DIM)?,
        dev.alloc::<f16>(rows * HEAD_DIM)?,
        dev.alloc::<f16>(rows * chunk)?,
        dev.alloc::<f16>(rows * chunk)?,
        dev.alloc::<f32>(rows)?,
    );
    let scratch = Scratch {
        qh: ptr(&qh),
        kh: ptr(&kh),
        a_bar: ptr(&a_bar),
        p: ptr(&p_buf),
        g: ptr(&g),
    };
    let status = ffi::mistralrs_v100_gdn_chunk_prefill(
        p.q,
        p.k,
        p.v,
        p.g,
        p.beta,
        p.state,
        p.out,
        &scratch,
        p.bh as i32,
        p.seq_len as i32,
        p.slot_indices,
        p.num_heads as i32,
        dev.cuda_stream().cu_stream() as i64,
    );
    if status != 0 {
        candle_core::bail!("v100 chunked GDN prefill failed with CUDA status {status}");
    }
    Ok(())
}

pub(crate) struct ConvolvedF16ChunkedPrefill {
    pub(crate) mixed_qkv: *const f16,
    pub(crate) b: *const f16,
    pub(crate) a: *const f16,
    pub(crate) a_log: *const f32,
    pub(crate) dt_bias: *const f32,
    pub(crate) state: *mut f32,
    pub(crate) out: *mut f16,
    pub(crate) bh: usize,
    pub(crate) seq_len: usize,
    pub(crate) slot_indices: *const i32,
    pub(crate) num_k_heads: usize,
    pub(crate) num_heads: usize,
    pub(crate) tiled_v_heads: bool,
}

pub(crate) unsafe fn launch_convolved_f16(
    dev: &CudaDevice,
    p: &ConvolvedF16ChunkedPrefill,
) -> Result<()> {
    let chunk = ffi::mistralrs_v100_gdn_chunk_size() as usize;
    let chunks = p.seq_len.div_ceil(chunk);
    let rows = p.bh * chunks * chunk;
    let (qh, kh, a_bar, p_buf, g) = (
        dev.alloc::<f16>(rows * HEAD_DIM)?,
        dev.alloc::<f16>(rows * HEAD_DIM)?,
        dev.alloc::<f16>(rows * chunk)?,
        dev.alloc::<f16>(rows * chunk)?,
        dev.alloc::<f32>(rows)?,
    );
    let scratch = Scratch {
        qh: ptr(&qh),
        kh: ptr(&kh),
        a_bar: ptr(&a_bar),
        p: ptr(&p_buf),
        g: ptr(&g),
    };
    let status = ffi::mistralrs_v100_gdn_chunk_prefill_convolved_f16(
        p.mixed_qkv,
        p.b,
        p.a,
        p.a_log,
        p.dt_bias,
        p.state,
        p.out,
        &scratch,
        p.bh as i32,
        p.seq_len as i32,
        p.slot_indices,
        p.num_k_heads as i32,
        p.num_heads as i32,
        i32::from(p.tiled_v_heads),
        dev.cuda_stream().cu_stream() as i64,
    );
    if status != 0 {
        candle_core::bail!(
            "v100 convolved f16 chunked GDN prefill failed with CUDA status {status}"
        );
    }
    Ok(())
}
