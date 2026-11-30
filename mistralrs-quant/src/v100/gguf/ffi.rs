use std::ffi::c_void;

use candle_core::cuda::cudarc::driver::sys::CUstream;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Weights {
    pub codes: *const u32,
    pub scales: *const u32,
    pub n: i32,
    pub k: i32,
}

#[repr(C)]
pub(super) struct Matmul {
    pub weight: Weights,
    pub x: *const c_void,
    pub y: *mut c_void,
    pub m: i32,
}

#[repr(C)]
pub(super) struct Dequant {
    pub weight: Weights,
    pub out: *mut c_void,
    pub start: i32,
    pub rows: i32,
}

#[repr(C)]
pub(super) struct Embedding {
    pub weight: Weights,
    pub ids: *const u32,
    pub out: *mut c_void,
    pub count: i32,
}

extern "C" {
    pub(super) fn mistralrs_v100_gguf_q8_small(args: *const Matmul, stream: CUstream) -> i32;
    pub(super) fn mistralrs_v100_gguf_q8_dequant(args: *const Dequant, stream: CUstream) -> i32;
    pub(super) fn mistralrs_v100_gguf_q8_embedding(args: *const Embedding, stream: CUstream)
        -> i32;
}

pub(super) fn check(status: i32) -> candle_core::Result<()> {
    if status != 0 {
        candle_core::bail!("V100 GGUF Q8 kernel failed with CUDA status {status}");
    }
    Ok(())
}
