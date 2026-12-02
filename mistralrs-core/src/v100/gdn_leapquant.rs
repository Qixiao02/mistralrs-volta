//! SM70 Speculative-Aware LeapQuant for Qwen3.8-Flash-Next GDN recurrent state and checkpoints.

use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use crate::kv_cache::RecurrentStateLayout;

const ENABLE_ENV: &str = "MISTRALRS_V100_GDN_LEAPQUANT";

pub(crate) const LEAPQUANT_RANK: usize = 4;
pub(crate) const LEAPQUANT_ITERS: usize = 2;
pub(crate) const LEAPQUANT_FLUSH_WIN: usize = 16;
pub(crate) const LEAPQUANT_RING_CAP: usize = 32;
pub(crate) const LEAPQUANT_MAX_VERIFY_ROWS: usize = 16;
pub(crate) const LEAPQUANT_MAX_CONV_WIDTH: usize = 4;
pub(crate) const LEAPQUANT_K_DIM: usize = 128;
pub(crate) const LEAPQUANT_V_DIM: usize = 128;

pub(crate) const LEAPQUANT_SQ_BYTES: usize = 16_384;
pub(crate) const LEAPQUANT_SK_OFFSET_BYTES: usize = 16_384;
pub(crate) const LEAPQUANT_SV_OFFSET_BYTES: usize = 16_896;
pub(crate) const LEAPQUANT_UQ_OFFSET_BYTES: usize = 17_408;
pub(crate) const LEAPQUANT_HEAD_BYTES: usize = 19_456;
pub(crate) const LEAPQUANT_HEAD_F32_ROWS: usize = 38;
pub(crate) const LEAPQUANT_HEAD_F32_ELEMS: usize = 4_864;
pub(crate) const LEAPQUANT_FULL_HEAD_F32_ELEMS: usize = 16_384;
pub(crate) const LEAPQUANT_FULL_HEAD_BYTES: usize = 65_536;

const LQ_QMAX: f32 = 127.0;
const LQ_INV_QMAX: f32 = 1.0 / 127.0;
const LQ_EPS: f32 = 1.0e-12;
const LQ_MGS_EPS: f32 = 1.0e-24;
const LQ_L2_EPS: f32 = 1.0e-6;
const LQ_INV_SQRT_K: f32 = 0.088_388_35;
const LQ_INV_V: f32 = 1.0 / 128.0;
const LQ_SOFTPLUS_THRESHOLD: f32 = 20.0;

const LQ_MAGIC_XOR: u32 = 0x8080_8080;
const LQ_H2_EXP: u32 = 0x6464_6464;
const LQ_F32_EXP: u32 = 0x4B00_0000;
const LQ_H2_BIAS: f32 = 1_152.0;
const LQ_F32_BIAS: f32 = 8_388_736.0;
const LQ_RNE_MAGIC: f32 = 12_582_912.0;

#[cfg(feature = "v100")]
const LQ_DTYPE_F16: i32 = 0;
#[cfg(feature = "v100")]
const LQ_DTYPE_BF16: i32 = 1;

pub(crate) fn enabled() -> bool {
    #[cfg(feature = "v100")]
    {
        super::enabled() && std::env::var(ENABLE_ENV).as_deref() != Ok("0")
    }
    #[cfg(not(feature = "v100"))]
    {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LeapQuantPoolSpec {
    pub(crate) capacity: usize,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) conv_dim: usize,
    pub(crate) conv_width: usize,
    pub(crate) conv_dtype: DType,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LeapQuantPoolCandidate<'a> {
    pub(crate) capacity: usize,
    pub(crate) conv_dim: usize,
    pub(crate) conv_width: usize,
    pub(crate) conv_dtype: DType,
    pub(crate) recurrent_dtype: DType,
    pub(crate) state_layout: RecurrentStateLayout,
    pub(crate) heads: usize,
    pub(crate) key_dim: usize,
    pub(crate) value_dim: usize,
    pub(crate) device: &'a Device,
}

impl LeapQuantPoolSpec {
    pub(crate) fn from_candidate(
        candidate: LeapQuantPoolCandidate<'_>,
        require_cuda: bool,
    ) -> Option<Self> {
        if require_cuda && (!enabled() || !candidate.device.is_cuda()) {
            return None;
        }
        if candidate.state_layout != RecurrentStateLayout::GdnKeyMajor
            || candidate.recurrent_dtype != DType::F32
            || !matches!(candidate.conv_dtype, DType::F16 | DType::BF16)
            || candidate.conv_width == 0
            || candidate.conv_width > LEAPQUANT_MAX_CONV_WIDTH
            || candidate.heads == 0
            || candidate.key_dim != LEAPQUANT_K_DIM
            || candidate.value_dim != LEAPQUANT_V_DIM
        {
            return None;
        }
        let value_total = candidate.heads.checked_mul(candidate.value_dim)?;
        let two_key_total = candidate.conv_dim.checked_sub(value_total)?;
        let denom = candidate.key_dim.checked_mul(2)?;
        if two_key_total == 0 || !two_key_total.is_multiple_of(denom) {
            return None;
        }
        let num_k_heads = two_key_total / denom;
        if num_k_heads == 0 || !candidate.heads.is_multiple_of(num_k_heads) {
            return None;
        }
        Some(Self {
            capacity: candidate.capacity,
            num_k_heads,
            num_v_heads: candidate.heads,
            conv_dim: candidate.conv_dim,
            conv_width: candidate.conv_width,
            conv_dtype: candidate.conv_dtype,
        })
    }
}

#[derive(Debug, Clone)]
struct LeapQuantHostTracker {
    hcnt: Vec<u32>,
    device_ring_dirty: bool,
    tiled_v_heads: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct LeapQuantGdnPool {
    spec: LeapQuantPoolSpec,
    pub(crate) k_buf: Tensor,
    pub(crate) u_buf: Tensor,
    pub(crate) g_buf: Tensor,
    pub(crate) conv_x_log: Tensor,
    pub(crate) hcnt: Tensor,
    tracker: Arc<Mutex<LeapQuantHostTracker>>,
}

impl LeapQuantGdnPool {
    pub(crate) fn new(spec: LeapQuantPoolSpec, device: &Device) -> Result<Self> {
        let cap = spec.capacity;
        let k_buf = Tensor::zeros(
            (cap, spec.num_k_heads, LEAPQUANT_RING_CAP, LEAPQUANT_K_DIM),
            DType::F16,
            device,
        )?;
        let u_buf = Tensor::zeros(
            (cap, spec.num_v_heads, LEAPQUANT_RING_CAP, LEAPQUANT_V_DIM),
            DType::F32,
            device,
        )?;
        let g_buf = Tensor::zeros(
            (cap, spec.num_v_heads, LEAPQUANT_RING_CAP),
            DType::F32,
            device,
        )?;
        let conv_x_log = Tensor::zeros(
            (cap, LEAPQUANT_MAX_VERIFY_ROWS, spec.conv_dim),
            spec.conv_dtype,
            device,
        )?;
        let hcnt = Tensor::zeros((cap,), DType::U32, device)?;
        Ok(Self {
            spec,
            k_buf,
            u_buf,
            g_buf,
            conv_x_log,
            hcnt,
            tracker: Arc::new(Mutex::new(LeapQuantHostTracker {
                hcnt: vec![0; cap],
                device_ring_dirty: false,
                tiled_v_heads: false,
            })),
        })
    }

    pub(crate) fn spec(&self) -> LeapQuantPoolSpec {
        self.spec
    }

    pub(crate) fn compressed_row_dims(&self) -> [usize; 3] {
        [
            self.spec.num_v_heads,
            LEAPQUANT_HEAD_F32_ROWS,
            LEAPQUANT_V_DIM,
        ]
    }

    pub(crate) fn compressed_slot_bytes(&self) -> usize {
        self.spec.num_v_heads * LEAPQUANT_HEAD_BYTES
    }

    pub(crate) fn resized(&self, new_capacity: usize, copy_rows: usize) -> Result<Self> {
        let mut next_spec = self.spec;
        next_spec.capacity = new_capacity;
        let next = Self::new(next_spec, self.hcnt.device())?;
        if copy_rows > 0 {
            next.k_buf
                .slice_set(&self.k_buf.narrow(0, 0, copy_rows)?, 0, 0)?;
            next.u_buf
                .slice_set(&self.u_buf.narrow(0, 0, copy_rows)?, 0, 0)?;
            next.g_buf
                .slice_set(&self.g_buf.narrow(0, 0, copy_rows)?, 0, 0)?;
            next.conv_x_log
                .slice_set(&self.conv_x_log.narrow(0, 0, copy_rows)?, 0, 0)?;
            next.hcnt
                .slice_set(&self.hcnt.narrow(0, 0, copy_rows)?, 0, 0)?;
            let src_guard = self.tracker.lock().expect("leapquant tracker poisoned");
            let mut dst_guard = next.tracker.lock().expect("leapquant tracker poisoned");
            dst_guard.hcnt[..copy_rows].copy_from_slice(&src_guard.hcnt[..copy_rows]);
            dst_guard.device_ring_dirty = src_guard.device_ring_dirty;
            dst_guard.tiled_v_heads = src_guard.tiled_v_heads;
        }
        Ok(next)
    }

    pub(crate) fn tiled_v_heads(&self) -> bool {
        self.tracker
            .lock()
            .expect("leapquant tracker poisoned")
            .tiled_v_heads
    }

    pub(crate) fn set_tiled_v_heads(&self, tiled_v_heads: bool) {
        self.tracker
            .lock()
            .expect("leapquant tracker poisoned")
            .tiled_v_heads = tiled_v_heads;
    }

    pub(crate) fn reset_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.spec.capacity {
            return Ok(());
        }
        let zero = Tensor::zeros((1,), DType::U32, self.hcnt.device())?;
        self.hcnt.slice_set(&zero, 0, slot)?;
        let mut guard = self.tracker.lock().expect("leapquant tracker poisoned");
        if let Some(entry) = guard.hcnt.get_mut(slot) {
            *entry = 0;
        }
        Ok(())
    }

    pub(crate) fn slot_needs_flush(&self, slot: usize, min_window: u32) -> bool {
        let guard = self.tracker.lock().expect("leapquant tracker poisoned");
        guard.device_ring_dirty || guard.hcnt.get(slot).copied().unwrap_or(0) >= min_window
    }

    pub(crate) fn record_decode_step(&self, host_slots: Option<&[u32]>) {
        let mut guard = self.tracker.lock().expect("leapquant tracker poisoned");
        let Some(slots) = host_slots else {
            guard.device_ring_dirty = true;
            return;
        };
        for &slot in slots {
            if slot == u32::MAX {
                continue;
            }
            if let Some(cnt) = guard.hcnt.get_mut(slot as usize) {
                let next = cnt.saturating_add(1);
                *cnt = if next >= LEAPQUANT_FLUSH_WIN as u32 {
                    0
                } else {
                    next
                };
            }
        }
    }

    pub(crate) fn record_commit_and_collect_flush_slots(
        &self,
        slots: &[u32],
        keep_rows: &[u32],
        force_flush_slots: &[u32],
    ) -> Vec<u32> {
        let mut guard = self.tracker.lock().expect("leapquant tracker poisoned");
        let dirty = guard.device_ring_dirty;
        let mut to_flush = Vec::new();
        for (&slot, &keep) in slots.iter().zip(keep_rows.iter()) {
            if slot == u32::MAX {
                continue;
            }
            if let Some(cnt) = guard.hcnt.get_mut(slot as usize) {
                *cnt = cnt.saturating_add(keep);
                if dirty || *cnt >= LEAPQUANT_FLUSH_WIN as u32 {
                    to_flush.push(slot);
                }
            }
        }
        for &slot in force_flush_slots {
            if slot != u32::MAX && !to_flush.contains(&slot) {
                to_flush.push(slot);
            }
        }
        to_flush
    }

    pub(crate) fn mark_slots_flushed(&self, slots: &[u32], min_window: u32) {
        let mut guard = self.tracker.lock().expect("leapquant tracker poisoned");
        for &slot in slots {
            if slot == u32::MAX {
                continue;
            }
            if let Some(cnt) = guard.hcnt.get_mut(slot as usize) {
                if *cnt >= min_window {
                    *cnt = 0;
                }
            }
        }
        if min_window <= 1 && slots.len() >= self.spec.capacity {
            guard.device_ring_dirty = false;
        }
    }

    pub(crate) fn mark_all_clean_zero(&self, slots: &[u32]) {
        let mut guard = self.tracker.lock().expect("leapquant tracker poisoned");
        for &slot in slots {
            if slot == u32::MAX {
                continue;
            }
            if let Some(cnt) = guard.hcnt.get_mut(slot as usize) {
                *cnt = 0;
            }
        }
    }
}

pub(crate) struct LeapQuantStepInputs<'a> {
    pub(crate) mixed_qkv: &'a Tensor,
    pub(crate) conv_weight: &'a Tensor,
    pub(crate) b_gate: &'a Tensor,
    pub(crate) a_gate: &'a Tensor,
    pub(crate) a_log: &'a Tensor,
    pub(crate) dt_bias: &'a Tensor,
    pub(crate) z_gate: &'a Tensor,
    pub(crate) norm_weight: &'a Tensor,
    pub(crate) conv_state: &'a Tensor,
    pub(crate) recurrent_state: &'a Tensor,
    pub(crate) active_slots: &'a Tensor,
    pub(crate) host_slots: Option<&'a [u32]>,
    pub(crate) tiled_v_heads: bool,
    pub(crate) sigmoid_gate: bool,
    pub(crate) rms_eps: f64,
}

pub(crate) struct LeapQuantCommitCtx<'a> {
    pub(crate) conv_state: &'a Tensor,
    pub(crate) leapquant: &'a LeapQuantGdnPool,
    pub(crate) slots: &'a Tensor,
    pub(crate) keep_rows: &'a Tensor,
}

pub(crate) struct LeapQuantFlushCtx<'a> {
    pub(crate) recurrent_state: &'a Tensor,
    pub(crate) leapquant: &'a LeapQuantGdnPool,
    pub(crate) slots: &'a Tensor,
    pub(crate) tiled_v_heads: bool,
    pub(crate) min_flush_window: usize,
}

#[cfg(feature = "v100")]
mod ffi {
    extern "C" {
        pub(super) fn mistralrs_gdn_leapquant_verify(
            mixed_qkv: *const std::ffi::c_void,
            conv_weight: *const std::ffi::c_void,
            conv_state: *const std::ffi::c_void,
            conv_x_log: *mut std::ffi::c_void,
            convolved_out: *mut std::ffi::c_void,
            b_gate: *const std::ffi::c_void,
            a_gate: *const std::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            z_gate: *const std::ffi::c_void,
            norm_weight: *const std::ffi::c_void,
            recurrent_state: *const f32,
            k_buf: *mut std::ffi::c_void,
            u_buf: *mut f32,
            g_buf: *mut f32,
            hcnt: *const i32,
            slot_indices: *const i32,
            out: *mut std::ffi::c_void,
            batch_size: i32,
            rows: i32,
            conv_dim: i32,
            conv_width: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            tiled_v_heads: i32,
            sigmoid_gate: i32,
            rms_eps: f32,
            qkv_stride_b: i64,
            qkv_stride_s: i64,
            b_stride_b: i64,
            b_stride_s: i64,
            a_stride_b: i64,
            a_stride_s: i64,
            z_stride_b: i64,
            z_stride_s: i64,
            dtype: i32,
            stream: i64,
        );

        pub(super) fn mistralrs_gdn_leapquant_decode(
            mixed_qkv: *const std::ffi::c_void,
            conv_weight: *const std::ffi::c_void,
            conv_state: *mut std::ffi::c_void,
            convolved_out: *mut std::ffi::c_void,
            b_gate: *const std::ffi::c_void,
            a_gate: *const std::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            z_gate: *const std::ffi::c_void,
            norm_weight: *const std::ffi::c_void,
            recurrent_state: *mut f32,
            k_buf: *mut std::ffi::c_void,
            u_buf: *mut f32,
            g_buf: *mut f32,
            hcnt: *mut i32,
            slot_indices: *const i32,
            out: *mut std::ffi::c_void,
            batch_size: i32,
            conv_dim: i32,
            conv_width: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            tiled_v_heads: i32,
            sigmoid_gate: i32,
            rms_eps: f32,
            qkv_stride_b: i64,
            b_stride_b: i64,
            a_stride_b: i64,
            z_stride_b: i64,
            dtype: i32,
            stream: i64,
        );

        pub(super) fn mistralrs_gdn_leapquant_commit(
            conv_state: *mut std::ffi::c_void,
            conv_x_log: *const std::ffi::c_void,
            hcnt: *mut i32,
            slot_indices: *const i32,
            keep_rows: *const i32,
            batch_size: i32,
            conv_dim: i32,
            conv_width: i32,
            dtype: i32,
            stream: i64,
        );

        pub(super) fn mistralrs_gdn_leapquant_flush(
            recurrent_state: *mut f32,
            k_buf: *const std::ffi::c_void,
            u_buf: *const f32,
            g_buf: *const f32,
            hcnt: *mut i32,
            slot_indices: *const i32,
            num_slots: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            tiled_v_heads: i32,
            min_flush_window: i32,
            stream: i64,
        );

        pub(super) fn mistralrs_gdn_leapquant_dequantize_to_f32(
            recurrent_state: *mut f32,
            k_buf: *const std::ffi::c_void,
            u_buf: *const f32,
            g_buf: *const f32,
            hcnt: *mut i32,
            slot_indices: *const i32,
            num_slots: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            tiled_v_heads: i32,
            stream: i64,
        );

        pub(super) fn mistralrs_gdn_leapquant_quantize_from_f32(
            recurrent_state: *mut f32,
            hcnt: *mut i32,
            slot_indices: *const i32,
            num_slots: i32,
            num_v_heads: i32,
            stream: i64,
        );
    }
}

#[cfg(feature = "v100")]
fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F16 => Ok(LQ_DTYPE_F16),
        DType::BF16 => Ok(LQ_DTYPE_BF16),
        other => candle_core::bail!("LeapQuant GDN expects F16 or BF16 activations, got {other:?}"),
    }
}

#[cfg(feature = "v100")]
fn raw_device_ptr(tensor: &Tensor, label: &str) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;

    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Cuda(cuda) = &*storage else {
        candle_core::bail!("LeapQuant GDN tensor {label} must live on CUDA");
    };
    let offset = layout.start_offset();
    match tensor.dtype() {
        DType::F16 => {
            let slice = cuda.as_cuda_slice::<f16>()?;
            Ok(slice.slice(offset..).device_ptr(slice.stream()).0)
        }
        DType::BF16 => {
            let slice = cuda.as_cuda_slice::<half::bf16>()?;
            Ok(slice.slice(offset..).device_ptr(slice.stream()).0)
        }
        DType::F32 => {
            let slice = cuda.as_cuda_slice::<f32>()?;
            Ok(slice.slice(offset..).device_ptr(slice.stream()).0)
        }
        DType::U32 => {
            let slice = cuda.as_cuda_slice::<u32>()?;
            Ok(slice.slice(offset..).device_ptr(slice.stream()).0)
        }
        other => candle_core::bail!("unsupported LeapQuant GDN tensor {label} dtype {other:?}"),
    }
}

#[cfg(feature = "v100")]
fn prepare_row_strided(
    tensor: &Tensor,
    batch: usize,
    rows: usize,
    width: usize,
) -> Result<(Tensor, i64, i64)> {
    let reshaped = if tensor.dims() == [batch, rows, width] {
        tensor.clone()
    } else if tensor.rank() == 4
        && tensor.dim(0)? == batch
        && tensor.dim(1)? == rows
        && tensor.dim(2)? * tensor.dim(3)? == width
    {
        let strides = tensor.stride();
        if strides[3] == 1 && strides[2] == tensor.dim(3)? {
            return Ok((tensor.clone(), strides[0] as i64, strides[1] as i64));
        }
        tensor.contiguous()?.reshape((batch, rows, width))?
    } else {
        tensor.reshape((batch, rows, width))?
    };
    let (s0, s1, s2) = {
        let strides = reshaped.stride();
        (strides[0] as i64, strides[1] as i64, strides[2])
    };
    if s2 == 1 {
        Ok((reshaped, s0, s1))
    } else {
        let contig = reshaped.contiguous()?;
        let (cs0, cs1) = {
            let cs = contig.stride();
            (cs[0] as i64, cs[1] as i64)
        };
        Ok((contig, cs0, cs1))
    }
}

#[cfg(feature = "v100")]
fn is_stream_capturing(dev: &candle_core::cuda_backend::CudaDevice) -> bool {
    dev.cuda_stream().capture_status().is_ok_and(|st| {
        st != candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    })
}

#[cfg(feature = "v100")]
fn alloc_uninit_activation(
    dev: &candle_core::cuda_backend::CudaDevice,
    shape: (usize, usize, usize),
    dtype: DType,
) -> Result<Tensor> {
    let elem_count = shape.0 * shape.1 * shape.2;
    match dtype {
        DType::F16 => {
            // Safety: kernel writes every output element on the same stream before consumption.
            let slice = unsafe { dev.alloc::<f16>(elem_count) }?;
            let storage = candle_core::CudaStorage::wrap_cuda_slice(slice, dev.clone());
            Ok(Tensor::from((candle_core::Storage::Cuda(storage), shape)))
        }
        DType::BF16 => {
            // Safety: kernel writes every output element on the same stream before consumption.
            let slice = unsafe { dev.alloc::<half::bf16>(elem_count) }?;
            let storage = candle_core::CudaStorage::wrap_cuda_slice(slice, dev.clone());
            Ok(Tensor::from((candle_core::Storage::Cuda(storage), shape)))
        }
        other => candle_core::bail!("unsupported LeapQuant activation output dtype {other:?}"),
    }
}

#[cfg(feature = "v100")]
pub(crate) fn verify_cuda(
    leapquant: &LeapQuantGdnPool,
    inputs: LeapQuantStepInputs<'_>,
) -> Result<(Tensor, Tensor)> {
    let (batch_size, rows, conv_dim) = inputs.mixed_qkv.dims3()?;
    let spec = leapquant.spec();
    if rows == 0 || rows > LEAPQUANT_MAX_VERIFY_ROWS || conv_dim != spec.conv_dim {
        candle_core::bail!(
            "LeapQuant verify got invalid shape [{batch_size}, {rows}, {conv_dim}] for spec {spec:?}"
        );
    }
    let dtype = inputs.mixed_qkv.dtype();
    let code = dtype_code(dtype)?;
    let value_dim = spec.num_v_heads * LEAPQUANT_V_DIM;
    let dev = inputs.mixed_qkv.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;

    let (qkv, qkv_sb, qkv_ss) = prepare_row_strided(inputs.mixed_qkv, batch_size, rows, conv_dim)?;
    let (b_t, b_sb, b_ss) = prepare_row_strided(inputs.b_gate, batch_size, rows, spec.num_v_heads)?;
    let (a_t, a_sb, a_ss) = prepare_row_strided(inputs.a_gate, batch_size, rows, spec.num_v_heads)?;
    let (z_t, z_sb, z_ss) = prepare_row_strided(inputs.z_gate, batch_size, rows, value_dim)?;
    let conv_w = if inputs.conv_weight.is_contiguous() && inputs.conv_weight.dtype() == dtype {
        inputs.conv_weight.clone()
    } else {
        inputs.conv_weight.to_dtype(dtype)?.contiguous()?
    };
    let norm_w = if inputs.norm_weight.is_contiguous() && inputs.norm_weight.dtype() == dtype {
        inputs.norm_weight.clone()
    } else {
        inputs.norm_weight.to_dtype(dtype)?.contiguous()?
    };
    let a_log = inputs.a_log.contiguous()?;
    let dt_bias = inputs.dt_bias.contiguous()?;
    let slots = inputs.active_slots.contiguous()?;

    let convolved_out = alloc_uninit_activation(dev, (batch_size, rows, conv_dim), dtype)?;
    let out = alloc_uninit_activation(dev, (batch_size, rows, value_dim), dtype)?;

    mistralrs_quant::v100_retain_capture_tensors([
        &qkv,
        &b_t,
        &a_t,
        &z_t,
        &conv_w,
        &norm_w,
        &a_log,
        &dt_bias,
        &slots,
        &convolved_out,
        &out,
        inputs.conv_state,
        inputs.recurrent_state,
        &leapquant.conv_x_log,
        &leapquant.k_buf,
        &leapquant.u_buf,
        &leapquant.g_buf,
        &leapquant.hcnt,
    ])?;

    let qkv_ptr = raw_device_ptr(&qkv, "mixed_qkv")? as *const std::ffi::c_void;
    let cw_ptr = raw_device_ptr(&conv_w, "conv_weight")? as *const std::ffi::c_void;
    let cs_ptr = raw_device_ptr(inputs.conv_state, "conv_state")? as *const std::ffi::c_void;
    let xlog_ptr = raw_device_ptr(&leapquant.conv_x_log, "conv_x_log")? as *mut std::ffi::c_void;
    let conv_out_ptr = raw_device_ptr(&convolved_out, "convolved_out")? as *mut std::ffi::c_void;
    let b_ptr = raw_device_ptr(&b_t, "b_gate")? as *const std::ffi::c_void;
    let a_ptr = raw_device_ptr(&a_t, "a_gate")? as *const std::ffi::c_void;
    let alog_ptr = raw_device_ptr(&a_log, "a_log")? as *const f32;
    let dt_ptr = raw_device_ptr(&dt_bias, "dt_bias")? as *const f32;
    let z_ptr = raw_device_ptr(&z_t, "z_gate")? as *const std::ffi::c_void;
    let nw_ptr = raw_device_ptr(&norm_w, "norm_weight")? as *const std::ffi::c_void;
    let rs_ptr = raw_device_ptr(inputs.recurrent_state, "recurrent_state")? as *const f32;
    let kbuf_ptr = raw_device_ptr(&leapquant.k_buf, "k_buf")? as *mut std::ffi::c_void;
    let ubuf_ptr = raw_device_ptr(&leapquant.u_buf, "u_buf")? as *mut f32;
    let gbuf_ptr = raw_device_ptr(&leapquant.g_buf, "g_buf")? as *mut f32;
    let hcnt_ptr = raw_device_ptr(&leapquant.hcnt, "hcnt")? as *const i32;
    let slots_ptr = raw_device_ptr(&slots, "active_slots")? as *const i32;
    let out_ptr = raw_device_ptr(&out, "out")? as *mut std::ffi::c_void;

    unsafe {
        ffi::mistralrs_gdn_leapquant_verify(
            qkv_ptr,
            cw_ptr,
            cs_ptr,
            xlog_ptr,
            conv_out_ptr,
            b_ptr,
            a_ptr,
            alog_ptr,
            dt_ptr,
            z_ptr,
            nw_ptr,
            rs_ptr,
            kbuf_ptr,
            ubuf_ptr,
            gbuf_ptr,
            hcnt_ptr,
            slots_ptr,
            out_ptr,
            batch_size as i32,
            rows as i32,
            spec.conv_dim as i32,
            spec.conv_width as i32,
            spec.num_k_heads as i32,
            spec.num_v_heads as i32,
            i32::from(inputs.tiled_v_heads),
            i32::from(inputs.sigmoid_gate),
            inputs.rms_eps as f32,
            qkv_sb,
            qkv_ss,
            b_sb,
            b_ss,
            a_sb,
            a_ss,
            z_sb,
            z_ss,
            code,
            stream,
        );
    }
    leapquant.set_tiled_v_heads(inputs.tiled_v_heads);

    Ok((convolved_out, out))
}

#[cfg(not(feature = "v100"))]
pub(crate) fn verify_cuda(
    _leapquant: &LeapQuantGdnPool,
    _inputs: LeapQuantStepInputs<'_>,
) -> Result<(Tensor, Tensor)> {
    candle_core::bail!("LeapQuant GDN verify requires the v100 CUDA feature")
}

#[cfg(feature = "v100")]
pub(crate) fn decode_cuda(
    leapquant: &LeapQuantGdnPool,
    inputs: LeapQuantStepInputs<'_>,
) -> Result<(Tensor, Tensor)> {
    let (batch_size, rows, conv_dim) = inputs.mixed_qkv.dims3()?;
    let spec = leapquant.spec();
    if rows != 1 || conv_dim != spec.conv_dim {
        candle_core::bail!(
            "LeapQuant decode got invalid shape [{batch_size}, {rows}, {conv_dim}] for spec {spec:?}"
        );
    }
    let dtype = inputs.mixed_qkv.dtype();
    let code = dtype_code(dtype)?;
    let value_dim = spec.num_v_heads * LEAPQUANT_V_DIM;
    let dev = inputs.mixed_qkv.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;

    let (qkv, qkv_sb, _) = prepare_row_strided(inputs.mixed_qkv, batch_size, 1, conv_dim)?;
    let (b_t, b_sb, _) = prepare_row_strided(inputs.b_gate, batch_size, 1, spec.num_v_heads)?;
    let (a_t, a_sb, _) = prepare_row_strided(inputs.a_gate, batch_size, 1, spec.num_v_heads)?;
    let (z_t, z_sb, _) = prepare_row_strided(inputs.z_gate, batch_size, 1, value_dim)?;
    let conv_w = if inputs.conv_weight.is_contiguous() && inputs.conv_weight.dtype() == dtype {
        inputs.conv_weight.clone()
    } else {
        inputs.conv_weight.to_dtype(dtype)?.contiguous()?
    };
    let norm_w = if inputs.norm_weight.is_contiguous() && inputs.norm_weight.dtype() == dtype {
        inputs.norm_weight.clone()
    } else {
        inputs.norm_weight.to_dtype(dtype)?.contiguous()?
    };
    let a_log = inputs.a_log.contiguous()?;
    let dt_bias = inputs.dt_bias.contiguous()?;
    let slots = inputs.active_slots.contiguous()?;

    let convolved_out = alloc_uninit_activation(dev, (batch_size, 1, conv_dim), dtype)?;
    let out = alloc_uninit_activation(dev, (batch_size, 1, value_dim), dtype)?;

    mistralrs_quant::v100_retain_capture_tensors([
        &qkv,
        &b_t,
        &a_t,
        &z_t,
        &conv_w,
        &norm_w,
        &a_log,
        &dt_bias,
        &slots,
        &convolved_out,
        &out,
        inputs.conv_state,
        inputs.recurrent_state,
        &leapquant.k_buf,
        &leapquant.u_buf,
        &leapquant.g_buf,
        &leapquant.hcnt,
    ])?;

    let qkv_ptr = raw_device_ptr(&qkv, "mixed_qkv")? as *const std::ffi::c_void;
    let cw_ptr = raw_device_ptr(&conv_w, "conv_weight")? as *const std::ffi::c_void;
    let cs_ptr = raw_device_ptr(inputs.conv_state, "conv_state")? as *mut std::ffi::c_void;
    let conv_out_ptr = raw_device_ptr(&convolved_out, "convolved_out")? as *mut std::ffi::c_void;
    let b_ptr = raw_device_ptr(&b_t, "b_gate")? as *const std::ffi::c_void;
    let a_ptr = raw_device_ptr(&a_t, "a_gate")? as *const std::ffi::c_void;
    let alog_ptr = raw_device_ptr(&a_log, "a_log")? as *const f32;
    let dt_ptr = raw_device_ptr(&dt_bias, "dt_bias")? as *const f32;
    let z_ptr = raw_device_ptr(&z_t, "z_gate")? as *const std::ffi::c_void;
    let nw_ptr = raw_device_ptr(&norm_w, "norm_weight")? as *const std::ffi::c_void;
    let rs_ptr = raw_device_ptr(inputs.recurrent_state, "recurrent_state")? as *mut f32;
    let kbuf_ptr = raw_device_ptr(&leapquant.k_buf, "k_buf")? as *mut std::ffi::c_void;
    let ubuf_ptr = raw_device_ptr(&leapquant.u_buf, "u_buf")? as *mut f32;
    let gbuf_ptr = raw_device_ptr(&leapquant.g_buf, "g_buf")? as *mut f32;
    let hcnt_ptr = raw_device_ptr(&leapquant.hcnt, "hcnt")? as *mut i32;
    let slots_ptr = raw_device_ptr(&slots, "active_slots")? as *const i32;
    let out_ptr = raw_device_ptr(&out, "out")? as *mut std::ffi::c_void;

    unsafe {
        ffi::mistralrs_gdn_leapquant_decode(
            qkv_ptr,
            cw_ptr,
            cs_ptr,
            conv_out_ptr,
            b_ptr,
            a_ptr,
            alog_ptr,
            dt_ptr,
            z_ptr,
            nw_ptr,
            rs_ptr,
            kbuf_ptr,
            ubuf_ptr,
            gbuf_ptr,
            hcnt_ptr,
            slots_ptr,
            out_ptr,
            batch_size as i32,
            spec.conv_dim as i32,
            spec.conv_width as i32,
            spec.num_k_heads as i32,
            spec.num_v_heads as i32,
            i32::from(inputs.tiled_v_heads),
            i32::from(inputs.sigmoid_gate),
            inputs.rms_eps as f32,
            qkv_sb,
            b_sb,
            a_sb,
            z_sb,
            code,
            stream,
        );
    }
    leapquant.set_tiled_v_heads(inputs.tiled_v_heads);
    let tracked_slots = if is_stream_capturing(dev) {
        None
    } else {
        inputs.host_slots
    };
    leapquant.record_decode_step(tracked_slots);
    Ok((convolved_out, out))
}

#[cfg(not(feature = "v100"))]
pub(crate) fn decode_cuda(
    _leapquant: &LeapQuantGdnPool,
    _inputs: LeapQuantStepInputs<'_>,
) -> Result<(Tensor, Tensor)> {
    candle_core::bail!("LeapQuant GDN decode requires the v100 CUDA feature")
}

#[cfg(feature = "v100")]
pub(crate) fn commit_cuda(ctx: LeapQuantCommitCtx<'_>) -> Result<()> {
    let batch_size = ctx.slots.elem_count();
    if batch_size == 0 {
        return Ok(());
    }
    if ctx.keep_rows.elem_count() != batch_size {
        candle_core::bail!("LeapQuant commit keep_rows length mismatch");
    }
    let spec = ctx.leapquant.spec();
    let code = dtype_code(spec.conv_dtype)?;
    let dev = ctx.conv_state.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let slots = ctx.slots.contiguous()?;
    let keep_rows = ctx.keep_rows.contiguous()?;
    mistralrs_quant::v100_retain_capture_tensors([
        ctx.conv_state,
        &ctx.leapquant.conv_x_log,
        &ctx.leapquant.hcnt,
        &slots,
        &keep_rows,
    ])?;

    let cs_ptr = raw_device_ptr(ctx.conv_state, "conv_state")? as *mut std::ffi::c_void;
    let xlog_ptr =
        raw_device_ptr(&ctx.leapquant.conv_x_log, "conv_x_log")? as *const std::ffi::c_void;
    let hcnt_ptr = raw_device_ptr(&ctx.leapquant.hcnt, "hcnt")? as *mut i32;
    let slots_ptr = raw_device_ptr(&slots, "slots")? as *const i32;
    let keep_ptr = raw_device_ptr(&keep_rows, "keep_rows")? as *const i32;

    unsafe {
        ffi::mistralrs_gdn_leapquant_commit(
            cs_ptr,
            xlog_ptr,
            hcnt_ptr,
            slots_ptr,
            keep_ptr,
            batch_size as i32,
            spec.conv_dim as i32,
            spec.conv_width as i32,
            code,
            stream,
        );
    }
    Ok(())
}

#[cfg(not(feature = "v100"))]
pub(crate) fn commit_cuda(_ctx: LeapQuantCommitCtx<'_>) -> Result<()> {
    candle_core::bail!("LeapQuant GDN commit requires the v100 CUDA feature")
}

#[cfg(feature = "v100")]
pub(crate) fn flush_cuda(ctx: LeapQuantFlushCtx<'_>) -> Result<()> {
    let num_slots = ctx.slots.elem_count();
    if num_slots == 0 {
        return Ok(());
    }
    let spec = ctx.leapquant.spec();
    let dev = ctx.recurrent_state.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let slots = ctx.slots.contiguous()?;
    mistralrs_quant::v100_retain_capture_tensors([
        ctx.recurrent_state,
        &ctx.leapquant.k_buf,
        &ctx.leapquant.u_buf,
        &ctx.leapquant.g_buf,
        &ctx.leapquant.hcnt,
        &slots,
    ])?;

    let rs_ptr = raw_device_ptr(ctx.recurrent_state, "recurrent_state")? as *mut f32;
    let kbuf_ptr = raw_device_ptr(&ctx.leapquant.k_buf, "k_buf")? as *const std::ffi::c_void;
    let ubuf_ptr = raw_device_ptr(&ctx.leapquant.u_buf, "u_buf")? as *const f32;
    let gbuf_ptr = raw_device_ptr(&ctx.leapquant.g_buf, "g_buf")? as *const f32;
    let hcnt_ptr = raw_device_ptr(&ctx.leapquant.hcnt, "hcnt")? as *mut i32;
    let slots_ptr = raw_device_ptr(&slots, "slots")? as *const i32;

    unsafe {
        ffi::mistralrs_gdn_leapquant_flush(
            rs_ptr,
            kbuf_ptr,
            ubuf_ptr,
            gbuf_ptr,
            hcnt_ptr,
            slots_ptr,
            num_slots as i32,
            spec.num_k_heads as i32,
            spec.num_v_heads as i32,
            i32::from(ctx.tiled_v_heads),
            ctx.min_flush_window as i32,
            stream,
        );
    }
    Ok(())
}

#[cfg(not(feature = "v100"))]
pub(crate) fn flush_cuda(_ctx: LeapQuantFlushCtx<'_>) -> Result<()> {
    Ok(())
}

#[cfg(feature = "v100")]
pub(crate) fn dequantize_to_f32_cuda(
    recurrent_state: &Tensor,
    leapquant: &LeapQuantGdnPool,
    slots: &Tensor,
    host_slots: Option<&[u32]>,
    tiled_v_heads: bool,
) -> Result<()> {
    let num_slots = slots.elem_count();
    if num_slots == 0 {
        return Ok(());
    }
    let spec = leapquant.spec();
    let dev = recurrent_state.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let slots_contig = slots.contiguous()?;
    mistralrs_quant::v100_retain_capture_tensors([
        recurrent_state,
        &leapquant.k_buf,
        &leapquant.u_buf,
        &leapquant.g_buf,
        &leapquant.hcnt,
        &slots_contig,
    ])?;

    let rs_ptr = raw_device_ptr(recurrent_state, "recurrent_state")? as *mut f32;
    let kbuf_ptr = raw_device_ptr(&leapquant.k_buf, "k_buf")? as *const std::ffi::c_void;
    let ubuf_ptr = raw_device_ptr(&leapquant.u_buf, "u_buf")? as *const f32;
    let gbuf_ptr = raw_device_ptr(&leapquant.g_buf, "g_buf")? as *const f32;
    let hcnt_ptr = raw_device_ptr(&leapquant.hcnt, "hcnt")? as *mut i32;
    let slots_ptr = raw_device_ptr(&slots_contig, "slots")? as *const i32;

    unsafe {
        ffi::mistralrs_gdn_leapquant_dequantize_to_f32(
            rs_ptr,
            kbuf_ptr,
            ubuf_ptr,
            gbuf_ptr,
            hcnt_ptr,
            slots_ptr,
            num_slots as i32,
            spec.num_k_heads as i32,
            spec.num_v_heads as i32,
            i32::from(tiled_v_heads),
            stream,
        );
    }
    if let Some(host_slots) = host_slots {
        leapquant.mark_all_clean_zero(host_slots);
    }
    Ok(())
}

#[cfg(not(feature = "v100"))]
pub(crate) fn dequantize_to_f32_cuda(
    _recurrent_state: &Tensor,
    _leapquant: &LeapQuantGdnPool,
    _slots: &Tensor,
    _host_slots: Option<&[u32]>,
    _tiled_v_heads: bool,
) -> Result<()> {
    candle_core::bail!("LeapQuant GDN dequantize requires the v100 CUDA feature")
}

#[cfg(feature = "v100")]
pub(crate) fn quantize_from_f32_cuda(
    recurrent_state: &Tensor,
    leapquant: &LeapQuantGdnPool,
    slots: &Tensor,
    host_slots: Option<&[u32]>,
) -> Result<()> {
    let num_slots = slots.elem_count();
    if num_slots == 0 {
        return Ok(());
    }
    let spec = leapquant.spec();
    let dev = recurrent_state.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let slots_contig = slots.contiguous()?;
    mistralrs_quant::v100_retain_capture_tensors([
        recurrent_state,
        &leapquant.hcnt,
        &slots_contig,
    ])?;

    let rs_ptr = raw_device_ptr(recurrent_state, "recurrent_state")? as *mut f32;
    let hcnt_ptr = raw_device_ptr(&leapquant.hcnt, "hcnt")? as *mut i32;
    let slots_ptr = raw_device_ptr(&slots_contig, "slots")? as *const i32;

    unsafe {
        ffi::mistralrs_gdn_leapquant_quantize_from_f32(
            rs_ptr,
            hcnt_ptr,
            slots_ptr,
            num_slots as i32,
            spec.num_v_heads as i32,
            stream,
        );
    }
    if let Some(host_slots) = host_slots {
        leapquant.mark_all_clean_zero(host_slots);
    }
    Ok(())
}

#[cfg(not(feature = "v100"))]
pub(crate) fn quantize_from_f32_cuda(
    _recurrent_state: &Tensor,
    _leapquant: &LeapQuantGdnPool,
    _slots: &Tensor,
    _host_slots: Option<&[u32]>,
) -> Result<()> {
    candle_core::bail!("LeapQuant GDN quantize requires the v100 CUDA feature")
}

// Pure Rust bit-magic and LeapQuant CPU reference matching leapquant_common.cuh and gdn_leapquant.cu.

#[inline]
pub(crate) fn cuda_byte_perm(x: u32, y: u32, s: u32) -> u32 {
    let bytes = [
        (x & 0xFF) as u8,
        ((x >> 8) & 0xFF) as u8,
        ((x >> 16) & 0xFF) as u8,
        ((x >> 24) & 0xFF) as u8,
        (y & 0xFF) as u8,
        ((y >> 8) & 0xFF) as u8,
        ((y >> 16) & 0xFF) as u8,
        ((y >> 24) & 0xFF) as u8,
    ];
    let b0 = bytes[(s & 0x7) as usize] as u32;
    let b1 = bytes[((s >> 4) & 0x7) as usize] as u32;
    let b2 = bytes[((s >> 8) & 0x7) as usize] as u32;
    let b3 = bytes[((s >> 12) & 0x7) as usize] as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

#[inline]
pub(crate) fn leapquant_i8x4_to_half2x2_bits(packed_i8x4: u32) -> [f16; 4] {
    let wa = packed_i8x4 ^ LQ_MAGIC_XOR;
    let raw_lo = cuda_byte_perm(wa, LQ_H2_EXP, 0x4140);
    let raw_hi = cuda_byte_perm(wa, LQ_H2_EXP, 0x4342);
    let bias = f16::from_f32(LQ_H2_BIAS);
    let h0 = f16::from_bits((raw_lo & 0xFFFF) as u16);
    let h1 = f16::from_bits((raw_lo >> 16) as u16);
    let h2 = f16::from_bits((raw_hi & 0xFFFF) as u16);
    let h3 = f16::from_bits((raw_hi >> 16) as u16);
    [
        f16::from_f32(h0.to_f32() - bias.to_f32()),
        f16::from_f32(h1.to_f32() - bias.to_f32()),
        f16::from_f32(h2.to_f32() - bias.to_f32()),
        f16::from_f32(h3.to_f32() - bias.to_f32()),
    ]
}

#[inline]
pub(crate) fn leapquant_xored_byte_to_f32_bits(xored_i8x4: u32, byte_idx: usize) -> f32 {
    let raw = cuda_byte_perm(xored_i8x4, LQ_F32_EXP, 0x7650 + (byte_idx as u32));
    f32::from_bits(raw) - LQ_F32_BIAS
}

#[inline]
pub(crate) fn leapquant_f32x4_to_i8x4_bits(x0: f32, x1: f32, x2: f32, x3: f32) -> u32 {
    let c0 = x0.clamp(-LQ_QMAX, LQ_QMAX) + LQ_RNE_MAGIC;
    let c1 = x1.clamp(-LQ_QMAX, LQ_QMAX) + LQ_RNE_MAGIC;
    let c2 = x2.clamp(-LQ_QMAX, LQ_QMAX) + LQ_RNE_MAGIC;
    let c3 = x3.clamp(-LQ_QMAX, LQ_QMAX) + LQ_RNE_MAGIC;
    let p01 = cuda_byte_perm(c0.to_bits(), c1.to_bits(), 0x0040);
    let p23 = cuda_byte_perm(c2.to_bits(), c3.to_bits(), 0x0040);
    cuda_byte_perm(p01, p23, 0x5410)
}

#[inline]
pub(crate) fn leapquant_q0_elem_cpu(v: usize, r: usize) -> f32 {
    let mut x = ((v * 4 + r) as u32)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(0x7F4A_7C15);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    ((x >> 8) as i32 as f32) * (1.0 / 8_388_608.0) - 1.0
}

fn mgs_orthonormalize_4x128(mat: &mut [[f32; LEAPQUANT_K_DIM]; LEAPQUANT_RANK]) {
    for r in 0..LEAPQUANT_RANK {
        for j in 0..r {
            let dot: f32 = (0..LEAPQUANT_K_DIM).map(|i| mat[j][i] * mat[r][i]).sum();
            for i in 0..LEAPQUANT_K_DIM {
                mat[r][i] -= dot * mat[j][i];
            }
        }
        let n2: f32 = (0..LEAPQUANT_K_DIM).map(|i| mat[r][i] * mat[r][i]).sum();
        let inv_n = 1.0 / (n2 + LQ_MGS_EPS).sqrt();
        for i in 0..LEAPQUANT_K_DIM {
            mat[r][i] *= inv_n;
        }
    }
}

pub(crate) fn quantize_head_value_major_cpu(
    state_vk: &[f32],
    packed_out: &mut [u8; LEAPQUANT_HEAD_BYTES],
) {
    assert_eq!(state_vk.len(), LEAPQUANT_V_DIM * LEAPQUANT_K_DIM);
    packed_out.fill(0);

    let mut q_mat = [[0.0f32; LEAPQUANT_V_DIM]; LEAPQUANT_RANK];
    let mut u_mat = [[0.0f32; LEAPQUANT_K_DIM]; LEAPQUANT_RANK];
    for v in 0..LEAPQUANT_V_DIM {
        for r in 0..LEAPQUANT_RANK {
            q_mat[r][v] = leapquant_q0_elem_cpu(v, r);
        }
    }
    mgs_orthonormalize_4x128(&mut q_mat);

    for _ in 0..LEAPQUANT_ITERS {
        for r in 0..LEAPQUANT_RANK {
            for k in 0..LEAPQUANT_K_DIM {
                let mut sum = 0.0f32;
                for v in 0..LEAPQUANT_V_DIM {
                    sum += state_vk[v * LEAPQUANT_K_DIM + k] * q_mat[r][v];
                }
                u_mat[r][k] = sum;
            }
        }
        mgs_orthonormalize_4x128(&mut u_mat);

        for r in 0..LEAPQUANT_RANK {
            for v in 0..LEAPQUANT_V_DIM {
                let row = &state_vk[v * LEAPQUANT_K_DIM..(v + 1) * LEAPQUANT_K_DIM];
                let mut sum = 0.0f32;
                for k in 0..LEAPQUANT_K_DIM {
                    sum += row[k] * u_mat[r][k];
                }
                q_mat[r][v] = sum;
            }
        }
        mgs_orthonormalize_4x128(&mut q_mat);
    }

    for r in 0..LEAPQUANT_RANK {
        for k in 0..LEAPQUANT_K_DIM {
            let mut sum = 0.0f32;
            for v in 0..LEAPQUANT_V_DIM {
                sum += state_vk[v * LEAPQUANT_K_DIM + k] * q_mat[r][v];
            }
            u_mat[r][k] = sum;
        }
    }

    for r in 0..LEAPQUANT_RANK {
        let base_r = LEAPQUANT_UQ_OFFSET_BYTES + r * 256 * 2;
        for k in 0..LEAPQUANT_K_DIM {
            let uh = f16::from_f32(u_mat[r][k]);
            u_mat[r][k] = uh.to_f32();
            packed_out[base_r + k * 2..base_r + k * 2 + 2].copy_from_slice(&uh.to_le_bytes());
        }
        for v in 0..LEAPQUANT_V_DIM {
            let qh = f16::from_f32(q_mat[r][v]);
            q_mat[r][v] = qh.to_f32();
            let off = base_r + (LEAPQUANT_K_DIM + v) * 2;
            packed_out[off..off + 2].copy_from_slice(&qh.to_le_bytes());
        }
    }

    let mut residual = vec![0.0f32; LEAPQUANT_V_DIM * LEAPQUANT_K_DIM];
    for v in 0..LEAPQUANT_V_DIM {
        for k in 0..LEAPQUANT_K_DIM {
            let comp = q_mat[0][v] * u_mat[0][k]
                + q_mat[1][v] * u_mat[1][k]
                + q_mat[2][v] * u_mat[2][k]
                + q_mat[3][v] * u_mat[3][k];
            residual[v * LEAPQUANT_K_DIM + k] = state_vk[v * LEAPQUANT_K_DIM + k] - comp;
        }
    }

    let mut inv_sk = [0.0f32; LEAPQUANT_K_DIM];
    for k in 0..LEAPQUANT_K_DIM {
        let mut cmax = 0.0f32;
        for v in 0..LEAPQUANT_V_DIM {
            cmax = cmax.max(residual[v * LEAPQUANT_K_DIM + k].abs());
        }
        let sk = if cmax > 0.0 {
            (cmax + LQ_EPS).sqrt()
        } else {
            0.0
        };
        inv_sk[k] = if cmax > 0.0 {
            1.0 / (cmax + LQ_EPS).sqrt()
        } else {
            0.0
        };
        let off = LEAPQUANT_SK_OFFSET_BYTES + k * 4;
        packed_out[off..off + 4].copy_from_slice(&sk.to_le_bytes());
    }

    for v in 0..LEAPQUANT_V_DIM {
        let row = &mut residual[v * LEAPQUANT_K_DIM..(v + 1) * LEAPQUANT_K_DIM];
        let mut rmax = 0.0f32;
        for k in 0..LEAPQUANT_K_DIM {
            row[k] *= inv_sk[k];
            rmax = rmax.max(row[k].abs());
        }
        let sv = if rmax > LQ_EPS {
            rmax * LQ_INV_QMAX
        } else {
            0.0
        };
        let inv_sv = if rmax > LQ_EPS { LQ_QMAX / rmax } else { 0.0 };
        let sv_off = LEAPQUANT_SV_OFFSET_BYTES + v * 4;
        packed_out[sv_off..sv_off + 4].copy_from_slice(&sv.to_le_bytes());

        for k4 in (0..LEAPQUANT_K_DIM).step_by(4) {
            let word = leapquant_f32x4_to_i8x4_bits(
                row[k4] * inv_sv,
                row[k4 + 1] * inv_sv,
                row[k4 + 2] * inv_sv,
                row[k4 + 3] * inv_sv,
            );
            let sq_off = v * LEAPQUANT_K_DIM + k4;
            packed_out[sq_off..sq_off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

pub(crate) fn dequantize_head_value_major_cpu(
    packed: &[u8; LEAPQUANT_HEAD_BYTES],
    out_vk: &mut [f32],
) {
    assert_eq!(out_vk.len(), LEAPQUANT_V_DIM * LEAPQUANT_K_DIM);

    let mut sk = [0.0f32; LEAPQUANT_K_DIM];
    let mut sv = [0.0f32; LEAPQUANT_V_DIM];
    let mut u_mat = [[0.0f32; LEAPQUANT_K_DIM]; LEAPQUANT_RANK];
    let mut q_mat = [[0.0f32; LEAPQUANT_V_DIM]; LEAPQUANT_RANK];

    for k in 0..LEAPQUANT_K_DIM {
        let off = LEAPQUANT_SK_OFFSET_BYTES + k * 4;
        sk[k] = f32::from_le_bytes(packed[off..off + 4].try_into().unwrap());
    }
    for v in 0..LEAPQUANT_V_DIM {
        let off = LEAPQUANT_SV_OFFSET_BYTES + v * 4;
        sv[v] = f32::from_le_bytes(packed[off..off + 4].try_into().unwrap());
    }
    for r in 0..LEAPQUANT_RANK {
        let base_r = LEAPQUANT_UQ_OFFSET_BYTES + r * 256 * 2;
        for k in 0..LEAPQUANT_K_DIM {
            let off = base_r + k * 2;
            u_mat[r][k] = f16::from_le_bytes(packed[off..off + 2].try_into().unwrap()).to_f32();
        }
        for v in 0..LEAPQUANT_V_DIM {
            let off = base_r + (LEAPQUANT_K_DIM + v) * 2;
            q_mat[r][v] = f16::from_le_bytes(packed[off..off + 2].try_into().unwrap()).to_f32();
        }
    }

    for v in 0..LEAPQUANT_V_DIM {
        let sv_v = sv[v];
        for k4 in (0..LEAPQUANT_K_DIM).step_by(4) {
            let sq_off = v * LEAPQUANT_K_DIM + k4;
            let raw_word = u32::from_le_bytes(packed[sq_off..sq_off + 4].try_into().unwrap());
            let xored = raw_word ^ LQ_MAGIC_XOR;
            for b in 0..4 {
                let k = k4 + b;
                let sq = leapquant_xored_byte_to_f32_bits(xored, b);
                let comp = q_mat[0][v] * u_mat[0][k]
                    + q_mat[1][v] * u_mat[1][k]
                    + q_mat[2][v] * u_mat[2][k]
                    + q_mat[3][v] * u_mat[3][k];
                out_vk[v * LEAPQUANT_K_DIM + k] = comp + sv_v * sq * sk[k];
            }
        }
    }
}

pub(crate) fn quantize_from_key_major_f32_in_place_cpu(head_f32: &mut [f32]) {
    assert_eq!(head_f32.len(), LEAPQUANT_FULL_HEAD_F32_ELEMS);
    let mut vk = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
    for k in 0..LEAPQUANT_K_DIM {
        for v in 0..LEAPQUANT_V_DIM {
            vk[v * LEAPQUANT_K_DIM + k] = head_f32[k * LEAPQUANT_V_DIM + v];
        }
    }
    let mut packed = [0u8; LEAPQUANT_HEAD_BYTES];
    quantize_head_value_major_cpu(&vk, &mut packed);
    for (idx, chunk) in packed.chunks_exact(4).enumerate() {
        head_f32[idx] = f32::from_le_bytes(chunk.try_into().unwrap());
    }
}

pub(crate) fn dequantize_to_key_major_f32_in_place_cpu(
    head_f32: &mut [f32],
    ring_k: &[[f16; LEAPQUANT_K_DIM]],
    ring_u: &[[f32; LEAPQUANT_V_DIM]],
    ring_g: &[f32],
) {
    assert_eq!(head_f32.len(), LEAPQUANT_FULL_HEAD_F32_ELEMS);
    assert_eq!(ring_k.len(), ring_u.len());
    assert_eq!(ring_k.len(), ring_g.len());

    let mut packed = [0u8; LEAPQUANT_HEAD_BYTES];
    for idx in 0..LEAPQUANT_HEAD_F32_ELEMS {
        packed[idx * 4..idx * 4 + 4].copy_from_slice(&head_f32[idx].to_le_bytes());
    }
    let mut vk = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
    dequantize_head_value_major_cpu(&packed, &mut vk);

    let h = ring_g.len();
    if h > 0 {
        let mut ring_decay = vec![0.0f32; h];
        let mut suffix = 0.0f32;
        for j in (0..h).rev() {
            ring_decay[j] = suffix.exp();
            suffix += ring_g[j];
        }
        let base_decay = suffix.exp();
        for val in &mut vk {
            *val *= base_decay;
        }
        for j in 0..h {
            let dec = ring_decay[j];
            for v in 0..LEAPQUANT_V_DIM {
                let uj = dec * ring_u[j][v];
                let row = &mut vk[v * LEAPQUANT_K_DIM..(v + 1) * LEAPQUANT_K_DIM];
                for k in 0..LEAPQUANT_K_DIM {
                    row[k] += uj * ring_k[j][k].to_f32();
                }
            }
        }
    }

    for k in 0..LEAPQUANT_K_DIM {
        for v in 0..LEAPQUANT_V_DIM {
            head_f32[k * LEAPQUANT_V_DIM + v] = vk[v * LEAPQUANT_K_DIM + k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
        RecurrentStateSpec,
    };

    const TEST_HK: usize = 4;
    const TEST_HV: usize = 12;
    const TEST_CONV_WIDTH: usize = 4;
    const TEST_KEY_DIM: usize = TEST_HK * LEAPQUANT_K_DIM;
    const TEST_VALUE_DIM: usize = TEST_HV * LEAPQUANT_V_DIM;
    const TEST_CONV_DIM: usize = 2 * TEST_KEY_DIM + TEST_VALUE_DIM;
    const TEST_RMS_EPS: f64 = 1.0e-6;

    #[inline]
    fn silu_f64(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    #[inline]
    fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    #[inline]
    fn softplus_f64(x: f64) -> f64 {
        if x > LQ_SOFTPLUS_THRESHOLD as f64 {
            x
        } else if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        }
    }

    #[inline]
    fn silu_f32(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[inline]
    fn sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[inline]
    fn softplus_f32(x: f32) -> f32 {
        if x > LQ_SOFTPLUS_THRESHOLD {
            x
        } else if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        }
    }

    struct DetRng(u64);

    impl DetRng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }

        fn next_u32(&mut self) -> u32 {
            let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.0 = z;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 32) as u32
        }

        fn uniform_sym(&mut self, scale: f32) -> f32 {
            let u = (self.next_u32() as f64) / (u32::MAX as f64);
            ((2.0 * u - 1.0) as f32) * scale
        }
    }

    struct GdnTestWeights {
        conv_weight: Vec<f16>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_weight: Vec<f16>,
    }

    impl GdnTestWeights {
        fn sample(rng: &mut DetRng) -> Self {
            let conv_weight = (0..TEST_CONV_DIM * TEST_CONV_WIDTH)
                .map(|_| f16::from_f32(rng.uniform_sym(0.35)))
                .collect();
            let a_log = (0..TEST_HV).map(|hv| -1.8 + 0.12 * (hv as f32)).collect();
            let dt_bias = (0..TEST_HV).map(|_| rng.uniform_sym(0.25)).collect();
            let norm_weight = (0..LEAPQUANT_V_DIM)
                .map(|_| f16::from_f32(1.0 + rng.uniform_sym(0.2)))
                .collect();
            Self {
                conv_weight,
                a_log,
                dt_bias,
                norm_weight,
            }
        }
    }

    struct GdnTokenInputs {
        mixed_qkv: Vec<f16>,
        b_gate: Vec<f16>,
        a_gate: Vec<f16>,
        z_gate: Vec<f16>,
    }

    impl GdnTokenInputs {
        fn sample(rows: usize, rng: &mut DetRng) -> Self {
            let mixed_qkv = (0..rows * TEST_CONV_DIM)
                .map(|_| f16::from_f32(rng.uniform_sym(0.9)))
                .collect();
            let b_gate = (0..rows * TEST_HV)
                .map(|_| f16::from_f32(rng.uniform_sym(1.2)))
                .collect();
            let a_gate = (0..rows * TEST_HV)
                .map(|_| f16::from_f32(-1.5 + rng.uniform_sym(0.8)))
                .collect();
            let z_gate = (0..rows * TEST_VALUE_DIM)
                .map(|_| f16::from_f32(rng.uniform_sym(1.1)))
                .collect();
            Self {
                mixed_qkv,
                b_gate,
                a_gate,
                z_gate,
            }
        }
    }

    struct Fp64GdnReference {
        conv_state: Vec<f64>,
        state: Vec<f64>,
    }

    impl Fp64GdnReference {
        fn new() -> Self {
            Self {
                conv_state: vec![0.0; TEST_CONV_DIM * TEST_CONV_WIDTH],
                state: vec![0.0; TEST_HV * LEAPQUANT_V_DIM * LEAPQUANT_K_DIM],
            }
        }

        fn step_accepted(
            &mut self,
            weights: &GdnTestWeights,
            inputs: &GdnTokenInputs,
            rows: usize,
        ) -> Vec<f64> {
            let mut outputs = vec![0.0f64; rows * TEST_VALUE_DIM];
            for t in 0..rows {
                let mut convolved = vec![0.0f64; TEST_CONV_DIM];
                for ch in 0..TEST_CONV_DIM {
                    let cs = &mut self.conv_state[ch * TEST_CONV_WIDTH..(ch + 1) * TEST_CONV_WIDTH];
                    let x_t = inputs.mixed_qkv[t * TEST_CONV_DIM + ch].to_f32() as f64;
                    let mut acc = 0.0f64;
                    for i in 0..(TEST_CONV_WIDTH - 1) {
                        cs[i] = cs[i + 1];
                        acc +=
                            cs[i] * (weights.conv_weight[ch * TEST_CONV_WIDTH + i].to_f32() as f64);
                    }
                    cs[TEST_CONV_WIDTH - 1] = x_t;
                    acc += x_t
                        * (weights.conv_weight[ch * TEST_CONV_WIDTH + TEST_CONV_WIDTH - 1].to_f32()
                            as f64);
                    convolved[ch] = f16::from_f32(silu_f64(acc) as f32).to_f32() as f64;
                }

                let mut q_hat = [[0.0f64; LEAPQUANT_K_DIM]; TEST_HK];
                let mut k_hat = [[0.0f64; LEAPQUANT_K_DIM]; TEST_HK];
                for hk in 0..TEST_HK {
                    let q_slice = &convolved[hk * LEAPQUANT_K_DIM..(hk + 1) * LEAPQUANT_K_DIM];
                    let k_slice = &convolved[TEST_KEY_DIM + hk * LEAPQUANT_K_DIM
                        ..TEST_KEY_DIM + (hk + 1) * LEAPQUANT_K_DIM];
                    let q_sq: f64 = q_slice.iter().map(|v| v * v).sum();
                    let k_sq: f64 = k_slice.iter().map(|v| v * v).sum();
                    let q_mul = 1.0 / (q_sq + (LQ_L2_EPS as f64)).sqrt() / (128.0f64).sqrt();
                    let k_mul = 1.0 / (k_sq + (LQ_L2_EPS as f64)).sqrt();
                    for d in 0..LEAPQUANT_K_DIM {
                        q_hat[hk][d] = q_slice[d] * q_mul;
                        k_hat[hk][d] = k_slice[d] * k_mul;
                    }
                }

                for hv in 0..TEST_HV {
                    let hk = hv / (TEST_HV / TEST_HK);
                    let a_val =
                        (inputs.a_gate[t * TEST_HV + hv].to_f32() + weights.dt_bias[hv]) as f64;
                    let g = -(weights.a_log[hv] as f64).exp() * softplus_f64(a_val);
                    let alpha = g.exp();
                    let beta = sigmoid_f64(inputs.b_gate[t * TEST_HV + hv].to_f32() as f64);
                    let s_hv = &mut self.state[hv * LEAPQUANT_V_DIM * LEAPQUANT_K_DIM
                        ..(hv + 1) * LEAPQUANT_V_DIM * LEAPQUANT_K_DIM];

                    let mut o = [0.0f64; LEAPQUANT_V_DIM];
                    for v in 0..LEAPQUANT_V_DIM {
                        let s_row = &mut s_hv[v * LEAPQUANT_K_DIM..(v + 1) * LEAPQUANT_K_DIM];
                        let mut m_v = 0.0f64;
                        for k in 0..LEAPQUANT_K_DIM {
                            s_row[k] *= alpha;
                            m_v += s_row[k] * k_hat[hk][k];
                        }
                        let v_conv = convolved[2 * TEST_KEY_DIM + hv * LEAPQUANT_V_DIM + v];
                        let u_v = beta * (v_conv - m_v);
                        let mut o_v = 0.0f64;
                        for k in 0..LEAPQUANT_K_DIM {
                            s_row[k] += u_v * k_hat[hk][k];
                            o_v += s_row[k] * q_hat[hk][k];
                        }
                        o[v] = o_v;
                    }

                    let mean_sq: f64 =
                        o.iter().map(|v| v * v).sum::<f64>() / (LEAPQUANT_V_DIM as f64);
                    let inv_rms = 1.0 / (mean_sq + TEST_RMS_EPS).sqrt();
                    for v in 0..LEAPQUANT_V_DIM {
                        let z_val = inputs.z_gate[t * TEST_VALUE_DIM + hv * LEAPQUANT_V_DIM + v]
                            .to_f32() as f64;
                        let w_val = weights.norm_weight[v].to_f32() as f64;
                        outputs[t * TEST_VALUE_DIM + hv * LEAPQUANT_V_DIM + v] =
                            o[v] * inv_rms * w_val * silu_f64(z_val);
                    }
                }
            }
            outputs
        }
    }

    struct CpuLeapQuantSpecSim {
        conv_state: Vec<f16>,
        conv_x_log: Vec<f16>,
        packed_s0: Vec<[u8; LEAPQUANT_HEAD_BYTES]>,
        k_buf: Vec<[[f16; LEAPQUANT_K_DIM]; LEAPQUANT_RING_CAP]>,
        u_buf: Vec<[[f32; LEAPQUANT_V_DIM]; LEAPQUANT_RING_CAP]>,
        g_buf: Vec<[f32; LEAPQUANT_RING_CAP]>,
        hcnt: usize,
    }

    impl CpuLeapQuantSpecSim {
        fn new() -> Self {
            Self {
                conv_state: vec![f16::ZERO; TEST_CONV_DIM * TEST_CONV_WIDTH],
                conv_x_log: vec![f16::ZERO; LEAPQUANT_MAX_VERIFY_ROWS * TEST_CONV_DIM],
                packed_s0: vec![[0u8; LEAPQUANT_HEAD_BYTES]; TEST_HV],
                k_buf: vec![[[f16::ZERO; LEAPQUANT_K_DIM]; LEAPQUANT_RING_CAP]; TEST_HK],
                u_buf: vec![[[0.0f32; LEAPQUANT_V_DIM]; LEAPQUANT_RING_CAP]; TEST_HV],
                g_buf: vec![[0.0f32; LEAPQUANT_RING_CAP]; TEST_HV],
                hcnt: 0,
            }
        }

        fn verify(
            &mut self,
            weights: &GdnTestWeights,
            inputs: &GdnTokenInputs,
            rows: usize,
        ) -> Vec<f16> {
            assert!(rows <= LEAPQUANT_MAX_VERIFY_ROWS);
            assert!(self.hcnt + rows <= LEAPQUANT_RING_CAP);
            let h = self.hcnt;

            let mut convolved = vec![f16::ZERO; rows * TEST_CONV_DIM];
            for ch in 0..TEST_CONV_DIM {
                let mut taps = [0.0f32; TEST_CONV_WIDTH];
                let mut w = [0.0f32; TEST_CONV_WIDTH];
                for i in 0..TEST_CONV_WIDTH {
                    taps[i] = self.conv_state[ch * TEST_CONV_WIDTH + i].to_f32();
                    w[i] = weights.conv_weight[ch * TEST_CONV_WIDTH + i].to_f32();
                }
                for t in 0..rows {
                    let x_raw = inputs.mixed_qkv[t * TEST_CONV_DIM + ch];
                    self.conv_x_log[t * TEST_CONV_DIM + ch] = x_raw;
                    for i in 0..(TEST_CONV_WIDTH - 1) {
                        taps[i] = taps[i + 1];
                    }
                    taps[TEST_CONV_WIDTH - 1] = x_raw.to_f32();
                    let acc: f32 = (0..TEST_CONV_WIDTH).map(|i| taps[i] * w[i]).sum();
                    convolved[t * TEST_CONV_DIM + ch] = f16::from_f32(silu_f32(acc));
                }
            }

            let mut q_hat = vec![[[0.0f32; LEAPQUANT_K_DIM]; TEST_HK]; rows];
            let mut k_hat = vec![[[0.0f32; LEAPQUANT_K_DIM]; TEST_HK]; rows];
            for t in 0..rows {
                let row = &convolved[t * TEST_CONV_DIM..(t + 1) * TEST_CONV_DIM];
                for hk in 0..TEST_HK {
                    let q_sq: f32 = (0..LEAPQUANT_K_DIM)
                        .map(|d| {
                            let q = row[hk * LEAPQUANT_K_DIM + d].to_f32();
                            q * q
                        })
                        .sum();
                    let k_sq: f32 = (0..LEAPQUANT_K_DIM)
                        .map(|d| {
                            let k = row[TEST_KEY_DIM + hk * LEAPQUANT_K_DIM + d].to_f32();
                            k * k
                        })
                        .sum();
                    let q_mul = (1.0 / (q_sq + LQ_L2_EPS).sqrt()) * LQ_INV_SQRT_K;
                    let k_mul = 1.0 / (k_sq + LQ_L2_EPS).sqrt();
                    for d in 0..LEAPQUANT_K_DIM {
                        q_hat[t][hk][d] = row[hk * LEAPQUANT_K_DIM + d].to_f32() * q_mul;
                        let kh = f16::from_f32(
                            row[TEST_KEY_DIM + hk * LEAPQUANT_K_DIM + d].to_f32() * k_mul,
                        );
                        self.k_buf[hk][h + t][d] = kh;
                        k_hat[t][hk][d] = kh.to_f32();
                    }
                }
            }

            let mut out = vec![f16::ZERO; rows * TEST_VALUE_DIM];
            for hv in 0..TEST_HV {
                let hk = hv / (TEST_HV / TEST_HK);
                let mut s0 = vec![0.0f32; LEAPQUANT_V_DIM * LEAPQUANT_K_DIM];
                dequantize_head_value_major_cpu(&self.packed_s0[hv], &mut s0);

                for t in 0..rows {
                    let a_val = inputs.a_gate[t * TEST_HV + hv].to_f32() + weights.dt_bias[hv];
                    let g_val = -weights.a_log[hv].exp() * softplus_f32(a_val);
                    let beta = sigmoid_f32(inputs.b_gate[t * TEST_HV + hv].to_f32());
                    self.g_buf[hv][h + t] = g_val;

                    let total_g: f32 = self.g_buf[hv][..=h + t].iter().sum();
                    let base_decay = total_g.exp();

                    let mut o_vec = [0.0f32; LEAPQUANT_V_DIM];
                    let mut c_ring = vec![0.0f32; h + t];
                    let mut d_ring = vec![0.0f32; h + t];
                    for j in 0..(h + t) {
                        let seg_g: f32 = self.g_buf[hv][j + 1..=h + t].iter().sum();
                        let dec = seg_g.exp();
                        let dot_kk: f32 = (0..LEAPQUANT_K_DIM)
                            .map(|d| self.k_buf[hk][j][d].to_f32() * k_hat[t][hk][d])
                            .sum();
                        let dot_kq: f32 = (0..LEAPQUANT_K_DIM)
                            .map(|d| self.k_buf[hk][j][d].to_f32() * q_hat[t][hk][d])
                            .sum();
                        c_ring[j] = dec * dot_kk;
                        d_ring[j] = dec * dot_kq;
                    }
                    let dot_self_kq: f32 = (0..LEAPQUANT_K_DIM)
                        .map(|d| k_hat[t][hk][d] * q_hat[t][hk][d])
                        .sum();

                    for v in 0..LEAPQUANT_V_DIM {
                        let s0_row = &s0[v * LEAPQUANT_K_DIM..(v + 1) * LEAPQUANT_K_DIM];
                        let s0_k: f32 = (0..LEAPQUANT_K_DIM)
                            .map(|d| s0_row[d] * k_hat[t][hk][d])
                            .sum();
                        let s0_q: f32 = (0..LEAPQUANT_K_DIM)
                            .map(|d| s0_row[d] * q_hat[t][hk][d])
                            .sum();

                        let mut m_v = base_decay * s0_k;
                        let mut o_v = base_decay * s0_q;
                        for j in 0..(h + t) {
                            m_v += c_ring[j] * self.u_buf[hv][j][v];
                            o_v += d_ring[j] * self.u_buf[hv][j][v];
                        }
                        let v_conv = convolved
                            [t * TEST_CONV_DIM + 2 * TEST_KEY_DIM + hv * LEAPQUANT_V_DIM + v]
                            .to_f32();
                        let u_tv = beta * (v_conv - m_v);
                        self.u_buf[hv][h + t][v] = u_tv;
                        o_v += dot_self_kq * u_tv;
                        o_vec[v] = o_v;
                    }

                    let rms_sq: f32 = o_vec.iter().map(|v| v * v).sum::<f32>() * LQ_INV_V;
                    let inv_rms = 1.0 / (rms_sq + (TEST_RMS_EPS as f32)).sqrt();
                    for v in 0..LEAPQUANT_V_DIM {
                        let z_val =
                            inputs.z_gate[t * TEST_VALUE_DIM + hv * LEAPQUANT_V_DIM + v].to_f32();
                        let w_val = weights.norm_weight[v].to_f32();
                        out[t * TEST_VALUE_DIM + hv * LEAPQUANT_V_DIM + v] =
                            f16::from_f32(o_vec[v] * inv_rms * w_val * silu_f32(z_val));
                    }
                }
            }
            out
        }

        fn commit_and_maybe_flush(&mut self, keep_rows: usize) {
            assert!((1..=LEAPQUANT_MAX_VERIFY_ROWS).contains(&keep_rows));
            for ch in 0..TEST_CONV_DIM {
                let cs = &mut self.conv_state[ch * TEST_CONV_WIDTH..(ch + 1) * TEST_CONV_WIDTH];
                let mut next = [f16::ZERO; TEST_CONV_WIDTH];
                for i in 0..TEST_CONV_WIDTH {
                    let src = i + keep_rows;
                    next[i] = if src < TEST_CONV_WIDTH {
                        cs[src]
                    } else {
                        self.conv_x_log[(src - TEST_CONV_WIDTH) * TEST_CONV_DIM + ch]
                    };
                }
                cs.copy_from_slice(&next);
            }
            self.hcnt += keep_rows;
            if self.hcnt >= LEAPQUANT_FLUSH_WIN {
                self.flush_now();
            }
        }

        fn flush_now(&mut self) {
            let h = self.hcnt;
            if h == 0 {
                return;
            }
            for hv in 0..TEST_HV {
                let hk = hv / (TEST_HV / TEST_HK);
                let mut head_f32 = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
                for (idx, chunk) in self.packed_s0[hv].chunks_exact(4).enumerate() {
                    head_f32[idx] = f32::from_le_bytes(chunk.try_into().unwrap());
                }
                dequantize_to_key_major_f32_in_place_cpu(
                    &mut head_f32,
                    &self.k_buf[hk][..h],
                    &self.u_buf[hv][..h],
                    &self.g_buf[hv][..h],
                );
                quantize_from_key_major_f32_in_place_cpu(&mut head_f32);
                for idx in 0..LEAPQUANT_HEAD_F32_ELEMS {
                    self.packed_s0[hv][idx * 4..idx * 4 + 4]
                        .copy_from_slice(&head_f32[idx].to_le_bytes());
                }
            }
            self.hcnt = 0;
        }

        fn reconstruct_all_value_major(&self) -> Vec<f32> {
            let h = self.hcnt;
            let mut all = vec![0.0f32; TEST_HV * LEAPQUANT_V_DIM * LEAPQUANT_K_DIM];
            for hv in 0..TEST_HV {
                let hk = hv / (TEST_HV / TEST_HK);
                let mut head_f32 = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
                for (idx, chunk) in self.packed_s0[hv].chunks_exact(4).enumerate() {
                    head_f32[idx] = f32::from_le_bytes(chunk.try_into().unwrap());
                }
                dequantize_to_key_major_f32_in_place_cpu(
                    &mut head_f32,
                    &self.k_buf[hk][..h],
                    &self.u_buf[hv][..h],
                    &self.g_buf[hv][..h],
                );
                for k in 0..LEAPQUANT_K_DIM {
                    for v in 0..LEAPQUANT_V_DIM {
                        all[(hv * LEAPQUANT_V_DIM + v) * LEAPQUANT_K_DIM + k] =
                            head_f32[k * LEAPQUANT_V_DIM + v];
                    }
                }
            }
            all
        }
    }

    fn rel_l2_f64(lhs: &[f64], rhs: &[f64]) -> f64 {
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in lhs.iter().zip(rhs.iter()) {
            let d = a - b;
            diff_sq += d * d;
            ref_sq += b * b;
        }
        (diff_sq / ref_sq.max(1.0e-30)).sqrt()
    }

    #[test]
    fn bit_magic_roundtrip_and_zero_slot_identity() {
        let zero_h2 = leapquant_i8x4_to_half2x2_bits(0);
        for h in zero_h2 {
            assert_eq!(h.to_f32(), 0.0);
            assert!(!h.to_f32().is_sign_negative());
        }
        let zero_xored = 0u32 ^ LQ_MAGIC_XOR;
        for b in 0..4 {
            let f = leapquant_xored_byte_to_f32_bits(zero_xored, b);
            assert_eq!(f, 0.0);
        }

        for v in -127i8..=127i8 {
            let b0 = v;
            let b1 = v.wrapping_neg().clamp(-127, 127);
            let b2 = (v / 2).clamp(-127, 127);
            let b3 = (v.saturating_add(13)).clamp(-127, 127);
            let packed = leapquant_f32x4_to_i8x4_bits(b0 as f32, b1 as f32, b2 as f32, b3 as f32);
            let h4 = leapquant_i8x4_to_half2x2_bits(packed);
            assert_eq!(
                [
                    h4[0].to_f32(),
                    h4[1].to_f32(),
                    h4[2].to_f32(),
                    h4[3].to_f32()
                ],
                [b0 as f32, b1 as f32, b2 as f32, b3 as f32]
            );
            let xored = packed ^ LQ_MAGIC_XOR;
            assert_eq!(leapquant_xored_byte_to_f32_bits(xored, 0), b0 as f32);
            assert_eq!(leapquant_xored_byte_to_f32_bits(xored, 1), b1 as f32);
            assert_eq!(leapquant_xored_byte_to_f32_bits(xored, 2), b2 as f32);
            assert_eq!(leapquant_xored_byte_to_f32_bits(xored, 3), b3 as f32);
        }

        let rne = leapquant_f32x4_to_i8x4_bits(0.5, 1.5, -2.5, 250.0);
        let rne_h4 = leapquant_i8x4_to_half2x2_bits(rne);
        assert_eq!(
            [
                rne_h4[0].to_f32(),
                rne_h4[1].to_f32(),
                rne_h4[2].to_f32(),
                rne_h4[3].to_f32()
            ],
            [0.0, 2.0, -2.0, 127.0]
        );

        let zero_packed = [0u8; LEAPQUANT_HEAD_BYTES];
        let mut decoded = vec![1.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
        dequantize_head_value_major_cpu(&zero_packed, &mut decoded);
        assert!(decoded.iter().all(|&x| x == 0.0));

        let mut reencoded = [0xFFu8; LEAPQUANT_HEAD_BYTES];
        quantize_head_value_major_cpu(&decoded, &mut reencoded);
        assert!(reencoded.iter().all(|&b| b == 0));
    }

    #[test]
    fn rank4_smoothed_int8_fidelity_and_layout_sizes() {
        assert_eq!(LEAPQUANT_HEAD_BYTES, 19_456);
        assert_eq!(
            LEAPQUANT_HEAD_F32_ROWS * LEAPQUANT_V_DIM * 4,
            LEAPQUANT_HEAD_BYTES
        );
        assert_eq!(TEST_HV * LEAPQUANT_HEAD_BYTES, 233_472);
        assert_eq!(TEST_HV * LEAPQUANT_FULL_HEAD_BYTES, 786_432);

        let mut rng = DetRng::new(0xA11C_E551);
        let mut state_vk = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
        let scales = [6.5f32, 3.2, 1.8, 0.9];
        for (r, &sc) in scales.iter().enumerate() {
            let u: Vec<f32> = (0..LEAPQUANT_V_DIM)
                .map(|v| rng.uniform_sym(sc) * if v == r * 17 { 4.0 } else { 1.0 })
                .collect();
            let k_vec: Vec<f32> = (0..LEAPQUANT_K_DIM)
                .map(|k| rng.uniform_sym(1.0) * if k % 31 == 0 { 5.0 } else { 1.0 })
                .collect();
            for v in 0..LEAPQUANT_V_DIM {
                for k in 0..LEAPQUANT_K_DIM {
                    state_vk[v * LEAPQUANT_K_DIM + k] += u[v] * k_vec[k];
                }
            }
        }
        for k in 0..LEAPQUANT_K_DIM {
            let col_spike = if k == 7 || k == 73 { 12.0 } else { 1.0 };
            for v in 0..LEAPQUANT_V_DIM {
                state_vk[v * LEAPQUANT_K_DIM + k] += rng.uniform_sym(0.08) * col_spike;
            }
        }

        let mut packed = [0u8; LEAPQUANT_HEAD_BYTES];
        quantize_head_value_major_cpu(&state_vk, &mut packed);
        let mut recon = vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS];
        dequantize_head_value_major_cpu(&packed, &mut recon);

        let lhs: Vec<f64> = recon.iter().map(|&x| x as f64).collect();
        let rhs: Vec<f64> = state_vk.iter().map(|&x| x as f64).collect();
        let err = rel_l2_f64(&lhs, &rhs);
        assert!(err < 0.008, "expected <0.8% relative L2 error, got {err}");
    }

    #[test]
    fn prefill_key_major_to_value_major_transpose_roundtrip_with_ring() {
        let mut rng = DetRng::new(0x5150_7788);
        let weights = GdnTestWeights::sample(&mut rng);
        let prefill_tokens = GdnTokenInputs::sample(12, &mut rng);

        let mut ref_gdn = Fp64GdnReference::new();
        ref_gdn.step_accepted(&weights, &prefill_tokens, 12);

        let mut pool_heads = vec![vec![0.0f32; LEAPQUANT_FULL_HEAD_F32_ELEMS]; TEST_HV];
        for hv in 0..TEST_HV {
            for v in 0..LEAPQUANT_V_DIM {
                for k in 0..LEAPQUANT_K_DIM {
                    pool_heads[hv][k * LEAPQUANT_V_DIM + v] =
                        ref_gdn.state[(hv * LEAPQUANT_V_DIM + v) * LEAPQUANT_K_DIM + k] as f32;
                }
            }
            quantize_from_key_major_f32_in_place_cpu(&mut pool_heads[hv]);
        }

        let mut sim = CpuLeapQuantSpecSim::new();
        for ch in 0..TEST_CONV_DIM {
            for i in 0..TEST_CONV_WIDTH {
                sim.conv_state[ch * TEST_CONV_WIDTH + i] =
                    f16::from_f32(ref_gdn.conv_state[ch * TEST_CONV_WIDTH + i] as f32);
            }
        }
        for hv in 0..TEST_HV {
            for idx in 0..LEAPQUANT_HEAD_F32_ELEMS {
                sim.packed_s0[hv][idx * 4..idx * 4 + 4]
                    .copy_from_slice(&pool_heads[hv][idx].to_le_bytes());
            }
        }

        let decode_step = GdnTokenInputs::sample(3, &mut rng);
        ref_gdn.step_accepted(&weights, &decode_step, 3);
        sim.verify(&weights, &decode_step, 3);
        sim.commit_and_maybe_flush(3);
        assert_eq!(sim.hcnt, 3);

        for hv in 0..TEST_HV {
            let hk = hv / (TEST_HV / TEST_HK);
            dequantize_to_key_major_f32_in_place_cpu(
                &mut pool_heads[hv],
                &sim.k_buf[hk][..sim.hcnt],
                &sim.u_buf[hv][..sim.hcnt],
                &sim.g_buf[hv][..sim.hcnt],
            );
            let mut key_major_check = Vec::with_capacity(LEAPQUANT_FULL_HEAD_F32_ELEMS);
            let mut ref_key_major = Vec::with_capacity(LEAPQUANT_FULL_HEAD_F32_ELEMS);
            for k in 0..LEAPQUANT_K_DIM {
                for v in 0..LEAPQUANT_V_DIM {
                    key_major_check.push(pool_heads[hv][k * LEAPQUANT_V_DIM + v] as f64);
                    ref_key_major
                        .push(ref_gdn.state[(hv * LEAPQUANT_V_DIM + v) * LEAPQUANT_K_DIM + k]);
                }
            }
            let rel = rel_l2_f64(&key_major_check, &ref_key_major);
            assert!(
                rel < 0.01,
                "head {hv} prefill key-major round-trip rel_l2={rel}"
            );
        }
    }

    #[test]
    fn mtp4_speculative_verify_partial_accept_and_multi_window_flush_vs_fp64() {
        let mut rng = DetRng::new(0xBEEF_2026);
        let weights = GdnTestWeights::sample(&mut rng);
        let mut ref_gdn = Fp64GdnReference::new();
        let mut sim = CpuLeapQuantSpecSim::new();

        let keep_schedule = [1usize, 3, 5, 2, 4, 5, 1, 4, 5, 3, 4, 2];
        let mut flushed_at_least_twice = 0usize;
        let mut running_h = 0usize;

        for (round, &keep_rows) in keep_schedule.iter().enumerate() {
            let draft_batch = GdnTokenInputs::sample(5, &mut rng);
            let pre_conv = sim.conv_state.clone();
            let pre_hcnt = sim.hcnt;

            let lq_out = sim.verify(&weights, &draft_batch, 5);
            assert_eq!(
                sim.conv_state, pre_conv,
                "verify must not mutate conv_state"
            );
            assert_eq!(sim.hcnt, pre_hcnt, "verify must not mutate hcnt");

            sim.commit_and_maybe_flush(keep_rows);
            running_h += keep_rows;
            if running_h >= LEAPQUANT_FLUSH_WIN {
                flushed_at_least_twice += 1;
                running_h = 0;
                assert_eq!(sim.hcnt, 0);
            } else {
                assert_eq!(sim.hcnt, running_h);
            }

            let ref_out = ref_gdn.step_accepted(&weights, &draft_batch, keep_rows);
            let lq_prefix: Vec<f64> = lq_out[..keep_rows * TEST_VALUE_DIM]
                .iter()
                .map(|x| x.to_f32() as f64)
                .collect();
            let out_err = rel_l2_f64(&lq_prefix, &ref_out);
            assert!(
                out_err < 0.015,
                "round {round} (keep={keep_rows}) output rel_l2={out_err} exceeded 1.5%"
            );
        }

        assert!(flushed_at_least_twice >= 2);
        let final_state: Vec<f64> = sim
            .reconstruct_all_value_major()
            .into_iter()
            .map(|x| x as f64)
            .collect();
        let state_err = rel_l2_f64(&final_state, &ref_gdn.state);
        assert!(
            state_err < 0.015,
            "final GDN state rel_l2={state_err} exceeded 1.5% after multi-window MTP4 rollback"
        );
    }

    #[test]
    fn batched_b16_verify_rows_and_tracker_window_match_fp64() -> Result<()> {
        assert_eq!(LEAPQUANT_MAX_VERIFY_ROWS, 16);
        let mut rng = DetRng::new(0xB160_2026);
        let weights = GdnTestWeights::sample(&mut rng);
        let mut ref_gdn = Fp64GdnReference::new();
        let mut sim = CpuLeapQuantSpecSim::new();

        for (rows, keep) in [(16usize, 11usize), (12, 9), (16, 16)] {
            let step = GdnTokenInputs::sample(rows, &mut rng);
            let lq_out = sim.verify(&weights, &step, rows);
            sim.commit_and_maybe_flush(keep);
            let ref_out = ref_gdn.step_accepted(&weights, &step, keep);
            let lq_prefix: Vec<f64> = lq_out[..keep * TEST_VALUE_DIM]
                .iter()
                .map(|x| x.to_f32() as f64)
                .collect();
            let err = rel_l2_f64(&lq_prefix, &ref_out);
            assert!(
                err < 0.015,
                "rows={rows} keep={keep} output rel_l2={err} exceeded 1.5%"
            );
        }

        let spec = LeapQuantPoolSpec {
            capacity: 17,
            num_k_heads: TEST_HK,
            num_v_heads: TEST_HV,
            conv_dim: TEST_CONV_DIM,
            conv_width: TEST_CONV_WIDTH,
            conv_dtype: DType::F16,
        };
        let pool = LeapQuantGdnPool::new(spec, &Device::Cpu)?;
        assert_eq!(pool.conv_x_log.dims(), [17, 16, TEST_CONV_DIM]);
        let slots: Vec<u32> = (0..16u32).collect();
        let keeps: Vec<u32> = (0..16u32).map(|i| (i % 5) + 1).collect();
        for _ in 0..4 {
            let to_flush = pool.record_commit_and_collect_flush_slots(&slots, &keeps, &[]);
            pool.mark_slots_flushed(&to_flush, LEAPQUANT_FLUSH_WIN as u32);
        }
        // Graph-captured decode marks the device ring dirty so subsequent flushes are never skipped.
        pool.record_decode_step(None);
        for slot in 0..16 {
            assert!(pool.slot_needs_flush(slot, 1));
        }
        Ok(())
    }

    #[test]
    fn hybrid_cache_compressed_snapshot_and_swap_preserve_gdn_and_opaque_ple() -> Result<()> {
        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            1,
            RecurrentLayerConfig {
                conv_dim: 64,
                conv_width: 4,
                state: RecurrentStateSpec::Opaque { dims: vec![96] },
                recurrent_dtype: Some(DType::F32),
            },
        );
        let mut cache = HybridCache::new_with_recurrent_overrides(
            HybridCacheConfig {
                layer_types: vec![HybridLayerType::Recurrent, HybridLayerType::Recurrent],
                max_seq_len: 512,
                recurrent: RecurrentLayerConfig {
                    conv_dim: TEST_CONV_DIM,
                    conv_width: TEST_CONV_WIDTH,
                    state: RecurrentStateSpec::Gdn {
                        heads: TEST_HV,
                        key_dim: LEAPQUANT_K_DIM,
                        value_dim: LEAPQUANT_V_DIM,
                    },
                    recurrent_dtype: Some(DType::F32),
                },
            },
            DType::F16,
            &[Device::Cpu, Device::Cpu],
            &overrides,
        )
        .map_err(candle_core::Error::msg)?;

        cache.enable_leapquant_for_test()?;
        let slot_a = cache.allocate_seq(101)?;

        let mut rng = DetRng::new(0xCAFE_1234);
        let mut gdn_full = vec![0.0f32; TEST_HV * LEAPQUANT_FULL_HEAD_F32_ELEMS];
        for val in gdn_full.iter_mut() {
            *val = rng.uniform_sym(0.7);
        }
        let orig_unquantized: Vec<f64> = gdn_full.iter().map(|&x| x as f64).collect();
        for hv in 0..TEST_HV {
            let slice = &mut gdn_full
                [hv * LEAPQUANT_FULL_HEAD_F32_ELEMS..(hv + 1) * LEAPQUANT_FULL_HEAD_F32_ELEMS];
            quantize_from_key_major_f32_in_place_cpu(slice);
        }
        let gdn_tensor = Tensor::from_vec(
            gdn_full.clone(),
            (1, TEST_HV, LEAPQUANT_K_DIM, LEAPQUANT_V_DIM),
            &Device::Cpu,
        )?;
        let ple_vec: Vec<f32> = (0..96).map(|i| (i as f32) * 0.25 - 7.0).collect();
        let ple_tensor = Tensor::from_vec(ple_vec.clone(), (1, 96), &Device::Cpu)?;

        if let Some(HybridLayerCache::Recurrent(pool0)) = cache.get_mut(0) {
            pool0.recurrent_state.slice_set(&gdn_tensor, 0, slot_a)?;
            let expected_conv_bytes = TEST_CONV_DIM * TEST_CONV_WIDTH * 2;
            assert_eq!(pool0.snapshot_bytes()?, expected_conv_bytes + 233_472);
        }
        if let Some(HybridLayerCache::Recurrent(pool1)) = cache.get_mut(1) {
            assert!(!pool1.is_leapquant());
            pool1.recurrent_state.slice_set(&ple_tensor, 0, slot_a)?;
        }

        let snap = cache.snapshot_recurrent_state(101, slot_a)?;
        assert_eq!(snap.len(), 2);
        assert_eq!(
            snap[0].recurrent_state.dims(),
            [1, TEST_HV, LEAPQUANT_HEAD_F32_ROWS, LEAPQUANT_V_DIM]
        );
        assert_eq!(snap[0].recurrent_state.elem_count() * 4, 233_472);
        assert_eq!(snap[1].recurrent_state.dims(), [1, 96]);

        let slot_b = cache.allocate_seq(202)?;
        cache.restore_recurrent_state(202, slot_b, &snap)?;

        let swapped = cache.export_swapped_recurrent_state(202, slot_b)?;
        assert_eq!(
            swapped[0].recurrent_state.dims(),
            [1, TEST_HV, LEAPQUANT_HEAD_F32_ROWS, LEAPQUANT_V_DIM]
        );
        assert_eq!(swapped[1].recurrent_state.dims(), [1, 96]);

        let orig_prefix = cache
            .get(0)
            .and_then(HybridLayerCache::as_recurrent_pool)
            .ok_or_else(|| candle_core::Error::msg("missing GDN pool"))?
            .recurrent_state
            .narrow(0, slot_a, 1)?
            .narrow(2, 0, LEAPQUANT_HEAD_F32_ROWS)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        cache.release_seq(202, slot_b)?;
        cache.release_seq(101, slot_a)?;
        let slot_c = cache.allocate_seq(303)?;
        cache.restore_recurrent_state(303, slot_c, &swapped)?;

        let host_snap = cache.snapshot_host_recurrent_state(303, slot_c)?;
        assert_eq!(
            host_snap[0].recurrent_state.dims(),
            [1, TEST_HV, LEAPQUANT_HEAD_F32_ROWS, LEAPQUANT_V_DIM]
        );
        cache.restore_host_recurrent_state_in_place(303, slot_c, &host_snap)?;

        if let Some(HybridLayerCache::Recurrent(pool0)) = cache.get(0) {
            let restored_prefix = pool0
                .recurrent_state
                .narrow(0, slot_c, 1)?
                .narrow(2, 0, LEAPQUANT_HEAD_F32_ROWS)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            // Packed int8 bytes stored in F32 words can form IEEE-754 NaN bit patterns.
            let restored_bits: Vec<u32> = restored_prefix.iter().map(|x| x.to_bits()).collect();
            let orig_bits: Vec<u32> = orig_prefix.iter().map(|x| x.to_bits()).collect();
            assert_eq!(restored_bits, orig_bits);

            let mut deq_full = vec![0.0f32; TEST_HV * LEAPQUANT_FULL_HEAD_F32_ELEMS];
            let head_prefix_elems = LEAPQUANT_HEAD_F32_ROWS * LEAPQUANT_V_DIM;
            for hv in 0..TEST_HV {
                let dst = &mut deq_full
                    [hv * LEAPQUANT_FULL_HEAD_F32_ELEMS..(hv + 1) * LEAPQUANT_FULL_HEAD_F32_ELEMS];
                dst[..head_prefix_elems].copy_from_slice(
                    &restored_prefix[hv * head_prefix_elems..(hv + 1) * head_prefix_elems],
                );
                dequantize_to_key_major_f32_in_place_cpu(dst, &[], &[], &[]);
            }
            let deq_f64: Vec<f64> = deq_full.iter().map(|&x| x as f64).collect();
            let swap_err = rel_l2_f64(&deq_f64, &orig_unquantized);
            assert!(swap_err < 0.01, "restored GDN swap rel_l2={swap_err}");
        }
        if let Some(HybridLayerCache::Recurrent(pool1)) = cache.get(1) {
            let restored_ple = pool1
                .recurrent_state
                .narrow(0, slot_c, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(restored_ple, ple_vec);
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn gpu_leapquant_kernels_match_fp64_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut rng = DetRng::new(0x7070_2026);
        let weights = GdnTestWeights::sample(&mut rng);

        let spec = LeapQuantPoolSpec {
            capacity: 2,
            num_k_heads: TEST_HK,
            num_v_heads: TEST_HV,
            conv_dim: TEST_CONV_DIM,
            conv_width: TEST_CONV_WIDTH,
            conv_dtype: DType::F16,
        };
        let lq_pool = LeapQuantGdnPool::new(spec, &dev)?;
        let conv_state = Tensor::zeros((2, TEST_CONV_DIM, TEST_CONV_WIDTH), DType::F16, &dev)?;
        let recurrent_state = Tensor::zeros(
            (2, TEST_HV, LEAPQUANT_K_DIM, LEAPQUANT_V_DIM),
            DType::F32,
            &dev,
        )?;
        let conv_weight = Tensor::from_vec(
            weights.conv_weight.clone(),
            (TEST_CONV_DIM, 1, TEST_CONV_WIDTH),
            &dev,
        )?;
        let a_log = Tensor::from_vec(weights.a_log.clone(), (TEST_HV,), &dev)?;
        let dt_bias = Tensor::from_vec(weights.dt_bias.clone(), (TEST_HV,), &dev)?;
        let norm_weight = Tensor::from_vec(weights.norm_weight.clone(), (LEAPQUANT_V_DIM,), &dev)?;
        let slots = Tensor::from_vec(vec![0u32, u32::MAX], (2,), &dev)?;
        let slot0_only = Tensor::from_vec(vec![0u32], (1,), &dev)?;

        let mut ref_gdn = Fp64GdnReference::new();
        for &keep in &[2usize, 5, 4, 5, 3, 5] {
            let step = GdnTokenInputs::sample(5, &mut rng);
            let pad_qkv = vec![f16::ZERO; 5 * TEST_CONV_DIM];
            let pad_ba = vec![f16::ZERO; 5 * TEST_HV];
            let pad_z = vec![f16::ZERO; 5 * TEST_VALUE_DIM];

            let qkv_t = Tensor::from_vec(
                [step.mixed_qkv.as_slice(), pad_qkv.as_slice()].concat(),
                (2, 5, TEST_CONV_DIM),
                &dev,
            )?;
            let b_t = Tensor::from_vec(
                [step.b_gate.as_slice(), pad_ba.as_slice()].concat(),
                (2, 5, TEST_HV),
                &dev,
            )?;
            let a_t = Tensor::from_vec(
                [step.a_gate.as_slice(), pad_ba.as_slice()].concat(),
                (2, 5, TEST_HV),
                &dev,
            )?;
            let z_t = Tensor::from_vec(
                [step.z_gate.as_slice(), pad_z.as_slice()].concat(),
                (2, 5, TEST_VALUE_DIM),
                &dev,
            )?;

            let (_, y_gpu) = verify_cuda(
                &lq_pool,
                LeapQuantStepInputs {
                    mixed_qkv: &qkv_t,
                    conv_weight: &conv_weight,
                    b_gate: &b_t,
                    a_gate: &a_t,
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    z_gate: &z_t,
                    norm_weight: &norm_weight,
                    conv_state: &conv_state,
                    recurrent_state: &recurrent_state,
                    active_slots: &slots,
                    host_slots: Some(&[0, u32::MAX]),
                    tiled_v_heads: false,
                    sigmoid_gate: false,
                    rms_eps: TEST_RMS_EPS,
                },
            )?;
            let y_vec = y_gpu.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            assert!(y_vec[1].iter().flatten().all(|&x| x == 0.0));

            let keep_t = Tensor::from_vec(vec![keep as u32, 0u32], (2,), &dev)?;
            commit_cuda(LeapQuantCommitCtx {
                conv_state: &conv_state,
                leapquant: &lq_pool,
                slots: &slots,
                keep_rows: &keep_t,
            })?;
            flush_cuda(LeapQuantFlushCtx {
                recurrent_state: &recurrent_state,
                leapquant: &lq_pool,
                slots: &slot0_only,
                tiled_v_heads: false,
                min_flush_window: LEAPQUANT_FLUSH_WIN,
            })?;

            let ref_out = ref_gdn.step_accepted(&weights, &step, keep);
            let gpu_prefix: Vec<f64> = y_vec[0][..keep]
                .iter()
                .flatten()
                .map(|&x| x as f64)
                .collect();
            let err = rel_l2_f64(&gpu_prefix, &ref_out);
            assert!(err < 0.015, "GPU verify prefix rel_l2={err}");
        }

        dequantize_to_f32_cuda(&recurrent_state, &lq_pool, &slot0_only, Some(&[0]), false)?;
        let gpu_km = recurrent_state
            .narrow(0, 0, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut gpu_vm = vec![0.0f64; TEST_HV * LEAPQUANT_FULL_HEAD_F32_ELEMS];
        for hv in 0..TEST_HV {
            for k in 0..LEAPQUANT_K_DIM {
                for v in 0..LEAPQUANT_V_DIM {
                    gpu_vm[(hv * LEAPQUANT_V_DIM + v) * LEAPQUANT_K_DIM + k] =
                        gpu_km[(hv * LEAPQUANT_K_DIM + k) * LEAPQUANT_V_DIM + v] as f64;
                }
            }
        }
        assert!(rel_l2_f64(&gpu_vm, &ref_gdn.state) < 0.015);
        quantize_from_f32_cuda(&recurrent_state, &lq_pool, &slot0_only, Some(&[0]))?;
        Ok(())
    }
}
