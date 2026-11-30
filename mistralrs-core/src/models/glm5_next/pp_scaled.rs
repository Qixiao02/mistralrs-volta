//! Scaled-FP16 cross-stage residual codec and async Stage-1 AllGather handoff engine.

use std::fmt::{self, Display};
use std::str::FromStr;

use anyhow::{bail, ensure, Result};
use candle_core::DType;
use half::f16;

use crate::pipeline_parallel::{HandoffField, HandoffSpec};

pub const PP_CODEC_ENV: &str = "GLM5_PP_CODEC";
pub const PP_ASYNC_GATHER_ENV: &str = "GLM5_PP_ASYNC_GATHER";
pub const STREAMS: usize = 4;
pub const HIDDEN: usize = 4096;
pub const STREAM_ELEMS: usize = STREAMS * HIDDEN;
pub const PACKED_STREAM_WORDS: usize = STREAM_ELEMS / 2;
pub const SCALE_WORDS: usize = STREAMS;
pub const SCALED_ROW_WORDS: usize = PACKED_STREAM_WORDS + SCALE_WORDS;
pub const SCALED_ROW_BYTES: usize = SCALED_ROW_WORDS * 4;
pub const TAP_ROW_WORDS: usize = HIDDEN / 2;
pub const MAX_CODEC_TAPS: usize = 4;
pub const STREAMS_FIELD_NAME: &str = "streams";
pub const STREAMS_TAPS_FIELD_NAME: &str = "streams_taps";

const EXP_OFFSET: i32 = 14;
const MIN_POW2_EXP: i32 = -126;
const MAX_POW2_EXP: i32 = 126;
const IEEE_F32_ABS_MASK: u32 = 0x7fff_ffff;
const IEEE_F32_EXP_BIAS: i32 = 127;
const IEEE_F32_MANTISSA_BITS: u32 = 23;
const IEEE_F32_EXP_MASK: u32 = 0xff;
const IEEE_F32_MANTISSA_MASK: u32 = 0x007f_ffff;
const SUBNORMAL_LZ_BASE: i32 = 9;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpCodec {
    #[default]
    Auto,
    ScaledF16,
    F32,
}

impl PpCodec {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScaledF16 => "scaled_f16",
            Self::F32 => "f32",
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var(PP_CODEC_ENV) {
            Ok(raw) => raw
                .parse::<Self>()
                .map_err(|e| anyhow::anyhow!("{PP_CODEC_ENV}={raw:?}: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(e) => Err(e.into()),
        }
    }

    pub const fn resolve(self, is_host_transport: bool) -> ResolvedPpCodec {
        match self {
            Self::Auto => {
                if is_host_transport {
                    ResolvedPpCodec::ScaledF16
                } else {
                    ResolvedPpCodec::F32
                }
            }
            Self::ScaledF16 => ResolvedPpCodec::ScaledF16,
            Self::F32 => ResolvedPpCodec::F32,
        }
    }
}

impl Display for PpCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for PpCodec {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scaled_f16" | "scaled-f16" | "f16" => Ok(Self::ScaledF16),
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(format!("codec {other:?} must be auto, scaled_f16, or f32")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedPpCodec {
    ScaledF16,
    F32,
}

impl ResolvedPpCodec {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ScaledF16 => "scaled_f16",
            Self::F32 => "f32",
        }
    }
}

impl Display for ResolvedPpCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

pub fn async_gather_enabled_from_env() -> Result<bool> {
    match std::env::var(PP_ASYNC_GATHER_ENV) {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "auto" => Ok(true),
            "0" | "false" | "off" => Ok(false),
            other => bail!("{PP_ASYNC_GATHER_ENV}={other:?} must be 0 or 1"),
        },
        Err(std::env::VarError::NotPresent) => Ok(true),
        Err(e) => Err(e.into()),
    }
}

pub const fn scaled_row_words(front_taps: usize) -> usize {
    SCALED_ROW_WORDS + front_taps * TAP_ROW_WORDS
}

pub const fn codec_row_words(
    codec: ResolvedPpCodec,
    stream_elems: usize,
    front_taps: usize,
) -> usize {
    match codec {
        ResolvedPpCodec::ScaledF16 => scaled_row_words(front_taps),
        ResolvedPpCodec::F32 => stream_elems + front_taps * HIDDEN,
    }
}

pub fn handoff_spec_for_codec(
    codec: ResolvedPpCodec,
    stream_elems: usize,
    front_taps: usize,
) -> Result<HandoffSpec> {
    ensure!(
        front_taps <= MAX_CODEC_TAPS,
        "{front_taps} first-stage taps exceeds MAX_CODEC_TAPS ({MAX_CODEC_TAPS})"
    );
    if codec == ResolvedPpCodec::ScaledF16 {
        ensure!(
            stream_elems == STREAM_ELEMS,
            "scaled_f16 codec expects {STREAM_ELEMS} stream elements per row, got {stream_elems}"
        );
    }
    let name = if front_taps == 0 {
        STREAMS_FIELD_NAME
    } else {
        STREAMS_TAPS_FIELD_NAME
    };
    Ok(HandoffSpec::new(vec![HandoffField {
        name,
        dtype: DType::F32,
        row_elems: codec_row_words(codec, stream_elems, front_taps),
    }])?)
}

fn ilogb_positive_f32(val: f32) -> i32 {
    let bits = val.to_bits() & IEEE_F32_ABS_MASK;
    let biased = ((bits >> IEEE_F32_MANTISSA_BITS) & IEEE_F32_EXP_MASK) as i32;
    if biased > 0 {
        return biased - IEEE_F32_EXP_BIAS;
    }
    let mant = bits & IEEE_F32_MANTISSA_MASK;
    let lz = mant.leading_zeros() as i32 - SUBNORMAL_LZ_BASE;
    1 - IEEE_F32_EXP_BIAS - lz
}

/// Returns `(scale, inv_scale)` as exact powers of two matching `ldexpf(1.0f, clamp(ilogbf(max_abs) - 14, -126, 126))`.
pub fn compute_pow2_scale(max_abs: f32) -> (f32, f32) {
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        return (1.0, 1.0);
    }
    let exp = (ilogb_positive_f32(max_abs) - EXP_OFFSET).clamp(MIN_POW2_EXP, MAX_POW2_EXP);
    let scale = f32::from_bits(((exp + IEEE_F32_EXP_BIAS) as u32) << IEEE_F32_MANTISSA_BITS);
    let inv_scale = f32::from_bits(((-exp + IEEE_F32_EXP_BIAS) as u32) << IEEE_F32_MANTISSA_BITS);
    (scale, inv_scale)
}

pub struct CpuPackSlice<'a> {
    pub streams_f32: &'a [f32],
    pub taps_f16: Option<&'a [Vec<f16>]>,
    pub total_rows: usize,
    pub row_start: usize,
    pub out_rows: usize,
    pub front_taps: usize,
}

pub fn pack_scaled_f16_cpu(input: &CpuPackSlice<'_>) -> Result<Vec<u32>> {
    ensure!(
        input.front_taps <= MAX_CODEC_TAPS,
        "front_taps {} exceeds {MAX_CODEC_TAPS}",
        input.front_taps
    );
    ensure!(
        input.streams_f32.len() == input.total_rows * STREAM_ELEMS,
        "streams length {} != {} * {STREAM_ELEMS}",
        input.streams_f32.len(),
        input.total_rows
    );
    if let Some(taps) = input.taps_f16 {
        ensure!(
            taps.len() == input.front_taps,
            "got {} tap planes for front_taps={}",
            taps.len(),
            input.front_taps
        );
        for tap in taps {
            ensure!(
                tap.len() == input.total_rows * HIDDEN,
                "tap plane length {} != {} * {HIDDEN}",
                tap.len(),
                input.total_rows
            );
        }
    }
    let row_words = scaled_row_words(input.front_taps);
    let mut out = vec![0u32; input.out_rows * row_words];
    for out_r in 0..input.out_rows {
        let in_r = input.row_start + out_r;
        let dst_row = &mut out[out_r * row_words..(out_r + 1) * row_words];
        if in_r >= input.total_rows {
            for s in 0..STREAMS {
                dst_row[PACKED_STREAM_WORDS + s] = 1.0f32.to_bits();
            }
            continue;
        }
        let src_row = &input.streams_f32[in_r * STREAM_ELEMS..(in_r + 1) * STREAM_ELEMS];
        for s in 0..STREAMS {
            let src_s = &src_row[s * HIDDEN..(s + 1) * HIDDEN];
            let max_abs = src_s.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let (scale, inv_scale) = compute_pow2_scale(max_abs);
            let dst_s = &mut dst_row[s * TAP_ROW_WORDS..(s + 1) * TAP_ROW_WORDS];
            for pair in 0..TAP_ROW_WORDS {
                let q0 = f16::from_f32(src_s[2 * pair] * inv_scale).to_bits() as u32;
                let q1 = f16::from_f32(src_s[2 * pair + 1] * inv_scale).to_bits() as u32;
                dst_s[pair] = q0 | (q1 << 16);
            }
            dst_row[PACKED_STREAM_WORDS + s] = scale.to_bits();
        }
        if let Some(taps) = input.taps_f16 {
            for (t, tap) in taps.iter().enumerate() {
                let src_t = &tap[in_r * HIDDEN..(in_r + 1) * HIDDEN];
                let dst_t = &mut dst_row[SCALED_ROW_WORDS + t * TAP_ROW_WORDS
                    ..SCALED_ROW_WORDS + (t + 1) * TAP_ROW_WORDS];
                for pair in 0..TAP_ROW_WORDS {
                    let lo = src_t[2 * pair].to_bits() as u32;
                    let hi = src_t[2 * pair + 1].to_bits() as u32;
                    dst_t[pair] = lo | (hi << 16);
                }
            }
        }
    }
    Ok(out)
}

pub fn unpack_scaled_f16_cpu(
    packed: &[u32],
    rows: usize,
    front_taps: usize,
    emit_taps: bool,
) -> Result<(Vec<f32>, Vec<Vec<f16>>)> {
    ensure!(
        front_taps <= MAX_CODEC_TAPS,
        "front_taps {front_taps} exceeds {MAX_CODEC_TAPS}"
    );
    let row_words = scaled_row_words(front_taps);
    ensure!(
        packed.len() >= rows * row_words,
        "packed length {} < {} * {row_words}",
        packed.len(),
        rows
    );
    let mut streams = vec![0.0f32; rows * STREAM_ELEMS];
    let mut taps = if emit_taps {
        (0..front_taps)
            .map(|_| vec![f16::ZERO; rows * HIDDEN])
            .collect()
    } else {
        Vec::new()
    };
    for r in 0..rows {
        let src_row = &packed[r * row_words..(r + 1) * row_words];
        let dst_row = &mut streams[r * STREAM_ELEMS..(r + 1) * STREAM_ELEMS];
        for s in 0..STREAMS {
            let scale = f32::from_bits(src_row[PACKED_STREAM_WORDS + s]);
            let src_s = &src_row[s * TAP_ROW_WORDS..(s + 1) * TAP_ROW_WORDS];
            let dst_s = &mut dst_row[s * HIDDEN..(s + 1) * HIDDEN];
            for pair in 0..TAP_ROW_WORDS {
                let word = src_s[pair];
                let q0 = f16::from_bits((word & 0xffff) as u16).to_f32();
                let q1 = f16::from_bits((word >> 16) as u16).to_f32();
                dst_s[2 * pair] = q0 * scale;
                dst_s[2 * pair + 1] = q1 * scale;
            }
        }
        if emit_taps {
            for (t, tap_plane) in taps.iter_mut().enumerate() {
                let src_t = &src_row[SCALED_ROW_WORDS + t * TAP_ROW_WORDS
                    ..SCALED_ROW_WORDS + (t + 1) * TAP_ROW_WORDS];
                let dst_t = &mut tap_plane[r * HIDDEN..(r + 1) * HIDDEN];
                for pair in 0..TAP_ROW_WORDS {
                    let word = src_t[pair];
                    dst_t[2 * pair] = f16::from_bits((word & 0xffff) as u16);
                    dst_t[2 * pair + 1] = f16::from_bits((word >> 16) as u16);
                }
            }
        }
    }
    Ok((streams, taps))
}

#[cfg(feature = "v100")]
mod v100_impl {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::sync::Arc;

    use anyhow::{bail, ensure, Context, Result};
    use candle_core::cuda::cudarc::driver::{result as drv_result, sys as drv_sys};
    use candle_core::{DType, Device, Tensor};
    use mistralrs_quant::distributed::{AllGather, Comm};

    use super::{
        async_gather_enabled_from_env, codec_row_words, scaled_row_words, ResolvedPpCodec, HIDDEN,
        MAX_CODEC_TAPS, STREAMS, STREAM_ELEMS,
    };
    use crate::cuda::qwen4_exp::dev_ptr;
    use crate::models::glm5_next::pp::{slice_rows, HandoffMode};
    use crate::models::glm5_next::spec_e2e;
    use crate::pipeline::glm5_next_hf::plan::DynamicStageLink;
    use crate::pipeline_parallel::StageForward;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct RawRecvLease {
        pub src_ptr: u64,
        pub consumed_event: usize,
    }

    #[derive(Clone, Copy, Default)]
    struct HandoffTapState {
        compact_send: bool,
        armed_recv_stream: Option<usize>,
        recv_lease: Option<RawRecvLease>,
        pending_consume_event: Option<usize>,
    }

    thread_local! {
        static TAP_STATE: Cell<HandoffTapState> = const { Cell::new(HandoffTapState {
            compact_send: false,
            armed_recv_stream: None,
            recv_lease: None,
            pending_consume_event: None,
        }) };
    }

    pub(crate) fn arm_compact_send() {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            s.compact_send = true;
            cell.set(s);
        });
    }

    pub(crate) fn take_compact_send() -> bool {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            let v = s.compact_send;
            s.compact_send = false;
            cell.set(s);
            v
        })
    }

    pub(crate) fn arm_recv_stream(stream: usize) {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            s.armed_recv_stream = Some(stream);
            s.recv_lease = None;
            cell.set(s);
        });
    }

    pub(crate) fn clear_armed_recv_stream() {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            s.armed_recv_stream = None;
            cell.set(s);
        });
    }

    pub(crate) fn take_armed_recv_stream() -> Option<usize> {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            let out = s.armed_recv_stream.take();
            cell.set(s);
            out
        })
    }

    pub(crate) fn deliver_recv_lease(src_ptr: u64, consumed_event: usize) {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            s.recv_lease = Some(RawRecvLease {
                src_ptr,
                consumed_event,
            });
            cell.set(s);
        });
    }

    pub(crate) fn take_recv_lease() -> Option<RawRecvLease> {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            let out = s.recv_lease.take();
            cell.set(s);
            out
        })
    }

    pub(crate) fn arm_pending_consume(event: usize) {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            s.pending_consume_event = Some(event);
            cell.set(s);
        });
    }

    pub(crate) fn take_pending_consume() -> Option<usize> {
        TAP_STATE.with(|cell| {
            let mut s = cell.get();
            let out = s.pending_consume_event.take();
            cell.set(s);
            out
        })
    }

    pub(crate) fn on_check_hidden(compute_stream: usize) -> candle_core::Result<()> {
        if let Some(ev) = take_pending_consume() {
            unsafe {
                drv_result::event::record(
                    ev as drv_sys::CUevent,
                    compute_stream as drv_sys::CUstream,
                )
                .map_err(candle_core::Error::wrap)?;
            }
        }
        Ok(())
    }

    pub fn probe_local_stage_p2p(tp_size: usize) -> bool {
        #[cfg(unix)]
        {
            crate::v100::pp_mailbox::probe_stage_peer_access(tp_size)
        }
        #[cfg(not(unix))]
        {
            let _ = tp_size;
            false
        }
    }

    fn stream_of(device: &Device) -> Result<drv_sys::CUstream> {
        Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
    }

    #[cfg(unix)]
    struct GpuPackArgs<'a> {
        streams: &'a Tensor,
        taps: Option<&'a [Tensor]>,
        total_rows: usize,
        row_start: usize,
        out_rows: usize,
        front_taps: usize,
    }

    #[cfg(unix)]
    fn pack_scaled_gpu(args: GpuPackArgs<'_>) -> Result<Tensor> {
        use crate::v100::pp_mailbox::{launch_pack_scaled_f16, Glm5PpPackDesc};

        let streams_c = args.streams.to_dtype(DType::F32)?.contiguous()?;
        ensure!(
            streams_c.elem_count() == args.total_rows * STREAM_ELEMS,
            "streams elem_count {} != {} * {STREAM_ELEMS}",
            streams_c.elem_count(),
            args.total_rows
        );
        let mut tap_keep = Vec::new();
        let mut tap_in = [std::ptr::null(); MAX_CODEC_TAPS];
        if let Some(taps) = args.taps {
            ensure!(
                taps.len() == args.front_taps,
                "got {} taps where handoff expects {}",
                taps.len(),
                args.front_taps
            );
            tap_keep.reserve(args.front_taps);
            for (idx, tap) in taps.iter().enumerate() {
                let tc = tap.to_dtype(DType::F16)?.contiguous()?;
                ensure!(
                    tc.elem_count() == args.total_rows * HIDDEN,
                    "tap {idx} elem_count {} != {} * {HIDDEN}",
                    tc.elem_count(),
                    args.total_rows
                );
                tap_in[idx] = dev_ptr(&tc)? as *const c_void;
                tap_keep.push(tc);
            }
        }
        let dev = streams_c.device();
        let row_words = scaled_row_words(args.front_taps);
        let packed = unsafe { Tensor::empty((args.out_rows, row_words), DType::F32, dev)? };
        let desc = Glm5PpPackDesc {
            streams_f32: dev_ptr(&streams_c)? as *const f32,
            tap_in,
            packed_out: dev_ptr(&packed)? as *mut u32,
            total_rows: args.total_rows as i32,
            row_start: args.row_start as i32,
            out_rows: args.out_rows as i32,
            front_taps: args.front_taps as i32,
        };
        let stream = stream_of(dev)?;
        unsafe { launch_pack_scaled_f16(&desc, stream)? };
        drop(tap_keep);
        Ok(packed)
    }

    #[cfg(unix)]
    struct GpuUnpackArgs {
        codec: ResolvedPpCodec,
        packed_ptr: *const u32,
        streams_ptr: *mut f32,
        tap_ptrs: [*mut c_void; MAX_CODEC_TAPS],
        rows: usize,
        front_taps: usize,
        want_taps: bool,
        stream: drv_sys::CUstream,
    }

    #[cfg(unix)]
    unsafe fn unpack_into_buffers(args: GpuUnpackArgs) -> Result<()> {
        use crate::v100::pp_mailbox::{
            launch_unpack_f32_tapped, launch_unpack_scaled_f16, Glm5PpUnpackDesc,
        };

        if args.codec == ResolvedPpCodec::F32 && args.front_taps == 0 {
            drv_result::memcpy_dtod_async(
                args.streams_ptr as u64,
                args.packed_ptr as u64,
                args.rows * STREAM_ELEMS * 4,
                args.stream,
            )?;
            return Ok(());
        }
        let desc = Glm5PpUnpackDesc {
            packed_in: args.packed_ptr,
            streams_out: args.streams_ptr,
            tap_out: args.tap_ptrs,
            rows: args.rows as i32,
            front_taps: args.front_taps as i32,
            emit_taps: i32::from(args.want_taps && args.front_taps > 0),
            pad: 0,
        };
        match args.codec {
            ResolvedPpCodec::ScaledF16 => launch_unpack_scaled_f16(&desc, args.stream)?,
            ResolvedPpCodec::F32 => launch_unpack_f32_tapped(&desc, args.stream)?,
        }
        Ok(())
    }

    #[cfg(all(feature = "nccl", unix))]
    mod engine {
        use std::ffi::{c_char, c_int, c_void};
        use std::sync::{Arc, Mutex};

        use anyhow::{Context, Result};
        use candle_core::cuda::cudarc::driver::{
            result as drv_result, sys as drv_sys, CudaContext,
        };
        use candle_core::cuda::cudarc::nccl::{result as nccl_result, sys as nccl_sys};
        use candle_core::{DType, Device, Tensor};
        use mistralrs_quant::distributed::{use_nccl, AllGather, Comm};

        use super::{
            arm_pending_consume, arm_recv_stream, clear_armed_recv_stream, stream_of,
            take_pending_consume, take_recv_lease, unpack_into_buffers, GpuUnpackArgs,
        };
        use crate::cuda::qwen4_exp::dev_ptr;
        use crate::models::glm5_next::pp_scaled::{
            codec_row_words, ResolvedPpCodec, HIDDEN, MAX_CODEC_TAPS, STREAMS, STREAM_ELEMS,
        };
        use crate::pipeline::glm5_next_hf::plan::DynamicStageLink;
        use crate::pipeline_parallel::StageForward;

        const NCCL_ID_BYTES: usize = 128;
        pub(super) struct SlicedRecv<'a> {
            pub forward: &'a StageForward<'a>,
            pub rows: usize,
            pub per_rank: usize,
            pub want_taps: bool,
            pub effective_taps: usize,
            pub dynamic_link: Option<&'a dyn DynamicStageLink>,
            pub fallback_gather: &'a AllGather,
        }

        pub(super) struct EngineInit<'a> {
            pub codec: ResolvedPpCodec,
            pub tp_size: usize,
            pub max_pass_rows: usize,
            pub front_taps: usize,
            pub device: &'a Device,
            pub comm: &'a Arc<Comm>,
            pub gather: &'a AllGather,
        }

        pub(super) struct HandoffGatherEngine {
            codec: ResolvedPpCodec,
            row_words: usize,
            max_pass_rows: usize,
            front_taps: usize,
            nccl_comm: nccl_sys::ncclComm_t,
            comm_stream: drv_sys::CUstream,
            gather_buf: Tensor,
            ready_streams: [Tensor; 2],
            ready_taps: [Vec<Tensor>; 2],
            ev_ready: [drv_sys::CUevent; 2],
            ev_consumed: [drv_sys::CUevent; 2],
            next_parity: Mutex<usize>,
            context: Arc<CudaContext>,
        }

        // Safety: raw NCCL communicator and CUDA stream/events are synchronized via `next_parity` and driver calls.
        unsafe impl Send for HandoffGatherEngine {}
        unsafe impl Sync for HandoffGatherEngine {}

        fn broadcast_unique_id(
            rank: usize,
            device: &Device,
            gather: &AllGather,
        ) -> Result<nccl_sys::ncclUniqueId> {
            let mut local = [0.0f32; NCCL_ID_BYTES];
            if rank == 0 {
                let id = nccl_result::get_uniqueid()
                    .map_err(|e| anyhow::anyhow!("ncclGetUniqueId failed: {:?}", e.0))?;
                for (dst, &b) in local.iter_mut().zip(id.internal.iter()) {
                    *dst = (b as u8) as f32;
                }
            }
            let send = Tensor::from_slice(&local, NCCL_ID_BYTES, device)?;
            let gathered = gather.all_gather(&send)?.to_vec1::<f32>()?;
            let mut internal = [0 as c_char; NCCL_ID_BYTES];
            for (dst, &v) in internal.iter_mut().zip(gathered[..NCCL_ID_BYTES].iter()) {
                *dst = (v as u8) as c_char;
            }
            Ok(nccl_sys::ncclUniqueId { internal })
        }

        impl HandoffGatherEngine {
            pub(super) fn try_new(init: EngineInit<'_>) -> Result<Option<Self>> {
                if init.tp_size <= 1 || !use_nccl() || !init.device.is_cuda() {
                    return Ok(None);
                }
                let cuda_dev = init.device.as_cuda_device()?;
                let context = cuda_dev.cuda_stream().context().clone();
                context.bind_to_thread()?;
                let rank = init.comm.rank();
                let unique_id = broadcast_unique_id(rank, init.device, init.gather)?;
                let mut nccl_comm: nccl_sys::ncclComm_t = std::ptr::null_mut();
                unsafe {
                    nccl_result::comm_init_rank(
                        &mut nccl_comm,
                        init.tp_size as c_int,
                        unique_id,
                        rank as c_int,
                    )
                    .map_err(|e| anyhow::anyhow!("handoff ncclCommInitRank failed: {:?}", e.0))?;
                }
                let comm_stream =
                    match drv_result::stream::create(drv_result::stream::StreamKind::NonBlocking) {
                        Ok(s) => s,
                        Err(err) => {
                            unsafe {
                                let _ = nccl_result::comm_abort(nccl_comm);
                            }
                            return Err(err.into());
                        }
                    };
                let new_ev =
                    || drv_result::event::create(drv_sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
                let events = (|| -> std::result::Result<_, candle_core::cuda::cudarc::driver::DriverError> {
                    Ok(([new_ev()?, new_ev()?], [new_ev()?, new_ev()?]))
                })();
                let (ev_ready, ev_consumed) = match events {
                    Ok(pair) => pair,
                    Err(err) => {
                        unsafe {
                            let _ = drv_result::stream::destroy(comm_stream);
                            let _ = nccl_result::comm_abort(nccl_comm);
                        }
                        return Err(err.into());
                    }
                };
                let max_per_rank = init.max_pass_rows.div_ceil(init.tp_size);
                let max_padded_rows = max_per_rank * init.tp_size;
                let row_words = codec_row_words(init.codec, STREAM_ELEMS, init.front_taps);
                let alloc = (|| -> Result<_> {
                    let gather_buf =
                        Tensor::zeros((max_padded_rows, row_words), DType::F32, init.device)?;
                    let ready_streams = [
                        Tensor::zeros(
                            (init.max_pass_rows, STREAMS, HIDDEN),
                            DType::F32,
                            init.device,
                        )?,
                        Tensor::zeros(
                            (init.max_pass_rows, STREAMS, HIDDEN),
                            DType::F32,
                            init.device,
                        )?,
                    ];
                    let alloc_taps = || -> Result<Vec<Tensor>> {
                        (0..init.front_taps)
                            .map(|_| {
                                Ok(Tensor::zeros(
                                    (init.max_pass_rows, HIDDEN),
                                    DType::F16,
                                    init.device,
                                )?)
                            })
                            .collect()
                    };
                    let ready_taps = [alloc_taps()?, alloc_taps()?];
                    init.device.synchronize()?;
                    Ok((gather_buf, ready_streams, ready_taps))
                })();
                let (gather_buf, ready_streams, ready_taps) = match alloc {
                    Ok(bufs) => bufs,
                    Err(err) => {
                        unsafe {
                            for ev in ev_ready.into_iter().chain(ev_consumed) {
                                let _ = drv_result::event::destroy(ev);
                            }
                            let _ = drv_result::stream::destroy(comm_stream);
                            let _ = nccl_result::comm_abort(nccl_comm);
                        }
                        return Err(err);
                    }
                };
                Ok(Some(Self {
                    codec: init.codec,
                    row_words,
                    max_pass_rows: init.max_pass_rows,
                    front_taps: init.front_taps,
                    nccl_comm,
                    comm_stream,
                    gather_buf,
                    ready_streams,
                    ready_taps,
                    ev_ready,
                    ev_consumed,
                    next_parity: Mutex::new(0),
                    context,
                }))
            }

            pub(super) fn max_pass_rows(&self) -> usize {
                self.max_pass_rows
            }

            pub(super) fn receive_sliced(
                &self,
                req: SlicedRecv<'_>,
            ) -> Result<(Tensor, Vec<Tensor>)> {
                const WAIT_EVENT_DEFAULT: drv_sys::CUevent_wait_flags =
                    drv_sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT;
                let SlicedRecv {
                    forward,
                    rows,
                    per_rank,
                    want_taps,
                    effective_taps,
                    dynamic_link,
                    fallback_gather,
                } = req;
                let row_words = codec_row_words(self.codec, STREAM_ELEMS, effective_taps);
                self.context.bind_to_thread()?;
                let compute_stream = stream_of(self.gather_buf.device())?;
                if let Some(stale_ev) = take_pending_consume() {
                    unsafe {
                        drv_result::event::record(stale_ev as drv_sys::CUevent, compute_stream)?;
                    }
                }
                let p = {
                    let mut guard = self
                        .next_parity
                        .lock()
                        .expect("handoff engine parity lock is never poisoned");
                    let cur = *guard;
                    *guard = cur ^ 1;
                    cur
                };
                arm_recv_stream(self.comm_stream as usize);
                let recv_res = match dynamic_link.filter(|_| effective_taps < self.front_taps) {
                    Some(dl) => dl
                        .recv_hidden_elems_opt(
                            forward.ticket(),
                            per_rank,
                            row_words,
                            self.gather_buf.device(),
                        )
                        .map(|opt| opt.into_iter().collect::<Vec<_>>()),
                    None => forward.receive(per_rank),
                };
                clear_armed_recv_stream();
                struct LeaseGuard(usize, drv_sys::CUstream);
                impl Drop for LeaseGuard {
                    fn drop(&mut self) {
                        if self.0 != 0 {
                            unsafe {
                                let _ =
                                    drv_result::event::record(self.0 as drv_sys::CUevent, self.1);
                            }
                        }
                    }
                }
                let mut lease_opt = take_recv_lease();
                let mut lease_guard = LeaseGuard(
                    lease_opt.as_ref().map_or(0, |l| l.consumed_event),
                    self.comm_stream,
                );
                let mut fields = recv_res?;

                let mut tap_ptrs = [std::ptr::null_mut(); MAX_CODEC_TAPS];
                if want_taps {
                    for (idx, tap_buf) in self.ready_taps[p].iter().enumerate() {
                        tap_ptrs[idx] = dev_ptr(tap_buf)? as *mut c_void;
                    }
                }
                let streams_ptr = dev_ptr(&self.ready_streams[p])? as *mut f32;

                if let Some(lease) = lease_opt.take() {
                    let gather_ptr = dev_ptr(&self.gather_buf)? as *mut c_void;
                    let send_count = per_rank * row_words;
                    unsafe {
                        nccl_result::all_gather(
                            lease.src_ptr as *const c_void,
                            gather_ptr,
                            send_count,
                            nccl_sys::ncclDataType_t::ncclFloat32,
                            self.nccl_comm,
                            self.comm_stream as nccl_sys::cudaStream_t,
                        )
                        .map_err(|e| anyhow::anyhow!("handoff ncclAllGather failed: {:?}", e.0))?;
                        drv_result::event::record(
                            lease.consumed_event as drv_sys::CUevent,
                            self.comm_stream,
                        )?;
                        lease_guard.0 = 0;
                        // Only ready_streams[p] and ready_taps[p] alias compute_stream; releasing lease.consumed_event before ev_consumed[p] frees RecvLane early.
                        drv_result::stream::wait_event(
                            self.comm_stream,
                            self.ev_consumed[p],
                            WAIT_EVENT_DEFAULT,
                        )?;
                        unpack_into_buffers(GpuUnpackArgs {
                            codec: self.codec,
                            packed_ptr: gather_ptr as *const u32,
                            streams_ptr,
                            tap_ptrs,
                            rows,
                            front_taps: effective_taps,
                            want_taps,
                            stream: self.comm_stream,
                        })?;
                        drv_result::event::record(self.ev_ready[p], self.comm_stream)?;
                        drv_result::stream::wait_event(
                            compute_stream,
                            self.ev_ready[p],
                            WAIT_EVENT_DEFAULT,
                        )?;
                    }
                } else {
                    let mine = fields.pop().context("the handoff carried no payload")?;
                    let gathered = fallback_gather.all_gather(&mine)?.contiguous()?;
                    unsafe {
                        drv_result::stream::wait_event(
                            compute_stream,
                            self.ev_consumed[p],
                            WAIT_EVENT_DEFAULT,
                        )?;
                        unpack_into_buffers(GpuUnpackArgs {
                            codec: self.codec,
                            packed_ptr: dev_ptr(&gathered)? as *const u32,
                            streams_ptr,
                            tap_ptrs,
                            rows,
                            front_taps: effective_taps,
                            want_taps,
                            stream: compute_stream,
                        })?;
                    }
                }
                arm_pending_consume(self.ev_consumed[p] as usize);
                let streams = self.ready_streams[p]
                    .narrow(0, 0, rows)?
                    .reshape((1, rows, STREAMS, HIDDEN))?;
                let taps = if want_taps {
                    self.ready_taps[p]
                        .iter()
                        .map(|t| Ok(t.narrow(0, 0, rows)?))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    Vec::new()
                };
                Ok((streams, taps))
            }
        }

        impl Drop for HandoffGatherEngine {
            fn drop(&mut self) {
                if self.context.bind_to_thread().is_ok() {
                    if let Ok(cuda) = self.gather_buf.device().as_cuda_device() {
                        let _ = candle_core::backend::BackendDevice::synchronize(cuda);
                    }
                    unsafe {
                        let _ = drv_sys::cuStreamSynchronize(self.comm_stream);
                        for ev in self.ev_ready.into_iter().chain(self.ev_consumed) {
                            let _ = drv_result::event::destroy(ev);
                        }
                        let _ = drv_result::stream::destroy(self.comm_stream);
                        let _ = nccl_result::comm_abort(self.nccl_comm);
                    }
                }
            }
        }
    }

    pub struct BridgeSetup<'a> {
        pub codec: ResolvedPpCodec,
        pub handoff: HandoffMode,
        pub rank: usize,
        pub tp_size: usize,
        pub max_pass_rows: usize,
        pub front_taps: usize,
        pub is_receiver: bool,
        pub device: &'a Device,
        pub comm: Option<&'a Arc<Comm>>,
        pub gather: Option<Arc<AllGather>>,
    }

    pub struct StageHandoffBridge {
        codec: ResolvedPpCodec,
        handoff: HandoffMode,
        rank: usize,
        tp_size: usize,
        front_taps: usize,
        gather: Option<Arc<AllGather>>,
        #[cfg(all(feature = "nccl", unix))]
        engine: Option<engine::HandoffGatherEngine>,
    }

    impl StageHandoffBridge {
        pub fn new(setup: BridgeSetup<'_>) -> Result<Self> {
            ensure!(
                setup.front_taps <= MAX_CODEC_TAPS,
                "{} first-stage taps exceeds {MAX_CODEC_TAPS}",
                setup.front_taps
            );
            #[cfg(all(feature = "nccl", unix))]
            let engine = if setup.is_receiver
                && setup.handoff == HandoffMode::Sliced
                && setup.tp_size > 1
                && async_gather_enabled_from_env()?
            {
                match (setup.comm, setup.gather.as_deref()) {
                    (Some(comm), Some(gather)) => {
                        engine::HandoffGatherEngine::try_new(engine::EngineInit {
                            codec: setup.codec,
                            tp_size: setup.tp_size,
                            max_pass_rows: setup.max_pass_rows,
                            front_taps: setup.front_taps,
                            device: setup.device,
                            comm,
                            gather,
                        })?
                    }
                    _ => None,
                }
            } else {
                None
            };
            #[cfg(not(all(feature = "nccl", unix)))]
            let _ = (
                setup.max_pass_rows,
                setup.is_receiver,
                setup.device,
                setup.comm,
                async_gather_enabled_from_env()?,
            );

            Ok(Self {
                codec: setup.codec,
                handoff: setup.handoff,
                rank: setup.rank,
                tp_size: setup.tp_size,
                front_taps: setup.front_taps,
                gather: setup.gather,
                #[cfg(all(feature = "nccl", unix))]
                engine,
            })
        }

        pub fn codec(&self) -> ResolvedPpCodec {
            self.codec
        }

        pub fn hand_off(
            &self,
            forward: &StageForward<'_>,
            streams: &Tensor,
            taps: Option<&[Tensor]>,
            rows: usize,
        ) -> Result<()> {
            let (row_start, out_rows) = match slice_rows(self.handoff, rows, self.tp_size) {
                Some(per_rank) => (self.rank * per_rank, per_rank),
                None => (0, rows),
            };
            if self.codec == ResolvedPpCodec::ScaledF16 {
                #[cfg(unix)]
                {
                    let packed = pack_scaled_gpu(GpuPackArgs {
                        streams,
                        taps,
                        total_rows: rows,
                        row_start,
                        out_rows,
                        front_taps: self.front_taps,
                    })?;
                    arm_compact_send();
                    let res = forward.hand_off(out_rows, &[&packed]);
                    let _ = take_compact_send();
                    res?;
                    return Ok(());
                }
                #[cfg(not(unix))]
                {
                    let _ = (forward, streams, taps, row_start, out_rows);
                    bail!("scaled_f16 GPU handoff requires a Linux v100 build");
                }
            }
            let payload = if self.front_taps > 0 {
                spec_e2e::pack_rows_with_taps(streams, taps, rows, self.front_taps)?
            } else {
                streams.reshape((rows, STREAM_ELEMS))?
            };
            if row_start == 0 && out_rows == rows {
                forward.hand_off(rows, &[&payload])?;
                return Ok(());
            }
            ensure!(
                rows > 0,
                "sliced handoff payload requires positive row count"
            );
            let row_elems = payload.elem_count() / rows;
            let start = row_start.min(rows);
            let take = out_rows.min(rows - start);
            let (mine, compact) = if take == out_rows {
                (payload.narrow(0, start, out_rows)?.contiguous()?, false)
            } else if take == 0 {
                (
                    Tensor::zeros((out_rows, row_elems), payload.dtype(), payload.device())?,
                    true,
                )
            } else {
                let head = payload.narrow(0, start, take)?;
                let pad = Tensor::zeros(
                    (out_rows - take, row_elems),
                    payload.dtype(),
                    payload.device(),
                )?;
                (Tensor::cat(&[&head, &pad], 0)?, true)
            };
            if compact {
                arm_compact_send();
            }
            let res = forward.hand_off(out_rows, &[&mine]);
            let _ = take_compact_send();
            res?;
            Ok(())
        }

        pub fn hand_off_untapped(
            &self,
            forward: &StageForward<'_>,
            streams: &Tensor,
            rows: usize,
            dynamic_link: Option<&dyn DynamicStageLink>,
        ) -> Result<()> {
            let Some(link) = dynamic_link.filter(|_| self.front_taps > 0) else {
                return self.hand_off(forward, streams, None, rows);
            };
            let (row_start, out_rows) = match slice_rows(self.handoff, rows, self.tp_size) {
                Some(per_rank) => (self.rank * per_rank, per_rank),
                None => (0, rows),
            };
            if self.codec == ResolvedPpCodec::ScaledF16 {
                #[cfg(unix)]
                {
                    let packed = pack_scaled_gpu(GpuPackArgs {
                        streams,
                        taps: None,
                        total_rows: rows,
                        row_start,
                        out_rows,
                        front_taps: 0,
                    })?;
                    arm_compact_send();
                    let res = link.send_hidden_elems(forward.ticket(), out_rows, &packed);
                    let _ = take_compact_send();
                    res?;
                    return Ok(());
                }
                #[cfg(not(unix))]
                {
                    let _ = (forward, streams, row_start, out_rows, link);
                    bail!("scaled_f16 GPU handoff requires a Linux v100 build");
                }
            }
            let payload = streams
                .to_dtype(DType::F32)?
                .reshape((rows, STREAM_ELEMS))?;
            if row_start == 0 && out_rows == rows {
                let contiguous = payload.contiguous()?;
                link.send_hidden_elems(forward.ticket(), rows, &contiguous)?;
                return Ok(());
            }
            let start = row_start.min(rows);
            let take = out_rows.min(rows - start);
            let (mine, compact) = if take == out_rows {
                (payload.narrow(0, start, out_rows)?.contiguous()?, false)
            } else if take == 0 {
                (
                    Tensor::zeros((out_rows, STREAM_ELEMS), payload.dtype(), payload.device())?,
                    true,
                )
            } else {
                let head = payload.narrow(0, start, take)?;
                let pad = Tensor::zeros(
                    (out_rows - take, STREAM_ELEMS),
                    payload.dtype(),
                    payload.device(),
                )?;
                (Tensor::cat(&[&head, &pad], 0)?, true)
            };
            if compact {
                arm_compact_send();
            }
            let res = link.send_hidden_elems(forward.ticket(), out_rows, &mine);
            let _ = take_compact_send();
            res?;
            Ok(())
        }

        pub fn receive(
            &self,
            forward: &StageForward<'_>,
            rows: usize,
            want_taps: bool,
        ) -> Result<(Tensor, Vec<Tensor>)> {
            self.receive_with_link(forward, rows, want_taps, None)
        }

        pub fn receive_with_link(
            &self,
            forward: &StageForward<'_>,
            rows: usize,
            want_taps: bool,
            dynamic_link: Option<&dyn DynamicStageLink>,
        ) -> Result<(Tensor, Vec<Tensor>)> {
            let effective_taps = if !want_taps && dynamic_link.is_some() {
                0
            } else {
                self.front_taps
            };
            let row_words = codec_row_words(self.codec, STREAM_ELEMS, effective_taps);
            let sliced = slice_rows(self.handoff, rows, self.tp_size);
            #[cfg(all(feature = "nccl", unix))]
            if let (Some(per_rank), Some(engine)) = (sliced, &self.engine) {
                if rows <= engine.max_pass_rows() {
                    let gather = self
                        .gather
                        .as_deref()
                        .context("a sliced handoff needs the stage's all-gather")?;
                    return engine.receive_sliced(engine::SlicedRecv {
                        forward,
                        rows,
                        per_rank,
                        want_taps,
                        effective_taps,
                        dynamic_link,
                        fallback_gather: gather,
                    });
                }
            }

            let recv_rows = |count: usize| -> Result<Tensor> {
                match dynamic_link.filter(|_| effective_taps < self.front_taps) {
                    Some(dl) => Ok(dl.recv_hidden_elems(
                        forward.ticket(),
                        count,
                        row_words,
                        forward.device(),
                    )?),
                    None => forward
                        .receive(count)?
                        .pop()
                        .context("the handoff carried no payload"),
                }
            };

            let raw = match sliced {
                None => recv_rows(rows)?,
                Some(per_rank) => {
                    let gather = self
                        .gather
                        .as_deref()
                        .context("a sliced handoff needs the stage's all-gather")?;
                    let mine = recv_rows(per_rank)?;
                    gather.all_gather(&mine)?.narrow(0, 0, rows)?
                }
            };

            #[cfg(unix)]
            if raw.device().is_cuda()
                && (self.codec == ResolvedPpCodec::ScaledF16 || effective_taps > 0)
            {
                let raw_c = raw.contiguous()?;
                let dev = raw_c.device();
                let streams_out =
                    unsafe { Tensor::empty((1, rows, STREAMS, HIDDEN), DType::F32, dev)? };
                let mut taps_out = Vec::new();
                let mut tap_ptrs = [std::ptr::null_mut(); MAX_CODEC_TAPS];
                if want_taps && effective_taps > 0 {
                    taps_out.reserve(effective_taps);
                    for idx in 0..effective_taps {
                        let tap = unsafe { Tensor::empty((rows, HIDDEN), DType::F16, dev)? };
                        tap_ptrs[idx] = dev_ptr(&tap)? as *mut c_void;
                        taps_out.push(tap);
                    }
                }
                let stream = stream_of(dev)?;
                unsafe {
                    unpack_into_buffers(GpuUnpackArgs {
                        codec: self.codec,
                        packed_ptr: dev_ptr(&raw_c)? as *const u32,
                        streams_ptr: dev_ptr(&streams_out)? as *mut f32,
                        tap_ptrs,
                        rows,
                        front_taps: effective_taps,
                        want_taps,
                        stream,
                    })?;
                }
                return Ok((streams_out, taps_out));
            }

            if self.codec == ResolvedPpCodec::ScaledF16 {
                bail!("scaled_f16 unpack requires a CUDA device on a Linux v100 build");
            }
            if effective_taps > 0 {
                if !want_taps {
                    let s = raw
                        .narrow(1, 0, STREAM_ELEMS)?
                        .contiguous()?
                        .reshape((1, rows, STREAMS, HIDDEN))?;
                    return Ok((s, Vec::new()));
                }
                return spec_e2e::unpack_rows_with_taps(
                    &raw,
                    rows,
                    STREAMS,
                    HIDDEN,
                    self.front_taps,
                );
            }
            Ok((raw.reshape((1, rows, STREAMS, HIDDEN))?, Vec::new()))
        }
    }

    pub struct StagedHandoffInit<'a> {
        pub pp_p2p_ok: bool,
        pub stream_elems: usize,
        pub front_taps: usize,
        pub is_receiver: bool,
        pub rank: usize,
        pub tp_size: usize,
        pub pass_rows: usize,
        pub handoff: crate::Glm5NextHandoff,
        pub device: &'a Device,
        pub comm: &'a Arc<Comm>,
        pub gather: Option<&'a AllGather>,
    }

    pub fn build_staged_handoff(
        init: StagedHandoffInit<'_>,
    ) -> Result<(
        crate::pipeline_parallel::HandoffSpec,
        Arc<StageHandoffBridge>,
    )> {
        use crate::models::glm5_next::pp::Transport;
        use crate::models::glm5_next::spec_multi::MAX_MULTI_VERIFY_ROWS;
        use crate::Glm5NextHandoff;

        let transport = Transport::from_env()?.resolve(init.pp_p2p_ok);
        let codec = super::PpCodec::from_env()?.resolve(transport == Transport::Host);
        let spec = super::handoff_spec_for_codec(codec, init.stream_elems, init.front_taps)?;
        let handoff = match init.handoff {
            Glm5NextHandoff::Sliced => HandoffMode::Sliced,
            Glm5NextHandoff::Whole => HandoffMode::Whole,
        };
        let bridge = Arc::new(StageHandoffBridge::new(BridgeSetup {
            codec,
            handoff,
            rank: init.rank,
            tp_size: init.tp_size,
            max_pass_rows: init.pass_rows.max(MAX_MULTI_VERIFY_ROWS),
            front_taps: init.front_taps,
            is_receiver: init.is_receiver,
            device: init.device,
            comm: Some(init.comm),
            gather: init.gather.cloned().map(Arc::new),
        })?);
        if init.rank == 0 {
            tracing::info!(
                "GLM-5.3 PP handoff: transport={}, codec={}, row_bytes={}",
                transport.label(),
                codec.label(),
                spec.fields()[0].row_bytes(),
            );
        }
        Ok((spec, bridge))
    }
}

#[cfg(feature = "v100")]
#[allow(unused_imports)]
pub use v100_impl::{
    build_staged_handoff, probe_local_stage_p2p, BridgeSetup, StageHandoffBridge, StagedHandoffInit,
};
#[cfg(feature = "v100")]
pub(crate) use v100_impl::{
    deliver_recv_lease, on_check_hidden, take_armed_recv_stream, take_compact_send,
};

#[cfg(not(feature = "v100"))]
pub fn probe_local_stage_p2p(_tp_size: usize) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_ALLOWED_REL_ERR: f32 = 5e-4;
    const TEST_PREFILL_ROWS: usize = 4096;
    const UNCOMPRESSED_ROW_BYTES: usize = STREAM_ELEMS * 4;

    fn deterministic_unit(idx: usize, salt: u64) -> f32 {
        let mut z = (idx as u64)
            .wrapping_add(salt)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let frac = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        2.0 * frac - 1.0
    }

    #[test]
    fn pow2_scale_adjusts_only_exponent_with_zero_mantissa_rounding() {
        for exp10 in -25..=25 {
            let mag = 10f32.powi(exp10);
            let mut stream = vec![0.0f32; HIDDEN];
            for (c, slot) in stream.iter_mut().enumerate() {
                let u = deterministic_unit(c, (exp10 + 50) as u64);
                *slot = if u.abs() < 1e-3 { 0.25 * mag } else { u * mag };
            }
            stream[0] = mag;
            stream[1] = -0.875 * mag;
            let max_abs = stream.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let (scale, inv_scale) = compute_pow2_scale(max_abs);
            assert_eq!(scale.to_bits() & IEEE_F32_MANTISSA_MASK, 0);
            assert_eq!(inv_scale.to_bits() & IEEE_F32_MANTISSA_MASK, 0);
            assert_eq!(scale * inv_scale, 1.0);
            let mapped_peak = max_abs * inv_scale;
            assert!(
                (16_384.0..32_768.0).contains(&mapped_peak),
                "exp10={exp10}: mapped_peak={mapped_peak}"
            );
            for &x in &stream {
                let scaled = x * inv_scale;
                if x != 0.0 && x.is_normal() && scaled.is_normal() {
                    assert_eq!(
                        x.to_bits() & IEEE_F32_MANTISSA_MASK,
                        scaled.to_bits() & IEEE_F32_MANTISSA_MASK,
                        "mantissa changed at exp10={exp10}, x={x:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn round_trip_rel_error_under_5e_minus_4_across_1e_minus_25_to_1e25() {
        let decades: Vec<i32> = (-25..=25).collect();
        let rows = decades.len();
        let mut input = vec![0.0f32; rows * STREAM_ELEMS];
        for (r, &base_exp) in decades.iter().enumerate() {
            for s in 0..STREAMS {
                let s_exp = (base_exp + (s as i32) * 11 - 16).clamp(-25, 25);
                let mag = 10f32.powi(s_exp);
                let slice =
                    &mut input[r * STREAM_ELEMS + s * HIDDEN..r * STREAM_ELEMS + (s + 1) * HIDDEN];
                for (c, dst) in slice.iter_mut().enumerate() {
                    let u = deterministic_unit(c, (r * STREAMS + s) as u64 + 1);
                    let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
                    *dst = sign * (0.125 + 0.875 * u.abs()) * mag;
                }
                slice[HIDDEN - 1] = mag;
            }
        }
        let packed = pack_scaled_f16_cpu(&CpuPackSlice {
            streams_f32: &input,
            taps_f16: None,
            total_rows: rows,
            row_start: 0,
            out_rows: rows,
            front_taps: 0,
        })
        .unwrap();
        assert_eq!(packed.len(), rows * SCALED_ROW_WORDS);
        let (restored, taps) = unpack_scaled_f16_cpu(&packed, rows, 0, false).unwrap();
        assert!(taps.is_empty());

        let mut max_rel_err = 0.0f32;
        for (&orig, &got) in input.iter().zip(restored.iter()) {
            let rel = (got - orig).abs() / orig.abs();
            if rel > max_rel_err {
                max_rel_err = rel;
            }
        }
        assert!(
            max_rel_err < MAX_ALLOWED_REL_ERR,
            "max_rel_err {max_rel_err:e} >= {MAX_ALLOWED_REL_ERR:e}"
        );
    }

    #[test]
    fn zero_subnormal_and_sliced_tail_padding_round_trip() {
        let total_rows = 5;
        let mut input = vec![0.0f32; total_rows * STREAM_ELEMS];
        for c in 0..HIDDEN {
            input[STREAM_ELEMS + c] = if c % 2 == 0 { 1e-40 } else { -5e-41 };
            input[4 * STREAM_ELEMS + 2 * HIDDEN + c] = (c as f32 + 1.0) * 3.5;
        }
        let full = pack_scaled_f16_cpu(&CpuPackSlice {
            streams_f32: &input,
            taps_f16: None,
            total_rows,
            row_start: 0,
            out_rows: 2,
            front_taps: 0,
        })
        .unwrap();
        let (head_restored, _) = unpack_scaled_f16_cpu(&full, 2, 0, false).unwrap();
        assert!(head_restored[..STREAM_ELEMS].iter().all(|&v| v == 0.0));
        for c in 0..HIDDEN {
            let orig = input[STREAM_ELEMS + c];
            let got = head_restored[STREAM_ELEMS + c];
            let rel = (got - orig).abs() / orig.abs();
            assert!(rel < MAX_ALLOWED_REL_ERR, "subnormal rel={rel:e}");
        }

        let tail_packed = pack_scaled_f16_cpu(&CpuPackSlice {
            streams_f32: &input,
            taps_f16: None,
            total_rows,
            row_start: 4,
            out_rows: 3,
            front_taps: 0,
        })
        .unwrap();
        let (tail_restored, _) = unpack_scaled_f16_cpu(&tail_packed, 3, 0, false).unwrap();
        for c in 0..HIDDEN {
            let orig = input[4 * STREAM_ELEMS + 2 * HIDDEN + c];
            let got = tail_restored[2 * HIDDEN + c];
            assert!(((got - orig).abs() / orig.abs()) < MAX_ALLOWED_REL_ERR);
        }
        assert!(tail_restored[STREAM_ELEMS..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn optional_f16_taps_round_trip_bit_exact_and_skip_when_absent() {
        let rows = 3;
        let front_taps = 2;
        let mut streams = vec![0.0f32; rows * STREAM_ELEMS];
        for (i, v) in streams.iter_mut().enumerate() {
            *v = deterministic_unit(i, 77) * 42.0;
        }
        let taps_in: Vec<Vec<f16>> = (0..front_taps)
            .map(|t| {
                (0..rows * HIDDEN)
                    .map(|i| f16::from_f32(deterministic_unit(i, 900 + t as u64) * 16.0))
                    .collect()
            })
            .collect();

        let packed_with = pack_scaled_f16_cpu(&CpuPackSlice {
            streams_f32: &streams,
            taps_f16: Some(&taps_in),
            total_rows: rows,
            row_start: 0,
            out_rows: rows,
            front_taps,
        })
        .unwrap();
        assert_eq!(packed_with.len(), rows * scaled_row_words(front_taps));
        let (_, taps_out) = unpack_scaled_f16_cpu(&packed_with, rows, front_taps, true).unwrap();
        assert_eq!(taps_out.len(), front_taps);
        for t in 0..front_taps {
            for (a, b) in taps_in[t].iter().zip(taps_out[t].iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let (_, skipped) = unpack_scaled_f16_cpu(&packed_with, rows, front_taps, false).unwrap();
        assert!(skipped.is_empty());

        let packed_none = pack_scaled_f16_cpu(&CpuPackSlice {
            streams_f32: &streams,
            taps_f16: None,
            total_rows: rows,
            row_start: 0,
            out_rows: rows,
            front_taps,
        })
        .unwrap();
        let (_, zero_taps) = unpack_scaled_f16_cpu(&packed_none, rows, front_taps, true).unwrap();
        for plane in &zero_taps {
            assert!(plane.iter().all(|&x| x.to_bits() == 0));
        }
    }

    #[test]
    fn row_geometry_spec_alignment_and_codec_parsing() {
        assert_eq!(SCALED_ROW_WORDS, 8196);
        assert_eq!(SCALED_ROW_BYTES, 32_784);
        assert_eq!(UNCOMPRESSED_ROW_BYTES, 65_536);
        assert_eq!(TEST_PREFILL_ROWS * SCALED_ROW_BYTES, 134_283_264);

        for front_taps in [0, 1, 2, 4] {
            let spec_f16 =
                handoff_spec_for_codec(ResolvedPpCodec::ScaledF16, STREAM_ELEMS, front_taps)
                    .unwrap();
            assert_eq!(spec_f16.fields().len(), 1);
            assert_eq!(spec_f16.fields()[0].row_bytes() % 16, 0);
            let spec_f32 =
                handoff_spec_for_codec(ResolvedPpCodec::F32, STREAM_ELEMS, front_taps).unwrap();
            assert_eq!(spec_f32.fields()[0].row_bytes() % 16, 0);
        }
        assert!(handoff_spec_for_codec(ResolvedPpCodec::ScaledF16, STREAM_ELEMS, 5).is_err());

        assert_eq!("auto".parse::<PpCodec>(), Ok(PpCodec::Auto));
        assert_eq!("scaled_f16".parse::<PpCodec>(), Ok(PpCodec::ScaledF16));
        assert_eq!("f32".parse::<PpCodec>(), Ok(PpCodec::F32));
        assert!("bf8".parse::<PpCodec>().is_err());
        assert_eq!(PpCodec::Auto.resolve(true), ResolvedPpCodec::ScaledF16);
        assert_eq!(PpCodec::Auto.resolve(false), ResolvedPpCodec::F32);
        assert_eq!(
            PpCodec::ScaledF16.resolve(false),
            ResolvedPpCodec::ScaledF16
        );
        assert_eq!(PpCodec::F32.resolve(true), ResolvedPpCodec::F32);
    }
}
