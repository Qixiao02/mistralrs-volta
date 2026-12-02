use std::sync::{
    atomic::{AtomicU8, Ordering},
    OnceLock,
};

#[cfg(feature = "v100")]
use std::sync::Arc;
#[cfg(all(feature = "v100", feature = "nccl"))]
use std::sync::{Mutex, Weak};

use half::f16;

#[cfg(feature = "v100")]
use candle_core::{DType, Device, Result, Tensor};
#[cfg(feature = "v100")]
use mistralrs_quant::{Comm, QuantMethod};

#[cfg(feature = "v100")]
use super::glm5_moe_prefill::Glm5MoePrefill;

pub const COMM_OVERLAP_ENV: &str = "GLM5_COMM_OVERLAP";
pub const HIERARCHICAL_TP8_ENV: &str = "GLM5_HIERARCHICAL_TP8";
pub const OVERLAP_HIDDEN_COLS: usize = 4096;
pub const OVERLAP_BAND_COLS: usize = 2048;
pub const OVERLAP_NUM_BANDS: usize = 2;
pub const OVERLAP_MAX_ROWS: usize = 8192;
pub const OVERLAP_MIN_ROWS: usize = 512;
pub const OVERLAP_AUTO_MIN_WORLD: usize = 8;
pub const OVERLAP_4BAND_COUNT: usize = 4;
pub const OVERLAP_4BAND_COLS: usize = OVERLAP_HIDDEN_COLS / OVERLAP_4BAND_COUNT;
pub const OVERLAP_4BAND_SPLIT_COLS: usize = OVERLAP_BAND_COLS / OVERLAP_4BAND_COUNT;
pub const OVERLAP_4BAND_MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
pub const OVERLAP_4ROW_MAX_BAND_ROWS: usize = 3840;
pub const OVERLAP_ROW_BAND_ALIGN: usize = 64;
pub const OVERLAP_4ROW_GEOM_MIN_ROWS: usize = 2048;
// Tapered 1280/1280/1024/512 bands fit one 5-slice W2 launch each and halve band-3 PCIe DMA tail.
pub const OVERLAP_4COL_FLEX_BANDS: [usize; OVERLAP_4BAND_COUNT] = [1280, 1280, 1024, 512];
pub const MOE_2HALF_MIN_ROWS: usize = 4096;
pub const MOE_2HALF_ENV: &str = "GLM5_MOE_2HALF";
pub const MOE_2HALF_MIN_ROWS_ENV: &str = "GLM5_MOE_2HALF_MIN_ROWS";
pub const MOE_2HALF_MIN_ROWS_FLOOR: usize = 1024;
pub const MOE_DEFER_TAIL_ENV: &str = "GLM5_MOE_DEFER_TAIL";

const F16_BYTES: usize = 2;
#[cfg(all(feature = "v100", feature = "nccl"))]
const OVERLAP_4BAND_SCRATCH_HALVES: usize = OVERLAP_4BAND_MAX_CHUNK_BYTES / F16_BYTES;
#[cfg(all(feature = "v100", feature = "nccl"))]
const BAND_ALLOC_QUANTUM_ROWS: usize = 1024;
#[allow(dead_code)]
pub const PERSISTENT_BAND_BYTES: usize =
    OVERLAP_NUM_BANDS * OVERLAP_MAX_ROWS * OVERLAP_BAND_COLS * F16_BYTES;

const OVERRIDE_NONE: u8 = 0;
const OVERRIDE_AUTO: u8 = 1;
const OVERRIDE_ON: u8 = 2;
const OVERRIDE_OFF: u8 = 3;

#[cfg(feature = "v100")]
const VEC_ALIGN_HALVES: usize = 8;
#[cfg(all(feature = "v100", feature = "nccl"))]
const PACK_BYTES: usize = VEC_ALIGN_HALVES * F16_BYTES;
#[cfg(all(feature = "v100", feature = "nccl"))]
const SPLIT_UNIT_SCALE: f32 = 1.0;
#[cfg(all(feature = "v100", feature = "nccl"))]
const GEMM_ALPHA: f32 = 1.0;
#[cfg(all(feature = "v100", feature = "nccl"))]
const GEMM_BETA: f32 = 0.0;

#[cfg(all(feature = "v100", feature = "nccl"))]
const NCCL_UNIQUE_ID_BYTES: usize = 128;
#[cfg(all(feature = "v100", feature = "nccl"))]
const RECORD_ELIGIBLE_TAG: u8 = 1;
#[cfg(all(feature = "v100", feature = "nccl"))]
const GATHER_RECORD_BYTES: usize = 1 + NCCL_UNIQUE_ID_BYTES;
#[cfg(all(feature = "v100", feature = "nccl"))]
const GATHER_ALIGN_BYTES: usize = 16;

static MODE_OVERRIDE: AtomicU8 = AtomicU8::new(OVERRIDE_NONE);
static ENV_MODE: OnceLock<CommOverlapMode> = OnceLock::new();
static ENV_MOE_2HALF: OnceLock<bool> = OnceLock::new();
static ENV_MOE_2HALF_MIN_ROWS: OnceLock<usize> = OnceLock::new();
static ENV_MOE_DEFER_TAIL: OnceLock<bool> = OnceLock::new();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CommOverlapMode {
    Auto,
    On,
    #[default]
    Off,
}

impl CommOverlapMode {
    #[allow(dead_code)]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

pub fn parse_comm_overlap_mode(raw: Option<&str>) -> CommOverlapMode {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return CommOverlapMode::Off;
    };
    if trimmed.eq_ignore_ascii_case("auto") {
        CommOverlapMode::Auto
    } else if trimmed.eq_ignore_ascii_case("on")
        || trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
    {
        CommOverlapMode::On
    } else {
        CommOverlapMode::Off
    }
}

#[allow(dead_code)]
pub fn set_comm_overlap_mode_override(mode: Option<CommOverlapMode>) {
    let code = match mode {
        None => OVERRIDE_NONE,
        Some(CommOverlapMode::Auto) => OVERRIDE_AUTO,
        Some(CommOverlapMode::On) => OVERRIDE_ON,
        Some(CommOverlapMode::Off) => OVERRIDE_OFF,
    };
    MODE_OVERRIDE.store(code, Ordering::Relaxed);
}

pub fn resolve_comm_overlap_mode(
    overlap_raw: Option<&str>,
    htp8_raw: Option<&str>,
) -> CommOverlapMode {
    if overlap_raw.map(str::trim).is_some_and(|s| !s.is_empty()) {
        return parse_comm_overlap_mode(overlap_raw);
    }
    if htp8_raw.map(str::trim).is_some_and(|s| {
        s == "1"
            || s.eq_ignore_ascii_case("on")
            || s.eq_ignore_ascii_case("true")
            || s.eq_ignore_ascii_case("auto")
    }) {
        return CommOverlapMode::Auto;
    }
    CommOverlapMode::Off
}

pub fn comm_overlap_mode() -> CommOverlapMode {
    match MODE_OVERRIDE.load(Ordering::Relaxed) {
        OVERRIDE_AUTO => CommOverlapMode::Auto,
        OVERRIDE_ON => CommOverlapMode::On,
        OVERRIDE_OFF => CommOverlapMode::Off,
        _ => *ENV_MODE.get_or_init(|| {
            resolve_comm_overlap_mode(
                std::env::var(COMM_OVERLAP_ENV).ok().as_deref(),
                std::env::var(HIERARCHICAL_TP8_ENV).ok().as_deref(),
            )
        }),
    }
}

pub fn parse_moe_2half_enabled(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    trimmed == "1"
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
}

pub fn moe_2half_enabled() -> bool {
    *ENV_MOE_2HALF
        .get_or_init(|| parse_moe_2half_enabled(std::env::var(MOE_2HALF_ENV).ok().as_deref()))
}

pub fn parse_moe_2half_min_rows(raw: Option<&str>) -> usize {
    let parsed = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok());
    match parsed {
        Some(v) => v.max(MOE_2HALF_MIN_ROWS_FLOOR),
        None => MOE_2HALF_MIN_ROWS,
    }
}

pub fn moe_2half_min_rows() -> usize {
    *ENV_MOE_2HALF_MIN_ROWS.get_or_init(|| {
        parse_moe_2half_min_rows(std::env::var(MOE_2HALF_MIN_ROWS_ENV).ok().as_deref())
    })
}

pub fn parse_moe_defer_tail_enabled(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(trimmed == "0"
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no"))
}

pub fn moe_defer_tail_enabled() -> bool {
    *ENV_MOE_DEFER_TAIL.get_or_init(|| {
        parse_moe_defer_tail_enabled(std::env::var(MOE_DEFER_TAIL_ENV).ok().as_deref())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandSlice {
    pub col_base: usize,
    pub cols: usize,
}

pub const fn two_bands() -> [BandSlice; OVERLAP_NUM_BANDS] {
    [
        BandSlice {
            col_base: 0,
            cols: OVERLAP_BAND_COLS,
        },
        BandSlice {
            col_base: OVERLAP_BAND_COLS,
            cols: OVERLAP_BAND_COLS,
        },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FourBandPlan {
    pub passes: usize,
    pub band_cols: usize,
    pub band_bytes: usize,
}

pub const fn plan_4band_passes(rows: usize) -> Option<FourBandPlan> {
    if rows == 0 || rows > OVERLAP_MAX_ROWS {
        return None;
    }
    let single_bytes = rows * OVERLAP_4BAND_COLS * F16_BYTES;
    if single_bytes <= OVERLAP_4BAND_MAX_CHUNK_BYTES {
        return Some(FourBandPlan {
            passes: 1,
            band_cols: OVERLAP_4BAND_COLS,
            band_bytes: single_bytes,
        });
    }
    let split_bytes = rows * OVERLAP_4BAND_SPLIT_COLS * F16_BYTES;
    if split_bytes <= OVERLAP_4BAND_MAX_CHUNK_BYTES {
        return Some(FourBandPlan {
            passes: 2,
            band_cols: OVERLAP_4BAND_SPLIT_COLS,
            band_bytes: split_bytes,
        });
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowBandProfile {
    MlaGeometric,
    KdaBalanced,
    DenseEarlyStart,
}

const fn plan_4row_bands_weights(
    rows: usize,
    w: [usize; 3],
    denom: usize,
) -> Option<[usize; OVERLAP_4BAND_COUNT]> {
    if rows < OVERLAP_4BAND_COUNT || rows > OVERLAP_MAX_ROWS {
        return None;
    }
    let align = OVERLAP_ROW_BAND_ALIGN;
    if rows >= OVERLAP_4ROW_GEOM_MIN_ROWS {
        let b0 = ((rows * w[0] / denom) / align) * align;
        let b1 = ((rows * w[1] / denom) / align) * align;
        let b2 = ((rows * w[2] / denom) / align) * align;
        let used = b0 + b1 + b2;
        if b0 > 0
            && b1 > 0
            && b2 > 0
            && b0 <= OVERLAP_4ROW_MAX_BAND_ROWS
            && b1 <= OVERLAP_4ROW_MAX_BAND_ROWS
            && b2 <= OVERLAP_4ROW_MAX_BAND_ROWS
            && rows > used
            && rows - used <= OVERLAP_4ROW_MAX_BAND_ROWS
        {
            return Some([b0, b1, b2, rows - used]);
        }
    }
    let q_ceil = rows.div_ceil(OVERLAP_4BAND_COUNT).next_multiple_of(align);
    if q_ceil <= OVERLAP_4ROW_MAX_BAND_ROWS
        && rows > 3 * q_ceil
        && rows - 3 * q_ceil <= OVERLAP_4ROW_MAX_BAND_ROWS
    {
        return Some([q_ceil, q_ceil, q_ceil, rows - 3 * q_ceil]);
    }
    let q_floor = (rows / OVERLAP_4BAND_COUNT) / align * align;
    if q_floor > 0
        && q_floor <= OVERLAP_4ROW_MAX_BAND_ROWS
        && rows > 3 * q_floor
        && rows - 3 * q_floor <= OVERLAP_4ROW_MAX_BAND_ROWS
    {
        return Some([q_floor, q_floor, q_floor, rows - 3 * q_floor]);
    }
    let base = rows / OVERLAP_4BAND_COUNT;
    let rem = rows % OVERLAP_4BAND_COUNT;
    Some([
        base + if rem > 0 { 1 } else { 0 },
        base + if rem > 1 { 1 } else { 0 },
        base + if rem > 2 { 1 } else { 0 },
        base,
    ])
}

// Geometric 15:10:5:2 split aligns 8K to 80-SM waves (3840/2560/1280/512) and minimizes tail DMA exposure.
pub const fn plan_4row_bands(rows: usize) -> Option<[usize; OVERLAP_4BAND_COUNT]> {
    plan_4row_bands_weights(rows, [15, 10, 5], 32)
}

pub const fn plan_4row_bands_for(
    rows: usize,
    profile: RowBandProfile,
) -> Option<[usize; OVERLAP_4BAND_COUNT]> {
    match profile {
        RowBandProfile::MlaGeometric | RowBandProfile::KdaBalanced => {
            plan_4row_bands_weights(rows, [15, 10, 5], 32)
        }
        RowBandProfile::DenseEarlyStart => plan_4row_bands_weights(rows, [4, 12, 10], 32),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsSlice {
    pub total_rows: usize,
    pub row_start: usize,
    pub row_len: usize,
}

#[cfg(feature = "v100")]
mod rs_scope {
    use std::cell::Cell;

    use super::RsSlice;

    #[derive(Clone, Copy)]
    struct ActiveRs {
        slice: RsSlice,
        hit: bool,
    }

    thread_local! {
        static ACTIVE_RS: Cell<Option<ActiveRs>> = const { Cell::new(None) };
    }

    pub struct CommOverlapRsGuard {
        prev: Option<ActiveRs>,
    }

    impl CommOverlapRsGuard {
        pub fn enter(slice: RsSlice) -> Self {
            let prev = ACTIVE_RS.with(|c| c.replace(Some(ActiveRs { slice, hit: false })));
            Self { prev }
        }

        pub fn took_rs(&self) -> bool {
            ACTIVE_RS.with(|c| c.get().is_some_and(|a| a.hit))
        }
    }

    impl Drop for CommOverlapRsGuard {
        fn drop(&mut self) {
            ACTIVE_RS.with(|c| c.set(self.prev));
        }
    }

    #[cfg(any(feature = "nccl", test))]
    pub(super) fn match_active(rows: usize) -> Option<RsSlice> {
        ACTIVE_RS.with(|c| {
            let a = c.get()?;
            (a.slice.total_rows == rows
                && a.slice.row_len > 0
                && a.slice.row_start + a.slice.row_len <= rows)
                .then_some(a.slice)
        })
    }

    #[cfg(any(feature = "nccl", test))]
    pub(super) fn mark_hit() {
        ACTIVE_RS.with(|c| {
            if let Some(mut a) = c.get() {
                a.hit = true;
                c.set(Some(a));
            }
        });
    }
}

#[cfg(feature = "v100")]
pub use rs_scope::CommOverlapRsGuard;

pub fn admits_overlap(
    mode: CommOverlapMode,
    world_size: usize,
    rows: usize,
    hidden: usize,
) -> bool {
    let shape_ok =
        hidden == OVERLAP_HIDDEN_COLS && (OVERLAP_MIN_ROWS..=OVERLAP_MAX_ROWS).contains(&rows);
    match mode {
        CommOverlapMode::Off => false,
        CommOverlapMode::Auto => world_size >= OVERLAP_AUTO_MIN_WORLD && shape_ok,
        CommOverlapMode::On => world_size > 1 && shape_ok,
    }
}

#[allow(dead_code)]
pub fn split_2band_host(src: &[f16], rows: usize, scale: f32) -> (Vec<f16>, Vec<f16>) {
    assert_eq!(src.len(), rows * OVERLAP_HIDDEN_COLS);
    let mut b0 = vec![f16::ZERO; rows * OVERLAP_BAND_COLS];
    let mut b1 = vec![f16::ZERO; rows * OVERLAP_BAND_COLS];
    if scale == 0.0 {
        return (b0, b1);
    }
    for r in 0..rows {
        let src_row = &src[r * OVERLAP_HIDDEN_COLS..(r + 1) * OVERLAP_HIDDEN_COLS];
        let b0_row = &mut b0[r * OVERLAP_BAND_COLS..(r + 1) * OVERLAP_BAND_COLS];
        let b1_row = &mut b1[r * OVERLAP_BAND_COLS..(r + 1) * OVERLAP_BAND_COLS];
        if scale == 1.0 {
            b0_row.copy_from_slice(&src_row[..OVERLAP_BAND_COLS]);
            b1_row.copy_from_slice(&src_row[OVERLAP_BAND_COLS..]);
        } else {
            for c in 0..OVERLAP_BAND_COLS {
                b0_row[c] = f16::from_f32(src_row[c].to_f32() * scale);
                b1_row[c] = f16::from_f32(src_row[OVERLAP_BAND_COLS + c].to_f32() * scale);
            }
        }
    }
    (b0, b1)
}

#[allow(dead_code)]
pub fn stitch_2band_host(band0: &[f16], band1: &[f16], rows: usize) -> Vec<f16> {
    assert_eq!(band0.len(), rows * OVERLAP_BAND_COLS);
    assert_eq!(band1.len(), rows * OVERLAP_BAND_COLS);
    let mut dst = vec![f16::ZERO; rows * OVERLAP_HIDDEN_COLS];
    for r in 0..rows {
        let dst_row = &mut dst[r * OVERLAP_HIDDEN_COLS..(r + 1) * OVERLAP_HIDDEN_COLS];
        dst_row[..OVERLAP_BAND_COLS]
            .copy_from_slice(&band0[r * OVERLAP_BAND_COLS..(r + 1) * OVERLAP_BAND_COLS]);
        dst_row[OVERLAP_BAND_COLS..]
            .copy_from_slice(&band1[r * OVERLAP_BAND_COLS..(r + 1) * OVERLAP_BAND_COLS]);
    }
    dst
}

#[cfg(feature = "v100")]
mod ffi {
    use core::ffi::c_void;

    #[repr(C)]
    pub(super) struct Glm5Split2BandArgs {
        pub(super) src: *const c_void,
        pub(super) band0: *mut c_void,
        pub(super) band1: *mut c_void,
        pub(super) rows: i32,
        pub(super) scale: f32,
    }

    #[repr(C)]
    pub(super) struct Glm5Stitch2BandArgs {
        pub(super) band0: *const c_void,
        pub(super) band1: *const c_void,
        pub(super) dst: *mut c_void,
        pub(super) rows: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_split_2band_f16(
            args: *const Glm5Split2BandArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_stitch_2band_f16(
            args: *const Glm5Stitch2BandArgs,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(feature = "v100")]
fn f16_ptr(t: &Tensor) -> Result<u64> {
    use candle_core::{cuda_backend::cudarc::driver::DevicePtr, Storage};
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected CUDA F16 tensor in comm_overlap");
    };
    if t.dtype() != DType::F16 {
        candle_core::bail!("expected F16 tensor in comm_overlap, got {:?}", t.dtype());
    }
    let slice = storage.as_cuda_slice::<f16>()?;
    let ptr = slice
        .slice(layout.start_offset()..)
        .device_ptr(slice.stream())
        .0;
    Ok(ptr)
}

#[cfg(feature = "v100")]
fn aligned_f16(t: &Tensor) -> Result<Tensor> {
    let t = t.to_dtype(DType::F16)?.contiguous()?;
    if t.layout().start_offset().is_multiple_of(VEC_ALIGN_HALVES) {
        Ok(t)
    } else {
        t.copy()
    }
}

#[cfg(feature = "v100")]
fn raw_compute_stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

#[cfg(feature = "v100")]
fn check_cuda(status: i32, op: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3 comm_overlap {op} failed with CUDA status {status}");
    }
    Ok(())
}

#[cfg(feature = "v100")]
pub fn split_2band_f16(
    src: Option<&Tensor>,
    band0: &Tensor,
    band1: &Tensor,
    scale: f32,
) -> Result<()> {
    let (rows, b0_cols) = band0.dims2()?;
    if b0_cols != OVERLAP_BAND_COLS
        || band1.dims() != [rows, OVERLAP_BAND_COLS]
        || !band0.is_contiguous()
        || !band1.is_contiguous()
    {
        candle_core::bail!(
            "split_2band_f16 invalid band shapes {:?} / {:?}",
            band0.dims(),
            band1.dims()
        );
    }
    let src_aligned = match src {
        Some(s) if scale != 0.0 => {
            if s.dims() != [rows, OVERLAP_HIDDEN_COLS] {
                candle_core::bail!(
                    "split_2band_f16 expected [{rows}, {OVERLAP_HIDDEN_COLS}], got {:?}",
                    s.dims()
                );
            }
            Some(aligned_f16(s)?)
        }
        _ => None,
    };
    if scale != 0.0 && src_aligned.is_none() {
        candle_core::bail!("split_2band_f16 non-zero scale requires a source tensor");
    }
    let src_ptr = match &src_aligned {
        Some(s) => f16_ptr(s)? as *const core::ffi::c_void,
        None => std::ptr::null(),
    };
    let args = ffi::Glm5Split2BandArgs {
        src: src_ptr,
        band0: f16_ptr(band0)? as *mut core::ffi::c_void,
        band1: f16_ptr(band1)? as *mut core::ffi::c_void,
        rows: rows as i32,
        scale,
    };
    let stream = raw_compute_stream(band0.device())?;
    check_cuda(
        unsafe { ffi::mistralrs_v100_glm5_split_2band_f16(&args, stream) },
        "split_2band",
    )
}

#[cfg(feature = "v100")]
pub fn stitch_2band_f16(
    band0: &Tensor,
    band1: &Tensor,
    rows: usize,
    device: &Device,
) -> Result<Tensor> {
    if band0.dims() != [rows, OVERLAP_BAND_COLS]
        || band1.dims() != [rows, OVERLAP_BAND_COLS]
        || !band0.is_contiguous()
        || !band1.is_contiguous()
    {
        candle_core::bail!(
            "stitch_2band_f16 invalid band shapes {:?} / {:?} for {rows} rows",
            band0.dims(),
            band1.dims()
        );
    }
    // Safety: glm5_stitch_2band_kernel writes every element of dst across all rows.
    let dst = unsafe { Tensor::empty((rows, OVERLAP_HIDDEN_COLS), DType::F16, device)? };
    let args = ffi::Glm5Stitch2BandArgs {
        band0: f16_ptr(band0)? as *const core::ffi::c_void,
        band1: f16_ptr(band1)? as *const core::ffi::c_void,
        dst: f16_ptr(&dst)? as *mut core::ffi::c_void,
        rows: rows as i32,
    };
    let stream = raw_compute_stream(device)?;
    check_cuda(
        unsafe { ffi::mistralrs_v100_glm5_stitch_2band_f16(&args, stream) },
        "stitch_2band",
    )?;
    Ok(dst)
}

#[cfg(feature = "v100")]
/// Safety: `dst_ptr` must address `rows * dst_cols` 16-byte aligned `f16` elements on `device`.
pub unsafe fn gemm_linear_f16_into_ptr(
    x: &Tensor,
    linear: &dyn QuantMethod,
    dst_ptr: u64,
    rows: usize,
    dst_cols: usize,
    device: &Device,
) -> Result<()> {
    use candle_core::cuda_backend::{
        cudarc::{
            cublas::{result::gemm_ex, sys as cublas_sys},
            driver::result as cuda_result,
        },
        WrapErr,
    };
    use core::ffi::c_void;

    let k = *x.dims().last().ok_or_else(|| {
        candle_core::Error::Msg("gemm_linear_f16_into_ptr expects rank >= 1 input".into())
    })?;
    let x_rows = x.elem_count() / k;
    if x_rows != rows || !dst_ptr.is_multiple_of((VEC_ALIGN_HALVES * F16_BYTES) as u64) {
        candle_core::bail!(
            "gemm_linear_f16_into_ptr mismatch: x={:?}, rows={rows}, dst_cols={dst_cols}, dst_ptr={dst_ptr:#x}",
            x.dims(),
        );
    }
    if let Some((weight, None)) = linear.unquant_weight_bias() {
        if weight.dtype() == DType::F16
            && weight.dims() == [dst_cols, k]
            && weight.device().same_device(device)
            && k.is_multiple_of(VEC_ALIGN_HALVES)
        {
            let cuda = device.as_cuda_device()?;
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let x2d = aligned_f16(&x.reshape((rows, k))?)?;
            let w = aligned_f16(&weight)?;
            const ALPHA: f32 = 1.0;
            const BETA: f32 = 0.0;
            gemm_ex(
                *cuda.cublas_handle().handle(),
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                dst_cols as i32,
                rows as i32,
                k as i32,
                std::ptr::from_ref(&ALPHA).cast::<c_void>(),
                f16_ptr(&w)? as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                k as i32,
                f16_ptr(&x2d)? as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                k as i32,
                std::ptr::from_ref(&BETA).cast::<c_void>(),
                dst_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                dst_cols as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
            .w()?;
            return Ok(());
        }
    }
    if let Some(dense) = crate::models::glm5_next::dense::lookup_v100_dense(linear) {
        if dense.supports_w8_dequant_gemm_no_bias()
            && dense.out_features() == dst_cols
            && dense.in_features() == k
            && dense.dtype_and_device().1.same_device(device)
            && x.device().same_device(device)
            && k.is_multiple_of(VEC_ALIGN_HALVES)
        {
            let x2d = aligned_f16(&x.reshape((rows, k))?)?;
            if dense.w8_dequant_gemm_into_ptr(&x2d, dst_ptr, dst_cols)? {
                return Ok(());
            }
        }
    }
    let out = aligned_f16(&linear.forward(x)?.reshape((rows, dst_cols))?)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream().cu_stream();
    let bytes = rows * dst_cols * F16_BYTES;
    cuda_result::memcpy_dtod_async(dst_ptr, f16_ptr(&out)?, bytes, stream)
        .map_err(candle_core::Error::wrap)?;
    Ok(())
}

#[cfg(feature = "v100")]
#[allow(dead_code)]
pub fn gemm_linear_f16_into(x: &Tensor, linear: &dyn QuantMethod, dst: &Tensor) -> Result<()> {
    let (rows, dst_cols) = dst.dims2()?;
    if !dst.is_contiguous() || dst.dtype() != DType::F16 {
        candle_core::bail!(
            "gemm_linear_f16_into invalid dst: {:?} ({:?})",
            dst.dims(),
            dst.dtype()
        );
    }
    let dst_ptr = f16_ptr(dst)?;
    unsafe { gemm_linear_f16_into_ptr(x, linear, dst_ptr, rows, dst_cols, dst.device()) }
}

#[cfg(feature = "v100")]
const STRIDED_GEMM_MIN_ROWS: usize = 64;

/// Computes `src[:, col_off..col_off + k] @ linear^T` directly from strided `src` via cuBLAS `ldb = src_ld`.
#[cfg(feature = "v100")]
pub fn gemm_strided_col_slice_f16(
    src: &Tensor,
    col_off: usize,
    k: usize,
    linear: &dyn QuantMethod,
) -> Result<Tensor> {
    use candle_core::cuda_backend::{
        cudarc::cublas::{result::gemm_ex, sys as cublas_sys},
        WrapErr,
    };
    use core::ffi::c_void;

    let (rows, src_ld) = src.dims2()?;
    if col_off + k > src_ld {
        candle_core::bail!(
            "gemm_strided_col_slice_f16 out of bounds: src={:?}, col_off={col_off}, k={k}",
            src.dims(),
        );
    }
    if rows > STRIDED_GEMM_MIN_ROWS
        && src.dtype() == DType::F16
        && src.is_contiguous()
        && src.device().is_cuda()
        && src_ld.is_multiple_of(VEC_ALIGN_HALVES)
        && col_off.is_multiple_of(VEC_ALIGN_HALVES)
        && k.is_multiple_of(VEC_ALIGN_HALVES)
    {
        if let Some((weight, None)) = linear.unquant_weight_bias() {
            let (dst_cols, wk) = weight.dims2()?;
            if weight.dtype() == DType::F16
                && wk == k
                && weight.device().same_device(src.device())
                && dst_cols.is_multiple_of(VEC_ALIGN_HALVES)
            {
                let cuda = src.device().as_cuda_device()?;
                cuda.cuda_stream()
                    .context()
                    .bind_to_thread()
                    .map_err(candle_core::Error::wrap)?;
                let w = aligned_f16(&weight)?;
                let x_ptr = f16_ptr(src)? + (col_off * F16_BYTES) as u64;
                if x_ptr.is_multiple_of((VEC_ALIGN_HALVES * F16_BYTES) as u64) {
                    // Safety: cuBLAS overwrites every output element because BETA is 0.
                    let out = unsafe { Tensor::empty((rows, dst_cols), DType::F16, src.device())? };
                    let out_ptr = f16_ptr(&out)?;
                    const ALPHA: f32 = 1.0;
                    const BETA: f32 = 0.0;
                    unsafe {
                        gemm_ex(
                            *cuda.cublas_handle().handle(),
                            cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                            cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                            dst_cols as i32,
                            rows as i32,
                            k as i32,
                            std::ptr::from_ref(&ALPHA).cast::<c_void>(),
                            f16_ptr(&w)? as *const c_void,
                            cublas_sys::cudaDataType_t::CUDA_R_16F,
                            k as i32,
                            x_ptr as *const c_void,
                            cublas_sys::cudaDataType_t::CUDA_R_16F,
                            src_ld as i32,
                            std::ptr::from_ref(&BETA).cast::<c_void>(),
                            out_ptr as *mut c_void,
                            cublas_sys::cudaDataType_t::CUDA_R_16F,
                            dst_cols as i32,
                            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                        .w()?;
                    }
                    return Ok(out);
                }
            }
        }
    }
    let slice = src.narrow(1, col_off, k)?;
    linear.forward(&slice)?.contiguous()
}

#[cfg(feature = "v100")]
pub struct Moe2HalfCtx<'a> {
    pub gate: &'a dyn QuantMethod,
    pub up: &'a dyn QuantMethod,
    pub down: &'a dyn QuantMethod,
    pub x2d: &'a Tensor,
    pub swiglu_limit: f32,
    pub expert_base: usize,
    pub expert_stride: usize,
    pub out_shape: (usize, usize, usize),
}

#[cfg(all(feature = "v100", feature = "nccl"))]
mod nccl_engine {
    use core::ffi::c_void;

    use candle_core::backend::BackendDevice;
    use candle_core::cuda_backend::{
        cudarc::{
            cublas::{result::gemm_ex, sys as cublas_sys},
            driver::{result as cuda_result, sys as cuda_sys, CudaContext},
            nccl::{result as nccl_result, sys as nccl_sys},
        },
        CudaDevice, WrapErr,
    };

    use super::*;
    use crate::models::glm5_next::moe_nvfp4::prefill_plan::PrefillShape;
    use crate::v100::glm5_moe_prefill::{DownBand, PrefillPass, WorkspaceLease};

    const GLM5_OVERLAP_PIN_SLOT: usize = 4;

    #[derive(Clone, Copy)]
    struct FlexScatterJob {
        dst_ptr: u64,
        band_cols: usize,
        full_cols: usize,
        col_off: usize,
    }

    enum Glm5DmaKind {
        Band(i32),
        FourBand(i32),
        Flex {
            slot: usize,
            stripe_off: usize,
            q_off: usize,
            scatter: Option<FlexScatterJob>,
            record_add_done: bool,
        },
    }

    struct Glm5DmaJob {
        bytes: usize,
        kind: Glm5DmaKind,
        use_int8: bool,
        reply: std::sync::mpsc::SyncSender<Result<bool>>,
    }

    struct Glm5CeWorker {
        ar: Arc<mistralrs_quant::DualIslandStreamComm>,
        stage1_stream: cuda_sys::CUstream,
        add_stream: cuda_sys::CUstream,
        ev_band_done: [cuda_sys::CUevent; OVERLAP_4BAND_COUNT],
        ev_ready: [cuda_sys::CUevent; OVERLAP_4BAND_COUNT],
        ev_done: [cuda_sys::CUevent; OVERLAP_4BAND_COUNT],
        ev_add_done: cuda_sys::CUevent,
        add_recorded: std::sync::atomic::AtomicBool,
        job_tx: Option<std::sync::mpsc::SyncSender<Glm5DmaJob>>,
        worker: Option<std::thread::JoinHandle<()>>,
        context: Arc<CudaContext>,
    }

    impl Drop for Glm5CeWorker {
        fn drop(&mut self) {
            drop(self.job_tx.take());
            if let Some(w) = self.worker.take() {
                let _ = w.join();
            }
            let _ = self.context.bind_to_thread();
            if !self.stage1_stream.is_null() {
                unsafe {
                    let _ = cuda_result::stream::synchronize(self.stage1_stream);
                    let _ = cuda_result::stream::destroy(self.stage1_stream);
                }
            }
            if !self.add_stream.is_null() {
                unsafe {
                    let _ = cuda_result::stream::synchronize(self.add_stream);
                    let _ = cuda_result::stream::destroy(self.add_stream);
                }
            }
            for ev in self
                .ev_band_done
                .iter()
                .chain(self.ev_ready.iter())
                .chain(self.ev_done.iter())
                .chain(std::iter::once(&self.ev_add_done))
            {
                if !ev.is_null() {
                    unsafe {
                        let _ = cuda_result::event::destroy(*ev);
                    }
                }
            }
        }
    }

    impl Glm5CeWorker {
        fn new(
            ar: Arc<mistralrs_quant::DualIslandStreamComm>,
            context: Arc<CudaContext>,
        ) -> Result<Self> {
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let stage1_stream = create_high_priority_stream()?;
            let add_stream = create_high_priority_stream()?;
            let ev_band_done = [
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
            ];
            let ev_ready = [
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
            ];
            let ev_done = [
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
                create_event_untracked()?,
            ];
            let ev_add_done = create_event_untracked()?;
            let (job_tx, job_rx) =
                std::sync::mpsc::sync_channel::<Glm5DmaJob>(OVERLAP_4BAND_COUNT * 2);
            let ready_u = ev_ready.map(|e| e as usize);
            let done_u = ev_done.map(|e| e as usize);
            let add_st_u = add_stream as usize;
            let add_ev_u = ev_add_done as usize;
            let worker_ar = Arc::clone(&ar);
            let worker_ctx = Arc::clone(&context);
            let rank = ar.rank();
            let worker = std::thread::Builder::new()
                .name(format!("v100-glm5-overlap-r{rank}"))
                .spawn(move || {
                    mistralrs_quant::v100_pin_thread_for_rank(rank, GLM5_OVERLAP_PIN_SLOT);
                    if let Err(err) = worker_ctx.bind_to_thread() {
                        while let Ok(job) = job_rx.recv() {
                            let _ = job
                                .reply
                                .send(Err(candle_core::Error::Msg(format!("{err:?}"))));
                        }
                        return;
                    }
                    let rev = ready_u.map(|u| u as cuda_sys::CUevent);
                    let dev = done_u.map(|u| u as cuda_sys::CUevent);
                    let add_st = add_st_u as cuda_sys::CUstream;
                    let add_ev = add_ev_u as cuda_sys::CUevent;
                    let mut flex_pass_failed = false;
                    while let Ok(job) = job_rx.recv() {
                        let res = match job.kind {
                            Glm5DmaKind::Band(slot) => unsafe {
                                worker_ar.exchange_band_dma_raw(
                                    job.bytes,
                                    slot,
                                    job.use_int8,
                                    rev[slot as usize],
                                    dev[slot as usize],
                                )
                            },
                            Glm5DmaKind::FourBand(slot) => unsafe {
                                worker_ar.exchange_4band_dma_raw(
                                    job.bytes,
                                    slot,
                                    job.use_int8,
                                    rev[slot as usize],
                                    dev[slot as usize],
                                )
                            },
                            Glm5DmaKind::Flex {
                                slot,
                                stripe_off,
                                q_off,
                                scatter,
                                record_add_done,
                            } => {
                                if slot == 0 {
                                    flex_pass_failed = false;
                                }
                                let mut r = unsafe {
                                    worker_ar.exchange_flex_dma_raw(
                                        job.bytes,
                                        stripe_off,
                                        q_off,
                                        job.use_int8,
                                        rev[slot],
                                        dev[slot],
                                    )
                                };
                                if let Some(sc) = scatter {
                                    if matches!(r, Ok(true)) && !flex_pass_failed {
                                        r = wait_event(add_st, dev[slot]).and_then(|()| unsafe {
                                            worker_ar.add_flex_scatter_f16_raw(
                                                sc.dst_ptr,
                                                job.bytes,
                                                stripe_off,
                                                (sc.band_cols, sc.full_cols, sc.col_off),
                                                job.use_int8,
                                                add_st,
                                            )
                                        });
                                    }
                                    if !matches!(r, Ok(true)) {
                                        flex_pass_failed = true;
                                    }
                                    if record_add_done {
                                        let rec = record_event(add_ev, add_st);
                                        if matches!(r, Ok(true)) {
                                            if let Err(e) = rec {
                                                r = Err(e);
                                            }
                                        }
                                    }
                                }
                                r
                            }
                        };
                        let _ = job.reply.send(res);
                    }
                })
                .map_err(|e| candle_core::Error::Msg(format!("spawn glm5 overlap worker: {e}")))?;
            Ok(Self {
                ar,
                stage1_stream,
                add_stream,
                ev_band_done,
                ev_ready,
                ev_done,
                ev_add_done,
                add_recorded: std::sync::atomic::AtomicBool::new(false),
                job_tx: Some(job_tx),
                worker: Some(worker),
                context,
            })
        }

        fn sync_add_done(&self) {
            if self.add_recorded.load(Ordering::Acquire) {
                let _ = self.context.bind_to_thread();
                unsafe {
                    let _ = cuda_result::event::synchronize(self.ev_add_done);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn run_4band_pass(
            &self,
            rows: usize,
            band_cols: usize,
            band_scratch: &Tensor,
            dst: &Tensor,
            rs: Option<RsSlice>,
            compute_stream: cuda_sys::CUstream,
            mut produce_band: impl FnMut(usize, &Tensor) -> Result<()>,
        ) -> Result<bool> {
            let band_bytes = rows * band_cols * DType::F16.size_in_bytes();
            if !self.ar.supports_4band_bytes(band_bytes) {
                return Ok(false);
            }
            let use_int8 = self.ar.use_int8_for_bytes(band_bytes);
            let tx = self.job_tx.as_ref().expect("glm5 overlap worker active");
            let b_slice = band_scratch
                .narrow(0, 0, rows * band_cols)?
                .reshape((rows, band_cols))?;
            let b_ptr = f16_ptr(&b_slice)?;
            let mut replies = Vec::with_capacity(OVERLAP_4BAND_COUNT);
            let drain = |replies: &mut Vec<(usize, std::sync::mpsc::Receiver<Result<bool>>)>| {
                for (b, rx) in replies.drain(..) {
                    let _ = rx.recv();
                    let _ = wait_event(compute_stream, self.ev_done[b]);
                }
            };
            for b in 0..OVERLAP_4BAND_COUNT {
                if let Err(e) = produce_band(b, &b_slice) {
                    drain(&mut replies);
                    return Err(e);
                }
                let s1_ok = unsafe {
                    self.ar.stage1_4band_f16_raw(
                        b_ptr,
                        band_bytes,
                        b as i32,
                        use_int8,
                        compute_stream,
                    )?
                };
                if !s1_ok {
                    drain(&mut replies);
                    return Ok(false);
                }
                if let Err(e) = record_event(self.ev_ready[b], compute_stream) {
                    drain(&mut replies);
                    return Err(e);
                }
                let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                if tx
                    .send(Glm5DmaJob {
                        bytes: band_bytes,
                        kind: Glm5DmaKind::FourBand(b as i32),
                        use_int8,
                        reply: rtx,
                    })
                    .is_err()
                {
                    drain(&mut replies);
                    candle_core::bail!("GLM-5.3 4band overlap worker send failed");
                }
                replies.push((b, rrx));
            }
            let mut all_ok = true;
            let mut iter = replies.into_iter();
            while let Some((b, rx)) = iter.next() {
                let ok = match rx.recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => {
                        for (rem_b, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        return Err(e);
                    }
                    Err(_) => {
                        for (rem_b, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        candle_core::bail!("GLM-5.3 4band overlap worker dropped");
                    }
                };
                wait_event(compute_stream, self.ev_done[b])?;
                if !ok
                    || !unsafe {
                        self.ar
                            .add_4band_f16_raw(band_bytes, b as i32, use_int8, compute_stream)?
                    }
                {
                    all_ok = false;
                }
            }
            if !all_ok {
                return Ok(false);
            }
            let dst_ptr = f16_ptr(dst)?;
            let repacked = match rs {
                Some(slice) => unsafe {
                    self.ar.repack_4band_col_rs_f16_raw(
                        dst_ptr,
                        rows,
                        band_cols,
                        slice.row_start,
                        slice.row_len,
                        compute_stream,
                    )?
                },
                None => unsafe {
                    self.ar
                        .repack_4band_col_ag_f16_raw(dst_ptr, rows, band_cols, compute_stream)?
                },
            };
            Ok(repacked)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_4band_full(
            &self,
            rows: usize,
            band_scratch: &Tensor,
            scratch_2band: impl FnOnce(usize) -> Result<(Tensor, Tensor)>,
            rs_buf: impl FnOnce(usize) -> Result<Tensor>,
            rs: Option<RsSlice>,
            device: &Device,
            compute_stream: cuda_sys::CUstream,
            mut produce_band: impl FnMut(usize, usize, &Tensor) -> Result<()>,
        ) -> Result<Option<Tensor>> {
            let Some(plan) = plan_4band_passes(rows) else {
                return Ok(None);
            };
            let out_rows = rs.map_or(rows, |s| s.row_len);
            if plan.passes == 1 {
                let dst = if rs.is_some() {
                    rs_buf(out_rows)?
                } else {
                    unsafe { Tensor::empty((out_rows, OVERLAP_HIDDEN_COLS), DType::F16, device)? }
                };
                let ok = self.run_4band_pass(
                    rows,
                    plan.band_cols,
                    band_scratch,
                    &dst,
                    rs,
                    compute_stream,
                    |b, b_slice| produce_band(b * plan.band_cols, plan.band_cols, b_slice),
                )?;
                return Ok(ok.then_some(dst));
            }
            // Fallback if OVERLAP_4BAND_MAX_CHUNK_BYTES is ever smaller than 8192 * 1024 * 2 B.
            let (b0, b1) = scratch_2band(out_rows)?;
            let ok0 = self.run_4band_pass(
                rows,
                plan.band_cols,
                band_scratch,
                &b0,
                rs,
                compute_stream,
                |b, b_slice| produce_band(b * plan.band_cols, plan.band_cols, b_slice),
            )?;
            if !ok0 {
                return Ok(None);
            }
            let ok1 = self.run_4band_pass(
                rows,
                plan.band_cols,
                band_scratch,
                &b1,
                rs,
                compute_stream,
                |b, b_slice| {
                    produce_band(
                        OVERLAP_BAND_COLS + b * plan.band_cols,
                        plan.band_cols,
                        b_slice,
                    )
                },
            )?;
            if !ok1 {
                return Ok(None);
            }
            stitch_2band_f16(&b0, &b1, out_rows, device).map(Some)
        }

        fn run_4col_flex_pass(
            &self,
            rows: usize,
            band_cols: [usize; OVERLAP_4BAND_COUNT],
            dst: &Tensor,
            rs: Option<RsSlice>,
            compute_stream: cuda_sys::CUstream,
            mut produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
        ) -> Result<bool> {
            let band_bytes = band_cols.map(|c| rows * c * F16_BYTES);
            let Some((scatter_offs, stripe_offs, q_offs)) = self.ar.plan_flex_4band(band_bytes)
            else {
                return Ok(false);
            };
            let dst_ptr = f16_ptr(dst)?;
            let mut band_col_offs = [0usize; OVERLAP_4BAND_COUNT];
            let mut full_cols = 0usize;
            for (b, &cols) in band_cols.iter().enumerate() {
                band_col_offs[b] = full_cols;
                full_cols += cols;
            }
            let fuse_local_rs = rs
                .is_some_and(|s| self.ar.is_local_rs_slice(rows, s.row_start, s.row_len))
                && band_cols
                    .iter()
                    .all(|&c| c > 0 && c.is_multiple_of(VEC_ALIGN_HALVES))
                && dst_ptr.is_multiple_of(PACK_BYTES as u64);
            let async_add = fuse_local_rs && moe_defer_tail_enabled();
            let tx = self.job_tx.as_ref().expect("glm5 overlap worker active");
            let mut replies: Vec<(usize, usize, bool, std::sync::mpsc::Receiver<Result<bool>>)> =
                Vec::with_capacity(OVERLAP_4BAND_COUNT);
            let drain = |replies: &mut Vec<(
                usize,
                usize,
                bool,
                std::sync::mpsc::Receiver<Result<bool>>,
            )>| {
                for (b, _, _, rx) in replies.drain(..) {
                    let _ = rx.recv();
                    let _ = wait_event(compute_stream, self.ev_done[b]);
                }
                if async_add {
                    unsafe {
                        let _ = cuda_result::stream::synchronize(self.add_stream);
                    }
                }
            };
            let mut col_base = 0usize;
            for (b, &cols) in band_cols.iter().enumerate() {
                let Some(out_ptr) = self.ar.scatter_data_ptr(scatter_offs[b]) else {
                    drain(&mut replies);
                    return Ok(false);
                };
                if let Err(e) = produce_band(col_base, cols, out_ptr) {
                    drain(&mut replies);
                    return Err(e);
                }
                col_base += cols;
                let bytes = band_bytes[b];
                let use_int8 = self.ar.use_int8_for_bytes(bytes);
                if let Err(e) = record_event(self.ev_band_done[b], compute_stream)
                    .and_then(|()| wait_event(self.stage1_stream, self.ev_band_done[b]))
                {
                    drain(&mut replies);
                    return Err(e);
                }
                let s1_ok = match unsafe {
                    self.ar.stage1_flex_f16_raw(
                        out_ptr,
                        bytes,
                        (scatter_offs[b], stripe_offs[b], q_offs[b]),
                        use_int8,
                        self.stage1_stream,
                    )
                } {
                    Ok(v) => v,
                    Err(e) => {
                        drain(&mut replies);
                        return Err(e);
                    }
                };
                if !s1_ok {
                    drain(&mut replies);
                    return Ok(false);
                }
                if let Err(e) = record_event(self.ev_ready[b], self.stage1_stream) {
                    drain(&mut replies);
                    return Err(e);
                }
                let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                let scatter = async_add.then_some(FlexScatterJob {
                    dst_ptr,
                    band_cols: cols,
                    full_cols,
                    col_off: band_col_offs[b],
                });
                let record_add_done = async_add && b + 1 == OVERLAP_4BAND_COUNT;
                if tx
                    .send(Glm5DmaJob {
                        bytes,
                        kind: Glm5DmaKind::Flex {
                            slot: b,
                            stripe_off: stripe_offs[b],
                            q_off: q_offs[b],
                            scatter,
                            record_add_done,
                        },
                        use_int8,
                        reply: rtx,
                    })
                    .is_err()
                {
                    drain(&mut replies);
                    candle_core::bail!("GLM-5.3 4col flex overlap worker send failed");
                }
                replies.push((b, bytes, use_int8, rrx));
            }
            if async_add {
                let mut all_ok = true;
                let mut iter = replies.into_iter();
                while let Some((_, _, _, rx)) = iter.next() {
                    let ok = match rx.recv() {
                        Ok(Ok(v)) => v,
                        Ok(Err(e)) => {
                            for (_, _, _, rem_rx) in iter {
                                let _ = rem_rx.recv();
                            }
                            unsafe {
                                let _ = cuda_result::stream::synchronize(self.add_stream);
                            }
                            return Err(e);
                        }
                        Err(_) => {
                            for (_, _, _, rem_rx) in iter {
                                let _ = rem_rx.recv();
                            }
                            unsafe {
                                let _ = cuda_result::stream::synchronize(self.add_stream);
                            }
                            candle_core::bail!("GLM-5.3 4col flex overlap worker dropped");
                        }
                    };
                    if !ok {
                        all_ok = false;
                    }
                }
                self.add_recorded.store(true, Ordering::Release);
                // Pure forward DAG: add_stream recorded ev_add_done before rx.recv() returned.
                wait_event(compute_stream, self.ev_add_done)?;
                return Ok(all_ok);
            }
            let mut all_ok = true;
            let mut iter = replies.into_iter();
            while let Some((b, bytes, use_int8, rx)) = iter.next() {
                let ok = match rx.recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        return Err(e);
                    }
                    Err(_) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        candle_core::bail!("GLM-5.3 4col flex overlap worker dropped");
                    }
                };
                wait_event(compute_stream, self.ev_done[b])?;
                let added = if !ok {
                    false
                } else if fuse_local_rs {
                    unsafe {
                        self.ar.add_flex_scatter_f16_raw(
                            dst_ptr,
                            bytes,
                            stripe_offs[b],
                            (band_cols[b], full_cols, band_col_offs[b]),
                            use_int8,
                            compute_stream,
                        )?
                    }
                } else {
                    unsafe {
                        self.ar
                            .add_flex_f16_raw(bytes, stripe_offs[b], use_int8, compute_stream)?
                    }
                };
                if !added {
                    all_ok = false;
                }
            }
            if !all_ok {
                return Ok(false);
            }
            if fuse_local_rs {
                return Ok(true);
            }
            let repacked = match rs {
                Some(slice) => unsafe {
                    self.ar.repack_4band_col_flex_rs_f16_raw(
                        dst_ptr,
                        rows,
                        band_cols,
                        stripe_offs,
                        (slice.row_start, slice.row_len),
                        compute_stream,
                    )?
                },
                None => unsafe {
                    self.ar.repack_4band_col_flex_ag_f16_raw(
                        dst_ptr,
                        rows,
                        band_cols,
                        stripe_offs,
                        compute_stream,
                    )?
                },
            };
            Ok(repacked)
        }

        fn run_4row_band_pass(
            &self,
            band_rows: [usize; OVERLAP_4BAND_COUNT],
            dst: &Tensor,
            rs: Option<RsSlice>,
            compute_stream: cuda_sys::CUstream,
            mut produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
        ) -> Result<bool> {
            let row_bytes = OVERLAP_HIDDEN_COLS * F16_BYTES;
            let band_bytes = band_rows.map(|r| r * row_bytes);
            let Some((scatter_offs, stripe_offs, q_offs)) = self.ar.plan_flex_4band(band_bytes)
            else {
                return Ok(false);
            };
            let tx = self.job_tx.as_ref().expect("glm5 overlap worker active");
            let mut replies: Vec<(usize, usize, bool, std::sync::mpsc::Receiver<Result<bool>>)> =
                Vec::with_capacity(OVERLAP_4BAND_COUNT);
            let drain = |replies: &mut Vec<(
                usize,
                usize,
                bool,
                std::sync::mpsc::Receiver<Result<bool>>,
            )>| {
                for (b, _, _, rx) in replies.drain(..) {
                    let _ = rx.recv();
                    let _ = wait_event(compute_stream, self.ev_done[b]);
                }
            };
            let mut row_start = 0usize;
            for (b, &n_rows) in band_rows.iter().enumerate() {
                let Some(out_ptr) = self.ar.scatter_data_ptr(scatter_offs[b]) else {
                    drain(&mut replies);
                    return Ok(false);
                };
                if let Err(e) = produce_band(row_start, n_rows, out_ptr) {
                    drain(&mut replies);
                    return Err(e);
                }
                row_start += n_rows;
                let bytes = band_bytes[b];
                let use_int8 = self.ar.use_int8_for_bytes(bytes);
                if let Err(e) = record_event(self.ev_band_done[b], compute_stream)
                    .and_then(|()| wait_event(self.stage1_stream, self.ev_band_done[b]))
                {
                    drain(&mut replies);
                    return Err(e);
                }
                let s1_ok = match unsafe {
                    self.ar.stage1_flex_f16_raw(
                        out_ptr,
                        bytes,
                        (scatter_offs[b], stripe_offs[b], q_offs[b]),
                        use_int8,
                        self.stage1_stream,
                    )
                } {
                    Ok(v) => v,
                    Err(e) => {
                        drain(&mut replies);
                        return Err(e);
                    }
                };
                if !s1_ok {
                    drain(&mut replies);
                    return Ok(false);
                }
                if let Err(e) = record_event(self.ev_ready[b], self.stage1_stream) {
                    drain(&mut replies);
                    return Err(e);
                }
                let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                if tx
                    .send(Glm5DmaJob {
                        bytes,
                        kind: Glm5DmaKind::Flex {
                            slot: b,
                            stripe_off: stripe_offs[b],
                            q_off: q_offs[b],
                            scatter: None,
                            record_add_done: false,
                        },
                        use_int8,
                        reply: rtx,
                    })
                    .is_err()
                {
                    drain(&mut replies);
                    candle_core::bail!("GLM-5.3 4row overlap worker send failed");
                }
                replies.push((b, bytes, use_int8, rrx));
            }
            let mut all_ok = true;
            let mut iter = replies.into_iter();
            while let Some((b, bytes, use_int8, rx)) = iter.next() {
                let ok = match rx.recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        return Err(e);
                    }
                    Err(_) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, self.ev_done[rem_b]);
                        }
                        candle_core::bail!("GLM-5.3 4row overlap worker dropped");
                    }
                };
                wait_event(compute_stream, self.ev_done[b])?;
                if !ok
                    || !unsafe {
                        self.ar
                            .add_flex_f16_raw(bytes, stripe_offs[b], use_int8, compute_stream)?
                    }
                {
                    all_ok = false;
                }
            }
            if !all_ok {
                return Ok(false);
            }
            let dst_ptr = f16_ptr(dst)?;
            let repacked = match rs {
                Some(slice) => unsafe {
                    self.ar.repack_4band_row_flex_rs_f16_raw(
                        dst_ptr,
                        band_rows,
                        stripe_offs,
                        OVERLAP_HIDDEN_COLS,
                        (slice.row_start, slice.row_len),
                        compute_stream,
                    )?
                },
                None => unsafe {
                    self.ar.repack_4band_row_flex_ag_f16_raw(
                        dst_ptr,
                        band_rows,
                        stripe_offs,
                        OVERLAP_HIDDEN_COLS,
                        compute_stream,
                    )?
                },
            };
            Ok(repacked)
        }

        fn submit_dma(
            &self,
            bytes: usize,
            slot: i32,
            four_band: bool,
            use_int8: bool,
            compute_stream: cuda_sys::CUstream,
        ) -> Result<std::sync::mpsc::Receiver<Result<bool>>> {
            record_event(self.ev_ready[slot as usize], compute_stream)?;
            let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
            let tx = self.job_tx.as_ref().expect("glm5 overlap worker active");
            let kind = if four_band {
                Glm5DmaKind::FourBand(slot)
            } else {
                Glm5DmaKind::Band(slot)
            };
            if tx
                .send(Glm5DmaJob {
                    bytes,
                    kind,
                    use_int8,
                    reply: rtx,
                })
                .is_err()
            {
                candle_core::bail!("GLM-5.3 overlap worker send failed");
            }
            Ok(rrx)
        }

        fn wait_dma(
            &self,
            slot: usize,
            rx: std::sync::mpsc::Receiver<Result<bool>>,
            compute_stream: cuda_sys::CUstream,
        ) -> Result<bool> {
            let ok = match rx.recv() {
                Ok(res) => res?,
                Err(_) => candle_core::bail!("GLM-5.3 overlap worker dropped"),
            };
            wait_event(compute_stream, self.ev_done[slot])?;
            Ok(ok)
        }
    }

    struct RawOverlapHandles {
        context: Arc<CudaContext>,
        sec_comm: nccl_sys::ncclComm_t,
        comm_stream: cuda_sys::CUstream,
        ev_b0_ready: cuda_sys::CUevent,
        ev_b1_ready: cuda_sys::CUevent,
        ev_comm_done: cuda_sys::CUevent,
    }

    impl Drop for RawOverlapHandles {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            if !self.comm_stream.is_null() {
                unsafe {
                    let _ = cuda_sys::cuStreamSynchronize(self.comm_stream);
                }
            }
            for ev in [self.ev_b0_ready, self.ev_b1_ready, self.ev_comm_done] {
                if !ev.is_null() {
                    unsafe {
                        let _ = cuda_result::event::destroy(ev);
                    }
                }
            }
            if !self.comm_stream.is_null() {
                unsafe {
                    let _ = cuda_result::stream::destroy(self.comm_stream);
                }
            }
            if !self.sec_comm.is_null() {
                unsafe {
                    let _ = nccl_result::comm_abort(self.sec_comm);
                }
            }
        }
    }

    unsafe impl Send for RawOverlapHandles {}

    // Field order matters: ce_worker drops before island_comm and band buffers.
    struct OverlapState {
        ce_worker: Option<Glm5CeWorker>,
        island_comm: Option<Arc<mistralrs_quant::DualIslandStreamComm>>,
        band0: Option<Tensor>,
        band1: Option<Tensor>,
        band_cap_rows: usize,
        band4: Option<Tensor>,
        rs_out: Option<Tensor>,
        rs_out_cap_rows: usize,
        moe_half0: Option<Tensor>,
        moe_half0_cap_rows: usize,
    }

    unsafe impl Send for OverlapState {}

    fn ensure_row_buf(
        buf: &mut Option<Tensor>,
        cap_rows: &mut usize,
        rows: usize,
        max_rows: usize,
        device: &Device,
    ) -> Result<Tensor> {
        if *cap_rows < rows || buf.is_none() {
            let cap = rows
                .next_multiple_of(BAND_ALLOC_QUANTUM_ROWS)
                .min(max_rows)
                .max(rows);
            *buf = Some(Tensor::zeros(
                (cap, OVERLAP_HIDDEN_COLS),
                DType::F16,
                device,
            )?);
            *cap_rows = cap;
        }
        buf.as_ref().expect("row buf allocated").narrow(0, 0, rows)
    }

    fn ensure_2band_scratch(
        band0: &mut Option<Tensor>,
        band1: &mut Option<Tensor>,
        cap_rows: &mut usize,
        rows: usize,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        if *cap_rows < rows || band0.is_none() || band1.is_none() {
            let cap = rows
                .next_multiple_of(BAND_ALLOC_QUANTUM_ROWS)
                .min(OVERLAP_MAX_ROWS)
                .max(rows);
            *band0 = Some(Tensor::zeros((cap, OVERLAP_BAND_COLS), DType::F16, device)?);
            *band1 = Some(Tensor::zeros((cap, OVERLAP_BAND_COLS), DType::F16, device)?);
            *cap_rows = cap;
        }
        let b0 = band0
            .as_ref()
            .expect("band0 allocated")
            .narrow(0, 0, rows)?;
        let b1 = band1
            .as_ref()
            .expect("band1 allocated")
            .narrow(0, 0, rows)?;
        Ok((b0, b1))
    }

    struct CommInFlightGuard {
        stream: cuda_sys::CUstream,
        armed: bool,
    }

    impl CommInFlightGuard {
        fn new(stream: cuda_sys::CUstream) -> Self {
            Self {
                stream,
                armed: true,
            }
        }

        fn disarm(&mut self) {
            self.armed = false;
        }
    }

    impl Drop for CommInFlightGuard {
        fn drop(&mut self) {
            if self.armed && !self.stream.is_null() {
                unsafe {
                    let _ = cuda_sys::cuStreamSynchronize(self.stream);
                }
            }
        }
    }

    struct BandGemm<'a> {
        cuda: &'a CudaDevice,
        x2d: &'a Tensor,
        w_band: &'a Tensor,
        out_band: &'a Tensor,
        rows: usize,
        k: usize,
    }

    fn launch_band_gemm(g: &BandGemm<'_>) -> Result<()> {
        let m = g.w_band.dim(0)? as i32;
        let n = g.rows as i32;
        let k = g.k as i32;
        unsafe {
            gemm_ex(
                *g.cuda.cublas_handle().handle(),
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                m,
                n,
                k,
                std::ptr::from_ref(&GEMM_ALPHA).cast::<c_void>(),
                f16_ptr(g.w_band)? as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                k,
                f16_ptr(g.x2d)? as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                k,
                std::ptr::from_ref(&GEMM_BETA).cast::<c_void>(),
                f16_ptr(g.out_band)? as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                m,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .w()
    }

    fn record_event(ev: cuda_sys::CUevent, stream: cuda_sys::CUstream) -> Result<()> {
        unsafe { cuda_result::event::record(ev, stream) }.map_err(candle_core::Error::wrap)
    }

    fn wait_event(stream: cuda_sys::CUstream, ev: cuda_sys::CUevent) -> Result<()> {
        unsafe {
            cuda_result::stream::wait_event(
                stream,
                ev,
                cuda_sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        }
        .map_err(candle_core::Error::wrap)
    }

    fn all_reduce_f16_inplace(
        band: &Tensor,
        elems: usize,
        island_comm: Option<&mistralrs_quant::DualIslandStreamComm>,
        comm: nccl_sys::ncclComm_t,
        stream: cuda_sys::CUstream,
    ) -> Result<()> {
        let ptr = f16_ptr(band)?;
        if let Some(island) = island_comm {
            if unsafe { island.all_reduce_f16_inplace_raw(ptr, elems, stream)? } {
                return Ok(());
            }
        }
        unsafe {
            nccl_result::all_reduce(
                ptr as *const c_void,
                ptr as *mut c_void,
                elems,
                nccl_sys::ncclDataType_t::ncclFloat16,
                nccl_sys::ncclRedOp_t::ncclSum,
                comm,
                stream.cast(),
            )
        }
        .map(|_| ())
        .map_err(|e| candle_core::Error::debug(e.0))
    }

    fn is_capturing(cuda: &CudaDevice) -> Result<bool> {
        let status = cuda
            .cuda_stream()
            .capture_status()
            .map_err(candle_core::Error::wrap)?;
        Ok(status != cuda_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    fn gather_records(
        comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
        device: &Device,
        record: &[u8; GATHER_RECORD_BYTES],
    ) -> Result<Vec<[u8; GATHER_RECORD_BYTES]>> {
        let stream = device.as_cuda_device()?.cuda_stream();
        let padded_len = GATHER_RECORD_BYTES.next_multiple_of(GATHER_ALIGN_BYTES);
        let mut padded = vec![0u8; padded_len];
        padded[..GATHER_RECORD_BYTES].copy_from_slice(record);
        let send = stream
            .clone_htod(&padded)
            .map_err(candle_core::Error::wrap)?;
        let mut recv = stream
            .alloc_zeros::<u8>(padded_len * comm.world_size())
            .map_err(candle_core::Error::wrap)?;
        comm.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = stream.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks_exact(padded_len)
            .map(|chunk| {
                let mut out = [0u8; GATHER_RECORD_BYTES];
                out.copy_from_slice(&chunk[..GATHER_RECORD_BYTES]);
                out
            })
            .collect())
    }

    fn create_event_untracked() -> Result<cuda_sys::CUevent> {
        cuda_result::event::create(cuda_sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(candle_core::Error::wrap)
    }

    fn create_high_priority_stream() -> Result<cuda_sys::CUstream> {
        let mut least: core::ffi::c_int = 0;
        let mut greatest: core::ffi::c_int = 0;
        let mut stream: cuda_sys::CUstream = std::ptr::null_mut();
        let rc = unsafe {
            let pr = cuda_sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest);
            if pr == cuda_sys::CUresult::CUDA_SUCCESS {
                cuda_sys::cuStreamCreateWithPriority(
                    &mut stream,
                    cuda_sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                    greatest,
                )
            } else {
                pr
            }
        };
        if rc == cuda_sys::CUresult::CUDA_SUCCESS && !stream.is_null() {
            return Ok(stream);
        }
        cuda_result::stream::create(cuda_result::stream::StreamKind::NonBlocking)
            .map_err(candle_core::Error::wrap)
    }

    struct CachedEngine {
        comm: Weak<Comm>,
        ordinal: usize,
        engine: Arc<CommOverlapEngine>,
    }

    static ENGINE_CACHE: OnceLock<Mutex<Vec<CachedEngine>>> = OnceLock::new();

    fn u32_ptr(t: &Tensor) -> Result<u64> {
        use candle_core::{cuda_backend::cudarc::driver::DevicePtr, Storage};

        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            candle_core::bail!("expected a CUDA tensor");
        };
        let slice = storage.as_cuda_slice::<u32>()?;
        let ptr = slice
            .slice(layout.start_offset()..)
            .device_ptr(slice.stream())
            .0;
        Ok(ptr)
    }

    pub struct AsyncAllGatherU32<'a> {
        _guard: std::sync::MutexGuard<'a, RawOverlapHandles>,
        _send: Tensor,
        recv: Tensor,
        ev_done: cuda_sys::CUevent,
        compute_stream: cuda_sys::CUstream,
        inflight: CommInFlightGuard,
    }

    impl AsyncAllGatherU32<'_> {
        pub fn finish(mut self) -> Result<Tensor> {
            wait_event(self.compute_stream, self.ev_done)?;
            self.inflight.disarm();
            Ok(self.recv)
        }
    }

    pub struct CommOverlapEngine {
        world_size: usize,
        ordinal: usize,
        has_ce_worker: bool,
        // Drop handles before state so sec_comm/comm_stream tear down before buffers.
        handles: Mutex<RawOverlapHandles>,
        state: Mutex<OverlapState>,
    }

    impl CommOverlapEngine {
        pub fn for_comm(comm: &Arc<Comm>, device: &Device) -> Result<Option<Arc<Self>>> {
            if !crate::v100::enabled()
                || !device.is_cuda()
                || comm.world_size() <= 1
                || comm_overlap_mode() == CommOverlapMode::Off
            {
                return Ok(None);
            }
            let Comm::Nccl(nccl_comm) = comm.as_ref() else {
                return Ok(None);
            };
            let cuda = device.as_cuda_device()?;
            let ordinal = cuda.cuda_stream().context().ordinal();
            let cache = ENGINE_CACHE.get_or_init(|| Mutex::new(Vec::new()));
            {
                let mut entries = cache.lock().expect("comm_overlap cache poisoned");
                entries.retain(|e| e.comm.strong_count() > 0);
                if let Some(hit) = entries.iter().find(|e| {
                    e.ordinal == ordinal
                        && e.comm
                            .upgrade()
                            .is_some_and(|existing| Arc::ptr_eq(&existing, comm))
                }) {
                    return Ok(Some(Arc::clone(&hit.engine)));
                }
            }
            let Some(engine) = Self::init_nccl(comm, nccl_comm.inner(), device)? else {
                return Ok(None);
            };
            let engine = Arc::new(engine);
            {
                let mut entries = cache.lock().expect("comm_overlap cache poisoned");
                entries.push(CachedEngine {
                    comm: Arc::downgrade(comm),
                    ordinal,
                    engine: Arc::clone(&engine),
                });
            }
            Ok(Some(engine))
        }

        fn init_nccl(
            comm: &Arc<Comm>,
            base_comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
            device: &Device,
        ) -> Result<Option<Self>> {
            let cuda = device.as_cuda_device()?;
            let context = cuda.cuda_stream().context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let ordinal = context.ordinal();
            let rank = base_comm.rank();
            let world_size = base_comm.world_size();

            let mut record = [0u8; GATHER_RECORD_BYTES];
            record[0] = RECORD_ELIGIBLE_TAG;
            if rank == 0 {
                let uid =
                    nccl_result::get_uniqueid().map_err(|e| candle_core::Error::debug(e.0))?;
                for (dst, &ch) in record[1..].iter_mut().zip(uid.internal.iter()) {
                    *dst = ch as u8;
                }
            }
            let gathered = gather_records(base_comm, device, &record)?;
            if gathered.len() != world_size || gathered.iter().any(|r| r[0] != RECORD_ELIGIBLE_TAG)
            {
                return Ok(None);
            }

            let mut internal = [0 as core::ffi::c_char; NCCL_UNIQUE_ID_BYTES];
            for (dst, &b) in internal.iter_mut().zip(gathered[0][1..].iter()) {
                *dst = b as core::ffi::c_char;
            }
            let unique_id = nccl_sys::ncclUniqueId { internal };

            let mut handles = RawOverlapHandles {
                context,
                sec_comm: std::ptr::null_mut(),
                comm_stream: std::ptr::null_mut(),
                ev_b0_ready: std::ptr::null_mut(),
                ev_b1_ready: std::ptr::null_mut(),
                ev_comm_done: std::ptr::null_mut(),
            };
            unsafe {
                nccl_result::comm_init_rank(
                    &mut handles.sec_comm,
                    world_size as i32,
                    unique_id,
                    rank as i32,
                )
            }
            .map_err(|e| candle_core::Error::debug(e.0))?;
            handles.comm_stream = create_high_priority_stream()?;
            handles.ev_b0_ready = create_event_untracked()?;
            handles.ev_b1_ready = create_event_untracked()?;
            handles.ev_comm_done = create_event_untracked()?;

            let worker_ctx = Arc::clone(&handles.context);
            // A 4-GPU NVLink2 island sub-comm uses direct P2P push AR, never a 2x2 PCIe dual-island.
            let island_comm = if world_size == 4 && comm.v100_gather_peers().is_some() {
                None
            } else {
                mistralrs_quant::DualIslandStreamComm::for_comm(comm, device)?.map(Arc::new)
            };
            let ce_worker = match &island_comm {
                Some(ic) => Some(Glm5CeWorker::new(Arc::clone(ic), worker_ctx)?),
                None => None,
            };
            let band4 = if ce_worker.is_some() {
                Some(Tensor::zeros(
                    (OVERLAP_4BAND_SCRATCH_HALVES,),
                    DType::F16,
                    device,
                )?)
            } else {
                None
            };
            cuda.synchronize().map_err(candle_core::Error::wrap)?;

            let has_ce_worker = ce_worker.is_some();
            Ok(Some(Self {
                world_size,
                ordinal,
                has_ce_worker,
                handles: Mutex::new(handles),
                state: Mutex::new(OverlapState {
                    ce_worker,
                    island_comm,
                    band0: None,
                    band1: None,
                    band_cap_rows: 0,
                    band4,
                    rs_out: None,
                    rs_out_cap_rows: 0,
                    moe_half0: None,
                    moe_half0_cap_rows: 0,
                }),
            }))
        }

        pub fn admits_shape(&self, rows: usize, hidden: usize) -> bool {
            admits_overlap(comm_overlap_mode(), self.world_size, rows, hidden)
        }

        pub fn has_ce_worker(&self) -> bool {
            self.has_ce_worker
        }

        // Uses sec_comm on comm_stream without touching self.state, covering both TP8 and Island-TP4 world=4.
        pub fn start_all_gather_u32(
            &self,
            send: &Tensor,
            world: usize,
        ) -> Result<Option<AsyncAllGatherU32<'_>>> {
            if world != self.world_size || send.dtype() != DType::U32 || !send.is_contiguous() {
                return Ok(None);
            }
            let (rows, cols) = send.dims2()?;
            let cuda = send.device().as_cuda_device()?;
            if cuda.cuda_stream().context().ordinal() != self.ordinal || is_capturing(cuda)? {
                return Ok(None);
            }
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let compute_stream = cuda.cuda_stream().cu_stream();
            let guard = self.handles.lock().expect("comm_overlap handles poisoned");
            // Safety: ncclAllGather writes every element of recv before ev_comm_done is signaled.
            let recv = unsafe { Tensor::empty((world * rows, cols), DType::U32, send.device())? };
            let send_ptr = u32_ptr(send)?;
            let recv_ptr = u32_ptr(&recv)?;
            record_event(guard.ev_b0_ready, compute_stream)?;
            let inflight = CommInFlightGuard::new(guard.comm_stream);
            wait_event(guard.comm_stream, guard.ev_b0_ready)?;
            let status = unsafe {
                nccl_sys::ncclAllGather(
                    send_ptr as *const c_void,
                    recv_ptr as *mut c_void,
                    send.elem_count(),
                    nccl_sys::ncclDataType_t::ncclUint32,
                    guard.sec_comm,
                    guard.comm_stream.cast(),
                )
            };
            if status != nccl_sys::ncclResult_t::ncclSuccess {
                candle_core::bail!("async ncclAllGather u32 failed with status {status:?}");
            }
            record_event(guard.ev_comm_done, guard.comm_stream)?;
            let ev_done = guard.ev_comm_done;
            Ok(Some(AsyncAllGatherU32 {
                _guard: guard,
                _send: send.clone(),
                recv,
                ev_done,
                compute_stream,
                inflight,
            }))
        }

        pub fn supports_4row_band(&self, rows: usize, hidden: usize, device: &Device) -> bool {
            if !self.admits_shape(rows, hidden) || plan_4row_bands(rows).is_none() {
                return false;
            }
            let Ok(cuda) = device.as_cuda_device() else {
                return false;
            };
            if cuda.cuda_stream().context().ordinal() != self.ordinal
                || is_capturing(cuda).unwrap_or(true)
            {
                return false;
            }
            let state = self.state.lock().expect("comm_overlap state poisoned");
            state.ce_worker.is_some()
        }

        pub fn admits_moe(&self, x: &Tensor, gate: &dyn QuantMethod) -> bool {
            let Ok((b, s, h)) = x.dims3() else {
                return false;
            };
            let Ok(cuda) = x.device().as_cuda_device() else {
                return false;
            };
            cuda.cuda_stream().context().ordinal() == self.ordinal
                && gate.v100_nvfp4_experts().is_some()
                && self.admits_shape(b * s, h)
        }

        /// Pipelines four row bands directly into `scatter_data` so bands 0..2 PCIe DMAs hide behind bands 1..3 compute.
        pub fn overlap_4row_band_allreduce(
            &self,
            rows: usize,
            device: &Device,
            out_dtype: DType,
            out_rank3: bool,
            produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
        ) -> Result<Option<Tensor>> {
            self.overlap_4row_band_allreduce_profiled(
                rows,
                RowBandProfile::MlaGeometric,
                device,
                out_dtype,
                out_rank3,
                produce_band,
            )
        }

        pub fn overlap_4row_band_allreduce_profiled(
            &self,
            rows: usize,
            profile: RowBandProfile,
            device: &Device,
            out_dtype: DType,
            out_rank3: bool,
            produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
        ) -> Result<Option<Tensor>> {
            if !self.admits_shape(rows, OVERLAP_HIDDEN_COLS) {
                return Ok(None);
            }
            let Some(band_rows) = plan_4row_bands_for(rows, profile) else {
                return Ok(None);
            };
            let cuda = device.as_cuda_device()?;
            if cuda.cuda_stream().context().ordinal() != self.ordinal || is_capturing(cuda)? {
                return Ok(None);
            }
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let compute_stream = cuda.cuda_stream().cu_stream();
            let rs = rs_scope::match_active(rows);
            let mut state = self.state.lock().expect("comm_overlap state poisoned");
            let OverlapState {
                ce_worker,
                rs_out,
                rs_out_cap_rows,
                ..
            } = &mut *state;
            let Some(ce) = ce_worker.as_ref() else {
                return Ok(None);
            };
            let out_rows = rs.map_or(rows, |s| s.row_len);
            if rs.is_some() && *rs_out_cap_rows < out_rows {
                ce.sync_add_done();
            }
            let dst = if rs.is_some() {
                ensure_row_buf(rs_out, rs_out_cap_rows, out_rows, OVERLAP_MAX_ROWS, device)?
            } else {
                unsafe { Tensor::empty((out_rows, OVERLAP_HIDDEN_COLS), DType::F16, device)? }
            };
            let ok = ce.run_4row_band_pass(band_rows, &dst, rs, compute_stream, produce_band)?;
            drop(state);
            if !ok {
                return Ok(None);
            }
            if let Some(rs_slice) = rs {
                rs_scope::mark_hit();
                let shaped = if out_rank3 {
                    dst.reshape((1, rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                } else {
                    dst.reshape((rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                };
                return shaped.to_dtype(out_dtype).map(Some);
            }
            let shaped = if out_rank3 {
                dst.reshape((1, rows, OVERLAP_HIDDEN_COLS))?
            } else {
                dst.reshape((rows, OVERLAP_HIDDEN_COLS))?
            };
            shaped.to_dtype(out_dtype).map(Some)
        }

        /// Runs MoE in two row-halves: Half 0 full down DMA hides behind Half 1 route+shared+gate_up,
        /// and Half 1 down Col-0 DMA hides behind Col-1 down.
        pub fn overlap_moe_2half_allreduce(
            &self,
            ctx: &Moe2HalfCtx<'_>,
            mut build_half: impl FnMut(usize, usize) -> Result<(Tensor, Tensor, Tensor)>,
        ) -> Result<Option<Tensor>> {
            let (rows, hidden) = ctx.x2d.dims2()?;
            if !moe_2half_enabled()
                || rows < moe_2half_min_rows()
                || !self.admits_shape(rows, hidden)
            {
                return Ok(None);
            }
            let cuda = ctx.x2d.device().as_cuda_device()?;
            if cuda.cuda_stream().context().ordinal() != self.ordinal || is_capturing(cuda)? {
                return Ok(None);
            }
            let Some((gate_w, _, _)) = ctx.gate.v100_nvfp4_experts() else {
                return Ok(None);
            };
            let (experts, inter, _) = gate_w.dims3()?;
            let half_rows = rows / 2;
            let h1_rows = rows - half_rows;
            let h0_col_bytes = half_rows * OVERLAP_BAND_COLS * F16_BYTES;
            let h1_col_bytes = h1_rows * OVERLAP_BAND_COLS * F16_BYTES;
            let band_bytes = [h0_col_bytes, h0_col_bytes, h1_col_bytes, h1_col_bytes];
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let compute_stream = cuda.cuda_stream().cu_stream();
            let rs = rs_scope::match_active(rows);
            let mut state = self.state.lock().expect("comm_overlap state poisoned");
            let OverlapState {
                ce_worker,
                rs_out,
                rs_out_cap_rows,
                ..
            } = &mut *state;
            let Some(ce) = ce_worker.as_ref() else {
                return Ok(None);
            };
            let out_rows_2h = rs.map_or(rows, |s| s.row_len);
            if rs.is_some() && *rs_out_cap_rows < out_rows_2h {
                ce.sync_add_done();
            }
            let Some((scatter_offs, stripe_offs, q_offs)) = ce.ar.plan_flex_4band(band_bytes)
            else {
                return Ok(None);
            };
            let tx = ce.job_tx.as_ref().expect("glm5 overlap worker active");
            let dev = ctx.x2d.device();
            let mut replies: Vec<(usize, usize, bool, std::sync::mpsc::Receiver<Result<bool>>)> =
                Vec::with_capacity(OVERLAP_4BAND_COUNT);
            let drain = |replies: &mut Vec<(
                usize,
                usize,
                bool,
                std::sync::mpsc::Receiver<Result<bool>>,
            )>| {
                for (b, _, _, rx) in replies.drain(..) {
                    let _ = rx.recv();
                    let _ = wait_event(compute_stream, ce.ev_done[b]);
                }
            };
            let submit_band = |b: usize,
                               out_ptr: u64,
                               replies: &mut Vec<(
                usize,
                usize,
                bool,
                std::sync::mpsc::Receiver<Result<bool>>,
            )>|
             -> Result<bool> {
                let bytes = band_bytes[b];
                let use_int8 = ce.ar.use_int8_for_bytes(bytes);
                if let Err(e) = record_event(ce.ev_band_done[b], compute_stream)
                    .and_then(|()| wait_event(ce.stage1_stream, ce.ev_band_done[b]))
                {
                    drain(replies);
                    return Err(e);
                }
                let s1_ok = match unsafe {
                    ce.ar.stage1_flex_f16_raw(
                        out_ptr,
                        bytes,
                        (scatter_offs[b], stripe_offs[b], q_offs[b]),
                        use_int8,
                        ce.stage1_stream,
                    )
                } {
                    Ok(v) => v,
                    Err(e) => {
                        drain(replies);
                        return Err(e);
                    }
                };
                if !s1_ok {
                    drain(replies);
                    return Ok(false);
                }
                if let Err(e) = record_event(ce.ev_ready[b], ce.stage1_stream) {
                    drain(replies);
                    return Err(e);
                }
                let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                if tx
                    .send(Glm5DmaJob {
                        bytes,
                        kind: Glm5DmaKind::Flex {
                            slot: b,
                            stripe_off: stripe_offs[b],
                            q_off: q_offs[b],
                            scatter: None,
                            record_add_done: false,
                        },
                        use_int8,
                        reply: rtx,
                    })
                    .is_err()
                {
                    drain(replies);
                    candle_core::bail!("GLM-5.3 2halfx2col overlap worker send failed");
                }
                replies.push((b, bytes, use_int8, rrx));
                Ok(true)
            };

            // Half 0: dispatch + gate_up + 2 col bands written directly to scatter_data -> stage1_stream + DMA.
            let (w0, ids0, sh0) = build_half(0, half_rows)?;
            let (_, topk) = ids0.dims2()?;
            let shape0 = PrefillShape {
                tokens: half_rows,
                topk,
                experts,
                hidden,
                inter,
            };
            if !shape0.supported() {
                return Ok(None);
            }
            let x0 = ctx.x2d.narrow(0, 0, half_rows)?.contiguous()?;
            let m0 = Glm5MoePrefill {
                gate: ctx.gate,
                up: ctx.up,
                down: ctx.down,
                x: &x0,
                ids: &ids0,
                weights: &w0,
                shared: &sh0,
                swiglu_limit: ctx.swiglu_limit,
                expert_base: ctx.expert_base,
                expert_stride: ctx.expert_stride,
            };
            {
                let lease0 = WorkspaceLease::checkout(dev, &shape0)?;
                let (tables0, sorted0, act0) = lease0.views(&shape0)?;
                let Some(pass0) = PrefillPass::build(&m0, None, Some((tables0, sorted0)))? else {
                    return Ok(None);
                };
                pass0.dispatch()?;
                pass0.gate_up_into(&act0)?;
                for b in 0..2 {
                    let Some(out_ptr) = ce.ar.scatter_data_ptr(scatter_offs[b]) else {
                        drain(&mut replies);
                        return Ok(None);
                    };
                    if let Err(e) = unsafe {
                        pass0.down_band_from_shared_into_raw(
                            &act0,
                            out_ptr,
                            b * OVERLAP_BAND_COLS,
                            OVERLAP_BAND_COLS,
                        )
                    } {
                        drain(&mut replies);
                        return Err(e);
                    }
                    if !submit_band(b, out_ptr, &mut replies)? {
                        return Ok(None);
                    }
                }
            }
            drop((w0, ids0, sh0, x0));

            // Half 1: gate_up overlaps half 0 DMA, then 2 col bands overlap behind band 2 DMA.
            let (w1, ids1, sh1) = match build_half(half_rows, h1_rows) {
                Ok(v) => v,
                Err(e) => {
                    drain(&mut replies);
                    return Err(e);
                }
            };
            let shape1 = PrefillShape {
                tokens: h1_rows,
                topk,
                experts,
                hidden,
                inter,
            };
            if !shape1.supported() {
                drain(&mut replies);
                return Ok(None);
            }
            let x1 = match ctx
                .x2d
                .narrow(0, half_rows, h1_rows)
                .and_then(|t| t.contiguous())
            {
                Ok(v) => v,
                Err(e) => {
                    drain(&mut replies);
                    return Err(e);
                }
            };
            let m1 = Glm5MoePrefill {
                gate: ctx.gate,
                up: ctx.up,
                down: ctx.down,
                x: &x1,
                ids: &ids1,
                weights: &w1,
                shared: &sh1,
                swiglu_limit: ctx.swiglu_limit,
                expert_base: ctx.expert_base,
                expert_stride: ctx.expert_stride,
            };
            {
                let lease1 = match WorkspaceLease::checkout(dev, &shape1) {
                    Ok(v) => v,
                    Err(e) => {
                        drain(&mut replies);
                        return Err(e);
                    }
                };
                let (tables1, sorted1, act1) = match lease1.views(&shape1) {
                    Ok(v) => v,
                    Err(e) => {
                        drain(&mut replies);
                        return Err(e);
                    }
                };
                let Some(pass1) = (match PrefillPass::build(&m1, None, Some((tables1, sorted1))) {
                    Ok(v) => v,
                    Err(e) => {
                        drain(&mut replies);
                        return Err(e);
                    }
                }) else {
                    drain(&mut replies);
                    return Ok(None);
                };
                if let Err(e) = pass1.dispatch().and_then(|()| pass1.gate_up_into(&act1)) {
                    drain(&mut replies);
                    return Err(e);
                }
                for b in 0..2 {
                    let slot = 2 + b;
                    let Some(out_ptr) = ce.ar.scatter_data_ptr(scatter_offs[slot]) else {
                        drain(&mut replies);
                        return Ok(None);
                    };
                    if let Err(e) = unsafe {
                        pass1.down_band_from_shared_into_raw(
                            &act1,
                            out_ptr,
                            b * OVERLAP_BAND_COLS,
                            OVERLAP_BAND_COLS,
                        )
                    } {
                        drain(&mut replies);
                        return Err(e);
                    }
                    if !submit_band(slot, out_ptr, &mut replies)? {
                        return Ok(None);
                    }
                }
            }
            drop((w1, ids1, sh1, x1));

            let mut all_ok = true;
            let mut iter = replies.into_iter();
            while let Some((b, bytes, use_int8, rx)) = iter.next() {
                let ok = match rx.recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, ce.ev_done[rem_b]);
                        }
                        return Err(e);
                    }
                    Err(_) => {
                        for (rem_b, _, _, rem_rx) in iter {
                            let _ = rem_rx.recv();
                            let _ = wait_event(compute_stream, ce.ev_done[rem_b]);
                        }
                        candle_core::bail!("GLM-5.3 2halfx2col overlap worker dropped");
                    }
                };
                wait_event(compute_stream, ce.ev_done[b])?;
                if !ok
                    || !unsafe {
                        ce.ar
                            .add_flex_f16_raw(bytes, stripe_offs[b], use_int8, compute_stream)?
                    }
                {
                    all_ok = false;
                }
            }
            if !all_ok {
                return Ok(None);
            }

            let out_rows = rs.map_or(rows, |s| s.row_len);
            let dst = if rs.is_some() {
                ensure_row_buf(rs_out, rs_out_cap_rows, out_rows, OVERLAP_MAX_ROWS, dev)?
            } else {
                unsafe { Tensor::empty((out_rows, OVERLAP_HIDDEN_COLS), DType::F16, dev)? }
            };
            let dst_ptr = f16_ptr(&dst)?;
            let repacked = match rs {
                Some(slice) => unsafe {
                    ce.ar.repack_2half_2col_flex_rs_f16_raw(
                        dst_ptr,
                        rows,
                        half_rows,
                        OVERLAP_HIDDEN_COLS,
                        stripe_offs,
                        (slice.row_start, slice.row_len),
                        compute_stream,
                    )?
                },
                None => unsafe {
                    ce.ar.repack_2half_2col_flex_ag_f16_raw(
                        dst_ptr,
                        rows,
                        half_rows,
                        OVERLAP_HIDDEN_COLS,
                        stripe_offs,
                        compute_stream,
                    )?
                },
            };
            drop(state);
            if !repacked {
                return Ok(None);
            }
            if let Some(rs_slice) = rs {
                rs_scope::mark_hit();
                return dst
                    .reshape((1, rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                    .to_dtype(ctx.x2d.dtype())
                    .map(Some);
            }
            dst.reshape(ctx.out_shape)?
                .to_dtype(ctx.x2d.dtype())
                .map(Some)
        }

        pub fn overlap_moe_down_allreduce_2band(
            &self,
            m: &Glm5MoePrefill<'_>,
            out_shape: (usize, usize, usize),
        ) -> Result<Option<Tensor>> {
            let (rows, hidden) = m.x.dims2()?;
            if !self.admits_shape(rows, hidden) {
                return Ok(None);
            }
            let cuda = m.x.device().as_cuda_device()?;
            if cuda.cuda_stream().context().ordinal() != self.ordinal || is_capturing(cuda)? {
                return Ok(None);
            }
            let (_, topk) = m.ids.dims2()?;
            let Some((gate_w, _, _)) = m.gate.v100_nvfp4_experts() else {
                return Ok(None);
            };
            let (experts, inter, _) = gate_w.dims3()?;
            let shape = PrefillShape {
                tokens: rows,
                topk,
                experts,
                hidden,
                inter,
            };
            if !shape.supported() {
                return Ok(None);
            }
            let lease = WorkspaceLease::checkout(m.x.device(), &shape)?;
            let (tables, sorted, act) = lease.views(&shape)?;
            let Some(pass) = PrefillPass::build(m, None, Some((tables, sorted)))? else {
                return Ok(None);
            };
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let compute_stream = cuda.cuda_stream().cu_stream();
            let bands = two_bands();
            let elems = rows * OVERLAP_BAND_COLS;
            let rs = rs_scope::match_active(rows);
            let mut dispatched = false;

            let mut state = self.state.lock().expect("comm_overlap state poisoned");
            {
                let OverlapState {
                    ce_worker,
                    band4,
                    band0,
                    band1,
                    band_cap_rows,
                    rs_out,
                    rs_out_cap_rows,
                    ..
                } = &mut *state;
                if let Some(ce) = ce_worker.as_ref() {
                    pass.dispatch()?;
                    pass.gate_up_into(&act)?;
                    dispatched = true;
                    let out_rows = rs.map_or(rows, |s| s.row_len);
                    if rs.is_some() && *rs_out_cap_rows < out_rows {
                        ce.sync_add_done();
                    }
                    let dst = if rs.is_some() {
                        ensure_row_buf(
                            rs_out,
                            rs_out_cap_rows,
                            out_rows,
                            OVERLAP_MAX_ROWS,
                            m.x.device(),
                        )?
                    } else {
                        unsafe {
                            Tensor::empty(
                                (out_rows, OVERLAP_HIDDEN_COLS),
                                DType::F16,
                                m.x.device(),
                            )?
                        }
                    };
                    if ce.run_4col_flex_pass(
                        rows,
                        OVERLAP_4COL_FLEX_BANDS,
                        &dst,
                        rs,
                        compute_stream,
                        |col_base, cols, out_ptr| unsafe {
                            pass.down_band_from_shared_into_raw(&act, out_ptr, col_base, cols)
                        },
                    )? {
                        drop(state);
                        if let Some(rs_slice) = rs {
                            rs_scope::mark_hit();
                            return dst
                                .reshape((1, rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                                .to_dtype(m.x.dtype())
                                .map(Some);
                        }
                        return dst.reshape(out_shape)?.to_dtype(m.x.dtype()).map(Some);
                    }
                    if let Some(band4) = band4.as_ref() {
                        if let Some(stitched) = ce.run_4band_full(
                            rows,
                            band4,
                            |out_rows| {
                                ensure_2band_scratch(
                                    band0,
                                    band1,
                                    band_cap_rows,
                                    out_rows,
                                    m.x.device(),
                                )
                            },
                            |out_rows| {
                                ensure_row_buf(
                                    rs_out,
                                    rs_out_cap_rows,
                                    out_rows,
                                    OVERLAP_MAX_ROWS,
                                    m.x.device(),
                                )
                            },
                            rs,
                            m.x.device(),
                            compute_stream,
                            |col_base, cols, b_slice| {
                                pass.down_band_from_shared_into(&DownBand {
                                    act: &act,
                                    band_io: b_slice,
                                    col_base,
                                    cols,
                                })
                            },
                        )? {
                            drop(state);
                            if let Some(rs_slice) = rs {
                                rs_scope::mark_hit();
                                return stitched
                                    .reshape((1, rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                                    .to_dtype(m.x.dtype())
                                    .map(Some);
                            }
                            return stitched.reshape(out_shape)?.to_dtype(m.x.dtype()).map(Some);
                        }
                    }
                }
            }
            let state_ref = &mut *state;
            let (b0, b1) = ensure_2band_scratch(
                &mut state_ref.band0,
                &mut state_ref.band1,
                &mut state_ref.band_cap_rows,
                rows,
                m.x.device(),
            )?;

            if !pass.has_direct_shared_down() {
                split_2band_f16(Some(m.shared), &b0, &b1, SPLIT_UNIT_SCALE)?;
            }
            if !dispatched {
                pass.dispatch()?;
                pass.gate_up_into(&act)?;
            }

            pass.down_band_into(&DownBand {
                act: &act,
                band_io: &b0,
                col_base: bands[0].col_base,
                cols: bands[0].cols,
            })?;
            let handles = self.handles.lock().expect("comm_overlap handles poisoned");
            record_event(handles.ev_b0_ready, compute_stream)?;

            let mut inflight = CommInFlightGuard::new(handles.comm_stream);
            wait_event(handles.comm_stream, handles.ev_b0_ready)?;
            all_reduce_f16_inplace(
                &b0,
                elems,
                state.island_comm.as_deref(),
                handles.sec_comm,
                handles.comm_stream,
            )?;

            pass.down_band_into(&DownBand {
                act: &act,
                band_io: &b1,
                col_base: bands[1].col_base,
                cols: bands[1].cols,
            })?;
            record_event(handles.ev_b1_ready, compute_stream)?;

            wait_event(handles.comm_stream, handles.ev_b1_ready)?;
            all_reduce_f16_inplace(
                &b1,
                elems,
                state.island_comm.as_deref(),
                handles.sec_comm,
                handles.comm_stream,
            )?;
            record_event(handles.ev_comm_done, handles.comm_stream)?;

            wait_event(compute_stream, handles.ev_comm_done)?;
            inflight.disarm();
            drop(handles);

            let stitched = stitch_2band_f16(&b0, &b1, rows, m.x.device())?;
            drop(state);
            drop(pass);
            drop(lease);
            stitched.reshape(out_shape)?.to_dtype(m.x.dtype()).map(Some)
        }

        pub fn overlap_linear_allreduce_2band(
            &self,
            x: &Tensor,
            linear: &dyn QuantMethod,
        ) -> Result<Option<Tensor>> {
            let orig_dims = x.dims().to_vec();
            if !(2..=3).contains(&orig_dims.len()) {
                return Ok(None);
            }
            let k = *orig_dims.last().expect("checked rank");
            let rows: usize = orig_dims[..orig_dims.len() - 1].iter().product();
            if k == 0
                || !k.is_multiple_of(VEC_ALIGN_HALVES)
                || !self.admits_shape(rows, OVERLAP_HIDDEN_COLS)
            {
                return Ok(None);
            }
            enum BandWeight {
                F16(Tensor),
                W8(Arc<crate::models::glm5_next::dense::Glm5NextDense>),
            }

            let cuda = x.device().as_cuda_device()?;
            if cuda.cuda_stream().context().ordinal() != self.ordinal || is_capturing(cuda)? {
                return Ok(None);
            }
            let band_weight = if let Some((weight, None)) = linear.unquant_weight_bias() {
                if weight.dtype() != DType::F16
                    || weight.dims() != [OVERLAP_HIDDEN_COLS, k]
                    || !weight.device().same_device(x.device())
                {
                    return Ok(None);
                }
                BandWeight::F16(aligned_f16(&weight)?)
            } else if let Some(dense) = crate::models::glm5_next::dense::lookup_v100_dense(linear) {
                if !dense.supports_w8_dequant_gemm_no_bias()
                    || dense.out_features() != OVERLAP_HIDDEN_COLS
                    || dense.in_features() != k
                    || !dense.dtype_and_device().1.same_device(x.device())
                    || crate::v100::glm5_dense::dequant_tile_rows(OVERLAP_4BAND_SPLIT_COLS, k) == 0
                {
                    return Ok(None);
                }
                BandWeight::W8(dense)
            } else {
                return Ok(None);
            };
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let compute_stream = cuda.cuda_stream().cu_stream();

            let x2d = aligned_f16(&x.reshape((rows, k))?)?;
            let compute_band = |col_base: usize, cols: usize, out_band: &Tensor| -> Result<()> {
                match &band_weight {
                    BandWeight::F16(weight) => {
                        let w_sub = weight.narrow(0, col_base, cols)?;
                        launch_band_gemm(&BandGemm {
                            cuda,
                            x2d: &x2d,
                            w_band: &w_sub,
                            out_band,
                            rows,
                            k,
                        })
                    }
                    BandWeight::W8(dense) => {
                        let dst_ptr = f16_ptr(out_band)?;
                        let ok = unsafe {
                            dense.w8_dequant_gemm_cols_into_ptr(
                                &x2d, col_base, cols, dst_ptr, cols,
                            )?
                        };
                        if !ok {
                            candle_core::bail!(
                                "w8_dequant_gemm_cols_into_ptr rejected col_base={col_base} cols={cols}"
                            );
                        }
                        Ok(())
                    }
                }
            };
            let bands = two_bands();
            let elems = rows * OVERLAP_BAND_COLS;
            let rs = rs_scope::match_active(rows);

            let mut state = self.state.lock().expect("comm_overlap state poisoned");
            {
                let OverlapState {
                    ce_worker,
                    band4,
                    band0,
                    band1,
                    band_cap_rows,
                    rs_out,
                    rs_out_cap_rows,
                    ..
                } = &mut *state;
                let out_rows = rs.map_or(rows, |s| s.row_len);
                if let (Some(ce), Some(band4)) = (ce_worker.as_ref(), band4.as_ref()) {
                    if rs.is_some() && *rs_out_cap_rows < out_rows {
                        ce.sync_add_done();
                    }
                    if let Some(stitched) = ce.run_4band_full(
                        rows,
                        band4,
                        |out_rows| {
                            ensure_2band_scratch(band0, band1, band_cap_rows, out_rows, x.device())
                        },
                        |out_rows| {
                            ensure_row_buf(
                                rs_out,
                                rs_out_cap_rows,
                                out_rows,
                                OVERLAP_MAX_ROWS,
                                x.device(),
                            )
                        },
                        rs,
                        x.device(),
                        compute_stream,
                        |col_base, cols, b_slice| compute_band(col_base, cols, b_slice),
                    )? {
                        drop(state);
                        if let Some(rs_slice) = rs {
                            rs_scope::mark_hit();
                            let out = if orig_dims.len() == 3 {
                                stitched.reshape((1, rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                            } else {
                                stitched.reshape((rs_slice.row_len, OVERLAP_HIDDEN_COLS))?
                            };
                            return out.to_dtype(x.dtype()).map(Some);
                        }
                        let mut out_dims = orig_dims;
                        *out_dims.last_mut().expect("checked rank") = OVERLAP_HIDDEN_COLS;
                        return stitched.reshape(out_dims)?.to_dtype(x.dtype()).map(Some);
                    }
                }
            }
            let state_ref = &mut *state;
            let (b0, b1) = ensure_2band_scratch(
                &mut state_ref.band0,
                &mut state_ref.band1,
                &mut state_ref.band_cap_rows,
                rows,
                x.device(),
            )?;

            compute_band(bands[0].col_base, bands[0].cols, &b0)?;
            let handles = self.handles.lock().expect("comm_overlap handles poisoned");
            record_event(handles.ev_b0_ready, compute_stream)?;

            let mut inflight = CommInFlightGuard::new(handles.comm_stream);
            wait_event(handles.comm_stream, handles.ev_b0_ready)?;
            all_reduce_f16_inplace(
                &b0,
                elems,
                state.island_comm.as_deref(),
                handles.sec_comm,
                handles.comm_stream,
            )?;

            compute_band(bands[1].col_base, bands[1].cols, &b1)?;
            record_event(handles.ev_b1_ready, compute_stream)?;

            wait_event(handles.comm_stream, handles.ev_b1_ready)?;
            all_reduce_f16_inplace(
                &b1,
                elems,
                state.island_comm.as_deref(),
                handles.sec_comm,
                handles.comm_stream,
            )?;
            record_event(handles.ev_comm_done, handles.comm_stream)?;

            wait_event(compute_stream, handles.ev_comm_done)?;
            inflight.disarm();
            drop(handles);

            let stitched = stitch_2band_f16(&b0, &b1, rows, x.device())?;
            drop(state);

            let mut out_dims = orig_dims;
            *out_dims.last_mut().expect("checked rank") = OVERLAP_HIDDEN_COLS;
            stitched.reshape(out_dims)?.to_dtype(x.dtype()).map(Some)
        }
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
pub use nccl_engine::{AsyncAllGatherU32, CommOverlapEngine};

#[cfg(all(feature = "v100", not(feature = "nccl")))]
pub struct AsyncAllGatherU32<'a>(core::convert::Infallible, core::marker::PhantomData<&'a ()>);

#[cfg(all(feature = "v100", not(feature = "nccl")))]
impl AsyncAllGatherU32<'_> {
    pub fn finish(self) -> Result<Tensor> {
        match self.0 {}
    }
}

#[cfg(all(feature = "v100", not(feature = "nccl")))]
pub struct CommOverlapEngine(core::convert::Infallible);

#[cfg(all(feature = "v100", not(feature = "nccl")))]
impl CommOverlapEngine {
    pub fn for_comm(_comm: &Arc<Comm>, _device: &Device) -> Result<Option<Arc<Self>>> {
        Ok(None)
    }

    pub fn admits_shape(&self, _rows: usize, _hidden: usize) -> bool {
        match self.0 {}
    }

    pub fn has_ce_worker(&self) -> bool {
        match self.0 {}
    }

    pub fn start_all_gather_u32(
        &self,
        _send: &Tensor,
        _world: usize,
    ) -> Result<Option<AsyncAllGatherU32<'_>>> {
        match self.0 {}
    }

    pub fn supports_4row_band(&self, _rows: usize, _hidden: usize, _device: &Device) -> bool {
        match self.0 {}
    }

    pub fn admits_moe(&self, _x: &Tensor, _gate: &dyn QuantMethod) -> bool {
        match self.0 {}
    }

    pub fn overlap_4row_band_allreduce(
        &self,
        _rows: usize,
        _device: &Device,
        _out_dtype: DType,
        _out_rank3: bool,
        _produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
    ) -> Result<Option<Tensor>> {
        match self.0 {}
    }

    pub fn overlap_4row_band_allreduce_profiled(
        &self,
        _rows: usize,
        _profile: RowBandProfile,
        _device: &Device,
        _out_dtype: DType,
        _out_rank3: bool,
        _produce_band: impl FnMut(usize, usize, u64) -> Result<()>,
    ) -> Result<Option<Tensor>> {
        match self.0 {}
    }

    pub fn overlap_moe_2half_allreduce(
        &self,
        _ctx: &Moe2HalfCtx<'_>,
        _build_half: impl FnMut(usize, usize) -> Result<(Tensor, Tensor, Tensor)>,
    ) -> Result<Option<Tensor>> {
        match self.0 {}
    }

    pub fn overlap_moe_down_allreduce_2band(
        &self,
        _m: &Glm5MoePrefill<'_>,
        _out_shape: (usize, usize, usize),
    ) -> Result<Option<Tensor>> {
        match self.0 {}
    }

    pub fn overlap_linear_allreduce_2band(
        &self,
        _x: &Tensor,
        _linear: &dyn QuantMethod,
    ) -> Result<Option<Tensor>> {
        match self.0 {}
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::*;

    const TEST_BLOCK_COLS: usize = 128;
    const TEST_TP_WORLD: usize = 4;
    const TEST_LOCAL_K: usize = 32;
    const TEST_SIM_ROWS: usize = 8;

    #[test]
    fn mode_parsing_and_override_behave_deterministically() {
        assert_eq!(CommOverlapMode::default(), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(None), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("  ")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("auto")), CommOverlapMode::Auto);
        assert_eq!(parse_comm_overlap_mode(Some("AUTO")), CommOverlapMode::Auto);
        assert_eq!(parse_comm_overlap_mode(Some("on")), CommOverlapMode::On);
        assert_eq!(parse_comm_overlap_mode(Some(" 1 ")), CommOverlapMode::On);
        assert_eq!(parse_comm_overlap_mode(Some("True")), CommOverlapMode::On);
        assert_eq!(parse_comm_overlap_mode(Some("YES")), CommOverlapMode::On);
        assert_eq!(parse_comm_overlap_mode(Some("off")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("0")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("false")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("no")), CommOverlapMode::Off);
        assert_eq!(parse_comm_overlap_mode(Some("bogus")), CommOverlapMode::Off);

        assert_eq!(CommOverlapMode::Auto.label(), "auto");
        assert_eq!(CommOverlapMode::On.label(), "on");
        assert_eq!(CommOverlapMode::Off.label(), "off");

        set_comm_overlap_mode_override(Some(CommOverlapMode::Off));
        assert_eq!(comm_overlap_mode(), CommOverlapMode::Off);
        set_comm_overlap_mode_override(Some(CommOverlapMode::On));
        assert_eq!(comm_overlap_mode(), CommOverlapMode::On);
        set_comm_overlap_mode_override(Some(CommOverlapMode::Auto));
        assert_eq!(comm_overlap_mode(), CommOverlapMode::Auto);
        set_comm_overlap_mode_override(None);
    }

    #[test]
    fn band_geometry_and_buffer_budget_match_spec() {
        assert_eq!(PERSISTENT_BAND_BYTES, 64 << 20);
        let bands = two_bands();
        assert_eq!(bands[0].col_base, 0);
        assert_eq!(bands[0].cols, OVERLAP_BAND_COLS);
        assert_eq!(bands[1].col_base, OVERLAP_BAND_COLS);
        assert_eq!(bands[1].cols, OVERLAP_BAND_COLS);
        assert_eq!(bands[1].col_base + bands[1].cols, OVERLAP_HIDDEN_COLS);
        for band in bands {
            assert!(band.col_base.is_multiple_of(TEST_BLOCK_COLS));
            assert!(band.cols.is_multiple_of(TEST_BLOCK_COLS));
        }
    }

    #[test]
    fn four_band_plan_covers_up_to_8192_rows_within_16mib_budget() {
        assert_eq!(plan_4band_passes(0), None);
        assert_eq!(plan_4band_passes(OVERLAP_MAX_ROWS + 1), None);
        for rows in [512usize, 1024, 4096, 5120, 6144, 8192] {
            let p = plan_4band_passes(rows).expect("single-pass 4-band");
            assert_eq!(p.passes, 1, "rows={rows}");
            assert_eq!(p.band_cols, OVERLAP_4BAND_COLS);
            assert_eq!(
                p.passes * OVERLAP_4BAND_COUNT * p.band_cols,
                OVERLAP_HIDDEN_COLS
            );
            assert!(p.band_bytes <= OVERLAP_4BAND_MAX_CHUNK_BYTES);
            assert!(p.band_cols.is_multiple_of(TEST_BLOCK_COLS));
        }
    }

    #[test]
    fn four_row_band_plan_covers_all_valid_row_counts() {
        assert_eq!(plan_4row_bands(0), None);
        assert_eq!(plan_4row_bands(3), None);
        assert_eq!(plan_4row_bands(OVERLAP_MAX_ROWS + 1), None);
        for rows in OVERLAP_4BAND_COUNT..=OVERLAP_MAX_ROWS {
            let b = plan_4row_bands(rows).expect("valid row plan");
            assert_eq!(b.iter().sum::<usize>(), rows, "rows={rows}");
            for &len in &b {
                assert!(len > 0 && len <= OVERLAP_4ROW_MAX_BAND_ROWS, "rows={rows}");
            }
        }
        assert_eq!(plan_4row_bands(8192), Some([3840, 2560, 1280, 512]));
        assert_eq!(
            plan_4row_bands_for(8192, RowBandProfile::KdaBalanced),
            Some([3840, 2560, 1280, 512])
        );
        assert_eq!(
            plan_4row_bands_for(8192, RowBandProfile::DenseEarlyStart),
            Some([1024, 3072, 2560, 1536])
        );
        assert_eq!(plan_4row_bands(5120), Some([2368, 1600, 768, 384]));
        assert_eq!(plan_4row_bands(4096), Some([1920, 1280, 640, 256]));
        assert_eq!(plan_4row_bands(2796), Some([1280, 832, 384, 300]));
        assert_eq!(plan_4row_bands(1024), Some([256, 256, 256, 256]));
        assert_eq!(
            OVERLAP_4COL_FLEX_BANDS.iter().sum::<usize>(),
            OVERLAP_HIDDEN_COLS
        );
    }

    #[cfg(feature = "v100")]
    #[test]
    fn rs_scope_matches_exact_rows_and_restores_on_drop() {
        assert_eq!(rs_scope::match_active(4096), None);
        {
            let guard = CommOverlapRsGuard::enter(RsSlice {
                total_rows: 4096,
                row_start: 1024,
                row_len: 1024,
            });
            assert!(!guard.took_rs());
            assert_eq!(rs_scope::match_active(2048), None);
            assert_eq!(
                rs_scope::match_active(4096),
                Some(RsSlice {
                    total_rows: 4096,
                    row_start: 1024,
                    row_len: 1024,
                })
            );
            rs_scope::mark_hit();
            assert!(guard.took_rs());
        }
        assert_eq!(rs_scope::match_active(4096), None);
    }

    #[test]
    fn admission_checks_rows_world_and_hidden() {
        assert!(!admits_overlap(
            CommOverlapMode::Auto,
            1,
            512,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::Auto,
            4,
            4096,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::Auto,
            8,
            512,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::Auto,
            8,
            4096,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::Auto,
            8,
            8192,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::Auto,
            8,
            8193,
            OVERLAP_HIDDEN_COLS
        ));

        assert!(!admits_overlap(
            CommOverlapMode::On,
            1,
            512,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::On,
            4,
            0,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::On,
            4,
            1,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::On,
            4,
            16,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::On,
            4,
            511,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            2,
            512,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            4,
            512,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            4,
            1024,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            4,
            2048,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            4,
            4096,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(admits_overlap(
            CommOverlapMode::On,
            4,
            8192,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(
            CommOverlapMode::On,
            4,
            8193,
            OVERLAP_HIDDEN_COLS
        ));
        assert!(!admits_overlap(CommOverlapMode::On, 4, 2048, 2048));

        assert!(!admits_overlap(
            CommOverlapMode::Off,
            8,
            4096,
            OVERLAP_HIDDEN_COLS
        ));
    }

    #[test]
    fn split_and_stitch_roundtrip_and_scaling_are_exact() {
        let rows = 3;
        let src: Vec<f16> = (0..rows * OVERLAP_HIDDEN_COLS)
            .map(|i| f16::from_f32(((i % 251) as f32 - 125.0) * 0.03125))
            .collect();

        let (b0, b1) = split_2band_host(&src, rows, 1.0);
        assert_eq!(b0.len(), rows * OVERLAP_BAND_COLS);
        assert_eq!(b1.len(), rows * OVERLAP_BAND_COLS);
        let stitched = stitch_2band_host(&b0, &b1, rows);
        let src_bits: Vec<u16> = src.iter().map(|v| v.to_bits()).collect();
        let dst_bits: Vec<u16> = stitched.iter().map(|v| v.to_bits()).collect();
        assert_eq!(src_bits, dst_bits);

        let (z0, z1) = split_2band_host(&src, rows, 0.0);
        assert!(z0.iter().all(|v| v.to_bits() == 0));
        assert!(z1.iter().all(|v| v.to_bits() == 0));

        let scale = 0.25f32;
        let (s0, s1) = split_2band_host(&src, rows, scale);
        let restitched = stitch_2band_host(&s0, &s1, rows);
        for (&orig, &got) in src.iter().zip(restitched.iter()) {
            let want = f16::from_f32(orig.to_f32() * scale);
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn two_band_linear_allreduce_matches_full_gemm_allreduce_across_tp4() -> Result<()> {
        let dev = Device::Cpu;
        let bands = two_bands();
        let mut full_sum = Tensor::zeros((TEST_SIM_ROWS, OVERLAP_HIDDEN_COLS), DType::F32, &dev)?;
        let mut b0_sum = Tensor::zeros((TEST_SIM_ROWS, OVERLAP_BAND_COLS), DType::F32, &dev)?;
        let mut b1_sum = Tensor::zeros((TEST_SIM_ROWS, OVERLAP_BAND_COLS), DType::F32, &dev)?;

        for rank in 0..TEST_TP_WORLD {
            let x_vals: Vec<f32> = (0..TEST_SIM_ROWS * TEST_LOCAL_K)
                .map(|i| (((i + rank * 37) % 97) as f32 - 48.0) * 0.015625)
                .collect();
            let w_vals: Vec<f32> = (0..OVERLAP_HIDDEN_COLS * TEST_LOCAL_K)
                .map(|i| (((i * 7 + rank * 13) % 89) as f32 - 44.0) * 0.015625)
                .collect();
            let x = Tensor::from_vec(x_vals, (TEST_SIM_ROWS, TEST_LOCAL_K), &dev)?
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?;
            let w = Tensor::from_vec(w_vals, (OVERLAP_HIDDEN_COLS, TEST_LOCAL_K), &dev)?
                .to_dtype(DType::F16)?;

            let y_full = x
                .matmul(&w.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?;
            full_sum = (full_sum + y_full)?;

            let w0 = w.narrow(0, bands[0].col_base, bands[0].cols)?;
            let w1 = w.narrow(0, bands[1].col_base, bands[1].cols)?;
            let y0 = x
                .matmul(&w0.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?;
            let y1 = x
                .matmul(&w1.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::F16)?
                .to_dtype(DType::F32)?;
            b0_sum = (b0_sum + y0)?;
            b1_sum = (b1_sum + y1)?;
        }

        let b0_vec: Vec<f16> = b0_sum.to_dtype(DType::F16)?.flatten_all()?.to_vec1()?;
        let b1_vec: Vec<f16> = b1_sum.to_dtype(DType::F16)?.flatten_all()?.to_vec1()?;
        let stitched = stitch_2band_host(&b0_vec, &b1_vec, TEST_SIM_ROWS);
        let full_vec: Vec<f16> = full_sum.to_dtype(DType::F16)?.flatten_all()?.to_vec1()?;
        let stitched_bits: Vec<u16> = stitched.iter().map(|v| v.to_bits()).collect();
        let full_bits: Vec<u16> = full_vec.iter().map(|v| v.to_bits()).collect();
        assert_eq!(stitched_bits, full_bits);
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn gpu_split_and_stitch_match_host_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        for rows in [OVERLAP_MIN_ROWS, 1024] {
            let host_src: Vec<f16> = (0..rows * OVERLAP_HIDDEN_COLS)
                .map(|i| f16::from_f32(((i % 509) as f32 - 254.0) * 0.015625))
                .collect();
            let src = Tensor::from_vec(host_src.clone(), (rows, OVERLAP_HIDDEN_COLS), &dev)?;
            let b0 = Tensor::zeros((rows, OVERLAP_BAND_COLS), DType::F16, &dev)?;
            let b1 = Tensor::zeros((rows, OVERLAP_BAND_COLS), DType::F16, &dev)?;

            for scale in [1.0f32, 0.375f32, 0.0f32] {
                split_2band_f16(Some(&src), &b0, &b1, scale)?;
                let stitched = stitch_2band_f16(&b0, &b1, rows, &dev)?;
                let got: Vec<f16> = stitched.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
                let (hb0, hb1) = split_2band_host(&host_src, rows, scale);
                let want = stitch_2band_host(&hb0, &hb1, rows);
                let got_bits: Vec<u16> = got.iter().map(|v| v.to_bits()).collect();
                let want_bits: Vec<u16> = want.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got_bits, want_bits, "rows={rows} scale={scale}");
            }
        }
        Ok(())
    }

    #[test]
    fn moe_2half_env_parsing_and_clamping() {
        assert!(!parse_moe_2half_enabled(None));
        assert!(!parse_moe_2half_enabled(Some("")));
        assert!(parse_moe_2half_enabled(Some("1")));
        assert!(parse_moe_2half_enabled(Some("on")));
        assert!(parse_moe_2half_enabled(Some("TRUE")));
        assert!(parse_moe_2half_enabled(Some("yes")));
        assert!(!parse_moe_2half_enabled(Some("0")));
        assert!(!parse_moe_2half_enabled(Some("off")));
        assert!(!parse_moe_2half_enabled(Some("FALSE")));
        assert!(!parse_moe_2half_enabled(Some("no")));

        assert_eq!(parse_moe_2half_min_rows(None), MOE_2HALF_MIN_ROWS);
        assert_eq!(parse_moe_2half_min_rows(Some("")), MOE_2HALF_MIN_ROWS);
        assert_eq!(parse_moe_2half_min_rows(Some("abc")), MOE_2HALF_MIN_ROWS);
        assert_eq!(
            parse_moe_2half_min_rows(Some("512")),
            MOE_2HALF_MIN_ROWS_FLOOR
        );
        assert_eq!(parse_moe_2half_min_rows(Some("1024")), 1024);
        assert_eq!(parse_moe_2half_min_rows(Some(" 2048 ")), 2048);
        assert_eq!(parse_moe_2half_min_rows(Some("6144")), 6144);
    }

    #[test]
    fn four_col_flex_bands_are_pack_aligned_for_fused_scatter() {
        let mut off = 0usize;
        for cols in OVERLAP_4COL_FLEX_BANDS {
            assert!(cols > 0);
            assert_eq!((cols * F16_BYTES) % 16, 0);
            off += cols;
        }
        assert_eq!(off, OVERLAP_HIDDEN_COLS);
        assert!(parse_moe_defer_tail_enabled(None));
        assert!(parse_moe_defer_tail_enabled(Some("")));
        assert!(parse_moe_defer_tail_enabled(Some("1")));
        assert!(parse_moe_defer_tail_enabled(Some("on")));
        assert!(!parse_moe_defer_tail_enabled(Some("0")));
        assert!(!parse_moe_defer_tail_enabled(Some("off")));
        assert!(!parse_moe_defer_tail_enabled(Some("FALSE")));
        assert!(!parse_moe_defer_tail_enabled(Some("no")));
    }
}
