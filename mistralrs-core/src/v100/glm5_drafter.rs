//! GLM-5.3-Flash DFlash2 drafter kernels on SM70: dynamic two-tap conv, windowed block attention over the draft KV ring,
//! top-16 of the target logits, the bilinear selector walk, f16/w8 wmma projections, and strided QKV/input packers.
//! Device code in `src/cuda/v100/glm5_drafter.cu`; the `ffi` structs mirror its C ABI field for field. Per-round lengths
//! and positions are device i32 scalars and launch geometry depends on shapes only, so every call is graph capturable.

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};

use crate::models::glm5_next::drafter::{
    BLOCK_ROWS, CANDIDATES, DRAFTS, HIDDEN, TAP_LAYERS, WINDOW,
};

pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const CONV_GROUP: usize = 16;
pub const CONV_GROUPS: usize = HIDDEN / CONV_GROUP;
pub const CONV_TAPS: usize = 2;
pub const CONV_SIDES: usize = 2;
pub const COEFF_WIDTH: usize = CONV_SIDES * CONV_TAPS * CONV_GROUPS;
pub const SELECTOR_RANK: usize = 256;
pub const LINEAR_MAX_ROWS: usize = 64;
pub const MAX_MULTI_SLOTS: usize = 8;
pub const W8_GROUP: usize = 64;
pub const W4_GROUP: usize = 64;

pub const GQA_2: usize = 2;
pub const GQA_8: usize = 8;
const GQA: usize = HEADS / KV_HEADS;
pub const TAP_COUNT: usize = TAP_LAYERS.len();
const TAP_PACK_ALIGN: usize = 4;
const F16_BYTES: usize = 2;
const ATTN_KEYS_PER_SPLIT: usize = 32;
const ML_FLOATS: usize = 2;
const TOPK_CHUNK: usize = 4096;
const TOPK_WARPS: usize = 8;
const LIN_CTA_N: usize = 16;
const LIN_N_TILE: usize = 32;
const LIN_K_STEP: usize = 16;
// Enough CTAs for two per SM on the 80-SM V100; fewer k-steps than this per split do not pay for the reduce.
const LIN_TARGET_CTAS: usize = 160;
const LIN_MIN_STEPS_PER_SPLIT: usize = 16;
const LIN_W4_MIN_GROUPS_PER_SPLIT: usize = 4;
const LIN_W4_NOSPLIT_MIN_TILES: usize = 80;
const LIN_W4_NOSPLIT_MAX_GROUPS: usize = 32;
const WMMA_ALIGN: u64 = 32;
const VEC_ALIGN: u64 = 16;

mod ffi {
    use super::TAP_COUNT;

    #[repr(C)]
    pub(super) struct ConvArgs {
        pub x: u64,
        pub coeff: u64,
        pub base: u64,
        pub out: u64,
        pub rows: i32,
        pub x_dt: i32,
        pub coeff_dt: i32,
        pub mode: i32,
        pub side: i32,
        pub scale: f32,
    }

    #[repr(C)]
    pub(super) struct NormArgs {
        pub x: u64,
        pub w: u64,
        pub out: u64,
        pub n: i32,
        pub x_dt: i32,
        pub eps: f32,
    }

    #[repr(C)]
    pub(super) struct ConvAddNormArgs {
        pub x: u64,
        pub coeff: u64,
        pub base: u64,
        pub norm_w: u64,
        pub residual: u64,
        pub norm_out: u64,
        pub rows: i32,
        pub x_dt: i32,
        pub coeff_dt: i32,
        pub scale: f32,
        pub eps: f32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct QkArgs {
        pub x: u64,
        pub v: u64,
        pub w: u64,
        pub pos0: u64,
        pub out: u64,
        pub out_v: u64,
        pub rows: i32,
        pub heads: i32,
        pub x_stride: i32,
        pub v_stride: i32,
        pub x_dt: i32,
        pub v_dt: i32,
        pub ring_cap: i32,
        pub eps: f32,
    }

    #[repr(C)]
    pub(super) struct QkvSplitArgs {
        pub qkv: u64,
        pub q_w: u64,
        pub k_w: u64,
        pub pos0: u64,
        pub q_out: u64,
        pub k_out: u64,
        pub v_out: u64,
        pub rows: i32,
        pub q_heads: i32,
        pub kv_heads: i32,
        pub dt: i32,
        pub eps: f32,
    }

    #[repr(C)]
    pub(super) struct QuantArgs {
        pub w: u64,
        pub q: u64,
        pub scales: u64,
        pub n: i32,
        pub k: i32,
    }

    #[repr(C)]
    pub(super) struct LinArgs {
        pub x: u64,
        pub w: u64,
        pub scales: u64,
        pub row_scale: u64,
        pub out: u64,
        pub part: u64,
        pub m: i32,
        pub n: i32,
        pub k: i32,
        pub steps_per_split: i32,
        pub splits: i32,
        pub x_dt: i32,
        pub out_dt: i32,
        pub scale: f32,
    }

    #[repr(C)]
    pub(super) struct GluArgs {
        pub gu: u64,
        pub out: u64,
        pub row_scale: u64,
        pub inter: i32,
        pub gu_dt: i32,
    }

    #[repr(C)]
    pub(super) struct TopkArgs {
        pub logits: u64,
        pub keys: u64,
        pub vals: u64,
        pub ids: u64,
        pub vocab: i32,
        pub chunks: i32,
        pub dt: i32,
    }

    #[repr(C)]
    pub(super) struct SelectorArgs {
        pub vals: u64,
        pub ids: u64,
        pub g: u64,
        pub pred: u64,
        pub succ: u64,
        pub anchor: u64,
        pub lattice: u64,
        pub drafts: u64,
    }

    #[repr(C)]
    pub(super) struct AttnArgs {
        pub q: u64,
        pub k_blk: u64,
        pub v_blk: u64,
        pub ring_k: u64,
        pub ring_v: u64,
        pub ctx_len: u64,
        pub block_pos: u64,
        pub part_o: u64,
        pub part_ml: u64,
        pub out: u64,
        pub cap: i32,
        pub kv_heads: i32,
        pub q_rows: i32,
        pub splits: i32,
        pub scale: f32,
        pub is_causal: i32,
    }

    #[repr(C)]
    pub(super) struct PackTapsArgs {
        pub taps: [u64; TAP_COUNT],
        pub dst: u64,
        pub row_offset: i32,
        pub rows: i32,
        pub dt: [i32; TAP_COUNT],
        pub col_start: i32,
        pub col_len: i32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct PackEmbedsArgs {
        pub anchor: u64,
        pub mask: u64,
        pub dst: u64,
        pub anchor_dt: i32,
        pub mask_dt: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct MultiKvSlot {
        pub ring_k: u64,
        pub ring_v: u64,
        pub pos0: u64,
        pub row_offset: i32,
        pub rows: i32,
    }

    impl MultiKvSlot {
        pub(super) const EMPTY: Self = Self {
            ring_k: 0,
            ring_v: 0,
            pos0: 0,
            row_offset: 0,
            rows: 0,
        };
    }

    #[repr(C)]
    pub(super) struct QkMultiArgs {
        pub x: u64,
        pub v: u64,
        pub w: u64,
        pub total_rows: i32,
        pub heads: i32,
        pub x_stride: i32,
        pub v_stride: i32,
        pub x_dt: i32,
        pub v_dt: i32,
        pub ring_cap: i32,
        pub n_slots: i32,
        pub eps: f32,
        pub pad: i32,
        pub slots: [MultiKvSlot; super::MAX_MULTI_SLOTS],
    }

    #[repr(C)]
    pub(super) struct QkvSplitMultiArgs {
        pub qkv: u64,
        pub q_w: u64,
        pub k_w: u64,
        pub q_out: u64,
        pub k_out: u64,
        pub v_out: u64,
        pub pos0: [u64; super::MAX_MULTI_SLOTS],
        pub n_slots: i32,
        pub q_heads: i32,
        pub kv_heads: i32,
        pub dt: i32,
        pub eps: f32,
        pub pad: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct MultiAttnSlot {
        pub ring_k: u64,
        pub ring_v: u64,
        pub ctx_len: u64,
        pub block_pos: u64,
        pub cap: i32,
        pub pad: i32,
    }

    impl MultiAttnSlot {
        pub(super) const EMPTY: Self = Self {
            ring_k: 0,
            ring_v: 0,
            ctx_len: 0,
            block_pos: 0,
            cap: 0,
            pad: 0,
        };
    }

    #[repr(C)]
    pub(super) struct MultiAttnArgs {
        pub q: u64,
        pub k_blk: u64,
        pub v_blk: u64,
        pub part_o: u64,
        pub part_ml: u64,
        pub out: u64,
        pub n_slots: i32,
        pub kv_heads: i32,
        pub splits: i32,
        pub scale: f32,
        pub is_causal: i32,
        pub pad: i32,
        pub slots: [MultiAttnSlot; super::MAX_MULTI_SLOTS],
    }

    #[repr(C)]
    pub(super) struct PackMultiTapsArgs {
        pub taps: [u64; TAP_COUNT],
        pub dst: u64,
        pub total_rows: i32,
        pub n_slots: i32,
        pub dt: [i32; TAP_COUNT],
        pub src_offsets: [i32; super::MAX_MULTI_SLOTS],
        pub dst_offsets: [i32; super::MAX_MULTI_SLOTS],
        pub rows: [i32; super::MAX_MULTI_SLOTS],
        pub col_start: i32,
        pub col_len: i32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct PackMultiEmbedsArgs {
        pub anchors: u64,
        pub mask: u64,
        pub dst: u64,
        pub n_slots: i32,
        pub anchor_dt: i32,
        pub mask_dt: i32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct EmbedPackBlockArgs {
        pub table: u64,
        pub anchor_ids: u64,
        pub mask: u64,
        pub dst: u64,
        pub vocab: u32,
        pub n_slots: i32,
        pub mask_dt: i32,
        pub pad: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_glm5_drafter_dyn_conv_h(
            a: *const ConvArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_rms_norm(
            a: *const NormArgs,
            rows: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_conv_add_rms_norm_h(
            a: *const ConvAddNormArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_qk_norm_rope_theta(
            a: *const QkArgs,
            rope_mode: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_qk_norm_rope_multi_theta(
            a: *const QkMultiArgs,
            rope_mode: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_qkv_split_theta(
            a: *const QkvSplitArgs,
            rope_mode: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_qkv_split_multi_theta(
            a: *const QkvSplitMultiArgs,
            rope_mode: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_w8_quantize(a: *const QuantArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_glm5_drafter_w4_quantize(a: *const QuantArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_glm5_drafter_linear_m8(a: *const LinArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_glm5_drafter_linear_m8_w4(a: *const LinArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_glm5_drafter_swiglu_scaled(
            a: *const GluArgs,
            rows: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_topk16(
            a: *const TopkArgs,
            rows: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_selector(
            a: *const SelectorArgs,
            walk: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_block_attn_gqa(
            a: *const AttnArgs,
            gqa: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_block_attn_multi_gqa(
            a: *const MultiAttnArgs,
            gqa: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_pack_taps_h(
            a: *const PackTapsArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_pack_multi_taps_h(
            a: *const PackMultiTapsArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_pack_embeds_h(
            a: *const PackEmbedsArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_pack_multi_embeds_h(
            a: *const PackMultiEmbedsArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_glm5_drafter_embed_pack_h(
            a: *const EmbedPackBlockArgs,
            hidden: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Which half of a kernel_projection output a conv uses: `Pre` (side 0) before q/k/v or gate/up, `Post` (side 1) on the
/// o_proj / down_proj output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvSide {
    Pre,
    Post,
}

impl ConvSide {
    fn index(self) -> i32 {
        match self {
            Self::Pre => 0,
            Self::Post => 1,
        }
    }
}

/// Symmetric per-64-element int8 weight matrix for SM70 Tensor Core wmma projections.
#[derive(Clone, Debug)]
pub struct DrafterW8Weight {
    pub q: Tensor,
    pub scales: Tensor,
    pub n: usize,
    pub k: usize,
}

impl DrafterW8Weight {
    /// Quantizes contiguous 16-byte aligned CUDA f16 `[n, k]` (`n % 32 == 0`, `k % 64 == 0`) on device.
    pub fn quantize(w_f16: &Tensor) -> Result<Self> {
        let (n, k) = w_f16.dims2()?;
        check("w8 quantize w", w_f16, &[DType::F16], &[n, k])?;
        if n == 0 || k == 0 || !n.is_multiple_of(LIN_N_TILE) || !k.is_multiple_of(W8_GROUP) {
            candle_core::bail!(
                "glm5 drafter DrafterW8Weight::quantize needs N % {LIN_N_TILE} == 0 and K % {W8_GROUP} == 0, got N={n} K={k}"
            );
        }
        let dev = w_f16.device();
        // Safety: the kernel writes every element of both tensors.
        let q = unsafe { Tensor::empty((n, k), DType::U8, dev)? };
        let scales = unsafe { Tensor::empty((n, k / W8_GROUP), DType::F16, dev)? };
        let args = ffi::QuantArgs {
            w: aligned_ptr("w8 quantize w", w_f16, VEC_ALIGN)?,
            q: aligned_ptr("w8 quantize q", &q, VEC_ALIGN)?,
            scales: ptr(&scales)?,
            n: int(n)?,
            k: int(k)?,
        };
        status("w8_quantize", unsafe {
            ffi::mistralrs_glm5_drafter_w8_quantize(&args, stream(dev)?)
        })?;
        Ok(Self { q, scales, n, k })
    }

    pub fn bytes(&self) -> usize {
        self.q.elem_count() + F16_BYTES * self.scales.elem_count()
    }
}

/// Symmetric per-64-element packed int4 weight matrix for SM70 Tensor Core projections.
#[derive(Clone, Debug)]
pub struct DrafterW4Weight {
    pub q: Tensor,
    pub scales: Tensor,
    pub n: usize,
    pub k: usize,
}

impl DrafterW4Weight {
    /// Quantizes contiguous 16-byte aligned CUDA f16 `[n, k]` (`n % 16 == 0`, `k % 64 == 0`) on device.
    pub fn quantize(w_f16: &Tensor) -> Result<Self> {
        let (n, k) = w_f16.dims2()?;
        check("w4 quantize w", w_f16, &[DType::F16], &[n, k])?;
        if n == 0 || k == 0 || !n.is_multiple_of(LIN_CTA_N) || !k.is_multiple_of(W4_GROUP) {
            candle_core::bail!(
                "glm5 drafter DrafterW4Weight::quantize needs N % {LIN_CTA_N} == 0 and K % {W4_GROUP} == 0, got N={n} K={k}"
            );
        }
        let dev = w_f16.device();
        // Safety: the kernel writes every element of both tensors.
        let q = unsafe { Tensor::empty((n, k / 2), DType::U8, dev)? };
        let scales = unsafe { Tensor::empty((n, k / W4_GROUP), DType::F16, dev)? };
        let args = ffi::QuantArgs {
            w: aligned_ptr("w4 quantize w", w_f16, VEC_ALIGN)?,
            q: aligned_ptr("w4 quantize q", &q, VEC_ALIGN)?,
            scales: ptr(&scales)?,
            n: int(n)?,
            k: int(k)?,
        };
        status("w4_quantize", unsafe {
            ffi::mistralrs_glm5_drafter_w4_quantize(&args, stream(dev)?)
        })?;
        Ok(Self { q, scales, n, k })
    }

    pub fn bytes(&self) -> usize {
        self.q.elem_count() + F16_BYTES * self.scales.elem_count()
    }
}

#[derive(Clone, Copy)]
enum ConvMode {
    OutF16 = 0,
    OutF32 = 1,
    Add = 2,
}

fn ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("glm5 drafter kernels expect CUDA tensors");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::U8 => ptr!(u8),
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::I32 => ptr!(i32),
        DType::U32 => ptr!(u32),
        DType::I64 => ptr!(i64),
        other => candle_core::bail!("glm5 drafter kernels have no pointer for {other:?}"),
    })
}

fn aligned_ptr(what: &str, t: &Tensor, align: u64) -> Result<u64> {
    let p = ptr(t)?;
    if !p.is_multiple_of(align) {
        candle_core::bail!("glm5 drafter {what} must be {align}-byte aligned");
    }
    Ok(p)
}

fn check(what: &str, t: &Tensor, dtypes: &[DType], dims: &[usize]) -> Result<()> {
    if !dtypes.contains(&t.dtype())
        || t.dims() != dims
        || !t.is_contiguous()
        || !t.device().is_cuda()
    {
        candle_core::bail!(
            "glm5 drafter {what}: expected a contiguous CUDA {dtypes:?} {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

fn check_scalar(what: &str, t: &Tensor, dtype: DType) -> Result<()> {
    if t.dtype() != dtype || t.elem_count() != 1 || !t.device().is_cuda() {
        candle_core::bail!(
            "glm5 drafter {what}: expected a CUDA {dtype:?} scalar, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

fn dt_code(t: &Tensor) -> i32 {
    match t.dtype() {
        DType::F32 => 1,
        _ => 0,
    }
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn status(op: &str, code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("glm5 drafter {op} failed with CUDA status {code}");
    }
    Ok(())
}

fn int(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(candle_core::Error::wrap)
}

const FLOATS: &[DType] = &[DType::F16, DType::F32];

struct ConvLaunch<'a> {
    x: &'a Tensor,
    coeff: &'a Tensor,
    base: &'a Tensor,
    side: ConvSide,
    mode: ConvMode,
    scale: f32,
    out: &'a Tensor,
}

pub const HIDDEN_2560: usize = 2560;
pub const HIDDEN_2048: usize = 2048;

const ROPE_THETA_1E4_F64: f64 = 10_000.0;
const ROPE_THETA_1E7_F64: f64 = 10_000_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterRopeTheta {
    Theta1e4 = 0,
    Theta1e7 = 1,
}

impl DrafterRopeTheta {
    pub fn from_theta(rope_theta: f64) -> Result<Self> {
        if (rope_theta - ROPE_THETA_1E4_F64).abs() <= 1e-3 {
            Ok(Self::Theta1e4)
        } else if (rope_theta - ROPE_THETA_1E7_F64).abs() <= 1.0 {
            Ok(Self::Theta1e7)
        } else {
            candle_core::bail!(
                "glm5 drafter unsupported rope_theta {rope_theta} (expected {ROPE_THETA_1E4_F64} or {ROPE_THETA_1E7_F64})"
            )
        }
    }

    pub fn as_f64(self) -> f64 {
        match self {
            Self::Theta1e4 => ROPE_THETA_1E4_F64,
            Self::Theta1e7 => ROPE_THETA_1E7_F64,
        }
    }
}

pub fn is_supported_gqa(gqa: usize) -> bool {
    matches!(gqa, GQA_2 | GQA | GQA_8)
}

fn check_supported_gqa(what: &str, gqa: usize) -> Result<()> {
    if !is_supported_gqa(gqa) {
        candle_core::bail!(
            "glm5 drafter {what}: unsupported GQA {gqa} (expected {GQA_2}, {GQA}, or {GQA_8})"
        );
    }
    Ok(())
}

fn check_supported_hidden(what: &str, hidden: usize) -> Result<()> {
    if hidden != HIDDEN && hidden != HIDDEN_2560 && hidden != HIDDEN_2048 {
        candle_core::bail!(
            "glm5 drafter {what}: unsupported hidden {hidden} (expected {HIDDEN}, {HIDDEN_2560}, or {HIDDEN_2048})"
        );
    }
    Ok(())
}

fn conv_launch(c: ConvLaunch<'_>) -> Result<()> {
    let (rows, hidden) = c.x.dims2()?;
    check_supported_hidden("conv", hidden)?;
    let coeff_width = CONV_SIDES * CONV_TAPS * (hidden / CONV_GROUP);
    check("conv x", c.x, FLOATS, &[rows, hidden])?;
    check("conv coeff", c.coeff, FLOATS, &[rows, coeff_width])?;
    check(
        "conv base",
        c.base,
        &[DType::F32],
        &[CONV_SIDES, CONV_TAPS, hidden],
    )?;
    let args = ffi::ConvArgs {
        x: aligned_ptr("conv x", c.x, VEC_ALIGN)?,
        coeff: ptr(c.coeff)?,
        base: aligned_ptr("conv base", c.base, VEC_ALIGN)?,
        out: aligned_ptr("conv out", c.out, VEC_ALIGN)?,
        rows: int(rows)?,
        x_dt: dt_code(c.x),
        coeff_dt: dt_code(c.coeff),
        mode: c.mode as i32,
        side: c.side.index(),
        scale: c.scale,
    };
    status("dyn_conv", unsafe {
        ffi::mistralrs_glm5_drafter_dyn_conv_h(&args, int(hidden)?, stream(c.x.device())?)
    })
}

/// The DFlash2 two-tap dynamic conv: `out_i = (base[s][0] + coeff_i[s,0,g]) x_i + [i % 8 > 0] (base[s][1] + coeff_i[s,1,g]) x_{i-1}`
/// per channel (group g = channel / 16). x f16/f32 `[rows, 4096]`, coeff f16/f32 `[rows, 1024]` (raw kernel_projection
/// output), base f32 `[2, 2, 4096]`; returns `[rows, 4096]` of `out_dtype` (F16 or F32).
pub fn dyn_conv(
    x: &Tensor,
    coeff: &Tensor,
    base: &Tensor,
    side: ConvSide,
    out_dtype: DType,
) -> Result<Tensor> {
    let mode = match out_dtype {
        DType::F16 => ConvMode::OutF16,
        DType::F32 => ConvMode::OutF32,
        other => candle_core::bail!("glm5 drafter dyn_conv writes f16 or f32, not {other:?}"),
    };
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty(x.dims(), out_dtype, x.device())? };
    conv_launch(ConvLaunch {
        x,
        coeff,
        base,
        side,
        mode,
        scale: 1.0,
        out: &out,
    })?;
    Ok(out)
}

/// [`dyn_conv`] added in place into the f32 residual `[rows, 4096]`: `residual += scale * conv(x)`.
pub fn dyn_conv_add(
    x: &Tensor,
    coeff: &Tensor,
    base: &Tensor,
    side: ConvSide,
    scale: f32,
    residual: &Tensor,
) -> Result<()> {
    check("conv residual", residual, &[DType::F32], x.dims())?;
    conv_launch(ConvLaunch {
        x,
        coeff,
        base,
        side,
        mode: ConvMode::Add,
        scale,
        out: residual,
    })
}

/// RMSNorm over the last dim in fp32: x f16/f32 `[rows, n]`, w f32 `[n]`; f16 `[rows, n]` out.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let (rows, n) = x.dims2()?;
    check("rms_norm x", x, FLOATS, &[rows, n])?;
    check("rms_norm w", w, &[DType::F32], &[n])?;
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((rows, n), DType::F16, x.device())? };
    let args = ffi::NormArgs {
        x: ptr(x)?,
        w: ptr(w)?,
        out: ptr(&out)?,
        n: int(n)?,
        x_dt: dt_code(x),
        eps,
    };
    status("rms_norm", unsafe {
        ffi::mistralrs_glm5_drafter_rms_norm(&args, int(rows)?, stream(x.device())?)
    })?;
    Ok(out)
}

pub struct ConvAddNormInputs<'a> {
    pub x: &'a Tensor,
    pub coeff: &'a Tensor,
    pub base: &'a Tensor,
    pub residual: &'a Tensor,
    pub norm_w: &'a Tensor,
    pub scale: f32,
    pub eps: f32,
}

/// Fused post-conv residual add (`residual += scale * conv_post(x)`) in fp32 plus fp32 RMSNorm to f16 `[rows, hidden]`.
pub fn dyn_conv_add_rms_norm(inp: &ConvAddNormInputs<'_>) -> Result<Tensor> {
    let (rows, hidden) = inp.x.dims2()?;
    if rows == 0 {
        candle_core::bail!("glm5 drafter dyn_conv_add_rms_norm needs rows >= 1");
    }
    check_supported_hidden("dyn_conv_add_rms_norm", hidden)?;
    let coeff_width = CONV_SIDES * CONV_TAPS * (hidden / CONV_GROUP);
    check("conv_add_norm x", inp.x, FLOATS, &[rows, hidden])?;
    check(
        "conv_add_norm coeff",
        inp.coeff,
        FLOATS,
        &[rows, coeff_width],
    )?;
    check(
        "conv_add_norm base",
        inp.base,
        &[DType::F32],
        &[CONV_SIDES, CONV_TAPS, hidden],
    )?;
    check(
        "conv_add_norm residual",
        inp.residual,
        &[DType::F32],
        &[rows, hidden],
    )?;
    check("conv_add_norm norm_w", inp.norm_w, &[DType::F32], &[hidden])?;
    let dev = inp.x.device();
    // Safety: the kernel writes every element of norm_out.
    let norm_out = unsafe { Tensor::empty((rows, hidden), DType::F16, dev)? };
    let args = ffi::ConvAddNormArgs {
        x: aligned_ptr("conv_add_norm x", inp.x, VEC_ALIGN)?,
        coeff: ptr(inp.coeff)?,
        base: aligned_ptr("conv_add_norm base", inp.base, VEC_ALIGN)?,
        norm_w: aligned_ptr("conv_add_norm norm_w", inp.norm_w, VEC_ALIGN)?,
        residual: aligned_ptr("conv_add_norm residual", inp.residual, VEC_ALIGN)?,
        norm_out: aligned_ptr("conv_add_norm norm_out", &norm_out, VEC_ALIGN)?,
        rows: int(rows)?,
        x_dt: dt_code(inp.x),
        coeff_dt: dt_code(inp.coeff),
        scale: inp.scale,
        eps: inp.eps,
        pad: 0,
    };
    status("dyn_conv_add_rms_norm", unsafe {
        ffi::mistralrs_glm5_drafter_conv_add_rms_norm_h(&args, int(hidden)?, stream(dev)?)
    })?;
    Ok(norm_out)
}

/// Per-head RMSNorm (w f32 `[128]`) then neox RoPE at position `pos0[0] + row`. x f16/f32
/// `[rows, heads * 128]`; f16 `[rows, heads, 128]` out.
pub fn qk_norm_rope_with_theta(
    x: &Tensor,
    w: &Tensor,
    pos0: &Tensor,
    eps: f32,
    rope_theta: DrafterRopeTheta,
) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    if !width.is_multiple_of(HEAD_DIM) {
        candle_core::bail!("glm5 drafter qk_norm_rope: width {width} is not whole heads");
    }
    let heads = width / HEAD_DIM;
    check("qk x", x, FLOATS, &[rows, width])?;
    check("qk norm w", w, &[DType::F32], &[HEAD_DIM])?;
    check_scalar("qk pos0", pos0, DType::I32)?;
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((rows, heads, HEAD_DIM), DType::F16, x.device())? };
    let args = ffi::QkArgs {
        x: ptr(x)?,
        v: 0,
        w: ptr(w)?,
        pos0: ptr(pos0)?,
        out: ptr(&out)?,
        out_v: 0,
        rows: int(rows)?,
        heads: int(heads)?,
        x_stride: int(width)?,
        v_stride: 0,
        x_dt: dt_code(x),
        v_dt: 0,
        ring_cap: 0,
        eps,
    };
    status("qk_norm_rope", unsafe {
        ffi::mistralrs_glm5_drafter_qk_norm_rope_theta(
            &args,
            rope_theta as i32,
            stream(x.device())?,
        )
    })?;
    Ok(out)
}

/// Per-head RMSNorm (w f32 `[128]`) then neox RoPE (theta 1e4, 128 dims) at position `pos0[0] + row`.
pub fn qk_norm_rope(x: &Tensor, w: &Tensor, pos0: &Tensor, eps: f32) -> Result<Tensor> {
    qk_norm_rope_with_theta(x, w, pos0, eps, DrafterRopeTheta::Theta1e4)
}

pub struct QkvSplitInputs<'a> {
    pub qkv: &'a Tensor,
    pub q_w: &'a Tensor,
    pub k_w: &'a Tensor,
    pub pos0: &'a Tensor,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub eps: f32,
    pub rope_theta: DrafterRopeTheta,
}

/// Fused strided QKV split, per-head Q/K RMSNorm + RoPE, and V cast into f16 `([rows, q_heads, 128], [rows, kv_heads, 128], [rows, kv_heads, 128])`.
pub fn qkv_norm_rope_split_with_theta(
    inp: &QkvSplitInputs<'_>,
) -> Result<(Tensor, Tensor, Tensor)> {
    let QkvSplitInputs {
        qkv,
        q_w,
        k_w,
        pos0,
        q_heads,
        kv_heads,
        eps,
        rope_theta,
    } = *inp;
    let rows = qkv.dim(0)?;
    if rows == 0 || q_heads == 0 || kv_heads == 0 {
        candle_core::bail!(
            "glm5 drafter qkv_norm_rope_split needs rows >= 1, q_heads >= 1, kv_heads >= 1, got rows={rows} q={q_heads} kv={kv_heads}"
        );
    }
    let total_heads = q_heads + 2 * kv_heads;
    check(
        "qkv_split qkv",
        qkv,
        FLOATS,
        &[rows, total_heads * HEAD_DIM],
    )?;
    check("qkv_split q_w", q_w, &[DType::F32], &[HEAD_DIM])?;
    check("qkv_split k_w", k_w, &[DType::F32], &[HEAD_DIM])?;
    check_scalar("qkv_split pos0", pos0, DType::I32)?;
    let dev = qkv.device();
    // Safety: the kernel writes every element of q_out, k_out, and v_out.
    let q_out = unsafe { Tensor::empty((rows, q_heads, HEAD_DIM), DType::F16, dev)? };
    let k_out = unsafe { Tensor::empty((rows, kv_heads, HEAD_DIM), DType::F16, dev)? };
    let v_out = unsafe { Tensor::empty((rows, kv_heads, HEAD_DIM), DType::F16, dev)? };
    let args = ffi::QkvSplitArgs {
        qkv: ptr(qkv)?,
        q_w: ptr(q_w)?,
        k_w: ptr(k_w)?,
        pos0: ptr(pos0)?,
        q_out: ptr(&q_out)?,
        k_out: ptr(&k_out)?,
        v_out: ptr(&v_out)?,
        rows: int(rows)?,
        q_heads: int(q_heads)?,
        kv_heads: int(kv_heads)?,
        dt: dt_code(qkv),
        eps,
    };
    status("qkv_norm_rope_split", unsafe {
        ffi::mistralrs_glm5_drafter_qkv_split_theta(&args, rope_theta as i32, stream(dev)?)
    })?;
    Ok((q_out, k_out, v_out))
}

/// Fused strided QKV split, per-head Q/K RMSNorm + RoPE (theta 1e4), and V cast.
pub fn qkv_norm_rope_split(
    qkv: &Tensor,
    q_w: &Tensor,
    k_w: &Tensor,
    pos0: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    eps: f32,
) -> Result<(Tensor, Tensor, Tensor)> {
    qkv_norm_rope_split_with_theta(&QkvSplitInputs {
        qkv,
        q_w,
        k_w,
        pos0,
        q_heads,
        kv_heads,
        eps,
        rope_theta: DrafterRopeTheta::Theta1e4,
    })
}

/// Context K/V append: row j (position `first_pos[0] + j`) gets k_norm + RoPE on `k[j]` and is stored with `v[j]` at
/// ring slot `position % C`. k, v f16/f32 `[n, kv_heads * 128]` with `n <= C`; w f32 `[128]`; rings f16 `[C, kv_heads, 128]`.
pub fn kv_store(
    k: &Tensor,
    v: &Tensor,
    w: &Tensor,
    ring_k: &Tensor,
    ring_v: &Tensor,
    first_pos: &Tensor,
    eps: f32,
) -> Result<()> {
    let n = k.dim(0)?;
    let cap = ring_k.dim(0)?;
    let kv_heads = ring_k.dim(1)?;
    if kv_heads == 0 {
        candle_core::bail!("glm5 drafter kv_store needs kv_heads >= 1");
    }
    let width = kv_heads * HEAD_DIM;
    check("kv_store k", k, FLOATS, &[n, width])?;
    check("kv_store v", v, FLOATS, &[n, width])?;
    check("kv_store norm w", w, &[DType::F32], &[HEAD_DIM])?;
    check(
        "kv_store ring k",
        ring_k,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check(
        "kv_store ring v",
        ring_v,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check_scalar("kv_store first_pos", first_pos, DType::I32)?;
    if n == 0 || n > cap {
        candle_core::bail!("glm5 drafter kv_store of {n} rows into a ring of {cap}");
    }
    let args = ffi::QkArgs {
        x: ptr(k)?,
        v: ptr(v)?,
        w: ptr(w)?,
        pos0: ptr(first_pos)?,
        out: ptr(ring_k)?,
        out_v: ptr(ring_v)?,
        rows: int(n)?,
        heads: int(kv_heads)?,
        x_stride: int(width)?,
        v_stride: int(width)?,
        x_dt: dt_code(k),
        v_dt: dt_code(v),
        ring_cap: int(cap)?,
        eps,
    };
    status("kv_store", unsafe {
        ffi::mistralrs_glm5_drafter_qk_norm_rope_theta(
            &args,
            DrafterRopeTheta::Theta1e4 as i32,
            stream(k.device())?,
        )
    })
}

pub struct KvStorePackedInputs<'a> {
    pub kv: &'a Tensor,
    pub k_w: &'a Tensor,
    pub ring_k: &'a Tensor,
    pub ring_v: &'a Tensor,
    pub first_pos: &'a Tensor,
    pub eps: f32,
    pub rope_theta: DrafterRopeTheta,
}

/// Fused strided context K/V append from packed `kv` f16/f32 `[rows, 2 * kv_heads * 128]` directly into `ring_k` and `ring_v`.
pub fn kv_store_packed_with_theta(inp: &KvStorePackedInputs<'_>) -> Result<()> {
    let KvStorePackedInputs {
        kv,
        k_w,
        ring_k,
        ring_v,
        first_pos,
        eps,
        rope_theta,
    } = *inp;
    let rows = kv.dim(0)?;
    let cap = ring_k.dim(0)?;
    let kv_heads = ring_k.dim(1)?;
    if kv_heads == 0 {
        candle_core::bail!("glm5 drafter kv_store_packed needs kv_heads >= 1");
    }
    let kv_width = kv_heads * HEAD_DIM;
    let stride = 2 * kv_width;
    check("kv_store_packed kv", kv, FLOATS, &[rows, stride])?;
    check("kv_store_packed k_w", k_w, &[DType::F32], &[HEAD_DIM])?;
    check(
        "kv_store_packed ring k",
        ring_k,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check(
        "kv_store_packed ring v",
        ring_v,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check_scalar("kv_store_packed first_pos", first_pos, DType::I32)?;
    if rows == 0 || rows > cap {
        candle_core::bail!("glm5 drafter kv_store_packed of {rows} rows into a ring of {cap}");
    }
    let kv_ptr = ptr(kv)?;
    let v_byte_off = (kv_width * kv.dtype().size_in_bytes()) as u64;
    let dt = dt_code(kv);
    let args = ffi::QkArgs {
        x: kv_ptr,
        v: kv_ptr + v_byte_off,
        w: ptr(k_w)?,
        pos0: ptr(first_pos)?,
        out: ptr(ring_k)?,
        out_v: ptr(ring_v)?,
        rows: int(rows)?,
        heads: int(kv_heads)?,
        x_stride: int(stride)?,
        v_stride: int(stride)?,
        x_dt: dt,
        v_dt: dt,
        ring_cap: int(cap)?,
        eps,
    };
    status("kv_store_packed", unsafe {
        ffi::mistralrs_glm5_drafter_qk_norm_rope_theta(
            &args,
            rope_theta as i32,
            stream(kv.device())?,
        )
    })
}

/// Fused strided context K/V append (theta 1e4) from packed `kv` into `ring_k` and `ring_v`.
pub fn kv_store_packed(
    kv: &Tensor,
    k_w: &Tensor,
    ring_k: &Tensor,
    ring_v: &Tensor,
    first_pos: &Tensor,
    eps: f32,
) -> Result<()> {
    kv_store_packed_with_theta(&KvStorePackedInputs {
        kv,
        k_w,
        ring_k,
        ring_v,
        first_pos,
        eps,
        rope_theta: DrafterRopeTheta::Theta1e4,
    })
}

struct LinLaunch<'a> {
    x: &'a Tensor,
    w_ptr: u64,
    scales_ptr: u64,
    n: usize,
    k: usize,
    k_align: usize,
    scale: f32,
    row_scale: Option<&'a Tensor>,
    out_dtype: DType,
    op: &'static str,
}

fn lin_launch(l: LinLaunch<'_>) -> Result<Tensor> {
    let (m, xk) = l.x.dims2()?;
    check("linear x", l.x, FLOATS, &[m, xk])?;
    if xk != l.k
        || !(1..=LINEAR_MAX_ROWS).contains(&m)
        || l.k == 0
        || !l.k.is_multiple_of(l.k_align)
        || l.n == 0
        || !l.n.is_multiple_of(LIN_N_TILE)
    {
        candle_core::bail!(
            "glm5 drafter {} takes 1..={LINEAR_MAX_ROWS} rows, K % {} == 0, N % {LIN_N_TILE} == 0, got m={m} xK={xk} K={} N={}",
            l.op,
            l.k_align,
            l.k,
            l.n
        );
    }
    if let Some(s) = l.row_scale {
        check("linear row_scale", s, &[DType::F32], &[m])?;
    }
    if !matches!(l.out_dtype, DType::F16 | DType::F32) {
        candle_core::bail!(
            "glm5 drafter {} writes f16 or f32, not {:?}",
            l.op,
            l.out_dtype
        );
    }
    let steps = l.k / LIN_K_STEP;
    let tiles = l.n / LIN_CTA_N;
    let wanted = LIN_TARGET_CTAS.div_ceil(tiles);
    let most = (steps / LIN_MIN_STEPS_PER_SPLIT).max(1);
    let per_split = steps.div_ceil(wanted.clamp(1, most));
    let splits = steps.div_ceil(per_split);
    let dev = l.x.device();
    // Safety: the kernel writes every output element, and split-K partials are written before the reduce kernel runs.
    let out = unsafe { Tensor::empty((m, l.n), l.out_dtype, dev)? };
    let part = if splits > 1 {
        Some(unsafe { Tensor::empty((splits, m, l.n), DType::F32, dev)? })
    } else {
        None
    };
    let args = ffi::LinArgs {
        x: aligned_ptr("linear x", l.x, VEC_ALIGN)?,
        w: l.w_ptr,
        scales: l.scales_ptr,
        row_scale: l.row_scale.map(ptr).transpose()?.unwrap_or(0),
        out: ptr(&out)?,
        part: part.as_ref().map(ptr).transpose()?.unwrap_or(0),
        m: int(m)?,
        n: int(l.n)?,
        k: int(l.k)?,
        steps_per_split: int(per_split)?,
        splits: int(splits)?,
        x_dt: dt_code(l.x),
        out_dt: if l.out_dtype == DType::F32 { 1 } else { 0 },
        scale: l.scale,
    };
    status(l.op, unsafe {
        ffi::mistralrs_glm5_drafter_linear_m8(&args, stream(dev)?)
    })?;
    Ok(out)
}

/// `out[m, n] = scale * row_scale[m] * sum_k x[m, k] w[n, k]` with fp32 accumulation (SM70 mma.m8n8k4) and an fp32
/// epilogue. x f16/f32 `[m, K]`, m <= 16; w f16 `[N, K]`; K % 16 == 0, N % 32 == 0; row_scale f32 `[m]`; out F16 or F32.
pub fn linear_m8(
    x: &Tensor,
    w: &Tensor,
    scale: f32,
    row_scale: Option<&Tensor>,
    out_dtype: DType,
) -> Result<Tensor> {
    let (n, k) = w.dims2()?;
    check("linear w", w, &[DType::F16], &[n, k])?;
    let w_ptr = aligned_ptr("linear w", w, VEC_ALIGN)?;
    lin_launch(LinLaunch {
        x,
        w_ptr,
        scales_ptr: 0,
        n,
        k,
        k_align: LIN_K_STEP,
        scale,
        row_scale,
        out_dtype,
        op: "linear_m8",
    })
}

/// Weight-only int8 SM70 mma.m8n8k4 projection (fp32 accumulation) for `x` f16/f32 `[1..=16, K]` and `w` `[N, K]`.
pub fn linear_m8_w8(
    x: &Tensor,
    w: &DrafterW8Weight,
    scale: f32,
    row_scale: Option<&Tensor>,
    out_dtype: DType,
) -> Result<Tensor> {
    if !w.k.is_multiple_of(W8_GROUP) {
        candle_core::bail!(
            "glm5 drafter linear_m8_w8 needs K % {W8_GROUP} == 0, got K={}",
            w.k
        );
    }
    check("linear_w8 q", &w.q, &[DType::U8], &[w.n, w.k])?;
    check(
        "linear_w8 scales",
        &w.scales,
        &[DType::F16],
        &[w.n, w.k / W8_GROUP],
    )?;
    let w_ptr = aligned_ptr("linear_w8 q", &w.q, VEC_ALIGN)?;
    let scales_ptr = ptr(&w.scales)?;
    lin_launch(LinLaunch {
        x,
        w_ptr,
        scales_ptr,
        n: w.n,
        k: w.k,
        k_align: W8_GROUP,
        scale,
        row_scale,
        out_dtype,
        op: "linear_m8_w8",
    })
}

/// Weight-only int4g64 SM70 mma.m8n8k4 projection (fp32 accumulation) for `x` f16/f32 `[1..=64, K]` and `w` `[N, K]`.
pub fn linear_m8_w4(
    x: &Tensor,
    w: &DrafterW4Weight,
    scale: f32,
    row_scale: Option<&Tensor>,
    out_dtype: DType,
) -> Result<Tensor> {
    let (m, xk) = x.dims2()?;
    check("linear_w4 x", x, FLOATS, &[m, xk])?;
    if xk != w.k
        || !(1..=LINEAR_MAX_ROWS).contains(&m)
        || w.k == 0
        || !w.k.is_multiple_of(W4_GROUP)
        || w.n == 0
        || !w.n.is_multiple_of(LIN_N_TILE)
    {
        candle_core::bail!(
            "glm5 drafter linear_m8_w4 takes 1..={LINEAR_MAX_ROWS} rows, K % {W4_GROUP} == 0, N % {LIN_N_TILE} == 0, got m={m} xK={xk} K={} N={}",
            w.k,
            w.n
        );
    }
    check("linear_w4 q", &w.q, &[DType::U8], &[w.n, w.k / 2])?;
    check(
        "linear_w4 scales",
        &w.scales,
        &[DType::F16],
        &[w.n, w.k / W4_GROUP],
    )?;
    if let Some(s) = row_scale {
        check("linear_w4 row_scale", s, &[DType::F32], &[m])?;
    }
    if !matches!(out_dtype, DType::F16 | DType::F32) {
        candle_core::bail!("glm5 drafter linear_m8_w4 writes f16 or f32, not {out_dtype:?}");
    }
    let groups = w.k / W4_GROUP;
    let tiles = w.n / LIN_CTA_N;
    let splits = if tiles >= LIN_W4_NOSPLIT_MIN_TILES && groups <= LIN_W4_NOSPLIT_MAX_GROUPS {
        1
    } else {
        let wanted = LIN_TARGET_CTAS.div_ceil(tiles);
        let most = (groups / LIN_W4_MIN_GROUPS_PER_SPLIT).max(1);
        let per_split = groups.div_ceil(wanted.clamp(1, most));
        groups.div_ceil(per_split)
    };
    let groups_per_split = groups.div_ceil(splits);
    let dev = x.device();
    // Safety: kernel writes every element of out (and part before reduce when splits > 1).
    let out = unsafe { Tensor::empty((m, w.n), out_dtype, dev)? };
    let part = if splits > 1 {
        Some(unsafe { Tensor::empty((splits, m, w.n), DType::F32, dev)? })
    } else {
        None
    };
    let args = ffi::LinArgs {
        x: aligned_ptr("linear_w4 x", x, VEC_ALIGN)?,
        w: aligned_ptr("linear_w4 q", &w.q, VEC_ALIGN)?,
        scales: ptr(&w.scales)?,
        row_scale: row_scale.map(ptr).transpose()?.unwrap_or(0),
        out: ptr(&out)?,
        part: part.as_ref().map(ptr).transpose()?.unwrap_or(0),
        m: int(m)?,
        n: int(w.n)?,
        k: int(w.k)?,
        steps_per_split: int(groups_per_split)?,
        splits: int(splits)?,
        x_dt: dt_code(x),
        out_dt: if out_dtype == DType::F32 { 1 } else { 0 },
        scale,
    };
    status("linear_m8_w4", unsafe {
        ffi::mistralrs_glm5_drafter_linear_m8_w4(&args, stream(dev)?)
    })?;
    Ok(out)
}

/// SwiGLU with a power-of-two row scale: gu f16/f32 `[rows, 2 * I]` = `[gate | up]`; a = silu(g) * u in fp32,
/// s = 2^ceil(log2(max(maxabs(a) / 32752, 1))) per row. Returns (f16 `[rows, I]` = a / s, f32 `[rows]` = s).
pub fn swiglu_scaled(gu: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = gu.dims2()?;
    check("swiglu gu", gu, FLOATS, &[rows, width])?;
    if !width.is_multiple_of(2) {
        candle_core::bail!("glm5 drafter swiglu_scaled: odd width {width}");
    }
    let inter = width / 2;
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((rows, inter), DType::F16, gu.device())? };
    let scale = unsafe { Tensor::empty(rows, DType::F32, gu.device())? };
    let args = ffi::GluArgs {
        gu: ptr(gu)?,
        out: ptr(&out)?,
        row_scale: ptr(&scale)?,
        inter: int(inter)?,
        gu_dt: dt_code(gu),
    };
    status("swiglu_scaled", unsafe {
        ffi::mistralrs_glm5_drafter_swiglu_scaled(&args, int(rows)?, stream(gu.device())?)
    })?;
    Ok((out, scale))
}

/// The 16 largest logits per row: logits f16 (or f32) `[rows, vocab]` -> (f32 `[rows, 16]` descending, u32 `[rows, 16]`),
/// ties to the lowest id, NaN never wins (NaN entries only fill a row with fewer than 16 other values).
pub fn topk16_rows(logits: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, vocab) = logits.dims2()?;
    check("topk logits", logits, FLOATS, &[rows, vocab])?;
    if rows == 0 || vocab < CANDIDATES {
        candle_core::bail!("glm5 drafter topk16_rows needs rows >= 1 and vocab >= {CANDIDATES}, got {rows} x {vocab}");
    }
    let chunks = vocab.div_ceil(TOPK_CHUNK);
    let dev = logits.device();
    // Safety: the kernels write every element before it is read.
    let keys = unsafe { Tensor::empty((rows, chunks * TOPK_WARPS * CANDIDATES), DType::I64, dev)? };
    let vals = unsafe { Tensor::empty((rows, CANDIDATES), DType::F32, dev)? };
    let ids = unsafe { Tensor::empty((rows, CANDIDATES), DType::U32, dev)? };
    let args = ffi::TopkArgs {
        logits: aligned_ptr("topk logits", logits, VEC_ALIGN)?,
        keys: ptr(&keys)?,
        vals: ptr(&vals)?,
        ids: ptr(&ids)?,
        vocab: int(vocab)?,
        chunks: int(chunks)?,
        dt: dt_code(logits),
    };
    status("topk16_rows", unsafe {
        ffi::mistralrs_glm5_drafter_topk16(&args, int(rows)?, stream(dev)?)
    })?;
    Ok((vals, ids))
}

/// Inputs of the selector over block rows 1..=7.
pub struct SelectorInputs<'a> {
    /// f32 `[7, 16]`, candidate logits (descending).
    pub vals: &'a Tensor,
    /// u32 `[7, 16]`, candidate ids.
    pub ids: &'a Tensor,
    /// f32 `[7, 256]`, hidden_projection of the rows.
    pub g: &'a Tensor,
    /// f16 `[vocab, 256]`, predecessor_codebook.
    pub pred: &'a Tensor,
    /// f16 `[vocab, 256]`, successor_codebook.
    pub succ: &'a Tensor,
    /// u32 `[1]`, the anchor id.
    pub anchor: &'a Tensor,
}

fn selector_launch(a: &SelectorInputs, walk: bool) -> Result<(Tensor, Tensor)> {
    let vocab = a.pred.dim(0)?;
    check(
        "selector vals",
        a.vals,
        &[DType::F32],
        &[DRAFTS, CANDIDATES],
    )?;
    check("selector ids", a.ids, &[DType::U32], &[DRAFTS, CANDIDATES])?;
    check("selector g", a.g, &[DType::F32], &[DRAFTS, SELECTOR_RANK])?;
    check(
        "selector pred",
        a.pred,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check(
        "selector succ",
        a.succ,
        &[DType::F16],
        &[vocab, SELECTOR_RANK],
    )?;
    check_scalar("selector anchor", a.anchor, DType::U32)?;
    let dev = a.vals.device();
    // Safety: the kernels write every element.
    let lattice = unsafe { Tensor::empty((DRAFTS, CANDIDATES, CANDIDATES), DType::F32, dev)? };
    let drafts = unsafe { Tensor::empty(DRAFTS, DType::U32, dev)? };
    let args = ffi::SelectorArgs {
        vals: ptr(a.vals)?,
        ids: ptr(a.ids)?,
        g: ptr(a.g)?,
        pred: aligned_ptr("selector pred", a.pred, VEC_ALIGN)?,
        succ: aligned_ptr("selector succ", a.succ, VEC_ALIGN)?,
        anchor: ptr(a.anchor)?,
        lattice: ptr(&lattice)?,
        drafts: ptr(&drafts)?,
    };
    status("selector", unsafe {
        ffi::mistralrs_glm5_drafter_selector(&args, walk as i32, stream(dev)?)
    })?;
    Ok((lattice, drafts))
}

/// The fp32 lattice `S[s, p, c] = vals[s][c] + sum_r pred[pred_id(s, p)][r] g[s][r] succ[ids[s][c]][r]`, f32 `[7, 16, 16]`,
/// with pred_id(0, p) = anchor and pred_id(s, p) = ids[s - 1][p].
pub fn selector_lattice(a: &SelectorInputs) -> Result<Tensor> {
    Ok(selector_launch(a, false)?.0)
}

/// The greedy walk over [`selector_lattice`]: prev = 0, idx_s = argmax_c S[s, prev, c] (ties to the lowest c, NaN never
/// wins), draft_s = ids[s][idx_s]. Returns u32 `[7]`.
pub fn selector_walk(a: &SelectorInputs) -> Result<Tensor> {
    Ok(selector_launch(a, true)?.1)
}

/// Inputs of the drafter's block attention (one sequence, one layer).
pub struct BlockAttnInputs<'a> {
    /// f16 `[q_rows, 4 * kv_heads, 128]`, normed and roped at the block positions (`q_rows` in `1..=16`).
    pub q: &'a Tensor,
    /// f16 `[q_rows, kv_heads, 128]`, the block's own keys (normed and roped) and values.
    pub k_blk: &'a Tensor,
    pub v_blk: &'a Tensor,
    /// f16 `[C, kv_heads, 128]`, context keys and values; position p lives at slot p % C.
    pub ring_k: &'a Tensor,
    pub ring_v: &'a Tensor,
    /// i32 `[1]`, context rows written so far (clamped to C and WINDOW - 1).
    pub ctx_len: &'a Tensor,
    /// i32 `[1]`, absolute position of block row 0 (newest context position + 1).
    pub block_pos: &'a Tensor,
}

fn attn_splits(cap: usize, q_rows: usize) -> usize {
    (cap.min(WINDOW - 1) + q_rows).div_ceil(ATTN_KEYS_PER_SPLIT)
}

/// Windowed block attention with explicit `is_causal` mask over block rows; GQA in `{2, 4, 8}`, scale 128^-0.5.
pub fn block_attention_with_causal(a: &BlockAttnInputs, is_causal: bool) -> Result<Tensor> {
    let q_rows = a.q.dim(0)?;
    if !(1..=LINEAR_MAX_ROWS).contains(&q_rows) {
        candle_core::bail!(
            "glm5 drafter block_attention needs q_rows in 1..={LINEAR_MAX_ROWS}, got {q_rows}"
        );
    }
    let cap = a.ring_k.dim(0)?;
    let q_heads = a.q.dim(1)?;
    let kv_heads = a.k_blk.dim(1)?;
    if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        candle_core::bail!(
            "glm5 drafter block_attention needs kv_heads >= 1 and q_heads % kv_heads == 0, got q={q_heads} kv={kv_heads}"
        );
    }
    let gqa = q_heads / kv_heads;
    check_supported_gqa("block_attention", gqa)?;
    check("attn q", a.q, &[DType::F16], &[q_rows, q_heads, HEAD_DIM])?;
    check(
        "attn k_blk",
        a.k_blk,
        &[DType::F16],
        &[q_rows, kv_heads, HEAD_DIM],
    )?;
    check(
        "attn v_blk",
        a.v_blk,
        &[DType::F16],
        &[q_rows, kv_heads, HEAD_DIM],
    )?;
    check(
        "attn ring k",
        a.ring_k,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check(
        "attn ring v",
        a.ring_v,
        &[DType::F16],
        &[cap, kv_heads, HEAD_DIM],
    )?;
    check_scalar("attn ctx_len", a.ctx_len, DType::I32)?;
    check_scalar("attn block_pos", a.block_pos, DType::I32)?;
    if cap == 0 {
        candle_core::bail!("glm5 drafter block_attention needs a ring");
    }
    let splits = attn_splits(cap, q_rows);
    let q_blocks = q_rows.div_ceil(BLOCK_ROWS);
    let part_rows = q_blocks * gqa * BLOCK_ROWS;
    let dev = a.q.device();
    // Safety: active splits write their (m, l) and partial outputs; the merge reads only splits < active_splits.
    let part_o =
        unsafe { Tensor::empty((splits, kv_heads, part_rows, HEAD_DIM), DType::F32, dev)? };
    let part_ml =
        unsafe { Tensor::empty((splits, kv_heads, part_rows, ML_FLOATS), DType::F32, dev)? };
    let out = unsafe { Tensor::empty((q_rows, q_heads, HEAD_DIM), DType::F16, dev)? };
    let args = ffi::AttnArgs {
        q: aligned_ptr("attn q", a.q, VEC_ALIGN)?,
        k_blk: aligned_ptr("attn k_blk", a.k_blk, VEC_ALIGN)?,
        v_blk: aligned_ptr("attn v_blk", a.v_blk, VEC_ALIGN)?,
        ring_k: aligned_ptr("attn ring k", a.ring_k, VEC_ALIGN)?,
        ring_v: aligned_ptr("attn ring v", a.ring_v, VEC_ALIGN)?,
        ctx_len: ptr(a.ctx_len)?,
        block_pos: ptr(a.block_pos)?,
        part_o: aligned_ptr("attn partials", &part_o, WMMA_ALIGN)?,
        part_ml: ptr(&part_ml)?,
        out: ptr(&out)?,
        cap: int(cap)?,
        kv_heads: int(kv_heads)?,
        q_rows: int(q_rows)?,
        splits: int(splits)?,
        scale: (HEAD_DIM as f32).powf(-0.5),
        is_causal: i32::from(is_causal),
    };
    status("block_attention", unsafe {
        ffi::mistralrs_glm5_drafter_block_attn_gqa(&args, int(gqa)?, stream(dev)?)
    })?;
    Ok(out)
}

/// Non-causal block attention: query row r (position P + r) sees the context positions kp with `P + r - kp < WINDOW` and
/// all `q_rows` block rows; GQA in `{2, 4, 8}`, scale 128^-0.5, fp32 softmax. Returns f16 `[q_rows, q_heads, 128]`.
pub fn block_attention(a: &BlockAttnInputs) -> Result<Tensor> {
    block_attention_with_causal(a, false)
}

pub struct PackTapsSlice<'a> {
    pub taps: &'a [&'a Tensor; TAP_COUNT],
    pub row_offset: usize,
    pub rows: usize,
    pub hidden: usize,
    pub col_start: usize,
    pub col_len: usize,
}

fn check_tap_col_slice(what: &str, hidden: usize, col_start: usize, col_len: usize) -> Result<()> {
    let full_cols = TAP_COUNT * hidden;
    if col_len < TAP_PACK_ALIGN
        || !col_start.is_multiple_of(TAP_PACK_ALIGN)
        || !col_len.is_multiple_of(TAP_PACK_ALIGN)
        || col_len > full_cols
        || col_start > full_cols - col_len
    {
        candle_core::bail!(
            "glm5 drafter {what}: invalid tap slice col_start={col_start} col_len={col_len} for full_cols={full_cols}"
        );
    }
    Ok(())
}

/// Gathers `rows` rows of column slice `[col_start..col_start + col_len]` from 5 tap tensors into f16 `[rows, col_len]`.
pub fn pack_taps_rows_slice_h(inp: &PackTapsSlice<'_>, dst: Option<&Tensor>) -> Result<Tensor> {
    let PackTapsSlice {
        taps,
        row_offset,
        rows,
        hidden,
        col_start,
        col_len,
    } = *inp;
    if rows == 0 {
        candle_core::bail!("glm5 drafter pack_taps_rows needs rows >= 1");
    }
    check_supported_hidden("pack_taps_rows", hidden)?;
    check_tap_col_slice("pack_taps_rows", hidden, col_start, col_len)?;
    let need_elems = row_offset
        .checked_add(rows)
        .and_then(|r| r.checked_mul(hidden))
        .ok_or_else(|| candle_core::Error::Msg("glm5 drafter pack_taps_rows overflow".into()))?;
    let dev = taps[0].device();
    if !dev.is_cuda() {
        candle_core::bail!("glm5 drafter pack_taps_rows expects CUDA tensors");
    }
    let mut tap_ptrs = [0u64; TAP_COUNT];
    let mut tap_dts = [0i32; TAP_COUNT];
    for (i, tap) in taps.iter().enumerate() {
        if !FLOATS.contains(&tap.dtype())
            || !tap.is_contiguous()
            || !tap.device().same_device(dev)
            || tap.elem_count() < need_elems
        {
            candle_core::bail!(
                "glm5 drafter pack_taps_rows tap {i}: expected contiguous CUDA {FLOATS:?} with >= {need_elems} elements, got {:?} {:?}",
                tap.dtype(),
                tap.dims()
            );
        }
        tap_ptrs[i] = aligned_ptr("pack_taps tap", tap, VEC_ALIGN)?;
        tap_dts[i] = dt_code(tap);
    }
    let owned_out = match dst {
        Some(d) => {
            let cap_rows = d.dim(0)?;
            check("pack_taps dst", d, &[DType::F16], &[cap_rows, col_len])?;
            if cap_rows < rows || !d.device().same_device(dev) {
                candle_core::bail!(
                    "glm5 drafter pack_taps_rows dst: expected >= {rows} rows on same CUDA device, got {cap_rows}"
                );
            }
            None
        }
        // Safety: the kernel writes every element of `[rows, col_len]`.
        None => Some(unsafe { Tensor::empty((rows, col_len), DType::F16, dev)? }),
    };
    let target = match dst {
        Some(d) => d,
        None => owned_out.as_ref().unwrap(),
    };
    let args = ffi::PackTapsArgs {
        taps: tap_ptrs,
        dst: aligned_ptr("pack_taps dst", target, VEC_ALIGN)?,
        row_offset: int(row_offset)?,
        rows: int(rows)?,
        dt: tap_dts,
        col_start: int(col_start)?,
        col_len: int(col_len)?,
        pad: 0,
    };
    status("pack_taps_rows", unsafe {
        ffi::mistralrs_glm5_drafter_pack_taps_h(&args, int(hidden)?, stream(dev)?)
    })?;
    match owned_out {
        Some(out) => Ok(out),
        None => target.narrow(0, 0, rows),
    }
}

/// Gathers `rows` rows starting at `row_offset` from 5 target tap tensors into f16 `[rows, 5 * hidden]`.
pub fn pack_taps_rows_h(
    taps: &[&Tensor; TAP_COUNT],
    row_offset: usize,
    rows: usize,
    hidden: usize,
    dst: Option<&Tensor>,
) -> Result<Tensor> {
    pack_taps_rows_slice_h(
        &PackTapsSlice {
            taps,
            row_offset,
            rows,
            hidden,
            col_start: 0,
            col_len: TAP_COUNT * hidden,
        },
        dst,
    )
}

/// Gathers `rows` rows starting at `row_offset` from 5 target tap tensors into f16 `[rows, 20480]`.
pub fn pack_taps_rows(
    taps: &[&Tensor; TAP_COUNT],
    row_offset: usize,
    rows: usize,
    dst: Option<&Tensor>,
) -> Result<Tensor> {
    pack_taps_rows_h(taps, row_offset, rows, HIDDEN, dst)
}

/// Packs `anchor_embed` (row 0) and `mask_embed` (rows 1..8) widened to f32 directly into `dst` `[8, hidden]`.
pub fn pack_block_embeds_into(
    anchor_embed: &Tensor,
    mask_embed: &Tensor,
    dst: &Tensor,
) -> Result<()> {
    let (_, hidden) = dst.dims2()?;
    check_supported_hidden("pack_block_embeds_into", hidden)?;
    check("pack_embeds dst", dst, &[DType::F32], &[BLOCK_ROWS, hidden])?;
    let dev = dst.device();
    for (what, emb) in [("anchor_embed", anchor_embed), ("mask_embed", mask_embed)] {
        if !FLOATS.contains(&emb.dtype())
            || !emb.is_contiguous()
            || !emb.device().same_device(dev)
            || emb.elem_count() != hidden
        {
            candle_core::bail!(
                "glm5 drafter pack_block_embeds_into {what}: expected contiguous CUDA {FLOATS:?} with {hidden} elements, got {:?} {:?}",
                emb.dtype(),
                emb.dims()
            );
        }
    }
    let args = ffi::PackEmbedsArgs {
        anchor: aligned_ptr("pack_embeds anchor", anchor_embed, VEC_ALIGN)?,
        mask: aligned_ptr("pack_embeds mask", mask_embed, VEC_ALIGN)?,
        dst: aligned_ptr("pack_embeds dst", dst, VEC_ALIGN)?,
        anchor_dt: dt_code(anchor_embed),
        mask_dt: dt_code(mask_embed),
    };
    status("pack_block_embeds_into", unsafe {
        ffi::mistralrs_glm5_drafter_pack_embeds_h(&args, int(hidden)?, stream(dev)?)
    })
}

/// Fused embedding lookup from device `anchor_ids` `[n_slots]` + mask block pack into f32 `[n_slots * 8, hidden]`.
pub fn embed_and_pack_block_into(
    table: &Tensor,
    anchor_ids: &Tensor,
    mask_embed: &Tensor,
    dst: &Tensor,
) -> Result<()> {
    let (vocab, hidden) = table.dims2()?;
    check_supported_hidden("embed_and_pack_block_into", hidden)?;
    if vocab == 0 || vocab > u32::MAX as usize {
        candle_core::bail!("glm5 drafter embed_and_pack_block_into invalid vocab {vocab}");
    }
    let n_slots = anchor_ids.dim(0)?;
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 drafter embed_and_pack_block_into takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    check("embed_pack table", table, &[DType::F16], &[vocab, hidden])?;
    check(
        "embed_pack anchor_ids",
        anchor_ids,
        &[DType::U32],
        &[n_slots],
    )?;
    check(
        "embed_pack dst",
        dst,
        &[DType::F32],
        &[n_slots * BLOCK_ROWS, hidden],
    )?;
    let dev = dst.device();
    if !table.device().same_device(dev)
        || !anchor_ids.device().same_device(dev)
        || !mask_embed.device().same_device(dev)
        || !FLOATS.contains(&mask_embed.dtype())
        || !mask_embed.is_contiguous()
        || mask_embed.elem_count() != hidden
    {
        candle_core::bail!("glm5 drafter embed_and_pack_block_into input device or mask mismatch");
    }
    let args = ffi::EmbedPackBlockArgs {
        table: aligned_ptr("embed_pack table", table, VEC_ALIGN)?,
        anchor_ids: ptr(anchor_ids)?,
        mask: aligned_ptr("embed_pack mask", mask_embed, VEC_ALIGN)?,
        dst: aligned_ptr("embed_pack dst", dst, VEC_ALIGN)?,
        vocab: vocab as u32,
        n_slots: int(n_slots)?,
        mask_dt: dt_code(mask_embed),
        pad: 0,
    };
    status("embed_and_pack_block_into", unsafe {
        ffi::mistralrs_glm5_drafter_embed_pack_h(&args, int(hidden)?, stream(dev)?)
    })
}

pub struct MultiKvStoreSlot<'a> {
    pub ring_k: &'a Tensor,
    pub ring_v: &'a Tensor,
    pub first_pos: &'a Tensor,
    pub row_offset: usize,
    pub rows: usize,
}

pub fn kv_store_packed_multi_with_theta(
    kv: &Tensor,
    k_w: &Tensor,
    slots: &[MultiKvStoreSlot<'_>],
    eps: f32,
    rope_theta: DrafterRopeTheta,
) -> Result<()> {
    let n_slots = slots.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 drafter kv_store_packed_multi takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    let total_rows = kv.dim(0)?;
    let cap = slots[0].ring_k.dim(0)?;
    let kv_heads = slots[0].ring_k.dim(1)?;
    if cap == 0 || kv_heads == 0 {
        candle_core::bail!("glm5 drafter kv_store_packed_multi needs non-empty ring and kv_heads");
    }
    let kv_width = kv_heads * HEAD_DIM;
    let stride = 2 * kv_width;
    check(
        "kv_store_packed_multi kv",
        kv,
        FLOATS,
        &[total_rows, stride],
    )?;
    check("kv_store_packed_multi k_w", k_w, &[DType::F32], &[HEAD_DIM])?;
    let mut ffi_slots = [ffi::MultiKvSlot::EMPTY; MAX_MULTI_SLOTS];
    let mut cursor = 0usize;
    for (i, sl) in slots.iter().enumerate() {
        if sl.rows == 0 || sl.rows > cap || sl.row_offset != cursor {
            candle_core::bail!(
                "glm5 drafter kv_store_packed_multi slot {i} invalid: offset={} expected={cursor} rows={}",
                sl.row_offset,
                sl.rows
            );
        }
        check(
            "kv_store_packed_multi ring_k",
            sl.ring_k,
            &[DType::F16],
            &[cap, kv_heads, HEAD_DIM],
        )?;
        check(
            "kv_store_packed_multi ring_v",
            sl.ring_v,
            &[DType::F16],
            &[cap, kv_heads, HEAD_DIM],
        )?;
        check_scalar("kv_store_packed_multi first_pos", sl.first_pos, DType::I32)?;
        ffi_slots[i] = ffi::MultiKvSlot {
            ring_k: ptr(sl.ring_k)?,
            ring_v: ptr(sl.ring_v)?,
            pos0: ptr(sl.first_pos)?,
            row_offset: int(sl.row_offset)?,
            rows: int(sl.rows)?,
        };
        cursor += sl.rows;
    }
    if cursor != total_rows {
        candle_core::bail!(
            "glm5 drafter kv_store_packed_multi slots cover {cursor} rows, expected {total_rows}"
        );
    }
    let kv_ptr = ptr(kv)?;
    let v_byte_off = (kv_width * kv.dtype().size_in_bytes()) as u64;
    let dt = dt_code(kv);
    let args = ffi::QkMultiArgs {
        x: kv_ptr,
        v: kv_ptr + v_byte_off,
        w: ptr(k_w)?,
        total_rows: int(total_rows)?,
        heads: int(kv_heads)?,
        x_stride: int(stride)?,
        v_stride: int(stride)?,
        x_dt: dt,
        v_dt: dt,
        ring_cap: int(cap)?,
        n_slots: int(n_slots)?,
        eps,
        pad: 0,
        slots: ffi_slots,
    };
    status("kv_store_packed_multi", unsafe {
        ffi::mistralrs_glm5_drafter_qk_norm_rope_multi_theta(
            &args,
            rope_theta as i32,
            stream(kv.device())?,
        )
    })
}

pub fn kv_store_packed_multi(
    kv: &Tensor,
    k_w: &Tensor,
    slots: &[MultiKvStoreSlot<'_>],
    eps: f32,
) -> Result<()> {
    kv_store_packed_multi_with_theta(kv, k_w, slots, eps, DrafterRopeTheta::Theta1e4)
}

pub struct MultiQkvSplitInputs<'a, 't> {
    pub qkv: &'a Tensor,
    pub q_w: &'a Tensor,
    pub k_w: &'a Tensor,
    pub pos0_list: &'a [&'t Tensor],
    pub q_heads: usize,
    pub kv_heads: usize,
    pub eps: f32,
}

pub fn qkv_norm_rope_split_multi_with_theta(
    inp: &MultiQkvSplitInputs<'_, '_>,
    rope_theta: DrafterRopeTheta,
) -> Result<(Tensor, Tensor, Tensor)> {
    let MultiQkvSplitInputs {
        qkv,
        q_w,
        k_w,
        pos0_list,
        q_heads,
        kv_heads,
        eps,
    } = *inp;
    let n_slots = pos0_list.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) || q_heads == 0 || kv_heads == 0 {
        candle_core::bail!(
            "glm5 drafter qkv_norm_rope_split_multi invalid n_slots={n_slots} q={q_heads} kv={kv_heads}"
        );
    }
    let total_rows = n_slots * BLOCK_ROWS;
    let total_heads = q_heads + 2 * kv_heads;
    check(
        "qkv_split_multi qkv",
        qkv,
        FLOATS,
        &[total_rows, total_heads * HEAD_DIM],
    )?;
    check("qkv_split_multi q_w", q_w, &[DType::F32], &[HEAD_DIM])?;
    check("qkv_split_multi k_w", k_w, &[DType::F32], &[HEAD_DIM])?;
    let mut pos0_ptrs = [0u64; MAX_MULTI_SLOTS];
    for (i, pos0) in pos0_list.iter().enumerate() {
        check_scalar("qkv_split_multi pos0", pos0, DType::I32)?;
        pos0_ptrs[i] = ptr(pos0)?;
    }
    let dev = qkv.device();
    // Safety: the kernel writes every element of q_out, k_out, and v_out.
    let q_out = unsafe { Tensor::empty((total_rows, q_heads, HEAD_DIM), DType::F16, dev)? };
    let k_out = unsafe { Tensor::empty((total_rows, kv_heads, HEAD_DIM), DType::F16, dev)? };
    let v_out = unsafe { Tensor::empty((total_rows, kv_heads, HEAD_DIM), DType::F16, dev)? };
    let args = ffi::QkvSplitMultiArgs {
        qkv: ptr(qkv)?,
        q_w: ptr(q_w)?,
        k_w: ptr(k_w)?,
        q_out: ptr(&q_out)?,
        k_out: ptr(&k_out)?,
        v_out: ptr(&v_out)?,
        pos0: pos0_ptrs,
        n_slots: int(n_slots)?,
        q_heads: int(q_heads)?,
        kv_heads: int(kv_heads)?,
        dt: dt_code(qkv),
        eps,
        pad: 0,
    };
    status("qkv_norm_rope_split_multi", unsafe {
        ffi::mistralrs_glm5_drafter_qkv_split_multi_theta(&args, rope_theta as i32, stream(dev)?)
    })?;
    Ok((q_out, k_out, v_out))
}

pub fn qkv_norm_rope_split_multi(
    inp: &MultiQkvSplitInputs<'_, '_>,
) -> Result<(Tensor, Tensor, Tensor)> {
    qkv_norm_rope_split_multi_with_theta(inp, DrafterRopeTheta::Theta1e4)
}

pub struct MultiBlockAttnSlot<'a> {
    pub ring_k: &'a Tensor,
    pub ring_v: &'a Tensor,
    pub ctx_len: &'a Tensor,
    pub block_pos: &'a Tensor,
}

pub fn block_attention_multi_with_causal(
    q: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    slots: &[MultiBlockAttnSlot<'_>],
    is_causal: bool,
) -> Result<Tensor> {
    let n_slots = slots.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 drafter block_attention_multi takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    let total_rows = n_slots * BLOCK_ROWS;
    let q_heads = q.dim(1)?;
    let kv_heads = k_blk.dim(1)?;
    if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        candle_core::bail!(
            "glm5 drafter block_attention_multi needs kv_heads >= 1 and q_heads % kv_heads == 0, got q={q_heads} kv={kv_heads}"
        );
    }
    let gqa = q_heads / kv_heads;
    check_supported_gqa("block_attention_multi", gqa)?;
    check(
        "multi_attn q",
        q,
        &[DType::F16],
        &[total_rows, q_heads, HEAD_DIM],
    )?;
    check(
        "multi_attn k_blk",
        k_blk,
        &[DType::F16],
        &[total_rows, kv_heads, HEAD_DIM],
    )?;
    check(
        "multi_attn v_blk",
        v_blk,
        &[DType::F16],
        &[total_rows, kv_heads, HEAD_DIM],
    )?;
    let mut ffi_slots = [ffi::MultiAttnSlot::EMPTY; MAX_MULTI_SLOTS];
    let mut max_cap = 0usize;
    for (i, sl) in slots.iter().enumerate() {
        let cap = sl.ring_k.dim(0)?;
        if cap == 0 {
            candle_core::bail!("glm5 drafter block_attention_multi slot {i} empty ring");
        }
        check(
            "multi_attn ring_k",
            sl.ring_k,
            &[DType::F16],
            &[cap, kv_heads, HEAD_DIM],
        )?;
        check(
            "multi_attn ring_v",
            sl.ring_v,
            &[DType::F16],
            &[cap, kv_heads, HEAD_DIM],
        )?;
        check_scalar("multi_attn ctx_len", sl.ctx_len, DType::I32)?;
        check_scalar("multi_attn block_pos", sl.block_pos, DType::I32)?;
        ffi_slots[i] = ffi::MultiAttnSlot {
            ring_k: aligned_ptr("multi_attn ring_k", sl.ring_k, VEC_ALIGN)?,
            ring_v: aligned_ptr("multi_attn ring_v", sl.ring_v, VEC_ALIGN)?,
            ctx_len: ptr(sl.ctx_len)?,
            block_pos: ptr(sl.block_pos)?,
            cap: int(cap)?,
            pad: 0,
        };
        max_cap = max_cap.max(cap);
    }
    let splits = attn_splits(max_cap, BLOCK_ROWS);
    let part_rows = n_slots * gqa * BLOCK_ROWS;
    let dev = q.device();
    // Safety: active splits write their (m, l) and partial outputs; merge reads only splits < active_splits.
    let part_o =
        unsafe { Tensor::empty((splits, kv_heads, part_rows, HEAD_DIM), DType::F32, dev)? };
    let part_ml =
        unsafe { Tensor::empty((splits, kv_heads, part_rows, ML_FLOATS), DType::F32, dev)? };
    let out = unsafe { Tensor::empty((total_rows, q_heads, HEAD_DIM), DType::F16, dev)? };
    let args = ffi::MultiAttnArgs {
        q: aligned_ptr("multi_attn q", q, VEC_ALIGN)?,
        k_blk: aligned_ptr("multi_attn k_blk", k_blk, VEC_ALIGN)?,
        v_blk: aligned_ptr("multi_attn v_blk", v_blk, VEC_ALIGN)?,
        part_o: aligned_ptr("multi_attn partials", &part_o, WMMA_ALIGN)?,
        part_ml: ptr(&part_ml)?,
        out: ptr(&out)?,
        n_slots: int(n_slots)?,
        kv_heads: int(kv_heads)?,
        splits: int(splits)?,
        scale: (HEAD_DIM as f32).powf(-0.5),
        is_causal: i32::from(is_causal),
        pad: 0,
        slots: ffi_slots,
    };
    status("block_attention_multi", unsafe {
        ffi::mistralrs_glm5_drafter_block_attn_multi_gqa(&args, int(gqa)?, stream(dev)?)
    })?;
    Ok(out)
}

pub fn block_attention_multi(
    q: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    slots: &[MultiBlockAttnSlot<'_>],
) -> Result<Tensor> {
    block_attention_multi_with_causal(q, k_blk, v_blk, slots, false)
}

#[derive(Clone, Copy, Debug)]
pub struct MultiTapRange {
    pub src_offset: usize,
    pub rows: usize,
}

pub fn pack_multi_taps_rows_h(
    taps: &[&Tensor; TAP_COUNT],
    ranges: &[MultiTapRange],
    hidden: usize,
    dst: Option<&Tensor>,
) -> Result<Tensor> {
    let n_slots = ranges.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 drafter pack_multi_taps_rows takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    check_supported_hidden("pack_multi_taps_rows", hidden)?;
    let tap_width = TAP_COUNT * hidden;
    let dev = taps[0].device();
    if !dev.is_cuda() {
        candle_core::bail!("glm5 drafter pack_multi_taps_rows expects CUDA tensors");
    }
    let mut src_offsets = [0i32; MAX_MULTI_SLOTS];
    let mut dst_offsets = [0i32; MAX_MULTI_SLOTS];
    let mut rows_arr = [0i32; MAX_MULTI_SLOTS];
    let mut total_rows = 0usize;
    let mut max_src_end = 0usize;
    for (i, r) in ranges.iter().enumerate() {
        if r.rows == 0 {
            candle_core::bail!("glm5 drafter pack_multi_taps_rows slot {i} has 0 rows");
        }
        src_offsets[i] = int(r.src_offset)?;
        dst_offsets[i] = int(total_rows)?;
        rows_arr[i] = int(r.rows)?;
        total_rows += r.rows;
        max_src_end = max_src_end.max(r.src_offset + r.rows);
    }
    let need_elems = max_src_end
        .checked_mul(hidden)
        .ok_or_else(|| candle_core::Error::Msg("pack_multi_taps_rows overflow".into()))?;
    let mut tap_ptrs = [0u64; TAP_COUNT];
    let mut tap_dts = [0i32; TAP_COUNT];
    for (i, tap) in taps.iter().enumerate() {
        if !FLOATS.contains(&tap.dtype())
            || !tap.is_contiguous()
            || !tap.device().same_device(dev)
            || tap.elem_count() < need_elems
        {
            candle_core::bail!(
                "glm5 drafter pack_multi_taps_rows tap {i}: expected contiguous CUDA {FLOATS:?} >= {need_elems} elems"
            );
        }
        tap_ptrs[i] = aligned_ptr("pack_multi_taps tap", tap, VEC_ALIGN)?;
        tap_dts[i] = dt_code(tap);
    }
    let owned_out = match dst {
        Some(d) => {
            let cap_rows = d.dim(0)?;
            check(
                "pack_multi_taps dst",
                d,
                &[DType::F16],
                &[cap_rows, tap_width],
            )?;
            if cap_rows < total_rows || !d.device().same_device(dev) {
                candle_core::bail!("glm5 drafter pack_multi_taps dst too small");
            }
            None
        }
        // Safety: kernel writes all `[total_rows, tap_width]` elements.
        None => Some(unsafe { Tensor::empty((total_rows, tap_width), DType::F16, dev)? }),
    };
    let target = dst.unwrap_or_else(|| owned_out.as_ref().unwrap());
    let args = ffi::PackMultiTapsArgs {
        taps: tap_ptrs,
        dst: aligned_ptr("pack_multi_taps dst", target, VEC_ALIGN)?,
        total_rows: int(total_rows)?,
        n_slots: int(n_slots)?,
        dt: tap_dts,
        src_offsets,
        dst_offsets,
        rows: rows_arr,
        col_start: 0,
        col_len: int(tap_width)?,
        pad: 0,
    };
    status("pack_multi_taps_rows", unsafe {
        ffi::mistralrs_glm5_drafter_pack_multi_taps_h(&args, int(hidden)?, stream(dev)?)
    })?;
    match owned_out {
        Some(out) => Ok(out),
        None => target.narrow(0, 0, total_rows),
    }
}

pub fn pack_multi_taps_rows(
    taps: &[&Tensor; TAP_COUNT],
    ranges: &[MultiTapRange],
    dst: Option<&Tensor>,
) -> Result<Tensor> {
    pack_multi_taps_rows_h(taps, ranges, HIDDEN, dst)
}

pub struct PackMultiTapsSlice<'a> {
    pub taps: &'a [&'a Tensor; TAP_COUNT],
    pub ranges: &'a [MultiTapRange],
    pub slot_stride_rows: usize,
    pub hidden: usize,
    pub col_start: usize,
    pub col_len: usize,
}

pub fn pack_multi_taps_rows_strided_slice_h(
    inp: &PackMultiTapsSlice<'_>,
    dst: &Tensor,
) -> Result<()> {
    let PackMultiTapsSlice {
        taps,
        ranges,
        slot_stride_rows,
        hidden,
        col_start,
        col_len,
    } = *inp;
    let n_slots = ranges.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) || slot_stride_rows == 0 {
        candle_core::bail!(
            "glm5 drafter pack_multi_taps_rows_strided invalid slots={n_slots} stride={slot_stride_rows}"
        );
    }
    check_supported_hidden("pack_multi_taps_rows_strided", hidden)?;
    check_tap_col_slice("pack_multi_taps_rows_strided", hidden, col_start, col_len)?;
    let dev = taps[0].device();
    if !dev.is_cuda() {
        candle_core::bail!("glm5 drafter pack_multi_taps_rows_strided expects CUDA tensors");
    }
    let total_rows = n_slots
        .checked_mul(slot_stride_rows)
        .ok_or_else(|| candle_core::Error::Msg("pack_multi_taps_rows_strided overflow".into()))?;
    let cap_rows = dst.dim(0)?;
    check(
        "pack_multi_taps dst",
        dst,
        &[DType::F16],
        &[cap_rows, col_len],
    )?;
    if cap_rows < total_rows || !dst.device().same_device(dev) {
        candle_core::bail!("glm5 drafter pack_multi_taps_rows_strided dst too small");
    }
    let mut src_offsets = [0i32; MAX_MULTI_SLOTS];
    let mut dst_offsets = [0i32; MAX_MULTI_SLOTS];
    let mut rows_arr = [0i32; MAX_MULTI_SLOTS];
    let mut max_src_end = 0usize;
    for (i, r) in ranges.iter().enumerate() {
        if r.rows == 0 || r.rows > slot_stride_rows {
            candle_core::bail!(
                "glm5 drafter pack_multi_taps_rows_strided slot {i} rows {} out of 1..={slot_stride_rows}",
                r.rows
            );
        }
        src_offsets[i] = int(r.src_offset)?;
        dst_offsets[i] = int(i * slot_stride_rows)?;
        rows_arr[i] = int(r.rows)?;
        max_src_end = max_src_end.max(r.src_offset + r.rows);
    }
    let need_elems = max_src_end
        .checked_mul(hidden)
        .ok_or_else(|| candle_core::Error::Msg("pack_multi_taps_rows_strided overflow".into()))?;
    let mut tap_ptrs = [0u64; TAP_COUNT];
    let mut tap_dts = [0i32; TAP_COUNT];
    for (i, tap) in taps.iter().enumerate() {
        if !FLOATS.contains(&tap.dtype())
            || !tap.is_contiguous()
            || !tap.device().same_device(dev)
            || tap.elem_count() < need_elems
        {
            candle_core::bail!(
                "glm5 drafter pack_multi_taps_rows_strided tap {i}: expected contiguous CUDA {FLOATS:?} >= {need_elems} elems"
            );
        }
        tap_ptrs[i] = aligned_ptr("pack_multi_taps tap", tap, VEC_ALIGN)?;
        tap_dts[i] = dt_code(tap);
    }
    let args = ffi::PackMultiTapsArgs {
        taps: tap_ptrs,
        dst: aligned_ptr("pack_multi_taps dst", dst, VEC_ALIGN)?,
        total_rows: int(total_rows)?,
        n_slots: int(n_slots)?,
        dt: tap_dts,
        src_offsets,
        dst_offsets,
        rows: rows_arr,
        col_start: int(col_start)?,
        col_len: int(col_len)?,
        pad: 0,
    };
    status("pack_multi_taps_rows_strided", unsafe {
        ffi::mistralrs_glm5_drafter_pack_multi_taps_h(&args, int(hidden)?, stream(dev)?)
    })
}

pub fn pack_multi_taps_rows_strided_h(
    taps: &[&Tensor; TAP_COUNT],
    ranges: &[MultiTapRange],
    slot_stride_rows: usize,
    hidden: usize,
    dst: &Tensor,
) -> Result<()> {
    pack_multi_taps_rows_strided_slice_h(
        &PackMultiTapsSlice {
            taps,
            ranges,
            slot_stride_rows,
            hidden,
            col_start: 0,
            col_len: TAP_COUNT * hidden,
        },
        dst,
    )
}

pub fn pack_multi_taps_rows_strided(
    taps: &[&Tensor; TAP_COUNT],
    ranges: &[MultiTapRange],
    slot_stride_rows: usize,
    dst: &Tensor,
) -> Result<()> {
    pack_multi_taps_rows_strided_h(taps, ranges, slot_stride_rows, HIDDEN, dst)
}

pub fn pack_multi_block_embeds_into(
    anchors: &Tensor,
    mask_embed: &Tensor,
    n_slots: usize,
    dst: &Tensor,
) -> Result<()> {
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 drafter pack_multi_block_embeds_into takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    let (_, hidden) = dst.dims2()?;
    check_supported_hidden("pack_multi_block_embeds_into", hidden)?;
    check(
        "pack_multi_embeds dst",
        dst,
        &[DType::F32],
        &[n_slots * BLOCK_ROWS, hidden],
    )?;
    let dev = dst.device();
    if !FLOATS.contains(&anchors.dtype())
        || !anchors.is_contiguous()
        || !anchors.device().same_device(dev)
        || anchors.elem_count() != n_slots * hidden
    {
        candle_core::bail!(
            "glm5 drafter pack_multi_block_embeds_into anchors expected {} elements, got {:?}",
            n_slots * hidden,
            anchors.dims()
        );
    }
    if !FLOATS.contains(&mask_embed.dtype())
        || !mask_embed.is_contiguous()
        || !mask_embed.device().same_device(dev)
        || mask_embed.elem_count() != hidden
    {
        candle_core::bail!(
            "glm5 drafter pack_multi_block_embeds_into mask_embed expected {hidden} elements, got {:?}",
            mask_embed.dims()
        );
    }
    let args = ffi::PackMultiEmbedsArgs {
        anchors: aligned_ptr("pack_multi_embeds anchors", anchors, VEC_ALIGN)?,
        mask: aligned_ptr("pack_multi_embeds mask", mask_embed, VEC_ALIGN)?,
        dst: aligned_ptr("pack_multi_embeds dst", dst, VEC_ALIGN)?,
        n_slots: int(n_slots)?,
        anchor_dt: dt_code(anchors),
        mask_dt: dt_code(mask_embed),
        pad: 0,
    };
    status("pack_multi_block_embeds_into", unsafe {
        ffi::mistralrs_glm5_drafter_pack_multi_embeds_h(&args, int(hidden)?, stream(dev)?)
    })
}

#[cfg(all(test, feature = "v100"))]
mod tests {
    use std::time::Instant;

    use candle_core::{
        cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstreamCaptureMode},
        DType, Device, Result, Tensor,
    };
    use half::f16;

    use super::{
        block_attention, block_attention_multi, block_attention_multi_with_causal,
        block_attention_with_causal, dyn_conv, dyn_conv_add, dyn_conv_add_rms_norm,
        embed_and_pack_block_into, kv_store, kv_store_packed, kv_store_packed_multi_with_theta,
        kv_store_packed_with_theta, linear_m8, linear_m8_w4, linear_m8_w8, pack_block_embeds_into,
        pack_multi_block_embeds_into, pack_multi_taps_rows_h, pack_multi_taps_rows_strided_h,
        pack_multi_taps_rows_strided_slice_h, pack_taps_rows, pack_taps_rows_h,
        pack_taps_rows_slice_h, ptr, qk_norm_rope, qk_norm_rope_with_theta, qkv_norm_rope_split,
        qkv_norm_rope_split_multi_with_theta, qkv_norm_rope_split_with_theta, rms_norm,
        selector_lattice, selector_walk, swiglu_scaled, topk16_rows, BlockAttnInputs,
        ConvAddNormInputs, ConvSide, DrafterRopeTheta, DrafterW4Weight, DrafterW8Weight,
        KvStorePackedInputs, MultiBlockAttnSlot, MultiKvStoreSlot, MultiQkvSplitInputs,
        MultiTapRange, PackMultiTapsSlice, PackTapsSlice, QkvSplitInputs, SelectorInputs,
        BLOCK_ROWS, CANDIDATES, COEFF_WIDTH, CONV_GROUP, CONV_GROUPS, CONV_SIDES, CONV_TAPS,
        DRAFTS, GQA, GQA_2, GQA_8, HEADS, HEAD_DIM, HIDDEN, HIDDEN_2048, HIDDEN_2560, KV_HEADS,
        SELECTOR_RANK, TAP_COUNT, W4_GROUP, W8_GROUP, WINDOW,
    };
    use crate::models::glm5_next::drafter::TAP_WIDTH;
    use crate::pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    };

    const SEED: u64 = 0x6466_6c61_7368_3221;
    const VOCAB: usize = 154_880;
    const ODD_VOCAB: usize = 1003;
    const TP4_KV_HEADS: usize = 2;
    const EPS: f32 = 1e-5;
    const ROPE_THETA: f64 = 10_000.0;
    const GLU_LIMIT: f64 = 32752.0;
    const CONV_ADD_SCALE: f32 = 0.5;
    const LIN_X_STD: f32 = 20.0;
    const LIN_SCALE: f32 = 64.0;
    const LIN_F16_SCALE: f32 = 1.0 / 64.0;
    const W8_MIN_SCALE_F32: f32 = 1.0 / 16384.0;
    const LOGIT_STD: f32 = 4.0;
    const SELECTOR_G_STD: f32 = 0.3;
    const F32_TOL: f64 = 1e-6;
    const F16_OUT_TOL: f64 = 2e-3;
    const LINEAR_F32_TOL: f64 = 1e-4;
    const LINEAR_W8_TOL: f64 = 2e-2;
    const LINEAR_W4_GRID_TOL: f64 = 1e-3;
    const LINEAR_W4_GAUSS_TOL: f64 = 0.13;
    const ATTN_TOL: f64 = 5e-3;
    const LATTICE_TOL: f64 = 1e-5;
    // Walks on the reference lattice may differ from the device walk only where two scores are this close.
    const WALK_MARGIN: f64 = 1e-4;
    const SELECTOR_ROUNDS: usize = 6;
    const GRAPH_ROUNDS: usize = 5;
    const BENCH_ITERS: usize = 200;
    const GRAPH_BENCH_CALLS: usize = 20;
    const EVICT_FLOATS: usize = 32 << 20;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn uniform(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        // Irwin-Hall with four terms, scaled to unit variance.
        fn normal(&mut self) -> f32 {
            let s: f32 = (0..4).map(|_| self.uniform()).sum();
            (s - 2.0) * 3f32.sqrt()
        }
    }

    fn dev() -> Result<Device> {
        let d = Device::new_cuda(0)?;
        d.set_seed(SEED)?;
        Ok(d)
    }

    fn randn(dev: &Device, std: f32, shape: &[usize], dtype: DType) -> Result<Tensor> {
        Tensor::randn(0f32, std, shape, dev)?.to_dtype(dtype)
    }

    fn host(t: &Tensor) -> Result<Vec<f64>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect())
    }

    fn max_rel(got: &[f64], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let err = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        let scale = want.iter().map(|b| b.abs()).fold(0f64, f64::max);
        err / scale.max(f64::MIN_POSITIVE)
    }

    fn assert_close(what: &str, got: &[f64], want: &[f64], tol: f64) -> f64 {
        let r = max_rel(got, want);
        assert!(
            r <= tol,
            "{what}: max error / max |ref| = {r:.3e} > {tol:.1e}"
        );
        r
    }

    fn i32_scalar(dev: &Device, v: i32) -> Result<Tensor> {
        Tensor::new(&[v], dev)
    }

    fn copy_into(dst: &Tensor, src: &Tensor) -> Result<()> {
        assert_eq!(dst.elem_count(), src.elem_count());
        assert_eq!(dst.dtype(), src.dtype());
        let bytes = src.elem_count() * src.dtype().size_in_bytes();
        let st = dst.device().as_cuda_device()?.cuda_stream().cu_stream();
        // Safety: both are live contiguous device buffers of `bytes`, ordered on the device stream.
        unsafe { memcpy_dtod_async(ptr(dst)?, ptr(src)?, bytes, st) }
            .map_err(candle_core::Error::wrap)
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        let flat = t.flatten_all()?;
        Ok(match t.dtype() {
            DType::U32 => flat.to_vec1::<u32>()?,
            DType::F32 => flat
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect(),
            DType::F16 => flat
                .to_vec1::<f16>()?
                .into_iter()
                .map(|x| x.to_bits() as u32)
                .collect(),
            other => candle_core::bail!("no bit view of {other:?}"),
        })
    }

    fn assert_same(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
        let (x, y) = (bits(a)?, bits(b)?);
        let bad = x.iter().zip(&y).filter(|(p, q)| p != q).count();
        assert_eq!(bad, 0, "{what}: {bad} of {} elements differ", x.len());
        Ok(())
    }

    fn conv_ref(x: &[f64], coeff: &[f64], base: &[f64], rows: usize, side: usize) -> Vec<f64> {
        let mut out = vec![0f64; rows * HIDDEN];
        let cside = side * CONV_TAPS * CONV_GROUPS;
        for i in 0..rows {
            for ch in 0..HIDDEN {
                let g = ch / CONV_GROUP;
                let c0 = base[side * CONV_TAPS * HIDDEN + ch] + coeff[i * COEFF_WIDTH + cside + g];
                let mut v = c0 * x[i * HIDDEN + ch];
                if i % BLOCK_ROWS != 0 {
                    let c1 = base[(side * CONV_TAPS + 1) * HIDDEN + ch]
                        + coeff[i * COEFF_WIDTH + cside + CONV_GROUPS + g];
                    v += c1 * x[(i - 1) * HIDDEN + ch];
                }
                out[i * HIDDEN + ch] = v;
            }
        }
        out
    }

    #[test]
    fn glm5_drafter_dyn_conv_matches_reference() -> Result<()> {
        let dev = dev()?;
        let mut worst = [0f64; 3];
        for rows in [BLOCK_ROWS, 2 * BLOCK_ROWS] {
            for x_dt in [DType::F16, DType::F32] {
                for c_dt in [DType::F16, DType::F32] {
                    for side in [ConvSide::Pre, ConvSide::Post] {
                        let x = randn(&dev, 1.0, &[rows, HIDDEN], x_dt)?;
                        let coeff = randn(&dev, 1.0, &[rows, COEFF_WIDTH], c_dt)?;
                        let base = randn(&dev, 2.0, &[CONV_SIDES, CONV_TAPS, HIDDEN], DType::F32)?;
                        let side_idx = side.index() as usize;
                        let want =
                            conv_ref(&host(&x)?, &host(&coeff)?, &host(&base)?, rows, side_idx);
                        let what = format!("rows={rows} x={x_dt:?} coeff={c_dt:?} {side:?}");
                        let f32_out = dyn_conv(&x, &coeff, &base, side, DType::F32)?;
                        worst[0] = worst[0].max(assert_close(
                            &format!("{what} f32"),
                            &host(&f32_out)?,
                            &want,
                            F32_TOL,
                        ));
                        let f16_out = dyn_conv(&x, &coeff, &base, side, DType::F16)?;
                        worst[1] = worst[1].max(assert_close(
                            &format!("{what} f16"),
                            &host(&f16_out)?,
                            &want,
                            F16_OUT_TOL,
                        ));
                        let res = randn(&dev, 1.0, &[rows, HIDDEN], DType::F32)?;
                        let before = host(&res)?;
                        dyn_conv_add(&x, &coeff, &base, side, CONV_ADD_SCALE, &res)?;
                        let want_add: Vec<f64> = before
                            .iter()
                            .zip(&want)
                            .map(|(r, c)| r + CONV_ADD_SCALE as f64 * c)
                            .collect();
                        worst[2] = worst[2].max(assert_close(
                            &format!("{what} add"),
                            &host(&res)?,
                            &want_add,
                            F32_TOL,
                        ));
                    }
                }
            }
        }
        println!(
            "dyn_conv: worst rel f32 {:.2e}, f16 {:.2e}, add {:.2e}",
            worst[0], worst[1], worst[2]
        );
        Ok(())
    }

    #[test]
    fn glm5_drafter_rms_norm_matches_reference() -> Result<()> {
        let dev = dev()?;
        let rows = 3;
        let w = (randn(&dev, 0.1, &[HIDDEN], DType::F32)? + 1.0)?;
        let ws = host(&w)?;
        for (dt, scale) in [
            (DType::F32, 1e6),
            (DType::F32, 1e-5),
            (DType::F16, 1.0),
            (DType::F16, 1e-5),
        ] {
            let x = (randn(&dev, 1.0, &[rows, HIDDEN], DType::F32)? * scale)?.to_dtype(dt)?;
            let xs = host(&x)?;
            let mut want = vec![0f64; rows * HIDDEN];
            for r in 0..rows {
                let row = &xs[r * HIDDEN..(r + 1) * HIDDEN];
                let ms = row.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64;
                let inv = 1.0 / (ms + EPS as f64).sqrt();
                for c in 0..HIDDEN {
                    want[r * HIDDEN + c] = row[c] * inv * ws[c];
                }
            }
            let r = assert_close(
                &format!("rms_norm {dt:?} scale {scale:e}"),
                &host(&rms_norm(&x, &w, EPS)?)?,
                &want,
                F16_OUT_TOL,
            );
            println!("rms_norm {dt:?} scale {scale:e}: rel {r:.2e}");
        }
        Ok(())
    }

    fn rope_ref_with_theta(
        x: &[f64],
        w: &[f64],
        rows: usize,
        heads: usize,
        pos0: i64,
        theta: f64,
    ) -> Vec<f64> {
        let half = HEAD_DIM / 2;
        let mut out = vec![0f64; rows * heads * HEAD_DIM];
        for row in 0..rows {
            let pos = (pos0 + row as i64) as f32;
            for h in 0..heads {
                let base = (row * heads + h) * HEAD_DIM;
                let xs = &x[base..base + HEAD_DIM];
                let ss = xs.iter().map(|v| v * v).sum::<f64>() / HEAD_DIM as f64;
                let inv = 1.0 / (ss + EPS as f64).sqrt();
                let y: Vec<f64> = (0..HEAD_DIM).map(|d| xs[d] * inv * w[d]).collect();
                for i in 0..half {
                    let f = (1.0 / theta.powf((2 * i) as f64 / HEAD_DIM as f64)) as f32;
                    let ang = (pos * f) as f64;
                    let (s, c) = ang.sin_cos();
                    out[base + i] = y[i] * c - y[i + half] * s;
                    out[base + i + half] = y[i + half] * c + y[i] * s;
                }
            }
        }
        out
    }

    fn rope_ref(x: &[f64], w: &[f64], rows: usize, heads: usize, pos0: i64) -> Vec<f64> {
        rope_ref_with_theta(x, w, rows, heads, pos0, ROPE_THETA)
    }

    #[test]
    fn glm5_drafter_qk_norm_rope_matches_reference() -> Result<()> {
        let dev = dev()?;
        let w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let ws = host(&w)?;
        for (heads, pos0, dt) in [
            (HEADS, 0i32, DType::F32),
            (KV_HEADS, 7, DType::F16),
            (HEADS, 1_000_003, DType::F32),
            (KV_HEADS, 2_047, DType::F32),
        ] {
            let x = randn(&dev, 3.0, &[BLOCK_ROWS, heads * HEAD_DIM], dt)?;
            let got = qk_norm_rope(&x, &w, &i32_scalar(&dev, pos0)?, EPS)?;
            assert_eq!(got.dims(), [BLOCK_ROWS, heads, HEAD_DIM]);
            let want = rope_ref(&host(&x)?, &ws, BLOCK_ROWS, heads, pos0 as i64);
            let r = assert_close(
                &format!("qk_norm_rope heads={heads} pos0={pos0}"),
                &host(&got)?,
                &want,
                F16_OUT_TOL,
            );
            println!("qk_norm_rope heads={heads} pos0={pos0} {dt:?}: rel {r:.2e}");
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_qkv_norm_rope_split_matches_parts() -> Result<()> {
        let dev = dev()?;
        let q_w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let k_w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        for (q_heads, kv_heads) in [(HEADS, KV_HEADS), (GQA * TP4_KV_HEADS, TP4_KV_HEADS)] {
            let q_cols = q_heads * HEAD_DIM;
            let kv_cols = kv_heads * HEAD_DIM;
            for (rows, pos0, dt) in [
                (1usize, 0i32, DType::F16),
                (5, 19, DType::F32),
                (BLOCK_ROWS, 1_000_003, DType::F32),
            ] {
                let qkv = randn(&dev, 2.5, &[rows, q_cols + 2 * kv_cols], dt)?;
                let pos = i32_scalar(&dev, pos0)?;
                let (q, k, v) =
                    qkv_norm_rope_split(&qkv, &q_w, &k_w, &pos, q_heads, kv_heads, EPS)?;
                let q_ref =
                    qk_norm_rope(&qkv.narrow(1, 0, q_cols)?.contiguous()?, &q_w, &pos, EPS)?;
                let k_ref = qk_norm_rope(
                    &qkv.narrow(1, q_cols, kv_cols)?.contiguous()?,
                    &k_w,
                    &pos,
                    EPS,
                )?;
                let v_ref = qkv
                    .narrow(1, q_cols + kv_cols, kv_cols)?
                    .contiguous()?
                    .to_dtype(DType::F16)?
                    .reshape((rows, kv_heads, HEAD_DIM))?;
                let what = format!("qkv_split q={q_heads} kv={kv_heads} rows={rows} {dt:?}");
                assert_same(&q, &q_ref, &format!("{what} q"))?;
                assert_same(&k, &k_ref, &format!("{what} k"))?;
                assert_same(&v, &v_ref, &format!("{what} v"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_kv_store_wraps_the_ring() -> Result<()> {
        let dev = dev()?;
        let (cap, n, first) = (16usize, 5usize, 14i32);
        let ring_k = Tensor::zeros((cap, KV_HEADS, HEAD_DIM), DType::F16, &dev)?;
        let ring_v = Tensor::zeros((cap, KV_HEADS, HEAD_DIM), DType::F16, &dev)?;
        let k = randn(&dev, 1.0, &[n, KV_HEADS * HEAD_DIM], DType::F32)?;
        let v = randn(&dev, 1.0, &[n, KV_HEADS * HEAD_DIM], DType::F16)?;
        let w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let pos = i32_scalar(&dev, first)?;
        kv_store(&k, &v, &w, &ring_k, &ring_v, &pos, EPS)?;
        let roped = qk_norm_rope(&k, &w, &pos, EPS)?;
        let v3 = v.reshape((n, KV_HEADS, HEAD_DIM))?;
        let mut written = vec![false; cap];
        for j in 0..n {
            let slot = (first as usize + j) % cap;
            written[slot] = true;
            assert_same(
                &ring_k.get(slot)?,
                &roped.get(j)?,
                &format!("ring k slot {slot}"),
            )?;
            assert_same(
                &ring_v.get(slot)?,
                &v3.get(j)?,
                &format!("ring v slot {slot}"),
            )?;
        }
        for (slot, _) in written.iter().enumerate().filter(|(_, w)| !**w) {
            for ring in [&ring_k, &ring_v] {
                assert!(
                    host(&ring.get(slot)?)?.iter().all(|x| *x == 0.0),
                    "slot {slot} was touched"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_kv_store_packed_wraps_the_ring() -> Result<()> {
        let dev = dev()?;
        let (cap, n, first) = (16usize, 5usize, 14i32);
        let w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let pos = i32_scalar(&dev, first)?;
        for kv_heads in [KV_HEADS, TP4_KV_HEADS] {
            for dt in [DType::F16, DType::F32] {
                let width = kv_heads * HEAD_DIM;
                let ring_k = Tensor::zeros((cap, kv_heads, HEAD_DIM), DType::F16, &dev)?;
                let ring_v = Tensor::zeros((cap, kv_heads, HEAD_DIM), DType::F16, &dev)?;
                let kv = randn(&dev, 1.0, &[n, 2 * width], dt)?;
                kv_store_packed(&kv, &w, &ring_k, &ring_v, &pos, EPS)?;
                let k_part = kv.narrow(1, 0, width)?.contiguous()?;
                let v_part = kv
                    .narrow(1, width, width)?
                    .contiguous()?
                    .to_dtype(DType::F16)?
                    .reshape((n, kv_heads, HEAD_DIM))?;
                let roped = qk_norm_rope(&k_part, &w, &pos, EPS)?;
                let mut written = vec![false; cap];
                for j in 0..n {
                    let slot = (first as usize + j) % cap;
                    written[slot] = true;
                    assert_same(
                        &ring_k.get(slot)?,
                        &roped.get(j)?,
                        &format!("packed ring k kv={kv_heads} {dt:?} slot {slot}"),
                    )?;
                    assert_same(
                        &ring_v.get(slot)?,
                        &v_part.get(j)?,
                        &format!("packed ring v kv={kv_heads} {dt:?} slot {slot}"),
                    )?;
                }
                for (slot, _) in written.iter().enumerate().filter(|(_, w)| !**w) {
                    for ring in [&ring_k, &ring_v] {
                        assert!(
                            host(&ring.get(slot)?)?.iter().all(|x| *x == 0.0),
                            "packed slot {slot} was touched"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_linear_m8_matches_cublas_f32() -> Result<()> {
        let dev = dev()?;
        for (m, k, n) in [
            (1usize, 4096usize, 1024usize),
            (3, 4096, 4096),
            (8, 4096, 24576),
            (8, 12288, 4096),
            (7, 4096, 256),
            (8, 64, 32),
            (9, 4096, 1536),
            (12, 4096, 4096),
            (16, 4096, 6144),
            (16, 3072, 4096),
        ] {
            let x_f32 = randn(&dev, LIN_X_STD, &[m, k], DType::F32)?;
            let x = x_f32.to_dtype(DType::F16)?;
            let w = randn(&dev, 1.0, &[n, k], DType::F16)?;
            let rs = Tensor::rand(0.5f32, 2.0, m, &dev)?;
            let plain = x
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(DType::F32)?.t()?)?;
            let scaled = (plain.broadcast_mul(&rs.unsqueeze(1)?)? * LIN_SCALE as f64)?;
            let what = format!("linear m={m} K={k} N={n}");
            let got = linear_m8(&x, &w, LIN_SCALE, Some(&rs), DType::F32)?;
            let got_from_f32 = linear_m8(&x_f32, &w, LIN_SCALE, Some(&rs), DType::F32)?;
            assert_same(
                &got,
                &got_from_f32,
                &format!("{what} f32-in matches f16-in"),
            )?;
            let r1 = assert_close(
                &format!("{what} scaled f32"),
                &host(&got)?,
                &host(&scaled)?,
                LINEAR_F32_TOL,
            );
            let got = linear_m8(&x, &w, 1.0, None, DType::F32)?;
            let r2 = assert_close(
                &format!("{what} f32"),
                &host(&got)?,
                &host(&plain)?,
                LINEAR_F32_TOL,
            );
            let got = linear_m8(&x, &w, LIN_F16_SCALE, None, DType::F16)?;
            let want = (&plain * LIN_F16_SCALE as f64)?;
            let r3 = assert_close(
                &format!("{what} f16"),
                &host(&got)?,
                &host(&want)?,
                F16_OUT_TOL,
            );
            let peak = host(&scaled)?.iter().map(|v| v.abs()).fold(0f64, f64::max);
            println!(
                "{what}: rel scaled {r1:.2e} plain {r2:.2e} f16 {r3:.2e}, scaled peak {peak:.3e}"
            );
        }
        Ok(())
    }

    fn dequantize_w8_host(w8: &DrafterW8Weight) -> Result<Tensor> {
        let q = w8.q.flatten_all()?.to_vec1::<u8>()?;
        let s = w8.scales.flatten_all()?.to_vec1::<f16>()?;
        let groups = w8.k / W8_GROUP;
        let mut out = Vec::with_capacity(w8.n * w8.k);
        for row in 0..w8.n {
            for col in 0..w8.k {
                let qb = q[row * w8.k + col] as i8;
                let sc = s[row * groups + col / W8_GROUP];
                out.push(f16::from_f32(qb as f32) * sc);
            }
        }
        Tensor::from_vec(out, (w8.n, w8.k), w8.q.device())
    }

    #[test]
    fn glm5_drafter_linear_m8_w8_matches_dequant_and_f32() -> Result<()> {
        let dev = dev()?;
        let zero_w = Tensor::zeros((32, W8_GROUP), DType::F16, &dev)?;
        let zero_w8 = DrafterW8Weight::quantize(&zero_w)?;
        assert_eq!(zero_w8.bytes(), 32 * W8_GROUP + 2 * 32);
        let zero_scales = zero_w8.scales.flatten_all()?.to_vec1::<f16>()?;
        assert!(zero_scales
            .iter()
            .all(|&s| s == f16::from_f32(W8_MIN_SCALE_F32)));
        let zx = randn(&dev, 1.0, &[4, W8_GROUP], DType::F32)?;
        let zout = linear_m8_w8(&zx, &zero_w8, 1.0, None, DType::F32)?;
        assert!(host(&zout)?.iter().all(|&v| v == 0.0));

        for (m, k, n) in [
            (1usize, 4096usize, 1024usize),
            (3, 4096, 4096),
            (8, 4096, 24576),
            (8, 12288, 4096),
            (7, 4096, 256),
            (8, 64, 32),
            (9, 4096, 1536),
            (12, 4096, 4096),
            (16, 4096, 6144),
            (16, 3072, 4096),
        ] {
            let x_f32 = randn(&dev, LIN_X_STD, &[m, k], DType::F32)?;
            let x_f16 = x_f32.to_dtype(DType::F16)?;
            let w = randn(&dev, 1.0, &[n, k], DType::F16)?;
            let w8 = DrafterW8Weight::quantize(&w)?;
            assert_eq!(w8.bytes(), n * k + 2 * n * (k / W8_GROUP));
            let w_deq = dequantize_w8_host(&w8)?;
            let rs = Tensor::rand(0.5f32, 2.0, m, &dev)?;
            let what = format!("linear_w8 m={m} K={k} N={n}");

            let got_f32_in = linear_m8_w8(&x_f32, &w8, LIN_SCALE, Some(&rs), DType::F32)?;
            let got_f16_in = linear_m8_w8(&x_f16, &w8, LIN_SCALE, Some(&rs), DType::F32)?;
            let want_deq = linear_m8(&x_f16, &w_deq, LIN_SCALE, Some(&rs), DType::F32)?;
            assert_same(
                &got_f32_in,
                &got_f16_in,
                &format!("{what} f32-in vs f16-in"),
            )?;
            assert_same(
                &got_f16_in,
                &want_deq,
                &format!("{what} w8 vs dequant wmma"),
            )?;

            let plain = x_f16
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(DType::F32)?.t()?)?;
            let scaled = (plain.broadcast_mul(&rs.unsqueeze(1)?)? * LIN_SCALE as f64)?;
            let r1 = assert_close(
                &format!("{what} vs f16 weight"),
                &host(&got_f16_in)?,
                &host(&scaled)?,
                LINEAR_W8_TOL,
            );
            let got_h = linear_m8_w8(&x_f32, &w8, LIN_F16_SCALE, None, DType::F16)?;
            let want_h = linear_m8(&x_f16, &w_deq, LIN_F16_SCALE, None, DType::F16)?;
            assert_same(&got_h, &want_h, &format!("{what} f16 out"))?;
            println!("{what}: rel vs f16 {r1:.2e} (bit-equal to dequant wmma)");
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_swiglu_scaled_matches_reference() -> Result<()> {
        let dev = dev()?;
        let inter = 12288;
        let row_mul = [1f32, 30.0, 300.0, 0.01];
        let rows = row_mul.len();
        for dt in [DType::F32, DType::F16] {
            let mul = Tensor::new(&row_mul, &dev)?.unsqueeze(1)?;
            let gu = randn(&dev, 1.0, &[rows, 2 * inter], DType::F32)?
                .broadcast_mul(&mul)?
                .to_dtype(dt)?;
            let (a, s) = swiglu_scaled(&gu)?;
            let gs = host(&gu)?;
            let (av, sv) = (host(&a)?, s.to_vec1::<f32>()?);
            for r in 0..rows {
                let row = &gs[r * 2 * inter..(r + 1) * 2 * inter];
                let want: Vec<f64> = (0..inter)
                    .map(|i| {
                        let g = row[i];
                        g / (1.0 + (-g).exp()) * row[inter + i]
                    })
                    .collect();
                let m = want.iter().map(|v| v.abs()).fold(0f64, f64::max) / GLU_LIMIT;
                let s_ref = if m > 1.0 {
                    2f64.powf(m.log2().ceil())
                } else {
                    1.0
                };
                assert_eq!(sv[r] as f64, s_ref, "swiglu {dt:?} row {r} scale");
                let got: Vec<f64> = av[r * inter..(r + 1) * inter]
                    .iter()
                    .map(|v| v * sv[r] as f64)
                    .collect();
                let rel = assert_close(&format!("swiglu {dt:?} row {r}"), &got, &want, F16_OUT_TOL);
                println!("swiglu {dt:?} row {r}: scale {} rel {rel:.2e}", sv[r]);
            }
        }
        Ok(())
    }

    fn topk_ref(vals: &[f32], rows: usize, vocab: usize) -> Vec<(Vec<f32>, Vec<u32>)> {
        (0..rows)
            .map(|r| {
                let v = &vals[r * vocab..(r + 1) * vocab];
                let mut idx: Vec<u32> = (0..vocab as u32).collect();
                idx.sort_by(|&a, &b| {
                    let (x, y) = (v[a as usize], v[b as usize]);
                    match (x.is_nan(), y.is_nan()) {
                        (true, true) => a.cmp(&b),
                        (true, false) => std::cmp::Ordering::Greater,
                        (false, true) => std::cmp::Ordering::Less,
                        (false, false) => y.partial_cmp(&x).unwrap().then(a.cmp(&b)),
                    }
                });
                idx.truncate(CANDIDATES);
                (idx.iter().map(|&i| v[i as usize]).collect(), idx)
            })
            .collect()
    }

    fn check_topk(what: &str, logits: &Tensor) -> Result<()> {
        let (rows, vocab) = logits.dims2()?;
        let hv = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (v, i) = topk16_rows(logits)?;
        let (gv, gi) = (v.to_vec2::<f32>()?, i.to_vec2::<u32>()?);
        for (r, (wv, wi)) in topk_ref(&hv, rows, vocab).into_iter().enumerate() {
            assert_eq!(gi[r], wi, "{what} row {r} ids");
            for c in 0..CANDIDATES {
                let ok = gv[r][c] == wv[c] || (gv[r][c].is_nan() && wv[c].is_nan());
                assert!(ok, "{what} row {r} col {c}: {} vs {}", gv[r][c], wv[c]);
            }
        }
        Ok(())
    }

    fn rows_from(
        dev: &Device,
        rows: usize,
        vocab: usize,
        dt: DType,
        mut f: impl FnMut(usize, usize) -> f32,
    ) -> Result<Tensor> {
        let mut v = Vec::with_capacity(rows * vocab);
        for r in 0..rows {
            for c in 0..vocab {
                v.push(f(r, c));
            }
        }
        Tensor::from_vec(v, (rows, vocab), dev)?.to_dtype(dt)
    }

    // One adversarial pattern per row: equal, planted max ties, mostly NaN, saturation, -inf, ramps, f16 extremes.
    fn adversarial(rng: &mut Rng, vocab: usize) -> impl FnMut(usize, usize) -> f32 {
        let ties: Vec<usize> = (0..40).map(|_| rng.below(vocab)).collect();
        let finite: Vec<usize> = (0..5).map(|_| rng.below(vocab)).collect();
        let nan_ids: Vec<usize> = (0..7).map(|_| rng.below(vocab)).collect();
        let extremes: Vec<usize> = (0..24).map(|_| rng.below(vocab)).collect();
        let mut noise = Rng(rng.next() | 1);
        move |r, c| match r % BLOCK_ROWS {
            0 => 0.0,
            1 if ties.contains(&c) => 9.5,
            1 => noise.normal(),
            2 if finite.contains(&c) => noise.normal(),
            2 => f32::NAN,
            3 => c as f32,
            4 if finite.contains(&c) => noise.normal(),
            4 if nan_ids.contains(&c) => f32::NAN,
            4 => f32::NEG_INFINITY,
            5 => c as f32 * 1e-4,
            6 => -(c as f32) * 1e-3,
            _ => {
                if c == extremes[0] {
                    f32::INFINITY
                } else if extremes[1..12].contains(&c) {
                    65504.0
                } else if extremes[12..].contains(&c) {
                    -65504.0
                } else if c % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
        }
    }

    #[test]
    fn glm5_drafter_topk16_matches_reference() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED);
        for rows in 1..=BLOCK_ROWS {
            let t = rows_from(&dev, rows, VOCAB, DType::F16, |_, _| {
                rng.normal() * LOGIT_STD
            })?;
            check_topk(&format!("random f16 rows={rows}"), &t)?;
        }
        for dt in [DType::F16, DType::F32] {
            for vocab in [VOCAB, ODD_VOCAB] {
                let t = rows_from(&dev, BLOCK_ROWS, vocab, dt, adversarial(&mut rng, vocab))?;
                check_topk(&format!("adversarial {dt:?} vocab={vocab}"), &t)?;
                let t = rows_from(&dev, 3, vocab, dt, |_, _| rng.normal())?;
                check_topk(&format!("random {dt:?} vocab={vocab}"), &t)?;
            }
        }
        println!("topk16: random rows 1..=8 and adversarial rows (f16, f32, vocab {VOCAB} and {ODD_VOCAB}) match");
        Ok(())
    }

    struct SelectorCase {
        vals: Tensor,
        ids: Tensor,
        g: Tensor,
        anchor: Tensor,
    }

    fn lattice_ref(case: &SelectorCase, pred: &Tensor, succ: &Tensor) -> Result<Vec<f64>> {
        let ids = case.ids.flatten_all()?.to_vec1::<u32>()?;
        let anchor = case.anchor.to_vec1::<u32>()?[0];
        let vals = host(&case.vals)?;
        let g = host(&case.g)?;
        let mut pred_ids = vec![anchor; CANDIDATES];
        pred_ids.extend_from_slice(&ids[..(DRAFTS - 1) * CANDIDATES]);
        let dev = case.vals.device();
        let pr = host(&pred.index_select(&Tensor::new(pred_ids.as_slice(), dev)?, 0)?)?;
        let sr = host(&succ.index_select(&Tensor::new(ids.as_slice(), dev)?, 0)?)?;
        let mut out = vec![0f64; DRAFTS * CANDIDATES * CANDIDATES];
        for s in 0..DRAFTS {
            for p in 0..CANDIDATES {
                for c in 0..CANDIDATES {
                    let (pi, ci) = (s * CANDIDATES + p, s * CANDIDATES + c);
                    let bil: f64 = (0..SELECTOR_RANK)
                        .map(|r| {
                            pr[pi * SELECTOR_RANK + r]
                                * g[s * SELECTOR_RANK + r]
                                * sr[ci * SELECTOR_RANK + r]
                        })
                        .sum();
                    out[(s * CANDIDATES + p) * CANDIDATES + c] = vals[s * CANDIDATES + c] + bil;
                }
            }
        }
        Ok(out)
    }

    // Returns the drafts and the smallest gap between the winner and the runner-up along the path.
    fn walk_ref(lattice: &[f64], ids: &[u32]) -> (Vec<u32>, f64) {
        let mut prev = 0;
        let mut drafts = Vec::with_capacity(DRAFTS);
        let mut margin = f64::INFINITY;
        for s in 0..DRAFTS {
            let row: Vec<f64> = (0..CANDIDATES)
                .map(|c| {
                    let v = lattice[(s * CANDIDATES + prev) * CANDIDATES + c];
                    if v.is_nan() {
                        f64::NEG_INFINITY
                    } else {
                        v
                    }
                })
                .collect();
            let mut best = 0;
            for c in 1..CANDIDATES {
                if row[c] > row[best] {
                    best = c;
                }
            }
            for (c, v) in row.iter().enumerate() {
                if c != best {
                    margin = margin.min(row[best] - v);
                }
            }
            drafts.push(ids[s * CANDIDATES + best]);
            prev = best;
        }
        (drafts, margin)
    }

    fn selector_case(dev: &Device, rng: &mut Rng, vocab: usize) -> Result<SelectorCase> {
        let mut ids: Vec<u32> = (0..DRAFTS * CANDIDATES)
            .map(|_| rng.below(vocab) as u32)
            .collect();
        ids[0] = (vocab - 1) as u32;
        let mut vals = Vec::with_capacity(DRAFTS * CANDIDATES);
        for _ in 0..DRAFTS {
            let mut row: Vec<f32> = (0..CANDIDATES).map(|_| rng.normal() * LOGIT_STD).collect();
            row.sort_by(|a, b| b.partial_cmp(a).unwrap());
            vals.extend(row);
        }
        Ok(SelectorCase {
            vals: Tensor::from_vec(vals, (DRAFTS, CANDIDATES), dev)?,
            ids: Tensor::from_vec(ids, (DRAFTS, CANDIDATES), dev)?,
            g: randn(dev, SELECTOR_G_STD, &[DRAFTS, SELECTOR_RANK], DType::F32)?,
            anchor: Tensor::new(&[rng.below(vocab) as u32], dev)?,
        })
    }

    fn inputs<'a>(c: &'a SelectorCase, pred: &'a Tensor, succ: &'a Tensor) -> SelectorInputs<'a> {
        SelectorInputs {
            vals: &c.vals,
            ids: &c.ids,
            g: &c.g,
            pred,
            succ,
            anchor: &c.anchor,
        }
    }

    #[test]
    fn glm5_drafter_selector_matches_reference() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 5);
        let pred = randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?;
        let succ = randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?;
        let mut worst = 0f64;
        let mut ref_agree = 0;
        for round in 0..SELECTOR_ROUNDS {
            let case = selector_case(&dev, &mut rng, VOCAB)?;
            let inp = inputs(&case, &pred, &succ);
            let lattice = host(&selector_lattice(&inp)?)?;
            let want = lattice_ref(&case, &pred, &succ)?;
            worst = worst.max(assert_close(
                &format!("lattice round {round}"),
                &lattice,
                &want,
                LATTICE_TOL,
            ));
            let ids = case.ids.flatten_all()?.to_vec1::<u32>()?;
            let drafts = selector_walk(&inp)?.to_vec1::<u32>()?;
            assert_eq!(
                drafts,
                walk_ref(&lattice, &ids).0,
                "walk round {round} over the device lattice"
            );
            let (ref_drafts, margin) = walk_ref(&want, &ids);
            if ref_drafts == drafts {
                ref_agree += 1;
            } else {
                assert!(
                    margin < WALK_MARGIN,
                    "walk round {round} differs from the reference with margin {margin:e}"
                );
            }
        }
        let base = selector_case(&dev, &mut rng, VOCAB)?;
        let zero_g = Tensor::zeros((DRAFTS, SELECTOR_RANK), DType::F32, &dev)?;
        let ids = base.ids.to_vec2::<u32>()?;
        let nan = f32::NAN;
        let patterns: [(&str, [f32; CANDIDATES], usize); 3] = [
            ("all equal", [1.0; CANDIDATES], 0),
            (
                "NaN first, tied max at 3 and 5",
                [
                    nan, 1.0, 1.0, 5.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0,
                ],
                3,
            ),
            ("all NaN", [nan; CANDIDATES], 0),
        ];
        for (name, row, want_idx) in patterns {
            let vals: Vec<f32> = (0..DRAFTS).flat_map(|_| row).collect();
            let case = SelectorCase {
                vals: Tensor::from_vec(vals, (DRAFTS, CANDIDATES), &dev)?,
                ids: base.ids.clone(),
                g: zero_g.clone(),
                anchor: base.anchor.clone(),
            };
            let drafts = selector_walk(&inputs(&case, &pred, &succ))?.to_vec1::<u32>()?;
            let want: Vec<u32> = ids.iter().map(|r| r[want_idx]).collect();
            assert_eq!(drafts, want, "selector pattern {name}");
        }
        println!(
            "selector: lattice worst rel {worst:.2e}, walk equal on the device lattice, {ref_agree}/{SELECTOR_ROUNDS} equal on the f64 lattice, tie patterns ok"
        );
        Ok(())
    }

    struct AttnData {
        q: Tensor,
        k_blk: Tensor,
        v_blk: Tensor,
        ring_k: Tensor,
        ring_v: Tensor,
        ctx_len: Tensor,
        block_pos: Tensor,
    }

    impl AttnData {
        fn new(dev: &Device, cap: usize, ctx_len: i32, block_pos: i32, q_std: f32) -> Result<Self> {
            Self::with_kv_heads(dev, KV_HEADS, cap, ctx_len, block_pos, q_std)
        }

        fn with_kv_heads(
            dev: &Device,
            kv_heads: usize,
            cap: usize,
            ctx_len: i32,
            block_pos: i32,
            q_std: f32,
        ) -> Result<Self> {
            let q_heads = GQA * kv_heads;
            Ok(Self {
                q: randn(dev, q_std, &[BLOCK_ROWS, q_heads, HEAD_DIM], DType::F16)?,
                k_blk: randn(dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                v_blk: randn(dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                ring_k: randn(dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                ring_v: randn(dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                ctx_len: i32_scalar(dev, ctx_len)?,
                block_pos: i32_scalar(dev, block_pos)?,
            })
        }

        fn inputs(&self) -> BlockAttnInputs<'_> {
            BlockAttnInputs {
                q: &self.q,
                k_blk: &self.k_blk,
                v_blk: &self.v_blk,
                ring_k: &self.ring_k,
                ring_v: &self.ring_v,
                ctx_len: &self.ctx_len,
                block_pos: &self.block_pos,
            }
        }
    }

    fn attn_ref(d: &AttnData) -> Result<Vec<f64>> {
        attn_ref_with_causal(d, false)
    }

    fn attn_ref_with_causal(d: &AttnData, is_causal: bool) -> Result<Vec<f64>> {
        let q_rows = d.q.dim(0)?;
        let cap = d.ring_k.dim(0)?;
        let kv_heads = d.k_blk.dim(1)?;
        let q_heads = d.q.dim(1)?;
        let ctx = d.ctx_len.to_vec1::<i32>()?[0].max(0) as i64;
        let pos = d.block_pos.to_vec1::<i32>()?[0] as i64;
        let (q, kb, vb, rk, rv) = (
            host(&d.q)?,
            host(&d.k_blk)?,
            host(&d.v_blk)?,
            host(&d.ring_k)?,
            host(&d.ring_v)?,
        );
        let n = ctx.min(cap as i64);
        let scale = (HEAD_DIM as f64).powf(-0.5);
        let mut out = vec![0f64; q_rows * q_heads * HEAD_DIM];
        let row = |i: usize, kvh: usize| {
            (i * kv_heads + kvh) * HEAD_DIM..(i * kv_heads + kvh + 1) * HEAD_DIM
        };
        let gqa = q_heads / kv_heads;
        for r in 0..q_rows {
            let qp = pos + r as i64;
            let blk_end = if is_causal { r + 1 } else { q_rows };
            for h in 0..q_heads {
                let kvh = h / gqa;
                let qs = &q[(r * q_heads + h) * HEAD_DIM..(r * q_heads + h + 1) * HEAD_DIM];
                let mut keys: Vec<(&[f64], &[f64])> = Vec::new();
                for kp in pos - n..pos {
                    if qp - kp < WINDOW as i64 {
                        let slot = kp.rem_euclid(cap as i64) as usize;
                        keys.push((&rk[row(slot, kvh)], &rv[row(slot, kvh)]));
                    }
                }
                for j in 0..blk_end {
                    keys.push((&kb[row(j, kvh)], &vb[row(j, kvh)]));
                }
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|(k, _)| qs.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f64>() * scale)
                    .collect();
                let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let l: f64 = p.iter().sum();
                let o = &mut out[(r * q_heads + h) * HEAD_DIM..(r * q_heads + h + 1) * HEAD_DIM];
                for (pi, (_, v)) in p.iter().zip(&keys) {
                    for d in 0..HEAD_DIM {
                        o[d] += pi * v[d] / l;
                    }
                }
            }
        }
        Ok(out)
    }

    #[test]
    fn glm5_drafter_conv_add_rms_norm_matches_separate() -> Result<()> {
        let dev = dev()?;
        let base = randn(&dev, 0.25, &[CONV_SIDES, CONV_TAPS, HIDDEN], DType::F32)?;
        let norm_w = randn(&dev, 1.0, &[HIDDEN], DType::F32)?;
        for rows in [1usize, 8, 12, 16] {
            for dt in [DType::F16, DType::F32] {
                let x = randn(&dev, 1.5, &[rows, HIDDEN], dt)?;
                let coeff = randn(&dev, 0.2, &[rows, COEFF_WIDTH], dt)?;
                let res_sep = randn(&dev, 2.0, &[rows, HIDDEN], DType::F32)?;
                let res_fused = res_sep.copy()?.contiguous()?;
                dyn_conv_add(&x, &coeff, &base, ConvSide::Post, CONV_ADD_SCALE, &res_sep)?;
                let want_norm = rms_norm(&res_sep, &norm_w, EPS)?;
                let got_norm = dyn_conv_add_rms_norm(&ConvAddNormInputs {
                    x: &x,
                    coeff: &coeff,
                    base: &base,
                    residual: &res_fused,
                    norm_w: &norm_w,
                    scale: CONV_ADD_SCALE,
                    eps: EPS,
                })?;
                assert_same(
                    &res_fused,
                    &res_sep,
                    &format!("conv_add_rms_norm residual rows={rows} dt={dt:?}"),
                )?;
                assert_same(
                    &got_norm,
                    &want_norm,
                    &format!("conv_add_rms_norm out rows={rows} dt={dt:?}"),
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_block_attention_matches_reference() -> Result<()> {
        let dev = dev()?;
        let w = WINDOW as i32;
        let cases: [(usize, i32, i32, f32); 13] = [
            (WINDOW, 0, 0, 1.0),
            (WINDOW, 1, 1, 1.0),
            (WINDOW, 7, 7, 1.0),
            (WINDOW, w - 1, w - 1, 1.0),
            (WINDOW, w, w, 1.0),
            (WINDOW, w + 1, 5000, 1.0),
            (WINDOW, 3000, 9000, 4.0),
            (2 * WINDOW, w + 1, 3000, 1.0),
            (2 * WINDOW, 4000, 4037, 1.0),
            (WINDOW + 1, w + 1, 2100, 1.0),
            (16, 7, 7, 1.0),
            (16, 20, 100, 1.0),
            (1, 1, 1, 1.0),
        ];
        for (cap, ctx, pos, q_std) in cases {
            let d = AttnData::new(&dev, cap, ctx, pos, q_std)?;
            let got = block_attention(&d.inputs())?;
            let r = assert_close(
                &format!("block_attention cap={cap} ctx={ctx} pos={pos}"),
                &host(&got)?,
                &attn_ref(&d)?,
                ATTN_TOL,
            );
            println!("block_attention cap={cap} ctx={ctx} pos={pos} q_std={q_std}: rel {r:.2e}");
        }
        for kv_heads in [TP4_KV_HEADS, 1] {
            for (cap, ctx, pos) in [(WINDOW, 0, 0), (WINDOW, w, 5000), (16, 20, 100)] {
                let d = AttnData::with_kv_heads(&dev, kv_heads, cap, ctx, pos, 1.0)?;
                let got = block_attention(&d.inputs())?;
                assert_eq!(got.dims(), [BLOCK_ROWS, GQA * kv_heads, HEAD_DIM]);
                assert_close(
                    &format!("block_attention kv_heads={kv_heads} cap={cap} ctx={ctx} pos={pos}"),
                    &host(&got)?,
                    &attn_ref(&d)?,
                    ATTN_TOL,
                );
            }
            for q_rows in [12usize, 16] {
                let q_heads = GQA * kv_heads;
                let d = AttnData {
                    q: randn(&dev, 1.0, &[q_rows, q_heads, HEAD_DIM], DType::F16)?,
                    k_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    v_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_k: randn(&dev, 1.0, &[WINDOW, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_v: randn(&dev, 1.0, &[WINDOW, kv_heads, HEAD_DIM], DType::F16)?,
                    ctx_len: i32_scalar(&dev, 1024)?,
                    block_pos: i32_scalar(&dev, 2500)?,
                };
                let got = block_attention(&d.inputs())?;
                assert_eq!(got.dims(), [q_rows, q_heads, HEAD_DIM]);
                assert_close(
                    &format!("block_attention q_rows={q_rows} kv_heads={kv_heads}"),
                    &host(&got)?,
                    &attn_ref(&d)?,
                    ATTN_TOL,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_pack_taps_and_embeds_match_reference() -> Result<()> {
        let dev = dev()?;
        let total = 12usize;
        let t0 = randn(&dev, 1.0, &[total, HIDDEN], DType::F16)?;
        let t1 = randn(&dev, 1.0, &[1, total, HIDDEN], DType::F32)?;
        let t2 = randn(&dev, 1.0, &[total * HIDDEN], DType::F16)?;
        let t3 = randn(&dev, 1.0, &[total, HIDDEN], DType::F32)?;
        let t4 = randn(&dev, 1.0, &[1, total, HIDDEN], DType::F16)?;
        let taps = [&t0, &t1, &t2, &t3, &t4];

        let (off, rows) = (3usize, 5usize);
        let slice_tap = |t: &Tensor| -> Result<Tensor> {
            t.reshape((total, HIDDEN))?
                .narrow(0, off, rows)?
                .to_dtype(DType::F16)
        };
        let parts: Vec<Tensor> = taps.iter().map(|t| slice_tap(t)).collect::<Result<_>>()?;
        let want = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1)?;
        let got_alloc = pack_taps_rows(&taps, off, rows, None)?;
        assert_eq!(got_alloc.dims(), [rows, TAP_WIDTH]);
        assert_same(&got_alloc, &want, "pack_taps_rows allocated")?;

        let sentinel = Tensor::ones((BLOCK_ROWS, TAP_WIDTH), DType::F16, &dev)?;
        let got_into = pack_taps_rows(&taps, off, rows, Some(&sentinel))?;
        assert_eq!(got_into.dims(), [rows, TAP_WIDTH]);
        assert_same(&got_into, &want, "pack_taps_rows into dst")?;
        let tail = sentinel.narrow(0, rows, BLOCK_ROWS - rows)?;
        assert!(host(&tail)?.iter().all(|&v| v == 1.0));

        for (a_dt, m_dt) in [
            (DType::F16, DType::F16),
            (DType::F16, DType::F32),
            (DType::F32, DType::F16),
            (DType::F32, DType::F32),
        ] {
            let anchor = randn(&dev, 1.0, &[1, HIDDEN], a_dt)?;
            let mask = randn(&dev, 1.0, &[HIDDEN], m_dt)?;
            let dst = Tensor::zeros((BLOCK_ROWS, HIDDEN), DType::F32, &dev)?;
            pack_block_embeds_into(&anchor, &mask, &dst)?;
            let anchor_ref = anchor.reshape((1, HIDDEN))?.to_dtype(DType::F32)?;
            let mask_ref = mask
                .reshape((1, HIDDEN))?
                .to_dtype(DType::F32)?
                .broadcast_as((DRAFTS, HIDDEN))?
                .contiguous()?;
            let want_emb = Tensor::cat(&[&anchor_ref, &mask_ref], 0)?;
            assert_same(
                &dst,
                &want_emb,
                &format!("pack_block_embeds_into {a_dt:?} {m_dt:?}"),
            )?;
        }
        Ok(())
    }

    struct Capture {
        handle: CudaGraphHandle,
        _pool: crate::pipeline::cuda_graph::CudaGraphMemoryPoolGuard,
    }

    fn capture<T>(dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<(Capture, T)> {
        let cuda = dev.as_cuda_device()?;
        dev.synchronize()?;
        let stream = cuda.cuda_stream();
        let pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let out = f();
        let handle = if out.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let out = out?;
        let handle = handle?.expect("the drafter capture produced no graph");
        drop(scope);
        handle.upload()?;
        Ok((
            Capture {
                handle,
                _pool: pool,
            },
            out,
        ))
    }

    struct Pipeline {
        attn: AttnData,
        logits: Tensor,
        g: Tensor,
        pred: Tensor,
        succ: Tensor,
        anchor: Tensor,
        x: Tensor,
        w: Tensor,
        w8: DrafterW8Weight,
    }

    impl Pipeline {
        fn run(&self) -> Result<Vec<Tensor>> {
            let attn = block_attention(&self.attn.inputs())?;
            let (vals, ids) = topk16_rows(&self.logits)?;
            let drafts = selector_walk(&SelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &self.g,
                pred: &self.pred,
                succ: &self.succ,
                anchor: &self.anchor,
            })?;
            let lin = linear_m8(&self.x, &self.w, 1.0, None, DType::F32)?;
            let lin_w8 = linear_m8_w8(&self.x, &self.w8, 1.0, None, DType::F32)?;
            Ok(vec![attn, vals, ids, drafts, lin, lin_w8])
        }
    }

    #[test]
    fn glm5_drafter_graph_replay_matches_eager() -> Result<()> {
        let dev = dev()?;
        let mut rng = Rng(SEED ^ 9);
        let w = randn(&dev, 1.0, &[1024, HIDDEN], DType::F16)?;
        let w8 = DrafterW8Weight::quantize(&w)?;
        let p = Pipeline {
            attn: AttnData::new(&dev, WINDOW, 100, 100, 1.0)?,
            logits: randn(&dev, LOGIT_STD, &[DRAFTS, VOCAB], DType::F16)?,
            g: randn(&dev, SELECTOR_G_STD, &[DRAFTS, SELECTOR_RANK], DType::F32)?,
            pred: randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?,
            succ: randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?,
            anchor: Tensor::new(&[7u32], &dev)?,
            x: randn(&dev, 1.0, &[5, HIDDEN], DType::F16)?,
            w,
            w8,
        };
        p.run()?;
        let (cap, graph_out) = capture(&dev, || p.run())?;
        let names = [
            "attention",
            "topk vals",
            "topk ids",
            "drafts",
            "linear",
            "linear_w8",
        ];
        let w = WINDOW as i32;
        for (round, (ctx, pos)) in [(1, 1), (7, 7), (w - 1, w + 3), (w, 6000), (1500, 1500)]
            .into_iter()
            .enumerate()
        {
            copy_into(
                &p.attn.q,
                &randn(&dev, 1.0, &[BLOCK_ROWS, HEADS, HEAD_DIM], DType::F16)?,
            )?;
            copy_into(
                &p.attn.ring_k,
                &randn(&dev, 1.0, &[WINDOW, KV_HEADS, HEAD_DIM], DType::F16)?,
            )?;
            copy_into(&p.attn.ctx_len, &i32_scalar(&dev, ctx)?)?;
            copy_into(&p.attn.block_pos, &i32_scalar(&dev, pos)?)?;
            copy_into(
                &p.logits,
                &randn(&dev, LOGIT_STD, &[DRAFTS, VOCAB], DType::F16)?,
            )?;
            copy_into(&p.anchor, &Tensor::new(&[rng.below(VOCAB) as u32], &dev)?)?;
            copy_into(&p.x, &randn(&dev, 1.0, &[5, HIDDEN], DType::F16)?)?;
            cap.handle.launch()?;
            let eager = p.run()?;
            for ((g, e), name) in graph_out.iter().zip(&eager).zip(names) {
                assert_same(g, e, &format!("replay {round} {name}"))?;
            }
            cap.handle.launch()?;
            for ((g, e), name) in graph_out.iter().zip(&eager).zip(names) {
                assert_same(g, e, &format!("second replay {round} {name}"))?;
            }
        }
        println!("graph: {GRAPH_ROUNDS} rounds x 2 replays of attention + topk16 + selector_walk + linear_m8 + linear_m8_w8 bit-equal to eager");
        Ok(())
    }

    fn timed(dev: &Device, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
        f()?;
        dev.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        dev.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1e6 / iters as f64)
    }

    // Hot: GRAPH_BENCH_CALLS calls captured into one graph, so launch gaps are graph gaps. Cold: after a 128 MiB
    // read+write that evicts the 6 MiB L2, minus the eviction alone.
    fn bench(
        dev: &Device,
        what: &str,
        bytes: usize,
        f: impl Fn() -> Result<Vec<Tensor>>,
    ) -> Result<()> {
        let (cap, _keep) = capture(dev, || {
            let mut keep = Vec::new();
            for _ in 0..GRAPH_BENCH_CALLS {
                keep.extend(f()?);
            }
            Ok(keep)
        })?;
        let hot = timed(dev, BENCH_ITERS, || cap.handle.launch())? / GRAPH_BENCH_CALLS as f64;
        let evict = Tensor::zeros(EVICT_FLOATS, DType::F32, dev)?;
        let base = timed(dev, BENCH_ITERS / 4, || evict.affine(1.0, 1.0).map(drop))?;
        let both = timed(dev, BENCH_ITERS / 4, || {
            evict.affine(1.0, 1.0)?;
            f().map(drop)
        })?;
        let cold = both - base;
        println!(
            "bench {what}: hot {hot:.2} us ({:.0} GB/s), cold {cold:.2} us ({:.0} GB/s), {:.2} MB",
            bytes as f64 / hot / 1e3,
            bytes as f64 / cold / 1e3,
            bytes as f64 / 1e6
        );
        Ok(())
    }

    #[test]
    #[ignore]
    fn glm5_drafter_bench() -> Result<()> {
        let dev = dev()?;
        let f16b = DType::F16.size_in_bytes();
        let w = WINDOW as i32;
        let attn = AttnData::new(&dev, WINDOW, w, w + 100, 1.0)?;
        let kv_bytes = 2 * (WINDOW - 1 + BLOCK_ROWS) * KV_HEADS * HEAD_DIM * f16b;
        bench(&dev, "block_attention full window", kv_bytes, || {
            Ok(vec![block_attention(&attn.inputs())?])
        })?;
        let logits = randn(&dev, LOGIT_STD, &[DRAFTS, VOCAB], DType::F16)?;
        bench(
            &dev,
            "topk16 [7, 154880] f16",
            DRAFTS * VOCAB * f16b,
            || {
                let (v, i) = topk16_rows(&logits)?;
                Ok(vec![v, i])
            },
        )?;
        let pred = randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?;
        let succ = randn(&dev, 1.0, &[VOCAB, SELECTOR_RANK], DType::F16)?;
        let case = selector_case(&dev, &mut Rng(SEED), VOCAB)?;
        let rows_bytes = 2 * DRAFTS * CANDIDATES * SELECTOR_RANK * f16b;
        bench(&dev, "selector_walk", rows_bytes, || {
            Ok(vec![selector_walk(&inputs(&case, &pred, &succ))?])
        })?;
        for (k, n) in [
            (4096usize, 24576usize),
            (12288, 4096),
            (4096, 4096),
            (4096, 1024),
            (4096, 256),
        ] {
            let x = randn(&dev, 1.0, &[BLOCK_ROWS, k], DType::F16)?;
            let wt = randn(&dev, 1.0, &[n, k], DType::F16)?;
            let wt8 = DrafterW8Weight::quantize(&wt)?;
            bench(
                &dev,
                &format!("linear_m8 K={k} N={n} f32 out"),
                n * k * f16b,
                || Ok(vec![linear_m8(&x, &wt, 1.0, None, DType::F32)?]),
            )?;
            bench(
                &dev,
                &format!("linear_m8_w8 K={k} N={n} f32 out"),
                wt8.bytes(),
                || Ok(vec![linear_m8_w8(&x, &wt8, 1.0, None, DType::F32)?]),
            )?;
            bench(
                &dev,
                &format!("candle f16 matmul K={k} N={n}"),
                n * k * f16b,
                || Ok(vec![x.matmul(&wt.t()?)?]),
            )?;
        }
        let x = randn(&dev, 1.0, &[BLOCK_ROWS, HIDDEN], DType::F32)?;
        let coeff = randn(&dev, 1.0, &[BLOCK_ROWS, COEFF_WIDTH], DType::F32)?;
        let base = randn(&dev, 1.0, &[CONV_SIDES, CONV_TAPS, HIDDEN], DType::F32)?;
        let res = randn(&dev, 1.0, &[BLOCK_ROWS, HIDDEN], DType::F32)?;
        bench(&dev, "dyn_conv_add", 3 * BLOCK_ROWS * HIDDEN * 4, || {
            dyn_conv_add(&x, &coeff, &base, ConvSide::Post, 1.0, &res)?;
            Ok(vec![])
        })?;
        let nw = randn(&dev, 1.0, &[HIDDEN], DType::F32)?;
        bench(
            &dev,
            "rms_norm f32 [8, 4096]",
            BLOCK_ROWS * HIDDEN * 6,
            || Ok(vec![rms_norm(&x, &nw, EPS)?]),
        )?;
        let gu = randn(&dev, 1.0, &[BLOCK_ROWS, 2 * 12288], DType::F32)?;
        bench(
            &dev,
            "swiglu_scaled [8, 24576]",
            BLOCK_ROWS * 12288 * 10,
            || {
                let (a, s) = swiglu_scaled(&gu)?;
                Ok(vec![a, s])
            },
        )?;
        let qx = randn(&dev, 1.0, &[BLOCK_ROWS, HIDDEN], DType::F32)?;
        let qw = randn(&dev, 1.0, &[HEAD_DIM], DType::F32)?;
        let pos = i32_scalar(&dev, 4000)?;
        bench(
            &dev,
            "qk_norm_rope q [8, 32, 128]",
            BLOCK_ROWS * HIDDEN * 6,
            || Ok(vec![qk_norm_rope(&qx, &qw, &pos, EPS)?]),
        )?;
        Ok(())
    }

    #[test]
    fn hidden_2560_kernels_match_reference() -> Result<()> {
        let dev = dev()?;
        let h = HIDDEN_2560;
        let groups = h / CONV_GROUP;
        let coeff_w = CONV_SIDES * CONV_TAPS * groups;
        let rows = BLOCK_ROWS * 2;
        let x = randn(&dev, 0.5, &[rows, h], DType::F32)?;
        let coeff = randn(&dev, 0.3, &[rows, coeff_w], DType::F32)?;
        let base = randn(&dev, 0.25, &[CONV_SIDES, CONV_TAPS, h], DType::F32)?;
        let res = randn(&dev, 0.4, &[rows, h], DType::F32)?;
        let nw = randn(&dev, 0.7, &[h], DType::F32)?;

        let x_v = x.flatten_all()?.to_vec1::<f32>()?;
        let c_v = coeff.flatten_all()?.to_vec1::<f32>()?;
        let b_v = base.flatten_all()?.to_vec1::<f32>()?;
        let nw_v = nw.flatten_all()?.to_vec1::<f32>()?;

        // Check dyn_conv Pre + Post
        let got_pre = dyn_conv(&x, &coeff, &base, ConvSide::Pre, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for ch in 0..h {
                let g = ch / CONV_GROUP;
                let mut want = (b_v[ch] + c_v[r * coeff_w + g]) * x_v[r * h + ch];
                if r % BLOCK_ROWS != 0 {
                    want += (b_v[h + ch] + c_v[r * coeff_w + groups + g]) * x_v[(r - 1) * h + ch];
                }
                max_err = max_err.max((got_pre[r * h + ch] - want).abs());
            }
        }
        assert!(max_err < 1e-4, "dyn_conv 2560 max_err={max_err}");

        // Check rms_norm 2560 fast path
        let got_rn = rms_norm(&x, &nw, EPS)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut rn_err = 0.0f32;
        for r in 0..rows {
            let ss: f32 = x_v[r * h..(r + 1) * h].iter().map(|v| v * v).sum();
            let inv = (ss / h as f32 + EPS).sqrt().recip();
            for ch in 0..h {
                let want = f16::from_f32(x_v[r * h + ch] * inv * nw_v[ch]).to_f32();
                rn_err = rn_err.max((got_rn[r * h + ch] - want).abs());
            }
        }
        assert!(rn_err < 2e-3, "rms_norm 2560 rn_err={rn_err}");

        // Check fused dyn_conv_add_rms_norm 2560
        let res_ref = res.copy()?;
        dyn_conv_add(&x, &coeff, &base, ConvSide::Post, 1.0, &res_ref)?;
        let norm_ref = rms_norm(&res_ref, &nw, EPS)?;
        let norm_got = dyn_conv_add_rms_norm(&ConvAddNormInputs {
            x: &x,
            coeff: &coeff,
            base: &base,
            residual: &res,
            norm_w: &nw,
            scale: 1.0,
            eps: EPS,
        })?;
        let res_diff = (&res - &res_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let norm_diff = (norm_got.to_dtype(DType::F32)? - norm_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            res_diff < 1e-4,
            "conv_add_rms_norm 2560 res_diff={res_diff}"
        );
        assert!(
            norm_diff < 2e-3,
            "conv_add_rms_norm 2560 norm_diff={norm_diff}"
        );

        // Check pack_taps_rows_h, pack_multi_taps_rows_h, pack_block_embeds_into, pack_multi_block_embeds_into
        let taps: Vec<Tensor> = (0..5)
            .map(|_| randn(&dev, 0.5, &[6, h], DType::F16))
            .collect::<Result<_>>()?;
        let tap_refs = [&taps[0], &taps[1], &taps[2], &taps[3], &taps[4]];
        let packed = pack_taps_rows_h(&tap_refs, 1, 3, h, None)?;
        assert_eq!(packed.dims(), [3, 5 * h]);
        let expected = Tensor::cat(
            &tap_refs
                .iter()
                .map(|t| t.narrow(0, 1, 3))
                .collect::<Result<Vec<_>>>()?,
            1,
        )?;
        let tap_diff = (packed.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(tap_diff, 0.0);

        let mpacked = pack_multi_taps_rows_h(
            &tap_refs,
            &[
                MultiTapRange {
                    src_offset: 0,
                    rows: 2,
                },
                MultiTapRange {
                    src_offset: 3,
                    rows: 2,
                },
            ],
            h,
            None,
        )?;
        assert_eq!(mpacked.dims(), [4, 5 * h]);

        let anchor = randn(&dev, 0.5, &[2, h], DType::F16)?;
        let mask = randn(&dev, 0.5, &[1, h], DType::F16)?;
        let emb1 = Tensor::zeros((BLOCK_ROWS, h), DType::F32, &dev)?;
        pack_block_embeds_into(&anchor.narrow(0, 0, 1)?.contiguous()?, &mask, &emb1)?;
        let emb2 = Tensor::zeros((2 * BLOCK_ROWS, h), DType::F32, &dev)?;
        pack_multi_block_embeds_into(&anchor, &mask, 2, &emb2)?;
        let e_diff = (emb1 - emb2.narrow(0, 0, BLOCK_ROWS)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(e_diff, 0.0);
        Ok(())
    }

    #[test]
    fn hidden_2048_kernels_match_reference() -> Result<()> {
        let dev = dev()?;
        let h = HIDDEN_2048;
        let groups = h / CONV_GROUP;
        let coeff_w = CONV_SIDES * CONV_TAPS * groups;
        let rows = BLOCK_ROWS * 2;
        let x = randn(&dev, 0.5, &[rows, h], DType::F32)?;
        let x_f16 = x.to_dtype(DType::F16)?;
        let coeff = randn(&dev, 0.3, &[rows, coeff_w], DType::F32)?;
        let base = randn(&dev, 0.25, &[CONV_SIDES, CONV_TAPS, h], DType::F32)?;
        let res = randn(&dev, 0.4, &[rows, h], DType::F32)?;
        let nw = (randn(&dev, 0.2, &[h], DType::F32)? + 1.0)?;

        let x_v = x.flatten_all()?.to_vec1::<f32>()?;
        let c_v = coeff.flatten_all()?.to_vec1::<f32>()?;
        let b_v = base.flatten_all()?.to_vec1::<f32>()?;
        let nw_v = nw.flatten_all()?.to_vec1::<f32>()?;

        // Dynamic conv Pre + Post for hidden=2048.
        for side in [ConvSide::Pre, ConvSide::Post] {
            let side_idx = side.index() as usize;
            let cside = side_idx * CONV_TAPS * groups;
            let got = dyn_conv(&x, &coeff, &base, side, DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut max_err = 0.0f32;
            for r in 0..rows {
                for ch in 0..h {
                    let g = ch / CONV_GROUP;
                    let mut want = (b_v[side_idx * CONV_TAPS * h + ch]
                        + c_v[r * coeff_w + cside + g])
                        * x_v[r * h + ch];
                    if r % BLOCK_ROWS != 0 {
                        want += (b_v[(side_idx * CONV_TAPS + 1) * h + ch]
                            + c_v[r * coeff_w + cside + groups + g])
                            * x_v[(r - 1) * h + ch];
                    }
                    max_err = max_err.max((got[r * h + ch] - want).abs());
                }
            }
            assert!(max_err < 1e-4, "dyn_conv 2048 {side:?} max_err={max_err}");
        }

        // Fast vectorized rms_norm for hidden=2048 (F32 and F16 inputs).
        for (tag, inp) in [("f32", &x), ("f16", &x_f16)] {
            let inp_v = inp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let got_rn = rms_norm(inp, &nw, EPS)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut rn_err = 0.0f32;
            for r in 0..rows {
                let ss: f32 = inp_v[r * h..(r + 1) * h].iter().map(|v| v * v).sum();
                let inv = (ss / h as f32 + EPS).sqrt().recip();
                for ch in 0..h {
                    let want = f16::from_f32(inp_v[r * h + ch] * inv * nw_v[ch]).to_f32();
                    rn_err = rn_err.max((got_rn[r * h + ch] - want).abs());
                }
            }
            assert!(rn_err < 2e-3, "rms_norm 2048 {tag} rn_err={rn_err}");
        }

        // Fused dyn_conv_add_rms_norm for hidden=2048 matches separate conv_add + rms_norm (F32 and F16).
        for (tag, inp) in [("f32", &x), ("f16", &x_f16)] {
            let res_ref = res.copy()?;
            let res_got = res.copy()?;
            dyn_conv_add(inp, &coeff, &base, ConvSide::Post, 1.0, &res_ref)?;
            let norm_ref = rms_norm(&res_ref, &nw, EPS)?;
            let norm_got = dyn_conv_add_rms_norm(&ConvAddNormInputs {
                x: inp,
                coeff: &coeff,
                base: &base,
                residual: &res_got,
                norm_w: &nw,
                scale: 1.0,
                eps: EPS,
            })?;
            assert_same(
                &res_got,
                &res_ref,
                &format!("conv_add_rms_norm 2048 {tag} residual"),
            )?;
            assert_same(
                &norm_got,
                &norm_ref,
                &format!("conv_add_rms_norm 2048 {tag} out"),
            )?;
        }

        // Tap and embed packers for hidden=2048 (full width and TP4 column slices).
        let taps: Vec<Tensor> = (0..5)
            .map(|_| randn(&dev, 0.5, &[6, h], DType::F16))
            .collect::<Result<_>>()?;
        let tap_refs = [&taps[0], &taps[1], &taps[2], &taps[3], &taps[4]];
        let packed = pack_taps_rows_h(&tap_refs, 1, 3, h, None)?;
        assert_eq!(packed.dims(), [3, 5 * h]);
        let expected = Tensor::cat(
            &tap_refs
                .iter()
                .map(|t| t.narrow(0, 1, 3))
                .collect::<Result<Vec<_>>>()?,
            1,
        )?;
        assert_same(&packed, &expected, "pack_taps_rows_h 2048")?;

        let tp4_cols = (TAP_COUNT * h) / 4;
        for rank in 0..4usize {
            let col_start = rank * tp4_cols;
            let sliced = pack_taps_rows_slice_h(
                &PackTapsSlice {
                    taps: &tap_refs,
                    row_offset: 1,
                    rows: 3,
                    hidden: h,
                    col_start,
                    col_len: tp4_cols,
                },
                None,
            )?;
            let want = expected.narrow(1, col_start, tp4_cols)?.contiguous()?;
            assert_same(
                &sliced,
                &want,
                &format!("pack_taps_rows_slice_h 2048 rank={rank}"),
            )?;
        }

        let ranges = [
            MultiTapRange {
                src_offset: 0,
                rows: 2,
            },
            MultiTapRange {
                src_offset: 3,
                rows: 2,
            },
        ];
        let mpacked = pack_multi_taps_rows_h(&tap_refs, &ranges, h, None)?;
        assert_eq!(mpacked.dims(), [4, 5 * h]);
        let strided = Tensor::zeros((2 * BLOCK_ROWS, 5 * h), DType::F16, &dev)?;
        pack_multi_taps_rows_strided_h(&tap_refs, &ranges, BLOCK_ROWS, h, &strided)?;
        assert_same(
            &strided.narrow(0, 0, 2)?,
            &mpacked.narrow(0, 0, 2)?,
            "pack_multi_taps_rows_strided_h 2048 slot 0",
        )?;
        assert_same(
            &strided.narrow(0, BLOCK_ROWS, 2)?,
            &mpacked.narrow(0, 2, 2)?,
            "pack_multi_taps_rows_strided_h 2048 slot 1",
        )?;
        for rank in 0..4usize {
            let col_start = rank * tp4_cols;
            let strided_slice = Tensor::zeros((2 * BLOCK_ROWS, tp4_cols), DType::F16, &dev)?;
            pack_multi_taps_rows_strided_slice_h(
                &PackMultiTapsSlice {
                    taps: &tap_refs,
                    ranges: &ranges,
                    slot_stride_rows: BLOCK_ROWS,
                    hidden: h,
                    col_start,
                    col_len: tp4_cols,
                },
                &strided_slice,
            )?;
            assert_same(
                &strided_slice.narrow(0, 0, 2)?,
                &mpacked
                    .narrow(0, 0, 2)?
                    .narrow(1, col_start, tp4_cols)?
                    .contiguous()?,
                &format!("pack_multi_taps_rows_strided_slice_h 2048 rank={rank} slot 0"),
            )?;
            assert_same(
                &strided_slice.narrow(0, BLOCK_ROWS, 2)?,
                &mpacked
                    .narrow(0, 2, 2)?
                    .narrow(1, col_start, tp4_cols)?
                    .contiguous()?,
                &format!("pack_multi_taps_rows_strided_slice_h 2048 rank={rank} slot 1"),
            )?;
        }

        let anchor = randn(&dev, 0.5, &[2, h], DType::F16)?;
        let mask = randn(&dev, 0.5, &[1, h], DType::F16)?;
        let emb1 = Tensor::zeros((BLOCK_ROWS, h), DType::F32, &dev)?;
        pack_block_embeds_into(&anchor.narrow(0, 0, 1)?.contiguous()?, &mask, &emb1)?;
        let emb2 = Tensor::zeros((2 * BLOCK_ROWS, h), DType::F32, &dev)?;
        pack_multi_block_embeds_into(&anchor, &mask, 2, &emb2)?;
        assert_same(
            &emb1,
            &emb2.narrow(0, 0, BLOCK_ROWS)?,
            "pack_block_embeds 2048",
        )?;

        // RoPE theta = 1e7: qk_norm_rope, qkv_split (single + multi), kv_store_packed (single + multi).
        let q_w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let k_w = (randn(&dev, 0.1, &[HEAD_DIM], DType::F32)? + 1.0)?;
        let qw_h = host(&q_w)?;
        let theta_1e7 = DrafterRopeTheta::Theta1e7;
        for (heads, pos0, dt) in [
            (16usize, 0i32, DType::F32),
            (2, 7, DType::F16),
            (16, 1_000_003, DType::F32),
        ] {
            let rx = randn(&dev, 2.5, &[BLOCK_ROWS, heads * HEAD_DIM], dt)?;
            let pos = i32_scalar(&dev, pos0)?;
            let got = qk_norm_rope_with_theta(&rx, &q_w, &pos, EPS, theta_1e7)?;
            let want = rope_ref_with_theta(
                &host(&rx)?,
                &qw_h,
                BLOCK_ROWS,
                heads,
                pos0 as i64,
                theta_1e7.as_f64(),
            );
            assert_close(
                &format!("qk_norm_rope 1e7 heads={heads} pos0={pos0}"),
                &host(&got)?,
                &want,
                F16_OUT_TOL,
            );
            if pos0 > 0 {
                let got_1e4 = qk_norm_rope(&rx, &q_w, &pos, EPS)?;
                assert_ne!(
                    bits(&got)?,
                    bits(&got_1e4)?,
                    "theta 1e7 must differ from 1e4 at pos0={pos0}"
                );
            }
        }

        for (q_heads, kv_heads) in [(16usize, 2usize), (8, 1), (4, 1), (2, 1)] {
            let q_cols = q_heads * HEAD_DIM;
            let kv_cols = kv_heads * HEAD_DIM;
            let qkv = randn(&dev, 2.0, &[BLOCK_ROWS, q_cols + 2 * kv_cols], DType::F32)?;
            let pos = i32_scalar(&dev, 4_099)?;
            let (q, k, v) = qkv_norm_rope_split_with_theta(&QkvSplitInputs {
                qkv: &qkv,
                q_w: &q_w,
                k_w: &k_w,
                pos0: &pos,
                q_heads,
                kv_heads,
                eps: EPS,
                rope_theta: theta_1e7,
            })?;
            let q_ref = qk_norm_rope_with_theta(
                &qkv.narrow(1, 0, q_cols)?.contiguous()?,
                &q_w,
                &pos,
                EPS,
                theta_1e7,
            )?;
            let k_ref = qk_norm_rope_with_theta(
                &qkv.narrow(1, q_cols, kv_cols)?.contiguous()?,
                &k_w,
                &pos,
                EPS,
                theta_1e7,
            )?;
            let v_ref = qkv
                .narrow(1, q_cols + kv_cols, kv_cols)?
                .contiguous()?
                .to_dtype(DType::F16)?
                .reshape((BLOCK_ROWS, kv_heads, HEAD_DIM))?;
            assert_same(&q, &q_ref, &format!("qkv_split 1e7 q={q_heads} q"))?;
            assert_same(&k, &k_ref, &format!("qkv_split 1e7 q={q_heads} k"))?;
            assert_same(&v, &v_ref, &format!("qkv_split 1e7 q={q_heads} v"))?;
        }

        // Multi-slot qkv_split + kv_store_packed with theta = 1e7.
        let (q_heads_m, kv_heads_m) = (16usize, 2usize);
        let qkv_cols_m = (q_heads_m + 2 * kv_heads_m) * HEAD_DIM;
        let qkv0 = randn(&dev, 1.5, &[BLOCK_ROWS, qkv_cols_m], DType::F32)?;
        let qkv1 = randn(&dev, 1.5, &[BLOCK_ROWS, qkv_cols_m], DType::F32)?;
        let qkv_m = Tensor::cat(&[&qkv0, &qkv1], 0)?.contiguous()?;
        let p0 = i32_scalar(&dev, 13)?;
        let p1 = i32_scalar(&dev, 100_005)?;
        let (qm, km, vm) = qkv_norm_rope_split_multi_with_theta(
            &MultiQkvSplitInputs {
                qkv: &qkv_m,
                q_w: &q_w,
                k_w: &k_w,
                pos0_list: &[&p0, &p1],
                q_heads: q_heads_m,
                kv_heads: kv_heads_m,
                eps: EPS,
            },
            theta_1e7,
        )?;
        for (slot, (qkv_s, ps)) in [(&qkv0, &p0), (&qkv1, &p1)].into_iter().enumerate() {
            let (qs, ks, vs) = qkv_norm_rope_split_with_theta(&QkvSplitInputs {
                qkv: qkv_s,
                q_w: &q_w,
                k_w: &k_w,
                pos0: ps,
                q_heads: q_heads_m,
                kv_heads: kv_heads_m,
                eps: EPS,
                rope_theta: theta_1e7,
            })?;
            let off = slot * BLOCK_ROWS;
            assert_same(
                &qm.narrow(0, off, BLOCK_ROWS)?,
                &qs,
                &format!("qkv_split_multi 1e7 slot {slot} q"),
            )?;
            assert_same(
                &km.narrow(0, off, BLOCK_ROWS)?,
                &ks,
                &format!("qkv_split_multi 1e7 slot {slot} k"),
            )?;
            assert_same(
                &vm.narrow(0, off, BLOCK_ROWS)?,
                &vs,
                &format!("qkv_split_multi 1e7 slot {slot} v"),
            )?;
        }

        let cap_ring = 16usize;
        let kv_w_m = kv_heads_m * HEAD_DIM;
        let kv_s0 = randn(&dev, 1.0, &[5, 2 * kv_w_m], DType::F32)?;
        let kv_s1 = randn(&dev, 1.0, &[3, 2 * kv_w_m], DType::F32)?;
        let kv_all = Tensor::cat(&[&kv_s0, &kv_s1], 0)?.contiguous()?;
        let rk0 = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rv0 = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rk1 = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rv1 = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rk0_ref = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rv0_ref = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rk1_ref = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        let rv1_ref = Tensor::zeros((cap_ring, kv_heads_m, HEAD_DIM), DType::F16, &dev)?;
        kv_store_packed_with_theta(&KvStorePackedInputs {
            kv: &kv_s0,
            k_w: &k_w,
            ring_k: &rk0_ref,
            ring_v: &rv0_ref,
            first_pos: &p0,
            eps: EPS,
            rope_theta: theta_1e7,
        })?;
        kv_store_packed_with_theta(&KvStorePackedInputs {
            kv: &kv_s1,
            k_w: &k_w,
            ring_k: &rk1_ref,
            ring_v: &rv1_ref,
            first_pos: &p1,
            eps: EPS,
            rope_theta: theta_1e7,
        })?;
        kv_store_packed_multi_with_theta(
            &kv_all,
            &k_w,
            &[
                MultiKvStoreSlot {
                    ring_k: &rk0,
                    ring_v: &rv0,
                    first_pos: &p0,
                    row_offset: 0,
                    rows: 5,
                },
                MultiKvStoreSlot {
                    ring_k: &rk1,
                    ring_v: &rv1,
                    first_pos: &p1,
                    row_offset: 5,
                    rows: 3,
                },
            ],
            EPS,
            theta_1e7,
        )?;
        assert_same(&rk0, &rk0_ref, "kv_store_packed_multi 1e7 slot 0 k")?;
        assert_same(&rv0, &rv0_ref, "kv_store_packed_multi 1e7 slot 0 v")?;
        assert_same(&rk1, &rk1_ref, "kv_store_packed_multi 1e7 slot 1 k")?;
        assert_same(&rv1, &rv1_ref, "kv_store_packed_multi 1e7 slot 1 v")?;

        // GQA=8 (TP1 16Q/2KV, TP2 8Q/1KV), GQA=4 (TP4/HTP8 4Q/1KV), and GQA=2 (TP8 2Q/1KV) attention.
        let w = WINDOW as i32;
        for (gqa, kv_heads) in [(GQA_8, 2usize), (GQA_8, 1), (GQA, 1), (GQA_2, 1)] {
            let q_heads = gqa * kv_heads;
            for (cap, ctx, pos, q_rows) in [
                (WINDOW, 0i32, 0i32, BLOCK_ROWS),
                (WINDOW, 7, 7, BLOCK_ROWS),
                (WINDOW, w, 5000, BLOCK_ROWS),
                (16, 20, 100, BLOCK_ROWS),
                (WINDOW, 1024, 2500, 12),
            ] {
                let d = AttnData {
                    q: randn(&dev, 1.0, &[q_rows, q_heads, HEAD_DIM], DType::F16)?,
                    k_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    v_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_k: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_v: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ctx_len: i32_scalar(&dev, ctx)?,
                    block_pos: i32_scalar(&dev, pos)?,
                };
                let got = block_attention(&d.inputs())?;
                assert_eq!(got.dims(), [q_rows, q_heads, HEAD_DIM]);
                assert_close(
                    &format!(
                        "block_attention gqa={gqa} kv={kv_heads} cap={cap} ctx={ctx} rows={q_rows}"
                    ),
                    &host(&got)?,
                    &attn_ref(&d)?,
                    ATTN_TOL,
                );
            }

            // Multi-slot block attention for the same GQA geometry.
            let slot_specs = [(WINDOW, 0i32, 0i32), (WINDOW, 35, 35), (WINDOW, w, 5000)];
            let mut slot_data = Vec::with_capacity(slot_specs.len());
            for (cap, ctx, pos) in slot_specs {
                slot_data.push(AttnData {
                    q: randn(&dev, 1.0, &[BLOCK_ROWS, q_heads, HEAD_DIM], DType::F16)?,
                    k_blk: randn(&dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                    v_blk: randn(&dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_k: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_v: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ctx_len: i32_scalar(&dev, ctx)?,
                    block_pos: i32_scalar(&dev, pos)?,
                });
            }
            let q_cat = Tensor::cat(&slot_data.iter().map(|s| &s.q).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let k_cat = Tensor::cat(&slot_data.iter().map(|s| &s.k_blk).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let v_cat = Tensor::cat(&slot_data.iter().map(|s| &s.v_blk).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let m_slots: Vec<MultiBlockAttnSlot<'_>> = slot_data
                .iter()
                .map(|s| MultiBlockAttnSlot {
                    ring_k: &s.ring_k,
                    ring_v: &s.ring_v,
                    ctx_len: &s.ctx_len,
                    block_pos: &s.block_pos,
                })
                .collect();
            let got_m = block_attention_multi(&q_cat, &k_cat, &v_cat, &m_slots)?;
            for (si, sd) in slot_data.iter().enumerate() {
                let single = block_attention(&sd.inputs())?;
                let slice = got_m.narrow(0, si * BLOCK_ROWS, BLOCK_ROWS)?;
                assert_same(
                    &slice,
                    &single,
                    &format!("block_attention_multi gqa={gqa} kv={kv_heads} slot {si}"),
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_block_attention_causal_matches_reference() -> Result<()> {
        let dev = dev()?;
        let w = WINDOW as i32;
        for (gqa, kv_heads) in [(GQA_8, 2usize), (GQA_8, 1), (GQA, 1), (GQA_2, 1)] {
            let q_heads = gqa * kv_heads;
            // ctx=31 and ctx=32 straddle the 32-key split boundary so causal row 0 has an empty trailing split.
            for (cap, ctx, pos, q_rows) in [
                (WINDOW, 0i32, 0i32, BLOCK_ROWS),
                (WINDOW, 1, 1, BLOCK_ROWS),
                (WINDOW, 7, 7, BLOCK_ROWS),
                (WINDOW, 31, 31, BLOCK_ROWS),
                (WINDOW, 32, 32, BLOCK_ROWS),
                (WINDOW, w - 1, w - 1, BLOCK_ROWS),
                (WINDOW, w, 5000, BLOCK_ROWS),
                (WINDOW, 1024, 2500, 12),
            ] {
                let d = AttnData {
                    q: randn(&dev, 1.0, &[q_rows, q_heads, HEAD_DIM], DType::F16)?,
                    k_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    v_blk: randn(&dev, 1.0, &[q_rows, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_k: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_v: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ctx_len: i32_scalar(&dev, ctx)?,
                    block_pos: i32_scalar(&dev, pos)?,
                };
                let got_noncausal = block_attention_with_causal(&d.inputs(), false)?;
                let got_causal = block_attention_with_causal(&d.inputs(), true)?;
                assert_close(
                    &format!(
                        "block_attn noncausal gqa={gqa} kv={kv_heads} ctx={ctx} rows={q_rows}"
                    ),
                    &host(&got_noncausal)?,
                    &attn_ref_with_causal(&d, false)?,
                    ATTN_TOL,
                );
                assert_close(
                    &format!("block_attn causal gqa={gqa} kv={kv_heads} ctx={ctx} rows={q_rows}"),
                    &host(&got_causal)?,
                    &attn_ref_with_causal(&d, true)?,
                    ATTN_TOL,
                );
                // The final block row sees every block key in both causal and non-causal modes.
                assert_same(
                    &got_causal.narrow(0, q_rows - 1, 1)?,
                    &got_noncausal.narrow(0, q_rows - 1, 1)?,
                    &format!("block_attn final row gqa={gqa} ctx={ctx} rows={q_rows}"),
                )?;
                assert_ne!(
                    bits(&got_causal.narrow(0, 0, 1)?)?,
                    bits(&got_noncausal.narrow(0, 0, 1)?)?,
                    "causal mask must restrict row 0 for gqa={gqa} ctx={ctx}"
                );
            }

            let slot_specs = [
                (WINDOW, 0i32, 0i32),
                (WINDOW, 31, 31),
                (WINDOW, 35, 35),
                (WINDOW, w, 5000),
            ];
            let mut slot_data = Vec::with_capacity(slot_specs.len());
            for (cap, ctx, pos) in slot_specs {
                slot_data.push(AttnData {
                    q: randn(&dev, 1.0, &[BLOCK_ROWS, q_heads, HEAD_DIM], DType::F16)?,
                    k_blk: randn(&dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                    v_blk: randn(&dev, 1.0, &[BLOCK_ROWS, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_k: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ring_v: randn(&dev, 1.0, &[cap, kv_heads, HEAD_DIM], DType::F16)?,
                    ctx_len: i32_scalar(&dev, ctx)?,
                    block_pos: i32_scalar(&dev, pos)?,
                });
            }
            let q_cat = Tensor::cat(&slot_data.iter().map(|s| &s.q).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let k_cat = Tensor::cat(&slot_data.iter().map(|s| &s.k_blk).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let v_cat = Tensor::cat(&slot_data.iter().map(|s| &s.v_blk).collect::<Vec<_>>(), 0)?
                .contiguous()?;
            let m_slots: Vec<MultiBlockAttnSlot<'_>> = slot_data
                .iter()
                .map(|s| MultiBlockAttnSlot {
                    ring_k: &s.ring_k,
                    ring_v: &s.ring_v,
                    ctx_len: &s.ctx_len,
                    block_pos: &s.block_pos,
                })
                .collect();
            for is_causal in [false, true] {
                let got_m =
                    block_attention_multi_with_causal(&q_cat, &k_cat, &v_cat, &m_slots, is_causal)?;
                for (si, sd) in slot_data.iter().enumerate() {
                    let single = block_attention_with_causal(&sd.inputs(), is_causal)?;
                    let slice = got_m.narrow(0, si * BLOCK_ROWS, BLOCK_ROWS)?;
                    assert_same(
                        &slice,
                        &single,
                        &format!(
                            "block_attention_multi causal={is_causal} gqa={gqa} kv={kv_heads} slot {si}"
                        ),
                    )?;
                    assert_close(
                        &format!(
                            "block_attention_multi ref causal={is_causal} gqa={gqa} kv={kv_heads} slot {si}"
                        ),
                        &host(&slice)?,
                        &attn_ref_with_causal(sd, is_causal)?,
                        ATTN_TOL,
                    );
                }
            }
        }
        Ok(())
    }

    fn dequantize_w4_host(w4: &DrafterW4Weight) -> Result<Tensor> {
        let q = w4.q.flatten_all()?.to_vec1::<u8>()?;
        let s = w4.scales.flatten_all()?.to_vec1::<f16>()?;
        let groups = w4.k / W4_GROUP;
        let words_per_row = w4.k / 8;
        let mut out = Vec::with_capacity(w4.n * w4.k);
        for row in 0..w4.n {
            for w_idx in 0..words_per_row {
                let byte_off = (row * words_per_row + w_idx) * 4;
                let word = u32::from_le_bytes([
                    q[byte_off],
                    q[byte_off + 1],
                    q[byte_off + 2],
                    q[byte_off + 3],
                ]);
                let sc = s[row * groups + (w_idx * 8) / W4_GROUP];
                let qs = [
                    (word & 0xf) as i32 - 8,
                    ((word >> 16) & 0xf) as i32 - 8,
                    ((word >> 4) & 0xf) as i32 - 8,
                    ((word >> 20) & 0xf) as i32 - 8,
                    ((word >> 8) & 0xf) as i32 - 8,
                    ((word >> 24) & 0xf) as i32 - 8,
                    ((word >> 12) & 0xf) as i32 - 8,
                    ((word >> 28) & 0xf) as i32 - 8,
                ];
                for qv in qs {
                    out.push(f16::from_f32(qv as f32) * sc);
                }
            }
        }
        Tensor::from_vec(out, (w4.n, w4.k), w4.q.device())
    }

    #[test]
    fn glm5_drafter_linear_m8_w4_matches_dequant_and_f32() -> Result<()> {
        let dev = dev()?;
        let zero_w = Tensor::zeros((32, W4_GROUP), DType::F16, &dev)?;
        let zero_w4 = DrafterW4Weight::quantize(&zero_w)?;
        assert_eq!(zero_w4.bytes(), 32 * (W4_GROUP / 2) + 2 * 32);
        let zero_scales = zero_w4.scales.flatten_all()?.to_vec1::<f16>()?;
        assert!(zero_scales
            .iter()
            .all(|&s| s == f16::from_f32(W8_MIN_SCALE_F32)));
        let zx = randn(&dev, 1.0, &[4, W4_GROUP], DType::F32)?;
        let zout = linear_m8_w4(&zx, &zero_w4, 1.0, None, DType::F32)?;
        assert!(host(&zout)?.iter().all(|&v| v == 0.0));

        // Exact 4-bit grid weights must round-trip with near-machine precision (< 1e-3 rel L2 vs F16).
        let mut rng = Rng(SEED ^ 0x4444);
        let (gm, gk, gn) = (8usize, HIDDEN_2048, HIDDEN_2048);
        let mut grid_w = Vec::with_capacity(gn * gk);
        for row in 0..gn {
            for grp in 0..(gk / W4_GROUP) {
                let sc = 0.0625f32 * (1 + ((row + grp) % 4)) as f32;
                for j in 0..W4_GROUP {
                    let qv = if j == 0 {
                        -8i32
                    } else if j == 1 {
                        7i32
                    } else {
                        (rng.below(16) as i32) - 8
                    };
                    grid_w.push(f16::from_f32(qv as f32 * sc));
                }
            }
        }
        let grid_wt = Tensor::from_vec(grid_w, (gn, gk), &dev)?;
        let grid_w4 = DrafterW4Weight::quantize(&grid_wt)?;
        let gx = randn(&dev, 1.0, &[gm, gk], DType::F16)?;
        let got_grid = linear_m8_w4(&gx, &grid_w4, 1.0, None, DType::F32)?;
        let want_grid = linear_m8(&gx, &grid_wt, 1.0, None, DType::F32)?;
        assert_close(
            "linear_w4 exact 4-bit grid",
            &host(&got_grid)?,
            &host(&want_grid)?,
            LINEAR_W4_GRID_TOL,
        );

        for (m, k, n) in [
            (1usize, HIDDEN_2048, HIDDEN_2048),
            (7, HIDDEN_2048, HIDDEN_2048),
            (8, HIDDEN_2048, 2560),
            (8, HIDDEN_2048, 12_288),
            (8, 6144, HIDDEN_2048),
            (8, 10_240, HIDDEN_2048),
            (8, W4_GROUP, 32),
            (16, HIDDEN_2048, HIDDEN_2048),
            (64, HIDDEN_2048, HIDDEN_2048),
        ] {
            let x_f32 = randn(&dev, LIN_X_STD, &[m, k], DType::F32)?;
            let x_f16 = x_f32.to_dtype(DType::F16)?;
            let w = randn(&dev, 1.0, &[n, k], DType::F16)?;
            let w4 = DrafterW4Weight::quantize(&w)?;
            assert_eq!(w4.bytes(), n * (k / 2) + 2 * n * (k / W4_GROUP));
            let w_deq = dequantize_w4_host(&w4)?;
            let rs = Tensor::rand(0.5f32, 2.0, m, &dev)?;
            let what = format!("linear_w4 m={m} K={k} N={n}");

            let got_f32_in = linear_m8_w4(&x_f32, &w4, LIN_SCALE, Some(&rs), DType::F32)?;
            let got_f16_in = linear_m8_w4(&x_f16, &w4, LIN_SCALE, Some(&rs), DType::F32)?;
            let want_deq = linear_m8(&x_f16, &w_deq, LIN_SCALE, Some(&rs), DType::F32)?;
            assert_same(
                &got_f32_in,
                &got_f16_in,
                &format!("{what} f32-in vs f16-in"),
            )?;
            let r_deq = assert_close(
                &format!("{what} vs dequant wmma"),
                &host(&got_f16_in)?,
                &host(&want_deq)?,
                LINEAR_F32_TOL,
            );

            let plain = x_f16
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(DType::F32)?.t()?)?;
            let scaled = (plain.broadcast_mul(&rs.unsqueeze(1)?)? * LIN_SCALE as f64)?;
            let r_f16 = assert_close(
                &format!("{what} vs f16 weight"),
                &host(&got_f16_in)?,
                &host(&scaled)?,
                LINEAR_W4_GAUSS_TOL,
            );

            let got_h = linear_m8_w4(&x_f32, &w4, LIN_F16_SCALE, None, DType::F16)?;
            let want_h = linear_m8(&x_f16, &w_deq, LIN_F16_SCALE, None, DType::F16)?;
            assert_close(
                &format!("{what} f16 out"),
                &host(&got_h)?,
                &host(&want_h)?,
                F16_OUT_TOL,
            );
            println!("{what}: rel vs deq {r_deq:.2e}, vs f16 {r_f16:.2e}");
        }
        Ok(())
    }

    #[test]
    fn glm5_drafter_embed_and_pack_block_matches_pack_block_embeds() -> Result<()> {
        let dev = dev()?;
        let vocab = 1024usize;
        for hidden in [HIDDEN_2048, HIDDEN_2560, HIDDEN] {
            let table = randn(&dev, 1.0, &[vocab, hidden], DType::F16)?;
            let mask = randn(&dev, 1.0, &[1, hidden], DType::F16)?;
            for n_slots in [1usize, 4] {
                let ids: Vec<u32> = (0..n_slots)
                    .map(|i| ((i * 137 + 19) % vocab) as u32)
                    .collect();
                let anchor_ids = Tensor::from_vec(ids, n_slots, &dev)?;
                let anchor_embeds = table.index_select(&anchor_ids, 0)?.contiguous()?;
                let want = Tensor::zeros((n_slots * BLOCK_ROWS, hidden), DType::F32, &dev)?;
                let got = Tensor::zeros((n_slots * BLOCK_ROWS, hidden), DType::F32, &dev)?;
                if n_slots == 1 {
                    pack_block_embeds_into(&anchor_embeds, &mask, &want)?;
                } else {
                    pack_multi_block_embeds_into(&anchor_embeds, &mask, n_slots, &want)?;
                }
                embed_and_pack_block_into(&table, &anchor_ids, &mask, &got)?;
                assert_same(
                    &got,
                    &want,
                    &format!("embed_and_pack_block H={hidden} slots={n_slots}"),
                )?;
            }
        }
        Ok(())
    }
}
