use candle_core::{DType, Result, Tensor};
use half::f16;

pub const LEAPQUANT_DIM: usize = 128;
pub const LEAPQUANT_RANK: usize = 4;
pub const LEAPQUANT_FLUSH_WIN: usize = 16;
pub const LEAPQUANT_RING_CAP: usize = 32;
pub const LEAPQUANT_MAX_VERIFY_ROWS: usize = 16;
pub const LEAPQUANT_MAX_DECODE_BATCH: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedLeapQuantKdaRow {
    pub conv_state: [u64; 3],
    pub state: u64,
    pub k_buf: u64,
    pub u_buf: u64,
    pub g_buf: u64,
    pub hcnt_dev: u64,
}

const _: () = assert!(std::mem::size_of::<RaggedLeapQuantKdaRow>() == 64);

pub const LEAPQUANT_SQ_OFFSET: usize = 0;
pub const LEAPQUANT_SQ_BYTES: usize = LEAPQUANT_DIM * LEAPQUANT_DIM;
pub const LEAPQUANT_SK_OFFSET: usize = LEAPQUANT_SQ_BYTES;
pub const LEAPQUANT_SV_OFFSET: usize = LEAPQUANT_SK_OFFSET + LEAPQUANT_DIM * 4;
pub const LEAPQUANT_UQ_OFFSET: usize = LEAPQUANT_SV_OFFSET + LEAPQUANT_DIM * 4;
pub const LEAPQUANT_HEAD_BYTES: usize =
    LEAPQUANT_UQ_OFFSET + LEAPQUANT_RANK * (2 * LEAPQUANT_DIM) * 2;
pub const LEAPQUANT_HEAD_F32_WORDS: usize = LEAPQUANT_HEAD_BYTES / 4;

const LEAPQUANT_QMAX: f32 = 127.0;
const LEAPQUANT_INV_QMAX: f32 = 1.0 / 127.0;
const LEAPQUANT_EPS: f32 = 1e-12;
const LEAPQUANT_MAGIC_XOR: u32 = 0x8080_8080;
const LEAPQUANT_H2_EXP: u32 = 0x6464_6464;
const LEAPQUANT_F32_EXP: u32 = 0x4B00_0000;
const LEAPQUANT_H2_BIAS: f32 = 1152.0;
const LEAPQUANT_F32_BIAS: f32 = 8_388_736.0;
const LEAPQUANT_RNE_MAGIC: f32 = 12_582_912.0;
const SUBSPACE_ITERS: usize = 2;
const MGS_NORM2_MIN: f32 = 1e-24;
const F16_MAX_FINITE: f32 = 65504.0;

#[inline]
fn cuda_byte_perm(a: u32, b: u32, sel: u32) -> u32 {
    let bytes = [
        (a & 0xff) as u8,
        ((a >> 8) & 0xff) as u8,
        ((a >> 16) & 0xff) as u8,
        ((a >> 24) & 0xff) as u8,
        (b & 0xff) as u8,
        ((b >> 8) & 0xff) as u8,
        ((b >> 16) & 0xff) as u8,
        ((b >> 24) & 0xff) as u8,
    ];
    let b0 = bytes[(sel & 0x7) as usize] as u32;
    let b1 = bytes[((sel >> 4) & 0x7) as usize] as u32;
    let b2 = bytes[((sel >> 8) & 0x7) as usize] as u32;
    let b3 = bytes[((sel >> 12) & 0x7) as usize] as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

#[inline]
fn hsub2_bits(raw: u32, bias: f16) -> [f16; 2] {
    let lo = f16::from_bits((raw & 0xffff) as u16);
    let hi = f16::from_bits((raw >> 16) as u16);
    let b = bias.to_f32();
    [
        f16::from_f32(lo.to_f32() - b),
        f16::from_f32(hi.to_f32() - b),
    ]
}

#[inline]
pub fn i8x4_to_half2x2(packed_i8x4: u32) -> ([f16; 2], [f16; 2]) {
    let wa = packed_i8x4 ^ LEAPQUANT_MAGIC_XOR;
    let raw_lo = cuda_byte_perm(wa, LEAPQUANT_H2_EXP, 0x4140);
    let raw_hi = cuda_byte_perm(wa, LEAPQUANT_H2_EXP, 0x4342);
    let bias = f16::from_f32(LEAPQUANT_H2_BIAS);
    (hsub2_bits(raw_lo, bias), hsub2_bits(raw_hi, bias))
}

#[inline]
pub fn xored_byte_to_f32(xored_i8x4: u32, byte_idx: usize) -> f32 {
    let raw = cuda_byte_perm(xored_i8x4, LEAPQUANT_F32_EXP, 0x7650 + byte_idx as u32);
    f32::from_bits(raw) - LEAPQUANT_F32_BIAS
}

#[inline]
pub fn f32x4_to_i8x4(x0: f32, x1: f32, x2: f32, x3: f32) -> u32 {
    let c0 = x0.clamp(-LEAPQUANT_QMAX, LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    let c1 = x1.clamp(-LEAPQUANT_QMAX, LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    let c2 = x2.clamp(-LEAPQUANT_QMAX, LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    let c3 = x3.clamp(-LEAPQUANT_QMAX, LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    let p01 = cuda_byte_perm(c0.to_bits(), c1.to_bits(), 0x0040);
    let p23 = cuda_byte_perm(c2.to_bits(), c3.to_bits(), 0x0040);
    cuda_byte_perm(p01, p23, 0x5410)
}

#[inline]
pub fn q0_elem(v: usize, r: usize) -> f32 {
    let mut x = ((v * 4 + r) as u32)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(0x7F4A_7C15);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    ((x >> 8) as i32 as f32) * (1.0 / 8_388_608.0) - 1.0
}

fn mgs_ortho_cols(mat: &mut [[f32; LEAPQUANT_DIM]; LEAPQUANT_RANK]) {
    for j in 0..LEAPQUANT_RANK {
        for c in 0..j {
            let mut dot = 0.0f32;
            for i in 0..LEAPQUANT_DIM {
                dot += mat[c][i] * mat[j][i];
            }
            for i in 0..LEAPQUANT_DIM {
                mat[j][i] -= dot * mat[c][i];
            }
        }
        let mut sq = 0.0f32;
        for i in 0..LEAPQUANT_DIM {
            sq += mat[j][i] * mat[j][i];
        }
        let inv = if sq > MGS_NORM2_MIN {
            1.0 / sq.sqrt()
        } else {
            0.0
        };
        for i in 0..LEAPQUANT_DIM {
            mat[j][i] *= inv;
        }
    }
}

pub fn quantize_head_f32(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len(), LEAPQUANT_DIM * LEAPQUANT_DIM);
    assert_eq!(dst.len(), LEAPQUANT_HEAD_BYTES);

    let mut q_mat = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    let mut p_mat = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    for r in 0..LEAPQUANT_RANK {
        for v in 0..LEAPQUANT_DIM {
            q_mat[r][v] = q0_elem(v, r);
        }
    }

    for _ in 0..SUBSPACE_ITERS {
        for r in 0..LEAPQUANT_RANK {
            p_mat[r].fill(0.0);
            for v in 0..LEAPQUANT_DIM {
                let qv = q_mat[r][v];
                let row = &src[v * LEAPQUANT_DIM..(v + 1) * LEAPQUANT_DIM];
                for k in 0..LEAPQUANT_DIM {
                    p_mat[r][k] += row[k] * qv;
                }
            }
        }
        mgs_ortho_cols(&mut p_mat);

        for r in 0..LEAPQUANT_RANK {
            for v in 0..LEAPQUANT_DIM {
                let row = &src[v * LEAPQUANT_DIM..(v + 1) * LEAPQUANT_DIM];
                let mut acc = 0.0f32;
                for k in 0..LEAPQUANT_DIM {
                    acc += row[k] * p_mat[r][k];
                }
                q_mat[r][v] = acc;
            }
        }
        mgs_ortho_cols(&mut q_mat);
    }

    for r in 0..LEAPQUANT_RANK {
        p_mat[r].fill(0.0);
        for v in 0..LEAPQUANT_DIM {
            let qv = q_mat[r][v];
            let row = &src[v * LEAPQUANT_DIM..(v + 1) * LEAPQUANT_DIM];
            for k in 0..LEAPQUANT_DIM {
                p_mat[r][k] += row[k] * qv;
            }
        }
    }

    let mut u_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    let mut q_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    for r in 0..LEAPQUANT_RANK {
        let row_byte_base = LEAPQUANT_UQ_OFFSET + r * (2 * LEAPQUANT_DIM) * 2;
        for k in 0..LEAPQUANT_DIM {
            let uh = f16::from_f32(p_mat[r][k].clamp(-F16_MAX_FINITE, F16_MAX_FINITE));
            dst[row_byte_base + k * 2..row_byte_base + k * 2 + 2]
                .copy_from_slice(&uh.to_bits().to_le_bytes());
            u_f32[r][k] = uh.to_f32();
        }
        for v in 0..LEAPQUANT_DIM {
            let qh = f16::from_f32(q_mat[r][v].clamp(-F16_MAX_FINITE, F16_MAX_FINITE));
            let off = row_byte_base + (LEAPQUANT_DIM + v) * 2;
            dst[off..off + 2].copy_from_slice(&qh.to_bits().to_le_bytes());
            q_f32[r][v] = qh.to_f32();
        }
    }

    let mut res = vec![0.0f32; LEAPQUANT_DIM * LEAPQUANT_DIM];
    let mut col_abs = [0.0f32; LEAPQUANT_DIM];
    for v in 0..LEAPQUANT_DIM {
        for k in 0..LEAPQUANT_DIM {
            let mut lowrank = 0.0f32;
            for r in 0..LEAPQUANT_RANK {
                lowrank = q_f32[r][v].mul_add(u_f32[r][k], lowrank);
            }
            let e = src[v * LEAPQUANT_DIM + k] - lowrank;
            res[v * LEAPQUANT_DIM + k] = e;
            col_abs[k] += e.abs();
        }
    }

    let mut sk = [0.0f32; LEAPQUANT_DIM];
    for k in 0..LEAPQUANT_DIM {
        let s = (col_abs[k] * (1.0 / LEAPQUANT_DIM as f32))
            .sqrt()
            .max(LEAPQUANT_EPS);
        sk[k] = s;
        let off = LEAPQUANT_SK_OFFSET + k * 4;
        dst[off..off + 4].copy_from_slice(&s.to_le_bytes());
    }

    for v in 0..LEAPQUANT_DIM {
        let row = &mut res[v * LEAPQUANT_DIM..(v + 1) * LEAPQUANT_DIM];
        let mut rmax = 0.0f32;
        for k in 0..LEAPQUANT_DIM {
            let scaled = row[k] / sk[k];
            row[k] = scaled;
            rmax = rmax.max(scaled.abs());
        }
        let sv = rmax.max(LEAPQUANT_EPS);
        let sv_off = LEAPQUANT_SV_OFFSET + v * 4;
        dst[sv_off..sv_off + 4].copy_from_slice(&sv.to_le_bytes());

        let qscale = LEAPQUANT_QMAX / sv;
        let sq_row_off = LEAPQUANT_SQ_OFFSET + v * LEAPQUANT_DIM;
        for g in 0..(LEAPQUANT_DIM / 4) {
            let packed = f32x4_to_i8x4(
                row[4 * g] * qscale,
                row[4 * g + 1] * qscale,
                row[4 * g + 2] * qscale,
                row[4 * g + 3] * qscale,
            );
            let woff = sq_row_off + g * 4;
            dst[woff..woff + 4].copy_from_slice(&packed.to_le_bytes());
        }
    }
}

pub fn dequantize_head_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), LEAPQUANT_HEAD_BYTES);
    assert_eq!(dst.len(), LEAPQUANT_DIM * LEAPQUANT_DIM);

    let mut sk = [0.0f32; LEAPQUANT_DIM];
    let mut sv = [0.0f32; LEAPQUANT_DIM];
    for i in 0..LEAPQUANT_DIM {
        let sk_off = LEAPQUANT_SK_OFFSET + i * 4;
        let sv_off = LEAPQUANT_SV_OFFSET + i * 4;
        sk[i] = f32::from_le_bytes(src[sk_off..sk_off + 4].try_into().unwrap());
        sv[i] = f32::from_le_bytes(src[sv_off..sv_off + 4].try_into().unwrap());
    }

    let mut u_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    let mut q_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
    for r in 0..LEAPQUANT_RANK {
        let row_byte_base = LEAPQUANT_UQ_OFFSET + r * (2 * LEAPQUANT_DIM) * 2;
        for k in 0..LEAPQUANT_DIM {
            let bits = u16::from_le_bytes(
                src[row_byte_base + k * 2..row_byte_base + k * 2 + 2]
                    .try_into()
                    .unwrap(),
            );
            u_f32[r][k] = f16::from_bits(bits).to_f32();
        }
        for v in 0..LEAPQUANT_DIM {
            let off = row_byte_base + (LEAPQUANT_DIM + v) * 2;
            let bits = u16::from_le_bytes(src[off..off + 2].try_into().unwrap());
            q_f32[r][v] = f16::from_bits(bits).to_f32();
        }
    }

    for v in 0..LEAPQUANT_DIM {
        let sv_div = sv[v] * LEAPQUANT_INV_QMAX;
        let sq_row_off = LEAPQUANT_SQ_OFFSET + v * LEAPQUANT_DIM;
        for g in 0..(LEAPQUANT_DIM / 4) {
            let woff = sq_row_off + g * 4;
            let word = u32::from_le_bytes(src[woff..woff + 4].try_into().unwrap());
            let xored = word ^ LEAPQUANT_MAGIC_XOR;
            for b in 0..4 {
                let k = g * 4 + b;
                let sq_f = xored_byte_to_f32(xored, b);
                let mut r4 = 0.0f32;
                for r in 0..LEAPQUANT_RANK {
                    r4 = q_f32[r][v].mul_add(u_f32[r][k], r4);
                }
                dst[v * LEAPQUANT_DIM + k] = sq_f.mul_add(sk[k] * sv_div, r4);
            }
        }
    }
}

pub fn pack_ckpt_cpu(state_f32: &Tensor) -> Result<Tensor> {
    let (b, heads, v_dim, k_dim) = state_f32.dims4()?;
    if b != 1 || v_dim != LEAPQUANT_DIM || k_dim != LEAPQUANT_DIM {
        candle_core::bail!(
            "LeapQuant pack_ckpt_cpu expects [1, H, 128, 128], got {:?}",
            state_f32.dims()
        );
    }
    let flat = state_f32
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut out = vec![0u8; heads * LEAPQUANT_HEAD_BYTES];
    let head_elems = LEAPQUANT_DIM * LEAPQUANT_DIM;
    for h in 0..heads {
        quantize_head_f32(
            &flat[h * head_elems..(h + 1) * head_elems],
            &mut out[h * LEAPQUANT_HEAD_BYTES..(h + 1) * LEAPQUANT_HEAD_BYTES],
        );
    }
    Tensor::from_vec(out, (1, heads * LEAPQUANT_HEAD_BYTES), state_f32.device())
}

pub fn unpack_ckpt_cpu(packed_u8: &Tensor, heads: usize) -> Result<Tensor> {
    let expected = heads * LEAPQUANT_HEAD_BYTES;
    if packed_u8.dtype() != DType::U8 || packed_u8.elem_count() != expected {
        candle_core::bail!(
            "LeapQuant unpack_ckpt_cpu expects {expected} u8 bytes, got {:?} {:?}",
            packed_u8.dtype(),
            packed_u8.dims()
        );
    }
    let raw = packed_u8.flatten_all()?.to_vec1::<u8>()?;
    let head_elems = LEAPQUANT_DIM * LEAPQUANT_DIM;
    let mut out = vec![0.0f32; heads * head_elems];
    for h in 0..heads {
        dequantize_head_f32(
            &raw[h * LEAPQUANT_HEAD_BYTES..(h + 1) * LEAPQUANT_HEAD_BYTES],
            &mut out[h * head_elems..(h + 1) * head_elems],
        );
    }
    Tensor::from_vec(
        out,
        (1, heads, LEAPQUANT_DIM, LEAPQUANT_DIM),
        packed_u8.device(),
    )
}

#[cfg(feature = "v100")]
mod cuda_impl {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};
    use core::ffi::c_void;

    use super::{
        RaggedLeapQuantKdaRow, LEAPQUANT_DIM, LEAPQUANT_FLUSH_WIN, LEAPQUANT_HEAD_BYTES,
        LEAPQUANT_HEAD_F32_WORDS, LEAPQUANT_MAX_DECODE_BATCH, LEAPQUANT_MAX_VERIFY_ROWS,
        LEAPQUANT_RING_CAP,
    };
    use crate::{
        cuda::qwen4_exp::dev_ptr,
        v100::glm5_kda::{KdaKernelWeights, KdaState, HEAD_DIM},
    };

    const QKV: usize = 3;
    const SCRATCH_PARTS: usize = 2;

    #[repr(C)]
    pub(super) struct LeapQuantKdaArgs {
        pub(super) proj: *const c_void,
        pub(super) conv_w: [*const f32; QKV],
        pub(super) f_b: *const c_void,
        pub(super) g_b: *const c_void,
        pub(super) dt_bias: *const f32,
        pub(super) exp_a: *const f32,
        pub(super) norm_w: *const f32,
        pub(super) conv_state: [*mut f32; QKV],
        pub(super) state: *mut c_void,
        pub(super) scratch: *mut f32,
        pub(super) counters: *mut i32,
        pub(super) out: *mut c_void,
        pub(super) k_buf: *mut f32,
        pub(super) u_buf: *mut f32,
        pub(super) g_buf: *mut f32,
        pub(super) x_log: *mut c_void,
        pub(super) hcnt_dev: *mut i32,
        pub(super) accepted: *const i32,
        pub(super) path: *const i32,
        pub(super) rows: i32,
        pub(super) heads: i32,
        pub(super) proj_ld: i32,
        pub(super) fork_parent: i32,
        pub(super) branch_start: i32,
        pub(super) commit_inline: i32,
        pub(super) h_start_arg: i32,
        pub(super) new_hcnt_arg: i32,
        pub(super) use_host_hcnt: i32,
        pub(super) lower_bound: f32,
        pub(super) rms_eps: f32,
    }

    impl LeapQuantKdaArgs {
        fn empty() -> Self {
            Self {
                proj: std::ptr::null(),
                conv_w: [std::ptr::null(); QKV],
                f_b: std::ptr::null(),
                g_b: std::ptr::null(),
                dt_bias: std::ptr::null(),
                exp_a: std::ptr::null(),
                norm_w: std::ptr::null(),
                conv_state: [std::ptr::null_mut(); QKV],
                state: std::ptr::null_mut(),
                scratch: std::ptr::null_mut(),
                counters: std::ptr::null_mut(),
                out: std::ptr::null_mut(),
                k_buf: std::ptr::null_mut(),
                u_buf: std::ptr::null_mut(),
                g_buf: std::ptr::null_mut(),
                x_log: std::ptr::null_mut(),
                hcnt_dev: std::ptr::null_mut(),
                accepted: std::ptr::null(),
                path: std::ptr::null(),
                rows: 0,
                heads: 0,
                proj_ld: 0,
                fork_parent: -1,
                branch_start: 0,
                commit_inline: 0,
                h_start_arg: 0,
                new_hcnt_arg: 0,
                use_host_hcnt: 0,
                lower_bound: 0.0,
                rms_eps: 0.0,
            }
        }
    }

    const COMMIT_BATCH_MAX: usize = 64;
    const MULTI_VERIFY_MAX_SLOTS: usize = 8;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LeapQuantVerifySlotDesc {
        conv_state: [*mut f32; QKV],
        state: *mut c_void,
        scratch: *mut f32,
        k_buf: *mut f32,
        u_buf: *mut f32,
        g_buf: *mut f32,
        x_log: *mut c_void,
        hcnt_dev: *mut i32,
        row_offset: i32,
        rows: i32,
    }

    impl LeapQuantVerifySlotDesc {
        const EMPTY: Self = Self {
            conv_state: [std::ptr::null_mut(); QKV],
            state: std::ptr::null_mut(),
            scratch: std::ptr::null_mut(),
            k_buf: std::ptr::null_mut(),
            u_buf: std::ptr::null_mut(),
            g_buf: std::ptr::null_mut(),
            x_log: std::ptr::null_mut(),
            hcnt_dev: std::ptr::null_mut(),
            row_offset: 0,
            rows: 0,
        };
    }

    #[repr(C)]
    struct LeapQuantVerifyMultiArgs {
        proj: *const c_void,
        conv_w: [*const f32; QKV],
        f_b: *const c_void,
        g_b: *const c_void,
        dt_bias: *const f32,
        exp_a: *const f32,
        norm_w: *const f32,
        counters: *mut i32,
        out: *mut c_void,
        n_slots: i32,
        heads: i32,
        proj_ld: i32,
        lower_bound: f32,
        rms_eps: f32,
        slots: [LeapQuantVerifySlotDesc; MULTI_VERIFY_MAX_SLOTS],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct LeapQuantCommitItem {
        conv0: u64,
        conv1: u64,
        conv2: u64,
        x_log: u64,
        hcnt_dev: u64,
        rows: i32,
        new_hcnt: i32,
    }

    impl LeapQuantCommitItem {
        const EMPTY: Self = Self {
            conv0: 0,
            conv1: 0,
            conv2: 0,
            x_log: 0,
            hcnt_dev: 0,
            rows: 0,
            new_hcnt: 0,
        };
    }

    #[repr(C)]
    struct LeapQuantCommitBatch {
        items: [LeapQuantCommitItem; COMMIT_BATCH_MAX],
        count: i32,
        heads: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct LeapQuantFlushItem {
        state: u64,
        k_buf: u64,
        u_buf: u64,
        g_buf: u64,
        new_hcnt: i32,
        pad: i32,
    }

    impl LeapQuantFlushItem {
        const EMPTY: Self = Self {
            state: 0,
            k_buf: 0,
            u_buf: 0,
            g_buf: 0,
            new_hcnt: 0,
            pad: 0,
        };
    }

    #[repr(C)]
    struct LeapQuantFlushBatch {
        items: [LeapQuantFlushItem; COMMIT_BATCH_MAX],
        count: i32,
        heads: i32,
    }

    #[repr(C)]
    struct LeapQuantRaggedArgs {
        proj: *const c_void,
        conv_w: [*const f32; QKV],
        f_b: *const c_void,
        g_b: *const c_void,
        dt_bias: *const f32,
        exp_a: *const f32,
        norm_w: *const f32,
        ragged: *const RaggedLeapQuantKdaRow,
        scratch: *mut f32,
        counters: *mut i32,
        out: *mut c_void,
        batch: i32,
        heads: i32,
        proj_ld: i32,
        lower_bound: f32,
        rms_eps: f32,
    }

    extern "C" {
        fn mistralrs_glm5_kda_leapquant_verify(a: *const LeapQuantKdaArgs, stream: CUstream)
            -> i32;
        fn mistralrs_glm5_kda_leapquant_verify_multi(
            a: *const LeapQuantVerifyMultiArgs,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_commit_conv(
            a: *const LeapQuantKdaArgs,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_commit_conv_batch(
            b: *const LeapQuantCommitBatch,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_flush(a: *const LeapQuantKdaArgs, stream: CUstream) -> i32;
        fn mistralrs_glm5_kda_leapquant_flush_batch(
            b: *const LeapQuantFlushBatch,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_quantize_from_f32(
            a: *const LeapQuantKdaArgs,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_dequantize_to_f32(
            a: *const LeapQuantKdaArgs,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_pack_ckpt(
            src_f32: *const f32,
            dst_u8: *mut u8,
            heads: i32,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_unpack_ckpt(
            src_u8: *const u8,
            dst_f32: *mut f32,
            heads: i32,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_decode_batched(
            a: *const LeapQuantKdaArgs,
            batch: i32,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_decode_ragged(
            a: *const LeapQuantRaggedArgs,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_flush_batched(
            a: *const LeapQuantKdaArgs,
            batch: i32,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_quantize_from_f32_batched(
            a: *const LeapQuantKdaArgs,
            batch: i32,
            stream: CUstream,
        ) -> i32;
        fn mistralrs_glm5_kda_leapquant_dequantize_to_f32_batched(
            a: *const LeapQuantKdaArgs,
            batch: i32,
            stream: CUstream,
        ) -> i32;
    }

    fn cu_stream(device: &Device) -> Result<CUstream> {
        Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
    }

    fn check_status(status: i32, op: &str) -> Result<()> {
        if status != 0 {
            candle_core::bail!("glm5 kda leapquant {op} failed with CUDA status {status}");
        }
        Ok(())
    }

    pub struct LeapQuantVerifyLaunch<'a> {
        pub w: &'a KdaKernelWeights,
        pub proj: &'a Tensor,
        pub state: &'a KdaState,
        pub fork: Option<(usize, usize)>,
    }

    #[derive(Debug, Clone)]
    pub struct LeapQuantKdaWindow {
        k_buf: Tensor,
        u_buf: Tensor,
        g_buf: Tensor,
        x_log: Tensor,
        scratch: Tensor,
        hcnt_dev: Tensor,
        hcnt_host: Arc<AtomicUsize>,
        batch: usize,
        heads: usize,
    }

    impl LeapQuantKdaWindow {
        pub fn new(heads: usize, device: &Device) -> Result<Self> {
            Self::new_batched(1, heads, device)
        }

        pub fn new_batched(batch: usize, heads: usize, device: &Device) -> Result<Self> {
            if !(1..=LEAPQUANT_MAX_DECODE_BATCH).contains(&batch) {
                candle_core::bail!(
                    "glm5 kda leapquant window batch {batch} outside 1..={LEAPQUANT_MAX_DECODE_BATCH}"
                );
            }
            let lc = heads * LEAPQUANT_DIM;
            let scratch_rows = if batch == 1 {
                LEAPQUANT_MAX_VERIFY_ROWS
            } else {
                batch
            };
            // Sized for both decode/verify o/z buffers and non-aliasing packed-state staging across all heads.
            let scratch_f32 =
                (SCRATCH_PARTS * scratch_rows * lc).max(batch * heads * LEAPQUANT_HEAD_F32_WORDS);
            let x_log_dims = if batch == 1 {
                (LEAPQUANT_MAX_VERIFY_ROWS, QKV, lc)
            } else {
                (1, QKV, 1)
            };
            Ok(Self {
                k_buf: Tensor::zeros(
                    (batch, heads, LEAPQUANT_RING_CAP, LEAPQUANT_DIM),
                    DType::F32,
                    device,
                )?,
                u_buf: Tensor::zeros(
                    (batch, heads, LEAPQUANT_RING_CAP, LEAPQUANT_DIM),
                    DType::F32,
                    device,
                )?,
                g_buf: Tensor::zeros(
                    (batch, heads, LEAPQUANT_RING_CAP, LEAPQUANT_DIM),
                    DType::F32,
                    device,
                )?,
                x_log: Tensor::zeros(x_log_dims, DType::F16, device)?,
                scratch: Tensor::zeros(scratch_f32, DType::F32, device)?,
                // U32 matches Candle's preloaded fill_u32 PTX symbol for zero_set while keeping a 4-byte device word.
                hcnt_dev: Tensor::zeros(1, DType::U32, device)?,
                hcnt_host: Arc::new(AtomicUsize::new(0)),
                batch,
                heads,
            })
        }

        pub fn batch(&self) -> usize {
            self.batch
        }

        pub fn heads(&self) -> usize {
            self.heads
        }

        pub fn hcnt_host(&self) -> usize {
            self.hcnt_host.load(Ordering::Relaxed)
        }

        pub fn device_bytes(&self) -> usize {
            let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
            bytes(&self.k_buf)
                + bytes(&self.u_buf)
                + bytes(&self.g_buf)
                + bytes(&self.x_log)
                + bytes(&self.scratch)
                + bytes(&self.hcnt_dev)
        }

        pub fn reset_zero(&mut self) -> Result<()> {
            self.hcnt_dev.zero_set()?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }

        pub fn reset_zero_shared(&self) -> Result<()> {
            self.hcnt_dev.zero_set()?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }

        fn fill_window_args(&self, state: &KdaState, args: &mut LeapQuantKdaArgs) -> Result<()> {
            let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
            args.conv_state = [
                mut_f32(&state.conv[0])?,
                mut_f32(&state.conv[1])?,
                mut_f32(&state.conv[2])?,
            ];
            args.state = dev_ptr(&state.recurrent)? as *mut c_void;
            args.scratch = mut_f32(&self.scratch)?;
            args.k_buf = mut_f32(&self.k_buf)?;
            args.u_buf = mut_f32(&self.u_buf)?;
            args.g_buf = mut_f32(&self.g_buf)?;
            args.x_log = dev_ptr(&self.x_log)? as *mut c_void;
            args.hcnt_dev = dev_ptr(&self.hcnt_dev)? as *mut i32;
            args.heads = self.heads as i32;
            Ok(())
        }

        fn fill_weight_args(w: &KdaKernelWeights, args: &mut LeapQuantKdaArgs) -> Result<()> {
            let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const c_void);
            let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
            args.conv_w = [
                ptr_f32(&w.conv[0])?,
                ptr_f32(&w.conv[1])?,
                ptr_f32(&w.conv[2])?,
            ];
            args.f_b = ptr(&w.f_b)?;
            args.g_b = ptr(&w.g_b)?;
            args.dt_bias = ptr_f32(&w.dt_bias)?;
            args.exp_a = ptr_f32(&w.exp_a)?;
            args.norm_w = ptr_f32(&w.norm)?;
            args.counters = dev_ptr(&w.counters)? as *mut i32;
            args.proj_ld = w.layout().width() as i32;
            args.lower_bound = w.lower_bound;
            args.rms_eps = w.rms_eps;
            Ok(())
        }

        pub fn quantize_from_f32(&self, state: &KdaState) -> Result<()> {
            if state.recurrent.dims() != [self.batch, self.heads, HEAD_DIM, HEAD_DIM] {
                candle_core::bail!(
                    "glm5 kda leapquant quantize_from_f32 expects [{}, {}, 128, 128], got {:?}",
                    self.batch,
                    self.heads,
                    state.recurrent.dims()
                );
            }
            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            let stream = cu_stream(state.recurrent.device())?;
            let status = unsafe {
                if self.batch == 1 {
                    mistralrs_glm5_kda_leapquant_quantize_from_f32(&args, stream)
                } else {
                    mistralrs_glm5_kda_leapquant_quantize_from_f32_batched(
                        &args,
                        self.batch as i32,
                        stream,
                    )
                }
            };
            check_status(status, "quantize_from_f32")?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }

        pub fn dequantize_to_f32(&self, state: &KdaState) -> Result<()> {
            if state.recurrent.dims() != [self.batch, self.heads, HEAD_DIM, HEAD_DIM] {
                candle_core::bail!(
                    "glm5 kda leapquant dequantize_to_f32 expects [{}, {}, 128, 128], got {:?}",
                    self.batch,
                    self.heads,
                    state.recurrent.dims()
                );
            }
            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            let stream = cu_stream(state.recurrent.device())?;
            let status = unsafe {
                if self.batch == 1 {
                    mistralrs_glm5_kda_leapquant_dequantize_to_f32(&args, stream)
                } else {
                    mistralrs_glm5_kda_leapquant_dequantize_to_f32_batched(
                        &args,
                        self.batch as i32,
                        stream,
                    )
                }
            };
            check_status(status, "dequantize_to_f32")?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }

        pub fn flush_if_nonempty(&self, state: &KdaState) -> Result<()> {
            let h_cur = self.hcnt_host.load(Ordering::Relaxed);
            if h_cur == 0 {
                return Ok(());
            }
            self.flush_host_count(state, h_cur, true)
        }

        fn flush_host_count(&self, state: &KdaState, h_new: usize, zero_dev: bool) -> Result<()> {
            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            args.use_host_hcnt = if zero_dev { 0 } else { 1 };
            args.new_hcnt_arg = h_new as i32;
            args.rows = 0;
            let stream = cu_stream(state.recurrent.device())?;
            let status = unsafe {
                if self.batch == 1 {
                    mistralrs_glm5_kda_leapquant_flush(&args, stream)
                } else {
                    mistralrs_glm5_kda_leapquant_flush_batched(&args, self.batch as i32, stream)
                }
            };
            check_status(status, "flush")?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }

        pub fn ragged_row(&self, state: &KdaState) -> Result<RaggedLeapQuantKdaRow> {
            if self.batch != 1 || state.recurrent.dims() != [1, self.heads, HEAD_DIM, HEAD_DIM] {
                candle_core::bail!(
                    "glm5 kda leapquant ragged_row expects batch=1 state [1, {}, 128, 128], got batch={} {:?}",
                    self.heads,
                    self.batch,
                    state.recurrent.dims()
                );
            }
            Ok(RaggedLeapQuantKdaRow {
                conv_state: [
                    dev_ptr(&state.conv[0])?,
                    dev_ptr(&state.conv[1])?,
                    dev_ptr(&state.conv[2])?,
                ],
                state: dev_ptr(&state.recurrent)?,
                k_buf: dev_ptr(&self.k_buf)?,
                u_buf: dev_ptr(&self.u_buf)?,
                g_buf: dev_ptr(&self.g_buf)?,
                hcnt_dev: dev_ptr(&self.hcnt_dev)?,
            })
        }

        pub fn decode_step(
            &self,
            w: &KdaKernelWeights,
            proj: &Tensor,
            state: &KdaState,
            stream_capturing: bool,
        ) -> Result<Tensor> {
            let layout = w.layout();
            if proj.dims() != [self.batch, layout.width()]
                || proj.dtype() != DType::F16
                || !proj.is_contiguous()
                || state.recurrent.dims() != [self.batch, self.heads, HEAD_DIM, HEAD_DIM]
            {
                candle_core::bail!(
                    "glm5 kda leapquant decode_step expects contiguous f16 [{}, {}], got {:?} {:?}",
                    self.batch,
                    layout.width(),
                    proj.dims(),
                    proj.dtype()
                );
            }
            let lc = layout.conv_dim();
            let out = unsafe { Tensor::empty((self.batch, lc), DType::F16, proj.device())? };
            mistralrs_quant::v100_retain_capture_tensors([
                proj,
                &state.conv[0],
                &state.conv[1],
                &state.conv[2],
                &state.recurrent,
                &self.k_buf,
                &self.u_buf,
                &self.g_buf,
                &self.scratch,
                &self.hcnt_dev,
                &out,
            ])?;
            let mut args = LeapQuantKdaArgs::empty();
            Self::fill_weight_args(w, &mut args)?;
            self.fill_window_args(state, &mut args)?;
            args.proj = dev_ptr(proj)? as *const c_void;
            args.out = dev_ptr(&out)? as *mut c_void;
            args.rows = 1;
            args.commit_inline = 1;
            args.use_host_hcnt = 0;
            let stream = cu_stream(proj.device())?;
            let status = unsafe {
                if self.batch == 1 {
                    mistralrs_glm5_kda_leapquant_verify(&args, stream)
                } else {
                    mistralrs_glm5_kda_leapquant_decode_batched(&args, self.batch as i32, stream)
                }
            };
            check_status(status, "decode_step")?;
            if !stream_capturing {
                self.finish_decode_step(state)?;
            }
            Ok(out)
        }

        pub fn finish_decode_step(&self, state: &KdaState) -> Result<()> {
            let next = self.hcnt_host.load(Ordering::Relaxed) + 1;
            if next >= LEAPQUANT_FLUSH_WIN {
                self.flush_host_count(state, next, true)?;
            } else {
                self.hcnt_host.store(next, Ordering::Relaxed);
            }
            Ok(())
        }

        pub fn verify(&self, launch: LeapQuantVerifyLaunch<'_>) -> Result<Tensor> {
            let rows = launch.proj.dim(0)?;
            let lc = launch.w.layout().conv_dim();
            let out = unsafe { Tensor::empty((rows, lc), DType::F16, launch.proj.device())? };
            self.verify_into(launch, &out)?;
            Ok(out)
        }

        pub fn verify_into(&self, launch: LeapQuantVerifyLaunch<'_>, out: &Tensor) -> Result<()> {
            let rows = launch.proj.dim(0)?;
            let layout = launch.w.layout();
            let lc = layout.conv_dim();
            if !(1..=LEAPQUANT_MAX_VERIFY_ROWS).contains(&rows)
                || launch.proj.dims() != [rows, layout.width()]
                || launch.proj.dtype() != DType::F16
                || !launch.proj.is_contiguous()
                || out.dims() != [rows, lc]
                || out.dtype() != DType::F16
                || !out.is_contiguous()
                || self.batch != 1
                || self.heads != layout.heads
                || launch.state.recurrent.dims() != [1, self.heads, HEAD_DIM, HEAD_DIM]
            {
                candle_core::bail!(
                    "glm5 kda leapquant verify_into expects contiguous f16 [1..={LEAPQUANT_MAX_VERIFY_ROWS}, {}] -> [{rows}, {lc}], got {:?} -> {:?}",
                    layout.width(),
                    launch.proj.dims(),
                    out.dims()
                );
            }
            mistralrs_quant::v100_retain_capture_tensors([
                launch.proj,
                &launch.state.conv[0],
                &launch.state.conv[1],
                &launch.state.conv[2],
                &launch.state.recurrent,
                &self.k_buf,
                &self.u_buf,
                &self.g_buf,
                &self.x_log,
                &self.scratch,
                &self.hcnt_dev,
                out,
            ])?;
            let mut args = LeapQuantKdaArgs::empty();
            Self::fill_weight_args(launch.w, &mut args)?;
            self.fill_window_args(launch.state, &mut args)?;
            args.proj = dev_ptr(launch.proj)? as *const c_void;
            args.out = dev_ptr(out)? as *mut c_void;
            args.rows = rows as i32;
            args.commit_inline = 0;
            args.use_host_hcnt = 0;
            if let Some((fp, bs)) = launch.fork {
                args.fork_parent = fp as i32;
                args.branch_start = bs as i32;
            }
            let status = unsafe {
                mistralrs_glm5_kda_leapquant_verify(&args, cu_stream(launch.proj.device())?)
            };
            check_status(status, "verify")
        }

        pub fn prepare_batch_commit(
            &self,
            state: &KdaState,
            accepted: usize,
        ) -> Result<(LeapQuantCommitItem, Option<LeapQuantFlushItem>)> {
            let h_start = self.hcnt_host.load(Ordering::Relaxed);
            let h_new = h_start + accepted;
            let will_flush = h_new >= LEAPQUANT_FLUSH_WIN;
            let next_hcnt = if will_flush { 0 } else { h_new };
            self.hcnt_host.store(next_hcnt, Ordering::Relaxed);
            let commit_item = LeapQuantCommitItem {
                conv0: dev_ptr(&state.conv[0])?,
                conv1: dev_ptr(&state.conv[1])?,
                conv2: dev_ptr(&state.conv[2])?,
                x_log: dev_ptr(&self.x_log)?,
                hcnt_dev: dev_ptr(&self.hcnt_dev)?,
                rows: accepted as i32,
                new_hcnt: next_hcnt as i32,
            };
            let flush_item = if will_flush {
                Some(LeapQuantFlushItem {
                    state: dev_ptr(&state.recurrent)?,
                    k_buf: dev_ptr(&self.k_buf)?,
                    u_buf: dev_ptr(&self.u_buf)?,
                    g_buf: dev_ptr(&self.g_buf)?,
                    new_hcnt: h_new as i32,
                    pad: 0,
                })
            } else {
                None
            };
            Ok((commit_item, flush_item))
        }

        pub fn commit(&self, state: &KdaState, accepted: usize) -> Result<()> {
            if accepted == 0 {
                return Ok(());
            }
            let h_start = self.hcnt_host.load(Ordering::Relaxed);
            let h_new = h_start + accepted;
            let will_flush = h_new >= LEAPQUANT_FLUSH_WIN;
            let next_hcnt = if will_flush { 0 } else { h_new };

            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            args.rows = accepted as i32;
            args.h_start_arg = h_start as i32;
            args.new_hcnt_arg = next_hcnt as i32;
            args.use_host_hcnt = 1;
            let st = cu_stream(state.recurrent.device())?;
            let status = unsafe { mistralrs_glm5_kda_leapquant_commit_conv(&args, st) };
            check_status(status, "commit_conv")?;

            if will_flush {
                self.flush_host_count(state, h_new, false)?;
            } else {
                self.hcnt_host.store(next_hcnt, Ordering::Relaxed);
            }
            Ok(())
        }

        pub fn commit_tree(
            &self,
            state: &KdaState,
            path_host: &[usize],
            path_dev: &Tensor,
        ) -> Result<()> {
            let count = path_host.len();
            if count == 0 {
                return Ok(());
            }
            let is_linear = path_host.iter().enumerate().all(|(i, &p)| p == i);
            if is_linear {
                return self.commit(state, count);
            }
            let h_start = self.hcnt_host.load(Ordering::Relaxed);
            let h_new = h_start + count;
            let will_flush = h_new >= LEAPQUANT_FLUSH_WIN;
            let next_hcnt = if will_flush { 0 } else { h_new };

            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            args.path = dev_ptr(path_dev)? as *const i32;
            args.rows = count as i32;
            args.h_start_arg = h_start as i32;
            args.new_hcnt_arg = next_hcnt as i32;
            args.use_host_hcnt = 1;
            let st = cu_stream(state.recurrent.device())?;
            let status = unsafe { mistralrs_glm5_kda_leapquant_commit_conv(&args, st) };
            check_status(status, "commit_tree_conv")?;

            if will_flush {
                self.flush_host_count(state, h_new, false)?;
            } else {
                self.hcnt_host.store(next_hcnt, Ordering::Relaxed);
            }
            Ok(())
        }

        pub fn commit_device(
            &self,
            state: &KdaState,
            accepted: &Tensor,
            max_rows: usize,
        ) -> Result<()> {
            mistralrs_quant::v100_retain_capture_tensors([
                accepted,
                &state.conv[0],
                &state.conv[1],
                &state.conv[2],
                &state.recurrent,
                &self.k_buf,
                &self.u_buf,
                &self.g_buf,
                &self.x_log,
                &self.scratch,
                &self.hcnt_dev,
            ])?;
            let mut args = LeapQuantKdaArgs::empty();
            self.fill_window_args(state, &mut args)?;
            args.accepted = dev_ptr(accepted)? as *const i32;
            args.rows = max_rows as i32;
            args.use_host_hcnt = 0;
            let st = cu_stream(state.recurrent.device())?;
            let status = unsafe { mistralrs_glm5_kda_leapquant_commit_conv(&args, st) };
            check_status(status, "commit_device_conv")?;
            let status = unsafe { mistralrs_glm5_kda_leapquant_flush(&args, st) };
            check_status(status, "commit_device_flush")?;
            self.hcnt_host.store(0, Ordering::Relaxed);
            Ok(())
        }
    }

    pub fn pack_ckpt_cuda(state_f32: &Tensor) -> Result<Tensor> {
        let (b, heads, v_dim, k_dim) = state_f32.dims4()?;
        if b != 1
            || v_dim != LEAPQUANT_DIM
            || k_dim != LEAPQUANT_DIM
            || state_f32.dtype() != DType::F32
            || !state_f32.is_contiguous()
        {
            candle_core::bail!(
                "glm5 kda leapquant pack_ckpt_cuda expects contiguous f32 [1, H, 128, 128], got {:?} {:?}",
                state_f32.dims(),
                state_f32.dtype()
            );
        }
        let dst = unsafe {
            Tensor::empty(
                (1, heads * LEAPQUANT_HEAD_BYTES),
                DType::U8,
                state_f32.device(),
            )?
        };
        let status = unsafe {
            mistralrs_glm5_kda_leapquant_pack_ckpt(
                dev_ptr(state_f32)? as *const f32,
                dev_ptr(&dst)? as *mut u8,
                heads as i32,
                cu_stream(state_f32.device())?,
            )
        };
        check_status(status, "pack_ckpt_cuda")?;
        Ok(dst)
    }

    pub fn unpack_ckpt_cuda_into(packed_u8: &Tensor, dst_f32: &Tensor) -> Result<()> {
        let (b, heads, v_dim, k_dim) = dst_f32.dims4()?;
        let expected_bytes = heads * LEAPQUANT_HEAD_BYTES;
        if b != 1
            || v_dim != LEAPQUANT_DIM
            || k_dim != LEAPQUANT_DIM
            || dst_f32.dtype() != DType::F32
            || !dst_f32.is_contiguous()
            || packed_u8.dtype() != DType::U8
            || !packed_u8.is_contiguous()
            || packed_u8.elem_count() != expected_bytes
        {
            candle_core::bail!(
                "glm5 kda leapquant unpack_ckpt_cuda_into shape/dtype mismatch: src {:?} {:?}, dst {:?} {:?}",
                packed_u8.dims(),
                packed_u8.dtype(),
                dst_f32.dims(),
                dst_f32.dtype()
            );
        }
        let status = unsafe {
            mistralrs_glm5_kda_leapquant_unpack_ckpt(
                dev_ptr(packed_u8)? as *const u8,
                dev_ptr(dst_f32)? as *mut f32,
                heads as i32,
                cu_stream(dst_f32.device())?,
            )
        };
        check_status(status, "unpack_ckpt_cuda_into")
    }

    pub fn pack_ckpt_raw_cuda(
        src_f32_ptr: u64,
        dst_u8_ptr: u64,
        heads: usize,
        device: &Device,
    ) -> Result<()> {
        let status = unsafe {
            mistralrs_glm5_kda_leapquant_pack_ckpt(
                src_f32_ptr as *const f32,
                dst_u8_ptr as *mut u8,
                heads as i32,
                cu_stream(device)?,
            )
        };
        check_status(status, "pack_ckpt_raw_cuda")
    }

    pub fn unpack_ckpt_raw_cuda(
        src_u8_ptr: u64,
        dst_f32_ptr: u64,
        heads: usize,
        device: &Device,
    ) -> Result<()> {
        let status = unsafe {
            mistralrs_glm5_kda_leapquant_unpack_ckpt(
                src_u8_ptr as *const u8,
                dst_f32_ptr as *mut f32,
                heads as i32,
                cu_stream(device)?,
            )
        };
        check_status(status, "unpack_ckpt_raw_cuda")
    }

    pub struct LeapQuantMultiSlot<'a> {
        pub state: &'a KdaState,
        pub win: &'a LeapQuantKdaWindow,
        pub row_offset: usize,
        pub rows: usize,
    }

    pub fn verify_multi_into(
        w: &KdaKernelWeights,
        proj: &Tensor,
        slots: &[LeapQuantMultiSlot<'_>],
        out: &Tensor,
    ) -> Result<()> {
        let n_slots = slots.len();
        if !(1..=MULTI_VERIFY_MAX_SLOTS).contains(&n_slots) {
            candle_core::bail!(
                "glm5 kda leapquant verify_multi_into takes 1..={MULTI_VERIFY_MAX_SLOTS} slots, got {n_slots}"
            );
        }
        let layout = w.layout();
        let total_rows = proj.dim(0)?;
        let lc = layout.conv_dim();
        if proj.dims() != [total_rows, layout.width()]
            || proj.dtype() != DType::F16
            || !proj.is_contiguous()
            || out.dims() != [total_rows, lc]
            || out.dtype() != DType::F16
            || !out.is_contiguous()
        {
            candle_core::bail!(
                "glm5 kda leapquant verify_multi_into expects contiguous f16 [{total_rows}, {}] -> [{total_rows}, {lc}]",
                layout.width()
            );
        }
        mistralrs_quant::v100_retain_capture_tensors([proj, out])?;
        let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const c_void);
        let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
        let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
        let mut desc = [LeapQuantVerifySlotDesc::EMPTY; MULTI_VERIFY_MAX_SLOTS];
        for (i, sl) in slots.iter().enumerate() {
            if !(1..=LEAPQUANT_MAX_VERIFY_ROWS).contains(&sl.rows)
                || sl.row_offset.saturating_add(sl.rows) > total_rows
                || sl.win.batch != 1
                || sl.win.heads != layout.heads
                || sl.state.recurrent.dims() != [1, layout.heads, HEAD_DIM, HEAD_DIM]
            {
                candle_core::bail!(
                    "glm5 kda leapquant verify_multi_into slot {i} invalid range {}+{} in {total_rows}",
                    sl.row_offset,
                    sl.rows
                );
            }
            mistralrs_quant::v100_retain_capture_tensors([
                &sl.state.conv[0],
                &sl.state.conv[1],
                &sl.state.conv[2],
                &sl.state.recurrent,
                &sl.win.k_buf,
                &sl.win.u_buf,
                &sl.win.g_buf,
                &sl.win.x_log,
                &sl.win.scratch,
                &sl.win.hcnt_dev,
            ])?;
            desc[i] = LeapQuantVerifySlotDesc {
                conv_state: [
                    mut_f32(&sl.state.conv[0])?,
                    mut_f32(&sl.state.conv[1])?,
                    mut_f32(&sl.state.conv[2])?,
                ],
                state: dev_ptr(&sl.state.recurrent)? as *mut c_void,
                scratch: mut_f32(&sl.win.scratch)?,
                k_buf: mut_f32(&sl.win.k_buf)?,
                u_buf: mut_f32(&sl.win.u_buf)?,
                g_buf: mut_f32(&sl.win.g_buf)?,
                x_log: dev_ptr(&sl.win.x_log)? as *mut c_void,
                hcnt_dev: dev_ptr(&sl.win.hcnt_dev)? as *mut i32,
                row_offset: sl.row_offset as i32,
                rows: sl.rows as i32,
            };
        }
        let m_args = LeapQuantVerifyMultiArgs {
            proj: ptr(proj)?,
            conv_w: [
                ptr_f32(&w.conv[0])?,
                ptr_f32(&w.conv[1])?,
                ptr_f32(&w.conv[2])?,
            ],
            f_b: ptr(&w.f_b)?,
            g_b: ptr(&w.g_b)?,
            dt_bias: ptr_f32(&w.dt_bias)?,
            exp_a: ptr_f32(&w.exp_a)?,
            norm_w: ptr_f32(&w.norm)?,
            counters: dev_ptr(&w.counters)? as *mut i32,
            out: dev_ptr(out)? as *mut c_void,
            n_slots: n_slots as i32,
            heads: layout.heads as i32,
            proj_ld: layout.width() as i32,
            lower_bound: w.lower_bound,
            rms_eps: w.rms_eps,
            slots: desc,
        };
        let status = unsafe {
            mistralrs_glm5_kda_leapquant_verify_multi(&m_args, cu_stream(proj.device())?)
        };
        check_status(status, "verify_multi")
    }

    pub fn commit_conv_batch(
        items: &[LeapQuantCommitItem],
        heads: usize,
        device: &Device,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let st = cu_stream(device)?;
        for chunk in items.chunks(COMMIT_BATCH_MAX) {
            let mut batch = LeapQuantCommitBatch {
                items: [LeapQuantCommitItem::EMPTY; COMMIT_BATCH_MAX],
                count: chunk.len() as i32,
                heads: heads as i32,
            };
            batch.items[..chunk.len()].copy_from_slice(chunk);
            let status = unsafe { mistralrs_glm5_kda_leapquant_commit_conv_batch(&batch, st) };
            check_status(status, "commit_conv_batch")?;
        }
        Ok(())
    }

    pub fn decode_ragged(
        w: &KdaKernelWeights,
        proj: &Tensor,
        table: &Tensor,
        byte_offset: usize,
    ) -> Result<Tensor> {
        let batch = proj.dim(0)?;
        let layout = w.layout();
        if batch == 0
            || proj.dims() != [batch, layout.width()]
            || proj.dtype() != DType::F16
            || !proj.is_contiguous()
        {
            candle_core::bail!(
                "glm5 kda leapquant decode_ragged expects contiguous f16 [B, {}], got {:?} {:?}",
                layout.width(),
                proj.dims(),
                proj.dtype()
            );
        }
        let need_bytes = batch * std::mem::size_of::<RaggedLeapQuantKdaRow>();
        if table.dtype() != DType::U8
            || !table.is_contiguous()
            || !table.device().is_cuda()
            || byte_offset + need_bytes > table.elem_count()
        {
            candle_core::bail!(
                "glm5 kda leapquant ragged table {:?} {:?} cannot cover {need_bytes} bytes at {byte_offset}",
                table.dtype(),
                table.dims()
            );
        }
        let ragged_ptr = dev_ptr(table)? + byte_offset as u64;
        if !ragged_ptr.is_multiple_of(std::mem::align_of::<RaggedLeapQuantKdaRow>() as u64) {
            candle_core::bail!("glm5 kda leapquant ragged table pointer is unaligned");
        }
        let lc = layout.conv_dim();
        let (scratch, out) = unsafe {
            (
                Tensor::empty(SCRATCH_PARTS * batch * lc, DType::F32, proj.device())?,
                Tensor::empty((batch, lc), DType::F16, proj.device())?,
            )
        };
        mistralrs_quant::v100_retain_capture_tensors([proj, table, &scratch, &out])?;
        let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const c_void);
        let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
        let args = LeapQuantRaggedArgs {
            proj: ptr(proj)?,
            conv_w: [
                ptr_f32(&w.conv[0])?,
                ptr_f32(&w.conv[1])?,
                ptr_f32(&w.conv[2])?,
            ],
            f_b: ptr(&w.f_b)?,
            g_b: ptr(&w.g_b)?,
            dt_bias: ptr_f32(&w.dt_bias)?,
            exp_a: ptr_f32(&w.exp_a)?,
            norm_w: ptr_f32(&w.norm)?,
            ragged: ragged_ptr as *const RaggedLeapQuantKdaRow,
            scratch: dev_ptr(&scratch)? as *mut f32,
            counters: dev_ptr(&w.counters)? as *mut i32,
            out: dev_ptr(&out)? as *mut c_void,
            batch: batch as i32,
            heads: layout.heads as i32,
            proj_ld: layout.width() as i32,
            lower_bound: w.lower_bound,
            rms_eps: w.rms_eps,
        };
        let status =
            unsafe { mistralrs_glm5_kda_leapquant_decode_ragged(&args, cu_stream(proj.device())?) };
        check_status(status, "decode_ragged")?;
        Ok(out)
    }

    pub fn flush_batch(items: &[LeapQuantFlushItem], heads: usize, device: &Device) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let st = cu_stream(device)?;
        for chunk in items.chunks(COMMIT_BATCH_MAX) {
            let mut batch = LeapQuantFlushBatch {
                items: [LeapQuantFlushItem::EMPTY; COMMIT_BATCH_MAX],
                count: chunk.len() as i32,
                heads: heads as i32,
            };
            batch.items[..chunk.len()].copy_from_slice(chunk);
            let status = unsafe { mistralrs_glm5_kda_leapquant_flush_batch(&batch, st) };
            check_status(status, "flush_batch")?;
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
pub use cuda_impl::{
    commit_conv_batch, decode_ragged, flush_batch, pack_ckpt_cuda, pack_ckpt_raw_cuda,
    unpack_ckpt_cuda_into, unpack_ckpt_raw_cuda, verify_multi_into, LeapQuantKdaWindow,
    LeapQuantMultiSlot, LeapQuantVerifyLaunch,
};

#[cfg(test)]
mod tests {
    use candle_core::{Device, Result, Tensor};
    use half::f16;

    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 16) as u32
        }

        fn next_f32_signed(&mut self) -> f32 {
            (self.next_u32() as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
    }

    #[derive(Clone)]
    struct SyntheticStep {
        q_raw: Vec<f32>,
        k_raw: Vec<f32>,
        v_raw: Vec<f32>,
        g: Vec<f32>,
        beta: f32,
    }

    fn make_synthetic_step(rng: &mut XorShift64) -> SyntheticStep {
        let mut q_raw = vec![0.0f32; LEAPQUANT_DIM];
        let mut k_raw = vec![0.0f32; LEAPQUANT_DIM];
        let mut v_raw = vec![0.0f32; LEAPQUANT_DIM];
        let mut g = vec![0.0f32; LEAPQUANT_DIM];
        for i in 0..LEAPQUANT_DIM {
            let col_gain = 1.0 + 4.0 * ((i % 11 == 0) as u32 as f32);
            q_raw[i] = rng.next_f32_signed() * col_gain;
            k_raw[i] = rng.next_f32_signed() * col_gain;
            v_raw[i] = rng.next_f32_signed() * (1.0 + 2.5 * ((i % 13 == 0) as u32 as f32));
            let u = (rng.next_f32_signed() + 1.0) * 0.5;
            g[i] = -0.02 - 0.35 * u * u;
        }
        let beta = 0.15 + 0.75 * ((rng.next_f32_signed() + 1.0) * 0.5);
        SyntheticStep {
            q_raw,
            k_raw,
            v_raw,
            g,
            beta,
        }
    }

    fn norm_qk(step: &SyntheticStep) -> (Vec<f32>, Vec<f32>) {
        let sq_q: f32 = step.q_raw.iter().map(|x| x * x).sum();
        let sq_k: f32 = step.k_raw.iter().map(|x| x * x).sum();
        let q_mul = (1.0 / (sq_q + 1e-6).sqrt()) * (1.0 / (LEAPQUANT_DIM as f32).sqrt());
        let k_mul = 1.0 / (sq_k + 1e-6).sqrt();
        let qn = step.q_raw.iter().map(|x| x * q_mul).collect();
        let kn = step.k_raw.iter().map(|x| x * k_mul).collect();
        (qn, kn)
    }

    #[derive(Clone)]
    struct Fp64KdaOracle {
        state: Vec<f64>,
    }

    impl Fp64KdaOracle {
        fn new() -> Self {
            Self {
                state: vec![0.0f64; LEAPQUANT_DIM * LEAPQUANT_DIM],
            }
        }

        fn step(&mut self, s: &SyntheticStep) -> Vec<f64> {
            let (qn, kn) = norm_qk(s);
            let beta = s.beta as f64;
            let mut out = vec![0.0f64; LEAPQUANT_DIM];
            for v in 0..LEAPQUANT_DIM {
                let row = &mut self.state[v * LEAPQUANT_DIM..(v + 1) * LEAPQUANT_DIM];
                let mut mq = 0.0f64;
                for k in 0..LEAPQUANT_DIM {
                    row[k] *= (s.g[k] as f64).exp();
                    mq += row[k] * (kn[k] as f64);
                }
                let u = beta * ((s.v_raw[v] as f64) - mq);
                let mut dq = 0.0f64;
                for k in 0..LEAPQUANT_DIM {
                    row[k] += u * (kn[k] as f64);
                    dq += row[k] * (qn[k] as f64);
                }
                out[v] = dq;
            }
            out
        }
    }

    #[derive(Clone)]
    struct CpuLeapQuantSim {
        ckpt: Vec<u8>,
        k_buf: Vec<[f32; LEAPQUANT_DIM]>,
        u_buf: Vec<[f32; LEAPQUANT_DIM]>,
        g_buf: Vec<[f32; LEAPQUANT_DIM]>,
        hcnt: usize,
        last_rows: usize,
    }

    impl CpuLeapQuantSim {
        fn new() -> Self {
            let mut ckpt = vec![0u8; LEAPQUANT_HEAD_BYTES];
            quantize_head_f32(&vec![0.0f32; LEAPQUANT_DIM * LEAPQUANT_DIM], &mut ckpt);
            Self {
                ckpt,
                k_buf: vec![[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RING_CAP],
                u_buf: vec![[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RING_CAP],
                g_buf: vec![[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RING_CAP],
                hcnt: 0,
                last_rows: 0,
            }
        }

        fn verify(
            &mut self,
            steps: &[SyntheticStep],
            fork: Option<(usize, usize)>,
        ) -> Vec<Vec<f32>> {
            assert!((1..=LEAPQUANT_MAX_VERIFY_ROWS).contains(&steps.len()));
            assert!(self.hcnt < LEAPQUANT_FLUSH_WIN);
            assert!(self.hcnt + steps.len() <= LEAPQUANT_RING_CAP);

            let mut sk = [0.0f32; LEAPQUANT_DIM];
            let mut sv = [0.0f32; LEAPQUANT_DIM];
            for i in 0..LEAPQUANT_DIM {
                let sk_off = LEAPQUANT_SK_OFFSET + i * 4;
                let sv_off = LEAPQUANT_SV_OFFSET + i * 4;
                sk[i] = f32::from_le_bytes(self.ckpt[sk_off..sk_off + 4].try_into().unwrap());
                sv[i] = f32::from_le_bytes(self.ckpt[sv_off..sv_off + 4].try_into().unwrap());
            }
            let mut u_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
            let mut q_f32 = [[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RANK];
            for r in 0..LEAPQUANT_RANK {
                let base = LEAPQUANT_UQ_OFFSET + r * (2 * LEAPQUANT_DIM) * 2;
                for k in 0..LEAPQUANT_DIM {
                    let bits = u16::from_le_bytes(
                        self.ckpt[base + k * 2..base + k * 2 + 2]
                            .try_into()
                            .unwrap(),
                    );
                    u_f32[r][k] = f16::from_bits(bits).to_f32();
                }
                for v in 0..LEAPQUANT_DIM {
                    let off = base + (LEAPQUANT_DIM + v) * 2;
                    let bits = u16::from_le_bytes(self.ckpt[off..off + 2].try_into().unwrap());
                    q_f32[r][v] = f16::from_bits(bits).to_f32();
                }
            }

            // Unpack Sq once into half2 registers via i8x4_to_half2x2, matching leapquant_verify_kernel.
            let mut sq_h2 = vec![[f16::ZERO; LEAPQUANT_DIM]; LEAPQUANT_DIM];
            for v in 0..LEAPQUANT_DIM {
                let sq_row_off = LEAPQUANT_SQ_OFFSET + v * LEAPQUANT_DIM;
                for g in 0..(LEAPQUANT_DIM / 4) {
                    let woff = sq_row_off + g * 4;
                    let packed = u32::from_le_bytes(self.ckpt[woff..woff + 4].try_into().unwrap());
                    let (lo, hi) = i8x4_to_half2x2(packed);
                    sq_h2[v][4 * g] = lo[0];
                    sq_h2[v][4 * g + 1] = lo[1];
                    sq_h2[v][4 * g + 2] = hi[0];
                    sq_h2[v][4 * g + 3] = hi[1];
                }
            }

            let h_start = self.hcnt;
            let mut g_entry = vec![[0.0f32; LEAPQUANT_DIM]; LEAPQUANT_RING_CAP];
            let mut g_cum = [0.0f32; LEAPQUANT_DIM];
            for j in 0..h_start {
                for k in 0..LEAPQUANT_DIM {
                    g_cum[k] += self.g_buf[j][k];
                    g_entry[j][k] = g_cum[k];
                }
            }
            let mut fork_g = [0.0f32; LEAPQUANT_DIM];
            let mut outs = Vec::with_capacity(steps.len());

            for (m, step) in steps.iter().enumerate() {
                if let Some((_, bs)) = fork {
                    if m == bs {
                        g_cum = fork_g;
                    }
                }
                let idx = h_start + m;
                let (qn, kn) = norm_qk(step);
                let mut pc = [0.0f32; LEAPQUANT_DIM];
                let mut kf = [0.0f32; LEAPQUANT_DIM];
                let mut qf = [0.0f32; LEAPQUANT_DIM];
                let mut kf_max = 0.0f32;
                let mut qf_max = 0.0f32;
                let mut kq_dot = 0.0f32;
                for k in 0..LEAPQUANT_DIM {
                    g_cum[k] += step.g[k];
                    g_entry[idx][k] = g_cum[k];
                    pc[k] = g_cum[k].exp();
                    kf[k] = kn[k] * sk[k] * pc[k];
                    qf[k] = qn[k] * sk[k] * pc[k];
                    kf_max = kf_max.max(kf[k].abs());
                    qf_max = qf_max.max(qf[k].abs());
                    kq_dot += kn[k] * qn[k];
                }
                let rkf = if kf_max > 0.0 { 1.0 / kf_max } else { 0.0 };
                let rqf = if qf_max > 0.0 { 1.0 / qf_max } else { 0.0 };

                let mut kf_hi = [f16::ZERO; LEAPQUANT_DIM];
                let mut kf_lo = [f16::ZERO; LEAPQUANT_DIM];
                let mut qf_hi = [f16::ZERO; LEAPQUANT_DIM];
                let mut qf_lo = [f16::ZERO; LEAPQUANT_DIM];
                for k in 0..LEAPQUANT_DIM {
                    let ks = kf[k] * rkf;
                    let qs = qf[k] * rqf;
                    kf_hi[k] = f16::from_f32(ks);
                    kf_lo[k] = f16::from_f32((ks - kf_hi[k].to_f32()) * 2048.0);
                    qf_hi[k] = f16::from_f32(qs);
                    qf_lo[k] = f16::from_f32((qs - qf_hi[k].to_f32()) * 2048.0);
                }

                let mut uk = [0.0f32; LEAPQUANT_RANK];
                let mut uq = [0.0f32; LEAPQUANT_RANK];
                for r in 0..LEAPQUANT_RANK {
                    for k in 0..LEAPQUANT_DIM {
                        uk[r] += u_f32[r][k] * pc[k] * kn[k];
                        uq[r] += u_f32[r][k] * pc[k] * qn[k];
                    }
                }

                let mut dk = vec![0.0f32; idx];
                let mut dq_win = vec![0.0f32; idx];
                for j in 0..idx {
                    if let Some((fp, bs)) = fork {
                        if m >= bs && j > h_start + fp && j < h_start + bs {
                            continue;
                        }
                    }
                    let mut acc_k = 0.0f32;
                    let mut acc_q = 0.0f32;
                    for k in 0..LEAPQUANT_DIM {
                        let d = (g_cum[k] - g_entry[j][k]).exp() * self.k_buf[j][k];
                        acc_k += d * kn[k];
                        acc_q += d * qn[k];
                    }
                    dk[j] = acc_k;
                    dq_win[j] = acc_q;
                }

                let mut row_out = vec![0.0f32; LEAPQUANT_DIM];
                for v in 0..LEAPQUANT_DIM {
                    let mut sq_k = 0.0f32;
                    let mut sq_q = 0.0f32;
                    for k in 0..LEAPQUANT_DIM {
                        let qv = sq_h2[v][k].to_f32();
                        sq_k += qv * (kf_hi[k].to_f32() + kf_lo[k].to_f32() * (1.0 / 2048.0));
                        sq_q += qv * (qf_hi[k].to_f32() + qf_lo[k].to_f32() * (1.0 / 2048.0));
                    }
                    let sv_scale = sv[v] * LEAPQUANT_INV_QMAX;
                    let mut mq = sq_k * (kf_max * sv_scale);
                    let mut yq = sq_q * (qf_max * sv_scale);
                    for r in 0..LEAPQUANT_RANK {
                        mq += q_f32[r][v] * uk[r];
                        yq += q_f32[r][v] * uq[r];
                    }
                    for j in 0..idx {
                        mq += self.u_buf[j][v] * dk[j];
                        yq += self.u_buf[j][v] * dq_win[j];
                    }
                    let u_val = step.beta * (step.v_raw[v] - mq);
                    self.u_buf[idx][v] = u_val;
                    row_out[v] = yq + kq_dot * u_val;
                }
                self.k_buf[idx].copy_from_slice(&kn);
                self.g_buf[idx].copy_from_slice(&step.g);
                outs.push(row_out);

                if let Some((fp, bs)) = fork {
                    if m == fp && bs > m {
                        fork_g = g_cum;
                    }
                }
            }
            self.last_rows = steps.len();
            outs
        }

        fn commit(&mut self, accepted: usize) {
            assert!((1..=self.last_rows).contains(&accepted));
            let h_new = self.hcnt + accepted;
            if h_new >= LEAPQUANT_FLUSH_WIN {
                self.flush(h_new);
            } else {
                self.hcnt = h_new;
            }
        }

        fn commit_tree(&mut self, path: &[usize]) {
            assert!(!path.is_empty() && path.len() <= self.last_rows);
            let h_start = self.hcnt;
            if path.iter().enumerate().any(|(i, &p)| p != i) {
                let k_saved: Vec<_> = path.iter().map(|&p| self.k_buf[h_start + p]).collect();
                let u_saved: Vec<_> = path.iter().map(|&p| self.u_buf[h_start + p]).collect();
                let g_saved: Vec<_> = path.iter().map(|&p| self.g_buf[h_start + p]).collect();
                for m in 0..path.len() {
                    self.k_buf[h_start + m] = k_saved[m];
                    self.u_buf[h_start + m] = u_saved[m];
                    self.g_buf[h_start + m] = g_saved[m];
                }
            }
            self.commit(path.len());
        }

        fn flush(&mut self, h_new: usize) {
            let mut s = vec![0.0f32; LEAPQUANT_DIM * LEAPQUANT_DIM];
            dequantize_head_f32(&self.ckpt, &mut s);

            let mut g_entry = vec![[0.0f32; LEAPQUANT_DIM]; h_new];
            let mut g_tot = [0.0f32; LEAPQUANT_DIM];
            for j in 0..h_new {
                for k in 0..LEAPQUANT_DIM {
                    g_tot[k] += self.g_buf[j][k];
                    g_entry[j][k] = g_tot[k];
                }
            }
            for v in 0..LEAPQUANT_DIM {
                for k in 0..LEAPQUANT_DIM {
                    s[v * LEAPQUANT_DIM + k] *= g_tot[k].exp();
                }
            }
            for j in 0..h_new {
                for v in 0..LEAPQUANT_DIM {
                    let uj = self.u_buf[j][v];
                    for k in 0..LEAPQUANT_DIM {
                        let kd = self.k_buf[j][k] * (g_tot[k] - g_entry[j][k]).exp();
                        s[v * LEAPQUANT_DIM + k] = uj.mul_add(kd, s[v * LEAPQUANT_DIM + k]);
                    }
                }
            }
            quantize_head_f32(&s, &mut self.ckpt);
            self.hcnt = 0;
        }
    }

    fn cosine_similarity_f64(a: &[f64], b: &[f64]) -> f64 {
        let mut dot = 0.0;
        let mut na = 0.0;
        let mut nb = 0.0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    #[test]
    fn test_leapquant_bit_magic_exactness() {
        for b0 in i8::MIN..=i8::MAX {
            let b1 = b0.wrapping_add(37);
            let b2 = b0.wrapping_sub(91);
            let b3 = (!b0).wrapping_add(13);
            let packed = u32::from_le_bytes([b0 as u8, b1 as u8, b2 as u8, b3 as u8]);

            let (lo, hi) = i8x4_to_half2x2(packed);
            assert_eq!(lo[0].to_f32(), b0 as f32);
            assert_eq!(lo[1].to_f32(), b1 as f32);
            assert_eq!(hi[0].to_f32(), b2 as f32);
            assert_eq!(hi[1].to_f32(), b3 as f32);

            let xored = packed ^ LEAPQUANT_MAGIC_XOR;
            assert_eq!(xored_byte_to_f32(xored, 0), b0 as f32);
            assert_eq!(xored_byte_to_f32(xored, 1), b1 as f32);
            assert_eq!(xored_byte_to_f32(xored, 2), b2 as f32);
            assert_eq!(xored_byte_to_f32(xored, 3), b3 as f32);
        }

        for q in -127i8..=127i8 {
            let p = f32x4_to_i8x4(q as f32, -(q as f32), (q / 2) as f32, 0.0);
            let bytes = p.to_le_bytes();
            assert_eq!(bytes[0] as i8, q);
            assert_eq!(bytes[1] as i8, -q);
            assert_eq!(bytes[2] as i8, q / 2);
            assert_eq!(bytes[3] as i8, 0);
        }

        let ties = f32x4_to_i8x4(0.5, 1.5, -1.5, -2.5).to_le_bytes();
        assert_eq!(
            [ties[0] as i8, ties[1] as i8, ties[2] as i8, ties[3] as i8],
            [0, 2, -2, -2]
        );
        let sat = f32x4_to_i8x4(500.0, -500.0, 127.4, -127.4).to_le_bytes();
        assert_eq!(
            [sat[0] as i8, sat[1] as i8, sat[2] as i8, sat[3] as i8],
            [127, -127, 127, -127]
        );

        for v in 0..LEAPQUANT_DIM {
            for r in 0..LEAPQUANT_RANK {
                let q = q0_elem(v, r);
                assert!(q >= -1.0 && q <= 1.0, "q0 out of [-1, 1]: {q}");
            }
        }
    }

    #[test]
    fn test_leapquant_rank4_checkpoint_accuracy() -> Result<()> {
        let mut rng = XorShift64::new(0x5EED_1234_ABCD_EF01);
        let heads = 4usize;
        let head_elems = LEAPQUANT_DIM * LEAPQUANT_DIM;
        let mut all_states = vec![0.0f32; heads * head_elems];

        for h in 0..heads {
            let mut oracle = Fp64KdaOracle::new();
            for _ in 0..64 {
                let step = make_synthetic_step(&mut rng);
                oracle.step(&step);
            }
            for i in 0..head_elems {
                all_states[h * head_elems + i] = oracle.state[i] as f32;
            }
        }

        let state_t = Tensor::from_vec(
            all_states.clone(),
            (1, heads, LEAPQUANT_DIM, LEAPQUANT_DIM),
            &Device::Cpu,
        )?;
        let packed = pack_ckpt_cpu(&state_t)?;
        assert_eq!(packed.dims(), &[1, heads * LEAPQUANT_HEAD_BYTES]);
        assert_eq!(packed.elem_count(), 4 * 19_456);

        let unpacked = unpack_ckpt_cpu(&packed, heads)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let orig_f64: Vec<f64> = all_states.iter().map(|&x| x as f64).collect();
        let rec_f64: Vec<f64> = unpacked.iter().map(|&x| x as f64).collect();
        let cos = cosine_similarity_f64(&orig_f64, &rec_f64);
        let diff_fro: f64 = orig_f64
            .iter()
            .zip(rec_f64.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let orig_fro: f64 = orig_f64.iter().map(|a| a * a).sum::<f64>().sqrt();
        let rel_fro = diff_fro / orig_fro;

        // Compare against naive per-head symmetric INT8 without Rank-4 Compensators or column smoothing.
        let mut naive_diff2 = 0.0f64;
        for h in 0..heads {
            let slice = &all_states[h * head_elems..(h + 1) * head_elems];
            let amax = slice.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-12);
            let scale = amax / 127.0;
            for &x in slice {
                let q = (x / scale).round().clamp(-127.0, 127.0) * scale;
                let d = (x - q) as f64;
                naive_diff2 += d * d;
            }
        }
        let naive_rel_fro = naive_diff2.sqrt() / orig_fro;

        assert!(cos > 0.9998, "expected cosine_sim > 0.9998, got {cos}");
        assert!(rel_fro < 0.012, "expected rel_fro < 1.2%, got {rel_fro}");
        assert!(
            rel_fro * 4.0 < naive_rel_fro,
            "LeapQuant ({rel_fro:.5}) should beat naive INT8 ({naive_rel_fro:.5}) by >4x"
        );

        let zero_t = Tensor::zeros(
            (1, 2, LEAPQUANT_DIM, LEAPQUANT_DIM),
            DType::F32,
            &Device::Cpu,
        )?;
        let zero_rec = unpack_ckpt_cpu(&pack_ckpt_cpu(&zero_t)?, 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(zero_rec.iter().all(|&x| x == 0.0));
        Ok(())
    }

    #[test]
    fn test_leapquant_speculative_verify_rollback_and_flush() {
        let mut rng = XorShift64::new(0xCAFE_BABE_2026_0503);
        let accepted_schedule = [1usize, 3, 5, 8, 3, 5, 8, 8];
        let total_accepted: usize = accepted_schedule.iter().sum();
        assert!(total_accepted > 2 * LEAPQUANT_FLUSH_WIN);

        let mut true_stream = Vec::with_capacity(total_accepted);
        for _ in 0..total_accepted {
            true_stream.push(make_synthetic_step(&mut rng));
        }

        let mut sim_spec = CpuLeapQuantSim::new();
        let mut sim_clean = CpuLeapQuantSim::new();
        let mut sim_single = CpuLeapQuantSim::new();
        let mut oracle = Fp64KdaOracle::new();

        let mut all_spec_outs = Vec::new();
        let mut all_single_outs = Vec::new();
        let mut all_oracle_outs = Vec::new();
        let mut cursor = 0usize;

        for &accepted in &accepted_schedule {
            let mut draft_batch = Vec::with_capacity(8);
            for i in 0..accepted {
                draft_batch.push(true_stream[cursor + i].clone());
            }
            // Rejected draft tokens carry large perturbations to catch any state/window leakage.
            for _ in accepted..8 {
                let mut bogus = make_synthetic_step(&mut rng);
                for x in &mut bogus.v_raw {
                    *x *= 7.5;
                }
                bogus.beta = 0.98;
                draft_batch.push(bogus);
            }

            let spec_outs = sim_spec.verify(&draft_batch, None);
            sim_spec.commit(accepted);
            assert!(sim_spec.hcnt < LEAPQUANT_FLUSH_WIN);

            let clean_outs = sim_clean.verify(&true_stream[cursor..cursor + accepted], None);
            sim_clean.commit(accepted);

            for i in 0..accepted {
                assert_eq!(
                    spec_outs[i],
                    clean_outs[i],
                    "partial rollback mismatch at token {}",
                    cursor + i
                );
                let single_out = sim_single.verify(&[true_stream[cursor + i].clone()], None);
                sim_single.commit(1);
                if cursor + i < LEAPQUANT_FLUSH_WIN {
                    assert_eq!(spec_outs[i], single_out[0]);
                }
                all_spec_outs.extend(spec_outs[i].iter().map(|&x| x as f64));
                all_single_outs.extend(single_out[0].iter().map(|&x| x as f64));
                all_oracle_outs.extend(oracle.step(&true_stream[cursor + i]));
            }

            assert_eq!(sim_spec.hcnt, sim_clean.hcnt);
            assert_eq!(sim_spec.ckpt, sim_clean.ckpt);
            for j in 0..sim_spec.hcnt {
                assert_eq!(sim_spec.k_buf[j], sim_clean.k_buf[j]);
                assert_eq!(sim_spec.u_buf[j], sim_clean.u_buf[j]);
                assert_eq!(sim_spec.g_buf[j], sim_clean.g_buf[j]);
            }
            cursor += accepted;
        }

        let cos_single = cosine_similarity_f64(&all_spec_outs, &all_single_outs);
        assert!(
            cos_single > 0.9999,
            "speculative vs single-step flush-offset cosine_sim too low: {cos_single}"
        );
        let cos = cosine_similarity_f64(&all_spec_outs, &all_oracle_outs);
        let mae = all_spec_outs
            .iter()
            .zip(all_oracle_outs.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / (all_spec_outs.len() as f64);
        assert!(
            cos > 0.9997,
            "41-token multi-flush speculative cosine_sim too low: {cos}"
        );
        assert!(mae < 3e-3, "41-token multi-flush MAE too high: {mae}");

        // Verify 2-branch tree fork + non-contiguous commit_tree compacts window slots identically to linear path.
        let mut tree_steps = Vec::with_capacity(6);
        for _ in 0..6 {
            tree_steps.push(make_synthetic_step(&mut rng));
        }
        let fork = Some((1usize, 4usize));
        let accepted_path = [0usize, 1, 4, 5];

        let mut sim_tree = sim_spec.clone();
        let mut sim_linear = sim_clean.clone();
        let tree_outs = sim_tree.verify(&tree_steps, fork);
        sim_tree.commit_tree(&accepted_path);

        for &idx in &accepted_path {
            let lin_out = sim_linear.verify(&[tree_steps[idx].clone()], None);
            sim_linear.commit(1);
            assert_eq!(tree_outs[idx], lin_out[0]);
        }
        assert_eq!(sim_tree.hcnt, sim_linear.hcnt);
        assert_eq!(sim_tree.ckpt, sim_linear.ckpt);
        for j in 0..sim_tree.hcnt {
            assert_eq!(sim_tree.k_buf[j], sim_linear.k_buf[j]);
            assert_eq!(sim_tree.u_buf[j], sim_linear.u_buf[j]);
            assert_eq!(sim_tree.g_buf[j], sim_linear.g_buf[j]);
        }
    }

    #[test]
    fn test_leapquant_batched_and_ragged_layout_and_multi_seq_flushes() {
        assert_eq!(std::mem::size_of::<RaggedLeapQuantKdaRow>(), 64);
        assert_eq!(std::mem::align_of::<RaggedLeapQuantKdaRow>(), 8);
        assert!(LEAPQUANT_MAX_DECODE_BATCH >= 8);

        let mut rng = XorShift64::new(0xB47C_4ED8_2026_0503);
        let init_hcnts = [0usize, 3, 7, 11, 14, 15, 2, 9];
        let mut sims = vec![CpuLeapQuantSim::new(); init_hcnts.len()];
        let mut oracles = vec![Fp64KdaOracle::new(); init_hcnts.len()];

        for (seq, &warm) in init_hcnts.iter().enumerate() {
            for _ in 0..warm {
                let st = make_synthetic_step(&mut rng);
                let _ = sims[seq].verify(std::slice::from_ref(&st), None);
                sims[seq].commit(1);
                let _ = oracles[seq].step(&st);
            }
            assert_eq!(sims[seq].hcnt, warm);
        }

        let mut sim_all = Vec::new();
        let mut ref_all = Vec::new();
        for _ in 0..24 {
            for seq in 0..init_hcnts.len() {
                let st = make_synthetic_step(&mut rng);
                let out = sims[seq].verify(std::slice::from_ref(&st), None);
                sims[seq].commit(1);
                assert!(sims[seq].hcnt < LEAPQUANT_FLUSH_WIN);
                sim_all.extend(out[0].iter().map(|&x| x as f64));
                ref_all.extend(oracles[seq].step(&st));
            }
        }
        let cos = cosine_similarity_f64(&sim_all, &ref_all);
        assert!(cos > 0.9997, "B=8 staggered multi-flush cosine_sim: {cos}");
    }

    #[cfg(feature = "v100")]
    mod cuda_tests {
        use candle_core::{DType, Device, Result, Tensor};

        use super::*;
        use crate::{
            models::glm5_next::{kda::Glm5NextKdaCache, tuning::KdaStateCodec},
            v100::{
                glm5_kda::tests::{input, kda_layer, TP4_HEADS},
                glm5_kda_verify::KdaVerifyMode,
            },
        };

        fn cuda_device() -> Option<Device> {
            Device::cuda_if_available(0).ok().filter(|d| d.is_cuda())
        }

        #[test]
        fn cuda_pack_unpack_and_inplace_tp4_no_aliasing() -> Result<()> {
            let Some(dev) = cuda_device() else {
                return Ok(());
            };
            let heads = TP4_HEADS;
            let state = Tensor::randn(0f32, 0.5, (1, heads, 128, 128), &dev)?;
            let packed_gpu = pack_ckpt_cuda(&state)?;
            let packed_cpu = pack_ckpt_cpu(&state.to_device(&Device::Cpu)?)?;
            let dst = Tensor::zeros((1, heads, 128, 128), DType::F32, &dev)?;
            unpack_ckpt_cuda_into(&packed_gpu, &dst)?;

            let orig: Vec<f64> = state
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let rec_gpu: Vec<f64> = dst
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let rec_cpu: Vec<f64> = unpack_ckpt_cpu(&packed_cpu, heads)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| x as f64)
                .collect();
            assert!(cosine_similarity_f64(&orig, &rec_gpu) > 0.99);
            assert!(cosine_similarity_f64(&rec_cpu, &rec_gpu) > 0.99999);

            let win = LeapQuantKdaWindow::new(heads, &dev)?;
            let kda_state = crate::v100::glm5_kda::KdaState {
                conv: [
                    Tensor::zeros((1, heads * 128, 3), DType::F32, &dev)?,
                    Tensor::zeros((1, heads * 128, 3), DType::F32, &dev)?,
                    Tensor::zeros((1, heads * 128, 3), DType::F32, &dev)?,
                ],
                recurrent: state.copy()?,
            };
            win.quantize_from_f32(&kda_state)?;
            win.dequantize_to_f32(&kda_state)?;
            let rec_inplace: Vec<f64> = kda_state
                .recurrent
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| x as f64)
                .collect();
            assert!(cosine_similarity_f64(&rec_gpu, &rec_inplace) > 0.999999);
            Ok(())
        }

        #[test]
        fn cuda_leapquant_verify_rollback_and_flush_matches_f32() -> Result<()> {
            let Some(dev) = cuda_device() else {
                return Ok(());
            };
            dev.set_seed(0x6c6d_3533_6b64_6131)?;
            let kda_lq = kda_layer(&dev, TP4_HEADS)?.with_state_codec(KdaStateCodec::Leapquant);
            let kda_f32 = kda_lq.clone_with_state_codec(KdaStateCodec::F32);

            let mut cache_spec = Glm5NextKdaCache::default();
            cache_spec.set_verify_mode(KdaVerifyMode::LeapQuant);
            let mut cache_clean = Glm5NextKdaCache::default();
            let mut cache_f32 = Glm5NextKdaCache::default();

            let prefill_x = input(&dev, 1, 12)?;
            let _ = kda_lq.forward(&prefill_x, &mut cache_spec)?;
            let _ = kda_lq.forward(&prefill_x, &mut cache_clean)?;
            let _ = kda_f32.forward(&prefill_x, &mut cache_f32)?;

            for &accepted in &[1usize, 3, 5, 8, 3, 5, 8, 8] {
                let true_toks = input(&dev, 1, accepted)?;
                let draft_batch = if accepted < 8 {
                    let bogus = (input(&dev, 1, 8 - accepted)? * 4.0)?;
                    Tensor::cat(&[&true_toks, &bogus], 1)?.contiguous()?
                } else {
                    true_toks.clone()
                };

                let spec_out = kda_lq.forward_verify(&draft_batch, &mut cache_spec)?;
                cache_spec.commit_verified(accepted)?;

                for i in 0..accepted {
                    let tok = true_toks.narrow(1, i, 1)?.contiguous()?;
                    let clean_out = kda_lq.forward(&tok, &mut cache_clean)?;
                    let f32_out = kda_f32.forward(&tok, &mut cache_f32)?;

                    let s_vec = spec_out
                        .narrow(1, i, 1)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let c_vec = clean_out
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let r_vec = f32_out
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;

                    let max_sc = s_vec
                        .iter()
                        .zip(c_vec.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        max_sc <= 2e-3,
                        "speculative rollback drifted from clean decode: {max_sc}"
                    );

                    let s64: Vec<f64> = s_vec.iter().map(|&x| x as f64).collect();
                    let r64: Vec<f64> = r_vec.iter().map(|&x| x as f64).collect();
                    assert!(cosine_similarity_f64(&s64, &r64) > 0.999);
                }
            }
            Ok(())
        }

        #[test]
        fn cuda_leapquant_batched_decode_b2_to_b8_matches_f32_and_b1() -> Result<()> {
            let Some(dev) = cuda_device() else {
                return Ok(());
            };
            dev.set_seed(0x6c6d_3533_6b64_6132)?;
            let kda_lq = kda_layer(&dev, TP4_HEADS)?.with_state_codec(KdaStateCodec::Leapquant);
            let kda_f32 = kda_lq.clone_with_state_codec(KdaStateCodec::F32);

            for batch in [2usize, 4, 8] {
                let mut cache_lq = Glm5NextKdaCache::default();
                let mut cache_f32 = Glm5NextKdaCache::default();
                let mut per_seq_lq: Vec<Glm5NextKdaCache> =
                    (0..batch).map(|_| Glm5NextKdaCache::default()).collect();

                let prefill_x = input(&dev, batch, 9)?;
                let _ = kda_lq.forward(&prefill_x, &mut cache_lq)?;
                let _ = kda_f32.forward(&prefill_x, &mut cache_f32)?;
                for (i, c) in per_seq_lq.iter_mut().enumerate() {
                    let _ = kda_lq.forward(&prefill_x.narrow(0, i, 1)?.contiguous()?, c)?;
                }

                // 20 decode steps cross the 16-step LeapQuant flush boundary.
                for step in 0..20usize {
                    let x = input(&dev, batch, 1)?;
                    let out_lq = kda_lq.forward(&x, &mut cache_lq)?;
                    let out_f32 = kda_f32.forward(&x, &mut cache_f32)?;
                    let mut seq_outs = Vec::with_capacity(batch);
                    for (i, c) in per_seq_lq.iter_mut().enumerate() {
                        seq_outs.push(kda_lq.forward(&x.narrow(0, i, 1)?.contiguous()?, c)?);
                    }
                    let out_seq = Tensor::cat(&seq_outs, 0)?;

                    let lq_vec = out_lq
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let seq_vec = out_seq
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let f32_vec = out_f32
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let max_diff = lq_vec
                        .iter()
                        .zip(seq_vec.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        max_diff <= 2e-3,
                        "batched B={batch} step={step} drifted from B=1 LeapQuant: {max_diff}"
                    );
                    let lq64: Vec<f64> = lq_vec.iter().map(|&x| x as f64).collect();
                    let r64: Vec<f64> = f32_vec.iter().map(|&x| x as f64).collect();
                    assert!(
                        cosine_similarity_f64(&lq64, &r64) > 0.999,
                        "batched B={batch} step={step} drifted from F32"
                    );
                }

                // Transition back to prefill (dequantize_to_f32_batched) and back to LeapQuant decode.
                let mid_prefill = input(&dev, batch, 5)?;
                let p_lq = kda_lq.forward(&mid_prefill, &mut cache_lq)?;
                let p_f32 = kda_f32.forward(&mid_prefill, &mut cache_f32)?;
                let p_lq64: Vec<f64> = p_lq
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(|x| x as f64)
                    .collect();
                let p_r64: Vec<f64> = p_f32
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(|x| x as f64)
                    .collect();
                assert!(cosine_similarity_f64(&p_lq64, &p_r64) > 0.999);
            }
            Ok(())
        }

        #[test]
        fn cuda_leapquant_ragged_decode_b4_and_b8_matches_sequential() -> Result<()> {
            let Some(dev) = cuda_device() else {
                return Ok(());
            };
            dev.set_seed(0x6c6d_3533_6b64_6133)?;
            let kda_lq = kda_layer(&dev, TP4_HEADS)?.with_state_codec(KdaStateCodec::Leapquant);
            let row_bytes = std::mem::size_of::<RaggedLeapQuantKdaRow>();
            let byte_offset = 2 * row_bytes;

            for pasts in [vec![0usize, 3, 17, 129], vec![0, 1, 5, 13, 21, 37, 64, 99]] {
                let batch = pasts.len();
                let mut ragged: Vec<Glm5NextKdaCache> =
                    (0..batch).map(|_| Glm5NextKdaCache::default()).collect();
                let mut seq: Vec<Glm5NextKdaCache> =
                    (0..batch).map(|_| Glm5NextKdaCache::default()).collect();

                for (i, &tokens) in pasts.iter().enumerate() {
                    if tokens > 0 {
                        let x = input(&dev, 1, tokens)?;
                        let _ = kda_lq.forward(&x, &mut ragged[i])?;
                        let _ = kda_lq.forward(&x, &mut seq[i])?;
                    }
                    // Stagger initial hcnt values so sequences flush on different steps.
                    for _ in 0..(i * 3) % LEAPQUANT_FLUSH_WIN {
                        let step_x = input(&dev, 1, 1)?;
                        let _ = kda_lq.forward(&step_x, &mut ragged[i])?;
                        let _ = kda_lq.forward(&step_x, &mut seq[i])?;
                    }
                }

                let mut bytes = vec![0u8; byte_offset];
                for c in &mut ragged {
                    let row = kda_lq.ragged_leapquant_row(c, &dev)?;
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            (&row as *const RaggedLeapQuantKdaRow).cast::<u8>(),
                            row_bytes,
                        )
                    };
                    bytes.extend_from_slice(raw);
                }
                let table = Tensor::from_slice(&bytes, bytes.len(), &dev)?;

                for step in 0..20usize {
                    let x = input(&dev, batch, 1)?;
                    let got = kda_lq.forward_ragged_leapquant(&x, &table, byte_offset)?;
                    for c in &mut ragged {
                        c.finish_decode_graph_step()?;
                    }
                    let mut rows = Vec::with_capacity(batch);
                    for (i, c) in seq.iter_mut().enumerate() {
                        rows.push(kda_lq.forward(&x.narrow(0, i, 1)?.contiguous()?, c)?);
                    }
                    let want = Tensor::cat(&rows, 0)?;
                    let g_vec = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    let w_vec = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    let max_diff = g_vec
                        .iter()
                        .zip(w_vec.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        max_diff <= 2e-3,
                        "ragged LeapQuant B={batch} step={step} drifted from sequential: {max_diff}"
                    );
                }
            }
            Ok(())
        }
    }
}
