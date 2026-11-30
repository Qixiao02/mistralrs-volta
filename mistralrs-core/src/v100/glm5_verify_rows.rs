//! GLM-5.3 row-exact multi-row kernels on SM70 (`cuda/v100/glm5_verify_rows.cu`): the KDA recurrence in pinned
//! round-to-nearest arithmetic, as an in-place step of independent sequences and as a logged verify pass of one
//! sequence whose accepted rows a commit replays. A token computes the same bits in both, for any row count.

use candle_core::{cuda_backend::cudarc::driver::sys::CUstream, DType, Device, Result, Tensor};

use super::glm5_kda::{KdaKernelWeights, KdaState, CONV_TAPS, HEAD_DIM};
use crate::{cuda::qwen4_exp::dev_ptr, models::glm5_next::spec::MAX_VERIFY_ROWS};

pub const MAX_KDA_VERIFY_ROWS: usize = 16;
pub const MAX_MULTI_SLOTS: usize = 8;
const COMMIT_BATCH_MAX: usize = 48;
const QKV: usize = 3;
const CONV_HIST: usize = CONV_TAPS - 1;
// Scratch per row: the recurrent outputs and their gated, weighted copies.
const SCRATCH_PARTS: usize = 2;
// Parts of a verify log: key decays, raw keys, scaled deltas.
const LOG_PARTS: usize = 3;

/// One sequence's state addresses for a step over sequences whose states live apart: conv q, k, v `[LC, 3]` and the
/// recurrent `[H, V, K]`, all f32. `KdaRowState` in glm5_verify_rows.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KdaRowState {
    pub conv_state: [u64; QKV],
    pub state: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KdaRowsCommitItem {
    conv_state: [*mut f32; QKV],
    state: *mut f32,
    log_decay: *const f32,
    log_key: *const f32,
    log_delta: *const f32,
    log_x: *const core::ffi::c_void,
    rows: i32,
    pad: i32,
}

impl KdaRowsCommitItem {
    const EMPTY: Self = Self {
        conv_state: [std::ptr::null_mut(); QKV],
        state: std::ptr::null_mut(),
        log_decay: std::ptr::null(),
        log_key: std::ptr::null(),
        log_delta: std::ptr::null(),
        log_x: std::ptr::null(),
        rows: 0,
        pad: 0,
    };
}

mod ffi {
    use candle_core::cuda_backend::cudarc::driver::sys::CUstream;
    use core::ffi::c_void;

    /// `KdaRowsArgs` in glm5_verify_rows.cu.
    #[repr(C)]
    pub(super) struct KdaRowsArgs {
        pub(super) proj: *const c_void,
        pub(super) conv_w: [*const f32; super::QKV],
        pub(super) f_b: *const c_void,
        pub(super) g_b: *const c_void,
        pub(super) dt_bias: *const f32,
        pub(super) exp_a: *const f32,
        pub(super) norm_w: *const f32,
        pub(super) conv_state: [*mut f32; super::QKV],
        pub(super) state: *mut f32,
        pub(super) ragged: *const super::KdaRowState,
        pub(super) scratch: *mut f32,
        pub(super) counters: *mut i32,
        pub(super) out: *mut c_void,
        pub(super) log_decay: *mut f32,
        pub(super) log_key: *mut f32,
        pub(super) log_delta: *mut f32,
        pub(super) log_x: *mut c_void,
        pub(super) accepted: *const i32,
        pub(super) path: *const i32,
        pub(super) fork_dev: *const i32,
        pub(super) batch: i32,
        pub(super) rows: i32,
        pub(super) heads: i32,
        pub(super) proj_ld: i32,
        pub(super) fork_parent: i32,
        pub(super) branch_start: i32,
        pub(super) lower_bound: f32,
        pub(super) rms_eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct KdaRowsSlotDesc {
        pub(super) conv_state: [*mut f32; super::QKV],
        pub(super) state: *mut f32,
        pub(super) scratch: *mut f32,
        pub(super) log_decay: *mut f32,
        pub(super) log_key: *mut f32,
        pub(super) log_delta: *mut f32,
        pub(super) log_x: *mut c_void,
        pub(super) row_offset: i32,
        pub(super) rows: i32,
    }

    impl KdaRowsSlotDesc {
        pub(super) fn empty() -> Self {
            Self {
                conv_state: [std::ptr::null_mut(); super::QKV],
                state: std::ptr::null_mut(),
                scratch: std::ptr::null_mut(),
                log_decay: std::ptr::null_mut(),
                log_key: std::ptr::null_mut(),
                log_delta: std::ptr::null_mut(),
                log_x: std::ptr::null_mut(),
                row_offset: 0,
                rows: 0,
            }
        }
    }

    #[repr(C)]
    pub(super) struct KdaRowsMultiArgs {
        pub(super) proj: *const c_void,
        pub(super) conv_w: [*const f32; super::QKV],
        pub(super) f_b: *const c_void,
        pub(super) g_b: *const c_void,
        pub(super) dt_bias: *const f32,
        pub(super) exp_a: *const f32,
        pub(super) norm_w: *const f32,
        pub(super) counters: *mut i32,
        pub(super) out: *mut c_void,
        pub(super) n_slots: i32,
        pub(super) heads: i32,
        pub(super) proj_ld: i32,
        pub(super) lower_bound: f32,
        pub(super) rms_eps: f32,
        pub(super) slots: [KdaRowsSlotDesc; super::MAX_MULTI_SLOTS],
    }

    impl KdaRowsArgs {
        pub(super) fn empty() -> Self {
            Self {
                proj: std::ptr::null(),
                conv_w: [std::ptr::null(); super::QKV],
                f_b: std::ptr::null(),
                g_b: std::ptr::null(),
                dt_bias: std::ptr::null(),
                exp_a: std::ptr::null(),
                norm_w: std::ptr::null(),
                conv_state: [std::ptr::null_mut(); super::QKV],
                state: std::ptr::null_mut(),
                ragged: std::ptr::null(),
                scratch: std::ptr::null_mut(),
                counters: std::ptr::null_mut(),
                out: std::ptr::null_mut(),
                log_decay: std::ptr::null_mut(),
                log_key: std::ptr::null_mut(),
                log_delta: std::ptr::null_mut(),
                log_x: std::ptr::null_mut(),
                accepted: std::ptr::null(),
                path: std::ptr::null(),
                fork_dev: std::ptr::null(),
                batch: 0,
                rows: 0,
                heads: 0,
                proj_ld: 0,
                fork_parent: -1,
                branch_start: 0,
                lower_bound: 0.0,
                rms_eps: 0.0,
            }
        }
    }

    #[repr(C)]
    pub(super) struct KdaRowsCommitBatchArgs {
        pub(super) items: [super::KdaRowsCommitItem; super::COMMIT_BATCH_MAX],
        pub(super) count: i32,
        pub(super) heads: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_glm5_kda_rows_step(a: *const KdaRowsArgs, stream: CUstream) -> i32;
        pub(super) fn mistralrs_glm5_kda_rows_verify(
            a: *const KdaRowsArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_glm5_kda_rows_commit(
            a: *const KdaRowsArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_glm5_kda_rows_commit_batch(
            a: *const KdaRowsCommitBatchArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_glm5_kda_rows_verify_multi(
            a: *const KdaRowsMultiArgs,
            stream: CUstream,
        ) -> i32;
    }
}

fn stream(device: &Device) -> Result<CUstream> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
}

fn check_status(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("glm5 kda row-exact {what} failed with CUDA status {status}");
    }
    Ok(())
}

fn check_rows(w: &KdaKernelWeights, proj: &Tensor, rows: usize) -> Result<()> {
    let width = w.layout().width();
    if proj.dims() != [rows, width] || proj.dtype() != DType::F16 || !proj.is_contiguous() {
        candle_core::bail!(
            "glm5 kda row-exact projection is {:?} {:?}, expected contiguous f16 [{rows}, {width}]",
            proj.dims(),
            proj.dtype()
        );
    }
    Ok(())
}

fn check_state(w: &KdaKernelWeights, state: &KdaState, batch: usize) -> Result<()> {
    let layout = w.layout();
    let conv_dims = [batch, layout.conv_dim(), CONV_HIST];
    let rec_dims = [batch, layout.heads, HEAD_DIM, HEAD_DIM];
    let fits = |t: &Tensor, dims: &[usize]| {
        t.dims() == dims && t.dtype() == DType::F32 && t.is_contiguous()
    };
    if !state.conv.iter().all(|t| fits(t, &conv_dims)) || !fits(&state.recurrent, &rec_dims) {
        candle_core::bail!(
            "glm5 kda row-exact state is conv {:?} / recurrent {:?}, expected f32 {conv_dims:?} / {rec_dims:?}",
            state.conv[0].dims(),
            state.recurrent.dims()
        );
    }
    Ok(())
}

fn weight_args(w: &KdaKernelWeights) -> Result<ffi::KdaRowsArgs> {
    let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
    let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
    let mut args = ffi::KdaRowsArgs::empty();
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
    args.heads = w.layout().heads as i32;
    args.proj_ld = w.layout().width() as i32;
    args.lower_bound = w.lower_bound;
    args.rms_eps = w.rms_eps;
    Ok(args)
}

fn state_args(state: &KdaState, args: &mut ffi::KdaRowsArgs) -> Result<()> {
    let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
    args.conv_state = [
        mut_f32(&state.conv[0])?,
        mut_f32(&state.conv[1])?,
        mut_f32(&state.conv[2])?,
    ];
    args.state = mut_f32(&state.recurrent)?;
    Ok(())
}

// The step's scratch and output; the kernels write every element of both before reading it.
fn step_buffers(w: &KdaKernelWeights, batch: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let lc = w.layout().conv_dim();
    // Safety: see above.
    unsafe {
        Ok((
            Tensor::empty(SCRATCH_PARTS * batch * lc, DType::F32, device)?,
            Tensor::empty((batch, lc), DType::F16, device)?,
        ))
    }
}

/// One token per sequence with the pinned recurrence: `proj: [B, width]` f16 rows of the merged projection, states
/// updated in place; returns the gated RMSNorm output `[B, LC]` f16 that feeds o_proj. Every row is bit-equal to its
/// own single-row call.
pub fn step(w: &KdaKernelWeights, proj: &Tensor, state: &KdaState) -> Result<Tensor> {
    let batch = proj.dim(0)?;
    check_rows(w, proj, batch)?;
    check_state(w, state, batch)?;
    let (scratch, out) = step_buffers(w, batch, proj.device())?;
    mistralrs_quant::v100_retain_capture_tensors([proj, &scratch, &out])?;
    let mut args = weight_args(w)?;
    state_args(state, &mut args)?;
    args.proj = dev_ptr(proj)? as *const core::ffi::c_void;
    args.scratch = dev_ptr(&scratch)? as *mut f32;
    args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
    args.batch = batch as i32;
    args.rows = 1;
    let status = unsafe { ffi::mistralrs_glm5_kda_rows_step(&args, stream(proj.device())?) };
    check_status(status, "step")?;
    Ok(out)
}

/// [`step`] over sequences whose states live apart: `table` is a u8 device buffer holding one [`KdaRowState`] per row
/// from `byte_offset`.
pub fn step_ragged(
    w: &KdaKernelWeights,
    proj: &Tensor,
    table: &Tensor,
    byte_offset: usize,
) -> Result<Tensor> {
    let batch = proj.dim(0)?;
    check_rows(w, proj, batch)?;
    let need_bytes = batch * std::mem::size_of::<KdaRowState>();
    if table.dtype() != DType::U8
        || !table.is_contiguous()
        || !table.device().is_cuda()
        || byte_offset + need_bytes > table.elem_count()
    {
        candle_core::bail!(
            "glm5 kda row-exact state table {:?} {:?} cannot cover {need_bytes} bytes at {byte_offset}",
            table.dtype(),
            table.dims()
        );
    }
    let rows_ptr = dev_ptr(table)? + byte_offset as u64;
    if !rows_ptr.is_multiple_of(std::mem::align_of::<KdaRowState>() as u64) {
        candle_core::bail!("glm5 kda row-exact state table pointer is unaligned");
    }
    let (scratch, out) = step_buffers(w, batch, proj.device())?;
    mistralrs_quant::v100_retain_capture_tensors([proj, table, &scratch, &out])?;
    let mut args = weight_args(w)?;
    args.ragged = rows_ptr as *const KdaRowState;
    args.proj = dev_ptr(proj)? as *const core::ffi::c_void;
    args.scratch = dev_ptr(&scratch)? as *mut f32;
    args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
    args.batch = batch as i32;
    args.rows = 1;
    let status = unsafe { ffi::mistralrs_glm5_kda_rows_step(&args, stream(proj.device())?) };
    check_status(status, "ragged step")?;
    Ok(out)
}

/// The buffers of a logged verify pass: `log` f32 `[3, MAX_VERIFY_ROWS, LC]` decays / keys / deltas, `x` f16
/// `[MAX_VERIFY_ROWS, 3, LC]` raw conv inputs, `scratch` f32 `[2, MAX_VERIFY_ROWS, LC]`.
pub struct KdaRowsLog<'a> {
    pub log: &'a Tensor,
    pub x: &'a Tensor,
    pub scratch: &'a Tensor,
}

impl KdaRowsLog<'_> {
    fn check(&self, lc: usize, min_rows: usize) -> Result<()> {
        let cap = self.log.dim(1)?;
        if !(MAX_VERIFY_ROWS..=MAX_KDA_VERIFY_ROWS).contains(&cap)
            || cap < min_rows
            || self.log.dims() != [LOG_PARTS, cap, lc]
            || self.log.dtype() != DType::F32
            || self.x.dims() != [cap, QKV, lc]
            || self.x.dtype() != DType::F16
            || self.scratch.dims() != [SCRATCH_PARTS, cap, lc]
            || self.scratch.dtype() != DType::F32
        {
            candle_core::bail!(
                "glm5 kda row-exact verify log is {:?} / {:?} / {:?} for {lc} channels",
                self.log.dims(),
                self.x.dims(),
                self.scratch.dims()
            );
        }
        Ok(())
    }

    fn args(&self, args: &mut ffi::KdaRowsArgs) -> Result<()> {
        let part = |i: usize| dev_ptr(&self.log.get(i)?).map(|p| p as *mut f32);
        args.log_decay = part(0)?;
        args.log_key = part(1)?;
        args.log_delta = part(2)?;
        args.log_x = dev_ptr(self.x)? as *mut core::ffi::c_void;
        Ok(())
    }
}

/// `rows` consecutive tokens of one sequence (`proj: [rows, width]` f16) against its batch-1 `state`, which stays
/// untouched until [`commit`]. Returns `[rows, LC]` f16, row `i` bit-equal to the `i`-th of `rows` [`step`] calls.
pub fn verify(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &KdaRowsLog<'_>,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    if !(1..=MAX_VERIFY_ROWS).contains(&rows) {
        candle_core::bail!(
            "glm5 kda row-exact verify takes 1..={MAX_VERIFY_ROWS} rows, got {rows}"
        );
    }
    verify_with_fork(w, proj, state, bufs, None)
}

pub fn verify_with_fork(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &KdaRowsLog<'_>,
    fork: Option<(usize, usize)>,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    if !(1..=MAX_KDA_VERIFY_ROWS).contains(&rows) {
        candle_core::bail!(
            "glm5 kda row-exact verify takes 1..={MAX_KDA_VERIFY_ROWS} rows, got {rows}"
        );
    }
    check_rows(w, proj, rows)?;
    check_state(w, state, 1)?;
    let lc = w.layout().conv_dim();
    bufs.check(lc, rows)?;
    // Safety: the kernel writes every element before it is read.
    let out = unsafe { Tensor::empty((rows, lc), DType::F16, proj.device())? };
    mistralrs_quant::v100_retain_capture_tensors([proj, &out])?;
    let mut args = weight_args(w)?;
    state_args(state, &mut args)?;
    bufs.args(&mut args)?;
    args.proj = dev_ptr(proj)? as *const core::ffi::c_void;
    args.scratch = dev_ptr(bufs.scratch)? as *mut f32;
    args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
    args.batch = 1;
    args.rows = rows as i32;
    if let Some((fp, bs)) = fork {
        args.fork_parent = fp as i32;
        args.branch_start = bs as i32;
    }
    let status = unsafe { ffi::mistralrs_glm5_kda_rows_verify(&args, stream(proj.device())?) };
    check_status(status, "verify")?;
    Ok(out)
}

pub fn verify_with_fork_device(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &KdaRowsLog<'_>,
    fork_dev: &Tensor,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    if !(1..=MAX_KDA_VERIFY_ROWS).contains(&rows) {
        candle_core::bail!(
            "glm5 kda row-exact verify takes 1..={MAX_KDA_VERIFY_ROWS} rows, got {rows}"
        );
    }
    if fork_dev.dtype() != DType::I32 || fork_dev.dims() != [2] || !fork_dev.is_contiguous() {
        candle_core::bail!(
            "glm5 kda row-exact verify fork_dev expects contiguous i32 [2], got {:?} {:?}",
            fork_dev.dtype(),
            fork_dev.dims()
        );
    }
    check_rows(w, proj, rows)?;
    check_state(w, state, 1)?;
    let lc = w.layout().conv_dim();
    bufs.check(lc, rows)?;
    // Safety: the kernel writes every element before it is read.
    let out = unsafe { Tensor::empty((rows, lc), DType::F16, proj.device())? };
    mistralrs_quant::v100_retain_capture_tensors([proj, &out, fork_dev])?;
    let mut args = weight_args(w)?;
    state_args(state, &mut args)?;
    bufs.args(&mut args)?;
    args.proj = dev_ptr(proj)? as *const core::ffi::c_void;
    args.scratch = dev_ptr(bufs.scratch)? as *mut f32;
    args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
    args.fork_dev = dev_ptr(fork_dev)? as *const i32;
    args.batch = 1;
    args.rows = rows as i32;
    let status = unsafe { ffi::mistralrs_glm5_kda_rows_verify(&args, stream(proj.device())?) };
    check_status(status, "verify fork device")?;
    Ok(out)
}

pub struct KdaRowsMultiSlot<'a> {
    pub state: &'a KdaState,
    pub bufs: KdaRowsLog<'a>,
    pub row_offset: usize,
    pub rows: usize,
}

pub fn verify_multi_into(
    w: &KdaKernelWeights,
    proj: &Tensor,
    slots: &[KdaRowsMultiSlot<'_>],
    out: &Tensor,
) -> Result<()> {
    let n_slots = slots.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 kda row-exact verify_multi takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
        );
    }
    let total_rows = proj.dim(0)?;
    check_rows(w, proj, total_rows)?;
    let lc = w.layout().conv_dim();
    if out.dims() != [total_rows, lc] || out.dtype() != DType::F16 || !out.is_contiguous() {
        candle_core::bail!(
            "glm5 kda row-exact verify_multi expects contiguous f16 [{total_rows}, {lc}] output, got {:?} {:?}",
            out.dims(),
            out.dtype()
        );
    }
    mistralrs_quant::v100_retain_capture_tensors([proj, out])?;
    let w_args = weight_args(w)?;
    let mut desc = [ffi::KdaRowsSlotDesc::empty(); MAX_MULTI_SLOTS];
    let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
    for (i, sl) in slots.iter().enumerate() {
        if !(1..=MAX_KDA_VERIFY_ROWS).contains(&sl.rows)
            || sl.row_offset.saturating_add(sl.rows) > total_rows
        {
            candle_core::bail!(
                "glm5 kda row-exact verify_multi slot {i} invalid range {}+{} in {total_rows}",
                sl.row_offset,
                sl.rows
            );
        }
        check_state(w, sl.state, 1)?;
        sl.bufs.check(lc, sl.rows)?;
        desc[i] = ffi::KdaRowsSlotDesc {
            conv_state: [
                mut_f32(&sl.state.conv[0])?,
                mut_f32(&sl.state.conv[1])?,
                mut_f32(&sl.state.conv[2])?,
            ],
            state: mut_f32(&sl.state.recurrent)?,
            scratch: dev_ptr(sl.bufs.scratch)? as *mut f32,
            log_decay: dev_ptr(&sl.bufs.log.get(0)?)? as *mut f32,
            log_key: dev_ptr(&sl.bufs.log.get(1)?)? as *mut f32,
            log_delta: dev_ptr(&sl.bufs.log.get(2)?)? as *mut f32,
            log_x: dev_ptr(sl.bufs.x)? as *mut core::ffi::c_void,
            row_offset: sl.row_offset as i32,
            rows: sl.rows as i32,
        };
    }
    let m_args = ffi::KdaRowsMultiArgs {
        proj: dev_ptr(proj)? as *const core::ffi::c_void,
        conv_w: w_args.conv_w,
        f_b: w_args.f_b,
        g_b: w_args.g_b,
        dt_bias: w_args.dt_bias,
        exp_a: w_args.exp_a,
        norm_w: w_args.norm_w,
        counters: w_args.counters,
        out: dev_ptr(out)? as *mut core::ffi::c_void,
        n_slots: n_slots as i32,
        heads: w_args.heads,
        proj_ld: w_args.proj_ld,
        lower_bound: w_args.lower_bound,
        rms_eps: w_args.rms_eps,
        slots: desc,
    };
    let status =
        unsafe { ffi::mistralrs_glm5_kda_rows_verify_multi(&m_args, stream(proj.device())?) };
    check_status(status, "verify multi")
}

/// How many rows a commit keeps: a host count, or an i32 `[1]` device tensor read by the kernel.
pub enum KdaRowsAccept<'a> {
    Rows(usize),
    Device(&'a Tensor),
    Path { count: usize, path: &'a Tensor },
}

/// Replays the first accepted updates of the last [`verify`] pass of `rows` rows on the live state, with the
/// arithmetic of the pass, and rolls the conv states past the accepted inputs. A device count is clamped to `rows`.
pub fn commit(
    state: &KdaState,
    bufs: &KdaRowsLog<'_>,
    heads: usize,
    rows: usize,
    accepted: KdaRowsAccept<'_>,
) -> Result<()> {
    let mut args = ffi::KdaRowsArgs::empty();
    state_args(state, &mut args)?;
    bufs.args(&mut args)?;
    args.heads = heads as i32;
    match accepted {
        KdaRowsAccept::Rows(n) => args.rows = n as i32,
        KdaRowsAccept::Device(t) => {
            args.accepted = dev_ptr(t)? as *const i32;
            args.rows = rows as i32;
        }
        KdaRowsAccept::Path { count, path } => {
            args.rows = count as i32;
            args.path = dev_ptr(path)? as *const i32;
        }
    }
    let status = unsafe { ffi::mistralrs_glm5_kda_rows_commit(&args, stream(bufs.log.device())?) };
    check_status(status, "verify commit")
}

pub fn prepare_commit_item(
    state: &KdaState,
    bufs: &KdaRowsLog<'_>,
    accepted: usize,
) -> Result<KdaRowsCommitItem> {
    if accepted > MAX_KDA_VERIFY_ROWS {
        candle_core::bail!("glm5 kda row-exact batch commit takes <= {MAX_KDA_VERIFY_ROWS} rows");
    }
    let log_base = dev_ptr(bufs.log)?;
    let part_bytes = (bufs.log.elem_count() / LOG_PARTS * std::mem::size_of::<f32>()) as u64;
    Ok(KdaRowsCommitItem {
        conv_state: [
            dev_ptr(&state.conv[0])? as *mut f32,
            dev_ptr(&state.conv[1])? as *mut f32,
            dev_ptr(&state.conv[2])? as *mut f32,
        ],
        state: dev_ptr(&state.recurrent)? as *mut f32,
        log_decay: log_base as *const f32,
        log_key: (log_base + part_bytes) as *const f32,
        log_delta: (log_base + 2 * part_bytes) as *const f32,
        log_x: dev_ptr(bufs.x)? as *const core::ffi::c_void,
        rows: accepted as i32,
        pad: 0,
    })
}

pub fn commit_batch(items: &[KdaRowsCommitItem], heads: usize, device: &Device) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let st = stream(device)?;
    for chunk in items.chunks(COMMIT_BATCH_MAX) {
        let mut batch = ffi::KdaRowsCommitBatchArgs {
            items: [KdaRowsCommitItem::EMPTY; COMMIT_BATCH_MAX],
            count: chunk.len() as i32,
            heads: heads as i32,
        };
        batch.items[..chunk.len()].copy_from_slice(chunk);
        let status = unsafe { ffi::mistralrs_glm5_kda_rows_commit_batch(&batch, st) };
        check_status(status, "verify commit batch")?;
    }
    Ok(())
}
