//! GLM-5.3-Flash KDA verify kernels: T consecutive tokens of one sequence on one recurrent state, with the state after
//! every position kept so a speculative round can roll back to any accepted length.

use std::str::FromStr;

use candle_core::{
    cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstream},
    DType, Device, Result, Tensor,
};

use super::{
    glm5_kda::{self as kda, KdaKernelWeights, KdaState, CONV_TAPS, HEAD_DIM},
    glm5_kda_leapquant::{LeapQuantKdaWindow, LeapQuantVerifyLaunch},
    glm5_verify_rows::{self as pinned, KdaRowsAccept, KdaRowsLog, MAX_KDA_VERIFY_ROWS},
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    models::glm5_next::{rows::KdaStep, spec::MAX_VERIFY_ROWS},
};

const QKV: usize = 3;
const CONV_HIST: usize = CONV_TAPS - 1;
const MAX_MULTI_SLOTS: usize = 8;
// Logged per row: key decays, raw keys, scaled deltas.
const LOG_PARTS: usize = 3;
// Verify scratch: the recurrent outputs and their gated, weighted copies.
const SCRATCH_PARTS: usize = 2;

mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;
    use core::ffi::c_void;

    /// `VerifyArgs` in glm5_kda_verify.cu.
    #[repr(C)]
    pub(super) struct VerifyArgs {
        pub(super) proj: *const c_void,
        pub(super) conv_w: [*const f32; super::QKV],
        pub(super) f_b: *const c_void,
        pub(super) g_b: *const c_void,
        pub(super) dt_bias: *const f32,
        pub(super) exp_a: *const f32,
        pub(super) norm_w: *const f32,
        pub(super) conv_state: [*mut f32; super::QKV],
        pub(super) state: *mut f32,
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
    pub(super) struct VerifySlotDesc {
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

    impl VerifySlotDesc {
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
    pub(super) struct VerifyMultiArgs {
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
        pub(super) slots: [VerifySlotDesc; super::MAX_MULTI_SLOTS],
    }

    impl VerifyArgs {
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

    extern "C" {
        pub(super) fn mistralrs_glm5_kda_verify(a: *const VerifyArgs, stream: CUstream) -> i32;
        pub(super) fn mistralrs_glm5_kda_verify_commit(
            a: *const VerifyArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_glm5_kda_verify_multi(
            a: *const VerifyMultiArgs,
            stream: CUstream,
        ) -> i32;
    }
}

/// How a verify pass keeps the states it may roll back to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KdaVerifyMode {
    /// One decode launch per row and a copy of the state after each; commit copies one snapshot back. Bit-equal to
    /// single-token decode by construction.
    #[default]
    Sequential,
    /// One launch for all rows that leaves the live state alone and logs each row's rank-1 update; commit replays
    /// the accepted ones in one state pass. Bit-equal to single-token decode with the pinned step kernels; with the
    /// legacy ones nvcc associates the key reductions differently from the decode kernel, so states drift from decode
    /// by f32 ulps and rare f16 output ulps.
    Fused,
    /// In-place Rank-4 + smoothed INT8 recurrent checkpoint with speculative-safe 32-slot ring window.
    LeapQuant,
}

impl KdaVerifyMode {
    /// The mode a cache takes when nothing set one: the fastest that is bit-equal to `step`'s single-token decode.
    pub const fn default_for(step: KdaStep) -> Self {
        match step {
            KdaStep::Legacy => Self::Sequential,
            KdaStep::Pinned => Self::Fused,
        }
    }
}

impl FromStr for KdaVerifyMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "sequential" => Ok(Self::Sequential),
            "fused" => Ok(Self::Fused),
            "leapquant" => Ok(Self::LeapQuant),
            other => Err(format!(
                "unknown KDA verify mode `{other}` (sequential, fused, leapquant)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
enum VerifyStore {
    /// `[MAX_VERIFY_ROWS - 1, 3, LC * 3]` conv and `[MAX_VERIFY_ROWS - 1, H * V * K]` recurrent states after each row.
    Snapshots {
        conv: Tensor,
        recurrent: Tensor,
    },
    /// f32 `[3, MAX_VERIFY_ROWS, LC]` decays / keys / deltas, f16 `[MAX_VERIFY_ROWS, 3, LC]` raw conv inputs and the
    /// f32 `[2, MAX_VERIFY_ROWS, LC]` scratch of the pass.
    Log {
        log: Tensor,
        x: Tensor,
        scratch: Tensor,
    },
    LeapQuant(LeapQuantKdaWindow),
}

/// One cache's verify buffers. Their device addresses never change, so a captured pass replays against them.
#[derive(Debug, Clone)]
pub struct KdaVerifyBuffers {
    store: VerifyStore,
    step: KdaStep,
    heads: usize,
    rows: usize,
}

impl KdaVerifyBuffers {
    pub fn new(mode: KdaVerifyMode, w: &KdaKernelWeights, device: &Device) -> Result<Self> {
        let heads = w.layout().heads;
        let lc = w.layout().conv_dim();
        let slots = MAX_VERIFY_ROWS - 1;
        let store = match mode {
            KdaVerifyMode::Sequential => VerifyStore::Snapshots {
                conv: Tensor::zeros((slots, QKV, lc * CONV_HIST), DType::F32, device)?,
                recurrent: Tensor::zeros((slots, heads * HEAD_DIM * HEAD_DIM), DType::F32, device)?,
            },
            KdaVerifyMode::Fused => VerifyStore::Log {
                log: Tensor::zeros((LOG_PARTS, MAX_KDA_VERIFY_ROWS, lc), DType::F32, device)?,
                x: Tensor::zeros((MAX_KDA_VERIFY_ROWS, QKV, lc), DType::F16, device)?,
                scratch: Tensor::zeros(
                    (SCRATCH_PARTS, MAX_KDA_VERIFY_ROWS, lc),
                    DType::F32,
                    device,
                )?,
            },
            KdaVerifyMode::LeapQuant => {
                VerifyStore::LeapQuant(LeapQuantKdaWindow::new(heads, device)?)
            }
        };
        Ok(Self {
            store,
            step: KdaStep::Legacy,
            heads,
            rows: 0,
        })
    }

    pub fn from_leapquant(win: LeapQuantKdaWindow) -> Self {
        let heads = win.heads();
        Self {
            store: VerifyStore::LeapQuant(win),
            step: KdaStep::Legacy,
            heads,
            rows: 0,
        }
    }

    pub fn leapquant_window(&self) -> Option<&LeapQuantKdaWindow> {
        match &self.store {
            VerifyStore::LeapQuant(w) => Some(w),
            _ => None,
        }
    }

    pub fn can_batch_log_commit(&self, accepted: usize) -> bool {
        matches!(self.store, VerifyStore::Log { .. }) && accepted <= self.rows
    }

    pub fn prepare_log_batch_commit(
        &self,
        state: &KdaState,
        accepted: usize,
    ) -> Result<pinned::KdaRowsCommitItem> {
        if accepted > self.rows {
            candle_core::bail!(
                "glm5 kda verify batch commit of {accepted} rows after a pass of {}",
                self.rows
            );
        }
        let VerifyStore::Log { log, x, scratch } = &self.store else {
            candle_core::bail!("glm5 kda verify batch commit needs fused log verify buffers");
        };
        pinned::prepare_commit_item(state, &KdaRowsLog { log, x, scratch }, accepted)
    }

    /// The step kernels the passes and commits of these buffers run; the buffers themselves fit either.
    pub fn with_step(mut self, step: KdaStep) -> Self {
        self.step = step;
        self
    }

    pub fn step(&self) -> KdaStep {
        self.step
    }

    pub fn mode(&self) -> KdaVerifyMode {
        match self.store {
            VerifyStore::Snapshots { .. } => KdaVerifyMode::Sequential,
            VerifyStore::Log { .. } => KdaVerifyMode::Fused,
            VerifyStore::LeapQuant(_) => KdaVerifyMode::LeapQuant,
        }
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Rows of the last verify pass.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn device_bytes(&self) -> usize {
        let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        match &self.store {
            VerifyStore::Snapshots { conv, recurrent } => bytes(conv) + bytes(recurrent),
            VerifyStore::Log { log, x, scratch } => bytes(log) + bytes(x) + bytes(scratch),
            VerifyStore::LeapQuant(win) => win.device_bytes(),
        }
    }
}

fn stream(device: &Device) -> Result<CUstream> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
}

fn check_status(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("glm5 kda {what} failed with CUDA status {status}");
    }
    Ok(())
}

fn copy_bytes(dst: u64, src: u64, bytes: usize, stream: CUstream) -> Result<()> {
    // Safety: callers pass live, contiguous device ranges of `bytes`, ordered on `stream`.
    unsafe { memcpy_dtod_async(dst, src, bytes, stream) }.map_err(candle_core::Error::wrap)
}

#[derive(Clone, Copy)]
enum SnapshotDir {
    Save,
    Restore,
}

fn snapshot(
    state: &KdaState,
    conv: &Tensor,
    recurrent: &Tensor,
    slot: usize,
    dir: SnapshotDir,
) -> Result<()> {
    let st = stream(recurrent.device())?;
    let f32_bytes = DType::F32.size_in_bytes();
    let mut pairs = Vec::with_capacity(QKV + 1);
    for (sec, live) in state.conv.iter().enumerate() {
        pairs.push((
            dev_ptr(live)?,
            dev_ptr(&conv.get(slot)?.get(sec)?)?,
            live.elem_count(),
        ));
    }
    pairs.push((
        dev_ptr(&state.recurrent)?,
        dev_ptr(&recurrent.get(slot)?)?,
        state.recurrent.elem_count(),
    ));
    for (live, saved, elems) in pairs {
        let (dst, src) = match dir {
            SnapshotDir::Save => (saved, live),
            SnapshotDir::Restore => (live, saved),
        };
        copy_bytes(dst, src, elems * f32_bytes, st)?;
    }
    Ok(())
}

fn state_args(state: &KdaState, args: &mut ffi::VerifyArgs) -> Result<()> {
    let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
    args.conv_state = [
        mut_f32(&state.conv[0])?,
        mut_f32(&state.conv[1])?,
        mut_f32(&state.conv[2])?,
    ];
    args.state = mut_f32(&state.recurrent)?;
    Ok(())
}

fn log_args(log: &Tensor, x: &Tensor, args: &mut ffi::VerifyArgs) -> Result<()> {
    let part = |i: usize| dev_ptr(&log.get(i)?).map(|p| p as *mut f32);
    args.log_decay = part(0)?;
    args.log_key = part(1)?;
    args.log_delta = part(2)?;
    args.log_x = dev_ptr(x)? as *mut core::ffi::c_void;
    Ok(())
}

/// `rows` consecutive tokens of one sequence: `proj: [rows, width]` f16 rows of the merged projection, `state` the
/// sequence's batch-1 state. Returns `[rows, LC]` f16, row `i` bit-equal to the `i`-th of `rows` [`kda::decode`] calls.
/// Until [`commit`], the live state is the one after all rows (sequential) or before the pass (fused).
pub fn verify(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &mut KdaVerifyBuffers,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    let layout = w.layout();
    if !(1..=MAX_VERIFY_ROWS).contains(&rows)
        || proj.dims() != [rows, layout.width()]
        || proj.dtype() != DType::F16
        || !proj.is_contiguous()
        || bufs.heads != layout.heads
    {
        candle_core::bail!(
            "glm5 kda verify takes contiguous f16 [1..={MAX_VERIFY_ROWS}, {}] rows of a {}-head layer, got {:?} {:?}",
            layout.width(),
            bufs.heads,
            proj.dims(),
            proj.dtype()
        );
    }
    let lc = layout.conv_dim();
    let out = match &bufs.store {
        VerifyStore::Snapshots { conv, recurrent } => {
            let mut outs = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = proj.narrow(0, r, 1)?;
                outs.push(match bufs.step {
                    KdaStep::Legacy => kda::decode(w, &row, state)?,
                    KdaStep::Pinned => pinned::step(w, &row, state)?,
                });
                if r + 1 < rows {
                    snapshot(state, conv, recurrent, r, SnapshotDir::Save)?;
                }
            }
            Tensor::cat(&outs, 0)?
        }
        VerifyStore::Log { log, x, scratch } if bufs.step == KdaStep::Pinned => {
            pinned::verify(w, proj, state, &KdaRowsLog { log, x, scratch })?
        }
        VerifyStore::Log { log, x, scratch } => {
            if state.recurrent.dims() != [1, layout.heads, HEAD_DIM, HEAD_DIM] {
                candle_core::bail!(
                    "glm5 kda verify needs a batch-1 state, got {:?}",
                    state.recurrent.dims()
                );
            }
            // Safety: the kernel writes every element before it is read.
            let out = unsafe { Tensor::empty((rows, lc), DType::F16, proj.device())? };
            mistralrs_quant::v100_retain_capture_tensors([proj, &out])?;
            let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
            let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
            let mut args = ffi::VerifyArgs::empty();
            args.proj = ptr(proj)?;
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
            state_args(state, &mut args)?;
            args.scratch = dev_ptr(scratch)? as *mut f32;
            args.counters = dev_ptr(&w.counters)? as *mut i32;
            args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
            log_args(log, x, &mut args)?;
            args.rows = rows as i32;
            args.heads = layout.heads as i32;
            args.proj_ld = layout.width() as i32;
            args.lower_bound = w.lower_bound;
            args.rms_eps = w.rms_eps;
            let status = unsafe { ffi::mistralrs_glm5_kda_verify(&args, stream(proj.device())?) };
            check_status(status, "verify")?;
            out
        }
        VerifyStore::LeapQuant(win) => win.verify(LeapQuantVerifyLaunch {
            w,
            proj,
            state,
            fork: None,
        })?,
    };
    bufs.rows = rows;
    Ok(out)
}

pub fn verify_into(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &mut KdaVerifyBuffers,
    out: &Tensor,
) -> Result<()> {
    let rows = proj.dim(0)?;
    let layout = w.layout();
    let lc = layout.conv_dim();
    if let VerifyStore::LeapQuant(win) = &bufs.store {
        win.verify_into(
            LeapQuantVerifyLaunch {
                w,
                proj,
                state,
                fork: None,
            },
            out,
        )?;
        bufs.rows = rows;
        return Ok(());
    }
    if out.dims() != [rows, lc] || out.dtype() != DType::F16 || !out.is_contiguous() {
        candle_core::bail!(
            "glm5 kda verify_into expects contiguous f16 [{rows}, {lc}] output, got {:?} {:?}",
            out.dims(),
            out.dtype()
        );
    }
    let tmp = verify(w, proj, state, bufs)?;
    unsafe {
        memcpy_dtod_async(
            dev_ptr(out)?,
            dev_ptr(&tmp)?,
            rows * lc * DType::F16.size_in_bytes(),
            stream(proj.device())?,
        )
    }
    .map_err(candle_core::Error::wrap)
}

/// Makes the state after the first `accepted` rows (1..=rows) of the last [`verify`] pass the live one. Call it once
/// per pass.
pub use pinned::commit_batch as commit_log_batch;

pub fn commit(state: &KdaState, bufs: &KdaVerifyBuffers, accepted: usize) -> Result<()> {
    if !(1..=bufs.rows).contains(&accepted) {
        candle_core::bail!(
            "glm5 kda verify commit of {accepted} rows after a pass of {}",
            bufs.rows
        );
    }
    match &bufs.store {
        VerifyStore::Snapshots { conv, recurrent } => {
            if accepted < bufs.rows {
                snapshot(state, conv, recurrent, accepted - 1, SnapshotDir::Restore)?;
            }
            Ok(())
        }
        VerifyStore::Log { log, x, scratch } if bufs.step == KdaStep::Pinned => pinned::commit(
            state,
            &KdaRowsLog { log, x, scratch },
            bufs.heads,
            bufs.rows,
            KdaRowsAccept::Rows(accepted),
        ),
        VerifyStore::Log { log, x, .. } => launch_commit(state, bufs, log, x, accepted, None),
        VerifyStore::LeapQuant(win) => win.commit(state, accepted),
    }
}

/// [`commit`] with the accepted row count read on the device from `accepted` (i32 `[1]`, clamped to the pass's rows),
/// so it needs no host value and can sit in a captured graph. Fused buffers only.
pub fn commit_device(state: &KdaState, bufs: &KdaVerifyBuffers, accepted: &Tensor) -> Result<()> {
    if accepted.dtype() != DType::I32 || accepted.elem_count() != 1 {
        candle_core::bail!(
            "glm5 kda device commit takes an i32 [1] count, got {:?} {:?}",
            accepted.dtype(),
            accepted.dims()
        );
    }
    match &bufs.store {
        VerifyStore::Log { log, x, scratch } => match bufs.step {
            KdaStep::Legacy => launch_commit(state, bufs, log, x, bufs.rows, Some(accepted)),
            KdaStep::Pinned => pinned::commit(
                state,
                &KdaRowsLog { log, x, scratch },
                bufs.heads,
                bufs.rows,
                KdaRowsAccept::Device(accepted),
            ),
        },
        VerifyStore::LeapQuant(win) => win.commit_device(state, accepted, bufs.rows),
        VerifyStore::Snapshots { .. } => {
            candle_core::bail!("glm5 kda device commit needs fused or leapquant verify buffers")
        }
    }
}

fn launch_commit(
    state: &KdaState,
    bufs: &KdaVerifyBuffers,
    log: &Tensor,
    x: &Tensor,
    rows: usize,
    accepted: Option<&Tensor>,
) -> Result<()> {
    let mut args = ffi::VerifyArgs::empty();
    state_args(state, &mut args)?;
    log_args(log, x, &mut args)?;
    args.accepted = match accepted {
        Some(t) => dev_ptr(t)? as *const i32,
        None => std::ptr::null(),
    };
    args.rows = rows as i32;
    args.heads = bufs.heads as i32;
    let status = unsafe { ffi::mistralrs_glm5_kda_verify_commit(&args, stream(log.device())?) };
    check_status(status, "verify commit")
}

pub fn verify_tree(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &mut KdaVerifyBuffers,
    fork: Option<(usize, usize)>,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    let layout = w.layout();
    if !(1..=MAX_KDA_VERIFY_ROWS).contains(&rows)
        || proj.dims() != [rows, layout.width()]
        || proj.dtype() != DType::F16
        || !proj.is_contiguous()
        || bufs.heads != layout.heads
    {
        candle_core::bail!(
            "glm5 kda verify_tree takes contiguous f16 [1..={MAX_KDA_VERIFY_ROWS}, {}] rows, got {:?} {:?}",
            layout.width(),
            proj.dims(),
            proj.dtype()
        );
    }
    if let VerifyStore::Snapshots { conv, recurrent } = &mut bufs.store {
        if conv.dim(0)? < rows {
            let lc = layout.conv_dim();
            let dev = proj.device();
            *conv = Tensor::zeros((MAX_KDA_VERIFY_ROWS, QKV, lc * CONV_HIST), DType::F32, dev)?;
            *recurrent = Tensor::zeros(
                (MAX_KDA_VERIFY_ROWS, layout.heads * HEAD_DIM * HEAD_DIM),
                DType::F32,
                dev,
            )?;
        }
    }
    let lc = layout.conv_dim();
    let out = match &bufs.store {
        VerifyStore::Snapshots { conv, recurrent } => {
            let mut outs = Vec::with_capacity(rows);
            for r in 0..rows {
                if let Some((fp, bs)) = fork {
                    if r == bs {
                        snapshot(state, conv, recurrent, fp, SnapshotDir::Restore)?;
                    }
                }
                let row = proj.narrow(0, r, 1)?;
                outs.push(match bufs.step {
                    KdaStep::Legacy => kda::decode(w, &row, state)?,
                    KdaStep::Pinned => pinned::step(w, &row, state)?,
                });
                if r + 1 < rows {
                    snapshot(state, conv, recurrent, r, SnapshotDir::Save)?;
                }
            }
            Tensor::cat(&outs, 0)?
        }
        VerifyStore::Log { log, x, scratch } if bufs.step == KdaStep::Pinned => {
            pinned::verify_with_fork(w, proj, state, &KdaRowsLog { log, x, scratch }, fork)?
        }
        VerifyStore::Log { log, x, scratch } => {
            let out = unsafe { Tensor::empty((rows, lc), DType::F16, proj.device())? };
            mistralrs_quant::v100_retain_capture_tensors([proj, &out])?;
            let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
            let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
            let mut args = ffi::VerifyArgs::empty();
            args.proj = ptr(proj)?;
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
            state_args(state, &mut args)?;
            args.scratch = dev_ptr(scratch)? as *mut f32;
            args.counters = dev_ptr(&w.counters)? as *mut i32;
            args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
            log_args(log, x, &mut args)?;
            args.rows = rows as i32;
            args.heads = layout.heads as i32;
            args.proj_ld = layout.width() as i32;
            if let Some((fp, bs)) = fork {
                args.fork_parent = fp as i32;
                args.branch_start = bs as i32;
            }
            args.lower_bound = w.lower_bound;
            args.rms_eps = w.rms_eps;
            let status = unsafe { ffi::mistralrs_glm5_kda_verify(&args, stream(proj.device())?) };
            check_status(status, "verify tree")?;
            out
        }
        VerifyStore::LeapQuant(win) => win.verify(LeapQuantVerifyLaunch {
            w,
            proj,
            state,
            fork,
        })?,
    };
    bufs.rows = rows;
    Ok(out)
}

pub fn commit_tree(
    state: &KdaState,
    bufs: &KdaVerifyBuffers,
    path_host: &[usize],
    path_dev: &Tensor,
) -> Result<()> {
    let count = path_host.len();
    if !(1..=bufs.rows).contains(&count) {
        candle_core::bail!(
            "glm5 kda commit_tree of {count} nodes after a pass of {}",
            bufs.rows
        );
    }
    match &bufs.store {
        VerifyStore::Snapshots { conv, recurrent } => {
            let last = path_host[count - 1];
            if last + 1 < bufs.rows {
                snapshot(state, conv, recurrent, last, SnapshotDir::Restore)?;
            }
            Ok(())
        }
        VerifyStore::Log { log, x, scratch } if bufs.step == KdaStep::Pinned => pinned::commit(
            state,
            &KdaRowsLog { log, x, scratch },
            bufs.heads,
            bufs.rows,
            KdaRowsAccept::Path {
                count,
                path: path_dev,
            },
        ),
        VerifyStore::Log { log, x, .. } => {
            let mut args = ffi::VerifyArgs::empty();
            state_args(state, &mut args)?;
            log_args(log, x, &mut args)?;
            args.path = dev_ptr(path_dev)? as *const i32;
            args.rows = count as i32;
            args.heads = bufs.heads as i32;
            let status =
                unsafe { ffi::mistralrs_glm5_kda_verify_commit(&args, stream(log.device())?) };
            check_status(status, "verify tree commit")
        }
        VerifyStore::LeapQuant(win) => win.commit_tree(state, path_host, path_dev),
    }
}

pub fn verify_tree_device(
    w: &KdaKernelWeights,
    proj: &Tensor,
    state: &KdaState,
    bufs: &mut KdaVerifyBuffers,
    fork_dev: &Tensor,
    fork_host: Option<(usize, usize)>,
) -> Result<Tensor> {
    let rows = proj.dim(0)?;
    let layout = w.layout();
    if !(1..=MAX_KDA_VERIFY_ROWS).contains(&rows)
        || proj.dims() != [rows, layout.width()]
        || proj.dtype() != DType::F16
        || !proj.is_contiguous()
        || bufs.heads != layout.heads
    {
        candle_core::bail!(
            "glm5 kda verify_tree_device takes contiguous f16 [1..={MAX_KDA_VERIFY_ROWS}, {}] rows, got {:?} {:?}",
            layout.width(),
            proj.dims(),
            proj.dtype()
        );
    }
    if fork_dev.dtype() != DType::I32 || fork_dev.dims() != [2] || !fork_dev.is_contiguous() {
        candle_core::bail!(
            "glm5 kda verify_tree_device fork_dev expects contiguous i32 [2], got {:?} {:?}",
            fork_dev.dtype(),
            fork_dev.dims()
        );
    }
    let lc = layout.conv_dim();
    let out = match &bufs.store {
        VerifyStore::Snapshots { .. } => {
            candle_core::bail!("glm5 kda verify_tree_device requires fused or leapquant buffers")
        }
        VerifyStore::Log { log, x, scratch } if bufs.step == KdaStep::Pinned => {
            pinned::verify_with_fork_device(
                w,
                proj,
                state,
                &KdaRowsLog { log, x, scratch },
                fork_dev,
            )?
        }
        VerifyStore::Log { log, x, scratch } => {
            // Safety: the kernel writes every element before it is read.
            let out = unsafe { Tensor::empty((rows, lc), DType::F16, proj.device())? };
            mistralrs_quant::v100_retain_capture_tensors([proj, &out, fork_dev])?;
            let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
            let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
            let mut args = ffi::VerifyArgs::empty();
            args.proj = ptr(proj)?;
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
            state_args(state, &mut args)?;
            args.scratch = dev_ptr(scratch)? as *mut f32;
            args.counters = dev_ptr(&w.counters)? as *mut i32;
            args.out = dev_ptr(&out)? as *mut core::ffi::c_void;
            log_args(log, x, &mut args)?;
            args.fork_dev = dev_ptr(fork_dev)? as *const i32;
            args.rows = rows as i32;
            args.heads = layout.heads as i32;
            args.proj_ld = layout.width() as i32;
            args.lower_bound = w.lower_bound;
            args.rms_eps = w.rms_eps;
            let status = unsafe { ffi::mistralrs_glm5_kda_verify(&args, stream(proj.device())?) };
            check_status(status, "verify tree device")?;
            out
        }
        VerifyStore::LeapQuant(win) => win.verify(LeapQuantVerifyLaunch {
            w,
            proj,
            state,
            fork: fork_host,
        })?,
    };
    bufs.rows = rows;
    Ok(out)
}

pub struct KdaMultiVerifySlot<'a> {
    pub state: &'a KdaState,
    pub bufs: &'a mut KdaVerifyBuffers,
    pub row_offset: usize,
    pub rows: usize,
}

pub fn verify_multi_into(
    w: &KdaKernelWeights,
    proj: &Tensor,
    slots: &mut [KdaMultiVerifySlot<'_>],
    out: &Tensor,
) -> Result<()> {
    let n_slots = slots.len();
    if !(1..=MAX_MULTI_SLOTS).contains(&n_slots) {
        candle_core::bail!(
            "glm5 kda verify_multi_into takes 1..={MAX_MULTI_SLOTS} slots, got {n_slots}"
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
            "glm5 kda verify_multi_into expects contiguous f16 [{total_rows}, {}] -> [{total_rows}, {lc}]",
            layout.width()
        );
    }
    let all_leapquant = slots.iter().all(|sl| {
        matches!(sl.bufs.store, VerifyStore::LeapQuant(_)) && sl.bufs.heads == layout.heads
    });
    if all_leapquant {
        let lq_slots: Vec<super::glm5_kda_leapquant::LeapQuantMultiSlot<'_>> = slots
            .iter()
            .map(|sl| {
                let VerifyStore::LeapQuant(win) = &sl.bufs.store else {
                    unreachable!();
                };
                super::glm5_kda_leapquant::LeapQuantMultiSlot {
                    state: sl.state,
                    win,
                    row_offset: sl.row_offset,
                    rows: sl.rows,
                }
            })
            .collect();
        super::glm5_kda_leapquant::verify_multi_into(w, proj, &lq_slots, out)?;
        for sl in slots.iter_mut() {
            sl.bufs.rows = sl.rows;
        }
        return Ok(());
    }
    let first_step = slots[0].bufs.step;
    let all_log_same_step = slots.iter().all(|sl| {
        matches!(sl.bufs.store, VerifyStore::Log { .. })
            && sl.bufs.step == first_step
            && sl.bufs.heads == layout.heads
    });
    if all_log_same_step {
        if first_step == KdaStep::Pinned {
            let mut p_slots = Vec::with_capacity(n_slots);
            for sl in slots.iter() {
                let VerifyStore::Log { log, x, scratch } = &sl.bufs.store else {
                    unreachable!();
                };
                p_slots.push(pinned::KdaRowsMultiSlot {
                    state: sl.state,
                    bufs: KdaRowsLog { log, x, scratch },
                    row_offset: sl.row_offset,
                    rows: sl.rows,
                });
            }
            pinned::verify_multi_into(w, proj, &p_slots, out)?;
        } else {
            mistralrs_quant::v100_retain_capture_tensors([proj, out])?;
            let ptr = |t: &Tensor| dev_ptr(t).map(|p| p as *const core::ffi::c_void);
            let ptr_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *const f32);
            let mut_f32 = |t: &Tensor| dev_ptr(t).map(|p| p as *mut f32);
            let mut desc = [ffi::VerifySlotDesc::empty(); MAX_MULTI_SLOTS];
            for (i, sl) in slots.iter().enumerate() {
                if !(1..=MAX_VERIFY_ROWS).contains(&sl.rows)
                    || sl.row_offset.saturating_add(sl.rows) > total_rows
                {
                    candle_core::bail!(
                        "glm5 kda verify_multi_into slot {i} invalid range {}+{} in {total_rows}",
                        sl.row_offset,
                        sl.rows
                    );
                }
                if sl.state.recurrent.dims() != [1, layout.heads, HEAD_DIM, HEAD_DIM] {
                    candle_core::bail!(
                        "glm5 kda verify_multi_into needs batch-1 state, got {:?}",
                        sl.state.recurrent.dims()
                    );
                }
                let VerifyStore::Log { log, x, scratch } = &sl.bufs.store else {
                    unreachable!();
                };
                desc[i] = ffi::VerifySlotDesc {
                    conv_state: [
                        mut_f32(&sl.state.conv[0])?,
                        mut_f32(&sl.state.conv[1])?,
                        mut_f32(&sl.state.conv[2])?,
                    ],
                    state: mut_f32(&sl.state.recurrent)?,
                    scratch: dev_ptr(scratch)? as *mut f32,
                    log_decay: dev_ptr(&log.get(0)?)? as *mut f32,
                    log_key: dev_ptr(&log.get(1)?)? as *mut f32,
                    log_delta: dev_ptr(&log.get(2)?)? as *mut f32,
                    log_x: dev_ptr(x)? as *mut core::ffi::c_void,
                    row_offset: sl.row_offset as i32,
                    rows: sl.rows as i32,
                };
            }
            let m_args = ffi::VerifyMultiArgs {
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
                out: dev_ptr(out)? as *mut core::ffi::c_void,
                n_slots: n_slots as i32,
                heads: layout.heads as i32,
                proj_ld: layout.width() as i32,
                lower_bound: w.lower_bound,
                rms_eps: w.rms_eps,
                slots: desc,
            };
            let status =
                unsafe { ffi::mistralrs_glm5_kda_verify_multi(&m_args, stream(proj.device())?) };
            check_status(status, "verify multi")?;
        }
        for sl in slots.iter_mut() {
            sl.bufs.rows = sl.rows;
        }
        return Ok(());
    }

    for sl in slots.iter_mut() {
        let proj_slice = proj.narrow(0, sl.row_offset, sl.rows)?;
        let out_slice = out.narrow(0, sl.row_offset, sl.rows)?;
        verify_into(w, &proj_slice, sl.state, sl.bufs, &out_slice)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{commit, commit_device, pinned, verify, KdaStep, KdaVerifyBuffers, KdaVerifyMode};
    use crate::{
        models::glm5_next::spec::MAX_VERIFY_ROWS,
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        },
        v100::glm5_kda::{
            self as kda, KdaKernelSpec, KdaKernelWeights, KdaLowRank, KdaState, CONV_TAPS, HEAD_DIM,
        },
    };

    const SEED: u64 = 0x6b64_6176_6572_6966;
    const HEADS: [usize; 2] = [16, 8];
    const MODES: [KdaVerifyMode; 2] = [KdaVerifyMode::Sequential, KdaVerifyMode::Fused];
    const ROW_STD: f32 = 1.0;
    const CONV_STD: f32 = 0.4;
    const LOW_RANK_STD: f32 = 0.1;
    const DT_BIAS_MEAN: f64 = -0.5;
    const A_LOG_STD: f32 = 0.5;
    const NORM_STD: f32 = 0.1;
    const PREFILL_TOKENS: usize = 37;
    const WARM_DECODES: usize = 3;
    const TAIL_DECODES: usize = 5;
    const RANDOM_ROUNDS: usize = 200;
    // Every this many random rounds both sides also take a plain decode step.
    const DECODE_EVERY: usize = 7;
    const GRAPH_ROUNDS: usize = 12;
    const PINNED_BATCHES: [usize; 4] = [2, 3, 5, MAX_VERIFY_ROWS];
    const PINNED_BATCH_STEPS: usize = 3;
    const LOWER_BOUND: f32 = -5.0;
    const RMS_EPS: f32 = 1e-5;
    const FUSED_OUT_TOL: f32 = 5e-3;
    const FUSED_STATE_TOL: f32 = 1e-4;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    fn device() -> Result<Device> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        Ok(dev)
    }

    fn randn(dev: &Device, std: f32, shape: &[usize], dtype: DType) -> Result<Tensor> {
        Tensor::randn(0f32, std, shape, dev)?.to_dtype(dtype)
    }

    fn weights(dev: &Device, heads: usize) -> Result<KdaKernelWeights> {
        let lc = heads * HEAD_DIM;
        let conv = [
            randn(dev, CONV_STD, &[lc, 1, CONV_TAPS], DType::F32)?,
            randn(dev, CONV_STD, &[lc, 1, CONV_TAPS], DType::F32)?,
            randn(dev, CONV_STD, &[lc, 1, CONV_TAPS], DType::F32)?,
        ];
        let f_b = randn(dev, LOW_RANK_STD, &[lc, HEAD_DIM], DType::F16)?;
        let g_b = randn(dev, LOW_RANK_STD, &[lc, HEAD_DIM], DType::F16)?;
        let dt_bias = (randn(dev, 1.0, &[lc], DType::F32)? + DT_BIAS_MEAN)?;
        let exp_a = randn(dev, A_LOG_STD, &[heads], DType::F32)?.exp()?;
        let norm = (randn(dev, NORM_STD, &[HEAD_DIM], DType::F32)? + 1.0)?;
        KdaKernelWeights::new(KdaKernelSpec {
            conv: [&conv[0], &conv[1], &conv[2]],
            f_b: &f_b,
            g_b: &g_b,
            dt_bias: &dt_bias,
            exp_a: &exp_a,
            norm: &norm,
            heads,
            lower_bound: LOWER_BOUND,
            rms_eps: RMS_EPS,
        })
    }

    fn rows(dev: &Device, w: &KdaKernelWeights, n: usize) -> Result<Tensor> {
        randn(dev, ROW_STD, &[n, w.layout().width()], DType::F16)
    }

    fn copy_state(s: &KdaState) -> Result<KdaState> {
        Ok(KdaState {
            conv: [s.conv[0].copy()?, s.conv[1].copy()?, s.conv[2].copy()?],
            recurrent: s.recurrent.copy()?,
        })
    }

    // A batch-1 state after a prefill and a few decode steps.
    fn warm_state(dev: &Device, w: &KdaKernelWeights) -> Result<KdaState> {
        let lc = w.layout().conv_dim();
        let heads = w.layout().heads;
        let conv = || Tensor::zeros((1, lc, CONV_TAPS - 1), DType::F32, dev);
        let state = KdaState {
            conv: [conv()?, conv()?, conv()?],
            recurrent: Tensor::zeros((1, heads, HEAD_DIM, HEAD_DIM), DType::F32, dev)?,
        };
        let f_b_out = randn(dev, ROW_STD, &[PREFILL_TOKENS, lc], DType::F16)?;
        let g_b_out = randn(dev, ROW_STD, &[PREFILL_TOKENS, lc], DType::F16)?;
        let low_rank = KdaLowRank {
            f_b_out: &f_b_out,
            g_b_out: &g_b_out,
        };
        kda::prefill(
            w,
            &rows(dev, w, PREFILL_TOKENS)?,
            low_rank,
            &state,
            PREFILL_TOKENS,
        )?;
        for _ in 0..WARM_DECODES {
            kda::decode(w, &rows(dev, w, 1)?, &state)?;
        }
        Ok(state)
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        let flat = t.flatten_all()?;
        Ok(match t.dtype() {
            DType::F32 => flat
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect(),
            DType::F16 => flat
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(|x| x.to_bits() as u32)
                .collect(),
            other => candle_core::bail!("no bit view of {other:?}"),
        })
    }

    // On a mismatch, also reports the first few differing (head, row, column) of a [.., 128, 128] tensor.
    fn assert_same(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
        const SHOWN: usize = 6;
        let (x, y) = (bits(a)?, bits(b)?);
        assert_eq!(x.len(), y.len(), "{what}: sizes differ");
        let bad: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
        if bad.is_empty() {
            return Ok(());
        }
        let (fa, fb) = (
            a.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            b.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
        );
        let worst = bad
            .iter()
            .map(|&i| (fa[i] - fb[i]).abs() / fb[i].abs().max(f32::MIN_POSITIVE))
            .fold(0f32, f32::max);
        let rows: std::collections::BTreeSet<usize> = bad.iter().map(|&i| i / HEAD_DIM).collect();
        let cols: std::collections::BTreeSet<usize> = bad.iter().map(|&i| i % HEAD_DIM).collect();
        let shown: Vec<String> = bad
            .iter()
            .take(SHOWN)
            .map(|&i| {
                let (hd, r, c) = (
                    i / (HEAD_DIM * HEAD_DIM),
                    i / HEAD_DIM % HEAD_DIM,
                    i % HEAD_DIM,
                );
                format!("[{hd},{r},{c}] {:e} vs {:e}", fa[i], fb[i])
            })
            .collect();
        panic!(
            "{what}: {} of {} elements differ, worst rel {worst:.3e}, {} distinct rows, {} distinct columns: {}",
            bad.len(),
            x.len(),
            rows.len(),
            cols.len(),
            shown.join("; ")
        );
    }

    fn assert_same_state(a: &KdaState, b: &KdaState, what: &str) -> Result<()> {
        for (sec, name) in ["q", "k", "v"].iter().enumerate() {
            assert_same(&a.conv[sec], &b.conv[sec], &format!("{what} conv {name}"))?;
        }
        assert_same(&a.recurrent, &b.recurrent, &format!("{what} recurrent"))
    }

    fn rel_err(a: &Tensor, b: &Tensor) -> Result<f32> {
        let a = a.to_dtype(DType::F32)?;
        let b = b.to_dtype(DType::F32)?;
        let abs = (&a - &b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let scale = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        Ok(abs / scale.max(f32::MIN_POSITIVE))
    }

    // Sequential must be bit-equal to decode; fused records its drift (max abs error over the reference's max abs).
    struct Cmp {
        exact: bool,
        worst_out: f32,
        worst_state: f32,
        out_diffs: usize,
        out_elems: usize,
    }

    impl Cmp {
        fn new(mode: KdaVerifyMode) -> Self {
            Self {
                exact: mode == KdaVerifyMode::Sequential,
                worst_out: 0.0,
                worst_state: 0.0,
                out_diffs: 0,
                out_elems: 0,
            }
        }

        fn out(&mut self, a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
            if self.exact {
                return assert_same(a, b, what);
            }
            let (x, y) = (bits(a)?, bits(b)?);
            self.out_diffs += x.iter().zip(&y).filter(|(p, q)| p != q).count();
            self.out_elems += x.len();
            self.worst_out = self.worst_out.max(rel_err(a, b)?);
            Ok(())
        }

        fn state(&mut self, a: &KdaState, b: &KdaState, what: &str) -> Result<()> {
            if self.exact {
                return assert_same_state(a, b, what);
            }
            for sec in 0..a.conv.len() {
                assert_same(&a.conv[sec], &b.conv[sec], &format!("{what} conv {sec}"))?;
            }
            self.worst_state = self.worst_state.max(rel_err(&a.recurrent, &b.recurrent)?);
            Ok(())
        }

        fn finish(&self, what: &str) {
            if self.exact {
                println!("{what}: bit-equal to sequential decode");
                return;
            }
            println!(
                "{what}: drift from sequential decode: out max rel {:.3e} ({} of {} f16 values differ), recurrent max rel {:.3e}",
                self.worst_out, self.out_diffs, self.out_elems, self.worst_state
            );
            assert!(self.worst_out < FUSED_OUT_TOL && self.worst_state < FUSED_STATE_TOL);
        }
    }

    fn decode_rows(w: &KdaKernelWeights, proj: &Tensor, state: &KdaState) -> Result<Vec<Tensor>> {
        (0..proj.dim(0)?)
            .map(|r| kda::decode(w, &proj.narrow(0, r, 1)?, state))
            .collect()
    }

    #[test]
    fn glm5_kda_verify_bit_exact_vs_sequential_decode() -> Result<()> {
        let dev = device()?;
        for heads in HEADS {
            let w = weights(&dev, heads)?;
            let base = warm_state(&dev, &w)?;
            for mode in MODES {
                let mut cmp = Cmp::new(mode);
                for r in 1..=MAX_VERIFY_ROWS {
                    let proj = rows(&dev, &w, r)?;
                    let tail = rows(&dev, &w, TAIL_DECODES)?;
                    let reference = copy_state(&base)?;
                    let mut ref_outs = Vec::with_capacity(r);
                    let mut after = Vec::with_capacity(r);
                    for row in 0..r {
                        ref_outs.push(kda::decode(&w, &proj.narrow(0, row, 1)?, &reference)?);
                        after.push(copy_state(&reference)?);
                    }
                    for n in 1..=r {
                        let what = format!("heads={heads} {mode:?} R={r} n={n}");
                        let live = copy_state(&base)?;
                        let mut bufs = KdaVerifyBuffers::new(mode, &w, &dev)?;
                        let out = verify(&w, &proj, &live, &mut bufs)?;
                        for (row, expect) in ref_outs.iter().enumerate() {
                            cmp.out(
                                &out.narrow(0, row, 1)?,
                                expect,
                                &format!("{what} row {row}"),
                            )?;
                        }
                        commit(&live, &bufs, n)?;
                        cmp.state(&live, &after[n - 1], &what)?;
                        let cont = copy_state(&after[n - 1])?;
                        let a = decode_rows(&w, &tail, &live)?;
                        let b = decode_rows(&w, &tail, &cont)?;
                        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                            cmp.out(x, y, &format!("{what} tail {i}"))?;
                        }
                        cmp.state(&live, &cont, &format!("{what} after tail"))?;
                    }
                }
                cmp.finish(&format!(
                    "verify heads={heads} {mode:?} R=1..={MAX_VERIFY_ROWS}, every n, {TAIL_DECODES} tail decodes"
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_verify_random_rejection_matches_sequential() -> Result<()> {
        let dev = device()?;
        let mut rng = Rng(SEED);
        for heads in HEADS {
            let w = weights(&dev, heads)?;
            let base = warm_state(&dev, &w)?;
            for mode in MODES {
                let live = copy_state(&base)?;
                let reference = copy_state(&base)?;
                let mut bufs = KdaVerifyBuffers::new(mode, &w, &dev)?;
                let mut cmp = Cmp::new(mode);
                let mut accepted_total = 0;
                for round in 0..RANDOM_ROUNDS {
                    let r = 2 + rng.below(MAX_VERIFY_ROWS - 1);
                    let n = 1 + rng.below(r);
                    let what = format!("heads={heads} {mode:?} round {round} R={r} n={n}");
                    let proj = rows(&dev, &w, r)?;
                    let out = verify(&w, &proj, &live, &mut bufs)?;
                    let expect = decode_rows(&w, &proj.narrow(0, 0, n)?, &reference)?;
                    for (row, e) in expect.iter().enumerate() {
                        cmp.out(&out.narrow(0, row, 1)?, e, &format!("{what} row {row}"))?;
                    }
                    if mode == KdaVerifyMode::Fused && round % 2 == 1 {
                        let cell = Tensor::new(&[n as i32], &dev)?;
                        commit_device(&live, &bufs, &cell)?;
                    } else {
                        commit(&live, &bufs, n)?;
                    }
                    cmp.state(&live, &reference, &what)?;
                    if round % DECODE_EVERY == 0 {
                        let x = rows(&dev, &w, 1)?;
                        cmp.out(
                            &kda::decode(&w, &x, &live)?,
                            &kda::decode(&w, &x, &reference)?,
                            &format!("{what} interleaved decode"),
                        )?;
                    }
                    accepted_total += n;
                }
                cmp.finish(&format!(
                    "verify random rejection heads={heads} {mode:?}: {RANDOM_ROUNDS} rounds, {accepted_total} accepted rows"
                ));
            }
        }
        Ok(())
    }

    fn pinned_rows(w: &KdaKernelWeights, proj: &Tensor, state: &KdaState) -> Result<Vec<Tensor>> {
        (0..proj.dim(0)?)
            .map(|r| pinned::step(w, &proj.narrow(0, r, 1)?, state))
            .collect()
    }

    // The pinned step stays within the fused tolerances of the legacy decode kernel; its batched rows are bit-equal to
    // single-row steps; both verify modes on it are bit-equal to sequential pinned steps for every accepted length.
    #[test]
    fn glm5_kda_pinned_rows_bit_exact() -> Result<()> {
        let dev = device()?;
        for heads in HEADS {
            let w = weights(&dev, heads)?;
            let base = warm_state(&dev, &w)?;

            let x = rows(&dev, &w, 1)?;
            let (legacy_state, pinned_state) = (copy_state(&base)?, copy_state(&base)?);
            let legacy = kda::decode(&w, &x, &legacy_state)?;
            let exact = pinned::step(&w, &x, &pinned_state)?;
            let out_err = rel_err(&exact, &legacy)?;
            let state_err = rel_err(&pinned_state.recurrent, &legacy_state.recurrent)?;
            println!(
                "pinned step heads={heads} vs legacy decode: out max rel {out_err:.3e}, recurrent max rel {state_err:.3e}"
            );
            assert!(out_err < FUSED_OUT_TOL && state_err < FUSED_STATE_TOL);
            for sec in 0..legacy_state.conv.len() {
                assert_same(
                    &pinned_state.conv[sec],
                    &legacy_state.conv[sec],
                    &format!("heads={heads} pinned vs legacy conv {sec}"),
                )?;
            }

            for batch in PINNED_BATCHES {
                let stacked = |t: &Tensor| Tensor::cat(&vec![t; batch], 0)?.contiguous();
                let many = KdaState {
                    conv: [
                        stacked(&base.conv[0])?,
                        stacked(&base.conv[1])?,
                        stacked(&base.conv[2])?,
                    ],
                    recurrent: stacked(&base.recurrent)?,
                };
                let singles = (0..batch)
                    .map(|_| copy_state(&base))
                    .collect::<Result<Vec<_>>>()?;
                for step in 0..PINNED_BATCH_STEPS {
                    let proj = rows(&dev, &w, batch)?;
                    let got = pinned::step(&w, &proj, &many)?;
                    for (r, single) in singles.iter().enumerate() {
                        let what =
                            format!("heads={heads} pinned batch {batch} step {step} row {r}");
                        let want = pinned::step(&w, &proj.narrow(0, r, 1)?, single)?;
                        assert_same(&got.narrow(0, r, 1)?, &want, &what)?;
                        assert_same(
                            &many.recurrent.narrow(0, r, 1)?,
                            &single.recurrent,
                            &format!("{what} recurrent"),
                        )?;
                        for sec in 0..single.conv.len() {
                            assert_same(
                                &many.conv[sec].narrow(0, r, 1)?,
                                &single.conv[sec],
                                &format!("{what} conv {sec}"),
                            )?;
                        }
                    }
                }
            }

            for mode in MODES {
                for r in 1..=MAX_VERIFY_ROWS {
                    let proj = rows(&dev, &w, r)?;
                    let tail = rows(&dev, &w, TAIL_DECODES)?;
                    let reference = copy_state(&base)?;
                    let mut ref_outs = Vec::with_capacity(r);
                    let mut after = Vec::with_capacity(r);
                    for row in 0..r {
                        ref_outs.push(pinned::step(&w, &proj.narrow(0, row, 1)?, &reference)?);
                        after.push(copy_state(&reference)?);
                    }
                    for n in 1..=r {
                        let what = format!("heads={heads} pinned {mode:?} R={r} n={n}");
                        let live = copy_state(&base)?;
                        let mut bufs =
                            KdaVerifyBuffers::new(mode, &w, &dev)?.with_step(KdaStep::Pinned);
                        let out = verify(&w, &proj, &live, &mut bufs)?;
                        for (row, expect) in ref_outs.iter().enumerate() {
                            assert_same(
                                &out.narrow(0, row, 1)?,
                                expect,
                                &format!("{what} row {row}"),
                            )?;
                        }
                        if mode == KdaVerifyMode::Fused && n % 2 == 0 {
                            let cell = Tensor::new(&[n as i32], &dev)?;
                            commit_device(&live, &bufs, &cell)?;
                        } else {
                            commit(&live, &bufs, n)?;
                        }
                        assert_same_state(&live, &after[n - 1], &what)?;
                        let cont = copy_state(&after[n - 1])?;
                        let a = pinned_rows(&w, &tail, &live)?;
                        let b = pinned_rows(&w, &tail, &cont)?;
                        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                            assert_same(x, y, &format!("{what} tail {i}"))?;
                        }
                        assert_same_state(&live, &cont, &format!("{what} after tail"))?;
                    }
                }
                println!(
                    "pinned verify heads={heads} {mode:?} R=1..={MAX_VERIFY_ROWS}, every n: bit-equal to sequential pinned steps"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_kda_verify_graph_replay_matches_eager() -> Result<()> {
        let dev = device()?;
        let cuda = dev.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let mut rng = Rng(SEED ^ 1);
        for heads in HEADS {
            let w = weights(&dev, heads)?;
            let base = warm_state(&dev, &w)?;
            for mode in MODES {
                for r in [4usize, MAX_VERIFY_ROWS] {
                    let graph_state = copy_state(&base)?;
                    let eager_state = copy_state(&base)?;
                    let mut graph_bufs = KdaVerifyBuffers::new(mode, &w, &dev)?;
                    let mut eager_bufs = KdaVerifyBuffers::new(mode, &w, &dev)?;
                    let input = rows(&dev, &w, r)?;
                    {
                        let scratch = copy_state(&base)?;
                        let mut b = KdaVerifyBuffers::new(mode, &w, &dev)?;
                        verify(&w, &input, &scratch, &mut b)?;
                    }
                    dev.synchronize()?;
                    let pool = prepare_cuda_graph_memory_pool(&stream)?;
                    let restore = disable_event_tracking_for_capture(&stream);
                    stream
                        .begin_capture(
                            candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                        )
                        .map_err(candle_core::Error::wrap)?;
                    let captured = verify(&w, &input, &graph_state, &mut graph_bufs);
                    let handle = if captured.is_ok() {
                        CudaGraphHandle::end_capture(&stream)
                    } else {
                        end_cuda_capture_discard(&stream);
                        Ok(None)
                    };
                    restore_event_tracking_after_capture(&stream, restore);
                    let graph_out = captured?;
                    let handle = handle?.expect("the verify capture produced no graph");
                    handle.upload()?;
                    for round in 0..GRAPH_ROUNDS {
                        let fresh = rows(&dev, &w, r)?;
                        super::copy_bytes(
                            crate::cuda::qwen4_exp::dev_ptr(&input)?,
                            crate::cuda::qwen4_exp::dev_ptr(&fresh)?,
                            fresh.elem_count() * DType::F16.size_in_bytes(),
                            stream.cu_stream(),
                        )?;
                        handle.launch()?;
                        let eager = verify(&w, &fresh, &eager_state, &mut eager_bufs)?;
                        let what = format!("graph heads={heads} {mode:?} R={r} round {round}");
                        assert_same(&graph_out, &eager, &what)?;
                        let n = 1 + rng.below(r);
                        commit(&graph_state, &graph_bufs, n)?;
                        commit(&eager_state, &eager_bufs, n)?;
                        assert_same_state(&graph_state, &eager_state, &what)?;
                    }
                    drop(handle);
                    drop(pool);
                    println!("verify graph heads={heads} {mode:?} R={r}: {GRAPH_ROUNDS} replays bit-equal to eager");
                }
            }
        }
        Ok(())
    }
}
