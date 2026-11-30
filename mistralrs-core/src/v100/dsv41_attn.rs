//! DeepSeek-V4.1 sparse MQA attention on SM70 (16 local q heads over one D512 kv vector per entry, window plus gathered
//! compressed entries, per-head sink, inverse RoPE on the output); see `src/cuda/v100/dsv41_attn.cu`.

use core::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};

use super::dsv41_idx::PACKED_KV_DIM;

pub(crate) const HEADS: usize = 16;
pub(crate) const HALF_HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 512;
pub(crate) const ROPE_DIM: usize = 64;
pub(crate) const WINDOW: usize = 128;
pub(crate) const TOPK: usize = 512;
pub(crate) const DCP4_PEERS: usize = 4;
const ROW_FIELDS: usize = 4;
const F32_BYTES: usize = size_of::<f32>();
const VEC_ALIGN_BYTES: u64 = 16;
const WMMA_ALIGN_BYTES: u64 = 32;
pub(crate) const PARAMS_BYTES: usize = 104;
const PAIRFAST_ENV: &str = "DSV41_ATTN_PAIRFAST";
const DCP_RECORD_BYTES: usize = 32;
#[cfg(unix)]
const DCP_PAGE_BYTES: usize = 4096;

fn pairfast_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(PAIRFAST_ENV)
            .ok()
            .map(|v| {
                let t = v.trim();
                !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
            })
            .unwrap_or(true)
    })
}

mod ffi {
    #[repr(C)]
    pub(super) struct Params {
        pub q: u64,
        pub kv_new: u64,
        pub ring: u64,
        pub comp: u64,
        pub topk: u64,
        pub meta: u64,
        pub sink: u64,
        pub cos_sin: u64,
        pub out: u64,
        pub part_acc: u64,
        pub part_ml: u64,
        pub rows: i32,
        pub comp_cap: i32,
        pub rope_q: i32,
        pub fp8_out: i32,
    }

    #[repr(C)]
    pub(super) struct Dcp4P2pParams {
        pub q_local: u64,
        pub p2p_q: [u64; 4],
        pub p2p_out: [u64; 4],
        pub kv_new: u64,
        pub ring: u64,
        pub comp: u64,
        pub topk: u64,
        pub meta: u64,
        pub sinks_all: u64,
        pub cos_sin: u64,
        pub out_local: u64,
        pub rows: i32,
        pub comp_cap: i32,
        pub island_rank: i32,
        pub packed: i32,
        pub rope_q: i32,
        pub fp8_out: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_dsv41_attn_decode(params: *const Params, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill(params: *const Params, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_decode_fp4(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_fp4(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_decode_h8(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_h8(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_decode_fp4_h8(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_fp4_h8(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_pairfast(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_pairfast_fp4(
            params: *const Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prefill_dcp(
            params: *const Params,
            dcp_lse: *mut f32,
            include_window_sink: i32,
            packed: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_decode_dcp(
            params: *const Params,
            dcp_lse: *mut f32,
            include_window_sink: i32,
            packed: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_bridge_bytes() -> usize;
        pub(super) fn mistralrs_v100_dsv41_dcp_max_rows() -> usize;
        pub(super) fn mistralrs_v100_dsv41_dcp_scratch_alloc(
            out_dev: *mut *mut super::c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_scratch_free(dev: *mut super::c_void) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_host_alloc(
            bytes: usize,
            mapped: i32,
            out_host: *mut *mut super::c_void,
            out_dev: *mut *mut super::c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_host_free(host: *mut super::c_void) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_host_register_mapped(
            host_ptr: *mut super::c_void,
            bytes: usize,
            out_dev: *mut *mut super::c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_host_unregister(host_ptr: *mut super::c_void)
            -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp2_lse_merge_local(
            v_local: *const super::c_void,
            lse_local: *const f32,
            v_remote: *const super::c_void,
            lse_remote: *const f32,
            v_out: *mut super::c_void,
            rows: i32,
            heads: i32,
            island: i32,
            fp8_out: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp2_lse_merge_bridge(
            v_local: *const super::c_void,
            lse_local: *const f32,
            v_out: *mut super::c_void,
            bridge_dev: *mut super::c_void,
            scratch_dev: *mut super::c_void,
            rows: i32,
            heads: i32,
            island: i32,
            fp8_out: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp2_dma_exchange(
            shm_bridge: *mut super::c_void,
            tx_host: *mut super::c_void,
            rx_host: *mut super::c_void,
            v_local_dev: *const super::c_void,
            lse_local_dev: *const f32,
            v_remote_dev: *mut super::c_void,
            lse_remote_dev: *mut f32,
            host_seq: *mut u32,
            rows: i32,
            heads: i32,
            island: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_check_island_p2p_clique(island_base: i32) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_prep_dcp(
            params: *const Dcp4P2pParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_mqa16_p2p(
            params: *const Dcp4P2pParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp_p2p_combine(
            params: *const Dcp4P2pParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_workspace_bytes(
            rows: i32,
            has_topk: i32,
            acc_bytes: *mut i64,
            ml_bytes: *mut i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_attn_supported(
            heads: i32,
            head_dim: i32,
            topk_width: i32,
        ) -> i32;
    }
}

/// Per-row facts the kernels read on the device; the layout is the C `Dsv41AttnRow`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttnRow {
    /// Absolute token position; negative marks a padding row that writes zeros.
    pub pos: i32,
    /// Live window entries including the row's own token, at most `WINDOW`.
    pub win_len: i32,
    /// Sequence slot into the ring and compressed pools.
    pub slot: i32,
    /// Rows of the same run before this one; window ages up to `chain` come from `kv_new`.
    pub chain: i32,
}

impl AttnRow {
    pub(crate) const PADDING: AttnRow = AttnRow {
        pos: -1,
        win_len: 0,
        slot: 0,
        chain: 0,
    };
}

/// Rows of one sequence run `first_pos .. first_pos + rows` with `ring_valid` window entries already in the ring.
pub(crate) fn run_rows(
    slot: usize,
    first_pos: usize,
    rows: usize,
    ring_valid: usize,
) -> Vec<AttnRow> {
    (0..rows)
        .map(|j| AttnRow {
            pos: (first_pos + j) as i32,
            win_len: (ring_valid + j + 1).min(first_pos + j + 1).min(WINDOW) as i32,
            slot: slot as i32,
            chain: j as i32,
        })
        .collect()
}

/// The `[rows, 4]` i32 tensor the kernels take as `meta`.
pub(crate) fn meta_tensor(rows: &[AttnRow], device: &Device) -> Result<Tensor> {
    let flat = rows
        .iter()
        .flat_map(|r| [r.pos, r.win_len, r.slot, r.chain])
        .collect::<Vec<_>>();
    Tensor::from_vec(flat, (rows.len(), ROW_FIELDS), device)
}

/// FP32 partial state of the decode kernels, sized once for the largest row count (graph safe: nothing allocates per call).
pub(crate) struct AttnWorkspace {
    acc: Tensor,
    ml: Tensor,
    max_rows: usize,
}

impl AttnWorkspace {
    pub(crate) fn new(device: &Device, max_rows: usize) -> Result<Self> {
        let (mut acc_bytes, mut ml_bytes) = (0i64, 0i64);
        let status = unsafe {
            ffi::mistralrs_v100_dsv41_attn_workspace_bytes(
                max_rows as i32,
                1,
                &mut acc_bytes,
                &mut ml_bytes,
            )
        };
        if status != 0 {
            candle_core::bail!("dsv41 attention workspace for {max_rows} rows failed: {status}");
        }
        Ok(Self {
            acc: Tensor::zeros(acc_bytes as usize / F32_BYTES, DType::F32, device)?,
            ml: Tensor::zeros(ml_bytes as usize / F32_BYTES, DType::F32, device)?,
            max_rows,
        })
    }
}

/// Finish steps the decode kernels fold into their own load and store paths; each one gives the bits of the standalone kernel
/// (`head_finish`, `fp8_roundtrip`) it replaces. Prefill ignores them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodeFold {
    /// `q` is the raw projection: the kernel rotates the last 64 channels of every head itself.
    pub rotate_q: bool,
    /// The output goes through the FP8 round trip before it is stored.
    pub fp8_out: bool,
}

pub(crate) struct AttnArgs<'a> {
    /// f16 `[rows, 16, 512]`, RoPE applied unless `fold.rotate_q`.
    pub q: &'a Tensor,
    /// f16 `[rows, 512]`, each row's own window kv.
    pub kv_new: &'a Tensor,
    /// f16 `[slots, 128, 512]`; the kernels append `kv_new` after reading it. `None` skips the append.
    pub ring: Option<&'a Tensor>,
    /// Compressed KV pool, F16 `[slots, cap, 512]` or packed FP4 U8 `[slots, cap, 288]`.
    pub comp: Option<&'a Tensor>,
    /// i32 `[rows, 512]` ascending entry numbers, negative for unreachable.
    pub topk: Option<&'a Tensor>,
    /// i32 `[rows, 4]`, see [`AttnRow`].
    pub meta: &'a Tensor,
    /// f32 `[16]`.
    pub sink: &'a Tensor,
    /// f32 `[max_pos, 64]`: cos in `0..32`, sin in `32..64`.
    pub cos_sin: &'a Tensor,
    pub fold: DecodeFold,
}

fn dev_ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("dsv41 attention expects CUDA tensors");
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
        other => candle_core::bail!("dsv41 attention has no pointer for {other:?}"),
    })
}

fn opt_ptr(t: Option<&Tensor>) -> Result<u64> {
    t.map_or(Ok(0), dev_ptr)
}

fn expect(what: &str, t: &Tensor, dtype: DType, dims: &[usize]) -> Result<()> {
    if t.dtype() != dtype || t.dims() != dims || !t.is_contiguous() {
        candle_core::bail!(
            "dsv41 attention {what}: expected contiguous {dtype:?} {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

fn expect_pool(what: &str, t: &Tensor, inner: &[usize]) -> Result<usize> {
    let dims = t.dims();
    if t.dtype() != DType::F16
        || !t.is_contiguous()
        || dims.len() != inner.len() + 1
        || dims[1..] != *inner
    {
        candle_core::bail!(
            "dsv41 attention {what}: expected contiguous F16 [slots, {inner:?}], got {:?} {dims:?}",
            t.dtype()
        );
    }
    Ok(dims[0])
}

fn expect_aligned(what: &str, ptr: u64, align: u64) -> Result<()> {
    if ptr == 0 || !ptr.is_multiple_of(align) {
        candle_core::bail!("dsv41 attention {what} must be {align}-byte aligned");
    }
    Ok(())
}

struct Checked {
    rows: usize,
    heads: usize,
    comp_cap: usize,
    packed: bool,
}

fn validate(args: &AttnArgs<'_>, out: &Tensor) -> Result<Checked> {
    let rows = args.q.dim(0)?;
    let heads = args.q.dim(1)?;
    let supported = unsafe {
        ffi::mistralrs_v100_dsv41_attn_supported(
            heads as i32,
            HEAD_DIM as i32,
            if args.topk.is_some() { TOPK as i32 } else { 0 },
        )
    };
    if supported == 0 {
        candle_core::bail!("dsv41 attention kernels do not support this shape");
    }
    if rows == 0 || !args.q.device().is_cuda() {
        candle_core::bail!("dsv41 attention needs at least one row on a CUDA device");
    }
    expect("q", args.q, DType::F16, &[rows, heads, HEAD_DIM])?;
    expect("kv_new", args.kv_new, DType::F16, &[rows, HEAD_DIM])?;
    expect("meta", args.meta, DType::I32, &[rows, ROW_FIELDS])?;
    expect("sink", args.sink, DType::F32, &[heads])?;
    expect("out", out, DType::F16, &[rows, heads, HEAD_DIM])?;
    let table = args.cos_sin.dims();
    if args.cos_sin.dtype() != DType::F32
        || !args.cos_sin.is_contiguous()
        || table.len() != 2
        || table[1] != ROPE_DIM
    {
        candle_core::bail!(
            "dsv41 attention cos_sin: expected contiguous F32 [max_pos, {ROPE_DIM}]"
        );
    }
    if let Some(ring) = args.ring {
        expect_pool("ring", ring, &[WINDOW, HEAD_DIM])?;
    }
    let (comp_cap, packed) = match (args.comp, args.topk) {
        (Some(comp), Some(topk)) => {
            expect("topk", topk, DType::I32, &[rows, TOPK])?;
            let (slots, cap, _) = comp.dims3()?;
            let packed = comp.dtype() == DType::U8;
            let (dtype, width) = if packed {
                (DType::U8, PACKED_KV_DIM)
            } else {
                (DType::F16, HEAD_DIM)
            };
            expect("comp", comp, dtype, &[slots, cap, width])?;
            (cap, packed)
        }
        (None, None) => (0, false),
        _ => candle_core::bail!("dsv41 attention takes comp and topk together or neither"),
    };
    let device = args.q.device();
    let mut all = vec![args.kv_new, args.meta, args.sink, args.cos_sin, out];
    all.extend(args.ring);
    all.extend(args.comp);
    all.extend(args.topk);
    if all.iter().any(|t| !t.device().same_device(device)) {
        candle_core::bail!("dsv41 attention tensors must share one device");
    }
    expect_aligned("q", dev_ptr(args.q)?, WMMA_ALIGN_BYTES)?;
    expect_aligned("out", dev_ptr(out)?, VEC_ALIGN_BYTES)?;
    expect_aligned("kv_new", dev_ptr(args.kv_new)?, VEC_ALIGN_BYTES)?;
    expect_aligned("meta", dev_ptr(args.meta)?, VEC_ALIGN_BYTES)?;
    for pool in args.ring.into_iter().chain(args.comp).chain(args.topk) {
        expect_aligned("kv pool or topk", dev_ptr(pool)?, VEC_ALIGN_BYTES)?;
    }
    Ok(Checked {
        rows,
        heads,
        comp_cap,
        packed,
    })
}

fn launch(
    args: &AttnArgs<'_>,
    ws: Option<&AttnWorkspace>,
    out: &Tensor,
    checked: &Checked,
    kernel: unsafe extern "C" fn(*const ffi::Params, i64) -> i32,
) -> Result<()> {
    let ws_ptrs = match ws {
        Some(ws) => {
            expect_aligned("workspace", dev_ptr(&ws.acc)?, WMMA_ALIGN_BYTES)?;
            (dev_ptr(&ws.acc)?, dev_ptr(&ws.ml)?)
        }
        None => (0, 0),
    };
    let params = ffi::Params {
        q: dev_ptr(args.q)?,
        kv_new: dev_ptr(args.kv_new)?,
        ring: opt_ptr(args.ring)?,
        comp: opt_ptr(args.comp)?,
        topk: opt_ptr(args.topk)?,
        meta: dev_ptr(args.meta)?,
        sink: dev_ptr(args.sink)?,
        cos_sin: dev_ptr(args.cos_sin)?,
        out: dev_ptr(out)?,
        part_acc: ws_ptrs.0,
        part_ml: ws_ptrs.1,
        rows: i32::try_from(checked.rows).map_err(candle_core::Error::wrap)?,
        comp_cap: i32::try_from(checked.comp_cap).map_err(candle_core::Error::wrap)?,
        rope_q: i32::from(args.fold.rotate_q),
        fp8_out: i32::from(args.fold.fp8_out),
    };
    let stream = args.q.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe { kernel(&params, stream) };
    if status != 0 {
        candle_core::bail!("dsv41 attention failed with status {status}");
    }
    Ok(())
}

/// Decode (and verification batches): one partial per 16-entry block, merged in a fixed order. Writes into `out`.
pub(crate) fn decode(args: &AttnArgs<'_>, ws: &AttnWorkspace, out: &Tensor) -> Result<()> {
    let checked = validate(args, out)?;
    if checked.rows > ws.max_rows {
        candle_core::bail!(
            "dsv41 attention decode got {} rows for a workspace of {}",
            checked.rows,
            ws.max_rows
        );
    }
    let kernel = match (checked.heads == HALF_HEADS, checked.packed) {
        (false, true) => ffi::mistralrs_v100_dsv41_attn_decode_fp4,
        (false, false) => ffi::mistralrs_v100_dsv41_attn_decode,
        (true, true) => ffi::mistralrs_v100_dsv41_attn_decode_fp4_h8,
        (true, false) => ffi::mistralrs_v100_dsv41_attn_decode_h8,
    };
    launch(args, Some(ws), out, &checked, kernel)
}

/// One prompt chunk: every row runs its whole entry list in one CTA (or PairFast for FP4 multi-row), then the last 128 rows land in the ring.
pub(crate) fn prefill(args: &AttnArgs<'_>, out: &Tensor) -> Result<()> {
    let checked = validate(args, out)?;
    let use_pairfast =
        checked.heads == HEADS && checked.packed && checked.rows >= 2 && pairfast_enabled();
    let kernel = match (checked.heads == HALF_HEADS, checked.packed, use_pairfast) {
        (false, true, true) => ffi::mistralrs_v100_dsv41_attn_prefill_pairfast_fp4,
        (false, false, true) => ffi::mistralrs_v100_dsv41_attn_prefill_pairfast,
        (false, true, false) => ffi::mistralrs_v100_dsv41_attn_prefill_fp4,
        (false, false, false) => ffi::mistralrs_v100_dsv41_attn_prefill,
        (true, true, _) => ffi::mistralrs_v100_dsv41_attn_prefill_fp4_h8,
        (true, false, _) => ffi::mistralrs_v100_dsv41_attn_prefill_h8,
    };
    launch(args, None, out, &checked, kernel)
}

pub(crate) fn prefill_pairfast(args: &AttnArgs<'_>, out: &Tensor) -> Result<()> {
    let checked = validate(args, out)?;
    if checked.heads != HEADS {
        candle_core::bail!("dsv41 attention PairFast requires {HEADS} heads");
    }
    let kernel = if checked.packed {
        ffi::mistralrs_v100_dsv41_attn_prefill_pairfast_fp4
    } else {
        ffi::mistralrs_v100_dsv41_attn_prefill_pairfast
    };
    launch(args, None, out, &checked, kernel)
}

fn build_params(
    args: &AttnArgs<'_>,
    ws: Option<&AttnWorkspace>,
    out: &Tensor,
    checked: &Checked,
) -> Result<ffi::Params> {
    let ws_ptrs = match ws {
        Some(ws) => {
            expect_aligned("workspace", dev_ptr(&ws.acc)?, WMMA_ALIGN_BYTES)?;
            (dev_ptr(&ws.acc)?, dev_ptr(&ws.ml)?)
        }
        None => (0, 0),
    };
    Ok(ffi::Params {
        q: dev_ptr(args.q)?,
        kv_new: dev_ptr(args.kv_new)?,
        ring: opt_ptr(args.ring)?,
        comp: opt_ptr(args.comp)?,
        topk: opt_ptr(args.topk)?,
        meta: dev_ptr(args.meta)?,
        sink: dev_ptr(args.sink)?,
        cos_sin: dev_ptr(args.cos_sin)?,
        out: dev_ptr(out)?,
        part_acc: ws_ptrs.0,
        part_ml: ws_ptrs.1,
        rows: i32::try_from(checked.rows).map_err(candle_core::Error::wrap)?,
        comp_cap: i32::try_from(checked.comp_cap).map_err(candle_core::Error::wrap)?,
        rope_q: i32::from(args.fold.rotate_q),
        fp8_out: i32::from(args.fold.fp8_out),
    })
}

pub(crate) fn prefill_dcp(
    args: &AttnArgs<'_>,
    out: &Tensor,
    dcp_lse: &Tensor,
    include_window_sink: bool,
) -> Result<()> {
    let checked = validate(args, out)?;
    if checked.heads != HEADS {
        candle_core::bail!("dsv41 attention prefill_dcp requires {HEADS} heads");
    }
    expect("dcp_lse", dcp_lse, DType::F32, &[checked.rows, HEADS, 2])?;
    let params = build_params(args, None, out, &checked)?;
    let stream = args.q.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_attn_prefill_dcp(
            &params,
            dev_ptr(dcp_lse)? as *mut f32,
            i32::from(include_window_sink),
            i32::from(checked.packed),
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("dsv41 attention prefill_dcp failed with status {status}");
    }
    Ok(())
}

pub(crate) fn decode_dcp(
    args: &AttnArgs<'_>,
    ws: &AttnWorkspace,
    out: &Tensor,
    dcp_lse: &Tensor,
    include_window_sink: bool,
) -> Result<()> {
    let checked = validate(args, out)?;
    if checked.heads != HEADS {
        candle_core::bail!("dsv41 attention decode_dcp requires {HEADS} heads");
    }
    if checked.rows > ws.max_rows {
        candle_core::bail!(
            "dsv41 attention decode_dcp got {} rows for workspace of {}",
            checked.rows,
            ws.max_rows
        );
    }
    expect("dcp_lse", dcp_lse, DType::F32, &[checked.rows, HEADS, 2])?;
    let params = build_params(args, Some(ws), out, &checked)?;
    let stream = args.q.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_attn_decode_dcp(
            &params,
            dev_ptr(dcp_lse)? as *mut f32,
            i32::from(include_window_sink),
            i32::from(checked.packed),
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("dsv41 attention decode_dcp failed with status {status}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dcp2_lse_merge_local(
    v_local: &Tensor,
    lse_local: &Tensor,
    v_remote: &Tensor,
    lse_remote: &Tensor,
    out: &Tensor,
    island: usize,
    fp8_out: bool,
) -> Result<()> {
    let (rows, heads, dim) = v_local.dims3()?;
    if dim != HEAD_DIM || heads == 0 || heads > HEADS {
        candle_core::bail!(
            "dsv41 dcp2_lse_merge_local invalid shape {:?}",
            v_local.dims()
        );
    }
    expect("v_local", v_local, DType::F16, &[rows, heads, HEAD_DIM])?;
    expect("lse_local", lse_local, DType::F32, &[rows, heads, 2])?;
    expect("v_remote", v_remote, DType::F16, &[rows, heads, HEAD_DIM])?;
    expect("lse_remote", lse_remote, DType::F32, &[rows, heads, 2])?;
    expect("out", out, DType::F16, &[rows, heads, HEAD_DIM])?;
    let stream = v_local.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_dcp2_lse_merge_local(
            dev_ptr(v_local)? as *const c_void,
            dev_ptr(lse_local)? as *const f32,
            dev_ptr(v_remote)? as *const c_void,
            dev_ptr(lse_remote)? as *const f32,
            dev_ptr(out)? as *mut c_void,
            rows as i32,
            heads as i32,
            island as i32,
            i32::from(fp8_out),
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("dsv41 dcp2_lse_merge_local failed with status {status}");
    }
    Ok(())
}

pub(crate) fn check_island_p2p_clique(island_base: usize) -> bool {
    unsafe { ffi::mistralrs_v100_dsv41_check_island_p2p_clique(island_base as i32) != 0 }
}

pub(crate) struct Dcp4P2pArgs<'a> {
    pub q_local: &'a Tensor,
    pub p2p_q: [u64; DCP4_PEERS],
    pub p2p_out: [u64; DCP4_PEERS],
    pub kv_new: &'a Tensor,
    pub ring: Option<&'a Tensor>,
    pub comp: Option<&'a Tensor>,
    pub topk: Option<&'a Tensor>,
    pub meta: &'a Tensor,
    pub sinks_all: &'a Tensor,
    pub cos_sin: &'a Tensor,
    pub out_local: &'a Tensor,
    pub island_rank: usize,
    pub rotate_q: bool,
    pub fp8_out: bool,
}

fn build_dcp4_params(a: &Dcp4P2pArgs<'_>) -> Result<ffi::Dcp4P2pParams> {
    let rows = a.q_local.dim(0)?;
    let (comp_cap, packed) = match (a.comp, a.topk) {
        (Some(c), Some(_)) => (c.dim(1)?, c.dtype() == DType::U8),
        _ => (0, false),
    };
    Ok(ffi::Dcp4P2pParams {
        q_local: dev_ptr(a.q_local)?,
        p2p_q: a.p2p_q,
        p2p_out: a.p2p_out,
        kv_new: dev_ptr(a.kv_new)?,
        ring: opt_ptr(a.ring)?,
        comp: opt_ptr(a.comp)?,
        topk: opt_ptr(a.topk)?,
        meta: dev_ptr(a.meta)?,
        sinks_all: dev_ptr(a.sinks_all)?,
        cos_sin: dev_ptr(a.cos_sin)?,
        out_local: dev_ptr(a.out_local)?,
        rows: i32::try_from(rows).map_err(candle_core::Error::wrap)?,
        comp_cap: i32::try_from(comp_cap).map_err(candle_core::Error::wrap)?,
        island_rank: a.island_rank as i32,
        packed: i32::from(packed),
        rope_q: i32::from(a.rotate_q),
        fp8_out: i32::from(a.fp8_out),
    })
}

pub(crate) fn dcp4_attn_prep(args: &Dcp4P2pArgs<'_>) -> Result<()> {
    let params = build_dcp4_params(args)?;
    let stream = args
        .q_local
        .device()
        .as_cuda_device()?
        .cuda_stream()
        .cu_stream() as i64;
    let status = unsafe { ffi::mistralrs_v100_dsv41_attn_prep_dcp(&params, stream) };
    if status != 0 {
        candle_core::bail!("dsv41 dcp4_attn_prep failed with status {status}");
    }
    Ok(())
}

pub(crate) fn dcp4_mqa16_p2p(args: &Dcp4P2pArgs<'_>) -> Result<()> {
    let params = build_dcp4_params(args)?;
    let stream = args
        .q_local
        .device()
        .as_cuda_device()?
        .cuda_stream()
        .cu_stream() as i64;
    let status = unsafe { ffi::mistralrs_v100_dsv41_dcp_mqa16_p2p(&params, stream) };
    if status != 0 {
        candle_core::bail!("dsv41 dcp4_mqa16_p2p failed with status {status}");
    }
    Ok(())
}

pub(crate) fn dcp4_p2p_combine(args: &Dcp4P2pArgs<'_>) -> Result<()> {
    let params = build_dcp4_params(args)?;
    let stream = args
        .q_local
        .device()
        .as_cuda_device()?
        .cuda_stream()
        .cu_stream() as i64;
    let status = unsafe { ffi::mistralrs_v100_dsv41_dcp_p2p_combine(&params, stream) };
    if status != 0 {
        candle_core::bail!("dsv41 dcp4_p2p_combine failed with status {status}");
    }
    Ok(())
}

#[cfg(unix)]
struct ShmBridgeGuard {
    ptr: *mut c_void,
    bytes: usize,
    registered: bool,
}

#[cfg(unix)]
impl Drop for ShmBridgeGuard {
    fn drop(&mut self) {
        if self.registered {
            unsafe {
                let _ = ffi::mistralrs_v100_dsv41_dcp_host_unregister(self.ptr);
            }
        }
        unsafe {
            let _ = libc::munmap(self.ptr, self.bytes);
        }
    }
}

struct PinnedHostGuard {
    ptr: *mut c_void,
}

impl Drop for PinnedHostGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::mistralrs_v100_dsv41_dcp_host_free(self.ptr);
        }
    }
}

struct DeviceScratchGuard {
    ptr: *mut c_void,
}

impl Drop for DeviceScratchGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::mistralrs_v100_dsv41_dcp_scratch_free(self.ptr);
        }
    }
}

enum Dsv41DcpTransport {
    MappedBridge {
        #[cfg(unix)]
        _shm: ShmBridgeGuard,
        bridge_dev: *mut c_void,
        scratch: DeviceScratchGuard,
    },
    DmaCallback {
        #[cfg(unix)]
        shm: ShmBridgeGuard,
        tx_host: PinnedHostGuard,
        rx_host: PinnedHostGuard,
        v_remote: Tensor,
        lse_remote: Tensor,
        host_seq: Box<u32>,
    },
}

unsafe impl Send for Dsv41DcpTransport {}
unsafe impl Sync for Dsv41DcpTransport {}

/// Strict-IOMMU-safe cross-island `(r, r ^ 4)` exchange for DeepSeek-V4.1 DCP=2 LSE merge and Top-512 merge.
pub(crate) struct Dsv41DcpPairComm {
    island: usize,
    max_rows: usize,
    transport: Mutex<Dsv41DcpTransport>,
    #[cfg(unix)]
    topk_shm: Option<ShmBridgeGuard>,
    #[cfg(unix)]
    topk_seq: Mutex<u32>,
}

#[cfg(unix)]
unsafe impl Send for ShmBridgeGuard {}
#[cfg(unix)]
unsafe impl Sync for ShmBridgeGuard {}

unsafe impl Send for Dsv41DcpPairComm {}
unsafe impl Sync for Dsv41DcpPairComm {}

impl Dsv41DcpPairComm {
    pub(crate) fn island(&self) -> usize {
        self.island
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    #[cfg(feature = "nccl")]
    fn gather_records(
        comm: &Arc<mistralrs_quant::Comm>,
        device: &Device,
        rec: &[u8; DCP_RECORD_BYTES],
    ) -> Result<Vec<[u8; DCP_RECORD_BYTES]>> {
        let mistralrs_quant::Comm::Nccl(nccl_comm) = comm.as_ref() else {
            candle_core::bail!("dsv41 DCP gather requires NCCL communicator");
        };
        let nccl = nccl_comm.inner();
        let s = device.as_cuda_device()?.cuda_stream();
        let send = s
            .clone_htod(rec.as_slice())
            .map_err(candle_core::Error::wrap)?;
        let mut recv = s
            .alloc_zeros::<u8>(DCP_RECORD_BYTES * nccl.world_size())
            .map_err(candle_core::Error::wrap)?;
        nccl.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = s.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks_exact(DCP_RECORD_BYTES)
            .map(|c| {
                let mut arr = [0u8; DCP_RECORD_BYTES];
                arr.copy_from_slice(c);
                arr
            })
            .collect())
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn try_new(
        comm: &Arc<mistralrs_quant::Comm>,
        device: &Device,
    ) -> Result<Option<Arc<Self>>> {
        if !device.is_cuda() || comm.world_size() != 8 {
            return Ok(None);
        }
        #[cfg(not(unix))]
        {
            let _ = (comm, device);
            return Ok(None);
        }
        #[cfg(unix)]
        {
            static SHM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let rank = comm.rank();
            let island = rank / 4;
            let lane = rank % 4;
            let peer_rank = rank ^ 4;
            let pid = std::process::id();
            let bridge_bytes = unsafe { ffi::mistralrs_v100_dsv41_dcp_bridge_bytes() };
            let max_rows = unsafe { ffi::mistralrs_v100_dsv41_dcp_max_rows() };
            let topk_slot_bytes = 64 + max_rows * TOPK * 8;
            let topk_shm_bytes = 2 * topk_slot_bytes;

            let token = if island == 0 {
                let seq = SHM_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                ns ^ seq.wrapping_mul(0x9e3779b97f4a7c15) ^ ((pid as u64) << 32)
            } else {
                0
            };

            let open_shm = |name_c: &[u8], bytes: usize, create: bool| -> Result<*mut c_void> {
                let fd = unsafe {
                    if create {
                        libc::shm_open(
                            name_c.as_ptr().cast(),
                            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                            0o600,
                        )
                    } else {
                        libc::shm_open(name_c.as_ptr().cast(), libc::O_RDWR, 0o600)
                    }
                };
                if fd < 0 {
                    candle_core::bail!("dsv41 DCP shm_open failed");
                }
                if create && unsafe { libc::ftruncate(fd, bytes as libc::off_t) } != 0 {
                    unsafe {
                        let _ = libc::close(fd);
                        let _ = libc::shm_unlink(name_c.as_ptr().cast());
                    }
                    candle_core::bail!("dsv41 DCP ftruncate failed");
                }
                let ptr = unsafe {
                    libc::mmap(
                        core::ptr::null_mut(),
                        bytes,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    )
                };
                unsafe {
                    let _ = libc::close(fd);
                }
                if ptr == libc::MAP_FAILED || ptr.is_null() {
                    if create {
                        unsafe {
                            let _ = libc::shm_unlink(name_c.as_ptr().cast());
                        }
                    }
                    candle_core::bail!("dsv41 DCP mmap failed");
                }
                #[cfg(target_os = "linux")]
                unsafe {
                    let _ = libc::madvise(ptr, bytes, libc::MADV_NOHUGEPAGE);
                }
                if create {
                    unsafe {
                        core::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
                    }
                } else {
                    for off in (0..bytes).step_by(DCP_PAGE_BYTES) {
                        unsafe {
                            let b =
                                std::sync::atomic::AtomicU8::from_ptr(ptr.cast::<u8>().add(off));
                            b.fetch_or(0, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                Ok(ptr)
            };

            let mut main_name = Vec::new();
            let mut topk_name = Vec::new();
            let (creator_main, creator_topk) = if island == 0 {
                main_name =
                    format!("/mistralrs_dsv41_dcp_{pid}_{lane}_{token:016x}\0").into_bytes();
                topk_name =
                    format!("/mistralrs_dsv41_dcpk_{pid}_{lane}_{token:016x}\0").into_bytes();
                let m = open_shm(&main_name, bridge_bytes, true)?;
                let k = open_shm(&topk_name, topk_shm_bytes, true)?;
                (m, k)
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };

            let mut rec = [0u8; DCP_RECORD_BYTES];
            rec[0..4].copy_from_slice(&pid.to_le_bytes());
            rec[16..24].copy_from_slice(&token.to_le_bytes());
            let msgs = Self::gather_records(comm, device, &rec)?;

            let (shm_ptr, topk_ptr) = if island == 0 {
                (creator_main, creator_topk)
            } else {
                let owner_pid = u32::from_le_bytes(msgs[peer_rank][0..4].try_into().unwrap());
                let owner_tok = u64::from_le_bytes(msgs[peer_rank][16..24].try_into().unwrap());
                let mn = format!("/mistralrs_dsv41_dcp_{owner_pid}_{lane}_{owner_tok:016x}\0")
                    .into_bytes();
                let kn = format!("/mistralrs_dsv41_dcpk_{owner_pid}_{lane}_{owner_tok:016x}\0")
                    .into_bytes();
                (
                    open_shm(&mn, bridge_bytes, false)?,
                    open_shm(&kn, topk_shm_bytes, false)?,
                )
            };

            let _ = Self::gather_records(comm, device, &rec)?;
            if island == 0 {
                unsafe {
                    if !main_name.is_empty() {
                        let _ = libc::shm_unlink(main_name.as_ptr().cast());
                    }
                    if !topk_name.is_empty() {
                        let _ = libc::shm_unlink(topk_name.as_ptr().cast());
                    }
                }
            }

            let cuda = device.as_cuda_device()?;
            cuda.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;

            let transport = if crate::v100::glm5_next_mhc::host_iommu_allows_shm_devicemap() {
                let mut bridge_dev: *mut c_void = core::ptr::null_mut();
                let reg_st = unsafe {
                    ffi::mistralrs_v100_dsv41_dcp_host_register_mapped(
                        shm_ptr,
                        bridge_bytes,
                        &mut bridge_dev,
                    )
                };
                if reg_st == 0 && !bridge_dev.is_null() {
                    let mut scratch_ptr: *mut c_void = core::ptr::null_mut();
                    let sc_st =
                        unsafe { ffi::mistralrs_v100_dsv41_dcp_scratch_alloc(&mut scratch_ptr) };
                    if sc_st != 0 {
                        let _ = unsafe { ffi::mistralrs_v100_dsv41_dcp_host_unregister(shm_ptr) };
                        candle_core::bail!("dsv41 DCP scratch alloc failed: {sc_st}");
                    }
                    Dsv41DcpTransport::MappedBridge {
                        _shm: ShmBridgeGuard {
                            ptr: shm_ptr,
                            bytes: bridge_bytes,
                            registered: true,
                        },
                        bridge_dev,
                        scratch: DeviceScratchGuard { ptr: scratch_ptr },
                    }
                } else {
                    Self::build_dma_transport(shm_ptr, bridge_bytes, max_rows, device)?
                }
            } else {
                Self::build_dma_transport(shm_ptr, bridge_bytes, max_rows, device)?
            };

            Ok(Some(Arc::new(Self {
                island,
                max_rows,
                transport: Mutex::new(transport),
                topk_shm: Some(ShmBridgeGuard {
                    ptr: topk_ptr,
                    bytes: topk_shm_bytes,
                    registered: false,
                }),
                topk_seq: Mutex::new(0),
            })))
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    fn build_dma_transport(
        shm_ptr: *mut c_void,
        bridge_bytes: usize,
        max_rows: usize,
        device: &Device,
    ) -> Result<Dsv41DcpTransport> {
        let host_slot_bytes = max_rows * HEADS * HEAD_DIM * 2 + max_rows * HEADS * 2 * F32_BYTES;
        let mut tx_ptr: *mut c_void = core::ptr::null_mut();
        let mut rx_ptr: *mut c_void = core::ptr::null_mut();
        let st0 = unsafe {
            ffi::mistralrs_v100_dsv41_dcp_host_alloc(
                host_slot_bytes,
                0,
                &mut tx_ptr,
                core::ptr::null_mut(),
            )
        };
        if st0 != 0 {
            candle_core::bail!("dsv41 DCP tx host alloc failed: {st0}");
        }
        let st1 = unsafe {
            ffi::mistralrs_v100_dsv41_dcp_host_alloc(
                host_slot_bytes,
                0,
                &mut rx_ptr,
                core::ptr::null_mut(),
            )
        };
        if st1 != 0 {
            unsafe {
                let _ = ffi::mistralrs_v100_dsv41_dcp_host_free(tx_ptr);
            }
            candle_core::bail!("dsv41 DCP rx host alloc failed: {st1}");
        }
        let v_remote = Tensor::zeros((max_rows, HEADS, HEAD_DIM), DType::F16, device)?;
        let lse_remote = Tensor::zeros((max_rows, HEADS, 2), DType::F32, device)?;
        Ok(Dsv41DcpTransport::DmaCallback {
            shm: ShmBridgeGuard {
                ptr: shm_ptr,
                bytes: bridge_bytes,
                registered: false,
            },
            tx_host: PinnedHostGuard { ptr: tx_ptr },
            rx_host: PinnedHostGuard { ptr: rx_ptr },
            v_remote,
            lse_remote,
            host_seq: Box::new(0),
        })
    }

    /// Exchanges `(v_local, lse_local)` across `r <-> r ^ 4` and merges into `out` with optional fused FP8 roundtrip.
    pub(crate) fn merge_lse(
        &self,
        v_local: &Tensor,
        lse_local: &Tensor,
        out: &Tensor,
        fp8_out: bool,
    ) -> Result<()> {
        let (rows, heads, dim) = v_local.dims3()?;
        if rows == 0 || rows > self.max_rows || heads != HEADS || dim != HEAD_DIM {
            candle_core::bail!(
                "dsv41 DCP merge_lse invalid shape {:?} (max_rows={})",
                v_local.dims(),
                self.max_rows
            );
        }
        expect("v_local", v_local, DType::F16, &[rows, HEADS, HEAD_DIM])?;
        expect("lse_local", lse_local, DType::F32, &[rows, HEADS, 2])?;
        expect("out", out, DType::F16, &[rows, HEADS, HEAD_DIM])?;
        let stream = v_local.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let mut guard = self.transport.lock().expect("dsv41 DCP transport lock");
        match &mut *guard {
            Dsv41DcpTransport::MappedBridge {
                bridge_dev,
                scratch,
                ..
            } => {
                let status = unsafe {
                    ffi::mistralrs_v100_dsv41_dcp2_lse_merge_bridge(
                        dev_ptr(v_local)? as *const c_void,
                        dev_ptr(lse_local)? as *const f32,
                        dev_ptr(out)? as *mut c_void,
                        *bridge_dev,
                        scratch.ptr,
                        rows as i32,
                        HEADS as i32,
                        self.island as i32,
                        i32::from(fp8_out),
                        stream,
                    )
                };
                if status != 0 {
                    candle_core::bail!("dsv41 dcp2_lse_merge_bridge failed: {status}");
                }
            }
            Dsv41DcpTransport::DmaCallback {
                #[cfg(unix)]
                shm,
                tx_host,
                rx_host,
                v_remote,
                lse_remote,
                host_seq,
            } => {
                #[cfg(not(unix))]
                {
                    let _ = (tx_host, rx_host, v_remote, lse_remote, host_seq);
                    candle_core::bail!("dsv41 DCP DMA callback requires Unix /dev/shm");
                }
                #[cfg(unix)]
                {
                    let v_rem = v_remote.narrow(0, 0, rows)?;
                    let l_rem = lse_remote.narrow(0, 0, rows)?;
                    let status = unsafe {
                        ffi::mistralrs_v100_dsv41_dcp2_dma_exchange(
                            shm.ptr,
                            tx_host.ptr,
                            rx_host.ptr,
                            dev_ptr(v_local)? as *const c_void,
                            dev_ptr(lse_local)? as *const f32,
                            dev_ptr(&v_rem)? as *mut c_void,
                            dev_ptr(&l_rem)? as *mut f32,
                            &mut **host_seq as *mut u32,
                            rows as i32,
                            HEADS as i32,
                            self.island as i32,
                            stream,
                        )
                    };
                    if status != 0 {
                        candle_core::bail!("dsv41 dcp2_dma_exchange failed: {status}");
                    }
                    dcp2_lse_merge_local(
                        v_local,
                        lse_local,
                        &v_rem,
                        &l_rem,
                        out,
                        self.island,
                        fp8_out,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Exchanges local Top-512 `(idx_local, scores_local)` with peer island `r ^ 4` via `/dev/shm`.
    pub(crate) fn exchange_topk(
        &self,
        idx_local: &Tensor,
        scores_local: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (rows, k) = idx_local.dims2()?;
        if rows == 0 || rows > self.max_rows || k != TOPK {
            candle_core::bail!(
                "dsv41 DCP exchange_topk invalid shape {:?}",
                idx_local.dims()
            );
        }
        #[cfg(not(unix))]
        {
            let _ = scores_local;
            candle_core::bail!("dsv41 DCP exchange_topk requires Unix /dev/shm");
        }
        #[cfg(unix)]
        {
            use std::sync::atomic::{AtomicU32, Ordering};
            let Some(shm) = &self.topk_shm else {
                candle_core::bail!("dsv41 DCP topk_shm not initialized");
            };
            let mut seq_guard = self.topk_seq.lock().expect("dsv41 DCP topk_seq lock");
            *seq_guard = seq_guard.wrapping_add(1);
            let seq = *seq_guard;
            let slot_bytes = 64 + self.max_rows * TOPK * 8;
            let my_off = self.island * slot_bytes;
            let peer_off = (self.island ^ 1) * slot_bytes;
            let dev = idx_local.device();
            let idx_cpu = idx_local
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i32>()?;
            let sc_cpu = scores_local
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let n = rows * k;
            let mut rem_idx = vec![-1i32; n];
            let mut rem_sc = vec![f32::NEG_INFINITY; n];
            unsafe {
                let base = shm.ptr.cast::<u8>();
                let my_hdr = base.add(my_off).cast::<u32>();
                let peer_hdr = base.add(peer_off).cast::<u32>();
                let my_payload = base.add(my_off + 64);
                let peer_payload = base.add(peer_off + 64);
                // Wait until peer has consumed our previous payload.
                const DCP_SPIN_BEFORE_YIELD: u32 = 65_536;
                let my_ack = AtomicU32::from_ptr(my_hdr.add(1));
                let want_ack = seq.wrapping_sub(1);
                let mut spin = 0u32;
                while my_ack.load(Ordering::Acquire) < want_ack {
                    spin = spin.wrapping_add(1);
                    if spin >= DCP_SPIN_BEFORE_YIELD {
                        spin = 0;
                        std::thread::yield_now();
                    } else {
                        core::hint::spin_loop();
                    }
                }
                core::ptr::copy_nonoverlapping(
                    idx_cpu.as_ptr().cast::<u8>(),
                    my_payload,
                    n * size_of::<i32>(),
                );
                core::ptr::copy_nonoverlapping(
                    sc_cpu.as_ptr().cast::<u8>(),
                    my_payload.add(n * size_of::<i32>()),
                    n * size_of::<f32>(),
                );
                let my_seq_atom = AtomicU32::from_ptr(my_hdr);
                my_seq_atom.store(seq, Ordering::Release);
                let peer_seq_atom = AtomicU32::from_ptr(peer_hdr);
                spin = 0;
                while peer_seq_atom.load(Ordering::Acquire) < seq {
                    spin = spin.wrapping_add(1);
                    if spin >= DCP_SPIN_BEFORE_YIELD {
                        spin = 0;
                        std::thread::yield_now();
                    } else {
                        core::hint::spin_loop();
                    }
                }
                core::ptr::copy_nonoverlapping(
                    peer_payload,
                    rem_idx.as_mut_ptr().cast::<u8>(),
                    n * size_of::<i32>(),
                );
                core::ptr::copy_nonoverlapping(
                    peer_payload.add(n * size_of::<i32>()),
                    rem_sc.as_mut_ptr().cast::<u8>(),
                    n * size_of::<f32>(),
                );
                let peer_ack = AtomicU32::from_ptr(peer_hdr.add(1));
                peer_ack.store(seq, Ordering::Release);
            }
            let idx_r = Tensor::from_vec(rem_idx, (rows, k), dev)?;
            let sc_r = Tensor::from_vec(rem_sc, (rows, k), dev)?;
            Ok((idx_r, sc_r))
        }
    }
}
