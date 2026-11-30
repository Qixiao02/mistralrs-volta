use candle_core::{Device, Result, Tensor};

pub const V100_FLASH_PREFILL_BUILT: bool = cfg!(has_v100);

#[cfg(has_v100)]
mod ffi {
    use core::ffi::{c_int, c_void};

    use candle_core::cuda::cudarc::driver::sys::CUstream;

    // Mirrors `MistralrsV100FlashPrefillParams` in v100/flash_prefill.cu field-for-field.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct V100FlashPrefillParams {
        pub(super) q: *const c_void,
        pub(super) k: *const c_void,
        pub(super) v: *const c_void,
        pub(super) out: *mut c_void,
        pub(super) softmax_lse: *mut f32,
        pub(super) block_table: *const c_int,
        pub(super) seq_lens_k: *const c_int,
        pub(super) seq_lens_q: *const c_int,
        pub(super) k_block_stride: i64,
        pub(super) k_token_stride: i64,
        pub(super) k_head_stride: i64,
        pub(super) v_block_stride: i64,
        pub(super) v_token_stride: i64,
        pub(super) v_head_stride: i64,
        pub(super) batch: c_int,
        pub(super) num_heads: c_int,
        pub(super) num_kv_heads: c_int,
        pub(super) head_dim: c_int,
        pub(super) seq_len_q: c_int,
        pub(super) page_block_size: c_int,
        pub(super) block_table_stride: c_int,
        pub(super) is_causal: c_int,
        pub(super) window_size_left: c_int,
        pub(super) window_size_right: c_int,
        pub(super) softmax_scale: f32,
        pub(super) select_bits: *const u32,
        pub(super) select_words: c_int,
        pub(super) select_ratio: c_int,
    }

    #[repr(C)]
    pub(super) struct V100FlashPrefillStageScratch {
        pub(super) k: *mut c_void,
        pub(super) v: *mut c_void,
        pub(super) identity_table: *mut c_int,
        pub(super) pages: c_int,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_flash_prefill_f16(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_f16(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_persistent_f16(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_m64_f16(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_m64_f16(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_int8(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_gqa_int8(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_gqa_staged_f16(
            params: *const V100FlashPrefillParams,
            scratch: *const V100FlashPrefillStageScratch,
            stream: CUstream,
        ) -> c_int;
        pub(super) fn mistralrs_v100_flash_prefill_paged_m64_int8(
            params: *const V100FlashPrefillParams,
            stream: CUstream,
        ) -> c_int;
    }
}

pub const V100_FLASH_PREFILL_HEAD_DIMS: [usize; 3] = [64, 128, 256];
// batch * heads is the launch grid's z extent.
pub const V100_FLASH_PREFILL_MAX_BATCH_HEADS: usize = 65_535;
// The kernel moves q/k/v/out in 16-byte vectors, i.e. 8 f16 lanes.
#[cfg(has_v100)]
const F16_PER_VECTOR: usize = 8;
#[cfg(has_v100)]
const WINDOW_DISABLED: i32 = -1;
pub const V100_FLASH_PREFILL_PAGE_SIZE: usize = 32;

#[cfg(has_v100)]
const M64_PREFILL_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL_M64";
#[cfg(has_v100)]
const INT8_M64_PREFILL_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL_INT8_M64";
#[cfg(has_v100)]
const GQA_PREFILL_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL_GQA";
#[cfg(has_v100)]
const PREFILL_STAGE_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL_STAGE_MB";
#[cfg(has_v100)]
const GQA_PREFILL_PAD_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL_GQA_PAD";
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_HEADS: usize = 6;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_HEAD_DIM: usize = 256;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_QUERY: usize = 8192;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_MIN_KV: usize = 65_536;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_MAX_KV: usize = 262_144;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_MIB: usize = 1024 * 1024;
#[cfg(any(has_v100, test))]
const PREFILL_STAGE_PACKED_ALIGNMENT: u64 = 8;
#[cfg(has_v100)]
const PAGED_PERSISTENT_PREFILL_ENV: &str = "MISTRALRS_V100_PAGED_PREFILL_PERSISTENT";
#[cfg(has_v100)]
const PAGED_PERSISTENT_AUTO_MIN_Q: usize = 2048;
#[cfg(has_v100)]
const M64_HEAD_DIM: usize = 256;
#[cfg(has_v100)]
const M64_VECTOR_BYTES: u64 = (F16_PER_VECTOR * std::mem::size_of::<half::f16>()) as u64;

#[cfg(has_v100)]
fn m64_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(M64_PREFILL_ENV).as_deref() == Ok("1"))
}

#[cfg(has_v100)]
fn int8_m64_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(INT8_M64_PREFILL_ENV).as_deref() == Ok("1"))
}

#[cfg(has_v100)]
fn gqa_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(GQA_PREFILL_ENV).as_deref() == Ok("1"))
}

#[cfg(has_v100)]
fn prefill_stage_budget() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var(PREFILL_STAGE_ENV)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .and_then(|mib| mib.checked_mul(PREFILL_STAGE_MIB))
            .unwrap_or(0)
    })
}

#[cfg(has_v100)]
fn staged_pad16_enabled() -> bool {
    static PAD16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PAD16.get_or_init(|| {
        std::env::var_os(GQA_PREFILL_PAD_ENV)
            .is_none_or(|value| value.as_os_str().as_encoded_bytes().first() != Some(&b'8'))
    })
}

#[cfg(any(has_v100, test))]
#[derive(Clone, Copy)]
struct PrefillStageShape {
    batch: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    query: usize,
    actual_query: usize,
    kv: usize,
}

#[cfg(any(has_v100, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefillStagePlan {
    pages: usize,
    capacity: usize,
}

#[cfg(any(has_v100, test))]
fn prefill_stage_plan(shape: PrefillStageShape, budget: usize) -> Option<PrefillStagePlan> {
    if budget == 0
        || shape.batch != 1
        || shape.heads != PREFILL_STAGE_HEADS
        || shape.kv_heads != 1
        || shape.head_dim != PREFILL_STAGE_HEAD_DIM
        || shape.query != PREFILL_STAGE_QUERY
        || shape.actual_query != PREFILL_STAGE_QUERY
        || !(PREFILL_STAGE_MIN_KV..=PREFILL_STAGE_MAX_KV).contains(&shape.kv)
    {
        return None;
    }
    let pages = shape.kv.div_ceil(V100_FLASH_PREFILL_PAGE_SIZE);
    let capacity = pages.checked_mul(V100_FLASH_PREFILL_PAGE_SIZE)?;
    let bytes = capacity
        .checked_mul(shape.head_dim)?
        .checked_mul(std::mem::size_of::<half::f16>())?
        .checked_mul(2)?
        .checked_add(pages.checked_mul(std::mem::size_of::<i32>())?)?;
    (bytes <= budget).then_some(PrefillStagePlan { pages, capacity })
}

#[cfg(any(has_v100, test))]
fn staged_packed_aligned(key: u64, value: u64) -> bool {
    key % PREFILL_STAGE_PACKED_ALIGNMENT == 0 && value % PREFILL_STAGE_PACKED_ALIGNMENT == 0
}

#[cfg(has_v100)]
struct PrefillStageScratch {
    key: Tensor,
    value: Tensor,
    tables: Tensor,
    plan: PrefillStagePlan,
}

#[cfg(has_v100)]
impl PrefillStageScratch {
    fn new(device: &Device, plan: PrefillStagePlan) -> Result<Self> {
        use candle_core::DType;
        let shape = (plan.capacity, PREFILL_STAGE_HEAD_DIM);
        Ok(Self {
            key: unsafe { Tensor::empty(shape, DType::F16, device)? },
            value: unsafe { Tensor::empty(shape, DType::F16, device)? },
            tables: unsafe { Tensor::empty(plan.pages, DType::I32, device)? },
            plan,
        })
    }

    fn launch(
        &self,
        params: &ffi::V100FlashPrefillParams,
        stream: &candle_core::cuda::cudarc::driver::CudaStream,
    ) -> Result<i32> {
        use crate::cuda::backend::slice_ptr_on_stream;
        use candle_core::Storage;
        let (ks, kl) = self.key.storage_and_layout();
        let (vs, vl) = self.value.storage_and_layout();
        let (ts, tl) = self.tables.storage_and_layout();
        let (Storage::Cuda(ks), Storage::Cuda(vs), Storage::Cuda(ts)) = (&*ks, &*vs, &*ts) else {
            unreachable!()
        };
        let (key, _key_guard) =
            slice_ptr_on_stream(ks.as_cuda_slice::<half::f16>()?, kl.start_offset(), stream);
        let (value, _value_guard) =
            slice_ptr_on_stream(vs.as_cuda_slice::<half::f16>()?, vl.start_offset(), stream);
        let (table, _table_guard) =
            slice_ptr_on_stream(ts.as_cuda_slice::<i32>()?, tl.start_offset(), stream);
        let scratch = ffi::V100FlashPrefillStageScratch {
            k: key as *mut core::ffi::c_void,
            v: value as *mut core::ffi::c_void,
            identity_table: table as *mut i32,
            pages: to_c_int(self.plan.pages, "staged pages")?,
        };
        Ok(unsafe {
            ffi::mistralrs_v100_flash_prefill_paged_gqa_staged_f16(
                params,
                &scratch,
                stream.cu_stream(),
            )
        })
    }
}

#[cfg(has_v100)]
fn paged_persistent_prefill_enabled(q_len: usize, head_dim: usize) -> bool {
    #[derive(Clone, Copy)]
    enum Mode {
        Off,
        On,
        Auto,
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    match *MODE.get_or_init(
        || match std::env::var(PAGED_PERSISTENT_PREFILL_ENV).as_deref() {
            Ok("1") | Ok("true") => Mode::On,
            Ok("auto") => Mode::Auto,
            _ => Mode::Off,
        },
    ) {
        Mode::On => true,
        Mode::Auto => q_len >= PAGED_PERSISTENT_AUTO_MIN_Q && head_dim >= 128,
        Mode::Off => false,
    }
}

#[cfg(has_v100)]
fn int8_m64_prefill_eligible(enabled: bool, packed_int8: bool, head_dim: usize) -> bool {
    enabled && packed_int8 && head_dim == M64_HEAD_DIM
}

#[cfg(has_v100)]
fn m64_value_aligned(pointer: u64) -> bool {
    pointer % M64_VECTOR_BYTES == 0
}

#[cfg(has_v100)]
fn m64_prefill_eligible(
    head_dim: usize,
    causal: bool,
    window_left: Option<usize>,
    selected: bool,
    packed_int8: bool,
) -> bool {
    head_dim == M64_HEAD_DIM && causal && window_left.is_none() && !selected && !packed_int8
}

pub struct V100PagedFlashPrefill<'a> {
    pub query: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub query_lens: &'a [usize],
    pub kv_lens: &'a [usize],
    pub softmax_scale: f32,
}

/// Causal f16 attention reads Standard pages directly; padded query rows return the first cached value.
pub fn v100_flash_prefill_paged(ctx: &V100PagedFlashPrefill<'_>) -> Result<Tensor> {
    #[cfg(has_v100)]
    {
        run_paged_flash_prefill(ctx, false, false)
    }
    #[cfg(not(has_v100))]
    {
        let _ = ctx;
        candle_core::bail!(
            "v100 paged flash prefill needs the `v100` feature and a CUDA_COMPUTE_CAP=70 build"
        )
    }
}

/// Causal f16 queries read packed I8G64 pages and round decoded values to f16 inside each tile.
pub fn v100_flash_prefill_paged_int8(ctx: &V100PagedFlashPrefill<'_>) -> Result<Tensor> {
    #[cfg(has_v100)]
    {
        run_paged_flash_prefill(ctx, true, int8_m64_prefill_enabled())
    }
    #[cfg(not(has_v100))]
    {
        let _ = ctx;
        candle_core::bail!(
            "v100 INT8 paged flash prefill needs the `v100` feature and a CUDA_COMPUTE_CAP=70 build"
        )
    }
}

/// True when the SM70 flash prefill kernels are compiled in and `device` is a compute 7.0 GPU.
pub fn v100_flash_prefill_available(device: &Device) -> bool {
    #[cfg(has_v100)]
    {
        let Device::Cuda(cuda) = device else {
            return false;
        };
        device_is_sm70(cuda)
    }
    #[cfg(not(has_v100))]
    {
        let _ = device;
        false
    }
}

#[cfg(has_v100)]
fn device_is_sm70(device: &candle_core::cuda_backend::CudaDevice) -> bool {
    use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let stream = device.cuda_stream();
    let context = stream.context();
    let ordinal = context.ordinal();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    *cache.entry(ordinal).or_insert_with(|| {
        let major =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        matches!((major, minor), (Ok(7), Ok(0)))
    })
}

/// f16 q `(b, h, q_len, d)` against k/v `(b, kv_h, kv_len, d)`; queries are the last `q_len` positions.
/// `window_left` keeps keys with `q_pos - key <= window_left`. Output is `(b, h, q_len, d)`.
pub fn v100_flash_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    causal: bool,
    window_left: Option<usize>,
) -> Result<Tensor> {
    #[cfg(has_v100)]
    {
        run_flash_prefill(q, k, v, softmax_scale, causal, window_left, None)
    }
    #[cfg(not(has_v100))]
    {
        let _ = (q, k, v, softmax_scale, causal, window_left);
        candle_core::bail!(
            "v100 flash prefill needs the `v100` feature and a CUDA_COMPUTE_CAP=70 build"
        )
    }
}

/// Key blocks each query row may attend to: bit `i` of row `r` in the u32 `[b * q_len, words]` `bits` covers
/// keys `[i * ratio, (i + 1) * ratio)`; keys from the query's incomplete trailing block onward are always kept.
pub struct V100BlockSelect<'a> {
    pub bits: &'a Tensor,
    pub ratio: usize,
}

/// Causal [`v100_flash_prefill`] restricted to each query's selected key blocks.
pub fn v100_flash_prefill_block_sparse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    select: &V100BlockSelect<'_>,
) -> Result<Tensor> {
    #[cfg(has_v100)]
    {
        run_flash_prefill(q, k, v, softmax_scale, true, None, Some(select))
    }
    #[cfg(not(has_v100))]
    {
        let _ = (q, k, v, softmax_scale, select);
        candle_core::bail!(
            "v100 flash prefill needs the `v100` feature and a CUDA_COMPUTE_CAP=70 build"
        )
    }
}

#[cfg(has_v100)]
fn dense_f16(t: &Tensor) -> Result<Tensor> {
    let t = t.contiguous()?;
    if t.layout().start_offset() % F16_PER_VECTOR == 0 {
        Ok(t)
    } else {
        t.copy()
    }
}

#[cfg(has_v100)]
fn to_c_int(value: usize, name: &str) -> Result<core::ffi::c_int> {
    core::ffi::c_int::try_from(value)
        .map_err(|_| candle_core::Error::msg(format!("v100 flash prefill: {name} exceeds i32")))
}

#[cfg(has_v100)]
fn run_flash_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    causal: bool,
    window_left: Option<usize>,
    select: Option<&V100BlockSelect<'_>>,
) -> Result<Tensor> {
    use crate::cuda::backend::slice_ptr;
    use candle_core::{DType, Storage};
    use half::f16;

    let (batch, num_heads, seq_len_q, head_dim) = q.dims4()?;
    let (k_batch, num_kv_heads, kv_len, k_head_dim) = k.dims4()?;
    if v.dims4()? != k.dims4()? || k_batch != batch || k_head_dim != head_dim {
        candle_core::bail!(
            "v100 flash prefill shape mismatch: q {:?}, k {:?}, v {:?}",
            q.shape(),
            k.shape(),
            v.shape()
        );
    }
    if [q.dtype(), k.dtype(), v.dtype()] != [DType::F16; 3] {
        candle_core::bail!("v100 flash prefill only supports f16 q/k/v");
    }
    if !V100_FLASH_PREFILL_HEAD_DIMS.contains(&head_dim) {
        candle_core::bail!("v100 flash prefill does not support head_dim {head_dim}");
    }
    if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
        candle_core::bail!(
            "v100 flash prefill needs heads ({num_heads}) divisible by kv heads ({num_kv_heads})"
        );
    }
    if seq_len_q == 0 || kv_len == 0 || batch * num_heads > V100_FLASH_PREFILL_MAX_BATCH_HEADS {
        candle_core::bail!(
            "v100 flash prefill cannot launch batch={batch} heads={num_heads} q_len={seq_len_q} kv_len={kv_len}"
        );
    }
    if !q.device().same_device(k.device()) || !q.device().same_device(v.device()) {
        candle_core::bail!("v100 flash prefill needs q/k/v on one device");
    }
    let Device::Cuda(cuda_device) = q.device() else {
        candle_core::bail!("v100 flash prefill needs a CUDA device");
    };

    let q = dense_f16(q)?;
    let k = dense_f16(k)?;
    let v = dense_f16(v)?;
    let out = unsafe {
        Tensor::empty(
            (batch, num_heads, seq_len_q, head_dim),
            DType::F16,
            q.device(),
        )?
    };

    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = k.storage_and_layout();
    let (v_s, v_l) = v.storage_and_layout();
    let (out_s, out_l) = out.storage_and_layout();
    let (Storage::Cuda(q_s), Storage::Cuda(k_s), Storage::Cuda(v_s), Storage::Cuda(out_s)) =
        (&*q_s, &*k_s, &*v_s, &*out_s)
    else {
        candle_core::bail!("v100 flash prefill tensors must live on CUDA");
    };
    let (q_ptr, _q_guard) = slice_ptr(q_s.as_cuda_slice::<f16>()?, q_l.start_offset());
    let (k_ptr, _k_guard) = slice_ptr(k_s.as_cuda_slice::<f16>()?, k_l.start_offset());
    let (v_ptr, _v_guard) = slice_ptr(v_s.as_cuda_slice::<f16>()?, v_l.start_offset());
    let (out_ptr, _out_guard) = slice_ptr(out_s.as_cuda_slice::<f16>()?, out_l.start_offset());

    let select_bits = select
        .map(|s| {
            let bits = s.bits.contiguous()?;
            let (rows, words) = bits.dims2()?;
            if bits.dtype() != DType::U32 || rows != batch * seq_len_q || s.ratio == 0 {
                candle_core::bail!(
                    "v100 block-sparse prefill needs u32 bits [{}, words] and a nonzero ratio, got {:?} {:?}",
                    batch * seq_len_q,
                    bits.dtype(),
                    bits.dims()
                );
            }
            Ok((bits, words, s.ratio))
        })
        .transpose()?;
    let select_ptr = match &select_bits {
        Some((bits, _, _)) => {
            let (bits_s, bits_l) = bits.storage_and_layout();
            let Storage::Cuda(bits_s) = &*bits_s else {
                candle_core::bail!("v100 block-sparse prefill bits must live on CUDA");
            };
            let (ptr, _guard) = slice_ptr(bits_s.as_cuda_slice::<u32>()?, bits_l.start_offset());
            ptr as *const u32
        }
        None => std::ptr::null(),
    };

    let head_elems = kv_len * head_dim;
    let block_elems = num_kv_heads * head_elems;
    let params = ffi::V100FlashPrefillParams {
        q: q_ptr as *const core::ffi::c_void,
        k: k_ptr as *const core::ffi::c_void,
        v: v_ptr as *const core::ffi::c_void,
        out: out_ptr as *mut core::ffi::c_void,
        softmax_lse: std::ptr::null_mut(),
        block_table: std::ptr::null(),
        seq_lens_k: std::ptr::null(),
        seq_lens_q: std::ptr::null(),
        k_block_stride: block_elems as i64,
        k_token_stride: head_dim as i64,
        k_head_stride: head_elems as i64,
        v_block_stride: block_elems as i64,
        v_token_stride: head_dim as i64,
        v_head_stride: head_elems as i64,
        batch: to_c_int(batch, "batch")?,
        num_heads: to_c_int(num_heads, "heads")?,
        num_kv_heads: to_c_int(num_kv_heads, "kv heads")?,
        head_dim: to_c_int(head_dim, "head_dim")?,
        seq_len_q: to_c_int(seq_len_q, "q_len")?,
        page_block_size: to_c_int(kv_len, "kv_len")?,
        block_table_stride: 1,
        is_causal: core::ffi::c_int::from(causal),
        window_size_left: match window_left {
            Some(window) => to_c_int(window, "window")?,
            None => WINDOW_DISABLED,
        },
        window_size_right: WINDOW_DISABLED,
        softmax_scale,
        select_bits: select_ptr,
        select_words: match &select_bits {
            Some((_, words, _)) => to_c_int(*words, "select words")?,
            None => 0,
        },
        select_ratio: match &select_bits {
            Some((_, _, ratio)) => to_c_int(*ratio, "select ratio")?,
            None => 0,
        },
    };

    let m64 = m64_prefill_enabled()
        && m64_prefill_eligible(head_dim, causal, window_left, select.is_some(), false);
    let status = unsafe {
        if m64 {
            ffi::mistralrs_v100_flash_prefill_m64_f16(
                &params,
                cuda_device.cuda_stream().cu_stream(),
            )
        } else {
            ffi::mistralrs_v100_flash_prefill_f16(&params, cuda_device.cuda_stream().cu_stream())
        }
    };
    if status != 0 {
        candle_core::bail!("v100 flash prefill failed with CUDA status {status}");
    }
    Ok(out.clone())
}

#[cfg(has_v100)]
fn run_paged_flash_prefill(
    ctx: &V100PagedFlashPrefill<'_>,
    packed_int8: bool,
    int8_m64: bool,
) -> Result<Tensor> {
    use crate::cuda::backend::slice_ptr_on_stream;
    use crate::int8_kv::{
        PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM, INT8_KV_ROW_BYTES,
    };
    use candle_core::{DType, Storage};
    use half::f16;

    let (batch, heads, q_len, head_dim) = ctx.query.dims4()?;
    let (pages, kv_heads, block_size) = if packed_int8 {
        let layout = PackedInt8KvLayout::validate(ctx.key_cache, ctx.value_cache)?;
        if head_dim != INT8_KV_HEAD_DIM {
            candle_core::bail!(
                "v100 INT8 paged flash prefill requires head_dim {INT8_KV_HEAD_DIM}"
            );
        }
        (layout.pages, layout.heads, INT8_KV_BLOCK_SIZE)
    } else {
        let (pages, heads, parts, block, pack) = ctx.key_cache.dims5()?;
        if pack != F16_PER_VECTOR
            || parts.checked_mul(pack) != Some(head_dim)
            || ctx.value_cache.dims() != [pages, heads, head_dim, block]
        {
            candle_core::bail!("v100 paged flash prefill requires Standard K/V cache shapes");
        }
        (pages, heads, block)
    };
    let (table_batch, table_width) = ctx.block_tables.dims2()?;
    if pages == 0
        || block_size != V100_FLASH_PREFILL_PAGE_SIZE
        || !V100_FLASH_PREFILL_HEAD_DIMS.contains(&head_dim)
        || kv_heads == 0
        || heads % kv_heads != 0
        || heads == 0
        || batch == 0
        || batch
            .checked_mul(heads)
            .is_none_or(|n| n > V100_FLASH_PREFILL_MAX_BATCH_HEADS)
        || table_batch != batch
        || ctx.query_lens.len() != batch
        || ctx.kv_lens.len() != batch
        || table_width
            .checked_mul(block_size)
            .is_none_or(|n| n > i32::MAX as usize)
        || ctx
            .query_lens
            .iter()
            .zip(ctx.kv_lens)
            .any(|(&q, &kv)| q == 0 || q > q_len || kv < q || kv.div_ceil(block_size) > table_width)
    {
        candle_core::bail!("v100 paged flash prefill has incompatible shapes or sequence lengths");
    }
    let cache_dtype = if packed_int8 { DType::U8 } else { DType::F16 };
    if ctx.query.dtype() != DType::F16
        || [ctx.key_cache.dtype(), ctx.value_cache.dtype()] != [cache_dtype; 2]
        || !matches!(ctx.block_tables.dtype(), DType::I32 | DType::U32)
        || !ctx.key_cache.layout().is_contiguous()
        || !ctx.value_cache.layout().is_contiguous()
        || !packed_int8 && ctx.key_cache.layout().start_offset() % F16_PER_VECTOR != 0
    {
        candle_core::bail!(
            "v100 paged flash prefill requires contiguous caches in its declared format"
        );
    }
    if [ctx.key_cache, ctx.value_cache, ctx.block_tables]
        .iter()
        .any(|tensor| !ctx.query.device().same_device(tensor.device()))
    {
        candle_core::bail!("v100 paged flash prefill tensors must share a CUDA device");
    }
    let Device::Cuda(cuda_device) = ctx.query.device() else {
        candle_core::bail!("v100 paged flash prefill needs a CUDA device");
    };
    if !device_is_sm70(cuda_device) {
        candle_core::bail!("v100 paged flash prefill needs a compute 7.0 GPU");
    }

    let q = dense_f16(ctx.query)?;
    let tables = ctx.block_tables.contiguous()?;
    let q_lens = Tensor::from_vec(
        ctx.query_lens
            .iter()
            .map(|&len| to_c_int(len, "query length"))
            .collect::<Result<Vec<_>>>()?,
        (batch,),
        q.device(),
    )?;
    let kv_lens = Tensor::from_vec(
        ctx.kv_lens
            .iter()
            .map(|&len| to_c_int(len, "KV length"))
            .collect::<Result<Vec<_>>>()?,
        (batch,),
        q.device(),
    )?;
    let out = unsafe { Tensor::empty(q.shape(), DType::F16, q.device())? };
    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = ctx.key_cache.storage_and_layout();
    let (v_s, v_l) = ctx.value_cache.storage_and_layout();
    let (table_s, table_l) = tables.storage_and_layout();
    let (ql_s, ql_l) = q_lens.storage_and_layout();
    let (kl_s, kl_l) = kv_lens.storage_and_layout();
    let (out_s, out_l) = out.storage_and_layout();
    let (
        Storage::Cuda(q_s),
        Storage::Cuda(k_s),
        Storage::Cuda(v_s),
        Storage::Cuda(table_s),
        Storage::Cuda(ql_s),
        Storage::Cuda(kl_s),
        Storage::Cuda(out_s),
    ) = (&*q_s, &*k_s, &*v_s, &*table_s, &*ql_s, &*kl_s, &*out_s)
    else {
        candle_core::bail!("v100 paged flash prefill tensors must live on CUDA");
    };
    let stream = cuda_device.cuda_stream();
    let (q_ptr, _q_guard) =
        slice_ptr_on_stream(q_s.as_cuda_slice::<f16>()?, q_l.start_offset(), &stream);
    let (k_ptr, _k_guard) = if packed_int8 {
        slice_ptr_on_stream(k_s.as_cuda_slice::<u8>()?, k_l.start_offset(), &stream)
    } else {
        slice_ptr_on_stream(k_s.as_cuda_slice::<f16>()?, k_l.start_offset(), &stream)
    };
    let (v_ptr, _v_guard) = if packed_int8 {
        slice_ptr_on_stream(v_s.as_cuda_slice::<u8>()?, v_l.start_offset(), &stream)
    } else {
        slice_ptr_on_stream(v_s.as_cuda_slice::<f16>()?, v_l.start_offset(), &stream)
    };
    let (table_ptr, _table_guard) = match tables.dtype() {
        DType::I32 => slice_ptr_on_stream(
            table_s.as_cuda_slice::<i32>()?,
            table_l.start_offset(),
            &stream,
        ),
        DType::U32 => slice_ptr_on_stream(
            table_s.as_cuda_slice::<u32>()?,
            table_l.start_offset(),
            &stream,
        ),
        _ => unreachable!(),
    };
    let (ql_ptr, _ql_guard) =
        slice_ptr_on_stream(ql_s.as_cuda_slice::<i32>()?, ql_l.start_offset(), &stream);
    let (kl_ptr, _kl_guard) =
        slice_ptr_on_stream(kl_s.as_cuda_slice::<i32>()?, kl_l.start_offset(), &stream);
    let (out_ptr, _out_guard) =
        slice_ptr_on_stream(out_s.as_cuda_slice::<f16>()?, out_l.start_offset(), &stream);
    let params = ffi::V100FlashPrefillParams {
        q: q_ptr as *const core::ffi::c_void,
        k: k_ptr as *const core::ffi::c_void,
        v: v_ptr as *const core::ffi::c_void,
        out: out_ptr as *mut core::ffi::c_void,
        softmax_lse: std::ptr::null_mut(),
        block_table: table_ptr as *const i32,
        seq_lens_k: kl_ptr as *const i32,
        seq_lens_q: ql_ptr as *const i32,
        k_block_stride: k_l.stride()[0] as i64,
        k_token_stride: if packed_int8 {
            INT8_KV_ROW_BYTES
        } else {
            F16_PER_VECTOR
        } as i64,
        k_head_stride: k_l.stride()[1] as i64,
        v_block_stride: v_l.stride()[0] as i64,
        v_token_stride: if packed_int8 {
            INT8_KV_ROW_BYTES as i64
        } else {
            1
        },
        v_head_stride: v_l.stride()[1] as i64,
        batch: to_c_int(batch, "batch")?,
        num_heads: to_c_int(heads, "heads")?,
        num_kv_heads: to_c_int(kv_heads, "KV heads")?,
        head_dim: to_c_int(head_dim, "head dim")?,
        seq_len_q: to_c_int(q_len, "query length")?,
        page_block_size: to_c_int(block_size, "page size")?,
        block_table_stride: to_c_int(table_width, "table width")?,
        is_causal: 1,
        window_size_left: WINDOW_DISABLED,
        window_size_right: WINDOW_DISABLED,
        softmax_scale: ctx.softmax_scale,
        select_bits: std::ptr::null(),
        select_words: 0,
        select_ratio: 0,
    };
    let status = unsafe {
        if packed_int8 {
            if gqa_prefill_enabled() && head_dim == INT8_KV_HEAD_DIM {
                let plan = prefill_stage_plan(
                    PrefillStageShape {
                        batch,
                        heads,
                        kv_heads,
                        head_dim,
                        query: q_len,
                        actual_query: ctx.query_lens[0],
                        kv: ctx.kv_lens[0],
                    },
                    prefill_stage_budget(),
                )
                .filter(|_| staged_pad16_enabled() && staged_packed_aligned(k_ptr, v_ptr));
                let plan = if plan.is_some()
                    && stream.capture_status().map_err(candle_core::Error::wrap)?
                        != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                {
                    None
                } else {
                    plan
                };
                if let Some(plan) = plan {
                    let scratch = PrefillStageScratch::new(q.device(), plan)?;
                    scratch.launch(&params, &stream)?
                } else {
                    ffi::mistralrs_v100_flash_prefill_paged_gqa_int8(&params, stream.cu_stream())
                }
            } else if int8_m64_prefill_eligible(int8_m64, packed_int8, head_dim) {
                ffi::mistralrs_v100_flash_prefill_paged_m64_int8(&params, stream.cu_stream())
            } else {
                ffi::mistralrs_v100_flash_prefill_paged_int8(&params, stream.cu_stream())
            }
        } else if paged_persistent_prefill_enabled(q_len, head_dim) && !m64_prefill_enabled() {
            ffi::mistralrs_v100_flash_prefill_paged_persistent_f16(&params, stream.cu_stream())
        } else if m64_prefill_enabled()
            && m64_prefill_eligible(head_dim, true, None, false, packed_int8)
            && m64_value_aligned(v_ptr)
        {
            ffi::mistralrs_v100_flash_prefill_paged_m64_f16(&params, stream.cu_stream())
        } else {
            ffi::mistralrs_v100_flash_prefill_paged_f16(&params, stream.cu_stream())
        }
    };
    if status != 0 {
        candle_core::bail!("v100 paged flash prefill failed with CUDA status {status}");
    }
    Ok(out.clone())
}

#[cfg(test)]
mod prefill_stage_policy_tests {
    use super::*;

    fn measured_shape() -> PrefillStageShape {
        PrefillStageShape {
            batch: 1,
            heads: PREFILL_STAGE_HEADS,
            kv_heads: 1,
            head_dim: PREFILL_STAGE_HEAD_DIM,
            query: PREFILL_STAGE_QUERY,
            actual_query: PREFILL_STAGE_QUERY,
            kv: PREFILL_STAGE_MIN_KV,
        }
    }

    #[test]
    fn prefill_stage_budget_includes_identity_and_page_padding() {
        let shape = measured_shape();
        assert!(prefill_stage_plan(shape, 64 * PREFILL_STAGE_MIB).is_none());
        let exact = 64 * PREFILL_STAGE_MIB + 2048 * std::mem::size_of::<i32>();
        let plan = prefill_stage_plan(shape, exact).unwrap();
        assert_eq!((plan.pages, plan.capacity), (2048, 65_536));
        assert!(prefill_stage_plan(
            PrefillStageShape {
                kv: shape.kv + 1,
                ..shape
            },
            exact
        )
        .is_none());
        let padded = prefill_stage_plan(
            PrefillStageShape {
                kv: shape.kv + 1,
                ..shape
            },
            65 * PREFILL_STAGE_MIB,
        )
        .unwrap();
        assert_eq!((padded.pages, padded.capacity), (2049, 65_568));
        let largest = PrefillStageShape {
            kv: PREFILL_STAGE_MAX_KV,
            ..shape
        };
        assert!(prefill_stage_plan(largest, 256 * PREFILL_STAGE_MIB).is_none());
        assert!(prefill_stage_plan(largest, 257 * PREFILL_STAGE_MIB).is_some());
    }

    #[test]
    fn prefill_stage_policy_declines_disabled_and_unmeasured_shapes() {
        let shape = measured_shape();
        assert!(prefill_stage_plan(shape, 0).is_none());
        assert!(prefill_stage_plan(shape, usize::MAX).is_some());
        for other in [
            PrefillStageShape { batch: 4, ..shape },
            PrefillStageShape { heads: 5, ..shape },
            PrefillStageShape {
                kv_heads: 2,
                ..shape
            },
            PrefillStageShape {
                head_dim: 128,
                ..shape
            },
            PrefillStageShape {
                query: PREFILL_STAGE_QUERY - 1,
                ..shape
            },
            PrefillStageShape {
                actual_query: PREFILL_STAGE_QUERY - 1,
                ..shape
            },
            PrefillStageShape {
                kv: PREFILL_STAGE_MIN_KV - 1,
                ..shape
            },
            PrefillStageShape {
                kv: PREFILL_STAGE_MAX_KV + 1,
                ..shape
            },
        ] {
            assert!(prefill_stage_plan(other, usize::MAX).is_none());
        }
    }

    #[test]
    fn prefill_stage_alignment_preserves_legal_unaligned_cache_views() {
        for key_offset in [0, 2, 4, 6, 8] {
            for value_offset in [0, 2, 4, 6, 8] {
                assert_eq!(
                    staged_packed_aligned(0x1000 + key_offset, 0x2000 + value_offset),
                    key_offset % PREFILL_STAGE_PACKED_ALIGNMENT == 0
                        && value_offset % PREFILL_STAGE_PACKED_ALIGNMENT == 0,
                );
            }
        }
    }
}

#[cfg(all(test, has_v100))]
mod tests {
    use super::*;
    use candle_core::DType;

    const MAX_ABS_TOLERANCE: f32 = 2e-3;
    const INT8_M64_MAX_ABS_TOLERANCE: f32 = 2e-2;
    const INT8_PREFILL_TEST_BATCH: usize = 4;
    const MIN_COSINE: f32 = 0.999;
    // ISSUE-0007 in 1Cat: the unfixed sS/sP alias race was nondeterministic at D=128, q=512, kv=4096.
    const RACE_Q_LEN: usize = 512;
    const RACE_KV_LEN: usize = 4096;
    const RACE_HEAD_DIM: usize = 128;
    const RACE_REPEATS: usize = 5;

    #[test]
    fn m64_prefill_policy_keeps_unqualified_paths_on_original_geometry() {
        assert!(m64_prefill_eligible(256, true, None, false, false));
        for head_dim in [64, 128] {
            assert!(!m64_prefill_eligible(head_dim, true, None, false, false));
        }
        assert!(!m64_prefill_eligible(256, false, None, false, false));
        assert!(!m64_prefill_eligible(256, true, Some(13), false, false));
        assert!(!m64_prefill_eligible(256, true, None, true, false));
        assert!(!m64_prefill_eligible(256, true, None, false, true));
        for offset in [0, 2, 4, 6, 8] {
            assert_eq!(m64_value_aligned(0x1000 + offset * 2), offset % 8 == 0);
        }
    }

    #[test]
    fn int8_m64_prefill_policy_is_default_off_and_format_specific() {
        assert_ne!(INT8_M64_PREFILL_ENV, M64_PREFILL_ENV);
        assert!(!int8_m64_prefill_eligible(false, true, 256));
        assert!(!int8_m64_prefill_eligible(true, false, 256));
        for head_dim in [64, 128] {
            assert!(!int8_m64_prefill_eligible(true, true, head_dim));
        }
        assert!(int8_m64_prefill_eligible(true, true, 256));
    }

    struct Case {
        batch: usize,
        heads: usize,
        kv_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        causal: bool,
        window_left: Option<usize>,
    }

    fn values(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn f16_tensor(shape: (usize, usize, usize, usize), seed: u64, dev: &Device) -> Result<Tensor> {
        let (a, b, c, d) = shape;
        Tensor::from_vec(values(a * b * c * d, seed), shape, &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(dev)
    }

    fn reference(case: &Case, q: &[f32], k: &[f32], v: &[f32], scale: f32) -> Vec<f32> {
        let Case {
            batch,
            heads,
            kv_heads,
            q_len,
            kv_len,
            head_dim,
            causal,
            window_left,
        } = *case;
        let group = heads / kv_heads;
        let prefix = kv_len.saturating_sub(q_len);
        let mut out = vec![0f32; batch * heads * q_len * head_dim];
        for b in 0..batch {
            for h in 0..heads {
                let kv_h = h / group;
                for m in 0..q_len {
                    let q_pos = prefix + m;
                    let q_row = &q[((b * heads + h) * q_len + m) * head_dim..][..head_dim];
                    let visible = |n: usize| {
                        (!causal || n <= q_pos) && window_left.is_none_or(|w| n + w >= q_pos)
                    };
                    let scores: Vec<Option<f32>> = (0..kv_len)
                        .map(|n| {
                            visible(n).then(|| {
                                let k_row = &k[((b * kv_heads + kv_h) * kv_len + n) * head_dim..]
                                    [..head_dim];
                                q_row.iter().zip(k_row).map(|(x, y)| x * y).sum::<f32>() * scale
                            })
                        })
                        .collect();
                    let max = scores
                        .iter()
                        .flatten()
                        .fold(f32::NEG_INFINITY, |a, &s| a.max(s));
                    let weights: Vec<f32> = scores
                        .iter()
                        .map(|s| s.map_or(0.0, |s| (s - max).exp()))
                        .collect();
                    let total: f32 = weights.iter().sum();
                    let out_row = &mut out[((b * heads + h) * q_len + m) * head_dim..][..head_dim];
                    for (n, w) in weights.iter().enumerate() {
                        let v_row =
                            &v[((b * kv_heads + kv_h) * kv_len + n) * head_dim..][..head_dim];
                        for (o, x) in out_row.iter_mut().zip(v_row) {
                            *o += w / total * x;
                        }
                    }
                }
            }
        }
        out
    }

    fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn paged_prefill_matches_dense_with_permuted_pages_and_ragged_queries() -> Result<()> {
        const BATCH: usize = 4;
        const HEADS: usize = 4;
        const Q_MAX: usize = 63;
        const KV_MAX: usize = 191;
        const QUERY_LENS: [usize; BATCH] = [33, 7, 1, Q_MAX];
        const KV_LENS: [usize; BATCH] = [99, 64, 33, KV_MAX];
        let dev = Device::new_cuda(0)?;
        if !v100_flash_prefill_available(&dev) {
            candle_core::bail!("paged prefill test needs an SM70 build and GPU");
        }
        let width = KV_MAX.div_ceil(V100_FLASH_PREFILL_PAGE_SIZE);
        let pages = BATCH * width + 1;
        let table_values = (0..BATCH * width)
            .map(|index| u32::try_from(pages - 1 - index).unwrap())
            .collect::<Vec<_>>();
        for head_dim in V100_FLASH_PREFILL_HEAD_DIMS {
            for kv_heads in [1, 2] {
                let q = f16_tensor((BATCH, HEADS, Q_MAX, head_dim), 51, &dev)?;
                let k = f16_tensor((BATCH, kv_heads, KV_MAX, head_dim), 52, &dev)?;
                let v = f16_tensor((BATCH, kv_heads, KV_MAX, head_dim), 53, &dev)?;
                let key_cache = Tensor::full(
                    f32::NAN,
                    (
                        pages,
                        kv_heads,
                        head_dim / F16_PER_VECTOR,
                        V100_FLASH_PREFILL_PAGE_SIZE,
                        F16_PER_VECTOR,
                    ),
                    &dev,
                )?
                .to_dtype(DType::F16)?;
                let value_cache = Tensor::full(
                    f32::NAN,
                    (pages, kv_heads, head_dim, V100_FLASH_PREFILL_PAGE_SIZE),
                    &dev,
                )?
                .to_dtype(DType::F16)?;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let mut want = Vec::with_capacity(BATCH * HEADS * Q_MAX * head_dim);
                for batch in 0..BATCH {
                    let query_len = QUERY_LENS[batch];
                    let kv_len = KV_LENS[batch];
                    let q_seq = q.narrow(0, batch, 1)?.narrow(2, 0, query_len)?;
                    let k_seq = k.narrow(0, batch, 1)?.narrow(2, 0, kv_len)?;
                    let v_seq = v.narrow(0, batch, 1)?.narrow(2, 0, kv_len)?;
                    let slots = (0..kv_len)
                        .map(|token| {
                            let page =
                                table_values[batch * width + token / V100_FLASH_PREFILL_PAGE_SIZE];
                            i64::from(page) * V100_FLASH_PREFILL_PAGE_SIZE as i64
                                + (token % V100_FLASH_PREFILL_PAGE_SIZE) as i64
                        })
                        .collect::<Vec<_>>();
                    crate::cuda::reshape_and_cache(
                        &k_seq
                            .transpose(1, 2)?
                            .contiguous()?
                            .reshape((kv_len, kv_heads, head_dim))?,
                        &v_seq
                            .transpose(1, 2)?
                            .contiguous()?
                            .reshape((kv_len, kv_heads, head_dim))?,
                        None,
                        None,
                        &key_cache,
                        &value_cache,
                        &Tensor::from_vec(slots, (kv_len,), &dev)?,
                    )?;
                    let actual = host_f32(&v100_flash_prefill(
                        &q_seq, &k_seq, &v_seq, scale, true, None,
                    )?)?;
                    let first_value = host_f32(&v_seq.narrow(2, 0, 1)?)?;
                    for head in 0..HEADS {
                        for row in 0..Q_MAX {
                            let source = if row < query_len {
                                &actual[(head * query_len + row) * head_dim..][..head_dim]
                            } else {
                                let kv_head = head / (HEADS / kv_heads);
                                &first_value[kv_head * head_dim..][..head_dim]
                            };
                            want.extend_from_slice(source);
                        }
                    }
                }
                for table_dtype in [DType::U32, DType::I32] {
                    let tables =
                        Tensor::from_vec(table_values.clone(), (BATCH, width), &Device::Cpu)?
                            .to_dtype(table_dtype)?
                            .to_device(&dev)?;
                    let got = host_f32(&v100_flash_prefill_paged(&V100PagedFlashPrefill {
                        query: &q,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        block_tables: &tables,
                        query_lens: &QUERY_LENS,
                        kv_lens: &KV_LENS,
                        softmax_scale: scale,
                    })?)?;
                    assert!(got.iter().all(|value| value.is_finite()));
                    let max_abs = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("[v100] native paged D={head_dim} kv_heads={kv_heads} table={table_dtype:?}: max_abs={max_abs:.2e}");
                    assert!(max_abs <= MAX_ABS_TOLERANCE);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_paged_prefill_matches_stored_cache_with_ragged_queries() -> Result<()> {
        check_int8_paged_case(63, [33, 7, 1, 63], [99, 64, 33, 191])
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_m64_prefill_matches_original_at_tile_boundaries() -> Result<()> {
        check_int8_paged_case(128, [64, 65, 127, 128], [129, 193, 256, 257])
    }

    fn check_int8_paged_case(
        q_max: usize,
        query_lens: [usize; INT8_PREFILL_TEST_BATCH],
        kv_lens: [usize; INT8_PREFILL_TEST_BATCH],
    ) -> Result<()> {
        use crate::cuda::{v100_int8_kv_write, V100Int8KvWrite};
        use crate::int8_kv::{
            PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_GROUP_SIZE, INT8_KV_HEAD_DIM,
            INT8_KV_ROW_BYTES, INT8_KV_SCALE_OFFSET,
        };
        use half::f16;

        const BATCH: usize = INT8_PREFILL_TEST_BATCH;
        const HEADS: usize = 4;
        const POISON_PAYLOAD: u8 = i8::MAX as u8;
        const CACHE_BYTE_OFFSETS: [(usize, usize); 6] =
            [(0, 0), (2, 2), (4, 4), (6, 6), (0, 2), (2, 0)];

        let dev = Device::new_cuda(0)?;
        if !v100_flash_prefill_available(&dev) {
            candle_core::bail!("INT8 paged prefill test needs an SM70 build and GPU");
        }
        let kv_max = *kv_lens.iter().max().unwrap();
        let width = kv_max.div_ceil(INT8_KV_BLOCK_SIZE);
        let pages = BATCH * width + 1;
        let table_values = (0..BATCH * width)
            .map(|index| u32::try_from(pages - 1 - index).unwrap())
            .collect::<Vec<_>>();
        for kv_heads in [1, 2] {
            let layout = PackedInt8KvLayout {
                pages,
                heads: kv_heads,
            };
            let q = f16_tensor((BATCH, HEADS, q_max, INT8_KV_HEAD_DIM), 61, &dev)?;
            let k = f16_tensor((BATCH, kv_heads, kv_max, INT8_KV_HEAD_DIM), 62, &dev)?;
            let v = f16_tensor((BATCH, kv_heads, kv_max, INT8_KV_HEAD_DIM), 63, &dev)?;
            let mut poison =
                vec![POISON_PAYLOAD; pages * kv_heads * INT8_KV_BLOCK_SIZE * INT8_KV_ROW_BYTES];
            for row in poison.chunks_exact_mut(INT8_KV_ROW_BYTES) {
                for scale in row[INT8_KV_SCALE_OFFSET..].chunks_exact_mut(size_of::<f16>()) {
                    scale.copy_from_slice(&f16::NAN.to_bits().to_ne_bytes());
                }
            }
            let key_cache = Tensor::from_vec(poison.clone(), layout.shape(), &dev)?;
            let value_cache = Tensor::from_vec(poison, layout.shape(), &dev)?;
            for batch in 0..BATCH {
                let kv_len = kv_lens[batch];
                let slots = (0..kv_len)
                    .map(|token| {
                        let page = table_values[batch * width + token / INT8_KV_BLOCK_SIZE];
                        i64::from(page) * INT8_KV_BLOCK_SIZE as i64
                            + (token % INT8_KV_BLOCK_SIZE) as i64
                    })
                    .collect::<Vec<_>>();
                let keys = k
                    .narrow(0, batch, 1)?
                    .narrow(2, 0, kv_len)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((kv_len, kv_heads, INT8_KV_HEAD_DIM))?;
                let values = v
                    .narrow(0, batch, 1)?
                    .narrow(2, 0, kv_len)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((kv_len, kv_heads, INT8_KV_HEAD_DIM))?;
                let slots = Tensor::from_vec(slots, (kv_len,), &dev)?;
                v100_int8_kv_write(&V100Int8KvWrite {
                    key: &keys,
                    value: &values,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    slot_mapping: &slots,
                })?;
            }
            let stored_keys = key_cache.flatten_all()?.to_vec1::<u8>()?;
            let stored_values = value_cache.flatten_all()?.to_vec1::<u8>()?;
            let stored_sequence = |cache: &[u8], batch: usize| -> Result<Tensor> {
                let kv_len = kv_lens[batch];
                let mut decoded = Vec::with_capacity(kv_heads * kv_len * INT8_KV_HEAD_DIM);
                for head in 0..kv_heads {
                    for token in 0..kv_len {
                        let page =
                            table_values[batch * width + token / INT8_KV_BLOCK_SIZE] as usize;
                        let offset = layout.row_offset(page, head, token % INT8_KV_BLOCK_SIZE);
                        let row = &cache[offset..offset + INT8_KV_ROW_BYTES];
                        for dim in 0..INT8_KV_HEAD_DIM {
                            let scale_offset =
                                INT8_KV_SCALE_OFFSET + dim / INT8_KV_GROUP_SIZE * size_of::<f16>();
                            let scale = f16::from_bits(u16::from_ne_bytes([
                                row[scale_offset],
                                row[scale_offset + 1],
                            ]));
                            decoded.push(f16::from_f32(
                                ((row[dim] as i8 as f32) * scale.to_f32())
                                    .clamp(f16::MIN.to_f32(), f16::MAX.to_f32()),
                            ));
                        }
                    }
                }
                Tensor::from_vec(decoded, (1, kv_heads, kv_len, INT8_KV_HEAD_DIM), &dev)
            };
            let scale = 1.0 / (INT8_KV_HEAD_DIM as f32).sqrt();
            let mut want = Vec::with_capacity(BATCH * HEADS * q_max * INT8_KV_HEAD_DIM);
            for batch in 0..BATCH {
                let query_len = query_lens[batch];
                let query = q.narrow(0, batch, 1)?.narrow(2, 0, query_len)?;
                let keys = stored_sequence(&stored_keys, batch)?;
                let values = stored_sequence(&stored_values, batch)?;
                let actual = host_f32(&v100_flash_prefill(
                    &query, &keys, &values, scale, true, None,
                )?)?;
                let first_value = host_f32(&values.narrow(2, 0, 1)?)?;
                for head in 0..HEADS {
                    for row in 0..q_max {
                        let source = if row < query_len {
                            &actual[(head * query_len + row) * INT8_KV_HEAD_DIM..]
                                [..INT8_KV_HEAD_DIM]
                        } else {
                            let kv_head = head / (HEADS / kv_heads);
                            &first_value[kv_head * INT8_KV_HEAD_DIM..][..INT8_KV_HEAD_DIM]
                        };
                        want.extend_from_slice(source);
                    }
                }
            }
            let mut aligned_references = [None, None];
            for (key_offset, value_offset) in CACHE_BYTE_OFFSETS {
                let shifted_cache = |bytes: &[u8], cache_offset: usize| -> Result<Tensor> {
                    let mut storage = vec![0u8; cache_offset];
                    storage.extend_from_slice(bytes);
                    Tensor::from_vec(storage, (cache_offset + bytes.len(),), &dev)?
                        .narrow(0, cache_offset, bytes.len())?
                        .reshape(layout.shape())
                };
                let shifted_keys = shifted_cache(&stored_keys, key_offset)?;
                let shifted_values = shifted_cache(&stored_values, value_offset)?;
                assert_eq!(shifted_keys.layout().start_offset(), key_offset);
                assert_eq!(shifted_values.layout().start_offset(), value_offset);
                for table_dtype in [DType::U32, DType::I32] {
                    let tables =
                        Tensor::from_vec(table_values.clone(), (BATCH, width), &Device::Cpu)?
                            .to_dtype(table_dtype)?
                            .to_device(&dev)?;
                    let ctx = V100PagedFlashPrefill {
                        query: &q,
                        key_cache: &shifted_keys,
                        value_cache: &shifted_values,
                        block_tables: &tables,
                        query_lens: &query_lens,
                        kv_lens: &kv_lens,
                        softmax_scale: scale,
                    };
                    for int8_m64 in [false, true] {
                        let got = host_f32(&run_paged_flash_prefill(&ctx, true, int8_m64)?)?;
                        assert!(got.iter().all(|value| value.is_finite()));
                        let got_bits = got.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                        let reference = &mut aligned_references[usize::from(int8_m64)];
                        match reference.as_ref() {
                            Some(reference) => assert_eq!(&got_bits, reference),
                            None => *reference = Some(got_bits),
                        }
                        let max_abs = got
                            .iter()
                            .zip(&want)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        eprintln!("[v100] INT8 native paged m64={int8_m64} kv_heads={kv_heads} table={table_dtype:?} key_offset={key_offset} value_offset={value_offset}: max_abs={max_abs:.2e}");
                        let tolerance = if int8_m64 {
                            INT8_M64_MAX_ABS_TOLERANCE
                        } else {
                            MAX_ABS_TOLERANCE
                        };
                        assert!(max_abs <= tolerance);
                    }
                }
            }
        }
        Ok(())
    }

    fn check(case: Case, dev: &Device) -> Result<()> {
        let q = f16_tensor((case.batch, case.heads, case.q_len, case.head_dim), 1, dev)?;
        let k = f16_tensor(
            (case.batch, case.kv_heads, case.kv_len, case.head_dim),
            2,
            dev,
        )?;
        let v = f16_tensor(
            (case.batch, case.kv_heads, case.kv_len, case.head_dim),
            3,
            dev,
        )?;
        let scale = 1.0 / (case.head_dim as f32).sqrt();

        let got = host_f32(&v100_flash_prefill(
            &q,
            &k,
            &v,
            scale,
            case.causal,
            case.window_left,
        )?)?;
        let want = reference(&case, &host_f32(&q)?, &host_f32(&k)?, &host_f32(&v)?, scale);

        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let dot: f32 = got.iter().zip(&want).map(|(a, b)| a * b).sum();
        let norm = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>().sqrt();
        let cosine = dot / (norm(&got) * norm(&want));
        eprintln!(
            "[v100] D={} heads={}/{} causal={} window={:?} q_len={} kv_len={}: max_abs={max_abs:.2e} cosine={cosine:.6}",
            case.head_dim,
            case.heads,
            case.kv_heads,
            case.causal,
            case.window_left,
            case.q_len,
            case.kv_len
        );
        assert!(
            max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
            "D={} causal={} window={:?} q_len={} kv_len={}: max_abs={max_abs} cosine={cosine}",
            case.head_dim,
            case.causal,
            case.window_left,
            case.q_len,
            case.kv_len
        );
        Ok(())
    }

    fn sm70_device() -> Option<Device> {
        let device = Device::new_cuda(0).ok()?;
        v100_flash_prefill_available(&device).then_some(device)
    }

    #[test]
    fn matches_cpu_reference() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let cases = [
            Case {
                batch: 2,
                heads: 4,
                kv_heads: 4,
                q_len: 37,
                kv_len: 37,
                head_dim: 64,
                causal: true,
                window_left: None,
            },
            Case {
                batch: 1,
                heads: 8,
                kv_heads: 2,
                q_len: 19,
                kv_len: 83,
                head_dim: 128,
                causal: true,
                window_left: None,
            },
            Case {
                batch: 2,
                heads: 4,
                kv_heads: 1,
                q_len: 70,
                kv_len: 70,
                head_dim: 256,
                causal: false,
                window_left: None,
            },
            Case {
                batch: 1,
                heads: 4,
                kv_heads: 2,
                q_len: 400,
                kv_len: 400,
                head_dim: 128,
                causal: true,
                window_left: Some(63),
            },
            Case {
                batch: 3,
                heads: 2,
                kv_heads: 2,
                q_len: 129,
                kv_len: 300,
                head_dim: 64,
                causal: true,
                window_left: None,
            },
            Case {
                batch: 1,
                heads: 4,
                kv_heads: 4,
                q_len: 97,
                kv_len: 97,
                head_dim: 256,
                causal: true,
                window_left: Some(31),
            },
            Case {
                batch: 1,
                heads: 2,
                kv_heads: 1,
                q_len: 1,
                kv_len: 50,
                head_dim: 128,
                causal: true,
                window_left: None,
            },
        ];
        for case in cases {
            check(case, &dev)?;
        }
        Ok(())
    }

    #[test]
    fn block_sparse_matches_cpu_reference() -> Result<()> {
        // QSA shapes per TP4 rank: 6 query heads over one kv head of 256, 4-key blocks.
        const HEADS: usize = 6;
        const LEN: usize = 150;
        const D: usize = 256;
        const RATIO: usize = 4;
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let words = LEN.div_ceil(RATIO).div_ceil(32);
        let selected = |m: usize, blk: usize| (m * 7 + blk * 13) % 3 != 0;
        let mut bits = vec![0u32; LEN * words];
        for m in 0..LEN {
            for blk in 0..LEN.div_ceil(RATIO) {
                if selected(m, blk) {
                    bits[m * words + blk / 32] |= 1 << (blk % 32);
                }
            }
        }
        let bits = Tensor::from_vec(bits, (LEN, words), &Device::Cpu)?.to_device(&dev)?;
        let q = f16_tensor((1, HEADS, LEN, D), 7, &dev)?;
        let k = f16_tensor((1, 1, LEN, D), 8, &dev)?;
        let v = f16_tensor((1, 1, LEN, D), 9, &dev)?;
        let scale = 1.0 / (D as f32).sqrt();
        let got = host_f32(&v100_flash_prefill_block_sparse(
            &q,
            &k,
            &v,
            scale,
            &V100BlockSelect {
                bits: &bits,
                ratio: RATIO,
            },
        )?)?;

        let (qh, kh, vh) = (host_f32(&q)?, host_f32(&k)?, host_f32(&v)?);
        let mut want = vec![0f32; HEADS * LEN * D];
        for h in 0..HEADS {
            for m in 0..LEN {
                let tail = (m + 1) / RATIO * RATIO;
                let visible = |n: usize| n <= m && (n >= tail || selected(m, n / RATIO));
                let q_row = &qh[(h * LEN + m) * D..][..D];
                let scores: Vec<Option<f32>> = (0..LEN)
                    .map(|n| {
                        visible(n).then(|| {
                            q_row
                                .iter()
                                .zip(&kh[n * D..][..D])
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                * scale
                        })
                    })
                    .collect();
                let max = scores
                    .iter()
                    .flatten()
                    .fold(f32::NEG_INFINITY, |a, &s| a.max(s));
                let weights: Vec<f32> = scores
                    .iter()
                    .map(|s| s.map_or(0.0, |s| (s - max).exp()))
                    .collect();
                let total: f32 = weights.iter().sum();
                let out = &mut want[(h * LEN + m) * D..][..D];
                for (n, w) in weights.iter().enumerate() {
                    for (o, x) in out.iter_mut().zip(&vh[n * D..][..D]) {
                        *o += w / total * x;
                    }
                }
            }
        }
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("[v100] block-sparse prefill D={D} len={LEN}: max_abs={max_abs:.2e}");
        assert!(max_abs <= MAX_ABS_TOLERANCE, "max_abs={max_abs}");
        Ok(())
    }

    #[test]
    fn repeated_runs_are_bitwise_identical() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let q = f16_tensor((1, 8, RACE_Q_LEN, RACE_HEAD_DIM), 4, &dev)?;
        let k = f16_tensor((1, 8, RACE_KV_LEN, RACE_HEAD_DIM), 5, &dev)?;
        let v = f16_tensor((1, 8, RACE_KV_LEN, RACE_HEAD_DIM), 6, &dev)?;
        let scale = 1.0 / (RACE_HEAD_DIM as f32).sqrt();
        let first = host_f32(&v100_flash_prefill(&q, &k, &v, scale, true, None)?)?;
        for _ in 0..RACE_REPEATS {
            assert_eq!(
                first,
                host_f32(&v100_flash_prefill(&q, &k, &v, scale, true, None)?)?
            );
        }
        Ok(())
    }
}
