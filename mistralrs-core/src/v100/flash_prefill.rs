//! Routes prompt attention to the SM70 flash prefill kernel when it reproduces `Sdpa` exactly.
//! Masks stay `Custom`; the masker records plain causal mask ids so `Sdpa` can spot them arriving unchanged.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device, Result, Tensor, TensorId};
use mistralrs_paged_attn::{
    v100_flash_prefill, v100_flash_prefill_available, v100_flash_prefill_paged,
    V100PagedFlashPrefill, V100_FLASH_PREFILL_HEAD_DIMS, V100_FLASH_PREFILL_MAX_BATCH_HEADS,
    V100_FLASH_PREFILL_PAGE_SIZE,
};
use mistralrs_quant::log::once_log_info;

use crate::attention::{sliding_window_left, AttentionMask, SdpaParams};
use crate::pipeline::text_models_inputs_processor::FlashParams;

const DISABLE_ENV: &str = "MISTRALRS_V100_FLASH_PREFILL";
const PAGED_PREFILL_ENV: &str = "MISTRALRS_V100_PAGED_FLASH_PREFILL";
const STANDARD_CACHE_PACK: usize = 8;
// Covers the masks of several in-flight forwards; ids are never reused, so stale entries just age out.
const REGISTRY_CAPACITY: usize = 64;

#[derive(Clone, Copy)]
struct CausalMaskSpec {
    id: TensorId,
    sliding_window: Option<usize>,
}

static CAUSAL_MASKS: Mutex<VecDeque<CausalMaskSpec>> = Mutex::new(VecDeque::new());
static PAGED_PREFILL_ENABLED: OnceLock<bool> = OnceLock::new();

pub(crate) fn enabled_on(device: &Device) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    super::enabled()
        && *ENABLED.get_or_init(|| std::env::var(DISABLE_ENV).as_deref() != Ok("0"))
        && v100_flash_prefill_available(device)
}

#[derive(Clone, Copy)]
pub(crate) struct PagedCausalPrefill<'a> {
    pub query: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub query_lens: &'a [usize],
    pub kv_lens: &'a [usize],
    pub attention_mask: &'a AttentionMask,
    pub flash_params: Option<&'a FlashParams>,
    pub sdpa_params: &'a SdpaParams,
    pub causal: bool,
    pub has_noncausal_mm_context: bool,
}

pub(crate) fn try_run_paged(ctx: PagedCausalPrefill<'_>) -> Result<Option<Tensor>> {
    let enabled = *PAGED_PREFILL_ENABLED
        .get_or_init(|| std::env::var(PAGED_PREFILL_ENV).as_deref() == Ok("1"));
    if !enabled {
        return Ok(None);
    }
    // The causal masker normally returns `CausalFlash`, but a few long-context
    // Qwen paths retain a registered plain-causal tensor.  That tensor carries
    // no extra semantics, so the native page reader can consume it safely.
    let registered_causal = match ctx.attention_mask {
        AttentionMask::Custom(mask) => is_registered_full_causal_mask(mask),
        _ => false,
    };
    if !ctx.causal
        || (ctx.attention_mask.is_custom() && !registered_causal)
        || ctx.has_noncausal_mm_context
        || ctx.flash_params.is_some_and(|params| params.packed)
        || ctx.sdpa_params.sinks.is_some()
        || ctx.sdpa_params.softcap.is_some()
        || ctx.sdpa_params.sliding_window.is_some()
        || !enabled_on(ctx.query.device())
    {
        return Ok(None);
    }
    let [batch, heads, q_max, head_dim] = *ctx.query.dims() else {
        return Ok(None);
    };
    let [pages, kv_heads, parts, block_size, pack] = *ctx.key_cache.dims() else {
        return Ok(None);
    };
    let [table_batch, table_width] = *ctx.block_tables.dims() else {
        return Ok(None);
    };
    if pages == 0
        || block_size != V100_FLASH_PREFILL_PAGE_SIZE
        || pack != STANDARD_CACHE_PACK
        || parts.checked_mul(pack) != Some(head_dim)
        || ctx.value_cache.dims() != [pages, kv_heads, head_dim, block_size]
        || !V100_FLASH_PREFILL_HEAD_DIMS.contains(&head_dim)
        || kv_heads == 0
        || heads == 0
        || heads % kv_heads != 0
        || batch == 0
        || batch
            .checked_mul(heads)
            .is_none_or(|n| n > V100_FLASH_PREFILL_MAX_BATCH_HEADS)
        || ctx.sdpa_params.n_kv_groups != heads / kv_heads
        || table_batch != batch
        || [
            ctx.query.dtype(),
            ctx.key_cache.dtype(),
            ctx.value_cache.dtype(),
        ] != [DType::F16; 3]
        || !matches!(ctx.block_tables.dtype(), DType::I32 | DType::U32)
        || !ctx.key_cache.layout().is_contiguous()
        || !ctx.value_cache.layout().is_contiguous()
        || ctx.key_cache.layout().start_offset() % pack != 0
        || ctx.query_lens.len() != batch
        || ctx.kv_lens.len() != batch
        || !ctx.query_lens.iter().any(|&len| len > 1)
        || ctx
            .query_lens
            .iter()
            .zip(ctx.kv_lens)
            .any(|(&q, &kv)| q == 0 || q > q_max || kv < q || kv.div_ceil(block_size) > table_width)
        || [ctx.key_cache, ctx.value_cache, ctx.block_tables]
            .iter()
            .any(|tensor| !ctx.query.device().same_device(tensor.device()))
    {
        return Ok(None);
    }
    let output = v100_flash_prefill_paged(&V100PagedFlashPrefill {
        query: ctx.query,
        key_cache: ctx.key_cache,
        value_cache: ctx.value_cache,
        block_tables: ctx.block_tables,
        query_lens: ctx.query_lens,
        kv_lens: ctx.kv_lens,
        softmax_scale: ctx.sdpa_params.softmax_scale,
    })?;
    once_log_info("[v100] SM70 native paged causal prefill is active");
    Ok(Some(output))
}

/// Records `mask`, built by the causal masker without `force_custom`, as plain causal attention.
pub(crate) fn register_causal_mask(mask: &Tensor, sliding_window: Option<usize>) {
    if mask.dtype() != DType::F16 || !enabled_on(mask.device()) {
        return;
    }
    let mut masks = CAUSAL_MASKS.lock().unwrap();
    if masks.len() == REGISTRY_CAPACITY {
        masks.pop_front();
    }
    masks.push_back(CausalMaskSpec {
        id: mask.id(),
        sliding_window,
    });
}

/// Carries a registered mask's spec over to its copy on another device, which gets a fresh tensor id.
pub(crate) fn register_mask_copy(original: &Tensor, copy: &Tensor) {
    if copy.id() == original.id() {
        return;
    }
    if let Some(sliding_window) = registered_sliding_window(original) {
        register_causal_mask(copy, sliding_window);
    }
}

fn registered_sliding_window(mask: &Tensor) -> Option<Option<usize>> {
    let id = mask.id();
    CAUSAL_MASKS
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|spec| spec.id == id)
        .map(|spec| spec.sliding_window)
}

pub(crate) fn is_registered_full_causal_mask(mask: &Tensor) -> bool {
    registered_sliding_window(mask) == Some(None)
}

#[derive(Clone, Copy)]
pub(crate) struct GatheredCausalPrefill<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub query_lens: &'a [usize],
    pub kv_lens: &'a [usize],
    pub attention_mask: &'a AttentionMask,
    pub flash_params: Option<&'a FlashParams>,
    pub sdpa_params: &'a SdpaParams,
    pub causal: bool,
    pub has_noncausal_mm_context: bool,
}

pub(crate) fn try_run_gathered(ctx: GatheredCausalPrefill<'_>) -> Result<Option<Tensor>> {
    let (batch, heads, q_max, head_dim) = ctx.query.dims4()?;
    let (total_kv, kv_heads, k_head_dim) = ctx.key.dims3()?;
    if !ctx.causal
        || ctx.attention_mask.is_custom()
        || ctx.has_noncausal_mm_context
        || ctx.flash_params.is_some_and(|params| params.packed)
        || ctx.sdpa_params.sinks.is_some()
        || ctx.sdpa_params.softcap.is_some()
        || ctx.sdpa_params.sliding_window.is_some()
        || [ctx.query.dtype(), ctx.key.dtype(), ctx.value.dtype()] != [DType::F16; 3]
        || ctx.value.dims() != ctx.key.dims()
        || head_dim != k_head_dim
        || !V100_FLASH_PREFILL_HEAD_DIMS.contains(&head_dim)
        || kv_heads == 0
        || heads % kv_heads != 0
        || heads > V100_FLASH_PREFILL_MAX_BATCH_HEADS
        || ctx.sdpa_params.n_kv_groups != heads / kv_heads
        || ctx.query_lens.len() != batch
        || ctx.kv_lens.len() != batch
        || ctx.kv_lens.iter().sum::<usize>() != total_kv
        || !ctx.query_lens.iter().any(|&len| len > 1)
        || ctx
            .query_lens
            .iter()
            .zip(ctx.kv_lens)
            .any(|(&q_len, &kv_len)| q_len == 0 || q_len > q_max || kv_len < q_len)
        || !enabled_on(ctx.query.device())
    {
        return Ok(None);
    }

    let mut outputs = Vec::with_capacity(batch);
    let mut kv_start = 0;
    for (index, (&q_len, &kv_len)) in ctx.query_lens.iter().zip(ctx.kv_lens).enumerate() {
        let q = ctx.query.narrow(0, index, 1)?.narrow(2, 0, q_len)?;
        let k = ctx
            .key
            .narrow(0, kv_start, kv_len)?
            .unsqueeze(0)?
            .transpose(1, 2)?;
        let v = ctx
            .value
            .narrow(0, kv_start, kv_len)?
            .unsqueeze(0)?
            .transpose(1, 2)?;
        let mut output = v100_flash_prefill(&q, &k, &v, ctx.sdpa_params.softmax_scale, true, None)?;
        if q_len < q_max {
            // The prefix mask lets padded query rows see exactly key zero.
            let first_value = v.narrow(2, 0, 1)?;
            let padding = first_value
                .reshape((1, kv_heads, 1, 1, head_dim))?
                .broadcast_as((1, kv_heads, heads / kv_heads, q_max - q_len, head_dim))?
                .reshape((1, heads, q_max - q_len, head_dim))?;
            output = Tensor::cat(&[&output, &padding], 2)?;
        }
        outputs.push(output);
        kv_start += kv_len;
    }
    once_log_info("[v100] SM70 gathered causal prefill is active");
    Tensor::cat(&outputs, 0).map(Some)
}

/// `Some(output)` when the kernel computed exactly what `Sdpa` would have, `None` to fall through.
pub(crate) fn try_run(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &AttentionMask,
    flash_params: Option<&FlashParams>,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    let (batch, heads, q_len, head_dim) = q.dims4()?;
    let (_, kv_heads, kv_len, _) = k.dims4()?;
    if q_len <= 1
        || sdpa_params.sinks.is_some()
        || sdpa_params.softcap.is_some()
        || flash_params.is_some_and(|params| params.packed)
        || [q.dtype(), k.dtype(), v.dtype()] != [DType::F16; 3]
        || k.dim(3)? != head_dim
        || v.dim(3)? != head_dim
        || !V100_FLASH_PREFILL_HEAD_DIMS.contains(&head_dim)
        || kv_heads == 0
        || heads % kv_heads != 0
        || batch * heads > V100_FLASH_PREFILL_MAX_BATCH_HEADS
        || !enabled_on(q.device())
    {
        return Ok(None);
    }

    // `None` keeps the eager path's semantics: causal only when the caller says so, and no window.
    let (causal, sliding_window) = match mask {
        AttentionMask::None if sdpa_params.sliding_window.is_none() => {
            (flash_params.is_some_and(|params| params.causal), None)
        }
        AttentionMask::Custom(mask) if mask.dims() == [q_len, kv_len] && kv_len >= q_len => {
            match registered_sliding_window(mask) {
                Some(sliding_window) => (true, sliding_window),
                None => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    // A zero window masks every key in the eager mask; the kernel has no equivalent.
    if sliding_window == Some(0) {
        return Ok(None);
    }

    let out = v100_flash_prefill(
        q,
        k,
        v,
        sdpa_params.softmax_scale,
        causal,
        sliding_window_left(sliding_window),
    )?;
    once_log_info("[v100] SM70 flash prefill is active");
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::Sdpa;
    use crate::layers_masker::{CausalMaskConfig, CausalMasker};

    // The eager reference rounds scores to f16; a wrong offset or window shows up as errors near 0.1+.
    const EAGER_TOLERANCE: f32 = 2e-2;
    const BATCH: usize = 2;
    const HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 128;
    const Q_LEN: usize = 100;

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn registered_full_causal_guard_declines_unknown_and_windowed_masks() -> Result<()> {
        let device = sm70_device()
            .ok_or_else(|| candle_core::Error::msg("causal mask registry test requires SM70"))?;
        let plain = Tensor::zeros((2, 3), DType::F16, &device)?;
        let windowed = plain.copy()?;
        assert!(!is_registered_full_causal_mask(&plain));
        register_causal_mask(&plain, None);
        register_causal_mask(&windowed, Some(64));
        assert!(is_registered_full_causal_mask(&plain));
        assert!(!is_registered_full_causal_mask(&windowed));
        let copied = plain.copy()?;
        register_mask_copy(&plain, &copied);
        assert!(is_registered_full_causal_mask(&copied));
        Ok(())
    }

    fn random(shape: (usize, usize, usize, usize), dev: &Device) -> Result<Tensor> {
        Tensor::randn(0f32, 1f32, shape, dev)?.to_dtype(DType::F16)
    }

    fn sdpa_params(sliding_window: Option<usize>) -> SdpaParams {
        SdpaParams {
            n_kv_groups: HEADS / KV_HEADS,
            softcap: None,
            softmax_scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            sliding_window,
            sinks: None,
        }
    }

    fn sm70_device() -> Option<Device> {
        let device = Device::new_cuda(0).ok()?;
        enabled_on(&device).then_some(device)
    }

    #[test]
    fn registered_causal_masks_match_eager_attention() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        for (past, sliding_window) in [(0, None), (0, Some(64)), (37, None), (37, Some(50))] {
            let input_ids = Tensor::zeros((BATCH, Q_LEN), DType::U32, &dev)?;
            let offsets: &[usize] = &[past; BATCH];
            let mask = CausalMasker.make_causal_mask(
                &input_ids,
                &offsets,
                DType::F16,
                &CausalMaskConfig {
                    sliding_window,
                    force_custom: false,
                },
            )?;
            let AttentionMask::Custom(mask_tensor) = &mask else {
                panic!("the masker must keep returning a mask tensor");
            };
            let q = random((BATCH, HEADS, Q_LEN, HEAD_DIM), &dev)?;
            let k = random((BATCH, KV_HEADS, past + Q_LEN, HEAD_DIM), &dev)?;
            let v = random((BATCH, KV_HEADS, past + Q_LEN, HEAD_DIM), &dev)?;
            let params = sdpa_params(sliding_window);

            let kernel = try_run(&q, &k, &v, &mask, None, &params)?
                .expect("a registered causal mask must route to the v100 kernel");
            let eager = Sdpa.run_attention_noflash(&q, &k, &v, Some(mask_tensor), &params, true)?;
            let max_abs = (kernel.to_dtype(DType::F32)? - eager.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            eprintln!("[v100] routed vs eager past={past} window={sliding_window:?}: max_abs={max_abs:.2e}");
            assert!(
                max_abs <= EAGER_TOLERANCE,
                "past={past} window={sliding_window:?}: max_abs={max_abs}"
            );
        }
        Ok(())
    }

    #[test]
    fn foreign_masks_keep_the_eager_path() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let mask = AttentionMask::Custom(Tensor::zeros((Q_LEN, Q_LEN), DType::F16, &dev)?);
        let q = random((BATCH, HEADS, Q_LEN, HEAD_DIM), &dev)?;
        let k = random((BATCH, KV_HEADS, Q_LEN, HEAD_DIM), &dev)?;
        let v = random((BATCH, KV_HEADS, Q_LEN, HEAD_DIM), &dev)?;
        assert!(try_run(&q, &k, &v, &mask, None, &sdpa_params(None))?.is_none());
        Ok(())
    }

    #[test]
    fn registered_mask_copies_preserve_routing() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let input_ids = Tensor::zeros((BATCH, Q_LEN), DType::U32, &dev)?;
        let offsets: &[usize] = &[37; BATCH];
        let mask = CausalMasker.make_causal_mask(
            &input_ids,
            &offsets,
            DType::F16,
            &CausalMaskConfig::default(),
        )?;
        let AttentionMask::Custom(original) = &mask else {
            panic!("expected registered mask");
        };
        let copy = original.copy()?;
        assert_ne!(original.id(), copy.id());
        let q = random((BATCH, HEADS, Q_LEN, HEAD_DIM), &dev)?;
        let k = random((BATCH, KV_HEADS, Q_LEN + 37, HEAD_DIM), &dev)?;
        let v = random((BATCH, KV_HEADS, Q_LEN + 37, HEAD_DIM), &dev)?;
        let params = sdpa_params(None);
        let copied_mask = AttentionMask::Custom(copy.clone());
        assert!(try_run(&q, &k, &v, &copied_mask, None, &params)?.is_none());
        register_mask_copy(original, &copy);
        assert!(try_run(&q, &k, &v, &copied_mask, None, &params)?.is_some());
        Ok(())
    }
}
