//! SM70 launches of the GLM-5.3 NVFP4 routed experts (`cuda/v100/glm5_moe_nvfp4.cu`): the fused clamped-SwiGLU decode
//! over mistralrs-quant's lane-major expert stacks, and the elementwise pieces of the grouped prefill path.

use core::ffi::c_void;
use std::{
    collections::HashSet,
    sync::{OnceLock, RwLock},
};

use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor, TensorId,
};
use mistralrs_quant::QuantMethod;

/// Routes the fused decode takes; past it the prefill kernels or grouped GEMMs run.
pub const DECODE_MAX_ROUTES: usize = 512;
// The kernels read activation rows as 16-byte vectors.
const X_ALIGN_HALVES: usize = 8;
const DECODE_TILE_BYTES: usize = 32;
const NVFP4_WORD_BYTES: usize = 4;
pub(crate) const GLM5_ROUTE_TOPK: usize = 8;
pub(crate) const MAX_ROUTE_EXPERTS: usize = 384;

static FAST_PACKED_WEIGHTS: OnceLock<RwLock<HashSet<TensorId>>> = OnceLock::new();

fn fast_packed_registry() -> &'static RwLock<HashSet<TensorId>> {
    FAST_PACKED_WEIGHTS.get_or_init(|| RwLock::new(HashSet::new()))
}

pub(crate) fn register_fast_packed(weight: &Tensor) {
    fast_packed_registry()
        .write()
        .expect("nvfp4 fast-pack registry write lock")
        .insert(weight.id());
}

pub(crate) fn unregister_fast_packed(weight: &Tensor) {
    if let Some(reg) = FAST_PACKED_WEIGHTS.get() {
        if let Ok(mut guard) = reg.write() {
            guard.remove(&weight.id());
        }
    }
}

pub(crate) fn is_fast_packed(layer: &dyn QuantMethod) -> bool {
    let Some((weight, _, _)) = layer.v100_nvfp4_experts() else {
        return false;
    };
    FAST_PACKED_WEIGHTS.get().is_some_and(|reg| {
        reg.read()
            .expect("nvfp4 fast-pack registry read lock")
            .contains(&weight.id())
    })
}

mod ffi {
    use core::ffi::c_void;

    /// Index 0/1/2 of the expert arrays is gate/up/down.
    #[repr(C)]
    pub(super) struct Glm5Nvfp4DecodeArgs {
        pub(super) x: *const c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const u8; 3],
        pub(super) global_scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared_out: *const c_void,
        pub(super) act: *mut c_void,
        pub(super) ys: *mut c_void,
        pub(super) tiles: *mut c_void,
        pub(super) num_tiles: *mut i32,
        pub(super) out: *mut c_void,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) swiglu_limit: f32,
        pub(super) expert_base: i32,
        pub(super) expert_stride: i32,
        pub(super) fast_pack: i32,
    }

    #[repr(C)]
    pub(super) struct Glm5Nvfp4BlockArgs {
        pub(super) x: *const c_void,
        pub(super) router_w: *const u16,
        pub(super) router_bias: *const f32,
        pub(super) shared_gate: *const c_void,
        pub(super) shared_up: *const c_void,
        pub(super) shared_down: *const c_void,
        pub(super) shared_gate_q: *const u8,
        pub(super) shared_gate_s: *const c_void,
        pub(super) shared_up_q: *const u8,
        pub(super) shared_up_s: *const c_void,
        pub(super) shared_down_q: *const u8,
        pub(super) shared_down_s: *const c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const u8; 3],
        pub(super) global_scales: [*const f32; 3],
        pub(super) logits: *mut f32,
        pub(super) shared_act: *mut c_void,
        pub(super) shared_out: *mut c_void,
        pub(super) act: *mut c_void,
        pub(super) ys: *mut c_void,
        pub(super) tiles: *mut c_void,
        pub(super) num_tiles: *mut i32,
        pub(super) ids: *mut u32,
        pub(super) topk_weights: *mut f32,
        pub(super) route_counter: *mut u32,
        pub(super) out: *mut c_void,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) shared_inter: i32,
        pub(super) route_scale: f32,
        pub(super) swiglu_limit: f32,
        pub(super) expert_base: i32,
        pub(super) local_experts: i32,
        pub(super) expert_stride: i32,
        pub(super) fast_pack: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_nvfp4_block_supported(
            experts: i32,
            topk: i32,
            hidden: i32,
            inter: i32,
            shared_inter: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_glm5_nvfp4_moe_block(
            args: *const Glm5Nvfp4BlockArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_nvfp4_moe_block_chain(
            args: *const Glm5Nvfp4BlockArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_nvfp4_decode_supported(
            topk: i32,
            hidden: i32,
            inter: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_glm5_nvfp4_moe_decode(
            args: *const Glm5Nvfp4DecodeArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_route_sum(
            ys: *const c_void,
            weights: *const f32,
            shared: *const c_void,
            out: *mut c_void,
            tokens: i32,
            topk: i32,
            cols: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_nvfp4_fast_pack_inplace(
            words: *mut u32,
            count: usize,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_nvfp4_fast_unpack_inplace(
            words: *mut u32,
            count: usize,
            stream: i64,
        ) -> i32;
        #[cfg(test)]
        pub(super) fn mistralrs_v100_glm5_nvfp4_fast_decode_parity(
            words: *const u32,
            scales: *const u8,
            ref_out: *mut u32,
            fast_out: *mut u32,
            count: usize,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_fused_route_swiglu_f16(
            fused: *const c_void,
            bias: *const f32,
            ids: *mut u32,
            weights: *mut f32,
            shared_act: *mut c_void,
            tokens: i32,
            experts: i32,
            shared_inter: i32,
            route_scale: f32,
            swiglu_limit: f32,
            stream: i64,
        ) -> i32;
    }
}

fn dev_ptr(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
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
        DType::F16 => ptr!(half::f16),
        DType::BF16 => ptr!(half::bf16),
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::U8 => ptr!(u8),
        DType::F8E4M3 => ptr!(float8::F8E4M3),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

/// A tensor made or reshaped for this call, kept alive by an open graph capture.
fn call_ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    dev_ptr(t)
}

fn stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

fn fast_path(device: &Device) -> bool {
    device.is_cuda() && crate::v100::enabled()
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3 NVFP4 {what} failed with CUDA status {status}");
    }
    Ok(())
}

fn f16_rows(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F16)?.contiguous()?;
    if x.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
        Ok(x)
    } else {
        x.copy()
    }
}

/// One projection stack as the kernels read it: lane-major `weight [e, n, k / 2]`, `scales [e, n, k / 16]` e4m3 and
/// `global_scales [e, n]` f32.
struct Stack<'a> {
    weight: &'a Tensor,
    scales: &'a Tensor,
    global_scales: &'a Tensor,
}

fn stack(layer: &dyn QuantMethod) -> Option<Stack<'_>> {
    layer
        .v100_nvfp4_experts()
        .map(|(weight, scales, global_scales)| Stack {
            weight,
            scales,
            global_scales,
        })
}

/// The routed experts' lane-major stacks and their intermediate width, checked against `hidden`.
struct Routed<'a> {
    stacks: [Stack<'a>; 3],
    experts: usize,
    inter: usize,
    fast_pack: bool,
}

impl<'a> Routed<'a> {
    fn new(
        gate: &'a dyn QuantMethod,
        up: &'a dyn QuantMethod,
        down: &'a dyn QuantMethod,
        hidden: usize,
    ) -> Result<Option<Self>> {
        let (Some(gate_s), Some(up_s), Some(down_s)) = (stack(gate), stack(up), stack(down)) else {
            return Ok(None);
        };
        let fp_g = is_fast_packed(gate);
        if fp_g != is_fast_packed(up) || fp_g != is_fast_packed(down) {
            return Ok(None);
        }
        let (experts, inter, gate_k) = gate_s.weight.dims3()?;
        let (down_experts, down_n, down_k) = down_s.weight.dims3()?;
        if gate_k * 2 != hidden
            || up_s.weight.dims() != gate_s.weight.dims()
            || down_experts != experts
            || down_n != hidden
            || down_k * 2 != inter
        {
            candle_core::bail!(
                "GLM-5.3 NVFP4 experts gate {:?} / down {:?} do not fit hidden {hidden}",
                gate_s.weight.dims(),
                down_s.weight.dims()
            );
        }
        Ok(Some(Self {
            stacks: [gate_s, up_s, down_s],
            experts,
            inter,
            fast_pack: fp_g,
        }))
    }

    fn ptrs(&self) -> Result<StackPtrs> {
        let mut ptrs = StackPtrs {
            weight: [std::ptr::null(); 3],
            scales: [std::ptr::null(); 3],
            global_scales: [std::ptr::null(); 3],
        };
        for (i, s) in self.stacks.iter().enumerate() {
            ptrs.weight[i] = dev_ptr(s.weight)? as *const u8;
            ptrs.scales[i] = dev_ptr(s.scales)? as *const u8;
            ptrs.global_scales[i] = dev_ptr(s.global_scales)? as *const f32;
        }
        Ok(ptrs)
    }
}

fn grouped_scratch(
    dev: &Device,
    tokens: usize,
    topk: usize,
    hidden: usize,
) -> Result<(*mut c_void, *mut c_void, *mut i32)> {
    if tokens <= 1
        || crate::models::glm5_next::tuning::glm5_next_tuning().rows
            == crate::models::glm5_next::tuning::DecodeRows::Exact
    {
        return Ok((
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ));
    }
    let routes = tokens * topk;
    let (ys, meta) = unsafe {
        (
            Tensor::empty((routes, hidden), DType::F16, dev)?,
            Tensor::empty(((routes + 1) * DECODE_TILE_BYTES,), DType::U8, dev)?,
        )
    };
    let ys_ptr = call_ptr(&ys)? as *mut c_void;
    let meta_base = call_ptr(&meta)?;
    let num_tiles = meta_base as *mut i32;
    let tiles = (meta_base + DECODE_TILE_BYTES as u64) as *mut c_void;
    Ok((ys_ptr, tiles, num_tiles))
}

struct StackPtrs {
    weight: [*const u8; 3],
    scales: [*const u8; 3],
    global_scales: [*const f32; 3],
}

/// One GLM MoE call: the expert stacks, `x [tokens, hidden]`, `ids` u32 and `weights` f32 `[tokens, topk]`, and the
/// shared expert output `[tokens, hidden]` added after the routed sum.
pub struct Glm5Nvfp4Moe<'a> {
    pub gate: &'a dyn QuantMethod,
    pub up: &'a dyn QuantMethod,
    pub down: &'a dyn QuantMethod,
    pub x: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub shared: &'a Tensor,
    pub swiglu_limit: f32,
    pub expert_base: usize,
    pub expert_stride: usize,
}

/// `sum_k weights[t, k] * down(swiglu(gate(x_t), up(x_t))) + shared[t]` in two launches as `[tokens, hidden]` f16;
/// `None` past [`DECODE_MAX_ROUTES`] or for stacks or shapes the fused kernels don't take.
pub fn moe_decode(m: &Glm5Nvfp4Moe<'_>) -> Result<Option<Tensor>> {
    let (tokens, hidden) = m.x.dims2()?;
    let (_, topk) = m.ids.dims2()?;
    if tokens * topk > DECODE_MAX_ROUTES || !fast_path(m.x.device()) {
        return Ok(None);
    }
    let Some(routed) = Routed::new(m.gate, m.up, m.down, hidden)? else {
        return Ok(None);
    };
    let inter = routed.inter;
    if m.weights.dims() != m.ids.dims() || m.shared.dims() != [tokens, hidden] {
        candle_core::bail!(
            "GLM-5.3 NVFP4 MoE got x {:?}, routes {:?} / {:?}, shared {:?}",
            m.x.dims(),
            m.ids.dims(),
            m.weights.dims(),
            m.shared.dims()
        );
    }
    if !unsafe {
        ffi::mistralrs_v100_glm5_nvfp4_decode_supported(topk as i32, hidden as i32, inter as i32)
    } {
        return Ok(None);
    }
    let dev = m.x.device();
    let x = f16_rows(m.x)?;
    let ids = m.ids.contiguous()?;
    let weights = m.weights.to_dtype(DType::F32)?.contiguous()?;
    let shared = m.shared.to_dtype(DType::F16)?.contiguous()?;
    // Safety: the gate/up kernel writes every route row of `act`, the down kernel every row of `out`.
    let (act, out) = unsafe {
        (
            Tensor::empty((tokens * topk, inter), DType::F16, dev)?,
            Tensor::empty((tokens, hidden), DType::F16, dev)?,
        )
    };
    let (ys, tiles, num_tiles) = grouped_scratch(dev, tokens, topk, hidden)?;
    let p = routed.ptrs()?;
    let args = ffi::Glm5Nvfp4DecodeArgs {
        x: call_ptr(&x)? as *const c_void,
        weight: p.weight,
        scales: p.scales,
        global_scales: p.global_scales,
        ids: call_ptr(&ids)? as *const u32,
        topk_weights: call_ptr(&weights)? as *const f32,
        shared_out: call_ptr(&shared)? as *const c_void,
        act: call_ptr(&act)? as *mut c_void,
        ys,
        tiles,
        num_tiles,
        out: call_ptr(&out)? as *mut c_void,
        tokens: tokens as i32,
        experts: routed.experts as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        swiglu_limit: m.swiglu_limit,
        expert_base: m.expert_base as i32,
        expert_stride: m.expert_stride as i32,
        fast_pack: i32::from(routed.fast_pack),
    };
    check(
        unsafe { ffi::mistralrs_v100_glm5_nvfp4_moe_decode(&args, stream(dev)?) },
        "MoE decode",
    )?;
    Ok(Some(out))
}

/// The dense weights of a decode block: the bf16 router `[experts, hidden]` and its `[experts]` f32 correction bias, the
/// shared expert's f16 gate and up `[shared_inter, hidden]` and down `[hidden, shared_inter]`, all contiguous.
pub struct Glm5Nvfp4Dense<'a> {
    pub router: &'a Tensor,
    pub bias: &'a Tensor,
    pub shared_gate: &'a Tensor,
    pub shared_up: &'a Tensor,
    pub shared_down: &'a Tensor,
    pub shared_w8: Option<&'a [(Tensor, Tensor); 3]>,
}

/// The launch sequence of a decode block: three fused launches (the top-k runs in the last router block, the shared down
/// as trailing rows of the routed gate/up grid), or the five separate kernels they replaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5Nvfp4BlockPlan {
    #[default]
    Fused,
    Chain,
}

/// The zeroed u32 `[1]` a block's fused router epilogue counts finished blocks in; the kernel resets it every launch.
pub fn new_route_counter(device: &Device) -> Result<Tensor> {
    Tensor::zeros((1,), DType::U32, device)
}

/// One whole decode MoE block for `x [tokens, hidden]`: routing (top-`topk` of sigmoid + bias, normalized, times
/// `route_scale`), routed experts and the shared expert. `route_counter` comes from [`new_route_counter`] and must not
/// be shared by blocks that run at the same time.
pub struct Glm5Nvfp4Block<'a> {
    pub gate: &'a dyn QuantMethod,
    pub up: &'a dyn QuantMethod,
    pub down: &'a dyn QuantMethod,
    pub dense: Glm5Nvfp4Dense<'a>,
    pub x: &'a Tensor,
    pub route_counter: &'a Tensor,
    pub plan: Glm5Nvfp4BlockPlan,
    pub topk: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub expert_base: usize,
    pub expert_stride: usize,
}

/// The block as `(out [tokens, hidden] f16, weights f32, ids u32 [tokens, topk])`; `None` past [`DECODE_MAX_ROUTES`] or
/// for shapes the kernels don't take.
pub fn moe_block_decode(b: &Glm5Nvfp4Block<'_>) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let (tokens, hidden) = b.x.dims2()?;
    if tokens * b.topk > DECODE_MAX_ROUTES || !fast_path(b.x.device()) {
        return Ok(None);
    }
    let Some(routed) = Routed::new(b.gate, b.up, b.down, hidden)? else {
        return Ok(None);
    };
    let inter = routed.inter;
    let d = &b.dense;
    let (experts, router_k) = d.router.dims2()?;
    let (shared_inter, shared_k) = d.shared_gate.dims2()?;
    if router_k != hidden
        || d.bias.dims() != [experts]
        || shared_k != hidden
        || d.shared_up.dims() != d.shared_gate.dims()
        || d.shared_down.dims() != [hidden, shared_inter]
        || d.router.dtype() != DType::BF16
        || d.bias.dtype() != DType::F32
        || b.route_counter.dtype() != DType::U32
        || b.route_counter.elem_count() != 1
        || [d.shared_gate, d.shared_up, d.shared_down]
            .iter()
            .any(|t| t.dtype() != DType::F16)
    {
        candle_core::bail!(
            "GLM-5.3 NVFP4 block got router {:?}, shared gate {:?} / down {:?} for hidden {hidden}",
            d.router.dims(),
            d.shared_gate.dims(),
            d.shared_down.dims()
        );
    }
    if !unsafe {
        ffi::mistralrs_v100_glm5_nvfp4_block_supported(
            experts as i32,
            b.topk as i32,
            hidden as i32,
            inter as i32,
            shared_inter as i32,
        )
    } {
        return Ok(None);
    }
    let dev = b.x.device();
    let x = f16_rows(b.x)?;
    // Safety: the front kernel writes every logit and shared activation, the routing kernel every id and weight, the
    // shared down every row of `shared_out`, gate/up every route row of `act` and down every row of `out`.
    let (logits, shared_act, shared_out, act, ids, weights, out) = unsafe {
        (
            Tensor::empty((tokens, experts), DType::F32, dev)?,
            Tensor::empty((tokens, shared_inter), DType::F16, dev)?,
            Tensor::empty((tokens, hidden), DType::F16, dev)?,
            Tensor::empty((tokens * b.topk, inter), DType::F16, dev)?,
            Tensor::empty((tokens, b.topk), DType::U32, dev)?,
            Tensor::empty((tokens, b.topk), DType::F32, dev)?,
            Tensor::empty((tokens, hidden), DType::F16, dev)?,
        )
    };
    let (ys, tiles, num_tiles) = grouped_scratch(dev, tokens, b.topk, hidden)?;
    let p = routed.ptrs()?;
    let (shared_gate_q, shared_gate_s, shared_up_q, shared_up_s, shared_down_q, shared_down_s) =
        if let Some([(gq, gs), (uq, us), (dq, ds)]) = d.shared_w8 {
            (
                dev_ptr(gq)? as *const u8,
                dev_ptr(gs)? as *const c_void,
                dev_ptr(uq)? as *const u8,
                dev_ptr(us)? as *const c_void,
                dev_ptr(dq)? as *const u8,
                dev_ptr(ds)? as *const c_void,
            )
        } else {
            (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            )
        };
    let args = ffi::Glm5Nvfp4BlockArgs {
        x: call_ptr(&x)? as *const c_void,
        router_w: dev_ptr(d.router)? as *const u16,
        router_bias: dev_ptr(d.bias)? as *const f32,
        shared_gate: dev_ptr(d.shared_gate)? as *const c_void,
        shared_up: dev_ptr(d.shared_up)? as *const c_void,
        shared_down: dev_ptr(d.shared_down)? as *const c_void,
        shared_gate_q,
        shared_gate_s,
        shared_up_q,
        shared_up_s,
        shared_down_q,
        shared_down_s,
        weight: p.weight,
        scales: p.scales,
        global_scales: p.global_scales,
        logits: call_ptr(&logits)? as *mut f32,
        shared_act: call_ptr(&shared_act)? as *mut c_void,
        shared_out: call_ptr(&shared_out)? as *mut c_void,
        act: call_ptr(&act)? as *mut c_void,
        ys,
        tiles,
        num_tiles,
        ids: call_ptr(&ids)? as *mut u32,
        topk_weights: call_ptr(&weights)? as *mut f32,
        route_counter: dev_ptr(b.route_counter)? as *mut u32,
        out: call_ptr(&out)? as *mut c_void,
        tokens: tokens as i32,
        experts: experts as i32,
        topk: b.topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        shared_inter: shared_inter as i32,
        route_scale: b.route_scale,
        swiglu_limit: b.swiglu_limit,
        expert_base: b.expert_base as i32,
        local_experts: routed.experts as i32,
        expert_stride: b.expert_stride as i32,
        fast_pack: i32::from(routed.fast_pack),
    };
    let status = match b.plan {
        Glm5Nvfp4BlockPlan::Fused => unsafe {
            ffi::mistralrs_v100_glm5_nvfp4_moe_block(&args, stream(dev)?)
        },
        Glm5Nvfp4BlockPlan::Chain => unsafe {
            ffi::mistralrs_v100_glm5_nvfp4_moe_block_chain(&args, stream(dev)?)
        },
    };
    check(status, "MoE block")?;
    Ok(Some((out, weights, ids)))
}

/// `silu(min(gate, limit)) * clamp(up, -limit, limit)` of f16 projections in one pass; `None` off CUDA or f16.
pub fn clamped_swiglu(gate: &Tensor, up: &Tensor, limit: f32) -> Result<Option<Tensor>> {
    super::glm5_dense::v100_silu_mul_clamped(gate, up, limit)
}

/// [`clamped_swiglu`] over a merged `[..., 2 * inter]` f16 `[gate | up]` projection without slicing copies.
pub fn clamped_swiglu_packed(gate_up: &Tensor, limit: f32) -> Result<Option<Tensor>> {
    super::glm5_dense::v100_silu_mul_clamped_packed(gate_up, limit)
}

/// `sum_k weights[t, k] * ys[t, k, :] + shared[t, :]` for f16 `ys [tokens, topk, cols]`; `None` off CUDA or f16.
pub fn route_sum(ys: &Tensor, weights: &Tensor, shared: &Tensor) -> Result<Option<Tensor>> {
    let (tokens, topk, cols) = ys.dims3()?;
    if !fast_path(ys.device())
        || ys.dtype() != DType::F16
        || weights.dims() != [tokens, topk]
        || shared.dims() != [tokens, cols]
        || !cols.is_multiple_of(2)
    {
        return Ok(None);
    }
    let ys = ys.contiguous()?;
    let weights = weights.to_dtype(DType::F32)?.contiguous()?;
    let shared = shared.to_dtype(DType::F16)?.contiguous()?;
    // Safety: the kernel writes every element.
    let out = unsafe { Tensor::empty((tokens, cols), DType::F16, ys.device())? };
    check(
        unsafe {
            ffi::mistralrs_v100_glm5_route_sum(
                call_ptr(&ys)? as *const c_void,
                call_ptr(&weights)? as *const f32,
                call_ptr(&shared)? as *const c_void,
                call_ptr(&out)? as *mut c_void,
                tokens as i32,
                topk as i32,
                cols as i32,
                stream(ys.device())?,
            )
        },
        "route sum",
    )?;
    Ok(Some(out))
}

/// In-place SM70 nibble repacking of a contiguous lane-major NVFP4 `U8` weight tensor.
pub(crate) fn fast_pack_weight_inplace(weight: &Tensor) -> Result<bool> {
    if !fast_path(weight.device())
        || weight.dtype() != DType::U8
        || !weight.is_contiguous()
        || !weight.elem_count().is_multiple_of(NVFP4_WORD_BYTES)
    {
        return Ok(false);
    }
    let ptr = dev_ptr(weight)?;
    if !ptr.is_multiple_of(NVFP4_WORD_BYTES as u64) {
        return Ok(false);
    }
    let count = weight.elem_count() / NVFP4_WORD_BYTES;
    check(
        unsafe {
            ffi::mistralrs_v100_glm5_nvfp4_fast_pack_inplace(
                ptr as *mut u32,
                count,
                stream(weight.device())?,
            )
        },
        "nvfp4 fast pack",
    )?;
    Ok(true)
}

/// Exact in-place inverse of [`fast_pack_weight_inplace`].
pub(crate) fn fast_unpack_weight_inplace(weight: &Tensor) -> Result<()> {
    let ptr = dev_ptr(weight)?;
    let count = weight.elem_count() / NVFP4_WORD_BYTES;
    check(
        unsafe {
            ffi::mistralrs_v100_glm5_nvfp4_fast_unpack_inplace(
                ptr as *mut u32,
                count,
                stream(weight.device())?,
            )
        },
        "nvfp4 fast unpack",
    )
}

#[cfg(test)]
pub(crate) fn fast_decode_parity_gpu(words: &Tensor, scales: &Tensor) -> Result<(Tensor, Tensor)> {
    let count = words.elem_count();
    let dev = words.device();
    let ref_out = unsafe { Tensor::empty((count, 4), DType::U32, dev)? };
    let fast_out = unsafe { Tensor::empty((count, 4), DType::U32, dev)? };
    check(
        unsafe {
            ffi::mistralrs_v100_glm5_nvfp4_fast_decode_parity(
                dev_ptr(words)? as *const u32,
                dev_ptr(scales)? as *const u8,
                dev_ptr(&ref_out)? as *mut u32,
                dev_ptr(&fast_out)? as *mut u32,
                count,
                stream(dev)?,
            )
        },
        "nvfp4 fast decode parity",
    )?;
    Ok((ref_out, fast_out))
}

/// Fused top-8 routing + clamped SwiGLU on `[tokens, experts + 2 * shared_inter]` f16 output of the merged
/// `[router; shared_gate; shared_up]` GEMM, returning `(weights [tokens, 8] f32, ids [tokens, 8] u32, shared_act [tokens, shared_inter] f16)`.
pub(crate) fn fused_route_swiglu_f16(
    fused: &Tensor,
    bias: &Tensor,
    experts: usize,
    shared_inter: usize,
    route_scale: f32,
    swiglu_limit: f32,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let (tokens, width) = fused.dims2()?;
    if !fast_path(fused.device())
        || fused.dtype() != DType::F16
        || bias.dtype() != DType::F32
        || bias.dims() != [experts]
        || experts < GLM5_ROUTE_TOPK
        || experts > MAX_ROUTE_EXPERTS
        || shared_inter == 0
        || width != experts + 2 * shared_inter
    {
        return Ok(None);
    }
    let dev = fused.device();
    let fused = fused.contiguous()?;
    let bias = bias.contiguous()?;
    // Safety: the kernel writes every route slot and shared activation element.
    let (ids, weights, shared_act) = unsafe {
        (
            Tensor::empty((tokens, GLM5_ROUTE_TOPK), DType::U32, dev)?,
            Tensor::empty((tokens, GLM5_ROUTE_TOPK), DType::F32, dev)?,
            Tensor::empty((tokens, shared_inter), DType::F16, dev)?,
        )
    };
    check(
        unsafe {
            ffi::mistralrs_v100_glm5_fused_route_swiglu_f16(
                call_ptr(&fused)? as *const c_void,
                dev_ptr(&bias)? as *const f32,
                call_ptr(&ids)? as *mut u32,
                call_ptr(&weights)? as *mut f32,
                call_ptr(&shared_act)? as *mut c_void,
                tokens as i32,
                experts as i32,
                shared_inter as i32,
                route_scale,
                swiglu_limit,
                stream(dev)?,
            )
        },
        "fused route+swiglu",
    )?;
    Ok(Some((weights, ids, shared_act)))
}
