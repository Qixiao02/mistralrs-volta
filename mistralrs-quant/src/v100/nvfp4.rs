//! NVFP4 routed experts on SM70 as weight-only W4A16, repacked once at load into lane-major tiles.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use candle_core::cuda::cudarc::driver::{result::stream as cu_stream, sys};
use candle_core::cuda_backend::{CudaDevice, CudaStorage};
use candle_core::{DType, Device, DeviceLocation, Result, Storage, Tensor};
use float8::F8E4M3;
use half::f16;

use super::device_ptr;
use super::gemv::{V100W8Linear, V100_DENSE_MAX_TOKENS};
use super::gguf::runtime::retain_graph_tensors;
use super::moe_front::MoeFront;
use crate::QuantMethod;

pub(crate) const K_ALIGN: usize = 32;
pub const GEMV_MAX_ROUTES: usize = 800;
pub const V100_MOE_FRONT_MAX_TOKENS: usize = 80;
pub const V100_MOE_SHARED_TC_HANDOFF_TOKENS: usize = 24;

const X_ALIGN_HALVES: usize = 8;
const W8_VEC_HALVES: usize = 8;
const DECODE_TILE_BYTES: usize = 32;
const MAX_DECODE_EXPERTS: usize = 1024;
const PREFILL_MAX_EXPERTS: usize = 1024;
const MERGE_ROW_ALIGN: usize = 8;
const PREFILL_WORKSPACE_INIT_TOKENS: usize = 20_480;
const PREFILL_WORKSPACE_MIN_COLS: usize = 640;
const PREFILL_WORKSPACE_WARM_MIN_FREE_BYTES: usize = 4 << 30;

mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;

    #[repr(C)]
    pub(super) struct Nvfp4MoeDecodeArgs {
        pub(super) x: *const core::ffi::c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const u8; 3],
        pub(super) global_scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared_out: *const core::ffi::c_void,
        pub(super) shared_gate_weight: *const core::ffi::c_void,
        pub(super) shared_gate: *mut core::ffi::c_void,
        pub(super) act: *mut core::ffi::c_void,
        pub(super) ys: *mut core::ffi::c_void,
        pub(super) tiles: *mut core::ffi::c_void,
        pub(super) num_tiles: *mut i32,
        pub(super) out: *mut core::ffi::c_void,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) expert_base: i32,
    }

    #[repr(C)]
    pub(super) struct Nvfp4MoePrefillArgs {
        pub(super) x: *const core::ffi::c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const u8; 3],
        pub(super) global_scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared_out: *const core::ffi::c_void,
        pub(super) shared_gate_weight: *const core::ffi::c_void,
        pub(super) shared_gate: *mut f32,
        pub(super) act: *mut core::ffi::c_void,
        pub(super) slice_buf: *mut f32,
        pub(super) expert_counts: *mut i32,
        pub(super) expert_bounds: *mut i32,
        pub(super) sorted_routes: *mut i32,
        pub(super) tile_expert: *mut i32,
        pub(super) tile_m_start: *mut i32,
        pub(super) tile_m_count: *mut i32,
        pub(super) num_tiles: *mut i32,
        pub(super) out: *mut core::ffi::c_void,
        pub(super) tokens: i32,
        pub(super) local_experts: i32,
        pub(super) expert_base: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) slice_buf_floats: i64,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_nvfp4_lane_major(
            weight: *const u8,
            scales: *const u8,
            weight_out: *mut u8,
            scales_out: *mut u8,
            rows: i64,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_weighted_route_sum(
            ys: *const core::ffi::c_void,
            weights: *const f32,
            shared_out: *const core::ffi::c_void,
            shared_gate_weight: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            tokens: i32,
            topk: i32,
            cols: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_moe_decode_supported(
            topk: i32,
            hidden: i32,
            inter: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_nvfp4_moe_decode(
            args: *const Nvfp4MoeDecodeArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_moe_prefill_slice_floats(
            tokens: i32,
            hidden: i32,
        ) -> i64;
        pub(super) fn mistralrs_v100_nvfp4_moe_prefill_max_tiles(
            routes: i32,
            local_experts: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_moe_prefill_fused(
            args: *const Nvfp4MoePrefillArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_moe_prefill_w13(
            args: *const Nvfp4MoePrefillArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_moe_prefill_w2_band(
            args: *const Nvfp4MoePrefillArgs,
            col_base: i32,
            col_count: i32,
            band_out: *mut core::ffi::c_void,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_nvfp4_split_merged_router_shared(
            merged: *const core::ffi::c_void,
            router_out: *mut core::ffi::c_void,
            act_out: *mut core::ffi::c_void,
            shared_gate_out: *mut f32,
            tokens: i32,
            merged_cols: i32,
            n_experts: i32,
            shared_inter: i32,
            stream: CUstream,
        ) -> i32;

        pub(super) fn mistralrs_v100_nvfp4_moe_gemv(
            x: *const core::ffi::c_void,
            x_per_route: i32,
            weight: *const u8,
            scales: *const u8,
            global_scales: *const f32,
            ids: *const u32,
            out: *mut core::ffi::c_void,
            routes: i32,
            topk: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;

        pub(super) fn mistralrs_v100_nvfp4_moe_gemm(
            x: *const core::ffi::c_void,
            x_per_route: i32,
            weight: *const u8,
            scales: *const u8,
            global_scales: *const f32,
            expert_bounds: *const i32,
            sorted_routes: *const i32,
            tile_offsets: *mut i32,
            out: *mut core::ffi::c_void,
            routes: i32,
            num_experts: i32,
            topk: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;

        pub(super) fn mistralrs_v100_nvfp4_moe_gate_up_gemm(
            x: *const core::ffi::c_void,
            gate_weight: *const u8,
            gate_scales: *const u8,
            gate_global: *const f32,
            up_weight: *const u8,
            up_scales: *const u8,
            up_global: *const f32,
            expert_bounds: *const i32,
            sorted_routes: *const i32,
            tile_offsets: *mut i32,
            out: *mut core::ffi::c_void,
            routes: i32,
            num_experts: i32,
            topk: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
    }
}

/// Fused MoE router + shared-expert decode helper for SM70 (`M <= 80`), handing off `shared_expert`
/// to `W8A16` (or `FP16`) Tensor Cores above [`V100_MOE_SHARED_TC_HANDOFF_TOKENS`].
#[derive(Clone, Debug)]
pub struct V100MoeDecodeFront {
    router_and_shared_f16: Tensor,
    router_w_f16: Tensor,
    shared_down_f16: Tensor,
    shared_gate_up_w8: Option<V100W8Linear>,
    shared_down_w8: Option<V100W8Linear>,
    router_shared_merged_f16: Option<Tensor>,
    n_experts: usize,
    shared_inter: usize,
}

impl V100MoeDecodeFront {
    pub fn new(
        router_weight: &Tensor,
        shared_gate: &Tensor,
        shared_up: &Tensor,
        shared_down: &Tensor,
    ) -> Result<Option<Self>> {
        Self::new_inner(router_weight, shared_gate, shared_up, shared_down, None)
    }

    pub fn new_with_shared_gate(
        router_weight: &Tensor,
        shared_gate: &Tensor,
        shared_up: &Tensor,
        shared_down: &Tensor,
        shared_expert_gate: &Tensor,
    ) -> Result<Option<Self>> {
        Self::new_inner(
            router_weight,
            shared_gate,
            shared_up,
            shared_down,
            Some(shared_expert_gate),
        )
    }

    fn new_inner(
        router_weight: &Tensor,
        shared_gate: &Tensor,
        shared_up: &Tensor,
        shared_down: &Tensor,
        shared_expert_gate: Option<&Tensor>,
    ) -> Result<Option<Self>> {
        if !super::sm70(router_weight.device())
            || [router_weight, shared_gate, shared_up, shared_down]
                .iter()
                .any(|t| t.dtype() != DType::F16)
        {
            return Ok(None);
        }
        let (Ok((n_experts, hidden)), Ok((shared_inter, sg_k))) =
            (router_weight.dims2(), shared_gate.dims2())
        else {
            return Ok(None);
        };
        if sg_k != hidden
            || n_experts == 0
            || shared_inter == 0
            || hidden == 0
            || !hidden.is_multiple_of(W8_VEC_HALVES)
            || !shared_inter.is_multiple_of(W8_VEC_HALVES)
            || shared_up.dims() != [shared_inter, hidden]
            || shared_down.dims() != [hidden, shared_inter]
        {
            return Ok(None);
        }
        let router_and_shared_f16 = Tensor::cat(&[router_weight, shared_gate, shared_up], 0)?;
        let router_w_f16 = router_and_shared_f16.narrow(0, 0, n_experts)?;
        let shared_down_f16 = shared_down.contiguous()?;
        let router_shared_merged_f16 = match shared_expert_gate {
            Some(sg)
                if sg.dtype() == DType::F16
                    && sg.elem_count() == hidden
                    && sg.device().same_device(router_weight.device()) =>
            {
                let sg_row = sg.reshape((1, hidden))?;
                let raw_rows = n_experts + 2 * shared_inter + 1;
                let pad_rows = raw_rows.next_multiple_of(MERGE_ROW_ALIGN) - raw_rows;
                let merged = if pad_rows > 0 {
                    let pad =
                        Tensor::zeros((pad_rows, hidden), DType::F16, router_weight.device())?;
                    Tensor::cat(&[&router_and_shared_f16, &sg_row, &pad], 0)?
                } else {
                    Tensor::cat(&[&router_and_shared_f16, &sg_row], 0)?
                };
                Some(merged)
            }
            _ => None,
        };
        let (shared_gate_up_w8, shared_down_w8) = if super::gemv::w8_enabled() {
            let gu_f16 = router_and_shared_f16.narrow(0, n_experts, 2 * shared_inter)?;
            (
                Some(V100W8Linear::from_weight(&gu_f16, None)?),
                Some(V100W8Linear::from_weight(&shared_down_f16, None)?),
            )
        } else {
            (None, None)
        };
        Ok(Some(Self {
            router_and_shared_f16,
            router_w_f16,
            shared_down_f16,
            shared_gate_up_w8,
            shared_down_w8,
            router_shared_merged_f16,
            n_experts,
            shared_inter,
        }))
    }

    /// Prefill static merged `[n_experts + 2*shared_inter + 1 (aligned 8), hidden]` projection (e.g. `[840, 2560]`).
    /// Returns `(router_logits, shared_out, shared_gate_prob_f32)`.
    pub fn forward_prefill_merged(
        &self,
        xs_flat: &Tensor,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let Some(merged) = &self.router_shared_merged_f16 else {
            return Ok(None);
        };
        if xs_flat.dtype() != DType::F16 {
            return Ok(None);
        }
        let out = xs_flat.matmul(&merged.t()?)?.contiguous()?;
        if let Device::Cuda(dev) = out.device() {
            let (tokens, merged_cols) = out.dims2()?;
            if tokens > 0 && !is_capturing(dev) {
                let (router_logits, act, shared_gate) = unsafe {
                    (
                        Tensor::empty((tokens, self.n_experts), DType::F16, out.device())?,
                        Tensor::empty((tokens, self.shared_inter), DType::F16, out.device())?,
                        Tensor::empty(tokens, DType::F32, out.device())?,
                    )
                };
                let st = unsafe {
                    ffi::mistralrs_v100_nvfp4_split_merged_router_shared(
                        device_ptr::<f16>(&out)? as *const core::ffi::c_void,
                        device_ptr::<f16>(&router_logits)? as *mut core::ffi::c_void,
                        device_ptr::<f16>(&act)? as *mut core::ffi::c_void,
                        device_ptr::<f32>(&shared_gate)? as *mut f32,
                        tokens as i32,
                        merged_cols as i32,
                        self.n_experts as i32,
                        self.shared_inter as i32,
                        dev.cuda_stream().cu_stream(),
                    )
                };
                if st != 0 {
                    candle_core::bail!(
                        "v100 split_merged_router_shared failed with CUDA status {st}"
                    );
                }
                let shared_out = act.matmul(&self.shared_down_f16.t()?)?;
                return Ok(Some((router_logits, shared_out, shared_gate)));
            }
        }
        let router_logits = out.narrow(1, 0, self.n_experts)?.contiguous()?;
        let gate_up = out
            .narrow(1, self.n_experts, 2 * self.shared_inter)?
            .contiguous()?;
        let shared_gate_logit = out
            .narrow(1, self.n_experts + 2 * self.shared_inter, 1)?
            .to_dtype(DType::F32)?;
        let shared_gate = candle_nn::ops::sigmoid(&shared_gate_logit)?.flatten_all()?;
        let gu_gate = gate_up.narrow(1, 0, self.shared_inter)?;
        let gu_up = gate_up.narrow(1, self.shared_inter, self.shared_inter)?;
        let act = (candle_nn::ops::silu(&gu_gate)? * gu_up)?;
        let shared_out = act.matmul(&self.shared_down_f16.t()?)?;
        Ok(Some((router_logits, shared_out, shared_gate)))
    }

    pub fn moe_forward_ep(
        gate: &dyn QuantMethod,
        up: &dyn QuantMethod,
        down: &dyn QuantMethod,
        x: &Tensor,
        indices: &Tensor,
        topk_weights: &Tensor,
        shared: Option<&SharedExpert>,
        expert_base: usize,
    ) -> Result<Option<Tensor>> {
        moe_decode_layers_ep(
            gate,
            up,
            down,
            x,
            indices,
            topk_weights,
            shared,
            expert_base,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_ep_col_bands(
        gate: &dyn QuantMethod,
        up: &dyn QuantMethod,
        down: &dyn QuantMethod,
        x: &Tensor,
        indices: &Tensor,
        topk_weights: &Tensor,
        shared: Option<&SharedExpert>,
        expert_base: usize,
        num_bands: usize,
        mut on_band_ready: impl FnMut(usize, u64, usize, sys::CUstream) -> Result<bool>,
    ) -> Result<bool> {
        fn stacked(layer: &dyn QuantMethod) -> Option<Experts<'_>> {
            layer
                .v100_nvfp4_experts()
                .map(|(weight, scales, global_scales)| Experts {
                    weight,
                    scales,
                    global_scales,
                })
        }
        let (Some(gate), Some(up), Some(down)) = (stacked(gate), stacked(up), stacked(down)) else {
            return Ok(false);
        };
        let mlp = ExpertMlp { gate, up, down };
        let (tokens, hidden) = x.dims2()?;
        let (_, topk) = indices.dims2()?;
        let (num_experts, inter, gate_k) = mlp.gate.weight.dims3()?;
        let (_, down_n, down_k) = mlp.down.weight.dims3()?;
        if num_bands == 0
            || !hidden.is_multiple_of(num_bands * K_ALIGN)
            || gate_k * 2 != hidden
            || mlp.up.weight.dims() != mlp.gate.weight.dims()
            || down_n != hidden
            || down_k * 2 != inter
            || topk_weights.dims() != indices.dims()
            || !inter.is_multiple_of(K_ALIGN)
            || num_experts > PREFILL_MAX_EXPERTS
            || !super::sm70(x.device())
        {
            return Ok(false);
        }
        let Device::Cuda(dev) = x.device() else {
            return Ok(false);
        };
        let precomputed_gate = match shared.and_then(|s| s.precomputed_gate) {
            Some(pg) if pg.dtype() == DType::F32 && pg.elem_count() == tokens => {
                Some(pg.contiguous()?)
            }
            _ => None,
        };
        let shared_pair = match shared {
            Some(s)
                if s.out.dims() == [tokens, hidden]
                    && s.gate_weight.elem_count() == hidden
                    && s.out.dtype() == DType::F16
                    && s.gate_weight.dtype() == DType::F16 =>
            {
                let gw = f16_rows(&s.gate_weight.reshape((1, 1, hidden))?)?;
                Some((s.out.contiguous()?, gw))
            }
            Some(_) => return Ok(false),
            None => None,
        };
        let band_cols = hidden / num_bands;
        let slice_floats = unsafe {
            ffi::mistralrs_v100_nvfp4_moe_prefill_slice_floats(tokens as i32, band_cols as i32)
        };
        if slice_floats <= 0 {
            return Ok(false);
        }
        let routes = tokens * topk;
        let max_tiles = unsafe {
            ffi::mistralrs_v100_nvfp4_moe_prefill_max_tiles(routes as i32, num_experts as i32)
        } as usize;
        let slice_floats_usize = slice_floats as usize;
        let x_f16 = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
        let indices = indices.contiguous()?;
        let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
        let band_out = unsafe { Tensor::empty((tokens, band_cols), DType::F16, x.device())? };
        let spec = PrefillWorkspaceSpec {
            tokens,
            routes,
            inter,
            num_experts,
            cols: band_cols,
            max_tiles,
            slice_floats: slice_floats_usize,
        };
        let capturing = is_capturing(dev);
        let mut lease = if capturing {
            None
        } else {
            Some(PrefillWorkspaceLease::checkout(x.device(), spec)?)
        };
        let capture_ws = if capturing {
            Some(PrefillWorkspace::allocate(x.device(), spec)?)
        } else {
            None
        };
        let ws = lease
            .as_ref()
            .map(PrefillWorkspaceLease::get)
            .or(capture_ws.as_ref())
            .expect("prefill workspace");
        if capturing {
            retain_graph_tensors([
                &x_f16,
                &indices,
                &topk_weights,
                &ws.act,
                &ws.slice_buf,
                &ws.expert_counts,
                &ws.expert_bounds,
                &ws.sorted_routes,
                &ws.tile_expert,
                &ws.tile_m_start,
                &ws.tile_m_count,
                &ws.num_tiles,
                &ws.shared_gate,
                &band_out,
                mlp.gate.weight,
                mlp.gate.scales,
                mlp.gate.global_scales,
                mlp.up.weight,
                mlp.up.scales,
                mlp.up.global_scales,
                mlp.down.weight,
                mlp.down.scales,
                mlp.down.global_scales,
            ])?;
            if let Some((ref s_out, ref s_gw)) = shared_pair {
                retain_graph_tensors([s_out, s_gw])?;
            }
            if let Some(ref pg) = precomputed_gate {
                retain_graph_tensors([pg])?;
            }
        }
        let experts = [&mlp.gate, &mlp.up, &mlp.down];
        let mut weight = [std::ptr::null(); 3];
        let mut scales = [std::ptr::null(); 3];
        let mut global_scales = [std::ptr::null(); 3];
        for (i, e) in experts.iter().enumerate() {
            weight[i] = device_ptr::<u8>(e.weight)? as *const u8;
            scales[i] = device_ptr::<F8E4M3>(e.scales)? as *const u8;
            global_scales[i] = device_ptr::<f32>(e.global_scales)? as *const f32;
        }
        let band_ptr = device_ptr::<f16>(&band_out)?;
        let (sg_weight_ptr, sg_buf_ptr) = match (&shared_pair, &precomputed_gate) {
            (Some(_), Some(pg)) => (std::ptr::null(), device_ptr::<f32>(pg)? as *mut f32),
            (Some((_, s_gw)), None) => (
                device_ptr::<f16>(s_gw)? as *const core::ffi::c_void,
                device_ptr::<f32>(&ws.shared_gate)? as *mut f32,
            ),
            (None, _) => (std::ptr::null(), std::ptr::null_mut()),
        };
        let args = ffi::Nvfp4MoePrefillArgs {
            x: device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
            weight,
            scales,
            global_scales,
            ids: device_ptr::<u32>(&indices)? as *const u32,
            topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
            shared_out: shared_pair
                .as_ref()
                .map_or(Ok(0), |(s_out, _)| device_ptr::<f16>(s_out))?
                as *const core::ffi::c_void,
            shared_gate_weight: sg_weight_ptr,
            shared_gate: sg_buf_ptr,
            act: device_ptr::<f16>(&ws.act)? as *mut core::ffi::c_void,
            slice_buf: device_ptr::<f32>(&ws.slice_buf)? as *mut f32,
            expert_counts: device_ptr::<u32>(&ws.expert_counts)? as *mut i32,
            expert_bounds: device_ptr::<u32>(&ws.expert_bounds)? as *mut i32,
            sorted_routes: device_ptr::<u32>(&ws.sorted_routes)? as *mut i32,
            tile_expert: device_ptr::<u32>(&ws.tile_expert)? as *mut i32,
            tile_m_start: device_ptr::<u32>(&ws.tile_m_start)? as *mut i32,
            tile_m_count: device_ptr::<u32>(&ws.tile_m_count)? as *mut i32,
            num_tiles: device_ptr::<u32>(&ws.num_tiles)? as *mut i32,
            out: band_ptr as *mut core::ffi::c_void,
            tokens: tokens as i32,
            local_experts: num_experts as i32,
            expert_base: expert_base as i32,
            topk: topk as i32,
            hidden: hidden as i32,
            inter: inter as i32,
            slice_buf_floats: ws.slice_buf.elem_count() as i64,
        };
        let stream = dev.cuda_stream().cu_stream();
        let w13_st = unsafe { ffi::mistralrs_v100_nvfp4_moe_prefill_w13(&args, stream) };
        if w13_st != 0 {
            candle_core::bail!("v100 NVFP4 MoE 4band prefill W13 failed with CUDA status {w13_st}");
        }
        let band_bytes = tokens * band_cols * DType::F16.size_in_bytes();
        for b in 0..num_bands {
            let col_base = (b * band_cols) as i32;
            let w2_st = unsafe {
                ffi::mistralrs_v100_nvfp4_moe_prefill_w2_band(
                    &args,
                    col_base,
                    band_cols as i32,
                    band_ptr as *mut core::ffi::c_void,
                    stream,
                )
            };
            if w2_st != 0 {
                candle_core::bail!(
                    "v100 NVFP4 MoE 4band prefill W2 band {b} failed with CUDA status {w2_st}"
                );
            }
            if !on_band_ready(b, band_ptr, band_bytes, stream)? {
                return Ok(false);
            }
        }
        if let Some(ref mut l) = lease {
            l.mark_clean();
        }
        Ok(true)
    }

    pub fn forward(
        &self,
        xs_flat: &Tensor,
        top_k: usize,
        renormalize: bool,
        output_scale: f32,
    ) -> Result<Option<MoeFront>> {
        let Ok((tokens, _)) = xs_flat.dims2() else {
            return Ok(None);
        };
        if tokens == 0 || tokens > V100_MOE_FRONT_MAX_TOKENS {
            return Ok(None);
        }
        if tokens > V100_MOE_SHARED_TC_HANDOFF_TOKENS {
            if let (Some(gu_w8), Some(down_w8)) = (&self.shared_gate_up_w8, &self.shared_down_w8) {
                let router_logits = if tokens <= V100_DENSE_MAX_TOKENS {
                    let Some(logits) = super::gemv::forward(xs_flat, &self.router_w_f16, None)?
                    else {
                        return Ok(None);
                    };
                    logits
                } else {
                    if xs_flat.dtype() != DType::F16 {
                        return Ok(None);
                    }
                    let xs_c = xs_flat.contiguous()?;
                    let logits = xs_c.matmul(&self.router_w_f16.t()?)?;
                    retain_graph_tensors([&xs_c])?;
                    logits
                };
                let Some((weights, ids)) = super::moe_front::router_topk_softmax(
                    &router_logits,
                    top_k,
                    renormalize,
                    output_scale,
                )?
                else {
                    return Ok(None);
                };
                let Some(gate_up) = gu_w8.forward_w8(xs_flat)? else {
                    return Ok(None);
                };
                let Some(shared_out) = down_w8.glu_forward_w8(&gate_up)? else {
                    return Ok(None);
                };
                retain_graph_tensors([
                    xs_flat,
                    &self.router_w_f16,
                    &router_logits,
                    &gate_up,
                    &weights,
                    &ids,
                    &shared_out,
                ])?;
                return Ok(Some(MoeFront {
                    weights,
                    ids,
                    shared_out,
                }));
            }
            if tokens > V100_DENSE_MAX_TOKENS {
                if xs_flat.dtype() != DType::F16 {
                    return Ok(None);
                }
                let xs_c = xs_flat.contiguous()?;
                let router_logits = xs_c.matmul(&self.router_w_f16.t()?)?;
                let Some((weights, ids)) = super::moe_front::router_topk_softmax(
                    &router_logits,
                    top_k,
                    renormalize,
                    output_scale,
                )?
                else {
                    return Ok(None);
                };
                let shared_gu_w =
                    self.router_and_shared_f16
                        .narrow(0, self.n_experts, 2 * self.shared_inter)?;
                let gate_up = xs_c.matmul(&shared_gu_w.t()?)?;
                let gate = gate_up.narrow(1, 0, self.shared_inter)?;
                let up = gate_up.narrow(1, self.shared_inter, self.shared_inter)?;
                let act = (candle_nn::ops::silu(&gate)? * up)?;
                let shared_out = act.matmul(&self.shared_down_f16.t()?)?;
                retain_graph_tensors([
                    xs_flat,
                    &xs_c,
                    &self.router_w_f16,
                    &self.router_and_shared_f16,
                    &self.shared_down_f16,
                    &router_logits,
                    &gate_up,
                    &act,
                    &weights,
                    &ids,
                    &shared_out,
                ])?;
                return Ok(Some(MoeFront {
                    weights,
                    ids,
                    shared_out,
                }));
            }
        }
        let Some(mut parts) = super::gemv::forward_split(
            xs_flat,
            &self.router_and_shared_f16,
            None,
            &[self.n_experts, 2 * self.shared_inter],
        )?
        else {
            return Ok(None);
        };
        let (Some(gate_up), Some(router_logits)) = (parts.pop(), parts.pop()) else {
            return Ok(None);
        };
        if let Some(front) = super::moe_front::moe_front(
            &router_logits,
            &gate_up,
            &self.shared_down_f16,
            top_k,
            renormalize,
            output_scale,
        )? {
            retain_graph_tensors([
                xs_flat,
                &self.router_and_shared_f16,
                &self.shared_down_f16,
                &router_logits,
                &gate_up,
                &front.weights,
                &front.ids,
                &front.shared_out,
            ])?;
            return Ok(Some(front));
        }
        let Some((weights, ids)) = super::moe_front::router_topk_softmax(
            &router_logits,
            top_k,
            renormalize,
            output_scale,
        )?
        else {
            return Ok(None);
        };
        let Some(shared_out) = super::gemv::glu_forward(&gate_up, &self.shared_down_f16)? else {
            return Ok(None);
        };
        retain_graph_tensors([
            xs_flat,
            &self.router_and_shared_f16,
            &self.shared_down_f16,
            &router_logits,
            &gate_up,
            &weights,
            &ids,
            &shared_out,
        ])?;
        Ok(Some(MoeFront {
            weights,
            ids,
            shared_out,
        }))
    }
}

pub(crate) fn lane_major(weight: &Tensor, scales: &Tensor) -> Result<(Tensor, Tensor)> {
    let (experts, n, packed_k) = weight.dims3()?;
    let k = packed_k * 2;
    if !n.is_multiple_of(K_ALIGN) || !k.is_multiple_of(K_ALIGN) {
        candle_core::bail!(
            "v100 NVFP4 experts need rows and k in multiples of {K_ALIGN}, got weight {:?}",
            weight.dims()
        );
    }
    let Device::Cuda(dev) = weight.device() else {
        candle_core::bail!("v100 NVFP4 experts must live on CUDA");
    };
    let (weight_out, scales_out) = unsafe {
        (
            Tensor::empty(weight.shape(), DType::U8, weight.device())?,
            Tensor::empty(scales.shape(), DType::F8E4M3, weight.device())?,
        )
    };
    let status = unsafe {
        ffi::mistralrs_v100_nvfp4_lane_major(
            device_ptr::<u8>(weight)? as *const u8,
            device_ptr::<F8E4M3>(scales)? as *const u8,
            device_ptr::<u8>(&weight_out)? as *mut u8,
            device_ptr::<F8E4M3>(&scales_out)? as *mut u8,
            (experts * n) as i64,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 NVFP4 lane-major repack failed with CUDA status {status}");
    }
    Ok((weight_out, scales_out))
}

pub(crate) struct ExpertTensors {
    pub(crate) weight: Tensor,
    pub(crate) scales: Tensor,
    pub(crate) global_scales: Tensor,
    pub(crate) bias: Option<Tensor>,
}

pub(crate) fn pad_to_tile(stack: ExpertTensors) -> Result<ExpertTensors> {
    let (_, rows, packed_k) = stack.weight.dims3()?;
    let k = packed_k * 2;
    let (row_pad, k_pad) = (
        rows.next_multiple_of(K_ALIGN) - rows,
        k.next_multiple_of(K_ALIGN) - k,
    );
    if row_pad == 0 && k_pad == 0 {
        return Ok(stack);
    }
    let group = k / stack.scales.dim(2)?;
    Ok(ExpertTensors {
        weight: stack
            .weight
            .pad_with_zeros(1, 0, row_pad)?
            .pad_with_zeros(2, 0, k_pad / 2)?,
        scales: stack
            .scales
            .pad_with_zeros(1, 0, row_pad)?
            .pad_with_zeros(2, 0, k_pad / group)?,
        global_scales: stack.global_scales.pad_with_zeros(1, 0, row_pad)?,
        bias: stack
            .bias
            .map(|bias| bias.pad_with_zeros(1, 0, row_pad))
            .transpose()?,
    })
}

pub(crate) struct Experts<'a> {
    pub(crate) weight: &'a Tensor,
    pub(crate) scales: &'a Tensor,
    pub(crate) global_scales: &'a Tensor,
}

pub(crate) fn moe_gather(x: &Tensor, indices: &Tensor, experts: &Experts) -> Result<Tensor> {
    let (tokens, topk, n) = validate(x, indices, experts)?;
    let x = f16_rows(x)?;
    let indices = indices.contiguous()?;
    let out = if tokens * topk <= GEMV_MAX_ROUTES {
        gemv(&x, &indices, experts)?
    } else {
        super::warn_fallback_once("NVFP4 moe_gather", tokens, || {
            routes_past_limit(tokens, topk)
        });
        grouped_gemm(&x, &indices, experts)?
    };
    out.reshape((tokens, topk, n))
}

pub(crate) struct ExpertMlp<'a> {
    pub(crate) gate: Experts<'a>,
    pub(crate) up: Experts<'a>,
    pub(crate) down: Experts<'a>,
}

pub struct SharedExpert<'a> {
    pub out: &'a Tensor,
    pub gate_weight: &'a Tensor,
    pub precomputed_gate: Option<&'a Tensor>,
}

#[allow(dead_code)]
pub(crate) fn moe_decode(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &ExpertMlp,
    shared: Option<&SharedExpert>,
) -> Result<Option<Tensor>> {
    moe_decode_ep(x, indices, topk_weights, mlp, shared, 0)
}

pub(crate) fn moe_decode_ep(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &ExpertMlp,
    shared: Option<&SharedExpert>,
    expert_base: usize,
) -> Result<Option<Tensor>> {
    let (tokens, hidden) = x.dims2()?;
    let (_, topk) = indices.dims2()?;
    let (num_experts, inter, gate_k) = mlp.gate.weight.dims3()?;
    let (_, down_n, down_k) = mlp.down.weight.dims3()?;
    if gate_k * 2 != hidden
        || mlp.up.weight.dims() != mlp.gate.weight.dims()
        || down_n != hidden
        || down_k * 2 != inter
        || topk_weights.dims() != indices.dims()
        || !hidden.is_multiple_of(K_ALIGN)
        || !inter.is_multiple_of(K_ALIGN)
        || !x.device().is_cuda()
    {
        super::warn_fallback_once("NVFP4 moe_decode shape", tokens, || {
            format!("unsupported shapes (hidden={hidden} inter={inter}) or device")
        });
        return Ok(None);
    }
    let precomputed_gate = match shared.and_then(|s| s.precomputed_gate) {
        Some(pg) if pg.dtype() == DType::F32 && pg.elem_count() == tokens => Some(pg.contiguous()?),
        _ => None,
    };
    let shared = match shared {
        Some(s)
            if s.out.dims() == [tokens, hidden]
                && s.gate_weight.elem_count() == hidden
                && s.out.dtype() == DType::F16
                && s.gate_weight.dtype() == DType::F16 =>
        {
            let gate_weight = f16_rows(&s.gate_weight.reshape((1, 1, hidden))?)?;
            Some((s.out.contiguous()?, gate_weight))
        }
        Some(_) => {
            super::warn_fallback_once("NVFP4 moe_decode shared", tokens, || {
                "shared expert shape or dtype mismatch".to_string()
            });
            return Ok(None);
        }
        None => None,
    };
    let routes = tokens * topk;
    if routes > GEMV_MAX_ROUTES || num_experts > MAX_DECODE_EXPERTS {
        super::warn_fallback_once("NVFP4 moe_decode routes", tokens, || {
            routes_past_limit(tokens, topk)
        });
        return moe_prefill_ep(
            x,
            indices,
            topk_weights,
            mlp,
            shared.as_ref(),
            precomputed_gate.as_ref(),
            expert_base,
        )
        .map(Some);
    }
    let supported = unsafe {
        ffi::mistralrs_v100_nvfp4_moe_decode_supported(topk as i32, hidden as i32, inter as i32)
    };
    if !supported {
        super::warn_fallback_once("NVFP4 moe_decode kernel", tokens, || {
            format!("no fused kernel for topk={topk} hidden={hidden} inter={inter}")
        });
        return Ok(None);
    }
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let x = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
    let indices = indices.contiguous()?;
    let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
    let use_grouped = tokens > 1;
    let (act, out, shared_gate, ys, tiles, num_tiles) = unsafe {
        (
            Tensor::empty((routes, inter), DType::F16, x.device())?,
            Tensor::empty((tokens, hidden), DType::F16, x.device())?,
            (!use_grouped && shared.is_some())
                .then(|| Tensor::empty(tokens, DType::F32, x.device()))
                .transpose()?,
            use_grouped
                .then(|| Tensor::empty((routes, hidden), DType::F16, x.device()))
                .transpose()?,
            use_grouped
                .then(|| Tensor::empty(routes * DECODE_TILE_BYTES, DType::U8, x.device()))
                .transpose()?,
            use_grouped
                .then(|| Tensor::empty(1, DType::U32, x.device()))
                .transpose()?,
        )
    };
    retain_graph_tensors([
        &x,
        &indices,
        &topk_weights,
        &act,
        &out,
        mlp.gate.weight,
        mlp.gate.scales,
        mlp.gate.global_scales,
        mlp.up.weight,
        mlp.up.scales,
        mlp.up.global_scales,
        mlp.down.weight,
        mlp.down.scales,
        mlp.down.global_scales,
    ])?;
    if let Some((s_out, s_gw)) = &shared {
        retain_graph_tensors([s_out, s_gw])?;
    }
    for opt in [&shared_gate, &ys, &tiles, &num_tiles] {
        if let Some(t) = opt {
            retain_graph_tensors([t])?;
        }
    }

    let experts = [&mlp.gate, &mlp.up, &mlp.down];
    let mut weight = [std::ptr::null(); 3];
    let mut scales = [std::ptr::null(); 3];
    let mut global_scales = [std::ptr::null(); 3];
    for (i, e) in experts.iter().enumerate() {
        weight[i] = device_ptr::<u8>(e.weight)? as *const u8;
        scales[i] = device_ptr::<F8E4M3>(e.scales)? as *const u8;
        global_scales[i] = device_ptr::<f32>(e.global_scales)? as *const f32;
    }
    let args = ffi::Nvfp4MoeDecodeArgs {
        x: device_ptr::<f16>(&x)? as *const core::ffi::c_void,
        weight,
        scales,
        global_scales,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
        shared_out: shared
            .as_ref()
            .map_or(Ok(0), |(out, _)| device_ptr::<f16>(out))?
            as *const core::ffi::c_void,
        shared_gate_weight: shared
            .as_ref()
            .map_or(Ok(0), |(_, w)| device_ptr::<f16>(w))?
            as *const core::ffi::c_void,
        shared_gate: shared_gate.as_ref().map_or(Ok(0), device_ptr::<f32>)?
            as *mut core::ffi::c_void,
        act: device_ptr::<f16>(&act)? as *mut core::ffi::c_void,
        ys: ys.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *mut core::ffi::c_void,
        tiles: tiles.as_ref().map_or(Ok(0), device_ptr::<u8>)? as *mut core::ffi::c_void,
        num_tiles: num_tiles.as_ref().map_or(Ok(0), device_ptr::<u32>)? as *mut i32,
        out: device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
        tokens: tokens as i32,
        experts: num_experts as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        expert_base: expert_base as i32,
    };
    let status =
        unsafe { ffi::mistralrs_v100_nvfp4_moe_decode(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 NVFP4 MoE decode failed with CUDA status {status}");
    }
    Ok(Some(out))
}

pub fn moe_decode_layers(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    shared: Option<&SharedExpert>,
) -> Result<Option<Tensor>> {
    moe_decode_layers_ep(gate, up, down, x, indices, topk_weights, shared, 0)
}

pub fn moe_decode_layers_ep(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    shared: Option<&SharedExpert>,
    expert_base: usize,
) -> Result<Option<Tensor>> {
    fn stacked(layer: &dyn QuantMethod) -> Option<Experts<'_>> {
        layer
            .v100_nvfp4_experts()
            .map(|(weight, scales, global_scales)| Experts {
                weight,
                scales,
                global_scales,
            })
    }
    let (Some(gate), Some(up), Some(down)) = (stacked(gate), stacked(up), stacked(down)) else {
        return Ok(None);
    };
    moe_decode_ep(
        x,
        indices,
        topk_weights,
        &ExpertMlp { gate, up, down },
        shared,
        expert_base,
    )
}

pub fn weighted_route_sum(ys: &Tensor, weights: &Tensor) -> Result<Option<Tensor>> {
    route_sum(ys, weights, None)
}

struct SharedRows<'a> {
    x: &'a Tensor,
    out: &'a Tensor,
    gate_weight: &'a Tensor,
}

fn route_sum(ys: &Tensor, weights: &Tensor, shared: Option<SharedRows>) -> Result<Option<Tensor>> {
    let Ok((tokens, topk, cols)) = ys.dims3() else {
        return Ok(None);
    };
    if ys.dtype() != DType::F16
        || !crate::v100::sm70(ys.device())
        || weights.dims() != [tokens, topk]
        || !cols.is_multiple_of(2)
    {
        return Ok(None);
    }
    let Device::Cuda(dev) = ys.device() else {
        return Ok(None);
    };
    let ys = ys.contiguous()?;
    let weights = weights.to_dtype(DType::F32)?.contiguous()?;
    let out = unsafe { Tensor::empty((tokens, cols), DType::F16, ys.device())? };
    retain_graph_tensors([&ys, &weights, &out])?;
    let (shared_out, shared_gate_weight, shared_x) = match &shared {
        Some(s) => {
            retain_graph_tensors([s.out, s.gate_weight, s.x])?;
            (
                device_ptr::<f16>(s.out)?,
                device_ptr::<f16>(s.gate_weight)?,
                device_ptr::<f16>(s.x)?,
            )
        }
        None => (0, 0, 0),
    };
    let status = unsafe {
        ffi::mistralrs_v100_weighted_route_sum(
            device_ptr::<f16>(&ys)? as *const core::ffi::c_void,
            device_ptr::<f32>(&weights)? as *const f32,
            shared_out as *const core::ffi::c_void,
            shared_gate_weight as *const core::ffi::c_void,
            shared_x as *const core::ffi::c_void,
            device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
            tokens as i32,
            topk as i32,
            cols as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 weighted route sum failed with CUDA status {status}");
    }
    Ok(Some(out))
}

fn validate(x: &Tensor, indices: &Tensor, experts: &Experts) -> Result<(usize, usize, usize)> {
    let (tokens, x_routes, k) = x.dims3()?;
    let (index_tokens, topk) = indices.dims2()?;
    let (_, n, packed_k) = experts.weight.dims3()?;
    if index_tokens != tokens
        || (x_routes != 1 && x_routes != topk)
        || packed_k * 2 != k
        || !k.is_multiple_of(K_ALIGN)
        || !x.device().is_cuda()
    {
        candle_core::bail!(
            "v100 NVFP4 MoE got x {:?}, indices {:?}, weight {:?}",
            x.dims(),
            indices.dims(),
            experts.weight.dims()
        );
    }
    Ok((tokens, topk, n))
}

fn routes_past_limit(tokens: usize, topk: usize) -> String {
    format!(
        "{} routes past GEMV_MAX_ROUTES={GEMV_MAX_ROUTES}, ran the grouped GEMM",
        tokens * topk
    )
}

fn f16_rows(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F16)?.contiguous()?;
    if x.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
        Ok(x)
    } else {
        x.copy()
    }
}

fn gemv(x: &Tensor, indices: &Tensor, experts: &Experts) -> Result<Tensor> {
    let (_, x_routes, k) = x.dims3()?;
    let (tokens, topk) = indices.dims2()?;
    let n = experts.weight.dim(1)?;
    let routes = tokens * topk;
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("v100 NVFP4 MoE needs a CUDA device");
    };
    let out = unsafe { Tensor::empty((routes, n), DType::F16, x.device())? };
    retain_graph_tensors([
        x,
        indices,
        experts.weight,
        experts.scales,
        experts.global_scales,
        &out,
    ])?;
    let status = unsafe {
        ffi::mistralrs_v100_nvfp4_moe_gemv(
            device_ptr::<f16>(x)? as *const core::ffi::c_void,
            i32::from(x_routes != 1),
            device_ptr::<u8>(experts.weight)? as *const u8,
            device_ptr::<F8E4M3>(experts.scales)? as *const u8,
            device_ptr::<f32>(experts.global_scales)? as *const f32,
            device_ptr::<u32>(indices)? as *const u32,
            device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
            routes as i32,
            topk as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 NVFP4 MoE GEMV failed with CUDA status {status}");
    }
    Ok(out)
}

struct Dispatch {
    bounds: Tensor,
    sorted: Tensor,
    tiles: Tensor,
    routes: usize,
    topk: usize,
}

impl Dispatch {
    fn ptrs(&self) -> Result<(*const i32, *const i32, *mut i32)> {
        Ok((
            device_ptr::<u32>(&self.bounds)? as *const i32,
            device_ptr::<u32>(&self.sorted)? as *const i32,
            device_ptr::<u32>(&self.tiles)? as *mut i32,
        ))
    }
}

fn wrap_u32_slice(
    slice: candle_core::cuda::cudarc::driver::CudaSlice<u32>,
    len: usize,
    dev: &CudaDevice,
) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
        len,
    ))
}

fn dispatch(indices: &Tensor, num_experts: usize) -> Result<Dispatch> {
    let (tokens, topk) = indices.dims2()?;
    let routes = tokens * topk;
    let Device::Cuda(dev) = indices.device() else {
        candle_core::bail!("v100 NVFP4 MoE needs a CUDA device");
    };
    let indices = if indices.layout().start_offset() == 0 {
        indices.clone()
    } else {
        indices.copy()?
    };
    let (ids_storage, _) = indices.storage_and_layout();
    let Storage::Cuda(ids_storage) = &*ids_storage else {
        candle_core::bail!("v100 NVFP4 MoE indices must live on CUDA");
    };
    let (bounds_slice, sorted_slice, _) = crate::moe_dispatch_build(
        ids_storage.as_cuda_slice::<u32>()?,
        routes,
        num_experts,
        topk,
        dev,
    )?;
    let bounds = wrap_u32_slice(bounds_slice, num_experts + 1, dev);
    let sorted = wrap_u32_slice(sorted_slice, routes, dev);
    let tiles = unsafe { Tensor::empty(num_experts + 1, DType::U32, indices.device())? };
    retain_graph_tensors([&indices, &bounds, &sorted, &tiles])?;
    Ok(Dispatch {
        bounds,
        sorted,
        tiles,
        routes,
        topk,
    })
}

fn grouped_gemm(x: &Tensor, indices: &Tensor, experts: &Experts) -> Result<Tensor> {
    let (num_experts, n, _) = experts.weight.dims3()?;
    let d = dispatch(indices, num_experts)?;
    grouped_gemm_dispatched(x, &d, experts, n)
}

fn grouped_gemm_dispatched(
    x: &Tensor,
    d: &Dispatch,
    experts: &Experts,
    n: usize,
) -> Result<Tensor> {
    let (_, x_routes, k) = x.dims3()?;
    let num_experts = experts.weight.dim(0)?;
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("v100 NVFP4 MoE needs a CUDA device");
    };
    let out = unsafe { Tensor::empty((d.routes, n), DType::F16, x.device()) }.map_err(|error| {
        error.context(format!(
            "NVFP4 grouped output allocation: routes={}, columns={n}, reduction={k}, topk={}, bytes={}",
            d.routes,
            d.topk,
            d.routes * n * DType::F16.size_in_bytes(),
        ))
    })?;
    retain_graph_tensors([
        x,
        &d.bounds,
        &d.sorted,
        &d.tiles,
        experts.weight,
        experts.scales,
        experts.global_scales,
        &out,
    ])?;
    let (bounds, sorted, tiles) = d.ptrs()?;
    let status = unsafe {
        ffi::mistralrs_v100_nvfp4_moe_gemm(
            device_ptr::<f16>(x)? as *const core::ffi::c_void,
            i32::from(x_routes != 1),
            device_ptr::<u8>(experts.weight)? as *const u8,
            device_ptr::<F8E4M3>(experts.scales)? as *const u8,
            device_ptr::<f32>(experts.global_scales)? as *const f32,
            bounds,
            sorted,
            tiles,
            device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
            d.routes as i32,
            num_experts as i32,
            d.topk as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 NVFP4 MoE GEMM failed with CUDA status {status}");
    }
    Ok(out)
}

fn gate_up_gemm(x: &Tensor, d: &Dispatch, gate: &Experts, up: &Experts) -> Result<Tensor> {
    let (num_experts, inter, _) = gate.weight.dims3()?;
    let (_, _, hidden) = x.dims3()?;
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("v100 NVFP4 MoE needs a CUDA device");
    };
    let act = unsafe { Tensor::empty((d.routes, inter), DType::F16, x.device())? };
    retain_graph_tensors([
        x,
        &d.bounds,
        &d.sorted,
        &d.tiles,
        gate.weight,
        gate.scales,
        gate.global_scales,
        up.weight,
        up.scales,
        up.global_scales,
        &act,
    ])?;
    let (bounds, sorted, tiles) = d.ptrs()?;
    let status = unsafe {
        ffi::mistralrs_v100_nvfp4_moe_gate_up_gemm(
            device_ptr::<f16>(x)? as *const core::ffi::c_void,
            device_ptr::<u8>(gate.weight)? as *const u8,
            device_ptr::<F8E4M3>(gate.scales)? as *const u8,
            device_ptr::<f32>(gate.global_scales)? as *const f32,
            device_ptr::<u8>(up.weight)? as *const u8,
            device_ptr::<F8E4M3>(up.scales)? as *const u8,
            device_ptr::<f32>(up.global_scales)? as *const f32,
            bounds,
            sorted,
            tiles,
            device_ptr::<f16>(&act)? as *mut core::ffi::c_void,
            d.routes as i32,
            num_experts as i32,
            d.topk as i32,
            inter as i32,
            hidden as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 NVFP4 MoE gate/up GEMM failed with CUDA status {status}");
    }
    Ok(act)
}

struct PrefillWorkspace {
    act: Tensor,
    slice_buf: Tensor,
    expert_counts: Tensor,
    expert_bounds: Tensor,
    sorted_routes: Tensor,
    tile_expert: Tensor,
    tile_m_start: Tensor,
    tile_m_count: Tensor,
    num_tiles: Tensor,
    shared_gate: Tensor,
}

#[derive(Clone, Copy)]
struct PrefillWorkspaceSpec {
    tokens: usize,
    routes: usize,
    inter: usize,
    num_experts: usize,
    cols: usize,
    max_tiles: usize,
    slice_floats: usize,
}

impl PrefillWorkspace {
    fn allocate(dev: &Device, spec: PrefillWorkspaceSpec) -> Result<Self> {
        // slice_buf is zeroed once on allocation and kept zeroed by Finalize st.global.cs.v4.f32.
        let slice_buf = Tensor::zeros(spec.slice_floats, DType::F32, dev)?;
        let (
            act,
            expert_counts,
            expert_bounds,
            sorted_routes,
            tile_expert,
            tile_m_start,
            tile_m_count,
            num_tiles,
            shared_gate,
        ) = unsafe {
            (
                Tensor::empty(spec.routes * spec.inter, DType::F16, dev)?,
                Tensor::empty(spec.num_experts, DType::U32, dev)?,
                Tensor::empty(spec.num_experts + 1, DType::U32, dev)?,
                Tensor::empty(spec.routes, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(1, DType::U32, dev)?,
                Tensor::empty(spec.tokens.max(1), DType::F32, dev)?,
            )
        };
        Ok(Self {
            act,
            slice_buf,
            expert_counts,
            expert_bounds,
            sorted_routes,
            tile_expert,
            tile_m_start,
            tile_m_count,
            num_tiles,
            shared_gate,
        })
    }

    fn ensure_capacity(&mut self, dev: &Device, spec: PrefillWorkspaceSpec) -> Result<()> {
        let act_elems = spec.routes * spec.inter;
        if self.act.elem_count() < act_elems {
            self.act = unsafe { Tensor::empty(act_elems, DType::F16, dev)? };
        }
        if self.slice_buf.elem_count() < spec.slice_floats {
            self.slice_buf = Tensor::zeros(spec.slice_floats, DType::F32, dev)?;
        }
        if self.expert_counts.elem_count() < spec.num_experts {
            self.expert_counts = unsafe { Tensor::empty(spec.num_experts, DType::U32, dev)? };
        }
        if self.expert_bounds.elem_count() < spec.num_experts + 1 {
            self.expert_bounds = unsafe { Tensor::empty(spec.num_experts + 1, DType::U32, dev)? };
        }
        if self.sorted_routes.elem_count() < spec.routes {
            self.sorted_routes = unsafe { Tensor::empty(spec.routes, DType::U32, dev)? };
        }
        if self.tile_expert.elem_count() < spec.max_tiles {
            unsafe {
                self.tile_expert = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
                self.tile_m_start = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
                self.tile_m_count = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
            }
        }
        if self.shared_gate.elem_count() < spec.tokens {
            self.shared_gate = unsafe { Tensor::empty(spec.tokens, DType::F32, dev)? };
        }
        Ok(())
    }
}

type PrefillPoolMap = Mutex<HashMap<DeviceLocation, Vec<PrefillWorkspace>>>;

static PREFILL_WORKSPACE_POOL: OnceLock<PrefillPoolMap> = OnceLock::new();

fn prefill_workspace_pool() -> &'static PrefillPoolMap {
    PREFILL_WORKSPACE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn purge_prefill_workspaces(device: &Device) {
    if let Some(pool) = PREFILL_WORKSPACE_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&device.location());
        }
    }
}

struct PrefillWorkspaceLease {
    loc: DeviceLocation,
    ws: Option<PrefillWorkspace>,
    clean: bool,
}

impl PrefillWorkspaceLease {
    fn checkout(dev: &Device, spec: PrefillWorkspaceSpec) -> Result<Self> {
        let loc = dev.location();
        let existing = prefill_workspace_pool()
            .lock()
            .expect("NVFP4 prefill workspace pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let ws = match existing {
            Some(mut ws) => {
                ws.ensure_capacity(dev, spec)?;
                ws
            }
            None => {
                // Pre-size workspace during calibration so the first full chunk skips reallocation and memset.
                let mut alloc_spec = spec;
                if let Device::Cuda(cuda_dev) = dev {
                    let free_ok = cuda_dev
                        .cuda_stream()
                        .context()
                        .bind_to_thread()
                        .ok()
                        .and_then(|()| {
                            candle_core::cuda::cudarc::driver::result::mem_get_info().ok()
                        })
                        .is_some_and(|(free, _)| free >= PREFILL_WORKSPACE_WARM_MIN_FREE_BYTES);
                    if free_ok
                        && spec.tokens > 0
                        && spec.tokens < PREFILL_WORKSPACE_INIT_TOKENS
                        && spec.cols >= PREFILL_WORKSPACE_MIN_COLS
                    {
                        let topk = spec.routes / spec.tokens;
                        let init_tokens = PREFILL_WORKSPACE_INIT_TOKENS;
                        let init_routes = init_tokens * topk;
                        let init_sf = unsafe {
                            ffi::mistralrs_v100_nvfp4_moe_prefill_slice_floats(
                                init_tokens as i32,
                                spec.cols as i32,
                            )
                        };
                        if init_sf > 0 {
                            alloc_spec.tokens = init_tokens;
                            alloc_spec.routes = init_routes;
                            alloc_spec.max_tiles = unsafe {
                                ffi::mistralrs_v100_nvfp4_moe_prefill_max_tiles(
                                    init_routes as i32,
                                    spec.num_experts as i32,
                                )
                            } as usize;
                            alloc_spec.slice_floats = init_sf as usize;
                        }
                    }
                }
                PrefillWorkspace::allocate(dev, alloc_spec)?
            }
        };
        Ok(Self {
            loc,
            ws: Some(ws),
            clean: false,
        })
    }

    fn get(&self) -> &PrefillWorkspace {
        self.ws.as_ref().expect("leased NVFP4 prefill workspace")
    }

    fn mark_clean(&mut self) {
        self.clean = true;
    }
}

impl Drop for PrefillWorkspaceLease {
    fn drop(&mut self) {
        if self.clean {
            if let Some(ws) = self.ws.take() {
                if let Ok(mut guard) = prefill_workspace_pool().lock() {
                    guard.entry(self.loc).or_default().push(ws);
                }
            }
        }
    }
}

fn is_capturing(dev: &CudaDevice) -> bool {
    let status = unsafe { cu_stream::is_capturing(dev.cuda_stream().cu_stream()) };
    !matches!(
        status,
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

fn moe_prefill_ep(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &ExpertMlp,
    shared: Option<&(Tensor, Tensor)>,
    precomputed_gate: Option<&Tensor>,
    expert_base: usize,
) -> Result<Tensor> {
    let (tokens, hidden) = x.dims2()?;
    let (_, topk) = indices.dims2()?;
    let num_experts = mlp.gate.weight.dim(0)?;
    let inter = mlp.gate.weight.dim(1)?;
    let slice_floats =
        unsafe { ffi::mistralrs_v100_nvfp4_moe_prefill_slice_floats(tokens as i32, hidden as i32) };
    if num_experts <= PREFILL_MAX_EXPERTS
        && hidden.is_multiple_of(K_ALIGN)
        && inter.is_multiple_of(K_ALIGN)
        && slice_floats > 0
    {
        if let Device::Cuda(dev) = x.device() {
            let routes = tokens * topk;
            let max_tiles = unsafe {
                ffi::mistralrs_v100_nvfp4_moe_prefill_max_tiles(routes as i32, num_experts as i32)
            } as usize;
            let slice_floats_usize = slice_floats as usize;
            let x_f16 = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
            let indices = indices.contiguous()?;
            let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
            let out = unsafe { Tensor::empty((tokens, hidden), DType::F16, x.device())? };
            let spec = PrefillWorkspaceSpec {
                tokens,
                routes,
                inter,
                num_experts,
                cols: hidden,
                max_tiles,
                slice_floats: slice_floats_usize,
            };
            let capturing = is_capturing(dev);
            let mut lease = if capturing {
                None
            } else {
                Some(PrefillWorkspaceLease::checkout(x.device(), spec)?)
            };
            let capture_ws = if capturing {
                Some(PrefillWorkspace::allocate(x.device(), spec)?)
            } else {
                None
            };
            let ws = lease
                .as_ref()
                .map(PrefillWorkspaceLease::get)
                .or(capture_ws.as_ref())
                .expect("prefill workspace");
            if capturing {
                retain_graph_tensors([
                    &x_f16,
                    &indices,
                    &topk_weights,
                    &ws.act,
                    &ws.slice_buf,
                    &ws.expert_counts,
                    &ws.expert_bounds,
                    &ws.sorted_routes,
                    &ws.tile_expert,
                    &ws.tile_m_start,
                    &ws.tile_m_count,
                    &ws.num_tiles,
                    &ws.shared_gate,
                    &out,
                    mlp.gate.weight,
                    mlp.gate.scales,
                    mlp.gate.global_scales,
                    mlp.up.weight,
                    mlp.up.scales,
                    mlp.up.global_scales,
                    mlp.down.weight,
                    mlp.down.scales,
                    mlp.down.global_scales,
                ])?;
                if let Some((s_out, s_gw)) = shared {
                    retain_graph_tensors([s_out, s_gw])?;
                }
                if let Some(pg) = precomputed_gate {
                    retain_graph_tensors([pg])?;
                }
            }
            let experts = [&mlp.gate, &mlp.up, &mlp.down];
            let mut weight = [std::ptr::null(); 3];
            let mut scales = [std::ptr::null(); 3];
            let mut global_scales = [std::ptr::null(); 3];
            for (i, e) in experts.iter().enumerate() {
                weight[i] = device_ptr::<u8>(e.weight)? as *const u8;
                scales[i] = device_ptr::<F8E4M3>(e.scales)? as *const u8;
                global_scales[i] = device_ptr::<f32>(e.global_scales)? as *const f32;
            }
            let (sg_weight_ptr, sg_buf_ptr) = match (shared, precomputed_gate) {
                (Some(_), Some(pg)) => (std::ptr::null(), device_ptr::<f32>(pg)? as *mut f32),
                (Some((_, s_gw)), None) => (
                    device_ptr::<f16>(s_gw)? as *const core::ffi::c_void,
                    device_ptr::<f32>(&ws.shared_gate)? as *mut f32,
                ),
                (None, _) => (std::ptr::null(), std::ptr::null_mut()),
            };
            let args = ffi::Nvfp4MoePrefillArgs {
                x: device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
                weight,
                scales,
                global_scales,
                ids: device_ptr::<u32>(&indices)? as *const u32,
                topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
                shared_out: shared.map_or(Ok(0), |(s_out, _)| device_ptr::<f16>(s_out))?
                    as *const core::ffi::c_void,
                shared_gate_weight: sg_weight_ptr,
                shared_gate: sg_buf_ptr,
                act: device_ptr::<f16>(&ws.act)? as *mut core::ffi::c_void,
                slice_buf: device_ptr::<f32>(&ws.slice_buf)? as *mut f32,
                expert_counts: device_ptr::<u32>(&ws.expert_counts)? as *mut i32,
                expert_bounds: device_ptr::<u32>(&ws.expert_bounds)? as *mut i32,
                sorted_routes: device_ptr::<u32>(&ws.sorted_routes)? as *mut i32,
                tile_expert: device_ptr::<u32>(&ws.tile_expert)? as *mut i32,
                tile_m_start: device_ptr::<u32>(&ws.tile_m_start)? as *mut i32,
                tile_m_count: device_ptr::<u32>(&ws.tile_m_count)? as *mut i32,
                num_tiles: device_ptr::<u32>(&ws.num_tiles)? as *mut i32,
                out: device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
                tokens: tokens as i32,
                local_experts: num_experts as i32,
                expert_base: expert_base as i32,
                topk: topk as i32,
                hidden: hidden as i32,
                inter: inter as i32,
                slice_buf_floats: ws.slice_buf.elem_count() as i64,
            };
            let status = unsafe {
                ffi::mistralrs_v100_nvfp4_moe_prefill_fused(&args, dev.cuda_stream().cu_stream())
            };
            if status != 0 {
                candle_core::bail!("v100 NVFP4 MoE fused prefill failed with CUDA status {status}");
            }
            if let Some(ref mut l) = lease {
                l.mark_clean();
            }
            return Ok(out);
        }
    }
    if expert_base != 0 {
        candle_core::bail!(
            "v100 NVFP4 EP prefill requires fused SM70 kernel (local_experts={num_experts}, hidden={hidden}, inter={inter})"
        );
    }
    let d = dispatch(indices, num_experts)?;
    let x = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
    let act = gate_up_gemm(&x, &d, &mlp.gate, &mlp.up)?;
    let ys = grouped_gemm_dispatched(&act.reshape((tokens, topk, inter))?, &d, &mlp.down, hidden)?;
    let shared = shared.map(|(out, gate_weight)| SharedRows {
        x: &x,
        out,
        gate_weight,
    });
    route_sum(&ys.reshape((tokens, topk, hidden))?, topk_weights, shared)?
        .ok_or_else(|| candle_core::Error::msg("v100 weighted route sum needs f16 on SM70"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FP4_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const EXPERTS: usize = 4;
    const TOPK: usize = 2;
    const MANY_TOKENS: usize = 160;
    const N: usize = 96;
    const KS: [usize; 4] = [128, 160, 640, 2560];
    const GROUP: usize = 16;
    const TOLERANCE: f32 = 2e-2;
    const GROUPED_MLP_TOLERANCE: f32 = 8e-2;

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) as u32
    }

    fn fp4(nibble: u8) -> f32 {
        let magnitude = FP4_VALUES[usize::from(nibble & 7)];
        if nibble & 8 != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    struct HostExperts {
        k: usize,
        packed: Vec<u8>,
        scales: Vec<F8E4M3>,
        global: Vec<f32>,
    }

    fn host_experts(state: &mut u64, k: usize) -> HostExperts {
        let packed = (0..EXPERTS * N * k / 2).map(|_| lcg(state) as u8).collect();
        let scales = (0..EXPERTS * N * k / GROUP)
            .map(|_| F8E4M3::from_f32(0.01 + (lcg(state) % 64) as f32 / 256.0))
            .collect();
        let global = (0..EXPERTS * N)
            .map(|_| 0.5 + (lcg(state) % 100) as f32 / 100.0)
            .collect();
        HostExperts {
            k,
            packed,
            scales,
            global,
        }
    }

    fn reference(experts: &HostExperts, x: &[f32], x_per_route: bool, ids: &[u32]) -> Vec<f32> {
        let k = experts.k;
        let mut out = vec![0f32; ids.len() * N];
        for route in 0..ids.len() {
            let e = ids[route] as usize;
            let row = if x_per_route { route } else { route / TOPK };
            for n in 0..N {
                let mut acc = 0f32;
                for kk in 0..k {
                    let byte = experts.packed[(e * N + n) * k / 2 + kk / 2];
                    let nibble = if kk % 2 == 0 { byte & 0xf } else { byte >> 4 };
                    let scale = experts.scales[(e * N + n) * k / GROUP + kk / GROUP].to_f32();
                    acc += fp4(nibble) * scale * x[row * k + kk];
                }
                out[route * N + n] = acc * experts.global[e * N + n];
            }
        }
        out
    }

    fn sm70_device() -> Option<Device> {
        let device = Device::new_cuda(0).ok()?;
        crate::v100::sm70(&device).then_some(device)
    }

    #[test]
    fn gemv_and_grouped_gemm_match_reference() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let mut state = 7u64;
        let few: Vec<u32> = vec![1, 3, 1, 0, 3, 1, 0, 3, 1, 3];
        let many: Vec<u32> = (0..MANY_TOKENS * TOPK)
            .map(|_| lcg(&mut state) % EXPERTS as u32)
            .collect();
        for (ids, k) in KS
            .iter()
            .map(|&k| (&few, k))
            .chain(KS.iter().map(|&k| (&many, k)))
        {
            let tokens = ids.len() / TOPK;
            let indices =
                Tensor::from_vec(ids.clone(), (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let host = host_experts(&mut state, k);
            let weight = Tensor::from_vec(host.packed.clone(), (EXPERTS, N, k / 2), &Device::Cpu)?
                .to_device(&dev)?;
            let scales =
                Tensor::from_vec(host.scales.clone(), (EXPERTS, N, k / GROUP), &Device::Cpu)?
                    .to_device(&dev)?;
            let (weight, scales) = lane_major(&weight, &scales)?;
            let global_scales = Tensor::from_vec(host.global.clone(), (EXPERTS, N), &Device::Cpu)?
                .to_device(&dev)?;
            let experts = Experts {
                weight: &weight,
                scales: &scales,
                global_scales: &global_scales,
            };
            for x_per_route in [false, true] {
                let rows = if x_per_route { tokens * TOPK } else { tokens };
                let x_values = (0..rows * k)
                    .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
                    .collect::<Vec<_>>();
                let x = Tensor::from_vec(x_values, (tokens, rows / tokens, k), &Device::Cpu)?
                    .to_dtype(DType::F16)?;
                let x_f32 = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let want = reference(&host, &x_f32, x_per_route, ids);
                let x = x.to_device(&dev)?;
                for (path, got) in [
                    ("gemv", gemv(&x, &indices, &experts)?),
                    ("gemm", grouped_gemm(&x, &indices, &experts)?),
                ] {
                    let got = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    let max_rel = got
                        .iter()
                        .zip(&want)
                        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
                        .fold(0f32, f32::max);
                    assert!(
                        max_rel <= TOLERANCE,
                        "{path} tokens={tokens} k={k} x_per_route={x_per_route}: max_rel={max_rel}"
                    );
                }
            }
        }
        Ok(())
    }

    fn upload(host: &HostExperts, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let k = host.k;
        let (weight, scales) = lane_major(
            &Tensor::from_vec(host.packed.clone(), (EXPERTS, N, k / 2), &Device::Cpu)?
                .to_device(dev)?,
            &Tensor::from_vec(host.scales.clone(), (EXPERTS, N, k / GROUP), &Device::Cpu)?
                .to_device(dev)?,
        )?;
        Ok((
            weight,
            scales,
            Tensor::from_vec(host.global.clone(), (EXPERTS, N), &Device::Cpu)?.to_device(dev)?,
        ))
    }

    #[test]
    fn fused_decode_matches_gather_path() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let mut state = 5u64;
        let gate = upload(&host_experts(&mut state, N), &dev)?;
        let up = upload(&host_experts(&mut state, N), &dev)?;
        let down = upload(&host_experts(&mut state, N), &dev)?;
        fn experts(t: &(Tensor, Tensor, Tensor)) -> Experts<'_> {
            Experts {
                weight: &t.0,
                scales: &t.1,
                global_scales: &t.2,
            }
        }
        let mlp = ExpertMlp {
            gate: experts(&gate),
            up: experts(&up),
            down: experts(&down),
        };
        for tokens in [1usize, 3, 40, GEMV_MAX_ROUTES / TOPK + 1] {
            let ids = (0..tokens * TOPK)
                .map(|_| lcg(&mut state) % EXPERTS as u32)
                .collect::<Vec<_>>();
            let indices = Tensor::from_vec(ids, (tokens, TOPK), &dev)?;
            let weights = (0..tokens * TOPK)
                .map(|_| (lcg(&mut state) % 100) as f32 / 100.0)
                .collect::<Vec<_>>();
            let weights = Tensor::from_vec(weights, (tokens, TOPK), &dev)?;
            let x = (0..tokens * N)
                .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x, (tokens, N), &dev)?.to_dtype(DType::F16)?;

            let shared_out = Tensor::randn(0f32, 1.0, (tokens, N), &dev)?.to_dtype(DType::F16)?;
            let gate_weight =
                (Tensor::randn(0f32, 1.0, (1, N), &dev)? * 0.1)?.to_dtype(DType::F16)?;
            let shared = SharedExpert {
                out: &shared_out,
                gate_weight: &gate_weight,
                precomputed_gate: None,
            };

            let x3 = x.reshape((tokens, 1, N))?;
            let g = grouped_gemm(&x3, &indices, &mlp.gate)?;
            let u = grouped_gemm(&x3, &indices, &mlp.up)?;
            let act = (u * candle_nn::ops::silu(&g)?)?.reshape((tokens, TOPK, N))?;
            let routed = grouped_gemm(&act, &indices, &mlp.down)?
                .reshape((tokens, TOPK, N))?
                .to_dtype(DType::F32)?
                .broadcast_mul(&weights.unsqueeze(2)?)?
                .sum(1)?;
            let shared_gate = candle_nn::ops::sigmoid(
                &x.to_dtype(DType::F32)?
                    .matmul(&gate_weight.to_dtype(DType::F32)?.t()?)?,
            )?;
            let with_shared = (&routed
                + shared_out
                    .to_dtype(DType::F32)?
                    .broadcast_mul(&shared_gate)?)?;
            let cases = vec![
                (
                    "routed",
                    moe_decode(&x, &indices, &weights, &mlp, None)?,
                    routed,
                ),
                (
                    "routed+shared",
                    moe_decode(&x, &indices, &weights, &mlp, Some(&shared))?,
                    with_shared,
                ),
            ];
            for (label, got, want) in cases {
                let got = got.expect("supported shape").to_dtype(DType::F32)?;
                let got = got.flatten_all()?.to_vec1::<f32>()?;
                let want = want.flatten_all()?.to_vec1::<f32>()?;
                let max_rel = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
                    .fold(0f32, f32::max);
                let tolerance = if tokens > 1 {
                    GROUPED_MLP_TOLERANCE
                } else {
                    TOLERANCE
                };
                assert!(
                    max_rel <= tolerance,
                    "{label} tokens={tokens}: max_rel={max_rel}"
                );
            }
        }
        Ok(())
    }

    struct HostProj {
        rows: usize,
        k: usize,
        packed: Vec<u8>,
        scales: Vec<F8E4M3>,
        global: Vec<f32>,
    }

    fn host_proj(state: &mut u64, rows: usize, k: usize, scale_span: u32) -> HostProj {
        HostProj {
            rows,
            k,
            packed: (0..EXPERTS * rows * k / 2)
                .map(|_| lcg(state) as u8)
                .collect(),
            scales: (0..EXPERTS * rows * k / GROUP)
                .map(|_| F8E4M3::from_f32(0.01 + (lcg(state) % scale_span) as f32 / 256.0))
                .collect(),
            global: (0..EXPERTS * rows)
                .map(|_| 0.5 + (lcg(state) % 100) as f32 / 100.0)
                .collect(),
        }
    }

    fn proj_reference(p: &HostProj, e: usize, x: &[f32]) -> Vec<f32> {
        (0..p.rows)
            .map(|n| {
                let mut acc = 0f32;
                for kk in 0..p.k {
                    let byte = p.packed[(e * p.rows + n) * p.k / 2 + kk / 2];
                    let nibble = if kk % 2 == 0 { byte & 0xf } else { byte >> 4 };
                    let scale = p.scales[(e * p.rows + n) * p.k / GROUP + kk / GROUP].to_f32();
                    acc += fp4(nibble) * scale * x[kk];
                }
                acc * p.global[e * p.rows + n]
            })
            .collect()
    }

    fn upload_padded(p: &HostProj, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let stack = pad_to_tile(ExpertTensors {
            weight: Tensor::from_vec(p.packed.clone(), (EXPERTS, p.rows, p.k / 2), &Device::Cpu)?
                .to_device(dev)?,
            scales: Tensor::from_vec(
                p.scales.clone(),
                (EXPERTS, p.rows, p.k / GROUP),
                &Device::Cpu,
            )?
            .to_device(dev)?,
            global_scales: Tensor::from_vec(p.global.clone(), (EXPERTS, p.rows), &Device::Cpu)?
                .to_device(dev)?,
            bias: None,
        })?;
        let (weight, scales) = lane_major(&stack.weight, &stack.scales)?;
        Ok((weight, scales, stack.global_scales))
    }

    #[test]
    fn padded_tp8_experts_match_the_unpadded_reference() -> Result<()> {
        const HIDDEN: usize = 2560;
        const INTER: usize = 80;
        const SCALE_SPAN: u32 = 6;
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        let mut state = 31u64;
        let gate = host_proj(&mut state, INTER, HIDDEN, SCALE_SPAN);
        let up = host_proj(&mut state, INTER, HIDDEN, SCALE_SPAN);
        let down = host_proj(&mut state, HIDDEN, INTER, SCALE_SPAN);
        let gate_t = upload_padded(&gate, &dev)?;
        let up_t = upload_padded(&up, &dev)?;
        let down_t = upload_padded(&down, &dev)?;
        assert_eq!(gate_t.0.dims(), &[EXPERTS, 96, HIDDEN / 2]);
        assert_eq!(gate_t.2.dims(), &[EXPERTS, 96]);
        assert_eq!(down_t.0.dims(), &[EXPERTS, HIDDEN, 48]);
        assert_eq!(down_t.1.dims(), &[EXPERTS, HIDDEN, 6]);
        fn experts(t: &(Tensor, Tensor, Tensor)) -> Experts<'_> {
            Experts {
                weight: &t.0,
                scales: &t.1,
                global_scales: &t.2,
            }
        }
        let mlp = ExpertMlp {
            gate: experts(&gate_t),
            up: experts(&up_t),
            down: experts(&down_t),
        };
        for tokens in [1usize, 3, 40, GEMV_MAX_ROUTES / TOPK + 1] {
            let ids = (0..tokens * TOPK)
                .map(|_| lcg(&mut state) % EXPERTS as u32)
                .collect::<Vec<_>>();
            let route_weights = (0..tokens * TOPK)
                .map(|_| (lcg(&mut state) % 100) as f32 / 100.0)
                .collect::<Vec<_>>();
            let x = (0..tokens * HIDDEN)
                .map(|_| f16::from_f32((lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0))
                .collect::<Vec<_>>();
            let x_f32 = x.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
            let mut want = vec![0f32; tokens * HIDDEN];
            for t in 0..tokens {
                let xt = &x_f32[t * HIDDEN..][..HIDDEN];
                for j in 0..TOPK {
                    let e = ids[t * TOPK + j] as usize;
                    let (g, u) = (proj_reference(&gate, e, xt), proj_reference(&up, e, xt));
                    let act = g
                        .iter()
                        .zip(&u)
                        .map(|(g, u)| f16::from_f32(g / (1.0 + (-g).exp()) * u).to_f32())
                        .collect::<Vec<_>>();
                    let y = proj_reference(&down, e, &act);
                    for h in 0..HIDDEN {
                        want[t * HIDDEN + h] += route_weights[t * TOPK + j] * y[h];
                    }
                }
            }
            let x = Tensor::from_vec(x, (tokens, HIDDEN), &Device::Cpu)?.to_device(&dev)?;
            let indices = Tensor::from_vec(ids, (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let route_weights =
                Tensor::from_vec(route_weights, (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let got = moe_decode(&x, &indices, &route_weights, &mlp, None)?
                .expect("the padded shapes are supported")
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_rel = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
                .fold(0f32, f32::max);
            let tolerance = if tokens > 1 {
                GROUPED_MLP_TOLERANCE
            } else {
                TOLERANCE
            };
            assert!(max_rel <= tolerance, "tokens={tokens}: max_rel={max_rel}");
        }
        Ok(())
    }

    #[test]
    fn weighted_route_sum_matches_f32_reduction() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        const TOKENS: usize = 37;
        const COLS: usize = 2560;
        let ys = Tensor::randn(0f32, 1.0, (TOKENS, TOPK, COLS), &dev)?.to_dtype(DType::F16)?;
        let weights = Tensor::rand(0f32, 1.0, (TOKENS, TOPK), &dev)?;
        let want = ys
            .to_dtype(DType::F32)?
            .broadcast_mul(&weights.unsqueeze(2)?)?
            .sum(1)?;
        let got = weighted_route_sum(&ys, &weights)?.expect("f16 on SM70");
        let diff = (got.to_dtype(DType::F32)? - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < TOLERANCE, "{diff}");
        Ok(())
    }

    #[test]
    fn grouped_mlp_stages_match_gemv() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        const TOKENS: usize = 80;
        let mut state = 9u64;
        let gate = upload(&host_experts(&mut state, N), &dev)?;
        let up = upload(&host_experts(&mut state, N), &dev)?;
        let down = upload(&host_experts(&mut state, N), &dev)?;
        fn experts(t: &(Tensor, Tensor, Tensor)) -> Experts<'_> {
            Experts {
                weight: &t.0,
                scales: &t.1,
                global_scales: &t.2,
            }
        }
        let (ge, ue, de) = (experts(&gate), experts(&up), experts(&down));
        let ids = (0..TOKENS * TOPK)
            .map(|_| lcg(&mut state) % EXPERTS as u32)
            .collect::<Vec<_>>();
        let indices = Tensor::from_vec(ids, (TOKENS, TOPK), &dev)?;
        let x = (0..TOKENS * N)
            .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
            .collect::<Vec<_>>();
        let x = Tensor::from_vec(x, (TOKENS, 1, N), &dev)?.to_dtype(DType::F16)?;
        let max_rel = |a: &Tensor, b: &Tensor| -> Result<f32> {
            let a = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(a.iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                .fold(0f32, f32::max))
        };

        let d = dispatch(&indices, EXPERTS)?;
        let act = gate_up_gemm(&x, &d, &ge, &ue)?;
        let want_act =
            (gemv(&x, &indices, &ue)? * candle_nn::ops::silu(&gemv(&x, &indices, &ge)?)?)?;
        let act_err = max_rel(&act, &want_act)?;
        let act3 = want_act.reshape((TOKENS, TOPK, N))?;
        let down_err = max_rel(
            &grouped_gemm_dispatched(&act3, &d, &de, N)?,
            &gemv(&act3, &indices, &de)?,
        )?;
        assert!(act_err <= TOLERANCE, "act max_rel={act_err}");
        assert!(down_err <= TOLERANCE, "down max_rel={down_err}");
        Ok(())
    }

    #[test]
    fn moe_decode_limits_cover_batch16_mtp4() {
        assert_eq!(GEMV_MAX_ROUTES, 800);
        assert_eq!(V100_MOE_FRONT_MAX_TOKENS, 80);
    }

    #[test]
    fn moe_decode_front_supports_m1_to_80() -> Result<()> {
        let Some(dev) = sm70_device() else {
            return Ok(());
        };
        const HIDDEN: usize = 2560;
        const SHARED_INTER: usize = 160;
        const N_EXP: usize = 512;
        const TOP_K: usize = 10;
        let rw = (Tensor::randn(0f32, 1.0, (N_EXP, HIDDEN), &dev)? / 50.0)?.to_dtype(DType::F16)?;
        let sg = (Tensor::randn(0f32, 1.0, (SHARED_INTER, HIDDEN), &dev)? / 50.0)?
            .to_dtype(DType::F16)?;
        let su = (Tensor::randn(0f32, 1.0, (SHARED_INTER, HIDDEN), &dev)? / 50.0)?
            .to_dtype(DType::F16)?;
        let sd = (Tensor::randn(0f32, 1.0, (HIDDEN, SHARED_INTER), &dev)? / 12.0)?
            .to_dtype(DType::F16)?;
        let front = V100MoeDecodeFront::new(&rw, &sg, &su, &sd)?.expect("SM70 front");
        for tokens in [1usize, 5, 24, 40, 64, 80] {
            let x = Tensor::randn(0f32, 1.0, (tokens, HIDDEN), &dev)?.to_dtype(DType::F16)?;
            let out = front.forward(&x, TOP_K, true, 1.0)?.expect("supported");
            assert_eq!(out.ids.dims(), [tokens, TOP_K]);
            assert_eq!(out.weights.dims(), [tokens, TOP_K]);
            assert_eq!(out.shared_out.dims(), [tokens, HIDDEN]);
        }
        let x81 = Tensor::randn(0f32, 1.0, (81, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        assert!(front.forward(&x81, TOP_K, true, 1.0)?.is_none());
        Ok(())
    }
}
