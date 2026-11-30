//! SM70 native MXFP4 MoE routing, grouped Tensor Core prefill, and decode kernels (`cuda/v100/dsv41_moe_mxfp4.cu`).
#![cfg_attr(not(feature = "v100"), allow(dead_code))]

#[cfg(feature = "v100")]
use core::ffi::c_void;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};
#[cfg(feature = "v100")]
use std::{collections::HashMap, sync::Mutex};

#[cfg(feature = "v100")]
use candle_core::{
    cuda_backend::cudarc::driver::{result::stream as cu_stream, sys, DevicePtr},
    DeviceLocation, Storage,
};
use candle_core::{DType, Device, Result, Tensor};

use crate::models::deepseek41::{
    config::ScoreFunc,
    mxfp4::{Mxfp4PackedTile, MXFP4_BLOCK, SM70_TILE_ROWS},
    route::RouteSettings,
};

pub const MAX_TOPK: usize = 16;
pub const MAX_ROUTE_EXPERTS: usize = 512;
pub const GROUPED_PREFILL_MIN_TOKENS: usize = 16;
pub const DEFAULT_PREFILL_MAX_TOKENS: usize = 4096;
pub const DEFAULT_SLICE_BUF_FLOATS: usize = 786_432;
pub const DEFAULT_ATOMIC_FREE_PASS_SLICES: usize = 16;
pub const MAX_ATOMIC_FREE_SLICE_BUF_FLOATS: usize = 48 * 1024 * 1024 / std::mem::size_of::<f32>();
pub const PREFILL_MIN_TOKENS_ENV: &str = "MISTRALRS_V100_DSV41_MXFP4_PREFILL_MIN_TOKENS";
pub const ATOMIC_FREE_PREFILL_ENV: &str = "MISTRALRS_V100_DSV41_MOE_ATOMIC_FREE";

const SCORE_SQRT_SOFTPLUS: i32 = 0;
const SCORE_SIGMOID: i32 = 1;
const SCORE_SOFTMAX: i32 = 2;
const DTYPE_F32_CODE: i32 = 0;
const DTYPE_F16_CODE: i32 = 1;
const VALUES_PER_BYTE: usize = 2;
const X_ALIGN_HALVES: usize = 8;
const WEIGHT_ALIGN_BYTES: u64 = 8;
const F16_ALIGN_BYTES: u64 = 16;
const DISPATCH_HEADER_WORDS: usize = 4;
const PREFILL_MIN_BLOCK_M: usize = 32;
const PREFILL_BLOCK_M_LARGE: usize = 64;
const PREFILL_M64_AVG_ROUTES_THRESHOLD: usize = 48;
const W2_BLOCK_COLS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Mxfp4ScoreFunc {
    SqrtSoftplus = SCORE_SQRT_SOFTPLUS,
    Sigmoid = SCORE_SIGMOID,
    Softmax = SCORE_SOFTMAX,
}

impl From<ScoreFunc> for Mxfp4ScoreFunc {
    fn from(func: ScoreFunc) -> Self {
        match func {
            ScoreFunc::SqrtSoftplus => Self::SqrtSoftplus,
            ScoreFunc::Sigmoid => Self::Sigmoid,
            ScoreFunc::Softmax => Self::Softmax,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mxfp4RouteSettings {
    pub experts: usize,
    pub topk: usize,
    pub score_func: Mxfp4ScoreFunc,
    pub norm_topk: bool,
    pub scale: f32,
}

impl From<RouteSettings> for Mxfp4RouteSettings {
    fn from(s: RouteSettings) -> Self {
        Self {
            experts: s.experts,
            topk: s.topk,
            score_func: s.score_func.into(),
            norm_topk: s.norm_topk,
            scale: s.scale,
        }
    }
}

mod ffi {
    use core::ffi::c_void;

    #[repr(C)]
    pub(super) struct Dsv41Mxfp4GateUpArgs {
        pub(super) x: *const c_void,
        pub(super) w1_weight: *const u8,
        pub(super) w1_scales: *const u8,
        pub(super) w1_row_scales: *const f32,
        pub(super) w3_weight: *const u8,
        pub(super) w3_scales: *const u8,
        pub(super) w3_row_scales: *const f32,
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) slot_of_expert: *const i32,
        pub(super) act: *mut c_void,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) slots: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) swiglu_limit: f32,
        pub(super) fold_weight: i32,
        pub(super) expert_base: i32,
        pub(super) local_experts: i32,
    }

    #[repr(C)]
    pub(super) struct Dsv41Mxfp4DownArgs {
        pub(super) act: *const c_void,
        pub(super) w2_weight: *const u8,
        pub(super) w2_scales: *const u8,
        pub(super) w2_row_scales: *const f32,
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) slot_of_expert: *const i32,
        pub(super) shared_out: *const f32,
        pub(super) out: *mut f32,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) slots: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) weight_folded: i32,
        pub(super) expert_base: i32,
        pub(super) local_experts: i32,
    }

    #[repr(C)]
    pub(super) struct Dsv41Mxfp4ForwardArgs {
        pub(super) x: *const c_void,
        pub(super) w1_weight: *const u8,
        pub(super) w1_scales: *const u8,
        pub(super) w1_row_scales: *const f32,
        pub(super) w3_weight: *const u8,
        pub(super) w3_scales: *const u8,
        pub(super) w3_row_scales: *const f32,
        pub(super) w2_weight: *const u8,
        pub(super) w2_scales: *const u8,
        pub(super) w2_row_scales: *const f32,
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) slot_of_expert: *const i32,
        pub(super) shared_out: *const f32,
        pub(super) act: *mut c_void,
        pub(super) out: *mut f32,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) slots: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) swiglu_limit: f32,
        pub(super) fold_weight: i32,
        pub(super) expert_base: i32,
        pub(super) local_experts: i32,
    }

    #[repr(C)]
    pub(super) struct Dsv41Mxfp4PrefillArgs {
        pub(super) x: *const c_void,
        pub(super) w1_weight: *const u8,
        pub(super) w1_scales: *const u8,
        pub(super) w1_row_scales: *const f32,
        pub(super) w3_weight: *const u8,
        pub(super) w3_scales: *const u8,
        pub(super) w3_row_scales: *const f32,
        pub(super) w2_weight: *const u8,
        pub(super) w2_scales: *const u8,
        pub(super) w2_row_scales: *const f32,
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) slot_of_expert: *const i32,
        pub(super) shared_out: *const c_void,
        pub(super) act: *mut c_void,
        pub(super) slice_buf: *mut f32,
        pub(super) sorted_route_ids: *mut i32,
        pub(super) route_to_pos: *mut i32,
        pub(super) tile_expert_slot: *mut i32,
        pub(super) tile_m_start: *mut i32,
        pub(super) tile_m_count: *mut i32,
        pub(super) dispatch_scratch: *mut i32,
        pub(super) out: *mut f32,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) slots: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) max_tokens: i32,
        pub(super) slice_buf_floats: i32,
        pub(super) shared_dtype: i32,
        pub(super) fold_weight: i32,
        pub(super) swiglu_limit: f32,
        pub(super) block_m_override: i32,
        pub(super) expert_base: i32,
        pub(super) local_experts: i32,
        pub(super) atomic_free: i32,
    }

    #[cfg(feature = "v100")]
    extern "C" {
        pub(super) fn mistralrs_v100_dsv41_mxfp4_supported(
            topk: i32,
            hidden: i32,
            inter: i32,
        ) -> bool;
        #[allow(dead_code)]
        pub(super) fn mistralrs_v100_dsv41_mxfp4_route_topk(
            logits: *const f32,
            bias: *const f32,
            ids: *mut u32,
            weights: *mut f32,
            tokens: i32,
            experts: i32,
            topk: i32,
            score_func: i32,
            norm_topk: i32,
            scale: f32,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_route_topk_typed(
            logits: *const c_void,
            logits_dtype: i32,
            bias: *const f32,
            ids: *mut u32,
            weights: *mut f32,
            tokens: i32,
            experts: i32,
            topk: i32,
            score_func: i32,
            norm_topk: i32,
            scale: f32,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_gate_up_swiglu(
            args: *const Dsv41Mxfp4GateUpArgs,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_down_sum(
            args: *const Dsv41Mxfp4DownArgs,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_forward(
            args: *const Dsv41Mxfp4ForwardArgs,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_prefill(
            args: *const Dsv41Mxfp4PrefillArgs,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_prefill_w13(
            args: *const Dsv41Mxfp4PrefillArgs,
            stream_raw: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_mxfp4_moe_prefill_w2_band(
            args: *const Dsv41Mxfp4PrefillArgs,
            col_base: i32,
            col_count: i32,
            band_out: *mut c_void,
            band_dtype: i32,
            band_stride: i32,
            stream_raw: i64,
        ) -> i32;
    }
}

pub const fn prefill_max_tiles(routes: usize, eff_slots: usize) -> usize {
    let upper = routes / PREFILL_MIN_BLOCK_M + eff_slots;
    if routes < upper {
        routes
    } else {
        upper
    }
}

pub const fn prefill_dispatch_words(eff_slots: usize) -> usize {
    DISPATCH_HEADER_WORDS + 2 * eff_slots
}

fn parse_atomic_free_env(val: Option<&str>) -> bool {
    val.map(|v| v.trim() != "0").unwrap_or(true)
}

pub fn atomic_free_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_atomic_free_env(std::env::var(ATOMIC_FREE_PREFILL_ENV).ok().as_deref())
    })
}

pub(crate) fn select_prefill_block_m_cpu(
    tokens: usize,
    topk: usize,
    experts: usize,
    local_experts: usize,
    slots: usize,
) -> usize {
    let routes = tokens.saturating_mul(topk);
    let local_routes = if experts > 0 && local_experts > 0 && local_experts < experts {
        ((routes as u128 * local_experts as u128) / experts as u128) as usize
    } else {
        routes
    };
    let eff_slots = if slots > 0 { slots } else { local_experts };
    if local_routes >= eff_slots.saturating_mul(PREFILL_M64_AVG_ROUTES_THRESHOLD) {
        PREFILL_BLOCK_M_LARGE
    } else {
        PREFILL_MIN_BLOCK_M
    }
}

fn atomic_free_slice_floats(routes: usize, cols: usize) -> usize {
    let floats_per_slice = routes.saturating_mul(W2_BLOCK_COLS).max(1);
    let max_slices_by_budget = (MAX_ATOMIC_FREE_SLICE_BUF_FLOATS / floats_per_slice).max(1);
    let pass_slices = cols
        .div_ceil(W2_BLOCK_COLS)
        .min(DEFAULT_ATOMIC_FREE_PASS_SLICES)
        .min(max_slices_by_budget)
        .max(1);
    routes
        .saturating_mul(W2_BLOCK_COLS)
        .saturating_mul(pass_slices)
}

pub fn grouped_prefill_min_tokens() -> usize {
    #[cfg(feature = "v100")]
    {
        static MIN_TOKENS: OnceLock<usize> = OnceLock::new();
        *MIN_TOKENS.get_or_init(|| {
            std::env::var(PREFILL_MIN_TOKENS_ENV)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v >= 1)
                .unwrap_or(GROUPED_PREFILL_MIN_TOKENS)
        })
    }
    #[cfg(not(feature = "v100"))]
    {
        GROUPED_PREFILL_MIN_TOKENS
    }
}

/// Stacked SM70 lane-major native MXFP4 projection bank `[slots, rows, cols]` on device.
#[derive(Clone, Debug)]
pub struct Mxfp4ExpertDevice {
    pub weight: Tensor,
    pub scales: Tensor,
    pub row_scales: Tensor,
    pub slot_of_expert: Option<Tensor>,
    pub slots: usize,
    pub rows: usize,
    pub cols: usize,
    pub expert_base: usize,
    pub total_experts: usize,
}

impl Mxfp4ExpertDevice {
    pub fn new(
        weight: Tensor,
        scales: Tensor,
        row_scales: Tensor,
        slots: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if slots == 0
            || rows == 0
            || cols == 0
            || !rows.is_multiple_of(SM70_TILE_ROWS)
            || !cols.is_multiple_of(MXFP4_BLOCK)
        {
            candle_core::bail!(
                "SM70 MXFP4 device bank requires non-zero slots, rows % {SM70_TILE_ROWS} == 0 and cols % {MXFP4_BLOCK} == 0, got slots={slots}, {rows}x{cols}"
            );
        }
        let dev = weight.device();
        if !dev.same_device(scales.device()) || !dev.same_device(row_scales.device()) {
            candle_core::bail!("MXFP4 device bank tensors must live on the same device");
        }
        let expected_weight_elems = slots * rows * (cols / VALUES_PER_BYTE);
        let expected_scale_elems = slots * rows * (cols / MXFP4_BLOCK);
        if weight.dtype() != DType::U8
            || !weight.is_contiguous()
            || weight.dim(0)? != slots
            || weight.elem_count() != expected_weight_elems
        {
            candle_core::bail!(
                "MXFP4 weight must be contiguous U8 with {expected_weight_elems} elems and leading dim {slots}, got {:?} {:?}",
                weight.dtype(),
                weight.dims()
            );
        }
        if scales.dtype() != DType::U8
            || !scales.is_contiguous()
            || scales.dim(0)? != slots
            || scales.elem_count() != expected_scale_elems
        {
            candle_core::bail!(
                "MXFP4 scales must be contiguous U8 with {expected_scale_elems} elems and leading dim {slots}, got {:?} {:?}",
                scales.dtype(),
                scales.dims()
            );
        }
        if row_scales.dtype() != DType::F32
            || !row_scales.is_contiguous()
            || row_scales.dims() != [slots, rows]
        {
            candle_core::bail!(
                "MXFP4 row_scales must be contiguous F32 [{slots}, {rows}], got {:?} {:?}",
                row_scales.dtype(),
                row_scales.dims()
            );
        }
        #[cfg(feature = "v100")]
        if dev.is_cuda() && dev_ptr(&weight)? % WEIGHT_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 weight pointer must be 8-byte aligned");
        }
        Ok(Self {
            weight,
            scales,
            row_scales,
            slot_of_expert: None,
            slots,
            rows,
            cols,
            expert_base: 0,
            total_experts: slots,
        })
    }

    pub fn with_expert_range(mut self, expert_base: usize, total_experts: usize) -> Result<Self> {
        let local = self
            .slot_of_expert
            .as_ref()
            .map(|t| t.dim(0))
            .transpose()?
            .unwrap_or(self.slots);
        if total_experts == 0 || expert_base + local > total_experts {
            candle_core::bail!(
                "MXFP4 expert range [{expert_base}, {}) exceeds total_experts={total_experts}",
                expert_base + local
            );
        }
        self.expert_base = expert_base;
        self.total_experts = total_experts;
        Ok(self)
    }

    pub fn with_slot_of_expert(mut self, slot_of_expert: Tensor) -> Result<Self> {
        if !self.device().same_device(slot_of_expert.device()) {
            candle_core::bail!("slot_of_expert must live on the same device as MXFP4 bank");
        }
        if slot_of_expert.dtype() != DType::I32
            || slot_of_expert.rank() != 1
            || slot_of_expert.dim(0)? == 0
            || !slot_of_expert.is_contiguous()
        {
            candle_core::bail!(
                "slot_of_expert must be contiguous 1D I32 with >= 1 expert, got {:?} {:?}",
                slot_of_expert.dtype(),
                slot_of_expert.dims()
            );
        }
        let map_len = slot_of_expert.dim(0)?;
        if self.total_experts < self.expert_base + map_len {
            self.total_experts = self.expert_base + map_len;
        }
        self.slot_of_expert = Some(slot_of_expert);
        Ok(self)
    }

    pub fn with_slot_of_expert_slice(self, map: &[i32]) -> Result<Self> {
        let dev = self.device().clone();
        let tensor = Tensor::from_slice(map, map.len(), &dev)?;
        self.with_slot_of_expert(tensor)
    }

    pub fn prefix_slots_view(
        &self,
        active_slots: usize,
        slot_of_expert: Option<Tensor>,
    ) -> Result<Self> {
        if active_slots == 0 || active_slots > self.slots {
            candle_core::bail!(
                "active_slots {active_slots} out of range 1..={}",
                self.slots
            );
        }
        let view = if active_slots == self.slots {
            Self {
                weight: self.weight.clone(),
                scales: self.scales.clone(),
                row_scales: self.row_scales.clone(),
                slot_of_expert: None,
                slots: self.slots,
                rows: self.rows,
                cols: self.cols,
                expert_base: self.expert_base,
                total_experts: self.total_experts,
            }
        } else {
            Self {
                weight: self.weight.narrow(0, 0, active_slots)?,
                scales: self.scales.narrow(0, 0, active_slots)?,
                row_scales: self.row_scales.narrow(0, 0, active_slots)?,
                slot_of_expert: None,
                slots: active_slots,
                rows: self.rows,
                cols: self.cols,
                expert_base: self.expert_base,
                total_experts: self.total_experts,
            }
        };
        match slot_of_expert.or_else(|| self.slot_of_expert.clone()) {
            Some(map) => view.with_slot_of_expert(map),
            None => Ok(view),
        }
    }

    pub(crate) fn from_packed_tiles(tiles: &[Mxfp4PackedTile], device: &Device) -> Result<Self> {
        let Some(first) = tiles.first() else {
            candle_core::bail!("MXFP4 device bank requires at least one packed tile");
        };
        let slots = tiles.len();
        let rows = first.rows;
        let cols = first.cols;
        let w_per = rows * (cols / VALUES_PER_BYTE);
        let s_per = rows * (cols / MXFP4_BLOCK);
        let mut weight = Vec::with_capacity(slots * w_per);
        let mut scales = Vec::with_capacity(slots * s_per);
        let mut row_scales = Vec::with_capacity(slots * rows);
        for tile in tiles {
            if tile.rows != rows || tile.cols != cols {
                candle_core::bail!(
                    "mismatched MXFP4 packed tile shape {}x{}, expected {rows}x{cols}",
                    tile.rows,
                    tile.cols
                );
            }
            if tile.weight.len() != w_per
                || tile.scales.len() != s_per
                || tile.row_scales.len() != rows
            {
                candle_core::bail!("corrupt MXFP4 packed tile payload length");
            }
            weight.extend_from_slice(&tile.weight);
            scales.extend_from_slice(&tile.scales);
            row_scales.extend_from_slice(&tile.row_scales);
        }
        Self::new(
            Tensor::from_vec(weight, (slots, w_per), device)?,
            Tensor::from_vec(scales, (slots, s_per), device)?,
            Tensor::from_vec(row_scales, (slots, rows), device)?,
            slots,
            rows,
            cols,
        )
    }

    pub fn device(&self) -> &Device {
        self.weight.device()
    }

    pub fn total_bytes(&self) -> usize {
        self.weight.elem_count()
            + self.scales.elem_count()
            + self.row_scales.elem_count() * core::mem::size_of::<f32>()
    }
}

/// Pre-allocated device workspace for grouped SM70 MXFP4 MoE prefill and decode activation reuse.
#[derive(Debug)]
pub struct Mxfp4PrefillWorkspace {
    act: Tensor,
    slice_buf: Tensor,
    sorted_route_ids: Tensor,
    route_to_pos: Tensor,
    tile_expert_slot: Tensor,
    tile_m_start: Tensor,
    tile_m_count: Tensor,
    dispatch_scratch: Tensor,
    slice_buf_zeroed: AtomicBool,
    max_tokens: usize,
    max_topk: usize,
    max_inter: usize,
    max_slots: usize,
    slice_buf_floats: usize,
}

impl Mxfp4PrefillWorkspace {
    pub fn new(
        max_tokens: usize,
        max_topk: usize,
        max_inter: usize,
        max_slots: usize,
        device: &Device,
    ) -> Result<Self> {
        Self::with_slice_floats(
            max_tokens,
            max_topk,
            max_inter,
            max_slots,
            DEFAULT_SLICE_BUF_FLOATS,
            device,
        )
    }

    pub fn with_slice_floats(
        max_tokens: usize,
        max_topk: usize,
        max_inter: usize,
        max_slots: usize,
        slice_buf_floats: usize,
        device: &Device,
    ) -> Result<Self> {
        let max_tokens = max_tokens.max(1);
        let max_topk = max_topk.max(1);
        let max_inter = max_inter.max(MXFP4_BLOCK);
        let max_slots = max_slots.max(1);
        let slice_buf_floats = slice_buf_floats
            .max(MXFP4_BLOCK)
            .next_multiple_of(MXFP4_BLOCK);
        let max_routes = max_tokens * max_topk;
        let max_tiles = prefill_max_tiles(max_routes, max_slots).max(1);
        let dispatch_words = prefill_dispatch_words(max_slots);

        // Zeroed once at allocation; legacy atomic finalize streams zeros back via st.global.cs.v4.f32.
        let slice_buf = Tensor::zeros(slice_buf_floats, DType::F32, device)?;
        let (
            act,
            sorted_route_ids,
            route_to_pos,
            tile_expert_slot,
            tile_m_start,
            tile_m_count,
            dispatch_scratch,
        ) = if device.is_cuda() {
            // Safety: kernels overwrite every active element of these scratch buffers before reading them.
            unsafe {
                (
                    Tensor::empty((max_routes, max_inter), DType::F16, device)?,
                    Tensor::empty(max_routes, DType::I32, device)?,
                    Tensor::empty(max_routes, DType::I32, device)?,
                    Tensor::empty(max_tiles, DType::I32, device)?,
                    Tensor::empty(max_tiles, DType::I32, device)?,
                    Tensor::empty(max_tiles, DType::I32, device)?,
                    Tensor::empty(dispatch_words, DType::I32, device)?,
                )
            }
        } else {
            (
                Tensor::zeros((max_routes, max_inter), DType::F16, device)?,
                Tensor::zeros(max_routes, DType::I32, device)?,
                Tensor::zeros(max_routes, DType::I32, device)?,
                Tensor::zeros(max_tiles, DType::I32, device)?,
                Tensor::zeros(max_tiles, DType::I32, device)?,
                Tensor::zeros(max_tiles, DType::I32, device)?,
                Tensor::zeros(dispatch_words, DType::I32, device)?,
            )
        };

        Ok(Self {
            act,
            slice_buf,
            sorted_route_ids,
            route_to_pos,
            tile_expert_slot,
            tile_m_start,
            tile_m_count,
            dispatch_scratch,
            slice_buf_zeroed: AtomicBool::new(true),
            max_tokens,
            max_topk,
            max_inter,
            max_slots,
            slice_buf_floats,
        })
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn slice_buf_floats(&self) -> usize {
        self.slice_buf_floats
    }

    pub fn device(&self) -> &Device {
        self.slice_buf.device()
    }

    pub fn ensure_shape(&mut self, topk: usize, inter: usize, slots: usize) -> Result<()> {
        let need_routes = self.max_tokens * topk;
        let need_act = need_routes * inter;
        let need_tiles = prefill_max_tiles(need_routes, slots).max(1);
        let need_dispatch = prefill_dispatch_words(slots);
        let dev = self.device().clone();

        if self.act.elem_count() < need_act {
            self.act = if dev.is_cuda() {
                unsafe { Tensor::empty((need_routes, inter), DType::F16, &dev)? }
            } else {
                Tensor::zeros((need_routes, inter), DType::F16, &dev)?
            };
        }
        if self.sorted_route_ids.elem_count() < need_routes {
            self.sorted_route_ids = if dev.is_cuda() {
                unsafe { Tensor::empty(need_routes, DType::I32, &dev)? }
            } else {
                Tensor::zeros(need_routes, DType::I32, &dev)?
            };
        }
        if self.route_to_pos.elem_count() < need_routes {
            self.route_to_pos = if dev.is_cuda() {
                unsafe { Tensor::empty(need_routes, DType::I32, &dev)? }
            } else {
                Tensor::zeros(need_routes, DType::I32, &dev)?
            };
        }
        if self.tile_expert_slot.elem_count() < need_tiles {
            if dev.is_cuda() {
                unsafe {
                    self.tile_expert_slot = Tensor::empty(need_tiles, DType::I32, &dev)?;
                    self.tile_m_start = Tensor::empty(need_tiles, DType::I32, &dev)?;
                    self.tile_m_count = Tensor::empty(need_tiles, DType::I32, &dev)?;
                }
            } else {
                self.tile_expert_slot = Tensor::zeros(need_tiles, DType::I32, &dev)?;
                self.tile_m_start = Tensor::zeros(need_tiles, DType::I32, &dev)?;
                self.tile_m_count = Tensor::zeros(need_tiles, DType::I32, &dev)?;
            }
        }
        if self.dispatch_scratch.elem_count() < need_dispatch {
            self.dispatch_scratch = if dev.is_cuda() {
                unsafe { Tensor::empty(need_dispatch, DType::I32, &dev)? }
            } else {
                Tensor::zeros(need_dispatch, DType::I32, &dev)?
            };
        }
        self.max_topk = self.max_topk.max(topk);
        self.max_inter = self.max_inter.max(inter);
        self.max_slots = self.max_slots.max(slots);
        Ok(())
    }
}

#[cfg(feature = "v100")]
type WorkspacePoolMap = Mutex<HashMap<DeviceLocation, Vec<Mxfp4PrefillWorkspace>>>;

#[cfg(feature = "v100")]
static PREFILL_WORKSPACE_POOL: OnceLock<WorkspacePoolMap> = OnceLock::new();

#[cfg(feature = "v100")]
fn prefill_workspace_pool() -> &'static WorkspacePoolMap {
    PREFILL_WORKSPACE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(feature = "v100")]
struct WorkspaceLease {
    loc: DeviceLocation,
    ws: Option<Mxfp4PrefillWorkspace>,
}

#[cfg(feature = "v100")]
impl WorkspaceLease {
    fn checkout(dev: &Device, topk: usize, inter: usize, slots: usize) -> Result<Self> {
        let loc = dev.location();
        let existing = prefill_workspace_pool()
            .lock()
            .expect("MXFP4 prefill workspace pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let ws = match existing {
            Some(mut ws) => {
                ws.ensure_shape(topk, inter, slots)?;
                ws
            }
            None => {
                Mxfp4PrefillWorkspace::new(DEFAULT_PREFILL_MAX_TOKENS, topk, inter, slots, dev)?
            }
        };
        Ok(Self { loc, ws: Some(ws) })
    }

    fn get(&self) -> &Mxfp4PrefillWorkspace {
        self.ws.as_ref().expect("leased MXFP4 prefill workspace")
    }
}

#[cfg(feature = "v100")]
type SliceBufPoolMap = Mutex<HashMap<DeviceLocation, Vec<Tensor>>>;

#[cfg(feature = "v100")]
static PREFILL_SLICE_POOL: OnceLock<SliceBufPoolMap> = OnceLock::new();

#[cfg(feature = "v100")]
static PREFILL_RAW_SLICE_POOL: OnceLock<SliceBufPoolMap> = OnceLock::new();

#[cfg(feature = "v100")]
fn slice_pool_for(zeroed: bool) -> &'static SliceBufPoolMap {
    let lock = if zeroed {
        &PREFILL_SLICE_POOL
    } else {
        &PREFILL_RAW_SLICE_POOL
    };
    lock.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(feature = "v100")]
pub(crate) fn purge_prefill_scratch(device: &Device) {
    let loc = device.location();
    if let Some(pool) = PREFILL_WORKSPACE_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&loc);
        }
    }
    for pool_lock in [PREFILL_SLICE_POOL.get(), PREFILL_RAW_SLICE_POOL.get()] {
        if let Some(pool) = pool_lock {
            if let Ok(mut guard) = pool.lock() {
                guard.remove(&loc);
            }
        }
    }
}

#[cfg(feature = "v100")]
struct SliceBufLease {
    loc: DeviceLocation,
    pool: &'static SliceBufPoolMap,
    buf: Option<Tensor>,
    clean: bool,
}

#[cfg(feature = "v100")]
impl SliceBufLease {
    fn checkout(dev: &Device, need_floats: usize, zeroed: bool) -> Result<Self> {
        let loc = dev.location();
        let pool = slice_pool_for(zeroed);
        let existing = pool
            .lock()
            .expect("MXFP4 prefill slice pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let buf = match existing {
            Some(buf) if buf.elem_count() >= need_floats => buf,
            _ if zeroed => Tensor::zeros(need_floats, DType::F32, dev)?,
            // Safety: atomic-free W2 overwrites every active sorted_out entry before finalize reads it.
            _ => unsafe { Tensor::empty(need_floats, DType::F32, dev)? },
        };
        Ok(Self {
            loc,
            pool,
            buf: Some(buf),
            clean: false,
        })
    }

    fn tensor(&self) -> &Tensor {
        self.buf.as_ref().expect("leased MXFP4 slice_buf")
    }

    fn mark_clean(&mut self) {
        self.clean = true;
    }
}

#[cfg(feature = "v100")]
impl Drop for SliceBufLease {
    fn drop(&mut self) {
        if self.clean {
            if let Some(buf) = self.buf.take() {
                if let Ok(mut guard) = self.pool.lock() {
                    guard.entry(self.loc).or_default().push(buf);
                }
            }
        }
    }
}

#[cfg(feature = "v100")]
enum SliceBufHolder<'a> {
    Workspace(&'a Tensor),
    Capture(Tensor),
    Leased(SliceBufLease),
}

#[cfg(feature = "v100")]
impl SliceBufHolder<'_> {
    fn tensor(&self) -> &Tensor {
        match self {
            Self::Workspace(t) => t,
            Self::Capture(t) => t,
            Self::Leased(lease) => lease.tensor(),
        }
    }

    fn finish_ok(&mut self, ws: &Mxfp4PrefillWorkspace, zeroed_on_success: bool) {
        match self {
            Self::Workspace(_) => {
                if zeroed_on_success {
                    ws.slice_buf_zeroed.store(true, Ordering::Relaxed);
                }
            }
            Self::Capture(_) => {}
            Self::Leased(lease) => lease.mark_clean(),
        }
    }
}

#[cfg(feature = "v100")]
fn zero_cuda_f32_tensor(t: &Tensor, dev: &Device) -> Result<()> {
    let cuda_stream = dev.as_cuda_device()?.cuda_stream();
    cuda_stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let ptr = call_ptr(t)?;
    let bytes = t.elem_count() * core::mem::size_of::<f32>();
    unsafe {
        sys::cuMemsetD8Async(ptr, 0, bytes, cuda_stream.cu_stream())
            .result()
            .map_err(candle_core::Error::wrap)
    }
}

#[cfg(feature = "v100")]
fn acquire_slice_buf<'a>(
    ws: &'a Mxfp4PrefillWorkspace,
    dev: &Device,
    need_floats: usize,
    atomic_free: bool,
) -> Result<SliceBufHolder<'a>> {
    if ws.slice_buf.elem_count() >= need_floats {
        if atomic_free {
            ws.slice_buf_zeroed.store(false, Ordering::Relaxed);
        } else if !ws.slice_buf_zeroed.swap(false, Ordering::Relaxed) {
            zero_cuda_f32_tensor(&ws.slice_buf, dev)?;
        }
        return Ok(SliceBufHolder::Workspace(&ws.slice_buf));
    }
    if is_capturing(dev) {
        let t = if atomic_free {
            // Safety: atomic-free W2 overwrites every active sorted_out entry before finalize reads it.
            unsafe { Tensor::empty(need_floats, DType::F32, dev)? }
        } else {
            Tensor::zeros(need_floats, DType::F32, dev)?
        };
        return Ok(SliceBufHolder::Capture(t));
    }
    Ok(SliceBufHolder::Leased(SliceBufLease::checkout(
        dev,
        need_floats,
        !atomic_free,
    )?))
}

#[cfg(feature = "v100")]
impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            if let Ok(mut guard) = prefill_workspace_pool().lock() {
                guard.entry(self.loc).or_default().push(ws);
            }
        }
    }
}

#[cfg(feature = "v100")]
fn is_capturing(device: &Device) -> bool {
    let Ok(cuda) = device.as_cuda_device() else {
        return false;
    };
    let status = unsafe { cu_stream::is_capturing(cuda.cuda_stream().cu_stream()) };
    !matches!(
        status,
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

pub fn supported(topk: usize, hidden: usize, inter: usize) -> bool {
    let Ok(topk_i) = i32::try_from(topk) else {
        return false;
    };
    let Ok(hidden_i) = i32::try_from(hidden) else {
        return false;
    };
    let Ok(inter_i) = i32::try_from(inter) else {
        return false;
    };
    #[cfg(feature = "v100")]
    {
        unsafe { ffi::mistralrs_v100_dsv41_mxfp4_supported(topk_i, hidden_i, inter_i) }
    }
    #[cfg(not(feature = "v100"))]
    {
        topk_i >= 1
            && topk_i <= MAX_TOPK as i32
            && hidden_i > 0
            && hidden_i % MXFP4_BLOCK as i32 == 0
            && inter_i > 0
            && inter_i % MXFP4_BLOCK as i32 == 0
    }
}

#[cfg(feature = "v100")]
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
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

#[cfg(feature = "v100")]
fn call_ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    dev_ptr(t)
}

#[cfg(feature = "v100")]
fn stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

#[cfg(feature = "v100")]
fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 MXFP4 {what} failed with CUDA status {status}");
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn expect_cuda(t: &Tensor, name: &str, dtype: DType, dims: &[usize]) -> Result<u64> {
    if !t.device().is_cuda() {
        candle_core::bail!("{name} must be a CUDA tensor");
    }
    if t.dtype() != dtype || t.dims() != dims || !t.is_contiguous() {
        candle_core::bail!(
            "{name} must be contiguous {dtype:?} with shape {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    call_ptr(t)
}

#[cfg(feature = "v100")]
fn expect_cuda_f16_or_f32(t: &Tensor, name: &str, dims: &[usize]) -> Result<(u64, i32)> {
    if !t.device().is_cuda() {
        candle_core::bail!("{name} must be a CUDA tensor");
    }
    let code = match t.dtype() {
        DType::F32 => DTYPE_F32_CODE,
        DType::F16 => DTYPE_F16_CODE,
        other => candle_core::bail!("{name} must be F16 or F32, got {other:?}"),
    };
    if t.dims() != dims || !t.is_contiguous() {
        candle_core::bail!(
            "{name} must be contiguous {:?} with shape {dims:?}, got {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok((call_ptr(t)?, code))
}

#[cfg(feature = "v100")]
fn f16_rows(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F16)?.contiguous()?;
    if x.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
        Ok(x)
    } else {
        x.copy()
    }
}

pub fn route_topk_into(
    logits: &Tensor,
    bias: Option<&Tensor>,
    ids: &Tensor,
    weights: &Tensor,
    settings: Mxfp4RouteSettings,
) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (logits, bias, ids, weights, settings);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 route_topk requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts) = logits.dims2()?;
        if experts != settings.experts
            || experts == 0
            || experts > MAX_ROUTE_EXPERTS
            || settings.topk == 0
            || settings.topk > MAX_TOPK
            || settings.topk > experts
        {
            candle_core::bail!(
                "invalid MXFP4 route settings: logits={:?}, settings={settings:?}",
                logits.dims()
            );
        }
        let (logits_ptr, logits_dtype) =
            expect_cuda_f16_or_f32(logits, "logits", &[tokens, experts])?;
        let bias_ptr = match bias {
            Some(b) => {
                if !b.device().same_device(logits.device()) {
                    candle_core::bail!("bias must be on the same CUDA device as logits");
                }
                expect_cuda(b, "bias", DType::F32, &[experts])? as *const f32
            }
            None => core::ptr::null(),
        };
        if !ids.device().same_device(logits.device())
            || !weights.device().same_device(logits.device())
        {
            candle_core::bail!("route outputs must be on the same CUDA device as logits");
        }
        let ids_ptr = expect_cuda(ids, "ids", DType::U32, &[tokens, settings.topk])?;
        let weights_ptr = expect_cuda(weights, "weights", DType::F32, &[tokens, settings.topk])?;
        if tokens == 0 {
            return Ok(());
        }
        let status = unsafe {
            ffi::mistralrs_v100_dsv41_mxfp4_route_topk_typed(
                logits_ptr as *const c_void,
                logits_dtype,
                bias_ptr,
                ids_ptr as *mut u32,
                weights_ptr as *mut f32,
                i32::try_from(tokens)
                    .map_err(|_| candle_core::Error::msg("token count overflows i32"))?,
                experts as i32,
                settings.topk as i32,
                settings.score_func as i32,
                i32::from(settings.norm_topk),
                settings.scale,
                stream(logits.device())?,
            )
        };
        check(status, "route_topk")
    }
}

pub fn route_topk(
    logits: &Tensor,
    bias: Option<&Tensor>,
    settings: Mxfp4RouteSettings,
) -> Result<(Tensor, Tensor)> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (logits, bias, settings);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 route_topk requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _) = logits.dims2()?;
        let dev = logits.device();
        let logits = match logits.dtype() {
            DType::F16 | DType::F32 => logits.contiguous()?,
            _ => logits.to_dtype(DType::F32)?.contiguous()?,
        };
        let bias = bias
            .map(|b| b.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        // Safety: route_topk_into writes every element of ids and weights when tokens > 0.
        let (ids, weights) = if tokens == 0 {
            (
                Tensor::zeros((0, settings.topk), DType::U32, dev)?,
                Tensor::zeros((0, settings.topk), DType::F32, dev)?,
            )
        } else {
            unsafe {
                (
                    Tensor::empty((tokens, settings.topk), DType::U32, dev)?,
                    Tensor::empty((tokens, settings.topk), DType::F32, dev)?,
                )
            }
        };
        route_topk_into(&logits, bias.as_ref(), &ids, &weights, settings)?;
        Ok((ids, weights))
    }
}

pub struct Mxfp4GateUpInput<'a> {
    pub x: &'a Tensor,
    pub w1: &'a Mxfp4ExpertDevice,
    pub w3: &'a Mxfp4ExpertDevice,
    pub ids: &'a Tensor,
    pub topk_weights: Option<&'a Tensor>,
    pub slot_of_expert: Option<&'a Tensor>,
    pub swiglu_limit: f32,
    pub fold_weight: bool,
}

pub struct Mxfp4DownInput<'a> {
    pub act: &'a Tensor,
    pub w2: &'a Mxfp4ExpertDevice,
    pub ids: &'a Tensor,
    pub topk_weights: Option<&'a Tensor>,
    pub slot_of_expert: Option<&'a Tensor>,
    pub shared_out: Option<&'a Tensor>,
    pub weight_folded: bool,
}

pub struct Mxfp4MoeInput<'a> {
    pub x: &'a Tensor,
    pub w1: &'a Mxfp4ExpertDevice,
    pub w3: &'a Mxfp4ExpertDevice,
    pub w2: &'a Mxfp4ExpertDevice,
    pub ids: &'a Tensor,
    pub topk_weights: &'a Tensor,
    pub slot_of_expert: Option<&'a Tensor>,
    pub shared_out: Option<&'a Tensor>,
    pub swiglu_limit: f32,
    pub fold_weight: bool,
}

#[cfg(feature = "v100")]
fn effective_slot_map<'a>(
    explicit: Option<&'a Tensor>,
    bank: &'a Mxfp4ExpertDevice,
) -> Option<&'a Tensor> {
    explicit.or(bank.slot_of_expert.as_ref())
}

#[cfg(feature = "v100")]
fn validate_gate_up_shapes(
    args: &Mxfp4GateUpInput<'_>,
) -> Result<(usize, usize, usize, usize, usize)> {
    let (tokens, hidden) = args.x.dims2()?;
    let (id_tokens, topk) = args.ids.dims2()?;
    if id_tokens != tokens {
        candle_core::bail!(
            "MXFP4 gate_up shape mismatch: x={:?}, ids={:?}",
            args.x.dims(),
            args.ids.dims()
        );
    }
    if args.fold_weight {
        let Some(weights) = args.topk_weights else {
            candle_core::bail!("MXFP4 gate_up fold_weight=true requires topk_weights");
        };
        if weights.dims() != [tokens, topk] {
            candle_core::bail!(
                "MXFP4 gate_up topk_weights {:?} != [{tokens}, {topk}]",
                weights.dims()
            );
        }
    } else if let Some(weights) = args.topk_weights {
        if weights.dims() != [tokens, topk] {
            candle_core::bail!(
                "MXFP4 gate_up topk_weights {:?} != [{tokens}, {topk}]",
                weights.dims()
            );
        }
    }
    let inter = args.w1.rows;
    if args.w1.cols != hidden
        || args.w3.rows != inter
        || args.w3.cols != hidden
        || args.w1.slots != args.w3.slots
    {
        candle_core::bail!(
            "MXFP4 gate_up projection mismatch: w1=({},{}x{}), w3=({},{}x{}), hidden={hidden}",
            args.w1.slots,
            args.w1.rows,
            args.w1.cols,
            args.w3.slots,
            args.w3.rows,
            args.w3.cols
        );
    }
    if !supported(topk, hidden, inter) {
        candle_core::bail!(
            "MXFP4 MoE shape topk={topk}, hidden={hidden}, inter={inter} is unsupported on SM70"
        );
    }
    let dev = args.x.device();
    if !dev.is_cuda()
        || !dev.same_device(args.w1.device())
        || !dev.same_device(args.w3.device())
        || !dev.same_device(args.ids.device())
    {
        candle_core::bail!("all MXFP4 gate_up tensors must reside on the same CUDA device");
    }
    if let Some(weights) = args.topk_weights {
        if !dev.same_device(weights.device()) {
            candle_core::bail!("topk_weights must live on the same CUDA device");
        }
    }
    let experts = match effective_slot_map(args.slot_of_expert, args.w1) {
        Some(map) => {
            if !dev.same_device(map.device()) {
                candle_core::bail!("slot_of_expert must live on the same CUDA device");
            }
            map.dim(0)?
        }
        None => args.w1.slots,
    };
    if experts == 0 {
        candle_core::bail!("experts must be >= 1");
    }
    Ok((tokens, experts, topk, hidden, inter))
}

#[cfg(feature = "v100")]
fn validate_down_shapes(args: &Mxfp4DownInput<'_>) -> Result<(usize, usize, usize, usize, usize)> {
    let (id_tokens, topk) = args.ids.dims2()?;
    let (routes, inter) = args.act.dims2()?;
    if routes != id_tokens * topk {
        candle_core::bail!(
            "MXFP4 down_sum shape mismatch: act={:?}, ids={:?}",
            args.act.dims(),
            args.ids.dims()
        );
    }
    let tokens = id_tokens;
    if !args.weight_folded {
        let Some(weights) = args.topk_weights else {
            candle_core::bail!("MXFP4 down_sum weight_folded=false requires topk_weights");
        };
        if weights.dims() != [tokens, topk] {
            candle_core::bail!(
                "MXFP4 down_sum topk_weights {:?} != [{tokens}, {topk}]",
                weights.dims()
            );
        }
    } else if let Some(weights) = args.topk_weights {
        if weights.dims() != [tokens, topk] {
            candle_core::bail!(
                "MXFP4 down_sum topk_weights {:?} != [{tokens}, {topk}]",
                weights.dims()
            );
        }
    }
    let hidden = args.w2.rows;
    if args.w2.cols != inter {
        candle_core::bail!(
            "MXFP4 down_sum projection mismatch: w2=({},{}x{}), inter={inter}",
            args.w2.slots,
            args.w2.rows,
            args.w2.cols
        );
    }
    if !supported(topk, hidden, inter) {
        candle_core::bail!(
            "MXFP4 MoE shape topk={topk}, hidden={hidden}, inter={inter} is unsupported on SM70"
        );
    }
    let dev = args.act.device();
    if !dev.is_cuda() || !dev.same_device(args.w2.device()) || !dev.same_device(args.ids.device()) {
        candle_core::bail!("all MXFP4 down_sum tensors must reside on the same CUDA device");
    }
    if let Some(weights) = args.topk_weights {
        if !dev.same_device(weights.device()) {
            candle_core::bail!("topk_weights must live on the same CUDA device");
        }
    }
    let experts = match effective_slot_map(args.slot_of_expert, args.w2) {
        Some(map) => {
            if !dev.same_device(map.device()) {
                candle_core::bail!("slot_of_expert must live on the same CUDA device");
            }
            map.dim(0)?
        }
        None => args.w2.slots,
    };
    if experts == 0 {
        candle_core::bail!("experts must be >= 1");
    }
    if let Some(shared) = args.shared_out {
        if !dev.same_device(shared.device()) {
            candle_core::bail!("shared_out must live on the same CUDA device");
        }
    }
    Ok((tokens, experts, topk, hidden, inter))
}

#[cfg(feature = "v100")]
fn validate_moe_shapes(args: &Mxfp4MoeInput<'_>) -> Result<(usize, usize, usize, usize, usize)> {
    let (tokens, hidden) = args.x.dims2()?;
    let (id_tokens, topk) = args.ids.dims2()?;
    if id_tokens != tokens || args.topk_weights.dims() != [tokens, topk] {
        candle_core::bail!(
            "MXFP4 MoE shape mismatch: x={:?}, ids={:?}, topk_weights={:?}",
            args.x.dims(),
            args.ids.dims(),
            args.topk_weights.dims()
        );
    }
    let inter = args.w1.rows;
    if args.w1.cols != hidden
        || args.w3.rows != inter
        || args.w3.cols != hidden
        || args.w2.rows != hidden
        || args.w2.cols != inter
        || args.w1.slots != args.w3.slots
        || args.w1.slots != args.w2.slots
    {
        candle_core::bail!(
            "MXFP4 MoE projection mismatch: w1=({},{}x{}), w3=({},{}x{}), w2=({},{}x{}), hidden={hidden}",
            args.w1.slots,
            args.w1.rows,
            args.w1.cols,
            args.w3.slots,
            args.w3.rows,
            args.w3.cols,
            args.w2.slots,
            args.w2.rows,
            args.w2.cols
        );
    }
    if !supported(topk, hidden, inter) {
        candle_core::bail!(
            "MXFP4 MoE shape topk={topk}, hidden={hidden}, inter={inter} is unsupported on SM70"
        );
    }
    let dev = args.x.device();
    if !dev.is_cuda()
        || !dev.same_device(args.w1.device())
        || !dev.same_device(args.w3.device())
        || !dev.same_device(args.w2.device())
        || !dev.same_device(args.ids.device())
        || !dev.same_device(args.topk_weights.device())
    {
        candle_core::bail!("all MXFP4 MoE tensors must reside on the same CUDA device");
    }
    let experts = match effective_slot_map(args.slot_of_expert, args.w1) {
        Some(map) => {
            if !dev.same_device(map.device()) {
                candle_core::bail!("slot_of_expert must live on the same CUDA device");
            }
            map.dim(0)?
        }
        None => args.w1.slots,
    };
    if experts == 0 {
        candle_core::bail!("experts must be >= 1");
    }
    if let Some(shared) = args.shared_out {
        if !dev.same_device(shared.device()) {
            candle_core::bail!("shared_out must live on the same CUDA device");
        }
    }
    Ok((tokens, experts, topk, hidden, inter))
}

pub fn moe_gate_up_swiglu_into(args: &Mxfp4GateUpInput<'_>, act: &Tensor) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, act);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_gate_up_swiglu requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts, topk, hidden, inter) = validate_gate_up_shapes(args)?;
        let dev = args.x.device();
        if !dev.same_device(act.device()) {
            candle_core::bail!("act must reside on the same CUDA device as x");
        }
        let x_ptr = expect_cuda(args.x, "x", DType::F16, &[tokens, hidden])?;
        let ids_ptr = expect_cuda(args.ids, "ids", DType::U32, &[tokens, topk])?;
        let weights_ptr = match args.topk_weights {
            Some(w) => expect_cuda(w, "topk_weights", DType::F32, &[tokens, topk])? as *const f32,
            None => core::ptr::null(),
        };
        let slot_ptr = match effective_slot_map(args.slot_of_expert, args.w1) {
            Some(map) => expect_cuda(map, "slot_of_expert", DType::I32, &[experts])? as *const i32,
            None => core::ptr::null(),
        };
        let act_ptr = expect_cuda(act, "act", DType::F16, &[tokens * topk, inter])?;
        if x_ptr % F16_ALIGN_BYTES != 0 || act_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 x and act pointers must be 16-byte aligned");
        }
        if tokens == 0 {
            return Ok(());
        }
        let local_experts = experts;
        let total_experts = args
            .w1
            .total_experts
            .max(args.w1.expert_base + local_experts);
        let ffi_args = ffi::Dsv41Mxfp4GateUpArgs {
            x: x_ptr as *const c_void,
            w1_weight: call_ptr(&args.w1.weight)? as *const u8,
            w1_scales: call_ptr(&args.w1.scales)? as *const u8,
            w1_row_scales: call_ptr(&args.w1.row_scales)? as *const f32,
            w3_weight: call_ptr(&args.w3.weight)? as *const u8,
            w3_scales: call_ptr(&args.w3.scales)? as *const u8,
            w3_row_scales: call_ptr(&args.w3.row_scales)? as *const f32,
            ids: ids_ptr as *const u32,
            topk_weights: weights_ptr,
            slot_of_expert: slot_ptr,
            act: act_ptr as *mut c_void,
            tokens: i32::try_from(tokens)
                .map_err(|_| candle_core::Error::msg("tokens overflows i32"))?,
            experts: i32::try_from(total_experts)
                .map_err(|_| candle_core::Error::msg("experts overflows i32"))?,
            slots: i32::try_from(args.w1.slots)
                .map_err(|_| candle_core::Error::msg("slots overflows i32"))?,
            topk: topk as i32,
            hidden: hidden as i32,
            inter: inter as i32,
            swiglu_limit: args.swiglu_limit,
            fold_weight: i32::from(args.fold_weight),
            expert_base: i32::try_from(args.w1.expert_base)
                .map_err(|_| candle_core::Error::msg("expert_base overflows i32"))?,
            local_experts: i32::try_from(local_experts)
                .map_err(|_| candle_core::Error::msg("local_experts overflows i32"))?,
        };
        let status =
            unsafe { ffi::mistralrs_v100_dsv41_mxfp4_moe_gate_up_swiglu(&ffi_args, stream(dev)?) };
        check(status, "moe_gate_up_swiglu")
    }
}

pub fn moe_gate_up_swiglu(args: &Mxfp4GateUpInput<'_>) -> Result<Tensor> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = args;
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_gate_up_swiglu requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, topk, _hidden, inter) = validate_gate_up_shapes(args)?;
        let dev = args.x.device();
        if tokens == 0 {
            return Tensor::zeros((0, inter), DType::F16, dev);
        }
        let x = f16_rows(args.x)?;
        let ids = args.ids.contiguous()?;
        let topk_weights = args
            .topk_weights
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        let slot_of_expert = effective_slot_map(args.slot_of_expert, args.w1)
            .map(|t| t.contiguous())
            .transpose()?;
        // Safety: kernel writes every element of act before returning.
        let act = unsafe { Tensor::empty((tokens * topk, inter), DType::F16, dev)? };
        let owned = Mxfp4GateUpInput {
            x: &x,
            w1: args.w1,
            w3: args.w3,
            ids: &ids,
            topk_weights: topk_weights.as_ref(),
            slot_of_expert: slot_of_expert.as_ref(),
            swiglu_limit: args.swiglu_limit,
            fold_weight: args.fold_weight,
        };
        moe_gate_up_swiglu_into(&owned, &act)?;
        Ok(act)
    }
}

pub fn moe_down_sum_into(args: &Mxfp4DownInput<'_>, out: &Tensor) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, out);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_down_sum requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts, topk, hidden, inter) = validate_down_shapes(args)?;
        let dev = args.act.device();
        if !dev.same_device(out.device()) {
            candle_core::bail!("out must reside on the same CUDA device as act");
        }
        let act_ptr = expect_cuda(args.act, "act", DType::F16, &[tokens * topk, inter])?;
        let ids_ptr = expect_cuda(args.ids, "ids", DType::U32, &[tokens, topk])?;
        let weights_ptr = match args.topk_weights {
            Some(w) => expect_cuda(w, "topk_weights", DType::F32, &[tokens, topk])? as *const f32,
            None => core::ptr::null(),
        };
        let slot_ptr = match effective_slot_map(args.slot_of_expert, args.w2) {
            Some(map) => expect_cuda(map, "slot_of_expert", DType::I32, &[experts])? as *const i32,
            None => core::ptr::null(),
        };
        let shared_ptr = match args.shared_out {
            Some(shared) => {
                expect_cuda(shared, "shared_out", DType::F32, &[tokens, hidden])? as *const f32
            }
            None => core::ptr::null(),
        };
        let out_ptr = expect_cuda(out, "out", DType::F32, &[tokens, hidden])?;
        if act_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 act pointer must be 16-byte aligned");
        }
        if tokens == 0 {
            return Ok(());
        }
        let local_experts = experts;
        let total_experts = args
            .w2
            .total_experts
            .max(args.w2.expert_base + local_experts);
        let ffi_args = ffi::Dsv41Mxfp4DownArgs {
            act: act_ptr as *const c_void,
            w2_weight: call_ptr(&args.w2.weight)? as *const u8,
            w2_scales: call_ptr(&args.w2.scales)? as *const u8,
            w2_row_scales: call_ptr(&args.w2.row_scales)? as *const f32,
            ids: ids_ptr as *const u32,
            topk_weights: weights_ptr,
            slot_of_expert: slot_ptr,
            shared_out: shared_ptr,
            out: out_ptr as *mut f32,
            tokens: i32::try_from(tokens)
                .map_err(|_| candle_core::Error::msg("tokens overflows i32"))?,
            experts: i32::try_from(total_experts)
                .map_err(|_| candle_core::Error::msg("experts overflows i32"))?,
            slots: i32::try_from(args.w2.slots)
                .map_err(|_| candle_core::Error::msg("slots overflows i32"))?,
            topk: topk as i32,
            hidden: hidden as i32,
            inter: inter as i32,
            weight_folded: i32::from(args.weight_folded),
            expert_base: i32::try_from(args.w2.expert_base)
                .map_err(|_| candle_core::Error::msg("expert_base overflows i32"))?,
            local_experts: i32::try_from(local_experts)
                .map_err(|_| candle_core::Error::msg("local_experts overflows i32"))?,
        };
        let status =
            unsafe { ffi::mistralrs_v100_dsv41_mxfp4_moe_down_sum(&ffi_args, stream(dev)?) };
        check(status, "moe_down_sum")
    }
}

pub fn moe_down_sum(args: &Mxfp4DownInput<'_>) -> Result<Tensor> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = args;
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_down_sum requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, _topk, hidden, _inter) = validate_down_shapes(args)?;
        let dev = args.act.device();
        if tokens == 0 {
            return Tensor::zeros((0, hidden), DType::F32, dev);
        }
        let act = f16_rows(args.act)?;
        let ids = args.ids.contiguous()?;
        let topk_weights = args
            .topk_weights
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        let slot_of_expert = effective_slot_map(args.slot_of_expert, args.w2)
            .map(|t| t.contiguous())
            .transpose()?;
        let shared_out = args
            .shared_out
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        // Safety: kernel overwrites every element of out before returning.
        let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, dev)? };
        let owned = Mxfp4DownInput {
            act: &act,
            w2: args.w2,
            ids: &ids,
            topk_weights: topk_weights.as_ref(),
            slot_of_expert: slot_of_expert.as_ref(),
            shared_out: shared_out.as_ref(),
            weight_folded: args.weight_folded,
        };
        moe_down_sum_into(&owned, &out)?;
        Ok(out)
    }
}

pub fn moe_forward_into(args: &Mxfp4MoeInput<'_>, act: &Tensor, out: &Tensor) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, act, out);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_forward requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts, topk, hidden, inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if !dev.same_device(act.device()) || !dev.same_device(out.device()) {
            candle_core::bail!("act and out must reside on the same CUDA device as x");
        }
        let x_ptr = expect_cuda(args.x, "x", DType::F16, &[tokens, hidden])?;
        let ids_ptr = expect_cuda(args.ids, "ids", DType::U32, &[tokens, topk])?;
        let weights_ptr = expect_cuda(
            args.topk_weights,
            "topk_weights",
            DType::F32,
            &[tokens, topk],
        )?;
        let slot_ptr = match effective_slot_map(args.slot_of_expert, args.w1) {
            Some(map) => expect_cuda(map, "slot_of_expert", DType::I32, &[experts])? as *const i32,
            None => core::ptr::null(),
        };
        let shared_ptr = match args.shared_out {
            Some(shared) => {
                expect_cuda(shared, "shared_out", DType::F32, &[tokens, hidden])? as *const f32
            }
            None => core::ptr::null(),
        };
        let act_ptr = expect_cuda(act, "act", DType::F16, &[tokens * topk, inter])?;
        let out_ptr = expect_cuda(out, "out", DType::F32, &[tokens, hidden])?;
        if x_ptr % F16_ALIGN_BYTES != 0 || act_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 x and act pointers must be 16-byte aligned");
        }
        if tokens == 0 {
            return Ok(());
        }
        let local_experts = experts;
        let total_experts = args
            .w1
            .total_experts
            .max(args.w1.expert_base + local_experts);
        let ffi_args = ffi::Dsv41Mxfp4ForwardArgs {
            x: x_ptr as *const c_void,
            w1_weight: call_ptr(&args.w1.weight)? as *const u8,
            w1_scales: call_ptr(&args.w1.scales)? as *const u8,
            w1_row_scales: call_ptr(&args.w1.row_scales)? as *const f32,
            w3_weight: call_ptr(&args.w3.weight)? as *const u8,
            w3_scales: call_ptr(&args.w3.scales)? as *const u8,
            w3_row_scales: call_ptr(&args.w3.row_scales)? as *const f32,
            w2_weight: call_ptr(&args.w2.weight)? as *const u8,
            w2_scales: call_ptr(&args.w2.scales)? as *const u8,
            w2_row_scales: call_ptr(&args.w2.row_scales)? as *const f32,
            ids: ids_ptr as *const u32,
            topk_weights: weights_ptr as *const f32,
            slot_of_expert: slot_ptr,
            shared_out: shared_ptr,
            act: act_ptr as *mut c_void,
            out: out_ptr as *mut f32,
            tokens: i32::try_from(tokens)
                .map_err(|_| candle_core::Error::msg("tokens overflows i32"))?,
            experts: i32::try_from(total_experts)
                .map_err(|_| candle_core::Error::msg("experts overflows i32"))?,
            slots: i32::try_from(args.w1.slots)
                .map_err(|_| candle_core::Error::msg("slots overflows i32"))?,
            topk: topk as i32,
            hidden: hidden as i32,
            inter: inter as i32,
            swiglu_limit: args.swiglu_limit,
            fold_weight: i32::from(args.fold_weight),
            expert_base: i32::try_from(args.w1.expert_base)
                .map_err(|_| candle_core::Error::msg("expert_base overflows i32"))?,
            local_experts: i32::try_from(local_experts)
                .map_err(|_| candle_core::Error::msg("local_experts overflows i32"))?,
        };
        let status =
            unsafe { ffi::mistralrs_v100_dsv41_mxfp4_moe_forward(&ffi_args, stream(dev)?) };
        check(status, "moe_forward")
    }
}

#[cfg(feature = "v100")]
fn check_workspace_capacity(
    ws: &Mxfp4PrefillWorkspace,
    chunk_cap: usize,
    topk: usize,
    inter: usize,
    eff_slots: usize,
) -> Result<()> {
    let need_routes = chunk_cap * topk;
    let need_tiles = prefill_max_tiles(need_routes, eff_slots).max(1);
    let need_dispatch = prefill_dispatch_words(eff_slots);
    if ws.act.elem_count() < need_routes * inter
        || ws.sorted_route_ids.elem_count() < need_routes
        || ws.route_to_pos.elem_count() < need_routes
        || ws.tile_expert_slot.elem_count() < need_tiles
        || ws.tile_m_start.elem_count() < need_tiles
        || ws.tile_m_count.elem_count() < need_tiles
        || ws.dispatch_scratch.elem_count() < need_dispatch
    {
        candle_core::bail!(
            "Mxfp4PrefillWorkspace capacity ({}, topk={}, inter={}, slots={}) insufficient for chunk={chunk_cap}, topk={topk}, inter={inter}, slots={eff_slots}",
            ws.max_tokens,
            ws.max_topk,
            ws.max_inter,
            ws.max_slots
        );
    }
    Ok(())
}

#[cfg(feature = "v100")]
#[allow(clippy::too_many_arguments)]
fn base_prefill_ffi_args(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
    tokens: usize,
    experts: usize,
    topk: usize,
    hidden: usize,
    inter: usize,
    atomic_free: bool,
) -> Result<ffi::Dsv41Mxfp4PrefillArgs> {
    let local_experts = experts;
    let total_experts = args
        .w1
        .total_experts
        .max(args.w1.expert_base + local_experts);
    let slot_ptr = match effective_slot_map(args.slot_of_expert, args.w1) {
        Some(map) => expect_cuda(map, "slot_of_expert", DType::I32, &[experts])? as *const i32,
        None => core::ptr::null(),
    };
    let act_ptr = call_ptr(&ws.act)?;
    if act_ptr % F16_ALIGN_BYTES != 0 {
        candle_core::bail!("MXFP4 prefill act pointer must be 16B aligned");
    }
    Ok(ffi::Dsv41Mxfp4PrefillArgs {
        x: core::ptr::null(),
        w1_weight: core::ptr::null(),
        w1_scales: core::ptr::null(),
        w1_row_scales: core::ptr::null(),
        w3_weight: core::ptr::null(),
        w3_scales: core::ptr::null(),
        w3_row_scales: core::ptr::null(),
        w2_weight: core::ptr::null(),
        w2_scales: core::ptr::null(),
        w2_row_scales: core::ptr::null(),
        ids: core::ptr::null(),
        topk_weights: core::ptr::null(),
        slot_of_expert: slot_ptr,
        shared_out: core::ptr::null(),
        act: act_ptr as *mut c_void,
        slice_buf: core::ptr::null_mut(),
        sorted_route_ids: call_ptr(&ws.sorted_route_ids)? as *mut i32,
        route_to_pos: call_ptr(&ws.route_to_pos)? as *mut i32,
        tile_expert_slot: call_ptr(&ws.tile_expert_slot)? as *mut i32,
        tile_m_start: call_ptr(&ws.tile_m_start)? as *mut i32,
        tile_m_count: call_ptr(&ws.tile_m_count)? as *mut i32,
        dispatch_scratch: call_ptr(&ws.dispatch_scratch)? as *mut i32,
        out: core::ptr::null_mut(),
        tokens: i32::try_from(tokens)
            .map_err(|_| candle_core::Error::msg("tokens overflows i32"))?,
        experts: i32::try_from(total_experts)
            .map_err(|_| candle_core::Error::msg("experts overflows i32"))?,
        slots: i32::try_from(args.w1.slots)
            .map_err(|_| candle_core::Error::msg("slots overflows i32"))?,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        max_tokens: i32::try_from(ws.max_tokens)
            .map_err(|_| candle_core::Error::msg("max_tokens overflows i32"))?,
        slice_buf_floats: 0,
        shared_dtype: DTYPE_F32_CODE,
        fold_weight: i32::from(args.fold_weight),
        swiglu_limit: args.swiglu_limit,
        block_m_override: 0,
        expert_base: i32::try_from(args.w1.expert_base)
            .map_err(|_| candle_core::Error::msg("expert_base overflows i32"))?,
        local_experts: i32::try_from(local_experts)
            .map_err(|_| candle_core::Error::msg("local_experts overflows i32"))?,
        atomic_free: i32::from(atomic_free),
    })
}

pub fn moe_prefill_into(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
    out: &Tensor,
) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws, out);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_prefill requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts, topk, hidden, inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if !dev.same_device(ws.device()) || !dev.same_device(out.device()) {
            candle_core::bail!("workspace and out must reside on the same CUDA device as x");
        }
        let chunk_cap = ws.max_tokens.min(tokens.max(1));
        check_workspace_capacity(ws, chunk_cap, topk, inter, args.w1.slots)?;
        let x_ptr = expect_cuda(args.x, "x", DType::F16, &[tokens, hidden])?;
        let ids_ptr = expect_cuda(args.ids, "ids", DType::U32, &[tokens, topk])?;
        let weights_ptr = expect_cuda(
            args.topk_weights,
            "topk_weights",
            DType::F32,
            &[tokens, topk],
        )?;
        let (shared_ptr, shared_dtype) = match args.shared_out {
            Some(shared) => {
                let (ptr, dt) = expect_cuda_f16_or_f32(shared, "shared_out", &[tokens, hidden])?;
                (ptr as *const c_void, dt)
            }
            None => (core::ptr::null(), DTYPE_F32_CODE),
        };
        let out_ptr = expect_cuda(out, "out", DType::F32, &[tokens, hidden])?;
        if x_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 prefill x pointer must be 16B aligned");
        }
        let mut ffi_args =
            base_prefill_ffi_args(args, ws, tokens, experts, topk, hidden, inter, false)?;
        if tokens == 0 {
            return Ok(());
        }
        let atomic_free = atomic_free_prefill_enabled();
        let need_routes = chunk_cap * topk;
        let need_slice_floats = if atomic_free {
            atomic_free_slice_floats(need_routes, hidden)
        } else {
            chunk_cap.saturating_mul(hidden.next_multiple_of(W2_BLOCK_COLS))
        };
        let mut slice_holder = acquire_slice_buf(ws, dev, need_slice_floats, atomic_free)?;
        let slice_tensor = slice_holder.tensor();
        let slice_ptr = call_ptr(slice_tensor)?;
        if slice_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 prefill slice_buf pointer must be 16B aligned");
        }
        ffi_args.x = x_ptr as *const c_void;
        ffi_args.w1_weight = call_ptr(&args.w1.weight)? as *const u8;
        ffi_args.w1_scales = call_ptr(&args.w1.scales)? as *const u8;
        ffi_args.w1_row_scales = call_ptr(&args.w1.row_scales)? as *const f32;
        ffi_args.w3_weight = call_ptr(&args.w3.weight)? as *const u8;
        ffi_args.w3_scales = call_ptr(&args.w3.scales)? as *const u8;
        ffi_args.w3_row_scales = call_ptr(&args.w3.row_scales)? as *const f32;
        ffi_args.w2_weight = call_ptr(&args.w2.weight)? as *const u8;
        ffi_args.w2_scales = call_ptr(&args.w2.scales)? as *const u8;
        ffi_args.w2_row_scales = call_ptr(&args.w2.row_scales)? as *const f32;
        ffi_args.ids = ids_ptr as *const u32;
        ffi_args.topk_weights = weights_ptr as *const f32;
        ffi_args.shared_out = shared_ptr;
        ffi_args.slice_buf = slice_ptr as *mut f32;
        ffi_args.out = out_ptr as *mut f32;
        ffi_args.slice_buf_floats = i32::try_from(slice_tensor.elem_count())
            .map_err(|_| candle_core::Error::msg("slice_buf_floats overflows i32"))?;
        ffi_args.shared_dtype = shared_dtype;
        ffi_args.atomic_free = i32::from(atomic_free);
        let status =
            unsafe { ffi::mistralrs_v100_dsv41_mxfp4_moe_prefill(&ffi_args, stream(dev)?) };
        check(status, "moe_prefill")?;
        slice_holder.finish_ok(ws, !atomic_free);
        Ok(())
    }
}

pub fn moe_prefill_w13_prepare(args: &Mxfp4MoeInput<'_>, ws: &Mxfp4PrefillWorkspace) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_prefill_w13_prepare requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, experts, topk, hidden, inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if !dev.same_device(ws.device()) {
            candle_core::bail!("workspace must reside on the same CUDA device as x");
        }
        if tokens > ws.max_tokens {
            candle_core::bail!(
                "MXFP4 moe_prefill_w13_prepare tokens={tokens} exceeds workspace max_tokens={}",
                ws.max_tokens
            );
        }
        check_workspace_capacity(ws, tokens.max(1), topk, inter, args.w1.slots)?;
        let x_ptr = expect_cuda(args.x, "x", DType::F16, &[tokens, hidden])?;
        let ids_ptr = expect_cuda(args.ids, "ids", DType::U32, &[tokens, topk])?;
        let weights_ptr = expect_cuda(
            args.topk_weights,
            "topk_weights",
            DType::F32,
            &[tokens, topk],
        )?;
        if x_ptr % F16_ALIGN_BYTES != 0 {
            candle_core::bail!("MXFP4 prefill x pointer must be 16B aligned");
        }
        let mut ffi_args =
            base_prefill_ffi_args(args, ws, tokens, experts, topk, hidden, inter, true)?;
        if tokens == 0 {
            return Ok(());
        }
        ffi_args.x = x_ptr as *const c_void;
        ffi_args.w1_weight = call_ptr(&args.w1.weight)? as *const u8;
        ffi_args.w1_scales = call_ptr(&args.w1.scales)? as *const u8;
        ffi_args.w1_row_scales = call_ptr(&args.w1.row_scales)? as *const f32;
        ffi_args.w3_weight = call_ptr(&args.w3.weight)? as *const u8;
        ffi_args.w3_scales = call_ptr(&args.w3.scales)? as *const u8;
        ffi_args.w3_row_scales = call_ptr(&args.w3.row_scales)? as *const f32;
        ffi_args.ids = ids_ptr as *const u32;
        ffi_args.topk_weights = weights_ptr as *const f32;
        let status =
            unsafe { ffi::mistralrs_v100_dsv41_mxfp4_moe_prefill_w13(&ffi_args, stream(dev)?) };
        check(status, "moe_prefill_w13_prepare")
    }
}

#[cfg(feature = "v100")]
fn moe_prefill_w2_band_f16_ptr(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
    col_base: usize,
    col_count: usize,
    out_ptr: u64,
    caller: &str,
) -> Result<()> {
    let (tokens, experts, topk, hidden, inter) = validate_moe_shapes(args)?;
    let dev = args.x.device();
    if !dev.same_device(ws.device()) {
        candle_core::bail!("workspace must reside on the same CUDA device as x");
    }
    if tokens > ws.max_tokens {
        candle_core::bail!(
            "MXFP4 {caller} tokens={tokens} exceeds workspace max_tokens={}",
            ws.max_tokens
        );
    }
    if col_count == 0
        || col_base.saturating_add(col_count) > hidden
        || !col_base.is_multiple_of(W2_BLOCK_COLS)
        || (!col_count.is_multiple_of(W2_BLOCK_COLS) && col_base + col_count != hidden)
    {
        candle_core::bail!(
            "invalid MXFP4 prefill W2 band col_base={col_base}, col_count={col_count} for hidden={hidden}"
        );
    }
    if out_ptr == 0 || out_ptr % WEIGHT_ALIGN_BYTES != 0 {
        candle_core::bail!("MXFP4 prefill out_band_f16 pointer must be 8B aligned");
    }
    check_workspace_capacity(ws, tokens.max(1), topk, inter, args.w2.slots)?;
    let weights_ptr = expect_cuda(
        args.topk_weights,
        "topk_weights",
        DType::F32,
        &[tokens, topk],
    )?;
    let (shared_ptr, shared_dtype) = match args.shared_out {
        Some(shared) => {
            let (ptr, dt) = expect_cuda_f16_or_f32(shared, "shared_out", &[tokens, hidden])?;
            (ptr as *const c_void, dt)
        }
        None => (core::ptr::null(), DTYPE_F32_CODE),
    };
    let mut ffi_args = base_prefill_ffi_args(args, ws, tokens, experts, topk, hidden, inter, true)?;
    if tokens == 0 {
        return Ok(());
    }
    let need_slice_floats = atomic_free_slice_floats(tokens * topk, col_count);
    let mut slice_holder = acquire_slice_buf(ws, dev, need_slice_floats, true)?;
    let slice_tensor = slice_holder.tensor();
    let slice_ptr = call_ptr(slice_tensor)?;
    if slice_ptr % F16_ALIGN_BYTES != 0 {
        candle_core::bail!("MXFP4 prefill slice_buf pointer must be 16B aligned");
    }
    ffi_args.w2_weight = call_ptr(&args.w2.weight)? as *const u8;
    ffi_args.w2_scales = call_ptr(&args.w2.scales)? as *const u8;
    ffi_args.w2_row_scales = call_ptr(&args.w2.row_scales)? as *const f32;
    ffi_args.topk_weights = weights_ptr as *const f32;
    ffi_args.shared_out = shared_ptr;
    ffi_args.slice_buf = slice_ptr as *mut f32;
    ffi_args.slice_buf_floats = i32::try_from(slice_tensor.elem_count())
        .map_err(|_| candle_core::Error::msg("slice_buf_floats overflows i32"))?;
    ffi_args.shared_dtype = shared_dtype;
    let col_base_i32 =
        i32::try_from(col_base).map_err(|_| candle_core::Error::msg("col_base overflows i32"))?;
    let col_count_i32 =
        i32::try_from(col_count).map_err(|_| candle_core::Error::msg("col_count overflows i32"))?;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_mxfp4_moe_prefill_w2_band(
            &ffi_args,
            col_base_i32,
            col_count_i32,
            out_ptr as *mut c_void,
            DTYPE_F16_CODE,
            col_count_i32,
            stream(dev)?,
        )
    };
    check(status, caller)?;
    slice_holder.finish_ok(ws, false);
    Ok(())
}

pub fn moe_prefill_w2_band_f16(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
    col_base: usize,
    col_count: usize,
    out_band_f16: &Tensor,
) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws, col_base, col_count, out_band_f16);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_prefill_w2_band_f16 requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, _topk, _hidden, _inter) = validate_moe_shapes(args)?;
        if !args.x.device().same_device(out_band_f16.device()) {
            candle_core::bail!(
                "workspace and out_band_f16 must reside on the same CUDA device as x"
            );
        }
        let out_ptr = expect_cuda(
            out_band_f16,
            "out_band_f16",
            DType::F16,
            &[tokens, col_count],
        )?;
        moe_prefill_w2_band_f16_ptr(
            args,
            ws,
            col_base,
            col_count,
            out_ptr,
            "moe_prefill_w2_band_f16",
        )
    }
}

/// # Safety
/// `out_ptr` must address at least `tokens * col_count` valid 8B-aligned `f16` elements on `args.x`'s device.
pub(crate) unsafe fn moe_prefill_w2_band_f16_raw(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
    col_base: usize,
    col_count: usize,
    out_ptr: u64,
) -> Result<()> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws, col_base, col_count, out_ptr);
        candle_core::bail!(
            "DeepSeek-V4.1 MXFP4 moe_prefill_w2_band_f16_raw requires the v100 feature"
        )
    }
    #[cfg(feature = "v100")]
    {
        moe_prefill_w2_band_f16_ptr(
            args,
            ws,
            col_base,
            col_count,
            out_ptr,
            "moe_prefill_w2_band_f16_raw",
        )
    }
}

pub fn moe_prefill(args: &Mxfp4MoeInput<'_>, ws: &Mxfp4PrefillWorkspace) -> Result<Tensor> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_prefill requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, _topk, hidden, _inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if tokens == 0 {
            return Tensor::zeros((0, hidden), DType::F32, dev);
        }
        let x = f16_rows(args.x)?;
        let ids = args.ids.contiguous()?;
        let topk_weights = args.topk_weights.to_dtype(DType::F32)?.contiguous()?;
        let slot_of_expert = effective_slot_map(args.slot_of_expert, args.w1)
            .map(|t| t.contiguous())
            .transpose()?;
        let shared_out = match args.shared_out {
            Some(s) => Some(match s.dtype() {
                DType::F16 | DType::F32 => s.contiguous()?,
                _ => s.to_dtype(DType::F32)?.contiguous()?,
            }),
            None => None,
        };
        // Safety: moe_prefill_into writes every element of out before returning.
        let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, dev)? };
        let owned = Mxfp4MoeInput {
            x: &x,
            w1: args.w1,
            w3: args.w3,
            w2: args.w2,
            ids: &ids,
            topk_weights: &topk_weights,
            slot_of_expert: slot_of_expert.as_ref(),
            shared_out: shared_out.as_ref(),
            swiglu_limit: args.swiglu_limit,
            fold_weight: args.fold_weight,
        };
        moe_prefill_into(&owned, ws, &out)?;
        Ok(out)
    }
}

pub fn moe_forward_with_workspace(
    args: &Mxfp4MoeInput<'_>,
    ws: &Mxfp4PrefillWorkspace,
) -> Result<Tensor> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = (args, ws);
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_forward requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, topk, hidden, inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if tokens == 0 {
            return Tensor::zeros((0, hidden), DType::F32, dev);
        }
        if tokens >= grouped_prefill_min_tokens() {
            return moe_prefill(args, ws);
        }
        let routes = tokens * topk;
        if ws.act.elem_count() >= routes * inter && dev.same_device(ws.device()) {
            let x = f16_rows(args.x)?;
            let ids = args.ids.contiguous()?;
            let topk_weights = args.topk_weights.to_dtype(DType::F32)?.contiguous()?;
            let slot_of_expert = effective_slot_map(args.slot_of_expert, args.w1)
                .map(|t| t.contiguous())
                .transpose()?;
            let shared_out = args
                .shared_out
                .map(|t| t.to_dtype(DType::F32)?.contiguous())
                .transpose()?;
            let act_view = ws
                .act
                .flatten_all()?
                .narrow(0, 0, routes * inter)?
                .reshape((routes, inter))?;
            // Safety: decode kernels overwrite every element of act_view and out before returning.
            let out = unsafe { Tensor::empty((tokens, hidden), DType::F32, dev)? };
            let owned = Mxfp4MoeInput {
                x: &x,
                w1: args.w1,
                w3: args.w3,
                w2: args.w2,
                ids: &ids,
                topk_weights: &topk_weights,
                slot_of_expert: slot_of_expert.as_ref(),
                shared_out: shared_out.as_ref(),
                swiglu_limit: args.swiglu_limit,
                fold_weight: args.fold_weight,
            };
            moe_forward_into(&owned, &act_view, &out)?;
            return Ok(out);
        }
        moe_forward(args)
    }
}

pub fn moe_forward(args: &Mxfp4MoeInput<'_>) -> Result<Tensor> {
    #[cfg(not(feature = "v100"))]
    {
        let _ = args;
        candle_core::bail!("DeepSeek-V4.1 MXFP4 moe_forward requires the v100 feature")
    }
    #[cfg(feature = "v100")]
    {
        let (tokens, _experts, topk, hidden, inter) = validate_moe_shapes(args)?;
        let dev = args.x.device();
        if tokens == 0 {
            return Tensor::zeros((0, hidden), DType::F32, dev);
        }
        if tokens >= grouped_prefill_min_tokens() && !is_capturing(dev) {
            let lease = WorkspaceLease::checkout(dev, topk, inter, args.w1.slots)?;
            return moe_prefill(args, lease.get());
        }
        let x = f16_rows(args.x)?;
        let ids = args.ids.contiguous()?;
        let topk_weights = args.topk_weights.to_dtype(DType::F32)?.contiguous()?;
        let slot_of_expert = effective_slot_map(args.slot_of_expert, args.w1)
            .map(|t| t.contiguous())
            .transpose()?;
        let shared_out = args
            .shared_out
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        // Safety: kernels overwrite every element of act and out before returning.
        let (act, out) = unsafe {
            (
                Tensor::empty((tokens * topk, inter), DType::F16, dev)?,
                Tensor::empty((tokens, hidden), DType::F32, dev)?,
            )
        };
        let owned = Mxfp4MoeInput {
            x: &x,
            w1: args.w1,
            w3: args.w3,
            w2: args.w2,
            ids: &ids,
            topk_weights: &topk_weights,
            slot_of_expert: slot_of_expert.as_ref(),
            shared_out: shared_out.as_ref(),
            swiglu_limit: args.swiglu_limit,
            fold_weight: args.fold_weight,
        };
        moe_forward_into(&owned, &act, &out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use super::*;
    use crate::models::deepseek41::mxfp4::pack_mxfp4_matrix_sm70;

    #[test]
    fn ffi_gate_up_args_abi_layout() {
        type T = ffi::Dsv41Mxfp4GateUpArgs;
        assert_eq!(align_of::<T>(), 8);
        assert_eq!(size_of::<T>(), 128);
        assert_eq!(offset_of!(T, x), 0);
        assert_eq!(offset_of!(T, w1_weight), 8);
        assert_eq!(offset_of!(T, w1_scales), 16);
        assert_eq!(offset_of!(T, w1_row_scales), 24);
        assert_eq!(offset_of!(T, w3_weight), 32);
        assert_eq!(offset_of!(T, w3_scales), 40);
        assert_eq!(offset_of!(T, w3_row_scales), 48);
        assert_eq!(offset_of!(T, ids), 56);
        assert_eq!(offset_of!(T, topk_weights), 64);
        assert_eq!(offset_of!(T, slot_of_expert), 72);
        assert_eq!(offset_of!(T, act), 80);
        assert_eq!(offset_of!(T, tokens), 88);
        assert_eq!(offset_of!(T, experts), 92);
        assert_eq!(offset_of!(T, slots), 96);
        assert_eq!(offset_of!(T, topk), 100);
        assert_eq!(offset_of!(T, hidden), 104);
        assert_eq!(offset_of!(T, inter), 108);
        assert_eq!(offset_of!(T, swiglu_limit), 112);
        assert_eq!(offset_of!(T, fold_weight), 116);
        assert_eq!(offset_of!(T, expert_base), 120);
        assert_eq!(offset_of!(T, local_experts), 124);
    }

    #[test]
    fn ffi_down_args_abi_layout() {
        type T = ffi::Dsv41Mxfp4DownArgs;
        assert_eq!(align_of::<T>(), 8);
        assert_eq!(size_of::<T>(), 112);
        assert_eq!(offset_of!(T, act), 0);
        assert_eq!(offset_of!(T, w2_weight), 8);
        assert_eq!(offset_of!(T, w2_scales), 16);
        assert_eq!(offset_of!(T, w2_row_scales), 24);
        assert_eq!(offset_of!(T, ids), 32);
        assert_eq!(offset_of!(T, topk_weights), 40);
        assert_eq!(offset_of!(T, slot_of_expert), 48);
        assert_eq!(offset_of!(T, shared_out), 56);
        assert_eq!(offset_of!(T, out), 64);
        assert_eq!(offset_of!(T, tokens), 72);
        assert_eq!(offset_of!(T, experts), 76);
        assert_eq!(offset_of!(T, slots), 80);
        assert_eq!(offset_of!(T, topk), 84);
        assert_eq!(offset_of!(T, hidden), 88);
        assert_eq!(offset_of!(T, inter), 92);
        assert_eq!(offset_of!(T, weight_folded), 96);
        assert_eq!(offset_of!(T, expert_base), 100);
        assert_eq!(offset_of!(T, local_experts), 104);
    }

    #[test]
    fn ffi_forward_args_abi_layout() {
        type T = ffi::Dsv41Mxfp4ForwardArgs;
        assert_eq!(align_of::<T>(), 8);
        assert_eq!(size_of::<T>(), 168);
        assert_eq!(offset_of!(T, x), 0);
        assert_eq!(offset_of!(T, w1_weight), 8);
        assert_eq!(offset_of!(T, w1_scales), 16);
        assert_eq!(offset_of!(T, w1_row_scales), 24);
        assert_eq!(offset_of!(T, w3_weight), 32);
        assert_eq!(offset_of!(T, w3_scales), 40);
        assert_eq!(offset_of!(T, w3_row_scales), 48);
        assert_eq!(offset_of!(T, w2_weight), 56);
        assert_eq!(offset_of!(T, w2_scales), 64);
        assert_eq!(offset_of!(T, w2_row_scales), 72);
        assert_eq!(offset_of!(T, ids), 80);
        assert_eq!(offset_of!(T, topk_weights), 88);
        assert_eq!(offset_of!(T, slot_of_expert), 96);
        assert_eq!(offset_of!(T, shared_out), 104);
        assert_eq!(offset_of!(T, act), 112);
        assert_eq!(offset_of!(T, out), 120);
        assert_eq!(offset_of!(T, tokens), 128);
        assert_eq!(offset_of!(T, experts), 132);
        assert_eq!(offset_of!(T, slots), 136);
        assert_eq!(offset_of!(T, topk), 140);
        assert_eq!(offset_of!(T, hidden), 144);
        assert_eq!(offset_of!(T, inter), 148);
        assert_eq!(offset_of!(T, swiglu_limit), 152);
        assert_eq!(offset_of!(T, fold_weight), 156);
        assert_eq!(offset_of!(T, expert_base), 160);
        assert_eq!(offset_of!(T, local_experts), 164);
    }

    #[test]
    fn ffi_prefill_args_abi_layout() {
        type T = ffi::Dsv41Mxfp4PrefillArgs;
        assert_eq!(align_of::<T>(), 8);
        assert_eq!(size_of::<T>(), 248);
        assert_eq!(offset_of!(T, x), 0);
        assert_eq!(offset_of!(T, w1_weight), 8);
        assert_eq!(offset_of!(T, w1_scales), 16);
        assert_eq!(offset_of!(T, w1_row_scales), 24);
        assert_eq!(offset_of!(T, w3_weight), 32);
        assert_eq!(offset_of!(T, w3_scales), 40);
        assert_eq!(offset_of!(T, w3_row_scales), 48);
        assert_eq!(offset_of!(T, w2_weight), 56);
        assert_eq!(offset_of!(T, w2_scales), 64);
        assert_eq!(offset_of!(T, w2_row_scales), 72);
        assert_eq!(offset_of!(T, ids), 80);
        assert_eq!(offset_of!(T, topk_weights), 88);
        assert_eq!(offset_of!(T, slot_of_expert), 96);
        assert_eq!(offset_of!(T, shared_out), 104);
        assert_eq!(offset_of!(T, act), 112);
        assert_eq!(offset_of!(T, slice_buf), 120);
        assert_eq!(offset_of!(T, sorted_route_ids), 128);
        assert_eq!(offset_of!(T, route_to_pos), 136);
        assert_eq!(offset_of!(T, tile_expert_slot), 144);
        assert_eq!(offset_of!(T, tile_m_start), 152);
        assert_eq!(offset_of!(T, tile_m_count), 160);
        assert_eq!(offset_of!(T, dispatch_scratch), 168);
        assert_eq!(offset_of!(T, out), 176);
        assert_eq!(offset_of!(T, tokens), 184);
        assert_eq!(offset_of!(T, experts), 188);
        assert_eq!(offset_of!(T, slots), 192);
        assert_eq!(offset_of!(T, topk), 196);
        assert_eq!(offset_of!(T, hidden), 200);
        assert_eq!(offset_of!(T, inter), 204);
        assert_eq!(offset_of!(T, max_tokens), 208);
        assert_eq!(offset_of!(T, slice_buf_floats), 212);
        assert_eq!(offset_of!(T, shared_dtype), 216);
        assert_eq!(offset_of!(T, fold_weight), 220);
        assert_eq!(offset_of!(T, swiglu_limit), 224);
        assert_eq!(offset_of!(T, block_m_override), 228);
        assert_eq!(offset_of!(T, expert_base), 232);
        assert_eq!(offset_of!(T, local_experts), 236);
        assert_eq!(offset_of!(T, atomic_free), 240);
    }

    #[test]
    fn supported_matches_sm70_mxfp4_constraints() {
        assert!(supported(1, 32, 32));
        assert!(supported(6, 5120, 576));
        assert!(supported(16, 5120, 2304));
        assert!(!supported(0, 5120, 576));
        assert!(!supported(17, 5120, 576));
        assert!(!supported(6, 0, 576));
        assert!(!supported(6, 48, 576));
        assert!(!supported(6, 5120, 0));
        assert!(!supported(6, 5120, 48));
    }

    #[test]
    fn select_prefill_block_m_cpu_scales_ep_routes() {
        // EP=1 (256 local experts): 1024*6=6144 < 256*48=12288 -> 32; 2048*6=12288 >= 12288 -> 64.
        assert_eq!(select_prefill_block_m_cpu(1024, 6, 256, 256, 256), 32);
        assert_eq!(select_prefill_block_m_cpu(2048, 6, 256, 256, 256), 64);
        // EP=2 (128 local experts): 1024*6*(128/256)=3072 < 128*48=6144 -> 32; 2048 -> 64.
        assert_eq!(select_prefill_block_m_cpu(1024, 6, 256, 128, 128), 32);
        assert_eq!(select_prefill_block_m_cpu(2048, 6, 256, 128, 128), 64);
        // EP=4 (64 local experts): 1024 -> 32; 2048 -> 64; slots=0 falls back to local_experts.
        assert_eq!(select_prefill_block_m_cpu(1024, 6, 256, 64, 0), 32);
        assert_eq!(select_prefill_block_m_cpu(2048, 6, 256, 64, 0), 64);
    }

    #[test]
    fn atomic_free_env_parser_defaults_on_and_honors_zero() {
        assert!(parse_atomic_free_env(None));
        assert!(parse_atomic_free_env(Some("")));
        assert!(parse_atomic_free_env(Some("1")));
        assert!(parse_atomic_free_env(Some("true")));
        assert!(!parse_atomic_free_env(Some("0")));
        assert!(!parse_atomic_free_env(Some(" 0 ")));
    }

    #[test]
    fn atomic_free_slice_floats_caps_pass_budget() {
        let small_routes = 512 * 6;
        let small_expected = small_routes * W2_BLOCK_COLS * DEFAULT_ATOMIC_FREE_PASS_SLICES;
        assert_eq!(atomic_free_slice_floats(small_routes, 5120), small_expected);
        assert_eq!(atomic_free_slice_floats(small_routes, 2560), small_expected);
        assert_eq!(
            atomic_free_slice_floats(2048 * 6, 1280),
            2048 * 6 * W2_BLOCK_COLS * 8
        );
        assert_eq!(
            atomic_free_slice_floats(4096 * 6, 1280),
            4096 * 6 * W2_BLOCK_COLS * 4
        );
        assert_eq!(
            atomic_free_slice_floats(4096 * 6, 5120),
            MAX_ATOMIC_FREE_SLICE_BUF_FLOATS
        );
        assert_eq!(
            atomic_free_slice_floats(64 * 6, 512),
            64 * 6 * W2_BLOCK_COLS * 4
        );
    }

    #[test]
    fn expert_device_packs_tiles_attaches_slot_map_and_views_prefix() -> Result<()> {
        let rows = 32;
        let cols = 64;
        let raw_codes = vec![0x35u8; rows * cols / 2];
        let raw_e8m0 = vec![127u8; rows * (cols / MXFP4_BLOCK)];
        let tile = pack_mxfp4_matrix_sm70(&raw_codes, &raw_e8m0, rows, cols)
            .map_err(candle_core::Error::wrap)?;
        let bank = Mxfp4ExpertDevice::from_packed_tiles(
            &[tile.clone(), tile.clone(), tile],
            &Device::Cpu,
        )?
        .with_slot_of_expert_slice(&[0, -1, 1, 2])?;
        assert_eq!(bank.slots, 3);
        assert_eq!(bank.rows, rows);
        assert_eq!(bank.cols, cols);
        assert!(bank.slot_of_expert.is_some());

        let sub = bank.prefix_slots_view(2, None)?;
        assert_eq!(sub.slots, 2);
        assert!(sub.weight.is_contiguous());
        assert!(sub.scales.is_contiguous());
        assert!(sub.row_scales.is_contiguous());

        let mut ws = Mxfp4PrefillWorkspace::new(32, 6, 64, 8, &Device::Cpu)?;
        assert_eq!(ws.route_to_pos.elem_count(), 32 * 6);
        assert_eq!(ws.route_to_pos.dtype(), DType::I32);
        assert!(ws.slice_buf_zeroed.load(Ordering::Relaxed));
        ws.ensure_shape(8, 128, 16)?;
        assert_eq!(ws.max_tokens(), 32);
        assert_eq!(ws.route_to_pos.elem_count(), 32 * 8);
        assert_eq!(ws.sorted_route_ids.elem_count(), 32 * 8);
        assert_eq!(ws.act.elem_count(), 32 * 8 * 128);
        assert_eq!(prefill_max_tiles(102, 384), 102);
        assert_eq!(prefill_max_tiles(9216, 24), 9216 / 32 + 24);
        Ok(())
    }
}
