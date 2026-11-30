//! Captured CUDA graph execution for a DFlash2 round (`round_hidden`) or full proposal (`propose_round`).

use std::collections::VecDeque;

use candle_core::{
    cuda_backend::cudarc::driver::{result::memcpy_dtod_async, sys::CUstreamCaptureMode},
    DType, Device, Result, Tensor,
};

use super::{
    config::HEAD_DIM,
    fast_tp::{push_reduce_hidden, tc_linear},
    forward::{block_embeds, block_rows, context_rows},
    kernel_ops::{KernelOps, KernelPos},
    kv::{DrafterState, APPEND_FIRST, BLOCK_FIRST, CTX_LEN, RING_ROWS, ROUND_SCALARS},
    weights::DrafterWeights,
    HeadCandidates, BLOCK_ROWS, DRAFTS, HIDDEN, TAP_LAYERS, TAP_WIDTH,
};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    models::glm5_next::spec_multi::{MultiDraftReq, MAX_MULTI_SPEC_SLOTS},
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    },
    v100::{
        glm5_drafter::{self as kernels, BlockAttnInputs, ConvAddNormInputs, ConvSide},
        glm5_drafter_select::{
            selector_walk_device, selector_walk_with_lattice_device, DeviceSelectorInputs,
            MAX_TOPK_ROWS,
        },
    },
};

const MAX_CACHED_MULTI_DRAFTER_GRAPHS: usize = 32;

const PROPOSE_SCALARS: usize = ROUND_SCALARS + 1;
const ROUND_SCALAR_BYTES: usize = ROUND_SCALARS * std::mem::size_of::<i32>();
const ANCHOR_SCALAR_BYTES: usize = std::mem::size_of::<u32>();

struct Captured {
    handle: CudaGraphHandle,
    out: Tensor,
}

#[derive(Default)]
enum Stage {
    #[default]
    Cold,
    Warm,
    Captured(Captured),
}

/// Fixed input buffers and captured graph handles of one drafter state.
pub(super) struct DrafterGraph {
    /// f16 `[BLOCK_ROWS, TAP_WIDTH]`; rows past a round's count keep finite taps
    taps: Tensor,
    /// f32 `[BLOCK_ROWS, HIDDEN]`
    embeds: Tensor,
    /// i32 `[ROUND_SCALARS]`
    scalars: Tensor,
    /// u32 `[1]`, anchor token id for the device selector walk
    anchor: Tensor,
    round_stage: Stage,
    propose_stages: [Stage; DRAFTS],
}

pub(super) struct ProposeArgs<'a> {
    pub tap_tensors: &'a [&'a Tensor; TAP_LAYERS.len()],
    pub tap_offset: usize,
    pub tap_len: usize,
    pub first_pos: usize,
    pub anchor: u32,
    pub anchor_embed: &'a Tensor,
    pub mask_embed: &'a Tensor,
    pub count: usize,
}

fn copy_bytes(dst: &Tensor, src: &Tensor, bytes: usize) -> Result<()> {
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    // Safety: both buffers hold at least `bytes` and stay alive until this stream-ordered copy has run.
    unsafe { memcpy_dtod_async(dev_ptr(dst)?, dev_ptr(src)?, bytes, stream.cu_stream()) }
        .map_err(candle_core::Error::wrap)
}

fn capture_body<B>(device: &Device, mut body: B) -> Result<Captured>
where
    B: FnMut() -> Result<Tensor>,
{
    let cuda = device.as_cuda_device()?;
    device.synchronize()?;
    let stream = cuda.cuda_stream();
    let _pool = prepare_cuda_graph_memory_pool(&stream)?;
    let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
    let restore = disable_event_tracking_for_capture(&stream);
    let _htod = cuda.enable_cuda_graph_htod_cache();
    if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) {
        restore_event_tracking_after_capture(&stream, restore);
        return Err(candle_core::Error::wrap(err));
    }
    let out = body();
    let handle = if out.is_ok() {
        CudaGraphHandle::end_capture(&stream)
    } else {
        end_cuda_capture_discard(&stream);
        Ok(None)
    };
    restore_event_tracking_after_capture(&stream, restore);
    let out = out?;
    let handle = handle?.ok_or_else(|| {
        candle_core::Error::Msg("the GLM5 drafter capture produced no graph".into())
    })?;
    drop(scope);
    handle.upload()?;
    handle.launch()?;
    Ok(Captured { handle, out })
}

fn run_stage<B>(stage: &mut Stage, device: &Device, mut body: B) -> Result<Tensor>
where
    B: FnMut() -> Result<Tensor>,
{
    match stage {
        Stage::Captured(c) => {
            c.handle.launch()?;
            Ok(c.out.clone())
        }
        Stage::Cold => {
            // Caches strided copy metadata before stream capture on the next round.
            let _htod = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            let out = body()?;
            *stage = Stage::Warm;
            Ok(out)
        }
        Stage::Warm => {
            let captured = capture_body(device, body)?;
            let out = captured.out.clone();
            *stage = Stage::Captured(captured);
            Ok(out)
        }
    }
}

impl DrafterGraph {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            taps: Tensor::zeros((BLOCK_ROWS, TAP_WIDTH), DType::F16, device)?,
            embeds: Tensor::zeros((BLOCK_ROWS, HIDDEN), DType::F32, device)?,
            scalars: Tensor::zeros(ROUND_SCALARS, DType::I32, device)?,
            anchor: Tensor::zeros(1, DType::U32, device)?,
            round_stage: Stage::Cold,
            propose_stages: std::array::from_fn(|_| Stage::Cold),
        })
    }

    fn load_round(
        &self,
        taps: &Tensor,
        anchor: &Tensor,
        mask: &Tensor,
        scalars: [usize; ROUND_SCALARS],
    ) -> Result<()> {
        let taps = taps.contiguous()?;
        copy_bytes(
            &self.taps,
            &taps,
            taps.elem_count() * DType::F16.size_in_bytes(),
        )?;
        let embeds = block_embeds(anchor, mask)?;
        copy_bytes(
            &self.embeds,
            &embeds,
            embeds.elem_count() * DType::F32.size_in_bytes(),
        )?;
        let values = scalars
            .iter()
            .map(|&v| i32::try_from(v).map_err(candle_core::Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        let values = Tensor::from_vec(values, ROUND_SCALARS, self.taps.device())?;
        copy_bytes(&self.scalars, &values, ROUND_SCALAR_BYTES)
    }

    fn load_propose(&self, args: &ProposeArgs<'_>, scalars: [usize; ROUND_SCALARS]) -> Result<()> {
        kernels::pack_taps_rows(
            args.tap_tensors,
            args.tap_offset,
            args.tap_len,
            Some(&self.taps),
        )?;
        kernels::pack_block_embeds_into(
            &args.anchor_embed.contiguous()?,
            &args.mask_embed.contiguous()?,
            &self.embeds,
        )?;
        let int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
        let packed = [
            int(scalars[APPEND_FIRST])?,
            int(scalars[BLOCK_FIRST])?,
            int(scalars[CTX_LEN])?,
            args.anchor as i32,
        ];
        let upload = Tensor::from_slice(&packed, PROPOSE_SCALARS, self.taps.device())?;
        let src = dev_ptr(&upload)?;
        let stream = self
            .taps
            .device()
            .as_cuda_device()?
            .cuda_stream()
            .cu_stream();
        // Safety: `upload` holds 16 bytes and is freed stream-ordered after both copies complete.
        unsafe {
            memcpy_dtod_async(dev_ptr(&self.scalars)?, src, ROUND_SCALAR_BYTES, stream)
                .map_err(candle_core::Error::wrap)?;
            memcpy_dtod_async(
                dev_ptr(&self.anchor)?,
                src + ROUND_SCALAR_BYTES as u64,
                ANCHOR_SCALAR_BYTES,
                stream,
            )
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(())
    }

    fn hidden_body(
        taps: &Tensor,
        embeds: &Tensor,
        scalars: &Tensor,
        ops: &KernelOps,
        w: &DrafterWeights,
        state: &DrafterState,
    ) -> Result<Tensor> {
        let append = KernelPos {
            first: scalars.narrow(0, APPEND_FIRST, 1)?,
            ctx_len: None,
        };
        // Every row of the buffer is stored; positions past the round's count land on slots no block row can see.
        context_rows(ops, w, state.rings(), taps, 0, &append, None)?;
        let block = KernelPos {
            first: scalars.narrow(0, BLOCK_FIRST, 1)?,
            ctx_len: Some(scalars.narrow(0, CTX_LEN, 1)?),
        };
        block_rows(ops, w, state.rings(), embeds.copy()?, &block, None)
    }
}

/// Appends `taps` (`1..=BLOCK_ROWS`) at `first` and returns `f16 [BLOCK_ROWS, HIDDEN]` from the captured round graph.
pub(super) fn round(
    ops: &KernelOps,
    w: &DrafterWeights,
    state: &mut DrafterState,
    taps: &Tensor,
    first: usize,
    anchor: &Tensor,
    mask: &Tensor,
) -> Result<Tensor> {
    let rows = state.check_append(taps, first)?;
    if rows > BLOCK_ROWS {
        candle_core::bail!("a drafter graph round appends at most {BLOCK_ROWS} rows, got {rows}");
    }
    let mut graph = match state.graph.take() {
        Some(graph) => graph,
        None => DrafterGraph::new(taps.device())?,
    };
    graph.load_round(taps, anchor, mask, state.round_scalars(first, rows))?;
    let device = graph.taps.device().clone();
    let (taps_buf, embeds_buf, scalars_buf) = (
        graph.taps.clone(),
        graph.embeds.clone(),
        graph.scalars.clone(),
    );
    let hidden = run_stage(&mut graph.round_stage, &device, || {
        DrafterGraph::hidden_body(&taps_buf, &embeds_buf, &scalars_buf, ops, w, state)
    })?;
    state.graph = Some(graph);
    state.commit_append(first, rows);
    Ok(hidden)
}

/// Full proposal mega-graph: packs taps + embeds, runs TP+W8 drafter + `head_cands` + device selector walk in one graph.
pub(super) fn propose_round<F>(
    ops: &KernelOps,
    w: &DrafterWeights,
    state: &mut DrafterState,
    args: ProposeArgs<'_>,
    mut head_cands: F,
) -> Result<Vec<u32>>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    state.check_append_rows(args.tap_len, args.first_pos)?;
    if !(1..=DRAFTS).contains(&args.count) {
        candle_core::bail!(
            "a drafter graph proposal takes 1..={DRAFTS} drafts, got {}",
            args.count
        );
    }
    if args.tap_len > BLOCK_ROWS {
        candle_core::bail!(
            "a drafter graph proposal appends at most {BLOCK_ROWS} rows, got {}",
            args.tap_len
        );
    }
    let count = args.count;
    let device = args.anchor_embed.device().clone();
    let mut graph = match state.graph.take() {
        Some(graph) => graph,
        None => DrafterGraph::new(&device)?,
    };
    graph.load_propose(&args, state.round_scalars(args.first_pos, args.tap_len))?;
    let (taps_buf, embeds_buf, scalars_buf, anchor_buf) = (
        graph.taps.clone(),
        graph.embeds.clone(),
        graph.scalars.clone(),
        graph.anchor.clone(),
    );
    let drafts_dev = run_stage(&mut graph.propose_stages[count - 1], &device, || {
        let hidden =
            DrafterGraph::hidden_body(&taps_buf, &embeds_buf, &scalars_buf, ops, w, state)?;
        let draft_hidden = hidden.narrow(0, 1, count)?.contiguous()?;
        let cands = head_cands(&draft_hidden)?;
        ops.select_device(w, &draft_hidden, &cands, &anchor_buf, count)
    })?;
    state.graph = Some(graph);
    state.commit_append(args.first_pos, args.tap_len);
    drafts_dev.to_vec1::<u32>()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiDrafterMode {
    Hidden,
    Greedy(u8),
    Lattice(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MultiDrafterKey {
    n_slots: u8,
    mode: MultiDrafterMode,
    state_ids: [u64; MAX_MULTI_SPEC_SLOTS],
}

pub(in crate::models::glm5_next) struct MultiDrafterEntry {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
    stage: Stage,
}

struct MultiDrafterScratch {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
}

impl MultiDrafterScratch {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            taps: Tensor::zeros(
                (MAX_MULTI_SPEC_SLOTS * BLOCK_ROWS, TAP_WIDTH),
                DType::F16,
                device,
            )?,
            embeds: Tensor::zeros(
                (MAX_MULTI_SPEC_SLOTS * BLOCK_ROWS, HIDDEN),
                DType::F32,
                device,
            )?,
            scalars: Tensor::zeros(MAX_MULTI_SPEC_SLOTS * ROUND_SCALARS, DType::I32, device)?,
            anchors: Tensor::zeros(MAX_MULTI_SPEC_SLOTS, DType::U32, device)?,
        })
    }
}

#[derive(Default)]
pub(in crate::models::glm5_next) struct MultiDrafterGraphs {
    // Shared input buffers reused across all LRU graph entries (stream-ordered on one device).
    scratch: Option<MultiDrafterScratch>,
    entries: VecDeque<(MultiDrafterKey, MultiDrafterEntry)>,
}

impl MultiDrafterGraphs {
    pub(super) fn take_all(&mut self) -> Vec<MultiDrafterEntry> {
        self.scratch = None;
        self.entries.drain(..).map(|(_, e)| e).collect()
    }

    fn take_or_prepare(
        &mut self,
        key: MultiDrafterKey,
        device: &Device,
    ) -> Result<(MultiDrafterEntry, Vec<MultiDrafterEntry>)> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let (_, entry) = self.entries.remove(pos).expect("checked pos");
            return Ok((entry, Vec::new()));
        }
        let mut evicted = Vec::new();
        while self.entries.len() >= MAX_CACHED_MULTI_DRAFTER_GRAPHS {
            if let Some((_, e)) = self.entries.pop_front() {
                evicted.push(e);
            }
        }
        let scratch = match &self.scratch {
            Some(s) if s.taps.device().same_device(device) => s,
            _ => {
                self.scratch = Some(MultiDrafterScratch::new(device)?);
                self.scratch.as_ref().expect("initialized scratch")
            }
        };
        let n = key.n_slots as usize;
        let entry = MultiDrafterEntry {
            taps: scratch.taps.narrow(0, 0, n * BLOCK_ROWS)?,
            embeds: scratch.embeds.narrow(0, 0, n * BLOCK_ROWS)?,
            scalars: scratch.scalars.narrow(0, 0, n * ROUND_SCALARS)?,
            anchors: scratch.anchors.narrow(0, 0, n)?,
            stage: Stage::Cold,
        };
        Ok((entry, evicted))
    }

    fn put_back(&mut self, key: MultiDrafterKey, entry: MultiDrafterEntry) {
        self.entries.push_back((key, entry));
    }
}

fn chunked_head_cands<F>(cat_draft: &Tensor, head_cands: &mut F) -> Result<HeadCandidates>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    let rows = cat_draft.dim(0)?;
    if rows <= MAX_TOPK_ROWS {
        return head_cands(cat_draft);
    }
    let mut vals_parts = Vec::with_capacity(rows.div_ceil(MAX_TOPK_ROWS));
    let mut ids_parts = Vec::with_capacity(rows.div_ceil(MAX_TOPK_ROWS));
    for start in (0..rows).step_by(MAX_TOPK_ROWS) {
        let len = MAX_TOPK_ROWS.min(rows - start);
        let c = head_cands(&cat_draft.narrow(0, start, len)?.contiguous()?)?;
        vals_parts.push(c.vals);
        ids_parts.push(c.ids);
    }
    Ok(HeadCandidates {
        vals: Tensor::cat(&vals_parts, 0)?,
        ids: Tensor::cat(&ids_parts, 0)?,
    })
}

struct MultiHiddenCtx<'a> {
    taps: &'a Tensor,
    embeds: &'a Tensor,
    scalars: &'a Tensor,
    eps: f32,
    w: &'a DrafterWeights,
}

pub(in crate::models::glm5_next) struct MultiRoundGraphArgs<'a, 'r> {
    pub ops: &'a KernelOps,
    pub w: &'a DrafterWeights,
    pub graphs: &'a std::sync::Mutex<MultiDrafterGraphs>,
    pub reqs: &'a mut [MultiDraftReq<'r>],
    pub tap_tensors: &'a [&'a Tensor; TAP_LAYERS.len()],
    pub mask_embed: &'a Tensor,
}

fn multi_hidden_body(ctx_in: MultiHiddenCtx<'_>, reqs: &[MultiDraftReq<'_>]) -> Result<Tensor> {
    let MultiHiddenCtx {
        taps,
        embeds,
        scalars,
        eps,
        w,
    } = ctx_in;
    let n = reqs.len();
    let tp = w.tp;
    let local_taps = if tp.world > 1 {
        taps.narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
            .contiguous()?
    } else {
        taps.contiguous()?
    };
    // Keep B=5..8 drafter all-reduces <= 512 KiB (64 x 4096 x 2 B) so zc_proxy + CUDA Graph capture stays active.
    let ar_dtype = if n * BLOCK_ROWS * HIDDEN * std::mem::size_of::<f32>() > 512 * 1024 {
        DType::F16
    } else {
        DType::F32
    };
    let fc_local = tc_linear(&w.fc, &local_taps, None, ar_dtype)?;
    let ctx = push_reduce_hidden(w, &fc_local)?;
    let cn = kernels::rms_norm(&ctx.contiguous()?, &w.hidden_norm, eps)?;
    let append_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * ROUND_SCALARS + APPEND_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let block_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * ROUND_SCALARS + BLOCK_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let ctx_lens: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * ROUND_SCALARS + CTX_LEN, 1))
        .collect::<Result<Vec<_>>>()?;

    for (l, layer) in w.layers.iter().enumerate() {
        let kv = tc_linear(&layer.kv, &cn, None, DType::F32)?;
        for i in 0..n {
            let kv_i = kv.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            let ring = &reqs[i].state.rings()[l];
            let ring_k = ring.k.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            let ring_v = ring.v.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            kernels::kv_store_packed(&kv_i, &layer.k_norm, &ring_k, &ring_v, &append_pos[i], eps)?;
        }
    }

    let r_slots: Vec<Tensor> = (0..n)
        .map(|i| embeds.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.copy())
        .collect::<Result<Vec<_>>>()?;
    let mut x_norm = kernels::rms_norm(&embeds.contiguous()?, &w.layers[0].input_norm, eps)?;
    let num_layers = w.layers.len();

    for (l, layer) in w.layers.iter().enumerate() {
        let coeff = tc_linear(&layer.attn_conv.proj, &x_norm, None, DType::F32)?;
        let mut x_pres = Vec::with_capacity(n);
        for i in 0..n {
            let xn_i = x_norm.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            let cf_i = coeff.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            x_pres.push(kernels::dyn_conv(
                &xn_i,
                &cf_i,
                &layer.attn_conv.base,
                ConvSide::Pre,
                DType::F16,
            )?);
        }
        let x_pre_cat = Tensor::cat(&x_pres, 0)?;
        let qkv = tc_linear(&layer.qkv, &x_pre_cat, None, DType::F32)?;
        let mut attn_os = Vec::with_capacity(n);
        for i in 0..n {
            let qkv_i = qkv.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            let (q, k, v) = kernels::qkv_norm_rope_split(
                &qkv_i,
                &layer.q_norm,
                &layer.k_norm,
                &block_pos[i],
                tp.q_heads,
                tp.kv_heads,
                eps,
            )?;
            let ring = &reqs[i].state.rings()[l];
            let ring_k = ring.k.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            let ring_v = ring.v.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            attn_os.push(
                kernels::block_attention(&BlockAttnInputs {
                    q: &q,
                    k_blk: &k,
                    v_blk: &v,
                    ring_k: &ring_k,
                    ring_v: &ring_v,
                    ctx_len: &ctx_lens[i],
                    block_pos: &block_pos[i],
                })?
                .reshape((BLOCK_ROWS, tp.q_width))?,
            );
        }
        let attn_o_cat = Tensor::cat(&attn_os, 0)?;
        let o_local = tc_linear(&layer.o, &attn_o_cat, None, ar_dtype)?;
        let o_cat = push_reduce_hidden(w, &o_local)?.contiguous()?;

        let mut x_norm2s = Vec::with_capacity(n);
        for i in 0..n {
            let o_i = o_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            let cf_i = coeff.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            x_norm2s.push(kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
                x: &o_i,
                coeff: &cf_i,
                base: &layer.attn_conv.base,
                residual: &r_slots[i],
                norm_w: &layer.post_norm,
                scale: 1.0,
                eps,
            })?);
        }
        let x_norm2 = Tensor::cat(&x_norm2s, 0)?;
        let coeff2 = tc_linear(&layer.mlp_conv.proj, &x_norm2, None, DType::F32)?;
        let mut x_pre2s = Vec::with_capacity(n);
        for i in 0..n {
            let xn2_i = x_norm2
                .narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?
                .contiguous()?;
            let cf2_i = coeff2.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            x_pre2s.push(kernels::dyn_conv(
                &xn2_i,
                &cf2_i,
                &layer.mlp_conv.base,
                ConvSide::Pre,
                DType::F16,
            )?);
        }
        let x_pre2_cat = Tensor::cat(&x_pre2s, 0)?;
        let gu = tc_linear(&layer.gate_up, &x_pre2_cat, None, DType::F32)?;
        let (act, row_scale) = kernels::swiglu_scaled(&gu)?;
        let y_local = tc_linear(&layer.down, &act, Some(&row_scale), ar_dtype)?;
        let y_cat = push_reduce_hidden(w, &y_local)?.contiguous()?;

        let next_norm = if l + 1 < num_layers {
            &w.layers[l + 1].input_norm
        } else {
            &w.norm
        };
        let mut next_norms = Vec::with_capacity(n);
        for i in 0..n {
            let y_i = y_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            let cf2_i = coeff2.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            next_norms.push(kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
                x: &y_i,
                coeff: &cf2_i,
                base: &layer.mlp_conv.base,
                residual: &r_slots[i],
                norm_w: next_norm,
                scale: 1.0,
                eps,
            })?);
        }
        x_norm = Tensor::cat(&next_norms, 0)?;
    }
    Ok(x_norm)
}

fn load_multi_entry(
    entry: &MultiDrafterEntry,
    reqs: &[MultiDraftReq<'_>],
    tap_tensors: &[&Tensor; TAP_LAYERS.len()],
    mask_embed: &Tensor,
) -> Result<()> {
    let n = reqs.len();
    let device = mask_embed.device();
    let mask_contig = mask_embed.contiguous()?;
    let mut packed = Vec::with_capacity(n * ROUND_SCALARS + n);
    for (i, req) in reqs.iter().enumerate() {
        let tap_dst = entry.taps.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?;
        kernels::pack_taps_rows(tap_tensors, req.tap_offset, req.tap_len, Some(&tap_dst))?;
        let emb_dst = entry.embeds.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?;
        kernels::pack_block_embeds_into(&req.anchor_embed.contiguous()?, &mask_contig, &emb_dst)?;
        for s in req.state.round_scalars(req.first_pos, req.tap_len) {
            packed.push(i32::try_from(s).map_err(candle_core::Error::wrap)?);
        }
    }
    for req in reqs.iter() {
        packed.push(req.anchor as i32);
    }
    let upload = Tensor::from_vec(packed, n * ROUND_SCALARS + n, device)?;
    let src = dev_ptr(&upload)?;
    let stream = device.as_cuda_device()?.cuda_stream().cu_stream();
    let scalar_bytes = n * ROUND_SCALAR_BYTES;
    let anchor_bytes = n * ANCHOR_SCALAR_BYTES;
    unsafe {
        memcpy_dtod_async(dev_ptr(&entry.scalars)?, src, scalar_bytes, stream)
            .map_err(candle_core::Error::wrap)?;
        memcpy_dtod_async(
            dev_ptr(&entry.anchors)?,
            src + scalar_bytes as u64,
            anchor_bytes,
            stream,
        )
        .map_err(candle_core::Error::wrap)?;
    }
    Ok(())
}

fn check_multi_state_ids(reqs: &[MultiDraftReq<'_>]) -> Result<[u64; MAX_MULTI_SPEC_SLOTS]> {
    let n = reqs.len();
    if !(1..=MAX_MULTI_SPEC_SLOTS).contains(&n) {
        candle_core::bail!(
            "multi-slot drafter graph expects 1..={MAX_MULTI_SPEC_SLOTS} slots, got {n}"
        );
    }
    let mut state_ids = [0u64; MAX_MULTI_SPEC_SLOTS];
    for (i, req) in reqs.iter().enumerate() {
        req.state.check_append_rows(req.tap_len, req.first_pos)?;
        if req.tap_len > BLOCK_ROWS {
            candle_core::bail!(
                "multi-slot drafter graph appends at most {BLOCK_ROWS} rows, got {}",
                req.tap_len
            );
        }
        state_ids[i] = req.state.state_id();
    }
    Ok(state_ids)
}

pub(in crate::models::glm5_next) fn round_multi(
    args: MultiRoundGraphArgs<'_, '_>,
) -> Result<Vec<Tensor>> {
    let MultiRoundGraphArgs {
        ops,
        w,
        graphs,
        reqs,
        tap_tensors,
        mask_embed,
    } = args;
    let n = reqs.len();
    let state_ids = check_multi_state_ids(reqs)?;
    let key = MultiDrafterKey {
        n_slots: n as u8,
        mode: MultiDrafterMode::Hidden,
        state_ids,
    };
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_multi_entry(&entry, reqs, tap_tensors, mask_embed)?;
    let (taps_buf, embeds_buf, scalars_buf) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
    );
    let eps = ops.eps();
    let out_cat = run_stage(&mut entry.stage, &device, || {
        multi_hidden_body(
            MultiHiddenCtx {
                taps: &taps_buf,
                embeds: &embeds_buf,
                scalars: &scalars_buf,
                eps,
                w,
            },
            reqs,
        )
    });
    graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .put_back(key, entry);
    let out_cat = out_cat?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    (0..n)
        .map(|i| out_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous())
        .collect()
}

pub(in crate::models::glm5_next) fn propose_multi_greedy<F>(
    args: MultiRoundGraphArgs<'_, '_>,
    count: usize,
    mut head_cands: F,
) -> Result<Vec<Vec<u32>>>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    let MultiRoundGraphArgs {
        ops,
        w,
        graphs,
        reqs,
        tap_tensors,
        mask_embed,
    } = args;
    let n = reqs.len();
    let state_ids = check_multi_state_ids(reqs)?;
    let key = MultiDrafterKey {
        n_slots: n as u8,
        mode: MultiDrafterMode::Greedy(count as u8),
        state_ids,
    };
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_multi_entry(&entry, reqs, tap_tensors, mask_embed)?;
    let (taps_buf, embeds_buf, scalars_buf, anchors_buf) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
        entry.anchors.clone(),
    );
    let eps = ops.eps();
    let drafts_cat = run_stage(&mut entry.stage, &device, || {
        let out_cat = multi_hidden_body(
            MultiHiddenCtx {
                taps: &taps_buf,
                embeds: &embeds_buf,
                scalars: &scalars_buf,
                eps,
                w,
            },
            reqs,
        )?;
        let mut draft_slices = Vec::with_capacity(n);
        for i in 0..n {
            draft_slices.push(
                out_cat
                    .narrow(0, i * BLOCK_ROWS + 1, count)?
                    .to_dtype(DType::F16)?
                    .contiguous()?,
            );
        }
        let cat_draft = Tensor::cat(&draft_slices, 0)?;
        let cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
        let all_g = tc_linear(&w.hidden_projection, &cat_draft, None, DType::F32)?;
        let all_vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = cands.ids.contiguous()?;
        let mut dev_drafts = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * count;
            let vals = all_vals.narrow(0, off, count)?;
            let ids = all_ids.narrow(0, off, count)?;
            let g = all_g.narrow(0, off, count)?;
            let anchor = anchors_buf.narrow(0, i, 1)?;
            dev_drafts.push(selector_walk_device(
                &DeviceSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &w.pred_codebook,
                    succ: &w.succ_codebook,
                    anchor: &anchor,
                },
                count,
            )?);
        }
        Tensor::cat(&dev_drafts, 0)
    });
    graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .put_back(key, entry);
    let flat = drafts_cat?.to_vec1::<u32>()?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    Ok(flat.chunks(count).map(<[u32]>::to_vec).collect())
}

pub(in crate::models::glm5_next) fn propose_multi_lattices<F>(
    args: MultiRoundGraphArgs<'_, '_>,
    count: usize,
    mut head_cands: F,
) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<u32>>)>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    let MultiRoundGraphArgs {
        ops,
        w,
        graphs,
        reqs,
        tap_tensors,
        mask_embed,
    } = args;
    let n = reqs.len();
    let state_ids = check_multi_state_ids(reqs)?;
    let key = MultiDrafterKey {
        n_slots: n as u8,
        mode: MultiDrafterMode::Lattice(count as u8),
        state_ids,
    };
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_multi_entry(&entry, reqs, tap_tensors, mask_embed)?;
    let (taps_buf, embeds_buf, scalars_buf, anchors_buf) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
        entry.anchors.clone(),
    );
    let eps = ops.eps();
    let packed_out = run_stage(&mut entry.stage, &device, || {
        let out_cat = multi_hidden_body(
            MultiHiddenCtx {
                taps: &taps_buf,
                embeds: &embeds_buf,
                scalars: &scalars_buf,
                eps,
                w,
            },
            reqs,
        )?;
        let mut draft_slices = Vec::with_capacity(n);
        for i in 0..n {
            draft_slices.push(
                out_cat
                    .narrow(0, i * BLOCK_ROWS + 1, count)?
                    .to_dtype(DType::F16)?
                    .contiguous()?,
            );
        }
        let cat_draft = Tensor::cat(&draft_slices, 0)?;
        let cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
        let all_g = tc_linear(&w.hidden_projection, &cat_draft, None, DType::F32)?;
        let all_vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = cands.ids.contiguous()?;
        let mut dev_lattices = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * count;
            let vals = all_vals.narrow(0, off, count)?;
            let ids = all_ids.narrow(0, off, count)?;
            let g = all_g.narrow(0, off, count)?;
            let anchor = anchors_buf.narrow(0, i, 1)?;
            let (_drafts, lat) = selector_walk_with_lattice_device(
                &DeviceSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &w.pred_codebook,
                    succ: &w.succ_codebook,
                    anchor: &anchor,
                },
                count,
            )?;
            dev_lattices.push(lat);
        }
        let cat_lat = Tensor::cat(&dev_lattices, 0)?;
        let ids_row = all_ids.to_dtype(DType::F32)?.unsqueeze(1)?;
        Tensor::cat(&[&cat_lat, &ids_row], 1)?.contiguous()
    });
    graphs
        .lock()
        .map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-drafter graph map is poisoned".into())
        })?
        .put_back(key, entry);
    let rows_3d = packed_out?.to_vec3::<f32>()?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    let total = n * count;
    let mut all_ids = Vec::with_capacity(total);
    let mut flat_lat = Vec::with_capacity(total);
    for mut row in rows_3d {
        let id_floats = row.pop().unwrap_or_default();
        all_ids.push(id_floats.into_iter().map(|v| v as u32).collect());
        flat_lat.push(row);
    }
    Ok((flat_lat, all_ids))
}
