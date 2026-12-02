use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use candle_nn::Linear;
use mistralrs_quant::{
    distributed::SumAllReduce, weight_source_load_device, Comm, GgufExpertResidency, QuantMethod,
    QuantMethodConfig, Shard, ShardedVarBuilder, UnquantLinear,
};

use super::{
    config::Glm5NextConfig,
    load_stats::{record_digest, timed, LoadStep},
    moe_nvfp4::Glm5NextTpRank,
    rows::KdaStep,
    shard_reader::Cut,
    tuning::{glm5_next_tuning, KdaCkptCodec, KdaStateCodec},
};
#[cfg(any(feature = "v100", test))]
use crate::v100::glm5_kda_leapquant::LEAPQUANT_MAX_DECODE_BATCH;
use crate::v100::glm5_kda_leapquant::{pack_ckpt_cpu, unpack_ckpt_cpu, LEAPQUANT_DIM};
#[cfg(feature = "v100")]
use crate::v100::glm5_kda_leapquant::{RaggedLeapQuantKdaRow, LEAPQUANT_HEAD_BYTES};

const KDA_L2_NORM_EPS: f64 = 1e-6;
// Prefill spans bound the scratch of the V100 kernels (about 4 x span x LC floats after fused F16 prep).
#[cfg(any(feature = "v100", test))]
const PREFILL_SPAN_TOKENS: usize = 8192;
#[cfg(any(all(feature = "v100", feature = "nccl"), test))]
const ISLAND_RS_WORLD: usize = 4;
const IN_PROJ_PARTS: usize = 6;
const QKV_PARTS: usize = 3;

#[cfg(any(all(feature = "v100", feature = "nccl"), test))]
pub(super) fn island_rs_matches_range(
    comm_world: usize,
    comm_rank: usize,
    b: usize,
    s: usize,
    range: super::model::MhcRowRange,
) -> bool {
    let total = b.saturating_mul(s);
    comm_world == ISLAND_RS_WORLD
        && comm_world == range.world
        && comm_rank == range.rank
        && s > 1
        && s <= PREFILL_SPAN_TOKENS
        && total == range.total_rows
        && range.len == range.per_rank
        && range.per_rank.checked_mul(range.world) == Some(range.total_rows)
        && range.start == range.rank * range.per_rank
}

pub(crate) fn even_shard(dim: usize, comm: &Arc<Comm>) -> Shard {
    Glm5NextTpRank::of(comm).shard(dim)
}

pub(crate) fn load_linear_with_shard(
    in_dim: usize,
    out_dim: usize,
    shard: Shard,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let prefix = vb.prefix();
    let layer = timed(LoadStep::DenseLinear, || {
        load_linear_timed(in_dim, out_dim, shard, vb)
    })?;
    if let Some((weight, _)) = layer.unquant_weight_bias() {
        record_digest(format!("{prefix}.weight {shard:?}"), &weight)?;
    }
    Ok(layer)
}

fn load_linear_timed(
    in_dim: usize,
    out_dim: usize,
    shard: Shard,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    if let Some(source) = vb.weight_source() {
        let device = weight_source_load_device(&vb);
        let residency = if device.is_cuda() {
            GgufExpertResidency::DeviceOnly
        } else {
            GgufExpertResidency::Device
        };
        if let Some(layer) = source.load_linear_resident(&vb.prefix(), &device, shard, residency)? {
            if let Some((weight, _)) = layer.unquant_weight_bias() {
                let cut = Cut::of_shard((out_dim, in_dim), shard)?;
                if weight.dims() != [cut.rows, cut.cols] {
                    candle_core::bail!(
                        "shape mismatch for {}: expected {:?}, got {:?}",
                        vb.prefix(),
                        [cut.rows, cut.cols],
                        weight.dims()
                    );
                }
            }
            return Ok(layer);
        }
    }
    let weight = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

pub(crate) fn rms_norm_f32(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let inv_rms = (x_f32.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    let normed = x_f32.broadcast_mul(&inv_rms)?;
    normed.broadcast_mul(&weight.to_dtype(DType::F32)?)
}

fn l2_norm_f32(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let inv_norm = (x_f32.sqr()?.sum_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    x_f32.broadcast_mul(&inv_norm)
}

#[derive(Debug, Clone)]
pub(super) struct KdaSnapshot {
    pub conv_q: Tensor,
    pub conv_k: Tensor,
    pub conv_v: Tensor,
    pub recurrent_state: Tensor,
    pub heads: usize,
}

fn overwrite_or_copy(slot: &mut Option<Tensor>, src: &Tensor) -> Result<()> {
    if let Some(dst) = slot.as_ref().filter(|dst| {
        dst.dims() == src.dims()
            && dst.dtype() == src.dtype()
            && dst.device().same_device(src.device())
            && dst.is_contiguous()
    }) {
        return dst.slice_set(src, 0, 0);
    }
    *slot = Some(src.contiguous()?.copy()?);
    Ok(())
}

fn ensure_f32_slot<'a>(
    slot: &'a mut Option<Tensor>,
    dims: &[usize],
    device: &candle_core::Device,
) -> Result<&'a Tensor> {
    let needs_alloc = slot.as_ref().is_none_or(|dst| {
        dst.dims() != dims
            || dst.dtype() != DType::F32
            || !dst.device().same_device(device)
            || !dst.is_contiguous()
    });
    if needs_alloc {
        *slot = Some(Tensor::zeros(dims, DType::F32, device)?);
    }
    Ok(slot.as_ref().unwrap())
}

/// Conv states `[B, LC, conv_kernel - 1]` and the recurrent state `[B, H, V, K]`, all f32. The V100 path updates them
/// in place, so a clone shares them with the original.
#[derive(Debug, Clone, Default)]
pub struct Glm5NextKdaCache {
    pub conv_q: Option<Tensor>,
    pub conv_k: Option<Tensor>,
    pub conv_v: Option<Tensor>,
    pub recurrent_state: Option<Tensor>,
    pub(super) leapquant_active: bool,
    pub(super) ref_verify: Option<Vec<KdaSnapshot>>,
    pub(super) mid_checkpoint_req: Option<(usize, KdaCkptCodec)>,
    pub(super) mid_checkpoint: Option<KdaSnapshot>,
    #[cfg(feature = "v100")]
    pub leapquant: Option<crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow>,
    #[cfg(feature = "v100")]
    pub verify: Option<crate::v100::glm5_kda_verify::KdaVerifyBuffers>,
    // Unset, a verify pass takes the default of its layer's step kernels.
    #[cfg(feature = "v100")]
    pub(super) verify_mode: Option<crate::v100::glm5_kda_verify::KdaVerifyMode>,
}

impl Glm5NextKdaCache {
    pub(super) fn capture_snapshot(&self) -> Result<Option<KdaSnapshot>> {
        self.capture_snapshot_with_codec(KdaCkptCodec::F32)
    }

    pub(super) fn capture_snapshot_with_codec(
        &self,
        ckpt_codec: KdaCkptCodec,
    ) -> Result<Option<KdaSnapshot>> {
        let (Some(q), Some(k), Some(v), Some(r)) = (
            &self.conv_q,
            &self.conv_k,
            &self.conv_v,
            &self.recurrent_state,
        ) else {
            return Ok(None);
        };
        if q.dim(0)? != 1 || r.dim(0)? != 1 {
            return Ok(None);
        }
        let (_, heads, v_dim, k_dim) = r.dims4()?;
        let can_r4i8 =
            ckpt_codec == KdaCkptCodec::R4i8 && v_dim == LEAPQUANT_DIM && k_dim == LEAPQUANT_DIM;

        #[cfg(feature = "v100")]
        if r.device().is_cuda() {
            use crate::{
                cuda::qwen4_exp::dev_ptr,
                v100::glm5_kda_leapquant::{pack_ckpt_cuda, unpack_ckpt_raw_cuda},
            };
            use candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
            let stream = r.device().as_cuda_device()?.cuda_stream().cu_stream();
            let packed_bytes = heads * LEAPQUANT_HEAD_BYTES;
            let rec_snap = if self.leapquant_active {
                if let (Some(win), Some(live)) = (&self.leapquant, self.live_state()) {
                    win.flush_if_nonempty(&live)?;
                }
                if can_r4i8 {
                    let dst = unsafe { Tensor::empty((1, packed_bytes), DType::U8, r.device())? };
                    unsafe { memcpy_dtod_async(dev_ptr(&dst)?, dev_ptr(r)?, packed_bytes, stream) }
                        .map_err(candle_core::Error::wrap)?;
                    dst
                } else {
                    let dst =
                        unsafe { Tensor::empty((1, heads, v_dim, k_dim), DType::F32, r.device())? };
                    unpack_ckpt_raw_cuda(dev_ptr(r)?, dev_ptr(&dst)?, heads, r.device())?;
                    dst
                }
            } else if can_r4i8 {
                pack_ckpt_cuda(&r.contiguous()?)?
            } else {
                r.contiguous()?.copy()?
            };
            return Ok(Some(KdaSnapshot {
                conv_q: q.contiguous()?.copy()?,
                conv_k: k.contiguous()?.copy()?,
                conv_v: v.contiguous()?.copy()?,
                recurrent_state: rec_snap,
                heads,
            }));
        }

        let rec_snap = if can_r4i8 {
            pack_ckpt_cpu(r)?
        } else {
            r.contiguous()?.copy()?
        };
        Ok(Some(KdaSnapshot {
            conv_q: q.contiguous()?.copy()?,
            conv_k: k.contiguous()?.copy()?,
            conv_v: v.contiguous()?.copy()?,
            recurrent_state: rec_snap,
            heads,
        }))
    }

    pub(super) fn restore_snapshot(&mut self, snap: &KdaSnapshot) -> Result<()> {
        self.restore_snapshot_with_codec(snap, KdaStateCodec::F32)
    }

    pub(super) fn restore_snapshot_with_codec(
        &mut self,
        snap: &KdaSnapshot,
        target_state: KdaStateCodec,
    ) -> Result<()> {
        overwrite_or_copy(&mut self.conv_q, &snap.conv_q)?;
        overwrite_or_copy(&mut self.conv_k, &snap.conv_k)?;
        overwrite_or_copy(&mut self.conv_v, &snap.conv_v)?;

        if snap.recurrent_state.dtype() == DType::U8 {
            let heads = snap.heads;
            #[cfg(feature = "v100")]
            if snap.recurrent_state.device().is_cuda() {
                let dev = snap.recurrent_state.device();
                use crate::{
                    cuda::qwen4_exp::dev_ptr,
                    v100::glm5_kda_leapquant::{unpack_ckpt_cuda_into, LeapQuantKdaWindow},
                };
                use candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
                let dst = ensure_f32_slot(
                    &mut self.recurrent_state,
                    &[1, heads, LEAPQUANT_DIM, LEAPQUANT_DIM],
                    dev,
                )?;
                let dst_ptr = dev_ptr(dst)?;
                if crate::v100::enabled() && target_state == KdaStateCodec::Leapquant {
                    let packed_bytes = heads * LEAPQUANT_HEAD_BYTES;
                    let stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
                    unsafe {
                        memcpy_dtod_async(
                            dst_ptr,
                            dev_ptr(&snap.recurrent_state)?,
                            packed_bytes,
                            stream,
                        )
                    }
                    .map_err(candle_core::Error::wrap)?;
                    let win = match &mut self.leapquant {
                        Some(w) if w.batch() == 1 && w.heads() == heads => w,
                        slot => slot.insert(LeapQuantKdaWindow::new(heads, dev)?),
                    };
                    win.reset_zero()?;
                    self.leapquant_active = true;
                } else {
                    let dst_ref = self.recurrent_state.as_ref().unwrap();
                    unpack_ckpt_cuda_into(&snap.recurrent_state, dst_ref)?;
                    if let Some(win) = &mut self.leapquant {
                        win.reset_zero()?;
                    }
                    self.leapquant_active = false;
                }
                self.ref_verify = None;
                if self.verify.as_ref().is_none_or(|b| {
                    b.mode() != crate::v100::glm5_kda_verify::KdaVerifyMode::LeapQuant
                }) {
                    self.verify = None;
                }
                return Ok(());
            }

            let unpacked = unpack_ckpt_cpu(&snap.recurrent_state, heads)?;
            let _ = target_state;
            overwrite_or_copy(&mut self.recurrent_state, &unpacked)?;
            self.leapquant_active = false;
        } else {
            overwrite_or_copy(&mut self.recurrent_state, &snap.recurrent_state)?;
            #[cfg(feature = "v100")]
            if crate::v100::enabled()
                && snap.recurrent_state.device().is_cuda()
                && target_state == KdaStateCodec::Leapquant
                && snap.recurrent_state.dims() == [1, snap.heads, LEAPQUANT_DIM, LEAPQUANT_DIM]
            {
                use crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow;
                let dev = snap.recurrent_state.device();
                if self
                    .leapquant
                    .as_ref()
                    .is_none_or(|w| w.batch() != 1 || w.heads() != snap.heads)
                {
                    self.leapquant = Some(LeapQuantKdaWindow::new(snap.heads, dev)?);
                }
                if let (Some(win), Some(live)) = (&self.leapquant, self.live_state()) {
                    win.quantize_from_f32(&live)?;
                    self.leapquant_active = true;
                }
            } else {
                if let Some(win) = &mut self.leapquant {
                    win.reset_zero()?;
                }
                self.leapquant_active = false;
            }
            #[cfg(not(feature = "v100"))]
            {
                let _ = target_state;
                self.leapquant_active = false;
            }
        }

        self.ref_verify = None;
        #[cfg(feature = "v100")]
        if self
            .verify
            .as_ref()
            .is_none_or(|b| b.mode() != crate::v100::glm5_kda_verify::KdaVerifyMode::LeapQuant)
        {
            self.verify = None;
        }
        Ok(())
    }

    pub(super) fn recycle_in_place(&mut self) -> Result<()> {
        self.ref_verify = None;
        self.mid_checkpoint_req = None;
        self.mid_checkpoint = None;
        self.leapquant_active = false;
        #[cfg(feature = "v100")]
        if let Some(win) = &mut self.leapquant {
            win.reset_zero()?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(crate) fn finish_decode_graph_step(&mut self) -> Result<()> {
        if self.leapquant_active {
            if let (Some(win), Some(live)) = (&self.leapquant, self.live_state()) {
                win.finish_decode_step(&live)?;
            }
        }
        Ok(())
    }

    /// How this cache's verify passes keep the states they may roll back to; a change drops the verify buffers, the
    /// next pass allocates them for the new mode. Survives [`Self::reset`].
    #[cfg(feature = "v100")]
    pub fn set_verify_mode(&mut self, mode: crate::v100::glm5_kda_verify::KdaVerifyMode) {
        if Some(mode) != self.verify_mode {
            self.verify = None;
        }
        self.verify_mode = Some(mode);
    }

    /// The mode [`Self::set_verify_mode`] chose, if any.
    #[cfg(feature = "v100")]
    pub fn verify_mode(&self) -> Option<crate::v100::glm5_kda_verify::KdaVerifyMode> {
        self.verify_mode
    }

    pub fn reset(&mut self) {
        self.conv_q = None;
        self.conv_k = None;
        self.conv_v = None;
        self.recurrent_state = None;
        self.leapquant_active = false;
        self.ref_verify = None;
        self.mid_checkpoint_req = None;
        self.mid_checkpoint = None;
        #[cfg(feature = "v100")]
        {
            self.leapquant = None;
            self.verify = None;
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn live_state(&self) -> Option<crate::v100::glm5_kda::KdaState> {
        Some(crate::v100::glm5_kda::KdaState {
            conv: [
                self.conv_q.clone()?,
                self.conv_k.clone()?,
                self.conv_v.clone()?,
            ],
            recurrent: self.recurrent_state.clone()?,
        })
    }
}

#[cfg(feature = "v100")]
fn persistent_state(
    slot: &mut Option<Tensor>,
    dims: &[usize],
    device: &candle_core::Device,
) -> Result<Tensor> {
    let t = match slot.take() {
        Some(t) if t.dims() == dims && t.dtype() == DType::F32 => t.contiguous()?,
        _ => Tensor::zeros(dims, DType::F32, device)?,
    };
    *slot = Some(t.clone());
    Ok(t)
}

/// The q, k, v, b, f_a and g_a projections, merged into one `[q | k | v | b | f_a | g_a]` GEMM when all are dense.
#[derive(Clone)]
enum KdaInProj {
    Merged(Arc<dyn QuantMethod>),
    Split([Arc<dyn QuantMethod>; IN_PROJ_PARTS]),
}

impl KdaInProj {
    fn new(parts: [Arc<dyn QuantMethod>; IN_PROJ_PARTS]) -> Result<Self> {
        let dense: Option<Vec<Tensor>> = parts
            .iter()
            .map(|p| match p.unquant_weight_bias() {
                Some((w, None)) => Some(w),
                _ => None,
            })
            .collect();
        match dense {
            Some(w) if w.iter().all(|t| t.dtype() == w[0].dtype()) => {
                let merged = Tensor::cat(&w, 0)?;
                let merged: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(merged, None)),
                )?);
                Ok(Self::Merged(super::dense::wrap(
                    merged,
                    super::dense::DenseRole::KdaIn,
                )?))
            }
            _ => Ok(Self::Split(parts)),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Merged(p) => p.forward(x),
            Self::Split(parts) => {
                let outs = parts
                    .iter()
                    .map(|p| p.forward(x))
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&outs, D::Minus1)
            }
        }
    }
}

pub struct Glm5NextKda {
    in_proj: KdaInProj,
    pub(super) o_proj: Arc<dyn QuantMethod>,
    conv1d_q: Tensor,
    conv1d_k: Tensor,
    conv1d_v: Tensor,
    f_b_proj: Arc<dyn QuantMethod>,
    dt_bias: Tensor,
    neg_ssm_a: Tensor,
    g_b_proj: Arc<dyn QuantMethod>,
    norm_weight: Tensor,
    pub(super) all_reduce: SumAllReduce,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    row_scatter: Option<mistralrs_quant::distributed::SumReduceScatter>,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    comm_world: usize,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    comm_rank: usize,
    pub(super) local_heads: usize,
    head_dim: usize,
    pub(super) local_conv_dim: usize,
    conv_kernel: usize,
    gate_lower_bound: f64,
    rms_norm_eps: f64,
    pub(super) step: KdaStep,
    pub(super) state_codec: KdaStateCodec,
    #[cfg(feature = "v100")]
    pub(super) v100: Option<crate::v100::glm5_kda::KdaKernelWeights>,
    #[cfg(feature = "v100")]
    comm_overlap: Option<Arc<crate::v100::comm_overlap::CommOverlapEngine>>,
}

impl Glm5NextKda {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig, comm: &Arc<Comm>) -> Result<Self> {
        Self::load_rank(vb, cfg, comm, Glm5NextTpRank::of(comm))
    }

    /// The layer as rank `tp` holds it; `comm` only reduces, so one rank of a wider split loads on a single device.
    pub fn load_rank(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        let world_size = tp.world_size;
        let total_heads = cfg.effective_linear_num_heads();
        let local_heads = total_heads / world_size;
        let head_dim = cfg.linear_head_dim;
        let total_conv_dim = total_heads * head_dim;
        let local_conv_dim = local_heads * head_dim;
        let conv_kernel = cfg.linear_conv_kernel_dim;
        let h = cfg.hidden_size;

        let col_shard = tp.shard(0);
        let row_shard = tp.shard(1);

        let q_proj = load_linear_with_shard(h, total_conv_dim, col_shard, vb.pp("q_proj"))?;
        let k_proj = load_linear_with_shard(h, total_conv_dim, col_shard, vb.pp("k_proj"))?;
        let v_proj = load_linear_with_shard(h, total_conv_dim, col_shard, vb.pp("v_proj"))?;
        let o_proj = load_linear_with_shard(total_conv_dim, h, row_shard, vb.pp("o_proj"))?;

        let conv1d_q = vb
            .pp("conv1d_q")
            .get_with_hints_dtype(
                (total_conv_dim, 1, conv_kernel),
                "weight",
                col_shard,
                DType::F32,
            )?
            .reshape((1, local_conv_dim, conv_kernel))?;
        let conv1d_k = vb
            .pp("conv1d_k")
            .get_with_hints_dtype(
                (total_conv_dim, 1, conv_kernel),
                "weight",
                col_shard,
                DType::F32,
            )?
            .reshape((1, local_conv_dim, conv_kernel))?;
        let conv1d_v = vb
            .pp("conv1d_v")
            .get_with_hints_dtype(
                (total_conv_dim, 1, conv_kernel),
                "weight",
                col_shard,
                DType::F32,
            )?
            .reshape((1, local_conv_dim, conv_kernel))?;

        let f_a_proj = load_linear_with_shard(h, head_dim, Shard::default(), vb.pp("f_a_proj"))?;
        let f_b_proj =
            load_linear_with_shard(head_dim, total_conv_dim, col_shard, vb.pp("f_b_proj"))?;
        let dt_bias = vb
            .get_with_hints_dtype((total_conv_dim,), "dt_bias", col_shard, DType::F32)?
            .reshape((1, 1, local_conv_dim))?;
        // ssm_a in GGUF stores -exp(A_log), so negate to recover positive exp(A_log)
        let ssm_a = vb.get_with_hints_dtype((total_heads,), "ssm_a", col_shard, DType::F32)?;
        let neg_ssm_a = ssm_a.affine(-1.0, 0.0)?.reshape((1, 1, local_heads, 1))?;

        let b_proj = load_linear_with_shard(h, total_heads, col_shard, vb.pp("b_proj"))?;
        let g_a_proj = load_linear_with_shard(h, head_dim, Shard::default(), vb.pp("g_a_proj"))?;
        let g_b_proj =
            load_linear_with_shard(head_dim, total_conv_dim, col_shard, vb.pp("g_b_proj"))?;
        let norm_weight = vb
            .pp("norm")
            .get_with_hints_dtype((head_dim,), "weight", Shard::default(), DType::F32)?
            .reshape((1, 1, 1, head_dim))?;

        let in_proj = KdaInProj::new([q_proj, k_proj, v_proj, b_proj, f_a_proj, g_a_proj])?;
        let o_proj = super::dense::wrap(o_proj, super::dense::DenseRole::KdaOut)?;
        let f_b_proj = super::dense::wrap(f_b_proj, super::dense::DenseRole::KdaLowRank)?;
        let g_b_proj = super::dense::wrap(g_b_proj, super::dense::DenseRole::KdaLowRank)?;

        #[cfg_attr(not(feature = "v100"), allow(unused_mut))]
        let mut kda = Self {
            in_proj,
            o_proj,
            conv1d_q,
            conv1d_k,
            conv1d_v,
            f_b_proj,
            dt_bias,
            neg_ssm_a,
            g_b_proj,
            norm_weight,
            all_reduce: SumAllReduce::new(comm),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            row_scatter: (comm.world_size() == ISLAND_RS_WORLD && matches!(&**comm, Comm::Nccl(_)))
                .then(|| mistralrs_quant::distributed::SumReduceScatter::new(comm)),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_world: comm.world_size(),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_rank: comm.rank(),
            local_heads,
            head_dim,
            local_conv_dim,
            conv_kernel,
            gate_lower_bound: cfg.kda_gate_lower_bound as f64,
            rms_norm_eps: cfg.rms_norm_eps,
            step: glm5_next_tuning().kda_step,
            state_codec: glm5_next_tuning().kda_state,
            #[cfg(feature = "v100")]
            v100: None,
            #[cfg(feature = "v100")]
            comm_overlap: None,
        };
        #[cfg(feature = "v100")]
        {
            kda.v100 = kda.v100_kernels()?;
            if kda.v100.is_some() {
                kda.comm_overlap = crate::v100::comm_overlap::CommOverlapEngine::for_comm(
                    comm,
                    kda.dt_bias.device(),
                )?;
            }
        }
        Ok(kda)
    }

    #[cfg(feature = "v100")]
    fn v100_kernels(&self) -> Result<Option<crate::v100::glm5_kda::KdaKernelWeights>> {
        use crate::v100::glm5_kda::{KdaKernelSpec, KdaKernelWeights};
        if !crate::v100::enabled()
            || !self.dt_bias.device().is_cuda()
            || !KdaKernelWeights::supports(self.local_heads, self.head_dim, self.conv_kernel)
        {
            return Ok(None);
        }
        let f_b = self.f_b_proj.dequantize_w()?;
        let g_b = self.g_b_proj.dequantize_w()?;
        KdaKernelWeights::new(KdaKernelSpec {
            conv: [&self.conv1d_q, &self.conv1d_k, &self.conv1d_v],
            f_b: &f_b,
            g_b: &g_b,
            dt_bias: &self.dt_bias,
            exp_a: &self.neg_ssm_a,
            norm: &self.norm_weight,
            heads: self.local_heads,
            lower_bound: self.gate_lower_bound as f32,
            rms_eps: self.rms_norm_eps as f32,
        })
        .map(Some)
    }

    /// The layer with `step` kernels for its token recurrence, whatever the declared tuning chose.
    pub(crate) fn with_step(mut self, step: KdaStep) -> Self {
        self.step = step;
        self
    }

    pub(crate) fn step(&self) -> KdaStep {
        self.step
    }

    pub(crate) fn with_state_codec(mut self, codec: KdaStateCodec) -> Self {
        self.state_codec = codec;
        self
    }

    pub(crate) fn state_codec(&self) -> KdaStateCodec {
        self.state_codec
    }

    #[cfg(test)]
    pub(crate) fn clone_with_state_codec(&self, codec: KdaStateCodec) -> Self {
        Self {
            in_proj: self.in_proj.clone(),
            o_proj: self.o_proj.clone(),
            conv1d_q: self.conv1d_q.clone(),
            conv1d_k: self.conv1d_k.clone(),
            conv1d_v: self.conv1d_v.clone(),
            f_b_proj: self.f_b_proj.clone(),
            dt_bias: self.dt_bias.clone(),
            neg_ssm_a: self.neg_ssm_a.clone(),
            g_b_proj: self.g_b_proj.clone(),
            norm_weight: self.norm_weight.clone(),
            all_reduce: self.all_reduce.clone(),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            row_scatter: self.row_scatter.clone(),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_world: self.comm_world,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_rank: self.comm_rank,
            local_heads: self.local_heads,
            head_dim: self.head_dim,
            local_conv_dim: self.local_conv_dim,
            conv_kernel: self.conv_kernel,
            gate_lower_bound: self.gate_lower_bound,
            rms_norm_eps: self.rms_norm_eps,
            step: self.step,
            state_codec: codec,
            #[cfg(feature = "v100")]
            v100: self.v100.clone(),
            #[cfg(feature = "v100")]
            comm_overlap: self.comm_overlap.clone(),
        }
    }

    #[cfg(all(test, feature = "v100"))]
    pub(crate) fn has_v100_kernels(&self) -> bool {
        self.v100.is_some()
    }

    #[cfg(all(test, feature = "v100"))]
    pub(crate) fn o_proj(&self) -> &Arc<dyn QuantMethod> {
        &self.o_proj
    }

    #[cfg(all(test, feature = "v100"))]
    pub(crate) fn prefill_with_prepare_mode(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextKdaCache,
        use_ptx: bool,
    ) -> Result<Tensor> {
        use crate::v100::glm5_kda::{self as k, KdaLowRank};
        let Some(kernels) = self.v100.as_ref().filter(|_| x.dtype() == DType::F16) else {
            candle_core::bail!("GLM5 KDA prepare mode test requires V100 kernels and f16 input");
        };
        let (b, s, _) = x.dims3()?;
        let state = self.v100_state(cache, b, x.device())?;
        self.ensure_f32_state(cache, &state)?;
        let width = kernels.layout().width();
        let proj = self.project(x)?.reshape((b * s, width))?.contiguous()?;
        let f_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
            &proj,
            self.f_a_offset(),
            self.head_dim,
            &*self.f_b_proj,
        )?;
        let g_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
            &proj,
            self.g_a_offset(),
            self.head_dim,
            &*self.g_b_proj,
        )?;
        let gated = k::prefill_with_prepare_mode(
            kernels,
            &proj,
            KdaLowRank {
                f_b_out: &f_b_out,
                g_b_out: &g_b_out,
            },
            &state,
            s,
            use_ptx,
        )?
        .reshape((b, s, self.local_conv_dim))?;
        let out = self.o_proj.forward(&gated)?;
        self.all_reduce.sum_all_reduce(&out)
    }

    fn f_a_offset(&self) -> usize {
        QKV_PARTS * self.local_conv_dim + self.local_heads
    }

    fn g_a_offset(&self) -> usize {
        self.f_a_offset() + self.head_dim
    }

    /// `[.., q | k | v | b | f_a | g_a]` for `x: [.., hidden]`.
    pub(crate) fn project(&self, x: &Tensor) -> Result<Tensor> {
        self.in_proj.forward(x)
    }

    fn causal_conv1d_silu(
        &self,
        x: &Tensor,
        weight: &Tensor,
        conv_state: &mut Option<Tensor>,
    ) -> Result<Tensor> {
        let (b, s, c) = x.dims3()?;
        let pad_len = self.conv_kernel - 1;
        let x_t = x.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        let prefix = match conv_state.take() {
            Some(prev) if prev.dims() == [b, c, pad_len] => prev,
            _ => Tensor::zeros((b, c, pad_len), DType::F32, x.device())?,
        };
        let padded = Tensor::cat(&[&prefix, &x_t], 2)?;
        *conv_state = Some(padded.narrow(2, s, pad_len)?.contiguous()?);

        let mut acc = padded
            .narrow(2, 0, s)?
            .broadcast_mul(&weight.narrow(2, 0, 1)?)?;
        for j in 1..self.conv_kernel {
            let term = padded
                .narrow(2, j, s)?
                .broadcast_mul(&weight.narrow(2, j, 1)?)?;
            acc = (acc + term)?;
        }
        candle_nn::ops::silu(&acc)?.transpose(1, 2)?.contiguous()
    }

    pub fn forward(&self, x: &Tensor, cache: &mut Glm5NextKdaCache) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(kernels) = self.v100.as_ref().filter(|_| x.dtype() == DType::F16) {
            return self
                .forward_v100(kernels, x, cache, None)
                .map(|(out, _)| out);
        }
        self.forward_reference(x, cache)
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_sharded(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextKdaCache,
        range: super::model::MhcRowRange,
    ) -> Result<(Tensor, bool)> {
        if let Some(kernels) = self.v100.as_ref().filter(|_| x.dtype() == DType::F16) {
            return self.forward_v100(kernels, x, cache, Some(range));
        }
        Ok((self.forward_reference(x, cache)?, false))
    }

    #[cfg(feature = "v100")]
    pub(super) fn v100_state(
        &self,
        cache: &mut Glm5NextKdaCache,
        batch: usize,
        device: &candle_core::Device,
    ) -> Result<crate::v100::glm5_kda::KdaState> {
        let conv_dims = [batch, self.local_conv_dim, self.conv_kernel - 1];
        let rec_dims = [batch, self.local_heads, self.head_dim, self.head_dim];
        // A freshly allocated zero f32 recurrent buffer must not be misread as packed LeapQuant.
        if cache
            .recurrent_state
            .as_ref()
            .is_none_or(|t| t.dims() != rec_dims || t.dtype() != DType::F32)
        {
            cache.leapquant_active = false;
            if cache
                .leapquant
                .as_ref()
                .is_some_and(|w| w.batch() != batch || w.heads() != self.local_heads)
            {
                cache.leapquant = None;
            }
        }
        Ok(crate::v100::glm5_kda::KdaState {
            conv: [
                persistent_state(&mut cache.conv_q, &conv_dims, device)?,
                persistent_state(&mut cache.conv_k, &conv_dims, device)?,
                persistent_state(&mut cache.conv_v, &conv_dims, device)?,
            ],
            recurrent: persistent_state(&mut cache.recurrent_state, &rec_dims, device)?,
        })
    }

    #[cfg(any(feature = "v100", test))]
    pub(super) fn leapquant_supported(&self, batch: usize) -> bool {
        (1..=LEAPQUANT_MAX_DECODE_BATCH).contains(&batch) && self.head_dim == LEAPQUANT_DIM
    }

    #[cfg(feature = "v100")]
    pub(super) fn ensure_leapquant_state(
        &self,
        cache: &mut Glm5NextKdaCache,
        state: &crate::v100::glm5_kda::KdaState,
    ) -> Result<crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow> {
        use crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow;
        let dev = state.recurrent.device();
        let batch = state.recurrent.dim(0)?;
        let win = match &cache.leapquant {
            Some(w) if w.batch() == batch && w.heads() == self.local_heads => w.clone(),
            _ => {
                let w = LeapQuantKdaWindow::new_batched(batch, self.local_heads, dev)?;
                cache.leapquant = Some(w.clone());
                cache.leapquant_active = false;
                w
            }
        };
        if !cache.leapquant_active {
            win.quantize_from_f32(state)?;
            cache.leapquant_active = true;
        }
        Ok(win)
    }

    #[cfg(feature = "v100")]
    pub(super) fn ensure_f32_state(
        &self,
        cache: &mut Glm5NextKdaCache,
        state: &crate::v100::glm5_kda::KdaState,
    ) -> Result<()> {
        if !cache.leapquant_active {
            return Ok(());
        }
        use crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow;
        let dev = state.recurrent.device();
        let batch = state.recurrent.dim(0)?;
        let win = match &cache.leapquant {
            Some(w) if w.batch() == batch && w.heads() == self.local_heads => w.clone(),
            _ => {
                let w = LeapQuantKdaWindow::new_batched(batch, self.local_heads, dev)?;
                cache.leapquant = Some(w.clone());
                w
            }
        };
        win.dequantize_to_f32(state)?;
        cache.leapquant_active = false;
        if cache
            .verify
            .as_ref()
            .is_some_and(|v| v.mode() == crate::v100::glm5_kda_verify::KdaVerifyMode::LeapQuant)
        {
            cache.verify = None;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn forward_v100(
        &self,
        kernels: &crate::v100::glm5_kda::KdaKernelWeights,
        x: &Tensor,
        cache: &mut Glm5NextKdaCache,
        rs_range: Option<super::model::MhcRowRange>,
    ) -> Result<(Tensor, bool)> {
        use crate::v100::glm5_kda::{self as k, KdaLowRank};
        #[cfg(not(feature = "nccl"))]
        let _ = rs_range;
        let mid_req = cache.mid_checkpoint_req.take();
        cache.mid_checkpoint = None;
        let (b, s, _) = x.dims3()?;
        let lc = self.local_conv_dim;
        let state = self.v100_state(cache, b, x.device())?;
        let width = kernels.layout().width();
        if s == 1 {
            let proj = self.project(x)?.reshape((b, width))?.contiguous()?;
            let gated = if self.state_codec == KdaStateCodec::Leapquant
                && self.leapquant_supported(b)
            {
                let win = self.ensure_leapquant_state(cache, &state)?;
                let capturing = matches!(
                    x.device().as_cuda_device()?.cuda_stream().capture_status(),
                    Ok(status)
                        if status
                            != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                );
                win.decode_step(kernels, &proj, &state, capturing)?
            } else {
                self.ensure_f32_state(cache, &state)?;
                match self.step {
                    KdaStep::Legacy => k::decode(kernels, &proj, &state)?,
                    KdaStep::Pinned => crate::v100::glm5_verify_rows::step(kernels, &proj, &state)?,
                }
            };
            let out = self.o_proj.forward(&gated.reshape((b, 1, lc))?)?;
            return self.all_reduce.sum_all_reduce(&out).map(|t| (t, false));
        }
        self.ensure_f32_state(cache, &state)?;
        if b == 1 && s <= PREFILL_SPAN_TOKENS {
            let hid = x.dim(2)?;
            if let Some(ov) = self
                .comm_overlap
                .as_ref()
                .filter(|o| o.supports_4row_band(s, hid, x.device()))
            {
                if let Some(out) = ov.overlap_4row_band_allreduce_profiled(
                    s,
                    crate::v100::comm_overlap::RowBandProfile::KdaBalanced,
                    x.device(),
                    x.dtype(),
                    true,
                    |row_start, row_len, out_ptr| {
                        let proj = self
                            .project(&x.narrow(1, row_start, row_len)?)?
                            .reshape((row_len, width))?
                            .contiguous()?;
                        let f_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
                            &proj,
                            self.f_a_offset(),
                            self.head_dim,
                            &*self.f_b_proj,
                        )?;
                        let g_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
                            &proj,
                            self.g_a_offset(),
                            self.head_dim,
                            &*self.g_b_proj,
                        )?;
                        let split_in_band = mid_req
                            .filter(|&(off, _)| off > row_start && off <= row_start + row_len)
                            .map(|(off, codec)| (off - row_start, codec));
                        let gated = if let Some((split, codec)) =
                            split_in_band.filter(|&(split, _)| split < row_len)
                        {
                            let first = k::prefill(
                                kernels,
                                &proj.narrow(0, 0, split)?,
                                KdaLowRank {
                                    f_b_out: &f_b_out.narrow(0, 0, split)?,
                                    g_b_out: &g_b_out.narrow(0, 0, split)?,
                                },
                                &state,
                                split,
                            )?;
                            cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
                            let rem = row_len - split;
                            let second = k::prefill(
                                kernels,
                                &proj.narrow(0, split, rem)?,
                                KdaLowRank {
                                    f_b_out: &f_b_out.narrow(0, split, rem)?,
                                    g_b_out: &g_b_out.narrow(0, split, rem)?,
                                },
                                &state,
                                rem,
                            )?;
                            Tensor::cat(&[first, second], 0)?
                        } else {
                            let low_rank = KdaLowRank {
                                f_b_out: &f_b_out,
                                g_b_out: &g_b_out,
                            };
                            let gated = k::prefill(kernels, &proj, low_rank, &state, row_len)?;
                            if let Some((_, codec)) = split_in_band {
                                cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
                            }
                            gated
                        };
                        unsafe {
                            crate::v100::comm_overlap::gemm_linear_f16_into_ptr(
                                &gated,
                                &*self.o_proj,
                                out_ptr,
                                row_len,
                                hid,
                                x.device(),
                            )
                        }
                    },
                )? {
                    return Ok((out, false));
                }
            }
        }
        let mut outs = Vec::with_capacity(s.div_ceil(PREFILL_SPAN_TOKENS));
        for start in (0..s).step_by(PREFILL_SPAN_TOKENS) {
            let len = PREFILL_SPAN_TOKENS.min(s - start);
            let proj = self
                .project(&x.narrow(1, start, len)?)?
                .reshape((b * len, width))?
                .contiguous()?;
            let f_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
                &proj,
                self.f_a_offset(),
                self.head_dim,
                &*self.f_b_proj,
            )?;
            let g_b_out = crate::v100::comm_overlap::gemm_strided_col_slice_f16(
                &proj,
                self.g_a_offset(),
                self.head_dim,
                &*self.g_b_proj,
            )?;
            let split_in_span = mid_req
                .filter(|&(off, _)| b == 1 && off > start && off <= start + len)
                .map(|(off, codec)| (off - start, codec));
            let gated =
                if let Some((split, codec)) = split_in_span.filter(|&(split, _)| split < len) {
                    let first = k::prefill(
                        kernels,
                        &proj.narrow(0, 0, split)?,
                        KdaLowRank {
                            f_b_out: &f_b_out.narrow(0, 0, split)?,
                            g_b_out: &g_b_out.narrow(0, 0, split)?,
                        },
                        &state,
                        split,
                    )?;
                    cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
                    let rem = len - split;
                    let second = k::prefill(
                        kernels,
                        &proj.narrow(0, split, rem)?,
                        KdaLowRank {
                            f_b_out: &f_b_out.narrow(0, split, rem)?,
                            g_b_out: &g_b_out.narrow(0, split, rem)?,
                        },
                        &state,
                        rem,
                    )?;
                    Tensor::cat(&[first, second], 0)?.reshape((b, len, lc))?
                } else {
                    let low_rank = KdaLowRank {
                        f_b_out: &f_b_out,
                        g_b_out: &g_b_out,
                    };
                    let gated =
                        k::prefill(kernels, &proj, low_rank, &state, len)?.reshape((b, len, lc))?;
                    if let Some((_, codec)) = split_in_span {
                        cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
                    }
                    gated
                };
            #[cfg(feature = "nccl")]
            if let (Some(range), Some(rs)) = (
                rs_range
                    .filter(|&r| island_rs_matches_range(self.comm_world, self.comm_rank, b, s, r)),
                self.row_scatter.as_ref(),
            ) {
                let hid = x.dim(2)?;
                let total_bytes = range.total_rows * hid * DType::F16.size_in_bytes();
                if let Some(scatter_ptr) = rs.p2p_scatter_ptr(total_bytes) {
                    unsafe {
                        crate::v100::comm_overlap::gemm_linear_f16_into_ptr(
                            &gated,
                            &*self.o_proj,
                            scatter_ptr,
                            range.total_rows,
                            hid,
                            x.device(),
                        )?;
                    }
                    if let Some(scattered) = unsafe {
                        rs.reduce_scatter_from_scatter_f16(range.total_rows, hid, x.device())?
                    } {
                        return Ok((
                            scattered
                                .reshape((1, range.len, hid))?
                                .to_dtype(x.dtype())?,
                            true,
                        ));
                    }
                }
                let partial = self
                    .o_proj
                    .forward(&gated)?
                    .reshape((range.total_rows, hid))?
                    .contiguous()?;
                let scattered = rs.reduce_scatter(&partial)?;
                return Ok((
                    scattered
                        .reshape((1, range.len, hid))?
                        .to_dtype(x.dtype())?,
                    true,
                ));
            }
            #[cfg(not(feature = "nccl"))]
            let _ = rs_range;
            let overlapped = match &self.comm_overlap {
                Some(ov) => ov.overlap_linear_allreduce_2band(&gated, &*self.o_proj)?,
                None => None,
            };
            let span = match overlapped {
                Some(out) => out,
                None => self
                    .all_reduce
                    .sum_all_reduce(&self.o_proj.forward(&gated)?)?,
            };
            outs.push(span);
        }
        if outs.len() == 1 {
            Ok((outs.remove(0), false))
        } else {
            Ok((Tensor::cat(&outs, 1)?, false))
        }
    }

    /// The candle f32 path: every platform without the V100 kernels, and the reference the kernels are tested against.
    pub(crate) fn forward_reference(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextKdaCache,
    ) -> Result<Tensor> {
        let mid_req = cache.mid_checkpoint_req.take();
        cache.mid_checkpoint = None;
        let (b, s, _) = x.dims3()?;
        if let Some((off, codec)) = mid_req.filter(|&(off, _)| b == 1 && off > 0 && off <= s) {
            if off < s {
                let out_a = self.forward_reference_span(&x.narrow(1, 0, off)?, cache)?;
                cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
                let out_b = self.forward_reference_span(&x.narrow(1, off, s - off)?, cache)?;
                return Tensor::cat(&[out_a, out_b], 1);
            }
            let out = self.forward_reference_span(x, cache)?;
            cache.mid_checkpoint = cache.capture_snapshot_with_codec(codec)?;
            return Ok(out);
        }
        self.forward_reference_span(x, cache)
    }

    fn forward_reference_span(&self, x: &Tensor, cache: &mut Glm5NextKdaCache) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let dtype = x.dtype();
        let lc = self.local_conv_dim;

        let proj = self.project(x)?;
        let q_raw = proj.narrow(D::Minus1, 0, lc)?;
        let k_raw = proj.narrow(D::Minus1, lc, lc)?;
        let v_raw = proj.narrow(D::Minus1, 2 * lc, lc)?;
        let b_raw = proj.narrow(D::Minus1, QKV_PARTS * lc, self.local_heads)?;
        let f_a = proj.narrow(D::Minus1, self.f_a_offset(), self.head_dim)?;
        let g_a = proj.narrow(D::Minus1, self.g_a_offset(), self.head_dim)?;

        let q = self
            .causal_conv1d_silu(&q_raw, &self.conv1d_q, &mut cache.conv_q)?
            .reshape((b, s, self.local_heads, self.head_dim))?;
        let k = self
            .causal_conv1d_silu(&k_raw, &self.conv1d_k, &mut cache.conv_k)?
            .reshape((b, s, self.local_heads, self.head_dim))?;
        let v = self
            .causal_conv1d_silu(&v_raw, &self.conv1d_v, &mut cache.conv_v)?
            .reshape((b, s, self.local_heads, self.head_dim))?;

        let q_scale = (self.head_dim as f64).powf(-0.5);
        let q = (l2_norm_f32(&q, KDA_L2_NORM_EPS)? * q_scale)?;
        let k = l2_norm_f32(&k, KDA_L2_NORM_EPS)?;

        let f_dt = self
            .f_b_proj
            .forward(&f_a)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt_bias)?
            .reshape((b, s, self.local_heads, self.head_dim))?;
        let g = (candle_nn::ops::sigmoid(&f_dt.broadcast_mul(&self.neg_ssm_a)?)?
            * self.gate_lower_bound)?;

        let beta = candle_nn::ops::sigmoid(&b_raw.to_dtype(DType::F32)?)?.reshape((
            b,
            s,
            self.local_heads,
            1,
        ))?;

        let mut state = match cache.recurrent_state.take() {
            Some(prev) if prev.dims() == [b, self.local_heads, self.head_dim, self.head_dim] => {
                prev
            }
            _ => Tensor::zeros(
                (b, self.local_heads, self.head_dim, self.head_dim),
                DType::F32,
                x.device(),
            )?,
        };

        let q_t = q.transpose(1, 2)?.contiguous()?;
        let k_t = k.transpose(1, 2)?.contiguous()?;
        let v_t = v.transpose(1, 2)?.contiguous()?;
        let g_t = g.transpose(1, 2)?.contiguous()?;
        let beta_t = beta.transpose(1, 2)?.contiguous()?;

        // State rows are values, columns keys (FLA's [V, K]); the decay scales key columns.
        let mut outputs = Vec::with_capacity(s);
        for t in 0..s {
            let qt = q_t.narrow(2, t, 1)?.squeeze(2)?.unsqueeze(2)?;
            let kt = k_t.narrow(2, t, 1)?.squeeze(2)?.unsqueeze(2)?;
            let vt = v_t.narrow(2, t, 1)?.squeeze(2)?;
            let gt = g_t.narrow(2, t, 1)?.squeeze(2)?;
            let bt = beta_t.narrow(2, t, 1)?.squeeze(2)?;

            state = state.broadcast_mul(&gt.exp()?.unsqueeze(2)?)?;
            let v_pred = state.broadcast_mul(&kt)?.sum(3)?;
            let delta = (vt - v_pred)?.broadcast_mul(&bt)?;
            state = (state + delta.unsqueeze(3)?.broadcast_mul(&kt)?)?;
            outputs.push(state.broadcast_mul(&qt)?.sum(3)?);
        }
        cache.recurrent_state = Some(state);

        let o = Tensor::stack(&outputs, 1)?;
        let normed = rms_norm_f32(&o, &self.norm_weight, self.rms_norm_eps)?;
        let gate = candle_nn::ops::sigmoid(&self.g_b_proj.forward(&g_a)?.to_dtype(DType::F32)?)?
            .reshape((b, s, self.local_heads, self.head_dim))?;
        let gated = (normed * gate)?
            .to_dtype(dtype)?
            .reshape((b, s, self.local_conv_dim))?;

        let out = self.o_proj.forward(&gated)?;
        self.all_reduce.sum_all_reduce(&out)
    }
}

#[cfg(feature = "v100")]
impl Glm5NextKda {
    pub(super) fn supports_ragged(&self) -> bool {
        self.v100.is_some()
    }

    pub(crate) fn ensure_slot_buffers(
        &self,
        cache: &mut Glm5NextKdaCache,
        device: &candle_core::Device,
    ) -> Result<()> {
        if self.v100.is_some() {
            let _ = self.v100_state(cache, 1, device)?;
            if self.state_codec == KdaStateCodec::Leapquant
                && self.leapquant_supported(1)
                && cache
                    .leapquant
                    .as_ref()
                    .is_none_or(|w| w.batch() != 1 || w.heads() != self.local_heads)
            {
                cache.leapquant = Some(crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow::new(
                    self.local_heads,
                    device,
                )?);
            }
        }
        Ok(())
    }

    pub(crate) fn prepare_single_graph_cache(
        &self,
        cache: &mut Glm5NextKdaCache,
        batch: usize,
        device: &candle_core::Device,
    ) -> Result<()> {
        let needs_prep = !cache.leapquant_active
            || cache
                .leapquant
                .as_ref()
                .is_none_or(|w| w.batch() != batch || w.heads() != self.local_heads);
        if self.v100.is_some()
            && self.state_codec == KdaStateCodec::Leapquant
            && self.leapquant_supported(batch)
            && needs_prep
        {
            let state = self.v100_state(cache, batch, device)?;
            let _ = self.ensure_leapquant_state(cache, &state)?;
        }
        Ok(())
    }

    pub(super) fn uses_leapquant_ragged(&self, batch: usize) -> bool {
        self.v100.is_some()
            && self.state_codec == KdaStateCodec::Leapquant
            && self.leapquant_supported(batch)
    }

    pub(crate) fn ragged_leapquant_row(
        &self,
        cache: &mut Glm5NextKdaCache,
        device: &candle_core::Device,
    ) -> Result<RaggedLeapQuantKdaRow> {
        if self.v100.is_none() {
            candle_core::bail!("GLM5 KDA leapquant ragged decode needs the V100 kernels");
        }
        let state = self.v100_state(cache, 1, device)?;
        let win = self.ensure_leapquant_state(cache, &state)?;
        win.ragged_row(&state)
    }

    pub(crate) fn forward_ragged_leapquant_partial(
        &self,
        x: &Tensor,
        table: &Tensor,
        byte_offset: usize,
    ) -> Result<Tensor> {
        let kernels = self.v100.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(
                "GLM5 KDA leapquant ragged decode needs the V100 kernels".into(),
            )
        })?;
        let (b, s, _) = x.dims3()?;
        if s != 1 || x.dtype() != DType::F16 {
            candle_core::bail!(
                "GLM5 KDA leapquant ragged decode takes f16 [B, 1, hidden], got {:?} {:?}",
                x.dtype(),
                x.dims()
            );
        }
        let width = kernels.layout().width();
        let proj = self.project(x)?.reshape((b, width))?.contiguous()?;
        let gated =
            crate::v100::glm5_kda_leapquant::decode_ragged(kernels, &proj, table, byte_offset)?;
        self.o_proj
            .forward(&gated.reshape((b, 1, self.local_conv_dim))?)
    }

    pub(crate) fn forward_ragged_leapquant(
        &self,
        x: &Tensor,
        table: &Tensor,
        byte_offset: usize,
    ) -> Result<Tensor> {
        let out = self.forward_ragged_leapquant_partial(x, table, byte_offset)?;
        self.all_reduce.sum_all_reduce(&out)
    }

    pub(crate) fn prepare_verify_graph_cache(
        &self,
        cache: &mut Glm5NextKdaCache,
        device: &candle_core::Device,
    ) -> Result<()> {
        use crate::v100::glm5_kda_verify::KdaVerifyMode;
        let default_mode =
            if self.state_codec == KdaStateCodec::Leapquant && self.leapquant_supported(1) {
                KdaVerifyMode::LeapQuant
            } else {
                KdaVerifyMode::default_for(self.step)
            };
        let mode = cache.verify_mode.unwrap_or(default_mode);
        if self.v100.is_some() && mode == KdaVerifyMode::LeapQuant && !cache.leapquant_active {
            let state = self.v100_state(cache, 1, device)?;
            let _ = self.ensure_leapquant_state(cache, &state)?;
        }
        Ok(())
    }

    pub(crate) fn ragged_row(
        &self,
        cache: &mut Glm5NextKdaCache,
        device: &candle_core::Device,
    ) -> Result<crate::v100::glm5_kda::RaggedKdaRow> {
        let kernels = self.v100.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("GLM5 KDA ragged decode needs the V100 kernels".into())
        })?;
        let state = self.v100_state(cache, 1, device)?;
        self.ensure_f32_state(cache, &state)?;
        kernels.ragged_row(&state)
    }

    pub(crate) fn forward_ragged(
        &self,
        x: &Tensor,
        table: &Tensor,
        byte_offset: usize,
    ) -> Result<Tensor> {
        let kernels = self.v100.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("GLM5 KDA ragged decode needs the V100 kernels".into())
        })?;
        let (b, s, _) = x.dims3()?;
        if s != 1 || x.dtype() != DType::F16 {
            candle_core::bail!(
                "GLM5 KDA ragged decode takes f16 [B, 1, hidden], got {:?} {:?}",
                x.dtype(),
                x.dims()
            );
        }
        let width = kernels.layout().width();
        let proj = self.project(x)?.reshape((b, width))?.contiguous()?;
        let gated = crate::v100::glm5_kda::decode_ragged(kernels, &proj, table, byte_offset)?;
        let out = self
            .o_proj
            .forward(&gated.reshape((b, 1, self.local_conv_dim))?)?;
        self.all_reduce.sum_all_reduce(&out)
    }

    pub(super) fn prepare_verify_buffers(
        &self,
        cache: &mut Glm5NextKdaCache,
        kernels: &crate::v100::glm5_kda::KdaKernelWeights,
        state: &crate::v100::glm5_kda::KdaState,
        device: &candle_core::Device,
    ) -> Result<crate::v100::glm5_kda_verify::KdaVerifyBuffers> {
        use crate::v100::glm5_kda_verify::{KdaVerifyBuffers, KdaVerifyMode};
        let default_mode =
            if self.state_codec == KdaStateCodec::Leapquant && self.leapquant_supported(1) {
                KdaVerifyMode::LeapQuant
            } else {
                KdaVerifyMode::default_for(self.step)
            };
        let mode = cache.verify_mode.unwrap_or(default_mode);
        if mode == KdaVerifyMode::LeapQuant {
            let win = self.ensure_leapquant_state(cache, state)?;
            let _ = cache.verify.take();
            return Ok(KdaVerifyBuffers::from_leapquant(win).with_step(self.step));
        }
        self.ensure_f32_state(cache, state)?;
        match cache.verify.take() {
            Some(v)
                if v.mode() == mode && v.heads() == self.local_heads && v.step() == self.step =>
            {
                Ok(v)
            }
            _ => Ok(KdaVerifyBuffers::new(mode, kernels, device)?.with_step(self.step)),
        }
    }

    /// [`Self::forward_verify`] without the trailing tensor-parallel reduction.
    #[cfg(feature = "v100")]
    pub fn forward_verify_partial(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextKdaCache,
    ) -> Result<Tensor> {
        use crate::v100::glm5_kda_verify as kv;
        let Some(kernels) = self.v100.as_ref().filter(|_| x.dtype() == DType::F16) else {
            candle_core::bail!("GLM5 KDA verify needs the V100 kernels and f16 input");
        };
        let (b, rows, _) = x.dims3()?;
        if b != 1 || !(1..=super::spec::MAX_VERIFY_ROWS).contains(&rows) {
            candle_core::bail!(
                "GLM5 KDA verify takes one sequence of 1..={} rows, got {:?}",
                super::spec::MAX_VERIFY_ROWS,
                x.dims()
            );
        }
        let state = self.v100_state(cache, 1, x.device())?;
        let mut bufs = self.prepare_verify_buffers(cache, kernels, &state, x.device())?;
        let width = kernels.layout().width();
        let proj = self.project(x)?.reshape((rows, width))?.contiguous()?;
        let gated = kv::verify(kernels, &proj, &state, &mut bufs);
        cache.verify = Some(bufs);
        self.o_proj
            .forward(&gated?.reshape((1, rows, self.local_conv_dim))?)
    }

    /// One sequence's `rows` consecutive tokens (`x` `[1, rows, hidden]` f16, `rows <= MAX_VERIFY_ROWS`) in one pass. The
    /// state after every row is kept until [`Glm5NextKdaCache::commit_verified`]. Rows and states equal `rows`
    /// single-token [`Self::forward`] calls, and the pass is CUDA-graph capturable.
    pub fn forward_verify(&self, x: &Tensor, cache: &mut Glm5NextKdaCache) -> Result<Tensor> {
        let out = self.forward_verify_partial(x, cache)?;
        self.all_reduce.sum_all_reduce(&out)
    }
}

impl Glm5NextKdaCache {
    /// Makes the state after the first `accepted_rows` rows (1..=rows) of the last verify pass the live state.
    pub fn commit_verified(&mut self, accepted_rows: usize) -> Result<()> {
        #[cfg(feature = "v100")]
        if let (Some(bufs), Some(state)) = (self.verify.as_ref(), self.live_state()) {
            return crate::v100::glm5_kda_verify::commit(&state, bufs, accepted_rows);
        }
        if let Some(snaps) = self.ref_verify.take() {
            let Some(snap) = accepted_rows.checked_sub(1).and_then(|i| snaps.get(i)) else {
                candle_core::bail!(
                    "GLM5 KDA commit of {accepted_rows} rows out of {}",
                    snaps.len()
                );
            };
            return self.restore_snapshot(snap);
        }
        candle_core::bail!("GLM5 KDA commit of {accepted_rows} rows without a verify pass")
    }

    /// [`Self::commit_verified`] with the count read on the device from an i32 `[1]` (fused verify mode only), so no
    /// host value is needed and the commit can be captured.
    #[cfg(feature = "v100")]
    pub fn commit_verified_device(&mut self, accepted_rows: &Tensor) -> Result<()> {
        let (Some(bufs), Some(state)) = (self.verify.as_ref(), self.live_state()) else {
            candle_core::bail!("GLM5 KDA device commit without a verify pass");
        };
        crate::v100::glm5_kda_verify::commit_device(&state, bufs, accepted_rows)
    }

    #[cfg(feature = "v100")]
    pub(crate) fn snapshot_verify_buffers(
        &self,
    ) -> Option<crate::v100::glm5_kda_verify::KdaVerifyBuffers> {
        self.verify.clone()
    }

    #[cfg(feature = "v100")]
    pub(crate) fn restore_replayed_verify(
        &mut self,
        saved: Option<&crate::v100::glm5_kda_verify::KdaVerifyBuffers>,
    ) {
        if let Some(bufs) = saved {
            self.verify = Some(bufs.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;
    use crate::models::glm5_next::Glm5NextLayerType;

    fn tiny_kda_config() -> Glm5NextConfig {
        Glm5NextConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: 16,
            num_hidden_layers: 1,
            nextn_predict_layers: 0,
            num_attention_heads: 4,
            n_shared_experts: 1,
            n_routed_experts: 8,
            routed_scaling_factor: 2.5,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            q_lora_rank: 8,
            kv_lora_rank: 8,
            qk_nope_head_dim: 8,
            qk_rope_head_dim: 0,
            v_head_dim: 8,
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 8,
            kpool_size: 4,
            linear_num_heads: 4,
            linear_head_dim: 4,
            linear_conv_kernel_dim: 4,
            kda_gate_lower_bound: -5.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 20,
            mhc_norm_eps: 1e-6,
            swiglu_limit: 10.0,
            shared_swiglu_limit: 10.0,
            max_position_embeddings: 128,
            tie_word_embeddings: false,
            layer_types: vec![Glm5NextLayerType::LinearAttention],
        }
    }

    fn tiny_kda_layer(dev: &Device) -> Result<(Glm5NextConfig, Glm5NextKda)> {
        let cfg = tiny_kda_config();
        let d_inner = cfg.kda_conv_dim();
        let h = cfg.hidden_size;
        let hd = cfg.linear_head_dim;

        let mut tensors = HashMap::new();
        tensors.insert(
            "q_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, h), dev)?,
        );
        tensors.insert(
            "k_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, h), dev)?,
        );
        tensors.insert(
            "v_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, h), dev)?,
        );
        tensors.insert(
            "o_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (h, d_inner), dev)?,
        );
        tensors.insert(
            "conv1d_q.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, 1, 4), dev)?,
        );
        tensors.insert(
            "conv1d_k.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, 1, 4), dev)?,
        );
        tensors.insert(
            "conv1d_v.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, 1, 4), dev)?,
        );
        tensors.insert(
            "f_a_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (hd, h), dev)?,
        );
        tensors.insert(
            "f_b_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, hd), dev)?,
        );
        tensors.insert(
            "dt_bias".to_string(),
            Tensor::zeros((d_inner,), DType::F32, dev)?,
        );
        tensors.insert(
            "ssm_a".to_string(),
            Tensor::from_vec(
                vec![-1.0f32; cfg.linear_num_heads],
                (cfg.linear_num_heads,),
                dev,
            )?,
        );
        tensors.insert(
            "b_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (cfg.linear_num_heads, h), dev)?,
        );
        tensors.insert(
            "g_a_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (hd, h), dev)?,
        );
        tensors.insert(
            "g_b_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (d_inner, hd), dev)?,
        );
        tensors.insert(
            "norm.weight".to_string(),
            Tensor::ones((hd,), DType::F32, dev)?,
        );

        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = Arc::new(Comm::from_device(mistralrs_quant::Id::new(), dev, 0, 1)?);
        let kda = Glm5NextKda::load(vb, &cfg, &comm)?;
        Ok((cfg, kda))
    }

    fn tensor_max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    }

    #[test]
    fn kda_prefill_matches_step_by_step_decode() -> Result<()> {
        let dev = Device::Cpu;
        let (cfg, kda) = tiny_kda_layer(&dev)?;

        let x = Tensor::randn(0f32, 0.2, (1, 5, cfg.hidden_size), &dev)?;
        let mut cache_full = Glm5NextKdaCache::default();
        let out_full = kda.forward(&x, &mut cache_full)?;

        let mut cache_step = Glm5NextKdaCache::default();
        let mut step_outs = Vec::new();
        for t in 0..5 {
            let xt = x.narrow(1, t, 1)?;
            step_outs.push(kda.forward(&xt, &mut cache_step)?);
        }
        let out_step = Tensor::cat(&step_outs, 1)?;
        let max_diff = tensor_max_diff(&out_full, &out_step)?;
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn kda_mid_chunk_checkpoint_matches_separate_passes() -> Result<()> {
        let dev = Device::Cpu;
        let (cfg, kda) = tiny_kda_layer(&dev)?;
        let total = 9usize;
        let split = 5usize;
        let x = Tensor::randn(0f32, 0.2, (1, total, cfg.hidden_size), &dev)?;

        let mut cache_sep = Glm5NextKdaCache::default();
        let out_a = kda.forward(&x.narrow(1, 0, split)?, &mut cache_sep)?;
        let snap_ref = cache_sep
            .capture_snapshot_with_codec(KdaCkptCodec::F32)?
            .expect("split snapshot");
        let out_b = kda.forward(&x.narrow(1, split, total - split)?, &mut cache_sep)?;
        let out_sep = Tensor::cat(&[out_a, out_b], 1)?;

        let mut cache_mid = Glm5NextKdaCache::default();
        cache_mid.mid_checkpoint_req = Some((split, KdaCkptCodec::F32));
        let out_mid = kda.forward(&x, &mut cache_mid)?;
        assert!(cache_mid.mid_checkpoint_req.is_none());
        let snap_mid = cache_mid.mid_checkpoint.take().expect("mid checkpoint");

        assert!(tensor_max_diff(&out_mid, &out_sep)? < 1e-5);
        assert!(tensor_max_diff(&snap_mid.conv_q, &snap_ref.conv_q)? < 1e-5);
        assert!(tensor_max_diff(&snap_mid.conv_k, &snap_ref.conv_k)? < 1e-5);
        assert!(tensor_max_diff(&snap_mid.conv_v, &snap_ref.conv_v)? < 1e-5);
        assert!(tensor_max_diff(&snap_mid.recurrent_state, &snap_ref.recurrent_state)? < 1e-5);
        assert!(
            tensor_max_diff(
                cache_mid.recurrent_state.as_ref().unwrap(),
                cache_sep.recurrent_state.as_ref().unwrap(),
            )? < 1e-5
        );
        Ok(())
    }

    #[test]
    fn kda_leapquant_supported_batches_and_head_dim() -> Result<()> {
        let dev = Device::Cpu;
        let (_, mut kda) = tiny_kda_layer(&dev)?;
        // tiny_kda_layer uses head_dim=4, so LeapQuant declines until head_dim == 128.
        assert!(!kda.leapquant_supported(1));
        assert!(!kda.leapquant_supported(8));
        kda.head_dim = LEAPQUANT_DIM;
        assert!(!kda.leapquant_supported(0));
        for b in [1usize, 2, 4, 8, LEAPQUANT_MAX_DECODE_BATCH] {
            assert!(kda.leapquant_supported(b), "batch {b} should be supported");
        }
        assert!(!kda.leapquant_supported(LEAPQUANT_MAX_DECODE_BATCH + 1));
        Ok(())
    }

    #[test]
    fn kda_ptx_prepare_block_algorithm_matches_dense_fp64() {
        const CHUNK: usize = 64;
        const HEAD_DIM: usize = 128;
        const BAND: usize = 8;
        const SOLVE: usize = 16;
        const SUB_BLOCKS: usize = CHUNK / SOLVE;
        const DIAG_REF_ROW: usize = 3;

        let tri_idx = |bi: usize, bj: usize| bi * (bi + 1) / 2 + bj;
        let off_idx = |bi: usize, bj: usize| bi * (bi - 1) / 2 + bj;
        let round_f16 = |x: f32| half::f16::from_f32(x).to_f32();

        let mut seed = 0x51a7_9021_cdef_1234u64;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        for live_len in [64usize, 37usize] {
            let mut q = vec![[0.0f32; HEAD_DIM]; CHUNK];
            let mut k = vec![[0.0f32; HEAD_DIM]; CHUNK];
            let mut g_raw = vec![[0.0f32; HEAD_DIM]; CHUNK];
            let mut beta = [0.0f32; CHUNK];
            for r in 0..live_len {
                let mut qn2 = 0.0f32;
                let mut kn2 = 0.0f32;
                for d in 0..HEAD_DIM {
                    q[r][d] = next_f32();
                    k[r][d] = next_f32();
                    qn2 += q[r][d] * q[r][d];
                    kn2 += k[r][d] * k[r][d];
                    let u = (next_f32() + 1.0) * 0.5;
                    g_raw[r][d] = -5.0 * (0.01 + 0.3 * u * u);
                }
                let qm = (qn2 + 1e-6).sqrt().recip() * (HEAD_DIM as f32).sqrt().recip();
                let km = (kn2 + 1e-6).sqrt().recip();
                for d in 0..HEAD_DIM {
                    q[r][d] = round_f16(q[r][d] * qm);
                    k[r][d] = round_f16(k[r][d] * km);
                }
                beta[r] = 0.1 + 0.8 * ((next_f32() + 1.0) * 0.5);
            }

            // Blocked 8-row-per-warp cumsum matching kda_chunk_prepare_ptx_kernel Phase 1.
            let mut g_blk = [[0.0f32; HEAD_DIM]; CHUNK / BAND];
            let mut g_ptx = vec![[0.0f32; HEAD_DIM]; CHUNK];
            for w in 0..(CHUNK / BAND) {
                for d in 0..HEAD_DIM {
                    let mut run = 0.0f32;
                    for n in 0..BAND {
                        run += g_raw[w * BAND + n][d];
                        g_ptx[w * BAND + n][d] = run;
                    }
                    g_blk[w][d] = run;
                }
            }
            let mut s_ref = [[0.0f32; HEAD_DIM]; SUB_BLOCKS - 1];
            let mut diag_sep = [[0.0f32; HEAD_DIM]; SUB_BLOCKS];
            for d in 0..HEAD_DIM {
                let mut run = 0.0f32;
                for w in 0..(CHUNK / BAND) {
                    let prefix = run;
                    for n in 0..BAND {
                        g_ptx[w * BAND + n][d] += prefix;
                    }
                    run += g_blk[w][d];
                    if w == 1 || w == 3 || w == 5 {
                        s_ref[w >> 1][d] = run;
                    }
                    if (w & 1) == 0 {
                        diag_sep[w >> 1][d] = g_ptx[w * BAND + BAND - 1][d];
                    }
                }
            }

            // Compute A (compact 10 blocks) and P using exact PTX separator + mid-band diag math.
            let mut as_tri = vec![[[0.0f32; SOLVE]; SOLVE]; SUB_BLOCKS * (SUB_BLOCKS + 1) / 2];
            let mut p_ptx = vec![[0.0f32; CHUNK]; CHUNK];

            for bj in 0..(SUB_BLOCKS - 1) {
                for bi in (bj + 1)..SUB_BLOCKS {
                    let t_id = tri_idx(bi, bj);
                    for lr in 0..SOLVE {
                        let r = bi * SOLVE + lr;
                        for lc in 0..SOLVE {
                            let c = bj * SOLVE + lc;
                            let mut a_acc = 0.0f32;
                            let mut p_acc = 0.0f32;
                            for d in 0..HEAD_DIM {
                                let rf = round_f16(k[c][d] * (s_ref[bj][d] - g_ptx[c][d]).exp());
                                let lf = round_f16(k[r][d] * (g_ptx[r][d] - s_ref[bj][d]).exp());
                                let qlf = round_f16(q[r][d] * (g_ptx[r][d] - s_ref[bj][d]).exp());
                                a_acc += lf * rf;
                                p_acc += qlf * rf;
                            }
                            as_tri[t_id][lr][lc] = beta[r] * a_acc;
                            p_ptx[r][c] = round_f16(p_acc);
                        }
                    }
                }
            }

            for b_sub in 0..SUB_BLOCKS {
                let t_id = tri_idx(b_sub, b_sub);
                for lr in 0..BAND {
                    let r = b_sub * SOLVE + BAND + lr;
                    for lc in 0..BAND {
                        let c = b_sub * SOLVE + lc;
                        let mut a_acc = 0.0f32;
                        let mut p_acc = 0.0f32;
                        for d in 0..HEAD_DIM {
                            let rf = round_f16(k[c][d] * (diag_sep[b_sub][d] - g_ptx[c][d]).exp());
                            let lf = round_f16(k[r][d] * (g_ptx[r][d] - diag_sep[b_sub][d]).exp());
                            let qlf = round_f16(q[r][d] * (g_ptx[r][d] - diag_sep[b_sub][d]).exp());
                            a_acc += lf * rf;
                            p_acc += qlf * rf;
                        }
                        as_tri[t_id][BAND + lr][lc] = beta[r] * a_acc;
                        p_ptx[r][c] = round_f16(p_acc);
                    }
                }
            }

            // Diagonal 8x8 triangles using exact mid-band ref=gr[3] and branchless decode formulas.
            for w in 0..(CHUNK / BAND) {
                let b_sub = w >> 1;
                let r_half = w & 1;
                let band_r0 = w * BAND;
                let t_id = tri_idx(b_sub, b_sub);
                for lane in 0..15usize {
                    let i0 = (lane >= 1) as usize
                        + (lane >= 3) as usize
                        + (lane >= 6) as usize
                        + (lane >= 10) as usize;
                    let j0 = lane - ((i0 * (i0 + 1)) >> 1);
                    let ia = i0 + 1;
                    let mut a_acc = 0.0f32;
                    let mut p_acc = 0.0f32;
                    for d in 0..HEAD_DIM {
                        let rf_a = k[band_r0 + j0][d]
                            * (g_ptx[band_r0 + DIAG_REF_ROW][d] - g_ptx[band_r0 + j0][d]).exp();
                        let lf_a = k[band_r0 + ia][d]
                            * (g_ptx[band_r0 + ia][d] - g_ptx[band_r0 + DIAG_REF_ROW][d]).exp();
                        a_acc += lf_a * rf_a;
                        if j0 < i0 {
                            let qlf = q[band_r0 + i0][d]
                                * (g_ptx[band_r0 + i0][d] - g_ptx[band_r0 + DIAG_REF_ROW][d]).exp();
                            p_acc += qlf * rf_a;
                        } else {
                            p_acc += q[band_r0 + i0][d] * k[band_r0 + i0][d];
                        }
                    }
                    as_tri[t_id][r_half * BAND + ia][r_half * BAND + j0] =
                        beta[band_r0 + ia] * a_acc;
                    p_ptx[band_r0 + i0][band_r0 + j0] = round_f16(p_acc);
                }
                for lane in 0..13usize {
                    let hi = (lane >= 6) as usize;
                    let ia = 6 + hi;
                    let ip = 5 + hi;
                    let j = lane - hi * 6;
                    let mut a_acc = 0.0f32;
                    let mut p_acc = 0.0f32;
                    for d in 0..HEAD_DIM {
                        let rf = k[band_r0 + j][d]
                            * (g_ptx[band_r0 + DIAG_REF_ROW][d] - g_ptx[band_r0 + j][d]).exp();
                        let lf = k[band_r0 + ia][d]
                            * (g_ptx[band_r0 + ia][d] - g_ptx[band_r0 + DIAG_REF_ROW][d]).exp();
                        a_acc += lf * rf;
                        if j < ip {
                            let qlf = q[band_r0 + ip][d]
                                * (g_ptx[band_r0 + ip][d] - g_ptx[band_r0 + DIAG_REF_ROW][d]).exp();
                            p_acc += qlf * rf;
                        } else {
                            p_acc += q[band_r0 + ip][d] * k[band_r0 + ip][d];
                        }
                    }
                    as_tri[t_id][r_half * BAND + ia][r_half * BAND + j] =
                        beta[band_r0 + ia] * a_acc;
                    p_ptx[band_r0 + ip][band_r0 + j] = round_f16(p_acc);
                }
                for j in 0..BAND {
                    let mut p_acc = 0.0f32;
                    for d in 0..HEAD_DIM {
                        if j < 7 {
                            let rf = k[band_r0 + j][d]
                                * (g_ptx[band_r0 + DIAG_REF_ROW][d] - g_ptx[band_r0 + j][d]).exp();
                            let qlf = q[band_r0 + 7][d]
                                * (g_ptx[band_r0 + 7][d] - g_ptx[band_r0 + DIAG_REF_ROW][d]).exp();
                            p_acc += qlf * rf;
                        } else {
                            p_acc += q[band_r0 + 7][d] * k[band_r0 + 7][d];
                        }
                    }
                    p_ptx[band_r0 + 7][band_r0 + j] = round_f16(p_acc);
                }
            }

            // Parallel solve_unit_lower_ptx: 8x8 diag -> Schur 16x16 -> Level 1/2/3.
            for b in 0..SUB_BLOCKS {
                let t_id = tri_idx(b, b);
                for h8 in 0..2 {
                    let o = h8 * BAND;
                    let mut inv = [[0.0f32; BAND]; BAND];
                    for j in 0..BAND {
                        for i in 0..BAND {
                            let mut acc = if j < i {
                                as_tri[t_id][o + i][o + j]
                            } else {
                                0.0
                            };
                            for m in (j + 1)..i {
                                acc = as_tri[t_id][o + i][o + m].mul_add(inv[m][j], acc);
                            }
                            inv[i][j] = if j < i {
                                -acc
                            } else if j == i {
                                1.0
                            } else {
                                0.0
                            };
                        }
                    }
                    for i in 0..BAND {
                        for j in 0..BAND {
                            as_tri[t_id][o + i][o + j] = inv[i][j];
                        }
                    }
                }
                let mut x = [[0.0f32; BAND]; BAND];
                for r in 0..BAND {
                    for c in 0..BAND {
                        let mut acc = 0.0f32;
                        for q in c..BAND {
                            acc = as_tri[t_id][BAND + r][q].mul_add(as_tri[t_id][q][c], acc);
                        }
                        x[r][c] = acc;
                    }
                }
                for r in 0..BAND {
                    for c in 0..BAND {
                        let mut y = 0.0f32;
                        for q in 0..=r {
                            y = as_tri[t_id][BAND + r][BAND + q].mul_add(x[q][c], y);
                        }
                        as_tri[t_id][BAND + r][c] = -y;
                    }
                }
            }

            let mut t_off = vec![[[0.0f32; SOLVE]; SOLVE]; SUB_BLOCKS * (SUB_BLOCKS - 1) / 2];
            for d_lvl in 1..SUB_BLOCKS {
                for bj in 0..(SUB_BLOCKS - d_lvl) {
                    let bi = bj + d_lvl;
                    let mut x = [[0.0f32; SOLVE]; SOLVE];
                    for r in 0..SOLVE {
                        for c in 0..SOLVE {
                            let mut acc = 0.0f32;
                            for q in c..SOLVE {
                                acc = as_tri[tri_idx(bi, bj)][r][q]
                                    .mul_add(as_tri[tri_idx(bj, bj)][q][c], acc);
                            }
                            for mb in (bj + 1)..bi {
                                for q in 0..SOLVE {
                                    acc = as_tri[tri_idx(bi, mb)][r][q]
                                        .mul_add(t_off[off_idx(mb, bj)][q][c], acc);
                                }
                            }
                            x[r][c] = acc;
                        }
                    }
                    let o_id = off_idx(bi, bj);
                    for r in 0..SOLVE {
                        for c in 0..SOLVE {
                            let mut y = 0.0f32;
                            for q in 0..=r {
                                y = as_tri[tri_idx(bi, bi)][r][q].mul_add(x[q][c], y);
                            }
                            t_off[o_id][r][c] = -y;
                        }
                    }
                }
            }

            let mut t_ptx = vec![[0.0f32; CHUNK]; CHUNK];
            for bi in 0..SUB_BLOCKS {
                for bj in 0..=bi {
                    for r in 0..SOLVE {
                        for c in 0..SOLVE {
                            t_ptx[bi * SOLVE + r][bj * SOLVE + c] = if bi == bj {
                                if c <= r {
                                    as_tri[tri_idx(bi, bi)][r][c]
                                } else {
                                    0.0
                                }
                            } else {
                                t_off[off_idx(bi, bj)][r][c]
                            };
                        }
                    }
                }
            }

            // Direct FP64 reference for G, A, P, and T = (I + A)^-1.
            let mut g_ref = vec![[0.0f64; HEAD_DIM]; CHUNK];
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for r in 0..CHUNK {
                    acc += g_raw[r][d] as f64;
                    g_ref[r][d] = acc;
                }
            }
            let mut a_ref = vec![[0.0f64; CHUNK]; CHUNK];
            let mut p_ref = vec![[0.0f64; CHUNK]; CHUNK];
            for r in 0..CHUNK {
                for c in 0..=r {
                    let mut a_dot = 0.0f64;
                    let mut p_dot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        let decay = (g_ref[r][d] - g_ref[c][d]).exp();
                        a_dot += (k[r][d] as f64) * (k[c][d] as f64) * decay;
                        p_dot += (q[r][d] as f64) * (k[c][d] as f64) * decay;
                    }
                    if c < r {
                        a_ref[r][c] = (beta[r] as f64) * a_dot;
                    }
                    p_ref[r][c] = p_dot;
                }
            }
            let mut t_ref = vec![[0.0f64; CHUNK]; CHUNK];
            for j in 0..CHUNK {
                t_ref[j][j] = 1.0;
                for i in (j + 1)..CHUNK {
                    let mut acc = a_ref[i][j];
                    for m in (j + 1)..i {
                        acc += a_ref[i][m] * t_ref[m][j];
                    }
                    t_ref[i][j] = -acc;
                }
            }

            let mut max_p_err = 0.0f64;
            let mut max_t_err = 0.0f64;
            for r in 0..CHUNK {
                for c in 0..CHUNK {
                    max_p_err = max_p_err.max((p_ptx[r][c] as f64 - p_ref[r][c]).abs());
                    max_t_err = max_t_err.max((t_ptx[r][c] as f64 - t_ref[r][c]).abs());
                }
            }
            assert!(
                max_p_err < 2e-3,
                "live_len={live_len} P err too high: {max_p_err}"
            );
            assert!(
                max_t_err < 2e-3,
                "live_len={live_len} T err too high: {max_t_err}"
            );
        }
    }
}

#[cfg(all(test, feature = "v100"))]
mod verify_tests {
    use candle_core::{
        cuda_backend::cudarc::driver::{
            result::{memcpy_dtod_async, memset_d8_async},
            sys::CUstreamCaptureMode,
        },
        DType, Device, Result, Tensor,
    };

    use super::{Glm5NextKda, Glm5NextKdaCache};
    use crate::{
        cuda::qwen4_exp::dev_ptr,
        models::glm5_next::{rows::KdaStep, spec::MAX_VERIFY_ROWS},
        pipeline::cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
            CudaGraphMemoryPoolGuard,
        },
        v100::{
            glm5_kda::{
                tests::{device, input, kda_layer, time_us, TP4_HEADS, TP8_HEADS},
                HEAD_DIM,
            },
            glm5_kda_verify::KdaVerifyMode,
        },
    };

    const PREFILL_TOKENS: usize = 37;
    const WARM_DECODES: usize = 3;
    const TAIL_DECODES: usize = 5;
    const LAYER_ROWS: [usize; 4] = [2, 4, 6, 8];
    const GRAPH_ROUNDS: usize = 10;
    // Max abs error over the reference's max abs, for paths whose projections are not bit-equal.
    const OUT_TOL: f32 = 5e-3;
    const STATE_TOL: f32 = 2e-3;
    const MODES: [KdaVerifyMode; 2] = [KdaVerifyMode::Sequential, KdaVerifyMode::Fused];
    const BENCH_ROWS: [usize; 3] = [4, 6, 8];
    const BENCH_ITERS: usize = 200;
    // Four times the V100's 6 MiB L2.
    const EVICT_BYTES: usize = 24 << 20;
    const STAGE0_KDA_LAYERS: usize = 18;
    const STAGE1_KDA_LAYERS: usize = 16;

    fn deep_copy(c: &Glm5NextKdaCache) -> Result<Glm5NextKdaCache> {
        let copy = |t: &Option<Tensor>| t.as_ref().map(Tensor::copy).transpose();
        Ok(Glm5NextKdaCache {
            conv_q: copy(&c.conv_q)?,
            conv_k: copy(&c.conv_k)?,
            conv_v: copy(&c.conv_v)?,
            recurrent_state: copy(&c.recurrent_state)?,
            verify: None,
            leapquant: None,
            leapquant_active: false,
            verify_mode: c.verify_mode,
            ref_verify: None,
            mid_checkpoint_req: None,
            mid_checkpoint: None,
        })
    }

    fn warm_cache(kda: &Glm5NextKda, dev: &Device) -> Result<Glm5NextKdaCache> {
        let mut c = Glm5NextKdaCache::default();
        kda.forward(&input(dev, 1, PREFILL_TOKENS)?, &mut c)?;
        for _ in 0..WARM_DECODES {
            kda.forward(&input(dev, 1, 1)?, &mut c)?;
        }
        Ok(c)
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

    fn bit_eq(a: &Tensor, b: &Tensor) -> Result<bool> {
        Ok(bits(a)? == bits(b)?)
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

    fn states(c: &Glm5NextKdaCache) -> Result<[Tensor; 4]> {
        let get = |t: &Option<Tensor>| {
            t.clone()
                .ok_or_else(|| candle_core::Error::Msg("missing KDA state".into()))
        };
        Ok([
            get(&c.conv_q)?,
            get(&c.conv_k)?,
            get(&c.conv_v)?,
            get(&c.recurrent_state)?,
        ])
    }

    // (bit-equal, worst relative error) over the four states.
    fn state_cmp(a: &Glm5NextKdaCache, b: &Glm5NextKdaCache) -> Result<(bool, f32)> {
        let (mut same, mut worst) = (true, 0f32);
        for (x, y) in states(a)?.iter().zip(states(b)?.iter()) {
            same &= bit_eq(x, y)?;
            worst = worst.max(rel_err(x, y)?);
        }
        Ok((same, worst))
    }

    #[test]
    fn glm5_kda_v100_verify_layer_vs_forward() -> Result<()> {
        let dev = device()?;
        for heads in [TP4_HEADS, TP8_HEADS] {
            // Both verify modes are bit-equal to decode only on the pinned step kernels.
            let kda = kda_layer(&dev, heads)?.with_step(KdaStep::Pinned);
            let mut warm = warm_cache(&kda, &dev)?;
            let x = input(&dev, 1, MAX_VERIFY_ROWS)?;
            let proj_all = kda.project(&x)?;
            let mut proj_same = true;
            for i in 0..MAX_VERIFY_ROWS {
                let one = kda.project(&x.narrow(1, i, 1)?)?;
                proj_same &= bit_eq(&proj_all.narrow(1, i, 1)?, &one)?;
            }
            let gated = input(&dev, 1, MAX_VERIFY_ROWS)?
                .narrow(2, 0, heads * HEAD_DIM)?
                .contiguous()?;
            let o_all = kda.o_proj().forward(&gated)?;
            let mut o_same = true;
            for i in 0..MAX_VERIFY_ROWS {
                let one = kda
                    .o_proj()
                    .forward(&gated.narrow(1, i, 1)?.contiguous()?)?;
                o_same &= bit_eq(&o_all.narrow(1, i, 1)?, &one)?;
            }
            println!("layer heads={heads}: in-proj rows bit-equal to M=1: {proj_same}, o_proj rows bit-equal: {o_same}");
            for mode in MODES {
                warm.set_verify_mode(mode);
                for r in LAYER_ROWS {
                    let x = input(&dev, 1, r)?;
                    let tail = input(&dev, 1, TAIL_DECODES)?;
                    let mut seq = deep_copy(&warm)?;
                    let mut seq_outs = Vec::with_capacity(r);
                    let mut after = Vec::with_capacity(r);
                    for i in 0..r {
                        seq_outs.push(kda.forward(&x.narrow(1, i, 1)?, &mut seq)?);
                        after.push(deep_copy(&seq)?);
                    }
                    let seq_out = Tensor::cat(&seq_outs, 1)?;
                    let (mut all_same, mut worst) = (true, 0f32);
                    for n in 1..=r {
                        let mut c = deep_copy(&warm)?;
                        let out = kda.forward_verify(&x, &mut c)?;
                        all_same &= bit_eq(&out, &seq_out)?;
                        worst = worst.max(rel_err(&out, &seq_out)?);
                        c.commit_verified(n)?;
                        let (s_same, s_rel) = state_cmp(&c, &after[n - 1])?;
                        all_same &= s_same;
                        assert!(
                            s_rel < STATE_TOL,
                            "heads={heads} {mode:?} R={r} n={n}: state rel {s_rel}"
                        );
                        let mut cont = deep_copy(&after[n - 1])?;
                        for i in 0..TAIL_DECODES {
                            let xt = tail.narrow(1, i, 1)?;
                            let a = kda.forward(&xt, &mut c)?;
                            let b = kda.forward(&xt, &mut cont)?;
                            all_same &= bit_eq(&a, &b)?;
                            worst = worst.max(rel_err(&a, &b)?);
                        }
                        let (s_same, s_rel) = state_cmp(&c, &cont)?;
                        all_same &= s_same;
                        assert!(s_rel < STATE_TOL);
                    }
                    println!("layer verify heads={heads} {mode:?} R={r}: bit-equal to {r} x forward (all n, {TAIL_DECODES} tail steps): {all_same}, worst out rel {worst:.3e}");
                    assert!(worst < OUT_TOL);
                    if proj_same && o_same {
                        assert!(all_same, "row-invariant projections but the layer differs");
                    }
                }
            }
        }
        Ok(())
    }

    struct Graph {
        handle: CudaGraphHandle,
        _pool: CudaGraphMemoryPoolGuard,
    }

    fn capture<T>(dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<(Graph, T)> {
        let stream = dev.as_cuda_device()?.cuda_stream();
        dev.synchronize()?;
        let pool = prepare_cuda_graph_memory_pool(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let out = f();
        let handle = if out.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let out = out?;
        let handle = handle?
            .ok_or_else(|| candle_core::Error::Msg("the capture produced no graph".into()))?;
        handle.upload()?;
        Ok((
            Graph {
                handle,
                _pool: pool,
            },
            out,
        ))
    }

    fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
        let stream = dst.device().as_cuda_device()?.cuda_stream();
        let bytes = src.elem_count() * src.dtype().size_in_bytes();
        // Safety: both contiguous buffers of `bytes` outlive this stream-ordered copy.
        unsafe { memcpy_dtod_async(dev_ptr(dst)?, dev_ptr(src)?, bytes, stream.cu_stream()) }
            .map_err(candle_core::Error::wrap)
    }

    #[test]
    fn glm5_kda_v100_verify_layer_graph_replay() -> Result<()> {
        let dev = device()?;
        let mut pick: u64 = 0x9e37_79b9;
        for heads in [TP4_HEADS, TP8_HEADS] {
            let kda = kda_layer(&dev, heads)?;
            let mut warm = warm_cache(&kda, &dev)?;
            for mode in MODES {
                warm.set_verify_mode(mode);
                for r in [3usize, MAX_VERIFY_ROWS] {
                    let mut graph_cache = deep_copy(&warm)?;
                    let mut eager_cache = deep_copy(&warm)?;
                    let x_buf = input(&dev, 1, r)?;
                    for c in [&mut graph_cache, &mut eager_cache] {
                        kda.forward_verify(&x_buf, c)?;
                        c.commit_verified(r)?;
                    }
                    let (graph, graph_out) =
                        capture(&dev, || kda.forward_verify(&x_buf, &mut graph_cache))?;
                    for round in 0..GRAPH_ROUNDS {
                        let fresh = input(&dev, 1, r)?;
                        overwrite(&x_buf, &fresh)?;
                        graph.handle.launch()?;
                        let eager = kda.forward_verify(&fresh, &mut eager_cache)?;
                        let what = format!("heads={heads} {mode:?} R={r} round {round}");
                        assert!(bit_eq(&graph_out, &eager)?, "{what}: outputs differ");
                        pick = pick.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let n = 1 + (pick >> 33) as usize % r;
                        graph_cache.commit_verified(n)?;
                        eager_cache.commit_verified(n)?;
                        assert!(
                            state_cmp(&graph_cache, &eager_cache)?.0,
                            "{what}: states differ"
                        );
                    }
                    println!("layer graph heads={heads} {mode:?} R={r}: {GRAPH_ROUNDS} replays + commits bit-equal to eager");
                }
            }
        }
        Ok(())
    }

    // Mean replay time of a graph of `f`; cold runs an L2-evicting memset first and subtract its own graph's time.
    fn graph_us(dev: &Device, cold: bool, f: impl FnOnce() -> Result<()>) -> Result<f64> {
        let evict = Tensor::zeros(EVICT_BYTES, DType::U8, dev)?;
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
        let flush = || -> Result<()> {
            // Safety: `evict` holds EVICT_BYTES and outlives the graphs.
            unsafe { memset_d8_async(dev_ptr(&evict)?, 0, EVICT_BYTES, stream) }
                .map_err(candle_core::Error::wrap)
        };
        let (g, ()) = capture(dev, || {
            if cold {
                flush()?;
            }
            f()
        })?;
        let t = time_us(dev, BENCH_ITERS, || g.handle.launch())?;
        if !cold {
            return Ok(t);
        }
        let (e, ()) = capture(dev, flush)?;
        Ok(t - time_us(dev, BENCH_ITERS, || e.handle.launch())?)
    }

    #[test]
    fn glm5_kda_v100_mid_chunk_checkpoint_matches_separate_passes() -> Result<()> {
        let dev = device()?;
        let kda = kda_layer(&dev, TP4_HEADS)?;
        let span = super::PREFILL_SPAN_TOKENS;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()
        };
        for (total, split) in [(37usize, 16usize), (span + 24, span)] {
            let x = input(&dev, 1, total)?;
            let mut cache_sep = Glm5NextKdaCache::default();
            let out_a = kda.forward(&x.narrow(1, 0, split)?.contiguous()?, &mut cache_sep)?;
            let snap_ref = cache_sep
                .capture_snapshot_with_codec(super::KdaCkptCodec::F32)?
                .expect("ref snapshot");
            let out_b = kda.forward(
                &x.narrow(1, split, total - split)?.contiguous()?,
                &mut cache_sep,
            )?;
            let out_sep = Tensor::cat(&[out_a, out_b], 1)?;

            let mut cache_mid = Glm5NextKdaCache::default();
            cache_mid.mid_checkpoint_req = Some((split, super::KdaCkptCodec::F32));
            let out_mid = kda.forward(&x, &mut cache_mid)?;
            assert!(cache_mid.mid_checkpoint_req.is_none());
            let snap_mid = cache_mid.mid_checkpoint.take().expect("mid snapshot");

            assert!(max_abs(&out_mid, &out_sep)? < OUT_TOL);
            assert!(max_abs(&snap_mid.conv_q, &snap_ref.conv_q)? < STATE_TOL);
            assert!(max_abs(&snap_mid.conv_k, &snap_ref.conv_k)? < STATE_TOL);
            assert!(max_abs(&snap_mid.conv_v, &snap_ref.conv_v)? < STATE_TOL);
            assert!(max_abs(&snap_mid.recurrent_state, &snap_ref.recurrent_state)? < STATE_TOL);
            assert!(
                max_abs(
                    cache_mid.recurrent_state.as_ref().unwrap(),
                    cache_sep.recurrent_state.as_ref().unwrap(),
                )? < STATE_TOL
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn glm5_kda_v100_verify_bench() -> Result<()> {
        let dev = device()?;
        for (heads, step) in [
            (TP4_HEADS, KdaStep::Legacy),
            (TP4_HEADS, KdaStep::Pinned),
            (TP8_HEADS, KdaStep::Legacy),
            (TP8_HEADS, KdaStep::Pinned),
        ] {
            let kda = kda_layer(&dev, heads)?.with_step(step);
            let mut warm = warm_cache(&kda, &dev)?;
            for cold in [false, true] {
                let tag = if cold { "cold" } else { "hot" };
                let x1 = input(&dev, 1, 1)?;
                let mut c1 = deep_copy(&warm)?;
                let one = graph_us(&dev, cold, || kda.forward(&x1, &mut c1).map(|_| ()))?;
                let kernels = kda.v100.as_ref().expect("v100 kernels");
                let p1 = kda
                    .project(&x1)?
                    .reshape((1, kernels.layout().width()))?
                    .contiguous()?;
                let s1 = kda.v100_state(&mut c1, 1, &dev)?;
                let dec = graph_us(&dev, cold, || {
                    match step {
                        KdaStep::Legacy => crate::v100::glm5_kda::decode(kernels, &p1, &s1),
                        KdaStep::Pinned => crate::v100::glm5_verify_rows::step(kernels, &p1, &s1),
                    }
                    .map(|_| ())
                })?;
                println!(
                    "bench heads={heads} step={step} {tag}: forward M=1 {one:.1} us, decode kernel {dec:.1} us"
                );
                for mode in MODES {
                    warm.set_verify_mode(mode);
                    for r in BENCH_ROWS {
                        let x = input(&dev, 1, r)?;
                        let mut c = deep_copy(&warm)?;
                        kda.forward_verify(&x, &mut c)?;
                        c.commit_verified(r)?;
                        let layer =
                            graph_us(&dev, cold, || kda.forward_verify(&x, &mut c).map(|_| ()))?;
                        let kernels = kda.v100.as_ref().expect("v100 kernels");
                        let proj = kda
                            .project(&x)?
                            .reshape((r, kernels.layout().width()))?
                            .contiguous()?;
                        let state = kda.v100_state(&mut c, 1, &dev)?;
                        let mut bufs = c.verify.clone().expect("verify buffers");
                        let kernel = graph_us(&dev, cold, || {
                            crate::v100::glm5_kda_verify::verify(kernels, &proj, &state, &mut bufs)
                                .map(|_| ())
                        })?;
                        let n = r / 2;
                        let commit = graph_us(&dev, cold, || c.commit_verified(n))?;
                        // A sequential commit of every row has nothing to restore.
                        let commit_all = match mode {
                            KdaVerifyMode::Sequential => 0.0,
                            KdaVerifyMode::Fused | KdaVerifyMode::LeapQuant => {
                                graph_us(&dev, cold, || c.commit_verified(r))?
                            }
                        };
                        let bytes = bufs.device_bytes();
                        println!(
                            "bench heads={heads} step={step} {tag} {mode:?} R={r}: layer verify {layer:.1} us vs {r} x forward {:.1} us ({:.2}x); kernel {kernel:.1} us vs {r} x decode {:.1} us; commit n={n} {commit:.1} us, n={r} {commit_all:.1} us; buffers {:.2} MiB/layer, {:.1} MiB stage 0 ({STAGE0_KDA_LAYERS}), {:.1} MiB stage 1 ({STAGE1_KDA_LAYERS})",
                            r as f64 * one,
                            r as f64 * one / layer,
                            r as f64 * dec,
                            bytes as f64 / (1 << 20) as f64,
                            (bytes * STAGE0_KDA_LAYERS) as f64 / (1 << 20) as f64,
                            (bytes * STAGE1_KDA_LAYERS) as f64 / (1 << 20) as f64,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod island_rs_host_tests {
    use super::*;
    use crate::models::glm5_next::model::compute_row_range;

    #[test]
    fn island_rs_layout_matches_mhc_shard_only_on_exact_world4_divisible_spans() {
        for rows in [256usize, 512, 2048, 4096, 8192] {
            for rank in 0..4 {
                let range = compute_row_range(rows, rank, 4).expect("valid world=4 range");
                assert!(island_rs_matches_range(4, rank, 1, rows, range));
                assert!(!island_rs_matches_range(8, rank, 1, rows, range));
                assert!(!island_rs_matches_range(4, (rank + 1) % 4, 1, rows, range));
            }
        }
        // Non-divisible row counts pad rank 3 in MhcIslandShard, so direct RS must decline.
        let uneven = compute_row_range(8191, 0, 4).expect("valid uneven range");
        assert!(!island_rs_matches_range(4, 0, 1, 8191, uneven));
        let over_span = compute_row_range(16_384, 0, 4).expect("valid multi-span range");
        assert!(!island_rs_matches_range(4, 0, 1, 16_384, over_span));
    }
}
