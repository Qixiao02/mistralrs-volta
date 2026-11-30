//! One decoder block: Engram (some layers), the attention sublayer and the MoE sublayer, each wrapped
//! in hyper-connections.

use std::sync::Arc;

use candle_core::{Result, Tensor};
#[cfg(all(feature = "v100", feature = "nccl"))]
use mistralrs_quant::distributed::SumReduceScatter;
use mistralrs_quant::{distributed::AllGather, Comm, SumAllReduce};

use super::{
    attn::Attention,
    config::LayerPlan,
    engram::EngramGate,
    hc::{hc_mixes, hc_post, hc_pre, HcParams, HcSettings},
    hc_fast::BlockFast,
    moe::Moe,
    ops::rms_norm,
    sequence_parallel::RowPlan,
    state::{Frame, SeqState},
};

#[cfg(all(feature = "v100", feature = "nccl"))]
const ORDERED_ATTENTION_ENV: &str = "MISTRALRS_V100_DSV41_ORDERED_SP_ATTENTION";
#[cfg(all(feature = "v100", feature = "nccl"))]
const F16_PREFILL_P2P_MIN_BYTES: usize = 64 * 1024;
#[cfg(all(feature = "v100", feature = "nccl"))]
const F16_ALIGN_BYTES: u64 = 16;

/// Sums f32 partials over the tensor-parallel group (and intra-island group under Hierarchical-TP8).
pub struct Reducer {
    comm: Arc<Comm>,
    all_reduce: SumAllReduce,
    island_comm: Option<Arc<Comm>>,
    island_reduce: Option<SumAllReduce>,
    world: usize,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    comm_overlap: Option<Arc<crate::v100::dsv41_mhc::Dsv41CommOverlap>>,
    #[cfg(feature = "v100")]
    row_gather: AllGather,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    row_scatter: SumReduceScatter,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    ordered_attention: Option<Arc<Comm>>,
}

impl Reducer {
    pub fn new(comm: &Arc<Comm>) -> Self {
        Self {
            comm: Arc::clone(comm),
            all_reduce: SumAllReduce::new(comm),
            island_comm: None,
            island_reduce: None,
            world: comm.world_size(),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_overlap: None,
            #[cfg(feature = "v100")]
            row_gather: AllGather::new(comm, 0),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            row_scatter: SumReduceScatter::new(comm),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            ordered_attention: (std::env::var(ORDERED_ATTENTION_ENV).as_deref() == Ok("1"))
                .then(|| comm.clone()),
        }
    }

    pub fn new_hierarchical(
        comm: &Arc<Comm>,
        device: &candle_core::Device,
        hidden_size: usize,
    ) -> Result<Self> {
        let island_comm = comm.split_island(device)?;
        let island_reduce = island_comm.as_ref().map(SumAllReduce::new);
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let comm_overlap =
            crate::v100::dsv41_mhc::Dsv41CommOverlap::try_new(comm, device, hidden_size)?;
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        let _ = hidden_size;
        Ok(Self {
            comm: Arc::clone(comm),
            all_reduce: SumAllReduce::new(comm),
            island_comm,
            island_reduce,
            world: comm.world_size(),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            comm_overlap,
            #[cfg(feature = "v100")]
            row_gather: AllGather::new(comm, 0),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            row_scatter: SumReduceScatter::new(comm),
            #[cfg(all(feature = "v100", feature = "nccl"))]
            ordered_attention: (std::env::var(ORDERED_ATTENTION_ENV).as_deref() == Ok("1"))
                .then(|| comm.clone()),
        })
    }

    pub fn sum(&self, x: &Tensor) -> Result<Tensor> {
        if self.world == 1 {
            return Ok(x.clone());
        }
        self.all_reduce.sum_all_reduce(&x.contiguous()?)
    }

    /// Sums partials strictly within the 4-GPU NVLink2 island when Hierarchical-TP8 is active.
    pub fn sum_island(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(reduce) = &self.island_reduce {
            return reduce.sum_all_reduce(&x.contiguous()?);
        }
        self.sum(x)
    }

    /// Prefill MoE reduction using 2-band (`2 x 2560`) DualIslandStreamComm overlap when eligible.
    pub fn sum_moe_prefill(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let Some(overlap) = &self.comm_overlap {
            let x_c = x.contiguous()?;
            if let Some(reduced) = overlap.all_reduce_f32(&x_c)? {
                return Ok(reduced);
            }
        }
        self.sum(x)
    }

    /// Sums prefill F16 partials within the 4-GPU NVLink2 island over existing `LargePeerBuffer` when eligible.
    pub(crate) fn sum_island_f16_prefill(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let Some(overlap) = &self.comm_overlap {
            if x.dtype() == candle_core::DType::F16 && x.device().is_cuda() {
                let mut x_c = x.contiguous()?;
                let mut in_ptr = crate::cuda::qwen4_exp::dev_ptr(&x_c)?;
                if !in_ptr.is_multiple_of(F16_ALIGN_BYTES) {
                    x_c = x_c.copy()?;
                    in_ptr = crate::cuda::qwen4_exp::dev_ptr(&x_c)?;
                }
                let bytes = x_c.elem_count() * candle_core::DType::F16.size_in_bytes();
                if bytes >= F16_PREFILL_P2P_MIN_BYTES {
                    let cuda_stream = x_c.device().as_cuda_device()?.cuda_stream();
                    cuda_stream
                        .context()
                        .bind_to_thread()
                        .map_err(candle_core::Error::wrap)?;
                    // Safety: p2p_all_reduce_f16_raw writes every output element when it returns true.
                    let out = unsafe {
                        Tensor::empty(x_c.shape(), candle_core::DType::F16, x_c.device())?
                    };
                    let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&out)?;
                    let launched = unsafe {
                        overlap.stream_comm().p2p_all_reduce_f16_raw(
                            in_ptr,
                            out_ptr,
                            bytes,
                            cuda_stream.cu_stream(),
                        )?
                    };
                    if launched {
                        return Ok(out);
                    }
                }
            }
        }
        self.sum_island(x)
    }

    pub fn is_hierarchical(&self) -> bool {
        self.island_comm.is_some()
    }

    pub fn comm(&self) -> &Arc<Comm> {
        &self.comm
    }

    pub fn island_comm(&self) -> Option<&Arc<Comm>> {
        self.island_comm.as_ref()
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub fn comm_overlap(&self) -> Option<&Arc<crate::v100::dsv41_mhc::Dsv41CommOverlap>> {
        self.comm_overlap.as_ref()
    }

    pub(crate) fn has_comm_overlap(&self) -> bool {
        #[cfg(all(feature = "v100", feature = "nccl"))]
        {
            self.comm_overlap.is_some()
        }
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        {
            false
        }
    }

    #[cfg(feature = "v100")]
    pub fn island_gather_peers(&self) -> Option<mistralrs_quant::V100GatherPeers> {
        self.comm.v100_island_gather_peers()
    }

    pub fn world(&self) -> usize {
        self.world
    }

    #[cfg(feature = "v100")]
    pub(crate) fn gather_rows(&self, local: &Tensor, plan: &RowPlan) -> Result<Tensor> {
        let packet = plan.pad_local(local)?;
        plan.trim_gathered(&self.row_gather.all_gather(&packet)?)
    }

    #[cfg(feature = "v100")]
    pub(crate) fn gather_rows_pair(
        &self,
        a: &Tensor,
        b: &Tensor,
        plan: &RowPlan,
    ) -> Result<(Tensor, Tensor)> {
        let pa = plan.pad_local(a)?;
        let pb = plan.pad_local(b)?;
        let (ga, gb) = self.row_gather.all_gather_dim0_pair(&pa, &pb)?;
        Ok((plan.trim_gathered(&ga)?, plan.trim_gathered(&gb)?))
    }

    #[cfg(feature = "v100")]
    pub(crate) fn gather_rows_triple(
        &self,
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
        plan: &RowPlan,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let pa = plan.pad_local(a)?;
        let pb = plan.pad_local(b)?;
        let pc = plan.pad_local(c)?;
        let (ga, gb, gc) = self.row_gather.all_gather_dim0_triple(&pa, &pb, &pc)?;
        Ok((
            plan.trim_gathered(&ga)?,
            plan.trim_gathered(&gb)?,
            plan.trim_gathered(&gc)?,
        ))
    }

    #[cfg(feature = "v100")]
    pub(crate) fn scatter_attention_rows(&self, full: &Tensor, plan: &RowPlan) -> Result<Tensor> {
        #[cfg(feature = "nccl")]
        if let Some(comm) = &self.ordered_attention {
            return super::ordered_attention::scatter(comm, full, plan);
        }
        self.scatter_rows(full, plan)
    }

    #[cfg(feature = "v100")]
    pub(crate) fn scatter_rows(&self, full: &Tensor, plan: &RowPlan) -> Result<Tensor> {
        #[cfg(feature = "nccl")]
        {
            if full.dtype() != candle_core::DType::F32 {
                candle_core::bail!("sequence-parallel partial sums must be f32");
            }
            let packet = self.row_scatter.reduce_scatter(&plan.pad_global(full)?)?;
            plan.trim_packet(&packet)
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (full, plan);
            candle_core::bail!("sequence-parallel reduce-scatter requires NCCL")
        }
    }

    #[cfg(feature = "v100")]
    pub(crate) fn gather_tail(&self, local: &Tensor, plan: &RowPlan) -> Result<Tensor> {
        let last = local
            .narrow(0, plan.local_rows - 1, 1)?
            .force_contiguous()?;
        self.row_gather
            .all_gather(&last)?
            .narrow(0, plan.tail_rank(), 1)
    }
}

/// Receives named intermediate tensors of a block (the golden files use the same names).
pub type Probe<'a> = &'a mut dyn FnMut(&str, &Tensor) -> Result<()>;

/// The residual streams and the input mix the next sublayer consumes.
#[derive(Clone)]
pub struct Stream {
    /// `[T, streams, hidden]` f32.
    pub h: Tensor,
    /// `[T, streams]` f32.
    pub pre_mix: Tensor,
}

pub struct EngramLayer {
    pub gate: EngramGate,
    /// Gathers the projection rows other ranks computed; none without tensor parallelism.
    pub gather: Option<AllGather>,
}

/// Table rows of one Engram layer for the chunk: `[T, cols * row_width]` f32.
pub struct EngramInput {
    pub rows: Tensor,
    pub live: Option<Tensor>,
}

impl EngramLayer {
    pub fn forward(&self, h: &Tensor, input: &EngramInput) -> Result<Tensor> {
        let local = self.gate.project(&input.rows)?;
        let kv = match &self.gather {
            Some(gather) => gather.all_gather(&local.contiguous()?)?,
            None => local,
        };
        self.gate.apply(h, &kv, input.live.as_ref())
    }

    pub(crate) fn forward_rows(
        &self,
        h: &Tensor,
        input: &EngramInput,
        plan: &RowPlan,
    ) -> Result<Tensor> {
        let local = self.gate.project(&input.rows)?;
        let kv = match &self.gather {
            Some(gather) => {
                let packet = if plan.transport_rows == plan.rows && plan.start == plan.origin {
                    local
                } else {
                    plan.pad_global(&local)?
                };
                gather.all_gather_local_rows(&packet, plan.packet_offset, plan.local_rows)?
            }
            None => plan.local(&local)?,
        };
        let live = input
            .live
            .as_ref()
            .map(|live| plan.local(live))
            .transpose()?;
        self.gate.apply(h, &kv, live.as_ref())
    }
}

pub struct Block {
    pub plan: LayerPlan,
    pub attn: Attention,
    pub moe: Moe,
    pub attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub hc_attn: HcParams,
    pub hc_ffn: HcParams,
    pub engram: Option<EngramLayer>,
    pub hc: HcSettings,
    pub eps: f64,
    pub reduce: Arc<Reducer>,
    /// Set by `into_fast`; the fused chain then runs through `forward_fast`.
    pub fast: Option<BlockFast>,
}

impl Block {
    /// The attention input this block derives from a stream: collapse, then the attention norm.
    pub fn attn_input(&self, stream: &Stream) -> Result<Tensor> {
        rms_norm(
            &hc_pre(&stream.h, &stream.pre_mix)?,
            &self.attn_norm,
            self.eps,
        )
    }

    pub fn forward(
        &self,
        stream: Stream,
        start: usize,
        engram: Option<&EngramInput>,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<Stream> {
        self.forward_probed(stream, start, engram, frame, state, &mut |_, _| Ok(()))
    }

    pub fn forward_probed(
        &self,
        stream: Stream,
        start: usize,
        engram: Option<&EngramInput>,
        frame: &mut Frame,
        state: &mut SeqState,
        probe: Probe,
    ) -> Result<Stream> {
        let Stream { mut h, pre_mix } = stream;
        if let (Some(layer), Some(input)) = (&self.engram, engram) {
            h = layer.forward(&h, input)?;
            probe("h_engram", &h)?;
        }
        let attn = hc_mixes(&h, &self.hc_attn, self.hc)?;
        probe("attn_pre", &attn.pre)?;
        probe("attn_post", &attn.post)?;
        probe("attn_comb", &attn.comb)?;
        let x = rms_norm(&hc_pre(&h, &pre_mix)?, &self.attn_norm, self.eps)?;
        probe("attn_in", &x)?;
        let out = self.attn.forward(&x, start, frame, state)?;
        if let Some(topk) = self
            .plan
            .topk_source
            .and_then(|layer| frame.topk.get(&layer))
            .filter(|topk| topk.width > 0)
        {
            probe("topk", &topk.to_tensor()?)?;
        }
        let out = self.reduce.sum_island(&out)?;
        probe("attn_out", &out)?;
        let h = hc_post(&out, &h, &attn.post, &attn.comb)?;
        probe("h_mid", &h)?;

        let ffn = hc_mixes(&h, &self.hc_ffn, self.hc)?;
        probe("ffn_pre", &ffn.pre)?;
        probe("ffn_post", &ffn.post)?;
        probe("ffn_comb", &ffn.comb)?;
        let x = rms_norm(&hc_pre(&h, &attn.pre)?, &self.ffn_norm, self.eps)?;
        probe("ffn_in", &x)?;
        let out = self.moe.forward_probed_at(&x, start, probe)?;
        let out = self.reduce.sum(&out)?;
        probe("moe_out", &out)?;
        let h = hc_post(&out, &h, &ffn.post, &ffn.comb)?;
        probe("h_out", &h)?;
        probe("pre_out", &ffn.pre)?;
        Ok(Stream {
            h,
            pre_mix: ffn.pre,
        })
    }
}
