use std::{path::Path, sync::Arc};

use candle_core::{safetensors::MmapedSafetensors, DType, Device, Result, Tensor};
use mistralrs_quant::{distributed::SumAllReduce, Comm};

use super::{
    config::{CONV_TAPS, HEADS, HEAD_DIM, INTERMEDIATE, KV_HEADS, LAYERS, SELECTOR_RANK, VOCAB},
    gemm::{GemmIn, Linear},
    DrafterPrecision, HIDDEN, TAP_WIDTH,
};

const WEIGHTS_FILE: &str = "model.safetensors";
const ENV_DRAFTER_TP: &str = "MISTRALRS_DRAFTER_TP";
#[cfg(feature = "v100")]
const ENV_DRAFTER_W8: &str = "MISTRALRS_DRAFTER_W8";
const W8_GROUP_ALIGN: usize = 64;
pub(super) const Q_WIDTH: usize = HEADS * HEAD_DIM;
pub(super) const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
// side (pre, post) x tap x group of 16 channels
pub(super) const CONV_COEFFS: usize = 2 * CONV_TAPS * (HIDDEN / super::config::CONV_GROUP);

fn env_enabled(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::models::glm5_next) struct DrafterTp {
    pub rank: usize,
    pub world: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub inter: usize,
    pub tap_width: usize,
}

impl DrafterTp {
    pub const fn replicated() -> Self {
        Self {
            rank: 0,
            world: 1,
            q_heads: HEADS,
            kv_heads: KV_HEADS,
            q_width: Q_WIDTH,
            kv_width: KV_WIDTH,
            inter: INTERMEDIATE,
            tap_width: TAP_WIDTH,
        }
    }

    pub const fn can_shard(world: usize) -> bool {
        world > 1
            && KV_HEADS.is_multiple_of(world)
            && TAP_WIDTH.is_multiple_of(world)
            && INTERMEDIATE.is_multiple_of(world)
            && (TAP_WIDTH / world).is_multiple_of(W8_GROUP_ALIGN)
            && (INTERMEDIATE / world).is_multiple_of(W8_GROUP_ALIGN)
    }

    pub fn shard(rank: usize, world: usize) -> Result<Self> {
        if world == 1 && rank == 0 {
            return Ok(Self::replicated());
        }
        if rank >= world || !Self::can_shard(world) {
            candle_core::bail!("invalid drafter TP geometry rank={rank} world={world}");
        }
        let q_heads = HEADS / world;
        let kv_heads = KV_HEADS / world;
        Ok(Self {
            rank,
            world,
            q_heads,
            kv_heads,
            q_width: q_heads * HEAD_DIM,
            kv_width: kv_heads * HEAD_DIM,
            inter: INTERMEDIATE / world,
            tap_width: TAP_WIDTH / world,
        })
    }

    pub fn from_comm(comm: Option<&Arc<Comm>>) -> (Self, Option<SumAllReduce>) {
        if let Some(comm) = comm {
            let world = comm.world_size();
            if Self::can_shard(world) && env_enabled(ENV_DRAFTER_TP) {
                let tp = Self::shard(comm.rank(), world).expect("checked can_shard");
                return (tp, Some(SumAllReduce::new(comm)));
            }
        }
        (Self::replicated(), None)
    }
}

pub(in crate::models::glm5_next) struct DrafterLinear {
    dense: Option<Linear>,
    shared_dense: bool,
    #[cfg(feature = "v100")]
    w8: Option<crate::v100::glm5_drafter::DrafterW8Weight>,
}

impl DrafterLinear {
    pub fn dense_only(w: Tensor) -> Result<Self> {
        Ok(Self {
            dense: Some(Linear::new(w)?),
            shared_dense: false,
            #[cfg(feature = "v100")]
            w8: None,
        })
    }

    fn new_heavy(w: Tensor, use_w8: bool, keep_dense: bool) -> Result<Self> {
        #[cfg(feature = "v100")]
        if use_w8 {
            let w8 = crate::v100::glm5_drafter::DrafterW8Weight::quantize(&w)?;
            let dense = if keep_dense {
                Some(Linear::new(w)?)
            } else {
                None
            };
            return Ok(Self {
                dense,
                shared_dense: false,
                w8: Some(w8),
            });
        }
        let _ = (use_w8, keep_dense);
        Self::dense_only(w)
    }

    pub(super) fn shared_rows(parent: &Self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            dense: Some(parent.dense()?.rows(start, len)?),
            shared_dense: true,
            #[cfg(feature = "v100")]
            w8: None,
        })
    }

    pub(super) fn dense(&self) -> Result<&Linear> {
        self.dense
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("drafter linear holds W8 weight only".into()))
    }

    #[cfg(feature = "v100")]
    pub fn has_dense(&self) -> bool {
        self.dense.is_some()
    }

    pub(super) fn forward_dense(&self, input: &GemmIn) -> Result<Tensor> {
        self.dense()?.forward(input)
    }

    #[cfg(feature = "v100")]
    pub fn forward_dense_f16(&self, x: &Tensor) -> Result<Tensor> {
        self.dense()?.forward_f16(x)
    }

    #[cfg(feature = "v100")]
    pub fn linear_m8(
        &self,
        x: &Tensor,
        scale: f32,
        row_scale: Option<&Tensor>,
        out_dtype: DType,
    ) -> Result<Tensor> {
        if let Some(w8) = &self.w8 {
            return crate::v100::glm5_drafter::linear_m8_w8(x, w8, scale, row_scale, out_dtype);
        }
        crate::v100::glm5_drafter::linear_m8(x, self.dense()?.weight(), scale, row_scale, out_dtype)
    }

    pub fn bytes(&self) -> usize {
        let dense_bytes = if self.shared_dense {
            0
        } else {
            self.dense.as_ref().map_or(0, Linear::bytes)
        };
        #[cfg(feature = "v100")]
        let w8_bytes = self.w8.as_ref().map_or(0, |w| w.bytes());
        #[cfg(not(feature = "v100"))]
        let w8_bytes = 0;
        dense_bytes + w8_bytes
    }
}

/// A dynamic two-tap conv: per-channel base taps `[side, tap, HIDDEN]` (f32) and the coefficient projection.
pub(in crate::models::glm5_next) struct DynConv {
    pub base: Tensor,
    pub proj: DrafterLinear,
}

pub(in crate::models::glm5_next) struct DrafterLayer {
    pub input_norm: Tensor,
    pub post_norm: Tensor,
    /// q | k | v, `[q_width + 2 * kv_width, HIDDEN]`
    pub qkv: DrafterLinear,
    /// the k | v rows of `qkv`, for context rows
    pub kv: DrafterLinear,
    pub o: DrafterLinear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_conv: DynConv,
    pub mlp_conv: DynConv,
    /// gate | up, `[2 * inter, HIDDEN]`
    pub gate_up: DrafterLinear,
    pub down: DrafterLinear,
}

#[cfg(test)]
pub(super) type TestReduce = std::sync::Arc<dyn Fn(usize, &Tensor) -> Result<Tensor> + Send + Sync>;

pub(in crate::models::glm5_next) struct DrafterWeights {
    pub tp: DrafterTp,
    pub(super) all_reduce: Option<SumAllReduce>,
    #[cfg(test)]
    pub(super) test_reduce: Option<TestReduce>,
    pub(super) w8: bool,
    pub fc: DrafterLinear,
    pub hidden_norm: Tensor,
    pub norm: Tensor,
    pub layers: Vec<DrafterLayer>,
    pub hidden_projection: DrafterLinear,
    /// `[VOCAB, SELECTOR_RANK]` in the weight dtype
    pub pred_codebook: Tensor,
    pub succ_codebook: Tensor,
}

struct Reader<'a> {
    st: MmapedSafetensors,
    device: &'a Device,
    dtype: DType,
    tp: DrafterTp,
    w8: bool,
}

impl Reader<'_> {
    fn cpu_tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self.st.load(name, &Device::Cpu)?;
        if t.dims() != shape {
            candle_core::bail!(
                "drafter tensor {name} has shape {:?}, expected {shape:?}",
                t.dims()
            );
        }
        Ok(t)
    }

    fn tensor(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        // bf16 casts happen on the host: SM70 device kernels have no bf16 conversions
        self.cpu_tensor(name, shape)?
            .to_dtype(dtype)?
            .to_device(self.device)
    }

    fn weight(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor(name, shape, self.dtype)
    }

    fn sliced_weight(
        &self,
        name: &str,
        full_shape: &[usize],
        dim: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor> {
        let t = self.cpu_tensor(name, full_shape)?;
        let t = if len == full_shape[dim] {
            t
        } else {
            t.narrow(dim, start, len)?.contiguous()?
        };
        t.to_dtype(self.dtype)?.to_device(self.device)
    }

    fn small(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor(name, shape, DType::F32)
    }

    fn dense_linear(&self, name: &str, out: usize, inp: usize) -> Result<DrafterLinear> {
        DrafterLinear::dense_only(self.weight(&format!("{name}.weight"), &[out, inp])?)
    }

    fn conv(&self, prefix: &str) -> Result<DynConv> {
        Ok(DynConv {
            base: self.small(&format!("{prefix}.base_kernel"), &[2, CONV_TAPS, HIDDEN])?,
            proj: self.dense_linear(&format!("{prefix}.kernel_projection"), CONV_COEFFS, HIDDEN)?,
        })
    }

    fn layer(&self, l: usize) -> Result<DrafterLayer> {
        let tp = self.tp;
        let p = format!("layers.{l}");
        let a = format!("{p}.self_attn");
        let m = format!("{p}.mlp");
        let q = self.sliced_weight(
            &format!("{a}.q_proj.weight"),
            &[Q_WIDTH, HIDDEN],
            0,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let k = self.sliced_weight(
            &format!("{a}.k_proj.weight"),
            &[KV_WIDTH, HIDDEN],
            0,
            tp.rank * tp.kv_width,
            tp.kv_width,
        )?;
        let v = self.sliced_weight(
            &format!("{a}.v_proj.weight"),
            &[KV_WIDTH, HIDDEN],
            0,
            tp.rank * tp.kv_width,
            tp.kv_width,
        )?;
        let (qkv, kv) = if self.w8 {
            let kv_t = Tensor::cat(&[&k, &v], 0)?;
            let qkv_t = Tensor::cat(&[&q, &kv_t], 0)?;
            drop((q, k, v));
            let qkv = DrafterLinear::new_heavy(qkv_t, true, false)?;
            let kv = DrafterLinear::new_heavy(kv_t, true, true)?;
            (qkv, kv)
        } else {
            let qkv = DrafterLinear::dense_only(Tensor::cat(&[&q, &k, &v], 0)?)?;
            drop((q, k, v));
            let kv = DrafterLinear::shared_rows(&qkv, tp.q_width, 2 * tp.kv_width)?;
            (qkv, kv)
        };
        let o_t = self.sliced_weight(
            &format!("{a}.o_proj.weight"),
            &[HIDDEN, Q_WIDTH],
            1,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let gate = self.sliced_weight(
            &format!("{m}.gate_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let up = self.sliced_weight(
            &format!("{m}.up_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let gu_t = Tensor::cat(&[&gate, &up], 0)?;
        drop((gate, up));
        let down_t = self.sliced_weight(
            &format!("{m}.down_proj.weight"),
            &[HIDDEN, INTERMEDIATE],
            1,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        Ok(DrafterLayer {
            input_norm: self.small(&format!("{p}.input_layernorm.weight"), &[HIDDEN])?,
            post_norm: self.small(&format!("{p}.post_attention_layernorm.weight"), &[HIDDEN])?,
            qkv,
            kv,
            o: DrafterLinear::new_heavy(o_t, self.w8, false)?,
            q_norm: self.small(&format!("{a}.q_norm.weight"), &[HEAD_DIM])?,
            k_norm: self.small(&format!("{a}.k_norm.weight"), &[HEAD_DIM])?,
            attn_conv: self.conv(&format!("{p}.attention_conv"))?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"))?,
            gate_up: DrafterLinear::new_heavy(gu_t, self.w8, false)?,
            down: DrafterLinear::new_heavy(down_t, self.w8, false)?,
        })
    }
}

impl DrafterWeights {
    pub fn load_with_comm(
        dir: &Path,
        device: &Device,
        precision: DrafterPrecision,
        comm: Option<&Arc<Comm>>,
        w8_override: Option<bool>,
    ) -> Result<Self> {
        let (tp, all_reduce) = DrafterTp::from_comm(comm);
        #[cfg(feature = "v100")]
        let w8 = w8_override.unwrap_or_else(|| {
            precision == DrafterPrecision::F16Scaled
                && device.is_cuda()
                && env_enabled(ENV_DRAFTER_W8)
        });
        #[cfg(not(feature = "v100"))]
        let w8 = {
            let _ = w8_override;
            false
        };
        // Safety: the checkpoint is read only and not modified while mapped.
        let st = unsafe { MmapedSafetensors::new(dir.join(WEIGHTS_FILE))? };
        let r = Reader {
            st,
            device,
            dtype: precision.weight_dtype(),
            tp,
            w8,
        };
        let fc_t = r.sliced_weight(
            "fc.weight",
            &[HIDDEN, TAP_WIDTH],
            1,
            tp.rank * tp.tap_width,
            tp.tap_width,
        )?;
        let fc = DrafterLinear::new_heavy(fc_t, w8, true)?;
        let layers = (0..LAYERS)
            .map(|l| r.layer(l))
            .collect::<Result<Vec<_>>>()?;
        let sel = "candidate_selector";
        Ok(Self {
            tp,
            all_reduce,
            #[cfg(test)]
            test_reduce: None,
            w8,
            fc,
            hidden_norm: r.small("hidden_norm.weight", &[HIDDEN])?,
            norm: r.small("norm.weight", &[HIDDEN])?,
            layers,
            hidden_projection: r.dense_linear(
                &format!("{sel}.hidden_projection"),
                SELECTOR_RANK,
                HIDDEN,
            )?,
            pred_codebook: r.weight(
                &format!("{sel}.predecessor_codebook"),
                &[VOCAB, SELECTOR_RANK],
            )?,
            succ_codebook: r.weight(
                &format!("{sel}.successor_codebook"),
                &[VOCAB, SELECTOR_RANK],
            )?,
        })
    }

    pub fn is_w8(&self) -> bool {
        self.w8
    }

    pub fn has_nccl_all_reduce(&self) -> bool {
        self.all_reduce.is_some()
    }

    pub fn all_reduce(&self, xs: &Tensor) -> Result<Tensor> {
        self.all_reduce_to(xs, xs.dtype())
    }

    pub fn all_reduce_to(&self, xs: &Tensor, dtype: DType) -> Result<Tensor> {
        #[cfg(test)]
        if let Some(f) = &self.test_reduce {
            let out = f(self.tp.rank, xs)?;
            return if out.dtype() == dtype {
                Ok(out)
            } else {
                out.to_dtype(dtype)
            };
        }
        match &self.all_reduce {
            Some(ar) => ar.sum_all_reduce_to(xs, dtype),
            None if xs.dtype() == dtype => Ok(xs.clone()),
            None => xs.to_dtype(dtype),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn has_v100_push(&self) -> bool {
        self.all_reduce
            .as_ref()
            .is_some_and(SumAllReduce::has_v100_push)
    }

    pub fn bytes(&self) -> usize {
        let t = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                t(&l.input_norm)
                    + t(&l.post_norm)
                    + l.qkv.bytes()
                    + l.kv.bytes()
                    + l.o.bytes()
                    + t(&l.q_norm)
                    + t(&l.k_norm)
                    + t(&l.attn_conv.base)
                    + l.attn_conv.proj.bytes()
                    + t(&l.mlp_conv.base)
                    + l.mlp_conv.proj.bytes()
                    + l.gate_up.bytes()
                    + l.down.bytes()
            })
            .sum();
        self.fc.bytes()
            + t(&self.hidden_norm)
            + t(&self.norm)
            + layers
            + self.hidden_projection.bytes()
            + t(&self.pred_codebook)
            + t(&self.succ_codebook)
    }

    #[cfg(test)]
    pub(super) fn slice_for_tp_test(
        &self,
        rank: usize,
        world: usize,
        test_reduce: Option<TestReduce>,
    ) -> Result<Self> {
        let tp = DrafterTp::shard(rank, world)?;
        let col = |lin: &DrafterLinear, start: usize, len: usize| -> Result<DrafterLinear> {
            DrafterLinear::dense_only(lin.dense()?.weight().narrow(1, start, len)?.contiguous()?)
        };
        let row = |w: &Tensor, start: usize, len: usize| -> Result<Tensor> {
            w.narrow(0, start, len)?.contiguous()
        };
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let qw = l.qkv.dense()?.weight();
                let q = row(qw, rank * tp.q_width, tp.q_width)?;
                let k = row(qw, Q_WIDTH + rank * tp.kv_width, tp.kv_width)?;
                let v = row(qw, Q_WIDTH + KV_WIDTH + rank * tp.kv_width, tp.kv_width)?;
                let qkv = DrafterLinear::dense_only(Tensor::cat(&[&q, &k, &v], 0)?)?;
                let kv = DrafterLinear::shared_rows(&qkv, tp.q_width, 2 * tp.kv_width)?;
                let guw = l.gate_up.dense()?.weight();
                let gate = row(guw, rank * tp.inter, tp.inter)?;
                let up = row(guw, INTERMEDIATE + rank * tp.inter, tp.inter)?;
                let gate_up = DrafterLinear::dense_only(Tensor::cat(&[&gate, &up], 0)?)?;
                Ok(DrafterLayer {
                    input_norm: l.input_norm.clone(),
                    post_norm: l.post_norm.clone(),
                    qkv,
                    kv,
                    o: col(&l.o, rank * tp.q_width, tp.q_width)?,
                    q_norm: l.q_norm.clone(),
                    k_norm: l.k_norm.clone(),
                    attn_conv: DynConv {
                        base: l.attn_conv.base.clone(),
                        proj: DrafterLinear::dense_only(
                            l.attn_conv.proj.dense()?.weight().clone(),
                        )?,
                    },
                    mlp_conv: DynConv {
                        base: l.mlp_conv.base.clone(),
                        proj: DrafterLinear::dense_only(l.mlp_conv.proj.dense()?.weight().clone())?,
                    },
                    gate_up,
                    down: col(&l.down, rank * tp.inter, tp.inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tp,
            all_reduce: None,
            test_reduce,
            w8: false,
            fc: col(&self.fc, rank * tp.tap_width, tp.tap_width)?,
            hidden_norm: self.hidden_norm.clone(),
            norm: self.norm.clone(),
            layers,
            hidden_projection: DrafterLinear::dense_only(
                self.hidden_projection.dense()?.weight().clone(),
            )?,
            pred_codebook: self.pred_codebook.clone(),
            succ_codebook: self.succ_codebook.clone(),
        })
    }
}
