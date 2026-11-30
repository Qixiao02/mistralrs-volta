use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{Shard, ShardedVarBuilder};

use super::config::Glm5NextConfig;
use crate::v100::glm5_next_mhc::{
    self, hc_combine_in_place, hc_fused, hc_fused_in_place, hc_fused_supported, HcFusedCtx,
    HcFusedInPlace, HcParams, HcStep,
};

const HC_SCALE_LEN: usize = 3;
const HC_POST_MULT: f64 = 2.0;

#[derive(Debug, Clone)]
pub struct Glm5NextHcState {
    /// `[t, n]` view into `packed_state`.
    pub post: Tensor,
    /// `[t, n, n]` view into `packed_state`, `comb[i][j]` mixes stream `i` into stream `j`.
    pub comb: Tensor,
    /// f32 `[t, (2 + n) * n]`: pre | post | comb.
    pub packed_state: Tensor,
}

impl Glm5NextHcState {
    pub fn from_packed(packed_state: Tensor, n: usize) -> Result<Self> {
        let t = packed_state.dim(0)?;
        let groups = packed_state.reshape((t, 2 + n, n))?;
        Ok(Self {
            post: groups.narrow(1, 1, 1)?.squeeze(1)?,
            comb: groups.narrow(1, 2, n)?,
            packed_state,
        })
    }
}

pub struct Glm5NextBoundaryTarget<'a> {
    pub next_hc: &'a Glm5NextHc,
    pub next_norm_weight: &'a Tensor,
    pub out_dtype: DType,
}

pub struct Glm5NextHc {
    params: HcParams,
    pre_base: Tensor,
    post_base: Tensor,
    comb_base: Tensor,
    pre_scale: Tensor,
    post_scale: Tensor,
    comb_scale: Tensor,
    expansion_rate: usize,
    sinkhorn_iters: usize,
    rms_norm_eps: f64,
    hc_eps: f64,
}

fn rms_norm_ref(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let inv_rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv_rms)?
        .broadcast_mul(&weight.to_dtype(DType::F32)?)
}

impl Glm5NextHc {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig) -> Result<Self> {
        let n = cfg.mhc_expansion_rate;
        let mix_dim = cfg.mhc_state_floats();
        let flat_dim = n * cfg.hidden_size;

        let hc_fn_dtype = if vb.device().is_cuda() {
            DType::F16
        } else {
            DType::F32
        };
        let hc_fn = vb.pp("fn").get_with_hints_dtype(
            (mix_dim, flat_dim),
            "weight",
            Shard::default(),
            hc_fn_dtype,
        )?;
        let base = vb.pp("base").get_with_hints_dtype(
            (mix_dim,),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let scale = vb.pp("scale").get_with_hints_dtype(
            (HC_SCALE_LEN,),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let params = HcParams::new(hc_fn, scale, base, cfg.mhc_norm_eps, cfg.mhc_sinkhorn_iters)?
            .with_rms_eps(cfg.rms_norm_eps);

        let base = &params.base;
        let scale = &params.scale;
        Ok(Self {
            pre_base: base.narrow(0, 0, n)?.reshape((1, n))?,
            post_base: base.narrow(0, n, n)?.reshape((1, n))?,
            comb_base: base.narrow(0, 2 * n, n * n)?.reshape((1, n * n))?,
            pre_scale: scale.narrow(0, 0, 1)?.reshape((1, 1))?,
            post_scale: scale.narrow(0, 1, 1)?.reshape((1, 1))?,
            comb_scale: scale.narrow(0, 2, 1)?.reshape((1, 1))?,
            params,
            expansion_rate: n,
            sinkhorn_iters: cfg.mhc_sinkhorn_iters,
            rms_norm_eps: cfg.rms_norm_eps,
            hc_eps: cfg.mhc_norm_eps,
        })
    }

    /// Weights and eps of this boundary, for callers that drive `glm5_next_mhc::hc_boundary_into` themselves.
    pub fn params(&self) -> &HcParams {
        &self.params
    }

    /// Epsilon of the RMSNorm on the collapsed block input.
    pub fn norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }

    pub fn init_streams(x: &Tensor, expansion_rate: usize) -> Result<Tensor> {
        let (b, s, d) = x.dims3()?;
        x.to_dtype(DType::F32)?
            .unsqueeze(2)?
            .repeat((1, 1, expansion_rate, 1))?
            .reshape((b, s, expansion_rate, d))
    }

    fn sinkhorn(&self, mut comb: Tensor) -> Result<Tensor> {
        let col_sum = (comb.sum_keepdim(1)? + self.hc_eps)?;
        comb = comb.broadcast_div(&col_sum)?;
        for _ in 1..self.sinkhorn_iters {
            let row_sum = (comb.sum_keepdim(2)? + self.hc_eps)?;
            comb = comb.broadcast_div(&row_sum)?;
            let col_sum = (comb.sum_keepdim(1)? + self.hc_eps)?;
            comb = comb.broadcast_div(&col_sum)?;
        }
        Ok(comb)
    }

    pub fn pre_collapse(
        &self,
        streams: &Tensor,
        norm_weight: &Tensor,
        out_dtype: DType,
    ) -> Result<(Tensor, Glm5NextHcState)> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;

        if hc_fused_supported(streams) {
            let out = hc_fused(&HcFusedCtx {
                h: &streams.reshape((t, n, d))?,
                step: None,
                params: &self.params,
                norm_w: norm_weight,
                norm_eps: self.rms_norm_eps,
                x_dtype: out_dtype,
            })?;
            return Ok((
                out.x.reshape((b, s, d))?,
                Glm5NextHcState::from_packed(out.state, n)?,
            ));
        }

        let flat = streams.to_dtype(DType::F32)?.reshape((t, n * d))?;
        let inv_rms = (flat.sqr()?.mean_keepdim(D::Minus1)? + self.rms_norm_eps)?
            .sqrt()?
            .recip()?;
        let norm_flat = flat.broadcast_mul(&inv_rms)?;
        let mixes = norm_flat.matmul(&self.params.fn_w.to_dtype(DType::F32)?.t()?)?;

        let pre_logits = mixes
            .narrow(1, 0, n)?
            .broadcast_mul(&self.pre_scale)?
            .broadcast_add(&self.pre_base)?;
        let pre = (candle_nn::ops::sigmoid(&pre_logits)? + self.hc_eps)?;

        let post_logits = mixes
            .narrow(1, n, n)?
            .broadcast_mul(&self.post_scale)?
            .broadcast_add(&self.post_base)?;
        let post = (candle_nn::ops::sigmoid(&post_logits)? * HC_POST_MULT)?;

        let comb_logits = mixes
            .narrow(1, 2 * n, n * n)?
            .broadcast_mul(&self.comb_scale)?
            .broadcast_add(&self.comb_base)?
            .reshape((t, n, n))?;
        let comb_init = (candle_nn::ops::softmax_last_dim(&comb_logits)? + self.hc_eps)?;
        let comb = self.sinkhorn(comb_init)?;

        let h_3d = streams.to_dtype(DType::F32)?.reshape((t, n, d))?;
        let collapsed = h_3d
            .broadcast_mul(&pre.unsqueeze(2)?)?
            .sum(1)?
            .reshape((b, s, d))?;
        let normed =
            rms_norm_ref(&collapsed, norm_weight, self.rms_norm_eps)?.to_dtype(out_dtype)?;

        let packed_state = Tensor::cat(&[&pre, &post, &comb.reshape((t, n * n))?], 1)?;
        Ok((normed, Glm5NextHcState::from_packed(packed_state, n)?))
    }

    pub fn combine(
        &self,
        streams: &Tensor,
        sub_out: &Tensor,
        state: &Glm5NextHcState,
    ) -> Result<Tensor> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;

        if hc_fused_supported(streams) {
            return glm5_next_mhc::hc_combine_only(
                &streams.reshape((t, n, d))?,
                &sub_out.reshape((t, d))?,
                &state.packed_state,
                n,
            )?
            .reshape((b, s, n, d));
        }

        let h_3d = streams.to_dtype(DType::F32)?.reshape((t, n, d))?;
        let sub_2d = sub_out.to_dtype(DType::F32)?.reshape((t, d))?;
        let post_term = state
            .post
            .unsqueeze(2)?
            .broadcast_mul(&sub_2d.unsqueeze(1)?)?;
        let comb_term = state.comb.transpose(1, 2)?.contiguous()?.matmul(&h_3d)?;
        (post_term + comb_term)?.reshape((b, s, n, d))
    }

    /// This boundary's combine fused with the next boundary's state and entry; one launch per call at decode.
    pub fn combine_and_pre_collapse(
        &self,
        streams: &Tensor,
        sub_out: &Tensor,
        prev_state: &Glm5NextHcState,
        target: Glm5NextBoundaryTarget<'_>,
    ) -> Result<(Tensor, Tensor, Glm5NextHcState)> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;

        if hc_fused_supported(streams) {
            let out = hc_fused(&HcFusedCtx {
                h: &streams.reshape((t, n, d))?,
                step: Some(HcStep {
                    sub_out: &sub_out.reshape((t, d))?,
                    prev_state: &prev_state.packed_state,
                }),
                params: &target.next_hc.params,
                norm_w: target.next_norm_weight,
                norm_eps: target.next_hc.rms_norm_eps,
                x_dtype: target.out_dtype,
            })?;
            let h_next = out.h_new.ok_or_else(|| {
                candle_core::Error::Msg("fused mHC boundary returned no streams".into())
            })?;
            return Ok((
                h_next.reshape((b, s, n, d))?,
                out.x.reshape((b, s, d))?,
                Glm5NextHcState::from_packed(out.state, n)?,
            ));
        }

        let streams_mid = self.combine(streams, sub_out, prev_state)?;
        let (next_in, next_state) =
            target
                .next_hc
                .pre_collapse(&streams_mid, target.next_norm_weight, target.out_dtype)?;
        Ok((streams_mid, next_in, next_state))
    }

    pub fn combine_in_place(
        &self,
        streams: Tensor,
        sub_out: &Tensor,
        state: &Glm5NextHcState,
    ) -> Result<Tensor> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;
        if hc_fused_supported(&streams) {
            return hc_combine_in_place(
                streams.reshape((t, n, d))?,
                &sub_out.reshape((t, d))?,
                &state.packed_state,
                n,
            )?
            .reshape((b, s, n, d));
        }
        self.combine(&streams, sub_out, state)
    }

    /// Like [`Self::combine_and_pre_collapse`], reusing `streams` and `prev_state` in place when owned and contiguous.
    pub fn combine_and_pre_collapse_in_place(
        &self,
        streams: Tensor,
        sub_out: &Tensor,
        prev_state: Glm5NextHcState,
        target: Glm5NextBoundaryTarget<'_>,
    ) -> Result<(Tensor, Tensor, Glm5NextHcState)> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;
        if hc_fused_supported(&streams) {
            let (h_next, state, x) = hc_fused_in_place(HcFusedInPlace {
                h: streams.reshape((t, n, d))?,
                sub_out: &sub_out.reshape((t, d))?,
                prev_state: prev_state.packed_state,
                params: &target.next_hc.params,
                norm_w: target.next_norm_weight,
                norm_eps: target.next_hc.rms_norm_eps,
                x_dtype: target.out_dtype,
            })?;
            return Ok((
                h_next.reshape((b, s, n, d))?,
                x.reshape((b, s, d))?,
                Glm5NextHcState::from_packed(state, n)?,
            ));
        }
        self.combine_and_pre_collapse(&streams, sub_out, &prev_state, target)
    }

    #[cfg(feature = "v100")]
    pub fn supports_in_place_into_raw(&self, streams: &Tensor, out_dtype: DType) -> bool {
        out_dtype == DType::F16 && hc_fused_supported(streams) && streams.is_contiguous()
    }

    /// Safety: `x_out_ptr` must address `b * s * d` aligned F16 elements on `streams`'s device.
    #[cfg(feature = "v100")]
    pub unsafe fn combine_and_pre_collapse_in_place_into_raw(
        &self,
        streams: Tensor,
        sub_out: &Tensor,
        prev_state: Glm5NextHcState,
        target: Glm5NextBoundaryTarget<'_>,
        x_out_ptr: u64,
    ) -> Result<(Tensor, Glm5NextHcState)> {
        let (b, s, n, d) = streams.dims4()?;
        let t = b * s;
        let (h_next, state) = glm5_next_mhc::hc_fused_in_place_into_raw(
            HcFusedInPlace {
                h: streams.reshape((t, n, d))?,
                sub_out: &sub_out.reshape((t, d))?,
                prev_state: prev_state.packed_state,
                params: &target.next_hc.params,
                norm_w: target.next_norm_weight,
                norm_eps: target.next_hc.rms_norm_eps,
                x_dtype: DType::F16,
            },
            x_out_ptr,
        )?;
        Ok((
            h_next.reshape((b, s, n, d))?,
            Glm5NextHcState::from_packed(state, n)?,
        ))
    }
}

pub fn hc_mean(streams: &Tensor) -> Result<Tensor> {
    let (b, s, n, d) = streams.dims4()?;
    let h_3d = streams.to_dtype(DType::F32)?.reshape((b * s, n, d))?;
    glm5_next_mhc::hc_mean(&h_3d)?.reshape((b, s, d))
}

pub fn hc_mean_norm(
    streams: &Tensor,
    norm_weight: &Tensor,
    rms_norm_eps: f64,
    out_dtype: DType,
) -> Result<Tensor> {
    let (b, s, n, d) = streams.dims4()?;
    let h_3d = streams.reshape((b * s, n, d))?;
    let normed = if out_dtype == streams.dtype() {
        glm5_next_mhc::hc_mean_norm(&h_3d, norm_weight, rms_norm_eps)?
    } else {
        glm5_next_mhc::hc_mean_norm(&h_3d.to_dtype(DType::F32)?, norm_weight, rms_norm_eps)?
            .to_dtype(out_dtype)?
    };
    normed.reshape((b, s, d))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::Device;

    use super::*;

    const TINY_HIDDEN: usize = 8;

    fn hc_config(hidden: usize) -> Glm5NextConfig {
        serde_json::from_value(serde_json::json!({
            "vocab_size": 32,
            "hidden_size": hidden,
            "intermediate_size": 16,
            "moe_intermediate_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "rms_norm_eps": 1e-5,
            "q_lora_rank": 4,
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 4,
            "v_head_dim": 4,
            "index_n_heads": 2,
            "index_head_dim": 4,
            "index_topk": 4,
            "linear_num_heads": 2,
            "linear_head_dim": 4,
            "mhc_expansion_rate": 4,
            "mhc_sinkhorn_iters": 20,
            "mhc_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "layer_types": ["linear_attention"],
        }))
        .expect("tiny GLM5 config")
    }

    fn hc_tensors(cfg: &Glm5NextConfig, dev: &Device) -> Result<HashMap<String, Tensor>> {
        let mix = cfg.mhc_state_floats();
        let flat = cfg.mhc_expansion_rate * cfg.hidden_size;
        let mut tensors = HashMap::new();
        tensors.insert(
            "fn.weight".to_string(),
            Tensor::randn(0f32, 0.1, (mix, flat), dev)?,
        );
        tensors.insert(
            "base.weight".to_string(),
            Tensor::randn(0f32, 0.3, (mix,), dev)?,
        );
        tensors.insert(
            "scale.weight".to_string(),
            Tensor::from_vec(vec![0.7f32, 1.3, 0.9], (HC_SCALE_LEN,), dev)?,
        );
        Ok(tensors)
    }

    #[test]
    fn self_pre_mhc_sinkhorn_and_mean_norm_match_spec() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = hc_config(TINY_HIDDEN);
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(
            hc_tensors(&cfg, &dev)?,
            DType::F32,
            dev.clone(),
        );
        let hc = Glm5NextHc::load(vb, &cfg)?;

        let x = Tensor::randn(0f32, 1.0, (1, 3, TINY_HIDDEN), &dev)?;
        let streams = Glm5NextHc::init_streams(&x, cfg.mhc_expansion_rate)?;
        assert_eq!(streams.dims(), &[1, 3, 4, TINY_HIDDEN]);

        let norm_w = Tensor::ones((1, 1, TINY_HIDDEN), DType::F32, &dev)?;
        let (normed, state) = hc.pre_collapse(&streams, &norm_w, DType::F32)?;
        assert_eq!(normed.dims(), &[1, 3, TINY_HIDDEN]);
        assert_eq!(state.post.dims(), &[3, 4]);
        assert_eq!(state.comb.dims(), &[3, 4, 4]);

        let row_sums = state.comb.sum(2)?.to_vec2::<f32>()?;
        let col_sums = state.comb.sum(1)?.to_vec2::<f32>()?;
        for r in row_sums.iter().flatten() {
            assert!((*r - 1.0).abs() < 1e-3, "row_sum={r}");
        }
        for c in col_sums.iter().flatten() {
            assert!((*c - 1.0).abs() < 1e-3, "col_sum={c}");
        }

        let updated = hc.combine(&streams, &normed, &state)?;
        assert_eq!(updated.dims(), &[1, 3, 4, TINY_HIDDEN]);

        let out = hc_mean_norm(&updated, &norm_w, cfg.rms_norm_eps, DType::F32)?;
        assert_eq!(out.dims(), &[1, 3, TINY_HIDDEN]);
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn glm5_hc_layer_methods_gpu_match_cpu() -> Result<()> {
        const SINGLE_LAUNCH_TOKENS: usize = 3;
        const TWO_KERNEL_TOKENS: usize = 5;
        for tokens in [SINGLE_LAUNCH_TOKENS, TWO_KERNEL_TOKENS] {
            layer_methods_gpu_match_cpu(tokens)?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn layer_methods_gpu_match_cpu(tokens: usize) -> Result<()> {
        const HIDDEN: usize = 256;
        const TOL: f32 = 2e-4;
        let cpu = Device::Cpu;
        let gpu = Device::new_cuda(0)?;
        let cfg = hc_config(HIDDEN);
        let tensors = hc_tensors(&cfg, &cpu)?;
        let load = |dev: &Device| -> Result<Glm5NextHc> {
            let on_dev = tensors
                .iter()
                .map(|(k, v)| Ok((k.clone(), v.to_device(dev)?)))
                .collect::<Result<HashMap<_, _>>>()?;
            Glm5NextHc::load(
                mistralrs_quant::ShardedSafeTensors::wrap(on_dev, DType::F32, dev.clone()),
                &cfg,
            )
        };
        let (hc_cpu, hc_gpu) = (load(&cpu)?, load(&gpu)?);
        let streams = Tensor::randn(0f32, 1.0, (1, tokens, 4, HIDDEN), &cpu)?;
        let sub = Tensor::randn(0f32, 0.5, (1, tokens, HIDDEN), &cpu)?;
        let norm_w = (Tensor::rand(0f32, 1.0, (1, 1, HIDDEN), &cpu)? + 0.5)?;
        let diff = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a.to_device(&cpu)? - b)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()
        };

        let (x_c, st_c) = hc_cpu.pre_collapse(&streams, &norm_w, DType::F32)?;
        let (x_g, st_g) = hc_gpu.pre_collapse(
            &streams.to_device(&gpu)?,
            &norm_w.to_device(&gpu)?,
            DType::F32,
        )?;
        let (dx, ds) = (
            diff(&x_g, &x_c)?,
            diff(&st_g.packed_state, &st_c.packed_state)?,
        );
        let dc = diff(&st_g.comb.contiguous()?, &st_c.comb.contiguous()?)?;
        let dp = diff(&st_g.post.contiguous()?, &st_c.post.contiguous()?)?;
        println!("pre_collapse gpu vs cpu: x {dx:.2e} state {ds:.2e} comb view {dc:.2e} post view {dp:.2e}");
        assert!(dx < TOL && ds < TOL && dc < TOL && dp < TOL);

        let h_c = hc_cpu.combine(&streams, &sub, &st_c)?;
        let h_g = hc_gpu.combine(&streams.to_device(&gpu)?, &sub.to_device(&gpu)?, &st_g)?;
        let dh = diff(&h_g, &h_c)?;
        println!("combine gpu vs cpu: {dh:.2e}");
        assert!(dh < TOL);

        fn target<'a>(hc: &'a Glm5NextHc, w: &'a Tensor) -> Glm5NextBoundaryTarget<'a> {
            Glm5NextBoundaryTarget {
                next_hc: hc,
                next_norm_weight: w,
                out_dtype: DType::F32,
            }
        }
        let norm_w_g = norm_w.to_device(&gpu)?;
        let (m_c, n_c, s_c) =
            hc_cpu.combine_and_pre_collapse(&streams, &sub, &st_c, target(&hc_cpu, &norm_w))?;
        let (m_g, n_g, s_g) = hc_gpu.combine_and_pre_collapse(
            &streams.to_device(&gpu)?,
            &sub.to_device(&gpu)?,
            &st_g,
            target(&hc_gpu, &norm_w_g),
        )?;
        let (dm, dn, dsb) = (
            diff(&m_g, &m_c)?,
            diff(&n_g, &n_c)?,
            diff(&s_g.packed_state, &s_c.packed_state)?,
        );
        println!(
            "combine_and_pre_collapse gpu vs cpu: streams {dm:.2e} x {dn:.2e} state {dsb:.2e}"
        );
        assert!(dm < TOL && dn < TOL && dsb < TOL);
        Ok(())
    }
}
